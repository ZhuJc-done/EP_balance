"""Device-initiated EPLB weight replication over NCCL symmetric memory.

Sync-free (Level 2) with two-level rail-aware hierarchical transport:

  * **Forward (1 cross-node RDMA pull + intra-node NVLink fan-out)**: for each
    (remote domain, expert), a single deterministic *domain leader* (preferring
    the rank on the same InfiniBand rail as ``main(e)``) pulls the expert weight
    once from ``main(e)``'s ``home`` window into its local ``slot`` window over
    1-hop same-rail RDMA. Any other replicas of that expert in the same NVLink
    domain then copy from the leader's ``slot`` window over NVLink TMA. Local
    main experts are copied directly into their reserved slots inside ``slot``,
    and zero-copy views on ``slot`` are returned to grouped GEMM without staging
    separate ``w1_eff``/``w2_eff`` weight buffers.

  * **Backward (intra-node single-writer NVLink pull-reduce + 1 cross-node
    same-rail RDMA push)**: after all chunks complete Dgrad (terminating all
    weight reads from ``slot``), Wgrad is written into ``slot``. Each domain
    leader (including ``main(e)`` in its home domain) runs a single-writer
    NVLink pull-reduce kernel that reads same-domain followers' ``slot`` windows
    and accumulates in FP32 registers directly into its own ``slot`` (zero write
    races, zero extra gradient buffer). Only remote-domain leaders then push one
    aggregated gradient per (expert, remote domain) over same-rail RDMA into
    ``main(e)``'s compact ``scratch`` window of size
    ``(home_cap * (M - 1) + 1) * |W|`` (natural domain upper bound instead of
    ``E * |W|``). Inactive remote domains are masked via ``torch.where`` on
    device, eliminating per-layer ``scratch.zero_()`` and extra fences.
"""

from __future__ import annotations

import contextlib
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from . import profiling


def gin_enabled() -> bool:
    """Whether the GIN weight-replication backend is selected (``EPLB_WEIGHT_COMM=gin``)."""
    return os.environ.get("EPLB_WEIGHT_COMM", "").strip().lower() in ("gin", "nccl_gin", "devnccl")


def _nbytes(shape: torch.Size, elem_size: int) -> int:
    return int(math.prod(shape)) * int(elem_size)


def _replica_schedule(
    slot_to_e: torch.Tensor,      # int64 [S], logical expert at each local slot (-1 if empty)
    main_of_slot: torch.Tensor,   # int64 [S], main(e) of that slot's expert (-1 if empty)
    local_slot_of_e: torch.Tensor,  # int64 [E], index of e inside main(e)'s home buffer
    my_rank: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Device-resident replication schedule (no host loop, no D2H).

    Returns three device tensors over the ``S`` local slots:
      * ``peers`` int32 ``[S]``: source/destination rank for each slot, or ``-1`` for slots the
        batched GIN kernel must skip (empty slots and slots whose main is this rank).
      * ``ls``    int64 ``[S]``: ``local_slot(e)`` -- the row of ``e`` in ``main(e)``'s home buffer.
      * ``is_local`` bool ``[S]``: slots hosted by this rank's own main copy (filled by a local gather).
    """
    valid = slot_to_e >= 0
    ls = local_slot_of_e[slot_to_e.clamp(min=0)]
    is_remote = valid & (main_of_slot != my_rank)
    is_local = valid & (main_of_slot == my_rank)
    peers = torch.where(is_remote, main_of_slot, torch.full_like(main_of_slot, -1)).to(torch.int32)
    return peers, ls, is_local


def _hierarchical_schedule(
    plan_x: torch.Tensor,           # int8/bool [E, R]
    slot_to_e: torch.Tensor,        # int64 [S]
    main_dev: torch.Tensor,         # int64 [E]
    local_slot_dev: torch.Tensor,   # int64 [E]
    my_rank: int,
    world: int,
    domain_size: int,
) -> Dict[str, torch.Tensor]:
    """Derive the sync-free two-level rail-aware forward/backward schedule on device.

    Works uniformly for multi-node LSA domains (``domain_size > 1``) and single-rank
    domains (``domain_size == 1``, e.g., ``EPLB_GIN_LSA=0`` fallback). Produces zero D2H
    transfers and no dynamic shapes.
    """
    device = plan_x.device
    E = int(plan_x.shape[0])
    S = int(slot_to_e.numel())
    num_domains = world // domain_size
    remote_domains = max(num_domains - 1, 0)
    my_domain = my_rank // domain_size
    dom_start = my_domain * domain_size

    x_i64 = (plan_x != 0).to(torch.int64)                        # [E, R]
    slot_of_e_all = (x_i64.cumsum(dim=0) - 1).clamp_(min=0)      # [E, R]
    x_dom = x_i64[:, dom_start : dom_start + domain_size].bool()  # [E, D]

    main_dom = main_dev // domain_size                           # [E]
    main_rail = main_dev % domain_size                           # [E]

    # Unique deterministic domain leader inside my_domain for every expert e:
    #   * home domain: main(e)
    #   * remote domain: same-rail replica if hosted, else lowest hosted rank id in my_domain
    d_local = torch.arange(domain_size, device=device, dtype=torch.int64).view(1, domain_size)
    is_home_dom_e = (main_dom == my_domain).view(E, 1)
    is_main_pos = is_home_dom_e & (d_local == main_rail.view(E, 1))
    is_same_rail_remote = (~is_home_dom_e) & (d_local == main_rail.view(E, 1))
    big = domain_size * 4
    prio = torch.where(
        x_dom,
        torch.where(
            is_main_pos,
            torch.zeros((E, domain_size), device=device, dtype=torch.int64),
            torch.where(
                is_same_rail_remote,
                torch.ones((E, domain_size), device=device, dtype=torch.int64),
                2 + d_local.expand(E, domain_size),
            ),
        ),
        torch.full((E, domain_size), big, device=device, dtype=torch.int64),
    )
    best_local = prio.argmin(dim=1)                              # [E]
    has_any_in_dom = x_dom.any(dim=1)                            # [E]
    leader_in_my_dom = torch.where(
        has_any_in_dom,
        dom_start + best_local,
        torch.full((E,), -1, device=device, dtype=torch.int64),
    )                                                            # [E]

    valid = slot_to_e >= 0                                       # [S]
    e_safe = slot_to_e.clamp(min=0)                              # [S]
    main_of_slot = torch.where(
        valid, main_dev[e_safe], torch.full((S,), -1, device=device, dtype=torch.int64)
    )
    ls = local_slot_dev[e_safe]                                  # [S]
    main_dom_of_slot = main_dom[e_safe]                          # [S]
    leader_of_slot = torch.where(
        valid, leader_in_my_dom[e_safe], torch.full((S,), -1, device=device, dtype=torch.int64)
    )

    # Four mutually exclusive roles across valid local slots:
    is_local_main = valid & (main_of_slot == my_rank)
    is_home_dom_replica = valid & (main_of_slot != my_rank) & (main_dom_of_slot == my_domain)
    is_remote_leader = valid & (main_dom_of_slot != my_domain) & (leader_of_slot == my_rank)
    is_remote_follower = valid & (main_dom_of_slot != my_domain) & (leader_of_slot != my_rank)
    is_my_dom_leader = is_local_main | is_remote_leader

    neg1 = torch.full((S,), -1, device=device, dtype=torch.int64)

    # Forward Phase F1: remote leaders pull 1 copy over same-rail RDMA from main(e).home;
    # home-domain replicas pull over NVLink from main(e).home.
    f1_peers = torch.where(is_home_dom_replica | is_remote_leader, main_of_slot, neg1).to(torch.int32)
    f1_src_slot = ls

    # Forward Phase F2: remote-domain followers copy over NVLink from their domain leader's slot.
    f2_peers = torch.where(is_remote_follower, leader_of_slot, neg1).to(torch.int32)
    leader_safe = leader_of_slot.clamp(min=0)
    f2_src_slot = slot_of_e_all[e_safe, leader_safe]

    # Local main copy into slot[0..S-1]; non-local rows go to dump slot S.
    slot_arange = torch.arange(S, device=device, dtype=torch.int64)
    local_dst_slot = torch.where(is_local_main, slot_arange, torch.full((S,), S, device=device, dtype=torch.int64))

    # Backward Phase B1: single-writer intra-node NVLink pull-reduce into each domain leader's slot.
    x_dom_for_slot = x_dom[e_safe] & is_my_dom_leader.view(S, 1)
    dom_world = torch.arange(dom_start, dom_start + domain_size, device=device, dtype=torch.int64).view(1, domain_size)
    is_follower_peer = x_dom_for_slot & (dom_world != my_rank)
    b1_peer_ranks = torch.where(
        is_follower_peer,
        dom_world.expand(S, domain_size),
        torch.full((S, domain_size), -1, device=device, dtype=torch.int64),
    ).to(torch.int32)                                            # [S, D]
    peer_slots_dom = slot_of_e_all[e_safe][:, dom_start : dom_start + domain_size]  # [S, D]
    b1_peer_slots = torch.where(is_follower_peer, peer_slots_dom, torch.zeros_like(peer_slots_dom))

    # Backward Phase B2: only remote-domain leaders push 1 aggregated grad to main(e).scratch
    # at closed-form compact row `ls * (M - 1) + remote_dom_idx`.
    b2_peers = torch.where(is_remote_leader, main_of_slot, neg1).to(torch.int32)
    if remote_domains > 0:
        remote_dom_idx = torch.where(
            my_domain < main_dom_of_slot,
            torch.full((S,), my_domain, device=device, dtype=torch.int64),
            torch.full((S,), my_domain - 1, device=device, dtype=torch.int64),
        )
        b2_dst_row = torch.where(
            is_remote_leader,
            ls * remote_domains + remote_dom_idx,
            torch.zeros((S,), device=device, dtype=torch.int64),
        )
        x_by_dom = x_i64.view(E, num_domains, domain_size).any(dim=2)  # [E, M]
        keep_doms = [d for d in range(num_domains) if d != my_domain]
        has_remote_dom = x_by_dom[:, keep_doms]                        # [E, M-1] bool
    else:
        b2_dst_row = torch.zeros((S,), device=device, dtype=torch.int64)
        has_remote_dom = torch.zeros((E, 0), device=device, dtype=torch.bool)

    return {
        "is_local_main": is_local_main,
        "is_home_dom_replica": is_home_dom_replica,
        "is_remote_leader": is_remote_leader,
        "is_remote_follower": is_remote_follower,
        "f1_peers": f1_peers,
        "f1_src_slot": f1_src_slot,
        "f2_peers": f2_peers,
        "f2_src_slot": f2_src_slot,
        "local_dst_slot": local_dst_slot,
        "b1_peer_ranks": b1_peer_ranks,
        "b1_peer_slots": b1_peer_slots,
        "b2_peers": b2_peers,
        "b2_dst_row": b2_dst_row,
        "has_remote_dom": has_remote_dom,
        "my_slot_of_e": slot_of_e_all[:, my_rank],
    }


class GinWeightReplicator:
    """Owns the NCCL GIN comm + symmetric buffers and the static ``main(e)`` layout.

    One instance is reused across layers/micro-batches for a given (EP group, weight
    shapes, dtype, ``n_slot``, ``E``); buffers are allocated once and recycled.
    """

    def __init__(
        self,
        *,
        group,
        num_experts: int,
        n_slot: int,
        main_rank: torch.Tensor,   # int64 [E], group-local main(e) (static, C5)
        weight_shapes: Sequence[torch.Size],
        dtype: torch.dtype,
        device,
    ) -> None:
        import nccl_gin  # local import: only needed on the cluster

        self._gin = nccl_gin
        self.group = group
        self.E = int(num_experts)
        self.n_slot = int(n_slot)
        self.dtype = dtype
        self.device = device
        self.weight_shapes = [torch.Size(s) for s in weight_shapes]
        self.J = len(self.weight_shapes)
        self.grid = int(os.environ.get("EPLB_GIN_GRID", "8"))

        self.world = dist.get_world_size(group) if dist.is_initialized() else 1
        self.my_rank = dist.get_rank(group) if dist.is_initialized() else 0

        elem = torch.empty((), dtype=dtype).element_size()
        self.wb = [_nbytes(s, elem) for s in self.weight_shapes]  # bytes per weight tensor j

        # static per-expert layout: local_slot(e) = index of e within main(e)'s home buffer,
        # in ascending expert-id order. Computed once on host from the immutable main_rank.
        main_host = main_rank.to(torch.int64).tolist()
        self.main_host: List[int] = [int(m) for m in main_host]
        counts = [0] * self.world
        local_slot_of_e: List[int] = [0] * self.E
        for e in range(self.E):
            m = self.main_host[e]
            local_slot_of_e[e] = counts[m]
            counts[m] += 1
        self.home_cap = max(counts) if counts else 0  # max experts any rank is main of

        # device-resident copies of the static tables, so the per-step schedule never touches host
        self.main_dev = torch.as_tensor(self.main_host, dtype=torch.int64, device=device)
        self.local_slot_dev = torch.as_tensor(local_slot_of_e, dtype=torch.int64, device=device)
        self.local_slot_of_e = local_slot_of_e  # host list (used only for the static home-publish loop)
        self.slot_arange = torch.arange(self.n_slot, dtype=torch.int64, device=device)
        self.slot_off = [self.slot_arange * self.wb[j] for j in range(self.J)]
        self.nbytes_const = [
            torch.full((self.n_slot,), self.wb[j], dtype=torch.int64, device=device)
            for j in range(self.J)
        ]

        # fence: default host barrier (tested); 'signal' = device-stream barrier (capturable)
        self._fence_mode = os.environ.get("EPLB_GIN_FENCE", "barrier").strip().lower()
        self.use_lsa = self._gin._lsa_default()

        # lazily initialise the GIN comm (idempotent guard on the module singleton)
        try:
            self._gin.get_rank()
        except Exception:
            self._gin.init(group)

        # Resolve NVLink/LSA domain geometry once at initialization.
        # EPLB_GIN_HIERARCHICAL=0 forces flat-star GIN (domain_size=1, scratch=(P-1)*home_cap)
        # for transport/memory ablation while keeping EPLB_GIN_LSA configurable independently.
        hierarchical = os.environ.get("EPLB_GIN_HIERARCHICAL", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        lsa_size = 1
        if self.use_lsa and hierarchical:
            try:
                props = self._gin.get_comm_properties()
                lsa_size = max(1, min(int(props.get("lsaSize", 1)), self.world))
            except Exception:
                lsa_size = 1
        if self.world % lsa_size == 0:
            self.domain_size = lsa_size
        else:
            self.domain_size = 1
        self.num_domains = self.world // self.domain_size
        self.remote_domains = max(self.num_domains - 1, 0)
        # Natural unbounded per-rank inter-node gradient capacity: (M - 1) * (E / P)
        self.inter_cap = self.home_cap * self.remote_domains
        self._log_transport()

        # symmetric byte buffers (allocated once, recycled every step):
        #   * home:    home_cap * |W|
        #   * slot:    (n_slot + 1) * |W| (+1 dump row for sync-free local-main scatter)
        #   * scratch: (home_cap * (M - 1) + 1) * |W| (compact inter-node grad buffer)
        self.home = [self._gin.create_tensor(max(self.home_cap, 1) * self.wb[j], torch.uint8)
                     for j in range(self.J)]
        self.slot = [self._gin.create_tensor((self.n_slot + 1) * self.wb[j], torch.uint8)
                     for j in range(self.J)]
        self.scratch = [self._gin.create_tensor((self.inter_cap + 1) * self.wb[j], torch.uint8)
                        for j in range(self.J)]
        for j in range(self.J):
            self.scratch[j].zero_()

    def sym_mem_breakdown(self) -> Tuple[int, int, int]:
        """Return exact symmetric window bytes ``(home_bytes, slot_bytes, scratch_bytes)``."""
        home_b = sum(int(t.numel()) * int(t.element_size()) for t in self.home)
        slot_b = sum(int(t.numel()) * int(t.element_size()) for t in self.slot)
        scratch_b = sum(int(t.numel()) * int(t.element_size()) for t in self.scratch)
        return home_b, slot_b, scratch_b

    def _log_transport(self) -> None:
        if self.my_rank != 0:
            return
        on = self.use_lsa
        tma = os.environ.get("EPLB_GIN_LSA_TMA", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        path = (
            ("tma" if tma else "vector (EPLB_GIN_LSA_TMA=0)")
            if on else "off (EPLB_GIN_LSA=0)"
        )
        print(
            f"[eplb-gin] world={self.world} domains={self.num_domains} "
            f"domain_size={self.domain_size} lsa_path={path} "
            f"scratch_rows={self.inter_cap} (vs legacy {self.home_cap * self.world})",
            flush=True,
        )

    # -- schedule ---------------------------------------------------------------
    def slot_tables(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Device tables ``(slot_to_e[S], main_of_slot[S])`` for ``my_rank`` (no D2H, no ``nonzero``)."""
        from .eplb_manager import _slot_tables

        slot_to_e, _, _ = _slot_tables(x, self.my_rank, self.n_slot)
        main_of_slot = torch.where(
            slot_to_e >= 0,
            self.main_dev[slot_to_e.clamp(min=0)],
            torch.full((self.n_slot,), -1, dtype=torch.int64, device=x.device),
        )
        return slot_to_e, main_of_slot

    # -- ordering fence ---------------------------------------------------------
    def fence(self, sig_idx: int) -> None:
        """Group-wide ordering fence. ``dist.barrier`` (default) or a device-stream barrier."""
        if not dist.is_initialized() or self.world <= 1:
            return
        if self._fence_mode != "signal":
            dist.barrier(self.group)
            return
        self._gin.world_fence(index=sig_idx)

    # -- byte helpers -----------------------------------------------------------
    def _check_dtype(self, t: torch.Tensor, what: str) -> None:
        if t.dtype != self.dtype:
            raise TypeError(
                f"GIN symmetric buffers are laid out for {self.dtype} (taken from the token dtype), "
                f"but {what} is {t.dtype}. Expert parameters and their gradients must share the "
                "activation dtype on this path."
            )

    def _copy_into(self, buf: torch.Tensor, off_bytes: int, src: torch.Tensor, stride: int) -> None:
        self._check_dtype(src, "an expert weight")
        b = src.detach().contiguous().view(torch.uint8).reshape(-1)
        if b.numel() != stride:
            raise ValueError(f"expert weight is {b.numel()} B but the slot stride is {stride} B")
        buf.narrow(0, off_bytes, stride).copy_(b)


class GinReplicaTransport:
    """Two-level rail-aware GIN + NVLink replica transport with zero-copy ``slot`` views.

    Forward pulls each replicated expert once per remote node via its rail-aligned domain
    leader (Phase F1) and fans out within the NVLink domain (Phase F2), returning zero-copy
    views directly on ``replicator.slot``. Backward runs single-writer NVLink pull-reduce
    into each domain leader's ``slot`` (Phase B1) followed by one inter-node GIN put per
    remote domain into ``main(e)``'s compact ``(M - 1) * home_cap`` ``scratch`` buffer
    (Phase B2).
    """

    def __init__(self, replicator: GinWeightReplicator, plan_x: torch.Tensor) -> None:
        self.r = replicator
        slot_to_e, main_of_slot = replicator.slot_tables(plan_x)
        sched = _hierarchical_schedule(
            plan_x=plan_x,
            slot_to_e=slot_to_e,
            main_dev=replicator.main_dev,
            local_slot_dev=replicator.local_slot_dev,
            my_rank=replicator.my_rank,
            world=replicator.world,
            domain_size=replicator.domain_size,
        )
        self.slot_to_e = slot_to_e
        self.main_of_slot = main_of_slot
        self.is_local = sched["is_local_main"]
        self.is_remote_leader = sched["is_remote_leader"]
        self.is_remote_follower = sched["is_remote_follower"]
        self.is_home_dom_replica = sched["is_home_dom_replica"]
        self.is_remote = self.is_home_dom_replica | self.is_remote_leader | self.is_remote_follower
        self.f1_peers = sched["f1_peers"]
        self.f1_src_slot = sched["f1_src_slot"]
        self.f2_peers = sched["f2_peers"]
        self.f2_src_slot = sched["f2_src_slot"]
        self.local_dst_slot = sched["local_dst_slot"]
        self.b1_peer_ranks = sched["b1_peer_ranks"]
        self.b1_peer_slots = sched["b1_peer_slots"]
        self.b2_peers = sched["b2_peers"]
        self.b2_dst_row = sched["b2_dst_row"]
        self.has_remote_dom = sched["has_remote_dom"]
        self.my_slot_of_e = sched["my_slot_of_e"]
        self._remote_payload_bytes = None
        self._remote_replica_count = None

    def remote_payload_bytes(self, tensor_index: int | None = None):
        """Logical bytes transferred by one pull/push under leader relay."""
        if self._remote_replica_count is None:
            inter_slots = self.is_remote_leader.to(torch.int64).sum()
            intra_slots = (self.is_home_dom_replica | self.is_remote_follower).to(torch.int64).sum()
            self._remote_replica_count = inter_slots + intra_slots
        if tensor_index is not None:
            return self._remote_replica_count * self.r.wb[int(tensor_index)]
        if self._remote_payload_bytes is None:
            self._remote_payload_bytes = self._remote_replica_count * sum(self.r.wb)
        return self._remote_payload_bytes

    @staticmethod
    def _sctx(cs):
        return torch.cuda.stream(cs) if cs is not None else contextlib.nullcontext()

    def fill_main_slots(self, meta, main_of, w1_eff, w2_eff, dtype, device) -> None:
        # Handled on device inside materialize_replicas / acquire_stacks (0 D2H).
        return

    def _fill_slot_buffers(self, meta, main_of, dtype, cs) -> Tuple[torch.Tensor, ...]:
        """Populate ``r.slot[j][:n_slot]`` with all local main + replica weights (2-level tree)."""
        r = self.r
        J, wb, nb = r.J, r.wb, r.n_slot
        main_expert_ids = meta["main_experts"]
        views: List[torch.Tensor] = []
        with self._sctx(cs):
            # Publish this rank's main-owned weights into symmetric home buffers (static host loop).
            for e in main_expert_ids:
                base = r.local_slot_of_e[e]
                for j in range(J):
                    r._copy_into(r.home[j], base * wb[j], main_of[e][j], wb[j])
            r.fence(0)  # homes globally visible before Phase F1 gets

            # Phase F1: remote leaders pull 1 copy over same-rail RDMA; home-domain replicas pull
            # over NVLink; local main slots are gathered directly into r.slot[j] (no w_eff copy).
            for j in range(J):
                with profiling.record(
                    "apply/weight_get_wire",
                    time_it=True,
                    device=r.device,
                    stream=cs,
                    payload_bytes=(
                        self.remote_payload_bytes(j) if profiling.enabled() else 0
                    ),
                ):
                    r._gin.get_batched(
                        r.home[j], r.slot[j],
                        self.f1_src_slot * wb[j], r.slot_off[j], r.nbytes_const[j],
                        self.f1_peers, blocks_per_desc=r.grid, use_lsa=r.use_lsa,
                    )
                if r.home_cap > 0:
                    home_rows = r.home[j].narrow(0, 0, r.home_cap * wb[j]).view(r.home_cap, wb[j])
                    local_src = home_rows.index_select(0, self.f1_src_slot)
                    slot_rows = r.slot[j].view(nb + 1, wb[j])
                    slot_rows.index_copy_(0, self.local_dst_slot, local_src)
            r.fence(1)  # Phase F1 complete: leaders' slots populated and home safe to recycle

            # Phase F2: intra-node NVLink fan-out from remote domain leader's slot -> follower's slot.
            if r.remote_domains > 0 and r.domain_size > 1:
                for j in range(J):
                    with profiling.record(
                        "apply/weight_get_wire",
                        time_it=True,
                        device=r.device,
                        stream=cs,
                        payload_bytes=0,
                    ):
                        r._gin.get_batched(
                            r.slot[j], r.slot[j],
                            self.f2_src_slot * wb[j], r.slot_off[j], r.nbytes_const[j],
                            self.f2_peers, blocks_per_desc=r.grid, use_lsa=r.use_lsa,
                        )
                r.fence(2)  # Phase F2 complete before backward may reuse leaders' slots

            for j in range(J):
                slot_param = r.slot[j].narrow(0, 0, nb * wb[j]).view(dtype).reshape(nb, *r.weight_shapes[j])
                views.append(slot_param.transpose(1, 2) if meta["transpose_w"] else slot_param)
        return tuple(views)

    def acquire_stacks(self, meta, main_of, dtype, device, cs) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-copy acquisition returning views directly backed by ``replicator.slot``."""
        w1_view, w2_view = self._fill_slot_buffers(meta, main_of, dtype, cs)
        return w1_view, w2_view

    def materialize_replicas(
        self, meta, main_of, w1_eff: Optional[torch.Tensor], w2_eff: Optional[torch.Tensor],
        dtype, device, cs,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Populate ``r.slot`` and, if caller supplied external ``w_eff`` tensors, copy into them."""
        w1_view, w2_view = self._fill_slot_buffers(meta, main_of, dtype, cs)
        if w1_eff is not None and w2_eff is not None:
            with self._sctx(cs):
                w1_eff.copy_(w1_view)
                w2_eff.copy_(w2_view)
            return w1_eff, w2_eff
        return w1_view, w2_view

    def reduce_grads(self, meta, grad_w1_slot, grad_w2_slot, dtype, device) -> List[torch.Tensor]:
        """Two-level hierarchical gradient reduction into main(e) without per-layer scratch zeroing.

        Phase B1: single-writer intra-node NVLink pull-reduce (FP32 accumulation) directly into
                  each domain leader's ``r.slot[j]`` (covers both remote leaders and home mains).
        Phase B2: remote-domain leaders push 1 aggregated grad per remote domain into main(e)'s
                  compact ``(M - 1) * home_cap`` ``r.scratch[j]`` over same-rail RDMA.
        """
        r = self.r
        J, wb, nb = r.J, r.wb, r.n_slot
        grad_slot = (grad_w1_slot, grad_w2_slot)
        for j in range(J):
            r._check_dtype(grad_slot[j], "an expert weight gradient")
            g_bytes = grad_slot[j].detach().contiguous().view(torch.uint8).reshape(nb, wb[j])
            r.slot[j].narrow(0, 0, nb * wb[j]).view(nb, wb[j]).copy_(g_bytes)

        # Orders (1) all peers' slot Wgrad writes before Phase B1 reads, and
        #        (2) previous layer's scratch reads before Phase B2 overwrites scratch.
        r.fence(3)

        # Phase B1: single-writer intra-node NVLink pull-reduce into leaders' r.slot[j].
        if r.domain_size > 1:
            for j in range(J):
                with profiling.record(
                    "apply/grad_put_wire",
                    time_it=True,
                    device=device,
                    payload_bytes=0,
                ):
                    r._gin.lsa_reduce_add_batched(
                        r.slot[j], r.slot[j],
                        r.slot_off[j], r.nbytes_const[j],
                        self.b1_peer_ranks, self.b1_peer_slots * wb[j],
                        dtype=dtype,
                        k=nb,
                        max_peers=r.domain_size,
                        blocks_per_desc=r.grid,
                    )

        # Phase B2: only remote-domain leaders push 1 aggregated grad per remote domain to scratch.
        if r.remote_domains > 0:
            for j in range(J):
                with profiling.record(
                    "apply/grad_put_wire",
                    time_it=True,
                    device=device,
                    payload_bytes=(
                        self.remote_payload_bytes(j) if profiling.enabled() else 0
                    ),
                ):
                    r._gin.put_batched(
                        r.slot[j], r.scratch[j],
                        r.slot_off[j], self.b2_dst_row * wb[j], r.nbytes_const[j],
                        self.b2_peers, blocks_per_desc=r.grid, use_lsa=r.use_lsa,
                    )

        # Orders (1) all Phase B2 puts before local accumulation, and
        #        (2) all Phase B1 peer slot reads before next layer recycles r.slot[j].
        r.fence(4)

        grads: List[torch.Tensor] = []
        zero_scalar = torch.zeros((), dtype=dtype, device=device)
        for e in meta["main_experts"]:
            base = r.local_slot_of_e[e]
            my_slot_idx = self.my_slot_of_e[e].view(1)
            for j in range(J):
                slot_param = r.slot[j].narrow(0, 0, nb * wb[j]).view(dtype).reshape(nb, *r.weight_shapes[j])
                local_g = slot_param.index_select(0, my_slot_idx).squeeze(0)
                if r.remote_domains > 0:
                    seg = r.scratch[j].narrow(
                        0, base * r.remote_domains * wb[j], r.remote_domains * wb[j]
                    ).view(dtype).reshape(r.remote_domains, *r.weight_shapes[j])
                    mask = self.has_remote_dom[e].view(
                        r.remote_domains, *([1] * len(r.weight_shapes[j]))
                    )
                    active_remote = torch.where(mask, seg, zero_scalar)
                    grads.append(local_g + active_remote.sum(dim=0))
                else:
                    # Unaliased copy so r.slot[j] can be recycled immediately by the next layer.
                    grads.append(local_g.clone())
        return grads
