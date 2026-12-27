"""The Scale-EPLB deterministic solver: Stage 0 precompute, Stage 1 cross-domain gate, Stage 2 intra-domain balancing."""

from __future__ import annotations

import torch

from .config import EPLBConfig
from .loads import Loads
from .plan import Plan
from .problem import ProblemSpec
from .topology import Topology


def _lexsort_keys(*keys: torch.Tensor) -> torch.Tensor:
    """Return indices sorting by ``keys[0]`` then ``keys[1]`` ... ascending (all 1-D int64)."""
    n = keys[0].numel()
    order = torch.arange(n, device=keys[0].device, dtype=torch.int64)
    # apply stable sorts least- to most-significant, so keys[0] is applied last
    for key in reversed(keys):
        k = key[order]
        perm = torch.argsort(k, stable=True)
        order = order[perm]
    return order


def _waterfill(
    need: int,
    base: torch.Tensor,
    tie: torch.Tensor,
    u_min: int = 1,
) -> torch.Tensor:
    """Distribute ``need`` units to minimise max(base+add), tie-broken by ``tie`` then index.

    Args:
        need: Total units to distribute (>= 0).
        base: int64 ``[D]`` current load of each destination.
        tie: int64 ``[D]`` secondary key (e.g. communication cost) for tie-break.

    Returns:
        int64 ``[D]`` non-negative additions summing exactly to ``need``.
    """
    D = base.numel()
    add = torch.zeros(D, dtype=torch.int64, device=base.device)
    if need <= 0 or D == 0:
        return add
    if D == 1:
        add[0] = need
        return add

    # order destinations by (current load, tie key, original index)
    idx = torch.arange(D, dtype=torch.int64, device=base.device)
    order = _lexsort_keys(base, tie, idx)
    if u_min > 1 and need >= u_min:
        # Activate only as many destinations as can receive a legal floor, then
        # water-fill the remainder over that least-loaded prefix.
        count = min(D, need // u_min)
        selected = order[:count]
        add[selected] = u_min
        remaining = need - count * u_min
        if remaining > 0:
            add[selected] += _waterfill(
                remaining,
                base[selected] + u_min,
                tie[selected],
                1,
            )
        return add

    b = base[order]

    rem = int(need)
    # find the largest prefix of sorted dests we can fully level within rem
    k = 1
    while k < D:
        cost_to_next = int((b[k] * k - torch.sum(b[:k])).item())
        if cost_to_next > rem:
            break
        k += 1
    # level the first k destinations evenly with whatever remains
    level_floor = int(b[k - 1].item())
    base_cost = int((level_floor * k - torch.sum(b[:k])).item())
    rem_after = rem - base_cost
    add_sorted = torch.zeros(D, dtype=torch.int64, device=base.device)
    add_sorted[:k] = level_floor - b[:k]
    share = rem_after // k
    extra = rem_after - share * k
    add_sorted[:k] += share
    add_sorted[:extra] += 1  # first `extra` in sorted order get one more
    add[order] = add_sorted  # scatter back to original indices
    return add


def _update_routing(
    omega: torch.Tensor,
    x: torch.Tensor,
    cost: torch.Tensor,
    dom: torch.Tensor,
    u_min: int = 1,
):
    """Update routing quotas after placement under strict domain-local serving.

    Args:
        omega: int64 ``[R, E]`` load matrix.
        x: int8 ``[E, R]`` placement.
        cost: int64 ``[R, R]`` per-token comm cost.
        dom: int64 ``[R]`` domain id per rank.

    Returns:
        ``(q, load)`` where ``q`` is int64 ``[R, E, R]`` and ``load`` is
        int64 ``[R]`` per-destination token counts.
    """
    R = omega.shape[0]
    E = omega.shape[1]
    device = omega.device
    q = torch.zeros((R, E, R), dtype=torch.int64, device=device)
    load = torch.zeros(R, dtype=torch.int64, device=device)

    # process (r, e) pairs in descending token count (LPT), tie by (e, r)
    rr, ee = torch.meshgrid(
        torch.arange(R, device=device, dtype=torch.int64),
        torch.arange(E, device=device, dtype=torch.int64),
        indexing="ij",
    )
    flat_r = rr.reshape(-1)
    flat_e = ee.reshape(-1)
    flat_omega = omega.reshape(-1)
    neg_omega = -flat_omega
    order = _lexsort_keys(neg_omega, flat_e, flat_r)

    for idx in order.tolist():
        need = int(flat_omega[idx].item())
        if need == 0:
            continue
        r = int(flat_r[idx].item())
        e = int(flat_e[idx].item())
        d = int(dom[r].item())
        inst = torch.nonzero(x[e] == 1, as_tuple=False).flatten()
        # prefer in-domain instances, fall back cross-domain if none
        in_domain = inst[dom[inst] == d]
        dests = in_domain if in_domain.numel() > 0 else inst
        add = _waterfill(need, load[dests], cost[r, dests], u_min)
        q[r, e, dests] += add
        load[dests] += add

    return q, load


def _plan_quota_transfer(
    q_from: torch.Tensor,
    q_to: torch.Tensor,
    limit: int,
    u_min: int,
) -> tuple[torch.Tensor, int]:
    """Plan a deterministic source-wise quota transfer without creating sub-floor fragments.

    Sources are visited by rank id.  A source quota is either moved completely,
    or enough is left behind to satisfy ``u_min``; a newly non-zero destination
    quota must also satisfy ``u_min``.
    """
    moves = torch.zeros_like(q_from)
    remaining = int(limit)
    if remaining <= 0:
        return moves, 0

    for src in range(q_from.numel()):
        if remaining <= 0:
            break
        src_quota = int(q_from[src].item())
        dst_quota = int(q_to[src].item())
        upper = min(src_quota, remaining)
        if upper <= 0:
            continue

        move = 0
        if upper == src_quota and dst_quota + upper >= u_min:
            move = upper  # emptying the donor is always floor-safe
        else:
            partial_cap = min(upper, src_quota - u_min)
            min_move = 1 if dst_quota > 0 else u_min
            if partial_cap >= min_move:
                move = partial_cap

        if move > 0:
            moves[src] = move
            remaining -= move

    moved = int(moves.sum().item())
    return moves, moved


def solve(
    loads: Loads,
    topo: Topology,
    spec: ProblemSpec,
    cfg: EPLBConfig | None = None,
    *,
    validate: bool = True,
) -> Plan:
    """Compute a deterministic Scale-EPLB plan for one (layer, micro-batch).

    Args:
        loads: Dynamic load matrix ``Ω`` (already all-gathered).
        topo: Cluster topology.
        spec: Static problem spec (main placement, weights, slot budget).
        cfg: Solver configuration (defaults to :class:`EPLBConfig`).
        validate: Run input validation first (disable in hot loops once trusted).

    Returns:
        A :class:`~eplb.plan.Plan` with placement ``x``, routing quota ``q``,
        and maximum rank load ``θ``.
    """
    cfg = cfg or EPLBConfig()
    R = topo.num_ranks
    E = spec.num_experts
    device = loads.device

    if validate:
        topo.validate()
        spec.validate(R)
        loads.validate(R, E)
        if cfg.u_min > 1:
            infeasible = (loads.omega > 0) & (loads.omega < cfg.u_min)
            if torch.any(infeasible):
                raise ValueError(
                    "u_min is infeasible: every positive Ω[r,e] must be >= u_min"
                )

    cuda_inputs = R > 0 and E > 0 and loads.omega.is_cuda

    # Optional ablation override: EPLB_SOLVER_BACKEND=cpu_cpp | cpu forces a real
    # synchronous D2H copy of omega, host CPU solve, and H2D copy of (x, q).
    if cuda_inputs:
        import os

        solver_backend = os.environ.get("EPLB_SOLVER_BACKEND", "gpu").strip().lower()
        if solver_backend in ("cpu_cpp", "cpp", "cpu-cpp"):
            from .cpu_cpp_solve import solve_cpu_cpp

            return solve_cpu_cpp(loads, topo, spec, cfg)
        if solver_backend in ("cpu", "python_cpu", "py_cpu"):
            cpu_loads = Loads(loads.omega.detach().to("cpu"))
            cpu_topo = Topology(
                domain_of_rank=topo.domain_of_rank.detach().to("cpu"),
                cost=topo.cost.detach().to("cpu"),
            )
            cpu_spec = ProblemSpec(
                main_rank=spec.main_rank.detach().to("cpu"),
                weight_bytes=spec.weight_bytes.detach().to("cpu"),
                s_tok=int(spec.s_tok),
                n_slot=int(spec.n_slot),
            )
            cpu_plan = solve(cpu_loads, cpu_topo, cpu_spec, cfg, validate=False)
            return Plan(
                x=cpu_plan.x.to(device=device),
                q=cpu_plan.q.to(device=device),
                theta=torch.as_tensor(cpu_plan.theta, dtype=torch.int64, device=device),
            )

        from .cuda_solve import solve_cuda

        return solve_cuda(loads, topo, spec, cfg)

    # Portable reference retained for CPU-only tests and simulations. It is not
    # a selectable production backend.
    omega = loads.omega
    dom = topo.domain_of_rank
    cost = topo.cost
    main_rank = spec.main_rank
    main_dom = dom[main_rank]
    W = spec.weight_bytes
    s_tok = int(spec.s_tok)
    n_slot = int(spec.n_slot)
    M = topo.num_domains

    # Stage 0: per-domain demand T[d,e]
    Tde = loads.domain_demand(dom, M)

    # placement init: main fixed (C7)
    x = torch.zeros((E, R), dtype=torch.int8, device=device)
    x[torch.arange(E, device=device, dtype=torch.int64), main_rank] = 1
    slot_used = x.sum(dim=0).to(torch.int64)

    # Stage 1: admit a cross-domain replica iff C6 holds, greedily by benefit, within slots
    if cfg.allow_cross_domain and M > 1:
        rail = topo.rail_of_rank()
        cand_e, cand_d, cand_benefit = [], [], []
        for e in range(E):
            mde = int(main_dom[e].item())
            we = int(W[e].item())
            for d in range(M):
                if d == mde:
                    continue
                t = int(Tde[d, e].item())
                if t == 0:
                    continue
                if we < 2 * t * s_tok:  # C6 gate
                    cand_e.append(e)
                    cand_d.append(d)
                    cand_benefit.append(2 * t * s_tok - we)
        if cand_e:
            ce = torch.tensor(cand_e, dtype=torch.int64, device=device)
            cd = torch.tensor(cand_d, dtype=torch.int64, device=device)
            cb = torch.tensor(cand_benefit, dtype=torch.int64, device=device)
            order = _lexsort_keys(-cb, ce, cd)  # benefit desc, then e, then d
            for idx in order.tolist():
                e = int(ce[idx].item())
                d = int(cd[idx].item())
                ranks_d = topo.ranks_in_domain(d)
                if int(x[e, ranks_d].sum().item()) > 0:
                    continue  # already has an instance in this domain
                free = ranks_d[slot_used[ranks_d] < n_slot]
                if free.numel() == 0:
                    continue
                # Prefer same-rail rank (1-hop RDMA with main(e)) whenever it has a free slot;
                # fall back to least-loaded rank in the domain, tie by ascending rank id.
                not_same_rail = (rail[free] != rail[main_rank[e]]).to(torch.int64)
                chosen_order = _lexsort_keys(not_same_rail, slot_used[free], free)
                chosen = int(free[chosen_order[0]].item())
                x[e, chosen] = 1
                slot_used[chosen] += 1

    # Update Routing is the only full quota construction.
    q, load = _update_routing(omega, x, cost, dom, int(cfg.u_min))
    contrib = q.sum(dim=0).to(torch.int64)  # [E, R]
    stuck = torch.zeros(R, dtype=torch.bool, device=device)

    # Stage 2: monotonic incremental relief inside each domain. Every accepted
    # action moves one expert's existing quotas between two same-domain ranks.
    iters = 0
    while iters < cfg.max_stage2_iters:
        iters += 1

        # Busiest rank not yet proven locally irreducible.  Full slots do not
        # stop the search: an already-present replica can absorb more quota.
        masked = load.clone()
        masked[stuck] = -1
        max_load = int(masked.max().item())
        if max_load <= 0:
            break
        bottleneck_ranks = torch.nonzero(masked == max_load, as_tuple=False).flatten()
        r_star = int(bottleneck_ranks.min().item())
        d_star = int(dom[r_star].item())

        # Exact integer early-stopping check: stop refining domain d_star once
        # its local rank imbalance L_max,d / mean(L_d) < tau (default tau = 1.05).
        imbal_milli = int(cfg.stage2_imbalance_threshold_milli)
        if imbal_milli > 1000:
            dom_mask = dom == d_star
            dom_loads = load[dom_mask]
            dom_sum = int(dom_loads.sum().item())
            dom_max = int(dom_loads.max().item())
            if dom_sum > 0 and 1000 * int(dom_loads.numel()) * dom_max < imbal_milli * dom_sum:
                stuck[dom_mask] = True
                if bool(torch.all(stuck).item()):
                    break
                continue

        # Search every (expert, target) pair.  Existing replicas are free to
        # reuse; a new replica is legal only where a slot remains.  floor(gap/2)
        # prevents a one-token load gap from oscillating between two ranks.
        best = None
        for e in range(E):
            available = int(contrib[e, r_star].item())
            if available <= 0:
                continue
            for target in range(R):
                if int(dom[target].item()) != d_star:
                    continue
                target_load = int(load[target].item())
                if target_load >= max_load:
                    continue
                is_host = int(x[e, target].item()) != 0
                if not is_host and int(slot_used[target].item()) >= n_slot:
                    continue
                desired = min(available, (max_load - target_load) // 2)
                if desired < cfg.u_min:
                    continue
                # Maximise transfer, then prefer the emptier/cheaper target,
                # lower expert id, and lower rank id.
                key = (desired, -target_load, -int(cost[r_star, target].item()), -e, -target)
                if best is None or key > best[0]:
                    best = (key, e, target, desired)

        if best is None:
            stuck[r_star] = True
            if bool(torch.all(stuck).item()):
                break
            continue

        _, e_star, target, desired = best
        moves, delta = _plan_quota_transfer(
            q[:, e_star, r_star],
            q[:, e_star, target],
            desired,
            int(cfg.u_min),
        )
        if delta < cfg.u_min:
            # A quota fragment may straddle the half-gap.  Moving it whole is
            # still strictly monotonic as long as the transfer stays below the
            # full load gap.
            moves, delta = _plan_quota_transfer(
                q[:, e_star, r_star],
                q[:, e_star, target],
                max_load - int(load[target].item()) - 1,
                int(cfg.u_min),
            )
        if delta < cfg.u_min:
            stuck[r_star] = True
            if bool(torch.all(stuck).item()):
                break
            continue

        if int(x[e_star, target].item()) == 0:
            x[e_star, target] = 1
            slot_used[target] += 1

        q[:, e_star, r_star] -= moves
        q[:, e_star, target] += moves
        contrib[e_star, r_star] -= delta
        contrib[e_star, target] += delta
        load[r_star] -= delta
        load[target] += delta

        # Only this destination domain changed; failures in other domains remain
        # valid and need not be reconsidered.
        stuck[dom == d_star] = False

    theta = int(load.max().item()) if R > 0 else 0
    return Plan(x=x, q=q, theta=theta)


def _stage01_placement(loads: Loads, topo: Topology, spec: ProblemSpec, cfg: EPLBConfig):
    """Stage 0 (per-domain demand) + Stage 1 (C6-gated cross-domain admission), shared placement init.

    Args:
        loads: Dynamic load matrix ``Ω``.
        topo: Cluster topology.
        spec: Static problem spec.
        cfg: Solver configuration.

    Returns:
        ``(x, slot_used)`` where ``x`` is int8 ``[E, R]`` placement (mains + Stage 1
        cross-domain replicas) and ``slot_used`` is int64 ``[R]`` instances per rank.
    """
    R = topo.num_ranks
    E = spec.num_experts
    device = loads.device
    dom = topo.domain_of_rank
    main_rank = spec.main_rank
    main_dom = dom[main_rank]
    W = spec.weight_bytes
    s_tok = int(spec.s_tok)
    n_slot = int(spec.n_slot)
    M = topo.num_domains

    Tde = loads.domain_demand(dom, M)
    x = torch.zeros((E, R), dtype=torch.int8, device=device)
    x[torch.arange(E, device=device, dtype=torch.int64), main_rank] = 1
    slot_used = x.sum(dim=0).to(torch.int64)

    if cfg.allow_cross_domain and M > 1:
        rail = topo.rail_of_rank()
        cand_e, cand_d, cand_benefit = [], [], []
        for e in range(E):
            mde = int(main_dom[e].item())
            we = int(W[e].item())
            for d in range(M):
                if d == mde:
                    continue
                t = int(Tde[d, e].item())
                if t == 0:
                    continue
                if we < 2 * t * s_tok:  # C6 gate
                    cand_e.append(e)
                    cand_d.append(d)
                    cand_benefit.append(2 * t * s_tok - we)
        if cand_e:
            ce = torch.tensor(cand_e, dtype=torch.int64, device=device)
            cd = torch.tensor(cand_d, dtype=torch.int64, device=device)
            cb = torch.tensor(cand_benefit, dtype=torch.int64, device=device)
            order = _lexsort_keys(-cb, ce, cd)
            for idx in order.tolist():
                e = int(ce[idx].item())
                d = int(cd[idx].item())
                ranks_d = topo.ranks_in_domain(d)
                if int(x[e, ranks_d].sum().item()) > 0:
                    continue
                free = ranks_d[slot_used[ranks_d] < n_slot]
                if free.numel() == 0:
                    continue
                not_same_rail = (rail[free] != rail[main_rank[e]]).to(torch.int64)
                chosen_order = _lexsort_keys(not_same_rail, slot_used[free], free)
                chosen = int(free[chosen_order[0]].item())
                x[e, chosen] = 1
                slot_used[chosen] += 1

    return x, slot_used


def solve_bisect(
    loads: Loads,
    topo: Topology,
    spec: ProblemSpec,
    cfg: EPLBConfig | None = None,
) -> Plan:
    """``θ``-bisection CPU reference after Stage 0/1.

    This is a different heuristic and is not bit-identical to :func:`solve`.

    Args:
        loads: Dynamic load matrix ``Ω`` (already all-gathered).
        topo: Cluster topology.
        spec: Static problem spec.
        cfg: Solver configuration (uses ``cfg.theta_bisect_iters`` probe budget).

    Returns:
        A :class:`~eplb.plan.Plan` with placement ``x``, routing quota ``q``,
        and maximum rank load ``θ``.
    """
    cfg = cfg or EPLBConfig()
    R = topo.num_ranks
    E = spec.num_experts
    device = loads.device
    dom = topo.domain_of_rank
    cost = topo.cost
    n_slot = int(spec.n_slot)

    if R == 0 or E == 0:
        q = torch.zeros((R, E, R), dtype=torch.int64, device=device)
        return Plan(
            x=torch.zeros((E, R), dtype=torch.int8, device=device),
            q=q,
            theta=0,
        )

    omega = loads.omega
    dom_list = dom.tolist()
    x_cur, su = _stage01_placement(loads, topo, spec, cfg)
    su = su.tolist()

    def _propose(load: list, contrib: torch.Tensor, x: torch.Tensor, target: int) -> list:
        """Propose intra-domain replicas to push every rank's load <= ``target`` (seeded from the exact ``load``).

        Args:
            load: Exact per-rank token load (length ``R``) from the latest route.
            contrib: int64 ``[E, R]`` per-(expert, dst) token contribution from that route.
            x: int8 ``[E, R]`` current placement.
            target: Makespan threshold to drive every rank under.

        Returns:
            List of ``(expert, rank)`` intra-domain replicas to add.
        """
        load = list(load)
        cell = []
        for r in range(R):
            nz = torch.nonzero(contrib[:, r] > 0, as_tuple=False).flatten().tolist()
            cell.append({e: int(contrib[e, r].item()) for e in nz})
        hosts: dict[int, set] = {}
        for r in range(R):
            for e in torch.nonzero(x[:, r] == 1, as_tuple=False).flatten().tolist():
                hosts.setdefault(e, set()).add(r)
        su_local = list(su)
        stuck: set = set()
        added: list = []
        while True:
            cand = [r for r in range(R) if load[r] > target and r not in stuck]
            if not cand:
                return added
            r_star = min(cand, key=lambda r: (-load[r], r))
            d_star = dom_list[r_star]
            ccell = cell[r_star]
            max_c = max(ccell.values()) if ccell else 0
            if max_c == 0:
                stuck.add(r_star)
                continue
            e_star = min(e for e, v in ccell.items() if v == max_c)
            hosts_e = hosts.get(e_star, set())
            elig = [t for t in range(R)
                    if dom_list[t] == d_star and su_local[t] < n_slot and t not in hosts_e]
            if not elig:
                stuck.add(r_star)
                continue
            t = min(elig, key=lambda t: (load[t], int(cost[r_star, t].item()), t))
            # re-waterfill e_star's in-domain(d*) tokens over its d*-instances incl. the new replica
            H = sorted(h for h in hosts_e if dom_list[h] == d_star)
            H.append(t)
            base_vals = [load[h] - cell[h].get(e_star, 0) for h in H]
            pool = sum(cell[h].get(e_star, 0) for h in H)
            base_t = torch.tensor(base_vals, dtype=torch.int64, device=device)
            tie_t = torch.zeros(len(H), dtype=torch.int64, device=device)
            addv = _waterfill(pool, base_t, tie_t, int(cfg.u_min)).tolist()
            for h, a, b in zip(H, addv, base_vals):
                load[h] = b + a
                cell[h][e_star] = a
            hosts.setdefault(e_star, set()).add(t)
            su_local[t] += 1
            added.append((e_star, t))
            stuck = set()  # loads changed; re-evaluate every rank

    # θ-bisection descent: halve the gap to the even-split lower bound.
    lo = (int(omega.sum().item()) + R - 1) // R
    best_x = x_cur.clone()
    best_q, best_load = _update_routing(omega, best_x, cost, dom, int(cfg.u_min))
    best_theta = int(best_load.max().item())
    for _ in range(int(cfg.theta_bisect_iters)):
        q, load = _update_routing(omega, x_cur, cost, dom, int(cfg.u_min))
        theta = int(load.max().item())
        if theta < best_theta:
            best_theta, best_x, best_q = theta, x_cur.clone(), q
        if theta <= lo:
            break
        target = (lo + theta) // 2
        added = _propose(load.tolist(), q.sum(dim=0).to(torch.int64), x_cur, target)
        if not added:
            break
        for (e, t) in added:
            x_cur[e, t] = 1
            su[t] += 1

    return Plan(x=best_x, q=best_q, theta=best_theta)
