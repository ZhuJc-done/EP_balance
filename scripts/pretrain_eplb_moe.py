"""Zero-fork Megatron entrypoint for native timing, EPLB observation, or EPLB application."""

from __future__ import annotations

import os
import sys
import time

import torch

# Megatron 0ff7226f6 imports EventOverlap from deep_ep.utils, while DeepEP
# af9a040 exposes it from deep_ep.utils.event. Populate the compatibility
# export before pretrain_gpt imports Megatron's fused_a2a module.
if "--moe-enable-deepep" in sys.argv:
    try:
        import deep_ep.utils as _deep_ep_utils
        from deep_ep.utils.event import EventOverlap as _EventOverlap

        _deep_ep_utils.EventOverlap = _EventOverlap
    except Exception:
        # Let Megatron's native dispatcher report its normal installation error.
        pass

import pretrain_gpt as pg  # NVIDIA Megatron-LM example script (repo root)
from megatron.core import parallel_state as mpu
from megatron.core.enums import ModelType
from megatron.training import get_args, pretrain

from baseline.training import make_training_plan_solver
from eplb import EPLBConfig, Topology
from eplb.integration import (
    EPLBRebalancer,
    bind_eplb_to_moe_layer,
    bind_native_moe_timing,
    find_moe_layers,
)
from eplb.integration import profiling
from eplb.integration.megatron import build_spec_for_megatron, setup_eplb_observer
from eplb.integration.plan_trace import PlanTraceWriter, rank_local_trace_path

_KEEPALIVE = []  # keep hooks / rebalancers alive for the process lifetime
_PLAN_TRACE_WRITERS = {}


def _expert_param_bytes(args) -> int:
    """Estimate ``|W_e|`` bytes for one expert (gated MLP: w1 + w3 + w2)."""
    dtype_bytes = 2 if (getattr(args, "bf16", False) or getattr(args, "fp16", False)) else 4
    ffn = getattr(args, "moe_ffn_hidden_size", None) or args.ffn_hidden_size
    num_params = 3 * args.hidden_size * ffn
    return int(num_params * dtype_bytes)


def _n_slot(args, ep: int) -> int:
    """Per-rank physical slot budget ``N_slot`` (default 2x mains-per-rank; ``EPLB_N_SLOT`` overrides).

    Every slot beyond the mains this rank must host can carry one extra expert replica, so this is the
    knob that trades balance quality against replica memory and weight-move bandwidth. Sweep it with
    ``EPLB_N_SLOT`` and read the memory cost off the ``peak memory`` line of the EPLB profile summary.
    """
    mains_per_rank = args.num_experts // ep
    override = os.environ.get("EPLB_N_SLOT")
    if not override:
        return max(2, 2 * mains_per_rank)
    n_slot = int(override)
    if n_slot < mains_per_rank:
        raise ValueError(
            f"EPLB_N_SLOT={n_slot} is below the {mains_per_rank} main experts each rank must host "
            f"(num_experts={args.num_experts}, EP={ep})"
        )
    return n_slot


def _eplb_params(args):
    """Common (num_experts, ep, weight_bytes, s_tok, n_slot, gpus_per_node) for the solver."""
    dtype_bytes = 2 if (getattr(args, "bf16", False) or getattr(args, "fp16", False)) else 4
    ep = args.expert_model_parallel_size
    return dict(
        num_experts=args.num_experts,
        ep=ep,
        weight_bytes_each=_expert_param_bytes(args),
        s_tok=args.hidden_size * dtype_bytes,
        n_slot=_n_slot(args, ep),
        gpus_per_node=int(os.environ.get("GPUS_PER_NODE", "8")),
    )


def _plan_solver_from_env():
    """Build one layer-local plan solver from launcher environment variables."""
    return make_training_plan_solver(
        os.environ.get("EPLB_PLAN_SOLVER", "scale"),
        fastermoe_bw_net=float(
            os.environ.get("EPLB_FASTERMOE_BW_NET", 50e9 / 8)
        ),
        fastermoe_bw_mm=float(
            os.environ.get("EPLB_FASTERMOE_BW_MM", 11.5e12)
        ),
        flexmoe_threshold=float(
            os.environ.get("EPLB_FLEXMOE_THRESHOLD", "1.2")
        ),
        deepseek_num_groups=int(
            os.environ.get("EPLB_DEEPSEEK_NUM_GROUPS", "8")
        ),
        lplb_root=os.environ.get("EPLB_LPLB_ROOT") or None,
        lplb_topology=os.environ.get("EPLB_LPLB_TOPOLOGY", "auto"),
    )


def _use_separate_mlp_norm_checkpoint_keys(model) -> None:
    """Match Bridge Qwen checkpoints that store the pre-MLP norm separately.

    Megatron's local layer spec normally aliases this key to the fused
    ``mlp.linear_fc1.layer_norm_*`` layout. Bridge Qwen checkpoints use
    ``pre_mlp_layernorm.*`` instead, even though the tensors are identical.
    """
    if os.environ.get("EPLB_SEPARATE_MLP_NORM_CKPT", "0") != "1":
        return
    for module in model.modules():
        submodules = getattr(module, "submodules_config", None)
        key_map = getattr(submodules, "sharded_state_dict_keys_map", None)
        if key_map is not None:
            key_map.pop("pre_mlp_layernorm.", None)


def model_provider(
    pre_process=True, post_process=True, vp_stage=None, config=None, pg_collection=None
):
    """Build GPT and attach native timing, the EPLB observer, or the EPLB dispatcher."""
    args = get_args()
    rank0 = (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
    if getattr(args, "multi_latent_attention", False) and args.transformer_impl == "local":
        from eplb.integration.local_mla import install_local_mla_attention_compat

        if install_local_mla_attention_compat() and rank0:
            print(
                "[run_real_moe] enabled local MLA attention compatibility "
                "(distinct QK/V head dimensions; Transformer Engine not required)"
            )
    if args.normalization == "RMSNorm" and args.transformer_impl == "local":
        # This Megatron revision picks Apex FusedLayerNorm whenever Apex is
        # importable, but that implementation rejects RMSNorm. Keep Apex
        # available for FusedAdam and select Megatron's torch RMSNorm locally.
        from megatron.core.models import backends
        from megatron.core.models.gpt import gpt_layer_specs
        from megatron.core.transformer.torch_norm import WrappedTorchNorm

        backends.LNImpl = WrappedTorchNorm
        gpt_layer_specs.LNImpl = WrappedTorchNorm

    model = pg.model_provider(
        pg.gpt_builder,
        pre_process,
        post_process,
        vp_stage=vp_stage,
        config=config,
        pg_collection=pg_collection,
    )
    _use_separate_mlp_norm_checkpoint_keys(model)
    mode = os.environ.get("EPLB_MODE", "observe")
    has_moe = bool(getattr(args, "num_experts", None))
    timing_logger = print if (rank0 or profiling.all_ranks()) else None
    native_instrumentation = (
        mode in ("off", "observe") and has_moe and profiling.regions_requested()
    )
    if native_instrumentation:
        bindings = bind_native_moe_timing(model, mode=mode, logger=timing_logger)
        _KEEPALIVE.append(bindings)

    if mode == "off" or not has_moe:
        return model

    p = _eplb_params(args)
    if mode == "observe":
        # Optional: dump the real routing trace (rank 0 only) for offline baseline replay.
        trace_out = os.environ.get("EPLB_TRACE_OUT") if rank0 else None
        hook, handles = setup_eplb_observer(
            model, num_experts=p["num_experts"], weight_bytes_each=p["weight_bytes_each"],
            s_tok=p["s_tok"], n_slot=p["n_slot"], gpus_per_node=p["gpus_per_node"],
            logger=timing_logger,
            trace_out=trace_out,
            trace_max=int(os.environ.get("EPLB_TRACE_MAX") or 0),
            trace_every=int(os.environ.get("EPLB_TRACE_EVERY") or 25),
            native_timing=native_instrumentation,
        )
        if trace_out:
            print(f"[run_real_moe] dumping routing trace to {trace_out}")
        _KEEPALIVE.append((hook, handles))
    elif mode == "apply":
        ep_group = mpu.get_expert_model_parallel_group()
        ep_size = mpu.get_expert_model_parallel_world_size()
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else next(model.parameters()).device
        )
        gpn = p["gpus_per_node"] if ep_size % p["gpus_per_node"] == 0 else ep_size
        flat_topo = os.environ.get("EPLB_FLAT_TOPO", "0").strip().lower() in (
            "1", "true", "yes", "on",
        )
        if flat_topo:
            topo = Topology.from_nvlink_rdma(1, ep_size, 1, 1, device=device)
        else:
            topo = Topology.from_nvlink_rdma(ep_size // gpn, gpn, 1, 8, device=device)
        allow_cross_domain = os.environ.get("EPLB_ALLOW_CROSS_DOMAIN", "1").strip().lower() not in (
            "0", "false", "no", "off",
        )
        max_stage2_iters = int(os.environ.get("EPLB_MAX_STAGE2_ITERS", "64"))
        stage2_imbal_milli = int(os.environ.get("EPLB_STAGE2_IMBAL_MILLI", "1050"))
        eplb_cfg = EPLBConfig(
            allow_cross_domain=allow_cross_domain,
            max_fast_stage2_iters=max_stage2_iters,
            stage2_imbalance_threshold_milli=stage2_imbal_milli,
        )
        solver_name = os.environ.get("EPLB_PLAN_SOLVER", "scale")
        if rank0 and (flat_topo or not allow_cross_domain or max_stage2_iters != 64):
            print(
                f"[run_real_moe] EPLB ablation overrides: flat_topo={flat_topo} "
                f"allow_cross_domain={allow_cross_domain} "
                f"max_fast_stage2_iters={max_stage2_iters} "
                f"solver_backend={os.environ.get('EPLB_SOLVER_BACKEND', 'gpu')}",
                flush=True,
            )
        spec = build_spec_for_megatron(
            p["num_experts"],
            ep_size,
            p["weight_bytes_each"],
            p["s_tok"],
            p["n_slot"],
            device,
        )
        trace_writer = None
        trace_out = os.environ.get("EPLB_TRACE_OUT")
        ep_rank = (
            torch.distributed.get_rank(ep_group)
            if torch.distributed.is_initialized()
            else 0
        )
        if trace_out and ep_rank == 0:
            global_rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_initialized()
                else 0
            )
            world_size = (
                torch.distributed.get_world_size()
                if torch.distributed.is_initialized()
                else ep_size
            )
            num_writers = max(1, world_size // ep_size)
            trace_path = rank_local_trace_path(
                trace_out, global_rank, num_writers
            )
            trace_writer = _PLAN_TRACE_WRITERS.get(trace_path)
            if trace_writer is None:
                trace_writer = PlanTraceWriter(
                    trace_path,
                    topo,
                    spec,
                    solver=solver_name,
                    global_rank=global_rank,
                    pipeline_rank=mpu.get_pipeline_model_parallel_rank(),
                    max_samples=int(os.environ.get("EPLB_TRACE_MAX") or 0),
                    flush_every=int(os.environ.get("EPLB_TRACE_EVERY") or 25),
                )
                _PLAN_TRACE_WRITERS[trace_path] = trace_writer
                print(
                    "[run_real_moe] dumping applied routing plans "
                    f"(omega+x+q) to {trace_path}; diagnostic D2H sync is enabled"
                )
                _KEEPALIVE.append(trace_writer)
        if rank0:
            print(f"[run_real_moe] EPLB plan solver: {solver_name}")
        for local_layer_id, moe in enumerate(find_moe_layers(model)):
            layer_number = getattr(moe, "layer_number", None)
            layer_id = (
                int(layer_number) - 1
                if layer_number is not None and int(layer_number) > 0
                else local_layer_id
            )
            # ring_size=0: this path's backward is pure autograd, so a retained Ω ring
            # would be device memory (R*E int64 per layer per micro-batch) nothing ever reads.
            reb = EPLBRebalancer(
                topo,
                spec,
                eplb_cfg,
                plan_solver=_plan_solver_from_env(),
                plan_observer=trace_writer.append if trace_writer else None,
                ring_size=0,
            )
            bind_eplb_to_moe_layer(moe, reb, ep_group, layer_id)
            _KEEPALIVE.append(reb)
    else:
        raise ValueError(f"unknown EPLB_MODE={mode!r} (expected observe|apply|off)")
    return model


def _log_peak_memory_summary() -> None:
    """Zero-runtime-overhead end-of-run peak GPU memory & GIN symmetric window summary."""
    if not torch.cuda.is_available():
        return
    try:
        from eplb.integration.eplb_manager import _GIN_REPLICATORS

        home_b = slot_b = scratch_b = 0
        for rep in _GIN_REPLICATORS.values():
            hb, sb, scb = rep.sym_mem_breakdown()
            home_b += hb
            slot_b += sb
            scratch_b += scb
        gin_total_b = home_b + slot_b + scratch_b
    except Exception:
        home_b = slot_b = scratch_b = gin_total_b = 0

    max_alloc_b = int(torch.cuda.max_memory_allocated())
    max_res_b = int(torch.cuda.max_memory_reserved())
    free_b, total_b = torch.cuda.mem_get_info()
    cuda_used_b = int(total_b - free_b)

    stats = torch.tensor(
        [max_alloc_b, max_res_b, cuda_used_b, gin_total_b, home_b, slot_b, scratch_b],
        dtype=torch.int64,
        device=torch.device("cuda", torch.cuda.current_device()),
    )
    rank0 = True
    if torch.distributed.is_initialized():
        rank0 = torch.distributed.get_rank() == 0
        try:
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.MAX)
        except Exception:
            pass
    if rank0:
        gib = float(1024 ** 3)
        mib = float(1024 ** 2)
        s = [int(v) for v in stats.cpu().tolist()]
        print(
            f"[eplb-mem] max_alloc_gib={s[0]/gib:.3f} "
            f"max_reserved_gib={s[1]/gib:.3f} "
            f"cuda_used_gib={s[2]/gib:.3f} "
            f"gin_sym_gib={s[3]/gib:.3f} "
            f"gin_home_mib={s[4]/mib:.2f} "
            f"gin_slot_mib={s[5]/mib:.2f} "
            f"gin_scratch_mib={s[6]/mib:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    pg.set_startup_timestamps(program_start=time.time(), main_entry=time.time())

    # Temporary for transition to core datasets (matches pretrain_gpt.py).
    setattr(pg.train_valid_test_datasets_provider, "is_distributed", True)

    # Optionally enable inprocess restart (no-op unless configured).
    pretrain_fn, store = pg.inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)

    args = pg.parse_and_validate_args(
        extra_args_provider=pg.add_modelopt_args if pg.has_nvidia_modelopt else None,
        args_defaults={"tokenizer_type": "NullTokenizer"},
    )
    model_cfg = pg.gpt_config_from_args(args)
    full_config = pg.pretrain_cfg_container_from_args(args, model_cfg)

    try:
        pretrain_fn(
            full_config,
            pg.train_valid_test_datasets_provider,
            model_provider,
            ModelType.encoder_or_decoder,
            pg.forward_step,
            store=store,
            get_embedding_ranks=pg.get_embedding_ranks,
        )
    finally:
        _log_peak_memory_summary()
