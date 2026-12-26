#!/usr/bin/env python3
"""Real H800 GPU CUDA vs C++ (-O3) CPU solver scaling & pipelined stream-gap benchmark.

Writes:
  - <out_dir>/ablation_solver_scaling_gpu_vs_cpu.csv
  - <out_dir>/ablation_solver_stream_gap.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from baseline.deepseek_eplb import rebalance_experts
from baseline.fastermoe import ShadowCostModel, select_shadow_experts
from baseline.flexmoe import FlexMoECostModel, flexmoe_schedule
from eplb import EPLBConfig, Loads, ProblemSpec, Topology, solve
from eplb.cpu_cpp_solve import get_cpp_cpu_lib
from sim.workload import make_loads


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    num_ranks: int
    num_domains: int
    gpus_per_node: int
    num_experts: int
    topk: int
    extra_slots: int
    s_tok: int
    weight_bytes: int

    @property
    def physical_slots(self) -> int:
        return self.num_experts // self.num_ranks + self.extra_slots


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec("qwen3_5L", "Qwen3-30B-A3B", 32, 4, 8, 128, 8, 2, 2048 * 2, 3 * 2048 * 768 * 2),
    ModelSpec("glm45_air_5moe", "GLM-4.5-Air", 16, 2, 8, 128, 8, 2, 4096 * 2, 3 * 4096 * 1408 * 2),
    ModelSpec("deepseek_v2", "DeepSeek-V2", 16, 2, 8, 160, 6, 2, 5120 * 2, 3 * 5120 * 1536 * 2),
)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def benchmark_stream_gap(cpp_lib, warmup: int = 10, iters: int = 40) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cfg = EPLBConfig()
    A = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)

    for m in MODELS:
        loads_cpu = make_loads(
            m.num_ranks, m.num_experts, 4096, top_k=m.topk,
            skew=1.5, hotspot_ranks=0.25, seed=0, device="cpu",
        )
        omega_gpu = loads_cpu.omega.to("cuda").contiguous()
        loads_gpu = Loads(omega_gpu)
        topo_gpu = Topology.from_nvlink_rdma(m.num_domains, m.gpus_per_node, 1, 8, device="cuda")
        spec_gpu = ProblemSpec.uniform_main_placement(
            m.num_experts, m.num_ranks, m.weight_bytes, m.s_tok, m.physical_slots, device="cuda"
        )
        topo_cpu = Topology.from_nvlink_rdma(m.num_domains, m.gpus_per_node, 1, 8, device="cpu")
        spec_cpu = ProblemSpec.uniform_main_placement(
            m.num_experts, m.num_ranks, m.weight_bytes, m.s_tok, m.physical_slots, device="cpu"
        )
        dom_np = np.ascontiguousarray(topo_cpu.domain_of_rank.numpy())
        cost_np = np.ascontiguousarray(topo_cpu.cost.numpy())
        main_rank = spec_cpu.main_rank
        mr_np = np.ascontiguousarray(main_rank.numpy())
        rail_np = np.ascontiguousarray(topo_cpu.rail_of_rank().numpy())
        wb_np = np.full(m.num_experts, m.weight_bytes, dtype=np.int64)
        x_np = np.zeros((m.num_experts, m.num_ranks), dtype=np.int8)
        q_np = np.zeros((m.num_ranks, m.num_experts, m.num_ranks), dtype=np.int64)
        wb_f64 = torch.full((m.num_experts,), float(m.weight_bytes), dtype=torch.float64)
        num_phys = m.num_experts + m.num_ranks * m.extra_slots

        for _ in range(10):
            solve(loads_gpu, topo_gpu, spec_gpu, cfg, validate=False)
        torch.cuda.synchronize()

        modes = [
            ("gpu_native_cuda", "Scale-EPLB (GPU CUDA)", iters),
            ("host_cpu_cpp", "Host CPU (C++ -O3) + Sync", iters),
            ("cpu_fastermoe", "FasterMoE (CPU + Sync)", iters),
            ("cpu_flexmoe", "FlexMoE (CPU + Sync)", iters),
            ("cpu_deepseek_eplb", "DeepSeek-EPLB (CPU + Sync)", iters),
            ("host_cpu_python", "Host CPU (Python) + Sync", 8),
        ]

        for skey, slabel, n_it in modes:
            gaps, sync_l, solve_l, ret_l = [], [], [], []
            w_cnt = min(warmup, 3 if skey == "host_cpu_python" else warmup)
            for it in range(w_cnt + n_it):
                torch.cuda.synchronize()
                ev_pre = torch.cuda.Event(enable_timing=True)
                ev_post = torch.cuda.Event(enable_timing=True)
                for _ in range(5):
                    _ = torch.matmul(A, B)
                ev_pre.record()

                if skey == "gpu_native_cuda":
                    _p = solve(loads_gpu, topo_gpu, spec_gpu, cfg, validate=False)
                    ev_post.record()
                    for _ in range(3):
                        _ = torch.matmul(A, B)
                    torch.cuda.synchronize()
                    if it >= w_cnt:
                        g = ev_pre.elapsed_time(ev_post)
                        gaps.append(g)
                        sync_l.append(0.0)
                        solve_l.append(g)
                        ret_l.append(0.0)
                else:
                    om_h = omega_gpu.to("cpu", non_blocking=False)
                    t1 = time.perf_counter()
                    if skey == "host_cpu_cpp":
                        cpp_lib.cpu_fast_solve(
                            om_h.numpy().ctypes.data, dom_np.ctypes.data, cost_np.ctypes.data,
                            mr_np.ctypes.data, rail_np.ctypes.data, wb_np.ctypes.data,
                            x_np.ctypes.data, q_np.ctypes.data,
                            m.num_ranks, m.num_experts, m.num_domains,
                            m.s_tok, m.physical_slots, cfg.max_fast_stage2_iters, 1,
                        )
                    elif skey == "cpu_fastermoe":
                        select_shadow_experts(
                            om_h, main_rank, wb_f64, m.s_tok, m.num_ranks,
                            ShadowCostModel(), m.extra_slots,
                        )
                    elif skey == "cpu_flexmoe":
                        flexmoe_schedule(om_h, wb_f64, m.num_ranks, m.extra_slots, FlexMoECostModel())
                    elif skey == "cpu_deepseek_eplb":
                        rebalance_experts(
                            om_h.sum(dim=0).unsqueeze(0).float(), num_phys,
                            m.num_domains, m.num_domains, m.num_ranks,
                        )
                    elif skey == "host_cpu_python":
                        solve(Loads(om_h), topo_cpu, spec_cpu, cfg, validate=False)
                    t2 = time.perf_counter()
                    _xd = torch.from_numpy(x_np).to("cuda", non_blocking=False)
                    _qd = torch.from_numpy(q_np).to("cuda", non_blocking=False)
                    ev_post.record()
                    t3 = time.perf_counter()
                    for _ in range(3):
                        _ = torch.matmul(A, B)
                    torch.cuda.synchronize()
                    if it >= w_cnt:
                        g = ev_pre.elapsed_time(ev_post)
                        t_cpu = (t2 - t1) * 1e3
                        t_ret = (t3 - t2) * 1e3
                        gaps.append(g)
                        sync_l.append(max(0.0, g - t_cpu - t_ret))
                        solve_l.append(t_cpu)
                        ret_l.append(t_ret)

            rows.append({
                "model": m.key,
                "model_label": m.label,
                "R": m.num_ranks,
                "E": m.num_experts,
                "solver_kind": skey,
                "solver_label": slabel,
                "exposed_gap_ms": float(np.median(gaps)),
                "exposed_gap_p95_ms": float(np.percentile(gaps, 95)),
                "t_sync_exposed_ms": float(np.median(sync_l)),
                "t_solve_ms": float(np.median(solve_l)),
                "t_return_ms": float(np.median(ret_l)),
            })
            print(
                f"[stream_gap] {m.label} | {slabel}: median={np.median(gaps):.3f} ms "
                f"(solve={np.median(solve_l):.3f} ms)",
                flush=True,
            )
    return rows


def benchmark_scaling(cpp_lib) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cfg = EPLBConfig()
    A = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)
    B = torch.randn((4096, 4096), device="cuda", dtype=torch.bfloat16)

    sweeps = (
        [("rank", n, 8, 640) for n in (1, 2, 4, 8, 16)]
        + [("expert", 4, 8, E) for E in (64, 128, 256, 512, 640, 1024)]
    )
    for sweep_name, nodes, gpus, E in sweeps:
        R = nodes * gpus
        n_slot = E // R + 2
        loads_cpu = make_loads(
            R, E, 4096, top_k=8, skew=1.5, hotspot_ranks=0.25, seed=0, device="cpu"
        )
        loads_gpu = Loads(loads_cpu.omega.to("cuda").contiguous())
        topo_gpu = Topology.from_nvlink_rdma(nodes, gpus, 1, 8, device="cuda")
        spec_gpu = ProblemSpec.uniform_main_placement(
            E, R, 9 * 1024 * 1024, 4096, n_slot, device="cuda"
        )
        topo_cpu = Topology.from_nvlink_rdma(nodes, gpus, 1, 8, device="cpu")

        for _ in range(10):
            solve(loads_gpu, topo_gpu, spec_gpu, cfg, validate=False)
        torch.cuda.synchronize()

        gpu_gaps = []
        for _ in range(40):
            torch.cuda.synchronize()
            ev_pre = torch.cuda.Event(enable_timing=True)
            ev_post = torch.cuda.Event(enable_timing=True)
            for _ in range(4):
                _ = torch.matmul(A, B)
            ev_pre.record()
            solve(loads_gpu, topo_gpu, spec_gpu, cfg, validate=False)
            ev_post.record()
            torch.cuda.synchronize()
            gpu_gaps.append(ev_pre.elapsed_time(ev_post))

        dom_np = np.ascontiguousarray(topo_cpu.domain_of_rank.numpy())
        cost_np = np.ascontiguousarray(topo_cpu.cost.numpy())
        mr_np = np.ascontiguousarray(np.arange(E, dtype=np.int64) % R)
        rail_np = np.ascontiguousarray(topo_cpu.rail_of_rank().numpy())
        wb_np = np.full(E, 9 * 1024 * 1024, dtype=np.int64)
        x_np = np.zeros((E, R), dtype=np.int8)
        q_np = np.zeros((R, E, R), dtype=np.int64)
        cpu_gaps, cpu_solves, cpu_xfers = [], [], []
        for it in range(5 + 25):
            torch.cuda.synchronize()
            ev_pre = torch.cuda.Event(enable_timing=True)
            ev_post = torch.cuda.Event(enable_timing=True)
            for _ in range(4):
                _ = torch.matmul(A, B)
            ev_pre.record()
            om_h = loads_gpu.omega.to("cpu", non_blocking=False)
            t1 = time.perf_counter()
            cpp_lib.cpu_fast_solve(
                om_h.numpy().ctypes.data, dom_np.ctypes.data, cost_np.ctypes.data,
                mr_np.ctypes.data, rail_np.ctypes.data, wb_np.ctypes.data,
                x_np.ctypes.data, q_np.ctypes.data, R, E, nodes, 4096, n_slot, 64, 1,
            )
            t2 = time.perf_counter()
            _xd = torch.from_numpy(x_np).to("cuda", non_blocking=False)
            _qd = torch.from_numpy(q_np).to("cuda", non_blocking=False)
            ev_post.record()
            torch.cuda.synchronize()
            if it >= 5:
                g = ev_pre.elapsed_time(ev_post)
                cs = (t2 - t1) * 1e3
                cpu_gaps.append(g)
                cpu_solves.append(cs)
                cpu_xfers.append(max(0.0, g - cs))

        g_med = float(np.median(gpu_gaps))
        c_med = float(np.median(cpu_gaps))
        row = {
            "sweep": sweep_name,
            "ranks": R,
            "domains": nodes,
            "experts": E,
            "gpu_cuda_exposed_ms": g_med,
            "gpu_cuda_p95_ms": float(np.percentile(gpu_gaps, 95)),
            "cpu_cpp_exposed_ms": c_med,
            "cpu_cpp_p95_ms": float(np.percentile(cpu_gaps, 95)),
            "cpu_cpp_solve_only_ms": float(np.median(cpu_solves)),
            "cpu_cpp_sync_xfer_ms": float(np.median(cpu_xfers)),
            "q_tensor_mib": float(R * E * R * 8 / (1024 ** 2)),
            "speedup_gpu_over_cpu_cpp": c_med / max(g_med, 1e-6),
        }
        rows.append(row)
        print(
            f"[scaling] {sweep_name:6s} R={R:3d} E={E:4d}: GPU={g_med:.3f} ms vs "
            f"CPU(-O3)={c_med:.3f} ms (solve={row['cpu_cpp_solve_only_ms']:.3f} ms, "
            f"speedup={row['speedup_gpu_over_cpu_cpp']:.2f}x)",
            flush=True,
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    print(f"[h800-solver-bench] device={torch.cuda.get_device_name(0)}", flush=True)
    cpp_lib = get_cpp_cpu_lib()
    gap_rows = benchmark_stream_gap(cpp_lib)
    write_csv(args.out_dir / "ablation_solver_stream_gap.csv", gap_rows)
    scale_rows = benchmark_scaling(cpp_lib)
    write_csv(args.out_dir / "ablation_solver_scaling_gpu_vs_cpu.csv", scale_rows)
    print(f"[h800-solver-bench] wrote CSVs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
