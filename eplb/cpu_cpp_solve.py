"""Compiled C++ (-O3) host CPU reference solver for E2E GPU-vs-CPU solver ablation."""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .plan import Plan

_CPP_LIB: ctypes.CDLL | None = None

_CPP_SOLVER_SRC = r"""
#include <cstdint>
#include <vector>
#include <algorithm>
#include <limits>
#include <tuple>

extern "C" int64_t cpu_fast_solve(
    const int64_t* omega,
    const int64_t* dom,
    const int64_t* cost,
    const int64_t* main_rank,
    const int64_t* rail,
    const int64_t* weight_bytes,
    int8_t* x,
    int64_t* q,
    int R, int E, int M,
    int64_t s_tok, int64_t n_slot, int max_stage2_iters,
    int allow_cross_domain) {

    std::fill(x, x + (size_t)E * R, (int8_t)0);
    std::fill(q, q + (size_t)R * E * R, (int64_t)0);
    std::vector<int64_t> slot_used(R, 0);
    for (int e = 0; e < E; ++e) {
        int mr = (int)main_rank[e];
        x[(size_t)e * R + mr] = 1;
        slot_used[mr] += 1;
    }

    if (allow_cross_domain && M > 1) {
        std::vector<int64_t> Tde((size_t)M * E, 0);
        for (int s = 0; s < R; ++s) {
            int d = (int)dom[s];
            for (int e = 0; e < E; ++e) Tde[(size_t)d * E + e] += omega[(size_t)s * E + e];
        }

        std::vector<std::tuple<int64_t, int, int>> cands;
        cands.reserve((size_t)M * E);
        for (int e = 0; e < E; ++e) {
            int mde = (int)dom[main_rank[e]];
            int64_t we = weight_bytes[e];
            for (int d = 0; d < M; ++d) {
                if (d == mde) continue;
                int64_t t = Tde[(size_t)d * E + e];
                if (t > 0 && we < 2 * t * s_tok) cands.emplace_back(-(2 * t * s_tok - we), e, d);
            }
        }
        std::sort(cands.begin(), cands.end());
        for (const auto& c : cands) {
            int e = std::get<1>(c), d = std::get<2>(c);
            bool present = false;
            int best_r = -1, best_sr = -1;
            int64_t best_used = std::numeric_limits<int64_t>::max();
            int64_t target_rail = rail[main_rank[e]];
            for (int r = 0; r < R; ++r) {
                if (dom[r] != d) continue;
                if (x[(size_t)e * R + r] != 0) { present = true; break; }
                if (slot_used[r] < n_slot) {
                    int sr = (rail[r] == target_rail) ? 1 : 0;
                    if (best_r < 0 || sr > best_sr ||
                        (sr == best_sr && (slot_used[r] < best_used ||
                        (slot_used[r] == best_used && r < best_r)))) {
                        best_r = r; best_sr = sr; best_used = slot_used[r];
                    }
                }
            }
            if (!present && best_r >= 0) { x[(size_t)e * R + best_r] = 1; slot_used[best_r] += 1; }
        }
    }

    std::vector<int64_t> contrib((size_t)E * R, 0), load(R, 0);
    std::vector<int> active_ranks; active_ranks.reserve(R);
    for (int s = 0; s < R; ++s) {
        int ds = (int)dom[s];
        for (int e = 0; e < E; ++e) {
            int64_t need = omega[(size_t)s * E + e];
            if (need <= 0) continue;
            active_ranks.clear();
            bool has_local = false;
            for (int r = 0; r < R; ++r) {
                if (x[(size_t)e * R + r] != 0 && dom[r] == ds) { has_local = true; break; }
            }
            for (int r = 0; r < R; ++r) {
                if (x[(size_t)e * R + r] != 0 && (!has_local || dom[r] == ds)) active_ranks.push_back(r);
            }
            int k = (int)active_ranks.size();
            if (k == 0) continue;
            int64_t base = need / k, rem = need % k;
            for (int i = 0; i < k; ++i) {
                int dst = active_ranks[i];
                int64_t add = base + (i < rem ? 1 : 0);
                q[((size_t)s * E + e) * R + dst] = add;
                contrib[(size_t)e * R + dst] += add;
                load[dst] += add;
            }
        }
    }

    for (int d = 0; d < M && max_stage2_iters > 0; ++d) {
        std::vector<int> dranks;
        int64_t dom_sum = 0;
        for (int r = 0; r < R; ++r) {
            if (dom[r] == d) {
                dranks.push_back(r);
                dom_sum += load[r];
            }
        }
        std::vector<uint8_t> stuck(dranks.size(), 0);
        for (int it = 0; it < max_stage2_iters; ++it) {
            int bi = -1, br = -1; int64_t bl = -1, dom_max = 0;
            for (size_t i = 0; i < dranks.size(); ++i) {
                int r = dranks[i];
                if (load[r] > dom_max) dom_max = load[r];
                if (stuck[i]) continue;
                if (load[r] > bl || (load[r] == bl && r < br)) { bi = (int)i; br = r; bl = load[r]; }
            }
            if (dom_sum > 0 && 1000 * (int64_t)dranks.size() * dom_max < 1050 * dom_sum) break;
            if (br < 0 || bl <= 0) break;
            int64_t best_delta = 0, best_tload = 0, best_cost = 0;
            int best_e = -1, best_t = -1;
            for (int e = 0; e < E; ++e) {
                int64_t avail = contrib[(size_t)e * R + br];
                if (avail <= 0) continue;
                for (int t : dranks) {
                    if (t == br || load[t] >= bl) continue;
                    bool is_host = x[(size_t)e * R + t] != 0;
                    if (!is_host && slot_used[t] >= n_slot) continue;
                    int64_t delta = std::min(avail, (bl - load[t]) / 2);
                    if (delta <= 0) continue;
                    int64_t c = cost[(size_t)br * R + t];
                    bool better = (best_e < 0) || (delta > best_delta) ||
                        (delta == best_delta && (load[t] < best_tload ||
                        (load[t] == best_tload && (c < best_cost ||
                        (c == best_cost && (e < best_e || (e == best_e && t < best_t)))))));
                    if (better) { best_delta = delta; best_tload = load[t]; best_cost = c; best_e = e; best_t = t; }
                }
            }
            if (best_e < 0) { stuck[bi] = 1; continue; }
            if (x[(size_t)best_e * R + best_t] == 0) { x[(size_t)best_e * R + best_t] = 1; slot_used[best_t] += 1; }
            int64_t rem = best_delta;
            for (int s = 0; s < R && rem > 0; ++s) {
                int64_t& qf = q[((size_t)s * E + best_e) * R + br];
                int64_t mv = std::min(qf, rem);
                if (mv > 0) { qf -= mv; q[((size_t)s * E + best_e) * R + best_t] += mv; rem -= mv; }
            }
            contrib[(size_t)best_e * R + br] -= best_delta;
            contrib[(size_t)best_e * R + best_t] += best_delta;
            load[br] -= best_delta; load[best_t] += best_delta;
            std::fill(stuck.begin(), stuck.end(), 0);
        }
    }
    int64_t theta = 0;
    for (int r = 0; r < R; ++r) theta = std::max(theta, load[r]);
    return theta;
}
"""


def get_cpp_cpu_lib() -> ctypes.CDLL:
    """Compile (once per process) and return the C++ (-O3) host CPU solver library."""
    global _CPP_LIB
    if _CPP_LIB is not None:
        return _CPP_LIB
    td = tempfile.mkdtemp(prefix=f"eplb_cpp_{os.getpid()}_")
    cpp = Path(td) / "cpu_solver.cpp"
    so = Path(td) / "cpu_solver.so"
    cpp.write_text(_CPP_SOLVER_SRC)
    subprocess.run(
        ["g++", "-O3", "-march=native", "-shared", "-fPIC", str(cpp), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    lib.cpu_fast_solve.restype = ctypes.c_int64
    lib.cpu_fast_solve.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int,
        ctypes.c_int,
    ]
    _CPP_LIB = lib
    return lib


def solve_cpu_cpp(loads, topo, spec, cfg) -> Plan:
    """Host-CPU solve via compiled C++ (-O3): forces real D2H omega sync + H2D plan copy."""
    lib = get_cpp_cpu_lib()
    orig_device = loads.device
    R = int(topo.num_ranks)
    E = int(spec.num_experts)
    M = int(topo.sync_free_num_domains)

    # Synchronous D2H copy of omega (the exact stream-draining penalty of any host CPU solver)
    omega_np = np.ascontiguousarray(loads.omega.detach().to("cpu", dtype=torch.int64).numpy())
    dom_np = np.ascontiguousarray(topo.domain_of_rank.detach().to("cpu", dtype=torch.int64).numpy())
    cost_np = np.ascontiguousarray(topo.cost.detach().to("cpu", dtype=torch.int64).numpy())
    mr_np = np.ascontiguousarray(spec.main_rank.detach().to("cpu", dtype=torch.int64).numpy())
    rail_np = np.ascontiguousarray(topo.rail_of_rank().detach().to("cpu", dtype=torch.int64).numpy())
    wb_np = np.ascontiguousarray(spec.weight_bytes.detach().to("cpu", dtype=torch.int64).numpy())

    x_np = np.empty((E, R), dtype=np.int8)
    q_np = np.empty((R, E, R), dtype=np.int64)
    theta = int(
        lib.cpu_fast_solve(
            omega_np.ctypes.data,
            dom_np.ctypes.data,
            cost_np.ctypes.data,
            mr_np.ctypes.data,
            rail_np.ctypes.data,
            wb_np.ctypes.data,
            x_np.ctypes.data,
            q_np.ctypes.data,
            R,
            E,
            M,
            int(spec.s_tok),
            int(spec.n_slot),
            min(int(cfg.max_stage2_iters), int(cfg.max_fast_stage2_iters)),
            1 if bool(cfg.allow_cross_domain) else 0,
        )
    )
    x = torch.from_numpy(x_np).to(device=orig_device, dtype=torch.int8).contiguous()
    q = torch.from_numpy(q_np).to(device=orig_device, dtype=torch.int64).contiguous()
    theta_t = torch.tensor(theta, dtype=torch.int64, device=orig_device)
    return Plan(x=x, q=q, theta=theta_t)
