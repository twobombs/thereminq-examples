"""Gauge-Fixed Mean-Field Ghost Loom engine for dense FC LR-QAOA on PyQrack.

Strictly ASCII-only module. NEVER imports ``pyqrack`` at module import time:
all PyQrack calls go through lazy ``_import_pyqrack()`` inside execution functions
so coordinators stay free of native library state until pre-import QRACK_* env vars
are configured.

Implements:
  - Mode 1 (``fc_loom_fwd``): circuit-faithful forward layer-synchronous loom.
  - Mode 2 (``fc_loom_sc``):  self-consistent iterative loom with exponential
                              under-relaxation (alpha=0.7, adaptive halving to >= 0.2),
                              T_max=8, convergence threshold 1e-4.
  - ``run_monolithic_exact``: exact N-qubit QrackSimulator reference (15Q-20Q).
  - Connected correlator residual ``chi_seam`` across E_loom.
"""

from __future__ import annotations

import inspect
import math
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import networkx as nx
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
NATIVE_LRQAOA_DIR = MODULE_DIR.parent / "lr-qaoa"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
if str(NATIVE_LRQAOA_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_LRQAOA_DIR))

import lrqaoa_io as _io  # noqa: E402
from fc_partition import FCPartition, canonical_edge, reconstruct_bitstrings  # noqa: E402


def _import_pyqrack() -> Any:
    import pyqrack  # noqa: PLC0415

    return pyqrack


def current_peak_rss_mb() -> float:
    """Return process high-water RSS in MiB (Linux ru_maxrss is KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(ru) / 1024.0, 2)


def _filter_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _resolve_is_opencl(is_opencl: bool | None) -> bool:
    if is_opencl is not None:
        return bool(is_opencl)
    if os.environ.get("LRQAOA_FC_USE_CPU", "0") == "1":
        return False
    dev = os.environ.get("QRACK_OCL_DEFAULT_DEVICE")
    if dev is not None and str(dev).strip() == "-1":
        return False
    return True


def make_patch_simulator(
    qubit_count: int = -1,
    clone_sid: int = -1,
    is_opencl: bool | None = None,
    is_schmidt_decompose: bool = True,
    is_stabilizer_hybrid: bool = False,
    is_tensor_network: bool = False,
    is_cpu_gpu_hybrid: bool = True,
    is_binary_decision_tree: bool = False,
    is_paged: bool = True,
) -> Any:
    """Instantiate QrackSimulator across v1.x camelCase and v2.x snake_case APIs.

    Disables QTensorNetwork on v2.x via ``init_count_type`` so small LR-QAOA
    angles are never silently pruned.
    """
    pq = _import_pyqrack()
    sim_cls = pq.QrackSimulator
    params = inspect.signature(sim_cls.__init__).parameters
    use_gpu = _resolve_is_opencl(is_opencl)

    if "qubitCount" in params:
        kw: dict[str, Any] = {
            "isOpenCL": use_gpu,
            "isGpu": use_gpu,
            "isSchmidtDecompose": bool(is_schmidt_decompose),
            "isStabilizerHybrid": bool(is_stabilizer_hybrid),
            "isTensorNetwork": bool(is_tensor_network),
            "isCpuGpuHybrid": bool(is_cpu_gpu_hybrid),
            "isBinaryDecisionTree": bool(is_binary_decision_tree),
        }
        if clone_sid > -1:
            kw["cloneSid"] = int(clone_sid)
        else:
            kw["qubitCount"] = int(qubit_count)
        return sim_cls(**_filter_kwargs(sim_cls.__init__, kw))

    if not is_tensor_network and clone_sid < 0:
        from pyqrack.qrack_system import Qrack  # noqa: PLC0415

        sim = sim_cls.__new__(sim_cls)
        sim.is_pure_stabilizer = False
        sim.sid = Qrack.qrack_lib.init_count_type(
            int(qubit_count),
            False,  # is_tensor_network OFF
            False,  # is_schmidt_decompose_multi
            bool(is_schmidt_decompose),
            bool(is_stabilizer_hybrid),
            bool(is_binary_decision_tree),
            bool(is_paged),
            False,  # is_noisy
            bool(is_cpu_gpu_hybrid),
            bool(use_gpu),
            bool(os.environ.get("PYQRACK_HOST_POINTER_DEFAULT_ON")),
            False,  # is_sparse
        )
        sim._throw_if_error()
        return sim

    kw = {
        "is_gpu": use_gpu,
        "is_stabilizer_hybrid": bool(is_stabilizer_hybrid),
        "is_binary_decision_tree": bool(is_binary_decision_tree),
    }
    if clone_sid > -1:
        kw["clone_sid"] = int(clone_sid)
    else:
        kw["qubit_count"] = int(qubit_count)
    return sim_cls(**_filter_kwargs(sim_cls.__init__, kw))


def apply_rzz(sim: Any, u: int, v: int, theta: float, pauli_z: Any) -> None:
    """Apply exp(-i (theta/2) Z_u Z_v) via native phase_parity or CNOT-RZ-CNOT."""
    if hasattr(sim, "phase_parity"):
        sim.phase_parity(float(theta), [int(u), int(v)])
        return
    sim.mcx([int(u)], int(v))
    sim.r(pauli_z, float(theta), int(v))
    sim.mcx([int(u)], int(v))


def exact_zz_expectation(sim: Any, u: int, v: int) -> float:
    """Return exact two-qubit correlator <Z_u Z_v> without shot noise."""
    iu, iv = int(u), int(v)
    if hasattr(sim, "prob_perm"):
        p00 = float(sim.prob_perm([iu, iv], [False, False]))
        p11 = float(sim.prob_perm([iu, iv], [True, True]))
        val = 2.0 * (p00 + p11) - 1.0
        if not math.isnan(val):
            return val
    pq = _import_pyqrack()
    if hasattr(sim, "pauli_expectation"):
        val = float(sim.pauli_expectation([iu, iv], [pq.Pauli.PauliZ, pq.Pauli.PauliZ]))
        if not math.isnan(val):
            return val
    p00 = float(sim.prob_perm([iu, iv], [False, False]))
    p01 = float(sim.prob_perm([iu, iv], [False, True]))
    p10 = float(sim.prob_perm([iu, iv], [True, False]))
    p11 = float(sim.prob_perm([iu, iv], [True, True]))
    return (p00 + p11) - (p01 + p10)


def exact_zz_expectation_from_p1(
    sim: Any,
    u: int,
    v: int,
    p1_u: float,
    p1_v: float,
) -> float:
    """Return exact <Z_u Z_v> via 1 PermutationProb call + known p1(u), p1(v)."""
    if hasattr(sim, "prob_perm"):
        p11 = float(sim.prob_perm([int(u), int(v)], [True, True]))
        return 1.0 - 2.0 * float(p1_u) - 2.0 * float(p1_v) + 4.0 * p11
    return exact_zz_expectation(sim, u, v)


def read_patch_magnetizations(sim: Any, n_patch: int) -> np.ndarray:
    """Non-destructively read m_j = <Z_j> = 1 - 2 * prob_1(j) for a patch."""
    m = np.empty(n_patch, dtype=np.float64)
    for loc in range(n_patch):
        m[loc] = 1.0 - 2.0 * float(sim.prob(loc))
    return m


def sample_patch_shots(sim: Any, n_patch: int, shots: int) -> np.ndarray:
    """Sample ``(shots, n_patch)`` uint8 bitstrings (overflow-safe past 64 qubits)."""
    if shots <= 0 or n_patch <= 0:
        return np.empty((max(0, shots), max(0, n_patch)), dtype=np.uint8)
    if n_patch <= 64:
        raw = sim.measure_shots(list(range(n_patch)), int(shots))
        arr = np.empty((len(raw), n_patch), dtype=np.uint8)
        for s_idx, mask in enumerate(raw):
            m_int = int(mask)
            for q in range(n_patch):
                arr[s_idx, q] = (m_int >> q) & 1
        return arr
    arr = np.empty((shots, n_patch), dtype=np.uint8)
    for s_idx in range(shots):
        clone = make_patch_simulator(clone_sid=sim.sid)
        for q in range(n_patch):
            arr[s_idx, q] = 1 if clone.m(q) else 0
    return arr


def compute_chi_seam(
    partition: FCPartition,
    exact_zz_map: Mapping[tuple[int, int], float] | None,
    m_final: np.ndarray,
) -> float | None:
    """Connected correlator residual across E_loom: mean(|<Z_i Z_j>_exact - m_i m_j|)."""
    if exact_zz_map is None or not partition.loom_edges:
        return None
    total = 0.0
    count = 0
    for u, v, _w in partition.loom_edges:
        key = canonical_edge(u, v)
        if key not in exact_zz_map:
            continue
        zz_ex = float(exact_zz_map[key])
        zz_fac = float(m_final[u]) * float(m_final[v])
        total += abs(zz_ex - zz_fac)
        count += 1
    if count == 0:
        return None
    return float(total / count)


def compute_effective_fields(
    partition: FCPartition,
    m_vec: np.ndarray,
    lambda_loom: float = 1.0,
) -> np.ndarray:
    """Compute h_i = w_{q0, i} + lambda_loom * sum_{(i,j) in E_loom} w_ij * m_j."""
    h = np.zeros(partition.nq, dtype=np.float64)
    lam = float(lambda_loom)
    for u in partition.active_nodes:
        val = float(partition.anchor_weight_map.get(u, 0.0))
        if lam != 0.0:
            for v, w in partition.loom_adj[u]:
                val += lam * float(w) * float(m_vec[v])
        h[u] = val
    return h


def evaluate_factorized_energy(
    partition: FCPartition,
    m_final: np.ndarray,
    intra_zz_sum: float,
    bridge_zz_sum: float = 0.0,
    max_cut: float | None = None,
) -> tuple[float, float | None]:
    """Compute exact factorized cut expectation <C>_fac and r_factorized.

    <C>_fac = 0.5 * sum_{e in E} w_e
              - 0.5 * sum_{(q0,j) in E_anchor} w_{q0,j} * m_j
              - 0.5 * sum_{(i,j) in E_intra}  w_ij * <Z_i Z_j>
              - 0.5 * sum_{(i,j) in E_bridge} w_ij * <Z_i Z_j>
              - 0.5 * sum_{(i,j) in E_loom}   w_ij * m_i * m_j
    """
    anchor_term = 0.0
    for u in partition.active_nodes:
        anchor_term += float(partition.anchor_weight_map[u]) * float(m_final[u])
    loom_term = 0.0
    for u, v, w in partition.loom_edges:
        loom_term += float(w) * float(m_final[u]) * float(m_final[v])
    exp_cut = 0.5 * (
        float(partition.total_weight)
        - anchor_term
        - float(intra_zz_sum)
        - float(bridge_zz_sum)
        - loom_term
    )
    if max_cut is None or max_cut <= 0.0:
        return float(exp_cut), None
    return float(exp_cut), float(exp_cut / float(max_cut))


def evaluate_shots_metrics(
    bits: np.ndarray,
    G: nx.Graph,
    max_cut: float,
    shots: int,
) -> dict[str, Any]:
    """Evaluate reconstructed N-bit shots using the exact native lrqaoa_io pipeline."""
    n_eval = max(int(shots), 1)
    ana = _io.analytical_random_stats(G, max_cut, n_eval)
    if bits.size == 0 or shots <= 0:
        return {
            "r_shots": None,
            "r_best": None,
            "r_eff": None,
            "r_rand_mean": ana["mean"],
            "r_rand_sigma": ana["sigma_r"],
            "r_rand_3sigma": ana["threshold_3sigma"],
        }
    cuts = _io.evaluate_cuts_uint8(bits, G)
    r_shots = float(cuts.mean() / float(max_cut))
    r_best = float(cuts.max() / float(max_cut))
    r_eff = _io.compute_r_eff(r_shots, ana["threshold_3sigma"])
    return {
        "r_shots": r_shots,
        "r_best": r_best,
        "r_eff": r_eff,
        "r_rand_mean": ana["mean"],
        "r_rand_sigma": ana["sigma_r"],
        "r_rand_3sigma": ana["threshold_3sigma"],
    }


def _max_flat_qb(is_opencl: bool) -> int:
    """Return max unpaged patch width (<= 29Q on GPU, <= 26Q on CPU).

    Unpaged QEngineOCL buffers >= 30Q (>= 8 GiB) segfault in libqrack's
    32-bit OpenCL path; patches >= 30Q must route through QPager with
    QRACK_MAX_PAGE_QB <= 28.
    """
    if not is_opencl:
        return 26
    try:
        cap = int(os.environ.get("QRACK_MAX_ALLOC_QB", "29"))
    except ValueError:
        cap = 29
    return max(26, min(29, cap))


def _allocate_flat_patch_sims(partition: FCPartition, is_opencl: bool) -> list[Any]:
    """Allocate one flat QEngine simulator per patch (paged only past max flat width)."""
    flat_cap = _max_flat_qb(is_opencl)
    out: list[Any] = []
    for pid in range(partition.n_patches):
        n_q = len(partition.patches[pid])
        large = n_q > flat_cap
        out.append(
            make_patch_simulator(
                qubit_count=n_q,
                is_opencl=is_opencl,
                is_schmidt_decompose=False,
                is_stabilizer_hybrid=False,
                is_tensor_network=False,
                is_cpu_gpu_hybrid=False,
                is_paged=large,
            )
        )
    return out


def _execute_patch_trajectory(
    partition: FCPartition,
    betas: np.ndarray,
    gammas: np.ndarray,
    lambda_loom: float,
    gamma_sign: float,
    is_opencl: bool,
    preset_m: np.ndarray | None,
    shots: int,
    compute_zz: bool,
    record_shots: bool,
    sims: list[Any] | None = None,
    need_midpoint: bool = True,
) -> dict[str, Any]:
    """Run all K patches in lockstep inside one process.

    When ``preset_m`` is ``None``, executes Mode 1 (forward layer-synchronous):
    before layer ``k``, uses ``m_j^(k)`` from the previous post-layer read (exact
    ``0`` at ``k=0`` on ``|+>^n``). When ``preset_m`` has shape ``(p, N)``, uses
    ``preset_m[k]`` to drive layer ``k`` fields while recording ``m_tilde[k]``.
    """
    pq = _import_pyqrack()
    pauli_x = pq.Pauli.PauliX
    pauli_z = pq.Pauli.PauliZ

    p = len(betas)
    nq = partition.nq
    k_patches = partition.n_patches
    max_w = partition.max_weight
    sp = float(gamma_sign)

    if sims is None:
        sims = _allocate_flat_patch_sims(partition, is_opencl=is_opencl)
    else:
        for sim in sims:
            sim.reset_all()
    for pid, sim in enumerate(sims):
        for loc in range(len(partition.patches[pid])):
            sim.h(loc)

    # Precompute local intra-patch edge tuples for fast inner loop.
    local_intra: list[list[tuple[int, int, float]]] = []
    for pid in range(k_patches):
        edges_loc = [
            (partition.node_to_local[u], partition.node_to_local[v], float(w))
            for u, v, w in partition.intra_edges_by_patch[pid]
            if abs(w) > 1e-12
        ]
        local_intra.append(edges_loc)

    m_recorded = np.zeros((p, nq), dtype=np.float64)
    m_midpoint = np.zeros((p, nq), dtype=np.float64)
    layer_mean_abs_m: list[float] = []
    layer_max_abs_h: list[float] = []
    n_rzz = 0
    n_rz = 0

    # Exact for |+>^n prior to layer 0 (saves a full-statevector prob() sweep).
    m_live = np.zeros(nq, dtype=np.float64)
    m_live[partition.anchor] = 1.0

    for k in range(p):
        m_recorded[k] = m_live
        m_drive = m_live if preset_m is None else preset_m[k]
        h_vec = compute_effective_fields(partition, m_drive, lambda_loom=lambda_loom)

        active_idx = partition.active_nodes
        layer_mean_abs_m.append(float(np.mean(np.abs(m_drive[active_idx]))))
        layer_max_abs_h.append(float(np.max(np.abs(h_vec[active_idx]))))

        g_scale = sp * 2.0 * float(gammas[k]) / max_w
        b_angle = -2.0 * float(betas[k])

        for pid, sim in enumerate(sims):
            members = partition.patches[pid]
            # 1. Exact anchor + mean-field longitudinal phase RZ(2 * gamma_k * h_i / max_w).
            for loc, global_node in enumerate(members):
                hi = float(h_vec[global_node])
                if abs(hi) > 1e-15:
                    sim.r(pauli_z, g_scale * hi, loc)
                    n_rz += 1
            # 2. Exact intra-patch two-qubit RZZ(2 * gamma_k * w_ij / max_w).
            for u_loc, v_loc, w in local_intra[pid]:
                apply_rzz(sim, u_loc, v_loc, g_scale * w, pauli_z)
                n_rzz += 1
            # 3. Mixer RX(-2 * beta_k).
            for loc in range(len(members)):
                sim.r(pauli_x, b_angle, loc)

        read_post = (
            (k == p - 1)
            or need_midpoint
            or (preset_m is None and abs(lambda_loom) > 1e-15)
        )
        if read_post:
            m_post = np.zeros(nq, dtype=np.float64)
            for pid, sim in enumerate(sims):
                m_loc_post = read_patch_magnetizations(sim, len(partition.patches[pid]))
                for loc, global_node in enumerate(partition.patches[pid]):
                    m_post[global_node] = m_loc_post[loc]
            m_post[partition.anchor] = 1.0
            if need_midpoint:
                m_midpoint[k] = 0.5 * (m_live + m_post)
            m_live = m_post

    # Reuse the last post-layer read directly as m_final (saves a full prob() sweep).
    m_final = m_live

    intra_zz_sum = 0.0
    if compute_zz:
        for pid, sim in enumerate(sims):
            p1_loc = [0.5 * (1.0 - float(m_final[gn])) for gn in partition.patches[pid]]
            for u_loc, v_loc, w in local_intra[pid]:
                zz = exact_zz_expectation_from_p1(sim, u_loc, v_loc, p1_loc[u_loc], p1_loc[v_loc])
                intra_zz_sum += w * zz

    bits = None
    if record_shots and shots > 0:
        patch_bits = [
            sample_patch_shots(sim, len(partition.patches[pid]), shots)
            for pid, sim in enumerate(sims)
        ]
        bits = reconstruct_bitstrings(patch_bits, partition)

    return {
        "m_recorded": m_recorded,
        "m_midpoint": m_midpoint,
        "m_final": m_final,
        "intra_zz_sum": float(intra_zz_sum),
        "bits": bits,
        "layer_mean_abs_m": layer_mean_abs_m,
        "layer_max_abs_h": layer_max_abs_h,
        "n_rzz_gates": n_rzz,
        "n_rz_gates": n_rz,
    }


def run_monolithic_exact(
    G: nx.Graph,
    max_cut: float,
    p: int,
    delta: float,
    shots: int = 1000,
    is_opencl: bool | None = None,
    gamma_sign: float = 1.0,
    return_zz: bool = False,
) -> dict[str, Any]:
    """Run exact monolithic N-qubit QrackSimulator LR-QAOA baseline (15Q-20Q)."""
    pq = _import_pyqrack()
    pauli_x = pq.Pauli.PauliX
    pauli_z = pq.Pauli.PauliZ

    nq = G.number_of_nodes()
    edges_w = [(int(u), int(v), float(d.get("weight", 1.0))) for u, v, d in G.edges(data=True)]
    max_w = max((abs(w) for _, _, w in edges_w), default=1.0)
    if max_w <= 0.0:
        max_w = 1.0
    betas, gammas = _io.linear_ramp_schedule(int(p), float(delta))
    sp = float(gamma_sign)

    t0 = time.perf_counter()
    use_gpu = _resolve_is_opencl(is_opencl)
    large = nq > _max_flat_qb(use_gpu)
    sim = make_patch_simulator(
        qubit_count=nq,
        is_opencl=use_gpu,
        is_schmidt_decompose=False,
        is_stabilizer_hybrid=False,
        is_tensor_network=False,
        is_cpu_gpu_hybrid=False,
        is_paged=large,
    )
    for q in range(nq):
        sim.h(q)

    n_rzz = 0
    for k in range(int(p)):
        g_scale = sp * 2.0 * float(gammas[k]) / max_w
        b_angle = -2.0 * float(betas[k])
        for u, v, w in edges_w:
            if abs(w) > 1e-12:
                apply_rzz(sim, u, v, g_scale * w, pauli_z)
                n_rzz += 1
        for q in range(nq):
            sim.r(pauli_x, b_angle, q)

    p1 = [float(sim.prob(q)) for q in range(nq)]
    exp_cut = 0.0
    zz_map: dict[tuple[int, int], float] = {}
    for u, v, w in edges_w:
        zz = exact_zz_expectation_from_p1(sim, u, v, p1[u], p1[v])
        if return_zz:
            zz_map[canonical_edge(u, v)] = float(zz)
        exp_cut += w * 0.5 * (1.0 - zz)
    r_exact = float(exp_cut / float(max_cut)) if max_cut > 0.0 else 0.0

    bits = sample_patch_shots(sim, nq, shots) if shots > 0 else np.empty((0, nq), dtype=np.uint8)
    s_metrics = evaluate_shots_metrics(bits, G, max_cut, shots)
    wall = time.perf_counter() - t0

    out: dict[str, Any] = {
        "mode": "exact_monolithic",
        "gpu_mode": "cpu" if not _resolve_is_opencl(is_opencl) else "single",
        "nq": nq,
        "p": int(p),
        "delta": float(delta),
        "gamma_sign": sp,
        "shots": int(shots),
        "n_rzz_gates": n_rzz,
        "expected_cut": float(exp_cut),
        "r_exact": r_exact,
        "r_factorized": r_exact,
        "r_eff_exact": _io.compute_r_eff(r_exact, s_metrics["r_rand_3sigma"]),
        "r_shots": s_metrics["r_shots"],
        "r_best": s_metrics["r_best"],
        "r_eff": s_metrics["r_eff"],
        "r_rand_mean": s_metrics["r_rand_mean"],
        "r_rand_sigma": s_metrics["r_rand_sigma"],
        "r_rand_3sigma": s_metrics["r_rand_3sigma"],
        "wall_time_s": round(wall, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "ok",
    }
    if return_zz:
        out["zz_map"] = zz_map
    return out


def run_fc_loom_fwd(
    G: nx.Graph,
    max_cut: float,
    partition: FCPartition,
    p: int,
    delta: float,
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    shots: int = 1000,
    is_opencl: bool | None = None,
    seed: int = 42,
    exact_zz_map: Mapping[tuple[int, int], float] | None = None,
) -> dict[str, Any]:
    """Mode 1: Circuit-faithful forward layer-synchronous Ghost Loom."""
    del seed  # deterministic PyQrack seed handled by caller/env if needed
    betas, gammas = _io.linear_ramp_schedule(int(p), float(delta))
    t0 = time.perf_counter()

    traj = _execute_patch_trajectory(
        partition=partition,
        betas=betas,
        gammas=gammas,
        lambda_loom=float(lambda_loom),
        gamma_sign=float(gamma_sign),
        is_opencl=_resolve_is_opencl(is_opencl),
        preset_m=None,
        shots=int(shots),
        compute_zz=True,
        record_shots=(shots > 0),
        need_midpoint=False,
    )

    exp_cut_fac, r_fac = evaluate_factorized_energy(
        partition=partition,
        m_final=traj["m_final"],
        intra_zz_sum=traj["intra_zz_sum"],
        bridge_zz_sum=0.0,
        max_cut=max_cut,
    )
    bits = traj["bits"] if traj["bits"] is not None else np.empty((0, partition.nq), dtype=np.uint8)
    s_metrics = evaluate_shots_metrics(bits, G, max_cut, int(shots))
    chi_seam = compute_chi_seam(partition, exact_zz_map, traj["m_final"])
    wall = time.perf_counter() - t0

    use_gpu = _resolve_is_opencl(is_opencl)
    has_nan = bool(
        (r_fac is not None and math.isnan(r_fac))
        or (s_metrics["r_shots"] is not None and math.isnan(s_metrics["r_shots"]))
    )

    return {
        "mode": "fc_loom_fwd",
        "solver_classification": "circuit_faithful",
        "gpu_mode": "single" if use_gpu else "cpu",
        "used_gpu": bool(use_gpu),
        "nq": partition.nq,
        "anchor": partition.anchor,
        "p": int(p),
        "delta": float(delta),
        "gamma_sign": float(gamma_sign),
        "lambda_loom": float(lambda_loom),
        "partition_method": partition.partition_method,
        "n_patches": partition.n_patches,
        "patch_sizes": partition.patch_sizes,
        "bridge_bonds": 0,
        "n_exact_edges": partition.exact_edge_count,
        "n_loom_edges": len(partition.loom_edges),
        "exact_weight_frac": round(partition.exact_weight_fraction, 6),
        "shots": int(shots),
        "n_rzz_gates": int(traj["n_rzz_gates"]),
        "n_rz_gates": int(traj["n_rz_gates"]),
        "expected_cut_factorized": float(exp_cut_fac),
        "r_factorized": r_fac,
        "r_eff_factorized": (
            _io.compute_r_eff(r_fac, s_metrics["r_rand_3sigma"])
            if r_fac is not None
            else None
        ),
        "r_shots": s_metrics["r_shots"],
        "r_best": s_metrics["r_best"],
        "r_eff": s_metrics["r_eff"],
        "r_rand_mean": s_metrics["r_rand_mean"],
        "r_rand_sigma": s_metrics["r_rand_sigma"],
        "r_rand_3sigma": s_metrics["r_rand_3sigma"],
        "chi_seam": chi_seam,
        "layer_mean_abs_m": [round(x, 6) for x in traj["layer_mean_abs_m"]],
        "layer_max_abs_h": [round(x, 6) for x in traj["layer_max_abs_h"]],
        "loom_iterations": 1,
        "loom_residual": 0.0,
        "loom_converged": True,
        "wall_time_s": round(wall, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "nan" if has_nan else "ok",
    }


def run_fc_loom_sc(
    G: nx.Graph,
    max_cut: float,
    partition: FCPartition,
    p: int,
    delta: float,
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    shots: int = 1000,
    is_opencl: bool | None = None,
    alpha: float = 0.7,
    t_max: int = 8,
    tol: float = 1e-4,
    seed: int = 42,
    exact_zz_map: Mapping[tuple[int, int], float] | None = None,
) -> dict[str, Any]:
    """Mode 2: Self-consistent iterative Ghost Loom with damped under-relaxation."""
    del seed
    betas, gammas = _io.linear_ramp_schedule(int(p), float(delta))
    use_gpu = _resolve_is_opencl(is_opencl)
    t0 = time.perf_counter()

    sims = _allocate_flat_patch_sims(partition, is_opencl=use_gpu)
    try:
        # Initialize trajectory M^(0) from Mode 1 forward pass.
        init_traj = _execute_patch_trajectory(
            partition=partition,
            betas=betas,
            gammas=gammas,
            lambda_loom=float(lambda_loom),
            gamma_sign=float(gamma_sign),
            is_opencl=use_gpu,
            preset_m=None,
            shots=0,
            compute_zz=False,
            record_shots=False,
            sims=sims,
        )
        m_curr = init_traj["m_midpoint"].copy()
        cur_alpha = float(alpha)
        prev_res = float("inf")
        res_history: list[float] = []
        converged = False
        iters_done = 0
        final_res = float("inf")

        for t_idx in range(1, int(t_max) + 1):
            iters_done = t_idx
            step_traj = _execute_patch_trajectory(
                partition=partition,
                betas=betas,
                gammas=gammas,
                lambda_loom=float(lambda_loom),
                gamma_sign=float(gamma_sign),
                is_opencl=use_gpu,
                preset_m=m_curr,
                shots=0,
                compute_zz=False,
                record_shots=False,
                sims=sims,
            )
            m_tilde = step_traj["m_midpoint"]
            raw_res = float(np.max(np.abs(m_tilde[:, partition.active_nodes] - m_curr[:, partition.active_nodes])))
            # Adaptive damping halving down to 0.2 if residual increases.
            if t_idx > 1 and raw_res > prev_res + 1e-12:
                cur_alpha = max(0.2, 0.5 * cur_alpha)
            m_next = (1.0 - cur_alpha) * m_curr + cur_alpha * m_tilde
            m_next[:, partition.anchor] = 1.0
            step_res = float(np.max(np.abs(m_next[:, partition.active_nodes] - m_curr[:, partition.active_nodes])))
            res_history.append(round(raw_res, 8))
            final_res = raw_res
            m_curr = m_next
            prev_res = raw_res
            if raw_res < float(tol) or step_res < float(tol):
                converged = True
                break

        # Final pass with converged/capped trajectory to evaluate exact ZZ & shots.
        final_traj = _execute_patch_trajectory(
            partition=partition,
            betas=betas,
            gammas=gammas,
            lambda_loom=float(lambda_loom),
            gamma_sign=float(gamma_sign),
            is_opencl=use_gpu,
            preset_m=m_curr,
            shots=int(shots),
            compute_zz=True,
            record_shots=(shots > 0),
            sims=sims,
            need_midpoint=False,
        )
    finally:
        sims.clear()

    exp_cut_fac, r_fac = evaluate_factorized_energy(
        partition=partition,
        m_final=final_traj["m_final"],
        intra_zz_sum=final_traj["intra_zz_sum"],
        bridge_zz_sum=0.0,
        max_cut=max_cut,
    )
    bits = (
        final_traj["bits"]
        if final_traj["bits"] is not None
        else np.empty((0, partition.nq), dtype=np.uint8)
    )
    s_metrics = evaluate_shots_metrics(bits, G, max_cut, int(shots))
    chi_seam = compute_chi_seam(partition, exact_zz_map, final_traj["m_final"])
    wall = time.perf_counter() - t0

    has_nan = bool(
        (r_fac is not None and math.isnan(r_fac))
        or (s_metrics["r_shots"] is not None and math.isnan(s_metrics["r_shots"]))
    )

    return {
        "mode": "fc_loom_sc",
        "solver_classification": "mean_field_trajectory",
        "gpu_mode": "single" if use_gpu else "cpu",
        "used_gpu": bool(use_gpu),
        "nq": partition.nq,
        "anchor": partition.anchor,
        "p": int(p),
        "delta": float(delta),
        "gamma_sign": float(gamma_sign),
        "lambda_loom": float(lambda_loom),
        "partition_method": partition.partition_method,
        "n_patches": partition.n_patches,
        "patch_sizes": partition.patch_sizes,
        "bridge_bonds": 0,
        "n_exact_edges": partition.exact_edge_count,
        "n_loom_edges": len(partition.loom_edges),
        "exact_weight_frac": round(partition.exact_weight_fraction, 6),
        "shots": int(shots),
        "n_rzz_gates": int(final_traj["n_rzz_gates"]),
        "n_rz_gates": int(final_traj["n_rz_gates"]),
        "expected_cut_factorized": float(exp_cut_fac),
        "r_factorized": r_fac,
        "r_eff_factorized": (
            _io.compute_r_eff(r_fac, s_metrics["r_rand_3sigma"])
            if r_fac is not None
            else None
        ),
        "r_shots": s_metrics["r_shots"],
        "r_best": s_metrics["r_best"],
        "r_eff": s_metrics["r_eff"],
        "r_rand_mean": s_metrics["r_rand_mean"],
        "r_rand_sigma": s_metrics["r_rand_sigma"],
        "r_rand_3sigma": s_metrics["r_rand_3sigma"],
        "chi_seam": chi_seam,
        "layer_mean_abs_m": [round(x, 6) for x in final_traj["layer_mean_abs_m"]],
        "layer_max_abs_h": [round(x, 6) for x in final_traj["layer_max_abs_h"]],
        "loom_iterations": int(iters_done),
        "loom_alpha_init": float(alpha),
        "loom_alpha_final": float(cur_alpha),
        "loom_residual": float(final_res),
        "loom_residual_history": res_history,
        "loom_converged": bool(converged),
        "wall_time_s": round(wall, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "nan" if has_nan else "ok",
    }
