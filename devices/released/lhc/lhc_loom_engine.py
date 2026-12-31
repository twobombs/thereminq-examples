"""Two-layer separated Ghost Loom engine for deep LHC jet clustering on PyQrack.

Strictly ASCII-only module. NEVER imports ``pyqrack`` at module import time:
all PyQrack calls go through lazy ``_import_pyqrack()`` inside execution
functions so coordinators stay completely free of native library state until
pre-import QRACK_* environment variables are configured.

Key physics guarantee (Proposal Section 3.1):
  - Quantum gate angles (RZ, RZZ) evolve using ``W_evo`` (RMS-scaled +
    3.5*sigma tanh soft-capped, with NO extra /max_w division).
  - Factorized energy <C>_fac, random baseline, and shot-based collider
    observables are scored strictly against exact unnormalized ``W_eval``
    and exact particle four-momenta.
"""

from __future__ import annotations

import inspect
import math
import os
import resource
import time
from typing import Any

import numpy as np

from lhc_events import LHCEvent
from lhc_partition import LHCPartition, compute_seam_safe_delta, reconstruct_lhc_bitstrings
from lhc_physics import (
    analytical_random_stats_matrix,
    compute_r_eff,
    evaluate_collider_observables,
    evaluate_cuts_matrix,
    formulation_thrust_mode,
)


def _import_pyqrack() -> Any:
    import pyqrack  # noqa: PLC0415

    return pyqrack


def linear_ramp_schedule(p: int, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Linear-ramp LR-QAOA schedule (matching arXiv:2502.06471v2 & lrqaoa_io)."""
    p_int = int(p)
    if p_int < 1:
        raise ValueError(f"p must be >= 1, got {p}.")
    d = float(delta)
    k = np.arange(p_int, dtype=np.float64)
    betas = (1.0 - k / float(p_int)) * d
    gammas = ((k + 1.0) / float(p_int)) * d
    return betas, gammas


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
    if os.environ.get("LHC_LOOM_USE_CPU", "0") == "1":
        return False
    dev = os.environ.get("QRACK_OCL_DEFAULT_DEVICE")
    if dev is not None and str(dev).strip() == "-1":
        return False
    return True


def _max_flat_qb(is_opencl: bool) -> int:
    """Return max unpaged patch width (<= 29Q on GPU, <= 26Q on CPU)."""
    if not is_opencl:
        return 26
    try:
        cap = int(os.environ.get("QRACK_MAX_ALLOC_QB", "29"))
    except ValueError:
        cap = 29
    return max(26, min(29, cap))


def make_patch_simulator(
    qubit_count: int = -1,
    clone_sid: int = -1,
    is_opencl: bool | None = None,
    is_schmidt_decompose: bool = False,
    is_stabilizer_hybrid: bool = False,
    is_tensor_network: bool = False,
    is_cpu_gpu_hybrid: bool = False,
    is_binary_decision_tree: bool = False,
    is_paged: bool = False,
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
    pq = _import_pyqrack()
    if hasattr(sim, "pauli_expectation"):
        val = float(sim.pauli_expectation([int(u), int(v)], [pq.Pauli.PauliZ, pq.Pauli.PauliZ]))
        if not math.isnan(val):
            return val
    p11 = float(sim.prob_perm([int(u), int(v)], [True, True]))
    return 1.0 - 2.0 * float(p1_u) - 2.0 * float(p1_v) + 4.0 * p11


def read_patch_magnetizations(sim: Any, n_patch: int) -> np.ndarray:
    """Non-destructively read m_j = <Z_j> = 1 - 2 * prob_1(j) for a patch."""
    m = np.empty(n_patch, dtype=np.float64)
    for loc in range(n_patch):
        m[loc] = 1.0 - 2.0 * float(sim.prob(loc))
    return m


def sample_patch_shots(sim: Any, n_patch: int, shots: int) -> np.ndarray:
    """Sample (shots, n_patch) uint8 bitstrings (overflow-safe past 64 qubits)."""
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


def _allocate_flat_patch_sims(partition: LHCPartition, is_opencl: bool) -> list[Any]:
    flat_cap = _max_flat_qb(is_opencl)
    sims: list[Any] = []
    for pid in range(partition.n_patches):
        nq_p = len(partition.patches[pid])
        sims.append(
            make_patch_simulator(
                qubit_count=nq_p,
                is_opencl=is_opencl,
                is_schmidt_decompose=False,
                is_stabilizer_hybrid=False,
                is_tensor_network=False,
                is_cpu_gpu_hybrid=False,
                is_paged=(nq_p > flat_cap),
            )
        )
    return sims


def _build_loom_field_matrices(
    partition: LHCPartition,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build (anchor_evo_vec, W_loom_evo, anchor_eval_vec, W_loom_eval) once per run."""
    nq = partition.nq
    anc_evo = np.zeros(nq, dtype=np.float64)
    anc_eval = np.zeros(nq, dtype=np.float64)
    for u in partition.active_nodes:
        anc_evo[u] = float(partition.anchor_evo_map.get(u, 0.0))
        anc_eval[u] = float(partition.anchor_eval_map.get(u, 0.0))

    W_loom_evo = np.zeros((nq, nq), dtype=np.float64)
    W_loom_eval = np.zeros((nq, nq), dtype=np.float64)
    for u, v, w_eval, w_evo in partition.loom_edges:
        we = float(w_eval)
        wv = float(w_evo)
        W_loom_eval[u, v] = we
        W_loom_eval[v, u] = we
        W_loom_evo[u, v] = wv
        W_loom_evo[v, u] = wv
    return anc_evo, W_loom_evo, anc_eval, W_loom_eval


def _thrust_ratio_from_cut(
    exp_cut: float,
    event: LHCEvent,
    thrust_opt: float,
    mode: str,
) -> float | None:
    if thrust_opt <= 0.0:
        return None
    P = event.transverse_momenta() if mode == "transverse" else event.three_momenta()
    sum_p = float(np.sum(np.linalg.norm(P, axis=1)))
    if sum_p <= 1e-15:
        return None
    p_tot = P.sum(axis=0)
    p_tot_sq = float(np.dot(p_tot, p_tot))
    val_sq = max(0.0, 4.0 * float(exp_cut) + p_tot_sq)
    t_fac = math.sqrt(val_sq) / sum_p
    return float(t_fac / float(thrust_opt))


def _evaluate_factorized_energy_eval(
    partition: LHCPartition,
    m_final: np.ndarray,
    intra_zz_eval_sum: float,
    cut_opt: float,
    field_mats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float | None]:
    """Compute <C>_fac using strictly unnormalized exact W_eval (BLAS-vectorized)."""
    if field_mats is None:
        _ae, _we, anc_eval, W_loom_eval = _build_loom_field_matrices(partition)
    else:
        _ae, _we, anc_eval, W_loom_eval = field_mats
    anchor_term = float(np.dot(anc_eval, m_final))
    loom_term = 0.5 * float(m_final @ (W_loom_eval @ m_final))
    exp_cut = 0.5 * (
        float(partition.total_eval_weight)
        - anchor_term
        - float(intra_zz_eval_sum)
        - loom_term
    )
    if cut_opt <= 0.0:
        return float(exp_cut), None
    return float(exp_cut), float(exp_cut / float(cut_opt))


def _execute_lhc_trajectory(
    partition: LHCPartition,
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
    need_midpoint: bool = False,
    gate_prune_tol: float = 0.0,
    field_mats: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run all K patches in lockstep evolving with W_evo and scoring ZZ with W_eval."""
    pq = _import_pyqrack()
    pauli_x = pq.Pauli.PauliX
    pauli_z = pq.Pauli.PauliZ

    p = len(betas)
    nq = partition.nq
    k_patches = partition.n_patches
    sp = float(gamma_sign)
    lam = float(lambda_loom)
    prune_tol = max(0.0, float(gate_prune_tol))

    if field_mats is None:
        anc_evo, W_loom_evo, _anc_eval, _W_loom_eval = _build_loom_field_matrices(partition)
    else:
        anc_evo, W_loom_evo, _anc_eval, _W_loom_eval = field_mats

    own_sims = sims is None
    if sims is None:
        sims = _allocate_flat_patch_sims(partition, is_opencl=is_opencl)
    else:
        for sim in sims:
            sim.reset_all()
    for pid, sim in enumerate(sims):
        for loc in range(len(partition.patches[pid])):
            sim.h(loc)

    local_intra: list[list[tuple[int, int, float, float]]] = []
    for pid in range(k_patches):
        local_intra.append(
            [
                (
                    partition.node_to_local[u],
                    partition.node_to_local[v],
                    float(w_eval),
                    float(w_evo),
                )
                for u, v, w_eval, w_evo in partition.intra_edges_by_patch[pid]
                if abs(w_evo) > 1e-15 or abs(w_eval) > 1e-15
            ]
        )

    m_midpoint = np.zeros((p, nq), dtype=np.float64) if need_midpoint else None
    layer_mean_abs_m: list[float] = []
    layer_max_abs_h: list[float] = []
    layer_theta_seam: list[float] = []
    n_rzz = 0
    n_rz = 0
    n_pruned = 0
    active_idx = partition.active_nodes

    m_live = np.zeros(nq, dtype=np.float64)
    m_live[partition.anchor] = 1.0

    try:
        for k in range(p):
            m_drive = m_live if preset_m is None else preset_m[k]
            if lam != 0.0:
                h_vec = anc_evo + lam * (W_loom_evo @ m_drive)
            else:
                h_vec = anc_evo

            mean_m = float(np.mean(np.abs(m_drive[active_idx])))
            max_h = float(np.max(np.abs(h_vec[active_idx])))
            g_scale = sp * 2.0 * float(gammas[k])
            theta_seam = abs(g_scale) * max_h
            b_angle = -2.0 * float(betas[k])

            layer_mean_abs_m.append(mean_m)
            layer_max_abs_h.append(max_h)
            layer_theta_seam.append(theta_seam)

            for pid, sim in enumerate(sims):
                members = partition.patches[pid]
                for loc, global_node in enumerate(members):
                    hi = float(h_vec[global_node])
                    ang = g_scale * hi
                    if abs(ang) > 1e-15:
                        if prune_tol > 0.0 and abs(ang) < prune_tol:
                            n_pruned += 1
                        else:
                            sim.r(pauli_z, ang, loc)
                            n_rz += 1
                for u_loc, v_loc, _we, w_evo in local_intra[pid]:
                    ang = g_scale * w_evo
                    if abs(ang) > 1e-15:
                        if prune_tol > 0.0 and abs(ang) < prune_tol:
                            n_pruned += 1
                        else:
                            apply_rzz(sim, u_loc, v_loc, ang, pauli_z)
                            n_rzz += 1
                for loc in range(len(members)):
                    sim.r(pauli_x, b_angle, loc)

            read_post = (
                (k == p - 1)
                or need_midpoint
                or (preset_m is None and abs(lam) > 1e-15)
            )
            if read_post:
                m_post = np.zeros(nq, dtype=np.float64)
                for pid, sim in enumerate(sims):
                    m_loc_post = read_patch_magnetizations(sim, len(partition.patches[pid]))
                    for loc, global_node in enumerate(partition.patches[pid]):
                        m_post[global_node] = m_loc_post[loc]
                m_post[partition.anchor] = 1.0
                if m_midpoint is not None:
                    m_midpoint[k] = 0.5 * (m_live + m_post)
                m_live = m_post

        m_final = m_live
        intra_zz_eval_sum = 0.0
        if compute_zz:
            for pid, sim in enumerate(sims):
                p1_loc = [0.5 * (1.0 - float(m_final[gn])) for gn in partition.patches[pid]]
                for u_loc, v_loc, w_eval, _wv in local_intra[pid]:
                    if abs(w_eval) > 1e-15:
                        zz = exact_zz_expectation_from_p1(sim, u_loc, v_loc, p1_loc[u_loc], p1_loc[v_loc])
                        intra_zz_eval_sum += w_eval * zz

        bits = None
        if record_shots and shots > 0:
            patch_bits = [
                sample_patch_shots(sim, len(partition.patches[pid]), shots)
                for pid, sim in enumerate(sims)
            ]
            bits = reconstruct_lhc_bitstrings(patch_bits, partition)
    finally:
        if own_sims:
            sims.clear()

    return {
        "m_midpoint": m_midpoint,
        "m_final": m_final,
        "intra_zz_eval_sum": float(intra_zz_eval_sum),
        "bits": bits,
        "layer_mean_abs_m": layer_mean_abs_m,
        "layer_max_abs_h": layer_max_abs_h,
        "layer_theta_seam": layer_theta_seam,
        "theta_seam_max": (float(max(layer_theta_seam)) if layer_theta_seam else 0.0),
        "n_rzz_gates": int(n_rzz),
        "n_rz_gates": int(n_rz),
        "n_gates_pruned": int(n_pruned),
    }


def run_lhc_monolithic_exact(
    event: LHCEvent,
    W_eval: np.ndarray,
    W_evo: np.ndarray,
    cut_opt: float,
    thrust_opt: float,
    p: int,
    delta: float,
    gamma_sign: float = 1.0,
    shots: int = 1000,
    is_opencl: bool | None = None,
    formulation: str = "thrust_2d",
    gate_prune_tol: float = 0.0,
) -> dict[str, Any]:
    """Run exact monolithic N-qubit QrackSimulator LR-QAOA baseline (15Q)."""
    pq = _import_pyqrack()
    pauli_x = pq.Pauli.PauliX
    pauli_z = pq.Pauli.PauliZ

    nq = int(event.nq)
    edges = [
        (u, v, float(W_eval[u, v]), float(W_evo[u, v]))
        for u in range(nq)
        for v in range(u + 1, nq)
    ]
    betas, gammas = linear_ramp_schedule(int(p), float(delta))
    sp = float(gamma_sign)
    prune_tol = max(0.0, float(gate_prune_tol))
    use_gpu = _resolve_is_opencl(is_opencl)
    t_mode = formulation_thrust_mode(formulation)

    t0 = time.perf_counter()
    sim = make_patch_simulator(
        qubit_count=nq,
        is_opencl=use_gpu,
        is_schmidt_decompose=False,
        is_stabilizer_hybrid=False,
        is_tensor_network=False,
        is_cpu_gpu_hybrid=False,
        is_paged=(nq > _max_flat_qb(use_gpu)),
    )
    for q in range(nq):
        sim.h(q)

    n_rzz = 0
    n_pruned = 0
    for k in range(int(p)):
        g_scale = sp * 2.0 * float(gammas[k])
        b_angle = -2.0 * float(betas[k])
        for u, v, _we, w_evo in edges:
            ang = g_scale * w_evo
            if abs(ang) > 1e-15:
                if prune_tol > 0.0 and abs(ang) < prune_tol:
                    n_pruned += 1
                else:
                    apply_rzz(sim, u, v, ang, pauli_z)
                    n_rzz += 1
        for q in range(nq):
            sim.r(pauli_x, b_angle, q)

    p1 = [float(sim.prob(q)) for q in range(nq)]
    exp_cut = 0.0
    for u, v, w_eval, _wv in edges:
        if abs(w_eval) > 1e-15:
            zz = exact_zz_expectation_from_p1(sim, u, v, p1[u], p1[v])
            exp_cut += w_eval * 0.5 * (1.0 - zz)
    r_exact = float(exp_cut / float(cut_opt)) if cut_opt > 0.0 else 0.0

    bits = sample_patch_shots(sim, nq, int(shots)) if shots > 0 else np.empty((0, nq), dtype=np.uint8)
    rand = analytical_random_stats_matrix(W_eval, float(cut_opt), max(int(shots), 1))
    if bits.size > 0 and shots > 0:
        cuts = evaluate_cuts_matrix(bits, W_eval)
        r_shots = float(cuts.mean() / float(cut_opt))
        r_best = float(cuts.max() / float(cut_opt))
        r_eff = compute_r_eff(r_shots, rand["threshold_3sigma"])
    else:
        r_shots = None
        r_best = None
        r_eff = None

    obs = evaluate_collider_observables(
        bits, event, thrust_opt=float(thrust_opt), mode=t_mode, W_eval=W_eval, cut_opt=float(cut_opt)
    )
    t_ratio_fac = (
        _thrust_ratio_from_cut(exp_cut, event, float(thrust_opt), mode=t_mode)
        if formulation.startswith("thrust")
        else obs["thrust_ratio_shots"]
    )
    wall = time.perf_counter() - t0
    sv_bytes = int((1 << nq) * 8)

    return {
        "mode": "exact_monolithic",
        "solver_classification": "exact_monolithic",
        "gpu_mode": "single" if use_gpu else "cpu",
        "used_gpu": bool(use_gpu),
        "nq": nq,
        "anchor": -1,
        "p": int(p),
        "delta": float(delta),
        "delta_eff": float(delta),
        "seam_theta_cap": 0.0,
        "seam_degree_max": 0.0,
        "seam_cap_applied": False,
        "gate_prune_tol": prune_tol,
        "n_gates_pruned": int(n_pruned),
        "gamma_sign": sp,
        "lambda_loom": 1.0,
        "partition_method": "monolithic",
        "n_patches": 1,
        "patch_sizes": [nq],
        "exact_edge_frac": 1.0,
        "exact_abs_weight_frac": 1.0,
        "est_patch_sv_bytes": sv_bytes,
        "total_sv_mib": round(sv_bytes / (1024.0 ** 2), 4),
        "shots": int(shots),
        "n_rzz_gates": int(n_rzz),
        "n_rz_gates": 0,
        "expected_cut_factorized": float(exp_cut),
        "r_factorized": r_exact,
        "r_exact": r_exact,
        "r_eff_factorized": compute_r_eff(r_exact, rand["threshold_3sigma"]),
        "r_shots": r_shots,
        "r_best": r_best,
        "r_eff": r_eff,
        "r_rand_mean": rand["mean"],
        "r_rand_sigma": rand["sigma_r"],
        "r_rand_3sigma": rand["threshold_3sigma"],
        "thrust_ratio_fac": t_ratio_fac,
        "theta_seam_max": 0.0,
        "wall_time_s": round(wall, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "ok",
        **obs,
    }


def run_lhc_loom_fwd(
    event: LHCEvent,
    partition: LHCPartition,
    W_eval: np.ndarray,
    cut_opt: float,
    thrust_opt: float,
    p: int,
    delta: float,
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    shots: int = 1000,
    is_opencl: bool | None = None,
    formulation: str = "thrust_2d",
    seam_theta_cap: float = 2.6,
    gate_prune_tol: float = 0.0,
) -> dict[str, Any]:
    """Mode 1: Circuit-faithful forward layer-synchronous Ghost Loom on LHC events."""
    delta_eff, d_seam_max, cap_applied = compute_seam_safe_delta(
        float(delta), partition, seam_theta_cap=float(seam_theta_cap)
    )
    betas, gammas = linear_ramp_schedule(int(p), delta_eff)
    use_gpu = _resolve_is_opencl(is_opencl)
    t_mode = formulation_thrust_mode(formulation)
    prune_tol = max(0.0, float(gate_prune_tol))
    field_mats = _build_loom_field_matrices(partition)
    t0 = time.perf_counter()

    traj = _execute_lhc_trajectory(
        partition=partition,
        betas=betas,
        gammas=gammas,
        lambda_loom=float(lambda_loom),
        gamma_sign=float(gamma_sign),
        is_opencl=use_gpu,
        preset_m=None,
        shots=int(shots),
        compute_zz=True,
        record_shots=(shots > 0),
        need_midpoint=False,
        gate_prune_tol=prune_tol,
        field_mats=field_mats,
    )

    exp_cut_fac, r_fac = _evaluate_factorized_energy_eval(
        partition=partition,
        m_final=traj["m_final"],
        intra_zz_eval_sum=traj["intra_zz_eval_sum"],
        cut_opt=float(cut_opt),
        field_mats=field_mats,
    )
    bits = traj["bits"] if traj["bits"] is not None else np.empty((0, partition.nq), dtype=np.uint8)
    rand = analytical_random_stats_matrix(W_eval, float(cut_opt), max(int(shots), 1))
    if bits.size > 0 and shots > 0:
        cuts = evaluate_cuts_matrix(bits, W_eval)
        r_shots = float(cuts.mean() / float(cut_opt))
        r_best = float(cuts.max() / float(cut_opt))
        r_eff = compute_r_eff(r_shots, rand["threshold_3sigma"])
    else:
        r_shots = None
        r_best = None
        r_eff = None

    obs = evaluate_collider_observables(
        bits, event, thrust_opt=float(thrust_opt), mode=t_mode, W_eval=W_eval, cut_opt=float(cut_opt)
    )
    t_ratio_fac = (
        _thrust_ratio_from_cut(exp_cut_fac, event, float(thrust_opt), mode=t_mode)
        if formulation.startswith("thrust")
        else obs["thrust_ratio_shots"]
    )
    wall = time.perf_counter() - t0
    has_nan = bool(
        (r_fac is not None and math.isnan(r_fac))
        or (r_shots is not None and math.isnan(r_shots))
    )

    # Keep trajectory curves compact in JSONL for deep p=200+ runs.
    stride = max(1, len(traj["layer_theta_seam"]) // 25)
    sv_bytes = int(partition.est_sv_bytes_fp32)
    return {
        "mode": "lhc_loom_fwd",
        "solver_classification": "circuit_faithful",
        "gpu_mode": "single" if use_gpu else "cpu",
        "used_gpu": bool(use_gpu),
        "nq": partition.nq,
        "anchor": partition.anchor,
        "anchor_pt_rank": partition.anchor_pt_rank,
        "p": int(p),
        "delta": float(delta),
        "delta_eff": round(float(delta_eff), 6),
        "seam_theta_cap": float(seam_theta_cap),
        "seam_degree_max": round(float(d_seam_max), 6),
        "seam_cap_applied": bool(cap_applied),
        "gate_prune_tol": prune_tol,
        "n_gates_pruned": int(traj["n_gates_pruned"]),
        "gamma_sign": float(gamma_sign),
        "lambda_loom": float(lambda_loom),
        "partition_method": partition.partition_method,
        "n_patches": partition.n_patches,
        "patch_sizes": partition.patch_sizes,
        "exact_edge_frac": round(partition.exact_edge_fraction, 6),
        "exact_abs_weight_frac": round(partition.exact_abs_weight_fraction, 6),
        "est_patch_sv_bytes": sv_bytes,
        "total_sv_mib": round(sv_bytes / (1024.0 ** 2), 4),
        "shots": int(shots),
        "n_rzz_gates": int(traj["n_rzz_gates"]),
        "n_rz_gates": int(traj["n_rz_gates"]),
        "expected_cut_factorized": float(exp_cut_fac),
        "r_factorized": r_fac,
        "r_eff_factorized": (compute_r_eff(r_fac, rand["threshold_3sigma"]) if r_fac is not None else None),
        "r_shots": r_shots,
        "r_best": r_best,
        "r_eff": r_eff,
        "r_rand_mean": rand["mean"],
        "r_rand_sigma": rand["sigma_r"],
        "r_rand_3sigma": rand["threshold_3sigma"],
        "thrust_ratio_fac": t_ratio_fac,
        "theta_seam_max": round(float(traj["theta_seam_max"]), 6),
        "layer_mean_abs_m_final": round(float(traj["layer_mean_abs_m"][-1]), 6) if traj["layer_mean_abs_m"] else 0.0,
        "layer_max_abs_h_final": round(float(traj["layer_max_abs_h"][-1]), 6) if traj["layer_max_abs_h"] else 0.0,
        "layer_theta_seam_sampled": [round(x, 5) for x in traj["layer_theta_seam"][::stride]],
        "loom_iterations": 1,
        "loom_converged": True,
        "wall_time_s": round(wall, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "nan" if has_nan else "ok",
        **obs,
    }


def run_lhc_loom_sc(
    event: LHCEvent,
    partition: LHCPartition,
    W_eval: np.ndarray,
    cut_opt: float,
    thrust_opt: float,
    p: int,
    delta: float,
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    shots: int = 1000,
    is_opencl: bool | None = None,
    formulation: str = "thrust_2d",
    alpha: float = 0.7,
    t_max: int = 8,
    tol: float = 1e-4,
    seam_theta_cap: float = 2.6,
    gate_prune_tol: float = 0.0,
) -> dict[str, Any]:
    """Mode 2: Self-consistent iterative Ghost Loom with adaptive under-relaxation."""
    delta_eff, d_seam_max, cap_applied = compute_seam_safe_delta(
        float(delta), partition, seam_theta_cap=float(seam_theta_cap)
    )
    betas, gammas = linear_ramp_schedule(int(p), delta_eff)
    use_gpu = _resolve_is_opencl(is_opencl)
    t_mode = formulation_thrust_mode(formulation)
    prune_tol = max(0.0, float(gate_prune_tol))
    field_mats = _build_loom_field_matrices(partition)
    t0 = time.perf_counter()

    sims = _allocate_flat_patch_sims(partition, is_opencl=use_gpu)
    try:
        init_traj = _execute_lhc_trajectory(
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
            need_midpoint=True,
            gate_prune_tol=prune_tol,
            field_mats=field_mats,
        )
        m_curr = init_traj["m_midpoint"].copy()
        cur_alpha = float(alpha)
        prev_res = float("inf")
        converged = False
        iters_done = 0
        final_res = float("inf")

        for t_idx in range(1, int(t_max) + 1):
            iters_done = t_idx
            step_traj = _execute_lhc_trajectory(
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
                need_midpoint=True,
                gate_prune_tol=prune_tol,
                field_mats=field_mats,
            )
            m_tilde = step_traj["m_midpoint"]
            raw_res = float(np.max(np.abs(m_tilde[:, partition.active_nodes] - m_curr[:, partition.active_nodes])))
            if t_idx > 1 and raw_res > prev_res + 1e-12:
                cur_alpha = max(0.2, 0.5 * cur_alpha)
            m_next = (1.0 - cur_alpha) * m_curr + cur_alpha * m_tilde
            m_next[:, partition.anchor] = 1.0
            step_res = float(np.max(np.abs(m_next[:, partition.active_nodes] - m_curr[:, partition.active_nodes])))
            final_res = raw_res
            m_curr = m_next
            prev_res = raw_res
            if raw_res < float(tol) or step_res < float(tol):
                converged = True
                break

        final_traj = _execute_lhc_trajectory(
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
            gate_prune_tol=prune_tol,
            field_mats=field_mats,
        )
    finally:
        sims.clear()

    exp_cut_fac, r_fac = _evaluate_factorized_energy_eval(
        partition=partition,
        m_final=final_traj["m_final"],
        intra_zz_eval_sum=final_traj["intra_zz_eval_sum"],
        cut_opt=float(cut_opt),
        field_mats=field_mats,
    )
    bits = final_traj["bits"] if final_traj["bits"] is not None else np.empty((0, partition.nq), dtype=np.uint8)
    rand = analytical_random_stats_matrix(W_eval, float(cut_opt), max(int(shots), 1))
    if bits.size > 0 and shots > 0:
        cuts = evaluate_cuts_matrix(bits, W_eval)
        r_shots = float(cuts.mean() / float(cut_opt))
        r_best = float(cuts.max() / float(cut_opt))
        r_eff = compute_r_eff(r_shots, rand["threshold_3sigma"])
    else:
        r_shots = None
        r_best = None
        r_eff = None

    obs = evaluate_collider_observables(
        bits, event, thrust_opt=float(thrust_opt), mode=t_mode, W_eval=W_eval, cut_opt=float(cut_opt)
    )
    t_ratio_fac = (
        _thrust_ratio_from_cut(exp_cut_fac, event, float(thrust_opt), mode=t_mode)
        if formulation.startswith("thrust")
        else obs["thrust_ratio_shots"]
    )
    wall = time.perf_counter() - t0
    sv_bytes = int(partition.est_sv_bytes_fp32)
    return {
        "mode": "lhc_loom_sc",
        "solver_classification": "mean_field_trajectory",
        "gpu_mode": "single" if use_gpu else "cpu",
        "used_gpu": bool(use_gpu),
        "nq": partition.nq,
        "anchor": partition.anchor,
        "anchor_pt_rank": partition.anchor_pt_rank,
        "p": int(p),
        "delta": float(delta),
        "delta_eff": round(float(delta_eff), 6),
        "seam_theta_cap": float(seam_theta_cap),
        "seam_degree_max": round(float(d_seam_max), 6),
        "seam_cap_applied": bool(cap_applied),
        "gate_prune_tol": prune_tol,
        "n_gates_pruned": int(final_traj["n_gates_pruned"]),
        "gamma_sign": float(gamma_sign),
        "lambda_loom": float(lambda_loom),
        "partition_method": partition.partition_method,
        "n_patches": partition.n_patches,
        "patch_sizes": partition.patch_sizes,
        "exact_edge_frac": round(partition.exact_edge_fraction, 6),
        "exact_abs_weight_frac": round(partition.exact_abs_weight_fraction, 6),
        "est_patch_sv_bytes": sv_bytes,
        "total_sv_mib": round(sv_bytes / (1024.0 ** 2), 4),
        "shots": int(shots),
        "n_rzz_gates": int(final_traj["n_rzz_gates"]),
        "n_rz_gates": int(final_traj["n_rz_gates"]),
        "expected_cut_factorized": float(exp_cut_fac),
        "r_factorized": r_fac,
        "r_eff_factorized": (compute_r_eff(r_fac, rand["threshold_3sigma"]) if r_fac is not None else None),
        "r_shots": r_shots,
        "r_best": r_best,
        "r_eff": r_eff,
        "r_rand_mean": rand["mean"],
        "r_rand_sigma": rand["sigma_r"],
        "r_rand_3sigma": rand["threshold_3sigma"],
        "thrust_ratio_fac": t_ratio_fac,
        "theta_seam_max": round(float(final_traj["theta_seam_max"]), 6),
        "loom_iterations": int(iters_done),
        "loom_residual": float(final_res),
        "loom_converged": bool(converged),
        "wall_time_s": round(wall, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "ok",
        **obs,
    }
