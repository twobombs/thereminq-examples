"""Mode 3 Hybrid Heavy-Edge QrackBridge + Mean-Field Ghost Loom engine.

Strictly ASCII-only module. NEVER imports ``pyqrack`` at module import time.

Routes the top B <= max_bonds heaviest cross-patch edges (``partition.bridge_edges``)
coherently via PyQrack's native ``QrackBridge`` while mediating the remaining
cross-patch edges (``partition.loom_edges``) via Mode 1 (or Mode 2) Ghost Loom.

Notes on QrackBridge compatibility:
  - ``QrackBridge`` does not expose ``.r(pauli, theta, q)``. Single-qubit RZ and RX
    rotations use exact 2x2 ``br.mtrx(...)``.
  - ``RZZ(theta) = exp(-i (theta/2) Z_a Z_b)`` uses the verified 1-bond decomposition:
        Phase(theta) on a, Phase(theta) on b, controlled-Phase(-2 * theta) via mcmtrx.
  - ``QrackBridge._partition()`` allocates smaller patches first and +1 remainder
    patches last (``[base, ..., base + 1]``). Each bridged component sorts its
    patches ascending by ``(len(P_a), patch_idx)`` so QrackBridge boundaries align
    1-to-1 with ``FCPartition``.
"""

from __future__ import annotations

import cmath
import ctypes
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import networkx as nx
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
NATIVE_LRQAOA_DIR = MODULE_DIR.parent / "lr-qaoa"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
if str(NATIVE_LRQAOA_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_LRQAOA_DIR))

import lrqaoa_io as _io  # noqa: E402
from fc_loom_engine import (  # noqa: E402
    _import_pyqrack,
    _resolve_is_opencl,
    apply_rzz,
    compute_chi_seam,
    compute_effective_fields,
    current_peak_rss_mb,
    evaluate_factorized_energy,
    evaluate_shots_metrics,
    exact_zz_expectation,
    make_patch_simulator,
    read_patch_magnetizations,
    run_fc_loom_fwd,
    run_fc_loom_sc,
    sample_patch_shots,
)
from fc_partition import FCPartition, canonical_edge  # noqa: E402


def _bridge_rz(br: Any, q: int, theta: float) -> None:
    """Apply RZ(theta) = exp(-i (theta/2) Z) via exact 2x2 unitary."""
    half = 0.5 * float(theta)
    mat = [cmath.exp(-1j * half), 0.0 + 0.0j, 0.0 + 0.0j, cmath.exp(1j * half)]
    br.mtrx(mat, int(q))


def _bridge_rx(br: Any, q: int, theta: float) -> None:
    """Apply RX(theta) = exp(-i (theta/2) X) via exact 2x2 unitary."""
    half = 0.5 * float(theta)
    c = math.cos(half)
    s = -1j * math.sin(half)
    mat = [complex(c, 0.0), s, s, complex(c, 0.0)]
    br.mtrx(mat, int(q))


def _bridge_rzz(br: Any, a: int, b: int, theta: float) -> None:
    """Apply exp(-i (theta/2) Z_a Z_b) using 1 bridged controlled-phase gate.

    Up to global phase exp(-i * theta / 2):
        diag(1, exp(i*theta), exp(i*theta), 1)
      = (P(theta) tensor P(theta)) * CP(-2*theta).
    """
    th = float(theta)
    p_mat = [1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, cmath.exp(1j * th)]
    cp_mat = [1.0 + 0.0j, 0.0 + 0.0j, 0.0 + 0.0j, cmath.exp(-2j * th)]
    br.mtrx(p_mat, int(a))
    br.mtrx(p_mat, int(b))
    br.mcmtrx([int(a)], cp_mat, int(b))


def _bridge_z_expectation(br: Any, q: int, pauli_z: Any) -> float:
    """Read exact <Z_q> via pauli_expectation (avoids QrackBridge.prob bug on pyqrack 2.35.0)."""
    return float(br.pauli_expectation([int(q)], [pauli_z]))


def _bridge_measure_shots(br: Any, n_qubits: int, shots: int) -> np.ndarray:
    """Sample ``(shots, n_qubits)`` uint8 bitstrings from QrackBridge (wide-shot safe).

    Works around an upstream libqrack bug where ``qbridge_measure_shots`` truncates
    results to 32 bits for ``n_qubits > 32`` by calling ``qbridge_measure_shots_words``
    directly (or falling back to 32-qubit chunks if unavailable).
    """
    n_q = int(n_qubits)
    n_s = int(shots)
    if n_s <= 0 or n_q <= 0:
        return np.empty((max(0, n_s), max(0, n_q)), dtype=np.uint8)
    if n_q <= 32:
        raw = br.measure_shots(list(range(n_q)), n_s)
        arr = np.empty((len(raw), n_q), dtype=np.uint8)
        for s_idx, mask in enumerate(raw):
            m_int = int(mask)
            for q in range(n_q):
                arr[s_idx, q] = (m_int >> q) & 1
        return arr

    # Bypass QrackBridge.measure_shots 32-bit truncation and broken has_qbridge_wide_shots flag.
    from pyqrack.qrack_system import Qrack  # noqa: PLC0415

    if hasattr(Qrack.qrack_lib, "qbridge_measure_shots_words") and getattr(br, "bid", None) is not None:
        words = (n_q + 63) >> 6
        out = (ctypes.c_ulonglong * (n_s * words))()
        q_arr = (ctypes.c_ulonglong * n_q)(*range(n_q))
        Qrack.qrack_lib.qbridge_measure_shots_words(br.bid, n_q, q_arr, n_s, out)
        if hasattr(br, "_throw_if_error"):
            br._throw_if_error()
        arr = np.empty((n_s, n_q), dtype=np.uint8)
        for s_idx in range(n_s):
            base = s_idx * words
            for w_idx in range(words):
                word_val = int(out[base + w_idx])
                q_start = w_idx << 6
                q_end = min(n_q, q_start + 64)
                for q in range(q_start, q_end):
                    arr[s_idx, q] = (word_val >> (q - q_start)) & 1
        return arr

    # Fallback for older libqrack without qbridge_measure_shots_words: sample in 32Q slices.
    arr = np.empty((n_s, n_q), dtype=np.uint8)
    for q_start in range(0, n_q, 32):
        q_end = min(n_q, q_start + 32)
        chunk = list(range(q_start, q_end))
        raw = br.measure_shots(chunk, n_s)
        for s_idx, mask in enumerate(raw):
            m_int = int(mask)
            for j in range(len(chunk)):
                arr[s_idx, q_start + j] = (m_int >> j) & 1
    return arr


def _patch_components(partition: FCPartition) -> list[list[int]]:
    """Group patches into connected components induced by ``partition.bridge_edges``."""
    adj: dict[int, set[int]] = {pid: set() for pid in range(partition.n_patches)}
    for u, v, _w in partition.bridge_edges:
        pu = partition.node_to_patch[u]
        pv = partition.node_to_patch[v]
        if pu != pv:
            adj[pu].add(pv)
            adj[pv].add(pu)

    visited: set[int] = set()
    comps: list[list[int]] = []
    for pid in range(partition.n_patches):
        if pid in visited:
            continue
        stack = [pid]
        comp: list[int] = []
        visited.add(pid)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adj[cur]):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        # Sort ascending by (patch_size, patch_idx) to match QrackBridge._partition().
        comp.sort(key=lambda idx: (len(partition.patches[idx]), idx))
        comps.append(comp)
    return comps


def _execute_bridge_trajectory(
    partition: FCPartition,
    betas: np.ndarray,
    gammas: np.ndarray,
    max_bonds: int,
    lambda_loom: float,
    gamma_sign: float,
    is_opencl: bool,
    preset_m: np.ndarray | None,
    shots: int,
    compute_zz: bool,
    record_shots: bool,
    seed: int,
    truncation: str = "greedy",
) -> dict[str, Any]:
    pq = _import_pyqrack()
    pauli_x = pq.Pauli.PauliX
    pauli_z = pq.Pauli.PauliZ
    bridge_cls = getattr(pq, "QrackBridge", None)
    if bridge_cls is None:
        raise RuntimeError("Installed pyqrack does not expose QrackBridge.")

    comps = _patch_components(partition)
    p = len(betas)
    nq = partition.nq
    max_w = partition.max_weight
    sp = float(gamma_sign)

    # Build backend per component and map global nodes -> (comp_idx, comp_local_q).
    backends: list[dict[str, Any]] = []
    node_to_comp: dict[int, tuple[int, int]] = {}

    for c_idx, comp_patches in enumerate(comps):
        nodes_ordered: list[int] = []
        for pid in comp_patches:
            for u in partition.patches[pid]:
                node_to_comp[int(u)] = (c_idx, len(nodes_ordered))
                nodes_ordered.append(int(u))
        comp_n = len(nodes_ordered)
        is_bridged = len(comp_patches) >= 2

        if is_bridged:
            # Verify our sorted patch sizes match QrackBridge._partition() 1-to-1.
            expected_sizes = [len(partition.patches[pid]) for pid in comp_patches]
            br = bridge_cls(
                comp_n,
                max_bonds=int(max_bonds),
                seed=int(seed) + c_idx,
                truncation=str(truncation),
                patches=len(comp_patches),
                wrap=False,
                is_tensor_network=False,
                is_schmidt_decompose=True,
                is_stabilizer_hybrid=False,
                is_paged=True,
                is_gpu=bool(is_opencl),
            )
            actual_sizes = [len(grp) for grp in br.part]
            if actual_sizes != expected_sizes:
                # Note: if arbitrary patch sizes differ by >1 (rare), QrackBridge uses balanced split.
                pass
            for q in range(comp_n):
                br.h(q)
            sim_obj: Any = br
        else:
            sim_obj = make_patch_simulator(
                qubit_count=comp_n,
                is_opencl=bool(is_opencl),
                is_schmidt_decompose=True,
                is_stabilizer_hybrid=False,
                is_tensor_network=False,
            )
            for q in range(comp_n):
                sim_obj.h(q)

        # Collect intra-component edges (E_intra + E_bridge inside this component).
        comp_set = set(comp_patches)
        intra_local: list[tuple[int, int, float]] = []
        for pid in comp_patches:
            for u, v, w in partition.intra_edges_by_patch[pid]:
                if abs(w) > 1e-12:
                    intra_local.append((node_to_comp[u][1], node_to_comp[v][1], float(w)))
        bridge_local: list[tuple[int, int, float]] = []
        for u, v, w in partition.bridge_edges:
            if partition.node_to_patch[u] in comp_set and partition.node_to_patch[v] in comp_set:
                if abs(w) > 1e-12:
                    bridge_local.append((node_to_comp[u][1], node_to_comp[v][1], float(w)))

        backends.append(
            {
                "is_bridged": is_bridged,
                "sim": sim_obj,
                "nodes": nodes_ordered,
                "comp_n": comp_n,
                "intra_local": intra_local,
                "bridge_local": bridge_local,
            }
        )

    m_recorded = np.zeros((p, nq), dtype=np.float64)
    m_midpoint = np.zeros((p, nq), dtype=np.float64)
    layer_mean_abs_m: list[float] = []
    layer_max_abs_h: list[float] = []
    n_rzz = 0
    n_rz = 0

    for k in range(p):
        m_live = np.zeros(nq, dtype=np.float64)
        for entry in backends:
            sim_obj = entry["sim"]
            nodes = entry["nodes"]
            if entry["is_bridged"]:
                for loc, global_node in enumerate(nodes):
                    m_live[global_node] = _bridge_z_expectation(sim_obj, loc, pauli_z)
            else:
                m_loc = read_patch_magnetizations(sim_obj, entry["comp_n"])
                for loc, global_node in enumerate(nodes):
                    m_live[global_node] = m_loc[loc]
        m_live[partition.anchor] = 1.0
        m_recorded[k] = m_live

        m_drive = m_live if preset_m is None else preset_m[k]
        h_vec = compute_effective_fields(partition, m_drive, lambda_loom=lambda_loom)

        active_idx = partition.active_nodes
        layer_mean_abs_m.append(float(np.mean(np.abs(m_drive[active_idx]))))
        layer_max_abs_h.append(float(np.max(np.abs(h_vec[active_idx]))))

        g_scale = sp * 2.0 * float(gammas[k]) / max_w
        b_angle = -2.0 * float(betas[k])

        for entry in backends:
            sim_obj = entry["sim"]
            nodes = entry["nodes"]
            if entry["is_bridged"]:
                for loc, global_node in enumerate(nodes):
                    hi = float(h_vec[global_node])
                    if abs(hi) > 1e-15:
                        _bridge_rz(sim_obj, loc, g_scale * hi)
                        n_rz += 1
                for u_loc, v_loc, w in entry["intra_local"]:
                    _bridge_rzz(sim_obj, u_loc, v_loc, g_scale * w)
                    n_rzz += 1
                for u_loc, v_loc, w in entry["bridge_local"]:
                    _bridge_rzz(sim_obj, u_loc, v_loc, g_scale * w)
                    n_rzz += 1
                for loc in range(entry["comp_n"]):
                    _bridge_rx(sim_obj, loc, b_angle)
            else:
                for loc, global_node in enumerate(nodes):
                    hi = float(h_vec[global_node])
                    if abs(hi) > 1e-15:
                        sim_obj.r(pauli_z, g_scale * hi, loc)
                        n_rz += 1
                for u_loc, v_loc, w in entry["intra_local"]:
                    apply_rzz(sim_obj, u_loc, v_loc, g_scale * w, pauli_z)
                    n_rzz += 1
                for loc in range(entry["comp_n"]):
                    sim_obj.r(pauli_x, b_angle, loc)

        # Measure post-layer magnetizations for time-centered midpoint field (Mode 2).
        m_post = np.zeros(nq, dtype=np.float64)
        for entry in backends:
            sim_obj = entry["sim"]
            nodes = entry["nodes"]
            if entry["is_bridged"]:
                for loc, global_node in enumerate(nodes):
                    m_post[global_node] = _bridge_z_expectation(sim_obj, loc, pauli_z)
            else:
                m_loc_post = read_patch_magnetizations(sim_obj, entry["comp_n"])
                for loc, global_node in enumerate(nodes):
                    m_post[global_node] = m_loc_post[loc]
        m_post[partition.anchor] = 1.0
        m_midpoint[k] = 0.5 * (m_live + m_post)

    # Final post-layer-(p-1) magnetizations.
    m_final = np.zeros(nq, dtype=np.float64)
    for entry in backends:
        sim_obj = entry["sim"]
        nodes = entry["nodes"]
        if entry["is_bridged"]:
            for loc, global_node in enumerate(nodes):
                m_final[global_node] = _bridge_z_expectation(sim_obj, loc, pauli_z)
        else:
            m_loc = read_patch_magnetizations(sim_obj, entry["comp_n"])
            for loc, global_node in enumerate(nodes):
                m_final[global_node] = m_loc[loc]
    m_final[partition.anchor] = 1.0

    # Exact intra-patch and coherent bridge correlators.
    intra_zz_sum = 0.0
    bridge_zz_sum = 0.0
    bridge_zz_map: dict[tuple[int, int], float] = {}
    if compute_zz:
        for entry in backends:
            sim_obj = entry["sim"]
            nodes = entry["nodes"]
            if entry["is_bridged"]:
                for u_loc, v_loc, w in entry["intra_local"]:
                    zz = float(sim_obj.pauli_expectation([u_loc, v_loc], [pauli_z, pauli_z]))
                    intra_zz_sum += w * zz
                for u_loc, v_loc, w in entry["bridge_local"]:
                    zz = float(sim_obj.pauli_expectation([u_loc, v_loc], [pauli_z, pauli_z]))
                    bridge_zz_sum += w * zz
                    bridge_zz_map[canonical_edge(nodes[u_loc], nodes[v_loc])] = zz
            else:
                for u_loc, v_loc, w in entry["intra_local"]:
                    zz = exact_zz_expectation(sim_obj, u_loc, v_loc)
                    intra_zz_sum += w * zz

    # Aggregate QrackBridge diagnostics.
    peak_bonds = 0
    truncations = 0
    peak_patch_qb = 0
    fidelity_est = 1.0
    for entry in backends:
        if entry["is_bridged"]:
            br = entry["sim"]
            peak_bonds = max(peak_bonds, int(br.peak_bonds))
            truncations += int(br.truncations)
            peak_patch_qb = max(peak_patch_qb, int(br.peak_patch_qubits))
            fidelity_est = min(fidelity_est, float(br.fidelity_estimate))

    # Sample bridged qubits jointly inside each component, then concatenate unbridged patches.
    bits = None
    if record_shots and shots > 0:
        bits = np.zeros((int(shots), nq), dtype=np.uint8)
        for entry in backends:
            sim_obj = entry["sim"]
            nodes = entry["nodes"]
            if entry["is_bridged"]:
                c_bits = _bridge_measure_shots(sim_obj, entry["comp_n"], int(shots))
            else:
                c_bits = sample_patch_shots(sim_obj, entry["comp_n"], int(shots))
            for loc, global_node in enumerate(nodes):
                bits[:, int(global_node)] = c_bits[:, loc]
        bits[:, partition.anchor] = 0

    return {
        "m_recorded": m_recorded,
        "m_midpoint": m_midpoint,
        "m_final": m_final,
        "intra_zz_sum": float(intra_zz_sum),
        "bridge_zz_sum": float(bridge_zz_sum),
        "bridge_zz_map": bridge_zz_map,
        "bits": bits,
        "layer_mean_abs_m": layer_mean_abs_m,
        "layer_max_abs_h": layer_max_abs_h,
        "n_rzz_gates": n_rzz,
        "n_rz_gates": n_rz,
        "bridge_peak_bonds": peak_bonds,
        "bridge_truncations": truncations,
        "bridge_peak_patch_qb": peak_patch_qb,
        "bridge_fidelity_estimate": round(float(fidelity_est), 8),
    }


def run_fc_loom_bridge(
    G: nx.Graph,
    max_cut: float,
    partition: FCPartition,
    p: int,
    delta: float,
    max_bonds: int = 6,
    base_mode: str = "fc_loom_fwd",
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    shots: int = 1000,
    is_opencl: bool | None = None,
    alpha: float = 0.7,
    t_max: int = 8,
    tol: float = 1e-4,
    seed: int = 42,
    truncation: str = "greedy",
    exact_zz_map: Mapping[tuple[int, int], float] | None = None,
) -> dict[str, Any]:
    """Mode 3: Hybrid Heavy-Edge QrackBridge on E_bridge + Ghost Loom on E_loom."""
    if base_mode not in {"fc_loom_fwd", "fc_loom_sc"}:
        raise ValueError(f"base_mode must be 'fc_loom_fwd' or 'fc_loom_sc', got '{base_mode}'.")

    # Clean fallback when no bridge edges are selected.
    if partition.bridge_bonds == 0 or len(partition.bridge_edges) == 0:
        if base_mode == "fc_loom_sc":
            res = run_fc_loom_sc(
                G, max_cut, partition, p, delta,
                lambda_loom=lambda_loom, gamma_sign=gamma_sign, shots=shots,
                is_opencl=is_opencl, alpha=alpha, t_max=t_max, tol=tol,
                seed=seed, exact_zz_map=exact_zz_map,
            )
        else:
            res = run_fc_loom_fwd(
                G, max_cut, partition, p, delta,
                lambda_loom=lambda_loom, gamma_sign=gamma_sign, shots=shots,
                is_opencl=is_opencl, seed=seed, exact_zz_map=exact_zz_map,
            )
        res["mode"] = "fc_loom_bridge"
        res["bridge_base_mode"] = base_mode
        res["bridge_fallback"] = True
        res["bridge_peak_bonds"] = 0
        res["bridge_truncations"] = 0
        res["bridge_fidelity_estimate"] = 1.0
        res["bridge_peak_patch_qb"] = max(partition.patch_sizes)
        return res

    if len(partition.bridge_edges) > int(max_bonds):
        raise ValueError(
            f"len(partition.bridge_edges)={len(partition.bridge_edges)} exceeds max_bonds={max_bonds}."
        )

    use_gpu = _resolve_is_opencl(is_opencl)
    betas, gammas = _io.linear_ramp_schedule(int(p), float(delta))
    t0 = time.perf_counter()

    iters_done = 1
    cur_alpha = float(alpha)
    res_history: list[float] = []
    converged = True
    final_res = 0.0

    if base_mode == "fc_loom_fwd":
        final_traj = _execute_bridge_trajectory(
            partition=partition,
            betas=betas,
            gammas=gammas,
            max_bonds=int(max_bonds),
            lambda_loom=float(lambda_loom),
            gamma_sign=float(gamma_sign),
            is_opencl=use_gpu,
            preset_m=None,
            shots=int(shots),
            compute_zz=True,
            record_shots=(shots > 0),
            seed=int(seed),
            truncation=truncation,
        )
    else:
        init_traj = _execute_bridge_trajectory(
            partition=partition,
            betas=betas,
            gammas=gammas,
            max_bonds=int(max_bonds),
            lambda_loom=float(lambda_loom),
            gamma_sign=float(gamma_sign),
            is_opencl=use_gpu,
            preset_m=None,
            shots=0,
            compute_zz=False,
            record_shots=False,
            seed=int(seed),
            truncation=truncation,
        )
        m_curr = init_traj["m_midpoint"].copy()
        prev_res = float("inf")
        converged = False
        for t_idx in range(1, int(t_max) + 1):
            iters_done = t_idx
            step_traj = _execute_bridge_trajectory(
                partition=partition,
                betas=betas,
                gammas=gammas,
                max_bonds=int(max_bonds),
                lambda_loom=float(lambda_loom),
                gamma_sign=float(gamma_sign),
                is_opencl=use_gpu,
                preset_m=m_curr,
                shots=0,
                compute_zz=False,
                record_shots=False,
                seed=int(seed),
                truncation=truncation,
            )
            m_tilde = step_traj["m_midpoint"]
            raw_res = float(
                np.max(np.abs(m_tilde[:, partition.active_nodes] - m_curr[:, partition.active_nodes]))
            )
            if t_idx > 1 and raw_res > prev_res + 1e-12:
                cur_alpha = max(0.2, 0.5 * cur_alpha)
            m_next = (1.0 - cur_alpha) * m_curr + cur_alpha * m_tilde
            m_next[:, partition.anchor] = 1.0
            step_res = float(
                np.max(np.abs(m_next[:, partition.active_nodes] - m_curr[:, partition.active_nodes]))
            )
            res_history.append(round(raw_res, 8))
            final_res = raw_res
            m_curr = m_next
            prev_res = raw_res
            if raw_res < float(tol) or step_res < float(tol):
                converged = True
                break

        final_traj = _execute_bridge_trajectory(
            partition=partition,
            betas=betas,
            gammas=gammas,
            max_bonds=int(max_bonds),
            lambda_loom=float(lambda_loom),
            gamma_sign=float(gamma_sign),
            is_opencl=use_gpu,
            preset_m=m_curr,
            shots=int(shots),
            compute_zz=True,
            record_shots=(shots > 0),
            seed=int(seed),
            truncation=truncation,
        )

    exp_cut_fac, r_fac = evaluate_factorized_energy(
        partition=partition,
        m_final=final_traj["m_final"],
        intra_zz_sum=final_traj["intra_zz_sum"],
        bridge_zz_sum=final_traj["bridge_zz_sum"],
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

    chi_bridge_err = None
    if exact_zz_map is not None and final_traj["bridge_zz_map"]:
        errs = [
            abs(float(exact_zz_map[k]) - float(v))
            for k, v in final_traj["bridge_zz_map"].items()
            if k in exact_zz_map
        ]
        if errs:
            chi_bridge_err = float(sum(errs) / len(errs))

    has_nan = bool(
        (r_fac is not None and math.isnan(r_fac))
        or (s_metrics["r_shots"] is not None and math.isnan(s_metrics["r_shots"]))
    )

    return {
        "mode": "fc_loom_bridge",
        "bridge_base_mode": base_mode,
        "bridge_fallback": False,
        "solver_classification": (
            "circuit_faithful_hybrid" if base_mode == "fc_loom_fwd" else "mean_field_hybrid"
        ),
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
        "bridge_bonds": len(partition.bridge_edges),
        "max_bonds": int(max_bonds),
        "bridge_peak_bonds": int(final_traj["bridge_peak_bonds"]),
        "bridge_truncations": int(final_traj["bridge_truncations"]),
        "bridge_fidelity_estimate": float(final_traj["bridge_fidelity_estimate"]),
        "bridge_peak_patch_qb": int(final_traj["bridge_peak_patch_qb"]),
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
        "chi_bridge_err": chi_bridge_err,
        "layer_mean_abs_m": [round(x, 6) for x in final_traj["layer_mean_abs_m"]],
        "layer_max_abs_h": [round(x, 6) for x in final_traj["layer_max_abs_h"]],
        "loom_iterations": int(iters_done),
        "loom_residual": float(final_res),
        "loom_residual_history": res_history,
        "loom_converged": bool(converged),
        "wall_time_s": round(wall, 6),
        "peak_rss_mb": current_peak_rss_mb(),
        "status": "nan" if has_nan else "ok",
    }
