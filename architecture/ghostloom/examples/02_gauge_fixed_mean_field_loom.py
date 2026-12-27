#!/usr/bin/env python3
"""Example 02: Gauge-Fixed Mean-Field Ghost Loom (Dense FC LR-QAOA).

Derived from:
    algorithms/lr-qaoa-fc/ (fc_partition.py, fc_loom_engine.py, fc_verify.py)
    docs/Gauge-Fixed_Mean-Field_Ghost_Loom_and_Heavy-Edge_QrackBridge_Report.pdf

Use Case:
    Dense fully connected (K_N) weighted Max-Cut LR-QAOA with O(N^2) cross-patch
    edges (15Q-93Q in production, where 73-82% of edges cross patch boundaries).

Demonstrations:
    1. Exact Z2 Symmetry Annihilation: unpinned K_8 LR-QAOA has <Z_j> == 0
       identically at every layer, causing naive mean-field to collapse.
    2. Single-Spin Z2 Gauge Fixing: pin max-weighted-degree anchor q0 to Z = +1,
       proving exact cut isomorphism (delta C_max = 0) and non-zero m_j^(1).
    3. Weight-Aware Clustering (max_weight_kl vs. sequential) & 4-way disjoint
       edge triage with exact weight conservation (math.fsum, tol 1e-12).
    4. Mode 1 (fc_loom_fwd) vs. Mode 2 (fc_loom_sc) vs. Hard-Cut (lambda = 0)
       vs. Exact Monolithic K_8 and Gauge-Fixed K = 1.
    5. Automated Anti-Cheating Verification Protocol (Gates A-D).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from architecture.ghostloom.common import (  # noqa: E402
    canonical_edge,
    compute_r_eff,
    evaluate_cut,
    exact_maxcut_optimum,
    lr_qaoa_angles,
    make_simulator,
    pairwise_disjoint,
    resolve_backend,
)


@dataclass
class FCPartition:
    nq: int
    anchor: int
    patches: list[list[int]]
    edges: list[tuple[int, int, float]]
    max_weight: float
    c_max: float
    anchor_edges: list[tuple[int, float]]
    intra_edges_by_patch: list[list[tuple[int, int, float]]]
    bridge_edges: list[tuple[int, int, float]]
    loom_edges: list[tuple[int, int, float]]
    node_to_patch: dict[int, int]
    node_to_local: dict[int, int]


def make_weighted_kn(n: int = 8, seed: int = 2026) -> list[tuple[int, int, float]]:
    """Generate a reproducible dense weighted complete graph K_n."""
    rng = random.Random(seed)
    edges: list[tuple[int, int, float]] = []
    # Interleave two stronger sub-clusters (even vs. odd) so sequential slicing
    # cuts across heavy clusters while max_weight_kl discovers and preserves them.
    for u in range(n):
        for v in range(u + 1, n):
            same_block = (u % 2) == (v % 2)
            base = rng.uniform(0.8, 1.5) if same_block else rng.uniform(0.10, 0.55)
            w = round(base, 3)
            edges.append((u, v, w))
    return edges


def select_max_wdeg_anchor(n: int, edges: Sequence[tuple[int, int, float]]) -> int:
    deg = [0.0] * n
    for u, v, w in edges:
        deg[u] += w
        deg[v] += w
    best_u = 0
    best_d = deg[0]
    for u in range(1, n):
        if deg[u] > best_d + 1e-15:
            best_d = deg[u]
            best_u = u
    return best_u


def _weight_matrix(n: int, edges: Sequence[tuple[int, int, float]]) -> list[list[float]]:
    wmat = [[0.0] * n for _ in range(n)]
    for u, v, w in edges:
        wmat[u][v] = w
        wmat[v][u] = w
    return wmat


def _intra_weight(patches: Sequence[Sequence[int]], wmat: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for p in patches:
        for i in range(len(p)):
            u = p[i]
            for j in range(i + 1, len(p)):
                total += wmat[u][p[j]]
    return total


def partition_active_nodes(
    active: Sequence[int],
    patch_sizes: Sequence[int],
    wmat: Sequence[Sequence[float]],
    method: str = "max_weight_kl",
    seed: int = 7,
) -> list[list[int]]:
    """Partition active vertices into exact capacities using sequential or KL swaps."""
    if sum(patch_sizes) != len(active):
        raise ValueError("patch_sizes must sum to len(active)")
    nodes = list(active)
    patches: list[list[int]] = []
    idx = 0
    for cap in patch_sizes:
        patches.append(nodes[idx : idx + cap])
        idx += cap

    if method == "sequential":
        return patches
    if method != "max_weight_kl":
        raise ValueError(f"Unknown partition method: {method!r}")

    # Deterministic multi-restart Kernighan-Lin pairwise swap refinement
    # (lightweight pure-Python analogue of spectral init + multi-pass KL).
    rng = random.Random(seed)
    best_patches = [list(p) for p in patches]
    best_w = _intra_weight(best_patches, wmat)

    for restart in range(6):
        cand = list(active)
        if restart > 0:
            rng.shuffle(cand)
        cur: list[list[int]] = []
        pos = 0
        for cap in patch_sizes:
            cur.append(cand[pos : pos + cap])
            pos += cap

        improved = True
        passes = 0
        while improved and passes < 20:
            improved = False
            passes += 1
            for a in range(len(cur)):
                for b in range(a + 1, len(cur)):
                    pa, pb = cur[a], cur[b]
                    best_gain = 1e-12
                    best_pair: tuple[int, int] | None = None
                    for i, u in enumerate(pa):
                        in_u = sum(wmat[u][x] for x in pa if x != u)
                        out_u = sum(wmat[u][y] for y in pb)
                        for j, v in enumerate(pb):
                            in_v = sum(wmat[v][y] for y in pb if y != v)
                            out_v = sum(wmat[v][x] for x in pa)
                            gain = (out_u - in_u) + (out_v - in_v) - 2.0 * wmat[u][v]
                            if gain > best_gain:
                                best_gain = gain
                                best_pair = (i, j)
                    if best_pair is not None:
                        i, j = best_pair
                        pa[i], pb[j] = pb[j], pa[i]
                        improved = True
        cur_w = _intra_weight(cur, wmat)
        if cur_w > best_w + 1e-12:
            best_w = cur_w
            best_patches = [sorted(p) for p in cur]

    return best_patches


def build_partition(
    nq: int,
    edges: Sequence[tuple[int, int, float]],
    patch_sizes: Sequence[int],
    method: str = "max_weight_kl",
    bridge_bonds: int = 0,
    anchor: int | None = None,
) -> FCPartition:
    """Apply Z2 gauge fixing and strict 4-way disjoint edge triage."""
    q0 = select_max_wdeg_anchor(nq, edges) if anchor is None else int(anchor)
    active = [q for q in range(nq) if q != q0]
    wmat = _weight_matrix(nq, edges)
    patches = partition_active_nodes(active, patch_sizes, wmat, method=method)
    c_max, _ = exact_maxcut_optimum(nq, edges)
    max_w = max(abs(w) for _, _, w in edges)

    node_to_patch: dict[int, int] = {}
    node_to_local: dict[int, int] = {}
    for pid, members in enumerate(patches):
        for loc, gn in enumerate(members):
            node_to_patch[gn] = pid
            node_to_local[gn] = loc

    anchor_edges: list[tuple[int, float]] = []
    intra_by_patch: list[list[tuple[int, int, float]]] = [[] for _ in patches]
    cross_edges: list[tuple[int, int, float]] = []

    for u, v, w in edges:
        if u == q0:
            anchor_edges.append((v, w))
        elif v == q0:
            anchor_edges.append((u, w))
        elif node_to_patch[u] == node_to_patch[v]:
            intra_by_patch[node_to_patch[u]].append((u, v, w))
        else:
            cross_edges.append((u, v, w))

    # Promote top B heaviest cross-patch edges into E_bridge (sorted deterministically).
    cross_sorted = sorted(
        cross_edges, key=lambda e: (-abs(e[2]), canonical_edge(e[0], e[1]))
    )
    b_count = min(max(0, int(bridge_bonds)), len(cross_sorted))
    bridge_edges = cross_sorted[:b_count]
    loom_edges = cross_sorted[b_count:]

    # Verify strict pairwise disjointness and exact weight conservation (tol 1e-12).
    edge_sets = [
        [canonical_edge(q0, j) for j, _ in anchor_edges],
        [canonical_edge(u, v) for lst in intra_by_patch for u, v, _ in lst],
        [canonical_edge(u, v) for u, v, _ in bridge_edges],
        [canonical_edge(u, v) for u, v, _ in loom_edges],
    ]
    if not pairwise_disjoint(edge_sets):
        raise AssertionError("4-way edge triage violated pairwise disjointness")

    total_orig = math.fsum(w for _, _, w in edges)
    total_triaged = math.fsum(
        [w for _, w in anchor_edges]
        + [w for lst in intra_by_patch for _, _, w in lst]
        + [w for _, _, w in bridge_edges]
        + [w for _, _, w in loom_edges]
    )
    if abs(total_orig - total_triaged) > 1e-12:
        raise AssertionError(
            f"Weight conservation failed: {total_orig} vs {total_triaged}"
        )

    return FCPartition(
        nq=nq,
        anchor=q0,
        patches=patches,
        edges=list(edges),
        max_weight=max_w,
        c_max=c_max,
        anchor_edges=anchor_edges,
        intra_edges_by_patch=intra_by_patch,
        bridge_edges=bridge_edges,
        loom_edges=loom_edges,
        node_to_patch=node_to_patch,
        node_to_local=node_to_local,
    )


def verify_anchor_isomorphism(nq: int, edges: Sequence[tuple[int, int, float]], anchor: int) -> float:
    """Confirm fixing x_{anchor} = 0 preserves C_max exactly (delta == 0.0)."""
    c_full, _ = exact_maxcut_optimum(nq, edges)
    best_pinned = -1e30
    active = [q for q in range(nq) if q != anchor]
    for mask in range(1 << len(active)):
        full = 0
        for pos, q in enumerate(active):
            if (mask >> pos) & 1:
                full |= 1 << q
        c = evaluate_cut(full, edges)
        if c > best_pinned:
            best_pinned = c
    return abs(c_full - best_pinned)


def run_unpinned_exact(
    nq: int,
    edges: Sequence[tuple[int, int, float]],
    p: int,
    delta: float,
    gamma_sign: float = 1.0,
    backend: str = "auto",
) -> dict[str, Any]:
    """Run exact unpinned K_N LR-QAOA and measure max |<Z_j>| across layers."""
    max_w = max(abs(w) for _, _, w in edges)
    c_max, _ = exact_maxcut_optimum(nq, edges)
    betas, gammas = lr_qaoa_angles(p, delta)
    sim = make_simulator(nq, backend=backend)
    for q in range(nq):
        sim.h(q)

    max_abs_m = 0.0
    for k in range(p):
        g_scale = gamma_sign * 2.0 * gammas[k] / max_w
        for u, v, w in edges:
            sim.rzz(u, v, g_scale * w)
        for q in range(nq):
            sim.rx(q, -2.0 * betas[k])
        for q in range(nq):
            max_abs_m = max(max_abs_m, abs(sim.z_expectation(q)))

    sum_w = math.fsum(w for _, _, w in edges)
    zz_sum = math.fsum(w * sim.zz_expectation(u, v) for u, v, w in edges)
    exp_c = 0.5 * (sum_w - zz_sum)
    return {"r_exact": exp_c / c_max, "max_abs_z_expectation": max_abs_m}


def _effective_fields(
    part: FCPartition, m_vec: Sequence[float], lambda_loom: float
) -> list[float]:
    h = [0.0] * part.nq
    for j, w in part.anchor_edges:
        h[j] += w
    if abs(lambda_loom) > 1e-15:
        for i, j, w in part.loom_edges:
            h[i] += lambda_loom * w * m_vec[j]
            h[j] += lambda_loom * w * m_vec[i]
    return h


def _execute_trajectory(
    part: FCPartition,
    betas: Sequence[float],
    gammas: Sequence[float],
    lambda_loom: float,
    gamma_sign: float,
    preset_m: list[list[float]] | None,
    shots: int,
    seed: int,
    backend: str,
) -> dict[str, Any]:
    p = len(betas)
    sims = [make_simulator(len(members), backend=backend) for members in part.patches]
    for pid, sim in enumerate(sims):
        for loc in range(len(part.patches[pid])):
            sim.h(loc)

    m_live = [0.0] * part.nq
    m_live[part.anchor] = 1.0
    m_midpoint: list[list[float]] = []
    first_layer_max_m = 0.0

    for k in range(p):
        m_drive = m_live if preset_m is None else preset_m[k]
        h_vec = _effective_fields(part, m_drive, lambda_loom=lambda_loom)
        g_scale = gamma_sign * 2.0 * gammas[k] / part.max_weight
        b_angle = -2.0 * betas[k]

        for pid, sim in enumerate(sims):
            members = part.patches[pid]
            for loc, gn in enumerate(members):
                if abs(h_vec[gn]) > 1e-15:
                    sim.rz(loc, g_scale * h_vec[gn])
            for u, v, w in part.intra_edges_by_patch[pid]:
                sim.rzz(part.node_to_local[u], part.node_to_local[v], g_scale * w)
            for loc in range(len(members)):
                sim.rx(loc, b_angle)

        m_post = [0.0] * part.nq
        m_post[part.anchor] = 1.0
        for pid, sim in enumerate(sims):
            for loc, gn in enumerate(part.patches[pid]):
                m_post[gn] = sim.z_expectation(loc)
        if k == 0:
            first_layer_max_m = max(abs(m_post[q]) for q in range(part.nq) if q != part.anchor)
        m_midpoint.append([0.5 * (m_live[q] + m_post[q]) for q in range(part.nq)])
        m_live = m_post

    # Factorized expectation <C>_fac (Report Eq. 10)
    sum_w = math.fsum(w for _, _, w in part.edges)
    anchor_term = math.fsum(w * m_live[j] for j, w in part.anchor_edges)
    intra_term = 0.0
    for pid, sim in enumerate(sims):
        for u, v, w in part.intra_edges_by_patch[pid]:
            zz = sim.zz_expectation(part.node_to_local[u], part.node_to_local[v])
            intra_term += w * zz
    loom_term = math.fsum(w * m_live[i] * m_live[j] for i, j, w in part.loom_edges)
    bridge_term = math.fsum(w * m_live[i] * m_live[j] for i, j, w in part.bridge_edges)
    c_fac = 0.5 * (sum_w - anchor_term - intra_term - loom_term - bridge_term)
    r_fac = c_fac / part.c_max

    # Sampled bitstrings with anchor fixed to x_{q0} = 0
    rng = random.Random(seed)
    patch_samples = [
        sim.sample_shots(list(range(len(part.patches[pid]))), shots, rng)
        for pid, sim in enumerate(sims)
    ]
    cut_sum = 0.0
    for s in range(shots):
        full = 0
        for pid, members in enumerate(part.patches):
            pmask = patch_samples[pid][s]
            for loc, gn in enumerate(members):
                if (pmask >> loc) & 1:
                    full |= 1 << gn
        cut_sum += evaluate_cut(full, part.edges)
    r_shots = (cut_sum / shots) / part.c_max
    r_eff = compute_r_eff(r_shots, part.edges, part.c_max, shots)

    return {
        "r_fac": r_fac,
        "r_shots": r_shots,
        "r_eff": r_eff,
        "m_midpoint": m_midpoint,
        "first_layer_max_abs_m": first_layer_max_m,
    }


def run_loom_fwd(
    part: FCPartition,
    p: int,
    delta: float,
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    shots: int = 400,
    seed: int = 123,
    backend: str = "auto",
) -> dict[str, Any]:
    betas, gammas = lr_qaoa_angles(p, delta)
    return _execute_trajectory(
        part, betas, gammas, lambda_loom, gamma_sign, None, shots, seed, backend
    )


def run_loom_sc(
    part: FCPartition,
    p: int,
    delta: float,
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    max_iters: int = 8,
    alpha0: float = 0.7,
    tol: float = 1e-4,
    shots: int = 400,
    seed: int = 123,
    backend: str = "auto",
) -> dict[str, Any]:
    """Mode 2: Damped self-consistent fixed-point Ghost Loom solver."""
    betas, gammas = lr_qaoa_angles(p, delta)
    init = _execute_trajectory(
        part, betas, gammas, lambda_loom, gamma_sign, None, shots, seed, backend
    )
    m_cur = init["m_midpoint"]
    alpha = alpha0
    prev_res = float("inf")
    iters_run = 0
    res_dict = init
    for it in range(1, max_iters + 1):
        iters_run = it
        res_dict = _execute_trajectory(
            part, betas, gammas, lambda_loom, gamma_sign, m_cur, shots, seed + it, backend
        )
        m_new = res_dict["m_midpoint"]
        residual = max(
            abs(m_new[k][q] - m_cur[k][q]) for k in range(p) for q in range(part.nq)
        )
        if residual < tol:
            break
        if residual > prev_res:
            alpha = max(0.2, 0.5 * alpha)
        prev_res = residual
        m_cur = [
            [(1.0 - alpha) * m_cur[k][q] + alpha * m_new[k][q] for q in range(part.nq)]
            for k in range(p)
        ]
    res_dict["sc_iters"] = iters_run
    return res_dict


def run_all(backend: str = "auto") -> dict[str, Any]:
    resolved = resolve_backend(backend)
    nq = 8
    delta = 0.63
    depths = (3, 5, 7)
    edges = make_weighted_kn(nq, seed=2026)
    anchor = select_max_wdeg_anchor(nq, edges)
    iso_diff = verify_anchor_isomorphism(nq, edges, anchor)

    # Build K=1 (exact gauge-fixed), KL 2-patch (4+3=7 active), and sequential 2-patch
    part_k1 = build_partition(nq, edges, patch_sizes=[nq - 1], method="max_weight_kl")
    part_kl = build_partition(nq, edges, patch_sizes=[4, 3], method="max_weight_kl")
    part_seq = build_partition(nq, edges, patch_sizes=[4, 3], method="sequential")

    total_w = math.fsum(w for _, _, w in edges)
    kl_intra_w = math.fsum(w for lst in part_kl.intra_edges_by_patch for _, _, w in lst)
    seq_intra_w = math.fsum(w for lst in part_seq.intra_edges_by_patch for _, _, w in lst)

    unpinned_p3 = run_unpinned_exact(nq, edges, p=3, delta=delta, backend=resolved)
    table: list[dict[str, Any]] = []
    loom_lifts: list[float] = []
    kl_lifts: list[float] = []
    neg_controls: list[float] = []
    gate_a_shifts: list[float] = []
    overshoot_fwd = False
    overshoot_sc = False

    for p in depths:
        ex = run_unpinned_exact(nq, edges, p=p, delta=delta, backend=resolved)
        k1 = run_loom_fwd(part_k1, p=p, delta=delta, shots=300, seed=10 + p, backend=resolved)
        fwd = run_loom_fwd(part_kl, p=p, delta=delta, lambda_loom=1.0, shots=300, seed=20 + p, backend=resolved)
        hard = run_loom_fwd(part_kl, p=p, delta=delta, lambda_loom=0.0, shots=300, seed=30 + p, backend=resolved)
        seq = run_loom_fwd(part_seq, p=p, delta=delta, lambda_loom=1.0, shots=300, seed=40 + p, backend=resolved)
        sc = run_loom_sc(part_kl, p=p, delta=delta, lambda_loom=1.0, shots=300, seed=50 + p, backend=resolved)
        neg = run_loom_fwd(part_kl, p=p, delta=delta, lambda_loom=1.0, gamma_sign=-1.0, shots=300, seed=60 + p, backend=resolved)

        gate_a_shifts.append(k1["r_fac"] - ex["r_exact"])
        loom_lifts.append(fwd["r_fac"] - hard["r_fac"])
        kl_lifts.append(fwd["r_fac"] - seq["r_fac"])
        neg_controls.append(neg["r_eff"])
        if fwd["r_fac"] > ex["r_exact"] + 1e-4:
            overshoot_fwd = True
        if sc["r_fac"] > ex["r_exact"] + 1e-4:
            overshoot_sc = True

        table.append(
            {
                "p": p,
                "r_exact": ex["r_exact"],
                "r_k1": k1["r_fac"],
                "r_fwd": fwd["r_fac"],
                "r_fwd_shots": fwd["r_shots"],
                "r_sc": sc["r_fac"],
                "sc_iters": sc["sc_iters"],
                "r_hard_cut": hard["r_fac"],
                "r_seq": seq["r_fac"],
                "neg_r_eff": neg["r_eff"],
                "first_layer_max_abs_m": fwd["first_layer_max_abs_m"],
            }
        )

    gates = {
        "gate_a_anchor_shifts": gate_a_shifts,
        "gate_a_bounded": all(abs(x) <= 1.0 / nq + 0.05 for x in gate_a_shifts),
        "gate_b_max_neg_r_eff": max(neg_controls),
        "gate_b_pass": all(x < 0.0 for x in neg_controls),
        "gate_c_fwd_tag": (
            "Gauge-Fixed Mean-Field Loom (O(1/N) anchor shift vs unpinned K_N)"
            if overshoot_fwd
            else "Circuit-Faithful (<= exact unpinned K_N)"
        ),
        "gate_c_sc_tag": (
            "Mean-Field Iterative Solver" if overshoot_sc else "Within exact K_N bound"
        ),
        "gate_d_mean_loom_lift": sum(loom_lifts) / len(loom_lifts),
        "gate_d_mean_kl_vs_seq": sum(kl_lifts) / len(kl_lifts),
        "gate_d_pass": (sum(loom_lifts) > 0.0) and (sum(kl_lifts) > 0.0),
    }

    return {
        "example": "02_gauge_fixed_mean_field_loom",
        "backend": resolved,
        "nq": nq,
        "delta": delta,
        "c_max": part_kl.c_max,
        "anchor": anchor,
        "anchor_iso_diff": iso_diff,
        "z2_annihilation_max_abs_z": unpinned_p3["max_abs_z_expectation"],
        "partition_stats": {
            "total_weight": total_w,
            "kl_intra_weight": kl_intra_w,
            "seq_intra_weight": seq_intra_w,
            "kl_weight_share": kl_intra_w / total_w,
            "seq_weight_share": seq_intra_w / total_w,
            "n_anchor_edges": len(part_kl.anchor_edges),
            "n_intra_edges": sum(len(x) for x in part_kl.intra_edges_by_patch),
            "n_loom_edges": len(part_kl.loom_edges),
        },
        "sweeps": table,
        "gates": gates,
    }


def _print_report(data: dict[str, Any]) -> None:
    print("=" * 78)
    print("Example 02: Gauge-Fixed Mean-Field Ghost Loom (Dense K_8 Weighted Max-Cut)")
    print(f"Backend: {data['backend']} | C_max = {data['c_max']:.3f} | delta = {data['delta']}")
    print("=" * 78)

    ps = data["partition_stats"]
    print("\n[1] Z2 Symmetry Annihilation vs. Exact Single-Spin Gauge Fixing")
    print(f"    Unpinned K_8 max |<Z_j>| across layers : {data['z2_annihilation_max_abs_z']:.3e} (vanishes!)")
    print(f"    Anchor q0 = {data['anchor']} pinned to Z=+1 | iso_diff = {data['anchor_iso_diff']:.3e}")
    print(f"    First-layer max |m_j^(1)| after fixing : {data['sweeps'][0]['first_layer_max_abs_m']:.4f} (seeded!)")

    print("\n[2] Weight-Aware Partitioning (4+3 active split) & 4-Way Edge Triage")
    print(
        f"    KL intra-patch weight  : {ps['kl_intra_weight']:.3f} / {ps['total_weight']:.3f} "
        f"({100.0 * ps['kl_weight_share']:.1f}%)"
    )
    print(
        f"    Sequential intra weight: {ps['seq_intra_weight']:.3f} / {ps['total_weight']:.3f} "
        f"({100.0 * ps['seq_weight_share']:.1f}%)"
    )
    print(
        f"    Edge counts: E_anchor={ps['n_anchor_edges']}, E_intra={ps['n_intra_edges']}, "
        f"E_loom={ps['n_loom_edges']} (disjoint, conserved < 1e-12)"
    )

    print("\n[3] LR-QAOA Modes Comparison (r_fac vs. Exact Unpinned K_8 & Gauge-Fixed K=1)")
    print(
        f"    {'p':>2} | {'Exact':>7} | {'K=1':>7} | {'Mode1':>7} | {'Mode2':>7} | "
        f"{'HardCut':>7} | {'Seq':>7} | {'-gamma r_eff':>12}"
    )
    print("    " + "-" * 74)
    for row in data["sweeps"]:
        print(
            f"    {row['p']:>2} | {row['r_exact']:>7.4f} | {row['r_k1']:>7.4f} | "
            f"{row['r_fwd']:>7.4f} | {row['r_sc']:>7.4f} | {row['r_hard_cut']:>7.4f} | "
            f"{row['r_seq']:>7.4f} | {row['neg_r_eff']:>12.4f}"
        )

    g = data["gates"]
    print("\n[4] Automated Verification Protocol (Gates A-D)")
    print(f"    Gate A (anchor shift bounded) : {g['gate_a_bounded']}  shifts={[round(x, 4) for x in g['gate_a_anchor_shifts']]}")
    print(f"    Gate B (-gamma neg control)   : {g['gate_b_pass']}  max r_eff={g['gate_b_max_neg_r_eff']:.4f}")
    print(f"    Gate C Mode 1 classification  : {g['gate_c_fwd_tag']}")
    print(f"    Gate C Mode 2 classification  : {g['gate_c_sc_tag']}")
    print(
        f"    Gate D (ablations)            : {g['gate_d_pass']}  "
        f"mean loom lift={g['gate_d_mean_loom_lift']:+.4f}, mean KL lift={g['gate_d_mean_kl_vs_seq']:+.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gauge-Fixed Mean-Field Ghost Loom demonstration (lr-qaoa-fc)."
    )
    parser.add_argument(
        "--backend", choices=("auto", "python", "pyqrack"), default="auto"
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()
    data = run_all(backend=args.backend)
    if args.json:
        print(json.dumps(data, indent=2))
    else:
        _print_report(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
