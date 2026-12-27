#!/usr/bin/env python3
"""Example 03: Hybrid Collaboration -- Ghost Loom + QrackBridge.

Derived from:
    algorithms/lr-qaoa-fc/fc_bridge_loom.py (Mode 3 Heavy-Edge QrackBridge)
    devices/announced/nighthawk-r3/nighthawk_qrack.py (Lab Bridge crossover)
    Both PDF reports in architecture/ghostloom/docs/

Demonstrations:
    1. 1-Bond R_ZZ Synthesis Verification: confirms
       (P(theta) tensor P(theta)) * CP(-2*theta) == exp(i*theta/2) * R_ZZ(theta)
       to < 1e-13, halving cross-patch bridge controlled-gate pressure.
    2. Mode 3 (fc_loom_bridge) ROI Comparison:
       - Uniform dense K_8: modest gain from small B (weight spread over O(N^2)).
       - Modular heavy-bridge K_8 (two dense 4-node clusters linked by 2 heavy
         edges w=5.0 + weak background edges w=0.15): promoting just B=2 heavy
         edges into QrackBridge + Ghost Loom recovers the coherent gap.
       - Full-bridge limit reproduces exact gauge-fixed K=1 (< 1e-10 error).
    3. Depth-vs-Bond Crossover (Replica Ghost Loom vs. Bond-Limited QrackBridge):
       shows QrackBridge is exact while entanglement < 2^b then decays under SVD
       truncation, while Replica Ghost Loom holds a depth-independent plateau.
"""

from __future__ import annotations

import argparse
import cmath
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Sequence

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from architecture.ghostloom.common import (  # noqa: E402
    PyBipartiteBridgeSim,
    PyStatevectorSim,
    classical_fidelity,
    haar_single_qubit_u,
    lr_qaoa_angles,
    make_simulator,
    resolve_backend,
    rzz_1bond_decomposition,
)

# Import Example 01 and 02 helpers cleanly via file path (numeric filenames)
def _load_sibling(filename: str, module_name: str) -> Any:
    path = Path(__file__).resolve().parent / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load sibling module {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


_EX1 = _load_sibling("01_original_replica_ghost_loom.py", "_ghostloom_ex01")
_EX2 = _load_sibling("02_gauge_fixed_mean_field_loom.py", "_ghostloom_ex02")


def demo_1bond_rzz_synthesis(theta: float = 0.73) -> dict[str, Any]:
    """Demo 1: Verify exact equivalence of 1-bond CP R_ZZ up to global phase."""
    s_ref = PyStatevectorSim(2)
    s_cp = PyStatevectorSim(2)
    for s in (s_ref, s_cp):
        s.h(0)
        s.h(1)
        s.rx(0, 0.37)
        s.rz(1, -0.41)

    s_ref.rzz(0, 1, theta)
    rzz_1bond_decomposition(s_cp, 0, 1, theta)

    # Expected global phase: exp(-i * theta / 2)
    gphase = cmath.exp(-0.5j * theta)
    max_diff = max(
        abs(a - gphase * b) for a, b in zip(s_ref.state, s_cp.state)
    )
    overlap = abs(
        sum(a.conjugate() * b for a, b in zip(s_ref.state, s_cp.state))
    ) ** 2
    return {
        "theta": theta,
        "max_amplitude_diff_after_global_phase": max_diff,
        "state_overlap": overlap,
    }


def make_modular_heavy_bridge_graph(n: int = 8) -> list[tuple[int, int, float]]:
    """Two dense 4-node clusters joined by 2 dominant heavy edges + weak seam."""
    edges: list[tuple[int, int, float]] = []
    half = n // 2
    for u in range(n):
        for v in range(u + 1, n):
            same = (u < half) == (v < half)
            if same:
                w = 1.0
            elif (u, v) in ((1, 4), (2, 5)):
                w = 5.0
            else:
                w = 0.15
            edges.append((u, v, w))
    return edges


def run_mode3_bridge_loom(
    part: Any,
    p: int,
    delta: float,
    max_bonds: int = 4,
    backend: str = "auto",
) -> dict[str, Any]:
    """Run Mode 3 (fc_loom_bridge) on a 2-patch gauge-fixed partition.

    Promoted edges in ``part.bridge_edges`` execute coherently inside a bridged
    simulator via 1-bond CP R_ZZ synthesis; remaining ``part.loom_edges`` use
    dynamic longitudinal Ghost Loom mean fields.
    """
    if len(part.patches) != 2:
        raise ValueError("Demo Mode 3 runner expects a 2-patch partition")
    p0, p1 = part.patches[0], part.patches[1]
    n_a, n_b = len(p0), len(p1)
    n_act = n_a + n_b
    g_to_br: dict[int, int] = {}
    for i, gn in enumerate(p0):
        g_to_br[gn] = i
    for j, gn in enumerate(p1):
        g_to_br[gn] = n_a + j

    resolved = resolve_backend(backend)
    if resolved == "pyqrack":
        # Lazy native PyQrack QrackBridge execution on Colab / ThereminQ hosts.
        import pyqrack  # noqa: PLC0415

        br = pyqrack.QrackBridge(
            n_act,
            max_bonds=max_bonds,
            patches=2,
            is_tensor_network=False,
        )
        # Apply minimal layer loop using native mtrx/mcmtrx/pauli_expectation
        betas, gammas = lr_qaoa_angles(p, delta)
        pz = pyqrack.Pauli.PauliZ
        h_mat = [1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0)]
        for q in range(n_act):
            br.mtrx(h_mat, q)
        m_live = [0.0] * part.nq
        m_live[part.anchor] = 1.0
        for k in range(p):
            h_vec = _EX2._effective_fields(part, m_live, lambda_loom=1.0)
            g_scale = 2.0 * gammas[k] / part.max_weight
            b_angle = -2.0 * betas[k]
            for gn, bq in g_to_br.items():
                if abs(h_vec[gn]) > 1e-15:
                    half = 0.5 * g_scale * h_vec[gn]
                    br.mtrx([cmath.exp(-1j * half), 0.0j, 0.0j, cmath.exp(1j * half)], bq)
            for pid in (0, 1):
                for u, v, w in part.intra_edges_by_patch[pid]:
                    th = g_scale * w
                    p_mat = [1.0j * 0.0 + 1.0, 0.0j, 0.0j, cmath.exp(1j * th)]
                    cp_mat = [1.0j * 0.0 + 1.0, 0.0j, 0.0j, cmath.exp(-2j * th)]
                    br.mtrx(p_mat, g_to_br[u])
                    br.mtrx(p_mat, g_to_br[v])
                    br.mcmtrx([g_to_br[u]], cp_mat, g_to_br[v])
            for u, v, w in part.bridge_edges:
                th = g_scale * w
                p_mat = [1.0j * 0.0 + 1.0, 0.0j, 0.0j, cmath.exp(1j * th)]
                cp_mat = [1.0j * 0.0 + 1.0, 0.0j, 0.0j, cmath.exp(-2j * th)]
                br.mtrx(p_mat, g_to_br[u])
                br.mtrx(p_mat, g_to_br[v])
                br.mcmtrx([g_to_br[u]], cp_mat, g_to_br[v])
            for q in range(n_act):
                half = 0.5 * b_angle
                br.mtrx([math.cos(half), -1j * math.sin(half), -1j * math.sin(half), math.cos(half)], q)
            for gn, bq in g_to_br.items():
                m_live[gn] = float(br.pauli_expectation([bq], [pz]))
        sum_w = math.fsum(w for _, _, w in part.edges)
        anchor_term = math.fsum(w * m_live[j] for j, w in part.anchor_edges)
        intra_term = math.fsum(
            w * float(br.pauli_expectation([g_to_br[u], g_to_br[v]], [pz, pz]))
            for pid in (0, 1)
            for u, v, w in part.intra_edges_by_patch[pid]
        )
        bridge_term = math.fsum(
            w * float(br.pauli_expectation([g_to_br[u], g_to_br[v]], [pz, pz]))
            for u, v, w in part.bridge_edges
        )
        loom_term = math.fsum(w * m_live[i] * m_live[j] for i, j, w in part.loom_edges)
        r_fac = 0.5 * (sum_w - anchor_term - intra_term - bridge_term - loom_term) / part.c_max
        return {
            "r_fac": r_fac,
            "truncations": int(getattr(br, "truncations", 0)),
            "fidelity_estimate": float(getattr(br, "fidelity_estimate", 1.0)),
        }

    # Pure-Python exact Schmidt-truncated bipartite bridge fallback.
    br_py = PyBipartiteBridgeSim(n_a, n_b, max_bonds=max_bonds)
    for q in range(n_act):
        br_py.h(q)
    betas, gammas = lr_qaoa_angles(p, delta)
    m_live = [0.0] * part.nq
    m_live[part.anchor] = 1.0

    for k in range(p):
        h_vec = _EX2._effective_fields(part, m_live, lambda_loom=1.0)
        g_scale = 2.0 * gammas[k] / part.max_weight
        b_angle = -2.0 * betas[k]
        for gn, bq in g_to_br.items():
            if abs(h_vec[gn]) > 1e-15:
                br_py.rz(bq, g_scale * h_vec[gn])
        for pid in (0, 1):
            for u, v, w in part.intra_edges_by_patch[pid]:
                br_py.rzz(g_to_br[u], g_to_br[v], g_scale * w)
        for u, v, w in part.bridge_edges:
            # 1-bond CP decomposition across the bridge seam
            rzz_1bond_decomposition(br_py, g_to_br[u], g_to_br[v], g_scale * w)
        for q in range(n_act):
            br_py.rx(q, b_angle)
        for gn, bq in g_to_br.items():
            m_live[gn] = br_py.z_expectation(bq)

    sum_w = math.fsum(w for _, _, w in part.edges)
    anchor_term = math.fsum(w * m_live[j] for j, w in part.anchor_edges)
    intra_term = math.fsum(
        w * br_py.zz_expectation(g_to_br[u], g_to_br[v])
        for pid in (0, 1)
        for u, v, w in part.intra_edges_by_patch[pid]
    )
    bridge_term = math.fsum(
        w * br_py.zz_expectation(g_to_br[u], g_to_br[v])
        for u, v, w in part.bridge_edges
    )
    loom_term = math.fsum(w * m_live[i] * m_live[j] for i, j, w in part.loom_edges)
    r_fac = 0.5 * (sum_w - anchor_term - intra_term - bridge_term - loom_term) / part.c_max
    return {
        "r_fac": r_fac,
        "truncations": br_py.truncations,
        "fidelity_estimate": br_py.fidelity_estimate,
    }


def demo_mode3_roi_comparison(backend: str = "auto") -> dict[str, Any]:
    """Demo 2: Uniform dense K_8 vs. modular heavy-bridge K_8 under Mode 3."""
    p = 3
    delta = 0.63
    scenarios = {
        "uniform_dense_k8": _EX2.make_weighted_kn(8, seed=2026),
        "modular_heavy_bridge_k8": make_modular_heavy_bridge_graph(8),
    }
    results: dict[str, Any] = {}

    for name, edges in scenarios.items():
        part_k1 = _EX2.build_partition(8, edges, patch_sizes=[7], method="max_weight_kl")
        r_k1 = _EX2.run_loom_fwd(part_k1, p=p, delta=delta, shots=100, seed=1, backend=backend)["r_fac"]
        part_base = _EX2.build_partition(8, edges, patch_sizes=[4, 3], method="max_weight_kl", bridge_bonds=0)
        n_cross = len(part_base.loom_edges)
        total_cross_w = math.fsum(abs(w) for _, _, w in part_base.loom_edges)
        b_sweep = []
        for b in (0, 2, 4, n_cross):
            if b > n_cross:
                continue
            pt = _EX2.build_partition(8, edges, patch_sizes=[4, 3], method="max_weight_kl", bridge_bonds=b)
            bridged_w = math.fsum(abs(w) for _, _, w in pt.bridge_edges)
            if b == 0:
                res = _EX2.run_loom_fwd(pt, p=p, delta=delta, shots=100, seed=1, backend=backend)
                r_fac = res["r_fac"]
                trunc = 0
                f_est = 1.0
            else:
                res = run_mode3_bridge_loom(pt, p=p, delta=delta, max_bonds=3, backend=backend)
                r_fac = res["r_fac"]
                trunc = res["truncations"]
                f_est = res["fidelity_estimate"]
            b_sweep.append(
                {
                    "bridge_edges_B": b,
                    "cross_weight_share": bridged_w / total_cross_w if total_cross_w > 0 else 0.0,
                    "r_fac": r_fac,
                    "gap_to_k1": r_k1 - r_fac,
                    "truncations": trunc,
                    "fidelity_estimate": f_est,
                }
            )
        results[name] = {
            "r_k1_exact": r_k1,
            "n_cross_edges": n_cross,
            "sweep": b_sweep,
        }
    return results


def demo_depth_vs_bond_crossover(
    depths: Sequence[int] = (2, 4, 6, 8, 10),
    seed: int = 19,
    backend: str = "auto",
) -> list[dict[str, Any]]:
    """Demo 3: Replica Ghost Loom plateau vs. bond-limited QrackBridge SVD decay."""
    # Two 3-qubit patches (6Q total) joined by 2 cross-patch CZ links
    links = [(2, 3), (1, 4)]
    layers = [
        [(0, 1), (3, 4)],  # color A (intra)
        [(1, 2), (4, 5)],  # color B (intra)
        [(2, 3), (1, 4)],  # color C (cross-patch)
    ]
    rows: list[dict[str, Any]] = []
    for d in depths:
        rng = random.Random(seed * 100 + d)
        l1q = [[haar_single_qubit_u(rng) for _ in range(6)] for _ in range(d)]
        l2q = [layers[t % len(layers)] for t in range(d)]

        ex = make_simulator(6, backend=backend)
        for t in range(d):
            for q in range(6):
                ex.u2x2(q, l1q[t][q])
            for a, b in l2q[t]:
                ex.cz(a, b)
        p_ex = ex.probabilities()

        gl = _EX1.ReplicaGhostLoomField([3, 3], links=links, mode="ghost", backend=backend)
        for t in range(d):
            for q in range(6):
                gl.apply_1q(q, l1q[t][q])
            gl.apply_cz_layer(l2q[t])
        fc_ghost = classical_fidelity(p_ex, gl.product_probabilities())

        br_scores: dict[str, float] = {}
        for max_b in (1, 2, 3):
            br = PyBipartiteBridgeSim(3, 3, max_bonds=max_b)
            for t in range(d):
                for q in range(6):
                    br.u2x2(q, l1q[t][q])
                for a, b in l2q[t]:
                    br.cz(a, b)
            br_scores[f"fc_bridge_b{max_b}"] = classical_fidelity(p_ex, br.probabilities())

        rows.append({"depth": int(d), "fc_ghost": fc_ghost, **br_scores})
    return rows


def run_all(backend: str = "auto") -> dict[str, Any]:
    resolved = resolve_backend(backend)
    return {
        "example": "03_hybrid_qrackbridge_collaboration",
        "backend": resolved,
        "rzz_1bond_check": demo_1bond_rzz_synthesis(),
        "mode3_roi": demo_mode3_roi_comparison(backend=resolved),
        "depth_vs_bond_crossover": demo_depth_vs_bond_crossover(backend=resolved),
    }


def _print_report(data: dict[str, Any]) -> None:
    print("=" * 78)
    print("Example 03: Hybrid Collaboration -- Ghost Loom + QrackBridge")
    print(f"Backend: {data['backend']}")
    print("=" * 78)

    rzz = data["rzz_1bond_check"]
    print("\n[1] 1-Bond CP R_ZZ Synthesis Check: (P tensor P) * CP(-2*theta)")
    print(
        f"    theta={rzz['theta']:.2f} | max amp diff={rzz['max_amplitude_diff_after_global_phase']:.3e} | "
        f"overlap={rzz['state_overlap']:.12f}"
    )

    print("\n[2] Mode 3 (fc_loom_bridge) ROI: Uniform Dense K_8 vs. Modular Heavy-Bridge K_8")
    for name, info in data["mode3_roi"].items():
        print(f"\n    Graph: {name}  (exact K=1 r_fac = {info['r_k1_exact']:.5f}, cross edges = {info['n_cross_edges']})")
        print(f"    {'B':>3} | {'Cross Wt %':>10} | {'r_fac':>8} | {'Gap to K=1':>10} | {'Truncs':>6} | {'FidEst':>7}")
        print("    " + "-" * 58)
        for row in info["sweep"]:
            print(
                f"    {row['bridge_edges_B']:>3} | {100.0 * row['cross_weight_share']:>9.1f}% | "
                f"{row['r_fac']:>8.5f} | {row['gap_to_k1']:>10.5f} | "
                f"{row['truncations']:>6} | {row['fidelity_estimate']:>7.4f}"
            )

    print("\n[3] Depth-vs-Bond Crossover (6Q = 2x3Q, 2 links, Exact SVD Bridge vs. Ghost Loom)")
    print(f"    {'Depth':>5} | {'Ghost Loom':>10} | {'Bridge b=1':>10} | {'Bridge b=2':>10} | {'Bridge b=3':>10}")
    print("    " + "-" * 56)
    for row in data["depth_vs_bond_crossover"]:
        print(
            f"    {row['depth']:>5} | {row['fc_ghost']:>10.4f} | {row['fc_bridge_b1']:>10.4f} | "
            f"{row['fc_bridge_b2']:>10.4f} | {row['fc_bridge_b3']:>10.4f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hybrid Ghost Loom + QrackBridge collaboration demonstration."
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
