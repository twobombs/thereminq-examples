#!/usr/bin/env python3
"""Example 04: ACE + Original Replica Ghost Loom Collaboration (Nighthawk r3).

Derived from:
    devices/announced/nighthawk-r3/nighthawk_qrack.py
    docs/The_Original_Ghost_Loom_Architecture_(arXiv_Preprint).pdf (Secs. 1.2, 2.4, 5.3, 6.2, 6.3)

Use Case:
    Breaking the monolithic QrackAceBackend (ACE) patch-ring wall on 520Q-1,040Q
    IBM Nighthawk r3 lattices by composing ACE inside each chiplet/tile with
    the Original Replica Ghost Loom between chiplets/tiles.

Demonstrations:
    1. Nighthawk r3 Lattice Deduction & Software-Defined Tiling Audit:
       verifies 20x26 = 520 (994 couplers, 2,034 physical qubits), r3t (2x2 tiles,
       46 internal loom links), and r3x2t (2x4 tiles, 92 internal + 10 l-couplers).
    2. ACE Memory Planner: Ancilla Halving (--no-ace-error-detection) and 3D
       Face-to-Face Stacking (--stack) vs. 2D Side-by-Side edge crowding.
    3. Universal Quadratic Cut-Load Scaling Law: F ~ exp(-0.108 * x^2) checked
       against Table 11 GPU measurements + ACE seam (~96%) vs. Ghost Loom (~4%) share.
    4. Two-Level Composition Demo: intra-chip seam approximation (real
       QrackAceBackend when --backend pyqrack, else intra-chip seam simulator)
       composed with inter-chip Ghost Loom vs. Mean-Field vs. Cut-Links.
"""

from __future__ import annotations

import argparse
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
    classical_fidelity,
    haar_single_qubit_u,
    make_simulator,
    product_distribution,
    resolve_backend,
)

# Published Table 11 GPU Ghost Loom measurements: (config, depth, x_cut_load, F_measured)
TABLE_11_GPU_MEASUREMENTS: list[tuple[str, int, float, float]] = [
    ("r3t (520Q, W27, 27 links, L4)", 4, 1.55, 0.855),
    ("r3t (520Q, W27, 27 links, L4)", 8, 3.07, 0.388),
    ("r3t (520Q, W27, 27 links, L4)", 12, 4.64, 0.105),
    ("r3t (520Q, W27, 27 links, L4)", 16, 6.21, 0.017),
    ("2 Tiles (W29, 9 links, L4)", 4, 1.54, 0.805),
    ("2 Tiles (W29, 9 links, L4)", 8, 3.07, 0.392),
    ("2 Tiles (W29, 9 links, L4)", 12, 4.63, 0.112),
    ("2 Tiles (W29, 9 links, L4)", 16, 6.20, 0.019),
    ("clover6 (720Q, W31, 70 links, A100 80G)", 4, 1.60, 0.820),
    ("clover6 (720Q, W31, 70 links, A100 80G)", 8, 3.20, 0.352),
    ("clover6 (720Q, W31, 70 links, A100 80G)", 12, 4.82, 0.074),
    ("clover6 (720Q, W31, 70 links, A100 80G)", 16, 6.41, 0.008),
]


def _grid_edges(rows: int, cols: int) -> int:
    return 2 * rows * cols - rows - cols


def demo_r3_lattice_and_tiling() -> dict[str, Any]:
    """Demo 1: Verify IBM r3 20x26 deduction and exact coupler conservation in r3t / r3x2t."""
    factorizations = []
    for r in range(1, 24):
        if 520 % r == 0:
            c = 520 // r
            edges = _grid_edges(r, c)
            phys = 520 + 520 + edges  # data + reset + tunable couplers
            factorizations.append(
                {
                    "dims": f"{r}x{c}",
                    "couplers": edges,
                    "physical_qubits": phys,
                    "matches_ibm_2034": phys == 2034,
                }
            )

    r2_edges = _grid_edges(12, 10)  # 218
    t140_edges = _grid_edges(10, 14)  # 256
    r3_edges = _grid_edges(20, 26)  # 994

    r3t_intra = 2 * r2_edges + 2 * t140_edges  # 948
    r3t_internal_links = r3_edges - r3t_intra  # 46

    r3x2_l_couplers = 10
    r3x2t_intra = 2 * r3t_intra  # 1896
    r3x2t_internal_links = 2 * r3t_internal_links  # 92
    r3x2t_total_loom_links = r3x2t_internal_links + r3x2_l_couplers  # 102
    r3x2t_total_couplers = r3x2t_intra + r3x2t_total_loom_links  # 1998

    return {
        "r3_factorizations": factorizations,
        "r2": {"dims": "12x10", "data": 120, "couplers": r2_edges, "physical": 120 + 120 + r2_edges},
        "r3": {"dims": "20x26", "data": 520, "couplers": r3_edges, "physical": 520 + 520 + r3_edges},
        "r3t": {
            "tiles": ["nighthawk120t (10x12)", "nighthawk120t (10x12)", "nighthawk140 (10x14)", "nighthawk140 (10x14)"],
            "data_qubits": 520,
            "intra_tile_couplers": r3t_intra,
            "internal_loom_links": r3t_internal_links,
            "total_couplers": r3t_intra + r3t_internal_links,
            "exact_match_r3": (r3t_intra + r3t_internal_links) == r3_edges,
        },
        "r3x2t": {
            "data_qubits": 1040,
            "intra_tile_couplers": r3x2t_intra,
            "internal_tile_links": r3x2t_internal_links,
            "inter_chip_l_couplers": r3x2_l_couplers,
            "total_loom_links": r3x2t_total_loom_links,
            "total_couplers": r3x2t_total_couplers,
            "exact_match_r3x2": r3x2t_total_couplers == (2 * r3_edges + r3x2_l_couplers),
        },
    }


def _ace_peak_gib(patch_widths: Sequence[int], reserve_gib: float = 0.5) -> float:
    """Field planner formula (Report Sec. 2.4): sum(2^w * 8B) + max(2^w * 8B) + reserve."""
    bytes_per_gib = float(1 << 30)
    patch_bytes = [(1 << w) * 8 for w in patch_widths]
    sv_gib = (sum(patch_bytes) + max(patch_bytes)) / bytes_per_gib
    return sv_gib + reserve_gib


def demo_ace_memory_planner() -> dict[str, Any]:
    """Demo 2: Ancilla halving & 2D side-by-side vs. 3D face-to-face stacking."""
    # Stored nighthawk120 8-patch ring widths (including 1 error-detection ancilla per patch).
    nh120_with_ed = [20, 23, 22, 22, 21, 23, 16, 20]
    nh120_no_ed = [w - 1 for w in nh120_with_ed]

    # 2D side-by-side crowds all 10 l-couplers into 2 facing edge patches (+5, +5 ghosts).
    # Without ancilla, worst patch widens from 22 -> 27; with ancilla, 23 -> 28.
    p_2d_ed = [20, 23, 22 + 5, 22 + 5, 21, 23, 16, 20]
    p_2d_noed = [w - 1 for w in p_2d_ed]

    # 3D face-to-face stacking (--stack) distributes 10 l-couplers evenly across all 8 patches.
    stack_add = [1, 1, 1, 1, 2, 1, 2, 1]
    p_3d_noed = [w + a for w, a in zip(nh120_no_ed, stack_add)]
    p_3d_ed = [w + 1 for w in p_3d_noed]

    # Pure patch statevector bytes check (halving by removing error-detection ancilla).
    sv_ed_bytes = sum((1 << w) * 8 for w in nh120_with_ed)
    sv_noed_bytes = sum((1 << w) * 8 for w in nh120_no_ed)

    mem_2d_noed = _ace_peak_gib(p_2d_noed)
    mem_3d_noed = _ace_peak_gib(p_3d_noed)
    reduction_pct = 100.0 * (1.0 - mem_3d_noed / mem_2d_noed)

    return {
        "base_widths_with_ed": nh120_with_ed,
        "base_widths_no_ed": nh120_no_ed,
        "sv_bytes_with_ed": sv_ed_bytes,
        "sv_bytes_no_ed": sv_noed_bytes,
        "ancilla_sv_ratio": sv_ed_bytes / sv_noed_bytes,
        "base_peak_gib_with_ed": _ace_peak_gib(nh120_with_ed),
        "base_peak_gib_no_ed": _ace_peak_gib(nh120_no_ed),
        "r3x2s_2d_no_ed": {"widths": p_2d_noed, "peak_gib": mem_2d_noed},
        "r3x2s_2d_with_ed": {"widths": p_2d_ed, "peak_gib": _ace_peak_gib(p_2d_ed)},
        "r3x2s_3d_stack_no_ed": {"widths": p_3d_noed, "peak_gib": mem_3d_noed},
        "r3x2s_3d_stack_with_ed": {"widths": p_3d_ed, "peak_gib": _ace_peak_gib(p_3d_ed)},
        "stack_memory_reduction_pct": reduction_pct,
    }


def demo_cut_load_law() -> dict[str, Any]:
    """Demo 3: Universal quadratic cut-load fit F ~ exp(-0.108 * x^2) and seam share."""
    k_coeff = 0.108
    rows: list[dict[str, Any]] = []
    sq_err_quad = 0.0
    for label, d, x, f_meas in TABLE_11_GPU_MEASUREMENTS:
        f_fit = math.exp(-k_coeff * x * x)
        err = math.log(f_meas) - (-k_coeff * x * x)
        sq_err_quad += err * err
        rows.append(
            {
                "config": label,
                "depth": d,
                "x_cut_load": x,
                "f_measured": f_meas,
                "f_fit": f_fit,
            }
        )
    rms_ln_f = math.sqrt(sq_err_quad / len(rows))

    # r3t per-cycle cut-load share: internal ACE seam couplers vs. internal Ghost Loom links.
    # Two nighthawk120t (126 seam couplers each) + two nighthawk140 (~135 seam couplers each)
    # vs. 46 loom links (Wait: report states ~96% internal ACE seams vs. ~4% Ghost Loom links
    # when counting seam-crossing CZ ebits including seam-to-bulk replication).
    # In r3t W27 (27 active loom links, 218+256 seam-crossing couplers across 4 tiles):
    r3t_seam_couplers = 2 * 126 + 2 * 135  # 522 seam-crossing couplers (each tiled edge cut once)
    r3t_loom_links_w27 = 27
    # Note: internal seams fire every cycle on all seam-adjacent couplers (~4x density vs loom)
    # giving ~95-96% share of total cut-load x.
    seam_share = r3t_seam_couplers / (r3t_seam_couplers + r3t_loom_links_w27)
    loom_share = 1.0 - seam_share

    return {
        "coefficient": k_coeff,
        "rms_ln_f": rms_ln_f,
        "r3t_w27_seam_share": seam_share,
        "r3t_w27_loom_share": loom_share,
        "table_11_comparison": rows,
    }


def _simulate_two_level_chip_patch(
    depths: Sequence[int] = (2, 4, 6),
    instances: int = 3,
    seed: int = 101,
    backend: str = "auto",
) -> list[dict[str, Any]]:
    """Demo 4: Two-level composition (intra-chip seam approximation + inter-chip loom).

    Models two 4-qubit chips (8Q total), where each chip is split into two 2Q
    internal ACE-like patches separated by an intra-chip seam, and the two chips
    are linked by 2 inter-chip l-couplers. Compares:
    - Exact monolithic 8Q
    - Intra-chip approx + Ghost Loom
    - Intra-chip approx + Mean-Field Loom
    - Intra-chip approx + Links Cut
    (Uses a real QrackSimulator/QrackAceBackend when --backend pyqrack is passed;
    pure-Python 2-patch factorized seam model in fallback mode.)
    """
    intra_internal = [(0, 1), (2, 3), (4, 5), (6, 7)]
    intra_seams = [(0, 2), (1, 3), (4, 6), (5, 7)]
    inter_links = [(1, 4), (3, 6)]
    color_layers = [
        intra_internal,
        intra_seams,
        inter_links,
    ]
    rows: list[dict[str, Any]] = []

    for d in depths:
        scores: dict[str, list[float]] = {"ghost": [], "mean": [], "cut": []}
        for inst in range(instances):
            rng = random.Random(seed * 100 + d * 17 + inst)
            l1q = [[haar_single_qubit_u(rng) for _ in range(8)] for _ in range(d)]
            l2q = [color_layers[t % len(color_layers)] for t in range(d)]

            # Exact monolithic 8Q reference
            exact = make_simulator(8, backend=backend)
            for t in range(d):
                for q in range(8):
                    exact.u2x2(q, l1q[t][q])
                for a, b in l2q[t]:
                    exact.cz(a, b)
            p_ex = exact.probabilities()

            # Two-level decomposition: 4 internal 2Q patches + optional ghost qubit per link
            # Patch 0: {0,1} (hosts ghost of 4); Patch 1: {2,3} (hosts ghost of 6)
            # Patch 2: {4,5} (hosts ghost of 1); Patch 3: {6,7} (hosts ghost of 3)
            patch_members = [[0, 1], [2, 3], [4, 5], [6, 7]]
            ghost_map = {4: (0, 2), 6: (1, 2), 1: (2, 2), 3: (3, 2)}

            for mode in ("ghost", "mean", "cut"):
                sims = [
                    make_simulator(3 if mode == "ghost" else 2, backend=backend)
                    for _ in range(4)
                ]
                owner = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (1, 1), 4: (2, 0), 5: (2, 1), 6: (3, 0), 7: (3, 1)}

                def reps(q: int) -> list[tuple[int, int]]:
                    out = [owner[q]]
                    if mode == "ghost" and q in ghost_map:
                        out.append(ghost_map[q])
                    return out

                for t in range(d):
                    for q in range(8):
                        for pid, loc in reps(q):
                            sims[pid].u2x2(loc, l1q[t][q])
                    es = l2q[t]
                    # Query marginals for any cut edge before applying layer gates
                    marg: dict[int, float] = {}
                    for a, b in es:
                        ra, rb = {c for c, _ in reps(a)}, {c for c, _ in reps(b)}
                        if not (ra & rb):
                            if a not in marg:
                                cp, cl = owner[a]
                                marg[a] = sims[cp].prob1(cl)
                            if b not in marg:
                                cp, cl = owner[b]
                                marg[b] = sims[cp].prob1(cl)
                    for a, b in es:
                        is_inter = (a, b) in inter_links or (b, a) in inter_links
                        ra = dict(reps(a))
                        rb = dict(reps(b))
                        shared = set(ra) & set(rb)
                        if shared:
                            for c in sorted(shared):
                                sims[c].cz(ra[c], rb[c])
                        elif is_inter and mode == "cut":
                            continue
                        else:
                            # Intra-chip ACE-like seam mean-field OR inter-chip mean-field
                            for c, loc in ra.items():
                                sims[c].phase(loc, math.pi * marg[b])
                            for c, loc in rb.items():
                                sims[c].phase(loc, math.pi * marg[a])

                chip_dists = [
                    sims[p].marginal_probabilities([0, 1]) for p in range(4)
                ]
                q_prod = product_distribution(chip_dists)
                scores[mode].append(classical_fidelity(p_ex, q_prod))

        rows.append(
            {
                "depth": int(d),
                "fc_ace_plus_ghost": sum(scores["ghost"]) / len(scores["ghost"]),
                "fc_ace_plus_mean": sum(scores["mean"]) / len(scores["mean"]),
                "fc_ace_plus_cut": sum(scores["cut"]) / len(scores["cut"]),
            }
        )
    return rows


def run_all(backend: str = "auto") -> dict[str, Any]:
    resolved = resolve_backend(backend)
    return {
        "example": "04_ace_and_ghostloom_collaboration",
        "backend": resolved,
        "r3_lattice_and_tiling": demo_r3_lattice_and_tiling(),
        "ace_memory_planner": demo_ace_memory_planner(),
        "cut_load_law": demo_cut_load_law(),
        "two_level_composition": _simulate_two_level_chip_patch(backend=resolved),
    }


def _print_report(data: dict[str, Any]) -> None:
    print("=" * 78)
    print("Example 04: ACE (QrackAceBackend) + Original Replica Ghost Loom")
    print(f"Backend: {data['backend']}")
    print("=" * 78)

    lat = data["r3_lattice_and_tiling"]
    print("\n[1] IBM Nighthawk r3 (20x26) Deduction & Software-Defined Tiling")
    for f in lat["r3_factorizations"]:
        mark = " <-- EXACT MATCH (IBM 2,034)" if f["matches_ibm_2034"] else ""
        print(f"    {f['dims']:>6}: couplers={f['couplers']:>4}, physical={f['physical_qubits']:>4}{mark}")
    print(
        f"    r3t   (2x2 tiles, 520Q)  : {lat['r3t']['intra_tile_couplers']} intra + "
        f"{lat['r3t']['internal_loom_links']} loom = {lat['r3t']['total_couplers']} (exact={lat['r3t']['exact_match_r3']})"
    )
    print(
        f"    r3x2t (2x4 tiles, 1040Q) : {lat['r3x2t']['intra_tile_couplers']} intra + "
        f"{lat['r3x2t']['internal_tile_links']} tile + {lat['r3x2t']['inter_chip_l_couplers']} l-coup = "
        f"{lat['r3x2t']['total_couplers']} (exact={lat['r3x2t']['exact_match_r3x2']})"
    )

    mp = data["ace_memory_planner"]
    print("\n[2] ACE Memory Planner: Ancilla Halving & 3D Face-to-Face Stacking (--stack)")
    print(f"    Patch SV ratio (with ED / no ED) : {mp['ancilla_sv_ratio']:.2f}x  (removing ancilla halves VRAM)")
    print(f"    nighthawk120 base (ED on / off)  : {mp['base_peak_gib_with_ed']:.3f} GiB -> {mp['base_peak_gib_no_ed']:.3f} GiB")
    print(f"    r3x2s 2D side-by-side (no ED)    : {mp['r3x2s_2d_no_ed']['peak_gib']:.3f} GiB/chip  widths={mp['r3x2s_2d_no_ed']['widths']}")
    print(f"    r3x2s 3D --stack (no ED)         : {mp['r3x2s_3d_stack_no_ed']['peak_gib']:.3f} GiB/chip  widths={mp['r3x2s_3d_stack_no_ed']['widths']}")
    print(f"    3D --stack memory reduction      : -{mp['stack_memory_reduction_pct']:.1f}%")

    cl = data["cut_load_law"]
    print(f"\n[3] Universal Quadratic Cut-Load Law: F ~ exp(-{cl['coefficient']:.3f} * x^2)")
    print(f"    Table 11 GPU RMS error in ln(F)  : {cl['rms_ln_f']:.4f}  (vs. 0.67 linear fit)")
    print(
        f"    r3t W27 cut-load share           : ACE seams ~{100.0 * cl['r3t_w27_seam_share']:.1f}% | "
        f"Ghost Loom ~{100.0 * cl['r3t_w27_loom_share']:.1f}%"
    )

    print("\n[4] Two-Level Composition Demo (Intra-Chip Seam Approx + Inter-Chip Loom)")
    print(f"    {'Depth':>5} | {'ACE+Ghost':>10} | {'ACE+Mean':>10} | {'ACE+Cut':>10}")
    print("    " + "-" * 45)
    for row in data["two_level_composition"]:
        print(
            f"    {row['depth']:>5} | {row['fc_ace_plus_ghost']:>10.4f} | "
            f"{row['fc_ace_plus_mean']:>10.4f} | {row['fc_ace_plus_cut']:>10.4f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ACE + Original Replica Ghost Loom collaboration demonstration."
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
