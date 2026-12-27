#!/usr/bin/env python3
"""Example 01: Original Replica Ghost Loom (IBM Nighthawk r3 Multi-Chip Architecture).

Derived from:
    devices/announced/nighthawk-r3/nighthawk_qrack.py (lines 15429-15499)
    docs/The_Original_Ghost_Loom_Architecture_(arXiv_Preprint).pdf

Use Case:
    Sparse 2D multi-chiplet superconducting processors (IBM Nighthawk r3 520Q,
    two-chip r3x2 1,040Q, hypothetical clover6 720Q) joined by sparse
    point-to-point l-couplers.

Demonstrations:
    1. Local Unitarity Check (CZ * CZ = I on |+>|+>): Replica Ghost Loom
       recovers exact <X> = +1.000000; Mean-Field Loom inverts to -1.000000.
    2. Haar Random Circuit Fidelity Plateau (F_c): two 2x2 chips (8Q total)
       linked by 2 l-couplers across depths 2, 4, 6, 8 comparing Exact,
       Replica Ghost Loom, Mean-Field Loom, and Cut-Links.
    3. Ghost-Band Readout vs. Independent Product Readout (Bell pair across
       a chip-to-chip l-coupler).
    4. Quantum NUMA Single-Hop Entanglement Horizon across a 4-chip chain
       (1-hop, 2-hop, and 3-hop Bell relays).
"""

from __future__ import annotations

import argparse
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


class ReplicaGhostLoomField:
    """Two-level multi-chip simulator implementing the Original Ghost Loom.

    Mirrors nighthawk_qrack.py's ``reps()``, ``_emit1()``, and ``_layer()``:
    - ``mode='ghost'`` allocates exact quantum replicas ("ghosts") of each
      partner chip's link-anchor qubits inside the adjacent chip simulator.
    - ``mode='mean'`` keeps zero ghosts and replaces cross-chip CZ gates with
      single-qubit phase P(pi * P(1)) from the partner marginal.
    - ``mode='cut'`` drops all cross-chip CZ gates while keeping local gates.
    """

    def __init__(
        self,
        chip_sizes: Sequence[int],
        links: Sequence[tuple[int, int]],
        mode: str = "ghost",
        backend: str = "auto",
    ) -> None:
        if mode not in ("ghost", "mean", "cut"):
            raise ValueError(f"Unsupported loom mode: {mode!r}")
        self.mode = mode
        self.backend = resolve_backend(backend)
        self.chip_sizes = [int(n) for n in chip_sizes]
        self.n_chips = len(self.chip_sizes)
        self.offsets: list[int] = []
        acc = 0
        for n in self.chip_sizes:
            self.offsets.append(acc)
            acc += n
        self.total_qubits = acc

        self.chip_of: dict[int, int] = {}
        self.local_of: dict[int, int] = {}
        for c, (off, n) in enumerate(zip(self.offsets, self.chip_sizes)):
            for loc in range(n):
                g = off + loc
                self.chip_of[g] = c
                self.local_of[g] = loc

        self.links = [(int(u), int(v)) for u, v in links]
        # Map global qubit -> list of (chip_idx, local_idx) ghost replicas
        self.ghost_of: dict[int, list[tuple[int, int]]] = {}
        # Map chip_idx -> list of ghosted partner global qubits in allocation order
        self.chip_ghosts: list[list[int]] = [[] for _ in range(self.n_chips)]
        if mode == "ghost":
            for u, v in self.links:
                cu, cv = self.chip_of[u], self.chip_of[v]
                if cu == cv:
                    continue
                if v not in self.chip_ghosts[cu]:
                    g_loc = self.chip_sizes[cu] + len(self.chip_ghosts[cu])
                    self.chip_ghosts[cu].append(v)
                    self.ghost_of.setdefault(v, []).append((cu, g_loc))
                if u not in self.chip_ghosts[cv]:
                    g_loc = self.chip_sizes[cv] + len(self.chip_ghosts[cv])
                    self.chip_ghosts[cv].append(u)
                    self.ghost_of.setdefault(u, []).append((cv, g_loc))

        self.sims = [
            make_simulator(
                self.chip_sizes[c] + len(self.chip_ghosts[c]), backend=self.backend
            )
            for c in range(self.n_chips)
        ]
        self.drift_history: list[float] = []

    def reps(self, q: int) -> list[tuple[int, int]]:
        """Return owner (chip, local) plus all ghost replica (chip, local)."""
        return [(self.chip_of[q], self.local_of[q])] + self.ghost_of.get(q, [])

    def reset(self) -> None:
        for sim in self.sims:
            sim.reset_all()
        self.drift_history.clear()

    def apply_1q(self, q: int, mat: Sequence[complex]) -> None:
        for c, loc in self.reps(q):
            self.sims[c].u2x2(loc, mat)

    def apply_h(self, q: int) -> None:
        for c, loc in self.reps(q):
            self.sims[c].h(loc)

    def apply_x(self, q: int) -> None:
        for c, loc in self.reps(q):
            self.sims[c].x(loc)

    def apply_cx(self, ctrl: int, targ: int) -> None:
        """Apply CX across reps (H-CZ-H on target, preserving ghost semantics)."""
        self.apply_h(targ)
        self.apply_cz(ctrl, targ)
        self.apply_h(targ)

    def apply_cz_layer(self, edges: Sequence[tuple[int, int]]) -> None:
        """Execute a layer of CZ gates, tracking ghost drift if marginals are queried."""
        need: set[int] = set()
        for u, v in edges:
            ru = {c for c, _ in self.reps(u)}
            rv = {c for c, _ in self.reps(v)}
            if ru - rv:
                need.add(v)
            if rv - ru:
                need.add(u)

        marg: dict[int, float] = {}
        if need and self.mode != "cut":
            for q in sorted(need):
                marg[q] = self.sims[self.chip_of[q]].prob1(self.local_of[q])
            if self.mode == "ghost":
                ghosted = sorted({q for e in edges for q in e if q in self.ghost_of})
                for q in ghosted:
                    real_p = marg.get(
                        q, self.sims[self.chip_of[q]].prob1(self.local_of[q])
                    )
                    for c, g_loc in self.ghost_of[q]:
                        gp = self.sims[c].prob1(g_loc)
                        self.drift_history.append(abs(gp - real_p))

        for a, b in edges:
            self._dispatch_cz(a, b, marg)

    def apply_cz(self, a: int, b: int) -> None:
        self.apply_cz_layer([(a, b)])

    def _dispatch_cz(self, a: int, b: int, marg: dict[int, float]) -> None:
        ra = dict(self.reps(a))
        rb = dict(self.reps(b))
        for c in sorted(set(ra) | set(rb)):
            if c in ra and c in rb:
                self.sims[c].cz(ra[c], rb[c])
            elif self.mode == "cut":
                continue
            else:
                here, other = (ra[c], b) if c in ra else (rb[c], a)
                p1 = marg[other]
                self.sims[c].phase(here, math.pi * p1)

    def product_probabilities(self) -> list[float]:
        """Product distribution q(x_0, ..., x_{C-1}) = prod_c q_c(x_c) over real qubits."""
        per_chip: list[list[float]] = []
        for c in range(self.n_chips):
            real_qs = list(range(self.chip_sizes[c]))
            per_chip.append(self.sims[c].marginal_probabilities(real_qs))
        return product_distribution(per_chip)

    def ghost_band_bell_fidelity(self, q0: int, q1: int) -> float | None:
        """Return exact Bell fidelity <Phi+|rho|Phi+> inside any chip holding both qubits."""
        r0 = dict(self.reps(q0))
        r1 = dict(self.reps(q1))
        shared = sorted(set(r0) & set(r1))
        if not shared:
            return None
        c = shared[0]
        return self.sims[c].bell_fidelity(r0[c], r1[c])

    def independent_bell_fidelity(self, q0: int, q1: int) -> float:
        """Bell fidelity from independent single-qubit marginals (product state)."""
        p0 = self.sims[self.chip_of[q0]].prob1(self.local_of[q0])
        p1 = self.sims[self.chip_of[q1]].prob1(self.local_of[q1])
        # For product state rho_0 tensor rho_1, <Phi+|rho|Phi+> = 0.5*(P00+P11) + Re(rho01*rho01_b)
        # In the |+>/|0>/|1> computational-basis Bell check without cross coherence,
        # diagonal overlap is 0.5 * ((1-p0)*(1-p1) + p0*p1).
        return 0.5 * ((1.0 - p0) * (1.0 - p1) + p0 * p1)


def demo_local_unitarity(backend: str = "auto") -> dict[str, Any]:
    """Demo 1: CZ * CZ = I on |+>|+> across a single inter-chip link."""
    out: dict[str, float] = {}
    for mode in ("ghost", "mean", "cut"):
        field = ReplicaGhostLoomField([1, 1], links=[(0, 1)], mode=mode, backend=backend)
        field.apply_h(0)
        field.apply_h(1)
        field.apply_cz(0, 1)
        field.apply_cz(0, 1)
        x0 = field.sims[0].x_expectation(0)
        out[mode] = float(x0)
    return out


def demo_haar_fidelity_plateau(
    depths: Sequence[int] = (2, 4, 6, 8),
    instances: int = 3,
    seed: int = 42,
    backend: str = "auto",
) -> list[dict[str, Any]]:
    """Demo 2: Whole-distribution classical fidelity F_c on two 2x2 chips (8Q, 2 links)."""
    chip_sizes = [4, 4]
    # Chip 0: 0-1-3-2 square; Chip 1: 4-5-7-6 square
    intra_edges = [
        (0, 1), (2, 3), (0, 2), (1, 3),
        (4, 5), (6, 7), (4, 6), (5, 7),
    ]
    # 2 inter-chip l-couplers connecting facing borders
    links = [(1, 4), (3, 6)]
    color_layers = [
        [(0, 1), (2, 3), (4, 5), (6, 7)],  # color A
        [(0, 2), (1, 3), (4, 6), (5, 7)],  # color B
        [(1, 4), (3, 6)],                  # color C (l-couplers)
    ]

    rows: list[dict[str, Any]] = []
    for d in depths:
        scores: dict[str, list[float]] = {"ghost": [], "mean": [], "cut": []}
        drifts: list[float] = []
        for inst in range(instances):
            rng = random.Random(seed * 1000 + d * 31 + inst)
            layers_1q = [
                [haar_single_qubit_u(rng) for _ in range(8)] for _ in range(d)
            ]
            layers_2q = [color_layers[t % len(color_layers)] for t in range(d)]

            # Exact monolithic 8Q reference
            exact = make_simulator(8, backend=backend)
            for t in range(d):
                for q in range(8):
                    exact.u2x2(q, layers_1q[t][q])
                for a, b in layers_2q[t]:
                    exact.cz(a, b)
            p_exact = exact.probabilities()

            for mode in ("ghost", "mean", "cut"):
                fld = ReplicaGhostLoomField(
                    chip_sizes, links=links, mode=mode, backend=backend
                )
                for t in range(d):
                    for q in range(8):
                        fld.apply_1q(q, layers_1q[t][q])
                    fld.apply_cz_layer(layers_2q[t])
                q_dist = fld.product_probabilities()
                scores[mode].append(classical_fidelity(p_exact, q_dist))
                if mode == "ghost" and fld.drift_history:
                    drifts.append(sum(fld.drift_history) / len(fld.drift_history))

        rows.append(
            {
                "depth": int(d),
                "fc_ghost": sum(scores["ghost"]) / len(scores["ghost"]),
                "fc_mean": sum(scores["mean"]) / len(scores["mean"]),
                "fc_cut": sum(scores["cut"]) / len(scores["cut"]),
                "mean_ghost_drift": (sum(drifts) / len(drifts)) if drifts else 0.0,
            }
        )
    return rows


def demo_ghost_band_bell(backend: str = "auto") -> dict[str, Any]:
    """Demo 3: Bell pair (|00> + |11>)/sqrt(2) across a single l-coupler."""
    res: dict[str, Any] = {}
    for mode in ("ghost", "mean", "cut"):
        fld = ReplicaGhostLoomField([2, 2], links=[(1, 2)], mode=mode, backend=backend)
        fld.apply_h(1)
        fld.apply_cx(1, 2)
        gb = fld.ghost_band_bell_fidelity(1, 2)
        indep = fld.independent_bell_fidelity(1, 2)
        # Note: mean-field produces classical correlations (Z readout 0.5)
        res[mode] = {
            "ghost_band_bell_fidelity": gb,
            "independent_product_overlap": indep,
        }
    return res


def demo_quantum_numa_horizon(backend: str = "auto") -> list[dict[str, Any]]:
    """Demo 4: 4-chip linear chain illustrating the 1-hop Entanglement Horizon."""
    # Chip 0 (q0) - Chip 1 (q1) - Chip 2 (q2) - Chip 3 (q3)
    links = [(0, 1), (1, 2), (2, 3)]
    rows: list[dict[str, Any]] = []
    for hops in (1, 2, 3):
        target = hops
        exact = make_simulator(4, backend=backend)
        exact.h(0)
        for q in range(hops):
            exact.cx(q, q + 1)
        # Disentangle intermediate relay qubits via CNOT cascade so (0, target) is a Bell pair
        for q in range(hops - 1, 0, -1):
            exact.cx(q - 1, q)
        exact_bell = exact.bell_fidelity(0, target)

        fld = ReplicaGhostLoomField(
            [1, 1, 1, 1], links=links, mode="ghost", backend=backend
        )
        fld.apply_h(0)
        for q in range(hops):
            fld.apply_cx(q, q + 1)
        for q in range(hops - 1, 0, -1):
            fld.apply_cx(q - 1, q)

        per_chip_bell: dict[str, float] = {}
        best_sim = 0.0
        for c in range(4):
            r0 = dict(fld.reps(0))
            rt = dict(fld.reps(target))
            if c in r0 and c in rt:
                f = fld.sims[c].bell_fidelity(r0[c], rt[c])
                per_chip_bell[f"chip_{c}"] = f
                if f > best_sim:
                    best_sim = f
        if not per_chip_bell:
            best_sim = fld.independent_bell_fidelity(0, target)

        # Also check Mean-Field at the same hop distance
        mf = ReplicaGhostLoomField(
            [1, 1, 1, 1], links=links, mode="mean", backend=backend
        )
        mf.apply_h(0)
        for q in range(hops):
            mf.apply_cx(q, q + 1)
        for q in range(hops - 1, 0, -1):
            mf.apply_cx(q - 1, q)
        mf_bell = mf.independent_bell_fidelity(0, target)

        rows.append(
            {
                "hops": hops,
                "relays": hops - 1,
                "exact_bell": exact_bell,
                "ghost_best_sim_bell": best_sim,
                "ghost_holder_chips": list(per_chip_bell.keys()),
                "ghost_indep_overlap": fld.independent_bell_fidelity(0, target),
                "mean_field_overlap": mf_bell,
            }
        )
    return rows


def run_all(backend: str = "auto") -> dict[str, Any]:
    resolved = resolve_backend(backend)
    return {
        "example": "01_original_replica_ghost_loom",
        "backend": resolved,
        "local_unitarity_cz2": demo_local_unitarity(backend=resolved),
        "haar_fidelity_plateau": demo_haar_fidelity_plateau(backend=resolved),
        "ghost_band_bell": demo_ghost_band_bell(backend=resolved),
        "quantum_numa_horizon": demo_quantum_numa_horizon(backend=resolved),
    }


def _print_report(data: dict[str, Any]) -> None:
    print("=" * 74)
    print("Example 01: Original Replica Ghost Loom (nighthawk-r3 Multi-Chip Model)")
    print(f"Backend: {data['backend']}")
    print("=" * 74)

    lu = data["local_unitarity_cz2"]
    print("\n[1] Local Unitarity Check: CZ * CZ = I on |+>|+> (expected <X> = +1.000000)")
    print(f"    Replica Ghost Loom : <X> = {lu['ghost']:+.6f}")
    print(f"    Mean-Field Loom    : <X> = {lu['mean']:+.6f}  (sign inversion)")
    print(f"    Cut-Links          : <X> = {lu['cut']:+.6f}")

    print("\n[2] Haar Random Circuit Fidelity F_c (two 2x2 chips = 8Q, 2 l-couplers)")
    print(f"    {'Depth':>5} | {'Ghost Loom':>10} | {'Mean-Field':>10} | {'Cut-Links':>10} | {'Ghost Drift':>11}")
    print("    " + "-" * 58)
    for row in data["haar_fidelity_plateau"]:
        print(
            f"    {row['depth']:>5} | {row['fc_ghost']:>10.4f} | {row['fc_mean']:>10.4f} | "
            f"{row['fc_cut']:>10.4f} | {row['mean_ghost_drift']:>11.4f}"
        )

    gb = data["ghost_band_bell"]
    print("\n[3] Cross-Link Bell Pair: Ghost-Band Readout vs. Product Readout")
    print(
        f"    Ghost Loom (ghost band)      : {gb['ghost']['ghost_band_bell_fidelity']:.6f}  "
        f"(product overlap: {gb['ghost']['independent_product_overlap']:.4f})"
    )
    print(f"    Mean-Field Loom (product)    : {gb['mean']['independent_product_overlap']:.4f}")
    print(f"    Cut-Links (product)          : {gb['cut']['independent_product_overlap']:.4f}")

    print("\n[4] Quantum NUMA Single-Hop Entanglement Horizon (4-Chip Linear Chain)")
    print(f"    {'Hops':>4} | {'Exact':>6} | {'Ghost Best Sim':>14} | {'Holder Chips':<16} | {'Mean-Field':>10}")
    print("    " + "-" * 62)
    for row in data["quantum_numa_horizon"]:
        holders = ",".join(row["ghost_holder_chips"]) if row["ghost_holder_chips"] else "none"
        print(
            f"    {row['hops']:>4} | {row['exact_bell']:>6.3f} | {row['ghost_best_sim_bell']:>14.3f} | "
            f"{holders:<16} | {row['mean_field_overlap']:>10.3f}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Original Replica Ghost Loom demonstration (nighthawk-r3)."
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
