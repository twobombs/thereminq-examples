#!/usr/bin/env python3
"""u1_otoc_graph.py: Visualization generator for trapped-ion U(1) OTOC benchmarks.

Reads JSONL telemetry produced by ``u1_otoc_qrack.py feasibility`` and renders a
4-panel diagnostic figure summarizing:
  A) Exact N=64 Theorem A.2.3 & Prop. B.2.1 diagonal vs. coherent interference
     decomposition + Zenodo N64_t14_seed11685 exact calibration tail anchors.
  B) PyQrack depth convergence C^(4)(t) to the late-time U(1) Haar plateau.
  C) Multi-engine PyQrack feasibility error across QrackSimulator (SV), QBDD,
     SDRP truncation, U(1) sparse sector SV, and QrackBridge (5-regular expander
     vs. 1D ring).
  D) Z_4 random phase-mask diagonal extraction & tail-anchored leakage error
     mitigation on PyQrack.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def load_jsonl(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            rec = json.loads(ln)
            sec = rec.get("section") or rec.get("cmd") or "misc"
            grouped[sec].append(rec)
    return grouped


def render_summary(data_path: Path, out_path: Path) -> None:
    sections = load_jsonl(data_path)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8), dpi=180)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # ------------------------------------------------------------------
    # Panel A: Exact N=64 Sector Decomposition + Zenodo N64 Tail Anchors
    # ------------------------------------------------------------------
    th_rows = sorted(sections.get("theory_N64", []), key=lambda r: r["q"])
    if th_rows:
        nus = np.array([r["nu"] for r in th_rows])
        c4 = np.array([r["c4"] for r in th_rows])
        c4_d = np.array([r["c4_diag"] for r in th_rows])
        c4_o = np.array([r["c4_off"] for r in th_rows])

        ax_a.axvspan(0.60, 0.80, color="#f4a261", alpha=0.16, label="Cancellation band (0.6 <= q/N <= 0.8)")
        ax_a.axvspan(0.00, 0.08, color="#457b9d", alpha=0.10)
        ax_a.axvspan(0.92, 1.00, color="#457b9d", alpha=0.10, label="Exact sector calibration tails")
        ax_a.axhline(0.0, color="#888888", lw=0.8, ls=":")

        ax_a.plot(nus, c4, color="#1d3557", lw=2.4, label=r"Total $\mathbb{E}[\mathcal{C}^{(4)}]$ (Thm A.2.3)")
        ax_a.plot(nus, c4_d, color="#2a9d8f", lw=1.9, ls="--", label=r"Diagonal walk $\mathbb{E}[\mathcal{C}^{(4)}_{\mathrm{diag}}]$")
        ax_a.plot(nus, c4_o, color="#e76f51", lw=1.9, ls="-.", label=r"Coherent interference $\mathbb{E}[\mathcal{C}^{(4)}_{\mathrm{off}}]$")

        # Highlight q=50 (Helios advantage point)
        r50 = next((r for r in th_rows if r["q"] == 50), None)
        if r50 is not None:
            ax_a.scatter([r50["nu"]], [r50["c4"]], color="#1d3557", s=45, zorder=5)
            ax_a.annotate(
                f"q=50 (Helios):\nC4={r50['c4']:+.3f}\n(diag={r50['c4_diag']:+.2f},\noff={r50['c4_off']:+.2f})",
                xy=(r50["nu"], r50["c4"]),
                xytext=(0.56, 0.25),
                fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8f0", ec="#e76f51", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
            )

        zn64 = sorted(sections.get("zenodo_n64", []), key=lambda r: r["q"])
        if zn64:
            ax_a.scatter(
                [r["nu"] for r in zn64],
                [r["val"] for r in zn64],
                marker="D",
                s=44,
                color="#b5651d",
                edgecolors="white",
                linewidths=0.6,
                zorder=6,
                label=r"Zenodo $N=64, t=14$ exact tails",
            )

        ax_a.set_xlim(-0.02, 1.02)
        ax_a.set_ylim(-0.92, 1.08)
        ax_a.set_title("A. Exact U(1) Late-Time Decomposition & Helios Advantage Band (N = 64)")
        ax_a.set_xlabel(r"Charge filling fraction $\nu = q/N$")
        ax_a.set_ylabel(r"Fourth-order OTOC $\mathcal{C}^{(4)}$")
        ax_a.legend(loc="lower left", frameon=True, framealpha=0.92)
        ax_a.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel B: PyQrack Depth Convergence to Theorem A.2.3 Plateau
    # ------------------------------------------------------------------
    d_rows = sections.get("depth_convergence", [])
    if d_rows:
        palette = {1: "#2a9d8f", 5: "#457b9d", 8: "#e76f51"}
        for q_val in sorted({r["q"] for r in d_rows}):
            sub = sorted([r for r in d_rows if r["q"] == q_val], key=lambda r: r["t"])
            ts = np.array([r["t"] for r in sub])
            vals = np.array([r["c4"] for r in sub])
            ses = np.array([r.get("c4_se", 0.0) for r in sub])
            c4_inf = sub[0]["c4_inf"]
            col = palette.get(q_val, "#333333")
            ax_b.errorbar(
                ts,
                vals,
                yerr=ses,
                marker="o",
                markersize=4.5,
                capsize=2.5,
                lw=1.9,
                color=col,
                label=f"PyQrack q={q_val} (v={q_val/10:.1f})",
            )
            ax_b.axhline(c4_inf, color=col, ls="--", lw=1.2, alpha=0.8, label=f"Thm A.2.3 q={q_val}: {c4_inf:+.3f}")

        zn34 = sections.get("zenodo_n34", [])
        if zn34:
            max_c128_err = max((r["abs_err"] for r in zn34 if r.get("ref_backend") == "smallk-dense-cpu-c128"), default=0.0)
            ax_b.text(
                0.98,
                0.04,
                f"Zenodo N=34 exact sector check:\nvs c128 ref err <= {max_c128_err:.1e}",
                transform=ax_b.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.28", fc="#f4f8fb", ec="#457b9d", lw=0.8),
            )

        ax_b.axhline(0.0, color="#888888", lw=0.7, ls=":")
        ax_b.set_title(r"B. PyQrack Approach to Late-Time Plateau (N=10, d=5 RRG, 4-seed mean)")
        ax_b.set_xlabel("Circuit depth (cycles t)")
        ax_b.set_ylabel(r"$\mathcal{C}^{(4)}(t)$")
        ax_b.set_ylim(-0.55, 1.08)
        ax_b.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)
        ax_b.grid(alpha=0.22)

    # ------------------------------------------------------------------
    # Panel C: Multi-Engine PyQrack Feasibility Error Comparison
    # ------------------------------------------------------------------
    e_rows = sections.get("engine_compare", [])
    if e_rows:
        specs = [
            ("rrg", "sector", "U(1) Sector (exact SV)", "#1d3557", "o", "-"),
            ("rrg", "qbdd", "PyQrack QBDD", "#2a9d8f", "s", "-"),
            ("rrg", "sdrp_0.15", "PyQrack SDRP (0.15, d=5 RRG)", "#f4a261", "v", "--"),
            ("rrg", "bridge_b1", "QrackBridge b=1 (d=5 RRG)", "#9b2226", "^", "-"),
            ("rrg", "bridge_b2", "QrackBridge b=2 (d=5 RRG)", "#d62828", "D", "-"),
            ("rrg", "bridge_b3", "QrackBridge b=3 (d=5 RRG, mean err 0.20)", "#ee9b00", "P", "--"),
            ("ring1d", "bridge_b3", "QrackBridge b=3 (1D ring, mean err 0.07)", "#457b9d", "X", ":"),
        ]
        for topo, eng, lbl, col, mrk, ls in specs:
            sub = sorted([r for r in e_rows if r["topology"] == topo and r["engine"] == eng], key=lambda r: r["q"])
            if not sub:
                continue
            qs = np.array([r["q"] for r in sub])
            errs = np.maximum(1e-7, np.array([r["abs_err"] for r in sub]))
            ax_c.plot(qs, errs, marker=mrk, ms=4.5, lw=1.7, ls=ls, color=col, label=lbl)

        ax_c.set_yscale("log")
        ax_c.set_ylim(5e-8, 2.0)
        ax_c.set_title(r"C. PyQrack Backend Accuracy vs. Topology & Truncation (N=10, t=6)")
        ax_c.set_xlabel("Initial charge sector q")
        ax_c.set_ylabel(r"Absolute error $|\Delta \mathcal{C}^{(4)}|$ vs. exact PyQrack SV")
        ax_c.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)
        ax_c.grid(alpha=0.25, which="both")

    # ------------------------------------------------------------------
    # Panel D: Z_4 Phase-Mask Decomposition & Tail-Anchored Mitigation
    # ------------------------------------------------------------------
    dm_rows = sorted(sections.get("decomp_mitigate", []), key=lambda r: r["q"])
    if dm_rows:
        qs = np.array([r["q"] for r in dm_rows])
        c4_ex = np.array([r["c4_exact"] for r in dm_rows])
        d_ex = np.array([r["c4_diag_exact"] for r in dm_rows])
        o_ex = np.array([r["c4_off_exact"] for r in dm_rows])
        d_z4 = np.array([r["c4_diag_z4"] for r in dm_rows])
        d_z4_se = np.array([r["c4_diag_z4_se"] for r in dm_rows])
        ps_raw = np.array([r["ps_raw"] for r in dm_rows])
        ps_mit = np.array([r["mitigated"] for r in dm_rows])

        ax_d.axhline(0.0, color="#888888", lw=0.7, ls=":")
        ax_d.plot(qs, c4_ex, color="#1d3557", lw=2.3, label=r"Exact $\mathcal{C}^{(4)}$ (PyQrack SV)")
        ax_d.plot(qs, d_ex, color="#2a9d8f", lw=1.6, ls="--", label=r"Exact $\mathcal{C}^{(4)}_{\mathrm{diag}}$ (Eq. 160)")
        ax_d.errorbar(qs, d_z4, yerr=d_z4_se, fmt="o", ms=4.2, capsize=2.2, color="#2a9d8f", label=r"$\mathbb{Z}_4$ mask estimator")
        ax_d.plot(qs, o_ex, color="#e76f51", lw=1.5, ls="-.", label=r"Coherent $\mathcal{C}^{(4)}_{\mathrm{off}}$")
        ax_d.plot(qs, ps_raw, "s:", ms=4.0, lw=1.2, color="#7b2cbf", label="Postselected noisy (p_leak=6%)")
        b_sh = dm_rows[0].get("b_shift", 0.0)
        ax_d.plot(qs, ps_mit, "^-", ms=4.5, lw=1.5, color="#38b000", label=f"Tail-calibrated ({b_sh:+.3f} LOO shift)")

        ax_d.set_title(r"D. $\mathbb{Z}_4$ Coherence Decomposition & Helios Tail Mitigation (N=10, t=8)")
        ax_d.set_xlabel("Initial charge sector q")
        ax_d.set_ylabel(r"OTOC value")
        ax_d.set_ylim(-0.65, 1.08)
        ax_d.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)
        ax_d.grid(alpha=0.22)

    fig.suptitle(
        "Trapped-Ion U(1) Charge-Conserving OTOCs (arXiv:2612.10163) on PyQrack",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved figure to {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot trapped-ion U(1) OTOC PyQrack benchmarks.")
    p.add_argument("--in", dest="inp", type=str, default=str(HERE / "data" / "u1_otoc_benchmark.jsonl"))
    p.add_argument("--out", type=str, default=str(HERE / "u1_otoc_trapped_ion_summary.png"))
    args = p.parse_args()
    render_summary(Path(args.inp), Path(args.out))


if __name__ == "__main__":
    main()
