#!/usr/bin/env python3
"""u1_otoc_graph.py: Multi-figure & CLI-log visualizer for trapped-ion U(1) OTOCs.

Accepts JSONL files (from ``u1_otoc_qrack.py feasibility|theory|run|decomp|mitigate|zenodo``),
CSV tables (``N34_seed11685/values.csv``), or captured raw CLI stdout logs (``.log``/``.txt``),
and renders:

  * Executive 4-panel summary poster (``--out``, default ``u1_otoc_trapped_ion_summary.png``)
  * Standalone publication figure suite (``--save DIR``, ``--figs all|1-6``):
      01_u1_theory_sector_decomposition.png   -- Exact Theorem A.2.3 & Prop. B.2.1 + Hilbert weights
      02_zenodo_n34_n64_validation.png        -- Zenodo N34 values.csv (t=10..50) & N64 Helios tails
      03_pyqrack_3d_otoc_landscape.png        -- 3D surface & 2D contour of PyQrack C^(4)(q, t)
      04_pyqrack_engine_feasibility_scaling.png -- Multi-engine error, QBDD dome & N<=36/64 memory
      05_z4_coherence_and_helios_mitigation.png -- Z_4 MC convergence inset & tail-anchored mitigation
      06_trapped_ion_rrg_and_lightcone.png    -- d=5 edge-colored RRG & Appendix D.1 RZZ pruning
  * Optional summary metrics CSV (``--csv PATH``)
  * Automated rendering & parser check (``--selftest``)
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np

HERE = Path(__file__).resolve().parent


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
        }
    )


# ==============================================================================
# Input Parsers: JSONL, CSV, and Raw CLI Stdout Logs
# ==============================================================================

def parse_cli_stdout_log(text: str) -> Dict[str, List[Dict[str, Any]]]:
    """Parse captured stdout text from u1_otoc_qrack.py subcommands into graph sections."""
    grouped: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    mode: Optional[str] = None
    ctx: Dict[str, Any] = {}
    theory_buf: List[Dict[str, Any]] = []

    def _flush_theory() -> None:
        if not theory_buf:
            return
        n_est = 64
        for item in theory_buf:
            if item["q"] > 0 and item["nu"] > 0:
                n_est = round(item["q"] / item["nu"])
                break
        sec_name = "theory_N64" if n_est == 64 else "theory_scan"
        for item in theory_buf:
            item["section"] = sec_name
            item["N"] = n_est
            grouped[sec_name].append(item)
        theory_buf.clear()

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue

        # Header detectors
        if ln.startswith("q ") and "C2_inf" in ln and "C4_off" in ln:
            _flush_theory()
            mode = "theory"
            continue
        m_run = re.match(
            r"Circuit N=(\d+), t=(\d+), k=(\d+), topo=([A-Za-z0-9_]+)\(d=(\d+)\), qm=(\d+), qb=(\d+), diam=(\d+), engine=([A-Za-z0-9_]+)",
            ln,
        )
        if m_run:
            _flush_theory()
            mode = "run"
            ctx = {
                "N": int(m_run.group(1)),
                "t": int(m_run.group(2)),
                "k": int(m_run.group(3)),
                "topology": m_run.group(4),
                "degree": int(m_run.group(5)),
                "qm": int(m_run.group(6)),
                "qb": int(m_run.group(7)),
                "engine": m_run.group(9),
            }
            continue
        m_dec = re.match(
            r"N=(\d+), t=(\d+), q=(\d+): C4=([+-]?[\d.]+) \(th=([+-]?[\d.]+)\), "
            r"C4_diag\(Z4 MC, M=(\d+)\)=([+-]?[\d.]+)\+-([+-]?[\d.]+), "
            r"C4_diag\(exact Eq\.160\)=([+-]?[\d.]+) \(th=([+-]?[\d.]+)\), "
            r"C4_off=([+-]?[\d.]+) \(th=([+-]?[\d.]+)\)",
            ln,
        )
        if m_dec:
            _flush_theory()
            mode = "decomp"
            grouped["decomp_single"].append(
                {
                    "cmd": "decomp",
                    "section": "decomp_single",
                    "N": int(m_dec.group(1)),
                    "t": int(m_dec.group(2)),
                    "q": int(m_dec.group(3)),
                    "c4": float(m_dec.group(4)),
                    "c4_th": float(m_dec.group(5)),
                    "masks": int(m_dec.group(6)),
                    "c4_diag_mc": float(m_dec.group(7)),
                    "c4_diag_se": float(m_dec.group(8)),
                    "c4_diag_exact": float(m_dec.group(9)),
                    "c4_diag_th": float(m_dec.group(10)),
                    "c4_off_exact": float(m_dec.group(11)),
                    "c4_off_th": float(m_dec.group(12)),
                }
            )
            continue
        m_mit = re.match(r"Helios mitigation simulation \(N=(\d+), t=(\d+),", ln)
        if m_mit:
            _flush_theory()
            mode = "mitigate"
            ctx = {"N": int(m_mit.group(1)), "t": int(m_mit.group(2)), "b_shift": 0.0}
            continue
        m_shift = re.match(r"Calibrated additive shift b = ([+-]?[\d.]+)", ln)
        if m_shift and mode == "mitigate":
            ctx["b_shift"] = float(m_shift.group(1))
            continue
        if "=== Zenodo N34_seed11685" in ln:
            _flush_theory()
            mode = "zenodo_n34"
            continue
        if "=== Zenodo N64_t14_seed11685" in ln:
            _flush_theory()
            mode = "zenodo_n64"
            continue

        # Table rows by active mode
        if mode == "theory":
            m_tr = re.match(
                r"^(\d+)\s+([\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([\d.]+)$",
                ln,
            )
            if m_tr:
                q_v, nu_v = int(m_tr.group(1)), float(m_tr.group(2))
                theory_buf.append(
                    {
                        "section": "theory_scan",
                        "N": 0,
                        "q": q_v,
                        "nu": nu_v,
                        "z_psi": 1,
                        "D_q": round(10 ** float(m_tr.group(7))),
                        "c2": float(m_tr.group(3)),
                        "c4": float(m_tr.group(4)),
                        "c4_diag": float(m_tr.group(5)),
                        "c4_off": float(m_tr.group(6)),
                    }
                )
        elif mode == "run":
            m_rr = re.match(r"^(\d+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([\d.]+)$", ln)
            if m_rr:
                q_v = int(m_rr.group(1))
                grouped["run_scan"].append(
                    {
                        "section": "run_scan",
                        "N": ctx["N"],
                        "t": ctx["t"],
                        "k": ctx["k"],
                        "topology": ctx["topology"],
                        "engine": ctx["engine"],
                        "q": q_v,
                        "nu": q_v / max(1, ctx["N"]),
                        "val": float(m_rr.group(2)),
                        "theory": float(m_rr.group(3)),
                        "diff": float(m_rr.group(4)),
                        "seconds": float(m_rr.group(5)),
                    }
                )
        elif mode == "mitigate":
            m_mr = re.match(r"^(\d+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([\d.]+)$", ln)
            if m_mr:
                grouped["mitigate_scan"].append(
                    {
                        "section": "mitigate_scan",
                        "N": ctx["N"],
                        "t": ctx["t"],
                        "q": int(m_mr.group(1)),
                        "c4_exact": float(m_mr.group(2)),
                        "ps_raw": float(m_mr.group(3)),
                        "mitigated": float(m_mr.group(4)),
                        "survival_rate": float(m_mr.group(5)) / 100.0,
                        "b_shift": ctx.get("b_shift", 0.0),
                    }
                )
        elif mode == "zenodo_n34":
            m_z34 = re.match(
                r"^(C[24])\s+(\d+)\s+(\d+)\s+(\w+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+([\d.eE+-]+)\s+(\S+)$",
                ln,
            )
            if m_z34:
                grouped["zenodo_n34"].append(
                    {
                        "section": "zenodo_n34",
                        "order": m_z34.group(1),
                        "t": int(m_z34.group(2)),
                        "q": int(m_z34.group(3)),
                        "val": float(m_z34.group(5)),
                        "ref_csv": float(m_z34.group(6)),
                        "abs_err": float(m_z34.group(7)),
                        "ref_backend": m_z34.group(8),
                    }
                )
        elif mode == "zenodo_n64":
            m_z64 = re.match(r"^(\d+)\s+([+-]?[\d.]+)\s+([+-]?[\d.]+)\s+(\d+)\s+([\d.]+)$", ln)
            if m_z64:
                qv = int(m_z64.group(1))
                grouped["zenodo_n64"].append(
                    {
                        "section": "zenodo_n64",
                        "N": 64,
                        "t": 14,
                        "q": qv,
                        "nu": qv / 64.0,
                        "val": float(m_z64.group(2)),
                        "c4_inf": float(m_z64.group(3)),
                        "peak_states": int(m_z64.group(4)),
                        "seconds": float(m_z64.group(5)),
                    }
                )
    _flush_theory()
    return grouped


def load_inputs(paths: Sequence[Path]) -> Dict[str, List[Dict[str, Any]]]:
    """Load and merge one or more JSONL, CSV, or raw CLI stdout log files."""
    grouped: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for path in paths:
        suf = path.suffix.lower()
        if suf == ".csv":
            with path.open("r", encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    qv = int(row["q"])
                    grouped["zenodo_n34_csv"].append(
                        {
                            "section": "zenodo_n34_csv",
                            "N": 34,
                            "order": row["order"],
                            "t": int(row["t"]),
                            "q": qv,
                            "nu": qv / 34.0,
                            "val": float(row["value"]),
                            "ref_backend": row.get("engine", "csv"),
                        }
                    )
            continue

        text = path.read_text(encoding="utf-8")
        # Try JSONL first if first non-empty line starts with '{'
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        if suf == ".jsonl" or first_line.startswith("{"):
            for ln in text.splitlines():
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                sec = rec.get("section") or rec.get("cmd") or "misc"
                if sec == "theory":
                    sec = "theory_N64" if rec.get("N") == 64 else "theory_scan"
                elif sec == "run":
                    sec = "run_scan"
                elif sec == "mitigate":
                    sec = "mitigate_scan"
                elif sec == "decomp":
                    sec = "decomp_single"
                grouped[sec].append(rec)
        else:
            parsed = parse_cli_stdout_log(text)
            for k, lst in parsed.items():
                grouped[k].extend(lst)
    return grouped


# ==============================================================================
# Individual Figure Renderers (01..06 + Executive Summary)
# ==============================================================================

def render_fig01_theory(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """01: Exact U(1) Theorem A.2.1/A.2.3 & Prop B.2.1 curves + Hilbert complexity & weights."""
    rows = sections.get("theory_N64") or sections.get("theory_scan") or []
    rows = sorted(rows, key=lambda r: r["q"])
    if not rows:
        return
    N = int(rows[0].get("N", len(rows)))
    nus = np.array([r["nu"] for r in rows])
    c2 = np.array([r["c2"] for r in rows])
    c4 = np.array([r["c4"] for r in rows])
    c4_d = np.array([r["c4_diag"] for r in rows])
    c4_o = np.array([r["c4_off"] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=180)
    # Left panel: exact vs thermo curves
    ax1.axvspan(0.60, 0.80, color="#f4a261", alpha=0.16, label="Coherent cancellation band [0.6, 0.8]")
    ax1.axvspan(0.00, 0.08, color="#457b9d", alpha=0.09)
    ax1.axvspan(0.92, 1.00, color="#457b9d", alpha=0.09, label="Exact sparse tails")
    ax1.axhline(0.0, color="#888888", lw=0.8, ls=":")

    ax1.plot(nus, c2, color="#6c757d", lw=1.7, ls=":", label=r"$\mathbb{E}[\mathcal{C}^{(2)}]$ (Thm A.2.1)")
    ax1.plot(nus, c4, color="#1d3557", lw=2.5, label=r"$\mathbb{E}[\mathcal{C}^{(4)}]$ (Thm A.2.3)")
    ax1.plot(nus, c4_d, color="#2a9d8f", lw=1.9, ls="--", label=r"Diagonal walk $\mathbb{E}[\mathcal{C}^{(4)}_{\mathrm{diag}}]$")
    ax1.plot(nus, c4_o, color="#e76f51", lw=1.9, ls="-.", label=r"Coherent $\mathbb{E}[\mathcal{C}^{(4)}_{\mathrm{off}}]$")

    # Thermodynamic limit Eq. (168) dashed thin overlay
    nu_grid = np.linspace(0.0, 1.0, 200)
    mu_g = 1.0 - 2.0 * nu_grid
    c4_thermo = mu_g**2 + mu_g * (1.0 - mu_g**2)
    ax1.plot(nu_grid, c4_thermo, color="#000000", lw=0.9, alpha=0.45, ls="--", label=r"$N\to\infty$ Eq. (168) limit")

    # Highlight q=50 if N=64, else max-cancellation point above half filling
    if N == 64:
        r_hi = next((r for r in rows if r["q"] == 50), None)
    else:
        above = [r for r in rows if 0.6 <= r["nu"] <= 0.85]
        r_hi = above[len(above) // 2] if above else None
    if r_hi is not None:
        ax1.scatter([r_hi["nu"]], [r_hi["c4"]], color="#1d3557", s=45, zorder=5)
        ax1.annotate(
            f"q={r_hi['q']}/{N}:\nC4={r_hi['c4']:+.3f}\n(diag={r_hi['c4_diag']:+.2f}, off={r_hi['c4_off']:+.2f})",
            xy=(r_hi["nu"], r_hi["c4"]),
            xytext=(0.50, 0.35),
            fontsize=8.2,
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff8f0", ec="#e76f51", lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
        )

    run_rows = [r for r in sections.get("run_scan", []) if r.get("N") == N and r.get("k", 2) == 2]
    if run_rows:
        ax1.scatter(
            [r["nu"] for r in run_rows],
            [r["val"] for r in run_rows],
            color="#d62828",
            marker="x",
            s=42,
            zorder=6,
            label=f"Measured CLI run ({run_rows[0]['engine']})",
        )

    ax1.set_title(f"A. Exact Sector-Wise Haar Expectation (N = {N})")
    ax1.set_xlabel(r"Charge filling fraction $\nu = q/N$")
    ax1.set_ylabel("Expectation value")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.98, 1.08)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax1.grid(alpha=0.22)

    # Right panel: Sector weights w_{q+-2, q} and log10(D_q)
    d_logs = np.array([math.log10(max(1, r.get("D_q", math.comb(N, r["q"])))) for r in rows])
    w_m2 = np.array([r.get("w_pm", [0.0, 1.0, 0.0])[0] for r in rows])
    w_q = np.array([r.get("w_pm", [0.0, 1.0, 0.0])[1] for r in rows])
    w_p2 = np.array([r.get("w_pm", [0.0, 1.0, 0.0])[2] for r in rows])

    ax2.plot(nus, w_q, color="#1d3557", lw=2.2, label=r"Same-sector return $w_q$")
    ax2.plot(nus, w_p2, color="#2a9d8f", lw=1.8, ls="--", label=r"Particle gain $w_{q+2}$")
    ax2.plot(nus, w_m2, color="#e76f51", lw=1.8, ls="-.", label=r"Particle loss $w_{q-2}$")
    ax2.set_title(f"B. Echo Sector Weights & Hilbert Complexity (N = {N})")
    ax2.set_xlabel(r"Charge filling fraction $\nu = q/N$")
    ax2.set_ylabel("Transition weight w")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.04, 1.06)
    ax2.grid(alpha=0.22)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(nus, d_logs, color="#7b2cbf", lw=2.0, alpha=0.85, label=r"$\log_{10} D_q = \log_{10}\binom{N}{q}$")
    ax2_r.fill_between(nus, 0.0, d_logs, color="#7b2cbf", alpha=0.07)
    ax2_r.set_ylabel(r"Sector dimension $\log_{10}\binom{N}{q}$", color="#7b2cbf")
    ax2_r.tick_params(axis="y", colors="#7b2cbf")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(f"U(1) Charge-Conserving OTOC Analytical Structure (arXiv:2612.10163, N={N})", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_fig02_zenodo(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """02: Zenodo N34_seed11685 (values.csv) curves, error by backend, and N64 Helios tails."""
    csv_rows = sections.get("zenodo_n34_csv", [])
    z34 = sections.get("zenodo_n34", [])
    z64 = sorted(sections.get("zenodo_n64", []), key=lambda r: r["q"])
    if not (csv_rows or z34 or z64):
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel A: N34 C4 curves from values.csv across t
    c4_csv = [r for r in csv_rows if r.get("order") == "C4"]
    t_vals = sorted({r["t"] for r in c4_csv})
    cmap = plt.cm.viridis(np.linspace(0.15, 0.92, max(1, len(t_vals))))
    for idx, t_v in enumerate(t_vals):
        sub = sorted([r for r in c4_csv if r["t"] == t_v], key=lambda r: r["q"])
        ax1.plot([r["q"] for r in sub], [r["val"] for r in sub], color=cmap[idx], lw=1.7, label=f"t={t_v}")
    # Overlay Theorem A.2.3 asymptotic curve for N=34
    from fractions import Fraction
    # Compute inline or use exact combinatorial ratio if needed (simple direct eval via math.comb)
    qs34 = list(range(34))
    ax1.axhline(0.0, color="#888888", lw=0.7, ls=":")
    z34_c4 = [r for r in z34 if r.get("order", "C4") == "C4"]
    if z34_c4:
        ax1.scatter(
            [r["q"] for r in z34_c4],
            [r["val"] for r in z34_c4],
            color="#d62828",
            marker="D",
            s=32,
            zorder=6,
            label="u1_otoc_qrack (sector)",
        )
    ax1.set_title(r"A. Zenodo $N=34$ $\mathcal{C}^{(4)}(q)$ Across Depths")
    ax1.set_xlabel("Charge sector q (0..33)")
    ax1.set_ylabel(r"$\mathcal{C}^{(4)}$")
    ax1.legend(loc="upper right", ncol=2, fontsize=7.4, frameon=True, framealpha=0.92)
    ax1.grid(alpha=0.22)

    # Panel B: Absolute error vs values.csv (FP64 complex128 vs FP32 cloud-gpu-sv)
    if z34:
        c128 = [r for r in z34 if "c128" in str(r.get("ref_backend", ""))]
        gpu32 = [r for r in z34 if "c128" not in str(r.get("ref_backend", ""))]
        if gpu32:
            ax2.scatter(
                [f"{r.get('order','C4')}t{r['t']}q{r['q']}" for r in gpu32],
                [max(1e-10, r["abs_err"]) for r in gpu32],
                color="#457b9d",
                s=46,
                label="vs cloud-gpu-sv (FP32)",
            )
        if c128:
            ax2.scatter(
                [f"{r.get('order','C4')}t{r['t']}q{r['q']}" for r in c128],
                [max(1e-10, r["abs_err"]) for r in c128],
                color="#2a9d8f",
                marker="*",
                s=110,
                zorder=6,
                label="vs smallk-dense-cpu-c128 (FP64)",
            )
        ax2.set_yscale("log")
        ax2.set_ylim(5e-11, 2e-3)
        ax2.tick_params(axis="x", rotation=40, labelsize=7.5)
        ax2.set_title("B. OpenQASM 2 Gauge Recovery Verification Error")
        ax2.set_ylabel(r"$|\mathcal{C}_{\mathrm{sector}} - \mathcal{C}_{\mathrm{ref}}|$")
        ax2.legend(loc="upper right", fontsize=7.6, frameon=True)
        ax2.grid(alpha=0.25, which="both")
    else:
        ax2.text(0.5, 0.5, "No N34 check records", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("B. OpenQASM 2 Gauge Recovery Error")

    # Panel C: N=64 Helios exact calibration tails vs runtime / active states
    if z64:
        x_lbls = [f"q={r['q']}" for r in z64]
        x_idx = np.arange(len(z64))
        vals64 = [r["val"] for r in z64]
        pks64 = [max(1, r.get("peak_states", 1)) for r in z64]
        w_bar = 0.36
        ax3.bar(x_idx - w_bar / 2, vals64, width=w_bar, color="#1d3557", label=r"Exact $t=14$ Helios $\mathcal{C}^{(4)}$")
        if all("c4_inf" in r for r in z64):
            ax3.bar(x_idx + w_bar / 2, [r["c4_inf"] for r in z64], width=w_bar, color="#2a9d8f", alpha=0.75, label="Late-time Thm A.2.3")
        ax3.axhline(0.0, color="#888888", lw=0.8, ls=":")
        ax3.set_xticks(x_idx)
        ax3.set_xticklabels(x_lbls)
        ax3.set_ylim(-0.30, 1.36)
        ax3.set_ylabel(r"$\mathcal{C}^{(4)}$")
        ax3.set_title(r"C. Helios $N=64, t=14$ Calibration Tails")
        ax3.grid(alpha=0.22)

        ax3_r = ax3.twinx()
        ax3_r.spines["top"].set_visible(False)
        ax3_r.plot(x_idx, pks64, "D-", color="#e76f51", lw=1.8, ms=6, label="Peak active states")
        ax3_r.set_yscale("log")
        ax3_r.set_ylim(max(1.0, min(pks64) * 0.5), max(pks64) * 6.5)
        ax3_r.set_ylabel("Peak sparse states (log)", color="#e76f51")
        ax3_r.tick_params(axis="y", colors="#e76f51")
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3_r.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)
    else:
        ax3.text(0.5, 0.5, "No N64 Zenodo tail records", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_title(r"C. Helios $N=64, t=14$ Tails")

    fig.suptitle("BlueQubit / Quantinuum Helios Zenodo OpenQASM 2 Reproduction (doi:10.5281/zenodo.24906483)", fontsize=12.6, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_fig03_landscape(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """03: 3D surface and 2D contour heatmap of PyQrack C^(4)(q, t)."""
    l_rows = sections.get("landscape_2d", [])
    if not l_rows:
        return
    ts = sorted({int(r["t"]) for r in l_rows})
    qs = sorted({int(r["q"]) for r in l_rows})
    grid = np.zeros((len(qs), len(ts)), dtype=float)
    t_idx = {t: j for j, t in enumerate(ts)}
    q_idx = {q: i for i, q in enumerate(qs)}
    for r in l_rows:
        grid[q_idx[int(r["q"])], t_idx[int(r["t"])]] = float(r["c4"])

    TT, QQ = np.meshgrid(ts, qs)
    N = int(l_rows[0].get("N", len(qs)))

    fig = plt.figure(figsize=(14.4, 5.8), dpi=180)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    surf = ax1.plot_surface(
        TT,
        QQ,
        grid,
        cmap="RdYlBu",
        vmin=-0.7,
        vmax=1.0,
        edgecolor="#222222",
        linewidth=0.25,
        alpha=0.94,
    )
    ax1.set_title(f"A. 3D PyQrack OTOC Scrambling Surface (N={N}, d=5 RRG)")
    ax1.set_xlabel("Depth (cycles t)", labelpad=8)
    ax1.set_ylabel("Initial charge q", labelpad=8)
    ax1.set_zlabel(r"$\mathcal{C}^{(4)}(q, t)$", labelpad=6)
    ax1.view_init(elev=26, azim=-48)

    ax2 = fig.add_subplot(1, 2, 2)
    cf = ax2.contourf(TT, QQ, grid, levels=np.linspace(-0.7, 1.0, 18), cmap="RdYlBu", extend="both")
    ax2.contour(TT, QQ, grid, levels=[0.0], colors=["black"], linestyles=["--"], linewidths=[1.5])
    ax2.axhline(0.5 * N, color="#444444", ls=":", lw=1.0, label="Half filling (q=N/2)")
    cb = fig.colorbar(cf, ax=ax2, pad=0.02)
    cb.set_label(r"$\mathcal{C}^{(4)}(q, t)$")
    ax2.set_title("B. Charge-Depth Scrambling Front & Sign-Inversion Valley")
    ax2.set_xlabel("Depth (cycles t)")
    ax2.set_ylabel("Initial charge q")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle(r"PyQrack Full-Statevector $\mathcal{C}^{(4)}(q, t)$ Landscape", fontsize=13.0, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_fig04_engines(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """04: Multi-engine accuracy, QBDD half-filling runtime dome, and width/VRAM scaling."""
    e_rows = sections.get("engine_compare", [])
    w_rows = sections.get("width_scaling", [])
    if not (e_rows or w_rows):
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    if e_rows:
        specs = [
            ("rrg", "sector", "U(1) Sector (exact SV)", "#1d3557", "o", "-"),
            ("rrg", "qbdd", "PyQrack QBDD", "#2a9d8f", "s", "-"),
            ("rrg", "sdrp_0.15", "PyQrack SDRP (0.15)", "#f4a261", "v", "--"),
            ("rrg", "bridge_b1", "QrackBridge b=1 (d=5 RRG)", "#9b2226", "^", "-"),
            ("rrg", "bridge_b2", "QrackBridge b=2 (d=5 RRG)", "#d62828", "D", "-"),
            ("rrg", "bridge_b3", "QrackBridge b=3 (d=5 RRG)", "#ee9b00", "P", "--"),
            ("ring1d", "bridge_b3", "QrackBridge b=3 (1D ring)", "#457b9d", "X", ":"),
        ]
        for topo, eng, lbl, col, mrk, ls in specs:
            sub = sorted([r for r in e_rows if r["topology"] == topo and r["engine"] == eng], key=lambda r: r["q"])
            if not sub:
                continue
            ax1.plot(
                [r["q"] for r in sub],
                np.maximum(1e-7, [r["abs_err"] for r in sub]),
                marker=mrk,
                ms=4.3,
                lw=1.6,
                ls=ls,
                color=col,
                label=lbl,
            )
        ax1.set_yscale("log")
        ax1.set_ylim(5e-8, 2.0)
        ax1.set_title("A. Accuracy vs. Expander & Bridge Cuts (N=10, t=6)")
        ax1.set_xlabel("Initial charge sector q")
        ax1.set_ylabel(r"$|\Delta \mathcal{C}^{(4)}|$ vs. PyQrack SV")
        ax1.legend(loc="lower right", fontsize=7.3, frameon=True, framealpha=0.92)
        ax1.grid(alpha=0.25, which="both")

        # Panel B: Runtime profile across q on rrg
        rt_specs = [
            ("qbdd", "PyQrack QBDD (BDD phase dome)", "#2a9d8f", "s-"),
            ("bridge_b3", "QrackBridge b=3", "#d62828", "D--"),
            ("sdrp_0.15", "PyQrack SDRP (0.15)", "#f4a261", "v--"),
            ("sector", "U(1) Sparse Sector SV", "#1d3557", "o-"),
        ]
        for eng, lbl, col, fmt in rt_specs:
            sub = sorted([r for r in e_rows if r["topology"] == "rrg" and r["engine"] == eng], key=lambda r: r["q"])
            if not sub:
                continue
            ax2.plot([r["q"] for r in sub], [max(1e-4, r["seconds"]) for r in sub], fmt, ms=4.5, lw=1.7, color=col, label=lbl)
        ax2.set_yscale("log")
        ax2.set_title("B. Charge-Sector Wall-Clock Profile (N=10, d=5)")
        ax2.set_xlabel("Initial charge sector q")
        ax2.set_ylabel("Seconds per circuit (log)")
        ax2.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)
        ax2.grid(alpha=0.25, which="both")

    # Panel C: Measured width scaling + VRAM ceiling up to N=36
    if w_rows:
        for eng, tag, lbl, col, fmt in [
            ("qrack", "dilute", "PyQrack SV (q=1)", "#1d3557", "o-"),
            ("qbdd", "dilute", "PyQrack QBDD (q=1)", "#2a9d8f", "s--"),
            ("qbdd", "three_quarter", "PyQrack QBDD (3/4 filling)", "#e76f51", "d:"),
            ("sector", "dilute", "Sparse Sector SV (q=1)", "#457b9d", "^-"),
            ("sector", "three_quarter", "Sparse Sector SV (3/4 filling)", "#7b2cbf", "v-."),
        ]:
            sub = sorted([r for r in w_rows if r["engine"] == eng and r["filling_tag"] == tag], key=lambda r: r["N"])
            if sub:
                ax3.plot([r["N"] for r in sub], [max(1e-4, r["seconds"]) for r in sub], fmt, lw=1.7, ms=5, color=col, label=lbl)
        max_sec = max(max(1e-3, r["seconds"]) for r in w_rows)
        ax3.set_yscale("log")
        ax3.set_ylim(2.5e-3, max_sec * 18.0)
        ax3.set_xlabel("Qubit width N")
        ax3.set_ylabel("Measured runtime (s)")
        ax3.set_title("C. Width Scaling & Dense VRAM Budget (t=5)")
        ax3.grid(alpha=0.25, which="both")

        ax3_r = ax3.twinx()
        ax3_r.spines["top"].set_visible(False)
        n_ext = np.arange(6, 37, 2)
        gib_sv = (8.0 * (2.0**n_ext)) / (1024.0**3)
        ax3_r.plot(n_ext, gib_sv, color="#999999", lw=1.2, ls=":", alpha=0.8, label=r"FP32 $2^{N}$ SV GiB (N<=34)")
        ax3_r.axhline(16.0, color="#666666", lw=0.7, ls="--", alpha=0.6)
        ax3_r.text(35.8, 22.0, "Colab T4 16 GiB (N<=29)", fontsize=7.0, color="#555555", ha="right", va="bottom")
        ax3_r.set_yscale("log")
        ax3_r.set_ylim(4e-7, 2.5e3)
        ax3_r.set_ylabel("FP32 Statevector Memory (GiB)", color="#555555")
        ax3_r.tick_params(axis="y", colors="#555555")

        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3_r.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.9, frameon=True, framealpha=0.92)

    fig.suptitle("PyQrack Trapped-Ion U(1) OTOC Simulation Feasibility & Scaling", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_fig05_mitigation(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """05: Z_4 random phase-mask coherence extraction (+ convergence inset) & Helios tail mitigation."""
    dm_rows = sorted(sections.get("decomp_mitigate") or sections.get("mitigate_scan") or [], key=lambda r: r["q"])
    zconv = sorted(sections.get("z4_convergence", []), key=lambda r: r["M"])
    dec_single = sections.get("decomp_single", [])
    if not zconv and dec_single and dec_single[0].get("convergence"):
        zconv = [
            {"M": c["m"], "abs_err": c["abs_err"], "se": c["se"]}
            for c in dec_single[0]["convergence"]
        ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=180)

    # Panel A: Z_4 Coherence Decomposition
    has_diag = any("c4_diag_exact" in r for r in dm_rows)
    if dm_rows and has_diag:
        qs = np.array([r["q"] for r in dm_rows])
        ax1.axhline(0.0, color="#888888", lw=0.7, ls=":")
        ax1.plot(qs, [r["c4_exact"] for r in dm_rows], color="#1d3557", lw=2.3, label=r"Exact $\mathcal{C}^{(4)}$")
        ax1.plot(qs, [r["c4_diag_exact"] for r in dm_rows], color="#2a9d8f", lw=1.7, ls="--", label=r"$\mathcal{C}^{(4)}_{\mathrm{diag}}$ (Eq. 160)")
        ax1.errorbar(
            qs,
            [r["c4_diag_z4"] for r in dm_rows],
            yerr=[r["c4_diag_z4_se"] for r in dm_rows],
            fmt="o",
            ms=4.5,
            capsize=2.5,
            color="#2a9d8f",
            label=r"$\mathbb{Z}_4$ phase-mask MC",
        )
        ax1.plot(qs, [r["c4_off_exact"] for r in dm_rows], color="#e76f51", lw=1.7, ls="-.", label=r"Coherent $\mathcal{C}^{(4)}_{\mathrm{off}}$")
        ax1.set_title(f"A. $\\mathbb{{Z}}_4$ Phase-Mask Coherence Separation (N={dm_rows[0]['N']}, t={dm_rows[0]['t']})")
        ax1.set_xlabel("Initial charge sector q")
        ax1.set_ylabel("OTOC value")
        ax1.set_ylim(-0.62, 1.08)
        ax1.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)
        ax1.grid(alpha=0.22)
    elif dec_single:
        d = dec_single[0]
        labels = [r"Exact $\mathcal{C}^{(4)}$", r"Exact $\mathcal{C}^{(4)}_{\mathrm{diag}}$", r"$\mathbb{Z}_4$ MC", r"$\mathcal{C}^{(4)}_{\mathrm{off}}$"]
        vals = [d["c4"], d["c4_diag_exact"], d["c4_diag_mc"], d["c4_off_exact"]]
        ax1.bar(np.arange(4), vals, color=["#1d3557", "#2a9d8f", "#52b788", "#e76f51"])
        ax1.set_xticks(np.arange(4))
        ax1.set_xticklabels(labels)
        ax1.axhline(0.0, color="#888888", lw=0.7, ls=":")
        ax1.set_title(f"A. $\\mathbb{{Z}}_4$ Single-Sector Decomposition (N={d['N']}, q={d['q']})")
        ax1.grid(alpha=0.22)

    if zconv:
        ax_ins = ax1.inset_axes([0.55, 0.56, 0.42, 0.39])
        ms = np.array([r["M"] for r in zconv], dtype=float)
        errs = np.maximum(1e-4, np.array([r["abs_err"] for r in zconv], dtype=float))
        ses = np.maximum(1e-4, np.array([r["se"] for r in zconv], dtype=float))
        ax_ins.plot(ms, errs, "o-", color="#1d3557", ms=3.5, lw=1.3, label=r"$|\hat{\mathcal{C}}_{\mathrm{diag}} - \mathrm{exact}|$")
        ax_ins.plot(ms, ses, "s--", color="#2a9d8f", ms=3.0, lw=1.1, label="MC SE")
        ax_ins.plot(ms, 0.5 / np.sqrt(ms), ":", color="#777777", lw=1.0, label=r"$0.5/\sqrt{M}$")
        ax_ins.set_xscale("log", base=2)
        ax_ins.set_yscale("log")
        ax_ins.set_xlabel("Masks M", fontsize=7.5)
        ax_ins.set_title(r"MC Convergence", fontsize=8.0)
        ax_ins.tick_params(labelsize=7.0)
        ax_ins.legend(loc="lower left", fontsize=6.5, frameon=False)
        ax_ins.grid(alpha=0.22, which="both")

    # Panel B: Helios charge postselection + tail-anchored LOO shift + survival rate
    if dm_rows:
        qs = np.array([r["q"] for r in dm_rows])
        ax2.axhline(0.0, color="#888888", lw=0.7, ls=":")
        ax2.plot(qs, [r["c4_exact"] for r in dm_rows], color="#1d3557", lw=2.3, label=r"Exact PyQrack $\mathcal{C}^{(4)}$")
        if any("raw_unps" in r for r in dm_rows):
            ax2.plot(qs, [r["raw_unps"] for r in dm_rows], "x:", color="#9d4edd", lw=1.2, ms=4.5, label="Unpostselected noisy")
        ax2.plot(qs, [r["ps_raw"] for r in dm_rows], "s--", color="#e76f51", lw=1.4, ms=4.3, label="Charge-postselected raw")
        b_sh = dm_rows[0].get("b_shift", 0.0)
        ax2.plot(qs, [r["mitigated"] for r in dm_rows], "^-", color="#38b000", lw=1.9, ms=5.0, label=f"Tail-calibrated ({b_sh:+.3f} LOO shift)")
        ax2.set_title(f"B. Helios Postselection & LOO Tail Mitigation (N={dm_rows[0]['N']}, t={dm_rows[0]['t']})")
        ax2.set_xlabel("Initial charge sector q")
        ax2.set_ylabel(r"$\mathcal{C}^{(4)}$")
        ax2.set_ylim(-0.70, 1.08)
        ax2.grid(alpha=0.22)

        ax2_r = ax2.twinx()
        ax2_r.spines["top"].set_visible(False)
        ax2_r.plot(qs, [100.0 * r["survival_rate"] for r in dm_rows], "d:", color="#6c757d", ms=3.5, lw=1.1, label="Postselect survival %")
        ax2_r.set_ylabel("Survival (%)", color="#6c757d")
        ax2_r.set_ylim(0.0, 108.0)
        ax2_r.tick_params(axis="y", colors="#6c757d")

        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax2_r.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.4, frameon=True, framealpha=0.92)

    fig.suptitle(r"Coherent Off-Diagonal Extraction ($\mathbb{Z}_4$ Masks) & Error Mitigation Diagnostics", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_fig06_topology_lightcone(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """06: Edge-colored d=5 trapped-ion RRG diagram & causal light-cone RZZ reduction."""
    topos = sections.get("graph_topology", [])
    lc_rows = sections.get("lightcone_pruning", [])
    if not (topos or lc_rows):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5), dpi=180)

    if topos:
        gt = topos[0]
        N_g = int(gt["N"])
        qm, qb = int(gt["qm"]), int(gt["qb"])
        matchings = gt["matchings"]
        dists = gt["dists_from_qm"]
        # Deterministic circular layout ordered by BFS distance from qm for crystal visual clarity
        order = [qm] + sorted([w for w in range(N_g) if w != qm], key=lambda w: (dists[w], w))
        angles = {w: (2.0 * math.pi * idx) / N_g - math.pi / 2.0 for idx, w in enumerate(order)}
        pos = {w: (math.cos(angles[w]), math.sin(angles[w])) for w in range(N_g)}
        layer_cols = ["#1d3557", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
        for c_idx, m_edges in enumerate(matchings):
            col = layer_cols[c_idx % len(layer_cols)]
            for u, v in m_edges:
                ax1.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=col, lw=1.45, alpha=0.72, zorder=1)
        shell_cols = ["#1d3557", "#457b9d", "#a8dadc", "#f4a261", "#d62828"]
        for w in range(N_g):
            x, y = pos[w]
            d_w = dists[w]
            sc = shell_cols[min(d_w, len(shell_cols) - 1)]
            if w == qm:
                ax1.scatter([x], [y], s=260, marker="*", color="#1d3557", edgecolors="gold", linewidths=1.2, zorder=5)
                ax1.text(1.18 * x, 1.18 * y, f"M={w}\n(d=0)", ha="center", va="center", fontsize=8.0, fontweight="bold")
            elif w == qb:
                ax1.scatter([x], [y], s=190, marker="D", color="#d62828", edgecolors="black", linewidths=1.0, zorder=5)
                ax1.text(1.20 * x, 1.20 * y, f"B={w}\n(d={d_w})", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#9b2226")
            else:
                ax1.scatter([x], [y], s=155, color=sc, edgecolors="#222222", linewidths=0.8, zorder=4)
                ax1.text(x, y, str(w), ha="center", va="center", fontsize=7.6, color="#111111", fontweight="bold", zorder=6)

        handles = [Line2D([0], [0], color=layer_cols[k % 5], lw=2.0, label=f"Matching $L_{k}$") for k in range(len(matchings))]
        ax1.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=3,
            fontsize=7.2,
            frameon=True,
            framealpha=0.94,
        )
        ax1.set_xlim(-1.40, 1.40)
        ax1.set_ylim(-1.82, 1.38)
        ax1.set_aspect("equal")
        ax1.axis("off")
        ax1.set_title(f"A. Trapped-Ion d={gt['degree']} RRG Expander (N={N_g}, diam={gt['diameter']})")

    if lc_rows:
        n_vals = sorted({int(r["N"]) for r in lc_rows})
        pal = {10: "#2a9d8f", 20: "#457b9d", 34: "#f4a261", 64: "#d62828"}
        for n_v in n_vals:
            sub = sorted([r for r in lc_rows if r["N"] == n_v], key=lambda r: r["t"])
            ts_pos = [r["t"] for r in sub if r["rzz_lc"] > 0]
            lc_pos = [r["rzz_lc"] for r in sub if r["rzz_lc"] > 0]
            ts_v = [r["t"] for r in sub]
            col = pal.get(n_v, "#333333")
            if ts_pos:
                ax2.plot(ts_pos, lc_pos, "o-", color=col, lw=2.0, ms=4.5, label=f"Pruned $R_{{ZZ}}$ (N={n_v})")
            ax2.plot(ts_v, [r["rzz_full"] for r in sub], ":", color=col, lw=1.2, alpha=0.65, label=f"Unpruned $R_{{ZZ}}$ (N={n_v})")

        # Annotate Helios hardware point at N=64, t=14 -> 3,168 compiled RZZ
        r64_14 = next((r for r in lc_rows if r["N"] == 64 and r["t"] == 14), None)
        if r64_14 is not None and r64_14["rzz_lc"] > 0:
            ax2.scatter([14], [r64_14["rzz_lc"]], color="#d62828", s=70, zorder=6)
            ax2.annotate(
                f"N=64, t=14:\n{r64_14['rzz_lc']:,} pruned RZZ\n({100*r64_14['reduction_ratio']:.1f}% of {r64_14['rzz_full']:,})",
                xy=(14, r64_14["rzz_lc"]),
                xytext=(8.3, r64_14["rzz_lc"] * 0.45),
                fontsize=7.9,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8f0", ec="#d62828", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
            )
        ax2.set_yscale("log")
        max_full = max(max(100, r["rzz_full"]) for r in lc_rows)
        ax2.set_xlim(1.5, 16.5)
        ax2.set_ylim(20.0, max_full * 2.4)
        ax2.set_xticks(sorted({int(r["t"]) for r in lc_rows}))
        ax2.set_title(r"B. Appendix D.1 Causal Light-Cone $R_{ZZ}$ Pruning ($\mathcal{C}^{(4)}$)")
        ax2.set_xlabel("Depth (cycles t)")
        ax2.set_ylabel(r"Compiled $R_{ZZ}$ count (3 per 2Q gate, log)")
        ax2.legend(loc="upper left", ncol=2, fontsize=6.9, frameon=True, framealpha=0.92)
        ax2.grid(alpha=0.25, which="both")

    fig.suptitle(r"Trapped-Ion Connectivity & Light-Cone Resource Scaling ($k=2$, $\mathcal{C}^{(4)}$)", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def render_fig07_nighthawk_loom(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """07: Nighthawk ACE patches, 1-bond QrackBridge, Ghost Loom, and 61q ibm_phoenix U(1) OTOCs."""
    seam_rows = sections.get("nighthawk_seam_engines", [])
    topo61 = sections.get("nighthawk61_topology", [])
    otoc61 = sections.get("nighthawk61_otoc", [])
    if not (seam_rows or topo61 or otoc61):
        return

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(18.4, 6.0),
        dpi=180,
        gridspec_kw={"width_ratios": [1.08, 1.02, 1.15]},
    )

    # Panel A: Dual-chip Nighthawk seam engines across q=0..11 (N=12, t=8)
    if seam_rows:
        styles_a = [
            ("loom_cut", "Loom Cut (hops=0)", "#d62828", "o", ":", 1.6, 4.2),
            ("loom_mean", "Loom Mean (hops=0)", "#f4a261", "s", "--", 1.8, 4.3),
            ("loom_ghost_h1", "Ghost Loom (hops=1)", "#2a9d8f", "^", "-", 2.0, 5.0),
            ("loom_ghost_h2", "Ghost Loom (hops=2)", "#1d3557", "*", "-", 2.1, 6.2),
            ("ace_natural", "ACE Patches (natural)", "#9d4edd", "v", ":", 1.6, 4.3),
            ("ace_anneal", "ACE Patches (2-opt anneal)", "#5a189a", "D", "-", 1.9, 4.5),
            ("bridge_cx2_b2", "QrackBridge CX2", "#e76f51", "X", "--", 1.7, 4.8),
            ("bridge_cp1_b2", "QrackBridge CP1", "#38b000", "P", "-", 1.9, 5.0),
        ]
        by_eng: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in seam_rows:
            by_eng[str(r["engine"])].append(r)

        floor_y = 1e-7
        ax1.axhline(floor_y, color="#888888", lw=0.8, ls=":")
        for key, lbl, col, mk, ls, lw, ms in styles_a:
            sub = sorted(by_eng.get(key, []), key=lambda x: x["q"])
            if not sub:
                continue
            qs = [int(r["q"]) for r in sub]
            errs = [max(float(r["abs_err"]), floor_y) for r in sub]
            if key.startswith("bridge_"):
                pb = max(int(r.get("peak_bonds", 0)) for r in sub)
                lbl = f"{lbl} (bonds={pb})"
            elif key.startswith("ace_"):
                mx = float(np.mean([float(r.get("cut_load_x", 0.0)) for r in sub]))
                lbl = f"{lbl} (x={mx:.2f})"
            ax1.plot(qs, errs, marker=mk, linestyle=ls, color=col, lw=lw, ms=ms, label=lbl, alpha=0.92)

        ax1.set_yscale("log")
        ax1.set_ylim(2e-4, 3.0)
        all_qs = sorted({int(r["q"]) for r in seam_rows})
        ax1.set_xticks(all_qs)
        n_a = int(seam_rows[0]["N"])
        t_a = int(seam_rows[0]["t"])
        ax1.set_title(f"A. Dual-Chip $l$-Coupler Seam Error (N={n_a}, t={t_a})")
        ax1.set_xlabel("Charge sector q")
        ax1.set_ylabel(r"$|\mathcal{C}^{(4)}_{\mathrm{engine}} - \mathcal{C}^{(4)}_{\mathrm{SV}}|$ (log error)")
        ax1.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            fontsize=7.0,
            frameon=True,
            framealpha=0.94,
        )
        ax1.grid(alpha=0.25, which="both")
    else:
        ax1.text(0.5, 0.5, "No nighthawk_seam_engines data", ha="center", va="center", transform=ax1.transAxes)
        ax1.axis("off")

    # Panel B: nighthawk61 (ibm_phoenix, b9dd86b) 8x8 lattice + 6 Loom chips + [17, 55, 62] holes
    if topo61:
        gt = topo61[0]
        cells = [tuple(rc) for rc in gt["cells"]]
        chip_of = [int(c) for c in gt["chip_of"]]
        qm, qb = int(gt["qm"]), int(gt["qb"])
        matchings = gt["matchings"]
        dropped = list(gt.get("dropped_physical", [17, 55, 62]))

        r_min = min(r for r, _ in cells)
        r_max = max(r for r, _ in cells)
        c_min = min(c for _, c in cells)
        c_max = max(c for _, c in cells)
        cell_set = set(cells)
        holes = sorted(
            (r, c)
            for r in range(r_min, r_max + 1)
            for c in range(c_min, c_max + 1)
            if (r, c) not in cell_set
        )

        for m_edges in matchings:
            for u, v in m_edges:
                ru, cu = cells[u]
                rv, cv = cells[v]
                if chip_of[u] != chip_of[v]:
                    ax2.plot([cu, cv], [ru, rv], color="#d62828", ls="--", lw=1.45, alpha=0.78, zorder=2)
                else:
                    ax2.plot([cu, cv], [ru, rv], color="#8d99ae", ls="-", lw=1.55, alpha=0.55, zorder=1)

        chip_cols = ["#1d3557", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51", "#7b2cbf"]
        for w, (rw, cw) in enumerate(cells):
            ch = chip_of[w]
            col = chip_cols[ch % len(chip_cols)]
            if w == qm:
                ax2.scatter([cw], [rw], s=215, marker="*", color="#1d3557", edgecolors="gold", linewidths=1.2, zorder=6)
                ax2.text(
                    cw,
                    rw - 0.36,
                    f"M={w}",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#1d3557",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88),
                    zorder=7,
                )
            elif w == qb:
                ax2.scatter([cw], [rw], s=145, marker="D", color="#d62828", edgecolors="black", linewidths=1.0, zorder=6)
                ax2.text(
                    cw,
                    rw + 0.37,
                    f"B={w}",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight="bold",
                    color="#9b2226",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88),
                    zorder=7,
                )
            else:
                ax2.scatter([cw], [rw], s=145, color=col, edgecolors="#222222", linewidths=0.75, zorder=4)
                txt_col = "#ffffff" if ch in (0, 1, 5) else "#111111"
                ax2.text(cw, rw, str(w), ha="center", va="center", fontsize=6.1, color=txt_col, fontweight="bold", zorder=5)

        if holes:
            ax2.scatter(
                [hc for _, hc in holes],
                [hr for hr, _ in holes],
                s=115,
                marker="X",
                color="#111111",
                edgecolors="#d62828",
                linewidths=1.0,
                zorder=5,
            )
            for idx_h, (hr, hc) in enumerate(holes):
                lbl_h = f"q{dropped[idx_h]}" if idx_h < len(dropped) else "drop"
                ax2.text(
                    hc,
                    hr + 0.34,
                    lbl_h,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#222222",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.86),
                    zorder=6,
                )

        handles_b = [
            Line2D([0], [0], color="#8d99ae", lw=2.0, label="Intra-chip coupler"),
            Line2D([0], [0], color="#d62828", lw=1.6, ls="--", label="Inter-chip Loom seam"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#1d3557", markeredgecolor="gold", ms=10, label=f"Measure M={qm}"),
            Line2D([0], [0], marker="D", color="w", markerfacecolor="#d62828", markeredgecolor="black", ms=7, label=f"Butterfly B={qb} (d={gt['diameter']})"),
            Line2D([0], [0], marker="X", color="w", markerfacecolor="#111111", markeredgecolor="#d62828", ms=7.5, label=f"Broken {dropped}"),
        ]
        n_chips_used = len(set(chip_of))
        ax2.legend(
            handles=handles_b,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.04),
            ncol=2,
            fontsize=6.9,
            frameon=True,
            framealpha=0.94,
        )
        ax2.set_xlim(c_min - 0.65, c_max + 0.65)
        ax2.set_ylim(r_max + 0.65, r_min - 0.65)
        ax2.set_aspect("equal")
        ax2.axis("off")
        ax2.set_title(f"B. ibm_phoenix nighthawk61 ({n_chips_used} Loom Tiles, Holes {dropped})")
    else:
        ax2.text(0.5, 0.5, "No nighthawk61_topology data", ha="center", va="center", transform=ax2.transAxes)
        ax2.axis("off")

    # Panel C: N=61, t=12 U(1) OTOC charge sweep across Ghost Loom / Mean / Cut / ACE vs exact sector tails
    if otoc61:
        nu_grid = np.linspace(0.0, 1.0, 200)
        c4_th_curve = (1.0 - 2.0 * nu_grid) ** 4
        ax3.axhline(0.0, color="#888888", lw=0.7, ls=":")
        ax3.plot(nu_grid, c4_th_curve, color="#111111", lw=1.6, ls="--", label=r"Theorem A.2.3 $(1-2\nu)^4$")

        by_e61: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in otoc61:
            by_e61[str(r["engine"])].append(r)

        specs_c = [
            ("loom_cut", "Loom Cut (hops=0)", "#d62828", "o", ":", 1.6, 4.2),
            ("loom_mean", "Loom Mean (hops=0)", "#f4a261", "s", "--", 1.8, 4.4),
            ("loom_ghost", "Ghost Loom (hops=1)", "#2a9d8f", "^", "-", 2.1, 5.2),
            ("ace_patches", "ACE Patches (anneal)", "#5a189a", "D", "-", 2.0, 4.6),
        ]
        summary_lines: List[str] = []
        for ek, lbl, col, mk, ls, lw, ms in specs_c:
            sub = sorted(by_e61.get(ek, []), key=lambda x: x["q"])
            if not sub:
                continue
            nus = [float(r["nu"]) for r in sub]
            vals = [float(r["val"]) for r in sub]
            w_sim = max(int(r.get("widest_sim", 0)) for r in sub)
            t_errs = [float(r["abs_err_tail"]) for r in sub if r.get("abs_err_tail") is not None]
            t_mae = float(np.mean(t_errs)) if t_errs else float("nan")
            lbl_full = f"{lbl} (w={w_sim}, tail MAE={t_mae:.3f})" if not math.isnan(t_mae) else lbl
            ax3.plot(nus, vals, marker=mk, linestyle=ls, color=col, lw=lw, ms=ms, label=lbl_full, alpha=0.92)
            if not math.isnan(t_mae):
                extra_s = ""
                if ek == "ace_patches":
                    cx = float(np.mean([float(r.get("cut_load_x", 0.0)) for r in sub]))
                    extra_s = f", x={cx:.2f}"
                elif ek == "loom_ghost":
                    gd = float(np.mean([float(r.get("mean_ghost_drift", 0.0)) for r in sub]))
                    extra_s = f", drift={gd:.3f}"
                summary_lines.append(f"{lbl.split(' (')[0]}: tail MAE={t_mae:.3f}{extra_s}")

        sec_rows = sorted(by_e61.get("sector_exact", []), key=lambda x: x["q"])
        if sec_rows:
            ax3.scatter(
                [float(r["nu"]) for r in sec_rows],
                [float(r["val"]) for r in sec_rows],
                s=115,
                marker="*",
                color="#1d3557",
                edgecolors="gold",
                linewidths=1.0,
                zorder=6,
                label=f"Exact U(1) sector tails ({len(sec_rows)} pts)",
            )

        if summary_lines:
            ax3.text(
                0.50,
                0.68,
                "\n".join(summary_lines),
                transform=ax3.transAxes,
                ha="center",
                va="center",
                fontsize=7.1,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f8f9fa", ec="#457b9d", lw=0.9, alpha=0.95),
            )

        n_c = int(otoc61[0]["N"])
        t_c = int(otoc61[0]["t"])
        ax3.set_xlim(-0.03, 1.03)
        ax3.set_ylim(-0.65, 1.08)
        ax3.set_title(f"C. nighthawk61 U(1) OTOC Sweep (N={n_c}, t={t_c})")
        ax3.set_xlabel(r"Filling fraction $\nu = q/N$")
        ax3.set_ylabel(r"OTOC $\mathcal{C}^{(4)}(t=12)$")
        ax3.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            fontsize=6.9,
            frameon=True,
            framealpha=0.94,
        )
        ax3.grid(alpha=0.25)
    else:
        ax3.text(0.5, 0.5, "No nighthawk61_otoc data", ha="center", va="center", transform=ax3.transAxes)
        ax3.axis("off")

    fig.suptitle(
        r"IBM Nighthawk Seam Decomposition: ACE Patches, 1-Bond QrackBridge & Ghost Loom ($U(1)$ OTOC)",
        fontsize=13.2,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.14, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def render_summary(sections: Dict[str, List[Dict[str, Any]]], out_path: Path) -> None:
    """Render 4-panel executive summary figure matching algorithms/qecho/u1_otoc_trapped_ion_summary.png."""
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8), dpi=180)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # Panel A: N=64 exact theory (or theory_scan if present) + Zenodo N64 anchors
    th_rows = sorted(sections.get("theory_N64") or sections.get("theory_scan") or [], key=lambda r: r["q"])
    if th_rows:
        N_a = int(th_rows[0].get("N", 64))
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
        ax_a.set_title(f"A. Exact U(1) Late-Time Decomposition & Advantage Band (N = {N_a})")
        ax_a.set_xlabel(r"Charge filling fraction $\nu = q/N$")
        ax_a.set_ylabel(r"Fourth-order OTOC $\mathcal{C}^{(4)}$")
        ax_a.legend(loc="lower left", frameon=True, framealpha=0.92)
        ax_a.grid(alpha=0.22)
    else:
        ax_a.text(0.5, 0.5, "No theory records in input", ha="center", va="center", transform=ax_a.transAxes)
        ax_a.set_title("A. U(1) Late-Time Decomposition")

    # Panel B: PyQrack Depth Convergence (or run_scan fallback)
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
    elif sections.get("run_scan"):
        rrs = sorted(sections["run_scan"], key=lambda r: r["q"])
        qs_r = [r["q"] for r in rrs]
        ax_b.plot(qs_r, [r["val"] for r in rrs], "o-", color="#1d3557", lw=2.0, label=f"CLI run ({rrs[0]['engine']}, t={rrs[0]['t']})")
        ax_b.plot(qs_r, [r["theory"] for r in rrs], "s--", color="#2a9d8f", lw=1.6, label="Exact Haar Theory")
        ax_b.set_title(f"B. CLI Charge Scan vs. Exact Theory (N={rrs[0]['N']}, k={rrs[0]['k']})")
        ax_b.set_xlabel("Initial charge sector q")
        ax_b.set_ylabel("OTOC value")
        ax_b.legend(loc="best", frameon=True)
        ax_b.grid(alpha=0.22)

    # Panel C: Engine compare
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

    # Panel D: Z_4 Coherence Decomposition & Tail Mitigation
    dm_rows = sorted(sections.get("decomp_mitigate") or sections.get("mitigate_scan") or [], key=lambda r: r["q"])
    if dm_rows:
        qs = np.array([r["q"] for r in dm_rows])
        ax_d.axhline(0.0, color="#888888", lw=0.7, ls=":")
        ax_d.plot(qs, [r["c4_exact"] for r in dm_rows], color="#1d3557", lw=2.3, label=r"Exact $\mathcal{C}^{(4)}$ (PyQrack SV)")
        if any("c4_diag_exact" in r for r in dm_rows):
            ax_d.plot(qs, [r["c4_diag_exact"] for r in dm_rows], color="#2a9d8f", lw=1.6, ls="--", label=r"Exact $\mathcal{C}^{(4)}_{\mathrm{diag}}$ (Eq. 160)")
            ax_d.errorbar(
                qs,
                [r["c4_diag_z4"] for r in dm_rows],
                yerr=[r["c4_diag_z4_se"] for r in dm_rows],
                fmt="o",
                ms=4.2,
                capsize=2.2,
                color="#2a9d8f",
                label=r"$\mathbb{Z}_4$ mask estimator",
            )
            ax_d.plot(qs, [r["c4_off_exact"] for r in dm_rows], color="#e76f51", lw=1.5, ls="-.", label=r"Coherent $\mathcal{C}^{(4)}_{\mathrm{off}}$")
        ax_d.plot(qs, [r["ps_raw"] for r in dm_rows], "s:", ms=4.0, lw=1.2, color="#7b2cbf", label="Postselected noisy (p_leak=6%)")
        b_sh = dm_rows[0].get("b_shift", 0.0)
        ax_d.plot(qs, [r["mitigated"] for r in dm_rows], "^-", ms=4.5, lw=1.5, color="#38b000", label=f"Tail-calibrated ({b_sh:+.3f} LOO shift)")

        ax_d.set_title(f"D. $\\mathbb{{Z}}_4$ Coherence & Helios Tail Mitigation (N={dm_rows[0]['N']}, t={dm_rows[0]['t']})")
        ax_d.set_xlabel("Initial charge sector q")
        ax_d.set_ylabel("OTOC value")
        ax_d.set_ylim(-0.68, 1.08)
        ax_d.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.5)
        ax_d.grid(alpha=0.22)

    fig.suptitle("Trapped-Ion U(1) Charge-Conserving OTOCs (arXiv:2612.10163) on PyQrack", fontsize=14, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved summary figure to {out_path}")


def write_summary_csv(sections: Dict[str, List[Dict[str, Any]]], csv_path: Path) -> None:
    """Export tabular metrics summary CSV from loaded sections."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[List[Any]] = [["category", "topology", "N", "t", "q", "engine", "metric", "value", "extra"]]
    for r in sorted(sections.get("zenodo_n64", []), key=lambda x: x["q"]):
        rows.append(["zenodo_n64", "rrg", r["N"], r["t"], r["q"], "sector", "C4", f"{r['val']:.8f}", f"peak_states={r['peak_states']}"])
    for r in sorted(sections.get("zenodo_n34", []), key=lambda x: (x.get("order", "C4"), x["t"], x["q"])):
        rows.append(["zenodo_n34", "rrg", 34, r["t"], r["q"], "sector", r.get("order", "C4"), f"{r['val']:.8f}", f"abs_err={r['abs_err']:.2e}"])
    for r in sorted(sections.get("engine_compare", []), key=lambda x: (x["topology"], x["engine"], x["q"])):
        rows.append(["engine_compare", r["topology"], r["N"], r["t"], r["q"], r["engine"], "abs_err", f"{r['abs_err']:.6e}", f"sec={r['seconds']}"])
    for r in sorted(sections.get("decomp_mitigate") or sections.get("mitigate_scan") or [], key=lambda x: x["q"]):
        rows.append(["mitigate", "rrg", r["N"], r["t"], r["q"], "qrack", "mitigated", f"{r['mitigated']:.6f}", f"raw={r['ps_raw']:.6f}"])
    for r in sorted(sections.get("nighthawk_seam_engines", []), key=lambda x: (str(x["engine"]), int(x["q"]))):
        rows.append(
            [
                "nighthawk_seam_engines",
                r.get("topology", "nighthawk_dual"),
                r["N"],
                r["t"],
                r["q"],
                r["engine"],
                "abs_err",
                f"{r['abs_err']:.6e}",
                f"val={r['val']:.6f};sec={r['seconds']};bonds={r.get('peak_bonds', 0)};x={r.get('cut_load_x', 0.0):.3f}",
            ]
        )
    for r in sorted(sections.get("nighthawk61_otoc", []), key=lambda x: (str(x["engine"]), int(x["q"]))):
        te = "" if r.get("abs_err_tail") is None else f"{r['abs_err_tail']:.6e}"
        rows.append(
            [
                "nighthawk61_otoc",
                "nighthawk61",
                r["N"],
                r["t"],
                r["q"],
                r["engine"],
                "C4",
                f"{r['val']:.8f}",
                f"c4_inf={r.get('c4_inf', 0.0):.6f};tail_err={te};widest={r.get('widest_sim', 0)}",
            ]
        )
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)
    print(f"Wrote {len(rows) - 1} summary CSV rows to {csv_path}")


def _parse_fig_ids(spec: str) -> List[int]:
    if spec.strip().lower() == "all":
        return [1, 2, 3, 4, 5, 6, 7]
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            for k in range(int(lo), int(hi) + 1):
                out.add(k)
        elif part:
            out.add(int(part))
    return sorted(out)


def render_all(
    in_paths: Sequence[Path],
    out_summary: Optional[Path] = None,
    save_dir: Optional[Path] = None,
    figs: str = "all",
    csv_out: Optional[Path] = None,
) -> Dict[str, Path]:
    _apply_style()
    sections = load_inputs(in_paths)
    generated: Dict[str, Path] = {}

    if out_summary is not None:
        render_summary(sections, out_summary)
        generated["summary"] = out_summary

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        fig_ids = _parse_fig_ids(figs)
        dispatch = {
            1: ("01_u1_theory_sector_decomposition.png", render_fig01_theory),
            2: ("02_zenodo_n34_n64_validation.png", render_fig02_zenodo),
            3: ("03_pyqrack_3d_otoc_landscape.png", render_fig03_landscape),
            4: ("04_pyqrack_engine_feasibility_scaling.png", render_fig04_engines),
            5: ("05_z4_coherence_and_helios_mitigation.png", render_fig05_mitigation),
            6: ("06_trapped_ion_rrg_and_lightcone.png", render_fig06_topology_lightcone),
            7: ("07_nighthawk_patches_bridge_ghost_loom.png", render_fig07_nighthawk_loom),
        }
        for fid in fig_ids:
            if fid not in dispatch:
                raise ValueError(f"Unknown figure id {fid}")
            fname, fn = dispatch[fid]
            p = save_dir / fname
            fn(sections, p)
            if p.exists():
                generated[f"fig{fid:02d}"] = p
                print(f"Saved {fname} -> {p}")

    if csv_out is not None:
        write_summary_csv(sections, csv_out)
        generated["csv"] = csv_out

    return generated


def run_selftest() -> None:
    """Verify JSONL loading, raw CLI stdout log parsing, and all 7 + summary renderers."""
    sample_stdout = """
    q      nu     C2_inf     C4_inf    C4_diag     C4_off  log10_Dq
    0  0.0000   1.000000   1.000000   1.000000   0.000000      0.00
    1  0.1000   0.640000   0.697000   0.640000   0.057000      1.00
    5  0.5000   0.000000  -0.000040   0.001900  -0.001940      2.40
    8  0.8000  -0.480000  -0.046000  -0.480000   0.434000      1.65
    Circuit N=10, t=8, k=2, topo=rrg(d=5), qm=0, qb=5, diam=2, engine=qrack, ops=100
    q         val      theory       diff      sec
    1    0.772200    0.697000  +0.075200    0.003
    5    0.018900   -0.000040  +0.018940    0.003
    8   -0.262500   -0.046000  -0.216500    0.003
    Helios mitigation simulation (N=10, t=8, p_leak=0.06, shots=400, tail=[0, 1, 8, 9]):
    Calibrated additive shift b = +0.0810
    q     exact    ps_raw  mitigated   surv%
    0   0.94790   0.86100    0.94200    74.2
    1   0.77220   0.69100    0.77200    75.5
    8  -0.26250  -0.34100   -0.26000    76.1
    """
    parsed = parse_cli_stdout_log(sample_stdout)
    assert len(parsed["theory_scan"]) == 4
    assert len(parsed["run_scan"]) == 3
    assert len(parsed["mitigate_scan"]) == 3

    default_jsonl = HERE / "data" / "u1_otoc_benchmark.jsonl"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        if default_jsonl.exists():
            gen = render_all([default_jsonl], out_summary=td_p / "sum.png", save_dir=td_p / "plots", csv_out=td_p / "sum.csv")
            assert len(gen) >= 7, f"Expected all figures + csv, got {list(gen)}"
            for p in gen.values():
                assert p.exists() and p.stat().st_size > 2000, f"Empty output {p}"
        else:
            log_f = td_p / "sample.log"
            log_f.write_text(sample_stdout, encoding="utf-8")
            gen = render_all([log_f], out_summary=td_p / "sum.png", save_dir=td_p / "plots", figs="1,5", csv_out=td_p / "sum.csv")
            assert len(gen) >= 4
    print("u1_otoc_graph.py --selftest PASSED")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot trapped-ion U(1) OTOC outputs from JSONL, CSV, or CLI logs.")
    p.add_argument("--in", dest="inp", type=str, nargs="+", default=[str(HERE / "data" / "u1_otoc_benchmark.jsonl")])
    p.add_argument("--out", type=str, default=str(HERE / "u1_otoc_trapped_ion_summary.png"))
    p.add_argument("--save", type=str, default=None, help="Directory to write standalone figures 01..07")
    p.add_argument("--figs", type=str, default="all", help="Figure list/range (e.g. 'all', '1,3,5', '1-7')")
    p.add_argument("--csv", type=str, default=None, help="Optional summary metrics CSV output path")
    p.add_argument("--selftest", action="store_true", help="Run standalone graph suite selftest")
    args = p.parse_args()
    if args.selftest:
        run_selftest()
        return
    in_paths = [Path(x) for x in args.inp]
    render_all(
        in_paths,
        out_summary=Path(args.out) if args.out else None,
        save_dir=Path(args.save) if args.save else None,
        figs=args.figs,
        csv_out=Path(args.csv) if args.csv else None,
    )


if __name__ == "__main__":
    main()
