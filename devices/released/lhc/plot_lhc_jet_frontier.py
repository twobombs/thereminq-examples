#!/usr/bin/env python3
"""Generate publication-grade Figures L0-L3 for the LHC Jet Clustering track.

Strictly ASCII-only module using Matplotlib Agg backend. NEVER imports ``pyqrack``.
Gracefully skips any figure whose stage output JSON is missing.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import worker_lhc_loom as wk  # noqa: E402

PALETTE = {
    "loom": "#1f77b4",
    "decoupled": "#ff7f0e",
    "antikt": "#d62728",
    "exact": "#2ca02c",
    "neg": "#9467bd",
    "accent": "#17becf",
    "gray": "#6c757d",
}


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig_l0(out_dir: Path) -> Path | None:
    l0 = _load_json(out_dir / "stage_l0_calibration_15q.json")
    if l0 is None:
        return None
    rows = [r for r in wk.deduplicate_lhc_rows(wk.load_jsonl(out_dir / "telemetry_lhc_jet.jsonl")) if r.get("stage") == "L0" and r.get("status") == "ok"]
    if not rows:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle("Stage L0: 15Q Exact Calibration (Track A & Track B vs. 2^14 Brute Force)", fontsize=12, fontweight="bold")

    # Panel 1: r_fac vs p for Track B (thrust_2d)
    ax = axes[0]
    for label, flt, color, ls in (
        ("Exact 15Q", lambda r: r["mode"] == "exact_monolithic" and r["formulation"] == "thrust_2d", PALETTE["exact"], "-"),
        ("K=1 (gauge-fixed)", lambda r: r["mode"] == "lhc_loom_fwd" and int(r["n_patches"]) == 1 and r["formulation"] == "thrust_2d", PALETTE["accent"], "--"),
        ("3x5Q Loom (L=1)", lambda r: r["mode"] == "lhc_loom_fwd" and int(r["n_patches"]) == 3 and float(r["lambda_loom"]) == 1.0 and float(r["gamma_sign"]) > 0 and r["formulation"] == "thrust_2d", PALETTE["loom"], "-"),
        ("3x5Q Track A (L=1)", lambda r: r["mode"] == "lhc_loom_fwd" and int(r["n_patches"]) == 3 and float(r["lambda_loom"]) == 1.0 and float(r["gamma_sign"]) > 0 and r["formulation"] == "kinematic_maxcut", PALETTE["decoupled"], "-."),
    ):
        sub = [r for r in rows if flt(r)]
        if sub:
            ps = sorted({int(r["p"]) for r in sub})
            ys = [float(np.mean([r["r_factorized"] for r in sub if int(r["p"]) == p])) for p in ps]
            ax.plot(ps, ys, marker="o", label=label, color=color, linestyle=ls, linewidth=1.8)
    ax.set_xlabel("Depth p")
    ax.set_ylabel("Approximation Ratio r_fac")
    ax.set_title("15Q Calibration Curves")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Gate A anchor-shift decay
    ax = axes[1]
    ga = l0.get("gate_a_anchor_shift", [])
    for form, color in (("thrust_2d", PALETTE["loom"]), ("kinematic_maxcut", PALETTE["decoupled"])):
        sub = [x for x in ga if x["formulation"] == form]
        if sub:
            ps = sorted({int(x["p"]) for x in sub})
            ys = [float(np.mean([x["abs_delta_r_anchor"] for x in sub if int(x["p"]) == p])) for p in ps]
            ax.plot(ps, ys, marker="s", label=form, color=color, linewidth=1.8)
    ax.axhline(1.0 / 15.0, color=PALETTE["antikt"], linestyle="--", linewidth=1.2, label="1/15 bound")
    ax.set_xlabel("Depth p")
    ax.set_ylabel("|r_K1 - r_mono|")
    ax.set_title("Gate A: Anchor-Shift Decay")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Gate B negative control (-gamma)
    ax = axes[2]
    gb = l0.get("gate_b_negative_control", [])
    for form, color in (("thrust_2d", PALETTE["neg"]), ("kinematic_maxcut", PALETTE["gray"])):
        sub = [x for x in gb if x["formulation"] == form]
        if sub:
            ps = sorted({int(x["p"]) for x in sub})
            ys = [float(np.mean([x["r_eff_fac"] for x in sub if int(x["p"]) == p])) for p in ps]
            ax.plot(ps, ys, marker="v", label=f"{form} (-gamma)", color=color, linewidth=1.8)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.2, label="Random 3-sigma floor")
    ax.set_xlabel("Depth p")
    ax.set_ylabel("r_eff (factorized)")
    ax.set_title("Gate B: -gamma Negative Control")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    dest = out_dir / "fig_l0_calibration.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_fig_l1(out_dir: Path) -> Path | None:
    l1 = _load_json(out_dir / "stage_l1_frontier_summary.json")
    if l1 is None or not l1.get("curves"):
        return None
    curves = l1["curves"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle("Stage L1: Deep-Circuit LHC Frontier (p = 3 -> 200, Signed 2D Thrust)", fontsize=12, fontweight="bold")

    # Panel 1: r_fac vs p
    ax = axes[0]
    for nq, color in ((56, PALETTE["loom"]), (93, PALETTE["exact"])):
        for lam, ls, tag in ((1.0, "-", "Loom"), (0.0, "--", "Decoupled")):
            sub = sorted([c for c in curves if c["nq"] == nq and c["lambda_loom"] == lam], key=lambda x: x["p"])
            if sub:
                ax.plot([c["p"] for c in sub], [c["mean_r_fac"] for c in sub], marker="o", color=color, linestyle=ls, label=f"{nq}Q {tag}", linewidth=1.8)
    ax.set_xlabel("Depth p")
    ax.set_ylabel("Mean r_fac (exact W_eval)")
    ax.set_title("Approximation Ratio vs. Depth")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Ghost Loom Lift vs p
    ax = axes[1]
    for nq, color in ((56, PALETTE["loom"]), (93, PALETTE["exact"])):
        c1 = {c["p"]: c for c in curves if c["nq"] == nq and c["lambda_loom"] == 1.0}
        c0 = {c["p"]: c for c in curves if c["nq"] == nq and c["lambda_loom"] == 0.0}
        common = sorted(set(c1.keys()) & set(c0.keys()))
        if common:
            lifts = [c1[p]["mean_r_fac"] - c0[p]["mean_r_fac"] for p in common]
            ax.plot(common, lifts, marker="s", color=color, label=f"{nq}Q Loom Lift", linewidth=1.8)
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Depth p")
    ax.set_ylabel("Delta r_fac (L=1 - L=0)")
    ax.set_title("Decoupled Ceiling Breakout")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Peak Seam Angle vs p
    ax = axes[2]
    for nq, color in ((56, PALETTE["loom"]), (93, PALETTE["exact"])):
        sub = sorted([c for c in curves if c["nq"] == nq and c["lambda_loom"] == 1.0], key=lambda x: x["p"])
        if sub:
            ax.plot([c["p"] for c in sub], [c["max_theta_seam"] for c in sub], marker="^", color=color, label=f"{nq}Q max theta_seam", linewidth=1.8)
    ax.axhline(math.pi, color=PALETTE["antikt"], linestyle="--", linewidth=1.2, label="pi rad threshold")
    ax.set_xlabel("Depth p")
    ax.set_ylabel("Peak Seam Angle (rad)")
    ax.set_title("Adiabatic Immunity Past pi")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    dest = out_dir / "fig_l1_depth_frontier.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_fig_l2(out_dir: Path) -> Path | None:
    l2 = _load_json(out_dir / "stage_l2_controls.json")
    if l2 is None:
        return None

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    fig.suptitle(f"Stage L2: Coherent Controls & Engineering Ablations (p={l2.get('p_ctrl', 50)})", fontsize=12, fontweight="bold")

    # Panel 1: Deep -gamma vs +gamma
    ax = axes[0]
    pos = l2.get("positive_baselines", [])
    neg = l2.get("deep_negative_controls", [])
    labels, vp, vn = [], [], []
    for n_row in neg:
        tag = f"{n_row['nq']}Q\n{'T2' if n_row['formulation']=='thrust_2d' else 'MC'}"
        p_match = [x for x in pos if x["nq"] == n_row["nq"] and x["formulation"] == n_row["formulation"]]
        labels.append(tag)
        vn.append(float(n_row["r_eff"]))
        vp.append(float(p_match[0]["r_eff"]) if p_match else 0.0)
    if labels:
        x = np.arange(len(labels))
        w = 0.36
        ax.bar(x - w / 2, vp, w, label="+gamma", color=PALETTE["loom"])
        ax.bar(x + w / 2, vn, w, label="-gamma", color=PALETTE["neg"])
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("r_eff (vs. 3-sigma random)")
    ax.set_title("Deep Sign-Flip Control")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: 5-anchor invariance
    ax = axes[1]
    anc = l2.get("anchor_invariance_56q", [])
    if anc:
        names = [a["label"].replace("_", "\n") for a in anc]
        vals = [float(a["r_fac"]) for a in anc]
        ax.bar(np.arange(len(names)), vals, color=PALETTE["accent"])
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, fontsize=7)
        lo = min(vals) - 0.03
        hi = min(1.02, max(vals) + 0.03)
        ax.set_ylim(max(0.0, lo), hi)
        ax.set_title(f"5-Anchor Invariance (std={l2.get('anchor_r_fac_std', 0):.4f})")
    else:
        ax.set_title("5-Anchor Invariance")
    ax.set_ylabel("r_fac (56Q 4x14Q)")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Engineering ablations
    ax = axes[2]
    abl = l2.get("engineering_ablations_56q", [])
    if abl:
        # Deduplicate keeping best/latest per variant label
        uniq: dict[str, dict[str, Any]] = {}
        for item in abl:
            uniq[item["variant"]] = item
        items = sorted(uniq.values(), key=lambda z: -z["r_fac"])
        names = [it["variant"].replace("+", "\n") for it in items]
        vals = [float(it["r_fac"]) for it in items]
        colors = [
            PALETTE["exact"]
            if it["variant"] in ("abs_weight_kl+max_norm",)
            else (PALETTE["accent"] if it["variant"] == "abs_weight_kl+rms_tanh" else PALETTE["gray"])
            for it in items
        ]
        ax.bar(np.arange(len(names)), vals, color=colors)
        ax.set_xticks(np.arange(len(names)))
        ax.set_xticklabels(names, fontsize=7)
        ax.set_ylim(max(0.0, min(vals) - 0.04), min(1.02, max(vals) + 0.03))
    ax.set_ylabel("r_fac (56Q 4x14Q)")
    ax.set_title("Sec. 3.1/3.2 Ablations")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    dest = out_dir / "fig_l2_controls.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_fig_l3(out_dir: Path) -> Path | None:
    l3 = _load_json(out_dir / "stage_l3_head_to_head.json")
    if l3 is None or not l3.get("comparison_rows"):
        return None
    rows = l3["comparison_rows"]
    p_val = l3.get("target_p", 200)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2))
    fig.suptitle(f"Stage L3: Ghost Loom (p={p_val}) vs. Greedy anti-kT (R=0.4)", fontsize=13, fontweight="bold")

    # Panel 1: T/T* paired comparison
    ax = axes[0, 0]
    for nq, marker, color in ((56, "o", PALETTE["loom"]), (93, "s", PALETTE["exact"])):
        sub = [r for r in rows if int(r["nq"]) == nq]
        if sub:
            ax.scatter(
                [r["antikt_t_ratio"] for r in sub],
                [r["loom_t_ratio_best"] for r in sub],
                s=70, marker=marker, color=color, label=f"{nq}Q events", zorder=3,
            )
    lo = min([r["antikt_t_ratio"] for r in rows] + [r["loom_t_ratio_best"] for r in rows]) - 0.01
    hi = 1.005
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.0, label="Parity (y=x)")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("anti-kT (R=0.4) T / T*")
    ax.set_ylabel("Ghost Loom (best shot) T / T*")
    ax.set_title("Exact Thrust Ratio Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: Heavy-jet mass rho
    ax = axes[0, 1]
    labels = [f"{r['nq']}Q #{i}" for i, r in enumerate(rows)]
    x = np.arange(len(rows))
    w = 0.27
    ax.bar(x - w, [r["rho_exact"] for r in rows], w, label="Exact T*", color=PALETTE["exact"])
    ax.bar(x, [r["rho_loom_best"] for r in rows], w, label="Ghost Loom", color=PALETTE["loom"])
    ax.bar(x + w, [r["rho_antikt"] for r in rows], w, label="anti-kT", color=PALETTE["antikt"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7, rotation=30, ha="right")
    ax.set_ylabel("Heavy-Jet Mass rho")
    ax.set_title("Heavy-Jet Mass rho = max(mA^2, mB^2) / Mevt^2")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 3: Truth hemisphere purity
    ax = axes[1, 0]
    p_rows = [r for r in rows if r.get("purity_loom_best") is not None and r.get("purity_antikt") is not None]
    if p_rows:
        xp = np.arange(len(p_rows))
        ax.bar(xp - 0.18, [r["purity_loom_best"] for r in p_rows], 0.36, label="Ghost Loom", color=PALETTE["loom"])
        ax.bar(xp + 0.18, [r["purity_antikt"] for r in p_rows], 0.36, label="anti-kT", color=PALETTE["antikt"])
        ax.set_xticks(xp)
        ax.set_xticklabels([f"{r['nq']}Q #{i}" for i, r in enumerate(p_rows)], fontsize=7, rotation=30, ha="right")
        ax.set_ylim(0.5, 1.03)
        ax.legend(fontsize=8)
    ax.set_ylabel("Truth Hemisphere Purity")
    ax.set_title("Truth Hemisphere Purity (Count Accuracy)")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: (eta, phi) collider event display
    ax = axes[1, 1]
    disp = l3.get("flagship_event_display")
    if disp:
        eta = np.asarray(disp["eta"], dtype=np.float64)
        phi = np.asarray(disp["phi"], dtype=np.float64)
        pt = np.asarray(disp["pt"], dtype=np.float64)
        lb = np.asarray(disp["loom_bits"], dtype=np.uint8)
        ab = np.asarray(disp["antikt_bits"], dtype=np.uint8)
        sizes = 18.0 + 260.0 * (pt / max(1e-6, float(np.max(pt))))
        for lab, color, name in ((0, PALETTE["loom"], "Hemisphere A"), (1, PALETTE["decoupled"], "Hemisphere B")):
            m = lb == lab
            ax.scatter(eta[m], phi[m], s=sizes[m], c=color, alpha=0.78, edgecolors="k", linewidths=0.4, label=name)
        disagree = lb != ab
        if np.any(disagree):
            ax.scatter(eta[disagree], phi[disagree], s=sizes[disagree] * 1.35, facecolors="none", edgecolors=PALETTE["antikt"], linewidths=1.5, label="Diff vs. anti-kT")
        ax.set_title(
            f"Event Display: {disp['event_id']} "
            f"(Loom={disp['loom_t_ratio']:.4f}, anti-kT={disp['antikt_t_ratio']:.4f})"
        )
        ax.set_xlabel("Pseudorapidity eta")
        ax.set_ylabel("Azimuth phi (rad)")
        ax.set_ylim(-math.pi - 0.25, math.pi + 0.25)
        ax.legend(fontsize=7, loc="upper right")
    else:
        ax.set_title("Collider Event Display (unavailable)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    dest = out_dir / "fig_l3_antikt_head_to_head.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_fig_l4(out_dir: Path) -> Path | None:
    l4 = _load_json(out_dir / "stage_l4_ising_summary.json")
    if l4 is None or not l4.get("comparison_rows"):
        return None
    comp = l4["comparison_rows"]
    s_agg = l4.get("solver_aggregates", [])
    agg_nq = l4.get("aggregates_by_nq", {})

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    fig.suptitle(
        f"Stage L4: PyQrackIsing Speedup & Hybrid Diversification (mode={l4.get('ising_mode', 'hybrid')})",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Wall-time comparison (log-scale ms) across 15Q / 56Q / 93Q
    ax = axes[0, 0]
    nqs = sorted({int(r["nq"]) for r in comp})
    x = np.arange(len(nqs))
    series = [
        ("maxcut_tfim", "tfim_wall_ms", PALETTE["accent"]),
        ("spin_glass_solver", "sgs_wall_ms", PALETTE["exact"]),
        ("spin_glass_solver_bls", "sgs_bls_wall_ms", PALETTE["loom"]),
        ("Hybrid Loom+BLS", "hybrid_loom_bls_wall_ms", PALETTE["neg"]),
        ("anti-kT R=0.4", "antikt_wall_ms", PALETTE["antikt"]),
        ("Ghost Loom", "loom_wall_ms", PALETTE["decoupled"]),
    ]
    active_series = []
    for label, key, color in series:
        vals = []
        has_any = False
        for nq in nqs:
            sub = [float(r[key]) for r in comp if int(r["nq"]) == nq and r.get(key) is not None and float(r[key]) > 0.0]
            if sub:
                vals.append(float(np.mean(sub)))
                has_any = True
            else:
                vals.append(0.0)
        if has_any:
            active_series.append((label, vals, color))
    if active_series:
        w = 0.78 / len(active_series)
        for i, (label, vals, color) in enumerate(active_series):
            offset = (i - (len(active_series) - 1) / 2.0) * w
            ax.bar(x + offset, vals, w, label=label, color=color)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{nq}Q" for nq in nqs], fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    ax.set_ylabel("Mean Wall Time (ms, log scale)")
    ax.set_title("Wall-Time Comparison (ms vs. s)")
    ax.grid(True, axis="y", alpha=0.3, which="both")

    # Panel 2: Exact Thrust Ratio T/T* across widths (Track B)
    ax = axes[0, 1]
    t_series = [
        ("anti-kT R=0.4", "antikt_t_ratio", PALETTE["antikt"]),
        ("Ghost Loom", "loom_t_ratio_best", PALETTE["decoupled"]),
        ("spin_glass_solver", "sgs_t_ratio", PALETTE["exact"]),
        ("spin_glass_solver_bls", "sgs_bls_t_ratio", PALETTE["loom"]),
        ("Hybrid Best", "hybrid_t_ratio", PALETTE["neg"]),
    ]
    active_t = []
    for label, key, color in t_series:
        vals = []
        has_any = False
        for nq in nqs:
            sub = [float(r[key]) for r in comp if int(r["nq"]) == nq and r.get(key) is not None]
            if sub:
                vals.append(float(np.mean(sub)))
                has_any = True
            else:
                vals.append(np.nan)
        if has_any:
            active_t.append((label, vals, color))
    if active_t:
        w = 0.78 / len(active_t)
        all_valid = [v for _, vs, _ in active_t for v in vs if np.isfinite(v)]
        for i, (label, vals, color) in enumerate(active_t):
            offset = (i - (len(active_t) - 1) / 2.0) * w
            plot_vals = [v if np.isfinite(v) else 0.0 for v in vals]
            ax.bar(x + offset, plot_vals, w, label=label, color=color)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Exact T*")
        lo = max(0.0, (min(all_valid) - 0.04) if all_valid else 0.8)
        ax.set_ylim(lo, 1.015)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{nq}Q" for nq in nqs], fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
    ax.set_ylabel("Mean Thrust Ratio T / T*")
    ax.set_title("Track B: Exact Thrust Ratio Comparison")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Track A (kinematic_maxcut) approximation ratio r
    ax = axes[1, 0]
    ta = [r for r in s_agg if r.get("formulation") == "kinematic_maxcut"]
    if ta:
        ta_nqs = sorted({int(r["nq"]) for r in ta})
        ta_labels = sorted({str(r["solver_label"]) for r in ta})
        xt = np.arange(len(ta_nqs))
        wt = 0.75 / max(1, len(ta_labels))
        c_list = [PALETTE["accent"], PALETTE["exact"], PALETTE["loom"], PALETTE["neg"]]
        for i, lbl in enumerate(ta_labels):
            vals = []
            for nq in ta_nqs:
                m = [r["mean_r"] for r in ta if int(r["nq"]) == nq and r["solver_label"] == lbl]
                vals.append(float(m[0]) if m else 0.0)
            offset = (i - (len(ta_labels) - 1) / 2.0) * wt
            ax.bar(xt + offset, vals, wt, label=lbl, color=c_list[i % len(c_list)])
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
        all_ta = [float(r["mean_r"]) for r in ta]
        ax.set_ylim(max(0.0, min(all_ta) - 0.06), 1.03)
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{nq}Q" for nq in ta_nqs], fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
    ax.set_ylabel("Mean Approximation Ratio r")
    ax.set_title("Track A: Kinematic Max-Cut vs. Reference")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: Solution Diversification & Hybrid pT-Weighted Truth Purity
    ax = axes[1, 1]
    nq_keys = [f"{nq}Q" for nq in nqs if f"{nq}Q" in agg_nq]
    if nq_keys:
        xd = np.arange(len(nq_keys))
        uniq = [float(agg_nq[k].get("mean_unique_partitions", 0.0)) for k in nq_keys]
        pur = [
            float(agg_nq[k]["mean_hybrid_pt_purity"])
            if agg_nq[k].get("mean_hybrid_pt_purity") is not None
            else 0.0
            for k in nq_keys
        ]
        b1 = ax.bar(xd - 0.18, uniq, 0.35, color=PALETTE["loom"], label="Unique partitions / evt")
        ax.set_xticks(xd)
        ax.set_xticklabels(nq_keys, fontsize=9)
        ax.set_ylabel("Mean Unique Canonical Partitions", color=PALETTE["loom"])
        ax.grid(True, axis="y", alpha=0.3)
        ax2 = ax.twinx()
        b2 = ax2.bar(xd + 0.18, pur, 0.35, color=PALETTE["exact"], label="Hybrid pT purity")
        ax2.set_ylabel("Mean pT-Weighted Truth Purity", color=PALETTE["exact"])
        ax2.set_ylim(0.5, 1.04)
        handles = [b1, b2]
        ax.legend(handles, [h.get_label() for h in handles], fontsize=7, loc="upper left")
    ax.set_title("Ensemble Diversification & Truth Purity")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    dest = out_dir / "fig_l4_pyqrackising_speedup.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def plot_fig_l5(out_dir: Path) -> Path | None:
    l5 = _load_json(out_dir / "stage_l5_full_event_summary.json")
    if l5 is None or not l5.get("comparison_rows"):
        return None
    curves = l5.get("curves", [])
    comp = l5.get("comparison_rows", [])
    mem = l5.get("memory_scaling", [])
    disp = l5.get("flagship_full_event_display")

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    agg = l5.get("aggregates", {})
    fig.suptitle(
        f"Stage L5: Full-Event Single-Circuit Frontier "
        f"({agg.get('min_nq', '?')}..{agg.get('max_nq', '?')}Q, p_max={agg.get('p_max', '?')})",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: r_factorized(p) beyond p=200 + lambda=0 marker
    ax = axes[0, 0]
    if curves:
        groups = sorted({(int(c["nq"]), int(c["n_patches"])) for c in curves})
        color_cycle = [PALETTE["loom"], PALETTE["accent"], PALETTE["exact"], PALETTE["neg"]]
        for gi, (nq_g, np_g) in enumerate(groups):
            col = color_cycle[gi % len(color_cycle)]
            c1 = sorted(
                [c for c in curves if int(c["nq"]) == nq_g and int(c["n_patches"]) == np_g and float(c["lambda_loom"]) == 1.0],
                key=lambda x: int(x["p"]),
            )
            c0 = sorted(
                [c for c in curves if int(c["nq"]) == nq_g and int(c["n_patches"]) == np_g and float(c["lambda_loom"]) == 0.0],
                key=lambda x: int(x["p"]),
            )
            if c1:
                ax.plot(
                    [int(c["p"]) for c in c1],
                    [float(c["mean_r_fac"]) for c in c1],
                    marker="o",
                    linewidth=2.0,
                    color=col,
                    label=f"{nq_g}Q ({np_g}p) Loom L=1",
                )
            if c0:
                ax.scatter(
                    [int(c["p"]) for c in c0],
                    [float(c["mean_r_fac"]) for c in c0],
                    marker="x",
                    s=65,
                    color=col,
                    label=f"{nq_g}Q ({np_g}p) Decoupled L=0",
                )
        ax.axvline(200, color="gray", linestyle="--", linewidth=1.0, label="Prior p=200 ceiling")
        ax.legend(fontsize=7, loc="lower right")
    else:
        ax.text(0.5, 0.5, "No Ghost Loom depth curves\n(fast_only mode)", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Circuit Depth p")
    ax.set_ylabel("Mean Factorized Approx Ratio r_fac")
    ax.set_title("Depth Scaling Past p=200")
    ax.grid(True, alpha=0.3)

    # Panel 2: T/T* vs full event multiplicity N across Loom / Ising / Hybrid / anti-kT
    ax = axes[0, 1]
    rows_sorted = sorted(comp, key=lambda r: int(r["nq"]))
    nqs = [int(r["nq"]) for r in rows_sorted]
    x = np.arange(len(rows_sorted))
    t_series = [
        ("anti-kT R=0.4", "antikt_t_ratio", PALETTE["antikt"]),
        ("Ghost Loom", "loom_t_ratio_best", PALETTE["loom"]),
        ("PyQrackIsing", "best_ising_t_ratio", PALETTE["exact"]),
        ("Hybrid Loom+BLS", "hybrid_loom_bls_t_ratio", PALETTE["neg"]),
    ]
    active_t = []
    for label, key, color in t_series:
        vals = [float(r[key]) if r.get(key) is not None else np.nan for r in rows_sorted]
        if any(np.isfinite(v) for v in vals):
            active_t.append((label, vals, color))
    if active_t:
        w = 0.78 / len(active_t)
        all_valid = [v for _, vs, _ in active_t for v in vs if np.isfinite(v)]
        for i, (label, vals, color) in enumerate(active_t):
            offset = (i - (len(active_t) - 1) / 2.0) * w
            plot_vals = [v if np.isfinite(v) else 0.0 for v in vals]
            ax.bar(x + offset, plot_vals, w, label=label, color=color)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, label="Ref T*")
        lo = max(0.0, (min(all_valid) - 0.04) if all_valid else 0.8)
        ax.set_ylim(lo, 1.015)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{nq}Q" for nq in nqs], fontsize=8, rotation=20 if len(nqs) > 6 else 0)
        ax.legend(fontsize=7, loc="lower left")
    ax.set_ylabel("Thrust Ratio T / T*")
    ax.set_title("Full-Event Global Thrust Ratio")
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Auto-tiled statevector footprint (MiB) vs monolithic 2^N curve (log10 bytes)
    ax = axes[1, 0]
    if mem:
        ms = sorted(mem, key=lambda r: int(r["nq"]))
        mnq = np.array([float(r["nq"]) for r in ms])
        loom_log10 = np.log10(np.maximum(1.0, np.array([float(r["total_sv_mib"]) for r in ms]) * (1024.0 ** 2)))
        mono_log10 = np.array([float(r["monolithic_log10_bytes"]) for r in ms])
        ax.plot(mnq, mono_log10, marker="s", linestyle="--", color=PALETTE["neg"], label="Monolithic 16 * 2^N (log10 B)")
        ax.plot(mnq, loom_log10, marker="o", linewidth=2.0, color=PALETTE["loom"], label="Auto-tiled Ghost Loom (log10 B)")
        ax.axvline(93, color="gray", linestyle=":", linewidth=1.1, label="Prior 93Q ceiling")
        for r, lb in zip(ms, loom_log10):
            ax.annotate(
                f"{r['n_patches']}x{r['patch_qb']}Q",
                (float(r["nq"]), float(lb)),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7,
            )
        ax.legend(fontsize=7, loc="upper left")
    ax.set_xlabel("Full Event Multiplicity N (qubits)")
    ax.set_ylabel("Statevector Memory (log10 bytes)")
    ax.set_title("Memory Scaling vs. Monolithic 2^N")
    ax.grid(True, alpha=0.3)

    # Panel 4: Flagship full-event (eta, phi) collider display with anti-kT diffs
    ax = axes[1, 1]
    if disp and disp.get("eta") and disp.get("phi"):
        eta = np.asarray(disp["eta"], dtype=np.float64)
        phi = np.asarray(disp["phi"], dtype=np.float64)
        pt = np.asarray(disp["pt"], dtype=np.float64)
        b_best = np.asarray(disp["best_bits"], dtype=np.uint8)
        b_akt = np.asarray(disp["antikt_bits"], dtype=np.uint8)
        if b_best.size == b_akt.size and np.sum(b_best != b_akt) > b_best.size / 2:
            b_akt = 1 - b_akt
        sizes = np.clip(18.0 + 180.0 * (pt / max(float(pt.max()), 1e-6)), 18.0, 220.0)
        m0 = b_best == 0
        m1 = b_best == 1
        ax.scatter(eta[m0], phi[m0], s=sizes[m0], c=PALETTE["exact"], alpha=0.78, label="Hemisphere A")
        ax.scatter(eta[m1], phi[m1], s=sizes[m1], c=PALETTE["accent"], alpha=0.78, label="Hemisphere B")
        diff = b_best != b_akt
        if np.any(diff):
            ax.scatter(
                eta[diff],
                phi[diff],
                s=sizes[diff] * 1.45,
                facecolors="none",
                edgecolors=PALETTE["neg"],
                linewidths=1.4,
                label=f"anti-kT diff ({int(np.sum(diff))})",
            )
        ax.set_title(
            f"{disp['event_id']} ({disp['nq']}Q, {disp['n_patches']}x{disp['patch_qb']}Q) | "
            f"{disp['best_label']} T/T*={disp['best_t_ratio']} vs anti-kT={disp['antikt_t_ratio']}",
            fontsize=9.5,
        )
        ax.legend(fontsize=7, loc="upper right")
    ax.set_xlabel("Pseudorapidity eta")
    ax.set_ylabel("Azimuth phi (rad)")
    ax.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    dest = out_dir / "fig_l5_full_event_frontier.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def generate_all_figures(out_dir: Path | str) -> list[str]:
    d = Path(out_dir)
    out: list[str] = []
    for fn in (plot_fig_l0, plot_fig_l1, plot_fig_l2, plot_fig_l3, plot_fig_l4, plot_fig_l5):
        p = fn(d)
        if p is not None:
            out.append(str(p))
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else (MODULE_DIR / "outputs")
    figs = generate_all_figures(target)
    print(f"Generated {len(figs)} figure(s):", figs)
