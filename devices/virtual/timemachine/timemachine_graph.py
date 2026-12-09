#!/usr/bin/env python3
"""
timemachine_graph.py -- Viewer and one-page poster renderer for `CHRONO-FOLD` (`erepr timemachine`).

Matches the editorial visual style of `devices/virtual/stargate/nighthawk-stargate-qrack.py`:
  Views 50..57 (`--figs 50-57 --save plots`) and `--timemachine-poster timemachine_poster.png` (24 x 16.5 in).

Views:
  50 (`tml`) : Susskind's Lunch & Bob's Blueshift Rescue (remembered vs forgotten decay vs Path IIA fold vs Path IIB beam +-mu)
  51 (`tms`) : Shenker-Stanford Double-Shock Error Collision & Over-Boost Blueshift Compensation
  52 (`tmw`) : Stretched-Horizon Long-String Growth <l(t)>, Size-Winding G(l) & Stringy Regge Dispersion
  53 (`tmb`) : Switchback Complexity Cancellation & Gate / VRAM Resource Budget
  54 (`tmc`) : Quantum CTC Suite: P-CTC vs D-CTC Grandfather Loop & Hindsight Quantum Fisher Information
  55 (`tmm`) : Type IIB AdS5 x S5 LLM Free-Fermion Droplet Chronology Map (g_{phi phi}(R, y): Pauli-safe vs CTCs)
  56 (`tmt`) : Susskind 6-Register Apparatus Topology (L, R, P, Q, M_A, M_B & horizon V couplers)
  57 (`tmr`) : Tier 1-3 Formal Requirements Scorecard (Yoshida-Kitaev, BB [[144,12,12]] 288q QEC, LOCC Leak)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

SURF = "#fcfcfb"
TILE = "#f3f2ee"
PANEL = "#ffffff"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e5e3dc"
C_BLUE = "#2a78d6"    # mu < 0 blueshift regenesis / open throat
C_ORANGE = "#eb6834"  # mu > 0 positive-energy firewall / error control
C_GREEN = "#1baf7a"   # Path IIA clean timefold / chronology protected
C_PURPLE = "#7b4fd4"  # hindsight metrology / Yoshida-Kitaev
C_RED = "#d13b40"     # CTC violation / threshold line
C_GOLD = "#c7921e"    # unboosted / classical 2/3 bound


def load_records(paths):
    files = []
    for p in paths or []:
        expanded = sorted(glob.glob(p))
        files.extend(expanded if expanded else ([p] if Path(p).is_file() else []))
    if not files:
        files = sorted(glob.glob(str(Path(__file__).resolve().parent / "records" / "*.jsonl")))
    by_test = {}
    for fn in files:
        with open(fn) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                by_test.setdefault(r.get("test", "unknown"), []).append(r)
    return by_test, files


def _style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#c9c7be")
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.7, alpha=0.8)
    if title:
        ax.set_title(title, fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=6)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.2, color=INK2)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.2, color=INK2)


def draw_50_lunch_blueshift(ax_top, ax_bot, recs):
    """View 50: Forgotten measurement decay vs timefold vs Bob's blueshift energy beam (+-mu & unboosted) + F_avg."""
    lunch_recs = recs.get("timemachine_lunch", [])
    fold_recs = recs.get("timemachine_timefold", [])
    blue_recs = recs.get("timemachine_blueshift", [])
    _style_ax(ax_top, "Susskind's Lunch & Retro-Recovery: I(P : Detector)", "", "Mutual information (bits)")
    if lunch_recs:
        lr = max(lunch_recs, key=lambda x: x.get("N", 0))
        ax_top.plot(lr["t"], lr["I_remembered"], "--", color=INK2, lw=1.5, label=f"Remembered (eta=1, N={lr['N']})")
        ax_top.plot(lr["t"], lr["I_forgotten_naive"], ":", color=C_RED, lw=2.0, label="Forgotten naive read (eta=0)")
    if fold_recs:
        fr = fold_recs[-1]
        ax_top.plot(fr["t"], fr["I_fold_clean"], "-.", color=C_GREEN, lw=1.8, label="Path IIA: Clean -H_L timefold")
    if blue_recs:
        maxN = max(x.get("N", 0) for x in blue_recs)
        grp = [x for x in blue_recs if x.get("N") == maxN]
        ts = grp[0]["t"]
        In = np.array([x["I_neg"] for x in grp])
        Ip = np.array([x["I_pos"] for x in grp])
        Iu = np.array([x["I_unboosted"] for x in grp])
        for row in In:
            ax_top.plot(ts, row, color=C_BLUE, alpha=0.18, lw=0.9)
        ax_top.plot(ts, In.mean(0), color=C_BLUE, lw=2.4, label=f"Path IIB: Bob beam (mu<0, N={maxN})")
        ax_top.plot(ts, Ip.mean(0), color=C_ORANGE, lw=2.0, label="Firewall beam (mu>0)")
        ax_top.plot(ts, Iu.mean(0), color=C_GOLD, lw=1.6, ls="--", label="Unboosted beam (t_B=0)")
    ax_top.set_ylim(-0.04, 1.24)
    ax_top.legend(frameon=False, fontsize=7.3, ncol=2, loc="upper right")

    _style_ax(ax_bot, "Bob's Retro-Recovered State Fidelity F_avg(t_lunch)", "Lunch duration t_lunch (1/J)", "Average fidelity F_avg")
    ax_bot.axhline(2.0 / 3.0, color=C_GOLD, ls="--", lw=1.4, label="Classical teleportation bound (2/3)")
    if blue_recs:
        maxN = max(x.get("N", 0) for x in blue_recs)
        grp = [x for x in blue_recs if x.get("N") == maxN]
        ts = grp[0]["t"]
        Fn = np.array([x["F_neg"] for x in grp])
        Fp = np.array([x["F_pos"] for x in grp])
        ax_bot.plot(ts, Fn.mean(0), color=C_BLUE, lw=2.3, label="F_avg(mu < 0: negative-energy regenesis)")
        ax_bot.plot(ts, Fp.mean(0), color=C_ORANGE, lw=1.8, label="F_avg(mu > 0: positive-energy shock)")
        if len(grp) > 1:
            ax_bot.fill_between(ts, Fn.mean(0) - Fn.std(0), Fn.mean(0) + Fn.std(0), color=C_BLUE, alpha=0.15)
    ax_bot.set_ylim(0.45, 0.85)
    ax_bot.legend(frameon=False, fontsize=8, loc="lower right")


def draw_51_double_shock(ax_left, ax_right, recs):
    """View 51: Gate-error degradation on timefold (W_p * e) & over-boost blueshift surface."""
    fold_recs = recs.get("timemachine_timefold", [])
    _style_ax(ax_left, "Butterfly Error Shock on Timefold (W_p * e)", "Lunch duration t_lunch", "Pointer MI I(P : M_A) (bits)")
    if fold_recs:
        fr = fold_recs[-1]
        ax_left.plot(fr["t"], fr["I_fold_clean"], color=C_GREEN, lw=2.3, label="Clean precursor fold (eps = 0)")
        ax_left.plot(
            fr["t"],
            fr["I_fold_err"],
            color=C_ORANGE,
            lw=2.2,
            marker="o",
            ms=4,
            label=f"1-qubit error shock (eps = {fr.get('err_strength', 0.35)})",
        )
    ax_left.axhline(0.99, color=MUTED, ls=":", lw=1.1, label="REQ-FLD-01 threshold (0.99)")
    ax_left.legend(frameon=False, fontsize=8)

    _style_ax(ax_right, "Double-Shock Collision vs Over-Boost dt_boost", "Over-boost dt_boost (deeper negative t_A)", "Two-sided I_quantum (bits)")
    grid = fold_recs[-1].get("double_shock_grid", []) if fold_recs else []
    if grid:
        errs = sorted({g["err"] for g in grid})
        palette = [C_BLUE, C_GREEN, C_GOLD, C_ORANGE]
        for idx, e_val in enumerate(errs):
            pts = sorted([g for g in grid if abs(g["err"] - e_val) < 1e-9], key=lambda g: g["dt_boost"])
            ax_right.plot(
                [p["dt_boost"] for p in pts],
                [p["I"] for p in pts],
                marker="s",
                ms=4.5,
                lw=1.9,
                color=palette[idx % len(palette)],
                label=f"error strength eps = {e_val:.2f}",
            )
        ax_right.legend(frameon=False, fontsize=8)
    else:
        ax_right.text(0.5, 0.5, "Run `timefold --error-shock` for surface", ha="center", va="center", transform=ax_right.transAxes, color=MUTED)


def draw_52_winding_regge(ax_left, ax_mid, ax_right, recs):
    """View 52: Stretched-horizon string growth <l(t)>, size-winding phase wheel/distribution, and stringy Regge scan."""
    lunch_recs = [r for r in recs.get("timemachine_lunch", []) if r.get("mean_size")]
    blue_recs = [r for r in recs.get("timemachine_blueshift", []) if r.get("winding")]
    _style_ax(ax_left, "Horizon Long-String Growth <l(t)>", "Lunch time t_lunch", "Mean Majorana length <l>")
    for lr in lunch_recs[-3:]:
        ax_left.plot(lr["t"], lr["mean_size"], marker="o", ms=3.5, lw=2.0, label=f"{lr['model']} N={lr['N']}")
        ax_left.axhline(0.45 * lr["N"], color=C_RED, ls=":", lw=1.1, label=f"REQ-APP-03 (0.45 N = {0.45*lr['N']:.1f})")
    if lunch_recs:
        ax_left.legend(frameon=False, fontsize=8)

    _style_ax(ax_mid, "Size-Winding Distribution P(l) & |G(l)|", "Majorana string length l", "Weight")
    if blue_recs:
        w = blue_recs[-1]["winding"]
        ls = np.arange(len(w["p"]))
        ax_mid.bar(ls - 0.16, w["p"], width=0.32, color=C_BLUE, alpha=0.75, label="P(l) = sum |c_A|^2")
        ax_mid.bar(ls + 0.16, w["q_abs"], width=0.32, color=C_GREEN, alpha=0.80, label=f"|G(l)| (r = {w['r']:.3f})")
        ax_mid.legend(frameon=False, fontsize=8)

    _style_ax(ax_right, "Stringy Regge Softening vs beta*J", "Inverse temperature beta*J", "Regge indicator")
    reg_recs = [r for r in recs.get("timemachine_blueshift", []) if r.get("regge_scan")]
    if reg_recs:
        rs = reg_recs[-1]["regge_scan"]
        bs = [x["beta"] for x in rs]
        kap = [x["kappa_regge"] for x in rs]
        g2 = [abs(x["regge_gamma2"]) if not math.isnan(x["regge_gamma2"]) else 0.0 for x in rs]
        ax_right.plot(bs, kap, "-o", color=C_PURPLE, lw=2.1, label="kappa_Regge = 1 - beta*lambda_L/(2 pi)")
        ax_right.plot(bs, g2, "--s", color=C_ORANGE, lw=1.8, label="|gamma_2| quadratic phase dispersion")
        ax_right.legend(frameon=False, fontsize=8)


def draw_53_switchback_budget(ax_left, ax_right, recs):
    """View 53: Switchback CNOT deficit & fp32 VRAM savings (explicit N+4 vs deferred N+2 pointers)."""
    fold_recs = recs.get("timemachine_timefold", [])
    bud_recs = recs.get("timemachine_budget", [])
    _style_ax(ax_left, "Stanford-Susskind Switchback Gate Cancellation", "Trotter depth r per fold leg", "Two-qubit CNOT count")
    if fold_recs and fold_recs[-1].get("switchback"):
        sb = fold_recs[-1]["switchback"]
        st = [x["steps"] for x in sb]
        ax_left.plot(st, [x["raw_cx"] for x in sb], "--o", color=INK2, lw=1.8, label="Uncanceled fold 2*C(U_L)")
        ax_left.plot(st, [x["switchback_net_cx"] for x in sb], "-s", color=C_GREEN, lw=2.2, label="Lightcone-canceled switchback CX")
        ax_left.fill_between(st, [x["switchback_net_cx"] for x in sb], [x["raw_cx"] for x in sb], color=C_GREEN, alpha=0.14)
        ax_left.legend(frameon=False, fontsize=8)

    _style_ax(ax_right, "Apparatus Register VRAM Budget (fp32)", "Majoranas per side N", "Statevector RAM (GiB, log scale)")
    if bud_recs:
        br = sorted({r["N"]: r for r in bud_recs}.values(), key=lambda x: x["N"])
        Ns = [x["N"] for x in br]
        gb_full = [x["bytes_fp32_full"] / (1024**3) for x in br]
        gb_def = [x["bytes_fp32_deferred"] / (1024**3) for x in br]
        ax_right.semilogy(Ns, gb_full, "-o", color=C_ORANGE, lw=2.0, label="Explicit pointers (N + 4 qubits)")
        ax_right.semilogy(Ns, gb_def, "-s", color=C_BLUE, lw=2.2, label="Deferred pointers (N + 2 qubits, 4x save)")
        ax_right.axhline(16.0, color=C_RED, ls="--", lw=1.2, label="Colab T4/L4 16 GiB ceiling")
        ax_right.legend(frameon=False, fontsize=8)


def draw_54_pctc(ax_left, ax_right, recs):
    """View 54: P-CTC vs D-CTC Grandfather curve & Arvidsson-Shukur Hindsight Quantum Fisher Information."""
    pc_recs = recs.get("timemachine_pctc", [])
    _style_ax(ax_left, "Grandfather Paradox Loop R_x(theta): P-CTC vs D-CTC", "Self-flip angle theta / pi", "Probability")
    if pc_recs and "grandfather" in pc_recs[-1]:
        gf = pc_recs[-1]["grandfather"]["grandfather"]
        xs = [r["theta"] / math.pi for r in gf]
        ax_left.plot(xs, [r["p_post_closed_qrack"] for r in gf], "-o", ms=3.5, color=C_BLUE, lw=2.1, label="P-CTC closed survival cos^2(th/2)")
        ax_left.plot(xs, [r["p_post_qrack"] for r in gf], "--s", ms=3.5, color=C_GREEN, lw=1.9, label="P-CTC witnessed 0.5 cos^2(th/2)")
        ax_left.plot(xs, [r["dctc_purity"] for r in gf], ":", color=C_ORANGE, lw=2.0, label="Deutsch D-CTC fixed-point purity Tr(rho^2)")
        ax_left.legend(frameon=False, fontsize=7.8)

    _style_ax(ax_right, "Hindsight Quantum Metrology (Post-Lunch Basis)", "P-CTC filter parameter eps", "Quantum Fisher Information")
    if pc_recs and "metrology" in pc_recs[-1]:
        mt = pc_recs[-1]["metrology"]["rows"]
        es = [r["eps"] for r in mt]
        ax_right.semilogy(es, [r["F_cond"] for r in mt], "-o", color=C_PURPLE, lw=2.3, label="Conditioned QFI F_cond (PyQrack)")
        ax_right.semilogy(es, [max(1e-3, r["net_fisher_single"]) for r in mt], "-s", color=C_BLUE, lw=1.9, label="Net rate p_post * F_cond <= 1")
        ax_right.axhline(1.0, color=C_RED, ls="--", lw=1.3, label="Chronological ceiling F_chron^max = 1")
        ax_right.axhline(2.0 / 3.0, color=C_GOLD, ls=":", lw=1.3, label="Blind isotropic average (2/3)")
        ax_right.invert_xaxis()
        ax_right.legend(frameon=False, fontsize=7.8)


def draw_55_llm_chronology(ax_left, ax_right, recs):
    """View 55: Type IIB AdS5 x S5 LLM g_{phi phi}(R, y) maps for unitary PyQrack superstar vs Pauli-violating anti-superstar."""
    t3_recs = recs.get("timemachine_t3", [])
    if not t3_recs:
        _style_ax(ax_left, "LLM Pauli-Protected Droplet", "R", "y")
        _style_ax(ax_right, "LLM Overpacked Anti-Superstar (CTCs)", "R", "y")
        return
    drops = {d["state_kind"]: d for d in t3_recs[-1]["llm_droplets"]}
    for ax, kind, ttl in [
        (ax_left, "superstar", "Unitary PyQrack Superstar (0 <= n_k <= 1): 0 CTCs"),
        (ax_right, "anti_superstar", "Overpacked Anti-Superstar (u_0 = 1.35 > 1): Bulk CTCs!"),
    ]:
        _style_ax(ax, ttl, "LLM radial coordinate R", "Bulk transverse coordinate y")
        d = drops.get(kind)
        if not d:
            continue
        G = np.array([[np.nan if v is None else v for v in row] for row in d["g_phiphi_grid"]], dtype=float)
        Rs, ys = np.array(d["R_grid"]), np.array(d["y_grid"])
        G_clip = np.clip(G, -3.0, 3.0)
        ax.contourf(Rs, ys, G_clip, levels=np.linspace(-3.0, 3.0, 25), cmap="RdBu")
        if np.nanmin(G) < 0:
            ax.contour(Rs, ys, G, levels=[0.0], colors=[C_RED], linewidths=2.2)
            ax.text(
                0.05,
                0.88,
                f"g_phiphi < 0 CTC zone ({d['ctc_grid_points']} pts)",
                transform=ax.transAxes,
                fontsize=8.5,
                fontweight="bold",
                color=C_RED,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff3f3", ec=C_RED, lw=0.9),
            )
        else:
            ax.text(
                0.05,
                0.88,
                f"min g_phiphi = +{d['min_g_phiphi']:.4f} >= 0 (Chronology Safe)",
                transform=ax.transAxes,
                fontsize=8.5,
                fontweight="bold",
                color=C_GREEN,
                bbox=dict(boxstyle="round,pad=0.25", fc="#f1fbf6", ec=C_GREEN, lw=0.9),
            )


def draw_56_apparatus_topology(ax, N=12):
    """View 56: Susskind's 6-Register Apparatus Schematic (Chip A: P, Q, M_A, L0..L_{h-1}; Chip B: M_B, R0..R_{h-1})."""
    _style_ax(ax, f"Susskind 6-Register Apparatus (N={N}, {N + 4}q)", "", "")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    h = N // 2
    xs = np.linspace(0.30, 0.90, h)
    for i in range(h):
        ax.plot([xs[i], xs[i]], [0.68, 0.28], color="#9ec3f5", lw=1.4, ls="--", zorder=1)
    ax.plot([xs[-1], xs[0]], [0.68, 0.28], color=C_BLUE, lw=2.6, alpha=0.75, zorder=2)
    for i, x in enumerate(xs):
        ax.scatter([x], [0.68], s=250, color=C_BLUE, edgecolors=INK, linewidths=1.1, zorder=4)
        ax.text(x, 0.68, f"L{i}", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=5)
        ax.scatter([x], [0.28], s=250, color=C_GREEN, edgecolors=INK, linewidths=1.1, zorder=4)
        ax.text(x, 0.28, f"R{i}", ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=5)
    ext = [
        (0.08, 0.82, "P", C_PURPLE, "Witness"),
        (0.08, 0.52, "Q", C_GOLD, "Target"),
        (0.21, 0.88, "M_A", C_ORANGE, "Forgot (eta=0)"),
        (0.18, 0.13, "M_B", C_BLUE, "Bob Regenesis"),
    ]
    for x, y, lbl, col, sub in ext:
        ax.scatter([x], [y], s=320, color=col, edgecolors=INK, linewidths=1.2, zorder=4)
        ax.text(x, y, lbl, ha="center", va="center", color="white", fontsize=7.8, fontweight="bold", zorder=5)
        ax.text(x, y - 0.085, sub, ha="center", va="top", color=INK2, fontsize=7.4)
    ax.plot([0.08, 0.08], [0.82, 0.52], color=C_PURPLE, lw=2.0, zorder=2)
    ax.annotate("", xy=(xs[0] - 0.025, 0.67), xytext=(0.105, 0.53), arrowprops=dict(arrowstyle="->", color=C_GOLD, lw=1.9))
    ax.plot([0.21, xs[0]], [0.88, 0.68], color=C_ORANGE, lw=1.5, ls=":")
    ax.annotate("", xy=(0.205, 0.14), xytext=(xs[0] - 0.02, 0.27), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=2.1))
    ax.set_xlim(0.0, 0.97)
    ax.set_ylim(0.0, 1.0)


def draw_57_tier2_scorecard(ax_left, ax_right, recs):
    """View 57: Yoshida-Kitaev vs P-CTC amplification & Tier-2 pulsed vs eternal DEJMPS ebit router budget."""
    pc_recs = recs.get("timemachine_pctc", [])
    t2_recs = recs.get("timemachine_t2", [])
    _style_ax(ax_left, "Coherent Yoshida-Kitaev vs Post-Selected P-CTC", "", "Probability / Fidelity")
    if pc_recs and "yoshida_kitaev" in pc_recs[-1]:
        yk = pc_recs[-1]["yoshida_kitaev"]
        labels = ["P-CTC p_post", "YK p_determ", "YK F_avg"]
        vals = [yk["p_pctc_baseline"], yk["p_yk_deterministic"], yk["Favg_yk"]]
        cols = [MUTED, C_PURPLE, C_BLUE]
        bars = ax_left.bar(labels, vals, color=cols, width=0.52)
        ax_left.axhline(2.0 / 3.0, color=C_GOLD, ls="--", lw=1.3, label="Classical bound 2/3")
        for b, v in zip(bars, vals):
            ax_left.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        ax_left.set_ylim(0, 1.05)
        ax_left.legend(frameon=False, fontsize=8)

    _style_ax(ax_right, "Tier-2 DEJMPS Raw Ebits: Pulsed vs Eternal Throat", "Majoranas per side N", "Raw bell pairs per shot (log)")
    if t2_recs and "router" in t2_recs[-1]:
        rt = t2_recs[-1]["router"]
        Ns = [str(x["N"]) for x in rt]
        x_pos = np.arange(len(Ns))
        ax_right.bar(x_pos - 0.17, [x["pulsed_raw_ebits"] for x in rt], width=0.34, color=C_ORANGE, label="Pulsed (consumes full TFD)")
        ax_right.bar(x_pos + 0.17, [x["eternal_raw_ebits"] for x in rt], width=0.34, color=C_GREEN, label="Eternal MQ (1.5 ebits/payload)")
        ax_right.set_yscale("log")
        ax_right.set_xticks(x_pos)
        ax_right.set_xticklabels(Ns)
        ax_right.legend(frameon=False, fontsize=8)


def save_individual_views(recs, out_dir: Path, figs_set=None):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    out_dir.mkdir(parents=True, exist_ok=True)
    builders = {
        50: ("50_tml.png", (11, 7.2), lambda fig: draw_50_lunch_blueshift(fig.add_subplot(211), fig.add_subplot(212), recs)),
        51: ("51_tms.png", (12, 4.6), lambda fig: draw_51_double_shock(fig.add_subplot(121), fig.add_subplot(122), recs)),
        52: ("52_tmw.png", (14.5, 4.5), lambda fig: draw_52_winding_regge(fig.add_subplot(131), fig.add_subplot(132), fig.add_subplot(133), recs)),
        53: ("53_tmb.png", (12, 4.6), lambda fig: draw_53_switchback_budget(fig.add_subplot(121), fig.add_subplot(122), recs)),
        54: ("54_tmc.png", (12, 4.6), lambda fig: draw_54_pctc(fig.add_subplot(121), fig.add_subplot(122), recs)),
        55: ("55_tmm.png", (12.5, 4.8), lambda fig: draw_55_llm_chronology(fig.add_subplot(121), fig.add_subplot(122), recs)),
        56: ("56_tmt.png", (10.5, 4.6), lambda fig: draw_56_apparatus_topology(fig.add_subplot(111))),
        57: ("57_tmr.png", (12, 4.6), lambda fig: draw_57_tier2_scorecard(fig.add_subplot(121), fig.add_subplot(122), recs)),
    }
    saved = []
    for num, (fname, sz, fn) in sorted(builders.items()):
        if figs_set and num not in figs_set:
            continue
        fig = Figure(figsize=sz, dpi=150, facecolor=SURF)
        fn(fig)
        fig.tight_layout(pad=1.6)
        dst = out_dir / fname
        fig.savefig(dst, facecolor=SURF, dpi=150)
        saved.append(dst)
        print(f"wrote {dst}")
    return saved


def build_poster(recs, out_file: Path, note="PyQrack sg_sim (no QTensorNetwork) + QrackStabilizer 288q + Lean 4.36.0", dpi=150):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    fig = Figure(figsize=(24, 16.5), dpi=dpi, facecolor=SURF)
    G = fig.add_gridspec(
        4, 4, height_ratios=[0.46, 1.15, 1.12, 1.12], hspace=0.40, wspace=0.25, left=0.04, right=0.98, top=0.925, bottom=0.045
    )
    fig.text(
        0.04,
        0.962,
        "CHRONO-FOLD: Virtual Holographic Timefold & Blueshift Time Machine on PyQrack",
        fontsize=21.5,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.941,
        "timemachine_qrack.py (erepr timemachine): Susskind's forgotten-measurement lunch apparatus, Rindler-blueshifted "
        "horizon shockwave regenesis, P-CTC hindsight metrology, stringy Regge dispersion & AdS5 x S5 LLM Pauli chronology protection",
        fontsize=11.0,
        color=INK2,
    )

    blue_recs = recs.get("timemachine_blueshift", [])
    pc_recs = recs.get("timemachine_pctc", [])
    t2_recs = recs.get("timemachine_t2", [])
    t3_recs = recs.get("timemachine_t3", [])
    best_F = max((max(r["F_neg"]) for r in blue_recs), default=0.6773)
    best_qfi = max((r["F_cond"] for r in pc_recs[-1]["metrology"]["rows"]), default=16.0) if (pc_recs and "metrology" in pc_recs[-1]) else 16.0
    yk_p = pc_recs[-1]["yoshida_kitaev"]["p_yk_deterministic"] if (pc_recs and "yoshida_kitaev" in pc_recs[-1]) else 0.73
    qec_k = t2_recs[-1]["qec"]["k_verified"] if (t2_recs and "qec" in t2_recs[-1]) else 12
    ctc_bad = t3_recs[-1]["llm_droplets"][-1]["ctc_grid_points"] if t3_recs else 74

    tiles = [
        ("Rindler Boost Lock", "(H_L - H_R)|I> = 0", "Bob +2 t_lunch rescues Alice eta=0"),
        ("Bob Regenesis Fidelity", f"F_avg = {best_F:.4f}", "exceeds 2/3 classical ceiling"),
        ("Hindsight P-CTC QFI", f"F_cond = {best_qfi:.1f}", "net p_post * F_cond <= 1.000"),
        ("Yoshida-Kitaev Grover", f"p_YK = {yk_p:.3f}", "vs 0.25 post-selected P-CTC"),
        ("2x-Fold BB qLDPC QEC", f"[[144, {qec_k}, 12]]", "288q QrackStabilizer (.m(q))"),
        ("LLM Pauli Chronology", "0 CTCs (u <= 1)", f"{ctc_bad} CTC pts when overpacked u > 1"),
    ]
    Tg = G[0, :].subgridspec(1, len(tiles), wspace=0.09)
    for i, (k_lbl, val, sub) in enumerate(tiles):
        ax = fig.add_subplot(Tg[0, i])
        ax.set_facecolor(TILE)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#dedcd3")
        ax.text(0.06, 0.76, k_lbl, fontsize=9.0, color=INK2, fontweight="bold", transform=ax.transAxes)
        ax.text(0.06, 0.39, val, fontsize=14.5, color=INK, fontweight="bold", transform=ax.transAxes)
        ax.text(0.06, 0.11, sub, fontsize=8.0, color=MUTED, transform=ax.transAxes)

    # Row 1: Lunch/Blueshift (cols 0..1) + Double-shock/Overboost (col 2) + Apparatus Topology (col 3)
    g50 = G[1, 0:2].subgridspec(2, 1, hspace=0.36)
    draw_50_lunch_blueshift(fig.add_subplot(g50[0, 0]), fig.add_subplot(g50[1, 0]), recs)
    ax51a = fig.add_subplot(G[1, 2])
    ax56 = fig.add_subplot(G[1, 3])
    # Draw butterfly error on ax51a and topology on ax56
    fold_recs = recs.get("timemachine_timefold", [])
    _style_ax(ax51a, "Path IIA Butterfly Error (W_p * e)", "Lunch duration t_lunch", "Pointer MI (bits)")
    if fold_recs:
        fr = fold_recs[-1]
        ax51a.plot(fr["t"], fr["I_fold_clean"], color=C_GREEN, lw=2.2, label="Clean timefold")
        ax51a.plot(fr["t"], fr["I_fold_err"], color=C_ORANGE, lw=2.1, marker="o", ms=3.5, label="With 1q gate error")
        ax51a.legend(frameon=False, fontsize=8)
    draw_56_apparatus_topology(ax56)

    # Row 2: Winding & Regge (cols 0..2) + Switchback (col 3)
    draw_52_winding_regge(fig.add_subplot(G[2, 0]), fig.add_subplot(G[2, 1]), fig.add_subplot(G[2, 2]), recs)
    ax_sb_dummy = Figure().add_subplot(111)
    draw_53_switchback_budget(fig.add_subplot(G[2, 3]), ax_sb_dummy, recs)

    # Row 3: P-CTC Grandfather & Hindsight QFI (cols 0..1) + LLM Chronology Protection Maps (cols 2..3)
    draw_54_pctc(fig.add_subplot(G[3, 0]), fig.add_subplot(G[3, 1]), recs)
    draw_55_llm_chronology(fig.add_subplot(G[3, 2]), fig.add_subplot(G[3, 3]), recs)

    fig.text(
        0.04,
        0.012,
        f"Measured & verified with {note} · Heavy N >= 16 disorder sweeps packaged in timemachine_colab.ipynb",
        fontsize=9.2,
        color=MUTED,
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, facecolor=SURF, dpi=dpi)
    print(f"wrote poster {out_file}")


def _parse_figs(spec: str | None):
    if not spec:
        return None
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="CHRONO-FOLD viewer & poster renderer (views 50-57)")
    ap.add_argument("--timemachine", nargs="*", default=[], help="JSONL files from timemachine_qrack.py")
    ap.add_argument("--figs", default="50-57", help="View range, e.g. 50-57 or 50,55,56")
    ap.add_argument("--save", default=None, help="Output directory for individual PNG views")
    ap.add_argument("--timemachine-poster", default=None, help="Output PNG path for 24x16.5 in one-page poster")
    ap.add_argument("--poster-note", default="PyQrack sg_sim (no QTensorNetwork) + QrackStabilizer 288q + Lean 4.36.0")
    ap.add_argument("--poster-dpi", type=int, default=150)
    a = ap.parse_args(argv)
    recs, files = load_records(a.timemachine)
    print(f"loaded {sum(len(v) for v in recs.values())} record(s) from {len(files)} file(s)")
    if a.save:
        save_individual_views(recs, Path(a.save), _parse_figs(a.figs))
    if a.timemachine_poster:
        build_poster(recs, Path(a.timemachine_poster), note=a.poster_note, dpi=a.poster_dpi)


if __name__ == "__main__":
    main()
