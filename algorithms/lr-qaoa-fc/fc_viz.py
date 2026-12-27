"""Publication-grade dark-mode ASCII-only visualizations for ThereminQ Modular FC.

Produces the three figures specified in Phase 4 of the Implementation Plan:
  - Fig M1: fig_m1_fc15_audit.png
      15Q FC Audit (r vs p) with Gate B sign-flip negative-control inset.
  - Fig M2: fig_m2_fc_width_ceiling.png
      15Q-93Q Width Ceiling (log r_eff vs N_q) overlaying native ACE, Mode 1,
      Mode 2, Hybrid Bridge+Loom, H2-1, Helios-1, and PyQrackIsing + BLS.
  - Fig M3: fig_m3_patch_scaling_frontier.png
      56Q & 93Q Patch-Scaling Frontier against Quantinuum H2-1 and Helios-1.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from worker_fc_loom import deduplicate_fc_rows

# Match visual theme of algorithms/lr-qaoa/lrqaoa_viz.py (dark-mode, ASCII-only).
DARK_BG = "#0f1117"
PANEL_BG = "#161b26"
GRID_COLOR = "#2a3242"
TEXT_COLOR = "#e6edf3"
MUTED_COLOR = "#9aa4b2"

COLORS = {
    "exact": "#38bdf8",
    "gate_a": "#22d3ee",
    "mode1": "#34d399",
    "mode2": "#fbbf24",
    "bridge": "#f472b6",
    "hard_cut": "#94a3b8",
    "sequential": "#fb923c",
    "neg_ctrl": "#f87171",
    "ace": "#a78bfa",
    "h2": "#ec4899",
    "helios": "#fb7185",
    "ising": "#4ade80",
}

# Published upstream QPU FC anchor points (Plan Phase 2).
QPU_REF_POINTS = {
    "quantinuum_H2-1": {"nq": 56, "r": 0.8718, "r_eff": 0.0793},
    "quantinuum_helios_1": {"nq": 93, "r": 0.8747, "r_eff": 0.0486},
}


def _apply_dark_style(fig: plt.Figure, axes: Sequence[plt.Axes]) -> None:
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_COLOR, labelsize=9)
        ax.xaxis.label.set_color(TEXT_COLOR)
        ax.yaxis.label.set_color(TEXT_COLOR)
        ax.title.set_color(TEXT_COLOR)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.7)


def _save_fig(fig: plt.Figure, out_path: Path | str) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return dest


def plot_fig_m1_fc15_audit(
    gate_results: Mapping[str, Any],
    out_path: Path | str = "outputs/fig_m1_fc15_audit.png",
) -> Path:
    """Fig M1: 15Q FC Audit (Delta=0.63) with Gate B negative-control inset."""
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    _apply_dark_style(fig, [ax])

    exact_rows = sorted(gate_results.get("exact_baseline", []), key=lambda r: int(r["p"]))
    if exact_rows:
        ax.plot(
            [r["p"] for r in exact_rows],
            [r["r_exact"] for r in exact_rows],
            "-o",
            color=COLORS["exact"],
            linewidth=2.2,
            markersize=6,
            label="Monolithic 15Q Exact",
        )

    gate_a = sorted(gate_results.get("gate_a", []), key=lambda r: int(r["p"]))
    if gate_a:
        ax.plot(
            [r["p"] for r in gate_a],
            [r["r_k1_exact"] for r in gate_a],
            "--^",
            color=COLORS["gate_a"],
            linewidth=1.8,
            markersize=5,
            label="Gate A: K=1 (14Q + Anchor)",
        )

    gate_c = gate_results.get("gate_c", {})
    m1_rows = sorted(
        [r for r in gate_c.get("rows", []) if r.get("mode") == "fc_loom_fwd" and r.get("n_patches") == 3],
        key=lambda r: int(r["p"]),
    )
    if m1_rows:
        m1_lbl = "Mode 1 fwd (3x5Q, max_weight_kl)"
        if gate_c.get("mode1_overshoot_monolithic"):
            m1_lbl += " [Gauge-Fixed Loom]"
        ax.plot(
            [r["p"] for r in m1_rows],
            [r["r_factorized"] for r in m1_rows],
            "-s",
            color=COLORS["mode1"],
            linewidth=1.9,
            markersize=5,
            label=m1_lbl,
        )

    m2_rows = sorted(
        [r for r in gate_c.get("rows", []) if r.get("mode") == "fc_loom_sc" and r.get("n_patches") == 3],
        key=lambda r: int(r["p"]),
    )
    if m2_rows:
        lbl = "Mode 2 sc midpoint (3x5Q)"
        if gate_c.get("mode2_overshoot"):
            lbl += " [MF Iter Solver]"
        ax.plot(
            [r["p"] for r in m2_rows],
            [r["r_factorized"] for r in m2_rows],
            "-D",
            color=COLORS["mode2"],
            linewidth=1.8,
            markersize=5,
            label=lbl,
        )

    gate_d = gate_results.get("gate_d", {})
    hc_rows = sorted(
        [r for r in gate_d.get("rows", []) if r.get("n_patches") == 3 and abs(float(r.get("lambda_loom", 1.0))) < 1e-9 and r.get("partition_method") == "max_weight_kl"],
        key=lambda r: int(r["p"]),
    )
    if hc_rows:
        ax.plot(
            [r["p"] for r in hc_rows],
            [r["r_factorized"] for r in hc_rows],
            ":x",
            color=COLORS["hard_cut"],
            linewidth=1.5,
            markersize=5,
            label="Hard Cut lambda=0 (3x5Q)",
        )

    seq_rows = sorted(
        [r for r in gate_d.get("rows", []) if r.get("n_patches") == 3 and abs(float(r.get("lambda_loom", 1.0)) - 1.0) < 1e-9 and r.get("partition_method") == "sequential"],
        key=lambda r: int(r["p"]),
    )
    if seq_rows:
        ax.plot(
            [r["p"] for r in seq_rows],
            [r["r_factorized"] for r in seq_rows],
            "-.v",
            color=COLORS["sequential"],
            linewidth=1.4,
            markersize=4,
            label="Mode 1 fwd (3x5Q, sequential)",
        )

    ax.set_title("Fig M1: 15Q FC Audit (Delta=0.63) -- Exact vs. Gauge-Fixed Ghost Loom")
    ax.set_xlabel("LR-QAOA Depth p")
    ax.set_ylabel("Approximation Ratio r")
    ax.set_ylim(0.50, 1.02)
    ax.legend(loc="lower left", fontsize=8.0, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # Gate B Sign-Flip Negative-Control Inset.
    gate_b = gate_results.get("gate_b", {}).get("rows", [])
    if gate_b:
        inset = ax.inset_axes([0.56, 0.14, 0.40, 0.34])
        inset.set_facecolor(DARK_BG)
        inset.tick_params(colors=TEXT_COLOR, labelsize=7)
        for spine in inset.spines.values():
            spine.set_color(GRID_COLOR)
        inset.grid(True, color=GRID_COLOR, linewidth=0.5, alpha=0.6)

        for mode_name, color, marker, label in (
            ("fc_loom_fwd", COLORS["neg_ctrl"], "o", "M1 -gamma"),
            ("fc_loom_sc", COLORS["mode2"], "s", "M2 -gamma"),
        ):
            grp = sorted(
                [r for r in gate_b if r.get("mode") == mode_name and r.get("n_patches") == 3],
                key=lambda r: int(r["p"]),
            )
            if grp:
                inset.plot(
                    [r["p"] for r in grp],
                    [r["r_eff"] for r in grp],
                    f"-{marker}",
                    color=color,
                    linewidth=1.4,
                    markersize=4,
                    label=label,
                )
        inset.axhline(0.0, color=TEXT_COLOR, linestyle="--", linewidth=0.9)
        inset.set_title("Gate B: Sign-Flip Control (r_eff <= 0)", color=TEXT_COLOR, fontsize=8)
        inset.set_xlabel("p", color=TEXT_COLOR, fontsize=7)
        inset.set_ylabel("r_eff", color=TEXT_COLOR, fontsize=7)
        inset.legend(loc="lower left", fontsize=6.5, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_fig_m2_fc_width_ceiling(
    fc_rows: Sequence[Mapping[str, Any]],
    native_ace_rows: Sequence[Mapping[str, Any]] | None = None,
    ising_rows: Sequence[Mapping[str, Any]] | None = None,
    qpu_baselines: Mapping[str, Mapping[str, Any]] | None = None,
    out_path: Path | str = "outputs/fig_m2_fc_width_ceiling.png",
    target_p: int | None = 3,
) -> Path:
    """Fig M2: 15Q-93Q FC Width Ceiling (log-scale r_eff vs. N_q, matched depth)."""
    rows = deduplicate_fc_rows(fc_rows)
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    _apply_dark_style(fig, [ax])

    def _best_by_nq(
        data: Sequence[Mapping[str, Any]],
        pred: Any,
        label: str,
        color: str,
        marker: str,
        linestyle: str = "-",
        enforce_p: bool = True,
    ) -> None:
        best: dict[int, float] = {}
        for r in data:
            if r.get("status") not in (None, "ok"):
                continue
            if float(r.get("gamma_sign", 1.0)) < 0:
                continue
            if enforce_p and target_p is not None and r.get("p") is not None and int(r["p"]) != int(target_p):
                continue
            if not pred(r):
                continue
            val = r.get("r_eff")
            if val is None or float(val) <= 0.0:
                continue
            nq = int(r["nq"])
            if nq not in best or float(val) > best[nq]:
                best[nq] = float(val)
        if best:
            xs = sorted(best.keys())
            ys = [best[n] for n in xs]
            ax.plot(xs, ys, linestyle=linestyle, marker=marker, color=color, linewidth=1.9, markersize=6, label=label)

    _best_by_nq(
        rows,
        lambda r: r.get("mode") == "fc_loom_fwd" and abs(float(r.get("lambda_loom", 1.0)) - 1.0) < 1e-9,
        "Mode 1: Ghost Loom (fwd)",
        COLORS["mode1"],
        "o",
        enforce_p=True,
    )
    _best_by_nq(
        rows,
        lambda r: r.get("mode") == "fc_loom_sc" and abs(float(r.get("lambda_loom", 1.0)) - 1.0) < 1e-9,
        "Mode 2: Ghost Loom (sc)",
        COLORS["mode2"],
        "s",
        enforce_p=True,
    )
    _best_by_nq(
        rows,
        lambda r: r.get("mode") == "fc_loom_bridge" and int(r.get("bridge_bonds", 0)) > 0,
        "Mode 3: Bridge + Loom",
        COLORS["bridge"],
        "^",
        enforce_p=True,
    )

    if native_ace_rows:
        _best_by_nq(
            native_ace_rows,
            lambda r: r.get("topology") == "FC" and r.get("backend") in {"ace", "sdrp"},
            "Native Qrack ACE/SDRP",
            COLORS["ace"],
            "P",
            linestyle="--",
            enforce_p=True,
        )
    if ising_rows:
        _best_by_nq(
            ising_rows,
            lambda r: r.get("topology") == "FC",
            "PyQrackIsing + BLS (classical ref)",
            COLORS["ising"],
            "D",
            linestyle=":",
            enforce_p=False,
        )

    # Hollow markers showing Mode 1 evaluated against the exact low-shot QPU r_rand threshold.
    matched_best: dict[int, float] = {}
    for r in rows:
        if r.get("status") not in (None, "ok"):
            continue
        if float(r.get("gamma_sign", 1.0)) < 0:
            continue
        if r.get("mode") != "fc_loom_fwd" or abs(float(r.get("lambda_loom", 1.0)) - 1.0) >= 1e-9:
            continue
        if target_p is not None and r.get("p") is not None and int(r["p"]) != int(target_p):
            continue
        nq = int(r.get("nq", -1))
        if nq not in {56, 93}:
            continue
        val = r.get("r_eff_matched_qpu_shots")
        if val is None or float(val) <= 0.0:
            continue
        if nq not in matched_best or float(val) > matched_best[nq]:
            matched_best[nq] = float(val)
    if matched_best:
        m_xs = sorted(matched_best.keys())
        m_ys = [matched_best[n] for n in m_xs]
        ax.scatter(
            m_xs,
            m_ys,
            s=85,
            facecolors="none",
            edgecolors=COLORS["mode1"],
            linewidths=1.8,
            marker="o",
            zorder=6,
            label="Mode 1 (QPU-matched shots)",
        )

    # Quantinuum H2-1 and Helios-1 reference points.
    qpu = dict(QPU_REF_POINTS)
    if qpu_baselines:
        for k, v in qpu_baselines.items():
            if isinstance(v, Mapping) and "nq" in v and "r_eff" in v:
                qpu[k] = {"nq": int(v["nq"]), "r_eff": float(v["r_eff"]), "r": float(v.get("r", 0.0))}
    if "quantinuum_H2-1" in qpu:
        pt = qpu["quantinuum_H2-1"]
        ax.scatter([pt["nq"]], [pt["r_eff"]], s=95, color=COLORS["h2"], marker="v", zorder=5,
                   label=f"quantinuum_H2-1 (56Q, r_eff={pt['r_eff']:.4f})")
    if "quantinuum_helios_1" in qpu:
        pt = qpu["quantinuum_helios_1"]
        ax.scatter([pt["nq"]], [pt["r_eff"]], s=95, color=COLORS["helios"], marker="*", zorder=5,
                   label=f"quantinuum_helios_1 (93Q, r_eff={pt['r_eff']:.4f})")

    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.3)
    ax.set_xlabel("Problem Width N_q (qubits)")
    ax.set_ylabel("Effective Approximation Ratio r_eff (log scale)")
    title_tag = f"15Q-93Q, p={int(target_p)}" if target_p is not None else "15Q-93Q"
    ax.set_title(f"Fig M2: FC Width Ceiling ({title_tag}) -- Modular Ghost Loom vs. Native ACE & QPU")
    ax.legend(loc="lower left", fontsize=8.0, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def plot_fig_m3_patch_scaling_frontier(
    fc_rows: Sequence[Mapping[str, Any]],
    out_path: Path | str = "outputs/fig_m3_patch_scaling_frontier.png",
    target_p: int | None = 3,
) -> Path:
    """Fig M3: 56Q & 93Q Patch-Scaling Frontier against H2-1 and Helios-1 (depth-separated)."""
    rows = [
        r for r in deduplicate_fc_rows(fc_rows)
        if r.get("status") in (None, "ok") and float(r.get("gamma_sign", 1.0)) > 0
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), sharey=False)
    _apply_dark_style(fig, [ax1, ax2])
    p_ref = int(target_p) if target_p is not None else 3
    has_p5_any = False

    def _collect_frontier(
        sub: Sequence[Mapping[str, Any]],
        mode_name: str,
        p_filter: int,
    ) -> dict[int, float]:
        pts: dict[int, float] = {}
        for r in sub:
            if r.get("mode") != mode_name:
                continue
            if r.get("p") is not None and int(r["p"]) != p_filter:
                continue
            if mode_name != "fc_loom_bridge" and abs(float(r.get("lambda_loom", 1.0)) - 1.0) > 1e-9:
                continue
            k_p = int(r.get("n_patches", 0))
            patch_qb = max(r.get("patch_sizes", [0])) if r.get("patch_sizes") else max(1, (int(r.get("nq", 1)) - 1) // max(1, k_p))
            val = r.get("r_factorized") if r.get("r_factorized") is not None else r.get("r_shots")
            if val is None:
                continue
            if patch_qb not in pts or float(val) > pts[patch_qb]:
                pts[patch_qb] = float(val)
        return pts

    for ax, target_nq, qpu_name, qpu_r, qpu_reff, qpu_col in (
        (ax1, 56, "quantinuum_H2-1", 0.8718, 0.0793, COLORS["h2"]),
        (ax2, 93, "quantinuum_helios_1", 0.8747, 0.0486, COLORS["helios"]),
    ):
        sub = [r for r in rows if int(r.get("nq", -1)) == target_nq]
        for mode_name, label, color, marker in (
            ("fc_loom_fwd", f"Mode 1 (fwd, p={p_ref})", COLORS["mode1"], "o"),
            ("fc_loom_sc", f"Mode 2 (sc, p={p_ref})", COLORS["mode2"], "s"),
            ("fc_loom_bridge", f"Mode 3 (bridge, p={p_ref})", COLORS["bridge"], "^"),
        ):
            pts = _collect_frontier(sub, mode_name, p_ref)
            if pts:
                xs = sorted(pts.keys())
                ys = [pts[x] for x in xs]
                ax.plot(xs, ys, f"-{marker}", color=color, linewidth=1.9, markersize=6, label=label)

        if p_ref == 3:
            pts_p5 = _collect_frontier(sub, "fc_loom_fwd", 5)
            if pts_p5:
                has_p5_any = True
                xs = sorted(pts_p5.keys())
                ys = [pts_p5[x] for x in xs]
                ax.plot(xs, ys, "--D", color=COLORS["gate_a"], linewidth=1.7, markersize=5, label="Mode 1 (fwd, p=5)")

        ax.axhline(qpu_r, color=qpu_col, linestyle="--", linewidth=1.5, label=f"{qpu_name} r={qpu_r:.4f} (r_eff={qpu_reff:.4f})")
        ax.set_title(f"{target_nq}Q FC Patch-Scaling Frontier")
        ax.set_xlabel("Max Patch Width (qubits)")
        ax.set_ylabel("Approximation Ratio r_factorized")
        ax.legend(loc="lower right", fontsize=8.0, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    depth_note = f"p={p_ref} matched + p=5 frontier" if has_p5_any else f"p={p_ref}"
    fig.suptitle(f"Fig M3: 56Q & 93Q FC Patch-Scaling Frontier ({depth_note}, r_factorized vs. Exact Patch Width)", color=TEXT_COLOR, fontsize=12)
    fig.tight_layout()
    return _save_fig(fig, out_path)


def build_all_fc_figures(
    gate_results: Mapping[str, Any] | None = None,
    fc_rows: Sequence[Mapping[str, Any]] | None = None,
    native_ace_rows: Sequence[Mapping[str, Any]] | None = None,
    ising_rows: Sequence[Mapping[str, Any]] | None = None,
    out_dir: Path | str = "outputs",
    target_p: int | None = 3,
) -> dict[str, Path]:
    """Generate all available ThereminQ Modular FC figures into ``out_dir``."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    if gate_results:
        outputs["fig_m1"] = plot_fig_m1_fc15_audit(gate_results, dest / "fig_m1_fc15_audit.png")
    if fc_rows:
        outputs["fig_m2"] = plot_fig_m2_fc_width_ceiling(
            fc_rows, native_ace_rows=native_ace_rows, ising_rows=ising_rows,
            out_path=dest / "fig_m2_fc_width_ceiling.png",
            target_p=target_p,
        )
        outputs["fig_m3"] = plot_fig_m3_patch_scaling_frontier(
            fc_rows, out_path=dest / "fig_m3_patch_scaling_frontier.png",
            target_p=target_p,
        )
    return outputs
