#!/usr/bin/env python3
"""Stage D4 asymptotic saturation fitting, decision matrix, and Figures D1-D3.

Strictly ASCII-only module. NEVER imports ``pyqrack``.

Model:
    r_fac(p) = r_sat(K) - A * p^(-alpha)
    constrained to r_sat(K) in [max(r), 1.0], A > 0, alpha in [0.05, 5.0].

Figures exported (dark-mode, ASCII-only, 160 dpi):
  - fig_d1_depth_frontier.png
  - fig_d2_loom_dynamics_aliasing.png
  - fig_d3_pareto_depth_vs_vram.png
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEEP_DIR = Path(__file__).resolve().parent
FC_MODULAR_DIR = DEEP_DIR.parent / "lr-qaoa-fc"
NATIVE_LRQAOA_DIR = DEEP_DIR.parent / "lr-qaoa"
for _p in (str(DEEP_DIR), str(FC_MODULAR_DIR), str(NATIVE_LRQAOA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Match dark-mode palette from algorithms/lr-qaoa-fc/fc_viz.py.
DARK_BG = "#0f1117"
PANEL_BG = "#161b26"
GRID_COLOR = "#2a3242"
TEXT_COLOR = "#e6edf3"
MUTED_COLOR = "#9aa4b2"

GEOM_COLORS = {
    "2x10Q": "#38bdf8",
    "2x25Q": "#38bdf8",
    "4x14Q": "#94a3b8",
    "3x19Q": "#34d399",
    "2x28Q": "#fbbf24",
    "6x16Q": "#94a3b8",
    "5x19Q": "#22d3ee",
    "4x23Q": "#34d399",
    "29-29-29-5Q": "#fbbf24",
    "30-30-30-2Q": "#f472b6",
    "3x31Q": "#c084fc",
    "h2": "#ec4899",
    "helios": "#fb7185",
    "d1b_015": "#a78bfa",
    "d1b_010": "#fb923c",
}

QPU_ANCHORS: dict[int, dict[str, Any]] = {
    50: {"name": "H2-1 (50Q, p=4, 50 shots)", "p": 4, "r": 0.848987, "r_eff_qpu": 0.170034, "thr": 0.818049},
    56: {"name": "H2-1 (56Q, p=3, 8 shots)", "p": 3, "r": 0.871825, "r_eff_qpu": 0.079345, "thr": 0.860779},
    93: {"name": "Helios-1 (93Q, p=3, 10 shots)", "p": 3, "r": 0.874727, "r_eff_qpu": 0.048634, "thr": 0.868323},
}

VRAM_LABEL_BY_GEOM: dict[str, str] = {
    "4x14Q": "CPU 1 MiB",
    "3x19Q": "GPU 8 MiB",
    "2x28Q": "GPU 3.0 GiB",
    "6x16Q": "CPU 2.3 MiB",
    "5x19Q": "GPU 14 MiB",
    "4x23Q": "GPU 256 MiB",
    "29-29-29-5Q": "GPU 12 GiB",
    "30-30-30-2Q": "QPager 24 GiB",
    "3x31Q": "QPager 40 GiB",
    "2x25Q": "GPU 0.4 GiB",
}

# Exact verified shallow anchors from commit 22269dd (read-only reference).
VERIFIED_SHALLOW_ANCHORS: list[dict[str, Any]] = [
    {
        "stage": "REF-22269dd",
        "mode": "fc_loom_fwd",
        "gpu_mode": "single",
        "nq": 56,
        "p": 3,
        "delta": 0.20,
        "partition_method": "max_weight_kl",
        "n_patches": 2,
        "geometry_label": "2x28Q",
        "lambda_loom": 1.0,
        "exact_weight_frac": 0.619461,
        "r_factorized": 0.886042,
        "r_shots": 0.885334,
        "r_eff": 0.329389,
        "r_eff_matched_qpu_shots": 0.1764,
        "wall_time_s": 19.825817,
        "status": "ok",
        "source": "verified_22269dd_shallow",
    },
    {
        "stage": "REF-22269dd",
        "mode": "fc_loom_fwd",
        "gpu_mode": "single",
        "nq": 56,
        "p": 5,
        "delta": 0.20,
        "partition_method": "max_weight_kl",
        "n_patches": 2,
        "geometry_label": "2x28Q",
        "lambda_loom": 1.0,
        "exact_weight_frac": 0.619461,
        "r_factorized": 0.898242,
        "r_shots": 0.897942,
        "r_eff": 0.403126,
        "r_eff_matched_qpu_shots": 0.2669,
        "wall_time_s": 27.182184,
        "status": "ok",
        "source": "verified_22269dd_shallow",
    },
    {
        "stage": "REF-22269dd",
        "mode": "fc_loom_fwd",
        "gpu_mode": "single",
        "nq": 93,
        "p": 3,
        "delta": 0.20,
        "partition_method": "max_weight_kl",
        "n_patches": 4,
        "geometry_label": "29-29-29-5Q",
        "lambda_loom": 1.0,
        "exact_weight_frac": 0.407709,
        "r_factorized": 0.890816,
        "r_shots": 0.891547,
        "r_eff": 0.262030,
        "r_eff_matched_qpu_shots": 0.1764,
        "wall_time_s": 77.800139,
        "status": "ok",
        "source": "verified_22269dd_shallow",
    },
    {
        "stage": "REF-22269dd",
        "mode": "fc_loom_fwd",
        "gpu_mode": "single",
        "nq": 93,
        "p": 5,
        "delta": 0.20,
        "partition_method": "max_weight_kl",
        "n_patches": 4,
        "geometry_label": "29-29-29-5Q",
        "lambda_loom": 1.0,
        "exact_weight_frac": 0.407709,
        "r_factorized": 0.899076,
        "r_shots": 0.899204,
        "r_eff": 0.314131,
        "r_eff_matched_qpu_shots": 0.2345,
        "wall_time_s": 109.923494,
        "status": "ok",
        "source": "verified_22269dd_shallow",
    },
    {
        "stage": "REF-22269dd",
        "mode": "fc_loom_fwd",
        "gpu_mode": "single",
        "nq": 93,
        "p": 3,
        "delta": 0.20,
        "partition_method": "max_weight_kl",
        "n_patches": 4,
        "geometry_label": "30-30-30-2Q",
        "lambda_loom": 1.0,
        "exact_weight_frac": 0.426733,
        "r_factorized": 0.891543,
        "r_shots": 0.891574,
        "r_eff": 0.262216,
        "r_eff_matched_qpu_shots": 0.1766,
        "wall_time_s": 160.592059,
        "status": "ok",
        "source": "verified_22269dd_shallow",
    },
    {
        "stage": "REF-22269dd",
        "mode": "fc_loom_fwd",
        "gpu_mode": "single",
        "nq": 93,
        "p": 5,
        "delta": 0.20,
        "partition_method": "max_weight_kl",
        "n_patches": 4,
        "geometry_label": "30-30-30-2Q",
        "lambda_loom": 1.0,
        "exact_weight_frac": 0.426733,
        "r_factorized": 0.899923,
        "r_shots": 0.900494,
        "r_eff": 0.322908,
        "r_eff_matched_qpu_shots": 0.2443,
        "wall_time_s": 229.303051,
        "status": "ok",
        "source": "verified_22269dd_shallow",
    },
]


def _apply_dark_style(fig: plt.Figure, axes: Sequence[plt.Axes]) -> None:
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes:
        ax.set_facecolor(PANEL_BG)
        ax.tick_params(colors=TEXT_COLOR, labelsize=8.5)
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


def fit_power_law_saturation(ps: Sequence[float], rs: Sequence[float]) -> dict[str, Any]:
    """Fit r_fac(p) = r_sat - A * p^(-alpha) with r_sat in [max(r), 1.0], A > 0, alpha in [0.05, 5.0]."""
    p_arr = np.asarray(ps, dtype=np.float64)
    r_arr = np.asarray(rs, dtype=np.float64)
    mask = np.isfinite(p_arr) & np.isfinite(r_arr) & (p_arr > 0.0)
    p_arr = p_arr[mask]
    r_arr = r_arr[mask]
    n_pts = int(p_arr.size)

    if n_pts < 3:
        return {
            "r_sat": float("nan"),
            "A": float("nan"),
            "alpha": float("nan"),
            "rmse": float("nan"),
            "r2": float("nan"),
            "n_points": n_pts,
            "fit_ok": False,
            "r_sat_pinned": False,
        }

    r_max = float(np.max(r_arr))
    r_lo = min(r_max, 1.0)
    r_hi = 1.0
    if r_hi <= r_lo + 1e-12:
        r_hi = r_lo + 1e-9

    # Profile out (r_sat, A) over dense alpha grid for global initialization.
    best_sse = float("inf")
    best_params = (min(1.0, max(r_lo, r_max + 0.01)), 0.05, 0.5)
    alpha_grid = np.linspace(0.05, 5.0, 400)
    for alpha in alpha_grid:
        x = np.power(p_arr, -float(alpha))
        x_mean = float(np.mean(x))
        r_mean = float(np.mean(r_arr))
        denom = float(np.sum((x - x_mean) ** 2))
        if denom <= 1e-18:
            continue
        slope = float(np.sum((x - x_mean) * (r_arr - r_mean)) / denom)
        a_cand = -slope
        if a_cand <= 1e-12:
            continue
        r_sat_cand = r_mean + a_cand * x_mean
        if r_sat_cand < r_lo or r_sat_cand > r_hi:
            r_sat_cand = float(np.clip(r_sat_cand, r_lo, r_hi))
            a_cand = max(1e-12, float(np.sum(x * (r_sat_cand - r_arr)) / max(float(np.sum(x ** 2)), 1e-18)))
        pred = r_sat_cand - a_cand * x
        sse = float(np.sum((r_arr - pred) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_params = (r_sat_cand, a_cand, float(alpha))

    # Polish with scipy.optimize.curve_fit when available (suppress expected bound-pinning warning).
    r_sat, a_val, alpha_val = best_params
    try:
        from scipy.optimize import OptimizeWarning, curve_fit  # noqa: PLC0415

        def _model(p_v: np.ndarray, rs_p: float, a_p: float, al_p: float) -> np.ndarray:
            return rs_p - a_p * np.power(p_v, -al_p)

        a_init = max(1e-6, float(a_val))
        a_upper = max(10.0, 5.0 * a_init)
        p0 = [float(np.clip(r_sat, r_lo, r_hi)), a_init, float(np.clip(alpha_val, 0.05, 5.0))]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _pcov = curve_fit(
                _model,
                p_arr,
                r_arr,
                p0=p0,
                bounds=([r_lo, 1e-9, 0.05], [r_hi, a_upper, 5.0]),
                maxfev=10000,
            )
        r_sat, a_val, alpha_val = float(popt[0]), float(popt[1]), float(popt[2])
    except Exception:
        pass

    pred = r_sat - a_val * np.power(p_arr, -alpha_val)
    residuals = r_arr - pred
    sse = float(np.sum(residuals ** 2))
    rmse = math.sqrt(sse / float(n_pts))
    sst = float(np.sum((r_arr - np.mean(r_arr)) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 1e-18 else 0.0
    fit_ok = bool(np.isfinite(r_sat) and np.isfinite(a_val) and np.isfinite(alpha_val) and a_val > 0.0)
    r_sat_pinned = bool(fit_ok and r_sat >= 1.0 - 1e-4)
    return {
        "r_sat": round(float(r_sat), 6),
        "A": round(float(a_val), 6),
        "alpha": round(float(alpha_val), 6),
        "rmse": round(float(rmse), 6),
        "r2": round(float(r2), 6),
        "n_points": n_pts,
        "fit_ok": fit_ok,
        "r_sat_pinned": r_sat_pinned,
    }


def fit_fixed_rsat_power_law(
    ps: Sequence[float],
    rs: Sequence[float],
    r_sat_fixed: float = 1.0,
) -> dict[str, Any]:
    """Fit r_fac(p) = r_sat_fixed - A_unit * p^(-alpha_unit) via log-linear OLS + bounded polish."""
    p_arr = np.asarray(ps, dtype=np.float64)
    r_arr = np.asarray(rs, dtype=np.float64)
    gap = float(r_sat_fixed) - r_arr
    mask = np.isfinite(p_arr) & np.isfinite(gap) & (p_arr > 0.0) & (gap > 1e-12)
    p_arr = p_arr[mask]
    r_arr = r_arr[mask]
    gap = gap[mask]
    n_pts = int(p_arr.size)

    if n_pts < 2:
        return {
            "A_unit": float("nan"),
            "alpha_unit": float("nan"),
            "rmse_unit": float("nan"),
            "r2_unit": float("nan"),
        }

    # Log-linear OLS: log(r_sat_fixed - r) = log(A_unit) - alpha_unit * log(p)
    lx = np.log(p_arr)
    ly = np.log(gap)
    xm, ym = float(np.mean(lx)), float(np.mean(ly))
    denom = float(np.sum((lx - xm) ** 2))
    if denom <= 1e-18:
        return {
            "A_unit": float("nan"),
            "alpha_unit": float("nan"),
            "rmse_unit": float("nan"),
            "r2_unit": float("nan"),
        }
    slope = float(np.sum((lx - xm) * (ly - ym)) / denom)
    intercept = ym - slope * xm
    alpha_u = float(np.clip(-slope, 0.05, 5.0))
    a_u = float(max(1e-9, math.exp(intercept)))

    try:
        from scipy.optimize import OptimizeWarning, curve_fit  # noqa: PLC0415

        def _model_u(p_v: np.ndarray, a_p: float, al_p: float) -> np.ndarray:
            return float(r_sat_fixed) - a_p * np.power(p_v, -al_p)

        a_upper = max(10.0, 5.0 * a_u)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _pcov = curve_fit(
                _model_u,
                p_arr,
                r_arr,
                p0=[a_u, alpha_u],
                bounds=([1e-9, 0.05], [a_upper, 5.0]),
                maxfev=5000,
            )
        a_u, alpha_u = float(popt[0]), float(popt[1])
    except Exception:
        pass

    pred = float(r_sat_fixed) - a_u * np.power(p_arr, -alpha_u)
    sse = float(np.sum((r_arr - pred) ** 2))
    rmse = math.sqrt(sse / float(n_pts))
    sst = float(np.sum((r_arr - np.mean(r_arr)) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 1e-18 else 0.0
    return {
        "A_unit": round(float(a_u), 6),
        "alpha_unit": round(float(alpha_u), 6),
        "rmse_unit": round(float(rmse), 6),
        "r2_unit": round(float(r2), 6),
    }


def _positive_gamma_mask(df: pd.DataFrame) -> pd.Series:
    """Return boolean mask keeping only positive-ramp (gamma_sign > 0) rows."""
    if "gamma_sign" not in df.columns:
        return pd.Series(True, index=df.index)
    return df["gamma_sign"].fillna(1.0).astype(float) > 0.0


def _linear_reg(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float, float]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.size < 2 or float(np.var(x)) <= 1e-18:
        return float("nan"), float("nan"), float("nan")
    xm, ym = float(np.mean(x)), float(np.mean(y))
    slope = float(np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2))
    intercept = ym - slope * xm
    pred = slope * x + intercept
    sse = float(np.sum((y - pred) ** 2))
    sst = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - (sse / sst) if sst > 1e-18 else 0.0
    return slope, intercept, r2


def _reg_dict(grp: pd.DataFrame, y_col: str) -> dict[str, Any]:
    sub = grp[np.isfinite(grp["exact_weight_frac"]) & np.isfinite(grp[y_col])]
    n_g = int(len(sub))
    if n_g < 2:
        return {"n_geoms": n_g, "status": "insufficient_points", "slope": None, "intercept": None, "r2": None}
    y_vals = sub[y_col].astype(float).tolist()
    if y_col == "r_sat" and float(np.var(y_vals)) <= 1e-10:
        mean_y = float(np.mean(y_vals))
        status = "pinned_at_1.0" if mean_y >= 1.0 - 1e-4 else "constant"
        return {"n_geoms": n_g, "status": status, "slope": None, "intercept": None, "r2": None}
    sl, ic, r2 = _linear_reg(sub["exact_weight_frac"].astype(float).tolist(), y_vals)
    return {
        "n_geoms": n_g,
        "status": "ok" if np.isfinite(sl) else "degenerate",
        "slope": round(sl, 6) if np.isfinite(sl) else None,
        "intercept": round(ic, 6) if np.isfinite(ic) else None,
        "r2": round(r2, 6) if np.isfinite(r2) else None,
    }


def load_and_merge_frontier_df(
    parquet_path: Path | str,
    shallow_parquet: Path | str | None = None,
    include_shallow_anchors: bool = True,
) -> pd.DataFrame:
    """Load deep frontier parquet and optionally merge read-only shallow 22269dd anchors."""
    df = pd.read_parquet(parquet_path)
    if df.empty:
        return df.copy()
    df = df.copy()
    if "source" not in df.columns:
        df["source"] = "deep_run"

    # Optional external shallow parquet.
    if shallow_parquet is not None and Path(shallow_parquet).exists():
        sh_df = pd.read_parquet(shallow_parquet)
        if not sh_df.empty:
            sh_df = sh_df.copy()
            sh_df["source"] = "shallow_parquet"
            if "geometry_label" not in sh_df.columns:
                sh_df["geometry_label"] = sh_df.apply(
                    lambda r: f"{int(r.get('n_patches', 1))}p", axis=1
                )
            df = pd.concat([df, sh_df], ignore_index=True)

    if include_shallow_anchors:
        pos_mask = _positive_gamma_mask(df)
        existing_keys: set[tuple[int, str, int, str]] = set()
        for idx, r in df.iterrows():
            if (
                bool(pos_mask.loc[idx])
                and r.get("status") == "ok"
                and str(r.get("mode", "")) == "fc_loom_fwd"
                and abs(float(r.get("delta", 0.20) or 0.20) - 0.20) < 1e-6
                and abs(float(r.get("lambda_loom", 1.0) or 1.0) - 1.0) < 1e-6
                and str(r.get("partition_method", "max_weight_kl")) == "max_weight_kl"
            ):
                existing_keys.add((int(r["nq"]), str(r.get("geometry_label", "")), int(r["p"]), "fc_loom_fwd"))
        add_rows = [
            row for row in VERIFIED_SHALLOW_ANCHORS
            if (int(row["nq"]), str(row["geometry_label"]), int(row["p"]), "fc_loom_fwd") not in existing_keys
        ]
        if add_rows:
            df = pd.concat([df, pd.DataFrame(add_rows)], ignore_index=True)

    return df


def compute_asymptotic_fits(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Fit power-law saturation separately for Ghost Loom (lam=1) and decoupled (lam=0)."""
    sub = df[
        (df["status"] == "ok")
        & _positive_gamma_mask(df)
        & (df["mode"] == "fc_loom_fwd")
        & (df["partition_method"].fillna("max_weight_kl") == "max_weight_kl")
        & (df["nq"].astype(int) >= 20)
    ].copy()
    # Keep default ramp slope per width (0.30 for 20Q, 0.20 for >= 50Q).
    if not sub.empty:
        sub["lam_key"] = np.where(
            np.abs(sub["lambda_loom"].fillna(1.0).astype(float) - 1.0) < 1e-9,
            1.0,
            np.where(np.abs(sub["lambda_loom"].fillna(1.0).astype(float)) < 1e-9, 0.0, np.nan),
        )
        keep_mask = np.isfinite(sub["lam_key"]) & (
            ((sub["nq"].astype(int) == 20) & (np.abs(sub["delta"].astype(float) - 0.30) < 1e-6))
            | ((sub["nq"].astype(int) >= 50) & (np.abs(sub["delta"].astype(float) - 0.20) < 1e-6))
        )
        sub = sub[keep_mask]

    fit_rows: list[dict[str, Any]] = []
    if not sub.empty:
        for (nq, geom, lam_v), grp in sub.groupby(["nq", "geometry_label", "lam_key"], sort=True):
            # Prefer default anchor rows if multiple anchors exist (e.g. D3-Anchor).
            if "stage" in grp.columns:
                non_anc = grp[grp["stage"] != "D3-Anchor"]
                if not non_anc.empty:
                    grp = non_anc
            grp_s = grp.sort_values("p").drop_duplicates(subset=["p"], keep="first")
            ps = grp_s["p"].astype(float).tolist()
            rs = grp_s["r_factorized"].astype(float).tolist()
            fit = fit_power_law_saturation(ps, rs)
            ufit = fit_fixed_rsat_power_law(ps, rs, r_sat_fixed=1.0)
            ewf = grp_s["exact_weight_frac"].dropna()
            ewf_val = float(ewf.iloc[0]) if not ewf.empty else float("nan")
            best_idx = int(np.argmax(rs))
            regime = "loom" if abs(float(lam_v) - 1.0) < 1e-9 else "decoupled"
            fit_rows.append(
                {
                    "nq": int(nq),
                    "geometry_label": str(geom),
                    "regime": regime,
                    "lambda_loom": float(lam_v),
                    "exact_weight_frac": round(ewf_val, 6) if np.isfinite(ewf_val) else float("nan"),
                    "p_min": int(min(ps)),
                    "p_max": int(max(ps)),
                    "p_best": int(ps[best_idx]),
                    "r_fac_max": round(float(rs[best_idx]), 6),
                    **fit,
                    **ufit,
                }
            )

    fits_df = pd.DataFrame(fit_rows)
    rsat_reg: dict[str, Any] = {}
    alpha_reg: dict[str, Any] = {}
    if not fits_df.empty:
        fits_df = fits_df.sort_values(["regime", "nq", "geometry_label"]).reset_index(drop=True)
        for regime in ("loom", "decoupled"):
            rsub = fits_df[(fits_df["regime"] == regime) & fits_df["fit_ok"]]
            r_dict: dict[str, Any] = {}
            a_dict: dict[str, Any] = {}
            if not rsub.empty:
                for label, grp in list(rsub.groupby("nq")) + [
                    ("pooled", rsub),
                    ("pooled_pmax_ge_50", rsub[rsub["p_max"].astype(int) >= 50]),
                ]:
                    key = f"{label}Q" if isinstance(label, (int, np.integer)) else str(label)
                    r_dict[key] = _reg_dict(grp, "r_sat")
                    a_dict[key] = _reg_dict(grp, "alpha_unit")
            rsat_reg[regime] = r_dict
            alpha_reg[regime] = a_dict

        # Attach concise summary columns for easy CSV inspection.
        loom_rsat_pool = rsat_reg.get("loom", {}).get("pooled", {})
        loom_alpha_pool = alpha_reg.get("loom", {}).get("pooled", {})
        fits_df["reg_rsat_status"] = loom_rsat_pool.get("status")
        fits_df["reg_alpha_unit_pooled_slope"] = loom_alpha_pool.get("slope")
        fits_df["reg_alpha_unit_pooled_r2"] = loom_alpha_pool.get("r2")
    return fits_df, rsat_reg, alpha_reg


def plot_fig_d1_depth_frontier(
    df: pd.DataFrame,
    fits_df: pd.DataFrame,
    out_path: Path | str,
) -> Path:
    """Fig D1: r_shots(p) and r_eff_qpu(p) vs depth p across 50Q, 56Q, and 93Q."""
    widths = [50, 56, 93]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6), sharex=False)
    _apply_dark_style(fig, list(axes.ravel()))

    fit_lookup = {}
    if not fits_df.empty:
        for _, r in fits_df.iterrows():
            if r.get("regime", "loom") == "loom":
                fit_lookup[(int(r["nq"]), str(r["geometry_label"]))] = r

    pos_mask = _positive_gamma_mask(df)
    p_max_seen = 50
    for col, nq in enumerate(widths):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]
        base = df[
            (df["status"] == "ok")
            & pos_mask
            & (df["mode"] == "fc_loom_fwd")
            & (df["partition_method"].fillna("max_weight_kl") == "max_weight_kl")
            & (np.abs(df["delta"].fillna(0.20).astype(float) - 0.20) < 1e-6)
            & (df["nq"].astype(int) == nq)
        ]
        if "stage" in base.columns:
            non_anc = base[base["stage"] != "D3-Anchor"]
            if not non_anc.empty:
                base = non_anc
        sub = base[np.abs(base["lambda_loom"].fillna(1.0).astype(float) - 1.0) < 1e-9]
        dec_sub = base[np.abs(base["lambda_loom"].fillna(1.0).astype(float)) < 1e-9]
        qpu = QPU_ANCHORS.get(nq)
        if sub.empty:
            ax_top.text(0.5, 0.5, f"No {nq}Q data", ha="center", va="center", color=MUTED_COLOR, transform=ax_top.transAxes)
            ax_bot.text(0.5, 0.5, f"No {nq}Q data", ha="center", va="center", color=MUTED_COLOR, transform=ax_bot.transAxes)
        else:
            p_max_seen = max(p_max_seen, int(sub["p"].max()))
            for geom, grp in sub.groupby("geometry_label", sort=True):
                grp_s = grp.sort_values("p").drop_duplicates(subset=["p"], keep="first")
                color = GEOM_COLORS.get(str(geom), "#cbd5e1")
                ps = grp_s["p"].astype(float).to_numpy()
                r_sh = grp_s["r_shots"].astype(float).to_numpy()
                r_fa = grp_s["r_factorized"].astype(float).to_numpy()

                frow = fit_lookup.get((nq, str(geom)))
                lbl = f"{geom} r_shots"
                if frow is not None and bool(frow.get("fit_ok")):
                    if bool(frow.get("r_sat_pinned")):
                        au = frow.get("alpha_unit")
                        if au is not None and np.isfinite(au):
                            lbl += f" (a1={float(au):.2f})"
                    else:
                        ax_top.axhline(float(frow["r_sat"]), linestyle="--", color=color, linewidth=0.9, alpha=0.55)
                ax_top.plot(ps, r_sh, "-o", color=color, linewidth=1.9, markersize=4.5, label=lbl)
                ax_top.plot(ps, r_fa, ":", color=color, linewidth=1.1, alpha=0.75)

                if "r_eff_matched_qpu_shots" in grp_s.columns:
                    reff_q = grp_s["r_eff_matched_qpu_shots"].astype(float).to_numpy()
                    ax_bot.plot(ps, reff_q, "-s", color=color, linewidth=1.8, markersize=4.2, label=f"{geom}")

            # Overlay decoupled (lam=0) curves as thin dashed reference lines to show saturation contrast.
            if not dec_sub.empty:
                for geom, dgrp in dec_sub.groupby("geometry_label", sort=True):
                    if str(geom) not in ("4x14Q", "6x16Q", "3x19Q", "4x23Q"):
                        continue
                    ds = dgrp.sort_values("p").drop_duplicates(subset=["p"], keep="first")
                    color = GEOM_COLORS.get(str(geom), "#94a3b8")
                    ax_top.plot(
                        ds["p"].astype(float).to_numpy(),
                        ds["r_factorized"].astype(float).to_numpy(),
                        "--",
                        color=color,
                        linewidth=1.1,
                        alpha=0.55,
                        label=f"{geom} lam=0",
                    )

        if qpu is not None:
            qc = GEOM_COLORS["h2" if nq < 93 else "helios"]
            ax_top.axhline(qpu["r"], color=qc, linestyle="--", linewidth=1.2, alpha=0.8)
            ax_top.scatter([qpu["p"]], [qpu["r"]], marker="*", s=120, color=qc, zorder=6, label=qpu["name"])
            ax_bot.axhline(qpu["r_eff_qpu"], color=qc, linestyle="--", linewidth=1.2, alpha=0.8)
            ax_bot.scatter([qpu["p"]], [qpu["r_eff_qpu"]], marker="*", s=120, color=qc, zorder=6, label=qpu["name"])
            dm_hi = 4.2 if nq == 50 else 3.4
            ax_bot.axvspan(0.0, dm_hi, color="#334155", alpha=0.28, label="Depth-matched")

        ax_top.set_title(f"{nq}Q FC (Delta=0.20) -- Approximation Ratio r")
        ax_top.set_ylabel("Approximation Ratio r")
        ax_top.legend(loc="lower right", fontsize=6.6, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
        ax_bot.set_title(f"{nq}Q FC -- Shot-Matched r_eff,qpu")
        ax_bot.set_xlabel("LR-QAOA Depth p")
        ax_bot.set_ylabel("r_eff (QPU-Matched Shots)")
        ax_bot.legend(loc="upper left", fontsize=6.8, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    fig.suptitle(f"Fig D1: Deep-Circuit LR-QAOA Frontier (p = 3 -> {p_max_seen}) -- Ghost Loom vs. Decoupled", color=TEXT_COLOR, fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save_fig(fig, out_path)


def plot_fig_d2_loom_dynamics_aliasing(
    df: pd.DataFrame,
    out_path: Path | str,
) -> Path:
    """Fig D2: Peak seam phase angle theta_seam^max(p) and cross-patch loom_lift(p)."""
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.4))
    _apply_dark_style(fig, [ax_l, ax_r])

    pos_mask = _positive_gamma_mask(df)
    fwd = df[
        (df["status"] == "ok")
        & pos_mask
        & (df["mode"] == "fc_loom_fwd")
        & (df["partition_method"].fillna("max_weight_kl") == "max_weight_kl")
        & (np.abs(df["lambda_loom"].fillna(1.0).astype(float) - 1.0) < 1e-9)
    ]
    if "stage" in fwd.columns:
        non_anc = fwd[fwd["stage"] != "D3-Anchor"]
        if not non_anc.empty:
            fwd = non_anc

    # Left panel: theta_seam_max vs p (plus Branch D1-B curves).
    if "theta_seam_max" in fwd.columns:
        nom = fwd[np.abs(fwd["delta"].fillna(0.20).astype(float) - 0.20) < 1e-6]
        for (nq, geom), grp in nom.groupby(["nq", "geometry_label"], sort=True):
            grp_s = grp.sort_values("p").drop_duplicates(subset=["p"], keep="first")
            th = grp_s["theta_seam_max"].astype(float).to_numpy()
            if np.all(th == 0.0):
                continue
            color = GEOM_COLORS.get(str(geom), "#cbd5e1")
            ax_l.plot(grp_s["p"].astype(float), th, "-o", color=color, linewidth=1.7, markersize=4.2, label=f"{nq}Q {geom} (d=0.20)")
        for d_val, c_key in ((0.15, "d1b_015"), (0.10, "d1b_010")):
            bsub = fwd[np.abs(fwd["delta"].astype(float) - d_val) < 1e-6]
            for (nq, geom), grp in bsub.groupby(["nq", "geometry_label"], sort=True):
                grp_s = grp.sort_values("p").drop_duplicates(subset=["p"], keep="first")
                ax_l.plot(
                    grp_s["p"].astype(float),
                    grp_s["theta_seam_max"].astype(float),
                    "--^",
                    color=GEOM_COLORS[c_key],
                    linewidth=1.3,
                    markersize=3.8,
                    alpha=0.85,
                    label=f"D1-B {nq}Q {geom} (d={d_val:.2f})",
                )
    ax_l.axhline(math.pi / 2.0, color="#fbbf24", linestyle="--", linewidth=1.2, label="pi/2 (high-field)")
    ax_l.axhline(math.pi, color="#f87171", linestyle="--", linewidth=1.4, label="pi (aliasing-risk)")
    ax_l.set_title("Peak Seam Phase Angle theta_seam^max(p)")
    ax_l.set_xlabel("LR-QAOA Depth p")
    ax_l.set_ylabel("theta_seam^max (radians)")
    ax_l.legend(loc="upper left", fontsize=6.8, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    # Right panel: cross-patch loom_lift(p) = r_fac(lam=1) - r_fac(lam=0).
    base = df[
        (df["status"] == "ok")
        & pos_mask
        & (df["mode"] == "fc_loom_fwd")
        & (df["partition_method"].fillna("max_weight_kl") == "max_weight_kl")
        & (np.abs(df["delta"].fillna(0.20).astype(float) - 0.20) < 1e-6)
    ]
    if "stage" in base.columns:
        non_anc_b = base[base["stage"] != "D3-Anchor"]
        if not non_anc_b.empty:
            base = non_anc_b
    seq_df = df[
        (df["status"] == "ok")
        & pos_mask
        & (df["mode"] == "fc_loom_fwd")
        & (df["partition_method"] == "sequential")
        & (np.abs(df["delta"].fillna(0.20).astype(float) - 0.20) < 1e-6)
        & (np.abs(df["lambda_loom"].fillna(1.0).astype(float) - 1.0) < 1e-9)
    ]
    plotted_any = False
    lift_specs = (
        (56, "4x14Q", "#94a3b8", "-o"),
        (56, "3x19Q", "#34d399", "-s"),
        (93, "6x16Q", "#38bdf8", "-o"),
        (93, "4x23Q", "#fbbf24", "-s"),
    )
    for nq, geom, color, fmt in lift_specs:
        g_l1 = base[(base["nq"].astype(int) == nq) & (base["geometry_label"] == geom) & (np.abs(base["lambda_loom"].astype(float) - 1.0) < 1e-9)]
        g_l0 = base[(base["nq"].astype(int) == nq) & (base["geometry_label"] == geom) & (np.abs(base["lambda_loom"].astype(float)) < 1e-9)]
        if g_l1.empty or g_l0.empty:
            continue
        m1 = g_l1.sort_values("p").drop_duplicates(subset=["p"], keep="first").set_index("p")["r_factorized"].astype(float)
        m0 = g_l0.sort_values("p").drop_duplicates(subset=["p"], keep="first").set_index("p")["r_factorized"].astype(float)
        common_p = sorted(set(m1.index).intersection(m0.index))
        if not common_p:
            continue
        lifts = [float(m1.loc[p] - m0.loc[p]) for p in common_p]
        ax_r.plot(common_p, lifts, fmt, color=color, linewidth=1.9, markersize=4.6, label=f"{nq}Q {geom} loom_lift")
        plotted_any = True
        sq = seq_df[(seq_df["nq"].astype(int) == nq) & (seq_df["geometry_label"] == geom)]
        if not sq.empty:
            msq = sq.sort_values("p").drop_duplicates(subset=["p"], keep="first").set_index("p")["r_factorized"].astype(float)
            for p_chk in (15, 50):
                if p_chk in msq.index and p_chk in m0.index and p_chk in m1.index:
                    kl_l = float(m0.loc[p_chk] - msq.loc[p_chk])
                    lm_l = float(m1.loc[p_chk] - m0.loc[p_chk])
                    ax_r.annotate(
                        f"p={p_chk}: kl={kl_l:+.4f}",
                        xy=(p_chk, lm_l),
                        xytext=(0, 8),
                        textcoords="offset points",
                        fontsize=7.0,
                        color=TEXT_COLOR,
                        ha="center",
                    )

    if not plotted_any:
        ax_r.text(0.5, 0.5, "No paired lam={0,1} data", ha="center", va="center", color=MUTED_COLOR, transform=ax_r.transAxes)
    ax_r.axhline(0.0, color=MUTED_COLOR, linewidth=0.9, linestyle=":")
    ax_r.set_title("Cross-Patch Ghost Loom Lift: r_fac(lam=1) - r_fac(lam=0)")
    ax_r.set_xlabel("LR-QAOA Depth p")
    ax_r.set_ylabel("loom_lift (delta r_fac)")
    ax_r.legend(loc="upper left", fontsize=7.6, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    fig.suptitle("Fig D2: Deep-Circuit Ghost Loom Dynamics & Phase-Aliasing Audit", color=TEXT_COLOR, fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, out_path)


def _pareto_frontier(xs: Sequence[float], ys: Sequence[float]) -> list[tuple[float, float]]:
    """Return non-dominated frontier points maximizing y while minimizing x."""
    pts = sorted(zip(xs, ys), key=lambda t: (t[0], -t[1]))
    front: list[tuple[float, float]] = []
    best_y = -float("inf")
    for x, y in pts:
        if y > best_y + 1e-12:
            front.append((x, y))
            best_y = y
    return front


def plot_fig_d3_pareto_depth_vs_vram(
    df: pd.DataFrame,
    out_path: Path | str,
) -> Path:
    """Fig D3: Log-time Pareto frontier comparing depth scaling vs VRAM widening."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    _apply_dark_style(fig, list(axes))

    pos_mask = _positive_gamma_mask(df)
    for ax, nq in zip(axes, (56, 93)):
        sub = df[
            (df["status"] == "ok")
            & pos_mask
            & (df["mode"] == "fc_loom_fwd")
            & (df["partition_method"].fillna("max_weight_kl") == "max_weight_kl")
            & (np.abs(df["lambda_loom"].fillna(1.0).astype(float) - 1.0) < 1e-9)
            & (np.abs(df["delta"].fillna(0.20).astype(float) - 0.20) < 1e-6)
            & (df["nq"].astype(int) == nq)
        ]
        if "stage" in sub.columns:
            non_anc = sub[sub["stage"] != "D3-Anchor"]
            if not non_anc.empty:
                sub = non_anc
        if sub.empty:
            ax.text(0.5, 0.5, f"No {nq}Q data", ha="center", va="center", color=MUTED_COLOR, transform=ax.transAxes)
            continue

        all_t: list[float] = []
        all_r: list[float] = []
        for geom, grp in sub.groupby("geometry_label", sort=True):
            grp_s = grp.sort_values("p").drop_duplicates(subset=["p"], keep="first")
            ts = np.maximum(grp_s["wall_time_s"].astype(float).to_numpy(), 0.05)
            rs = grp_s["r_shots"].astype(float).to_numpy()
            ps = grp_s["p"].astype(int).to_numpy()
            color = GEOM_COLORS.get(str(geom), "#cbd5e1")
            vram_tag = VRAM_LABEL_BY_GEOM.get(str(geom), "")
            ax.plot(ts, rs, "-o", color=color, linewidth=1.7, markersize=5.0, label=f"{geom} ({vram_tag})")
            for t_v, r_v, p_v in zip(ts, rs, ps):
                ax.annotate(f"p={p_v}", xy=(t_v, r_v), xytext=(3, 4), textcoords="offset points", fontsize=6.6, color=TEXT_COLOR)
                all_t.append(float(t_v))
                all_r.append(float(r_v))

        front = _pareto_frontier(all_t, all_r)
        if len(front) >= 2:
            ax.plot([x for x, _ in front], [y for _, y in front], "--", color="#f8fafc", linewidth=1.3, alpha=0.85, label="Pareto Frontier")

        qpu = QPU_ANCHORS.get(nq)
        if qpu is not None:
            qc = GEOM_COLORS["h2" if nq < 93 else "helios"]
            ax.axhline(qpu["r"], color=qc, linestyle="--", linewidth=1.2, alpha=0.85, label=qpu["name"])

        ax.set_xscale("log")
        ax.set_title(f"{nq}Q FC: Depth Scaling vs. VRAM Widening")
        ax.set_xlabel("Wall Time (s, log scale)")
        ax.set_ylabel("Sampled Approximation Ratio r_shots")
        ax.legend(loc="lower right", fontsize=7.0, facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)

    fig.suptitle("Fig D3: Volumetric Depth-vs-VRAM Log-Time Pareto Frontier", color=TEXT_COLOR, fontsize=12.5, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save_fig(fig, out_path)


def evaluate_decision_matrix(
    df: pd.DataFrame,
    fits_df: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate the 4 Page-5 Decision Matrix outcomes from Stage D1/D2/D5 data."""
    out: dict[str, Any] = {}
    pos_mask = _positive_gamma_mask(df)
    fwd = df[
        (df["status"] == "ok")
        & pos_mask
        & (df["mode"] == "fc_loom_fwd")
        & (df["partition_method"].fillna("max_weight_kl") == "max_weight_kl")
        & (np.abs(df["lambda_loom"].fillna(1.0).astype(float) - 1.0) < 1e-9)
        & (np.abs(df["delta"].fillna(0.20).astype(float) - 0.20) < 1e-6)
    ]

    max_theta = float(fwd["theta_seam_max"].max()) if ("theta_seam_max" in fwd.columns and not fwd.empty) else 0.0
    aliasing_hit = bool(max_theta >= math.pi)
    out["max_theta_seam_max"] = round(max_theta, 6)
    out["aliasing_detected"] = aliasing_hit

    c93_4x23 = fwd[(fwd["nq"].astype(int) == 93) & (fwd["geometry_label"] == "4x23Q") & (fwd["p"].astype(int).isin([15, 20, 30]))]
    c93_30p5 = fwd[(fwd["nq"].astype(int) == 93) & (fwd["geometry_label"] == "30-30-30-2Q") & (fwd["p"].astype(int) == 5)]
    if not c93_4x23.empty and not c93_30p5.empty:
        best_4x23 = float(c93_4x23["r_shots"].max())
        ref_30p5 = float(c93_30p5["r_shots"].max())
        out["commodity_4x23_beats_30q_p5"] = bool(best_4x23 > ref_30p5)
        out["best_4x23_deep_r_shots"] = round(best_4x23, 6)
        out["ref_30q_p5_r_shots"] = round(ref_30p5, 6)
    else:
        out["commodity_4x23_beats_30q_p5"] = None

    sub56 = df[
        (df["status"] == "ok")
        & pos_mask
        & (df["mode"] == "fc_loom_fwd")
        & (df["nq"].astype(int) == 56)
        & (df["geometry_label"] == "4x14Q")
        & (df["partition_method"].fillna("max_weight_kl") == "max_weight_kl")
        & (np.abs(df["delta"].fillna(0.20).astype(float) - 0.20) < 1e-6)
    ]
    lifts: dict[int, float] = {}
    for p_chk in (3, 5, 15, 30, 50):
        l1 = sub56[(sub56["p"].astype(int) == p_chk) & (np.abs(sub56["lambda_loom"].astype(float) - 1.0) < 1e-9)]
        l0 = sub56[(sub56["p"].astype(int) == p_chk) & (np.abs(sub56["lambda_loom"].astype(float)) < 1e-9)]
        if not l1.empty and not l0.empty:
            lifts[p_chk] = round(float(l1["r_factorized"].iloc[0] - l0["r_factorized"].iloc[0]), 6)
    out["loom_lift_by_p_56q_4x14"] = lifts
    out["loom_lift_widens_p5_to_p30"] = bool(lifts[30] > lifts[5]) if (5 in lifts and 30 in lifts) else None

    out["n_fit_geometries"] = int(len(fits_df))
    out["n_fit_ok"] = int(fits_df["fit_ok"].sum()) if (not fits_df.empty and "fit_ok" in fits_df.columns) else 0
    if not fits_df.empty and "r_sat_pinned" in fits_df.columns:
        out["n_fit_rsat_pinned"] = int(fits_df["r_sat_pinned"].sum())
    return out


def run_stage_d4_analysis(
    parquet_path: Path | str,
    out_dir: Path | str | None = None,
    shallow_parquet: Path | str | None = None,
    include_shallow_anchors: bool = True,
) -> dict[str, Any]:
    """Run Stage D4 consolidation, asymptotic fitting, decision matrix, and Figs D1-D3."""
    pq_file = Path(parquet_path).resolve()
    dest_dir = Path(out_dir).resolve() if out_dir is not None else pq_file.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    df = load_and_merge_frontier_df(
        parquet_path=pq_file,
        shallow_parquet=shallow_parquet,
        include_shallow_anchors=include_shallow_anchors,
    )
    fits_df, rsat_reg, alpha_reg = compute_asymptotic_fits(df)
    fits_csv = dest_dir / "stage_d4_asymptotic_fits.csv"
    fits_df.to_csv(fits_csv, index=False)

    f1 = plot_fig_d1_depth_frontier(df, fits_df, dest_dir / "fig_d1_depth_frontier.png")
    f2 = plot_fig_d2_loom_dynamics_aliasing(df, dest_dir / "fig_d2_loom_dynamics_aliasing.png")
    f3 = plot_fig_d3_pareto_depth_vs_vram(df, dest_dir / "fig_d3_pareto_depth_vs_vram.png")

    dm = evaluate_decision_matrix(df, fits_df)
    dm["rsat_vs_exact_weight_regression"] = rsat_reg
    dm["alpha_vs_exact_weight_regression"] = alpha_reg
    dm_path = dest_dir / "stage_d4_decision_matrix.json"
    dm_path.write_text(json.dumps(dm, indent=2), encoding="utf-8")

    print(f"[Stage D4] Saved fits CSV : {fits_csv} ({len(fits_df)} geometry-regime rows)")
    print(f"[Stage D4] Saved matrix   : {dm_path}")
    print(f"[Stage D4] Saved Fig D1   : {f1}")
    print(f"[Stage D4] Saved Fig D2   : {f2}")
    print(f"[Stage D4] Saved Fig D3   : {f3}")
    print(f"[Stage D4] r_sat reg      : {json.dumps(rsat_reg)}")
    print(f"[Stage D4] alpha_unit reg : {json.dumps(alpha_reg)}")
    print(
        "[Stage D4] Decision Matrix: "
        + json.dumps({k: v for k, v in dm.items() if not k.endswith("_regression")})
    )
    return {
        "fits_csv": str(fits_csv),
        "decision_matrix_json": str(dm_path),
        "fig_d1": str(f1),
        "fig_d2": str(f2),
        "fig_d3": str(f3),
        "rsat_regression": rsat_reg,
        "alpha_regression": alpha_reg,
        "decision_matrix": dm,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Plot Figures D1-D3 and fit r_sat(K) asymptotes")
    ap.add_argument(
        "--parquet",
        type=str,
        default=str(DEEP_DIR / "outputs" / "telemetry_fc_depth_frontier.parquet"),
    )
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--shallow-parquet", type=str, default=None)
    ap.add_argument("--no-shallow-anchors", action="store_true")
    args = ap.parse_args(argv)

    run_stage_d4_analysis(
        parquet_path=args.parquet,
        out_dir=args.out_dir,
        shallow_parquet=args.shallow_parquet,
        include_shallow_anchors=not args.no_shallow_anchors,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
