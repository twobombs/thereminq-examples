#!/usr/bin/env python3
"""Automated unit and live smoke tests for Deep-Circuit LR-QAOA Frontier.

Strictly ASCII-only. NEVER imports ``pyqrack`` in the coordinator process.

Usage:
    python3 algorithms/lr-qaoa-fc-deep/test_fc_depth_frontier.py
    python3 algorithms/lr-qaoa-fc-deep/test_fc_depth_frontier.py --unit-only
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

DEEP_DIR = Path(__file__).resolve().parent
FC_MODULAR_DIR = DEEP_DIR.parent / "lr-qaoa-fc"
NATIVE_LRQAOA_DIR = DEEP_DIR.parent / "lr-qaoa"
for _p in (str(DEEP_DIR), str(FC_MODULAR_DIR), str(NATIVE_LRQAOA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _check_ascii_sources() -> None:
    py_files = sorted(DEEP_DIR.glob("*.py"))
    assert py_files, "No Python files found in algorithms/lr-qaoa-fc-deep/."
    for path in py_files:
        raw = path.read_bytes()
        try:
            raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise AssertionError(f"Non-ASCII byte in {path.name}: {exc}") from exc
    print(f"[PASS] ASCII-only check ({len(py_files)} .py files)")


def _check_pre_import_isolation() -> None:
    code = (
        "import sys; "
        f"sys.path.insert(0, {str(DEEP_DIR)!r}); "
        "import run_fc_depth_frontier, plot_fc_depth_frontier; "
        "assert 'pyqrack' not in sys.modules, 'pyqrack leaked into coordinator sys.modules'; "
        "print('ISOLATION_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "ISOLATION_OK" in proc.stdout, (
        f"Pre-import isolation failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    print("[PASS] Pre-import isolation ('pyqrack' absent from deep coordinator sys.modules)")


def _check_aliasing_metrics() -> None:
    import run_fc_depth_frontier as rdf  # noqa: PLC0415

    # Nominal: p=3, delta=0.20, w_max=2.0, h=2.0 -> max theta = 2*0.20*2.0/2.0 = 0.40
    m_nom = rdf.compute_seam_aliasing_metrics([2.0, 1.5, 2.0], p=3, delta=0.20, w_max=2.0)
    assert math.isclose(m_nom["theta_seam_max"], 0.40, abs_tol=1e-7)
    assert m_nom["theta_seam_peak_layer"] == 2
    assert m_nom["aliasing_flag"] == "nominal"
    assert not m_nom["high_field"] and not m_nom["aliasing_risk"]

    # High-field (> pi/2, < pi): p=1, delta=0.9, w_max=2.0, h=2.0 -> theta = 1.8
    m_hf = rdf.compute_seam_aliasing_metrics([2.0], p=1, delta=0.9, w_max=2.0)
    assert math.isclose(m_hf["theta_seam_max"], 1.8, abs_tol=1e-7)
    assert m_hf["aliasing_flag"] == "high-field"
    assert m_hf["high_field"] and not m_hf["aliasing_risk"]

    # Aliasing-risk (>= pi): p=2, delta=0.20, w_max=2.0, h=[1.0, 16.0] -> theta_1 = 3.2
    m_ar = rdf.compute_seam_aliasing_metrics([1.0, 16.0], p=2, delta=0.20, w_max=2.0)
    assert math.isclose(m_ar["theta_seam_max"], 3.2, abs_tol=1e-7)
    assert m_ar["theta_seam_peak_layer"] == 1
    assert m_ar["aliasing_flag"] == "aliasing-risk"
    assert m_ar["high_field"] and m_ar["aliasing_risk"]
    print("[PASS] compute_seam_aliasing_metrics exact math & threshold flags")


def _check_gate_d1g_logic() -> None:
    import run_fc_depth_frontier as rdf  # noqa: PLC0415

    base_rows = [
        {"status": "ok", "mode": "fc_loom_fwd", "partition_method": "max_weight_kl", "lambda_loom": 1.0, "delta": 0.20, "nq": 56, "geometry_label": "3x19Q", "p": 3, "r_factorized": 0.878, "theta_seam_max": 0.4},
        {"status": "ok", "mode": "fc_loom_fwd", "partition_method": "max_weight_kl", "lambda_loom": 1.0, "delta": 0.20, "nq": 56, "geometry_label": "3x19Q", "p": 10, "r_factorized": 0.892, "theta_seam_max": 0.9},
        {"status": "ok", "mode": "fc_loom_fwd", "partition_method": "max_weight_kl", "lambda_loom": 1.0, "delta": 0.20, "nq": 56, "geometry_label": "3x19Q", "p": 20, "r_factorized": 0.905, "theta_seam_max": 1.2},
        {"status": "ok", "mode": "fc_loom_sc", "partition_method": "max_weight_kl", "lambda_loom": 1.0, "delta": 0.20, "nq": 56, "geometry_label": "3x19Q", "p": 20, "r_factorized": 0.906, "theta_seam_max": 1.2},
    ]
    g_pass = rdf.evaluate_gate_d1g(base_rows)
    assert g_pass["gate_d1g_pass"] and not g_pass["trigger_branch_d1b"]

    # Trigger 1: non-monotonic drop > 1e-4
    drop_rows = [dict(r) for r in base_rows]
    drop_rows[2]["r_factorized"] = 0.885
    g_drop = rdf.evaluate_gate_d1g(drop_rows)
    assert not g_drop["gate_d1g_pass"] and "non_monotonic_r_fac" in g_drop["trigger_reasons"]
    assert g_drop["stage_d2_p_cap_by_nq"]["56"] == 10

    # Trigger 2: theta_seam_max >= pi
    alias_rows = [dict(r) for r in base_rows]
    alias_rows[2]["theta_seam_max"] = math.pi + 0.05
    g_alias = rdf.evaluate_gate_d1g(alias_rows)
    assert not g_alias["gate_d1g_pass"] and "theta_seam_max_ge_pi" in g_alias["trigger_reasons"]

    # Trigger 3: |r_fac(sc) - r_fac(fwd)| >= 2e-3
    sc_rows = [dict(r) for r in base_rows]
    sc_rows[3]["r_factorized"] = 0.909
    g_sc = rdf.evaluate_gate_d1g(sc_rows)
    assert not g_sc["gate_d1g_pass"] and "sc_vs_fwd_diff_ge_2e-3" in g_sc["trigger_reasons"]
    print("[PASS] evaluate_gate_d1g pass & all 3 Branch D1-B trigger paths")


def _check_dedup_and_resume_keys() -> None:
    import run_fc_depth_frontier as rdf  # noqa: PLC0415

    # Ensure 5 distinct anchors at 56Q p=15 are preserved (never collapsed).
    rows = []
    for anc in (1, 53, 33, 37, 0):
        rows.append(
            {
                "stage": "D3-Anchor",
                "mode": "fc_loom_fwd",
                "gpu_mode": "cpu",
                "nq": 56,
                "anchor": anc,
                "p": 15,
                "delta": 0.20,
                "partition_method": "max_weight_kl",
                "n_patches": 4,
                "patch_sizes": [14, 14, 14, 13],
                "bridge_bonds": 0,
                "lambda_loom": 1.0,
                "gamma_sign": 1.0,
                "t_max": 1,
                "status": "ok",
            }
        )
    # Also add duplicate anchor=1 with status=error before ok; ok must win.
    rows.insert(0, dict(rows[0], status="error_exit_1"))
    # Add distinct t_max row and distinct stage row.
    rows.append(dict(rows[1], mode="fc_loom_sc", t_max=4))
    rows.append(dict(rows[1], mode="fc_loom_sc", t_max=8))
    rows.append(dict(rows[1], stage="D1"))

    dedup = rdf.deduplicate_deep_rows(rows)
    assert len(dedup) == 8, f"Expected 8 distinct rows after dedup, got {len(dedup)}"
    for r in dedup:
        assert r["status"] == "ok"

    # Verify canonical_task_key matches recorded row key for --resume skipping.
    cache: dict = {}
    spec = {
        "stage": "D3-Anchor",
        "mode": "fc_loom_fwd",
        "gpu_mode": "cpu",
        "nq": 56,
        "anchor": 33,
        "p": 15,
        "delta": 0.20,
        "partition_method": "max_weight_kl",
        "n_patches": 4,
        "lambda_loom": 1.0,
        "t_max": 1,
    }
    k_spec = rdf.canonical_task_key(spec, dataset_dir=None, graph_cache=cache)
    recorded_keys = {rdf._deep_dedup_key(r) for r in dedup}
    assert k_spec in recorded_keys, "canonical_task_key did not match recorded JSONL row key"
    print("[PASS] DEEP_DEDUP_KEYS preserves 5 anchors, distinct t_max/stage, & resume key parity")


def _check_power_law_fit() -> None:
    import plot_fc_depth_frontier as pdf  # noqa: PLC0415

    ps = [3, 5, 7, 10, 15, 20, 30, 50]
    true_rsat, true_a, true_alpha = 0.945, 0.14, 0.65
    rs = [true_rsat - true_a * (p ** (-true_alpha)) for p in ps]
    fit = pdf.fit_power_law_saturation(ps, rs)
    assert fit["fit_ok"], f"Fit failed: {fit}"
    assert abs(fit["r_sat"] - true_rsat) < 1e-3, f"r_sat mismatch: {fit}"
    assert abs(fit["A"] - true_a) < 5e-3, f"A mismatch: {fit}"
    assert abs(fit["alpha"] - true_alpha) < 1e-2, f"alpha mismatch: {fit}"
    assert fit["r2"] > 0.9999

    # Short input (<3 pts) returns fit_ok=False gracefully.
    short = pdf.fit_power_law_saturation([3, 5], [0.88, 0.89])
    assert not short["fit_ok"]

    # Fixed r_sat=1.0 fit recovery and pinned-bound detection (no OptimizeWarning).
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rs_accel = [0.870 + 0.002 * p for p in (3, 5, 10, 20, 30, 50)]
        f_pin = pdf.fit_power_law_saturation([3, 5, 10, 20, 30, 50], rs_accel)
        assert f_pin["fit_ok"] and f_pin["r_sat_pinned"]
        opt_warns = [w for w in caught if "OptimizeWarning" in str(w.category)]
        assert not opt_warns, f"Unexpected OptimizeWarning: {opt_warns}"

    u_rs = [1.0 - 0.17 * (p ** (-0.30)) for p in ps]
    ufit = pdf.fit_fixed_rsat_power_law(ps, u_rs, r_sat_fixed=1.0)
    assert abs(ufit["alpha_unit"] - 0.30) < 1e-2, f"alpha_unit mismatch: {ufit}"
    assert abs(ufit["A_unit"] - 0.17) < 5e-3, f"A_unit mismatch: {ufit}"

    # Verify decoupled vs loom separation, -gamma exclusion, and non-degenerate alpha regression.
    synth_rows = []
    for nq, geom, ewf, a_u, r_sat_dec in (
        (56, "4x14Q", 0.394, 0.24, 0.925),
        (56, "3x19Q", 0.469, 0.28, 0.935),
        (56, "2x28Q", 0.619, 0.36, 0.955),
    ):
        for p in (3, 5, 10, 20, 30, 50):
            synth_rows.append(
                {
                    "stage": "D1",
                    "status": "ok",
                    "mode": "fc_loom_fwd",
                    "partition_method": "max_weight_kl",
                    "nq": nq,
                    "geometry_label": geom,
                    "exact_weight_frac": ewf,
                    "lambda_loom": 1.0,
                    "gamma_sign": 1.0,
                    "delta": 0.20,
                    "p": p,
                    "r_factorized": 1.0 - 0.17 * (p ** (-a_u)),
                }
            )
            if geom == "4x14Q":
                synth_rows.append(
                    {
                        "stage": "D1",
                        "status": "ok",
                        "mode": "fc_loom_fwd",
                        "partition_method": "max_weight_kl",
                        "nq": nq,
                        "geometry_label": geom,
                        "exact_weight_frac": ewf,
                        "lambda_loom": 0.0,
                        "gamma_sign": 1.0,
                        "delta": 0.20,
                        "p": p,
                        "r_factorized": r_sat_dec - 0.12 * (p ** (-0.7)),
                    }
                )
    # Contaminating -gamma row must be excluded.
    synth_rows.append(
        {
            "stage": "D3-NegCtrl",
            "status": "ok",
            "mode": "fc_loom_fwd",
            "partition_method": "max_weight_kl",
            "nq": 56,
            "geometry_label": "4x14Q",
            "exact_weight_frac": 0.394,
            "lambda_loom": 1.0,
            "gamma_sign": -1.0,
            "delta": 0.20,
            "p": 50,
            "r_factorized": 0.35,
        }
    )
    fits_df, rsat_reg, alpha_reg = pdf.compute_asymptotic_fits(pd.DataFrame(synth_rows))
    assert set(fits_df["regime"]) == {"loom", "decoupled"}
    dec_row = fits_df[fits_df["regime"] == "decoupled"].iloc[0]
    assert dec_row["r_sat"] < 0.96, f"Decoupled r_sat unexpectedly high: {dec_row.to_dict()}"
    assert rsat_reg["loom"]["pooled"]["status"] == "pinned_at_1.0"
    assert rsat_reg["loom"]["pooled"]["slope"] is None
    assert alpha_reg["loom"]["pooled"]["status"] == "ok"
    assert alpha_reg["loom"]["pooled"]["slope"] > 0.4
    assert alpha_reg["loom"]["pooled"]["r2"] > 0.99
    # Negative-gamma row must not reduce loom r_fac_max at p=50.
    l4 = fits_df[(fits_df["regime"] == "loom") & (fits_df["geometry_label"] == "4x14Q")].iloc[0]
    assert l4["r_fac_max"] > 0.92
    print(
        f"[PASS] fit_power_law_saturation & alpha_unit regression: "
        f"r_sat={fit['r_sat']:.5f} alpha={fit['alpha']:.4f} "
        f"alpha_unit_slope={alpha_reg['loom']['pooled']['slope']:.4f} "
        f"R2={alpha_reg['loom']['pooled']['r2']:.5f}"
    )


def _check_d2_d5_specs() -> None:
    import run_fc_depth_frontier as rdf  # noqa: PLC0415

    # Stage D2 fast/full include 93Q 3x31Q ([31, 31, 30], 40 GiB) and guard it on 40 GiB.
    d2_fast = rdf.build_stage_d2_specs("fast", "single", shots=1000)
    d2_31 = [s for s in d2_fast if s["geometry_label"] == "3x31Q"]
    assert [s["p"] for s in d2_31] == [3, 5]
    assert d2_31[0]["patch_sizes"] == [31, 31, 30]
    sum_gib, _max_gib, _max_qb = rdf._estimate_patch_sv_bounds_gib(93, 3, 31, [31, 31, 30])
    assert math.isclose(sum_gib, 40.0, abs_tol=1e-6)
    assert sum_gib <= 0.80 * 80.0 and sum_gib > 0.80 * 40.0

    # Stage D5 fast includes p in {75, 100, 150, 200} across 56Q 3x19Q, 93Q 4x23Q, 50Q 2x25Q.
    d5_fast = rdf.build_stage_d5_specs("fast", "single", shots=1000)
    geoms = {(s["nq"], s["geometry_label"]) for s in d5_fast}
    assert geoms == {(56, "3x19Q"), (93, "4x23Q"), (50, "2x25Q")}
    assert {s["p"] for s in d5_fast if s["geometry_label"] == "3x19Q"} == {75, 100, 150, 200}
    assert "D5" in rdf._parse_stages("all")
    assert rdf._parse_stages("all").index("D5") < rdf._parse_stages("all").index("D4")
    print("[PASS] Stage D2 93Q 3x31Q (40 GiB VRAM gate) & Stage D5 ultra-deep spec checks")


def _check_live_smoke() -> None:
    with tempfile.TemporaryDirectory(prefix="fc_deep_smoke_") as tmp:
        out_dir = Path(tmp) / "outputs"
        cmd = [
            sys.executable,
            str(DEEP_DIR / "run_fc_depth_frontier.py"),
            "--stage", "all",
            "--track", "smoke",
            "--gpu-mode", "cpu",
            "--shots", "200",
            "--out-dir", str(out_dir),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise AssertionError(f"Smoke run failed with exit code {proc.returncode}")

        assert "OptimizeWarning" not in proc.stderr and "OptimizeWarning" not in proc.stdout

        expected = [
            "stage_d0_gates_15q_deep.json",
            "stage_d1_gate_decision.json",
            "stage_d3_controls.json",
            "stage_d5_ultra_deep.json",
            "telemetry_fc_depth_frontier.jsonl",
            "telemetry_fc_depth_frontier.parquet",
            "stage_d4_asymptotic_fits.csv",
            "stage_d4_decision_matrix.json",
            "fig_d1_depth_frontier.png",
            "fig_d2_loom_dynamics_aliasing.png",
            "fig_d3_pareto_depth_vs_vram.png",
        ]
        for fname in expected:
            fpath = out_dir / fname
            assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty artifact: {fpath}"

        d0 = json.loads((out_dir / "stage_d0_gates_15q_deep.json").read_text(encoding="utf-8"))
        assert d0["all_gates_passed"], f"Stage D0 failed in smoke: {d0}"
        d3 = json.loads((out_dir / "stage_d3_controls.json").read_text(encoding="utf-8"))
        assert d3["anchor_sensitivity"]["n_anchors"] == 5, f"Expected 5 anchors in D3: {d3}"
        assert d3["deep_neg_control"]["pass"] is True, f"Deep -gamma control failed: {d3['deep_neg_control']}"
        assert len(d3["deep_neg_control"]["rows"]) == 2
        d5 = json.loads((out_dir / "stage_d5_ultra_deep.json").read_text(encoding="utf-8"))
        assert d5["n_ok"] == 2
        df = pd.read_parquet(out_dir / "telemetry_fc_depth_frontier.parquet")
        assert len(df) >= 29, f"Too few parquet rows: {len(df)}"
        assert "theta_seam_max" in df.columns and "aliasing_flag" in df.columns
        dm = json.loads((out_dir / "stage_d4_decision_matrix.json").read_text(encoding="utf-8"))
        assert "alpha_vs_exact_weight_regression" in dm

        # Verify --resume skips completed tasks cleanly.
        cmd_resume = cmd + ["--resume"]
        proc2 = subprocess.run(cmd_resume, capture_output=True, text=True, check=False)
        assert proc2.returncode == 0, f"--resume run failed: {proc2.stderr}"
        assert "resume_skipped=" in proc2.stdout and "reusing passing" in proc2.stdout, (
            f"Expected resume skip messages in stdout:\n{proc2.stdout}"
        )

        print(
            f"[PASS] Live smoke E2E (--stage all --track smoke --gpu-mode cpu): "
            f"parquet_rows={len(df)}, 5-anchor_std={d3['anchor_sensitivity'].get('std')}, "
            f"neg_ctrl_pass={d3['deep_neg_control']['pass']}, d5_ok={d5['n_ok']}, "
            f"all 3 PNGs generated & --resume verified"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="Unit and smoke tests for lr-qaoa-fc-deep")
    ap.add_argument("--unit-only", action="store_true")
    args = ap.parse_args()

    print("=== Deep-Circuit LR-QAOA Frontier: Verification Suite ===")
    _check_ascii_sources()
    _check_pre_import_isolation()
    _check_aliasing_metrics()
    _check_gate_d1g_logic()
    _check_dedup_and_resume_keys()
    _check_power_law_fit()
    _check_d2_d5_specs()
    if not args.unit_only:
        _check_live_smoke()
    print("=== ALL DEEP-FRONTIER TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
