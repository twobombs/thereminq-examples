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
    print(
        f"[PASS] fit_power_law_saturation recovery: "
        f"r_sat={fit['r_sat']:.5f} A={fit['A']:.5f} alpha={fit['alpha']:.4f} R2={fit['r2']:.6f}"
    )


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

        expected = [
            "stage_d0_gates_15q_deep.json",
            "stage_d1_gate_decision.json",
            "stage_d3_controls.json",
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
        df = pd.read_parquet(out_dir / "telemetry_fc_depth_frontier.parquet")
        assert len(df) >= 25, f"Too few parquet rows: {len(df)}"
        assert "theta_seam_max" in df.columns and "aliasing_flag" in df.columns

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
    if not args.unit_only:
        _check_live_smoke()
    print("=== ALL DEEP-FRONTIER TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
