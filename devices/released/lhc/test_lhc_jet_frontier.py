#!/usr/bin/env python3
"""Unit & integration self-tests for the LHC Jet Clustering Modular FC track.

Strictly ASCII-only test suite. NEVER imports ``pyqrack`` directly inside the
test coordinator process; the live PyQrack check runs via ``worker_lhc_loom``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from lhc_events import generate_sim_dijet_event  # noqa: E402
from lhc_partition import partition_lhc_graph, select_five_lhc_anchors  # noqa: E402
from lhc_physics import (  # noqa: E402
    analytical_random_stats_matrix,
    build_event_weights,
    cluster_antikt_exclusive_2jet,
    compress_evolution_weights,
    evaluate_cuts_matrix,
    evaluate_thrust_from_bits,
    solve_exact_3d_thrust,
    solve_exact_bruteforce_maxcut,
    solve_exact_transverse_thrust,
)
import plot_lhc_jet_frontier as plt_lhc  # noqa: E402
import worker_lhc_loom as wk  # noqa: E402


def check_ascii_only() -> None:
    py_files = sorted(MODULE_DIR.glob("*.py"))
    assert len(py_files) >= 6, f"Expected >= 6 .py files, got {len(py_files)}"
    for fp in py_files:
        raw = fp.read_bytes()
        raw.decode("ascii")
    print(f"[PASS] 1. ASCII-only check ({len(py_files)} .py files)")


def check_pre_import_isolation() -> None:
    assert "pyqrack" not in sys.modules, "pyqrack leaked into coordinator sys.modules!"
    # Trigger imports of every coordinator module
    import run_lhc_jet_frontier  # noqa: F401, PLC0415

    assert "pyqrack" not in sys.modules, "run_lhc_jet_frontier imported pyqrack!"
    print("[PASS] 2. Pre-import isolation (pyqrack absent from coordinator sys.modules)")


def check_thrust_algebra() -> None:
    ev = generate_sim_dijet_event(15, event_idx=0, seed=101)
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=(64, ev.nq), dtype=np.uint8)
    for mode, form in (("transverse", "thrust_2d"), ("3d", "thrust_3d")):
        W = build_event_weights(ev, form)
        P = ev.transverse_momenta() if mode == "transverse" else ev.three_momenta()
        sum_p = float(np.sum(np.linalg.norm(P, axis=1)))
        p_tot_sq = float(np.dot(P.sum(axis=0), P.sum(axis=0)))
        cuts = evaluate_cuts_matrix(bits, W)
        t_from_cut = np.sqrt(np.maximum(0.0, 4.0 * cuts + p_tot_sq)) / sum_p
        t_direct = evaluate_thrust_from_bits(bits, ev, mode=mode)
        diff = float(np.max(np.abs(t_from_cut - t_direct)))
        assert diff < 1e-12, f"{mode} Thrust algebra mismatch: {diff}"
    print("[PASS] 3. Exact signed Thrust algebra (2D & 3D, max diff < 1e-12)")


def check_exact_solvers_vs_bruteforce_and_93q() -> None:
    ev15 = generate_sim_dijet_event(15, event_idx=1, seed=202)
    for mode, form, fn in (
        ("transverse", "thrust_2d", solve_exact_transverse_thrust),
        ("3d", "thrust_3d", solve_exact_3d_thrust),
    ):
        W = build_event_weights(ev15, form)
        bf = solve_exact_bruteforce_maxcut(W, anchor=int(np.argmax(ev15.pt)))
        ex = fn(ev15)
        diff = abs(float(ex["cut_opt"]) - float(bf["cut_opt"]))
        assert diff < 1e-9, f"{mode} solver mismatch vs 2^14 brute force: diff={diff}"

    ev93 = generate_sim_dijet_event(93, event_idx=0, seed=303)
    t2_93 = solve_exact_transverse_thrust(ev93)
    t3_93 = solve_exact_3d_thrust(ev93)
    assert 0.5 < t2_93["thrust_opt"] <= 1.000001
    assert 0.5 < t3_93["thrust_opt"] <= 1.000001
    print(
        f"[PASS] 4. Exact O(N^2)/O(N^3) Thrust solvers vs 2^14 brute force "
        f"(93Q 2D={t2_93['wall_time_ms']:.1f}ms, 3D={t3_93['wall_time_ms']:.1f}ms)"
    )


def check_weight_compression() -> None:
    ev = generate_sim_dijet_event(56, event_idx=0, seed=404)
    W_eval = build_event_weights(ev, "thrust_2d")
    W_evo, stats = compress_evolution_weights(W_eval, cap_sigma=3.5, soft_headroom=1.0, mode="rms_tanh")
    assert np.allclose(np.diag(W_evo), 0.0, atol=1e-15)
    assert np.allclose(W_evo, W_evo.T, atol=1e-15)
    assert np.max(np.abs(W_evo)) <= 4.5 + 1e-12
    # Odd symmetry check: sign matches W_eval wherever |W_eval| > 0
    nz = np.abs(W_eval) > 1e-12
    assert np.all(np.sign(W_evo[nz]) == np.sign(W_eval[nz]))
    assert stats["dynamic_range_orders"] >= 2.0, f"Expected wide dynamic range, got {stats}"
    print(
        f"[PASS] 5. RMS+3.5sigma tanh compression (dyn={stats['dynamic_range_orders']:.2f} orders, "
        f"clipped={stats['frac_clipped']:.4f}, evo_max={stats['evo_max_abs']:.3f})"
    )


def check_abs_weight_kl_partitioning() -> None:
    ev = generate_sim_dijet_event(56, event_idx=0, seed=505)
    W_eval = build_event_weights(ev, "thrust_2d")
    W_evo, _ = compress_evolution_weights(W_eval, mode="rms_tanh")
    p_abs = partition_lhc_graph(ev, W_eval, W_evo, n_patches=4, method="abs_weight_kl")
    p_sig = partition_lhc_graph(ev, W_eval, W_evo, n_patches=4, method="signed_kl")
    p_seq = partition_lhc_graph(ev, W_eval, W_evo, n_patches=4, method="sequential")
    assert 0.0 < p_abs.exact_abs_weight_fraction <= 1.0 + 1e-12
    assert p_abs.exact_abs_weight_fraction >= p_sig.exact_abs_weight_fraction - 1e-9
    assert p_abs.exact_abs_weight_fraction >= p_seq.exact_abs_weight_fraction - 1e-9
    anchors = select_five_lhc_anchors(ev)
    assert len(anchors) == 5 and len({a[1] for a in anchors}) == 5
    print(
        f"[PASS] 6. abs_weight_kl partitioning & dual-weight conservation "
        f"(abs={p_abs.exact_abs_weight_fraction:.3f} >= signed={p_sig.exact_abs_weight_fraction:.3f}, "
        f"seq={p_seq.exact_abs_weight_fraction:.3f})"
    )


def check_random_baseline_stats() -> None:
    ev = generate_sim_dijet_event(15, event_idx=2, seed=606)
    rng = np.random.default_rng(1234)
    for form in ("thrust_2d", "kinematic_maxcut"):
        W = build_event_weights(ev, form)
        bf = solve_exact_bruteforce_maxcut(W)
        cut_opt = float(bf["cut_opt"])
        ana = analytical_random_stats_matrix(W, cut_opt, shots=200)
        means = []
        for _ in range(150):
            b = rng.integers(0, 2, size=(200, ev.nq), dtype=np.uint8)
            means.append(float(np.mean(evaluate_cuts_matrix(b, W)) / cut_opt))
        emp_mean = float(np.mean(means))
        emp_std = float(np.std(means, ddof=1))
        assert abs(emp_mean - ana["mean"]) < 3.0 * ana["sigma_r"], f"{form} mean mismatch"
        assert abs(emp_std - ana["sigma_r"]) / max(ana["sigma_r"], 1e-9) < 0.25, f"{form} std mismatch"
    print("[PASS] 7. Analytical vs. empirical random baseline (signed Thrust & unsigned Max-Cut)")


def check_antikt_sanity() -> None:
    ev = generate_sim_dijet_event(56, event_idx=0, seed=707)
    ref = solve_exact_transverse_thrust(ev)
    res = cluster_antikt_exclusive_2jet(ev, R=0.4, thrust_opt=float(ref["thrust_opt"]))
    assert 0.5 < float(res["thrust_ratio"]) <= 1.000001
    assert 0.0 <= float(res["heavy_jet_mass_rho"]) <= 1.0
    assert 0.0 <= float(res["dphi_jj"]) <= math.pi + 1e-9
    assert res["truth_purity"] is not None and 0.5 <= float(res["truth_purity"]) <= 1.0
    print(
        f"[PASS] 8. anti-kT (R=0.4) baseline (n_incl={res['n_inclusive_jets']}, "
        f"T/T*={res['thrust_ratio']:.4f}, purity={res['truth_purity']:.3f}, wall={res['wall_time_ms']:.2f}ms)"
    )


def check_live_pyqrack_subprocess() -> None:
    ev = generate_sim_dijet_event(15, event_idx=0, seed=2026)
    W_eval = build_event_weights(ev, "thrust_2d")
    ref = solve_exact_transverse_thrust(ev)
    base_task = {
        "stage": "unit",
        "event": ev.to_dict(),
        "formulation": "thrust_2d",
        "mode": "lhc_loom_fwd",
        "gpu_mode": "cpu",
        "n_patches": 3,
        "partition_method": "abs_weight_kl",
        "p": 10,
        "delta": 0.50,
        "weight_compression": "max_norm",
        "lambda_loom": 1.0,
        "shots": 250,
        "cut_opt": float(ref["cut_opt"]),
        "thrust_opt": float(ref["thrust_opt"]),
        "ref_solver": "exact_thrust_2d",
        "ref_is_exact": True,
    }
    pos = wk.dispatch_lhc_task({**base_task, "gamma_sign": 1.0}, timeout_s=120.0, n_gpus=0, vram_gib=None)
    neg = wk.dispatch_lhc_task({**base_task, "gamma_sign": -1.0}, timeout_s=120.0, n_gpus=0, vram_gib=None)
    assert pos.get("status") == "ok", f"Positive task failed: {pos}"
    assert neg.get("status") == "ok", f"Negative task failed: {neg}"
    assert float(pos["r_eff_factorized"]) > 0.0, f"Expected +gamma r_eff > 0, got {pos['r_eff_factorized']}"
    assert float(neg["r_eff_factorized"]) <= 0.0, f"Expected -gamma r_eff <= 0, got {neg['r_eff_factorized']}"
    assert "pyqrack" not in sys.modules, "pyqrack leaked into test process!"
    print(
        f"[PASS] 9. Live PyQrack 15Q 3x5Q subprocess (+gamma r_fac={pos['r_factorized']:.4f} "
        f"r_eff={pos['r_eff_factorized']:.3f}, -gamma r_eff={neg['r_eff_factorized']:.3f})"
    )


def check_dedup_and_plot_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        jp = d / "telemetry_lhc_jet.jsonl"
        row = {
            "stage": "L0", "data_source": "sim_dijet", "event_id": "e0", "formulation": "thrust_2d",
            "mode": "lhc_loom_fwd", "gpu_mode": "cpu", "nq": 15, "p": 3, "delta": 0.35,
            "partition_method": "abs_weight_kl", "n_patches": 3, "patch_sizes": [5, 5, 4],
            "anchor": 0, "lambda_loom": 1.0, "gamma_sign": 1.0, "weight_compression": "rms_tanh",
            "r_factorized": 0.85, "r_eff": 0.5, "r_eff_factorized": 0.5, "status": "ok",
        }
        wk.append_jsonl(jp, {**row, "status": "timeout"})
        wk.append_jsonl(jp, row)
        wk.append_jsonl(jp, row)
        dedup = wk.deduplicate_lhc_rows(wk.load_jsonl(jp))
        assert len(dedup) == 1 and dedup[0]["status"] == "ok"
        pq_path = wk.consolidate_lhc_parquet(jp, d / "telemetry_lhc_jet.parquet")
        assert pq_path.exists()
        (d / "stage_l0_calibration_15q.json").write_text(
            json.dumps(
                {
                    "gate_a_anchor_shift": [{"formulation": "thrust_2d", "p": 3, "abs_delta_r_anchor": 0.02}],
                    "gate_b_negative_control": [{"formulation": "thrust_2d", "p": 3, "r_eff_fac": -0.5}],
                }
            ),
            encoding="utf-8",
        )
        figs = plt_lhc.generate_all_figures(d)
        assert len(figs) == 1 and Path(figs[0]).exists()
    print("[PASS] 10. Telemetry dedup, Parquet export & Matplotlib smoke test")


def main() -> int:
    parser = argparse.ArgumentParser(description="Unit & integration tests for LHC Jet Clustering track.")
    parser.add_argument("--unit-only", action="store_true", help="Skip live PyQrack subprocess check.")
    args = parser.parse_args()
    print("=== LHC Jet Clustering Modular FC: Test Suite ===")
    check_ascii_only()
    check_pre_import_isolation()
    check_thrust_algebra()
    check_exact_solvers_vs_bruteforce_and_93q()
    check_weight_compression()
    check_abs_weight_kl_partitioning()
    check_random_baseline_stats()
    check_antikt_sanity()
    if not args.unit_only:
        check_live_pyqrack_subprocess()
    else:
        print("[SKIP] 9. Live PyQrack subprocess check (--unit-only)")
    check_dedup_and_plot_smoke()
    print("=== ALL TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
