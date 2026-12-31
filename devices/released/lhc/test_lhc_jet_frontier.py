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
import time

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from lhc_events import generate_sim_dijet_event  # noqa: E402
from lhc_partition import auto_plan_n_patches, partition_lhc_graph, select_five_lhc_anchors  # noqa: E402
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
    import lhc_ising  # noqa: F401, PLC0415
    import run_lhc_jet_frontier  # noqa: F401, PLC0415

    assert "pyqrack" not in sys.modules, "coordinator or lhc_ising imported pyqrack!"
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


def check_seam_safe_delta_cap() -> None:
    from lhc_partition import compute_seam_safe_delta  # noqa: PLC0415

    # Sub-pi partition stays untouched; high-degree partition is capped strictly.
    ev = generate_sim_dijet_event(56, event_idx=0, seed=2026)
    W_eval = build_event_weights(ev, "thrust_2d")
    W_evo, _ = compress_evolution_weights(W_eval, mode="max_norm")
    p_kl = partition_lhc_graph(ev, W_eval, W_evo, n_patches=4, method="abs_weight_kl")
    d_eff, d_max, applied = compute_seam_safe_delta(0.50, p_kl, seam_theta_cap=2.6)
    assert d_max > 0.0
    assert 2.0 * d_eff * d_max <= 2.6 + 1e-12
    assert (not applied) or (d_eff < 0.50)

    # K=1 partition is never capped.
    p_k1 = partition_lhc_graph(ev, W_eval, W_evo, n_patches=1, method="abs_weight_kl")
    d_k1, _dm1, app_k1 = compute_seam_safe_delta(0.50, p_k1, seam_theta_cap=2.6)
    assert d_k1 == 0.50 and not app_k1

    # Synthetic high-seam-degree event: verify live PyQrack theta_seam_max <= 2.6 + 1e-4.
    p_sig = partition_lhc_graph(ev, W_eval, W_evo, n_patches=4, method="signed_kl")
    d_sig, dm_sig, app_sig = compute_seam_safe_delta(0.50, p_sig, seam_theta_cap=2.6)
    assert app_sig and d_sig < 0.50 and (2.0 * d_sig * dm_sig <= 2.6 + 1e-9)
    res_cap = wk.dispatch_lhc_task(
        {
            "stage": "unit",
            "event": ev.to_dict(),
            "formulation": "thrust_2d",
            "mode": "lhc_loom_fwd",
            "gpu_mode": "cpu",
            "n_patches": 4,
            "partition_method": "signed_kl",
            "p": 15,
            "delta": 0.50,
            "weight_compression": "max_norm",
            "seam_theta_cap": 2.6,
            "lambda_loom": 1.0,
            "gamma_sign": 1.0,
            "shots": 100,
        },
        timeout_s=120.0,
        n_gpus=0,
        vram_gib=None,
    )
    assert res_cap.get("status") == "ok" and res_cap.get("seam_cap_applied") is True
    assert float(res_cap["theta_seam_max"]) <= 2.6 + 1e-3, f"Exceeded cap: {res_cap['theta_seam_max']}"
    print(
        f"[PASS] 11. Seam-safe delta cap (signed_kl d_max={dm_sig:.2f}, d_eff={d_sig:.4f}, "
        f"live theta_max={res_cap['theta_seam_max']:.3f} <= 2.600 rad)"
    )


def check_isr3jet_stress_topology() -> None:
    sub_opt = []
    ratios = []
    for idx in range(5):
        ev = generate_sim_dijet_event(56, event_idx=idx, seed=2026, topology="isr_3jet")
        assert ev.source == "sim_isr3j" and ev.metadata.get("topology") == "isr_3jet"
        ref = solve_exact_transverse_thrust(ev)
        akt = cluster_antikt_exclusive_2jet(ev, R=0.4, thrust_opt=float(ref["thrust_opt"]))
        tr = float(akt["thrust_ratio"])
        ratios.append(tr)
        if tr < 0.99:
            sub_opt.append(idx)
    assert sub_opt, f"Expected anti-kT R=0.4 < 0.99 on at least one isr_3jet event, got {ratios}"
    print(
        f"[PASS] 12. isr_3jet stress topology ({len(sub_opt)}/5 events anti-kT T/T* < 0.99; "
        f"ratios={[round(x, 4) for x in ratios]})"
    )


def check_lhc_ising_isolation_and_solvers() -> None:
    import lhc_ising as qi  # noqa: PLC0415

    assert "pyqrack" not in sys.modules, "lhc_ising imported pyqrack!"
    if not qi.is_pyqrackising_available():
        print("[SKIP] 13. PyQrackIsing solver check (pyqrackising not installed)")
        return

    ev15 = generate_sim_dijet_event(15, event_idx=0, seed=2026, topology="clean_dijet")
    ev56 = generate_sim_dijet_event(56, event_idx=0, seed=2026, topology="isr_3jet")
    for ev, form in (
        (ev15, "thrust_2d"),
        (ev15, "kinematic_maxcut"),
        (ev56, "thrust_2d"),
        (ev56, "kinematic_maxcut"),
    ):
        W = build_event_weights(ev, form)
        for solver in ("spin_glass_solver", "maxcut_tfim", "spin_glass_solver_bls"):
            res = qi.run_lhc_ising_solver(
                ev, formulation=form, solver=solver, quality=2,
                is_maxcut_gpu=False, bls_time_limit=0.15, seed=42, W_eval=W,
            )
            assert res["status"] == "ok", f"{solver} failed on {ev.nq}Q {form}: {res}"
            bits = np.asarray(res["best_bits"], dtype=np.uint8)
            cut_check = float(evaluate_cuts_matrix(bits[None, :], W)[0])
            assert abs(cut_check - float(res["best_cut"])) <= 1e-4 * max(1.0, abs(cut_check))
            if solver == "spin_glass_solver_bls" and form == "thrust_2d":
                assert float(res["thrust_ratio"]) >= 0.99, f"BLS thrust_ratio too low: {res['thrust_ratio']}"

    # Verify bls_refine lifts a noisy random initial guess to near-exact Thrust optimum
    W56 = build_event_weights(ev56, "thrust_2d")
    rng = np.random.default_rng(123)
    guess = rng.integers(0, 2, size=ev56.nq, dtype=np.uint8)
    ref_res = qi.run_lhc_ising_solver(
        ev56, formulation="thrust_2d", solver="bls_refine", quality=2,
        is_maxcut_gpu=False, best_guess=guess, bls_time_limit=0.15, seed=42, W_eval=W56,
        is_hybrid_refined=True, label_override="hybrid_test",
    )
    assert ref_res["status"] == "ok" and float(ref_res["thrust_ratio"]) >= 0.99

    # Verify spin_glass_solver_bls accepts and respects time_limit_s and sub-precision zeroing.
    bls_res = qi.run_lhc_ising_solver(
        ev56, formulation="thrust_2d", solver="spin_glass_solver_bls", quality=2,
        is_maxcut_gpu=False, bls_time_limit=0.15, time_limit_s=2.0, seed=42, W_eval=W56,
    )
    assert bls_res["status"] == "ok" and float(bls_res["thrust_ratio"]) >= 0.99, bls_res
    W_tiny = np.array([[0.0, 1.0, 1e-8], [1.0, 0.0, -1e-9], [1e-8, -1e-9, 0.0]], dtype=np.float64)
    W_tiny_norm, _ = qi._prepare_normalized_matrix(W_tiny)
    eps_exp = 1e-13 if np.dtype(W_tiny_norm.dtype) == np.dtype(np.float64) else 1e-6
    if 1e-8 < eps_exp:
        assert float(W_tiny_norm[0, 2]) == 0.0 and float(W_tiny_norm[1, 2]) == 0.0, W_tiny_norm

    assert "pyqrack" not in sys.modules, "lhc_ising leaked pyqrack import!"
    print(
        f"[PASS] 13. PyQrackIsing isolation & solvers (56Q isr_3jet bls_refine "
        f"T/T*={ref_res['thrust_ratio']:.5f}, wall={ref_res['wall_time_ms']:.1f}ms, "
        f"sgs_bls(tl=2s)={bls_res['thrust_ratio']:.5f})"
    )


def check_lhc_ising_ensemble_and_plot() -> None:
    import lhc_ising as qi  # noqa: PLC0415

    if not qi.is_pyqrackising_available():
        print("[SKIP] 14. PyQrackIsing ensemble & Fig L4 check (pyqrackising not installed)")
        return

    ev56 = generate_sim_dijet_event(56, event_idx=0, seed=2026, topology="isr_3jet")
    ref = solve_exact_transverse_thrust(ev56)
    rng = np.random.default_rng(99)
    seed_bits = rng.integers(0, 2, size=ev56.nq, dtype=np.uint8)
    ens = qi.run_lhc_ising_diversified_ensemble(
        ev56, formulation="thrust_2d",
        solvers=("spin_glass_solver", "maxcut_tfim", "spin_glass_solver_bls"),
        qualities=(2,), is_maxcut_gpu=False, seed_bits=seed_bits,
        bls_time_limit=0.10, seed=42, ref_info=ref,
    )
    assert ens["n_candidates"] >= 5 and ens["n_unique_partitions"] >= 2
    assert ens["gain_t_ratio_vs_seed"] is not None and ens["gain_t_ratio_vs_seed"] > 0.0

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        jp = d / "telemetry_lhc_ising.jsonl"
        for r in ens["rows"]:
            wk.append_jsonl(jp, r)
        wk.append_jsonl(jp, ens["rows"][0])  # duplicate
        dedup = qi.deduplicate_ising_rows(wk.load_jsonl(jp))
        assert len(dedup) == len(ens["rows"])
        pq = qi.consolidate_ising_parquet(jp, d / "telemetry_lhc_ising.parquet")
        assert pq.exists()

        summary = {
            "stage": "L4",
            "ising_mode": "hybrid",
            "aggregates_by_nq": {
                "56Q": {
                    "mean_unique_partitions": ens["n_unique_partitions"],
                    "mean_hybrid_pt_purity": ens["best_hybrid_row"]["truth_pt_purity"],
                }
            },
            "solver_aggregates": [
                {"formulation": "kinematic_maxcut", "nq": 56, "solver_label": "spin_glass_solver", "mean_r": 1.0, "mean_t_ratio": 0.99, "mean_wall_ms": 3.0}
            ],
            "comparison_rows": [
                {
                    "event_id": ev56.event_id,
                    "nq": 56,
                    "loom_t_ratio_best": 0.95,
                    "loom_wall_ms": 5000.0,
                    "antikt_t_ratio": 0.94,
                    "antikt_wall_ms": 20.0,
                    "tfim_wall_ms": 2.0,
                    "sgs_t_ratio": 0.99,
                    "sgs_wall_ms": 3.0,
                    "sgs_bls_t_ratio": 1.0,
                    "sgs_bls_wall_ms": 150.0,
                    "hybrid_loom_bls_wall_ms": 150.0,
                    "hybrid_t_ratio": 1.0,
                }
            ],
        }
        (d / "stage_l4_ising_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        fig_path = plt_lhc.plot_fig_l4(d)
        assert fig_path is not None and fig_path.exists()
    print(
        f"[PASS] 14. PyQrackIsing ensemble & Fig L4 smoke test "
        f"(unique={ens['n_unique_partitions']}, div={ens['mean_hamming_diversity']:.4f}, "
        f"gain_T/T*={ens['gain_t_ratio_vs_seed']:+.4f})"
    )


def check_autoscaling_planners_and_persistent_pool() -> None:
    import lhc_ising as qi  # noqa: PLC0415

    def _stub_tasks(nq: int, n_patches: int, count: int = 12, gpu_mode: str = "single") -> list[dict]:
        ev = generate_sim_dijet_event(min(nq, 16), event_idx=0, seed=2026)
        ev_d = ev.to_dict()
        ev_d["nq"] = nq
        return [
            {
                "stage": "unit",
                "event": ev_d,
                "formulation": "thrust_2d",
                "mode": "lhc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": n_patches,
                "p": 10 + i,
                "delta": 0.50,
                "weight_compression": "max_norm",
                "seam_theta_cap": 2.6,
                "shots": 100,
            }
            for i in range(count)
        ]

    # Synthetic 12-core / 22.5 GiB NVIDIA L4 VRAM/CPU scaling assertions
    nw_56, _ = wk.plan_loom_workers(_stub_tasks(56, 3), n_gpus=1, vram_gib=22.5, workers=0, cpu_cores=12, is_gpu_batch=True)
    nw_93, _ = wk.plan_loom_workers(_stub_tasks(93, 4), n_gpus=1, vram_gib=22.5, workers=0, cpu_cores=12, is_gpu_batch=True)
    nw_28, _ = wk.plan_loom_workers(_stub_tasks(56, 2), n_gpus=1, vram_gib=22.5, workers=0, cpu_cores=12, is_gpu_batch=True)
    nw_cpu, _ = wk.plan_loom_workers(_stub_tasks(15, 3, gpu_mode="cpu"), n_gpus=0, vram_gib=None, workers=0, cpu_cores=12, ram_gib=52.9, is_gpu_batch=False)
    assert nw_56 == 6, f"Expected 6 GPU workers for 56Q 3x19Q on L4, got {nw_56}"
    assert nw_93 == 4, f"Expected 4 GPU workers for 93Q 4x23Q on L4, got {nw_93}"
    assert nw_28 == 1, f"Expected 1 GPU worker for 56Q 2x28Q on L4, got {nw_28}"
    assert nw_cpu == 11, f"Expected 11 CPU workers on 12-core L4 host, got {nw_cpu}"

    iw_gpu, _ = qi.plan_ising_workers(total=188, is_maxcut_gpu=True, workers=0, cpu_cores=12, vram_gib=22.5)
    iw_cpu, _ = qi.plan_ising_workers(total=188, is_maxcut_gpu=False, workers=0, cpu_cores=12, vram_gib=None)
    iw_4g, _ = qi.plan_ising_workers(total=188, is_maxcut_gpu=True, workers=0, cpu_cores=12, vram_gib=4.0)
    assert iw_gpu == 12, f"Expected 12 Ising GPU workers on L4, got {iw_gpu}"
    assert iw_cpu == 12, f"Expected 12 Ising CPU workers on 12-core host, got {iw_cpu}"
    assert iw_4g == 4, f"Expected 4 Ising GPU workers on 4 GiB VRAM, got {iw_4g}"

    # Live 4-task persistent spawn pool sweep on 15Q 3x5Q (CPU)
    ev15 = generate_sim_dijet_event(15, event_idx=0, seed=2026)
    pool_tasks = [
        {
            "stage": "unit_pool",
            "event": ev15.to_dict(),
            "formulation": "thrust_2d",
            "mode": "lhc_loom_fwd",
            "gpu_mode": "cpu",
            "n_patches": 3,
            "p": p_val,
            "delta": 0.50,
            "weight_compression": "max_norm",
            "seam_theta_cap": 2.6,
            "lambda_loom": 1.0,
            "gamma_sign": 1.0,
            "shots": 100,
        }
        for p_val in (5, 8, 10, 12)
    ]
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "pool_smoke.jsonl"
        recs = wk.run_lhc_sweep(pool_tasks, jsonl_path=jp, workers=2, resume=False, timeout_s=120.0, label="pool-smoke")
        assert len(recs) == 4
        assert all(r.get("status") == "ok" and float(r.get("r_factorized", 0.0)) > 0.6 for r in recs), recs
    assert "pyqrack" not in sys.modules, "Persistent spawn pool leaked pyqrack into coordinator!"
    print(
        f"[PASS] 15. Autoscaling planners & persistent spawn pool "
        f"(L4: 56Q={nw_56}w, 93Q={nw_93}w, 2x28Q={nw_28}w, CPU={nw_cpu}w; "
        f"Ising: GPU={iw_gpu}w, CPU={iw_cpu}w, 4G={iw_4g}w)"
    )


def check_vectorized_antikt_kl_and_blas_loom(unit_only: bool = False) -> None:
    ev300 = generate_sim_dijet_event(300, event_idx=0, seed=2026)
    W_eval = build_event_weights(ev300, "thrust_2d")
    W_evo, _ = compress_evolution_weights(W_eval, cap_sigma=3.5, mode="max_norm")
    ref300 = solve_exact_transverse_thrust(ev300)

    t0 = time.perf_counter()
    akt = cluster_antikt_exclusive_2jet(
        ev300,
        R=0.4,
        thrust_opt=float(ref300["thrust_opt"]),
        mode="transverse",
        W_eval=W_eval,
        cut_opt=float(ref300["cut_opt"]),
    )
    dt_akt = time.perf_counter() - t0
    assert dt_akt < 0.5, f"Vectorized anti-kT 300Q too slow: {dt_akt:.3f}s"
    assert 0.5 <= float(akt["thrust_ratio"]) <= 1.0 + 1e-9

    t1 = time.perf_counter()
    part = partition_lhc_graph(
        ev300,
        W_eval=W_eval,
        W_evo=W_evo,
        n_patches=0,
        method="abs_weight_kl",
        gpu_mode="cpu",
    )
    dt_kl = time.perf_counter() - t1
    assert dt_kl < 2.0, f"Vectorized abs_weight_kl 300Q too slow: {dt_kl:.3f}s"
    assert part.exact_abs_weight_fraction > 0.0
    assert part.n_patches > 1 and max(part.patch_sizes) <= 16

    prune_note = "unit-only"
    if not unit_only:
        ev15 = generate_sim_dijet_event(15, event_idx=0, seed=2026)
        ref15 = solve_exact_transverse_thrust(ev15)
        base_task = {
            "stage": "unit_prune",
            "event": ev15.to_dict(),
            "formulation": "thrust_2d",
            "mode": "lhc_loom_fwd",
            "gpu_mode": "cpu",
            "n_patches": 3,
            "p": 15,
            "delta": 0.50,
            "weight_compression": "max_norm",
            "seam_theta_cap": 2.6,
            "lambda_loom": 1.0,
            "gamma_sign": 1.0,
            "shots": 100,
            "cut_opt": float(ref15["cut_opt"]),
            "thrust_opt": float(ref15["thrust_opt"]),
            "gate_prune_tol": 0.0,
        }
        r0 = wk.dispatch_lhc_task(base_task, timeout_s=60.0, n_gpus=0)
        r1 = wk.dispatch_lhc_task({**base_task, "gate_prune_tol": 1e-3}, timeout_s=60.0, n_gpus=0)
        assert r0.get("status") == "ok" and r1.get("status") == "ok", (r0, r1)
        assert int(r1.get("n_gates_pruned", 0)) >= 0
        diff = abs(float(r1["r_factorized"]) - float(r0["r_factorized"]))
        assert diff < 0.05, f"gate_prune_tol=1e-3 shifted r_fac too far: {diff:.4f}"
        prune_note = f"pruned={r1.get('n_gates_pruned', 0)} dr={diff:.5f}"

    assert "pyqrack" not in sys.modules
    print(
        f"[PASS] 16. Vectorized anti-kT/KL 300Q & BLAS Loom "
        f"(anti-kT={dt_akt*1000:.1f}ms, KL={dt_kl*1000:.1f}ms, "
        f"K={part.n_patches} exW={part.exact_abs_weight_fraction:.3f}, {prune_note})"
    )


def check_full_event_scaling_beyond_93q_and_200p(unit_only: bool = False) -> None:
    import lhc_ising as qi  # noqa: PLC0415

    ev_clean = generate_sim_dijet_event(0, event_idx=0, seed=2026, topology="clean_dijet")
    ev_isr = generate_sim_dijet_event(0, event_idx=0, seed=2026, topology="isr_3jet")
    assert ev_clean.nq >= 160, f"Expected clean_dijet full event >= 160Q, got {ev_clean.nq}"
    assert ev_isr.nq >= 210, f"Expected isr_3jet full event >= 210Q, got {ev_isr.nq}"

    for nq_test in (160, 300, 500):
        kp_c, qb_c = auto_plan_n_patches(nq_test, gpu_mode="cpu")
        kp_g, qb_g = auto_plan_n_patches(nq_test, gpu_mode="single", vram_gib=22.5)
        assert kp_c * qb_c >= nq_test - 1 and kp_g * qb_g >= nq_test - 1

    # Verify PyQrackIsing reaches T/T* >= 0.99 on a >= 160Q full event.
    ref_clean = solve_exact_transverse_thrust(ev_clean)
    W_clean = build_event_weights(ev_clean, "thrust_2d")
    ising_rec = qi.run_lhc_ising_solver(
        event=ev_clean,
        formulation="thrust_2d",
        solver="spin_glass_solver",
        quality=2,
        is_maxcut_gpu=False,
        seed=2026,
        ref_info=ref_clean,
        W_eval=W_clean,
        stage="L5",
    )
    assert ising_rec.get("status") == "ok", ising_rec
    assert float(ising_rec["thrust_ratio"]) >= 0.99, f"Full-event Ising T/T*={ising_rec['thrust_ratio']}"

    loom_note = "unit-only"
    if not unit_only:
        ev160 = generate_sim_dijet_event(160, event_idx=0, seed=2026, topology="clean_dijet")
        ref160 = solve_exact_transverse_thrust(ev160)
        task160 = {
            "stage": "unit_full",
            "event": ev160.to_dict(),
            "formulation": "thrust_2d",
            "mode": "lhc_loom_fwd",
            "gpu_mode": "cpu",
            "n_patches": 0,
            "max_patch_qb": 12,
            "p": 250,
            "delta": 0.45,
            "weight_compression": "max_norm",
            "seam_theta_cap": 2.6,
            "lambda_loom": 1.0,
            "gamma_sign": 1.0,
            "shots": 200,
            "cut_opt": float(ref160["cut_opt"]),
            "thrust_opt": float(ref160["thrust_opt"]),
        }
        t0 = time.perf_counter()
        rec160 = wk.dispatch_lhc_task(task160, timeout_s=120.0, n_gpus=0)
        wall160 = time.perf_counter() - t0
        assert rec160.get("status") == "ok", rec160
        assert float(rec160["r_factorized"]) > 0.7, rec160
        assert float(rec160["theta_seam_max"]) <= 2.6 + 1e-3, rec160
        assert float(rec160["total_sv_mib"]) < 5.0, rec160
        loom_note = (
            f"Loom 160Q p=250: K={rec160['n_patches']} r_fac={rec160['r_factorized']:.4f} "
            f"th={rec160['theta_seam_max']:.3f} sv={rec160['total_sv_mib']:.2f}MiB wall={wall160:.2f}s"
        )

    # Smoke test plot_fig_l5 on synthetic summary JSON.
    with tempfile.TemporaryDirectory() as td:
        out_d = Path(td)
        synth = {
            "stage": "L5",
            "aggregates": {"min_nq": 160, "max_nq": 240, "p_max": 250},
            "curves": [
                {"nq": 160, "n_patches": 14, "lambda_loom": 1.0, "p": 50, "mean_r_fac": 0.72},
                {"nq": 160, "n_patches": 14, "lambda_loom": 1.0, "p": 250, "mean_r_fac": 0.91},
                {"nq": 160, "n_patches": 14, "lambda_loom": 0.0, "p": 250, "mean_r_fac": 0.80},
            ],
            "memory_scaling": [
                {"event_id": "e160", "nq": 160, "n_patches": 14, "patch_qb": 12, "total_sv_mib": 0.875, "monolithic_log10_bytes": 49.4},
                {"event_id": "e240", "nq": 240, "n_patches": 20, "patch_qb": 12, "total_sv_mib": 1.25, "monolithic_log10_bytes": 73.5},
            ],
            "comparison_rows": [
                {
                    "event_id": "e160",
                    "nq": 160,
                    "antikt_t_ratio": 0.985,
                    "loom_t_ratio_best": 0.991,
                    "best_ising_t_ratio": 1.0,
                    "hybrid_loom_bls_t_ratio": 1.0,
                },
                {
                    "event_id": "e240",
                    "nq": 240,
                    "antikt_t_ratio": 0.978,
                    "loom_t_ratio_best": 0.989,
                    "best_ising_t_ratio": 1.0,
                    "hybrid_loom_bls_t_ratio": 1.0,
                },
            ],
            "flagship_full_event_display": {
                "event_id": "e240",
                "nq": 240,
                "n_patches": 20,
                "patch_qb": 12,
                "eta": [float(x) for x in ev_isr.eta],
                "phi": [float(x) for x in ev_isr.phi],
                "pt": [float(x) for x in ev_isr.pt],
                "best_bits": [int(i % 2) for i in range(ev_isr.nq)],
                "antikt_bits": [int((i + (1 if i % 15 == 0 else 0)) % 2) for i in range(ev_isr.nq)],
                "best_label": "hybrid_loom_bls",
                "best_t_ratio": 1.0,
                "antikt_t_ratio": 0.978,
            },
        }
        (out_d / "stage_l5_full_event_summary.json").write_text(json.dumps(synth), encoding="utf-8")
        fig5 = plt_lhc.plot_fig_l5(out_d)
        assert fig5 is not None and fig5.exists() and fig5.stat().st_size > 1000

    assert "pyqrack" not in sys.modules
    print(
        f"[PASS] 17. Full-event scaling >93Q & >200p "
        f"(clean={ev_clean.nq}Q, isr={ev_isr.nq}Q, Ising T/T*={ising_rec['thrust_ratio']:.5f}, "
        f"{loom_note}, Fig L5 ok)"
    )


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
    if not args.unit_only:
        check_seam_safe_delta_cap()
    else:
        print("[SKIP] 11. Live seam-safe delta cap check (--unit-only)")
    check_isr3jet_stress_topology()
    check_lhc_ising_isolation_and_solvers()
    check_lhc_ising_ensemble_and_plot()
    if not args.unit_only:
        check_autoscaling_planners_and_persistent_pool()
    else:
        print("[SKIP] 15. Autoscaling planners & persistent pool (--unit-only)")
    check_vectorized_antikt_kl_and_blas_loom(unit_only=bool(args.unit_only))
    check_full_event_scaling_beyond_93q_and_200p(unit_only=bool(args.unit_only))
    print("=== ALL TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
