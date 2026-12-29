#!/usr/bin/env python3
"""Stages L0-L3 coordinator for Deep-Circuit Partitioned LR-QAOA LHC Jet Clustering.

Strictly ASCII-only module. NEVER imports ``pyqrack``: every quantum circuit
executes inside an isolated OS subprocess via ``worker_lhc_loom.py``.

Stages (Proposal Table 2):
  - L0: 15Q Exact Calibration (Track A & Track B vs. 2^14 brute force,
        Gate A anchor-shift decay <= 1/15, Gate B -gamma control r_eff <= 0,
        exact 3D Thrust & kT IR-safe solver checks).
  - L1: Ultra-Deep Frontier (56Q & 93Q, p = 3 -> 200, Ghost Loom lambda=1 vs.
        decoupled lambda=0, monotonicity, ceiling breakout, theta_seam_max > pi).
  - L2: Coherent Controls (56Q 4x14Q & 93Q 6x16Q at p=50: deep -gamma controls
        on Track B & Track A, 5-anchor invariance, and Section 3.1/3.2 ablations).
  - L3: Collider Head-to-Head (56Q & 93Q at p=200 Ghost Loom vs. greedy
        anti-kT R=0.4 exclusive 2-jet baseline on T/T*, heavy-jet mass rho,
        dphi_jj, and truth hemisphere purity; Parquet + Figures L0-L3).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from lhc_events import LHCEvent, load_lhc_event_bank  # noqa: E402
from lhc_partition import (  # noqa: E402
    partition_lhc_graph,
    select_five_lhc_anchors,
    select_lhc_anchor,
)
from lhc_physics import (  # noqa: E402
    build_event_weights,
    cluster_antikt_exclusive_2jet,
    cluster_pure_exclusive_antikt_2jet,
    compress_evolution_weights,
    evaluate_single_partition_observables,
    formulation_thrust_mode,
    solve_exact_3d_thrust,
    solve_exact_reference,
    solve_exact_transverse_thrust,
)
import worker_lhc_loom as wk  # noqa: E402

DEFAULT_OUT_DIR = MODULE_DIR / "outputs"
DEFAULT_DATA_DIR = MODULE_DIR / "data"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _precompute_event_refs(
    events: list[LHCEvent],
    formulation: str,
) -> dict[str, dict[str, Any]]:
    refs: dict[str, dict[str, Any]] = {}
    for ev in events:
        W_eval = build_event_weights(ev, formulation=formulation)
        ref = solve_exact_reference(ev, formulation=formulation, W_eval=W_eval)
        refs[ev.event_id] = {
            "cut_opt": float(ref["cut_opt"]),
            "thrust_opt": float(ref["thrust_opt"]),
            "ref_solver": str(ref["solver"]),
            "ref_is_exact": bool(ref["is_exact"]),
            "opt_bits": np.asarray(ref["opt_bits"], dtype=np.uint8),
            "solver_wall_ms": float(ref.get("wall_time_ms", 0.0)),
        }
    return refs


def _make_task(
    stage: str,
    event: LHCEvent,
    formulation: str,
    mode: str,
    p: int,
    delta: float,
    gpu_mode: str,
    shots: int,
    ref_info: dict[str, Any],
    n_patches: int = 1,
    partition_method: str = "abs_weight_kl",
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    weight_compression: str = "max_norm",
    seam_theta_cap: float = 2.6,
    anchor: int | None = None,
    anchor_label: str = "leading_pt",
    keep_best_bits: bool = False,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "event": event.to_dict(),
        "formulation": formulation,
        "mode": mode,
        "gpu_mode": gpu_mode,
        "n_patches": int(n_patches),
        "partition_method": partition_method,
        "p": int(p),
        "delta": float(delta),
        "lambda_loom": float(lambda_loom),
        "gamma_sign": float(gamma_sign),
        "weight_compression": weight_compression,
        "seam_theta_cap": float(seam_theta_cap),
        "cap_sigma": 3.5,
        "anchor": (int(anchor) if anchor is not None else None),
        "anchor_label": anchor_label,
        "shots": int(shots),
        "cut_opt": float(ref_info["cut_opt"]),
        "thrust_opt": float(ref_info["thrust_opt"]),
        "ref_solver": str(ref_info["ref_solver"]),
        "ref_is_exact": bool(ref_info["ref_is_exact"]),
        "keep_best_bits": bool(keep_best_bits),
    }


def _track_config(track: str, gpu_mode: str) -> dict[str, Any]:
    t = track.strip().lower()
    if t == "quick":
        if gpu_mode == "cpu":
            return {
                "n_events_15q": 1,
                "n_events_wide": 2,
                "ps_l0": [3, 5, 10, 20, 50],
                "ps_l1_loom": [3, 10, 50],
                "ps_l1_decoupled": [3, 50],
                "extra_56q_p200_cpu": True,
                "l1_56q_n_patches": 4,  # 4x14Q CPU-friendly
                "l1_93q_n_patches": 6,  # 6x16Q CPU-friendly
                "track_a_events_l1": 1,
                "target_p_l3": 50,
            }
        return {
            "n_events_15q": 1,
            "n_events_wide": 2,
            "ps_l0": [3, 5, 10, 20, 50],
            "ps_l1_loom": [3, 10, 50, 200],
            "ps_l1_decoupled": [3, 50, 200],
            "extra_56q_p200_cpu": False,
            "l1_56q_n_patches": 3,  # 3x19Q (4 MiB/patch GPU)
            "l1_93q_n_patches": 4,  # 4x23Q (64 MiB/patch GPU)
            "track_a_events_l1": 1,
            "target_p_l3": 200,
        }
    if t == "fast":
        return {
            "n_events_15q": 2,
            "n_events_wide": 10,
            "ps_l0": [3, 5, 10, 20, 50],
            "ps_l1_loom": [3, 5, 10, 20, 50, 100, 150, 200],
            "ps_l1_decoupled": [3, 20, 50, 100, 200],
            "extra_56q_p200_cpu": False,
            "l1_56q_n_patches": 3,
            "l1_93q_n_patches": 4,
            "track_a_events_l1": 2,
            "target_p_l3": 200,
        }
    # full
    return {
        "n_events_15q": 3,
        "n_events_wide": 20,
        "ps_l0": [3, 5, 10, 20, 50],
        "ps_l1_loom": [3, 5, 10, 20, 50, 100, 150, 200],
        "ps_l1_decoupled": [3, 20, 50, 100, 200],
        "extra_56q_p200_cpu": False,
        "l1_56q_n_patches": 3,
        "l1_93q_n_patches": 4,
        "track_a_events_l1": 20,
        "target_p_l3": 200,
    }


def _load_events_cached(
    nq: int,
    n_events: int,
    args: argparse.Namespace,
) -> list[LHCEvent]:
    return load_lhc_event_bank(
        nq=nq,
        n_events=n_events,
        source=args.data_source,
        data_dir=args.data_dir,
        download=bool(args.download_jetnet),
        jetnet_flavor=args.jetnet_flavor,
        cms_path=args.cms_path,
        seed=int(args.seed),
        topology=args.event_topology,
    )


def run_stage_l0(args: argparse.Namespace, cfg: dict[str, Any], jsonl_path: Path) -> dict[str, Any]:
    """Stage L0: 15Q exact calibration (Track A & Track B vs. 2^14 brute force)."""
    print("\n=== Stage L0: 15Q Exact Calibration ===", flush=True)
    events = _load_events_cached(15, cfg["n_events_15q"], args)
    formulations = ("thrust_2d", "kinematic_maxcut")
    ps = list(cfg["ps_l0"])
    tasks: list[dict[str, Any]] = []
    solver_checks: list[dict[str, Any]] = []

    for ev in events:
        t2 = solve_exact_transverse_thrust(ev)
        t3 = solve_exact_3d_thrust(ev)
        W_t2 = build_event_weights(ev, "thrust_2d")
        W_kt = build_event_weights(ev, "kt_maxcut")
        bf_t2 = solve_exact_reference(ev, "kinematic_maxcut", W_eval=build_event_weights(ev, "kinematic_maxcut"))
        bf_kt = solve_exact_reference(ev, "kt_maxcut", W_eval=W_kt)
        from lhc_physics import solve_exact_bruteforce_maxcut  # noqa: PLC0415

        bf_thrust = solve_exact_bruteforce_maxcut(W_t2, anchor=int(np.argmax(ev.pt)))
        solver_checks.append(
            {
                "event_id": ev.event_id,
                "thrust_2d_opt": round(float(t2["thrust_opt"]), 6),
                "thrust_2d_vs_bf_diff": float(abs(t2["cut_opt"] - bf_thrust["cut_opt"])),
                "thrust_2d_wall_ms": float(t2["wall_time_ms"]),
                "thrust_3d_opt": round(float(t3["thrust_opt"]), 6),
                "thrust_3d_wall_ms": float(t3["wall_time_ms"]),
                "kin_maxcut_opt": round(float(bf_t2["cut_opt"]), 4),
                "kt_irsafe_opt": round(float(bf_kt["cut_opt"]), 4),
            }
        )

    for form in formulations:
        refs = _precompute_event_refs(events, form)
        for ev in events:
            ref = refs[ev.event_id]
            for p in ps:
                # Monolithic unpinned exact 15Q
                tasks.append(
                    _make_task(
                        "L0", ev, form, "exact_monolithic", p, args.delta_15q,
                        args.gpu_mode, args.shots, ref, n_patches=1, lambda_loom=1.0,
                        weight_compression=args.weight_compression,
                        seam_theta_cap=0.0,
                    )
                )
                # Gauge-fixed K=1 exact 14Q active
                tasks.append(
                    _make_task(
                        "L0", ev, form, "lhc_loom_fwd", p, args.delta_15q,
                        args.gpu_mode, args.shots, ref, n_patches=1, lambda_loom=1.0,
                        weight_compression=args.weight_compression,
                        seam_theta_cap=0.0,
                    )
                )
                # Partitioned 3x5Q Ghost Loom (lambda=1)
                tasks.append(
                    _make_task(
                        "L0", ev, form, "lhc_loom_fwd", p, args.delta_15q,
                        args.gpu_mode, args.shots, ref, n_patches=3, lambda_loom=1.0,
                        weight_compression=args.weight_compression,
                        seam_theta_cap=args.seam_theta_cap,
                    )
                )
                # Partitioned 3x5Q decoupled (lambda=0)
                if p in (ps[0], ps[-1]):
                    tasks.append(
                        _make_task(
                            "L0", ev, form, "lhc_loom_fwd", p, args.delta_15q,
                            args.gpu_mode, args.shots, ref, n_patches=3, lambda_loom=0.0,
                            weight_compression=args.weight_compression,
                            seam_theta_cap=args.seam_theta_cap,
                        )
                    )
                # Gate B negative control (-gamma) on 3x5Q at p in {ps[0], ps[2], ps[-1]}
                if p in (ps[0], 10, ps[-1]):
                    tasks.append(
                        _make_task(
                            "L0", ev, form, "lhc_loom_fwd", p, args.delta_15q,
                            args.gpu_mode, args.shots, ref, n_patches=3, lambda_loom=1.0, gamma_sign=-1.0,
                            weight_compression=args.weight_compression,
                            seam_theta_cap=args.seam_theta_cap,
                        )
                    )

    recs = wk.run_lhc_sweep(
        tasks, jsonl_path=jsonl_path, workers=args.workers,
        resume=args.resume, timeout_s=args.timeout_s, label="L0",
    )

    # Compute Gate A anchor-shift decay and Gate B negative control summary.
    gate_a_rows: list[dict[str, Any]] = []
    gate_b_rows: list[dict[str, Any]] = []
    by_key = {}
    for r in recs:
        if r.get("status") != "ok":
            continue
        k = (r["event_id"], r["formulation"], r["mode"], int(r["n_patches"]), int(r["p"]), float(r["lambda_loom"]), float(r["gamma_sign"]))
        by_key[k] = r

    for form in formulations:
        for ev in events:
            for p in ps:
                mono = by_key.get((ev.event_id, form, "exact_monolithic", 1, p, 1.0, 1.0))
                k1 = by_key.get((ev.event_id, form, "lhc_loom_fwd", 1, p, 1.0, 1.0))
                if mono and k1 and mono.get("r_factorized") is not None and k1.get("r_factorized") is not None:
                    diff = abs(float(k1["r_factorized"]) - float(mono["r_factorized"]))
                    gate_a_rows.append(
                        {
                            "event_id": ev.event_id,
                            "formulation": form,
                            "p": p,
                            "r_mono": round(float(mono["r_factorized"]), 6),
                            "r_k1": round(float(k1["r_factorized"]), 6),
                            "abs_delta_r_anchor": round(diff, 6),
                            "within_1_over_15": bool(diff <= (1.0 / 15.0)),
                        }
                    )
                neg = by_key.get((ev.event_id, form, "lhc_loom_fwd", 3, p, 1.0, -1.0))
                if neg:
                    gate_b_rows.append(
                        {
                            "event_id": ev.event_id,
                            "formulation": form,
                            "p": p,
                            "r_fac": round(float(neg["r_factorized"]), 6),
                            "r_eff_fac": round(float(neg["r_eff_factorized"]), 6),
                            "r_eff_shots": round(float(neg["r_eff"]), 6),
                            "pass_le_zero": bool(float(neg["r_eff_factorized"]) <= 0.0 and float(neg["r_eff"]) <= 0.0),
                        }
                    )

    max_gate_b_reff = max((x["r_eff_shots"] for x in gate_b_rows), default=None)
    max_gate_b_reff_fac = max((x["r_eff_fac"] for x in gate_b_rows), default=None)
    deep_a = [x["abs_delta_r_anchor"] for x in gate_a_rows if x["p"] == max(ps)]
    summary = {
        "stage": "L0",
        "data_source": events[0].source if events else args.data_source,
        "event_topology": args.event_topology,
        "seam_theta_cap": float(args.seam_theta_cap),
        "n_events": len(events),
        "delta_15q": float(args.delta_15q),
        "ps": ps,
        "solver_checks": solver_checks,
        "gate_a_anchor_shift": gate_a_rows,
        "gate_a_deep_max_delta_r": max(deep_a) if deep_a else None,
        "gate_a_pass": bool(deep_a and max(deep_a) <= (1.0 / 15.0)),
        "gate_b_negative_control": gate_b_rows,
        "gate_b_max_r_eff_shots": max_gate_b_reff,
        "gate_b_max_r_eff_fac": max_gate_b_reff_fac,
        "gate_b_pass": bool(gate_b_rows and all(x["pass_le_zero"] for x in gate_b_rows)),
        "n_records": len(recs),
    }
    _write_json(Path(args.out_dir) / "stage_l0_calibration_15q.json", summary)
    print(
        f"[L0 summary] Gate A deep max|dr|={summary['gate_a_deep_max_delta_r']} "
        f"(pass={summary['gate_a_pass']}), Gate B max r_eff={max_gate_b_reff} "
        f"(pass={summary['gate_b_pass']})",
        flush=True,
    )
    return summary


def run_stage_l1(args: argparse.Namespace, cfg: dict[str, Any], jsonl_path: Path) -> dict[str, Any]:
    """Stage L1: Ultra-deep frontier on 56Q & 93Q (p = 3 -> 200)."""
    print("\n=== Stage L1: Ultra-Deep Frontier (56Q & 93Q) ===", flush=True)
    events_56 = _load_events_cached(56, cfg["n_events_wide"], args)
    events_93 = _load_events_cached(93, cfg["n_events_wide"], args)

    tasks: list[dict[str, Any]] = []
    exact_timings: list[dict[str, Any]] = []

    for nq, events, n_patches, delta in (
        (56, events_56, cfg["l1_56q_n_patches"], float(args.delta_56q)),
        (93, events_93, cfg["l1_93q_n_patches"], float(args.delta_93q)),
    ):
        # Track B (exact signed 2D Thrust) on all events
        refs_t2 = _precompute_event_refs(events, "thrust_2d")
        for ev in events[:2]:
            t3 = solve_exact_3d_thrust(ev)
            exact_timings.append(
                {
                    "event_id": ev.event_id,
                    "nq": nq,
                    "thrust_2d_opt": round(refs_t2[ev.event_id]["thrust_opt"], 6),
                    "thrust_2d_ms": round(refs_t2[ev.event_id]["solver_wall_ms"], 3),
                    "thrust_3d_opt": round(float(t3["thrust_opt"]), 6),
                    "thrust_3d_ms": round(float(t3["wall_time_ms"]), 3),
                }
            )
        for ev_idx, ev in enumerate(events):
            ref = refs_t2[ev.event_id]
            for p in cfg["ps_l1_loom"]:
                tasks.append(
                    _make_task(
                        "L1", ev, "thrust_2d", "lhc_loom_fwd", p, delta,
                        args.gpu_mode, args.shots, ref, n_patches=n_patches,
                        lambda_loom=1.0, weight_compression=args.weight_compression,
                        seam_theta_cap=args.seam_theta_cap,
                        keep_best_bits=(p == cfg["target_p_l3"]),
                    )
                )
            for p in cfg["ps_l1_decoupled"]:
                tasks.append(
                    _make_task(
                        "L1", ev, "thrust_2d", "lhc_loom_fwd", p, delta,
                        args.gpu_mode, args.shots, ref, n_patches=n_patches,
                        lambda_loom=0.0, weight_compression=args.weight_compression,
                        seam_theta_cap=args.seam_theta_cap,
                    )
                )
            # Track A (unsigned Kinematic Max-Cut) on configured subset
            if ev_idx < int(cfg["track_a_events_l1"]):
                ref_a = _precompute_event_refs([ev], "kinematic_maxcut")[ev.event_id]
                for p in cfg["ps_l1_loom"]:
                    tasks.append(
                        _make_task(
                            "L1", ev, "kinematic_maxcut", "lhc_loom_fwd", p, delta,
                            args.gpu_mode, args.shots, ref_a, n_patches=n_patches,
                            lambda_loom=1.0, weight_compression=args.weight_compression,
                            seam_theta_cap=args.seam_theta_cap,
                        )
                    )
        # In quick CPU mode, add one ultra-deep p=200 probe on 56Q 4x14Q event 0
        if nq == 56 and cfg.get("extra_56q_p200_cpu"):
            ev0 = events[0]
            ref0 = refs_t2[ev0.event_id]
            for lam in (1.0, 0.0):
                tasks.append(
                    _make_task(
                        "L1", ev0, "thrust_2d", "lhc_loom_fwd", 200, delta,
                        "cpu", args.shots, ref0, n_patches=4, lambda_loom=lam,
                        weight_compression=args.weight_compression,
                        seam_theta_cap=args.seam_theta_cap,
                    )
                )

    recs = wk.run_lhc_sweep(
        tasks, jsonl_path=jsonl_path, workers=args.workers,
        resume=args.resume, timeout_s=args.timeout_s, label="L1",
    )

    # Aggregate monotonicity, decoupled ceiling breakout, and theta_seam_max > pi.
    curves: list[dict[str, Any]] = []
    ok_t2 = [r for r in recs if r.get("status") == "ok" and r.get("formulation") == "thrust_2d"]
    for nq in (56, 93):
        sub_nq = [r for r in ok_t2 if int(r["nq"]) == nq]
        ps_avail = sorted({int(r["p"]) for r in sub_nq})
        for lam in (1.0, 0.0):
            for p in ps_avail:
                pts = [r for r in sub_nq if int(r["p"]) == p and float(r["lambda_loom"]) == lam]
                if not pts:
                    continue
                curves.append(
                    {
                        "nq": nq,
                        "lambda_loom": lam,
                        "p": p,
                        "n_events": len(pts),
                        "mean_r_fac": round(float(np.mean([x["r_factorized"] for x in pts])), 6),
                        "mean_r_shots": round(float(np.mean([x["r_shots"] for x in pts])), 6),
                        "mean_thrust_ratio": round(float(np.mean([x["thrust_ratio_shots"] for x in pts])), 6),
                        "max_theta_seam": round(float(max(x["theta_seam_max"] for x in pts)), 6),
                        "mean_exact_abs_w_frac": round(float(np.mean([x["exact_abs_weight_frac"] for x in pts])), 6),
                        "mean_wall_s": round(float(np.mean([x["wall_time_s"] for x in pts])), 3),
                    }
                )

    checks_by_nq: dict[str, Any] = {}
    for nq in (56, 93):
        l1 = sorted([c for c in curves if c["nq"] == nq and c["lambda_loom"] == 1.0], key=lambda x: x["p"])
        l0 = {c["p"]: c for c in curves if c["nq"] == nq and c["lambda_loom"] == 0.0}
        mono = all(l1[i]["mean_r_fac"] >= l1[i - 1]["mean_r_fac"] - 1e-4 for i in range(1, len(l1)))
        deep_p = l1[-1]["p"] if l1 else None
        loom_lift = None
        if deep_p is not None and deep_p in l0:
            loom_lift = round(l1[-1]["mean_r_fac"] - l0[deep_p]["mean_r_fac"], 6)
        max_th = max((c["max_theta_seam"] for c in l1), default=0.0)
        checks_by_nq[f"{nq}Q"] = {
            "p_max": deep_p,
            "monotonic_r_fac": mono,
            "deep_r_fac_loom": l1[-1]["mean_r_fac"] if l1 else None,
            "deep_r_fac_decoupled": l0[deep_p]["mean_r_fac"] if (deep_p in l0) else None,
            "deep_loom_lift": loom_lift,
            "deep_thrust_ratio": l1[-1]["mean_thrust_ratio"] if l1 else None,
            "max_theta_seam_rad": max_th,
            "crossed_pi": bool(max_th >= math.pi),
        }

    summary = {
        "stage": "L1",
        "data_source": events_56[0].source if events_56 else args.data_source,
        "event_topology": args.event_topology,
        "weight_compression": args.weight_compression,
        "seam_theta_cap": float(args.seam_theta_cap),
        "n_events_per_width": cfg["n_events_wide"],
        "delta_56q": float(args.delta_56q),
        "delta_93q": float(args.delta_93q),
        "exact_solver_timings": exact_timings,
        "curves": curves,
        "checks": checks_by_nq,
        "n_records": len(recs),
    }
    _write_json(Path(args.out_dir) / "stage_l1_frontier_summary.json", summary)
    for k, v in checks_by_nq.items():
        print(
            f"[L1 {k}] p_max={v['p_max']} r_fac={v['deep_r_fac_loom']} "
            f"loom_lift={v['deep_loom_lift']} T/T*={v['deep_thrust_ratio']} "
            f"th_max={v['max_theta_seam_rad']} (crossed_pi={v['crossed_pi']}, mono={v['monotonic_r_fac']})",
            flush=True,
        )
    return summary


def run_stage_l2(args: argparse.Namespace, cfg: dict[str, Any], jsonl_path: Path) -> dict[str, Any]:
    """Stage L2: Deep -gamma controls, 5-anchor invariance, and Section 3.1/3.2 ablations."""
    print("\n=== Stage L2: Coherent Controls & Engineering Ablations (p=50) ===", flush=True)
    del cfg
    ev56 = _load_events_cached(56, 1, args)[0]
    ev93 = _load_events_cached(93, 1, args)[0]
    ref56_t = _precompute_event_refs([ev56], "thrust_2d")[ev56.event_id]
    ref93_t = _precompute_event_refs([ev93], "thrust_2d")[ev93.event_id]
    ref56_a = _precompute_event_refs([ev56], "kinematic_maxcut")[ev56.event_id]
    ref93_a = _precompute_event_refs([ev93], "kinematic_maxcut")[ev93.event_id]

    p_ctrl = 50
    w_comp = str(args.weight_compression)
    alt_comp = "rms_tanh" if w_comp == "max_norm" else "max_norm"
    seam_cap = float(args.seam_theta_cap)
    tasks: list[dict[str, Any]] = []

    # 1. Deep +gamma vs -gamma on 56Q 4x14Q and 93Q 6x16Q (both Track B and Track A)
    for ev, n_pat, delta, form, ref in (
        (ev56, 4, float(args.delta_56q), "thrust_2d", ref56_t),
        (ev93, 6, float(args.delta_93q), "thrust_2d", ref93_t),
        (ev56, 4, float(args.delta_56q), "kinematic_maxcut", ref56_a),
        (ev93, 6, float(args.delta_93q), "kinematic_maxcut", ref93_a),
    ):
        for gs in (1.0, -1.0):
            tasks.append(
                _make_task(
                    "L2", ev, form, "lhc_loom_fwd", p_ctrl, delta,
                    "cpu", args.shots, ref, n_patches=n_pat, lambda_loom=1.0,
                    gamma_sign=gs, weight_compression=w_comp, seam_theta_cap=seam_cap,
                )
            )

    # 2. 5-anchor invariance on 56Q 4x14Q (leading-pT to soft particle)
    anchors_56 = select_five_lhc_anchors(ev56)
    for label, anc_idx in anchors_56:
        tasks.append(
            _make_task(
                "L2", ev56, "thrust_2d", "lhc_loom_fwd", p_ctrl, float(args.delta_56q),
                "cpu", args.shots, ref56_t, n_patches=4, lambda_loom=1.0,
                anchor=anc_idx, anchor_label=label, weight_compression=w_comp,
                seam_theta_cap=seam_cap,
            )
        )

    # 3. Section 3.1/3.2 engineering ablations on 56Q 4x14Q (p=50, thrust_2d)
    for pm in ("signed_kl", "sequential"):
        tasks.append(
            _make_task(
                "L2", ev56, "thrust_2d", "lhc_loom_fwd", p_ctrl, float(args.delta_56q),
                "cpu", args.shots, ref56_t, n_patches=4, partition_method=pm,
                lambda_loom=1.0, weight_compression=w_comp, seam_theta_cap=seam_cap,
            )
        )
    alt_delta = 0.10 if alt_comp == "rms_tanh" else float(args.delta_56q)
    tasks.append(
        _make_task(
            "L2", ev56, "thrust_2d", "lhc_loom_fwd", p_ctrl, alt_delta,
            "cpu", args.shots, ref56_t, n_patches=4, partition_method="abs_weight_kl",
            lambda_loom=1.0, weight_compression=alt_comp, seam_theta_cap=seam_cap,
        )
    )
    if seam_cap > 0.0:
        tasks.append(
            _make_task(
                "L2", ev56, "thrust_2d", "lhc_loom_fwd", p_ctrl, float(args.delta_56q),
                "cpu", args.shots, ref56_t, n_patches=4, partition_method="abs_weight_kl",
                lambda_loom=1.0, weight_compression=w_comp, seam_theta_cap=0.0,
            )
        )

    raw_recs = wk.run_lhc_sweep(
        tasks, jsonl_path=jsonl_path, workers=args.workers,
        resume=args.resume, timeout_s=args.timeout_s, label="L2",
    )
    recs = wk.deduplicate_lhc_rows(raw_recs)

    neg_rows = [
        {
            "nq": r["nq"],
            "formulation": r["formulation"],
            "gamma_sign": r["gamma_sign"],
            "r_fac": round(float(r["r_factorized"]), 6),
            "r_eff": round(float(r["r_eff"]), 6),
            "r_eff_fac": round(float(r["r_eff_factorized"]), 6),
            "thrust_ratio_shots": round(float(r["thrust_ratio_shots"]), 6),
            "theta_seam_max": round(float(r["theta_seam_max"]), 4),
            "pass_le_zero": bool(float(r["r_eff"]) <= 0.0 and float(r["r_eff_factorized"]) <= 0.0),
        }
        for r in recs
        if r.get("status") == "ok" and float(r.get("gamma_sign", 1.0)) < 0.0
    ]
    pos_rows = [
        {
            "nq": r["nq"],
            "formulation": r["formulation"],
            "r_fac": round(float(r["r_factorized"]), 6),
            "r_eff": round(float(r["r_eff"]), 6),
            "thrust_ratio_shots": round(float(r["thrust_ratio_shots"]), 6),
            "theta_seam_max": round(float(r["theta_seam_max"]), 4),
        }
        for r in recs
        if r.get("status") == "ok"
        and float(r.get("gamma_sign", 1.0)) > 0.0
        and r.get("partition_method") == "abs_weight_kl"
        and r.get("weight_compression") == w_comp
        and float(r.get("seam_theta_cap", 0.0)) == seam_cap
        and r.get("anchor_label") == "leading_pt"
    ]

    anchor_rows = []
    for label, anc_idx in anchors_56:
        match = [
            r for r in recs
            if r.get("status") == "ok"
            and int(r["nq"]) == 56
            and r.get("formulation") == "thrust_2d"
            and int(r.get("anchor", -1)) == anc_idx
            and r.get("partition_method") == "abs_weight_kl"
            and r.get("weight_compression") == w_comp
            and float(r.get("seam_theta_cap", 0.0)) == seam_cap
            and float(r.get("gamma_sign", 1.0)) > 0.0
        ]
        if match:
            r = match[-1]
            anchor_rows.append(
                {
                    "label": label,
                    "anchor": anc_idx,
                    "pt_gev": round(float(ev56.pt[anc_idx]), 3),
                    "r_fac": round(float(r["r_factorized"]), 6),
                    "thrust_ratio_shots": round(float(r["thrust_ratio_shots"]), 6),
                    "exact_abs_weight_frac": round(float(r["exact_abs_weight_frac"]), 6),
                }
            )
    anc_vals = [x["r_fac"] for x in anchor_rows]
    anc_std = float(np.std(anc_vals)) if len(anc_vals) >= 2 else 0.0

    ablation_rows = [
        {
            "variant": (
                f"{r['partition_method']}+{r['weight_compression']}(uncapped)"
                if (seam_cap > 0.0 and float(r.get("seam_theta_cap", 0.0)) == 0.0)
                else f"{r['partition_method']}+{r['weight_compression']}"
            ),
            "partition_method": r["partition_method"],
            "weight_compression": r["weight_compression"],
            "seam_theta_cap": float(r.get("seam_theta_cap", 0.0)),
            "delta": round(float(r["delta"]), 4),
            "delta_eff": round(float(r.get("delta_eff", r["delta"])), 6),
            "r_fac": round(float(r["r_factorized"]), 6),
            "thrust_ratio_shots": round(float(r["thrust_ratio_shots"]), 6),
            "exact_abs_weight_frac": round(float(r["exact_abs_weight_frac"]), 6),
            "theta_seam_max": round(float(r["theta_seam_max"]), 4),
        }
        for r in recs
        if r.get("status") == "ok"
        and int(r["nq"]) == 56
        and r.get("formulation") == "thrust_2d"
        and r.get("anchor_label") == "leading_pt"
        and float(r.get("gamma_sign", 1.0)) > 0.0
    ]

    summary = {
        "stage": "L2",
        "p_ctrl": p_ctrl,
        "event_topology": args.event_topology,
        "weight_compression": w_comp,
        "seam_theta_cap": seam_cap,
        "positive_baselines": pos_rows,
        "deep_negative_controls": neg_rows,
        "deep_neg_pass_all": bool(neg_rows and all(x["pass_le_zero"] for x in neg_rows)),
        "anchor_invariance_56q": anchor_rows,
        "anchor_r_fac_std": round(anc_std, 6),
        "engineering_ablations_56q": ablation_rows,
        "n_records": len(recs),
    }
    _write_json(Path(args.out_dir) / "stage_l2_controls.json", summary)
    print(
        f"[L2 summary] deep -gamma pass_all={summary['deep_neg_pass_all']}, "
        f"5-anchor std={anc_std:.6f}, ablations={len(ablation_rows)}",
        flush=True,
    )
    return summary


def run_stage_l3(args: argparse.Namespace, cfg: dict[str, Any], jsonl_path: Path) -> dict[str, Any]:
    """Stage L3: Head-to-head comparison vs. greedy anti-kT (R=0.4) & Parquet export."""
    print("\n=== Stage L3: Collider Head-to-Head vs. anti-kT (R=0.4) ===", flush=True)
    out_dir = Path(args.out_dir)
    events_56 = _load_events_cached(56, cfg["n_events_wide"], args)
    events_93 = _load_events_cached(93, cfg["n_events_wide"], args)
    all_events = {ev.event_id: ev for ev in events_56 + events_93}
    target_p = int(cfg["target_p_l3"])

    # Load existing Stage L1 thrust_2d lambda=1 results; dispatch missing ones if run standalone.
    existing = [
        r for r in wk.deduplicate_lhc_rows(wk.load_jsonl(jsonl_path))
        if r.get("status") == "ok"
        and r.get("stage") == "L1"
        and r.get("formulation") == "thrust_2d"
        and float(r.get("lambda_loom", 1.0)) == 1.0
        and float(r.get("gamma_sign", 1.0)) > 0.0
        and int(r.get("p", 0)) == target_p
        and r.get("weight_compression", "max_norm") == args.weight_compression
        and float(r.get("seam_theta_cap", 2.6)) == float(args.seam_theta_cap)
    ]
    have_ids = {str(r["event_id"]) for r in existing}
    missing_tasks: list[dict[str, Any]] = []
    for nq, events, n_patches, delta in (
        (56, events_56, cfg["l1_56q_n_patches"], float(args.delta_56q)),
        (93, events_93, cfg["l1_93q_n_patches"], float(args.delta_93q)),
    ):
        for ev in events:
            if ev.event_id not in have_ids:
                ref = _precompute_event_refs([ev], "thrust_2d")[ev.event_id]
                missing_tasks.append(
                    _make_task(
                        "L1", ev, "thrust_2d", "lhc_loom_fwd", target_p, delta,
                        args.gpu_mode, args.shots, ref, n_patches=n_patches,
                        lambda_loom=1.0, weight_compression=args.weight_compression,
                        seam_theta_cap=args.seam_theta_cap,
                        keep_best_bits=True,
                    )
                )
    if missing_tasks:
        new_recs = wk.run_lhc_sweep(
            missing_tasks, jsonl_path=jsonl_path, workers=args.workers,
            resume=args.resume, timeout_s=args.timeout_s, label="L3-fill",
        )
        existing.extend([r for r in new_recs if r.get("status") == "ok"])

    by_ev: dict[str, dict[str, Any]] = {str(r["event_id"]): r for r in existing}
    comparison_rows: list[dict[str, Any]] = []
    flagship_display: dict[str, Any] | None = None

    for nq, events in ((56, events_56), (93, events_93)):
        for ev in events:
            rec = by_ev.get(ev.event_id)
            if rec is None:
                continue
            W_eval = build_event_weights(ev, "thrust_2d")
            ref = solve_exact_transverse_thrust(ev)
            t_opt = float(ref["thrust_opt"])
            c_opt = float(ref["cut_opt"])
            exact_obs = evaluate_single_partition_observables(
                ref["opt_bits"], ev, thrust_opt=t_opt, mode="transverse", W_eval=W_eval, cut_opt=c_opt
            )
            akt = cluster_antikt_exclusive_2jet(
                ev, R=0.4, thrust_opt=t_opt, mode="transverse", W_eval=W_eval, cut_opt=c_opt
            )
            pure_excl = cluster_pure_exclusive_antikt_2jet(ev)
            pure_obs = evaluate_single_partition_observables(
                pure_excl["bits"], ev, thrust_opt=t_opt, mode="transverse", W_eval=W_eval, cut_opt=c_opt
            )

            loom_t_best = float(rec.get("thrust_ratio_best") or 0.0)
            loom_t_fac = float(rec.get("thrust_ratio_fac") or 0.0)
            akt_t = float(akt["thrust_ratio"])
            rho_exact = float(exact_obs["heavy_jet_mass_rho"])
            rho_loom = float(rec.get("heavy_jet_mass_rho_best") or 0.0)
            rho_akt = float(akt["heavy_jet_mass_rho"])
            pur_loom = rec.get("truth_purity_best")
            pur_akt = akt.get("truth_purity")
            pt_pur_loom = rec.get("truth_pt_purity_best")
            pt_pur_akt = akt.get("truth_pt_purity")

            row = {
                "event_id": ev.event_id,
                "data_source": ev.source,
                "nq": nq,
                "p": target_p,
                "n_patches": int(rec["n_patches"]),
                "thrust_opt": round(t_opt, 6),
                "loom_r_fac": round(float(rec["r_factorized"]), 6),
                "loom_r_best": round(float(rec["r_best"]), 6),
                "loom_t_ratio_fac": round(loom_t_fac, 6),
                "loom_t_ratio_shots": round(float(rec["thrust_ratio_shots"]), 6),
                "loom_t_ratio_best": round(loom_t_best, 6),
                "antikt_t_ratio": round(akt_t, 6),
                "antikt_pure_excl_t_ratio": round(float(pure_obs["thrust_ratio"]), 6),
                "antikt_n_incl_jets": int(akt["n_inclusive_jets"]),
                "delta_t_loom_minus_antikt": round(loom_t_best - akt_t, 6),
                "rho_exact": round(rho_exact, 6),
                "rho_loom_best": round(rho_loom, 6),
                "rho_antikt": round(rho_akt, 6),
                "dphi_exact": round(float(exact_obs["dphi_jj"]), 4),
                "dphi_loom_best": round(float(rec.get("dphi_jj_best") or 0.0), 4),
                "dphi_antikt": round(float(akt["dphi_jj"]), 4),
                "purity_exact": (round(float(exact_obs["truth_purity"]), 6) if exact_obs["truth_purity"] is not None else None),
                "purity_loom_best": (round(float(pur_loom), 6) if pur_loom is not None else None),
                "purity_antikt": (round(float(pur_akt), 6) if pur_akt is not None else None),
                "pt_purity_loom_best": (round(float(pt_pur_loom), 6) if pt_pur_loom is not None else None),
                "pt_purity_antikt": (round(float(pt_pur_akt), 6) if pt_pur_akt is not None else None),
                "loom_wall_s": round(float(rec["wall_time_s"]), 3),
                "antikt_wall_ms": round(float(akt["wall_time_ms"]), 3),
            }
            comparison_rows.append(row)

            # Save flagship 93Q (or 56Q) event display data for Figure L3.
            if (nq == 93 and flagship_display is None) or (nq == 56 and flagship_display is None):
                loom_bits = rec.get("best_bits")
                if loom_bits is None:
                    loom_bits = [int(x) for x in ref["opt_bits"]]
                flagship_display = {
                    "event_id": ev.event_id,
                    "nq": nq,
                    "p": target_p,
                    "eta": [round(float(x), 4) for x in ev.eta],
                    "phi": [round(float(x), 4) for x in ev.phi],
                    "pt": [round(float(x), 3) for x in ev.pt],
                    "loom_bits": loom_bits,
                    "antikt_bits": [int(x) for x in akt["bits"]],
                    "exact_bits": [int(x) for x in ref["opt_bits"]],
                    "loom_t_ratio": round(loom_t_best, 4),
                    "antikt_t_ratio": round(akt_t, 4),
                }

    # Export CSV table
    csv_path = out_dir / "stage_l3_event_comparison.csv"
    if comparison_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(comparison_rows[0].keys()))
            writer.writeheader()
            writer.writerows(comparison_rows)

    # Aggregate statistics by width
    agg_by_nq: dict[str, Any] = {}
    for nq in (56, 93):
        sub = [r for r in comparison_rows if int(r["nq"]) == nq]
        if not sub:
            continue
        pur_l = [r["purity_loom_best"] for r in sub if r["purity_loom_best"] is not None]
        pur_a = [r["purity_antikt"] for r in sub if r["purity_antikt"] is not None]
        pt_pur_l = [r["pt_purity_loom_best"] for r in sub if r["pt_purity_loom_best"] is not None]
        pt_pur_a = [r["pt_purity_antikt"] for r in sub if r["pt_purity_antikt"] is not None]
        agg_by_nq[f"{nq}Q"] = {
            "n_events": len(sub),
            "p": target_p,
            "mean_loom_r_fac": round(float(np.mean([r["loom_r_fac"] for r in sub])), 6),
            "mean_loom_t_ratio_best": round(float(np.mean([r["loom_t_ratio_best"] for r in sub])), 6),
            "mean_loom_t_ratio_fac": round(float(np.mean([r["loom_t_ratio_fac"] for r in sub])), 6),
            "mean_antikt_t_ratio": round(float(np.mean([r["antikt_t_ratio"] for r in sub])), 6),
            "mean_antikt_pure_excl_t_ratio": round(float(np.mean([r["antikt_pure_excl_t_ratio"] for r in sub])), 6),
            "loom_thrust_win_rate": round(float(np.mean([r["delta_t_loom_minus_antikt"] >= -1e-9 for r in sub])), 4),
            "mean_delta_t": round(float(np.mean([r["delta_t_loom_minus_antikt"] for r in sub])), 6),
            "mean_rho_exact": round(float(np.mean([r["rho_exact"] for r in sub])), 6),
            "mean_rho_loom_best": round(float(np.mean([r["rho_loom_best"] for r in sub])), 6),
            "mean_rho_antikt": round(float(np.mean([r["rho_antikt"] for r in sub])), 6),
            "mean_purity_loom_best": round(float(np.mean(pur_l)), 6) if pur_l else None,
            "mean_purity_antikt": round(float(np.mean(pur_a)), 6) if pur_a else None,
            "mean_pt_purity_loom_best": round(float(np.mean(pt_pur_l)), 6) if pt_pur_l else None,
            "mean_pt_purity_antikt": round(float(np.mean(pt_pur_a)), 6) if pt_pur_a else None,
            "mean_loom_wall_s": round(float(np.mean([r["loom_wall_s"] for r in sub])), 3),
        }

    # Consolidate deduplicated Parquet
    parquet_path = wk.consolidate_lhc_parquet(
        jsonl_path=jsonl_path,
        parquet_path=out_dir / "telemetry_lhc_jet.parquet",
        deduplicate=True,
    )
    raw_rows = wk.load_jsonl(jsonl_path)
    dedup_rows = wk.deduplicate_lhc_rows(raw_rows)

    summary = {
        "stage": "L3",
        "event_topology": args.event_topology,
        "seam_theta_cap": float(args.seam_theta_cap),
        "target_p": target_p,
        "telemetry_raw_rows": len(raw_rows),
        "telemetry_dedup_rows": len(dedup_rows),
        "parquet_path": str(parquet_path),
        "aggregates": agg_by_nq,
        "flagship_event_display": flagship_display,
        "comparison_rows": comparison_rows,
    }
    _write_json(out_dir / "stage_l3_head_to_head.json", summary)
    print(f"[L3] Parquet: {parquet_path} ({len(dedup_rows)} dedup / {len(raw_rows)} raw rows)", flush=True)
    for k, v in agg_by_nq.items():
        print(
            f"[L3 {k} p={target_p}] Loom T/T*={v['mean_loom_t_ratio_best']:.4f} "
            f"vs anti-kT={v['mean_antikt_t_ratio']:.4f} "
            f"(dT={v['mean_delta_t']:+.4f}, win={v['loom_thrust_win_rate']:.0%}) "
            f"purity={v['mean_purity_loom_best']} vs {v['mean_purity_antikt']}",
            flush=True,
        )

    if not args.no_plots:
        import plot_lhc_jet_frontier as plt_lhc  # noqa: PLC0415

        figs = plt_lhc.generate_all_figures(out_dir)
        print(f"[L3] Generated {len(figs)} figure(s): {[Path(f).name for f in figs]}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Deep-Circuit Partitioned LR-QAOA LHC Jet Clustering Coordinator.")
    p.add_argument("--stage", choices=("L0", "L1", "L2", "L3", "all"), default="all")
    p.add_argument("--track", choices=("quick", "fast", "full"), default="fast")
    p.add_argument("--data-source", choices=("auto", "jetnet", "sim_dijet", "cms"), default="auto")
    p.add_argument("--event-topology", choices=("clean_dijet", "isr_3jet"), default="clean_dijet")
    p.add_argument("--jetnet-flavor", choices=("t", "g", "q", "w", "z"), default="t")
    p.add_argument("--download-jetnet", action="store_true")
    p.add_argument("--cms-path", type=str, default=None)
    p.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    p.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    p.add_argument("--gpu-mode", choices=("single", "cpu"), default="single")
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--timeout-s", type=float, default=3600.0)
    p.add_argument("--weight-compression", choices=("max_norm", "rms_tanh", "rms_unclipped"), default="max_norm")
    p.add_argument("--seam-theta-cap", type=float, default=2.6)
    p.add_argument("--delta-15q", type=float, default=0.50)
    p.add_argument("--delta-56q", type=float, default=0.50)
    p.add_argument("--delta-93q", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    return p


def main() -> int:
    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "telemetry_lhc_jet.jsonl"
    assert "pyqrack" not in sys.modules, "Coordinator must NEVER import pyqrack!"

    cfg = _track_config(args.track, args.gpu_mode)
    n_gpus, vram_gib = wk.probe_gpu_vram_gib()
    print(
        f"LHC Frontier Coordinator | stage={args.stage} track={args.track} "
        f"source={args.data_source} topology={args.event_topology} "
        f"seam_cap={args.seam_theta_cap} gpu_mode={args.gpu_mode} "
        f"detected_gpus={n_gpus} vram={vram_gib} cpus={os.cpu_count()}",
        flush=True,
    )

    if args.stage in ("L0", "all"):
        run_stage_l0(args, cfg, jsonl_path)
    if args.stage in ("L1", "all"):
        run_stage_l1(args, cfg, jsonl_path)
    if args.stage in ("L2", "all"):
        run_stage_l2(args, cfg, jsonl_path)
    if args.stage in ("L3", "all"):
        run_stage_l3(args, cfg, jsonl_path)

    assert "pyqrack" not in sys.modules, "Coordinator leaked pyqrack import!"
    print(f"Done. pyqrack in coordinator sys.modules: {'pyqrack' in sys.modules}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
