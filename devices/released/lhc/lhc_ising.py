#!/usr/bin/env python3
"""Optional PyQrackIsing integration for Deep-Circuit LHC Jet Clustering.

Architectural Separation Principle:
    PyQrackIsing (continuous / heuristic TFIM Max-Cut and Breakout Local Search
    solvers) is kept strictly separated from gate-level PyQrack simulation.
    This module NEVER imports ``pyqrack``.

Strictly ASCII-only module.
"""

from __future__ import annotations

import concurrent.futures
import importlib.util
import inspect
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from lhc_events import LHCEvent, generate_sim_dijet_event  # noqa: E402
from lhc_physics import (  # noqa: E402
    analytical_random_stats_matrix,
    build_event_weights,
    evaluate_cuts_matrix,
    evaluate_single_partition_observables,
    formulation_thrust_mode,
    solve_exact_reference,
)
import worker_lhc_loom as wk  # noqa: E402

SUPPORTED_ISING_SOLVERS: tuple[str, ...] = (
    "spin_glass_solver",
    "maxcut_tfim",
    "spin_glass_solver_bls",
    "bls_refine",
)

_OPENCL_GPU_CACHE: bool | None = None


def is_pyqrackising_available() -> bool:
    """Return True if the ``pyqrackising`` package can be found."""
    return importlib.util.find_spec("pyqrackising") is not None


def _import_pyqrackising() -> Any:
    if not is_pyqrackising_available():
        raise ImportError(
            "pyqrackising is not installed. Install it with `pip install pyqrackising` "
            "or run with `--ising-mode off`."
        )
    import pyqrackising  # noqa: PLC0415

    assert "pyqrack" not in sys.modules, "lhc_ising must NEVER import pyqrack!"
    return pyqrackising


def _has_opencl_gpu() -> bool:
    """Return True only if pyopencl is installed AND exposes a bindable GPU device."""
    global _OPENCL_GPU_CACHE
    if _OPENCL_GPU_CACHE is not None:
        return _OPENCL_GPU_CACHE
    if importlib.util.find_spec("pyopencl") is None:
        _OPENCL_GPU_CACHE = False
        return False
    try:
        import pyopencl as cl  # noqa: PLC0415

        found = any(
            bool(plat.get_devices(device_type=cl.device_type.GPU))
            for plat in cl.get_platforms()
        )
        _OPENCL_GPU_CACHE = found
        return found
    except Exception:
        _OPENCL_GPU_CACHE = False
        return False


def _opencl_scalar_dtype() -> Any:
    """Return pyqrackising's compiled OpenCL scalar dtype (float32 by default)."""
    try:
        from pyqrackising import maxcut_tfim_util as _mtu  # noqa: PLC0415

        return getattr(getattr(_mtu, "opencl_context", None), "dtype", np.float32)
    except Exception:
        return np.float32


def _filter_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _prepare_normalized_matrix(W_eval: np.ndarray) -> tuple[np.ndarray, float]:
    """Zero diagonal and scale W_eval by max(|W_eval|) in kernel scalar dtype."""
    target_dtype = _opencl_scalar_dtype()
    W = np.array(W_eval, dtype=np.float64, copy=True)
    np.fill_diagonal(W, 0.0)
    scale = float(np.max(np.abs(W))) if W.size else 1.0
    if not np.isfinite(scale) or scale <= 1e-15:
        scale = 1.0
    W_norm = np.ascontiguousarray(W / scale, dtype=target_dtype)
    eps_cut = 1e-13 if np.dtype(target_dtype) == np.dtype(np.float64) else 1e-6
    W_norm[np.abs(W_norm) < eps_cut] = target_dtype(0.0)
    return W_norm, scale


def _canonicalize_bits(bits: np.ndarray, anchor: int) -> np.ndarray:
    """Canonicalize Z2 bipartition symmetry so that bits[anchor] == 0."""
    arr = (np.asarray(bits, dtype=np.uint8).reshape(-1) & 1).copy()
    anc = int(anchor)
    if 0 <= anc < arr.size and int(arr[anc]) == 1:
        arr = (1 - arr).astype(np.uint8)
    return arr


def _parse_and_verify_bitstring(
    bits_raw: Any,
    W_eval: np.ndarray,
    anchor: int,
) -> tuple[np.ndarray, float, str]:
    """Parse returned bitstring, verify fwd vs rev against exact float64 W_eval."""
    nq = int(W_eval.shape[0])
    if isinstance(bits_raw, str):
        bs = bits_raw.strip()
        if len(bs) != nq or not set(bs).issubset({"0", "1"}):
            raise ValueError(f"Unexpected bitstring of length {len(bs)} (expected {nq}).")
        b_fwd = np.fromiter((1 if ch == "1" else 0 for ch in bs), dtype=np.uint8, count=nq)
    else:
        b_fwd = (np.asarray(bits_raw, dtype=np.uint8).reshape(-1) & 1).copy()
        if b_fwd.size != nq:
            raise ValueError(f"Unexpected bit array of length {b_fwd.size} (expected {nq}).")

    b_rev = b_fwd[::-1].copy()
    c_fwd = float(evaluate_cuts_matrix(b_fwd[None, :], W_eval)[0])
    c_rev = float(evaluate_cuts_matrix(b_rev[None, :], W_eval)[0])
    if c_rev > c_fwd + 1e-12:
        chosen, cut, ori = b_rev, c_rev, "rev"
    else:
        chosen, cut, ori = b_fwd, c_fwd, "fwd"
    return _canonicalize_bits(chosen, anchor), cut, ori


def canonical_hamming_distance(
    bits_a: Sequence[int] | np.ndarray,
    bits_b: Sequence[int] | np.ndarray,
) -> float:
    """Return Z2-invariant normalized Hamming distance min(d, N-d) / N."""
    a = np.asarray(bits_a, dtype=np.uint8).reshape(-1) & 1
    b = np.asarray(bits_b, dtype=np.uint8).reshape(-1) & 1
    if a.size == 0 or a.size != b.size:
        return 0.0
    d = int(np.sum(a != b))
    return float(min(d, a.size - d) / float(a.size))


def _compute_r_eff(r_val: float, threshold_3sigma: float) -> float:
    denom = 1.0 - float(threshold_3sigma)
    if abs(denom) <= 1e-12:
        return 0.0
    return float((float(r_val) - float(threshold_3sigma)) / denom)


def _make_error_row(
    stage: str,
    event: LHCEvent,
    formulation: str,
    solver: str,
    solver_label: str,
    quality: int,
    is_hybrid_refined: bool,
    err_msg: str,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "event_id": event.event_id,
        "data_source": event.source,
        "nq": int(event.nq),
        "formulation": formulation,
        "solver": solver,
        "solver_label": solver_label,
        "quality": int(quality),
        "used_gpu": False,
        "is_hybrid_refined": bool(is_hybrid_refined),
        "best_cut": None,
        "cut_opt": None,
        "r": None,
        "r_eff": None,
        "thrust": None,
        "thrust_opt": None,
        "thrust_ratio": None,
        "heavy_jet_mass_rho": None,
        "dphi_jj": None,
        "truth_purity": None,
        "truth_pt_purity": None,
        "wall_time_ms": 0.0,
        "best_bits": None,
        "orientation": None,
        "status": "error",
        "error": err_msg,
    }


def run_lhc_ising_solver(
    event: LHCEvent,
    formulation: str = "thrust_2d",
    solver: str = "spin_glass_solver",
    quality: int = 2,
    is_maxcut_gpu: bool = True,
    best_guess: Sequence[int] | np.ndarray | None = None,
    bls_time_limit: float = 0.15,
    time_limit_s: float = 5.0,
    seed: int = 2026,
    ref_info: dict[str, Any] | None = None,
    W_eval: np.ndarray | None = None,
    stage: str = "L4",
    label_override: str | None = None,
    is_hybrid_refined: bool = False,
) -> dict[str, Any]:
    """Run a single PyQrackIsing solver on an LHC event and score exact observables.

    IMPORTANT: Always passes ``is_spin_glass=False`` to all four solvers so that
    both unsigned Track A (``kinematic_maxcut``, ``kt_maxcut``) and signed
    Track B (``thrust_2d``, ``thrust_3d``) maximize the exact Max-Cut objective
    matching ``lhc_physics.evaluate_cuts_matrix``.
    """
    solver_label = label_override or solver
    if solver not in SUPPORTED_ISING_SOLVERS:
        return _make_error_row(
            stage, event, formulation, solver, solver_label, quality, is_hybrid_refined,
            f"Unsupported solver '{solver}'. Expected one of {SUPPORTED_ISING_SOLVERS}.",
        )

    pqi = _import_pyqrackising()
    fn = getattr(pqi, solver)

    W = build_event_weights(event, formulation=formulation) if W_eval is None else np.asarray(W_eval, dtype=np.float64)
    if ref_info is None:
        ref_info = solve_exact_reference(event, formulation=formulation, W_eval=W)
    c_opt = float(ref_info["cut_opt"])
    t_opt = float(ref_info["thrust_opt"])
    anchor = int(np.argmax(event.pt))
    W_norm, scale = _prepare_normalized_matrix(W)

    guess_arr: np.ndarray | None = None
    if best_guess is not None:
        guess_arr = (np.asarray(best_guess, dtype=np.uint8).reshape(-1) & 1).copy()
        if guess_arr.size != event.nq:
            return _make_error_row(
                stage, event, formulation, solver, solver_label, quality, is_hybrid_refined,
                f"best_guess length {guess_arr.size} != event.nq {event.nq}.",
            )

    if solver == "bls_refine":
        used_gpu = False
        kw_base: dict[str, Any] = {
            "best_guess": guess_arr,
            "is_spin_glass": False,
            "time_limit": float(bls_time_limit),
            "seed": int(seed),
        }
    elif solver == "spin_glass_solver_bls":
        used_gpu = bool(is_maxcut_gpu) and _has_opencl_gpu()
        kw_base = {
            "is_spin_glass": False,
            "bls_time_limit": float(bls_time_limit),
            "quality": int(quality),
            "is_maxcut_gpu": used_gpu,
            "seed": int(seed),
        }
        if time_limit_s is not None and float(time_limit_s) > 0.0:
            kw_base["time_limit"] = float(time_limit_s)
        if guess_arr is not None:
            kw_base["best_guess"] = guess_arr
    else:
        used_gpu = bool(is_maxcut_gpu) and _has_opencl_gpu()
        kw_base = {
            "quality": int(quality),
            "is_spin_glass": False,
            "is_maxcut_gpu": used_gpu,
            "seed": int(seed),
        }
        if time_limit_s is not None and float(time_limit_s) > 0.0:
            kw_base["time_limit"] = float(time_limit_s)
        if guess_arr is not None and solver == "spin_glass_solver":
            kw_base["best_guess"] = guess_arr

    kw = _filter_kwargs(fn, kw_base)

    t0 = time.perf_counter()
    try:
        res = fn(W_norm, **kw)
    except Exception:
        if used_gpu:
            used_gpu = False
            kw["is_maxcut_gpu"] = False
            t0 = time.perf_counter()
            res = fn(W_norm, **kw)
        else:
            raise
    dt_ms = (time.perf_counter() - t0) * 1000.0

    bits_raw = res[0]
    rep_scaled = float(res[1]) * scale if len(res) > 1 and res[1] is not None else float("nan")
    bits, verified_cut, ori = _parse_and_verify_bitstring(bits_raw, W, anchor=anchor)

    # OpenCL consistency guard: retry on CPU if GPU returned NaN or mismatched cut.
    tol = max(1e-2 * abs(verified_cut), 1e-3)
    if used_gpu and (
        not np.isfinite(verified_cut)
        or not np.isfinite(rep_scaled)
        or abs(rep_scaled - verified_cut) > tol
    ):
        used_gpu = False
        kw["is_maxcut_gpu"] = False
        t0 = time.perf_counter()
        res = fn(W_norm, **kw)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        bits_raw = res[0]
        bits, verified_cut, ori = _parse_and_verify_bitstring(bits_raw, W, anchor=anchor)

    thrust_mode = formulation_thrust_mode(formulation)
    obs = evaluate_single_partition_observables(
        bits, event, thrust_opt=t_opt, mode=thrust_mode, W_eval=W, cut_opt=c_opt
    )
    r_val = float(obs.get("r", (verified_cut / c_opt) if abs(c_opt) > 1e-15 else 0.0))
    ana = analytical_random_stats_matrix(W, c_opt, 1000)
    r_eff = _compute_r_eff(r_val, ana["threshold_3sigma"])

    return {
        "stage": stage,
        "event_id": event.event_id,
        "data_source": event.source,
        "nq": int(event.nq),
        "formulation": formulation,
        "solver": solver,
        "solver_label": solver_label,
        "quality": int(quality),
        "used_gpu": bool(used_gpu),
        "is_hybrid_refined": bool(is_hybrid_refined),
        "best_cut": round(float(verified_cut), 6),
        "cut_opt": round(float(c_opt), 6),
        "r": round(r_val, 6),
        "r_eff": round(r_eff, 6),
        "thrust": round(float(obs["thrust"]), 6),
        "thrust_opt": round(float(t_opt), 6),
        "thrust_ratio": round(float(obs["thrust_ratio"]), 6),
        "heavy_jet_mass_rho": round(float(obs["heavy_jet_mass_rho"]), 6),
        "dphi_jj": round(float(obs["dphi_jj"]), 6),
        "truth_purity": (round(float(obs["truth_purity"]), 6) if obs["truth_purity"] is not None else None),
        "truth_pt_purity": (round(float(obs["truth_pt_purity"]), 6) if obs["truth_pt_purity"] is not None else None),
        "wall_time_ms": round(float(dt_ms), 3),
        "best_bits": [int(x) for x in bits],
        "orientation": ori,
        "status": "ok",
        "error": None,
    }


def _warmup_lhc_ising_solvers(
    solvers: Sequence[str],
    is_maxcut_gpu: bool,
    seed: int = 2026,
) -> None:
    """Run a throwaway 16-node signed Thrust warmup to avoid JIT/OpenCL cold-start skew."""
    if not is_pyqrackising_available():
        return
    ev_w = generate_sim_dijet_event(16, event_idx=0, seed=seed, topology="clean_dijet")
    W_w = build_event_weights(ev_w, formulation="thrust_2d")
    ref_w = solve_exact_reference(ev_w, formulation="thrust_2d", W_eval=W_w)
    use_gpu = bool(is_maxcut_gpu) and _has_opencl_gpu()
    dummy_guess = np.zeros(ev_w.nq, dtype=np.uint8)
    for solver in solvers:
        if solver not in SUPPORTED_ISING_SOLVERS:
            continue
        try:
            run_lhc_ising_solver(
                event=ev_w,
                formulation="thrust_2d",
                solver=solver,
                quality=2,
                is_maxcut_gpu=use_gpu,
                best_guess=(dummy_guess if solver == "bls_refine" else None),
                bls_time_limit=0.05,
                time_limit_s=2.0,
                seed=seed,
                ref_info=ref_w,
                W_eval=W_w,
                stage="warmup",
            )
        except Exception:
            pass


def _score_seed_partition(
    event: LHCEvent,
    W_eval: np.ndarray,
    ref_info: dict[str, Any],
    formulation: str,
    seed_bits: Sequence[int] | np.ndarray,
    seed_label: str,
) -> dict[str, Any]:
    anchor = int(np.argmax(event.pt))
    bits = _canonicalize_bits(np.asarray(seed_bits, dtype=np.uint8), anchor=anchor)
    c_opt = float(ref_info["cut_opt"])
    t_opt = float(ref_info["thrust_opt"])
    obs = evaluate_single_partition_observables(
        bits, event, thrust_opt=t_opt, mode=formulation_thrust_mode(formulation),
        W_eval=W_eval, cut_opt=c_opt,
    )
    r_val = float(obs.get("r", 0.0))
    ana = analytical_random_stats_matrix(W_eval, c_opt, 1000)
    return {
        "solver_label": seed_label,
        "best_cut": float(obs["cut"]),
        "r": r_val,
        "r_eff": _compute_r_eff(r_val, ana["threshold_3sigma"]),
        "thrust_ratio": float(obs["thrust_ratio"]),
        "heavy_jet_mass_rho": float(obs["heavy_jet_mass_rho"]),
        "dphi_jj": float(obs["dphi_jj"]),
        "truth_purity": obs["truth_purity"],
        "truth_pt_purity": obs["truth_pt_purity"],
        "best_bits": [int(x) for x in bits],
    }


def compute_diversity_metrics(
    candidate_rows: Sequence[dict[str, Any]],
    seed_bits: Sequence[int] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Z2-invariant partition uniqueness and mean pairwise Hamming diversity."""
    bit_vecs: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    for r in candidate_rows:
        bb = r.get("best_bits")
        if not bb:
            continue
        arr = np.asarray(bb, dtype=np.uint8).reshape(-1) & 1
        # Canonicalize on node 0 for exact set uniqueness
        canon = arr if int(arr[0]) == 0 else (1 - arr)
        bit_vecs.append(canon)
        seen.add(tuple(int(x) for x in canon))

    dists: list[float] = []
    for i in range(len(bit_vecs)):
        for j in range(i + 1, len(bit_vecs)):
            dists.append(canonical_hamming_distance(bit_vecs[i], bit_vecs[j]))

    ham_vs_seed: float | None = None
    if seed_bits is not None and candidate_rows:
        best_r = max(
            (r for r in candidate_rows if r.get("status") == "ok" and r.get("best_bits")),
            key=lambda x: float(x.get("best_cut") if x.get("best_cut") is not None else -float("inf")),
            default=None,
        )
        if best_r is not None:
            ham_vs_seed = round(canonical_hamming_distance(best_r["best_bits"], seed_bits), 6)

    return {
        "n_candidates": len(bit_vecs),
        "n_unique_partitions": len(seen),
        "mean_hamming_diversity": round(float(np.mean(dists)), 6) if dists else 0.0,
        "hamming_best_ising_vs_seed": ham_vs_seed,
    }


def run_lhc_ising_diversified_ensemble(
    event: LHCEvent,
    formulation: str = "thrust_2d",
    solvers: Sequence[str] = ("spin_glass_solver", "maxcut_tfim", "spin_glass_solver_bls"),
    qualities: Sequence[int] = (2,),
    is_maxcut_gpu: bool = True,
    seed_bits: Sequence[int] | np.ndarray | None = None,
    seed_label: str = "ghost_loom",
    bls_time_limit: float = 0.15,
    time_limit_s: float = 5.0,
    seed: int = 2026,
    ref_info: dict[str, Any] | None = None,
    W_eval: np.ndarray | None = None,
    stage: str = "L4",
) -> dict[str, Any]:
    """Run multiple PyQrackIsing solvers + optional hybrid BLS refinement on one event."""
    W = build_event_weights(event, formulation=formulation) if W_eval is None else np.asarray(W_eval, dtype=np.float64)
    if ref_info is None:
        ref_info = solve_exact_reference(event, formulation=formulation, W_eval=W)

    rows: list[dict[str, Any]] = []
    for s in solvers:
        if s == "bls_refine":
            continue
        for q in qualities:
            rows.append(
                run_lhc_ising_solver(
                    event=event,
                    formulation=formulation,
                    solver=s,
                    quality=int(q),
                    is_maxcut_gpu=is_maxcut_gpu,
                    bls_time_limit=bls_time_limit,
                    time_limit_s=time_limit_s,
                    seed=seed,
                    ref_info=ref_info,
                    W_eval=W,
                    stage=stage,
                )
            )

    ok_ising = [r for r in rows if r.get("status") == "ok" and r.get("best_cut") is not None]
    best_ising_row = max(ok_ising, key=lambda x: float(x["best_cut"])) if ok_ising else None

    # Optional explicit bls_refine warm-started from best PyQrackIsing candidate (or seed_bits)
    if "bls_refine" in solvers:
        warm_bits = seed_bits if seed_bits is not None else (best_ising_row["best_bits"] if best_ising_row else None)
        if warm_bits is not None:
            rows.append(
                run_lhc_ising_solver(
                    event=event,
                    formulation=formulation,
                    solver="bls_refine",
                    quality=int(max(qualities) if qualities else 2),
                    is_maxcut_gpu=False,
                    best_guess=warm_bits,
                    bls_time_limit=bls_time_limit,
                    time_limit_s=time_limit_s,
                    seed=seed,
                    ref_info=ref_info,
                    W_eval=W,
                    stage=stage,
                    label_override="bls_refine",
                    is_hybrid_refined=(seed_bits is not None),
                )
            )

    # Hybrid refinement directly seeded from Ghost Loom (or caller seed_bits)
    seed_summary: dict[str, Any] | None = None
    hybrid_bls_row: dict[str, Any] | None = None
    if seed_bits is not None:
        seed_summary = _score_seed_partition(event, W, ref_info, formulation, seed_bits, seed_label)
        hybrid_bls_row = run_lhc_ising_solver(
            event=event,
            formulation=formulation,
            solver="bls_refine",
            quality=int(max(qualities) if qualities else 2),
            is_maxcut_gpu=False,
            best_guess=seed_bits,
            bls_time_limit=bls_time_limit,
            time_limit_s=time_limit_s,
            seed=seed,
            ref_info=ref_info,
            W_eval=W,
            stage=stage,
            label_override="hybrid_loom_bls",
            is_hybrid_refined=True,
        )
        rows.append(hybrid_bls_row)

    all_ok = [r for r in rows if r.get("status") == "ok" and r.get("best_cut") is not None]
    best_ising_final = max(
        (r for r in all_ok if not r.get("is_hybrid_refined")),
        key=lambda x: float(x["best_cut"]),
        default=best_ising_row,
    )

    candidates_for_hybrid: list[dict[str, Any]] = list(all_ok)
    if seed_summary is not None:
        candidates_for_hybrid.append(seed_summary)
    best_hybrid_row = (
        max(candidates_for_hybrid, key=lambda x: float(x["best_cut"]))
        if candidates_for_hybrid
        else None
    )

    div_rows = list(all_ok)
    if seed_summary is not None:
        div_rows.append(seed_summary)
    div = compute_diversity_metrics(div_rows, seed_bits=seed_bits)

    gain_r = None
    gain_t = None
    if seed_summary is not None and best_hybrid_row is not None:
        gain_r = round(float(best_hybrid_row["r"]) - float(seed_summary["r"]), 6)
        gain_t = round(float(best_hybrid_row["thrust_ratio"]) - float(seed_summary["thrust_ratio"]), 6)

    return {
        "event_id": event.event_id,
        "nq": int(event.nq),
        "formulation": formulation,
        "rows": rows,
        "seed_summary": seed_summary,
        "hybrid_bls_row": hybrid_bls_row,
        "best_ising_row": best_ising_final,
        "best_hybrid_row": best_hybrid_row,
        "gain_r_vs_seed": gain_r,
        "gain_t_ratio_vs_seed": gain_t,
        **div,
    }


def _ising_dedup_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        str(row.get("event_id", "")),
        str(row.get("formulation", "")),
        str(row.get("solver_label") or row.get("solver", "")),
        int(row.get("quality", 0)),
        bool(row.get("is_hybrid_refined", False)),
    )


def deduplicate_ising_rows(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate PyQrackIsing telemetry keeping ok rows and latest entries."""
    best: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = _ising_dedup_key(row)
        prev = best.get(key)
        if prev is None:
            best[key] = row
        elif prev.get("status") != "ok" and row.get("status") == "ok":
            best[key] = row
        elif prev.get("status") == row.get("status"):
            best[key] = row
    return list(best.values())


def consolidate_ising_parquet(
    jsonl_path: Path | str,
    parquet_path: Path | str,
    deduplicate: bool = True,
) -> Path:
    """Export PyQrackIsing JSONL telemetry into a compact Parquet table."""
    import pandas as pd  # noqa: PLC0415

    rows = wk.load_jsonl(Path(jsonl_path))
    if deduplicate:
        rows = deduplicate_ising_rows(rows)
    dest = Path(parquet_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    clean_rows = []
    for r in rows:
        item = dict(r)
        if isinstance(item.get("best_bits"), list):
            item["best_bits_str"] = "".join(str(int(b)) for b in item["best_bits"])
            item.pop("best_bits", None)
        clean_rows.append(item)
    df = pd.DataFrame(clean_rows)
    df.to_parquet(dest, index=False)
    return dest


def _ensure_module_dir_on_pythonpath() -> None:
    d = str(MODULE_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    cur = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if d not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([d] + parts) if parts else d


def _ising_worker_init(
    solvers: tuple[str, ...],
    is_maxcut_gpu: bool,
    warmup: bool,
    seed: int,
    threads_per_worker: int,
) -> None:
    _ensure_module_dir_on_pythonpath()
    t = str(max(1, int(threads_per_worker)))
    os.environ["OMP_NUM_THREADS"] = t
    os.environ["OPENBLAS_NUM_THREADS"] = t
    os.environ["MKL_NUM_THREADS"] = t
    os.environ["NUMBA_NUM_THREADS"] = t
    if warmup and solvers:
        _warmup_lhc_ising_solvers(solvers, is_maxcut_gpu=is_maxcut_gpu, seed=seed)


def _ising_worker_run(task: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    idx = int(task["idx"])
    ev = LHCEvent.from_dict(task["event"])
    W = build_event_weights(ev, formulation=task["formulation"])
    ref_info = {
        "cut_opt": float(task["cut_opt"]),
        "thrust_opt": float(task["thrust_opt"]),
    }
    row = run_lhc_ising_solver(
        event=ev,
        formulation=task["formulation"],
        solver=task["solver"],
        quality=int(task["quality"]),
        is_maxcut_gpu=bool(task["is_maxcut_gpu"]),
        best_guess=task.get("best_guess"),
        bls_time_limit=float(task["bls_time_limit"]),
        time_limit_s=float(task["time_limit_s"]),
        seed=int(task["seed"]),
        ref_info=ref_info,
        W_eval=W,
        stage=str(task.get("stage", "L4")),
        label_override=task.get("label_override"),
        is_hybrid_refined=bool(task.get("is_hybrid_refined", False)),
    )
    return idx, row


def plan_ising_workers(
    total: int,
    is_maxcut_gpu: bool,
    workers: int = 0,
    cpu_cores: int | None = None,
    vram_gib: float | None = None,
) -> tuple[int, int]:
    """Return (n_workers, threads_per_worker) sized to CPU cores and GPU VRAM."""
    if total <= 0:
        return 0, 1
    cores = max(1, int(cpu_cores if cpu_cores is not None else (os.cpu_count() or 1)))
    if total <= 2 and int(workers) <= 0:
        return 1, cores
    if int(workers) > 0:
        n_w = max(1, min(int(workers), total))
    elif is_maxcut_gpu:
        vram_avail = float(vram_gib) if (vram_gib is not None and float(vram_gib) > 0.0) else 8.0
        vram_cap = max(1, int((vram_avail * 0.65) // 0.55))
        n_w = max(1, min(cores, vram_cap, 12, total))
    else:
        n_w = max(1, min(cores, total))
    threads_per_worker = 1 if n_w >= max(2, cores // 2) else max(1, cores // n_w)
    return n_w, threads_per_worker


def _ising_task_label(task: dict[str, Any]) -> str:
    ev = task.get("event", {})
    return (
        f"{ev.get('event_id', '?')}:{task.get('formulation', '?')}:"
        f"{task.get('solver_label') or task.get('solver', '?')}(q={task.get('quality', '?')})"
    )


def run_lhc_ising_suite_with_stats(
    events_by_formulation: dict[str, list[tuple[LHCEvent, dict[str, Any]]]],
    solvers: Sequence[str] = ("spin_glass_solver", "maxcut_tfim", "spin_glass_solver_bls"),
    qualities: Sequence[int] = (2,),
    is_maxcut_gpu: bool = True,
    out_jsonl: Path | str | None = None,
    seed: int = 2026,
    warmup: bool = True,
    workers: int = 0,
    bls_time_limit: float = 0.15,
    time_limit_s: float = 5.0,
    seed_bits_map: dict[tuple[str, str], Sequence[int]] | None = None,
    progress: bool = True,
    progress_label: str = "L4-Ising",
    stage: str = "L4",
    heartbeat_s: float = 10.0,
) -> dict[str, Any]:
    """Run PyQrackIsing across formulations/events with optional spawned LPT pool."""
    assert "pyqrack" not in sys.modules, "lhc_ising must NEVER import pyqrack!"
    tasks: list[dict[str, Any]] = []
    idx = 0
    for form, pairs in events_by_formulation.items():
        for ev, ref_info in pairs:
            for s in solvers:
                if s == "bls_refine":
                    s_bits = (seed_bits_map or {}).get((ev.event_id, form))
                    if s_bits is None:
                        continue
                    tasks.append(
                        {
                            "idx": idx,
                            "stage": stage,
                            "event": ev.to_dict(),
                            "formulation": form,
                            "solver": "bls_refine",
                            "label_override": "bls_refine",
                            "is_hybrid_refined": True,
                            "quality": int(max(qualities) if qualities else 2),
                            "is_maxcut_gpu": False,
                            "best_guess": [int(x) for x in s_bits],
                            "bls_time_limit": float(bls_time_limit),
                            "time_limit_s": float(time_limit_s),
                            "seed": int(seed),
                            "cut_opt": float(ref_info["cut_opt"]),
                            "thrust_opt": float(ref_info["thrust_opt"]),
                        }
                    )
                    idx += 1
                    continue
                for q in qualities:
                    tasks.append(
                        {
                            "idx": idx,
                            "stage": stage,
                            "event": ev.to_dict(),
                            "formulation": form,
                            "solver": s,
                            "label_override": s,
                            "is_hybrid_refined": False,
                            "quality": int(q),
                            "is_maxcut_gpu": bool(is_maxcut_gpu),
                            "best_guess": None,
                            "bls_time_limit": float(bls_time_limit),
                            "time_limit_s": float(time_limit_s),
                            "seed": int(seed),
                            "cut_opt": float(ref_info["cut_opt"]),
                            "thrust_opt": float(ref_info["thrust_opt"]),
                        }
                    )
                    idx += 1

            # If seed_bits provided for this (event_id, formulation), also add hybrid_loom_bls
            s_bits = (seed_bits_map or {}).get((ev.event_id, form))
            if s_bits is not None:
                tasks.append(
                    {
                        "idx": idx,
                        "stage": stage,
                        "event": ev.to_dict(),
                        "formulation": form,
                        "solver": "bls_refine",
                        "label_override": "hybrid_loom_bls",
                        "is_hybrid_refined": True,
                        "quality": int(max(qualities) if qualities else 2),
                        "is_maxcut_gpu": False,
                        "best_guess": [int(x) for x in s_bits],
                        "bls_time_limit": float(bls_time_limit),
                        "time_limit_s": float(time_limit_s),
                        "seed": int(seed),
                        "cut_opt": float(ref_info["cut_opt"]),
                        "thrust_opt": float(ref_info["thrust_opt"]),
                    }
                )
                idx += 1

    total = len(tasks)
    if total == 0:
        return {
            "rows": [],
            "workers_used": 0,
            "batch_wall_s": 0.0,
            "sum_task_wall_s": 0.0,
            "parallel_speedup": 1.0,
        }

    use_gpu_pool = bool(is_maxcut_gpu) and _has_opencl_gpu()
    _n_gpus, vram_gib = wk.probe_gpu_vram_gib() if use_gpu_pool else (0, None)
    n_workers, threads_per_worker = plan_ising_workers(
        total=total,
        is_maxcut_gpu=use_gpu_pool,
        workers=int(workers),
        vram_gib=vram_gib,
    )

    results_by_idx: dict[int, dict[str, Any]] = {}
    print_every = 1 if total <= 24 else max(1, total // 10)
    jp = Path(out_jsonl) if out_jsonl is not None else None
    hb_timeout = max(1.0, float(heartbeat_s))

    if n_workers == 1:
        if warmup and solvers:
            if progress:
                print(f"[{progress_label}] Pre-warming PyQrackIsing JIT/OpenCL cache...", flush=True)
            _warmup_lhc_ising_solvers(solvers, is_maxcut_gpu=is_maxcut_gpu, seed=seed)
        if progress:
            print(
                f"[{progress_label}] Running {total} task(s) sequentially "
                f"(workers=1, threads={threads_per_worker}, gpu={use_gpu_pool})",
                flush=True,
            )
        t_start = time.perf_counter()
        for done_count, task in enumerate(tasks, start=1):
            t_idx, row = _ising_worker_run(task)
            results_by_idx[t_idx] = row
            if jp is not None:
                wk.append_jsonl(jp, row)
            if progress and (done_count == total or done_count % print_every == 0):
                print(
                    f"  [{done_count:3d}/{total:3d}] {row['status']:4s} "
                    f"{row['event_id']} {row['formulation']} {row['solver_label']} "
                    f"q={row['quality']} r={row['r']} T/T*={row['thrust_ratio']} "
                    f"{row['wall_time_ms']:.1f}ms (gpu={row['used_gpu']})",
                    flush=True,
                )
        batch_wall_s = time.perf_counter() - t_start
    else:
        # Pre-warm CPU Numba disk cache before spawn to prevent .nbi/.nbc write races.
        if warmup and solvers:
            if progress:
                print(f"[{progress_label}] Pre-warming Numba JIT cache on CPU...", flush=True)
            _warmup_lhc_ising_solvers(solvers, is_maxcut_gpu=False, seed=seed)
        _ensure_module_dir_on_pythonpath()
        solver_weight = {
            "bls_refine": 3,
            "spin_glass_solver_bls": 3,
            "spin_glass_solver": 2,
            "maxcut_tfim": 1,
        }
        lpt_tasks = sorted(
            tasks,
            key=lambda t: (int(t["event"]["nq"]), solver_weight.get(t["solver"], 1), int(t["quality"])),
            reverse=True,
        )
        if progress:
            print(
                f"[{progress_label}] Dispatching {total} task(s) across workers={n_workers} "
                f"(threads/worker={threads_per_worker}, gpu={use_gpu_pool}, vram={vram_gib})",
                flush=True,
            )
        t_start = time.perf_counter()
        done_count = 0
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=ctx,
            initializer=_ising_worker_init,
            initargs=(tuple(solvers), bool(is_maxcut_gpu), bool(warmup), int(seed), int(threads_per_worker)),
        ) as pool:
            pending: dict[concurrent.futures.Future[tuple[int, dict[str, Any]]], dict[str, Any]] = {
                pool.submit(_ising_worker_run, t): t for t in lpt_tasks
            }
            while pending:
                done, _ = concurrent.futures.wait(
                    list(pending.keys()),
                    timeout=hb_timeout,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                if not done:
                    if progress:
                        elapsed = time.perf_counter() - t_start
                        active = [_ising_task_label(t) for t in list(pending.values())[:6]]
                        print(
                            f"[{progress_label}] heartbeat: {done_count}/{total} done, "
                            f"in_flight={len(pending)}, elapsed={elapsed:.1f}s, active={active}",
                            flush=True,
                        )
                    continue
                for fut in done:
                    pending.pop(fut)
                    t_idx, row = fut.result()
                    results_by_idx[t_idx] = row
                    done_count += 1
                    if jp is not None:
                        wk.append_jsonl(jp, row)
                    if progress and (done_count == total or done_count % print_every == 0):
                        print(
                            f"  [{done_count:3d}/{total:3d}] {row['status']:4s} "
                            f"{row['event_id']} {row['formulation']} {row['solver_label']} "
                            f"q={row['quality']} r={row['r']} T/T*={row['thrust_ratio']} "
                            f"{row['wall_time_ms']:.1f}ms (gpu={row['used_gpu']})",
                            flush=True,
                        )
        batch_wall_s = time.perf_counter() - t_start

    rows = [results_by_idx[i] for i in range(total)]
    sum_task_wall_s = sum(float(r.get("wall_time_ms") or 0.0) / 1000.0 for r in rows)
    parallel_speedup = round(sum_task_wall_s / batch_wall_s, 2) if batch_wall_s > 0.0 else 1.0
    if progress:
        print(
            f"[{progress_label}] Done: {total} task(s), workers={n_workers}, "
            f"batch_wall={batch_wall_s:.2f}s, sum_task_wall={sum_task_wall_s:.2f}s, "
            f"parallel_speedup={parallel_speedup:.2f}x",
            flush=True,
        )
    assert "pyqrack" not in sys.modules, "lhc_ising leaked pyqrack import!"
    return {
        "rows": rows,
        "workers_used": int(n_workers),
        "batch_wall_s": round(batch_wall_s, 3),
        "sum_task_wall_s": round(sum_task_wall_s, 3),
        "parallel_speedup": parallel_speedup,
    }


__all__ = [
    "SUPPORTED_ISING_SOLVERS",
    "canonical_hamming_distance",
    "consolidate_ising_parquet",
    "deduplicate_ising_rows",
    "is_pyqrackising_available",
    "plan_ising_workers",
    "run_lhc_ising_diversified_ensemble",
    "run_lhc_ising_solver",
    "run_lhc_ising_suite_with_stats",
]
