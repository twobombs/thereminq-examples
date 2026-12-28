#!/usr/bin/env python3
"""Deep-Circuit LR-QAOA Frontier (p = 3 -> 50) coordinator (Stages D0-D4).

Strictly ASCII-only module. NEVER imports ``pyqrack`` at module import time or
in the coordinator process: all quantum workloads execute strictly inside
isolated ``worker_fc_loom.py`` subprocesses (or isolated D0 subprocesses).

Read-only dependencies:
  - ../lr-qaoa/lrqaoa_io.py
  - ../lr-qaoa-fc/fc_partition.py
  - ../lr-qaoa-fc/worker_fc_loom.py
  - ../lr-qaoa-fc/fc_verify.py (invoked only inside a clean D0 subprocess)

Stages:
  - D0: 15Q Deep-Circuit Anti-Cheating Verification (p in {3,5,7,10,15,20,30,50})
  - D1: Fast Depth-Ladder Scout & Attribution Matrix (50Q, 56Q, 93Q) + Gate D1-G
        and automatic Branch D1-B (Delta in {0.15, 0.10}) on aliasing/non-monotonicity
  - D2: High-VRAM Wide-Patch Frontier (56Q 2x28Q, 93Q 29-29-29-5Q, 30-30-30-2Q, 3x31Q on 80 GiB)
  - D3: Deep-Circuit Sanity Controls (56Q 5-anchor at p=15, 20Q QrackBridge p=3,7,15,
        and deep -gamma negative controls on 56Q 4x14Q & 93Q 6x16Q at p=50)
  - D5: Ultra-Deep Probe (p in {75,100,150,200} on 56Q 3x19Q, 93Q 4x23Q, 50Q 2x25Q)
  - D4: Parquet consolidation, decoupled/loom power-law fits + alpha_unit regression, and Figures D1-D3
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

DEEP_DIR = Path(__file__).resolve().parent
FC_MODULAR_DIR = DEEP_DIR.parent / "lr-qaoa-fc"
NATIVE_LRQAOA_DIR = DEEP_DIR.parent / "lr-qaoa"
DEFAULT_OUTPUT_DIR = DEEP_DIR / "outputs"
DEFAULT_JSONL_PATH = DEFAULT_OUTPUT_DIR / "telemetry_fc_depth_frontier.jsonl"
DEFAULT_PARQUET_PATH = DEFAULT_OUTPUT_DIR / "telemetry_fc_depth_frontier.parquet"
DEFAULT_D0_JSON = DEFAULT_OUTPUT_DIR / "stage_d0_gates_15q_deep.json"
DEFAULT_D1_GATE_JSON = DEFAULT_OUTPUT_DIR / "stage_d1_gate_decision.json"
DEFAULT_D3_JSON = DEFAULT_OUTPUT_DIR / "stage_d3_controls.json"
DEFAULT_D5_JSON = DEFAULT_OUTPUT_DIR / "stage_d5_ultra_deep.json"

for _p in (str(DEEP_DIR), str(FC_MODULAR_DIR), str(NATIVE_LRQAOA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fc_partition as _fp  # noqa: E402
import lrqaoa_io as _io  # noqa: E402
import worker_fc_loom as _wk  # noqa: E402

# Stage depth ladders (Plan Pages 1-4 + post-2800b26 Stage D5 ultra-deep probe).
D0_DEPTHS_FULL: list[int] = [3, 5, 7, 10, 15, 20, 30, 50]
D0_DEPTHS_SMOKE: list[int] = [3, 5, 7]
D1_DEPTHS_FULL: list[int] = [3, 5, 7, 10, 15, 20, 30, 50]
D1_DEPTHS_50Q: list[int] = [3, 4, 5, 10, 15, 20, 30, 50]
D1_SC_DEPTHS: list[int] = [10, 20, 30, 50]
D1_SEQ_DEPTHS: list[int] = [15, 50]
D5_ULTRA_DEPTHS: list[int] = [75, 100, 150, 200]
BRANCH_D1B_DELTAS: tuple[float, ...] = (0.15, 0.10)
BRANCH_D1B_DEPTHS: list[int] = [15, 20, 30, 50]

# Extended upstream QPU references including 50Q H2-1 (missing from fc_partition.py).
# nq -> (backend, filename, default_delta, shots, best_p, best_r, r_eff, r_rand_3sigma)
DEEP_QPU_SPECS: dict[int, tuple[str, str, float, int, int, float, float, float]] = {
    15: ("H1-1E", "15_FC.npy", 0.63, 1000, 15, 0.940874, 0.796977, 0.708771),
    50: ("H2-1", "50_FC.npy", 0.20, 50, 4, 0.848987, 0.170034, 0.818049),
    56: ("H2-1", "56_FC.npy", 0.20, 8, 3, 0.871825, 0.079345, 0.860779),
    93: ("quantinuum_helios_1", "93_FC.npy", 0.20, 10, 3, 0.874727, 0.048634, 0.868323),
}
_DEEP_QPU_CACHE: dict[tuple[int, str], dict[str, Any]] = {}

# Deduplication and --resume keys. Includes stage, anchor, and t_max so D3's
# 5-anchor sweep and distinct SC iteration caps never collide.
DEEP_DEDUP_KEYS: tuple[str, ...] = (
    "stage",
    "mode",
    "gpu_mode",
    "nq",
    "anchor",
    "p",
    "delta",
    "partition_method",
    "n_patches",
    "patch_sizes",
    "bridge_bonds",
    "lambda_loom",
    "gamma_sign",
    "t_max",
)

# Phase-aliasing thresholds (Plan Page 2).
HIGH_FIELD_RAD: float = math.pi / 2.0
ALIASING_RISK_RAD: float = math.pi
MODE_STABILITY_TOL: float = 2e-3
MONOTONIC_DROP_TOL: float = 1e-4


def _resolve_graph_meta(
    nq: int,
    dataset_dir: Path | str | None,
    cache: dict[int, tuple[Any, str, float, int, float]],
) -> tuple[Any, str, float, int, float]:
    n_int = int(nq)
    if n_int in cache:
        return cache[n_int]
    G, opt_str, max_cut = _fp.load_fc_problem(n_int, dataset_dir=dataset_dir, clone_if_missing=False)
    default_anchor = int(_fp.select_anchor(G))
    w_max = max((abs(float(d.get("weight", 1.0))) for _, _, d in G.edges(data=True)), default=1.0)
    if w_max <= 0.0:
        w_max = 1.0
    cache[n_int] = (G, opt_str, float(max_cut), default_anchor, float(w_max))
    return cache[n_int]


def get_deep_qpu_reference(
    nq: int,
    dataset_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return shot-matched QPU reference stats for 15Q, 50Q, 56Q, or 93Q FC."""
    n_int = int(nq)
    spec = DEEP_QPU_SPECS.get(n_int)
    if spec is None:
        return None
    backend, filename, default_delta, fb_shots, fb_best_p, fb_r, fb_reff, fb_thr = spec
    root = _fp.resolve_fc_dataset_dir(dataset_dir, clone_if_missing=False)
    cache_key = (n_int, str(root))
    if cache_key in _DEEP_QPU_CACHE:
        return dict(_DEEP_QPU_CACHE[cache_key])

    ref: dict[str, Any] | None = None
    try:
        qpu = _io.load_qpu_curve(backend, filename, delta=default_delta, dataset_dir=root)
        rand = qpu.get("random")
        if isinstance(rand, dict) and "threshold" in rand and qpu.get("r_eff") is not None:
            ref = {
                "backend": str(backend),
                "nq": n_int,
                "qpu_shots": int(qpu["shots"]),
                "qpu_best_p": int(qpu["best_p"]),
                "qpu_r": float(qpu["best_r"]),
                "qpu_r_eff": float(qpu["r_eff"]),
                "qpu_r_rand_3sigma": float(rand["threshold"]),
            }
    except (FileNotFoundError, OSError, KeyError, ValueError):
        ref = None

    if ref is None:
        ref = {
            "backend": str(backend),
            "nq": n_int,
            "qpu_shots": int(fb_shots),
            "qpu_best_p": int(fb_best_p),
            "qpu_r": float(fb_r),
            "qpu_r_eff": float(fb_reff),
            "qpu_r_rand_3sigma": float(fb_thr),
        }

    _DEEP_QPU_CACHE[cache_key] = dict(ref)
    return dict(ref)


def compute_seam_aliasing_metrics(
    layer_max_abs_h: Sequence[float] | None,
    p: int,
    delta: float,
    w_max: float = 2.0,
) -> dict[str, Any]:
    """Compute per-layer and peak seam phase rotation theta_seam^(k).

    Plan Page 2 definition:
        theta_seam^max = max_{0 <= k < p} |2 * gamma_k * max_i |h_i^(k)| / w_max|
        where gamma_k = ((k + 1) / p) * delta.

    Flags:
      - theta_seam_max >= pi   -> aliasing_flag = "aliasing-risk"
      - theta_seam_max >  pi/2 -> aliasing_flag = "high-field"
      - otherwise              -> aliasing_flag = "nominal"
    """
    p_int = max(1, int(p))
    denom = float(w_max) if float(w_max) > 0.0 else 1.0
    h_vals = list(layer_max_abs_h) if layer_max_abs_h is not None else []
    n_layers = min(p_int, len(h_vals))

    thetas: list[float] = []
    for k in range(n_layers):
        gamma_k = ((float(k) + 1.0) / float(p_int)) * float(delta)
        theta_k = abs(2.0 * gamma_k * abs(float(h_vals[k])) / denom)
        thetas.append(round(theta_k, 8))

    if thetas:
        peak_val = max(thetas)
        peak_layer = int(thetas.index(peak_val))
    else:
        peak_val = 0.0
        peak_layer = -1

    if peak_val >= ALIASING_RISK_RAD:
        flag = "aliasing-risk"
        high_field = True
        aliasing_risk = True
    elif peak_val > HIGH_FIELD_RAD:
        flag = "high-field"
        high_field = True
        aliasing_risk = False
    else:
        flag = "nominal"
        high_field = False
        aliasing_risk = False

    return {
        "w_max": float(denom),
        "theta_seam_by_layer": thetas,
        "theta_seam_max": round(float(peak_val), 8),
        "theta_seam_peak_layer": int(peak_layer),
        "aliasing_flag": flag,
        "high_field": bool(high_field),
        "aliasing_risk": bool(aliasing_risk),
    }


def make_geometry_label(
    n_patches: int | None,
    max_patch_qb: int | None = None,
    patch_sizes: Sequence[int] | None = None,
) -> str:
    """Return canonical geometry label such as '4x14Q', '2x28Q', or '29-29-29-5Q'."""
    if n_patches is None or int(n_patches) <= 0:
        return "exact"
    ps = [int(x) for x in patch_sizes] if patch_sizes else None
    if ps and len(ps) > 1 and (min(ps) + 1 < max(ps)):
        return "-".join(str(x) for x in ps) + "Q"
    if ps:
        return f"{len(ps)}x{max(ps)}Q"
    qb = int(max_patch_qb) if max_patch_qb is not None else 0
    return f"{int(n_patches)}x{qb}Q" if qb > 0 else f"{int(n_patches)}p"


def enrich_record(
    rec: Mapping[str, Any],
    stage: str,
    geometry_label: str,
    t_max: int | None,
    w_max: float = 2.0,
    dataset_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Attach stage metadata, shot-matched QPU r_eff, regime tags, and aliasing metrics."""
    out = dict(rec)
    out["stage"] = str(stage)
    out["geometry_label"] = str(geometry_label)
    mode = str(out.get("mode", ""))
    if t_max is None:
        out["t_max"] = 1 if mode == "fc_loom_fwd" else 8
    else:
        out["t_max"] = int(t_max)

    nq = out.get("nq")
    p = out.get("p")
    delta = out.get("delta")

    if nq is not None and p is not None:
        nq_i = int(nq)
        p_i = int(p)
        out["is_depth_matched_p3"] = bool(p_i == 3)
        if p_i == 3 or (nq_i == 50 and p_i == 4) or (nq_i == 15 and p_i == 15):
            out["comparison_regime"] = "depth_matched"
        else:
            out["comparison_regime"] = "best_depth_frontier"

    if out.get("status") == "ok" and nq is not None:
        ref = get_deep_qpu_reference(int(nq), dataset_dir=dataset_dir)
        if ref is not None:
            thr = float(ref["qpu_r_rand_3sigma"])
            out["qpu_ref_backend"] = ref["backend"]
            out["qpu_ref_shots"] = int(ref["qpu_shots"])
            out["qpu_ref_best_p"] = int(ref["qpu_best_p"])
            out["qpu_ref_r"] = round(float(ref["qpu_r"]), 6)
            out["qpu_ref_r_eff"] = round(float(ref["qpu_r_eff"]), 6)
            out["qpu_ref_r_rand_3sigma"] = round(thr, 6)
            if out.get("r_shots") is not None:
                out["r_eff_matched_qpu_shots"] = _io.compute_r_eff(float(out["r_shots"]), thr)
            if out.get("r_factorized") is not None:
                out["r_eff_fac_matched_qpu_shots"] = _io.compute_r_eff(float(out["r_factorized"]), thr)

    if p is not None and delta is not None:
        alias = compute_seam_aliasing_metrics(
            layer_max_abs_h=out.get("layer_max_abs_h"),
            p=int(p),
            delta=float(delta),
            w_max=float(w_max),
        )
        out.update(alias)

    out.setdefault("timestamp_utc", dt.datetime.now(dt.timezone.utc).isoformat())
    return out


def _deep_dedup_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    vals: list[Any] = []
    for k in DEEP_DEDUP_KEYS:
        v = row.get(k)
        if isinstance(v, str) and k == "patch_sizes":
            try:
                parsed = json.loads(v)
                if isinstance(parsed, list):
                    v = parsed
            except (ValueError, TypeError):
                pass
        if isinstance(v, float):
            if math.isnan(v):
                vals.append(None)
            else:
                vals.append(round(v, 8))
        elif isinstance(v, (list, tuple)):
            vals.append(tuple(int(x) for x in v))
        else:
            vals.append(v)
    return tuple(vals)


def deduplicate_deep_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate deep-frontier rows using DEEP_DEDUP_KEYS, preferring latest ok."""
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        rec = dict(row)
        key = _deep_dedup_key(rec)
        prev = by_key.get(key)
        if prev is None:
            by_key[key] = rec
            continue
        if rec.get("status") == "ok" or prev.get("status") != "ok":
            by_key[key] = rec
    out = list(by_key.values())
    out.sort(
        key=lambda r: (
            str(r.get("stage", "")),
            str(r.get("mode", "")),
            int(r.get("nq", 0) or 0),
            int(r.get("n_patches", 0) or 0),
            str(r.get("geometry_label", "")),
            int(r.get("p", 0) or 0),
            float(r.get("delta", 0.0) or 0.0),
            float(r.get("lambda_loom", 1.0) or 0.0),
            int(r.get("anchor", -1) if r.get("anchor") is not None else -1),
            int(r.get("bridge_bonds", 0) or 0),
            int(r.get("t_max", 0) or 0),
        )
    )
    return out


def consolidate_deep_parquet(
    jsonl_path: Path | str = DEFAULT_JSONL_PATH,
    parquet_path: Path | str = DEFAULT_PARQUET_PATH,
    deduplicate: bool = True,
) -> tuple[Path, int, int]:
    """Consolidate deep-frontier JSONL into deduplicated Parquet."""
    import pandas as pd  # noqa: PLC0415

    raw_rows = _io.load_jsonl(jsonl_path)
    rows = deduplicate_deep_rows(raw_rows) if deduplicate else [dict(r) for r in raw_rows]
    out = Path(parquet_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame().to_parquet(out, index=False)
        return out, len(raw_rows), 0

    norm_rows: list[dict[str, Any]] = []
    for r in rows:
        nr: dict[str, Any] = {}
        for k, v in r.items():
            if isinstance(v, (list, dict)):
                nr[k] = json.dumps(v)
            else:
                nr[k] = v
        norm_rows.append(nr)
    pd.DataFrame(norm_rows).to_parquet(out, index=False)
    return out, len(raw_rows), len(rows)


def canonical_task_key(
    task_spec: Mapping[str, Any],
    dataset_dir: Path | str | None,
    graph_cache: dict[int, tuple[Any, str, float, int, float]],
) -> tuple[Any, ...]:
    """Compute canonical DEEP_DEDUP_KEYS tuple matching completed JSONL records."""
    nq = int(task_spec["nq"])
    _G, _opt, _mc, default_anchor, _w_max = _resolve_graph_meta(nq, dataset_dir, graph_cache)
    mode = str(task_spec.get("mode", "fc_loom_fwd"))
    n_patches = int(task_spec.get("n_patches", 1))
    raw_ps = task_spec.get("patch_sizes")
    if raw_ps:
        patch_sizes = [int(x) for x in raw_ps]
    else:
        patch_sizes = _fp.balanced_patch_sizes(nq - 1, n_patches)
    anchor_val = int(task_spec["anchor"]) if task_spec.get("anchor") is not None else default_anchor
    delta_val = (
        float(task_spec["delta"])
        if task_spec.get("delta") is not None
        else float(_io.default_paper_delta("FC", nq))
    )
    t_max_val = int(task_spec.get("t_max", 1 if mode == "fc_loom_fwd" else 8))
    bridge_val = int(task_spec.get("bridge_bonds", 0)) if mode == "fc_loom_bridge" else 0
    pseudo = {
        "stage": str(task_spec.get("stage", "")),
        "mode": mode,
        "gpu_mode": str(task_spec.get("gpu_mode", "single")),
        "nq": nq,
        "anchor": anchor_val,
        "p": int(task_spec["p"]),
        "delta": delta_val,
        "partition_method": str(task_spec.get("partition_method", "max_weight_kl")),
        "n_patches": n_patches,
        "patch_sizes": patch_sizes,
        "bridge_bonds": bridge_val,
        "lambda_loom": float(task_spec.get("lambda_loom", 1.0)),
        "gamma_sign": float(task_spec.get("gamma_sign", 1.0)),
        "t_max": t_max_val,
    }
    return _deep_dedup_key(pseudo)


def _format_deep_label(spec: Mapping[str, Any]) -> str:
    stage = str(spec.get("stage", "D"))
    mode = str(spec.get("mode", "fc_loom_fwd"))
    m_tag = {"fc_loom_fwd": "fwd", "fc_loom_sc": "sc", "fc_loom_bridge": "br"}.get(mode, mode)
    geom = str(spec.get("geometry_label", ""))
    nq = int(spec.get("nq", 0))
    p = int(spec.get("p", 0))
    d = float(spec.get("delta", 0.0))
    lam = float(spec.get("lambda_loom", 1.0))
    parts = [f"{stage}:{m_tag}({nq}Q,{geom},p={p},d={d:.2f}"]
    if abs(lam - 1.0) > 1e-9:
        parts.append(f",lam={lam:.0f}")
    if spec.get("partition_method") == "sequential":
        parts.append(",seq")
    if spec.get("anchor") is not None:
        parts.append(f",anc={int(spec['anchor'])}")
    if mode == "fc_loom_bridge":
        parts.append(f",B={int(spec.get('bridge_bonds', 0))}")
    if mode == "fc_loom_sc":
        parts.append(f",T={int(spec.get('t_max', 8))}")
    return "".join(parts) + ")"


def _estimate_patch_sv_bounds_gib(
    nq: int,
    n_patches: int,
    max_patch_qb: int | None = None,
    patch_sizes: Sequence[int] | None = None,
) -> tuple[float, float, int]:
    """Return ``(sum_sv_gib, max_patch_sv_gib, max_patch_qb)`` in FP32."""
    if patch_sizes:
        sizes = [int(x) for x in patch_sizes]
    else:
        sizes = _fp.balanced_patch_sizes(max(1, int(nq) - 1), max(1, int(n_patches)))
        if max_patch_qb is not None and int(max_patch_qb) > 0:
            cap = int(max_patch_qb)
            sizes = [min(sz, cap) for sz in sizes]
    bytes_list = [(1 << sz) * 8 for sz in sizes]
    return (
        float(sum(bytes_list)) / (1024.0 ** 3),
        float(max(bytes_list)) / (1024.0 ** 3),
        int(max(sizes)),
    )


def run_deep_batch(
    task_specs: Sequence[dict[str, Any]],
    out_jsonl: Path | str,
    dataset_dir: Path | str | None = None,
    resume: bool = False,
    workers: int = 0,
    max_gpu_in_flight: int = 0,
    vram_gib: float | None = None,
    heartbeat_s: float = 15.0,
    timeout_s: float = 3600.0,
    progress_label: str = "Deep-FC",
) -> list[dict[str, Any]]:
    """Run deep-frontier task specs via VRAM-gated streaming subprocess pool."""
    if not task_specs:
        return []

    graph_cache: dict[int, tuple[Any, str, float, int, float]] = {}
    existing_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    if resume and Path(out_jsonl).exists():
        for row in _io.load_jsonl(out_jsonl):
            if row.get("status") == "ok":
                existing_by_key[_deep_dedup_key(row)] = dict(row)

    cpu_cores = max(1, os.cpu_count() or 1)
    if int(workers) > 0:
        n_workers = max(1, min(int(workers), len(task_specs)))
    else:
        n_workers = max(1, min(len(task_specs), 12, cpu_cores - 1 if cpu_cores >= 4 else cpu_cores))

    det_gpus, det_vram = _wk.probe_gpu_vram_gib()
    eff_vram = float(vram_gib) if vram_gib is not None else det_vram
    has_gpu = det_gpus > 0 or (vram_gib is not None and float(vram_gib) > 0.0)
    vram_budget = (0.80 * eff_vram) if (has_gpu and eff_vram is not None and eff_vram > 0.0) else float("inf")

    any_multi = any(str(s.get("gpu_mode", "single")).lower() == "multi" for s in task_specs)
    if int(max_gpu_in_flight) > 0:
        gpu_cap = max(1, min(n_workers, int(max_gpu_in_flight)))
    elif has_gpu:
        gpu_cap = 1 if any_multi else max(1, min(n_workers, max(1, det_gpus)))
    else:
        gpu_cap = 0

    results_by_idx: dict[int, dict[str, Any]] = {}
    queue: list[dict[str, Any]] = []
    skipped_resume = 0
    skipped_vram = 0
    n_gpu_tasks = 0

    for idx, spec in enumerate(task_specs):
        nq = int(spec["nq"])
        _G, _opt, _mc, _def_anc, w_max = _resolve_graph_meta(nq, dataset_dir, graph_cache)
        key = canonical_task_key(spec, dataset_dir, graph_cache)
        if resume and key in existing_by_key:
            results_by_idx[idx] = existing_by_key[key]
            skipped_resume += 1
            continue

        gmode = str(spec.get("gpu_mode", "single")).lower()
        mode = str(spec.get("mode", "fc_loom_fwd"))
        auto_cpu = bool(spec.get("auto_cpu", True))
        sum_sv_gib, max_patch_sv_gib, eff_max_qb = _estimate_patch_sv_bounds_gib(
            nq=nq,
            n_patches=int(spec.get("n_patches", 1)),
            max_patch_qb=spec.get("max_patch_qb"),
            patch_sizes=spec.get("patch_sizes"),
        )
        uses_gpu = bool(gmode != "cpu" and has_gpu and not (auto_cpu and eff_max_qb <= 16))
        req_vram = max_patch_sv_gib if (gmode == "multi" and mode != "fc_loom_bridge") else sum_sv_gib

        if uses_gpu and req_vram > vram_budget:
            rec = {
                "mode": mode,
                "gpu_mode": gmode,
                "nq": nq,
                "p": int(spec["p"]),
                "delta": float(spec.get("delta", _io.default_paper_delta("FC", nq))),
                "partition_method": str(spec.get("partition_method", "max_weight_kl")),
                "n_patches": int(spec.get("n_patches", 1)),
                "patch_sizes": list(spec["patch_sizes"]) if spec.get("patch_sizes") else None,
                "bridge_bonds": int(spec.get("bridge_bonds", 0)),
                "lambda_loom": float(spec.get("lambda_loom", 1.0)),
                "gamma_sign": float(spec.get("gamma_sign", 1.0)),
                "anchor": spec.get("anchor"),
                "status": "skipped_vram",
                "est_sv_gib": round(sum_sv_gib, 3),
                "req_vram_gib": round(req_vram, 3),
                "avail_vram_gib": round(float(eff_vram), 3) if eff_vram is not None else None,
            }
            rec = enrich_record(
                rec,
                stage=str(spec.get("stage", "")),
                geometry_label=str(spec.get("geometry_label", "")),
                t_max=spec.get("t_max"),
                w_max=w_max,
                dataset_dir=dataset_dir,
            )
            _wk.append_fc_telemetry(out_jsonl, rec)
            results_by_idx[idx] = rec
            skipped_vram += 1
            print(
                f"[{progress_label}] [skip_vram] {_format_deep_label(spec)} "
                f"req={req_vram:.2f} GiB > 0.80*{eff_vram:.2f} GiB",
                flush=True,
            )
            continue

        if uses_gpu:
            n_gpu_tasks += 1
        is_sc = 1 if mode == "fc_loom_sc" else 0
        if uses_gpu:
            sort_key = (0, float(req_vram), float(nq * int(spec["p"])), float(is_sc))
        else:
            sort_key = (1, -float(nq * int(spec["p"])), -float(is_sc), 0.0)
        queue.append(
            {
                "order_idx": idx,
                "spec": dict(spec),
                "uses_gpu": uses_gpu,
                "req_vram": req_vram,
                "w_max": w_max,
                "sort_key": sort_key,
            }
        )

    queue.sort(key=lambda item: item["sort_key"])
    v_note = f"{eff_vram:.1f} GiB" if eff_vram is not None else "n/a"
    print(
        f"[{progress_label}] Dispatching {len(queue)}/{len(task_specs)} task(s) "
        f"(resume_skipped={skipped_resume}, vram_skipped={skipped_vram}, "
        f"workers={n_workers}, gpu_cap={gpu_cap}, gpu_tasks={n_gpu_tasks}, vram={v_note})",
        flush=True,
    )
    if not queue:
        return [results_by_idx[i] for i in range(len(task_specs))]

    def _submit_one(
        pool: concurrent.futures.ThreadPoolExecutor,
        item: dict[str, Any],
    ) -> concurrent.futures.Future[dict[str, Any]]:
        s = item["spec"]
        mode = str(s.get("mode", "fc_loom_fwd"))
        t_max_arg = int(s.get("t_max", 8))
        return pool.submit(
            _wk.dispatch_fc_run,
            nq=int(s["nq"]),
            p=int(s["p"]),
            mode=mode,
            gpu_mode=str(s.get("gpu_mode", "single")),
            delta=float(s["delta"]) if s.get("delta") is not None else None,
            n_patches=int(s.get("n_patches", 3)),
            max_patch_qb=int(s["max_patch_qb"]) if s.get("max_patch_qb") is not None else None,
            partition_method=str(s.get("partition_method", "max_weight_kl")),
            bridge_bonds=int(s.get("bridge_bonds", 0)),
            max_bonds=int(s.get("max_bonds", 6)),
            base_mode=str(s.get("base_mode", "fc_loom_fwd")),
            lambda_loom=float(s.get("lambda_loom", 1.0)),
            gamma_sign=float(s.get("gamma_sign", 1.0)),
            shots=int(s.get("shots", 1000)),
            alpha=float(s.get("alpha", 0.7)),
            t_max=t_max_arg,
            tol=float(s.get("tol", 1e-4)),
            seed=int(s.get("seed", 42)),
            anchor=int(s["anchor"]) if s.get("anchor") is not None else None,
            patch_sizes=s.get("patch_sizes"),
            auto_cpu=bool(s.get("auto_cpu", True)),
            dataset_dir=dataset_dir,
            out_jsonl=None,
            timeout_s=float(timeout_s),
        )

    in_flight: dict[concurrent.futures.Future[dict[str, Any]], dict[str, Any]] = {}
    gpu_in_flight = 0
    in_flight_vram = 0.0
    done_count = 0
    total_run = len(queue)
    t_start = time.perf_counter()
    sum_task_wall = 0.0
    hb_timeout = max(1.0, float(heartbeat_s))

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        while queue or in_flight:
            dispatched = True
            while queue and len(in_flight) < n_workers and dispatched:
                dispatched = False
                for q_idx, cand in enumerate(queue):
                    c_gpu = bool(cand["uses_gpu"])
                    c_vram = float(cand["req_vram"]) if c_gpu else 0.0
                    if c_gpu and gpu_cap > 0 and gpu_in_flight >= gpu_cap and len(in_flight) > 0:
                        continue
                    if c_gpu and (in_flight_vram + c_vram > vram_budget) and len(in_flight) > 0:
                        continue
                    item = queue.pop(q_idx)
                    fut = _submit_one(pool, item)
                    in_flight[fut] = item
                    if c_gpu:
                        gpu_in_flight += 1
                        in_flight_vram += c_vram
                    dispatched = True
                    break
            if not in_flight:
                break
            done, _ = concurrent.futures.wait(
                list(in_flight.keys()),
                timeout=hb_timeout,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                elapsed = time.perf_counter() - t_start
                active = [_format_deep_label(it["spec"]) for it in list(in_flight.values())[:3]]
                print(
                    f"[{progress_label}] heartbeat: {done_count}/{total_run} done, "
                    f"in_flight={len(in_flight)}, queued={len(queue)}, "
                    f"elapsed={elapsed:.1f}s, active={active}",
                    flush=True,
                )
                continue
            for fut in done:
                item = in_flight.pop(fut)
                if item["uses_gpu"]:
                    gpu_in_flight = max(0, gpu_in_flight - 1)
                    in_flight_vram = max(0.0, in_flight_vram - float(item["req_vram"]))
                raw_rec = fut.result()
                spec = item["spec"]
                rec = enrich_record(
                    raw_rec,
                    stage=str(spec.get("stage", "")),
                    geometry_label=str(spec.get("geometry_label", "")),
                    t_max=spec.get("t_max"),
                    w_max=float(item["w_max"]),
                    dataset_dir=dataset_dir,
                )
                _wk.append_fc_telemetry(out_jsonl, rec)
                results_by_idx[int(item["order_idx"])] = rec
                sum_task_wall += float(rec.get("wall_time_s") or 0.0)
                done_count += 1
                elapsed = time.perf_counter() - t_start
                rf = rec.get("r_factorized")
                rf_s = f"{float(rf):.4f}" if rf is not None else "n/a"
                th = rec.get("theta_seam_max")
                th_s = f"{float(th):.3f}" if th is not None else "n/a"
                flag = rec.get("aliasing_flag", "")
                print(
                    f"[{progress_label}] {done_count}/{total_run} ({100.0 * done_count / total_run:5.1f}%) "
                    f"elapsed={elapsed:.1f}s {_format_deep_label(spec)} "
                    f"status={rec.get('status')} r_fac={rf_s} theta={th_s}({flag}) "
                    f"t={rec.get('wall_time_s')}s",
                    flush=True,
                )

    batch_wall = time.perf_counter() - t_start
    speedup = sum_task_wall / max(batch_wall, 1e-9)
    print(
        f"[{progress_label}] Done: {total_run} run, batch_wall={batch_wall:.2f}s, "
        f"sum_task_wall={sum_task_wall:.2f}s, parallel_speedup={speedup:.2f}x",
        flush=True,
    )
    return [results_by_idx[i] for i in range(len(task_specs))]


def evaluate_gate_d1g(
    d1_rows: Sequence[Mapping[str, Any]],
    force_branch_d1b: bool = False,
) -> dict[str, Any]:
    """Evaluate Decision Gate D1-G on Stage D1 scout results.

    Triggers Branch D1-B if any of the following holds:
      1. r_fac(p) drops by more than MONOTONIC_DROP_TOL across increasing p.
      2. Peak seam phase angle theta_seam_max >= pi (aliasing-risk).
      3. Paired |r_fac(sc) - r_fac(fwd)| >= MODE_STABILITY_TOL (2e-3).
    """
    ok_rows = [
        r for r in d1_rows
        if r.get("status") == "ok"
        and r.get("partition_method", "max_weight_kl") == "max_weight_kl"
        and abs(float(r.get("lambda_loom", 1.0)) - 1.0) < 1e-9
        and abs(float(r.get("delta", 0.20)) - 0.20) < 1e-6
    ]
    fwd_rows = [r for r in ok_rows if r.get("mode") == "fc_loom_fwd"]
    sc_rows = [r for r in ok_rows if r.get("mode") == "fc_loom_sc"]

    # Group fwd by (nq, geometry_label).
    curves: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for r in fwd_rows:
        key = (int(r["nq"]), str(r.get("geometry_label", "")))
        curves.setdefault(key, []).append(r)

    monotonic_all = True
    non_monotonic_geoms: list[dict[str, Any]] = []
    p_opt_by_geom: dict[str, int] = {}
    p_cap_by_nq: dict[int, int] = {}

    for (nq, geom), grp in sorted(curves.items()):
        grp_s = sorted(grp, key=lambda x: int(x["p"]))
        ps = [int(x["p"]) for x in grp_s]
        rs = [float(x["r_factorized"]) for x in grp_s if x.get("r_factorized") is not None]
        if len(rs) != len(ps) or not ps:
            continue
        best_idx = int(np.argmax(rs))
        p_opt = ps[best_idx]
        p_opt_by_geom[f"{nq}Q_{geom}"] = p_opt
        # Prefer largest scout partition per width for Stage D2 p_opt cap.
        p_cap_by_nq[nq] = min(p_cap_by_nq.get(nq, p_opt), p_opt)
        for i in range(len(rs) - 1):
            if rs[i + 1] < rs[i] - MONOTONIC_DROP_TOL:
                monotonic_all = False
                non_monotonic_geoms.append(
                    {
                        "nq": nq,
                        "geometry_label": geom,
                        "drop_from_p": ps[i],
                        "drop_to_p": ps[i + 1],
                        "delta_r": round(rs[i + 1] - rs[i], 6),
                        "p_opt": p_opt,
                    }
                )
                break

    max_theta = 0.0
    aliasing_rows: list[dict[str, Any]] = []
    high_field_rows: list[dict[str, Any]] = []
    for r in fwd_rows:
        th = float(r.get("theta_seam_max", 0.0) or 0.0)
        if th > max_theta:
            max_theta = th
        if th >= ALIASING_RISK_RAD:
            aliasing_rows.append(
                {
                    "nq": int(r["nq"]),
                    "geometry_label": str(r.get("geometry_label", "")),
                    "p": int(r["p"]),
                    "theta_seam_max": round(th, 6),
                }
            )
        elif th > HIGH_FIELD_RAD:
            high_field_rows.append(
                {
                    "nq": int(r["nq"]),
                    "geometry_label": str(r.get("geometry_label", "")),
                    "p": int(r["p"]),
                    "theta_seam_max": round(th, 6),
                }
            )
    no_aliasing = len(aliasing_rows) == 0

    # Compare paired Mode 1 (fwd) vs Mode 2 (sc).
    fwd_lookup: dict[tuple[int, str, int], float] = {
        (int(r["nq"]), str(r.get("geometry_label", "")), int(r["p"])): float(r["r_factorized"])
        for r in fwd_rows
        if r.get("r_factorized") is not None
    }
    max_sc_fwd_diff = 0.0
    sc_fwd_diffs: list[dict[str, Any]] = []
    for r in sc_rows:
        k = (int(r["nq"]), str(r.get("geometry_label", "")), int(r["p"]))
        if k not in fwd_lookup or r.get("r_factorized") is None:
            continue
        diff = abs(float(r["r_factorized"]) - fwd_lookup[k])
        if diff > max_sc_fwd_diff:
            max_sc_fwd_diff = diff
        sc_fwd_diffs.append(
            {
                "nq": k[0],
                "geometry_label": k[1],
                "p": k[2],
                "r_fac_fwd": round(fwd_lookup[k], 6),
                "r_fac_sc": round(float(r["r_factorized"]), 6),
                "abs_diff": round(diff, 6),
            }
        )
    modes_stable = max_sc_fwd_diff < MODE_STABILITY_TOL

    trigger_reasons: list[str] = []
    if not monotonic_all:
        trigger_reasons.append("non_monotonic_r_fac")
    if not no_aliasing:
        trigger_reasons.append("theta_seam_max_ge_pi")
    if not modes_stable:
        trigger_reasons.append("sc_vs_fwd_diff_ge_2e-3")
    if force_branch_d1b:
        trigger_reasons.append("forced_by_cli")

    trigger_d1b = len(trigger_reasons) > 0
    return {
        "gate_d1g_pass": bool(not trigger_d1b),
        "trigger_branch_d1b": bool(trigger_d1b),
        "trigger_reasons": trigger_reasons,
        "monotonic_all": bool(monotonic_all),
        "non_monotonic_geoms": non_monotonic_geoms,
        "max_theta_seam_max": round(float(max_theta), 6),
        "no_aliasing": bool(no_aliasing),
        "aliasing_risk_count": len(aliasing_rows),
        "aliasing_risk_points": aliasing_rows,
        "high_field_count": len(high_field_rows),
        "max_sc_fwd_abs_diff": round(float(max_sc_fwd_diff), 6),
        "modes_stable": bool(modes_stable),
        "sc_fwd_pairs": sc_fwd_diffs,
        "p_opt_by_geom": p_opt_by_geom,
        "stage_d2_p_cap_by_nq": {str(k): int(v) for k, v in sorted(p_cap_by_nq.items())},
        "thresholds": {
            "high_field_rad": round(HIGH_FIELD_RAD, 6),
            "aliasing_risk_rad": round(ALIASING_RISK_RAD, 6),
            "mode_stability_tol": MODE_STABILITY_TOL,
            "monotonic_drop_tol": MONOTONIC_DROP_TOL,
        },
    }


def _print_stage_d0_report(res: Mapping[str, Any]) -> None:
    print("\n=== Stage D0: 15Q Deep-Circuit Verification (Delta=0.63) ===")
    print(f"  {'p':>3s}  {'r_exact':>9s}  {'target':>9s}  {'diff':>9s}  {'r_shots':>9s}")
    for r in res.get("exact_baseline", []):
        tgt = r.get("target_r_exact")
        tgt_s = f"{float(tgt):9.5f}" if tgt is not None else f"{'n/a':>9s}"
        diff_s = f"{float(r['abs_diff_vs_target']):9.5f}" if tgt is not None else f"{'n/a':>9s}"
        print(
            f"  {int(r['p']):3d}  {float(r['r_exact']):9.5f}  {tgt_s}  "
            f"{diff_s}  {float(r['r_shots']):9.5f}"
        )

    ga = res.get("gate_a", [])
    h4 = res.get("h4_anchor_decay", {})
    print(
        f"\nGate A (Anchor Perturbation K=1): pass={res.get('gate_a_pass')} "
        f"(monotonic={res.get('gate_a_monotonic')}, bounded={res.get('gate_a_bounded')}, "
        f"h4_decays={h4.get('decays')})"
    )
    for r in ga:
        print(
            f"  p={int(r['p']):2d}: r_15Q={float(r['r_exact_15q']):.5f}  "
            f"r_K1={float(r['r_k1_exact']):.5f}  delta_r_anchor={float(r['delta_r_anchor']):+.5f}"
        )

    gb_rows = res.get("gate_b", {}).get("rows", [])
    max_b_reff = max((float(r["r_eff"]) for r in gb_rows), default=0.0)
    max_b_rfac = max((float(r["r_eff_factorized"]) for r in gb_rows), default=0.0)
    print(
        f"\nGate B (Sign-Flip -gamma): pass={res.get('gate_b', {}).get('pass')} "
        f"(max_r_eff_shots={max_b_reff:+.5f}, max_r_eff_fac={max_b_rfac:+.5f})"
    )
    gc = res.get("gate_c", {})
    print(
        f"Gate C (No-Overshoot Audit): pass={gc.get('pass')} "
        f"(M1=[{gc.get('mode1_classification')}], M2=[{gc.get('mode2_classification')}])"
    )
    gd = res.get("gate_d", {})
    print(
        f"Gate D (Hard-Cut Ablation): pass={gd.get('pass')} "
        f"(mean_loom_lift={float(gd.get('mean_loom_lift', 0.0)):+.5f}, "
        f"mean_kl_vs_seq={float(gd.get('mean_kl_vs_seq', 0.0)):+.5f})"
    )
    print(f"OVERALL STAGE D0 RESULT: {'PASS' if res.get('all_gates_passed') else 'FAIL'}\n")


def run_stage_d0(
    depths: list[int],
    shots: int,
    dataset_dir: Path | str | None,
    out_json: Path,
    out_jsonl: Path,
    resume: bool = False,
) -> dict[str, Any]:
    """Run Stage D0 (15Q p=3->50) in an isolated subprocess without crashing on p>15."""
    if resume and out_json.exists():
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8"))
            prev_depths = [int(r["p"]) for r in prev.get("exact_baseline", [])]
            if prev.get("all_gates_passed") and prev_depths == [int(d) for d in depths] and int(prev.get("shots", -1)) == int(shots):
                print(f"[Stage D0] Resuming: reusing passing {out_json}", flush=True)
                _print_stage_d0_report(prev)
                return prev
        except (OSError, ValueError, KeyError):
            pass

    print(f"[Stage D0] Running 15Q deep gates at depths={depths}, shots={shots} (CPU subprocess)...", flush=True)
    ds_arg = str(dataset_dir) if dataset_dir is not None else None
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(FC_MODULAR_DIR)!r})\n"
        f"sys.path.insert(0, {str(NATIVE_LRQAOA_DIR)!r})\n"
        "from fc_verify import _execute_phase1_gates\n"
        f"res = _execute_phase1_gates({ds_arg!r}, {int(shots)}, {depths!r})\n"
        "print('__D0_JSON__' + json.dumps(res))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    res = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__D0_JSON__"):
            res = json.loads(line[len("__D0_JSON__") :])
            break
    if res is None:
        raise RuntimeError(
            f"Stage D0 subprocess failed (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    # Evaluate Hypothesis H4 (anchor shift decay) & asymptotic trend.
    ga = sorted(res.get("gate_a", []), key=lambda r: int(r["p"]))
    if len(ga) >= 2:
        dr_first = abs(float(ga[0]["delta_r_anchor"]))
        dr_last = abs(float(ga[-1]["delta_r_anchor"]))
        decays = dr_last < dr_first
    else:
        dr_first = dr_last = 0.0
        decays = True
    res["h4_anchor_decay"] = {
        "p_min": int(ga[0]["p"]) if ga else None,
        "p_max": int(ga[-1]["p"]) if ga else None,
        "abs_delta_r_p_min": round(dr_first, 6),
        "abs_delta_r_p_max": round(dr_last, 6),
        "decays": bool(decays),
    }

    graph_cache: dict[int, tuple[Any, str, float, int, float]] = {}
    _G15, _o15, _mc15, _anc15, w_max_15 = _resolve_graph_meta(15, dataset_dir, graph_cache)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Persist enriched D0 rows to telemetry JSONL.
    for row in res.get("exact_baseline", []):
        r_en = enrich_record(row, stage="D0", geometry_label="exact", t_max=1, w_max=w_max_15, dataset_dir=dataset_dir)
        _wk.append_fc_telemetry(out_jsonl, r_en)
    for bucket in ("gate_c", "gate_b", "gate_d"):
        for row in res.get(bucket, {}).get("rows", []):
            geom = make_geometry_label(row.get("n_patches"), patch_sizes=row.get("patch_sizes"))
            t_max_r = 1 if row.get("mode") == "fc_loom_fwd" else 8
            r_en = enrich_record(row, stage="D0", geometry_label=geom, t_max=t_max_r, w_max=w_max_15, dataset_dir=dataset_dir)
            _wk.append_fc_telemetry(out_jsonl, r_en)

    _print_stage_d0_report(res)
    return res


def build_stage_d1_specs(
    track: str,
    gpu_mode: str,
    shots: int,
) -> list[dict[str, Any]]:
    """Build Stage D1 fast depth-ladder scout & attribution task specs (Plan Page 3)."""
    specs: list[dict[str, Any]] = []
    if track == "smoke":
        # Fast CPU smoke suite (< 15s) exercising lam ablation, seq vs kl, and M1 vs M2.
        for p in (3, 5, 7):
            for lam in (0.0, 1.0):
                specs.append(
                    {
                        "stage": "D1",
                        "nq": 56,
                        "p": p,
                        "delta": 0.20,
                        "mode": "fc_loom_fwd",
                        "gpu_mode": "cpu",
                        "n_patches": 4,
                        "max_patch_qb": 14,
                        "geometry_label": "4x14Q",
                        "partition_method": "max_weight_kl",
                        "lambda_loom": lam,
                        "shots": shots,
                        "t_max": 1,
                    }
                )
        specs.append(
            {
                "stage": "D1",
                "nq": 56,
                "p": 7,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": "cpu",
                "n_patches": 4,
                "max_patch_qb": 14,
                "geometry_label": "4x14Q",
                "partition_method": "sequential",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
        )
        specs.append(
            {
                "stage": "D1",
                "nq": 56,
                "p": 7,
                "delta": 0.20,
                "mode": "fc_loom_sc",
                "gpu_mode": "cpu",
                "n_patches": 4,
                "max_patch_qb": 14,
                "geometry_label": "4x14Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 3,
            }
        )
        return specs

    # 1. 50Q 2x25Q (GPU flat): p in {3, 4, 5, 10, 15, 20, 30, 50}, fc_loom_fwd (lam=1)
    for p in D1_DEPTHS_50Q:
        specs.append(
            {
                "stage": "D1",
                "nq": 50,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 2,
                "max_patch_qb": 25,
                "geometry_label": "2x25Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
        )

    # 2. 56Q 4x14Q (CPU): fc_loom_fwd lam in {0, 1}; seq vs kl at p in {15, 50}
    for p in D1_DEPTHS_FULL:
        for lam in (0.0, 1.0):
            specs.append(
                {
                    "stage": "D1",
                    "nq": 56,
                    "p": p,
                    "delta": 0.20,
                    "mode": "fc_loom_fwd",
                    "gpu_mode": "cpu",
                    "n_patches": 4,
                    "max_patch_qb": 14,
                    "geometry_label": "4x14Q",
                    "partition_method": "max_weight_kl",
                    "lambda_loom": lam,
                    "shots": shots,
                    "t_max": 1,
                }
            )
    for p in D1_SEQ_DEPTHS:
        for lam in (0.0, 1.0):
            specs.append(
                {
                    "stage": "D1",
                    "nq": 56,
                    "p": p,
                    "delta": 0.20,
                    "mode": "fc_loom_fwd",
                    "gpu_mode": "cpu",
                    "n_patches": 4,
                    "max_patch_qb": 14,
                    "geometry_label": "4x14Q",
                    "partition_method": "sequential",
                    "lambda_loom": lam,
                    "shots": shots,
                    "t_max": 1,
                }
            )

    # 3. 56Q 3x19Q (GPU flat): fc_loom_fwd all p; fc_loom_sc (t_max=8) at p in {10,20,30,50}
    for p in D1_DEPTHS_FULL:
        specs.append(
            {
                "stage": "D1",
                "nq": 56,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 3,
                "max_patch_qb": 19,
                "geometry_label": "3x19Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
        )
    for p in D1_SC_DEPTHS:
        specs.append(
            {
                "stage": "D1",
                "nq": 56,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_sc",
                "gpu_mode": gpu_mode,
                "n_patches": 3,
                "max_patch_qb": 19,
                "geometry_label": "3x19Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 8,
            }
        )

    # 4. 93Q 6x16Q (CPU): fc_loom_fwd lam in {0, 1}
    for p in D1_DEPTHS_FULL:
        for lam in (0.0, 1.0):
            specs.append(
                {
                    "stage": "D1",
                    "nq": 93,
                    "p": p,
                    "delta": 0.20,
                    "mode": "fc_loom_fwd",
                    "gpu_mode": "cpu",
                    "n_patches": 6,
                    "max_patch_qb": 16,
                    "geometry_label": "6x16Q",
                    "partition_method": "max_weight_kl",
                    "lambda_loom": lam,
                    "shots": shots,
                    "t_max": 1,
                }
            )

    # 5. 93Q 4x23Q (GPU flat): fc_loom_fwd all p; fc_loom_sc (t_max=4) at p in {10,20,30,50}
    for p in D1_DEPTHS_FULL:
        specs.append(
            {
                "stage": "D1",
                "nq": 93,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 4,
                "max_patch_qb": 23,
                "geometry_label": "4x23Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
        )
    for p in D1_SC_DEPTHS:
        specs.append(
            {
                "stage": "D1",
                "nq": 93,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_sc",
                "gpu_mode": gpu_mode,
                "n_patches": 4,
                "max_patch_qb": 23,
                "geometry_label": "4x23Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 4,
            }
        )

    return specs


def build_branch_d1b_specs(
    track: str,
    gpu_mode: str,
    shots: int,
    gate_decision: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build Branch D1-B reduced ramp-slope specs (Delta in {0.15, 0.10})."""
    if track == "smoke":
        return [
            {
                "stage": "D1-B",
                "nq": 56,
                "p": 7,
                "delta": d,
                "mode": "fc_loom_fwd",
                "gpu_mode": "cpu",
                "n_patches": 4,
                "max_patch_qb": 14,
                "geometry_label": "4x14Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
            for d in BRANCH_D1B_DELTAS
        ]

    specs: list[dict[str, Any]] = []
    targets: list[tuple[int, int, int, str]] = [
        (56, 3, 19, "3x19Q"),
        (93, 4, 23, "4x23Q"),
    ]
    triggered_nqs = {int(x["nq"]) for x in gate_decision.get("non_monotonic_geoms", [])}
    triggered_nqs.update(int(x["nq"]) for x in gate_decision.get("aliasing_risk_points", []))
    if 50 in triggered_nqs:
        targets.insert(0, (50, 2, 25, "2x25Q"))

    for nq, k_p, mqb, geom in targets:
        for d in BRANCH_D1B_DELTAS:
            for p in BRANCH_D1B_DEPTHS:
                specs.append(
                    {
                        "stage": "D1-B",
                        "nq": nq,
                        "p": p,
                        "delta": d,
                        "mode": "fc_loom_fwd",
                        "gpu_mode": gpu_mode,
                        "n_patches": k_p,
                        "max_patch_qb": mqb,
                        "geometry_label": geom,
                        "partition_method": "max_weight_kl",
                        "lambda_loom": 1.0,
                        "shots": shots,
                        "t_max": 1,
                    }
                )
    return specs


def build_stage_d2_specs(
    track: str,
    gpu_mode: str,
    shots: int,
    gate_decision: Mapping[str, Any] | None = None,
    cap_to_popt: bool = True,
    include_shallow: bool = False,
) -> list[dict[str, Any]]:
    """Build Stage D2 high-VRAM wide-patch frontier specs (Plan Page 3)."""
    if track == "smoke":
        return [
            {
                "stage": "D2",
                "nq": 20,
                "p": p,
                "delta": 0.30,
                "mode": "fc_loom_fwd",
                "gpu_mode": "cpu",
                "n_patches": 2,
                "max_patch_qb": 10,
                "geometry_label": "2x10Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
            for p in (3, 5, 7)
        ]

    if track == "fast":
        plan = [
            (56, 2, 28, None, "2x28Q", [7, 10, 15, 20]),
            (93, 4, 29, [29, 29, 29, 5], "29-29-29-5Q", [7, 10, 15]),
            (93, 4, 30, [30, 30, 30, 2], "30-30-30-2Q", [10]),
            (93, 3, 31, [31, 31, 30], "3x31Q", [3, 5]),
        ]
    else:
        plan = [
            (56, 2, 28, None, "2x28Q", [7, 10, 15, 20, 30, 50]),
            (93, 4, 29, [29, 29, 29, 5], "29-29-29-5Q", [7, 10, 15, 20, 30]),
            (93, 4, 30, [30, 30, 30, 2], "30-30-30-2Q", [10, 15, 20]),
            (93, 3, 31, [31, 31, 30], "3x31Q", [3, 5, 10]),
        ]

    p_caps: dict[int, int] = {}
    if cap_to_popt and gate_decision and gate_decision.get("trigger_branch_d1b"):
        raw_caps = gate_decision.get("stage_d2_p_cap_by_nq", {})
        p_caps = {int(k): int(v) for k, v in raw_caps.items()}

    specs: list[dict[str, Any]] = []
    for nq, k_p, mqb, ps, geom, depths in plan:
        eff_depths = list(depths)
        if include_shallow:
            eff_depths = sorted(set([3, 5] + eff_depths))
        if nq in p_caps:
            cap = p_caps[nq]
            capped = [p for p in eff_depths if p <= cap]
            if len(capped) < len(eff_depths):
                print(
                    f"[Stage D2] Gate D1-G cap applied to {nq}Q {geom}: "
                    f"p <= {cap} ({eff_depths} -> {capped})",
                    flush=True,
                )
            eff_depths = capped
        for p in eff_depths:
            specs.append(
                {
                    "stage": "D2",
                    "nq": nq,
                    "p": p,
                    "delta": 0.20,
                    "mode": "fc_loom_fwd",
                    "gpu_mode": gpu_mode,
                    "n_patches": k_p,
                    "max_patch_qb": mqb,
                    "patch_sizes": ps,
                    "geometry_label": geom,
                    "partition_method": "max_weight_kl",
                    "lambda_loom": 1.0,
                    "shots": shots,
                    "t_max": 1,
                }
            )
    return specs


def build_stage_d3_specs(
    track: str,
    shots: int,
    dataset_dir: Path | str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build Stage D3 deep sanity controls (56Q 5-anchor at p=15, 20Q QrackBridge)."""
    G56, _opt56, _mc56 = _fp.load_fc_problem(56, dataset_dir=dataset_dir, clone_if_missing=False)
    w_degs = {
        int(u): sum(float(G56[u][v].get("weight", 1.0)) for v in G56.neighbors(u))
        for u in G56.nodes()
    }
    max_wdeg_node = max(sorted(w_degs), key=lambda u: (w_degs[u], -u))
    min_wdeg_node = min(sorted(w_degs), key=lambda u: (w_degs[u], u))
    anchor_plan = [
        ("max_wdeg", max_wdeg_node),
        ("min_wdeg", min_wdeg_node),
        ("rand_0", 33),
        ("rand_1", 37),
        ("rand_2", 0),
    ]
    p_anchor = 7 if track == "smoke" else 15
    bridge_depths = [3, 7] if track == "smoke" else [3, 7, 15]

    specs: list[dict[str, Any]] = []
    # 1. 5-anchor sensitivity on 56Q 4x14Q CPU at deep p.
    for _lbl, anc in anchor_plan:
        for lam in (0.0, 1.0):
            specs.append(
                {
                    "stage": "D3-Anchor",
                    "nq": 56,
                    "p": p_anchor,
                    "delta": 0.20,
                    "mode": "fc_loom_fwd",
                    "gpu_mode": "cpu",
                    "n_patches": 4,
                    "max_patch_qb": 14,
                    "geometry_label": "4x14Q",
                    "partition_method": "max_weight_kl",
                    "lambda_loom": lam,
                    "anchor": int(anc),
                    "shots": shots,
                    "t_max": 1,
                }
            )
    # 2. Deep QrackBridge spot check on 20Q 2x10Q CPU.
    for p in bridge_depths:
        for bonds in (0, 4, 6):
            specs.append(
                {
                    "stage": "D3-Bridge",
                    "nq": 20,
                    "p": p,
                    "delta": 0.30,
                    "mode": "fc_loom_bridge",
                    "gpu_mode": "cpu",
                    "n_patches": 2,
                    "max_patch_qb": 10,
                    "geometry_label": "2x10Q",
                    "partition_method": "max_weight_kl",
                    "bridge_bonds": bonds,
                    "max_bonds": 6,
                    "base_mode": "fc_loom_fwd",
                    "lambda_loom": 1.0,
                    "shots": shots,
                    "t_max": 1,
                }
            )
    p_neg = 7 if track == "smoke" else 50
    # 3. Deep negative control (gamma_sign=-1.0) on 56Q 4x14Q & 93Q 6x16Q CPU.
    for nq_n, kp_n, mqb_n, geom_n in ((56, 4, 14, "4x14Q"), (93, 6, 16, "6x16Q")):
        specs.append(
            {
                "stage": "D3-NegCtrl",
                "nq": nq_n,
                "p": p_neg,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": "cpu",
                "n_patches": kp_n,
                "max_patch_qb": mqb_n,
                "geometry_label": geom_n,
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "gamma_sign": -1.0,
                "shots": shots,
                "t_max": 1,
            }
        )
    meta = {
        "anchor_p": p_anchor,
        "anchors": [{"label": lbl, "node": int(anc), "w_deg": round(w_degs[int(anc)], 3)} for lbl, anc in anchor_plan],
        "bridge_depths": bridge_depths,
        "neg_control_p": p_neg,
    }
    return specs, meta


def summarize_stage_d3(d3_rows: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize 5-anchor spread, deep QrackBridge gain, and -gamma negative controls."""
    p_anc = int(meta["anchor_p"])
    anc_lam1 = [
        r for r in d3_rows
        if r.get("stage") == "D3-Anchor"
        and r.get("status") == "ok"
        and abs(float(r.get("lambda_loom", 1.0)) - 1.0) < 1e-9
    ]
    r_vals = [float(r["r_factorized"]) for r in anc_lam1 if r.get("r_factorized") is not None]
    anchor_summary: dict[str, Any] = {
        "p": p_anc,
        "n_anchors": len(r_vals),
        "sigma_p3_ref": 0.00065,
        "h2_1_r_ref": 0.87183,
    }
    if r_vals:
        std_val = float(np.std(r_vals))
        anchor_summary.update(
            {
                "min_r_fac": round(min(r_vals), 6),
                "max_r_fac": round(max(r_vals), 6),
                "span": round(max(r_vals) - min(r_vals), 6),
                "std": round(std_val, 6),
                "all_beat_h2_1": bool(min(r_vals) > 0.87183),
                "ratio_vs_sigma_p3": round(std_val / 0.00065, 3),
            }
        )

    br_by_p: dict[int, dict[int, Mapping[str, Any]]] = {}
    for r in d3_rows:
        if r.get("stage") == "D3-Bridge" and r.get("status") == "ok":
            br_by_p.setdefault(int(r["p"]), {})[int(r.get("bridge_bonds", 0))] = r

    bridge_summary: list[dict[str, Any]] = []
    for p in sorted(br_by_p):
        grp = br_by_p[p]
        b0 = grp.get(0)
        b4 = grp.get(4)
        b6 = grp.get(6)
        entry: dict[str, Any] = {"p": p}
        if b0 and b0.get("r_factorized") is not None:
            entry["r_fac_b0"] = round(float(b0["r_factorized"]), 6)
        if b4 and b4.get("r_factorized") is not None:
            entry["r_fac_b4"] = round(float(b4["r_factorized"]), 6)
        if b6 and b6.get("r_factorized") is not None:
            entry["r_fac_b6"] = round(float(b6["r_factorized"]), 6)
            entry["truncations_b6"] = int(b6.get("bridge_truncations", 0) or 0)
            entry["peak_bonds_b6"] = int(b6.get("bridge_peak_bonds", 0) or 0)
        if "r_fac_b0" in entry and "r_fac_b6" in entry:
            entry["gain_b6_minus_b0"] = round(entry["r_fac_b6"] - entry["r_fac_b0"], 6)
        bridge_summary.append(entry)

    neg_rows = [r for r in d3_rows if r.get("stage") == "D3-NegCtrl" and r.get("status") == "ok"]
    neg_items: list[dict[str, Any]] = []
    neg_pass = bool(len(neg_rows) > 0)
    for r in sorted(neg_rows, key=lambda x: int(x.get("nq", 0))):
        r_eff = float(r["r_eff"]) if r.get("r_eff") is not None else 0.0
        r_eff_fac = float(r["r_eff_factorized"]) if r.get("r_eff_factorized") is not None else 0.0
        r_eff_qpu = (
            float(r["r_eff_matched_qpu_shots"])
            if r.get("r_eff_matched_qpu_shots") is not None
            else None
        )
        ok_item = (r_eff <= 0.0) and (r_eff_fac <= 0.0) and (r_eff_qpu is None or r_eff_qpu <= 0.0)
        if not ok_item:
            neg_pass = False
        neg_items.append(
            {
                "nq": int(r["nq"]),
                "geometry_label": str(r.get("geometry_label", "")),
                "p": int(r["p"]),
                "r_factorized": round(float(r["r_factorized"]), 6) if r.get("r_factorized") is not None else None,
                "r_shots": round(float(r["r_shots"]), 6) if r.get("r_shots") is not None else None,
                "r_eff": round(r_eff, 6),
                "r_eff_factorized": round(r_eff_fac, 6),
                "r_eff_matched_qpu_shots": round(r_eff_qpu, 6) if r_eff_qpu is not None else None,
                "pass": bool(ok_item),
            }
        )

    return {
        "anchor_meta": meta,
        "anchor_sensitivity": anchor_summary,
        "bridge_deep_spot_check": bridge_summary,
        "deep_neg_control": {
            "pass": bool(neg_pass),
            "p": int(meta.get("neg_control_p", 50)),
            "rows": neg_items,
        },
    }


def build_stage_d5_specs(
    track: str,
    gpu_mode: str,
    shots: int,
) -> list[dict[str, Any]]:
    """Build Stage D5 ultra-deep probe specs (p in {75, 100, 150, 200})."""
    if track == "smoke":
        return [
            {
                "stage": "D5",
                "nq": 56,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": "cpu",
                "n_patches": 4,
                "max_patch_qb": 14,
                "geometry_label": "4x14Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
            for p in (10, 15)
        ]

    specs: list[dict[str, Any]] = []
    # 56Q 3x19Q: fwd (lam=1) all ultra depths, decoupled (lam=0) and sc (t_max=8) at p={100,200}
    for p in D5_ULTRA_DEPTHS:
        specs.append(
            {
                "stage": "D5",
                "nq": 56,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 3,
                "max_patch_qb": 19,
                "geometry_label": "3x19Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
        )
    for p in (100, 200):
        specs.append(
            {
                "stage": "D5",
                "nq": 56,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 3,
                "max_patch_qb": 19,
                "geometry_label": "3x19Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 0.0,
                "shots": shots,
                "t_max": 1,
            }
        )
        specs.append(
            {
                "stage": "D5",
                "nq": 56,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_sc",
                "gpu_mode": gpu_mode,
                "n_patches": 3,
                "max_patch_qb": 19,
                "geometry_label": "3x19Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 8,
            }
        )

    # 93Q 4x23Q: fwd (lam=1) all ultra depths, decoupled (lam=0) at {100,200}, sc (t_max=4) at {200} (fast) or {100,200} (full)
    for p in D5_ULTRA_DEPTHS:
        specs.append(
            {
                "stage": "D5",
                "nq": 93,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 4,
                "max_patch_qb": 23,
                "geometry_label": "4x23Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
        )
    for p in (100, 200):
        specs.append(
            {
                "stage": "D5",
                "nq": 93,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 4,
                "max_patch_qb": 23,
                "geometry_label": "4x23Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 0.0,
                "shots": shots,
                "t_max": 1,
            }
        )
    sc_93_ps = (200,) if track == "fast" else (100, 200)
    for p in sc_93_ps:
        specs.append(
            {
                "stage": "D5",
                "nq": 93,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_sc",
                "gpu_mode": gpu_mode,
                "n_patches": 4,
                "max_patch_qb": 23,
                "geometry_label": "4x23Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 4,
            }
        )

    # 50Q 2x25Q: fwd (lam=1) all ultra depths
    for p in D5_ULTRA_DEPTHS:
        specs.append(
            {
                "stage": "D5",
                "nq": 50,
                "p": p,
                "delta": 0.20,
                "mode": "fc_loom_fwd",
                "gpu_mode": gpu_mode,
                "n_patches": 2,
                "max_patch_qb": 25,
                "geometry_label": "2x25Q",
                "partition_method": "max_weight_kl",
                "lambda_loom": 1.0,
                "shots": shots,
                "t_max": 1,
            }
        )
    return specs


def summarize_stage_d5(d5_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize ultra-deep monotonicity, seam phase angle, and Mode 2 stability."""
    ok_rows = [r for r in d5_rows if r.get("status") == "ok" and r.get("r_factorized") is not None]
    fwd_lam1 = [
        r for r in ok_rows
        if r.get("mode") == "fc_loom_fwd" and abs(float(r.get("lambda_loom", 1.0)) - 1.0) < 1e-9
    ]
    fwd_lam0 = [
        r for r in ok_rows
        if r.get("mode") == "fc_loom_fwd" and abs(float(r.get("lambda_loom", 1.0))) < 1e-9
    ]
    sc_rows = [
        r for r in ok_rows
        if r.get("mode") == "fc_loom_sc" and abs(float(r.get("lambda_loom", 1.0)) - 1.0) < 1e-9
    ]

    by_geom: dict[tuple[int, str], list[Mapping[str, Any]]] = {}
    for r in fwd_lam1:
        by_geom.setdefault((int(r["nq"]), str(r.get("geometry_label", ""))), []).append(r)

    fwd_lookup: dict[tuple[int, str, int], float] = {
        (int(r["nq"]), str(r.get("geometry_label", "")), int(r["p"])): float(r["r_factorized"])
        for r in fwd_lam1
    }
    lam0_lookup: dict[tuple[int, str, int], float] = {
        (int(r["nq"]), str(r.get("geometry_label", "")), int(r["p"])): float(r["r_factorized"])
        for r in fwd_lam0
    }

    geoms: dict[str, Any] = {}
    for (nq, geom), grp in sorted(by_geom.items()):
        grp_s = sorted(grp, key=lambda x: int(x["p"]))
        ps = [int(x["p"]) for x in grp_s]
        rs = [float(x["r_factorized"]) for x in grp_s]
        r_sh = [float(x["r_shots"]) for x in grp_s if x.get("r_shots") is not None]
        thetas = [float(x.get("theta_seam_max", 0.0) or 0.0) for x in grp_s]
        best_i = int(np.argmax(rs))
        first_dip_p = None
        for i in range(len(rs) - 1):
            if rs[i + 1] < rs[i] - MONOTONIC_DROP_TOL:
                first_dip_p = ps[i + 1]
                break
        loom_lifts = {
            str(p): round(fwd_lookup[(nq, geom, p)] - lam0_lookup[(nq, geom, p)], 6)
            for p in ps
            if (nq, geom, p) in lam0_lookup
        }
        geoms[f"{nq}Q_{geom}"] = {
            "nq": nq,
            "geometry_label": geom,
            "depths": ps,
            "p_best": ps[best_i],
            "r_fac_max": round(rs[best_i], 6),
            "r_shots_max": round(max(r_sh), 6) if r_sh else None,
            "max_theta_seam_max": round(max(thetas), 6) if thetas else 0.0,
            "monotonic_ultra": bool(first_dip_p is None),
            "first_dip_p": first_dip_p,
            "loom_lift_by_p": loom_lifts,
        }

    sc_pairs: list[dict[str, Any]] = []
    for r in sc_rows:
        k = (int(r["nq"]), str(r.get("geometry_label", "")), int(r["p"]))
        if k not in fwd_lookup:
            continue
        diff = float(r["r_factorized"]) - fwd_lookup[k]
        sc_pairs.append(
            {
                "nq": k[0],
                "geometry_label": k[1],
                "p": k[2],
                "r_fac_fwd": round(fwd_lookup[k], 6),
                "r_fac_sc": round(float(r["r_factorized"]), 6),
                "sc_minus_fwd": round(diff, 6),
                "theta_seam_max_fwd": round(float(next(x.get("theta_seam_max", 0.0) for x in fwd_lam1 if (int(x["nq"]), str(x.get("geometry_label", "")), int(x["p"])) == k)), 6),
            }
        )

    return {
        "n_ok": len(ok_rows),
        "geometries": geoms,
        "sc_vs_fwd_ultra": sc_pairs,
    }


def _parse_stages(raw: str) -> list[str]:
    txt = str(raw).strip().upper()
    # Note: D5 executes before D4 so Parquet and Figures D1-D3 include p=75..200.
    order = ["D0", "D1", "D2", "D3", "D5", "D4"]
    if txt in {"ALL", ""}:
        return list(order)
    picked = {tok.strip() for tok in txt.split(",") if tok.strip()}
    unknown = picked - set(order)
    if unknown:
        raise ValueError(f"Unknown stage(s): {sorted(unknown)}. Valid: {order} or 'all'.")
    return [s for s in order if s in picked]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deep-Circuit LR-QAOA Frontier (p=3->200) coordinator")
    ap.add_argument("--stage", type=str, default="all", help="all or comma-separated D0,D1,D2,D3,D5,D4")
    ap.add_argument("--track", choices=["fast", "full", "smoke"], default="fast")
    ap.add_argument("--gpu-mode", choices=["single", "multi", "cpu"], default="single")
    ap.add_argument("--resume", action="store_true", help="Skip already-completed ok rows in JSONL")
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-gpu-in-flight", type=int, default=0)
    ap.add_argument("--vram-gib", type=float, default=None)
    ap.add_argument("--heartbeat-s", type=float, default=15.0)
    ap.add_argument("--timeout-s", type=float, default=3600.0)
    ap.add_argument("--dataset-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--force-branch-d1b", action="store_true")
    ap.add_argument("--no-d2-cap", action="store_true")
    ap.add_argument("--include-d2-shallow", action="store_true")
    args = ap.parse_args(argv)

    stages = _parse_stages(args.stage)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "telemetry_fc_depth_frontier.jsonl"
    parquet_path = out_dir / "telemetry_fc_depth_frontier.parquet"
    d0_json = out_dir / "stage_d0_gates_15q_deep.json"
    d1_gate_json = out_dir / "stage_d1_gate_decision.json"
    d3_json = out_dir / "stage_d3_controls.json"
    d5_json = out_dir / "stage_d5_ultra_deep.json"

    if "pyqrack" in sys.modules:
        raise RuntimeError("pyqrack leaked into deep-frontier coordinator sys.modules!")

    print(
        f"=== Deep-Circuit LR-QAOA Frontier | stages={stages} track={args.track} "
        f"gpu_mode={args.gpu_mode} resume={args.resume} shots={args.shots} ===",
        flush=True,
    )

    gate_decision: dict[str, Any] | None = None
    if d1_gate_json.exists() and args.resume:
        try:
            gate_decision = json.loads(d1_gate_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            gate_decision = None

    if "D0" in stages:
        d0_depths = D0_DEPTHS_SMOKE if args.track == "smoke" else D0_DEPTHS_FULL
        d0_res = run_stage_d0(
            depths=d0_depths,
            shots=int(args.shots),
            dataset_dir=args.dataset_dir,
            out_json=d0_json,
            out_jsonl=jsonl_path,
            resume=args.resume,
        )
        if not d0_res.get("all_gates_passed"):
            print("[ERROR] Stage D0 failed verification gates; aborting.", file=sys.stderr, flush=True)
            return 1

    if "D1" in stages:
        d1_specs = build_stage_d1_specs(track=args.track, gpu_mode=args.gpu_mode, shots=int(args.shots))
        d1_rows = run_deep_batch(
            d1_specs,
            out_jsonl=jsonl_path,
            dataset_dir=args.dataset_dir,
            resume=args.resume,
            workers=args.workers,
            max_gpu_in_flight=args.max_gpu_in_flight,
            vram_gib=args.vram_gib,
            heartbeat_s=args.heartbeat_s,
            timeout_s=args.timeout_s,
            progress_label="Stage-D1",
        )
        gate_decision = evaluate_gate_d1g(d1_rows, force_branch_d1b=args.force_branch_d1b)
        print(
            f"\n[Gate D1-G] pass={gate_decision['gate_d1g_pass']} "
            f"trigger_branch_d1b={gate_decision['trigger_branch_d1b']} "
            f"reasons={gate_decision['trigger_reasons']} "
            f"max_theta={gate_decision['max_theta_seam_max']:.4f} rad "
            f"max_sc_fwd_diff={gate_decision['max_sc_fwd_abs_diff']:.6f}",
            flush=True,
        )
        if gate_decision["trigger_branch_d1b"]:
            b_specs = build_branch_d1b_specs(
                track=args.track,
                gpu_mode=args.gpu_mode,
                shots=int(args.shots),
                gate_decision=gate_decision,
            )
            b_rows = run_deep_batch(
                b_specs,
                out_jsonl=jsonl_path,
                dataset_dir=args.dataset_dir,
                resume=args.resume,
                workers=args.workers,
                max_gpu_in_flight=args.max_gpu_in_flight,
                vram_gib=args.vram_gib,
                heartbeat_s=args.heartbeat_s,
                timeout_s=args.timeout_s,
                progress_label="Branch-D1B",
            )
            gate_decision["branch_d1b_count"] = len(b_rows)
            gate_decision["branch_d1b_ok"] = sum(1 for r in b_rows if r.get("status") == "ok")
        d1_gate_json.write_text(json.dumps(gate_decision, indent=2), encoding="utf-8")

    if "D2" in stages:
        d2_specs = build_stage_d2_specs(
            track=args.track,
            gpu_mode=args.gpu_mode,
            shots=int(args.shots),
            gate_decision=gate_decision,
            cap_to_popt=not args.no_d2_cap,
            include_shallow=args.include_d2_shallow,
        )
        run_deep_batch(
            d2_specs,
            out_jsonl=jsonl_path,
            dataset_dir=args.dataset_dir,
            resume=args.resume,
            workers=args.workers,
            max_gpu_in_flight=args.max_gpu_in_flight,
            vram_gib=args.vram_gib,
            heartbeat_s=args.heartbeat_s,
            timeout_s=args.timeout_s,
            progress_label="Stage-D2",
        )

    if "D3" in stages:
        d3_specs, d3_meta = build_stage_d3_specs(
            track=args.track,
            shots=int(args.shots),
            dataset_dir=args.dataset_dir,
        )
        d3_rows = run_deep_batch(
            d3_specs,
            out_jsonl=jsonl_path,
            dataset_dir=args.dataset_dir,
            resume=args.resume,
            workers=args.workers,
            max_gpu_in_flight=args.max_gpu_in_flight,
            vram_gib=args.vram_gib,
            heartbeat_s=args.heartbeat_s,
            timeout_s=args.timeout_s,
            progress_label="Stage-D3",
        )
        d3_summary = summarize_stage_d3(d3_rows, d3_meta)
        d3_json.write_text(json.dumps(d3_summary, indent=2), encoding="utf-8")
        anc_s = d3_summary["anchor_sensitivity"]
        print(
            f"\n[Stage D3] 5-anchor p={anc_s['p']}: min={anc_s.get('min_r_fac')} "
            f"max={anc_s.get('max_r_fac')} span={anc_s.get('span')} std={anc_s.get('std')} "
            f"(vs sigma(p=3)=0.00065, all_beat_H2-1={anc_s.get('all_beat_h2_1')})",
            flush=True,
        )
        for br in d3_summary["bridge_deep_spot_check"]:
            print(
                f"[Stage D3] Bridge 20Q p={br['p']}: B0={br.get('r_fac_b0')} "
                f"B4={br.get('r_fac_b4')} B6={br.get('r_fac_b6')} "
                f"gain={br.get('gain_b6_minus_b0')} trunc={br.get('truncations_b6')}",
                flush=True,
            )
        neg_s = d3_summary["deep_neg_control"]
        print(
            f"[Stage D3] Deep -gamma control (p={neg_s['p']}): pass={neg_s['pass']} "
            f"rows={neg_s['rows']}",
            flush=True,
        )

    if "D5" in stages:
        d5_specs = build_stage_d5_specs(track=args.track, gpu_mode=args.gpu_mode, shots=int(args.shots))
        d5_rows = run_deep_batch(
            d5_specs,
            out_jsonl=jsonl_path,
            dataset_dir=args.dataset_dir,
            resume=args.resume,
            workers=args.workers,
            max_gpu_in_flight=args.max_gpu_in_flight,
            vram_gib=args.vram_gib,
            heartbeat_s=args.heartbeat_s,
            timeout_s=args.timeout_s,
            progress_label="Stage-D5",
        )
        d5_summary = summarize_stage_d5(d5_rows)
        d5_json.write_text(json.dumps(d5_summary, indent=2), encoding="utf-8")
        print(f"\n[Stage D5] Ultra-deep summary ({d5_summary['n_ok']} ok):", flush=True)
        for g_key, info in d5_summary["geometries"].items():
            print(
                f"  {g_key}: p_best={info['p_best']} r_fac_max={info['r_fac_max']:.4f} "
                f"max_theta={info['max_theta_seam_max']:.3f} mono={info['monotonic_ultra']} "
                f"first_dip_p={info['first_dip_p']} loom_lift={info['loom_lift_by_p']}",
                flush=True,
            )
        for pair in d5_summary["sc_vs_fwd_ultra"]:
            print(
                f"  SC vs FWD {pair['nq']}Q {pair['geometry_label']} p={pair['p']}: "
                f"fwd={pair['r_fac_fwd']:.4f} sc={pair['r_fac_sc']:.4f} diff={pair['sc_minus_fwd']:+.5f}",
                flush=True,
            )

    if "D4" in stages:
        pq_path, n_raw, n_dedup = consolidate_deep_parquet(
            jsonl_path=jsonl_path,
            parquet_path=parquet_path,
            deduplicate=True,
        )
        print(
            f"\n[Stage D4] Consolidated {n_dedup} deduplicated rows ({n_raw} raw) -> {pq_path}",
            flush=True,
        )
        import plot_fc_depth_frontier as _plt_mod  # noqa: PLC0415

        _plt_mod.run_stage_d4_analysis(
            parquet_path=pq_path,
            out_dir=out_dir,
            include_shallow_anchors=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
