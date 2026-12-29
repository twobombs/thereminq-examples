#!/usr/bin/env python3
"""Isolated subprocess worker and deduplicated telemetry store for LHC Ghost Loom.

Strictly ASCII-only module. NEVER imports ``pyqrack`` at module import time:
all ``QRACK_*`` environment variables are configured strictly BEFORE importing
``pyqrack`` inside isolated worker subprocesses launched via ``--worker-payload``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from lhc_events import LHCEvent  # noqa: E402
from lhc_partition import balanced_patch_sizes, partition_lhc_graph  # noqa: E402
from lhc_physics import (  # noqa: E402
    build_event_weights,
    compress_evolution_weights,
    solve_exact_reference,
)

JSON_SENTINEL = "__LHC_LOOM_JSON__"
DEFAULT_OUTPUT_DIR = MODULE_DIR / "outputs"
DEFAULT_JSONL_PATH = DEFAULT_OUTPUT_DIR / "telemetry_lhc_jet.jsonl"
DEFAULT_PARQUET_PATH = DEFAULT_OUTPUT_DIR / "telemetry_lhc_jet.parquet"

DEDUP_KEYS: tuple[str, ...] = (
    "stage",
    "data_source",
    "event_id",
    "formulation",
    "mode",
    "gpu_mode",
    "nq",
    "p",
    "delta",
    "partition_method",
    "n_patches",
    "patch_sizes",
    "anchor",
    "lambda_loom",
    "gamma_sign",
    "weight_compression",
    "seam_theta_cap",
)


def probe_gpu_vram_gib() -> tuple[int, float | None]:
    """Detect GPU count and per-GPU VRAM (GiB) via nvidia-smi without native imports."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            vals = [float(x.strip()) / 1024.0 for x in proc.stdout.strip().splitlines() if x.strip()]
            if vals:
                return len(vals), float(min(vals))
    except Exception:
        pass
    return 0, None


def choose_paging_qb(vram_gib: float | None) -> tuple[int, int]:
    """Return (max_paging_qb, max_alloc_qb) sized to available VRAM."""
    if vram_gib is None or vram_gib <= 0.0:
        return 24, 24
    if vram_gib >= 70.0:
        return 31, 31
    if vram_gib >= 36.0:
        return 30, 30
    if vram_gib >= 20.0:
        return 29, 29
    if vram_gib >= 14.0:
        return 28, 28
    if vram_gib >= 6.0:
        return 26, 26
    return 24, 24


def apply_pre_import_env(
    device: int,
    max_paging_qb: int | None = None,
    max_alloc_qb: int | None = None,
    omp_threads: int | None = None,
) -> dict[str, str]:
    """Set QRACK_* env vars strictly BEFORE importing pyqrack."""
    if "pyqrack" in sys.modules:
        raise RuntimeError("pyqrack was already imported before pre-import QRACK_* setup!")
    dev_str = str(int(device))
    env_map = {
        "QRACK_OCL_DEFAULT_DEVICE": dev_str,
        "QRACK_DEFAULT_DEVICE": dev_str,
        "QRACK_QPAGER_DEVICES": dev_str,
        "QRACK_QUNITMULTI_DEVICES": dev_str,
        "QRACK_DISABLE_QUNIT_FIDELITY_GUARD": "1",
        "LHC_LOOM_USE_CPU": "1" if int(device) < 0 else "0",
    }
    if max_paging_qb is not None:
        env_map["QRACK_MAX_PAGING_QB"] = str(int(max_paging_qb))
    if max_alloc_qb is not None:
        env_map["QRACK_MAX_ALLOC_QB"] = str(int(max_alloc_qb))
        env_map["QRACK_MAX_PAGE_QB"] = str(min(28, int(max_alloc_qb)))
    if omp_threads is not None and int(omp_threads) > 0:
        t_str = str(int(omp_threads))
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env_map[k] = t_str
    for k, v in env_map.items():
        os.environ[k] = v
    return env_map


def _dedup_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    vals: list[Any] = []
    for k in DEDUP_KEYS:
        v = row.get(k)
        if isinstance(v, float):
            vals.append(round(v, 8))
        elif isinstance(v, (list, tuple)):
            vals.append(tuple(int(x) for x in v))
        else:
            vals.append(v)
    return tuple(vals)


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                continue
    return rows


def append_jsonl(path: Path | str, record: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(record)
    rec.setdefault("timestamp_utc", dt.datetime.now(dt.timezone.utc).isoformat())
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()


def deduplicate_lhc_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate telemetry rows on DEDUP_KEYS, preferring latest status=='ok'."""
    by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        rec = dict(row)
        key = _dedup_key(rec)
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
            str(r.get("formulation", "")),
            int(r.get("nq", 0)),
            str(r.get("event_id", "")),
            str(r.get("mode", "")),
            int(r.get("n_patches", 0)),
            int(r.get("p", 0)),
            -float(r.get("lambda_loom", 1.0)),
            -float(r.get("gamma_sign", 1.0)),
        )
    )
    return out


def consolidate_lhc_parquet(
    jsonl_path: Path | str = DEFAULT_JSONL_PATH,
    parquet_path: Path | str = DEFAULT_PARQUET_PATH,
    deduplicate: bool = True,
) -> Path:
    """Consolidate telemetry JSONL into a deduplicated Parquet file."""
    import pandas as pd  # noqa: PLC0415

    rows = load_jsonl(jsonl_path)
    if deduplicate:
        rows = deduplicate_lhc_rows(rows)
    out = Path(parquet_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame().to_parquet(out, index=False)
        return out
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
    return out


def _effective_patch_max_qb(task: Mapping[str, Any]) -> int:
    mode = str(task.get("mode", "lhc_loom_fwd"))
    nq = int(task["event"]["nq"])
    if mode == "exact_monolithic":
        return nq
    ps = task.get("patch_sizes")
    if ps:
        return max(int(x) for x in ps)
    n_patches = int(task.get("n_patches", 1))
    return max(balanced_patch_sizes(nq - 1, n_patches))


def route_task_device(task: Mapping[str, Any], n_gpus: int, auto_cpu_qb: int = 16) -> tuple[int, str]:
    """Return (device_id, effective_gpu_mode) with auto-CPU routing for <= 16Q patches."""
    req_mode = str(task.get("gpu_mode", "single")).lower()
    if req_mode == "cpu" or n_gpus <= 0:
        return -1, "cpu"
    if _effective_patch_max_qb(task) <= int(auto_cpu_qb):
        return -1, "cpu"
    return 0, "single"


def _execute_worker_payload(payload_path: Path) -> dict[str, Any]:
    """Executed strictly inside an isolated child OS process."""
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    device = int(payload["device"])
    max_paging_qb = payload.get("max_paging_qb")
    max_alloc_qb = payload.get("max_alloc_qb")
    omp_threads = payload.get("omp_threads", 1)

    apply_pre_import_env(
        device=device,
        max_paging_qb=max_paging_qb,
        max_alloc_qb=max_alloc_qb,
        omp_threads=omp_threads,
    )

    # Import PyQrack engine ONLY after pre-import env setup.
    import lhc_loom_engine as eng  # noqa: PLC0415

    event = LHCEvent.from_dict(payload["event"])
    formulation = str(payload.get("formulation", "thrust_2d"))
    compression = str(payload.get("weight_compression", "rms_tanh"))
    cap_sigma = float(payload.get("cap_sigma", 3.5))
    alpha_k = float(payload.get("kin_alpha", 1.0))
    beta_k = float(payload.get("kin_beta", 1.0))

    W_eval = build_event_weights(event, formulation=formulation, alpha=alpha_k, beta=beta_k)
    W_evo, comp_stats = compress_evolution_weights(W_eval, cap_sigma=cap_sigma, mode=compression)

    if payload.get("cut_opt") is not None and payload.get("thrust_opt") is not None:
        cut_opt = float(payload["cut_opt"])
        thrust_opt = float(payload["thrust_opt"])
        ref_solver = str(payload.get("ref_solver", "provided"))
        ref_is_exact = bool(payload.get("ref_is_exact", True))
    else:
        ref = solve_exact_reference(event, formulation=formulation, W_eval=W_eval)
        cut_opt = float(ref["cut_opt"])
        thrust_opt = float(ref["thrust_opt"])
        ref_solver = str(ref["solver"])
        ref_is_exact = bool(ref["is_exact"])

    mode = str(payload.get("mode", "lhc_loom_fwd"))
    use_gpu = device >= 0
    p = int(payload["p"])
    delta = float(payload["delta"])
    gamma_sign = float(payload.get("gamma_sign", 1.0))
    lambda_loom = float(payload.get("lambda_loom", 1.0))
    shots = int(payload.get("shots", 1000))

    if mode == "exact_monolithic":
        rec = eng.run_lhc_monolithic_exact(
            event=event,
            W_eval=W_eval,
            W_evo=W_evo,
            cut_opt=cut_opt,
            thrust_opt=thrust_opt,
            p=p,
            delta=delta,
            gamma_sign=gamma_sign,
            shots=shots,
            is_opencl=use_gpu,
            formulation=formulation,
        )
    else:
        part = partition_lhc_graph(
            event=event,
            W_eval=W_eval,
            W_evo=W_evo,
            n_patches=int(payload["n_patches"]),
            method=str(payload.get("partition_method", "abs_weight_kl")),
            anchor=(int(payload["anchor"]) if payload.get("anchor") is not None else None),
            anchor_policy=str(payload.get("anchor_policy", "leading_pt")),
            patch_sizes=payload.get("patch_sizes"),
            seed=int(payload.get("seed", 42)),
        )
        seam_theta_cap = float(payload.get("seam_theta_cap", 2.6))
        if mode == "lhc_loom_sc":
            rec = eng.run_lhc_loom_sc(
                event=event,
                partition=part,
                W_eval=W_eval,
                cut_opt=cut_opt,
                thrust_opt=thrust_opt,
                p=p,
                delta=delta,
                lambda_loom=lambda_loom,
                gamma_sign=gamma_sign,
                shots=shots,
                is_opencl=use_gpu,
                formulation=formulation,
                t_max=int(payload.get("t_max", 8)),
                alpha=float(payload.get("sc_alpha", 0.7)),
                tol=float(payload.get("sc_tol", 1e-4)),
                seam_theta_cap=seam_theta_cap,
            )
        else:
            rec = eng.run_lhc_loom_fwd(
                event=event,
                partition=part,
                W_eval=W_eval,
                cut_opt=cut_opt,
                thrust_opt=thrust_opt,
                p=p,
                delta=delta,
                lambda_loom=lambda_loom,
                gamma_sign=gamma_sign,
                shots=shots,
                is_opencl=use_gpu,
                formulation=formulation,
                seam_theta_cap=seam_theta_cap,
            )

    # Optionally omit bulky bitstring from telemetry JSONL while keeping summary metrics.
    if not payload.get("keep_best_bits", False):
        rec.pop("best_bits", None)

    rec["stage"] = str(payload.get("stage", "custom"))
    rec["event_id"] = str(event.event_id)
    rec["data_source"] = str(event.source)
    rec["formulation"] = formulation
    rec["weight_compression"] = compression
    rec["cap_sigma"] = cap_sigma
    rec["dynamic_range_orders"] = comp_stats["dynamic_range_orders"]
    rec["frac_clipped"] = comp_stats["frac_clipped"]
    rec["cut_opt"] = cut_opt
    rec["thrust_opt"] = thrust_opt
    rec["ref_solver"] = ref_solver
    rec["ref_is_exact"] = ref_is_exact
    rec["anchor_label"] = str(payload.get("anchor_label", "leading_pt"))
    rec["routed_device"] = device
    return rec


def dispatch_lhc_task(
    task: Mapping[str, Any],
    timeout_s: float = 3600.0,
    n_gpus: int | None = None,
    vram_gib: float | None = None,
) -> dict[str, Any]:
    """Dispatch one LHC simulation task in an isolated OS subprocess."""
    if n_gpus is None:
        n_gpus, vram_gib = probe_gpu_vram_gib()
    dev, eff_mode = route_task_device(task, n_gpus=n_gpus)
    max_pg, max_al = choose_paging_qb(vram_gib if dev >= 0 else None)

    payload = dict(task)
    payload["device"] = dev
    payload["gpu_mode"] = eff_mode
    payload.setdefault("max_paging_qb", max_pg if dev >= 0 else None)
    payload.setdefault("max_alloc_qb", max_al if dev >= 0 else None)
    payload.setdefault("omp_threads", 1 if dev < 0 else max(1, (os.cpu_count() or 2) // 2))

    # Pre-resolve expected anchor index for dedup consistency even on failure.
    fd, tmp_name = tempfile.mkstemp(prefix="lhc_task_", suffix=".json")
    os.close(fd)
    tmp_path = Path(tmp_name)
    t0 = time.perf_counter()
    try:
        tmp_path.write_text(json.dumps(payload), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker-payload", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(JSON_SENTINEL):
                return dict(json.loads(line[len(JSON_SENTINEL) :]))
        err_tail = (proc.stderr or proc.stdout).strip()[-400:]
        return {
            "stage": str(task.get("stage", "custom")),
            "event_id": str(task["event"]["event_id"]),
            "data_source": str(task["event"]["source"]),
            "formulation": str(task.get("formulation", "thrust_2d")),
            "mode": str(task.get("mode", "lhc_loom_fwd")),
            "gpu_mode": eff_mode,
            "nq": int(task["event"]["nq"]),
            "p": int(task["p"]),
            "delta": float(task["delta"]),
            "partition_method": str(task.get("partition_method", "abs_weight_kl")),
            "n_patches": int(task.get("n_patches", 1)),
            "patch_sizes": list(task.get("patch_sizes") or []),
            "anchor": task.get("anchor"),
            "lambda_loom": float(task.get("lambda_loom", 1.0)),
            "gamma_sign": float(task.get("gamma_sign", 1.0)),
            "weight_compression": str(task.get("weight_compression", "rms_tanh")),
            "seam_theta_cap": 0.0 if str(task.get("mode", "lhc_loom_fwd")) == "exact_monolithic" else float(task.get("seam_theta_cap", 2.6)),
            "wall_time_s": round(time.perf_counter() - t0, 4),
            "status": f"error_rc{proc.returncode}",
            "error": err_tail,
        }
    except subprocess.TimeoutExpired:
        return {
            "stage": str(task.get("stage", "custom")),
            "event_id": str(task["event"]["event_id"]),
            "data_source": str(task["event"]["source"]),
            "formulation": str(task.get("formulation", "thrust_2d")),
            "mode": str(task.get("mode", "lhc_loom_fwd")),
            "gpu_mode": eff_mode,
            "nq": int(task["event"]["nq"]),
            "p": int(task["p"]),
            "delta": float(task["delta"]),
            "partition_method": str(task.get("partition_method", "abs_weight_kl")),
            "n_patches": int(task.get("n_patches", 1)),
            "patch_sizes": list(task.get("patch_sizes") or []),
            "anchor": task.get("anchor"),
            "lambda_loom": float(task.get("lambda_loom", 1.0)),
            "gamma_sign": float(task.get("gamma_sign", 1.0)),
            "weight_compression": str(task.get("weight_compression", "rms_tanh")),
            "seam_theta_cap": 0.0 if str(task.get("mode", "lhc_loom_fwd")) == "exact_monolithic" else float(task.get("seam_theta_cap", 2.6)),
            "wall_time_s": round(time.perf_counter() - t0, 4),
            "status": "timeout",
        }
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _task_match_key(task: Mapping[str, Any], n_gpus: int) -> tuple[Any, ...]:
    """Compute DEDUP_KEYS tuple for a pending task dict (matches worker record)."""
    ev = task["event"]
    _dev, eff_mode = route_task_device(task, n_gpus=n_gpus)
    nq = int(ev["nq"])
    mode = str(task.get("mode", "lhc_loom_fwd"))
    n_patches = 1 if mode == "exact_monolithic" else int(task.get("n_patches", 1))
    ps = task.get("patch_sizes")
    if not ps:
        ps = [nq] if mode == "exact_monolithic" else balanced_patch_sizes(nq - 1, n_patches)
    anchor = task.get("anchor")
    if anchor is None:
        if mode == "exact_monolithic":
            anchor = -1
        else:
            # Default leading_pt anchor = argmax(pt).
            pts = ev["pt"]
            anchor = int(max(range(len(pts)), key=lambda i: pts[i]))
    part_method = "monolithic" if mode == "exact_monolithic" else str(task.get("partition_method", "abs_weight_kl"))
    stub = {
        "stage": str(task.get("stage", "custom")),
        "data_source": str(ev["source"]),
        "event_id": str(ev["event_id"]),
        "formulation": str(task.get("formulation", "thrust_2d")),
        "mode": mode,
        "gpu_mode": eff_mode,
        "nq": nq,
        "p": int(task["p"]),
        "delta": float(task["delta"]),
        "partition_method": part_method,
        "n_patches": n_patches,
        "patch_sizes": list(ps),
        "anchor": int(anchor),
        "lambda_loom": 1.0 if mode == "exact_monolithic" else float(task.get("lambda_loom", 1.0)),
        "gamma_sign": float(task.get("gamma_sign", 1.0)),
        "weight_compression": str(task.get("weight_compression", "rms_tanh")),
        "seam_theta_cap": 0.0 if mode == "exact_monolithic" else float(task.get("seam_theta_cap", 2.6)),
    }
    return _dedup_key(stub)


def _format_progress(idx: int, total: int, rec: Mapping[str, Any]) -> str:
    st = str(rec.get("status", "?"))
    ev_id = str(rec.get("event_id", "?"))
    form = str(rec.get("formulation", "?"))
    nq = rec.get("nq", "?")
    p = rec.get("p", "?")
    lam = rec.get("lambda_loom", 1.0)
    gs = rec.get("gamma_sign", 1.0)
    dev = rec.get("gpu_mode", "?")
    r_fac = rec.get("r_factorized")
    tt = rec.get("thrust_ratio_shots")
    th = rec.get("theta_seam_max")
    wt = rec.get("wall_time_s", 0.0)
    r_str = f"{float(r_fac):.4f}" if isinstance(r_fac, (int, float)) else "None"
    t_str = f"{float(tt):.4f}" if isinstance(tt, (int, float)) else "None"
    th_str = f"{float(th):.3f}" if isinstance(th, (int, float)) else "0.000"
    tag = "-g" if float(gs) < 0 else ("L0" if float(lam) == 0.0 else "L1")
    return (
        f"  [{idx:3d}/{total:3d}] {st:4s} {dev:6s} {ev_id} {form} {nq}Q "
        f"p={p} {tag} r_fac={r_str} T/T*={t_str} th={th_str} wall={float(wt):.2f}s"
    )


def run_lhc_sweep(
    tasks: Sequence[Mapping[str, Any]],
    jsonl_path: Path | str = DEFAULT_JSONL_PATH,
    workers: int = 0,
    resume: bool = False,
    timeout_s: float = 3600.0,
    label: str = "sweep",
) -> list[dict[str, Any]]:
    """Run a batch of LHC tasks (CPU parallel, GPU sequential) with live progress."""
    n_gpus, vram_gib = probe_gpu_vram_gib()
    existing_ok: dict[tuple[Any, ...], dict[str, Any]] = {}
    if resume:
        for row in deduplicate_lhc_rows(load_jsonl(jsonl_path)):
            if row.get("status") == "ok":
                existing_ok[_dedup_key(row)] = row

    pending: list[Mapping[str, Any]] = []
    results: list[dict[str, Any]] = []
    skipped = 0
    for task in tasks:
        if resume:
            k = _task_match_key(task, n_gpus=n_gpus)
            if k in existing_ok:
                results.append(existing_ok[k])
                skipped += 1
                continue
        pending.append(task)

    print(
        f"[{label}] total={len(tasks)} pending={len(pending)} resumed={skipped} "
        f"gpus={n_gpus} vram={vram_gib}",
        flush=True,
    )
    if not pending:
        return results

    cpu_tasks: list[Mapping[str, Any]] = []
    gpu_tasks: list[Mapping[str, Any]] = []
    for t in pending:
        dev, _ = route_task_device(t, n_gpus=n_gpus)
        if dev >= 0:
            gpu_tasks.append(t)
        else:
            cpu_tasks.append(t)

    total_pend = len(pending)
    done_cnt = 0

    if cpu_tasks:
        max_w = int(workers) if int(workers) > 0 else max(1, (os.cpu_count() or 2) // 2)
        n_w = min(max_w, len(cpu_tasks))
        print(f"[{label}] dispatching {len(cpu_tasks)} CPU tasks across {n_w} worker(s)", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_w) as ex:
            futs = [
                ex.submit(dispatch_lhc_task, t, timeout_s, n_gpus, vram_gib)
                for t in cpu_tasks
            ]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                append_jsonl(jsonl_path, rec)
                results.append(rec)
                done_cnt += 1
                print(_format_progress(done_cnt, total_pend, rec), flush=True)

    if gpu_tasks:
        print(f"[{label}] dispatching {len(gpu_tasks)} GPU tasks sequentially (1 worker)", flush=True)
        for t in gpu_tasks:
            rec = dispatch_lhc_task(t, timeout_s, n_gpus, vram_gib)
            append_jsonl(jsonl_path, rec)
            results.append(rec)
            done_cnt += 1
            print(_format_progress(done_cnt, total_pend, rec), flush=True)

    return results


def _main() -> int:
    parser = argparse.ArgumentParser(description="Isolated LHC Ghost Loom subprocess worker.")
    parser.add_argument("--worker-payload", type=str, required=True)
    args = parser.parse_args()
    payload_path = Path(args.worker_payload)
    try:
        rec = _execute_worker_payload(payload_path)
    except Exception as exc:
        rec = {
            "status": "exception",
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(JSON_SENTINEL + json.dumps(rec), flush=True)
    return 0 if rec.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(_main())
