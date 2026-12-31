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
import multiprocessing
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


def probe_ram_gib() -> float:
    """Return available (or total) host RAM in GiB with safe fallback."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        try:
            avail_kb: float | None = None
            total_kb: float | None = None
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    avail_kb = float(line.split()[1])
                elif line.startswith("MemTotal:"):
                    total_kb = float(line.split()[1])
            chosen = avail_kb if (avail_kb is not None and avail_kb > 0.0) else total_kb
            if chosen is not None and chosen > 0.0:
                return float(chosen) / (1024.0 * 1024.0)
        except Exception:
            pass
    return 16.0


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


def _ensure_module_dir_on_pythonpath() -> None:
    d = str(MODULE_DIR)
    if d not in sys.path:
        sys.path.insert(0, d)
    cur = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if d not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([d] + parts) if parts else d


def plan_loom_workers(
    tasks: Sequence[Mapping[str, Any]],
    n_gpus: int,
    vram_gib: float | None,
    workers: int = 0,
    cpu_cores: int | None = None,
    ram_gib: float | None = None,
    is_gpu_batch: bool = False,
) -> tuple[int, int]:
    """Return (n_workers, omp_threads_per_worker) sized to CPU, RAM, and VRAM."""
    if not tasks:
        return 0, 1
    cores = max(1, int(cpu_cores if cpu_cores is not None else (os.cpu_count() or 1)))
    total = len(tasks)
    max_qb = max(_effective_patch_max_qb(t) for t in tasks)
    max_k = max(1, max(int(t.get("n_patches", 1)) for t in tasks))
    sv_gib = (float(max_k) * float(1 << max_qb) * 16.0) / float(1024 ** 3)

    if not is_gpu_batch:
        ram_avail = float(ram_gib) if (ram_gib is not None and float(ram_gib) > 0.0) else probe_ram_gib()
        ram_per_worker_gib = 0.35 + sv_gib
        ram_cap = max(1, int((ram_avail * 0.75) // ram_per_worker_gib))
        if int(workers) > 0:
            n_w = max(1, min(int(workers), total))
        else:
            cpu_target = max(1, cores - 1) if cores >= 4 else cores
            n_w = max(1, min(cpu_target, ram_cap, total))
        omp_threads = 1 if n_w >= max(2, cores // 2) else max(1, cores // n_w)
        return n_w, omp_threads

    gpu_count = max(1, int(n_gpus))
    vram_avail = float(vram_gib) if (vram_gib is not None and float(vram_gib) > 0.0) else 8.0
    vram_per_worker_gib = 0.65 + sv_gib
    per_gpu_vram_cap = max(1, int((vram_avail * 0.75) // vram_per_worker_gib))
    vram_cap = per_gpu_vram_cap * gpu_count

    if max_qb <= 20:
        tier_cap = min(6 * gpu_count, max(2, cores // 2))
    elif max_qb <= 24:
        tier_cap = min(4 * gpu_count, max(2, cores // 3))
    elif max_qb <= 26:
        tier_cap = 2 * gpu_count
    else:
        tier_cap = 1 * gpu_count

    if int(workers) > 0:
        n_w = max(1, min(int(workers), vram_cap, total))
    else:
        n_w = max(1, min(tier_cap, vram_cap, cores, total))
    omp_threads = 1 if n_w >= max(2, cores // 2) else max(1, cores // n_w)
    return n_w, omp_threads


def _gpu_memory_tier(task: Mapping[str, Any]) -> str:
    qb = _effective_patch_max_qb(task)
    if qb <= 20:
        return "small_le20q"
    if qb <= 24:
        return "med_21_24q"
    if qb <= 26:
        return "large_25_26q"
    return "xl_ge27q"


def _loom_pool_init(
    device: int,
    max_paging_qb: int | None,
    max_alloc_qb: int | None,
    omp_threads: int,
) -> None:
    """Persistent spawn-pool initializer: configure QRACK_* ONCE before importing pyqrack."""
    _ensure_module_dir_on_pythonpath()
    apply_pre_import_env(
        device=int(device),
        max_paging_qb=max_paging_qb,
        max_alloc_qb=max_alloc_qb,
        omp_threads=int(omp_threads),
    )
    import lhc_loom_engine  # noqa: F401, PLC0415


def _error_record_from_task(task: Mapping[str, Any], status: str, err_msg: str, wall_s: float = 0.0) -> dict[str, Any]:
    mode = str(task.get("mode", "lhc_loom_fwd"))
    return {
        "stage": str(task.get("stage", "custom")),
        "event_id": str(task["event"]["event_id"]),
        "data_source": str(task["event"]["source"]),
        "formulation": str(task.get("formulation", "thrust_2d")),
        "mode": mode,
        "gpu_mode": str(task.get("gpu_mode", "cpu")),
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
        "seam_theta_cap": 0.0 if mode == "exact_monolithic" else float(task.get("seam_theta_cap", 2.6)),
        "wall_time_s": round(float(wall_s), 4),
        "status": status,
        "error": err_msg,
    }


def _run_payload_dict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Run one LHC simulation payload inside an already-configured worker process."""
    device = int(payload["device"])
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


def _loom_pool_run(payload: dict[str, Any]) -> dict[str, Any]:
    """Executed inside an already-initialized persistent spawn pool worker."""
    t0 = time.perf_counter()
    try:
        return _run_payload_dict(payload)
    except Exception as exc:
        return _error_record_from_task(
            payload,
            status="exception",
            err_msg=f"{type(exc).__name__}: {exc}",
            wall_s=time.perf_counter() - t0,
        )


def _execute_worker_payload(payload_path: Path) -> dict[str, Any]:
    """Executed strictly inside an isolated child OS process."""
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    apply_pre_import_env(
        device=int(payload["device"]),
        max_paging_qb=payload.get("max_paging_qb"),
        max_alloc_qb=payload.get("max_alloc_qb"),
        omp_threads=payload.get("omp_threads", 1),
    )
    return _run_payload_dict(payload)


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


def _task_short_label(task: Mapping[str, Any]) -> str:
    ev = task.get("event", {})
    return f"{ev.get('event_id', '?')}:{task.get('formulation', '?')}:p={task.get('p', '?')}"


def _run_persistent_pool_batch(
    batch: Sequence[Mapping[str, Any]],
    *,
    device: int,
    eff_mode: str,
    n_workers: int,
    omp_threads: int,
    max_paging_qb: int | None,
    max_alloc_qb: int | None,
    timeout_s: float,
    n_gpus: int,
    vram_gib: float | None,
    jsonl_path: Path | str,
    label: str,
    tier_tag: str,
    done_start: int,
    total_pend: int,
    heartbeat_s: float = 15.0,
) -> list[dict[str, Any]]:
    """Execute a homogeneous batch in a persistent spawn pool with heartbeat & fallback."""
    out: list[dict[str, Any]] = []
    done_cnt = int(done_start)

    if len(batch) == 1 or int(n_workers) <= 1:
        if len(batch) == 1:
            t = batch[0]
            rec = dispatch_lhc_task(t, timeout_s, n_gpus, vram_gib)
            append_jsonl(jsonl_path, rec)
            out.append(rec)
            done_cnt += 1
            print(_format_progress(done_cnt, total_pend, rec), flush=True)
            return out

    # Prepare payloads sorted LPT-first by (p, nq) descending to avoid long-tail stragglers.
    lpt_tasks = sorted(
        batch,
        key=lambda t: (int(t.get("p", 0)), int(t["event"].get("nq", 0))),
        reverse=True,
    )
    payloads: list[dict[str, Any]] = []
    for t in lpt_tasks:
        pl = dict(t)
        pl["device"] = int(device)
        pl["gpu_mode"] = eff_mode
        pl.setdefault("max_paging_qb", max_paging_qb if int(device) >= 0 else None)
        pl.setdefault("max_alloc_qb", max_alloc_qb if int(device) >= 0 else None)
        pl.setdefault("omp_threads", int(omp_threads))
        payloads.append(pl)

    _ensure_module_dir_on_pythonpath()
    t_start = time.perf_counter()
    print(
        f"[{label}] dispatching {len(payloads)} {tier_tag} task(s) across "
        f"{int(n_workers)} persistent spawn worker(s) (dev={device}, omp={omp_threads})",
        flush=True,
    )
    ctx = multiprocessing.get_context("spawn")
    completed_keys: set[int] = set()
    remaining: list[dict[str, Any]] = []
    pool_failed = False
    try:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(n_workers),
            mp_context=ctx,
            initializer=_loom_pool_init,
            initargs=(int(device), max_paging_qb if int(device) >= 0 else None, max_alloc_qb if int(device) >= 0 else None, int(omp_threads)),
        ) as pool:
            pending: dict[concurrent.futures.Future[dict[str, Any]], dict[str, Any]] = {
                pool.submit(_loom_pool_run, pl): pl for pl in payloads
            }
            while pending:
                done, _ = concurrent.futures.wait(
                    list(pending.keys()),
                    timeout=max(1.0, float(heartbeat_s)),
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                if not done:
                    elapsed = time.perf_counter() - t_start
                    active = [_task_short_label(pl) for pl in list(pending.values())[:3]]
                    print(
                        f"[{label}] heartbeat ({tier_tag}): {done_cnt}/{total_pend} done, "
                        f"in_flight={len(pending)}, elapsed={elapsed:.1f}s, active={active}",
                        flush=True,
                    )
                    continue
                for fut in done:
                    pl = pending.pop(fut)
                    rec = fut.result()
                    completed_keys.add(id(pl))
                    append_jsonl(jsonl_path, rec)
                    out.append(rec)
                    done_cnt += 1
                    print(_format_progress(done_cnt, total_pend, rec), flush=True)
    except concurrent.futures.process.BrokenProcessPool as exc:
        pool_failed = True
        remaining = [pl for pl in payloads if id(pl) not in completed_keys]
        print(
            f"[{label}] WARNING: persistent pool broke ({exc}); falling back to "
            f"per-task subprocess dispatch for {len(remaining)} remaining task(s).",
            flush=True,
        )

    if pool_failed and remaining:
        for pl in remaining:
            rec = dispatch_lhc_task(pl, timeout_s, n_gpus, vram_gib)
            append_jsonl(jsonl_path, rec)
            out.append(rec)
            done_cnt += 1
            print(_format_progress(done_cnt, total_pend, rec), flush=True)

    return out


def run_lhc_sweep(
    tasks: Sequence[Mapping[str, Any]],
    jsonl_path: Path | str = DEFAULT_JSONL_PATH,
    workers: int = 0,
    resume: bool = False,
    timeout_s: float = 3600.0,
    label: str = "sweep",
) -> list[dict[str, Any]]:
    """Run a batch of LHC tasks using autoscaled persistent spawn pools with live progress."""
    n_gpus, vram_gib = probe_gpu_vram_gib()
    ram_gib = probe_ram_gib()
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
        f"gpus={n_gpus} vram={vram_gib} ram={ram_gib:.1f}GiB",
        flush=True,
    )
    if not pending:
        return results

    cpu_tasks: list[Mapping[str, Any]] = []
    gpu_tiers: dict[str, list[Mapping[str, Any]]] = {}
    for t in pending:
        dev, _ = route_task_device(t, n_gpus=n_gpus)
        if dev >= 0:
            tier = _gpu_memory_tier(t)
            gpu_tiers.setdefault(tier, []).append(t)
        else:
            cpu_tasks.append(t)

    total_pend = len(pending)
    done_cnt = 0

    if cpu_tasks:
        n_w, omp = plan_loom_workers(
            cpu_tasks, n_gpus=0, vram_gib=None, workers=workers, ram_gib=ram_gib, is_gpu_batch=False
        )
        batch_recs = _run_persistent_pool_batch(
            cpu_tasks,
            device=-1,
            eff_mode="cpu",
            n_workers=n_w,
            omp_threads=omp,
            max_paging_qb=None,
            max_alloc_qb=None,
            timeout_s=timeout_s,
            n_gpus=n_gpus,
            vram_gib=vram_gib,
            jsonl_path=jsonl_path,
            label=label,
            tier_tag="CPU",
            done_start=done_cnt,
            total_pend=total_pend,
        )
        results.extend(batch_recs)
        done_cnt += len(batch_recs)

    tier_order = ("small_le20q", "med_21_24q", "large_25_26q", "xl_ge27q")
    max_pg, max_al = choose_paging_qb(vram_gib)
    for tier in tier_order:
        t_tasks = gpu_tiers.get(tier)
        if not t_tasks:
            continue
        n_w, omp = plan_loom_workers(
            t_tasks, n_gpus=n_gpus, vram_gib=vram_gib, workers=workers, ram_gib=ram_gib, is_gpu_batch=True
        )
        if n_gpus <= 1 or len(t_tasks) == 1:
            batch_recs = _run_persistent_pool_batch(
                t_tasks,
                device=0,
                eff_mode="single",
                n_workers=n_w,
                omp_threads=omp,
                max_paging_qb=max_pg,
                max_alloc_qb=max_al,
                timeout_s=timeout_s,
                n_gpus=n_gpus,
                vram_gib=vram_gib,
                jsonl_path=jsonl_path,
                label=label,
                tier_tag=f"GPU/{tier}",
                done_start=done_cnt,
                total_pend=total_pend,
            )
            results.extend(batch_recs)
            done_cnt += len(batch_recs)
        else:
            # Multi-GPU: split tier across per-device pools (zero Manager overhead).
            per_dev_w = max(1, n_w // n_gpus)
            shards = [t_tasks[d::n_gpus] for d in range(n_gpus) if t_tasks[d::n_gpus]]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(shards)) as dev_ex:
                futs = [
                    dev_ex.submit(
                        _run_persistent_pool_batch,
                        shard,
                        device=d_idx,
                        eff_mode="single",
                        n_workers=min(per_dev_w, len(shard)),
                        omp_threads=omp,
                        max_paging_qb=max_pg,
                        max_alloc_qb=max_al,
                        timeout_s=timeout_s,
                        n_gpus=n_gpus,
                        vram_gib=vram_gib,
                        jsonl_path=jsonl_path,
                        label=label,
                        tier_tag=f"GPU{d_idx}/{tier}",
                        done_start=done_cnt,
                        total_pend=total_pend,
                    )
                    for d_idx, shard in enumerate(shards)
                ]
                for fut in futs:
                    shard_recs = fut.result()
                    results.extend(shard_recs)
                    done_cnt += len(shard_recs)

    assert "pyqrack" not in sys.modules, "Coordinator leaked pyqrack import!"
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
