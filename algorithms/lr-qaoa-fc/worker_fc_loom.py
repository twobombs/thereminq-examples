#!/usr/bin/env python3
"""Execution-mode dispatcher (single / multi / cpu) and IPC coordinator for FC Ghost Loom.

Strictly ASCII-only module. NEVER imports ``pyqrack`` at module import time:
all ``QRACK_*`` environment variables are set strictly BEFORE importing ``pyqrack``
inside isolated worker subprocesses.

Modes:
  - ``single``: One isolated worker subprocess pinned to device=0 (auto-routed to
                CPU device=-1 for patches <= 16Q unless --no-auto-cpu, or when no
                GPU OpenCL device is present). All K patches stay resident in VRAM.
  - ``multi``:  Spawns K isolated OS subprocesses (one per patch P_a) via spawn
                context, pinning each to QRACK_OCL_DEFAULT_DEVICE=dev_a. Exchanges
                m_j^(k) via POSIX SharedMemory synchronized by TWO Barrier(K)
                barriers per Trotter layer.
  - ``cpu``:    Forces device=-1 for all patches.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
NATIVE_LRQAOA_DIR = MODULE_DIR.parent / "lr-qaoa"
DEFAULT_OUTPUT_DIR = MODULE_DIR / "outputs"
DEFAULT_JSONL_PATH = DEFAULT_OUTPUT_DIR / "telemetry_fc_loom.jsonl"
DEFAULT_PARQUET_PATH = DEFAULT_OUTPUT_DIR / "telemetry_fc_loom.parquet"
JSON_SENTINEL = "__FC_LOOM_JSON__"

if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
if str(NATIVE_LRQAOA_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_LRQAOA_DIR))

import lrqaoa_io as _io  # noqa: E402
from fc_partition import (  # noqa: E402
    FCPartition,
    load_fc_problem,
    partition_fc_graph,
    reconstruct_bitstrings,
)

# Deduplication keys (Plan Phase 4 + gamma_sign so Gate B never overwrites forward runs).
DEDUP_KEYS: tuple[str, ...] = (
    "mode",
    "gpu_mode",
    "nq",
    "p",
    "delta",
    "partition_method",
    "n_patches",
    "bridge_bonds",
    "lambda_loom",
    "gamma_sign",
)


def choose_paging_qb(vram_gib: float | None) -> tuple[int, int]:
    """Return ``(max_paging_qb, max_alloc_qb)`` sized to available VRAM."""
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


def probe_opencl_devices_subprocess(timeout_s: float = 15.0) -> list[dict[str, Any]]:
    """Probe OpenCL devices in a short subprocess so coordinator stays pyqrack-free."""
    code = (
        "import json\n"
        "try:\n"
        "    import pyqrack\n"
        "    devs = []\n"
        "    if hasattr(pyqrack, 'QrackSystem'):\n"
        "        qsys = pyqrack.QrackSystem()\n"
        "        cnt = int(qsys.get_device_count()) if hasattr(qsys, 'get_device_count') else 0\n"
        "        for i in range(cnt):\n"
        "            info = {'id': i, 'name': '', 'max_alloc_gib': 0.0, 'is_cpu': False}\n"
        "            if hasattr(qsys, 'get_device_context'):\n"
        "                info['name'] = str(qsys.get_device_context(i))\n"
        "            devs.append(info)\n"
        "    print('__DEV_JSON__' + json.dumps(devs))\n"
        "except Exception:\n"
        "    print('__DEV_JSON__[]')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith("__DEV_JSON__"):
                return list(json.loads(line[len("__DEV_JSON__") :]))
    except Exception:
        return []
    return []


def probe_gpu_vram_gib() -> tuple[int, float | None]:
    """Detect GPU count and per-GPU VRAM (GiB) without importing pyqrack or CUDA libs."""
    # Prefer nvidia-smi CLI if present (pure OS call, zero CUDA/ROCm Python dependency).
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


def apply_pre_import_env(
    device: int,
    max_paging_qb: int | None = None,
    max_alloc_qb: int | None = None,
    omp_threads: int | None = None,
) -> dict[str, str]:
    """Set QRACK_* environment variables strictly BEFORE importing pyqrack."""
    if "pyqrack" in sys.modules:
        raise RuntimeError(
            "pyqrack was already imported before pre-import QRACK_* environment setup!"
        )
    dev_str = str(int(device))
    env_map = {
        "QRACK_OCL_DEFAULT_DEVICE": dev_str,
        "QRACK_DEFAULT_DEVICE": dev_str,
        "QRACK_QPAGER_DEVICES": dev_str,
        "QRACK_QUNITMULTI_DEVICES": dev_str,
        "QRACK_DISABLE_QUNIT_FIDELITY_GUARD": "1",
        "LRQAOA_FC_USE_CPU": "1" if int(device) < 0 else "0",
    }
    if max_paging_qb is not None:
        env_map["QRACK_MAX_PAGING_QB"] = str(int(max_paging_qb))
    if max_alloc_qb is not None:
        env_map["QRACK_MAX_ALLOC_QB"] = str(int(max_alloc_qb))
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
        else:
            vals.append(v)
    return tuple(vals)


def deduplicate_fc_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate telemetry rows by Plan Phase 4 keys, preferring latest status=='ok'."""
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
            str(r.get("mode", "")),
            int(r.get("nq", 0)),
            int(r.get("p", 0)),
            int(r.get("n_patches", 0)),
            int(r.get("bridge_bonds", 0)),
            str(r.get("gpu_mode", "")),
        )
    )
    return out


def append_fc_telemetry(jsonl_path: Path | str, record: Mapping[str, Any]) -> None:
    """Append one telemetry record atomically as JSONL."""
    rec = dict(record)
    rec.setdefault("timestamp_utc", dt.datetime.now(dt.timezone.utc).isoformat())
    _io.append_jsonl(jsonl_path, rec)


def consolidate_fc_parquet(
    jsonl_path: Path | str = DEFAULT_JSONL_PATH,
    parquet_path: Path | str = DEFAULT_PARQUET_PATH,
    deduplicate: bool = True,
) -> Path:
    """Consolidate telemetry JSONL into deduplicated Parquet file."""
    import pandas as pd  # noqa: PLC0415

    rows = _io.load_jsonl(jsonl_path)
    if deduplicate:
        rows = deduplicate_fc_rows(rows)
    out = Path(parquet_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        pd.DataFrame().to_parquet(out, index=False)
        return out
    # Normalize list columns to JSON strings if mixed types would break pyarrow.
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


def _multi_patch_worker(
    patch_id: int,
    device: int,
    max_paging_qb: int | None,
    max_alloc_qb: int | None,
    shm_name: str,
    nq: int,
    anchor: int,
    active_nodes: list[int],
    patch_nodes: list[int],
    node_to_local: dict[int, int],
    anchor_weight_map: dict[int, float],
    local_intra: list[tuple[int, int, float]],
    loom_adj_local: dict[int, list[tuple[int, float]]],
    max_weight: float,
    betas: np.ndarray,
    gammas: np.ndarray,
    mode: str,
    lambda_loom: float,
    gamma_sign: float,
    alpha: float,
    t_max: int,
    tol: float,
    shots: int,
    barrier_write: Any,
    barrier_read: Any,
    result_queue: Any,
) -> None:
    """Isolated OS subprocess driving a single patch P_a via POSIX SharedMemory + 2 barriers."""
    try:
        apply_pre_import_env(
            device=device,
            max_paging_qb=max_paging_qb,
            max_alloc_qb=max_alloc_qb,
        )
        # Lazy import strictly AFTER pre-import env configuration.
        import pyqrack  # noqa: PLC0415
        from fc_loom_engine import (  # noqa: PLC0415
            apply_rzz,
            exact_zz_expectation,
            make_patch_simulator,
            read_patch_magnetizations,
            sample_patch_shots,
        )

        pauli_x = pyqrack.Pauli.PauliX
        pauli_z = pyqrack.Pauli.PauliZ
        is_opencl = device >= 0
        n_loc = len(patch_nodes)
        p = len(betas)
        sp = float(gamma_sign)
        lam = float(lambda_loom)

        shm = shared_memory.SharedMemory(name=shm_name)
        m_shared = np.ndarray((nq,), dtype=np.float64, buffer=shm.buf)

        def _run_one_pass(
            preset_m: np.ndarray | None,
            do_zz: bool,
            do_shots: bool,
        ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None, list[float], list[float], int, int]:
            sim = make_patch_simulator(
                qubit_count=n_loc,
                is_opencl=is_opencl,
                is_schmidt_decompose=True,
                is_stabilizer_hybrid=False,
                is_tensor_network=False,
            )
            for loc in range(n_loc):
                sim.h(loc)

            m_rec_loc = np.zeros((p, n_loc), dtype=np.float64)
            m_mid_loc = np.zeros((p, n_loc), dtype=np.float64)
            layer_m_stats: list[float] = []
            layer_h_stats: list[float] = []
            n_rzz = 0
            n_rz = 0

            for k in range(p):
                # 1. Read local m_j^(k) and write to POSIX shared memory.
                m_loc = read_patch_magnetizations(sim, n_loc)
                m_rec_loc[k] = m_loc
                for loc, gn in enumerate(patch_nodes):
                    m_shared[gn] = m_loc[loc]
                if patch_id == 0:
                    m_shared[anchor] = 1.0

                # Barrier 1: all patches finished writing m_j^(k).
                barrier_write.wait()
                m_snap = m_shared.copy()
                # Barrier 2: all patches finished reading before next layer overwrites shm.
                barrier_read.wait()

                m_drive = m_snap if preset_m is None else preset_m[k]
                g_scale = sp * 2.0 * float(gammas[k]) / max_weight
                b_angle = -2.0 * float(betas[k])

                max_h_loc = 0.0
                for loc, gn in enumerate(patch_nodes):
                    hi = float(anchor_weight_map.get(gn, 0.0))
                    if lam != 0.0:
                        for v, w in loom_adj_local[gn]:
                            hi += lam * float(w) * float(m_drive[v])
                    if abs(hi) > max_h_loc:
                        max_h_loc = abs(hi)
                    if abs(hi) > 1e-15:
                        sim.r(pauli_z, g_scale * hi, loc)
                        n_rz += 1

                for u_loc, v_loc, w in local_intra:
                    apply_rzz(sim, u_loc, v_loc, g_scale * w, pauli_z)
                    n_rzz += 1

                for loc in range(n_loc):
                    sim.r(pauli_x, b_angle, loc)

                # Post-layer magnetization for time-centered midpoint field (Mode 2).
                m_post_loc = read_patch_magnetizations(sim, n_loc)
                m_mid_loc[k] = 0.5 * (m_loc + m_post_loc)

                layer_m_stats.append(float(np.mean(np.abs(m_drive[active_nodes]))))
                layer_h_stats.append(max_h_loc)

            # Final post-layer-(p-1) magnetizations.
            m_fin_loc = read_patch_magnetizations(sim, n_loc)
            intra_zz = 0.0
            if do_zz:
                for u_loc, v_loc, w in local_intra:
                    intra_zz += w * exact_zz_expectation(sim, u_loc, v_loc)
            bits_loc = sample_patch_shots(sim, n_loc, shots) if (do_shots and shots > 0) else None
            return m_mid_loc, m_fin_loc, float(intra_zz), bits_loc, layer_m_stats, layer_h_stats, n_rzz, n_rz

        # Mode 1 forward pass (also initializes Mode 2).
        if mode == "fc_loom_fwd":
            m_rec_loc, m_fin_loc, intra_zz, bits_loc, lm, lh, n_rzz, n_rz = _run_one_pass(
                preset_m=None, do_zz=True, do_shots=(shots > 0)
            )
            iters_done = 1
            cur_alpha = float(alpha)
            final_res = 0.0
            res_hist: list[float] = []
            converged = True
        else:
            # Mode 2 self-consistent loop synchronized across all K workers via SharedMemory.
            init_m_loc, _, _, _, _, _, _, _ = _run_one_pass(
                preset_m=None, do_zz=False, do_shots=False
            )
            # We need full (p, nq) trajectory; share one layer at a time through m_shared.
            m_curr = np.zeros((p, nq), dtype=np.float64)
            m_curr[:, anchor] = 1.0
            for k in range(p):
                for loc, gn in enumerate(patch_nodes):
                    m_shared[gn] = init_m_loc[k, loc]
                if patch_id == 0:
                    m_shared[anchor] = 1.0
                barrier_write.wait()
                m_curr[k] = m_shared.copy()
                barrier_read.wait()

            cur_alpha = float(alpha)
            prev_res = float("inf")
            final_res = float("inf")
            res_hist = []
            converged = False
            iters_done = 0

            for t_idx in range(1, int(t_max) + 1):
                iters_done = t_idx
                step_m_loc, _, _, _, _, _, _, _ = _run_one_pass(
                    preset_m=m_curr, do_zz=False, do_shots=False
                )
                m_tilde = np.zeros((p, nq), dtype=np.float64)
                m_tilde[:, anchor] = 1.0
                for k in range(p):
                    for loc, gn in enumerate(patch_nodes):
                        m_shared[gn] = step_m_loc[k, loc]
                    if patch_id == 0:
                        m_shared[anchor] = 1.0
                    barrier_write.wait()
                    m_tilde[k] = m_shared.copy()
                    barrier_read.wait()

                raw_res = float(np.max(np.abs(m_tilde[:, active_nodes] - m_curr[:, active_nodes])))
                if t_idx > 1 and raw_res > prev_res + 1e-12:
                    cur_alpha = min(cur_alpha, 0.2)
                m_next = (1.0 - cur_alpha) * m_curr + cur_alpha * m_tilde
                m_next[:, anchor] = 1.0
                step_res = float(np.max(np.abs(m_next[:, active_nodes] - m_curr[:, active_nodes])))
                res_hist.append(round(raw_res, 8))
                final_res = raw_res
                m_curr = m_next
                prev_res = raw_res
                if raw_res < float(tol) or step_res < float(tol):
                    converged = True
                    break

            m_rec_loc, m_fin_loc, intra_zz, bits_loc, lm, lh, n_rzz, n_rz = _run_one_pass(
                preset_m=m_curr, do_zz=True, do_shots=(shots > 0)
            )

        shm.close()
        result_queue.put(
            {
                "ok": True,
                "patch_id": patch_id,
                "patch_nodes": patch_nodes,
                "m_final_loc": m_fin_loc.tolist(),
                "intra_zz_sum": intra_zz,
                "bits_loc": bits_loc,
                "layer_mean_abs_m": lm,
                "layer_max_abs_h": lh,
                "n_rzz_gates": n_rzz,
                "n_rz_gates": n_rz,
                "loom_iterations": iters_done,
                "loom_alpha_final": cur_alpha,
                "loom_residual": final_res,
                "loom_residual_history": res_hist,
                "loom_converged": converged,
                "device": device,
            }
        )
    except Exception as exc:
        result_queue.put({"ok": False, "patch_id": patch_id, "error": repr(exc)})


def _run_multi_ipc(
    G: Any,
    max_cut: float,
    partition: FCPartition,
    mode: str,
    p: int,
    delta: float,
    lambda_loom: float,
    gamma_sign: float,
    shots: int,
    alpha: float,
    t_max: int,
    tol: float,
    auto_cpu: bool,
    max_paging_qb: int | None,
    max_alloc_qb: int | None,
) -> dict[str, Any]:
    """Coordinate K spawned OS worker subprocesses via POSIX SharedMemory + 2 barriers."""
    n_gpus, _vram = probe_gpu_vram_gib()
    betas, gammas = _io.linear_ramp_schedule(int(p), float(delta))
    k_patches = partition.n_patches
    nq = partition.nq

    ctx = mp.get_context("spawn")
    barrier_write = ctx.Barrier(k_patches)
    barrier_read = ctx.Barrier(k_patches)
    result_queue = ctx.Queue()

    shm_bytes = nq * np.dtype(np.float64).itemsize
    shm = shared_memory.SharedMemory(create=True, size=shm_bytes)
    t0 = time.perf_counter()
    procs: list[mp.Process] = []
    try:
        m_arr = np.ndarray((nq,), dtype=np.float64, buffer=shm.buf)
        m_arr[:] = 0.0
        m_arr[partition.anchor] = 1.0

        for pid in range(k_patches):
            p_size = len(partition.patches[pid])
            if (auto_cpu and p_size <= 16) or n_gpus <= 0:
                dev = -1
            else:
                dev = pid % n_gpus

            local_intra = [
                (partition.node_to_local[u], partition.node_to_local[v], float(w))
                for u, v, w in partition.intra_edges_by_patch[pid]
                if abs(w) > 1e-12
            ]
            loom_adj_loc = {
                gn: list(partition.loom_adj[gn]) for gn in partition.patches[pid]
            }
            proc = ctx.Process(
                target=_multi_patch_worker,
                args=(
                    pid,
                    dev,
                    max_paging_qb,
                    max_alloc_qb,
                    shm.name,
                    nq,
                    partition.anchor,
                    list(partition.active_nodes),
                    list(partition.patches[pid]),
                    dict(partition.node_to_local),
                    {gn: float(partition.anchor_weight_map[gn]) for gn in partition.patches[pid]},
                    local_intra,
                    loom_adj_loc,
                    float(partition.max_weight),
                    betas,
                    gammas,
                    mode,
                    float(lambda_loom),
                    float(gamma_sign),
                    float(alpha),
                    int(t_max),
                    float(tol),
                    int(shots),
                    barrier_write,
                    barrier_read,
                    result_queue,
                ),
            )
            proc.start()
            procs.append(proc)

        results: dict[int, dict[str, Any]] = {}
        for _ in range(k_patches):
            item = result_queue.get(timeout=300)
            if not item.get("ok"):
                raise RuntimeError(f"IPC patch worker {item.get('patch_id')} failed: {item.get('error')}")
            results[int(item["patch_id"])] = item

        for proc in procs:
            proc.join(timeout=30)
            if proc.exitcode not in (0, None):
                raise RuntimeError(f"IPC patch worker exited with code {proc.exitcode}")
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        shm.close()
        shm.unlink()

    # Reconstruct observables strictly in coordinator.
    m_final = np.zeros(nq, dtype=np.float64)
    m_final[partition.anchor] = 1.0
    intra_zz_sum = 0.0
    n_rzz = 0
    n_rz = 0
    devices_used: list[int] = []
    patch_bits: list[np.ndarray] = []

    for pid in range(k_patches):
        r = results[pid]
        for loc, gn in enumerate(r["patch_nodes"]):
            m_final[int(gn)] = float(r["m_final_loc"][loc])
        intra_zz_sum += float(r["intra_zz_sum"])
        n_rzz += int(r["n_rzz_gates"])
        n_rz += int(r["n_rz_gates"])
        devices_used.append(int(r["device"]))
        if shots > 0:
            patch_bits.append(r["bits_loc"])

    from fc_loom_engine import evaluate_factorized_energy, evaluate_shots_metrics  # noqa: PLC0415

    exp_cut_fac, r_fac = evaluate_factorized_energy(
        partition=partition,
        m_final=m_final,
        intra_zz_sum=intra_zz_sum,
        bridge_zz_sum=0.0,
        max_cut=max_cut,
    )
    bits = (
        reconstruct_bitstrings(patch_bits, partition)
        if shots > 0
        else np.empty((0, nq), dtype=np.uint8)
    )
    s_metrics = evaluate_shots_metrics(bits, G, max_cut, int(shots))
    wall = time.perf_counter() - t0

    r0 = results[0]
    layer_max_h = [
        max(float(results[pid]["layer_max_abs_h"][k]) for pid in range(k_patches))
        for k in range(int(p))
    ]
    used_gpu = any(d >= 0 for d in devices_used)

    return {
        "mode": mode,
        "solver_classification": (
            "circuit_faithful" if mode == "fc_loom_fwd" else "mean_field_trajectory"
        ),
        "gpu_mode": "multi",
        "used_gpu": bool(used_gpu),
        "ipc_devices": devices_used,
        "ipc_shm_bytes": int(shm_bytes),
        "nq": nq,
        "anchor": partition.anchor,
        "p": int(p),
        "delta": float(delta),
        "gamma_sign": float(gamma_sign),
        "lambda_loom": float(lambda_loom),
        "partition_method": partition.partition_method,
        "n_patches": k_patches,
        "patch_sizes": partition.patch_sizes,
        "bridge_bonds": 0,
        "n_exact_edges": partition.exact_edge_count,
        "n_loom_edges": len(partition.loom_edges),
        "exact_weight_frac": round(partition.exact_weight_fraction, 6),
        "shots": int(shots),
        "n_rzz_gates": int(n_rzz),
        "n_rz_gates": int(n_rz),
        "expected_cut_factorized": float(exp_cut_fac),
        "r_factorized": r_fac,
        "r_eff_factorized": (
            _io.compute_r_eff(r_fac, s_metrics["r_rand_3sigma"])
            if r_fac is not None
            else None
        ),
        "r_shots": s_metrics["r_shots"],
        "r_best": s_metrics["r_best"],
        "r_eff": s_metrics["r_eff"],
        "r_rand_mean": s_metrics["r_rand_mean"],
        "r_rand_sigma": s_metrics["r_rand_sigma"],
        "r_rand_3sigma": s_metrics["r_rand_3sigma"],
        "chi_seam": None,
        "layer_mean_abs_m": [round(float(x), 6) for x in r0["layer_mean_abs_m"]],
        "layer_max_abs_h": [round(float(x), 6) for x in layer_max_h],
        "loom_iterations": int(r0["loom_iterations"]),
        "loom_alpha_final": float(r0["loom_alpha_final"]),
        "loom_residual": float(r0["loom_residual"]),
        "loom_residual_history": r0["loom_residual_history"],
        "loom_converged": bool(r0["loom_converged"]),
        "wall_time_s": round(wall, 6),
        "status": "ok",
    }


def dispatch_fc_run(
    nq: int,
    p: int,
    mode: str = "fc_loom_fwd",
    gpu_mode: str = "single",
    delta: float | None = None,
    n_patches: int = 3,
    max_patch_qb: int | None = None,
    partition_method: str = "max_weight_kl",
    bridge_bonds: int = 0,
    max_bonds: int = 6,
    base_mode: str = "fc_loom_fwd",
    lambda_loom: float = 1.0,
    gamma_sign: float = 1.0,
    shots: int = 1000,
    alpha: float = 0.4,
    t_max: int = 8,
    tol: float = 1e-4,
    seed: int = 42,
    auto_cpu: bool = True,
    dataset_dir: Path | str | None = None,
    out_jsonl: Path | str | None = None,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Dispatch an isolated FC Ghost Loom run via subprocess (single/cpu) or IPC (multi)."""
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal-worker",
        "--nq", str(int(nq)),
        "--p", str(int(p)),
        "--mode", str(mode),
        "--gpu-mode", str(gpu_mode),
        "--n-patches", str(int(n_patches)),
        "--partition-method", str(partition_method),
        "--bridge-bonds", str(int(bridge_bonds)),
        "--max-bonds", str(int(max_bonds)),
        "--base-mode", str(base_mode),
        "--lambda-loom", str(float(lambda_loom)),
        "--gamma-sign", str(float(gamma_sign)),
        "--shots", str(int(shots)),
        "--alpha", str(float(alpha)),
        "--t-max", str(int(t_max)),
        "--tol", str(float(tol)),
        "--seed", str(int(seed)),
    ]
    if delta is not None:
        cmd.extend(["--delta", str(float(delta))])
    if max_patch_qb is not None:
        cmd.extend(["--max-patch-qb", str(int(max_patch_qb))])
    if not auto_cpu:
        cmd.append("--no-auto-cpu")
    if dataset_dir is not None:
        cmd.extend(["--dataset-dir", str(dataset_dir)])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        rec = {
            "mode": mode,
            "gpu_mode": gpu_mode,
            "nq": int(nq),
            "p": int(p),
            "delta": float(delta if delta is not None else _io.default_paper_delta("FC", nq)),
            "partition_method": partition_method,
            "n_patches": int(n_patches),
            "bridge_bonds": int(bridge_bonds),
            "lambda_loom": float(lambda_loom),
            "gamma_sign": float(gamma_sign),
            "status": "timeout",
        }
        if out_jsonl is not None:
            append_fc_telemetry(out_jsonl, rec)
        return rec

    rec = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(JSON_SENTINEL):
            rec = json.loads(line[len(JSON_SENTINEL) :])
            break
    if rec is None:
        rec = {
            "mode": mode,
            "gpu_mode": gpu_mode,
            "nq": int(nq),
            "p": int(p),
            "delta": float(delta if delta is not None else _io.default_paper_delta("FC", nq)),
            "partition_method": partition_method,
            "n_patches": int(n_patches),
            "bridge_bonds": int(bridge_bonds),
            "lambda_loom": float(lambda_loom),
            "gamma_sign": float(gamma_sign),
            "status": f"error_exit_{proc.returncode}",
            "stderr_tail": proc.stderr[-500:],
        }

    if out_jsonl is not None:
        append_fc_telemetry(out_jsonl, rec)
    return rec


def _run_internal_worker(args: argparse.Namespace) -> dict[str, Any]:
    delta = float(args.delta) if args.delta is not None else _io.default_paper_delta("FC", args.nq)
    G, _opt, max_cut = load_fc_problem(args.nq, dataset_dir=args.dataset_dir, clone_if_missing=False)
    partition = partition_fc_graph(
        G,
        n_patches=args.n_patches,
        max_patch_qb=args.max_patch_qb,
        bridge_bonds=args.bridge_bonds if args.mode == "fc_loom_bridge" else 0,
        method=args.partition_method,
        seed=args.seed,
    )

    n_gpus, vram_gib = probe_gpu_vram_gib()
    paging_qb, alloc_qb = choose_paging_qb(vram_gib)
    auto_cpu = not bool(args.no_auto_cpu)
    largest_patch = max(partition.patch_sizes)

    # VRAM pre-flight check for single-GPU large patches.
    sv_bytes = sum((1 << len(p_nodes)) * 8 for p_nodes in partition.patches)
    sv_gib = sv_bytes / (1024.0 ** 3)
    if args.gpu_mode == "single" and n_gpus > 0 and vram_gib is not None:
        if sv_gib > 0.90 * vram_gib:
            return {
                "mode": args.mode,
                "gpu_mode": args.gpu_mode,
                "nq": args.nq,
                "p": args.p,
                "delta": delta,
                "partition_method": args.partition_method,
                "n_patches": args.n_patches,
                "bridge_bonds": args.bridge_bonds,
                "lambda_loom": args.lambda_loom,
                "gamma_sign": args.gamma_sign,
                "status": "skipped_vram",
                "est_sv_gib": round(sv_gib, 3),
                "avail_vram_gib": round(vram_gib, 3),
            }

    if args.gpu_mode == "multi" and args.mode in {"fc_loom_fwd", "fc_loom_sc"}:
        res = _run_multi_ipc(
            G=G,
            max_cut=max_cut,
            partition=partition,
            mode=args.mode,
            p=args.p,
            delta=delta,
            lambda_loom=args.lambda_loom,
            gamma_sign=args.gamma_sign,
            shots=args.shots,
            alpha=args.alpha,
            t_max=args.t_max,
            tol=args.tol,
            auto_cpu=auto_cpu,
            max_paging_qb=paging_qb,
            max_alloc_qb=alloc_qb,
        )
        res["est_sv_gib"] = round(sv_gib, 6)
        return res

    # single / cpu path (also used for fc_loom_bridge).
    if args.gpu_mode == "cpu":
        dev = -1
    elif (auto_cpu and largest_patch <= 16) or n_gpus <= 0:
        dev = -1
    else:
        dev = 0

    apply_pre_import_env(
        device=dev,
        max_paging_qb=paging_qb if dev >= 0 else None,
        max_alloc_qb=alloc_qb if dev >= 0 else None,
    )
    is_opencl = dev >= 0

    from fc_loom_engine import run_fc_loom_fwd, run_fc_loom_sc  # noqa: PLC0415
    from fc_bridge_loom import run_fc_loom_bridge  # noqa: PLC0415

    if args.mode == "fc_loom_fwd":
        res = run_fc_loom_fwd(
            G, max_cut, partition, args.p, delta,
            lambda_loom=args.lambda_loom, gamma_sign=args.gamma_sign,
            shots=args.shots, is_opencl=is_opencl, seed=args.seed,
        )
    elif args.mode == "fc_loom_sc":
        res = run_fc_loom_sc(
            G, max_cut, partition, args.p, delta,
            lambda_loom=args.lambda_loom, gamma_sign=args.gamma_sign,
            shots=args.shots, is_opencl=is_opencl,
            alpha=args.alpha, t_max=args.t_max, tol=args.tol, seed=args.seed,
        )
    else:
        res = run_fc_loom_bridge(
            G, max_cut, partition, args.p, delta,
            max_bonds=args.max_bonds, base_mode=args.base_mode,
            lambda_loom=args.lambda_loom, gamma_sign=args.gamma_sign,
            shots=args.shots, is_opencl=is_opencl,
            alpha=args.alpha, t_max=args.t_max, tol=args.tol, seed=args.seed,
        )

    res["gpu_mode"] = str(args.gpu_mode)
    res["effective_device"] = int(dev)
    res["est_sv_gib"] = round(sv_gib, 6)
    res["timestamp_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    return res


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="ThereminQ Modular FC Ghost Loom worker CLI")
    ap.add_argument("--nq", type=int, required=True, help="FC problem width N_q")
    ap.add_argument("--p", type=int, required=True, help="LR-QAOA depth p")
    ap.add_argument("--delta", type=float, default=None, help="Ramp slope Delta (default: paper ramp)")
    ap.add_argument(
        "--mode",
        choices=["fc_loom_fwd", "fc_loom_sc", "fc_loom_bridge"],
        default="fc_loom_fwd",
    )
    ap.add_argument(
        "--gpu-mode",
        choices=["single", "multi", "cpu"],
        default="single",
        help="Execution topology: single (Colab GPU), multi (multi-GPU IPC), cpu (device=-1)",
    )
    ap.add_argument("--n-patches", type=int, default=3)
    ap.add_argument("--max-patch-qb", type=int, default=None)
    ap.add_argument("--partition-method", choices=["max_weight_kl", "sequential"], default="max_weight_kl")
    ap.add_argument("--bridge-bonds", type=int, default=0)
    ap.add_argument("--max-bonds", type=int, default=6)
    ap.add_argument("--base-mode", choices=["fc_loom_fwd", "fc_loom_sc"], default="fc_loom_fwd")
    ap.add_argument("--lambda-loom", type=float, default=1.0)
    ap.add_argument("--gamma-sign", type=float, default=1.0)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--t-max", type=int, default=8)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-auto-cpu", action="store_true", help="Do not auto-route <=16Q patches to CPU")
    ap.add_argument("--dataset-dir", type=str, default=None)
    ap.add_argument("--out-jsonl", type=str, default=None)
    ap.add_argument("--consolidate-parquet", type=str, default=None)
    ap.add_argument("--internal-worker", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.internal_worker:
        rec = _run_internal_worker(args)
        print(JSON_SENTINEL + json.dumps(rec))
        return 0 if rec.get("status") in {"ok", "skipped_vram"} else 1

    rec = dispatch_fc_run(
        nq=args.nq,
        p=args.p,
        mode=args.mode,
        gpu_mode=args.gpu_mode,
        delta=args.delta,
        n_patches=args.n_patches,
        max_patch_qb=args.max_patch_qb,
        partition_method=args.partition_method,
        bridge_bonds=args.bridge_bonds,
        max_bonds=args.max_bonds,
        base_mode=args.base_mode,
        lambda_loom=args.lambda_loom,
        gamma_sign=args.gamma_sign,
        shots=args.shots,
        alpha=args.alpha,
        t_max=args.t_max,
        tol=args.tol,
        seed=args.seed,
        auto_cpu=not args.no_auto_cpu,
        dataset_dir=args.dataset_dir,
        out_jsonl=args.out_jsonl,
    )
    if args.consolidate_parquet and args.out_jsonl:
        consolidate_fc_parquet(args.out_jsonl, args.consolidate_parquet, deduplicate=True)
    print(json.dumps(rec, indent=2))
    return 0 if rec.get("status") in {"ok", "skipped_vram"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
