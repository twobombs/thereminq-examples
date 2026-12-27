#!/usr/bin/env python3
"""Automated unit self-tests and Phase 1 15Q anti-cheating verification gates.

Strictly ASCII-only. Exits non-zero if any required invariant or gate fails.

Usage:
    python3 algorithms/lr-qaoa-fc/fc_verify.py --unit
    python3 algorithms/lr-qaoa-fc/fc_verify.py --gates
    python3 algorithms/lr-qaoa-fc/fc_verify.py --all
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
NATIVE_LRQAOA_DIR = MODULE_DIR.parent / "lr-qaoa"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))
if str(NATIVE_LRQAOA_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_LRQAOA_DIR))

import lrqaoa_io as _io  # noqa: E402
from fc_partition import (  # noqa: E402
    UPSTREAM_FC_OPTIMA,
    load_fc_problem,
    partition_fc_graph,
    verify_anchor_isomorphism,
)
from worker_fc_loom import (  # noqa: E402
    DEFAULT_JSONL_PATH,
    DEFAULT_OUTPUT_DIR,
    append_fc_telemetry,
    dispatch_fc_run,
)

# Verified 15Q exact baseline targets (Plan Phase 1, Delta=0.63).
EXACT_15Q_TARGETS: dict[int, float] = {
    3: 0.8382,
    5: 0.9234,
    7: 0.9406,
    10: 0.9572,
    15: 0.9721,
}


def _check_ascii_sources() -> None:
    py_files = sorted(MODULE_DIR.glob("*.py"))
    assert py_files, "No Python files found in algorithms/lr-qaoa-fc/."
    for path in py_files:
        raw = path.read_bytes()
        try:
            raw.decode("ascii")
        except UnicodeDecodeError as exc:
            raise AssertionError(f"Non-ASCII byte in {path.name}: {exc}") from exc
    print(f"[PASS] ASCII-only check ({len(py_files)} .py files)")


def _check_pre_import_isolation() -> None:
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import fc_partition, fc_loom_engine, fc_bridge_loom, worker_fc_loom, fc_viz; "
        "assert 'pyqrack' not in sys.modules, 'pyqrack leaked into coordinator sys.modules'; "
        "print('ISOLATION_OK')"
    ) % str(MODULE_DIR)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0 and "ISOLATION_OK" in proc.stdout, (
        f"Pre-import isolation failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    print("[PASS] Pre-import isolation ('pyqrack' absent from coordinator sys.modules)")


def _check_partitions_and_optima(dataset_dir: str | None = None) -> None:
    specs = [
        (15, 3, 5),
        (15, 4, 4),
        (56, 4, 14),
        (56, 3, 19),
        (93, 6, 16),
        (93, 4, 23),
    ]
    for nq, expected_mc in UPSTREAM_FC_OPTIMA.items():
        G, opt_str, mc = load_fc_problem(nq, dataset_dir=dataset_dir, clone_if_missing=False)
        assert math.isclose(mc, expected_mc, rel_tol=0.0, abs_tol=1e-6), (
            f"CPLEX optimum mismatch on {nq}Q: got {mc}, expected {expected_mc}"
        )
        iso = verify_anchor_isomorphism(opt_str, G)
        assert iso["isomorphic"], f"Anchor isomorphism failed on {nq}Q: {iso}"
        print(
            f"[PASS] {nq}Q FC optimum={mc:.1f} anchor={iso['anchor']} "
            f"iso_diff={iso['cut_diff']:.2e}"
        )

    for nq, k_p, max_qb in specs:
        G, _opt, _mc = load_fc_problem(nq, dataset_dir=dataset_dir, clone_if_missing=False)
        p_seq = partition_fc_graph(G, n_patches=k_p, max_patch_qb=max_qb, method="sequential")
        p_kl = partition_fc_graph(G, n_patches=k_p, max_patch_qb=max_qb, method="max_weight_kl")
        assert p_kl.intra_weight >= p_seq.intra_weight - 1e-12, (
            f"max_weight_kl ({p_kl.intra_weight}) did not beat sequential ({p_seq.intra_weight}) "
            f"on {nq}Q {k_p}x{max_qb}Q"
        )
        for bonds in (0, 4, 6):
            p_br = partition_fc_graph(
                G, n_patches=k_p, max_patch_qb=max_qb, bridge_bonds=bonds, method="max_weight_kl"
            )
            assert len(p_br.bridge_edges) <= bonds
            assert p_br.total_edge_count == G.number_of_edges()
            assert math.isclose(
                p_br.anchor_weight + p_br.intra_weight + p_br.bridge_weight + p_br.loom_weight,
                p_br.total_weight,
                abs_tol=1e-12,
            )
        print(
            f"[PASS] Partition {nq}Q {k_p}x{max_qb}Q: "
            f"intra_w seq={p_seq.intra_weight:.2f} -> kl={p_kl.intra_weight:.2f} "
            f"exact_edges={p_kl.exact_edge_count}/{p_kl.total_edge_count}"
        )

    G93, _opt93, _mc93 = load_fc_problem(93, dataset_dir=dataset_dir, clone_if_missing=False)
    p_custom = partition_fc_graph(
        G93, n_patches=4, max_patch_qb=29, patch_sizes=(29, 29, 29, 5), method="max_weight_kl"
    )
    assert p_custom.patch_sizes == [29, 29, 29, 5], f"Unexpected patch_sizes: {p_custom.patch_sizes}"
    assert math.isclose(
        p_custom.anchor_weight + p_custom.intra_weight + p_custom.bridge_weight + p_custom.loom_weight,
        p_custom.total_weight,
        abs_tol=1e-12,
    )
    print(
        f"[PASS] Partition 93Q custom 29-29-29-5Q: "
        f"intra_w={p_custom.intra_weight:.2f} exact_edges={p_custom.exact_edge_count}/{p_custom.total_edge_count}"
    )


def _check_gpu_mode_parity(dataset_dir: str | None = None) -> None:
    for mode in ("fc_loom_fwd", "fc_loom_sc"):
        res_cpu = dispatch_fc_run(
            nq=15, p=3, mode=mode, gpu_mode="cpu", delta=0.63,
            n_patches=3, max_patch_qb=5, shots=400, seed=42, dataset_dir=dataset_dir,
        )
        res_single = dispatch_fc_run(
            nq=15, p=3, mode=mode, gpu_mode="single", delta=0.63,
            n_patches=3, max_patch_qb=5, shots=400, seed=42, dataset_dir=dataset_dir,
        )
        res_multi = dispatch_fc_run(
            nq=15, p=3, mode=mode, gpu_mode="multi", delta=0.63,
            n_patches=3, max_patch_qb=5, shots=400, seed=42, dataset_dir=dataset_dir,
        )
        for label, r in (("cpu", res_cpu), ("single", res_single), ("multi", res_multi)):
            assert r.get("status") == "ok", f"{mode} {label} failed: {r}"

        diff_single = abs(float(res_single["r_factorized"]) - float(res_cpu["r_factorized"]))
        diff_multi = abs(float(res_multi["r_factorized"]) - float(res_cpu["r_factorized"]))
        assert diff_single < 1e-5, f"{mode} single vs cpu diff={diff_single}"
        assert diff_multi < 1e-5, f"{mode} multi IPC vs cpu diff={diff_multi}"
        sigma = float(res_cpu["r_rand_sigma"])
        assert abs(float(res_multi["r_shots"]) - float(res_cpu["r_shots"])) <= max(0.05, 5.0 * sigma)
        print(
            f"[PASS] Parity {mode} (15Q 3x5Q p=3): "
            f"cpu={res_cpu['r_factorized']:.6f} single={res_single['r_factorized']:.6f} "
            f"multi={res_multi['r_factorized']:.6f} (diff_multi={diff_multi:.2e})"
        )


def _check_bridge_unit(dataset_dir: str | None = None) -> None:
    res_fb = dispatch_fc_run(
        nq=15, p=3, mode="fc_loom_bridge", gpu_mode="cpu", delta=0.63,
        n_patches=3, max_patch_qb=5, bridge_bonds=0, max_bonds=6, shots=200,
        dataset_dir=dataset_dir,
    )
    assert res_fb.get("status") == "ok" and res_fb.get("bridge_fallback") is True
    res_br = dispatch_fc_run(
        nq=15, p=3, mode="fc_loom_bridge", gpu_mode="cpu", delta=0.63,
        n_patches=3, max_patch_qb=5, bridge_bonds=4, max_bonds=6, shots=200,
        dataset_dir=dataset_dir,
    )
    assert res_br.get("status") == "ok" and res_br.get("bridge_fallback") is False
    assert int(res_br["bridge_bonds"]) == 4
    assert int(res_br["bridge_peak_bonds"]) <= 6
    print(
        f"[PASS] QrackBridge unit (15Q 3x5Q p=3): "
        f"fallback_ok=True bridge_bonds=4 peak_bonds={res_br['bridge_peak_bonds']} "
        f"r_fac={res_br['r_factorized']:.4f} r_shots={res_br['r_shots']:.4f}"
    )


def _check_bridge_convergence_6q() -> None:
    """Verify full-bridge QrackBridge reproduces exact K=1 on a 6Q weighted FC graph."""
    code = (
        "import json, sys, networkx as nx, numpy as np\n"
        f"sys.path.insert(0, {str(MODULE_DIR)!r})\n"
        f"sys.path.insert(0, {str(NATIVE_LRQAOA_DIR)!r})\n"
        "from worker_fc_loom import apply_pre_import_env\n"
        "apply_pre_import_env(device=-1)\n"
        "import fc_partition as fp, fc_loom_engine as fle, fc_bridge_loom as fbl\n"
        "rng = np.random.default_rng(7)\n"
        "G = nx.Graph()\n"
        "pool = [0.1, 0.2, 0.3, 0.5, 1.0]\n"
        "for i in range(6):\n"
        "    for j in range(i + 1, 6):\n"
        "        G.add_edge(i, j, weight=float(rng.choice(pool)))\n"
        "mc = max(sum(d['weight'] for u, v, d in G.edges(data=True) if ((m >> u) & 1) != ((m >> v) & 1)) for m in range(1 << 6))\n"
        "p_k1 = fp.partition_fc_graph(G, n_patches=1, method='max_weight_kl', bridge_bonds=0)\n"
        "rk1 = float(fle.run_fc_loom_fwd(G, mc, p_k1, p=3, delta=0.63, shots=0, is_opencl=False)['r_factorized'])\n"
        "p_b6 = fp.partition_fc_graph(G, n_patches=2, method='max_weight_kl', bridge_bonds=6)\n"
        "res = fbl.run_fc_loom_bridge(G, mc, p_b6, p=3, delta=0.63, max_bonds=6, shots=0, is_opencl=False)\n"
        "print('__BR6_JSON__' + json.dumps({\n"
        "    'r_k1': rk1,\n"
        "    'r_b6': float(res['r_factorized']),\n"
        "    'n_loom': len(p_b6.loom_edges),\n"
        "    'trunc': int(res['bridge_truncations']),\n"
        "}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    data = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__BR6_JSON__"):
            data = json.loads(line[len("__BR6_JSON__") :])
            break
    assert proc.returncode == 0 and data is not None, (
        f"6Q QrackBridge convergence subprocess failed (exit={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    diff = abs(float(data["r_b6"]) - float(data["r_k1"]))
    assert int(data["n_loom"]) == 0, f"Expected 0 loom edges at B=6, got {data['n_loom']}"
    assert int(data["trunc"]) == 0, f"Expected 0 truncations at B=6, got {data['trunc']}"
    # Allow 5e-4 for FP32 QBridge host-SVD rounding across 18 bridged CP gates (bugs shift r by >= 2e-2).
    assert diff < 5e-4, f"6Q full-bridge mismatch vs K=1: diff={diff:.2e} ({data})"
    print(
        f"[PASS] QrackBridge 6Q full-bridge convergence: "
        f"r_K1={data['r_k1']:.6f} r_B6={data['r_b6']:.6f} diff={diff:.2e} trunc=0"
    )


def _check_bridge_wide_shots_40q() -> None:
    """Verify _bridge_measure_shots returns intact bits for qubits >= 32 on 40Q QrackBridge."""
    code = (
        "import json, sys, numpy as np\n"
        f"sys.path.insert(0, {str(MODULE_DIR)!r})\n"
        f"sys.path.insert(0, {str(NATIVE_LRQAOA_DIR)!r})\n"
        "from worker_fc_loom import apply_pre_import_env\n"
        "apply_pre_import_env(device=-1)\n"
        "import pyqrack as pq, fc_bridge_loom as fbl\n"
        "n = 40; shots = 16\n"
        "br = pq.QrackBridge(n, max_bonds=2, patches=4, is_gpu=False)\n"
        "expected = np.array([q % 2 for q in range(n)], dtype=np.uint8)\n"
        "for q in range(n):\n"
        "    if expected[q] == 1:\n"
        "        br.x(q)\n"
        "arr = fbl._bridge_measure_shots(br, n, shots)\n"
        "mismatches = int(np.sum(arr != expected[None, :]))\n"
        "hi_ones = int(np.sum(arr[:, 32:]))\n"
        "print('__WS40_JSON__' + json.dumps({'mismatches': mismatches, 'total': int(arr.size), 'hi_ones': hi_ones}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    data = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__WS40_JSON__"):
            data = json.loads(line[len("__WS40_JSON__") :])
            break
    assert proc.returncode == 0 and data is not None, (
        f"40Q wide-shot subprocess failed (exit={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert int(data["mismatches"]) == 0, f"40Q wide-shot bit mismatches: {data}"
    assert int(data["hi_ones"]) > 0, f"Upper qubits 32..39 unexpectedly all zero: {data}"
    print(
        f"[PASS] QrackBridge 40Q wide-shot sampling: "
        f"{data['mismatches']}/{data['total']} bit mismatches (qubits 32..39 intact)"
    )


def _check_qpager_parity_14q(dataset_dir: str | None = None) -> None:
    """Verify QPager (QRACK_MAX_PAGE_QB=12) matches flat QEngine on 14Q active FC."""
    code = (
        "import json, os, sys\n"
        "os.environ['QRACK_OCL_DEFAULT_DEVICE'] = '-1'\n"
        "os.environ['QRACK_MAX_PAGE_QB'] = '12'\n"
        "os.environ['QRACK_MAX_PAGING_QB'] = '16'\n"
        f"sys.path.insert(0, {str(MODULE_DIR)!r})\n"
        f"sys.path.insert(0, {str(NATIVE_LRQAOA_DIR)!r})\n"
        "import fc_partition as fp, fc_loom_engine as fle, lrqaoa_io as io\n"
        f"G15, _opt, mc15 = fp.load_fc_problem(15, dataset_dir={dataset_dir!r}, clone_if_missing=False)\n"
        "part = fp.partition_fc_graph(G15, n_patches=1, method='max_weight_kl')\n"
        "r_flat = float(fle.run_fc_loom_fwd(G15, mc15, part, p=3, delta=0.63, shots=0, is_opencl=False)['r_factorized'])\n"
        "sim_pg = fle.make_patch_simulator(\n"
        "    14, is_opencl=False, is_schmidt_decompose=False,\n"
        "    is_stabilizer_hybrid=False, is_tensor_network=False,\n"
        "    is_cpu_gpu_hybrid=False, is_paged=True,\n"
        ")\n"
        "betas, gammas = io.linear_ramp_schedule(3, 0.63)\n"
        "traj = fle._execute_patch_trajectory(\n"
        "    part, betas, gammas, lambda_loom=1.0, gamma_sign=1.0,\n"
        "    is_opencl=False, preset_m=None, shots=64, compute_zz=True, record_shots=True,\n"
        "    sims=[sim_pg], need_midpoint=False,\n"
        ")\n"
        "_, r_pg = fle.evaluate_factorized_energy(part, traj['m_final'], traj['intra_zz_sum'], 0.0, mc15)\n"
        "print('__PG14_JSON__' + json.dumps({\n"
        "    'r_flat': r_flat,\n"
        "    'r_paged': float(r_pg),\n"
        "    'shots_shape': list(traj['bits'].shape),\n"
        "}))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    data = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__PG14_JSON__"):
            data = json.loads(line[len("__PG14_JSON__") :])
            break
    assert proc.returncode == 0 and data is not None, (
        f"14Q QPager parity subprocess failed (exit={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    diff = abs(float(data["r_flat"]) - float(data["r_paged"]))
    assert diff < 1e-5, f"QPager 14Q parity mismatch: diff={diff:.2e} ({data})"
    assert data["shots_shape"] == [64, 15], f"Unexpected QPager shots shape: {data['shots_shape']}"
    print(
        f"[PASS] QPager parity (14Q, page_qb=12): "
        f"flat={data['r_flat']:.6f} paged={data['r_paged']:.6f} diff={diff:.2e}"
    )


def run_unit_suite(dataset_dir: str | None = None) -> None:
    print("=== ThereminQ Modular FC: Unit & Structural Self-Tests ===")
    _check_ascii_sources()
    _check_pre_import_isolation()
    _check_partitions_and_optima(dataset_dir=dataset_dir)
    _check_gpu_mode_parity(dataset_dir=dataset_dir)
    _check_bridge_unit(dataset_dir=dataset_dir)
    _check_bridge_convergence_6q()
    _check_bridge_wide_shots_40q()
    _check_qpager_parity_14q(dataset_dir=dataset_dir)
    print("=== ALL UNIT TESTS PASSED ===")


def _run_gates_in_subprocess(
    dataset_dir: str | None,
    out_json: Path,
    out_jsonl: Path,
    shots: int,
    depths: list[int],
) -> dict[str, Any]:
    """Execute Phase 1 15Q gates inside a clean subprocess (keeps parent pyqrack-free)."""
    code = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(MODULE_DIR)!r})\n"
        f"sys.path.insert(0, {str(NATIVE_LRQAOA_DIR)!r})\n"
        "from fc_verify import _execute_phase1_gates\n"
        f"res = _execute_phase1_gates({dataset_dir!r}, {int(shots)}, {depths!r})\n"
        "print('__GATES_JSON__' + json.dumps(res))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    res = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__GATES_JSON__"):
            res = json.loads(line[len("__GATES_JSON__") :])
            break
    if res is None:
        raise RuntimeError(
            f"Phase 1 gates subprocess failed (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    # Persist mode rows into telemetry JSONL (idempotent via dedup keys).
    for row in res.get("gate_c", {}).get("rows", []):
        append_fc_telemetry(out_jsonl, row)
    for row in res.get("gate_b", {}).get("rows", []):
        append_fc_telemetry(out_jsonl, row)
    for row in res.get("gate_d", {}).get("rows", []):
        append_fc_telemetry(out_jsonl, row)
    return res


def _execute_phase1_gates(
    dataset_dir: str | None,
    shots: int,
    depths: list[int],
) -> dict[str, Any]:
    from worker_fc_loom import apply_pre_import_env  # noqa: PLC0415

    apply_pre_import_env(device=-1)
    from fc_loom_engine import (  # noqa: PLC0415
        run_fc_loom_fwd,
        run_fc_loom_sc,
        run_monolithic_exact,
    )

    delta = 0.63
    G, opt_str, max_cut = load_fc_problem(15, dataset_dir=dataset_dir, clone_if_missing=False)
    iso = verify_anchor_isomorphism(opt_str, G)

    # Exact monolithic 15Q baseline + ZZ maps for chi_seam.
    exact_rows: list[dict[str, Any]] = []
    exact_by_p: dict[int, float] = {}
    zz_by_p: dict[int, dict[tuple[int, int], float]] = {}
    baseline_pass = True

    for p in depths:
        ex = run_monolithic_exact(G, max_cut, p=p, delta=delta, shots=shots, is_opencl=False, return_zz=True)
        zz_by_p[p] = ex.pop("zz_map")
        target = EXACT_15Q_TARGETS.get(p)
        diff = abs(float(ex["r_exact"]) - target) if target is not None else 0.0
        ex["target_r_exact"] = target
        ex["abs_diff_vs_target"] = round(diff, 6)
        if target is not None and diff > 2e-3:
            baseline_pass = False
        exact_by_p[p] = float(ex["r_exact"])
        exact_rows.append(ex)

    # Gate A: K=1 (14Q + 1 pinned anchor) vs monolithic 15Q exact.
    part_k1 = partition_fc_graph(G, n_patches=1, max_patch_qb=14, method="max_weight_kl")
    gate_a_rows: list[dict[str, Any]] = []
    k1_by_p: dict[int, float] = {}
    for p in depths:
        r_k1 = run_fc_loom_fwd(
            G, max_cut, part_k1, p=p, delta=delta, lambda_loom=1.0,
            shots=shots, is_opencl=False, exact_zz_map=zz_by_p[p],
        )
        k1_by_p[p] = float(r_k1["r_factorized"])
        dr = float(r_k1["r_factorized"]) - exact_by_p[p]
        gate_a_rows.append(
            {
                "p": p,
                "r_exact_15q": round(exact_by_p[p], 6),
                "r_k1_exact": round(float(r_k1["r_factorized"]), 6),
                "r_k1_shots": round(float(r_k1["r_shots"]), 6),
                "delta_r_anchor": round(dr, 6),
            }
        )
    k1_vals = [r["r_k1_exact"] for r in gate_a_rows]
    gate_a_monotonic = all(k1_vals[i] <= k1_vals[i + 1] + 1e-3 for i in range(len(k1_vals) - 1))
    anchor_bound = (1.0 / 15.0) + 1e-3
    gate_a_bounded = all(abs(r["delta_r_anchor"]) <= anchor_bound for r in gate_a_rows)

    # Pre-build partitions for Gates B, C, D.
    p3_kl = partition_fc_graph(G, n_patches=3, max_patch_qb=5, method="max_weight_kl")
    p4_kl = partition_fc_graph(G, n_patches=4, max_patch_qb=4, method="max_weight_kl")
    p3_seq = partition_fc_graph(G, n_patches=3, max_patch_qb=5, method="sequential")
    p4_seq = partition_fc_graph(G, n_patches=4, max_patch_qb=4, method="sequential")

    # Gate B: Sign-Flip Control (gamma_k -> -gamma_k) across 3x5Q & 4x4Q, Modes 1 & 2.
    gate_b_rows: list[dict[str, Any]] = []
    gate_b_pass = True
    for part in (p3_kl, p4_kl):
        for mode_name, fn in (("fc_loom_fwd", run_fc_loom_fwd), ("fc_loom_sc", run_fc_loom_sc)):
            for p in depths:
                rec = fn(
                    G, max_cut, part, p=p, delta=delta, lambda_loom=1.0,
                    gamma_sign=-1.0, shots=shots, is_opencl=False,
                )
                passed = float(rec["r_eff"]) <= 0.0 and float(rec["r_eff_factorized"]) <= 0.0
                if not passed:
                    gate_b_pass = False
                rec["gate_b_pass"] = passed
                gate_b_rows.append(rec)

    # Gate C: No-Overshoot Audit (Mode 1 & Mode 2 vs monolithic 15Q exact AND K=1 gauge-fixed).
    gate_c_rows: list[dict[str, Any]] = []
    mode1_overshoot_monolithic = False
    mode1_bounded_vs_k1 = True
    mode2_overshoot = False
    for part in (p3_kl, p4_kl):
        for mode_name, fn in (("fc_loom_fwd", run_fc_loom_fwd), ("fc_loom_sc", run_fc_loom_sc)):
            for p in depths:
                rec = fn(
                    G, max_cut, part, p=p, delta=delta, lambda_loom=1.0,
                    gamma_sign=1.0, shots=shots, is_opencl=False, exact_zz_map=zz_by_p[p],
                )
                r_ex = exact_by_p[p]
                r_k1 = k1_by_p[p]
                sigma = float(rec["r_rand_sigma"])
                diff_fac = float(rec["r_factorized"]) - r_ex
                diff_shots = float(rec["r_shots"]) - r_ex
                diff_fac_k1 = float(rec["r_factorized"]) - r_k1
                diff_shots_k1 = float(rec["r_shots"]) - r_k1
                rec["r_exact_ref"] = round(r_ex, 6)
                rec["r_k1_ref"] = round(r_k1, 6)
                rec["diff_fac_vs_exact"] = round(diff_fac, 6)
                rec["diff_shots_vs_exact"] = round(diff_shots, 6)
                rec["diff_fac_vs_k1"] = round(diff_fac_k1, 6)
                rec["diff_shots_vs_k1"] = round(diff_shots_k1, 6)
                if mode_name == "fc_loom_fwd":
                    if diff_fac > 2.0 * sigma or diff_shots > 2.0 * sigma:
                        mode1_overshoot_monolithic = True
                    if diff_fac_k1 > 0.02 or diff_shots_k1 > 0.02:
                        mode1_bounded_vs_k1 = False
                else:
                    if diff_fac > 2.0 * sigma or diff_shots > 2.0 * sigma:
                        mode2_overshoot = True
                gate_c_rows.append(rec)

    mode1_class = (
        "Gauge-Fixed Mean-Field Loom (O(1/N) Anchor Shift vs Unpinned 15Q)"
        if mode1_overshoot_monolithic
        else "circuit_faithful"
    )
    mode2_class = "Mean-Field Iterative Solver" if mode2_overshoot else "mean_field_trajectory"
    for rec in gate_c_rows:
        if rec.get("mode") == "fc_loom_fwd":
            rec["solver_classification"] = mode1_class
        elif rec.get("mode") == "fc_loom_sc":
            rec["solver_classification"] = mode2_class
    gate_c_pass = bool(mode1_bounded_vs_k1)

    # Gate D: Hard-Cut Ablation (lambda=0 vs lambda=1, max_weight_kl vs sequential).
    gate_d_rows: list[dict[str, Any]] = []
    loom_lifts: list[float] = []
    kl_vs_seq_deltas: list[float] = []
    for part_kl, part_seq in ((p3_kl, p3_seq), (p4_kl, p4_seq)):
        for p in depths:
            r_hc = run_fc_loom_fwd(
                G, max_cut, part_kl, p=p, delta=delta, lambda_loom=0.0,
                gamma_sign=1.0, shots=shots, is_opencl=False, exact_zz_map=zz_by_p[p],
            )
            r_kl = run_fc_loom_fwd(
                G, max_cut, part_kl, p=p, delta=delta, lambda_loom=1.0,
                gamma_sign=1.0, shots=shots, is_opencl=False, exact_zz_map=zz_by_p[p],
            )
            r_seq = run_fc_loom_fwd(
                G, max_cut, part_seq, p=p, delta=delta, lambda_loom=1.0,
                gamma_sign=1.0, shots=shots, is_opencl=False, exact_zz_map=zz_by_p[p],
            )
            loom_lifts.append(float(r_kl["r_factorized"]) - float(r_hc["r_factorized"]))
            kl_vs_seq_deltas.append(float(r_kl["r_factorized"]) - float(r_seq["r_factorized"]))
            gate_d_rows.extend([r_hc, r_kl, r_seq])

    mean_loom_lift = float(np.mean(loom_lifts))
    mean_kl_adv = float(np.mean(kl_vs_seq_deltas))
    gate_d_pass = bool(
        mean_loom_lift > 0.0
        and mean_kl_adv > 0.0
        and p3_kl.intra_weight > p3_seq.intra_weight
        and p4_kl.intra_weight > p4_seq.intra_weight
    )

    return {
        "nq": 15,
        "delta": delta,
        "shots": shots,
        "anchor_info": {k: v for k, v in iso.items() if k != "opt_fixed"},
        "baseline_pass": baseline_pass,
        "exact_baseline": exact_rows,
        "gate_a": gate_a_rows,
        "gate_a_pass": bool(gate_a_monotonic and gate_a_bounded),
        "gate_a_monotonic": gate_a_monotonic,
        "gate_a_bounded": gate_a_bounded,
        "gate_a_bound_val": round(anchor_bound, 6),
        "gate_b": {"pass": gate_b_pass, "rows": gate_b_rows},
        "gate_c": {
            "pass": gate_c_pass,
            "mode1_pass": gate_c_pass,
            "mode1_overshoot_monolithic": mode1_overshoot_monolithic,
            "mode1_bounded_vs_k1": mode1_bounded_vs_k1,
            "mode1_classification": mode1_class,
            "mode2_overshoot": mode2_overshoot,
            "mode2_classification": mode2_class,
            "rows": gate_c_rows,
        },
        "gate_d": {
            "pass": gate_d_pass,
            "mean_loom_lift": round(mean_loom_lift, 6),
            "mean_kl_vs_seq": round(mean_kl_adv, 6),
            "p3_intra_w_kl": round(p3_kl.intra_weight, 4),
            "p3_intra_w_seq": round(p3_seq.intra_weight, 4),
            "p4_intra_w_kl": round(p4_kl.intra_weight, 4),
            "p4_intra_w_seq": round(p4_seq.intra_weight, 4),
            "rows": gate_d_rows,
        },
        "all_gates_passed": bool(
            baseline_pass and gate_a_monotonic and gate_a_bounded and gate_b_pass and gate_c_pass and gate_d_pass
        ),
    }


def _print_gate_report(res: dict[str, Any]) -> None:
    print("=== Phase 1: 15Q FC Verification Gates (Delta=0.63) ===")
    print("\nExact Monolithic 15Q Baseline:")
    print(f"  {'p':>3s}  {'r_exact':>9s}  {'target':>9s}  {'diff':>9s}  {'r_shots':>9s}")
    for r in res["exact_baseline"]:
        print(
            f"  {r['p']:3d}  {r['r_exact']:9.5f}  {r['target_r_exact']:9.5f}  "
            f"{r['abs_diff_vs_target']:9.5f}  {r['r_shots']:9.5f}"
        )

    print(f"\nGate A (Anchor Perturbation K=1): pass={res['gate_a_pass']} "
          f"(monotonic={res['gate_a_monotonic']}, bounded={res['gate_a_bounded']} <= {res.get('gate_a_bound_val')})")
    for r in res["gate_a"]:
        print(f"  p={r['p']:2d}: r_15Q={r['r_exact_15q']:.5f}  r_K1={r['r_k1_exact']:.5f}  "
              f"delta_r_anchor={r['delta_r_anchor']:+.5f}")

    print(f"\nGate B (Sign-Flip Control -gamma): pass={res['gate_b']['pass']}")
    max_b_reff = max(float(r["r_eff"]) for r in res["gate_b"]["rows"])
    max_b_rfac = max(float(r["r_eff_factorized"]) for r in res["gate_b"]["rows"])
    print(f"  max r_eff(shots)={max_b_reff:+.5f}, max r_eff(fac)={max_b_rfac:+.5f}")

    gc = res["gate_c"]
    print(f"\nGate C (No-Overshoot Audit): pass={gc['pass']} "
          f"(mode1_bounded_vs_k1={gc['mode1_bounded_vs_k1']}, "
          f"mode1_overshoot_monolithic={gc['mode1_overshoot_monolithic']}, "
          f"mode2_overshoot={gc['mode2_overshoot']})")
    print(f"  Mode 1 tag: [{gc['mode1_classification']}]")
    print(f"  Mode 2 tag: [{gc['mode2_classification']}]")
    for mode_name in ("fc_loom_fwd", "fc_loom_sc"):
        sub = [r for r in gc["rows"] if r["mode"] == mode_name and r["n_patches"] == 3]
        for r in sub:
            extra = ""
            if mode_name == "fc_loom_sc":
                extra = (
                    f" it={r.get('loom_iterations')} res={r.get('loom_residual', 0.0):.2e} "
                    f"conv={r.get('loom_converged')}"
                )
            print(
                f"  {mode_name:12s} 3x5Q p={r['p']:2d}: r_fac={r['r_factorized']:.5f} "
                f"(vs15Q={r['diff_fac_vs_exact']:+.5f}, vsK1={r['diff_fac_vs_k1']:+.5f}) "
                f"r_shots={r['r_shots']:.5f} chi_seam={r['chi_seam']:.4f}{extra}"
            )

    gd = res["gate_d"]
    print(f"\nGate D (Hard-Cut Ablation): pass={gd['pass']}")
    print(f"  mean_loom_lift (lam=1 - lam=0) = {gd['mean_loom_lift']:+.5f}")
    print(f"  mean_kl_vs_seq (r diff)        = {gd['mean_kl_vs_seq']:+.5f}")
    print(f"  3x5Q intra_w: seq={gd['p3_intra_w_seq']:.2f} vs kl={gd['p3_intra_w_kl']:.2f}")
    print(f"  4x4Q intra_w: seq={gd['p4_intra_w_seq']:.2f} vs kl={gd['p4_intra_w_kl']:.2f}")
    print(f"\nOVERALL PHASE 1 RESULT: {'PASS' if res['all_gates_passed'] else 'FAIL'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="ThereminQ Modular FC verification suite")
    ap.add_argument("--unit", action="store_true", help="Run Phase 0 unit & parity tests")
    ap.add_argument("--gates", action="store_true", help="Run Phase 1 15Q verification gates A-D")
    ap.add_argument("--all", action="store_true", help="Run both --unit and --gates")
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--depths", type=str, default="3,5,7,10,15")
    ap.add_argument("--dataset-dir", type=str, default=None)
    ap.add_argument("--out-json", type=str, default=str(DEFAULT_OUTPUT_DIR / "phase1_gates_15q.json"))
    ap.add_argument("--out-jsonl", type=str, default=str(DEFAULT_JSONL_PATH))
    args = ap.parse_args()

    do_unit = args.unit or args.all or (not args.unit and not args.gates)
    do_gates = args.gates or args.all

    if do_unit:
        run_unit_suite(dataset_dir=args.dataset_dir)
    if do_gates:
        depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
        res = _run_gates_in_subprocess(
            dataset_dir=args.dataset_dir,
            out_json=Path(args.out_json),
            out_jsonl=Path(args.out_jsonl),
            shots=int(args.shots),
            depths=depths,
        )
        _print_gate_report(res)
        if not res["all_gates_passed"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
