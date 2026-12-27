#!/usr/bin/env python3
"""Example 05: Unified Ghost Loom / ACE / QrackBridge Architecture Selector.

Zero-dependency decision & VRAM sizing workbench mapping a target quantum
workload to the recommended ThereminQ simulation engine stack and generating
the exact upstream CLI command for nighthawk_qrack.py or worker_fc_loom.py.
"""

from __future__ import annotations

import argparse
import json
from typing import Any


def recommend_patch_packing(active_qubits: int, vram_gb: float) -> dict[str, Any]:
    """Compute balanced or asymmetric VRAM-safe FP32 patch sizes (80% VRAM cap)."""
    usable_bytes = 0.80 * float(vram_gb) * float(1 << 30)
    # Check monolithic exact first
    mono_bytes = (1 << active_qubits) * 8
    if mono_bytes <= usable_bytes and active_qubits <= 30:
        return {
            "patch_sizes": [active_qubits],
            "estimated_sv_gib": mono_bytes / float(1 << 30),
            "uses_qpager": active_qubits >= 30,
        }

    # Try asymmetric packing with up to 3 wide GPU patches capped at 29Q (flat) or 30Q (QPager)
    cap_q = 30 if vram_gb >= 38.0 else 28
    while cap_q >= 16:
        if 3 * (1 << cap_q) * 8 <= usable_bytes and active_qubits <= 3 * cap_q:
            rem = active_qubits
            sizes: list[int] = []
            while rem > 0:
                take = min(cap_q, rem)
                sizes.append(take)
                rem -= take
            est = sum((1 << s) * 8 for s in sizes) / float(1 << 30)
            return {
                "patch_sizes": sizes,
                "estimated_sv_gib": est,
                "uses_qpager": any(s >= 30 for s in sizes),
            }
        # Also allow 29-29-29-R style packing when 30-30-30-R doesn't fit
        if cap_q == 30 and 3 * (1 << 29) * 8 <= usable_bytes and active_qubits > 87 and active_qubits <= 92:
            sizes = [29, 29, 29, active_qubits - 87]
            est = sum((1 << s) * 8 for s in sizes) / float(1 << 30)
            return {
                "patch_sizes": sizes,
                "estimated_sv_gib": est,
                "uses_qpager": False,
            }
        cap_q -= 1

    # Balanced fallback patches
    k = max(2, (active_qubits + 15) // 16)
    base, rem = divmod(active_qubits, k)
    sizes = [base + (1 if i < rem else 0) for i in range(k)]
    est = sum((1 << s) * 8 for s in sizes) / float(1 << 30)
    return {"patch_sizes": sizes, "estimated_sv_gib": est, "uses_qpager": False}


def select_architecture(
    topology: str,
    qubits: int,
    depth: int,
    vram_gb: float = 40.0,
    hops: int = 1,
    heavy_edge_share: float = 0.05,
) -> dict[str, Any]:
    """Select optimal Ghost Loom / ACE / QrackBridge collaboration stack."""
    topo = topology.lower()
    usable_gib = 0.80 * vram_gb

    # 1. Logical QEC multi-round syndrome unit straddling a seam
    if topo == "logical_qec":
        if qubits <= 24:
            return {
                "topology": topo,
                "qubits": qubits,
                "depth": depth,
                "vram_gb": vram_gb,
                "stack": "Localized QrackBridge (14-16Q Code Unit)",
                "rationale": (
                    "Multi-round stabilizer/syndrome extraction requires coherent cross-cut "
                    "phase parity. Localized QrackBridge maintains exact 1.00 logical fidelity "
                    "using 2 bonds (between blocks) or 4 bonds (through blocks)."
                ),
                "guardrail": "Do not apply QrackBridge to full 120Q chiplets (std::bad_alloc near 40Q on 8 GB).",
                "cli": "python3 devices/announced/nighthawk-r3/nighthawk_qrack.py lab --shor shor_out.jsonl --shots 4096",
            }
        return {
            "topology": topo,
            "qubits": qubits,
            "depth": depth,
            "vram_gb": vram_gb,
            "stack": "Localized QrackBridge (Code Unit) + Original Replica Ghost Loom (Field)",
            "rationale": (
                "Run multi-round syndrome extraction inside a localized QrackBridge code patch "
                "while surrounding chiplets remain in ACE + Replica Ghost Loom."
            ),
            "guardrail": "Evaluate 1-hop cross-link stabilizers inside the chip's ghost band; avoid >= 3-hop logical checks.",
            "cli": "python3 devices/announced/nighthawk-r3/nighthawk_qrack.py lab --rounds 16 --out qec_rounds.jsonl",
        }

    # 2. Small monolithic exact check
    if qubits <= 28 and ((1 << qubits) * 8 / float(1 << 30)) <= usable_gib:
        return {
            "topology": topo,
            "qubits": qubits,
            "depth": depth,
            "vram_gb": vram_gb,
            "stack": "Monolithic Exact QrackSimulator",
            "rationale": (
                f"{qubits}Q FP32 statevector ({(1 << qubits) * 8 / float(1 << 30):.2f} GiB) "
                f"fits directly inside 80% of {vram_gb:.0f} GiB VRAM with zero seam error."
            ),
            "guardrail": "Prefer exact CPU execution for <= 16Q to avoid OpenCL launch overhead.",
            "cli": (
                f"python3 algorithms/lr-qaoa-fc/worker_fc_loom.py --nq {qubits} --p {depth} "
                "--mode exact --gpu-mode single"
                if topo in ("dense_fc", "modular_heavy_bridge")
                else f"python3 devices/announced/nighthawk-r3/nighthawk_qrack.py field plan --device r2 --backend exact"
            ),
        }

    # 3. Sparse 2D multi-chip superconducting processors
    if topo == "sparse_2d":
        device = "r3x2t" if qubits >= 900 else ("clover6" if qubits >= 650 else ("r3t" if qubits >= 400 else "r3x2s"))
        stack_flag = " --stack" if device == "r3x2s" else ""
        horizon_note = (
            " WARNING: hops >= 3 exceeds the exact 1-hop Ghost Loom entanglement horizon."
            if hops >= 3
            else " Strictly within the exact 1-hop Ghost Loom regime."
            if hops == 1
            else " At 2 hops, only the central relay chip holds ghosts of both endpoints."
        )
        return {
            "topology": topo,
            "qubits": qubits,
            "depth": depth,
            "vram_gb": vram_gb,
            "stack": "Original Replica Ghost Loom + QrackAceBackend (ACE)",
            "rationale": (
                f"Sparse 2D lattice ({qubits}Q, {device}) avoids the 520Q monolithic ACE patch-ring wall "
                f"via software-defined tiling + Replica Ghost Loom with --no-ace-error-detection."
                + horizon_note
            ),
            "guardrail": "Always pass --no-ace-error-detection for depth > 4 (PyQrack 2.30.6 NaN fix + 2x VRAM savings).",
            "cli": (
                f"python3 devices/announced/nighthawk-r3/nighthawk_qrack.py field plan "
                f"--device {device}{stack_flag} --loom ghost --ace-gpu --gpus 0 "
                f"--vram-gb {int(vram_gb)} --no-ace-error-detection --cut-report 4 8 12 16"
            ),
        }

    # 4. Modular / clustered dense graph with dominant heavy bridges
    if topo == "modular_heavy_bridge" or (topo == "dense_fc" and heavy_edge_share >= 0.30):
        packing = recommend_patch_packing(max(1, qubits - 1), vram_gb)
        pstr = ",".join(str(x) for x in packing["patch_sizes"])
        return {
            "topology": topo,
            "qubits": qubits,
            "depth": depth,
            "vram_gb": vram_gb,
            "stack": "Hybrid Heavy-Edge QrackBridge + Gauge-Fixed Mean-Field Ghost Loom (Mode 3)",
            "rationale": (
                f"A small set of heavy inter-patch edges carries {100.0 * heavy_edge_share:.0f}% of seam weight. "
                "Promoting top B <= 6 heavy edges to 1-bond-CP QrackBridge while leaving weak O(N^2) edges "
                "on Gauge-Fixed Mean-Field Ghost Loom maximizes coherent accuracy per bond."
            ),
            "guardrail": "Use qbridge_measure_shots_words for bridged components > 32Q; keep B <= 6.",
            "cli": (
                f"python3 algorithms/lr-qaoa-fc/worker_fc_loom.py --nq {qubits} --p {depth} "
                f"--delta 0.20 --mode fc_loom_bridge --bridge-bonds 4 --gpu-mode single "
                f"--patch-sizes {pstr} --shots 1000"
            ),
        }

    # 5. Uniform dense fully connected (K_N) weighted Max-Cut LR-QAOA
    packing = recommend_patch_packing(max(1, qubits - 1), vram_gb)
    pstr = ",".join(str(x) for x in packing["patch_sizes"])
    mode = "fc_loom_sc" if (depth <= 5 and qubits <= 40) else "fc_loom_fwd"
    return {
        "topology": topo,
        "qubits": qubits,
        "depth": depth,
        "vram_gb": vram_gb,
        "stack": "Gauge-Fixed Mean-Field Ghost Loom + max_weight_kl (Mode 1/2)",
        "rationale": (
            f"Uniform dense K_{qubits} distributes weight over O(N^2) edges. Wider exact KL patches "
            f"({pstr}, est {packing['estimated_sv_gib']:.2f} GiB) + Z2 gauge-fixed Ghost Loom deliver "
            "higher accuracy-per-second than sparse bridge bonds."
        ),
        "guardrail": "Always pin max-weighted-degree anchor Z_q0 = +1 to break Z2 symmetry; enforce 80% VRAM cap.",
        "cli": (
            f"python3 algorithms/lr-qaoa-fc/worker_fc_loom.py --nq {qubits} --p {depth} "
            f"--delta 0.20 --mode {mode} --gpu-mode single --patch-sizes {pstr} --shots 1000"
        ),
    }


CANONICAL_WORKLOADS: list[dict[str, Any]] = [
    {"name": "Nighthawk r3x2s Preview (240Q, 2-chip)", "topology": "sparse_2d", "qubits": 240, "depth": 6, "vram_gb": 8, "hops": 1, "heavy_edge_share": 0.05},
    {"name": "Nighthawk r3x2t Full (1,040Q, 8-tile)", "topology": "sparse_2d", "qubits": 1040, "depth": 12, "vram_gb": 80, "hops": 1, "heavy_edge_share": 0.05},
    {"name": "LR-QAOA Dense K_56 (H2-1 Anchor)", "topology": "dense_fc", "qubits": 56, "depth": 5, "vram_gb": 40, "hops": 1, "heavy_edge_share": 0.05},
    {"name": "LR-QAOA Dense K_93 (Helios-1 Anchor)", "topology": "dense_fc", "qubits": 93, "depth": 5, "vram_gb": 40, "hops": 1, "heavy_edge_share": 0.05},
    {"name": "Modular Heavy-Bridge Optimization (56Q)", "topology": "modular_heavy_bridge", "qubits": 56, "depth": 3, "vram_gb": 40, "hops": 1, "heavy_edge_share": 0.65},
    {"name": "Shor [[9,1,3]] Multi-Round QEC Unit (16Q)", "topology": "logical_qec", "qubits": 16, "depth": 16, "vram_gb": 8, "hops": 1, "heavy_edge_share": 1.0},
]


def run_matrix() -> list[dict[str, Any]]:
    out = []
    for w in CANONICAL_WORKLOADS:
        rec = select_architecture(
            topology=w["topology"],
            qubits=w["qubits"],
            depth=w["depth"],
            vram_gb=w["vram_gb"],
            hops=w["hops"],
            heavy_edge_share=w["heavy_edge_share"],
        )
        out.append({"name": w["name"], **rec})
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified Ghost Loom / ACE / QrackBridge architecture selector."
    )
    parser.add_argument("--matrix", action="store_true", help="Print 6 canonical workloads.")
    parser.add_argument(
        "--topology",
        choices=("sparse_2d", "dense_fc", "modular_heavy_bridge", "logical_qec"),
        default="dense_fc",
    )
    parser.add_argument("--qubits", type=int, default=93)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--vram-gb", type=float, default=40.0)
    parser.add_argument("--hops", type=int, default=1)
    parser.add_argument("--heavy-edge-share", type=float, default=0.05)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.matrix:
        data = run_matrix()
        if args.json:
            print(json.dumps(data, indent=2))
        else:
            print("=" * 78)
            print("Example 05: Unified Ghost Loom / ACE / QrackBridge Decision Matrix")
            print("=" * 78)
            for row in data:
                print(f"\n* {row['name']}")
                print(f"  Stack    : {row['stack']}")
                print(f"  Why      : {row['rationale']}")
                print(f"  Guardrail: {row['guardrail']}")
                print(f"  Command  : {row['cli']}")
        return 0

    rec = select_architecture(
        topology=args.topology,
        qubits=args.qubits,
        depth=args.depth,
        vram_gb=args.vram_gb,
        hops=args.hops,
        heavy_edge_share=args.heavy_edge_share,
    )
    if args.json:
        print(json.dumps(rec, indent=2))
    else:
        print(f"Stack    : {rec['stack']}")
        print(f"Why      : {rec['rationale']}")
        print(f"Guardrail: {rec['guardrail']}")
        print(f"Command  : {rec['cli']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
