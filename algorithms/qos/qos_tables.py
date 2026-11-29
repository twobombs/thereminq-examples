#!/usr/bin/env python3
"""qos_tables.py: markdown tables from qos_qrack.py JSONL records.

usage: python3 qos_tables.py data/*.jsonl
"""

import json
import sys
from collections import defaultdict


def load(paths):
    rows = []
    for p in paths:
        with open(p) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def f3(v):
    return "" if v is None else f"{v:.3f}"


def table(head, body):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join([" --- "] * len(head)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(out)


def main(paths):
    rows = load(paths)
    by = defaultdict(list)
    for r in rows:
        by[r["cmd"]].append(r)

    if by["oracle"]:
        print("### oracle\n")
        Ns = sorted({r["N"] for r in by["oracle"]})
        ratios = sorted({r["M_over_N"] for r in by["oracle"]})
        body = []
        for q in ratios:
            ref = [r for r in by["oracle"] if r["M_over_N"] == q]
            mid = [r for r in ref if r["N"] == Ns[len(Ns) // 2]][0]
            body.append([int(q), f3(mid["err_expected_unitary"]),
                         f"{mid['err_expected_unitary'] * q:.2f}", f3(mid["infid_plus"])]
                        + [f3([r for r in ref if r["N"] == N][0]["err_diamond_realised"]) for N in Ns])
        print(table(["M/N", "E[V] err", "E[V] err x M/N", "1-F(+)"]
                    + [f"realised diamond N={N}" for N in Ns], body), "\n")

    if by["stream"]:
        print("### stream\n")
        print(table(["n", "M/N", "gates", "s", "gates/s", "F same stream", "F true oracle"],
                    [[r["n"], int(r["M_over_N"]), r["gates"], r["seconds"], r["gates_per_s"],
                      f"{r['F_vs_dense_same_stream']:.6f}", f3(r["F_vs_true_oracle"])]
                     for r in by["stream"]]), "\n")

    if by["bv"]:
        print("### bv\n")
        print(table(["n", "M/N", "P(success)", "shot success"],
                    [[r["n"], int(r["M_over_N"]), f3(r["p_success_mean"]), f3(r["shot_success_rate"])]
                     for r in by["bv"]]), "\n")

    if by["forr"]:
        print("### forr\n")
        print(table(["M/N per query", "engine", "bonds", "Phi^2 exact", "p0 forrelated", "p0 random",
                     "p0 / Phi^2", "acc fixed", "acc calibrated", "bridge fid est"],
                    [[int(r["M_over_N"]), r["engine"], r["bonds"] or "", f3(r["phi2_exact_forr"]),
                      f3(r["p0_sketch_forr"]), f3(r["p0_sketch_rand"]), f3(r["p0_forr_over_phi2"]),
                      f3(r["acc_fixed_threshold"]), f3(r["acc_calibrated"]), f3(r.get("bridge_fid_est"))]
                     for r in by["forr"]]), "\n")

    if by["seam"]:
        print("### seam\n")
        body = []
        for r in by["seam"]:
            body.append([r["n"], r["func"], r["schmidt_rank_true"], r["engine"],
                         "" if r["param"] is None else r["param"], r.get("P", ""),
                         f3(r["F_global"]), f3(r.get("F_true")), f3(r.get("F_local_A")),
                         f3(r.get("fid_estimate")), r["seconds"]])
        print(table(["n", "f", "rank", "engine", "bonds/ghosts", "P", "F vs same-stream",
                     "F vs true oracle", "F local A", "bridge fid est", "s"], body), "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
