# ThereminQ Modular FC — Gauge-Fixed Mean-Field Ghost Loom & Heavy-Edge QrackBridge (`algorithms/lr-qaoa-fc/`)

> **ThereminQ Modular FC Track (Explicitly Separated from Native Qrack Benchmark)**
>
> This directory implements an isolated **ThereminQ Modular Seam** research track for dense Fully Connected ($K_N$) weighted Max-Cut LR-QAOA (`arXiv:2502.06471v2`, 15Q–93Q). It is **separate** from the released native Qrack / PyQrack benchmark in [`../lr-qaoa/`](../lr-qaoa/) and must **never** be merged into native Qrack QPU-parity leaderboards without its solver classification tag.
> - `algorithms/lr-qaoa/` remains **completely untouched**; this track only imports graph, optimum, schedule, and evaluator loaders read-only from `../lr-qaoa/lrqaoa_io.py`.
> - All Python source files are strictly ASCII-only and OpenCL-only (no CUDA or ROCm dependencies).
> - `pyqrack` is lazily imported inside isolated worker functions only (`"pyqrack"` stays absent from coordinator `sys.modules`).
> - Telemetry exports strictly to `algorithms/lr-qaoa-fc/outputs/telemetry_fc_loom.jsonl` and `.parquet`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/algorithms/lr-qaoa-fc/lr_qaoa_fc_modular.ipynb)

---

## Architecture Overview

1. **Exact Single-Spin $Z_2$ Gauge Fixing (`fc_partition.py`)**
   - Pins anchor vertex $q_0 = \arg\max_u \sum_v w_{uv}$ to $Z_0 \equiv +1$ (bit `0` in reconstructed $N$-bit strings), reducing $K_N$ to $N - 1$ active qubits with exact cut invariance $C(x) = C(\bar{x})$.
2. **Weight-Aware Partitioning & Strict Edge Triage (`fc_partition.py`)**
   - Supports `sequential` (naive baseline) and `max_weight_kl` (pure-NumPy spectral clustering init + multi-pass Kernighan-Lin swaps maximizing intra-patch weight).
   - Partitions $E(G)$ into disjoint sets $E_{\text{anchor}} \sqcup E_{\text{intra}} \sqcup E_{\text{bridge}} \sqcup E_{\text{loom}}$ with exact weight conservation (`math.fsum`, tolerance `1e-12`).
3. **Three Loom Operating Modes (`fc_loom_engine.py`, `fc_bridge_loom.py`)**
   - **Mode 1 (`fc_loom_fwd`, Circuit-Faithful Track):** Single causal forward layer-synchronous pass exchanging non-destructive `sim.prob(local_idx)` expectations $m_j^{(k)} = 1 - 2\cdot\text{prob}_1(j)$ before each Trotter layer $k$.
   - **Mode 2 (`fc_loom_sc`, Mean-Field Trajectory Track):** Damped self-consistent fixed-point iteration using a time-centered midpoint field $\bar{m}_j^{(k)} = \frac{1}{2}(m_j^{(k,\text{pre})} + m_j^{(k,\text{post})})$ ($\alpha = 0.4$, adaptive halving to `0.2` if residual increases, $T_{\max} = 8$, convergence `< 1e-4`). Explicitly tagged `Mean-Field Iterative Solver` if Gate C detects overshoot above exact 15Q LR-QAOA.
   - **Mode 3 (`fc_loom_bridge`, Hybrid Heavy-Edge Track):** Routes the top $B \le 6$ heaviest cross-patch edges coherently via native `QrackBridge` while feeding $E_{\text{loom}}$ through Mode 1 (or Mode 2) Ghost Loom.
4. **Unified Execution-Mode Toggle (`worker_fc_loom.py`)**
   - `--gpu-mode single` (Colab A100 40/80 GB & H100 80 GB default): single isolated worker subprocess pinned to `device=0` with VRAM-sized `QRACK_MAX_PAGING_QB` / `QRACK_MAX_ALLOC_QB`.
   - `--gpu-mode multi` (Multi-GPU IPC): spawns one OS subprocess per patch $P_a$, exchanging $m_j^{(k)}$ via POSIX `multiprocessing.shared_memory` synchronized by two `multiprocessing.Barrier(K)` barriers per layer.
   - `--gpu-mode cpu`: forces `device=-1` for all patches (also auto-routed for patches $\le 16\text{Q}$ unless `--no-auto-cpu`).

---

## Directory Contents

| File | Role |
| :--- | :--- |
| [`fc_partition.py`](./fc_partition.py) | `FCPartition` dataclass, anchor selection, `sequential` and `max_weight_kl` partitioners, disjoint edge triage, bitstring reconstruction, and anchor isomorphism check. |
| [`fc_loom_engine.py`](./fc_loom_engine.py) | Lazy-imported `QrackSimulator` engine implementing Mode 1 (`fc_loom_fwd`), Mode 2 (`fc_loom_sc`), exact monolithic 15Q-20Q reference, `r_factorized`, 1,000-shot `r_shots`/`r_eff`, and `chi_seam`. |
| [`fc_bridge_loom.py`](./fc_bridge_loom.py) | Mode 3 (`fc_loom_bridge`) wrapper using native `QrackBridge` (1-bond `Phase + mcmtrx` RZZ decomposition) for $E_{\text{bridge}}$ + Ghost Loom on $E_{\text{loom}}$. |
| [`worker_fc_loom.py`](./worker_fc_loom.py) | Pre-import `QRACK_*` configurator, `--gpu-mode single|multi|cpu` dispatcher, POSIX `SharedMemory` dual-barrier IPC coordinator, and deduplicated JSONL/Parquet exporter. |
| [`fc_viz.py`](./fc_viz.py) | Dark-mode ASCII-only figures: **Fig M1** (`fig_m1_fc15_audit.png`), **Fig M2** (`fig_m2_fc_width_ceiling.png`), **Fig M3** (`fig_m3_patch_scaling_frontier.png`). |
| [`fc_verify.py`](./fc_verify.py) | Automated `--unit` structural/parity suite and Phase 1 `--gates` (Gates A-D) 15Q anti-cheating verification suite. |
| [`lr_qaoa_fc_modular.ipynb`](./lr_qaoa_fc_modular.ipynb) | Standalone Colab (A100/H100) and local notebook covering Phases 0-4 with top-level `GPU_MODE` toggle. |
| [`docs/ThereminQ Modular FC Implementation Plan.pdf`](./docs/ThereminQ%20Modular%20FC%20Implementation%20Plan.pdf) | Engineering and verification plan PDF. |

---

## Quickstart

### Phase 0 & Phase 1 Verification

```bash
# Unit, isolation, edge conservation, CPLEX optima (46.7 / 669.3 / 1775.4), and GPU-mode parity
python3 algorithms/lr-qaoa-fc/fc_verify.py --unit

# Phase 1 15Q FC anti-cheating verification gates (A-D)
python3 algorithms/lr-qaoa-fc/fc_verify.py --gates
```

### Worker CLI Examples

```bash
# 56Q FC (4x14Q CPU fast path), Mode 1 forward loom
python3 algorithms/lr-qaoa-fc/worker_fc_loom.py \
  --nq 56 --p 3 --delta 0.20 --mode fc_loom_fwd --gpu-mode cpu \
  --n-patches 4 --max-patch-qb 14 --shots 1000 \
  --out-jsonl algorithms/lr-qaoa-fc/outputs/telemetry_fc_loom.jsonl

# 56Q FC (2x28Q Colab A100/H100 single-GPU VRAM-resident), Mode 2 self-consistent loom
python3 algorithms/lr-qaoa-fc/worker_fc_loom.py \
  --nq 56 --p 3 --delta 0.20 --mode fc_loom_sc --gpu-mode single \
  --n-patches 2 --max-patch-qb 28 --shots 1000 \
  --out-jsonl algorithms/lr-qaoa-fc/outputs/telemetry_fc_loom.jsonl \
  --consolidate-parquet algorithms/lr-qaoa-fc/outputs/telemetry_fc_loom.parquet

# 93Q FC (4x23Q multi-GPU IPC via SharedMemory + dual Barrier)
python3 algorithms/lr-qaoa-fc/worker_fc_loom.py \
  --nq 93 --p 3 --delta 0.20 --mode fc_loom_fwd --gpu-mode multi \
  --n-patches 4 --max-patch-qb 23 --shots 1000 \
  --out-jsonl algorithms/lr-qaoa-fc/outputs/telemetry_fc_loom.jsonl

# Hybrid Heavy-Edge QrackBridge (B=4 heaviest cross-patch edges) + Ghost Loom
python3 algorithms/lr-qaoa-fc/worker_fc_loom.py \
  --nq 20 --p 3 --delta 0.30 --mode fc_loom_bridge --bridge-bonds 4 \
  --gpu-mode cpu --n-patches 2 --max-patch-qb 10 --shots 1000 \
  --out-jsonl algorithms/lr-qaoa-fc/outputs/telemetry_fc_loom.jsonl
```

---

## Verification Gates Summary (15Q FC, $\Delta = 0.63$)

| Gate | Experiment | Pass / Classification Criterion |
| :--- | :--- | :--- |
| **Gate A** | $K=1$ ($14Q + 1$ pinned anchor) vs. monolithic 15Q exact | Reports $\Delta r_{\text{anchor}}(p)$; monotonic growth within $O(1/N)$ |
| **Gate B** | Sign-flip control $\gamma_k \to -\gamma_k$ ($3\times 5Q$, $4\times 4Q$, Modes 1 & 2) | $r_{\text{eff}} \le 0.0$ at every depth $p$ |
| **Gate C** | No-overshoot audit vs. monolithic 15Q exact | Mode 1 stays $\le r_{\text{exact}}(p)$; if Mode 2 exceeds $r_{\text{exact}} + 2\sigma$, tag as `Mean-Field Iterative Solver` |
| **Gate D** | Hard-cut ablation ($\lambda_{\text{loom}} = 0$ vs. $1$) & partitioner comparison | Quantifies $\Delta r_{\text{loom}}$ and verifies `max_weight_kl` beats `sequential` |

### Verified CPU Baseline Snapshot (`fc_verify.py --unit` & `--gates`)

- **Phase 0 (`--unit`)**: All checks PASS — ASCII-only (6 `.py` files), pre-import isolation, exact CPLEX optima (`46.7`, `669.3`, `1775.4`, `iso_diff=0.0`), `cpu`/`single`/`multi` IPC parity (`diff_multi=5.84e-08` Mode 1, `4.61e-09` Mode 2), and `QrackBridge` unit check (`fallback_ok=True`, `bridge_bonds=4`, `peak_bonds=6`).
- **Exact 15Q Monolithic Baseline ($\Delta = 0.63$)**: `0.83819` (`p=3`), `0.92345` (`p=5`), `0.94059` (`p=7`), `0.95716` (`p=10`), `0.97209` (`p=15`) — matching published targets within `5e-5`.
- **Gate A ($K=1$ anchor shift)**: PASS (monotonic, max $|\Delta r_{\text{anchor}}| = +0.03809 \le 1/15$).
- **Gate B ($-\gamma_k$ control)**: PASS (`max r_eff(shots) = -1.20792`, `max r_eff(fac) = -0.88516`).
- **Gate C (no-overshoot audit)**: PASS with explicit tags — Mode 1 bounded vs. $K=1$ (`max diff = +0.01009`), tagged `Gauge-Fixed Mean-Field Loom (O(1/N) Anchor Shift vs Unpinned 15Q)`; Mode 2 tagged `Mean-Field Iterative Solver`.
- **Gate D (hard-cut ablation)**: PASS (`mean_loom_lift = +0.02284`, `mean_kl_vs_seq = +0.01749`, `3x5Q` intra-patch weight `15.60 -> 27.90`, `4x4Q` `8.80 -> 23.00`).

