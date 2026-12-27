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
   - Supports `sequential` (naive baseline), `max_weight_kl` (pure-NumPy spectral clustering init + multi-pass Kernighan-Lin swaps maximizing intra-patch weight), custom VRAM-packed splits (`--patch-sizes`, e.g. `29,29,29,5` or `30,30,30,2`), and `--anchor` overrides for anchor-sensitivity sweeps.
   - Partitions $E(G)$ into disjoint sets $E_{\text{anchor}} \sqcup E_{\text{intra}} \sqcup E_{\text{bridge}} \sqcup E_{\text{loom}}$ with exact weight conservation (`math.fsum`, tolerance `1e-12`).
3. **Three Loom Operating Modes (`fc_loom_engine.py`, `fc_bridge_loom.py`)**
   - **Mode 1 (`fc_loom_fwd`, Circuit-Faithful Track):** Single causal forward layer-synchronous pass exchanging non-destructive `sim.prob(local_idx)` expectations $m_j^{(k)} = 1 - 2\cdot\text{prob}_1(j)$ before each Trotter layer $k$.
   - **Mode 2 (`fc_loom_sc`, Mean-Field Trajectory Track):** Damped self-consistent fixed-point iteration using a time-centered midpoint field $\bar{m}_j^{(k)} = \frac{1}{2}(m_j^{(k,\text{pre})} + m_j^{(k,\text{post})})$ ($\alpha = 0.7$, proportional adaptive halving down to $\ge 0.2$ if residual increases, $T_{\max} = 8$, convergence `< 1e-4`). Explicitly tagged `Mean-Field Iterative Solver` if Gate C detects overshoot above exact 15Q LR-QAOA.
   - **Mode 3 (`fc_loom_bridge`, Hybrid Heavy-Edge Track):** Routes the top $B \le 6$ heaviest cross-patch edges coherently via native `QrackBridge` while feeding $E_{\text{loom}}$ through Mode 1 (or Mode 2) Ghost Loom. Uses `pauli_expectation` for $Z$-readout and `qbridge_measure_shots_words` for wide registers ($N > 32$) to avoid 32-bit shot truncation.
4. **Unified Execution-Mode Toggle (`worker_fc_loom.py`)**
   - `--gpu-mode single` (Colab A100 40/80 GB & H100 80 GB default): isolated worker subprocess pinned to `device=0` using flat unpaged `QEngineOCL` up to `29Q` (`4.0 GiB` FP32 per patch) and automatic `QPager` activation at $\ge 30\text{Q}$ (`QRACK_MAX_PAGING_QB` and `QRACK_MAX_PAGE_QB <= 28`), with `gpu_cap = 1` per physical GPU to eliminate OpenCL lock contention.
   - `--gpu-mode multi` (Multi-GPU IPC): spawns one OS subprocess per patch $P_a$, exchanging $m_j^{(k)}$ via POSIX `multiprocessing.shared_memory` synchronized by two `multiprocessing.Barrier(K)` barriers per layer.
   - `--gpu-mode cpu`: forces `device=-1` for all patches (also auto-routed for patches $\le 16\text{Q}$ unless `--no-auto-cpu`).
   - Logs both 1,000-shot `r_eff` and QPU-shot-matched `r_eff_matched_qpu_shots` (`r_eff_qpu`) using each upstream QPU's exact low-shot $r_{\text{rand}}$ threshold.

---

## Directory Contents

| File | Role |
| :--- | :--- |
| [`fc_partition.py`](./fc_partition.py) | `FCPartition` dataclass, anchor selection, `sequential` and `max_weight_kl` partitioners (including custom `--patch-sizes`), disjoint edge triage, bitstring reconstruction, anchor isomorphism check, and upstream QPU reference constants (`UPSTREAM_FC_QPU_SPECS`). |
| [`fc_loom_engine.py`](./fc_loom_engine.py) | Lazy-imported `QrackSimulator` engine implementing Mode 1 (`fc_loom_fwd`), Mode 2 (`fc_loom_sc`), exact monolithic 15Q-20Q reference, `r_factorized`, 1,000-shot `r_shots`/`r_eff`, and `chi_seam`. |
| [`fc_bridge_loom.py`](./fc_bridge_loom.py) | Mode 3 (`fc_loom_bridge`) wrapper using native `QrackBridge` (1-bond `Phase + mcmtrx` RZZ decomposition, `pauli_expectation` $Z$-readout, and `qbridge_measure_shots_words` past 32Q) for $E_{\text{bridge}}$ + Ghost Loom on $E_{\text{loom}}$. |
| [`worker_fc_loom.py`](./worker_fc_loom.py) | Pre-import `QRACK_*` configurator (`QRACK_MAX_PAGE_QB <= 28` / `QPager` routing at $\ge 30\text{Q}$, `gpu_cap=1/GPU`), `--gpu-mode single|multi|cpu` dispatcher, POSIX `SharedMemory` dual-barrier IPC coordinator, `r_eff_matched_qpu_shots` logging, and deduplicated JSONL/Parquet exporter. |
| [`fc_viz.py`](./fc_viz.py) | Dark-mode ASCII-only figures: **Fig M1** (`fig_m1_fc15_audit.png`), **Fig M2** (`fig_m2_fc_width_ceiling.png`), **Fig M3** (`fig_m3_patch_scaling_frontier.png`). |
| [`fc_verify.py`](./fc_verify.py) | Automated 18-check `--unit` suite (ASCII-only, isolation, optima, partitions, IPC parity, 6Q full-bridge convergence, 40Q wide-shot, 14Q `QPager` parity) and Phase 1 `--gates` (Gates A-D) 15Q anti-cheating verification suite. |
| [`lr_qaoa_fc_modular.ipynb`](./lr_qaoa_fc_modular.ipynb) | Standalone Colab (A100/H100) and local notebook covering Phases 0-4 (including Phase 1.5 CPU attribution/5-anchor diagnostics) with Cell 0 Colab form toggles. |
| [`docs/Gauge-Fixed Mean-Field Ghost Loom and Heavy-Edge QrackBridge Report.pdf`](./docs/Gauge-Fixed%20Mean-Field%20Ghost%20Loom%20and%20Heavy-Edge%20QrackBridge%20Report.pdf) | Full scientific and engineering report covering methodology, verification gates, and 40 GiB A100 scaling results. |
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

# 93Q FC (30-30-30-2Q Colab A100 40 GB single-GPU QPager), Mode 1 forward loom at p=5
python3 algorithms/lr-qaoa-fc/worker_fc_loom.py \
  --nq 93 --p 5 --delta 0.20 --mode fc_loom_fwd --gpu-mode single \
  --patch-sizes 30,30,30,2 --shots 1000 \
  --out-jsonl algorithms/lr-qaoa-fc/outputs/telemetry_fc_loom.jsonl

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

---

## Verified Full 40 GiB A100 Results (Commit `22269dd`, `QUICK_DEMO=False`)

Executed end-to-end on Colab NVIDIA A100-SXM4-40GB (`pyqrack==2.35.0`, zero errors across all phases, `109` deduplicated rows exported to `telemetry_fc_loom.parquet`).

### Phase 0 (`fc_verify.py --unit` — 18/18 PASS)

- **Structural & Isolation:** ASCII-only check (6 `.py` files) and pre-import isolation (`'pyqrack'` absent from coordinator `sys.modules`).
- **Exact Optima & Partitions:** CPLEX optima verified (`15Q: 46.7`, `56Q: 669.3`, `93Q: 1775.4`, `iso_diff=0.00e+00`); KL partitions maximize intra-patch weight across all topologies including custom `93Q 29-29-29-5Q` (`intra_w=1148.80`, `1320/4278` exact edges).
- **IPC & Backend Parity:** `cpu`/`single`/`multi` match within `diff_multi=1.41e-07` (Mode 1) and `5.92e-08` (Mode 2); `QPager` 14Q (`page_qb=12`) matches flat `QEngineOCL` (`0.876281`, `diff=2.30e-09`).
- **`QrackBridge` Checks:** 15Q `3x5Q` unit (`fallback_ok=True`, `bridge_bonds=4`, `peak_bonds=6`, `r_fac=0.9024`); 6Q full-bridge convergence vs. exact $K=1$ (`r_K1=0.900550`, `r_B6=0.900439`, `diff=1.11e-04`, `trunc=0`); 40Q wide-shot sampling (`0/640` bit mismatches across qubits `32..39`).

### Phase 1 (`15Q FC`, $\Delta = 0.63$, Gates A-D — PASS)

- **Exact 15Q Monolithic Baseline:** `0.83819` (`p=3`), `0.92345` (`p=5`), `0.94059` (`p=7`), `0.95716` (`p=10`), `0.97209` (`p=15`) — matching published targets within `5e-5`.
- **Gate A ($K=1$ anchor shift):** PASS (monotonic, max $|\Delta r_{\text{anchor}}| = +0.03809 \le 1/15$).
- **Gate B ($-\gamma_k$ control):** PASS (`max r_eff(shots) = -0.89168`, `max r_eff(fac) = -0.88516`).
- **Gate C (no-overshoot audit):** PASS with explicit tags — Mode 1 bounded vs. $K=1$ (`max diff = +0.01009`), tagged `Gauge-Fixed Mean-Field Loom (O(1/N) Anchor Shift vs Unpinned 15Q)`; Mode 2 tagged `Mean-Field Iterative Solver`.
- **Gate D (hard-cut ablation):** PASS (`mean_loom_lift = +0.02284`, `mean_kl_vs_seq = +0.01749`, `3x5Q` intra-patch weight `15.60 -> 27.90`, `4x4Q` `8.80 -> 23.00`).

### Phase 1.5 (CPU Diagnostics — Attribution & Anchor Sensitivity)

- **KL Clustering vs. Ghost Loom Attribution ($\Delta = 0.20$):**
  - `56Q 4x14Q p=3`: `seq(lam=0)=0.86180`, `kl(lam=0)=0.87228` (`kl_lift=+0.01048`), `kl(lam=1)=0.87335` (`loom_lift=+0.00107`).
  - `56Q 4x14Q p=5`: `seq(lam=0)=0.86882`, `kl(lam=0)=0.88065` (`kl_lift=+0.01183`), `kl(lam=1)=0.88238` (`loom_lift=+0.00173`).
  - `93Q 6x16Q p=3`: `seq(lam=0)=0.87341`, `kl(lam=0)=0.88204` (`kl_lift=+0.00863`), `kl(lam=1)=0.88332` (`loom_lift=+0.00128`).
- **56Q `4x14Q` 5-Anchor Sensitivity (`p=3`, $\Delta = 0.20$, $\lambda_{\text{loom}}=1$):** Across `max_wdeg`, `min_wdeg`, and 3 random anchors: `min=0.87273`, `max=0.87442`, `span=0.00170`, `std=0.00065` — all 5 anchors beat `H2-1` (`r=0.87183`).

### Phase 2 (Width Ceiling & Patch-Scaling Frontier — 43/43 OK, `batch_wall=724.39 s`, `workers=11, gpu_cap=1`)

Mode 1 (`fc_loom_fwd`, $\Delta = 0.20$, `shots=1000`) compared against upstream Quantinuum QPU anchors. `r_eff_qpu` evaluates each simulated `r_shots` against the matched QPU's exact low-shot $r_{\text{rand}}$ threshold (`0.8608` at 8 shots for `H2-1`, `0.8683` at 10 shots for `Helios-1`) alongside the 1,000-shot `r_eff`.

| Instance (QPU Anchor) | Partition | Backend | $p$ | `r_fac` | `r_shots` | `r_eff` (1k) | `r_eff_qpu` (Matched) | Wall Time |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **56Q** (`H2-1`, 8 shots: `r=0.8718`, `r_eff=0.0793`) | `4x14Q` | CPU | 3 | `0.8734` | `0.8738` | `0.2622` | `0.0938` | `3.96 s` |
| **56Q** | `3x19Q` | GPU flat | 3 | `0.8785` | `0.8783` | `0.2881` | `0.1257` | `3.28 s` |
| **56Q** | `2x28Q` | GPU flat | 3 | `0.8860` | `0.8853` | `0.3294` | `0.1764` (`2.2x H2-1`) | `19.83 s` |
| **56Q** | `3x19Q` | GPU flat | 5 | `0.8892` | `0.8887` | `0.3493` | `0.2008` | `3.42 s` |
| **56Q** | `2x28Q` | GPU flat | 5 | `0.8982` | `0.8979` | `0.4031` | `0.2669` (`3.4x H2-1`) | `27.18 s` |
| **93Q** (`quantinuum_helios_1`, 10 shots: `r=0.8747`, `r_eff=0.0486`) | `6x16Q` | CPU | 3 | `0.8833` | `0.8832` | `0.2053` | `0.1130` | `9.17 s` |
| **93Q** | `5x19Q` | GPU flat | 3 | `0.8859` | `0.8862` | `0.2255` | `0.1356` | `2.13 s` |
| **93Q** | `4x23Q` | GPU flat | 3 | `0.8887` | `0.8889` | `0.2441` | `0.1563` | `3.34 s` |
| **93Q** | `29-29-29-5Q` | GPU flat | 3 | `0.8908` | `0.8915` | `0.2620` | `0.1764` | `77.80 s` |
| **93Q** | `30-30-30-2Q` | GPU `QPager` | 3 | `0.8915` | `0.8916` | `0.2622` | `0.1766` (`3.6x Helios-1`) | `160.59 s` |
| **93Q** | `6x16Q` | CPU | 5 | `0.8896` | `0.8891` | `0.2457` | `0.1581` | `12.41 s` |
| **93Q** | `5x19Q` | GPU flat | 5 | `0.8930` | `0.8934` | `0.2750` | `0.1908` | `2.20 s` |
| **93Q** | `4x23Q` | GPU flat | 5 | `0.8964` | `0.8960` | `0.2925` | `0.2103` | `3.80 s` |
| **93Q** | `29-29-29-5Q` | GPU flat | 5 | `0.8991` | `0.8992` | `0.3141` | `0.2345` | `109.92 s` |
| **93Q** | `30-30-30-2Q` | GPU `QPager` | 5 | `0.8999` | `0.9005` | `0.3229` | `0.2443` (`5.0x Helios-1`) | `229.30 s` |

- Intermediate widths (`20Q`-`75Q` at `p=3`) all cleared the random threshold (`r_eff = 0.246-0.464`).
- `93Q 3x31Q` (`40.00 GiB` estimated statevector) was cleanly guarded by the `0.80 * 40.0 GiB` VRAM safety cap (`skip_vram`), while `30-30-30-2Q` (`24.0 GiB` active via `QPager`) completed cleanly.

### Phase 3 (Hybrid Heavy-Edge `QrackBridge` ROI — 12/12 OK, `batch_wall=435.78 s`)

- **`15Q 3x5Q` (`p=3`):** `r_fac` rises `0.8864 -> 0.9024` (`B=4,6`, `d_reff=+0.0549`, `exceeds_3sig=True`).
- **`20Q 2x10Q` (`p=3`):** `r_fac` rises `0.8384 -> 0.8525` (`B=6`, `d_reff=+0.0331`, `exceeds_3sig=True`).
- **`56Q 3x19Q` (`p=3`):** `r_fac` rises monotonically `0.8785 -> 0.8789 -> 0.8792 -> 0.8796` (`B=0,2,4,6`, `peak_b=2`, `r_shots=0.8785-0.8800`), documenting the honest ROI boundary where bridging `B <= 6` of `1,008` cross-patch edges falls inside 1,000-shot Monte Carlo variance (`exceeds_3sig=False`) while costing `79-176 s` vs. `3.28 s` for unbridged `fc_loom_fwd`.
