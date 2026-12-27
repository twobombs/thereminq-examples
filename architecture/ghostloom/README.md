# Ghost Loom Architectures (`architecture/ghostloom/`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/architecture/ghostloom/ghostloom_colab.ipynb)

> **Folder Guidance:** This directory consolidates the two **Ghost Loom** modular quantum-simulation architectures in `thereminq-examples` — along with the two bundled technical report PDFs, five runnable examples (pure-Python fallback + lazy `pyqrack` backend), a Colab notebook, and an automated test suite:
> - **Original Replica Ghost Loom** — derived from [`devices/announced/nighthawk-r3/`](../../devices/announced/nighthawk-r3/) ([arXiv Preprint PDF](./docs/The_Original_Ghost_Loom_Architecture_(arXiv_Preprint).pdf))
> - **Gauge-Fixed Mean-Field Ghost Loom & Heavy-Edge `QrackBridge`** — derived from [`algorithms/lr-qaoa-fc/`](../../algorithms/lr-qaoa-fc/) ([Formal Technical Report PDF](./docs/Gauge-Fixed_Mean-Field_Ghost_Loom_and_Heavy-Edge_QrackBridge_Report.pdf))

Both architectures share the **Ghost Loom** principle — *weaving disjoint exact/compressed quantum registers across entanglement boundaries without merging them into an intractable monolithic state vector* — yet they target opposite topological regimes and pair naturally with **`QrackAceBackend` (ACE)** and **`QrackBridge`**.

---

## 1. Architectural Lineage & Diagrams

### 1.1 Two-Level ACE + Original Replica Ghost Loom (`nighthawk-r3`)

Inside each superconducting chiplet/tile, `QrackAceBackend` (ACE) compresses the 2D lattice using an annealed 8-patch ring (`--no-ace-error-detection`). Between chiplets/tiles, isolated `chipworker` subprocesses exchange cross-chip `CZ`/`ACZ` gates using exact local **ghost qubit replicas** (`--loom ghost`):

```mermaid
flowchart LR
    subgraph ChipA["Chiplet / Tile A (chipworker, OpenCL die 0)"]
        direction TB
        ACE_A["QrackAceBackend (8-patch ring, no ED ancilla)"]
        GhostB["Ghost Band: replica b' of partner anchor b"]
        ACE_A ---|"Exact local CZ(a, b')"| GhostB
    end

    subgraph Loom["Outer Coordinator (4-colour schedule A,B,C,D)"]
        Sched["Dispatches cross-chip CZ/ACZ & tracks ghost drift"]
    end

    subgraph ChipB["Chiplet / Tile B (chipworker, OpenCL die 1)"]
        direction TB
        GhostA["Ghost Band: replica a' of partner anchor a"]
        ACE_B["QrackAceBackend (8-patch ring, no ED ancilla)"]
        GhostA ---|"Exact local CZ(a', b)"| ACE_B
    end

    ChipA <-->|"l-coupler seam"| Loom
    Loom <-->|"l-coupler seam"| ChipB
```

### 1.2 $\mathbb{Z}_2$ Gauge-Fixed Mean-Field Ghost Loom + Heavy-Edge `QrackBridge` (`lr-qaoa-fc`)

For dense fully connected ($K_N$) weighted Max-Cut LR-QAOA where `73-82%` of edges cross patch boundaries, exact single-spin $\mathbb{Z}_2$ gauge fixing breaks global spin-flip symmetry so dynamic longitudinal mean fields carry coherent signal across $E_{\text{loom}}$, while optional `QrackBridge` routes the top $B \le 6$ heaviest seam edges coherently via 1-bond CP $R_{ZZ}$ synthesis:

```mermaid
flowchart TD
    G["Weighted Complete Graph K_N (N in 15..93)"] --> GF["Exact Z2 Gauge Fixing: pin max-wdeg anchor q0 to Z = +1"]
    GF --> KL["Weight-Aware Spectral + KL Partitioning (max_weight_kl)"]
    KL --> Triage["Disjoint 4-Way Edge Triage (math.fsum tol 1e-12)"]
    Triage --> Ea["E_anchor: static exact RZ(w_{q0,i})"]
    Triage --> Ei["E_intra: exact RZZ inside K patches (14Q-30Q)"]
    Triage --> Eb["E_bridge: top B<=6 heavy edges -> QrackBridge (1-bond CP)"]
    Triage --> El["E_loom: remaining O(N^2) edges -> Mean-Field h_i^(k)"]
    Ea --> IPC["Layer-Synchronous Evolution (POSIX SharedMemory + dual Barrier)"]
    Ei --> IPC
    Eb --> IPC
    El --> IPC
    IPC --> Eval["Dual Estimators: r_fac (exact factorized) & r_shots / r_eff_qpu"]
```

### 1.3 Three-Engine Collaboration Map

```mermaid
flowchart TB
    W["Target Quantum Workload"] --> Q{"Graph Topology & Observable"}
    Q -->|"Sparse 2D multi-chip / tiled lattice (r3t, clover6, r3x2t)"| S1["ACE inside tiles + Replica Ghost Loom between tiles"]
    Q -->|"Dense uniform K_N optimization (56Q-93Q LR-QAOA)"| S2["Z2 Gauge-Fixed Mean-Field Ghost Loom + max_weight_kl"]
    Q -->|"Modular / clustered dense graph with heavy inter-patch bridges"| S3["Heavy-Edge QrackBridge (B<=6) + Mean-Field Ghost Loom"]
    Q -->|"Shallow (d<=4) or 14-16Q multi-round QEC code unit across seam"| S4["Localized QrackBridge (2-4 bonds) + Replica Ghost Loom field"]
```

---

## 2. Side-by-Side Comparison

| Dimension | Original Replica Ghost Loom (`nighthawk-r3/`) | Gauge-Fixed Mean-Field Ghost Loom (`lr-qaoa-fc/`) |
| :--- | :--- | :--- |
| **Target Topology** | Sparse 2D square lattices (`12x10`, `20x26`) with sparse point-to-point l-couplers (`K = 4-102` links) | Dense fully connected ($K_N$) Max-Cut graphs with $O(N^2)$ cross-patch edges (`1,008-3,174` cut edges) |
| **Cross-Seam Mechanism** | **Exact quantum ghost replicas** of partner link-anchor qubits inside adjacent chip simulators | **Scalar longitudinal mean fields** $h_i^{(k)} = w_{q_0,i} + \lambda_{\text{loom}}\sum_{(i,j)\in E_{\text{loom}}} w_{ij} m_j^{(k)}$ seeded by $\mathbb{Z}_2$ gauge fixing |
| **Intra-Chip / Patch Engine** | `QrackAceBackend` (8-patch ring per tile) in isolated `chipworker` subprocesses | Exact `QrackSimulator` / `QPager` per Kernighan-Lin cluster (`14Q-30Q` patches) |
| **Mean-Field Behavior** | On Haar random circuits (no global bias), unguided marginal phases $\pi P(1)$ coincide with cutting links ($F_c = 0.49$) | On Max-Cut QAOA, pinning $Z_{q_0}=+1$ breaks global $\mathbb{Z}_2$ symmetry so $m_j^{(k)} \ne 0$ carries coherent signal |
| **Entanglement Horizon** | **Exact 1-hop quantum entanglement** inside the ghost band; drops to `0.25` at 3 hops | Product state across $E_{\text{loom}}$ (optional coherent `QrackBridge` on top $B \le 6$ heavy edges) |
| **Primary Verification Metric** | Whole-distribution $F_c$, 8-qubit block fidelity $F_8$, Shor logical fidelity, Bell fidelity | Exact factorized ratio $r_{\text{fac}}$, sampled $r_{\text{shots}}$, QPU-shot-matched $r_{\text{eff,qpu}}$, Gates A-D |
| **Production Scale Verified** | `240Q` (`r3x2s`), `520Q` (`r3t`), `720Q` (`clover6`), `1,040Q` (`r3x2t`) on 22-80 GB GPUs | `56Q 2x28Q p=5` (`r=0.8982`, `3.4x H2-1`) and `93Q 30-30-30-2Q p=5` (`r=0.9000`, `4.9-5.0x Helios-1`) |

---

## 3. Architecture 1: Original Replica Ghost Loom (`nighthawk-r3/`)

### Core Mechanism
For every inter-chip l-coupler joining anchor qubit $a \in \text{Chip A}$ and anchor qubit $b \in \text{Chip B}$, Chip A allocates an exact quantum replica ("ghost" $b'$) on a spare `QrackAceBackend` site coupled directly to $a$, and Chip B symmetrically allocates $a'$ coupled to $b$. Cross-chip `CZ`/`ACZ` gates execute locally and exactly on `(a, b')` and `(a', b)`.

### Key Advantages & Empirical Highlights
- **Depth-independent fidelity plateau:** Across 142 exact-reference Configuration Lab configurations (`<= 24Q`), Replica Ghost Loom sustains $F_c = 0.75$ (`d=8`) and $F_c = 0.74$ (`d=12`) across 3 links — beating Mean-Field Loom (`0.49`), Sample Loom (`0.47-0.49`), and Cut-Links (`0.49`), which all coincide on unbiased random circuits.
- **Preserves local unitarity:** On `CZ * CZ = I` applied to $|+\rangle|+\rangle$, Replica Ghost Loom recovers exact $\langle X\rangle = +1.000000$, while Mean-Field Loom suffers a full sign inversion to $-1.000000$.
- **Exact ghost-band readout:** Reading cross-link observables inside one chip's ghost band yields exact `1.000/1.000` logical fidelity on Shor's `[[9,1,3]]` code (both between-blocks and through-blocks cuts) and exact `1.00` Bell-pair fidelity across 1 hop.
- **Breaks the monolithic ACE patch-ring wall:** An OR-Tools CP-SAT proof (`lab/ring520.py`) established that no 8-patch ring fits the `20x26 = 520Q` Nighthawk r3 lattice below 66 qubits/patch. Tiling `r3` into `2x2` tiles (`r3t`: two `10x12` `nighthawk120t` + two `10x14` `nighthawk140`, `46` internal loom links) preserves all `994` couplers exactly; tiling `r3x2` into `2x4` tiles (`r3x2t`, `92` internal + `10` l-couplers = `102` loom links) brings `1,040Q` to OpenCL GPUs.
- **3D face-to-face stacking (`--stack`):** Spreading 10 l-couplers across all 4 borders instead of crowding 2-3 edge patches cuts per-chip memory and runtime by **~66%** (`1.3-1.8 GiB` down to `~0.6 GiB/chip` on `r3x2s`).
- **Validated operating directives & limitation:** Always pass `--no-ace-error-detection` past cycle 4 (avoids PyQrack 2.30.6 NaN failures and halves patch VRAM). On multi-chiplet fields (`> 2` chips), the **Quantum NUMA Entanglement Horizon** limits exact end-to-end entanglement to **1 hop** (2 hops lives only inside the relay chip; 3 hops collapses to `0.25`). IBM's planned two-chip `r3x2` operates strictly inside the exact 1-hop regime.

### Individual Use Cases
1. Pre-silicon simulation and layout planning of IBM Nighthawk `r3` (`520Q`) and two-chip `r3x2` (`1,040Q`).
2. Multi-chiplet topology trade-offs (`grid`, `ring`, `hub`, `wheel`, `--stack`) on 8 GB to 80 GB OpenCL GPUs.
3. Traversable wormhole (`ER=EPR`) mutual-information benchmarking (`I_PT = 0.24103` vs. `0.24107` exact; mean-field collapses to `0.00172`).
4. Cross-link stabilizer / Bell-pair checks straddling a single physical interconnect.

---

## 4. Architecture 2: Gauge-Fixed Mean-Field Ghost Loom (`lr-qaoa-fc/`)

### Core Problem & Mechanism
On dense complete graphs ($K_N$), two barriers defeat naive partitioning:
1. **Volume-Law / High-Treewidth Barrier:** Any $K$-patch split cuts `73-82%` of edges (`56Q 4x14Q`: `73.6%`; `93Q 6x16Q`: `82.4%`).
2. **Exact $\mathbb{Z}_2$ Symmetry Annihilation:** Both $|+\rangle^{\otimes N}$ and the LR-QAOA unitary commute with $P_X = \bigotimes_u X_u$, forcing $\langle Z_j \rangle^{(k)} \equiv 0$ identically at every layer for unpinned states — collapsing naive Hartree mean-field to zero.

The architecture resolves both barriers via:
1. **Exact single-spin $\mathbb{Z}_2$ gauge fixing:** Pin the highest weighted-degree hub $q_0 = \arg\max_u \sum_v w_{uv}$ to $Z_{q_0} \equiv +1$ ($x_{q_0} = 0$). Cut invariance $C(z) = C(-z)$ guarantees $\Delta C = 0$, reduces active width to $N - 1$, converts $E_{\text{anchor}}$ into exact single-qubit $R_Z$ fields, and explicitly seeds $m_j^{(1)} \ne 0$ after layer 0.
2. **Weight-aware Spectral + Kernighan-Lin partitioning (`max_weight_kl`):** Captures `1.4x-1.6x` more Hamiltonian weight inside exact patches than edge count alone (e.g., `61.9%` of weight inside `50.9%` of edges on `56Q 2x28Q`).
3. **Disjoint 4-way edge triage:** $E(G) = E_{\text{anchor}} \sqcup E_{\text{intra}} \sqcup E_{\text{bridge}} \sqcup E_{\text{loom}}$, conserving total weight via `math.fsum` to `< 1e-12`.
4. **Two temporal modes:**
   - **Mode 1 (`fc_loom_fwd`):** Causal single-pass layer-synchronous update (`1x` cost; circuit-faithful with documented $O(1/N)$ anchor shift).
   - **Mode 2 (`fc_loom_sc`):** Damped time-centered midpoint fixed-point solver ($\alpha_0 = 0.7$, adaptive halving $\ge 0.2$, tol $10^{-4}$; tagged `Mean-Field Iterative Solver` when Gate C detects overshoot above exact $K_N$).

### Key Advantages & Empirical Highlights (40 GiB A100, Commit `22269dd`)
- **Automated Anti-Cheating Verification (Gates A-D):** All pass on `15Q FC` ($\Delta = 0.63$): Gate A anchor shift bounded ($\le +0.0381$, decaying to `0.006-0.010` at $p=5\text{--}15$); Gate B sign-flip control ($-\gamma_k$) strictly below random guessing (`max r_eff = -0.8917` shots, `-0.8852` fac); Gate C explicitly classifies Mode 1 vs. Mode 2; Gate D confirms positive Ghost Loom lift (`+0.02284`) and KL lift (`+0.01749`).
- **Additive attribution at 56Q `4x14Q`:** `max_weight_kl` adds `+0.01048` (`p=3`) / `+0.01183` (`p=5`), while Ghost Loom ($\lambda=1$ vs. `0`) adds `+0.00107` (`p=3`) rising **+62%** to `+0.00173` (`p=5`) as mean $|m|$ grows. Five-anchor sensitivity span is just `0.00170` ($\sigma = 0.00065$), every anchor beating `H2-1`.
- **Asymmetric VRAM packing:** Packing 92 active qubits into `29-29-29-5Q` (flat `QEngineOCL`, `~12 GiB`) or `30-30-30-2Q` (`QPager`, `24 GiB`) achieves `r_shots = 0.9005` (`5.0x Helios-1` shot-matched $r_{\text{eff,qpu}}$) at `93Q p=5` on a single 40 GiB A100, guarded by an 80% VRAM pre-flight check.
- **Multi-GPU IPC & pre-import isolation:** Worker subprocesses set all `QRACK_*` env vars before lazily importing `pyqrack`; `multi` mode exchanges $m^{(k)}$ via POSIX `SharedMemory` with dual `Barrier` sync (parity to `1.41e-7` Mode 1 / `5.92e-8` Mode 2).

### Individual Use Cases
1. Benchmarking dense weighted Max-Cut LR-QAOA beyond monolithic statevector memory (`40Q-93Q+`).
2. Comparing simulation quality fairly against low-shot QPU runs (`H2-1` 8 shots, `Helios-1` 10 shots) via `r_eff_matched_qpu_shots`.
3. Rapid CPU-only pre-screening (`56Q 4x14Q` in `~4-5 s`, `93Q 6x16Q` in `~9 s`) before scaling to wide GPU patches.

---

## 5. Combined Advantages: Collaborating with `QrackBridge` and ACE

### 5.1 Ghost Loom + `QrackAceBackend` (ACE)
- **Scale unlocked beyond single-die limits:** ACE alone hits the 520Q patch-ring wall; Replica Ghost Loom alone would still need monolithic 120Q-520Q dies. Together, they execute `520Q` (`r3t`), `720Q` (`clover6`), and `1,040Q` (`r3x2t`) on single-GPU (`22-80 GiB`) or multi-die (`6x8 GB V340`) OpenCL hosts.
- **Universal quadratic cut-load scaling law:** Across 15 measured GPU runs (`L4` and `A100 80G`), Hamming signal obeys:
  $$\ln F = -0.108\,x^2 \iff F \approx \exp(-0.108\,x^2), \qquad x = \frac{\text{seam ebits} + \text{loom ebits}}{N_q}$$
  with RMS log-error `0.14` (vs. `0.67` linear). On `r3t`, internal ACE seams carry **~96%** of the cut load while Ghost Loom links carry only **~4%**, telling engineers immediately where optimization yields the highest fidelity gain.
- **Consistent cross-link lift:** Even with ACE seam approximation active inside each chip, Replica Ghost Loom retains a steady `+0.05` cross-link block-fidelity ($F_8$) advantage over Mean-Field Loom and Cut-Links.

### 5.2 Ghost Loom + `QrackBridge`
- **1-bond CP $R_{ZZ}$ synthesis:** Compiling $R_{ZZ}(\theta) = e^{-i\theta/2}(P(\theta)\otimes P(\theta))\,\text{CP}(-2\theta)$ halves cross-patch bridge controlled-gate pressure (1 bridged `mcmtrx(CP)` instead of 2 bridged CNOTs).
- **Wide-register correlated sampling (`> 32Q`):** Calling `qbridge_measure_shots_words` over 64-bit word arrays avoids libqrack's 32-bit mask truncation on wide bridged components (verified `0/640` mismatches on 40Q).
- **Exact convergence & complementary physics:**
  - In **Mode 3 (`fc_loom_bridge`)**, promoting all cross-patch edges converges directly to exact gauge-fixed $K=1$ (`6Q 2x3Q`: `|diff| = 1.11e-4`, zero truncations).
  - **ROI crossover:** On *uniform* dense $K_N$ (`56Q 3x19Q`), bridging `B=4` of `1,008` edges costs `170 s` for `+0.0079` $\Delta r_{\text{eff}}$, whereas reallocating that GPU budget to wider KL patches (`2x28Q`, `B=0`) achieves nearly **10x** larger gain in `19.8 s`. On *modular/clustered* graphs where a few heavy bridges dominate inter-patch weight, promoting just those bridges (`B <= 6`) to `QrackBridge` while leaving weak background edges on Ghost Loom captures the coherent gap at minimal bond cost.
  - **Depth-vs-bond crossover:** `QrackBridge` is exact while cross-cut entanglement $< 2^b$ (ideal for shallow depth $d \le 4$ and localized `14-16Q` multi-round Shor `[[9,1,3]]` syndrome units: `2` bonds between blocks, `4` bonds through blocks), then decays under SVD truncation. Replica Ghost Loom maintains a flat plateau across depth without exploding bond rank.

### 5.3 Combined Engine Decision Guide

| Workload Profile | Recommended Collaboration | Why It Wins | Guardrail / Avoid |
| :--- | :--- | :--- | :--- |
| Sparse 2D multi-chip (`240Q-1,040Q`) | **ACE + Replica Ghost Loom** | Breaks 520Q ACE ring wall; flat $F_c$ plateau; `--stack` cuts VRAM `-66%` | Always pass `--no-ace-error-detection` for $d > 4$; watch 1-hop horizon |
| Uniform dense $K_N$ (`40Q-93Q+`) | **Gauge-Fixed Mean-Field Ghost Loom + `max_weight_kl`** | Best accuracy-per-second via wider exact KL patches (`29-29-29-5Q`, `30-30-30-2Q`) | Pin anchor $Z_{q_0}=+1$ first; enforce 80% VRAM cap |
| Modular/clustered graph with heavy bridges | **Mode 3: Heavy-Edge `QrackBridge` + Mean-Field Ghost Loom** | Coherent entanglement on dominant bridges; mean-field on weak background | Keep $B \le 6$; use `qbridge_measure_shots_words` past `32Q` |
| Multi-round QEC code unit (`14-16Q`) | **Localized `QrackBridge` (+ Replica Ghost Loom field)** | Exact `1.00` logical fidelity with `2-4` bonds across 16+ rounds | Never run `QrackBridge` across full `120Q` chiplets (`std::bad_alloc` near `40Q`/8 GB) |
| Small circuit ($\le 28\text{Q}$ fits VRAM) | **Monolithic Exact `QrackSimulator`** | Zero seam error | Prefer CPU for $\le 16\text{Q}$ to avoid OpenCL launch overhead |

---

## 6. Directory Layout

```text
architecture/ghostloom/
|-- README.md                         # This architectural & usage guide
|-- __init__.py                       # Lazy-import-safe package entry point
|-- common.py                         # Pure-Python SV + Jacobi SVD bridge + lazy PyQrack adapter
|-- ghostloom_colab.ipynb             # Interactive Colab notebook (auto-detects PyQrack)
|-- docs/
|   |-- The_Original_Ghost_Loom_Architecture_(arXiv_Preprint).pdf
|   `-- Gauge-Fixed_Mean-Field_Ghost_Loom_and_Heavy-Edge_QrackBridge_Report.pdf
|-- examples/
|   |-- __init__.py
|   |-- 01_original_replica_ghost_loom.py      # CZ*CZ=I, Haar F_c plateau, Bell ghost-band, NUMA 1-hop horizon
|   |-- 02_gauge_fixed_mean_field_loom.py      # Z2 annihilation, KL triage, Modes 1/2, Gates A-D
|   |-- 03_hybrid_qrackbridge_collaboration.py # 1-bond CP RZZ, Mode 3 heavy-bridge ROI, depth-vs-bond crossover
|   |-- 04_ace_and_ghostloom_collaboration.py  # r3 20x26 tiling, --stack & ED halving, cut-load law, 2-level demo
|   `-- 05_unified_architecture_selector.py    # Workload router & VRAM patch-packing CLI advisor
`-- tests/
    `-- test_ghostloom_examples.py             # ASCII, isolation, PDF checksum, notebook, and physics invariants
```

---

## 7. Quickstart & Verification

All examples run out of the box with zero third-party dependencies (pure-Python complex128 statevector & Jacobi SVD fallback) and automatically switch to native `pyqrack` when installed (e.g., in Google Colab or ThereminQ Docker) via `--backend auto` (or explicitly `--backend pyqrack`).

```bash
# Run all five examples locally (or with --backend pyqrack on Colab/GPU)
python3 architecture/ghostloom/examples/01_original_replica_ghost_loom.py
python3 architecture/ghostloom/examples/02_gauge_fixed_mean_field_loom.py
python3 architecture/ghostloom/examples/03_hybrid_qrackbridge_collaboration.py
python3 architecture/ghostloom/examples/04_ace_and_ghostloom_collaboration.py
python3 architecture/ghostloom/examples/05_unified_architecture_selector.py --matrix

# Custom workload sizing query
python3 architecture/ghostloom/examples/05_unified_architecture_selector.py \
  --topology modular_heavy_bridge --qubits 56 --depth 3 --vram-gb 40 --heavy-edge-share 0.65

# Run the automated test suite (unittest or pytest)
python3 -m unittest discover -s architecture/ghostloom/tests -v
```

### Running the Full Upstream Production Suites

```bash
# Original Replica Ghost Loom + ACE (Nighthawk r3)
python3 devices/announced/nighthawk-r3/nighthawk_qrack.py field selftest
python3 devices/announced/nighthawk-r3/nighthawk_qrack.py lab --selftest
python3 devices/announced/nighthawk-r3/nighthawk_qrack.py field plan --device r3x2t \
  --loom ghost --ace-gpu --gpus 0 --chips-per-gpu 8 --vram-gb 79 \
  --no-ace-error-detection --cut-report 4 8 12 16

# Gauge-Fixed Mean-Field Ghost Loom + Heavy-Edge QrackBridge (LR-QAOA FC)
python3 algorithms/lr-qaoa-fc/fc_verify.py --unit
python3 algorithms/lr-qaoa-fc/fc_verify.py --gates
python3 algorithms/lr-qaoa-fc/worker_fc_loom.py --nq 93 --p 5 --delta 0.20 \
  --mode fc_loom_fwd --gpu-mode single --patch-sizes 30,30,30,2 --shots 1000
```

---

## 8. Bundled Reports & Upstream Links

- [`docs/The_Original_Ghost_Loom_Architecture_(arXiv_Preprint).pdf`](./docs/The_Original_Ghost_Loom_Architecture_(arXiv_Preprint).pdf) — SHA-256 `737ba9e2...f10be70e4`
- [`docs/Gauge-Fixed_Mean-Field_Ghost_Loom_and_Heavy-Edge_QrackBridge_Report.pdf`](./docs/Gauge-Fixed_Mean-Field_Ghost_Loom_and_Heavy-Edge_QrackBridge_Report.pdf) — SHA-256 `6b024d1e...8b3cab52a0`
- Upstream codebases: [`devices/announced/nighthawk-r3/`](../../devices/announced/nighthawk-r3/) and [`algorithms/lr-qaoa-fc/`](../../algorithms/lr-qaoa-fc/).
- Related architectural seam-stitching harness: [`architecture/squal/`](../squal/).
