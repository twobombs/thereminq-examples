# Deep-Circuit Partitioned LR-QAOA for Global LHC Jet Clustering (`devices/released/lhc/`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/devices/released/lhc/lhc_jet_clustering_colab.ipynb)

Isolated high-energy physics benchmark applying **ThereminQ Modular FC / Ghost Loom** (auto-tiled beyond `93Q` and `p > 200`, `0.30–64 MiB` per-patch footprint) directly to `15–93Q` calibration events and **full un-truncated Large Hadron Collider (LHC) collision events** (`160–360Q+` variable multiplicity, zero truncation/padding), implementing [`Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf`](./docs/Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf).

> **Strict Track Isolation:** This directory is completely standalone and does **not** modify `algorithms/lr-qaoa/`, `algorithms/lr-qaoa-fc/`, or `algorithms/lr-qaoa-fc-deep/`. Every Python module is strictly ASCII-only, and `pyqrack` is **never** imported in coordinators or the notebook kernel—all quantum circuits execute inside isolated child subprocesses after pre-import `QRACK_*` configuration.

---

## Operational Scope Boundary

A 5–60 second GPU/CPU statevector simulator is **not** intended for the real-time 40 MHz LHC hardware trigger, where greedy sequential algorithms such as FastJet (`anti-kT`) run in microseconds. This track targets **offline physics validation and benchmarking of deep quantum-inspired optimization**, scaling from 15–93-particle calibration widths all the way up to **entire un-truncated LHC collision events** (`160–360Q+`, depth `p = 250–1000+`) inside one unified auto-tiled Ghost Loom circuit.

---

## Directory Contents

| File | Role |
| :--- | :--- |
| [`docs/Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf`](./docs/Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf) | Bundled research proposal blueprint |
| [`lhc_events.py`](./lhc_events.py) | `LHCEvent` four-vector schema supporting variable-multiplicity full events (`nq <= 0` for `160–300Q` `clean_dijet`, `210–360Q` `isr_3jet`, full zero-padding JetNet150 CSR `.npz` cache, and all `pt >= pt_min_gev` CMS Run 2 Open Data particles) |
| [`lhc_physics.py`](./lhc_physics.py) | Track A (unsigned Kinematic & IR-safe `kT` Max-Cut) and Track B (exact signed 2D Transverse & 3D Thrust Ising couplings), two-layer weight separation (`max_norm`, `rms_tanh`, `rms_unclipped`), provably exact $O(N^2)$ 2D & $O(N^3)$ 3D Thrust solvers (no CPLEX), exact $2^{N-1}$ brute-force solver ($N \le 18$), collider observables ($T/T^*$, heavy-jet mass $\rho$, $\Delta\phi_{jj}$, count & $p_T$-weighted truth purity), and **vectorized** E-scheme `anti-kT` ($R = 0.4$) exclusive 2-jet baseline (`283.5 ms` at `300Q`) |
| [`lhc_partition.py`](./lhc_partition.py) | `auto_plan_n_patches` full-event auto-tiler (`n_patches <= 0`), gauge-fixing anchor selection (`leading_pt` and stratified 5-anchor selector), **vectorized** absolute-weight spectral + multi-pass Kernighan-Lin partitioning (`abs_weight_kl`, `1.39 s` at `300Q`), `signed_kl` / `sequential` ablations, static seam-degree / adaptive $\Delta_{\text{eff}}$ helpers (`compute_seam_safe_delta`), and strict dual-weight edge triage (`W_eval` & `W_evo` conservation asserted within `1e-12`) |
| [`lhc_loom_engine.py`](./lhc_loom_engine.py) | Lazy-import PyQrack Ghost Loom engine (`lhc_loom_fwd`, `lhc_loom_sc`, `exact_monolithic`) with BLAS matvec mean-field updates, optional `gate_prune_tol` small-angle pruning, `total_sv_mib` accounting, and event-adaptive `seam_theta_cap` (default `2.6 rad`), scoring $\langle C \rangle_{\text{fac}}$, random baseline, and shot observables strictly against exact unnormalized `W_eval` and 4-momenta |
| [`worker_lhc_loom.py`](./worker_lhc_loom.py) | Isolated persistent `spawn` worker pools (`plan_loom_workers`) with VRAM-tiered GPU concurrency, auto-planned `n_patches <= 0` consistency, `gate_prune_tol`-aware deduplication, LPT scheduling, `15 s` heartbeats, `BrokenProcessPool` per-task fallback, auto-CPU routing for patches $\le 16\text{Q}$, atomic JSONL telemetry, and Parquet consolidation |
| [`lhc_ising.py`](./lhc_ising.py) | Optional strictly isolated `PyQrackIsing` module (`spin_glass_solver`, `maxcut_tfim`, `spin_glass_solver_bls`, `bls_refine`; never imports `pyqrack`): CPU/VRAM autoscaling (`plan_ising_workers`, up to `12` GPU workers / full CPU cores) with `10 s` heartbeats, `is_spin_glass=False` exact `float64` forward/reversed verification & OpenCL CPU fallback, $\mathbb{Z}_2$-invariant Hamming diversity, and hybrid Ghost Loom + BLS refinement |
| [`run_lhc_jet_frontier.py`](./run_lhc_jet_frontier.py) | Stages **L0–L5** coordinator CLI (`--stage L0..L5|all`, `--full-event`, `--event-widths`, `--max-depth`, `--depth-schedule`, `--max-patch-qb`, `--gate-prune-tol`, `--delta-full`, `--full-event-count`, `--ising-mode`, `--ising-qualities`, `--ising-workers`, `--resume`) |
| [`plot_lhc_jet_frontier.py`](./plot_lhc_jet_frontier.py) | Matplotlib (`Agg`) renderer producing Figures **L0–L5** (`fig_l0_calibration.png` through `fig_l5_full_event_frontier.png`) |
| [`test_lhc_jet_frontier.py`](./test_lhc_jet_frontier.py) | **17-check** unit + live PyQrack subprocess + `PyQrackIsing` + persistent-pool + full-event scaling test suite (includes vectorized `300Q` `anti-kT`/KL, BLAS Loom `gate_prune_tol`, `N=160Q p=250` live full-event run, and Figure L5 smoke test) |
| [`lhc_jet_clustering_colab.ipynb`](./lhc_jet_clustering_colab.ipynb) | Turnkey Colab/Jupyter notebook with interactive Cell 0 `#@param` toggles (`RUN_STAGE_L5_FULL_EVENT`, `FULL_EVENT_WIDTHS`, `MAX_DEPTH`, `MAX_PATCH_QB`, `GATE_PRUNE_TOL`, `ISING_MODE`, `EVENT_TOPOLOGY`, `SEAM_THETA_CAP`, `DOWNLOAD_JETNET`; plain-text Colab link, locally printable) |

---

## Dual Formulations & Engineering Adaptations

1. **Track A — Unsigned Kinematic Max-Cut:**
   - Standard: $W_{ij} = (p_{T,i}\,p_{T,j})^\alpha (\Delta R_{ij})^\beta$ with wrapped $\Delta\phi_{ij} \in [-\pi, \pi]$.
   - IR-safe `kT`-inspired variant: $W_{ij} = \min(p_{T,i}, p_{T,j})^{2\alpha} (\Delta R_{ij})^2$.
2. **Track B — Exact Signed Thrust Ising:**
   - Boost-invariant 2D Transverse Thrust ($W_{ij} = -\mathbf{p}_{T,i}\cdot\mathbf{p}_{T,j}$) and 3D Thrust ($W_{ij} = -\mathbf{p}_i\cdot\mathbf{p}_j$), satisfying exact equivalence:
     $$T(s) = \frac{\sqrt{4\,\text{Cut}(s) + \|\sum_i \mathbf{p}_i\|^2}}{\sum_i \|\mathbf{p}_i\|}.$$
   - Single-spin $\mathbb{Z}_2$ gauge fixing pins the leading-$p_T$ particle to $Z_0 = +1$ (labeling the leading jet as Hemisphere A with zero approximation loss).
3. **Exact Classical Thrust Solvers (No CPLEX):**
   - 2D Transverse Thrust via $O(N^2)$ azimuthal diameter sweep (`0.6 ms` at `93Q`).
   - 3D Thrust via $O(N^3)$ normal-plane $\mathbf{p}_i \times \mathbf{p}_j$ sweep (`29.6 ms` at `93Q`).
4. **Absolute-Weight Spectral + Kernighan-Lin Partitioning:**
   - Partitioning on $|W^{\text{eval}}_{ij}|$ keeps collinear jet cores ($W_{ij} < 0$) packed inside coherent unitary patches, raising exact intra-patch $|W|$ fraction from **`0.484` (`signed_kl`) to `0.864` (`abs_weight_kl`)** on `56Q 4x14Q`.
5. **Two-Layer Weight Separation & Calibration Finding (`max_norm` vs. `rms_tanh`):**
   - Evolution weights (`W_evo`) drive circuit rotations (`RZ`, `RZZ`), while evaluation weights (`W_eval`) score $\langle C \rangle_{\text{fac}}$, random $3\sigma$ thresholds, and collider observables.
   - **Empirical finding:** On realistic power-law LHC spectra (`dynamic_range = 4.46 orders`, `max/RMS = 15.5` at `56Q`, `26.5` at `93Q`), un-rescaled `rms_tanh` (`3.5σ` cap, `evo_max = 4.5`) over-amplifies soft underlying-event couplings relative to the hard jet core carrying $>70\%$ of Thrust energy, capping `56Q 4x14Q p=50` at `r_fac = 0.4745` (`delta=0.10`) / `0.5024` (`delta=0.15`). **`max_norm`** ($W^{\text{evo}} = W^{\text{eval}} / \max|W^{\text{eval}}|$) preserves the exact physical energy hierarchy and is the default (`delta_15q = 0.50`, `delta_56q = 0.50`, `delta_93q = 0.45`).
6. **Event-Adaptive Seam-Safe $\Delta_{\text{eff}}$ Cap (Post-`ae7b701` Fix, `--seam-theta-cap 2.6`):**
   - On real JetNet150 events with strong inter-patch hubs, fixed $\Delta = 0.50/0.45$ pushed $\theta_{\text{seam}}^{(k)} > \pi$ **mid-ramp (`p = 10`)** while $\beta_k$ was still large, causing a 20-for-20 aliasing split right at $\pi$ (see live L4 results below).
   - [`compute_seam_safe_delta`](./lhc_partition.py) computes $D_{\text{seam}}^{\max} = \max_{i\in V_{\text{active}}}(|W^{\text{evo}}_{q_0,i}| + \sum_{(i,j)\in E_{\text{loom}}}|W^{\text{evo}}_{ij}|)$ using the full partition loom degree (so `L1` and `L0` share the same $\Delta_{\text{eff}}$) and caps:
     $$\Delta_{\text{eff}} = \min\!\left(\Delta_0,\;\frac{\theta_{\text{cap}}}{2\,D_{\text{seam}}^{\max}}\right), \qquad \theta_{\text{cap}} = 2.6\text{ rad} < \pi.$$
   - Sub-$\pi$ events stay completely untouched; `exact_monolithic` and `K=1` remain uncapped; Stage L2 explicitly benchmarks capped vs. uncapped (`seam_theta_cap = 0.0`).
7. **Optional 3-Jet ISR + UE Stress-Test Topology (`--event-topology isr_3jet`):**
   - Paired clean back-to-back JetNet150 cones trivially give `anti-kT (R=0.4) = 1.0000`. Selecting `--event-topology isr_3jet` builds transversely balanced 3-jet + soft UE events (placing a 3rd semi-hard ISR/FSR prong at intermediate azimuth $\Delta\phi_{AC} \in [1.18, 1.48]\text{ rad}$, opposite in $\eta$ to Jet A and outside $R=0.4$ of both hard cones), creating genuine `anti-kT` sub-optimality (`T/T*` down to `0.9491` on `56Q`) for a real Stage L3 head-to-head test.

---

## Verified Live Colab L4 GPU Results on Real JetNet150 (`t150.hdf5`)

### Latest Run: `SEAM_THETA_CAP = 2.6` + `ISING_MODE = hybrid` (`7b4e8ce`, notebook `589c858`)

Executed end-to-end via [`lhc_jet_clustering_colab.ipynb`](./lhc_jet_clustering_colab.ipynb) on **NVIDIA L4 (22.5 GiB GPU, 12 vCPUs)** with `TRACK=fast`, `EVENT_TOPOLOGY=clean_dijet`, `max_norm`, `delta = 0.50 / 0.50 / 0.45`, `SEAM_THETA_CAP = 2.6`, `ISING_MODE = hybrid`, `ISING_QUALITIES = 2,4`, `ISING_BLS_TIME_S = 0.15` (**14/14 self-tests PASS**, `388 dedup / 389 raw` Ghost Loom rows, `188 dedup / 188 raw` `PyQrackIsing` rows, **`pyqrack loaded in notebook kernel: False`**):

| Stage / Metric | Prior Uncapped (`ae7b701`) | Latest Capped + Hybrid (`7b4e8ce` / `589c858`) | Status / Gain |
| :--- | :--- | :--- | :--- |
| **Test Suite** | 10/10 PASS | **14/14 PASS** (`lhc_ising`, `bls_refine`, seam-cap, `isr_3jet`) | **PASS** |
| **Stage L0 (`15Q`, `2` JetNet events, `d=0.50`)** | Gate A `0.007104`, Gate B `-0.0858` | Gate A **`0.007101`**, Gate B **`-0.0840`** (`-0.0878` fac) | **PASS** |
| **Stage L1 (`56Q 3x19Q`, `p=200`)** | 7/10 aliased (`th` up to `5.09 rad`) | `mean r_fac = 0.9639` (`lift = +0.0119`, `th_max = 2.5999`), **9/10 `r_fac >= 0.9865`** | **`mono = False`** (see `003` below) |
| **Stage L1 (`93Q 4x23Q`, `p=200`)** | 7/10 aliased (`th` up to `6.06 rad`) | `mean r_fac = 0.9586` (`lift = +0.0830`, `th_max = 2.5993`, **`mono = True`**) | Up to **`+0.2044` lift** (`93Q_008`) |
| **Stage L2 (`56Q_000` & `93Q_000`, `p=50`)** | Uncapped `56Q_000`: `r_fac = 0.7502` (`th = 5.611`) | Capped `56Q_000`: **`r_fac = 0.9505`** (`th = 2.559`); deep $-\gamma$ **4/4 PASS**; 5-anchor `std = 0.1385` | **`+0.2003` direct seam-cap lift** |
| **Stage L3 (`56Q`, `p=200`, `5.29 s`/evt)** | `9/10` exact (`mean T/T* = 0.9874`) | **`10/10` exact (`T/T* = 1.0000`, `purity = 1.0000`)** vs. `anti-kT = 1.0000` | **`100%` win rate** |
| **Stage L3 (`93Q`, `p=200`, `140.6 s`/evt)** | `7/10` exact (`mean T/T* = 0.9902`) | **`8/10` exact (`mean T/T* = 0.9998`, `purity = 0.9968`)** vs. `anti-kT = 1.0000` | **`80%` exact** (`93Q_003/008` >= `0.9982`) |
| **Stage L4 (`PyQrackIsing`, GPU, `188` tasks)** | — | **`13.63 s` total** (`4` workers, **`3.38x`** parallel, **`gpu=True`**), Track A vs. ref **`6/6`** | **`22/22` `T/T* = 1.0000` (`purity = 1.0`)** |

#### Stage L4 `PyQrackIsing` GPU Speedup & Hybrid Closure (`589c858`)

- **`15Q`:** `T/T* = 1.0000` in **`13.7 ms`** (`25.4x` faster than Ghost Loom).
- **`56Q`:** `T/T* = 1.0000` in **`5.3 ms`** (**`1,007.9x` faster** than `5.29 s` Ghost Loom `p=200`; `uniq = 3.00`, `div = 0.0580`).
- **`93Q`:** `T/T* = 1.0000` in **`18.3 ms`** (**`7,975.7x` faster** than `140.6 s` Ghost Loom `p=200`, peaking at **`10,542.0x`** on `93Q_009`; `uniq = 3.10`, `div = 0.1055`).
- **`hybrid_loom_bls` (`~151 ms`, CPU `bls_refine`):** Refined the only two non-exact `93Q` Ghost Loom outputs straight to exact optimum (`93Q_003: 0.999748 -> 1.0000`, `93Q_008: 0.998217 -> 1.0000`) at **`~932x`** lower cost than re-running `p = 200`.

#### Residual Diagnostic: Event `003` (`SEAM_THETA_CAP = 2.6`)

18 of 20 JetNet150 events (`000–002`, `004–009`) reached `r_fac = 0.969–0.9997` with positive loom lift under `SEAM_THETA_CAP = 2.6`. Only event `003` dipped after peaking at `p = 50` (`56Q_003`: `0.7629 -> 0.6727`, causing `56Q` `monotonic_r_fac = False`; `93Q_003`: `0.7747 -> 0.6850`) right against the `2.60 rad` ceiling—though its best shot still hit `T/T* = 1.0000` (`56Q_003`) and `0.999748` (`93Q_003`). Testing `SEAM_THETA_CAP = 2.0–2.2` and switching `EVENT_TOPOLOGY = "isr_3jet"` are the next diagnostic runs.

### Verified Autoscaled `full / fast_only` Run (`5d5d60a`, 12-Worker L4 GPU)

Executed on **NVIDIA L4 (22.5 GiB GPU, 12 vCPUs)** with `TRACK=full`, `ISING_MODE=fast_only`, auto qualities (`q = 2, 4, 6`), `12/12` persistent workers (`threads=1`, `gpu=True`), and `43` real JetNet150 events (`774` tasks):
- **Throughput:** Completed in **`11.08 s`** wall time (`91.09 s` total task compute, **`8.22x` parallel speedup**).
- **Accuracy:** Track A **`43/43`** matched/beat exact reference; Track B **`43/43` `T/T* = 1.0000`** (`15Q: 17.9 ms`, `56Q: 20.7 ms`, `93Q: 53.3 ms`; $p_T$-weighted truth purity `1.0000` on `15Q`/`56Q` and `0.99996` on `93Q`; `uniq = 3.65 / 3.90`).

### Prior Baseline Reference: Exact 20-for-20 Seam-Field Aliasing Boundary at $\theta_{\text{seam}}^{\max} = \pi$ (`ae7b701`, Uncapped)

The earlier uncapped run (`387 dedup / 388 raw` rows) revealed a clean 100% split directly at $\theta_{\text{seam}}^{\max} = \pi\text{ rad}$, motivating the `--seam-theta-cap 2.6` upgrade validated above:

| Regime (All 20 JetNet150 Events at `p = 200`) | Events | $\theta_{\text{seam}}^{\max}$ (rad) | Peak Depth | `p = 200` `r_fac` (`L1`) | Decoupled (`L0`) | Loom Lift (`L1 - L0`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sub-$\pi$ (`< 3.14 rad`) — `56Q` (`007–009`)** | **3 / 3** | `1.785 – 2.698` | `p = 100–200` | **`0.9916 – 0.9965`** (`T/T* = 0.996–0.998`) | `0.8638 – 0.9842` | **`+0.0110` to `+0.1278`** |
| **Sub-$\pi$ (`< 3.14 rad`) — `93Q` (`007–009`)** | **3 / 3** | `1.609 – 2.605` | `p = 200` | **`0.9692 – 0.9937`** (`T/T* = 0.984–0.997`) | `0.7648 – 0.9637` | **`+0.0300` to `+0.2044`** |
| **Super-$\pi$ (`> 3.14 rad`) — `56Q` (`000–006`)** | **7 / 7** | `3.309 – 5.088` | `p = 20` | `0.3695 – 0.7989` (aliased) | `0.5338 – 0.9927` | `-0.1213` to `-0.2887` |
| **Super-$\pi$ (`> 3.14 rad`) — `93Q` (`000–006`)** | **7 / 7** | `3.335 – 6.062` | `p = 20–50` | `0.4663 – 0.8463` (aliased) | `0.5781 – 0.9228` | `-0.0749` to `-0.3101` |

---

## Validation Protocol (Stages L0–L5)

| Stage | Scope & Widths | Key Controls & Deliverables |
| :--- | :--- | :--- |
| **L0: Exact Calibration** | `15Q`, `p in {3, 5, 10, 20, 50}` | Track A & Track B vs. exact $2^{14}$ brute-force; Gate A anchor-shift decay ($\le 1/15$); Gate B $-\gamma_k$ control ($r_{\text{eff}} \le 0$); exact 2D/3D Thrust & `kT` solver checks |
| **L1: Ultra-Deep Frontier** | `56Q` (`3x19Q` GPU / `4x14Q` CPU) & `93Q` (`4x23Q` GPU / `6x16Q` CPU), `p = 3 -> 200` | Ghost Loom ($\lambda=1$) vs. decoupled ($\lambda=0$), monotonicity, decoupled ceiling breakout, peak seam angle $\theta_{\text{seam}}^{\max}$ (capped at `2.6 rad` by default) |
| **L2: Coherent Controls** | `56Q 4x14Q` & `93Q 6x16Q` at `p = 50` | Deep $-\gamma_k$ collapse on Track A & B; 5-anchor invariance (`leading_pt` through `soft_particle`); `abs_weight_kl` vs. `signed_kl` vs. `sequential`, `max_norm` vs. `rms_tanh`, and capped vs. uncapped (`seam_theta_cap=0.0`) ablations |
| **L3: Collider Head-to-Head** | `56Q` & `93Q` vs. `anti-kT` ($R=0.4$) | Paired comparison on $T/T^*$, heavy-jet mass $\rho$, $\Delta\phi_{jj}$, count & $p_T$-weighted truth hemisphere purity; deduplicated Parquet + Figures L0–L3 + exported `loom_best_bits_by_event` |
| **L4: Optional `PyQrackIsing`** | Dynamic widths (`15Q`, `56Q`, `93Q`, ...) (`off` / `benchmark` / `hybrid` / `fast_only`) | Multi-solver speedup (`maxcut_tfim`, `spin_glass_solver`, `spin_glass_solver_bls`) + hybrid Ghost Loom + `bls_refine` (`is_spin_glass=False` on both Track A & Track B), $\mathbb{Z}_2$-invariant Hamming diversity, Track A reference audit, `telemetry_lhc_ising.parquet` + Figure L4 |
| **L5: Full-Event Single-Circuit Frontier** | Un-truncated `nq = 0` (`160–360Q+`), `p = 20 -> 1000+` | Auto-tiled single unified Ghost Loom circuit (`auto_plan_n_patches`, optional `gate_prune_tol`), `L=1` vs. `L=0` ceiling breakout, optional `PyQrackIsing` + `hybrid_loom_bls` refinement, `stage_l5_full_event_summary.json`, CSV, Parquet + Figure L5 |

---

## Verified Local CPU Regression Checks

- **17-check test suite (`test_lhc_jet_frontier.py`):** **17/17 PASS** (full and `--unit-only`; `pyqrack` absent from coordinator and `lhc_ising`; 2Q `RZZ`/`RZ` negative-angle parity; `93Q` exact 2D Thrust `0.6 ms`, 3D Thrust `33.6–50.0 ms`; `abs_weight_kl` `0.857 >= signed_kl` `0.576`; Check 9 `15Q 3x5Q p=10 d=0.50`: `+gamma r_fac = 0.8717, r_eff = 0.829`, `-gamma r_eff = -0.286`; **Check 11** adaptive seam cap `theta_seam_max = 2.247 <= 2.600 rad`; **Check 12** `isr_3jet` dropped `anti-kT R=0.4` below `0.99` on 2/5 events, min **`0.9491`**; **Check 13** `PyQrackIsing` `56Q isr_3jet bls_refine T/T* = 1.00000` in `150.6 ms`; **Check 14** ensemble diversity `unique=3, div=0.2964`, Fig L4 smoke test; **Check 15** autoscaling planners & persistent spawn pool; **Check 16** vectorized `300Q` `anti-kT = 283.5 ms`, `abs_weight_kl = 1385.0 ms` (`K=25, exW=0.288`), BLAS Loom `gate_prune_tol=1e-3` (`pruned=200, dr=0.00006`); **Check 17** full-event `clean=199Q`, `isr=273Q`, `Ising T/T*=1.00000`, live `160Q p=250` Ghost Loom `K=14, r_fac=0.9392, th=2.408, sv=0.30 MiB, wall=17.44 s`, Fig L5 smoke test).
- **Live Stage L5 full-event `isr_3jet` CPU run (`sim_isr3j_273q_000`, `273Q`, `23x12Q`, `0.66 MiB` total statevector, `p = 50 -> 250`, `--ising-mode hybrid --ising-qualities 2`):**
  - `p=50 L1`: `r_fac = 0.6396`, `T/T* = 0.8565`, `th = 2.060` (`11.26 s`)
  - `p=200 L1`: `r_fac = 0.9063`, `T/T* = 0.9655`, `th = 2.432` (`48.56 s`)
  - `p=250 L0` (decoupled): `r_fac = 0.4299`, `T/T* = 0.7658`, `th = 0.371` (`57.79 s`)
  - **`p=250 L1` (Ghost Loom):** **`r_fac = 0.9250`** (**`+0.4951` loom lift**), `T/T* = 0.9721` (best shot `0.9853`), `th = 2.465` (`60.18 s`) vs. `anti-kT R=0.4 = 0.9906` (`236.4 ms`).
  - **`PyQrackIsing`:** `spin_glass_solver` **`T/T* = 1.0000`** (`631.0 ms`), `spin_glass_solver_bls` `1.0000` (`775.6 ms`), **`hybrid_loom_bls` `1.0000` (`158.0 ms`, `pT` purity `1.0000`)**.
- **`clean_dijet` quick CPU campaign (`sim_dijet`, `p = 3 -> 50/200`, 250 shots, `max_norm`):** Gate A `max|dr| = 0.001282` (**PASS**), Gate B `-0.276` (**PASS**), `56Q 4x14Q p=200` `r_fac = 0.9547` (`T/T* = 0.9763`, **lift `+0.0771`**), `93Q 6x16Q p=50` `r_fac = 0.8800` (`T/T* = 0.9381`, **lift `+0.0722`**), Stage L2 deep $-\gamma_k$ **PASS** across all 4 Track A/B controls.
- **End-to-end `isr_3jet` hybrid L0–L4 CPU verification (`sim_isr3j`, `p = 50/200`, 250 shots, `seam_theta_cap = 2.6`, `--ising-mode hybrid --ising-qualities 2`):**
  - Stages L0–L2: Gate A `max|dr| = 0.000604` (**PASS**), Gate B `max r_eff = -0.3300` (**PASS**), Stage L1 `56Q p=200` loom lift **`+0.0939`**, `93Q p=50` loom lift **`+0.1487`** (mean, mono=True), Stage L2 deep $-\gamma_k$ **PASS** across all 4 Track A/B controls, 5-anchor `std = 0.0435`.
  - Stage L4 (`34 dedup / 34 raw` Parquet rows, `3.05 s` total, Track A vs. local-search ref: **`5/5`**): `15Q` `T/T* = 1.0000` (`11.7 ms`, `105.3x`), `56Q` `1.0000` (`3.5 ms`, `3,141.9x`), `93Q` `1.0000` (`11.3 ms`, `3,813.5x`).
- **`isr_3jet` `fast_only` screening run (`--ising-mode fast_only`):** Skipped L0–L3 cleanly and completed `30` tasks in **`4.09 s`** (Track A `5/5`, `56Q`/`93Q` `T/T* = 1.0000`).
- **Backward-compat `--ising-mode off` Stage L0 check:** Zero regression (`Gate A max|dr| = 0.001283`, `Gate B max r_eff = -0.3140`).

---

## Quick CLI Usage

```bash
# Run 17-check unit, live PyQrack subprocess, PyQrackIsing & full-event suite
python devices/released/lhc/test_lhc_jet_frontier.py

# Full un-truncated event in one auto-tiled circuit beyond 93Q and p=200 (Stage L5)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage L5 --track quick --data-source sim_dijet --event-topology isr_3jet \
  --event-widths 0 --max-depth 250 --full-event-count 1 \
  --gpu-mode cpu --shots 200 --ising-mode hybrid --ising-qualities 2

# Deep GPU full-event sweep on real JetNet150 (zero truncation/padding, up to p=500+)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage L5 --track fast --data-source jetnet --jetnet-flavor t \
  --event-widths 0 --max-depth 500 --gate-prune-tol 1e-4 \
  --enable-pyqrackising --download-jetnet --gpu-mode single --shots 1000 --resume

# Fast local CPU smoke test (Stages L0-L4, hybrid PyQrackIsing diversification)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage all --track quick --data-source sim_dijet --event-topology isr_3jet \
  --seam-theta-cap 2.6 --gpu-mode cpu --shots 250 \
  --ising-mode hybrid --ising-qualities 2

# Millisecond PyQrackIsing collider screening (skips gate-level L0-L3)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage all --track quick --data-source sim_dijet --event-topology isr_3jet \
  --gpu-mode cpu --ising-mode fast_only --ising-qualities 2
```
