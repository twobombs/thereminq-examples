# Deep-Circuit Partitioned LR-QAOA for Global LHC Jet Clustering (`devices/released/lhc/`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/devices/released/lhc/lhc_jet_clustering_colab.ipynb)

Isolated high-energy physics benchmark applying **ThereminQ Modular FC / Ghost Loom** (`p = 3 -> 200`, `4–64 MiB` per-patch GPU footprint) directly to 15–93 final-state particle Large Hadron Collider (LHC) dijet collision events, implementing [`Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf`](./docs/Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf).

> **Strict Track Isolation:** This directory is completely standalone and does **not** modify `algorithms/lr-qaoa/`, `algorithms/lr-qaoa-fc/`, or `algorithms/lr-qaoa-fc-deep/`. Every Python module is strictly ASCII-only, and `pyqrack` is **never** imported in coordinators or the notebook kernel—all quantum circuits execute inside isolated child subprocesses after pre-import `QRACK_*` configuration.

---

## Operational Scope Boundary

A 5–50 second GPU statevector simulator is **not** intended for the real-time 40 MHz LHC hardware trigger, where greedy sequential algorithms such as FastJet (`anti-kT`) run in microseconds. This track targets **offline physics validation and benchmarking of deep quantum-inspired optimization**, bridging existing 6–12-particle QPU jet-clustering demonstrations up to realistic 56–93-particle events at depth `p = 200`.

---

## Directory Contents

| File | Role |
| :--- | :--- |
| [`docs/Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf`](./docs/Research_Proposal_Deep_LR-QAOA_for_Global_LHC_Jet_Clustering.pdf) | Bundled research proposal blueprint |
| [`lhc_events.py`](./lhc_events.py) | `LHCEvent` four-vector schema, realistic $\sqrt{s}=13\text{ TeV}$ dijet + FSR/ISR + UE generator (`clean_dijet`) & 3-jet ISR stress topology (`isr_3jet`), zero-credential JetNet150/JetNet30 HDF5 loader (`h5py`, paired 2-jet or balanced 3-jet), and CMS Run 2 Open Data loader (CSV/JSON/Parquet/NPZ + optional `uproot` `.root`) |
| [`lhc_physics.py`](./lhc_physics.py) | Track A (unsigned Kinematic & IR-safe `kT` Max-Cut) and Track B (exact signed 2D Transverse & 3D Thrust Ising couplings), two-layer weight separation (`max_norm`, `rms_tanh`, `rms_unclipped`), provably exact $O(N^2)$ 2D & $O(N^3)$ 3D Thrust solvers (no CPLEX), exact $2^{N-1}$ brute-force solver ($N \le 18$), collider observables ($T/T^*$, heavy-jet mass $\rho$, $\Delta\phi_{jj}$, count & $p_T$-weighted truth purity), and E-scheme `anti-kT` ($R = 0.4$) exclusive 2-jet baseline |
| [`lhc_partition.py`](./lhc_partition.py) | Gauge-fixing anchor selection (`leading_pt` and stratified 5-anchor selector), absolute-weight spectral + multi-pass Kernighan-Lin partitioning (`abs_weight_kl`), `signed_kl` / `sequential` ablations, static seam-degree / adaptive $\Delta_{\text{eff}}$ helpers (`compute_seam_safe_delta`), and strict dual-weight edge triage (`W_eval` & `W_evo` conservation asserted within `1e-12`) |
| [`lhc_loom_engine.py`](./lhc_loom_engine.py) | Lazy-import PyQrack Ghost Loom engine (`lhc_loom_fwd`, `lhc_loom_sc`, `exact_monolithic`): gates evolve on `W_evo` with optional event-adaptive `seam_theta_cap` (default `2.6 rad`), while factorized energy $\langle C \rangle_{\text{fac}}$, random baseline, and shot observables score strictly against exact unnormalized `W_eval` and 4-momenta |
| [`worker_lhc_loom.py`](./worker_lhc_loom.py) | Isolated subprocess dispatcher with `JSON_SENTINEL` parsing (immune to OpenCL stdout banners), auto-CPU routing for patches $\le 16\text{Q}$, atomic JSONL telemetry, deduplication (keyed including `seam_theta_cap`), and Parquet consolidation |
| [`run_lhc_jet_frontier.py`](./run_lhc_jet_frontier.py) | Stages **L0–L3** coordinator CLI (`--stage`, `--track`, `--data-source`, `--event-topology`, `--weight-compression`, `--seam-theta-cap`, `--delta-*`, `--gpu-mode`, `--resume`) |
| [`plot_lhc_jet_frontier.py`](./plot_lhc_jet_frontier.py) | Matplotlib (`Agg`) renderer producing Figures L0–L3 (`fig_l0_calibration.png` through `fig_l3_antikt_head_to_head.png`) |
| [`test_lhc_jet_frontier.py`](./test_lhc_jet_frontier.py) | 12-check unit + live PyQrack subprocess test suite (includes adaptive seam-cap & `isr_3jet` verification) |
| [`lhc_jet_clustering_colab.ipynb`](./lhc_jet_clustering_colab.ipynb) | Turnkey Colab/Jupyter notebook with interactive Cell 0 `#@param` toggles (`EVENT_TOPOLOGY`, `SEAM_THETA_CAP`, `WEIGHT_COMPRESSION`, `DOWNLOAD_JETNET`; plain-text Colab link, locally printable) |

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

## Verified Live Colab L4 GPU Results on Real JetNet150 (`t150.hdf5`, `ae7b701`)

Executed via [`lhc_jet_clustering_colab.ipynb`](./lhc_jet_clustering_colab.ipynb) (commit `ae7b701`, **NVIDIA L4 22.5 GiB GPU**, 12 vCPUs, `TRACK=fast`, `max_norm`, uncapped `delta = 0.50 / 0.50 / 0.45`, `387 dedup / 388 raw` rows, `pyqrack loaded in notebook kernel: False`):

| Stage / Metric | Live L4 GPU Result (`t150.hdf5`) | Status |
| :--- | :--- | :--- |
| **Stage L0 (`15Q`, `2` JetNet events, `d=0.50`)** | Gate A `max\|dr\| = 0.007104` ($\le 1/15 = 0.0667$); Gate B `max r_eff = -0.0858` (shots) / `-0.0878` (fac) | **PASS** |
| **Stage L2 (`56Q 4x14Q` & `93Q 6x16Q`, `p=50`)** | Deep $-\gamma_k$ collapse across all 4 Track A/B controls (`56Q T2: 0.0024`, `93Q T2: 0.0014`, `T/T* ~ 0.05`); `abs_weight_kl+max_norm` (`0.7502`) vs. `rms_tanh` (`0.3144`); 5-anchor `std = 0.0703` | **PASS** |
| **Stage L3 (`56Q 3x19Q`, `p=200`, `4 MiB` GPU)** | **`5.26 s`/event**; hit exact global optimum **`loom_r_best = 1.0000`** (`purity = 1.0000`) on **9/10** events (`mean T/T* = 0.9874`) vs. `anti-kT = 1.0000` | **9/10 Exact** |
| **Stage L3 (`93Q 4x23Q`, `p=200`, `64 MiB` GPU)** | **`140.6 s`/event**; hit exact global optimum **`loom_r_best = 1.0000`** (`purity = 1.0000`) on **7/10** events (`mean T/T* = 0.9902`) vs. `anti-kT = 1.0000` | **7/10 Exact** |

### Exact 20-for-20 Seam-Field Aliasing Boundary at $\theta_{\text{seam}}^{\max} = \pi$ (`ae7b701`, Uncapped)

Stage L1 revealed a clean 100% split directly at $\theta_{\text{seam}}^{\max} = \pi\text{ rad}$ (motivating the post-`ae7b701` `--seam-theta-cap 2.6` upgrade):

| Regime (All 20 JetNet150 Events at `p = 200`) | Events | $\theta_{\text{seam}}^{\max}$ (rad) | Peak Depth | `p = 200` `r_fac` (`L1`) | Decoupled (`L0`) | Loom Lift (`L1 - L0`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Sub-$\pi$ (`< 3.14 rad`) — `56Q` (`007–009`)** | **3 / 3** | `1.785 – 2.698` | `p = 100–200` | **`0.9916 – 0.9965`** (`T/T* = 0.996–0.998`) | `0.8638 – 0.9842` | **`+0.0110` to `+0.1278`** |
| **Sub-$\pi$ (`< 3.14 rad`) — `93Q` (`007–009`)** | **3 / 3** | `1.609 – 2.605` | `p = 200` | **`0.9692 – 0.9937`** (`T/T* = 0.984–0.997`) | `0.7648 – 0.9637` | **`+0.0300` to `+0.2044`** |
| **Super-$\pi$ (`> 3.14 rad`) — `56Q` (`000–006`)** | **7 / 7** | `3.309 – 5.088` | `p = 20` | `0.3695 – 0.7989` (aliased) | `0.5338 – 0.9927` | `-0.1213` to `-0.2887` |
| **Super-$\pi$ (`> 3.14 rad`) — `93Q` (`000–006`)** | **7 / 7** | `3.335 – 6.062` | `p = 20–50` | `0.4663 – 0.8463` (aliased) | `0.5781 – 0.9228` | `-0.0749` to `-0.3101` |

*Re-run `lhc_jet_clustering_colab.ipynb` with the new default `SEAM_THETA_CAP = 2.6` (and optionally `EVENT_TOPOLOGY = "isr_3jet"`) to keep events `000–006` sub-$\pi$ and stress-test `anti-kT (R=0.4)`.*

---

## Validation Protocol (Stages L0–L3)

| Stage | Scope & Widths | Key Controls & Deliverables |
| :--- | :--- | :--- |
| **L0: Exact Calibration** | `15Q`, `p in {3, 5, 10, 20, 50}` | Track A & Track B vs. exact $2^{14}$ brute-force; Gate A anchor-shift decay ($\le 1/15$); Gate B $-\gamma_k$ control ($r_{\text{eff}} \le 0$); exact 2D/3D Thrust & `kT` solver checks |
| **L1: Ultra-Deep Frontier** | `56Q` (`3x19Q` GPU / `4x14Q` CPU) & `93Q` (`4x23Q` GPU / `6x16Q` CPU), `p = 3 -> 200` | Ghost Loom ($\lambda=1$) vs. decoupled ($\lambda=0$), monotonicity, decoupled ceiling breakout, peak seam angle $\theta_{\text{seam}}^{\max}$ (capped at `2.6 rad` by default) |
| **L2: Coherent Controls** | `56Q 4x14Q` & `93Q 6x16Q` at `p = 50` | Deep $-\gamma_k$ collapse on Track A & B; 5-anchor invariance (`leading_pt` through `soft_particle`); `abs_weight_kl` vs. `signed_kl` vs. `sequential`, `max_norm` vs. `rms_tanh`, and capped vs. uncapped (`seam_theta_cap=0.0`) ablations |
| **L3: Collider Head-to-Head** | `56Q` & `93Q` vs. `anti-kT` ($R=0.4$) | Paired comparison on $T/T^*$, heavy-jet mass $\rho$, $\Delta\phi_{jj}$, count & $p_T$-weighted truth hemisphere purity; deduplicated Parquet + Figures L0–L3 |

---

## Verified Local CPU Regression Checks

- **12-check test suite (`test_lhc_jet_frontier.py`):** **12/12 PASS** (`pyqrack` absent from coordinator; 2Q `RZZ`/`RZ` negative-angle parity `diff = 0.0`; `93Q` exact 2D Thrust `0.6 ms`, 3D Thrust `29.6 ms`; `abs_weight_kl` `0.857 >= signed_kl` `0.576`; Check 9 `15Q 3x5Q p=10 d=0.50`: `+gamma r_fac = 0.8717, r_eff = 0.829`, `-gamma r_eff = -0.286`; **Check 11** adaptive seam cap throttled `signed_kl` `d_max=3.76` to `d_eff=0.3454`, keeping live `theta_seam_max = 2.247 <= 2.600 rad`; **Check 12** `isr_3jet` dropped `anti-kT R=0.4` below `0.99` on 2/5 events, min **`0.9491`**).
- **`clean_dijet` quick CPU campaign (`sim_dijet`, `p = 3 -> 50/200`, 250 shots, `max_norm`):** Gate A `max|dr| = 0.001282` (**PASS**), Gate B `-0.276` (**PASS**), `56Q 4x14Q p=200` `r_fac = 0.9547` (`T/T* = 0.9763`, **lift `+0.0771`**), `93Q 6x16Q p=50` `r_fac = 0.8800` (`T/T* = 0.9381`, **lift `+0.0722`**), Stage L2 deep $-\gamma_k$ **PASS** across all 4 Track A/B controls.
- **`isr_3jet` quick CPU Stage L3 (`sim_isr3j`, `p = 50`, 250 shots, `seam_theta_cap = 2.6`):** `56Q` `Loom T/T* = 0.9859` (`pT`-purity `0.9911`, `rho = 0.0571` vs. exact `0.0495`) vs. `anti-kT = 0.9970` (`purity = 0.9821`); `93Q` `Loom T/T* = 0.9548` vs. `anti-kT = 0.9975` (`purity = 0.9839`).

---

## Quick CLI Usage

```bash
# Run 12-check unit & live PyQrack subprocess suite
python devices/released/lhc/test_lhc_jet_frontier.py

# Fast local CPU smoke test (Stages L0-L3, synthetic 3-jet ISR stress topology)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage all --track quick --data-source sim_dijet --event-topology isr_3jet \
  --seam-theta-cap 2.6 --gpu-mode cpu --shots 250

# Full GPU frontier on authentic JetNet150 top-quark jets (p = 3 -> 200, seam-safe)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage all --track fast --data-source jetnet --jetnet-flavor t \
  --event-topology isr_3jet --seam-theta-cap 2.6 \
  --download-jetnet --gpu-mode single --shots 1000 --resume
```
