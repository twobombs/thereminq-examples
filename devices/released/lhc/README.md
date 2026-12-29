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
| [`lhc_events.py`](./lhc_events.py) | `LHCEvent` four-vector schema, realistic $\sqrt{s}=13\text{ TeV}$ dijet + FSR/ISR + UE generator (`sim_dijet`), zero-credential JetNet150/JetNet30 HDF5 loader (`h5py`, paired into balanced back-to-back dijets), and CMS Run 2 Open Data loader (CSV/JSON/Parquet/NPZ + optional `uproot` `.root`) |
| [`lhc_physics.py`](./lhc_physics.py) | Track A (unsigned Kinematic & IR-safe `kT` Max-Cut) and Track B (exact signed 2D Transverse & 3D Thrust Ising couplings), two-layer weight separation (`max_norm`, `rms_tanh`, `rms_unclipped`), provably exact $O(N^2)$ 2D & $O(N^3)$ 3D Thrust solvers (no CPLEX), exact $2^{N-1}$ brute-force solver ($N \le 18$), collider observables ($T/T^*$, heavy-jet mass $\rho$, $\Delta\phi_{jj}$, count & $p_T$-weighted truth purity), and E-scheme `anti-kT` ($R = 0.4$) exclusive 2-jet baseline |
| [`lhc_partition.py`](./lhc_partition.py) | Gauge-fixing anchor selection (`leading_pt` and stratified 5-anchor selector), absolute-weight spectral + multi-pass Kernighan-Lin partitioning (`abs_weight_kl`), `signed_kl` / `sequential` ablations, and strict dual-weight edge triage (`W_eval` & `W_evo` conservation asserted within `1e-12`) |
| [`lhc_loom_engine.py`](./lhc_loom_engine.py) | Lazy-import PyQrack Ghost Loom engine (`lhc_loom_fwd`, `lhc_loom_sc`, `exact_monolithic`): gates evolve on `W_evo`, while factorized energy $\langle C \rangle_{\text{fac}}$, random baseline, and shot observables score strictly against exact unnormalized `W_eval` and 4-momenta |
| [`worker_lhc_loom.py`](./worker_lhc_loom.py) | Isolated subprocess dispatcher with `JSON_SENTINEL` parsing (immune to OpenCL stdout banners), auto-CPU routing for patches $\le 16\text{Q}$, atomic JSONL telemetry, deduplication, and Parquet consolidation |
| [`run_lhc_jet_frontier.py`](./run_lhc_jet_frontier.py) | Stages **L0–L3** coordinator CLI (`--stage`, `--track`, `--data-source`, `--weight-compression`, `--delta-*`, `--gpu-mode`, `--resume`) |
| [`plot_lhc_jet_frontier.py`](./plot_lhc_jet_frontier.py) | Matplotlib (`Agg`) renderer producing Figures L0–L3 (`fig_l0_calibration.png` through `fig_l3_antikt_head_to_head.png`) |
| [`test_lhc_jet_frontier.py`](./test_lhc_jet_frontier.py) | 10-check unit + live PyQrack subprocess test suite |
| [`lhc_jet_clustering_colab.ipynb`](./lhc_jet_clustering_colab.ipynb) | Turnkey Colab/Jupyter notebook with interactive Cell 0 `#@param` toggles (plain-text Colab link, locally printable) |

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
   - 2D Transverse Thrust via $O(N^2)$ azimuthal diameter sweep (`0.7 ms` at `93Q`).
   - 3D Thrust via $O(N^3)$ normal-plane $\mathbf{p}_i \times \mathbf{p}_j$ sweep (`34.4 ms` at `93Q`).
4. **Absolute-Weight Spectral + Kernighan-Lin Partitioning:**
   - Partitioning on $|W^{\text{eval}}_{ij}|$ keeps collinear jet cores ($W_{ij} < 0$) packed inside coherent unitary patches, raising exact intra-patch $|W|$ fraction from **`0.484` (`signed_kl`) to `0.864` (`abs_weight_kl`)** on `56Q 4x14Q`.
5. **Two-Layer Weight Separation & Calibration Finding (`max_norm` vs. `rms_tanh`):**
   - Evolution weights (`W_evo`) drive circuit rotations (`RZ`, `RZZ`), while evaluation weights (`W_eval`) score $\langle C \rangle_{\text{fac}}$, random $3\sigma$ thresholds, and collider observables.
   - **Empirical finding:** On realistic power-law LHC spectra (`dynamic_range = 4.46 orders`, `max/RMS = 15.5` at `56Q`, `26.5` at `93Q`), un-rescaled `rms_tanh` (`3.5σ` cap, `evo_max = 4.5`) over-amplifies soft underlying-event couplings relative to the hard jet core carrying $>70\%$ of Thrust energy, capping `56Q 4x14Q p=50` at `r_fac = 0.4745` (`delta=0.10`) / `0.5024` (`delta=0.15`) and wrapping a single leading edge past $\pi$ at `15Q delta=0.35`. By contrast, **`max_norm`** ($W^{\text{evo}} = W^{\text{eval}} / \max|W^{\text{eval}}|$) preserves the exact physical energy hierarchy, hitting **`r_fac = 0.8994` (`T/T* = 0.9490`, `+0.0521` loom lift)** at `56Q p=50` and **`0.9547` (`T/T* = 0.9763`, `+0.0771` loom lift)** at `p=200`. Default `--weight-compression` is therefore set to **`max_norm`** (`delta_15q = 0.50`, `delta_56q = 0.50`, `delta_93q = 0.45`), while `rms_tanh` and `rms_unclipped` remain selectable and are benchmarked directly in Stage L2.

---

## Validation Protocol (Stages L0–L3)

| Stage | Scope & Widths | Key Controls & Deliverables |
| :--- | :--- | :--- |
| **L0: Exact Calibration** | `15Q`, `p in {3, 5, 10, 20, 50}` | Track A & Track B vs. exact $2^{14}$ brute-force; Gate A anchor-shift decay ($\le 1/15$); Gate B $-\gamma_k$ control ($r_{\text{eff}} \le 0$); exact 2D/3D Thrust & `kT` solver checks |
| **L1: Ultra-Deep Frontier** | `56Q` (`3x19Q` GPU / `4x14Q` CPU) & `93Q` (`4x23Q` GPU / `6x16Q` CPU), `p = 3 -> 200` | Ghost Loom ($\lambda=1$) vs. decoupled ($\lambda=0$), monotonicity, decoupled ceiling breakout, peak seam angle $\theta_{\text{seam}}^{\max}$ |
| **L2: Coherent Controls** | `56Q 4x14Q` & `93Q 6x16Q` at `p = 50` | Deep $-\gamma_k$ collapse on Track A & B; 5-anchor invariance (`leading_pt` through `soft_particle`); `abs_weight_kl` vs. `signed_kl` vs. `sequential` and `max_norm` vs. `rms_tanh` ablations |
| **L3: Collider Head-to-Head** | `56Q` & `93Q` vs. `anti-kT` ($R=0.4$) | Paired comparison on $T/T^*$, heavy-jet mass $\rho$, $\Delta\phi_{jj}$, count & $p_T$-weighted truth hemisphere purity; deduplicated Parquet + Figures L0–L3 |

---

## Verified Local CPU Validation (`sim_dijet`, `--track quick`, `--shots 250`, `max_norm`)

Unit & subprocess suite (`test_lhc_jet_frontier.py`): **10/10 PASS** (`pyqrack` absent from coordinator; 2Q `RZZ`/`RZ` negative-angle parity `diff = 0.0`; `93Q` exact 2D Thrust `0.7 ms`, 3D Thrust `34.4 ms`; `abs_weight_kl` `0.857 >= signed_kl` `0.576`; Check 9 `15Q 3x5Q p=10 d=0.50`: `+gamma r_fac = 0.8717, r_eff = 0.829`, `-gamma r_eff = -0.286`).

| Stage | Metric / Check | Result | Status |
| :--- | :--- | :--- | :--- |
| **L0 (`15Q`, `d=0.50`)** | Exact 2D Thrust vs. $2^{14}$ brute-force | `diff = 7.28e-12` | **PASS** |
| **L0 (`15Q`, `d=0.50`)** | Gate A deep `\|r_K1 - r_mono\|` (`p=50`, bound `1/15=0.0667`) | `0.000263` (`thrust_2d`), `0.001282` (`kinematic_maxcut`) | **PASS** |
| **L0 (`15Q`, `d=0.50`)** | Gate B $-\gamma_k$ max `r_eff` (`shots` / `fac`) | `-0.276214` / `-0.274547` | **PASS** |
| **L1 (`56Q 4x14Q`, `d=0.50`)** | `p = 3 -> 50 -> 200` `r_fac` (`T/T*`) | `0.4717 -> 0.8918 -> 0.9547` (`0.9763`), **lift `+0.077118`**, `mono=True` | **PASS** |
| **L1 (`93Q 6x16Q`, `d=0.45`)** | `p = 3 -> 10 -> 50` `r_fac` (`T/T*`) | `0.3747 -> 0.6704 -> 0.8800` (`0.9381`), **lift `+0.072210`**, `mono=True` | **PASS** |
| **L2 (`p=50`, 4 controls)** | Deep $-\gamma_k$ `r_eff` (`56Q`/`93Q`, Track A & B) | `-1.040`, `-0.988` (MC); `-0.158`, `-0.117` (T2) | **PASS** |
| **L2 (`56Q`, `p=50`)** | 5-anchor invariance (`leading_pt` / `recoil_core` vs. soft) | `0.8994` / `0.8979` vs. `0.8227–0.8256` (`std = 0.0367`) | **PASS** |
| **L2 (`56Q`, `p=50`)** | `abs_weight_kl+max_norm` (`d=0.50`) vs. `rms_tanh` (`d=0.10`) | `0.8994` (`T/T*=0.9497`) vs. `0.4745` (`T/T*=0.6748`) | **PASS** |
| **L2 (`56Q`, `p=50`)** | `signed_kl+max_norm` seam angle > $\pi$ check | `theta_seam_max = 3.5653 rad`, `r_fac = 0.8995` (zero aliasing dip) | **PASS** |
| **L3 (`56Q`, `p=50`, 250 shots)** | Ghost Loom vs. `anti-kT` ($R=0.4$) | `T/T* = 0.9787` vs. `0.9937`; `rho = 0.0484` (exact `0.0435`) vs. `0.0239`; `pT`-purity `0.9868` | **OK** |
| **L3 (`93Q`, `p=50`, 250 shots)** | Ghost Loom vs. `anti-kT` ($R=0.4$) | `T/T* = 0.9699` vs. `0.9989`; `rho = 0.0606` (exact `0.0486`) vs. `0.0375`; `pT`-purity `0.9805` | **OK** |
| **Telemetry & Figures** | Deduplicated Parquet & Figures L0–L3 | `83 dedup / 84 raw` rows, `fig_l0`–`fig_l3` generated (`pyqrack` leaked: `False`) | **PASS** |

*On Colab GPU (`TRACK=fast`, `DOWNLOAD_JETNET=True`, `p = 200` with `3x19Q`/`4x23Q` and 1,000 shots), run the notebook to evaluate authentic JetNet150 multi-prong top jets (`t150.hdf5`, Zenodo `6975117`) at full `p = 200` depth against `anti-kT`.*

---

## Quick CLI Usage

```bash
# Run 10-check unit & live PyQrack subprocess suite
python devices/released/lhc/test_lhc_jet_frontier.py

# Fast local CPU smoke test (Stages L0-L3, synthetic dijet + UE)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage all --track quick --data-source sim_dijet --gpu-mode cpu --shots 250

# Full GPU frontier on authentic JetNet150 top-quark jets (p = 3 -> 200)
python devices/released/lhc/run_lhc_jet_frontier.py \
  --stage all --track fast --data-source jetnet --jetnet-flavor t \
  --download-jetnet --gpu-mode single --shots 1000 --resume
```
