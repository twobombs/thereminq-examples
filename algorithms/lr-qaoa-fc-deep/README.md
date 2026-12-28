# Deep-Circuit LR-QAOA Frontier (`p = 3 -> 200`) — `algorithms/lr-qaoa-fc-deep/`

> **Isolated Deep-Circuit Continuation of the ThereminQ Modular FC Track**
>
> This directory extends the concluded shallow FC Ghost Loom experiments ([`../lr-qaoa-fc/`](../lr-qaoa-fc/), verified on 40 GiB A100 at commit `22269dd`, `109` rows) to the ultra-deep linear-ramp QAOA frontier (`p in {3, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200}`, `238` rows at commit `df54eb8` / code `12935d1`; **`347` combined deduplicated rows**) across `15Q`, `50Q`, `56Q`, and `93Q` dense Fully Connected ($K_N$) Weighted Max-Cut instances (`arXiv:2502.06471v2`).
>
> - Both [`../lr-qaoa/`](../lr-qaoa/) and [`../lr-qaoa-fc/`](../lr-qaoa-fc/) remain **strictly read-only**.
> - All Python source files are strictly ASCII-only and OpenCL / CPU only (no CUDA or ROCm dependencies).
> - `pyqrack` is **never** imported in coordinator modules; every quantum run executes in isolated `worker_fc_loom.py` (or D0) subprocesses.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/algorithms/lr-qaoa-fc-deep/lr_qaoa_fc_deep.ipynb)

---

## Testable Hypotheses (H1-H4)

1. **Monotonic Depth Lift & Asymptotic Ceiling ($H_1$):** For fixed patch partition $K$ at $\Delta = 0.20$, $r_{\text{shots}}(p)$ climbs smoothly past $p = 5$ before saturating at a partition-dependent ceiling $r_{\text{sat}}(K) < 1$ determined by `exact_weight_frac` (`max_weight_kl`).
2. **Ghost Loom Mean-Field Growth ($H_2$):** Because `loom_lift` grew +62% from `p = 3` (`+0.00107`) to `p = 5` (`+0.00173`) on `56Q 4x14Q`, deeper circuits exhibit larger cross-patch Ghost Loom contributions up to saturation or phase aliasing.
3. **Phase-Aliasing Threshold ($H_3$):** Tracks the peak per-layer seam phase rotation
   $$\theta_{\text{seam}}^{\max} = \max_{0 \le k < p} \left|\frac{2 \gamma_k \max_i |h_i^{(k)}|}{w_{\max}}\right|, \quad \gamma_k = \frac{k + 1}{p}\Delta$$
   flagging `high-field` when $\theta_{\text{seam}}^{\max} > \pi/2$ and `aliasing-risk` when $\theta_{\text{seam}}^{\max} \ge \pi$. Triggering `aliasing-risk`, non-monotonic $r_{\text{fac}}(p)$, or $|r_{\text{fac}}(\text{sc}) - r_{\text{fac}}(\text{fwd})| \ge 2\times 10^{-3}$ automatically launches **Branch D1-B** ($\Delta \in \{0.15, 0.10\}$).
4. **Anchor-Shift Decay ($H_4$):** Verifies on 15Q ($p = 3 \to 50$) whether Gate A $|\Delta r_{\text{anchor}}(p)| \le 1/15$ decays as $p \to 50$ and Gate B ($-\gamma_k$) stays strictly $\le 0$ at extreme depth.

---

## Directory Contents

| File | Role |
| :--- | :--- |
| [`run_fc_depth_frontier.py`](./run_fc_depth_frontier.py) | PyQrack-free coordinator executing Stages D0-D4 with `DEEP_DEDUP_KEYS` (preserving `stage`, `anchor`, and `t_max`), `theta_seam_max` phase-aliasing telemetry, Decision Gate D1-G + automatic Branch D1-B, `0.80 * vram_gib` pre-flight gating, streaming JSONL, and `--resume`. |
| [`plot_fc_depth_frontier.py`](./plot_fc_depth_frontier.py) | Stage D4 constrained power-law fitter $r_{\text{fac}}(p) = r_{\text{sat}}(K) - A p^{-\alpha}$, `r_sat` vs. `exact_weight_frac` regression, Decision Matrix evaluator, and dark-mode Figures D1-D3 (`dpi=160`). |
| [`test_fc_depth_frontier.py`](./test_fc_depth_frontier.py) | Automated ASCII-only unit tests and live end-to-end `--track smoke` CPU verification suite (including `--resume`). |
| [`lr_qaoa_fc_deep.ipynb`](./lr_qaoa_fc_deep.ipynb) | Locally printable Colab/Jupyter runner with Cell 0 `#@param` toggles covering unit checks and Stages D0-D4. |
| [`docs/ThereminQ Modular FC — Unified Shallow-to-Deep LR-QAOA Frontier Report.pdf`](./docs/ThereminQ%20Modular%20FC%20%E2%80%94%20Unified%20Shallow-to-Deep%20LR-QAOA%20Frontier%20Report.pdf) | 8-page unified report covering shallow QPU benchmarks (`p=3-5`, `109` rows) through the ultra-deep frontier (`p=3->200`, `238` rows; **`347` rows total**). |
| [`docs/Deep-Circuit LR-QAOA Frontier Technical Report.pdf`](./docs/Deep-Circuit%20LR-QAOA%20Frontier%20Technical%20Report.pdf) | 5-page technical report for Stages D0-D5 (`df54eb8` / code `12935d1`, 40 GiB A100, `238` rows). |
| [`docs/Deep-Circuit_LR-QAOA_Frontier_Execution_Plan.pdf`](./docs/Deep-Circuit_LR-QAOA_Frontier_Execution_Plan.pdf) | Execution plan specification PDF. |

---

## Execution Protocol (D0-D5, with D5 Running Before D4)

| Stage | Scope | Key Outputs |
| :--- | :--- | :--- |
| **D0** | 15Q FC Gates A-D at `p in {3, 5, 7, 10, 15, 20, 30, 50}` ($\Delta = 0.63$, CPU subprocess) | `stage_d0_gates_15q_deep.json` |
| **D1** | Fast scout & attribution: `50Q 2x25Q` (`p=3,4,5,10,15,20,30,50`), `56Q 4x14Q` (`lam={0,1}`, `seq` vs `kl` at `p=15,50`), `56Q 3x19Q` (`fwd` + `sc`), `93Q 6x16Q` (`lam={0,1}`), `93Q 4x23Q` (`fwd` + `sc t_max=4`); Gate D1-G + automatic **Branch D1-B** ($\Delta \in \{0.15, 0.10\}$) | `stage_d1_gate_decision.json` |
| **D2** | High-VRAM wide-patch frontier: `56Q 2x28Q`, `93Q 29-29-29-5Q`, `93Q 30-30-30-2Q` (`QPager` 24 GiB), and `93Q 3x31Q` (`[31,31,30]`, `QPager` 40 GiB — unlocked automatically on 80 GiB GPUs, cleanly `skipped_vram` on 40 GiB GPUs). `--track fast` or `--track full`. | Streaming `telemetry_fc_depth_frontier.jsonl` |
| **D3** | Deep sanity controls: `56Q 4x14Q` 5-anchor sensitivity at `p=15` (`lam={0,1}`), `20Q 2x10Q` `QrackBridge` (`B in {0,4,6}`) at `p=3,7,15`, and deep `-gamma` negative controls on `56Q 4x14Q` & `93Q 6x16Q` at `p=50` (`gamma_sign=-1.0`). | `stage_d3_controls.json` |
| **D5** | Ultra-deep probe (`p in {75, 100, 150, 200}` on `56Q 3x19Q`, `93Q 4x23Q`, `50Q 2x25Q`), including decoupled (`lam=0`) and Mode 2 (`sc`) checks at `p in {100, 200}` to expose true aliasing limits ($\theta_{\text{seam}}^{\max} \gg \pi$) and sub-1 ceilings. Runs **before D4**. | `stage_d5_ultra_deep.json` |
| **D4** | Deduplicated Parquet export (filtering `gamma_sign > 0` for positive-ramp curves), separate `loom` (`lam=1`) vs `decoupled` (`lam=0`) power-law fits $r_{\text{fac}}(p) = r_{\text{sat}}(K) - A p^{-\alpha}$, non-degenerate `alpha_unit` regression (`r_sat=1.0` fixed) when $r_{\text{sat}}$ pins at `1.0`, Decision Matrix report, and Figures D1-D3. | `telemetry_fc_depth_frontier.parquet`, `stage_d4_asymptotic_fits.csv`, `stage_d4_decision_matrix.json`, `fig_d1_depth_frontier.png`, `fig_d2_loom_dynamics_aliasing.png`, `fig_d3_pareto_depth_vs_vram.png` |

---

## Launch Commands

```bash
# 0. Unit tests + live CPU smoke E2E (--stage all --track smoke --gpu-mode cpu)
python3 algorithms/lr-qaoa-fc-deep/test_fc_depth_frontier.py

# 1. Fast Track (~20 min on 1x A100 40/80 GiB): D0 + D1 + D2 (fast) + D3 + D5 + D4
python3 algorithms/lr-qaoa-fc-deep/run_fc_depth_frontier.py --stage all --track fast --gpu-mode single

# 2. Full Frontier Track (resumable, includes Stage D5 p=75..200 & 93Q 3x31Q on 80 GiB)
python3 algorithms/lr-qaoa-fc-deep/run_fc_depth_frontier.py --stage all --track full --gpu-mode single --resume

# 3. Re-run only the new ultra-deep probe, deep -gamma controls, and updated D4 fits on an existing run
python3 algorithms/lr-qaoa-fc-deep/run_fc_depth_frontier.py --stage D2,D3,D5,D4 --track fast --gpu-mode single --resume

# 4. Generate Figures D1-D3 and Asymptotic Fits
python3 algorithms/lr-qaoa-fc-deep/plot_fc_depth_frontier.py \
  --parquet algorithms/lr-qaoa-fc-deep/outputs/telemetry_fc_depth_frontier.parquet
```

---

## Verified Complete 40 GiB A100 Results (`df54eb8` / Code `12935d1`, `TRACK=fast`, `p = 3 -> 200`)

Executed end-to-end on a single **40.0 GiB NVIDIA A100 GPU** (`pyqrack 2.35.0`, `7/7` unit tests passing, zero kernel `pyqrack` leaks, **`238` deduplicated telemetry rows**; **`347` combined** with shallow `22269dd` [`109` rows]). All `19/19` Stage D5 ultra-deep tasks completed in `842.52 s` (`14.0 min`). See full write-ups in [`Deep-Circuit LR-QAOA Frontier Technical Report.pdf`](./docs/Deep-Circuit%20LR-QAOA%20Frontier%20Technical%20Report.pdf) and [`ThereminQ Modular FC — Unified Shallow-to-Deep LR-QAOA Frontier Report.pdf`](./docs/ThereminQ%20Modular%20FC%20%E2%80%94%20Unified%20Shallow-to-Deep%20LR-QAOA%20Frontier%20Report.pdf).

### Stage D5 Ultra-Deep Frontier (`p = 50 -> 200`, $\Delta = 0.20$, GPU Flat)

Values in parentheses show the decoupled ($\lambda = 0$) baseline at `p = 100` and `p = 200`. Every tested width climbed strictly monotonically (`mono=True`, `first_dip_p=None`) past `98.5%-99.1%` of the exact CPLEX optimum.

| Config (Patch VRAM) | `p = 50` | `p = 75` | `p = 100` ($\lambda=0$) | `p = 150` | `p = 200` ($\lambda=0$) | Loom Lift | Peak $\theta_{\text{seam}}^{\max}$ | Time (`p=200`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `50Q 2x25Q` (`256 MiB`) | `0.9644` | `0.9750` | `0.9821` (—) | `0.9890` | **`0.9913`** (—) | — | `2.261 rad` | `79.92 s` |
| `56Q 3x19Q` (`4 MiB`) | `0.9480` | `0.9618` | `0.9715` (`0.9371`) | `0.9811` | **`0.9853`** (`0.9337`) | **`+0.05156`** | `3.663 rad` | **`5.99 s`** |
| `93Q 4x23Q` (`64 MiB`) | `0.9497` | `0.9628` | `0.9718` (`0.9359`) | `0.9829` | **`0.9884`** (`0.9390`) | **`+0.04941`** | `4.184 rad` | **`52.10 s`** |

- **Causal Forward (`fc_loom_fwd`) Beats Self-Consistent (`fc_loom_sc`) at `p = 200`:**
  - `56Q 3x19Q`: `fwd` (`0.9853`, `5.99 s`) beats `sc` (`T=8`, `0.9848`, `41.94 s`, **7.0x faster**, `diff = -0.00049`).
  - `93Q 4x23Q`: `fwd` (`0.9884`, `52.10 s`) beats `sc` (`T=4`, `0.9834`, `297.26 s`, **5.7x faster**, `diff = -0.00502`).
- **Adiabatic Immunity Past $\pi$:** Peak seam angles reached `3.663 rad` (`56Q 3x19Q`) and `4.184 rad` (`93Q 4x23Q`) with zero aliasing collapse because the LR-QAOA schedule ($\gamma_k = ((k+1)/p)\Delta$, $\beta_k = (1 - k/p)\Delta$) concentrates max $\gamma_k$ in late frozen layers where $\beta_k \to 0$ and $e^{-i\theta_i^{(k)} Z_i/2}$ commutes with the computational basis.
- **Branch D1-B ($\Delta \in \{0.15, 0.10\}$):** Lowering $\Delta$ keeps $\theta_{\text{seam}}^{\max} < \pi$ (`2.042` / `1.134 rad` on `93Q 4x23Q p=50`) but reduces `r_fac` by `0.0096-0.0212` (`93Q`: `0.9497 -> 0.9401 -> 0.9285`; `56Q`: `0.9480 -> 0.9387 -> 0.9281`).

### `93Q` Pareto Dominance (`Helios-1` vs. High-VRAM Width vs. Commodity Depth, $\Delta = 0.20$)

| `93Q` Configuration | Patch VRAM / Backend | Depth (`p`) | `r_fac` (or QPU `r`) | Wall Time | Gap to CPLEX |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Quantinuum `Helios-1` (QPU)** | 12,834 2Q gates, 10 shots | 3 | `0.8747` | — | `12.53%` |
| `93Q 6x16Q` ($\lambda=1$) | `512 KiB` / CPU | 3 | `0.8833` | `9.17 s` | `11.67%` |
| `93Q 30-30-30-2Q` ($\lambda=1$) | `8 GiB` / A100 `QPager` (`24 GiB`) | 10 | `0.9142` | `399.96 s` | `8.58%` |
| `93Q 29-29-29-5Q` ($\lambda=1$) | `4 GiB` / A100 flat (`16 GiB`) | 15 | `0.9220` | `270.08 s` | `7.80%` |
| `93Q 4x23Q` ($\lambda=1$) | `64 MiB` / A100 flat | 30 | `0.9343` | `10.00 s` | `6.57%` |
| `93Q 6x16Q` ($\lambda=1$) | `512 KiB` / CPU | 50 | `0.9467` | `74.73 s` | `5.33%` |
| **`93Q 4x23Q` ($\lambda=1$)** | **`64 MiB` / A100 flat** | **200** | **`0.9884`** | **`52.10 s`** | **`1.16%`** |

Scaling depth on `64 MiB/patch` (`4x23Q`, `p=200`) runs **7.7x faster** than `30-30-30-2Q` (`24 GiB QPager`, `p=10`) while cutting the remaining gap to the exact CPLEX optimum by **86%** (`8.58% -> 1.16%`).

### Shallow-to-Ultra-Deep Attribution Reversal (`p = 3 -> 200`, $\Delta = 0.20$)

| Config & Depth | `seq` ($\lambda=0$) | `kl` ($\lambda=0$) | `seq` ($\lambda=1$) | `kl` ($\lambda=1$) | Loom Lift (on `kl`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `56Q 4x14Q`, `p = 3` (CPU) | `0.86180` | `0.87228` | — | `0.87335` | `+0.00107` |
| `56Q 4x14Q`, `p = 15` (CPU) | `0.8917` | `0.9052` | `0.8976` | `0.9069` | `+0.00174` |
| `56Q 4x14Q`, `p = 50` (CPU) | `0.8986` | `0.9240` | `0.9411` | `0.9429` | `+0.01888` |
| `56Q 3x19Q`, `p = 200` (`4 MiB` GPU) | — | `0.9337` | — | **`0.9853`** | **`+0.05156`** |
| `93Q 4x23Q`, `p = 200` (`64 MiB` GPU) | — | `0.9390` | — | **`0.9884`** | **`+0.04941`** |

### Stage D3 Deep Negative Controls & Invariance Verification

| Wide Negative Control ($-\gamma_k$, `p = 50`, CPU) | `r_fac` | `r_shots` | `r_eff` (1k) | `r_eff_qpu` | Peak $\theta_{\text{seam}}^{\max}$ | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `56Q 4x14Q` (vs. `0.9429` at $+\gamma_k$) | `0.4654` | `0.4700` | **`-2.0994`** | **`-2.8066`** | `4.397 rad` | **PASS ($\le 0$)** |
| `93Q 6x16Q` (vs. `0.9467` at $+\gamma_k$) | `0.6439` | `0.6443` | **`-1.4203`** | **`-1.7013`** | `6.205 rad` | **PASS ($\le 0$)** |

- **Anchor Invariance (`56Q 4x14Q`):** Tight spread across 5 anchors at both `p = 3` ($\sigma = 0.00065$) and `p = 15` (`min=0.9064`, `max=0.9127`, $\sigma = 0.002436$, all 5 > `H2-1`).
- **Zero-Truncation `QrackBridge` Scaling (`20Q 2x10Q`):** `trunc=0` through `p = 15`, with coherent gain growing monotonically (`+0.0141` at `p=3` -> `+0.0183` at `p=7` -> `+0.0201` at `p=15`, reaching `0.9294`).
- **Stage D0 (`15Q`, `p = 3 -> 50`, $\Delta = 0.63$):** Exact `15Q` reached `0.99114`, gauge-fixed `K=1` reached `0.99686`, Gate A `delta_r_anchor` decayed `+0.03809` -> `+0.00572`, Gate B collapsed to `max_r_eff = -0.89441`.

### Stage D4 Regime Split, Scaling Laws, VRAM Guardrail & Reproducibility Notes

- **Asymptotic Saturation Split:** On `93Q 6x16Q` decoupled ($\lambda = 0$), unconstrained power-law fitting converges strictly below unity at **`r_sat = 0.9531`** (`r_sat_pinned=False`, `R2_unit = 0.9904`). Every Ghost Loom ($\lambda = 1$) geometry pins at `r_sat = 1.0`.
- **Convergence Exponent (`alpha_unit`) vs. `exact_weight_frac`:** Follows the partition-width hierarchy `2x25Q (0.466) -> 3x19Q (0.366) -> 4x23Q (0.351) -> 4x14Q (0.244) -> 6x16Q (0.230)`:
  - `pooled_pmax_ge_50` (mixed `p_max = 50/200`): `slope = +0.6432`, `R^2 = 0.7678`.
  - Strictly matched `p <= 50` window (Unified Report Fig. 9): `slope = +0.466`, `R^2 = 0.895`.
- **Stage D2 VRAM Guardrail Verified (40.0 GiB A100):** `93Q 3x31Q` (`req = 40.00 GiB > 0.80 * 40.00 GiB`) was cleanly skipped (`skipped_vram`), while all 8 remaining wide-patch tasks finished in `1,238.33 s`.
- **Reproducibility Caveats:** In `stage_d4_decision_matrix.json`, `best_4x23_deep_r_shots = 0.93431` reflects the `15 <= p <= 30` filter against `30-30-30-2Q p=5` rather than the Stage D5 `p=200` peak (`r_fac = 0.9884`). Two-point Stage D5 decoupled rows (`n_points = 2`, `fit_ok = False`, e.g. `56Q 3x19Q` `0.9371 -> 0.9337`) are excluded from all valid regressions.

---

## Decision Matrix (Stage D1 / D2 / D5 Outcomes)

| Observed Outcome | Physical Interpretation | Follow-Up Action |
| :--- | :--- | :--- |
| $r_{\text{shots}}(p)$ rises smoothly to $p = 30\text{--}200$ and flattens at $r_{\text{sat}}(K)$ | Clean adiabatic convergence inside KL patches + stable Ghost Loom coordination | Publish $r_{\text{sat}}(K)$ / $\alpha_1$ vs. `exact_weight_frac` and depth-vs-VRAM Pareto curve |
| $r_{\text{fac}}(p)$ peaks at $p^*$ then dips while $\theta_{\text{seam}}^{\max} \ge \pi$ | Causal forward seam-field phase aliasing (Trotter over-rotation on $E_{\text{loom}}$) | Inspect Branch D1-B ($\Delta \in \{0.15, 0.10\}$) and Stage D5 Mode 2 (`fc_loom_sc`); add seam-field angle clamp for $p > p^*$ |
| `4x23Q` ($p = 15\text{--}50$) surpasses `30-30-30-2Q` ($p = 5$) | Depth scaling on 64 MiB/patch commodity GPUs beats brute-force 24 GiB VRAM widening | Highlight as core commodity-hardware scaling result against Quantinuum `Helios-1` |
| `loom_lift(p)` widens significantly from $p = 5$ to $p = 50$ | Cross-patch mean-field message passing becomes a primary accuracy driver at deep $p$ | Compare shallow ($p = 3$) vs. deep ($p = 50$) KL/Loom decomposition |

---

## Verified Local CPU Smoke Baseline

`test_fc_depth_frontier.py` (`pyqrack`, `/tmp/lrqaoa_venv`):
- **ASCII-only check (`3 .py` files):** PASS
- **Pre-import isolation (`'pyqrack'` absent from coordinator `sys.modules`):** PASS
- **`compute_seam_aliasing_metrics` exact math & flags (`nominal` / `high-field` / `aliasing-risk`):** PASS
- **`evaluate_gate_d1g` pass & all 3 Branch D1-B trigger paths:** PASS
- **`DEEP_DEDUP_KEYS` preserves 5 anchors, distinct `t_max`/`stage`, & `--resume` key parity:** PASS
- **`fit_power_law_saturation` & `alpha_unit` regression (zero `OptimizeWarning`, `gamma_sign > 0` filter):** PASS
- **Stage D2 `93Q 3x31Q` (40 GiB VRAM gate) & Stage D5 ultra-deep spec checks:** PASS
- **Live E2E `--stage all --track smoke --gpu-mode cpu --shots 200`:** `D0`-`D5`-`D4` including `5-anchor`, deep `-gamma` control, all 3 PNGs (`fig_d1`-`fig_d3`), and `--resume` skip verified (PASS)
