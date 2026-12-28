# Deep-Circuit LR-QAOA Frontier (`p = 3 -> 50`) — `algorithms/lr-qaoa-fc-deep/`

> **Isolated Deep-Circuit Continuation of the ThereminQ Modular FC Track**
>
> This directory extends the concluded shallow FC Ghost Loom experiments ([`../lr-qaoa-fc/`](../lr-qaoa-fc/), verified on 40 GiB A100 at commit `22269dd`) to deep linear-ramp QAOA circuits (`p in {3, 5, 7, 10, 15, 20, 30, 50}`) across `15Q`, `50Q`, `56Q`, and `93Q` dense Fully Connected ($K_N$) Weighted Max-Cut instances (`arXiv:2502.06471v2`).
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

## Verified 80 GiB GPU Results (Commit `2800b26`, `TRACK=fast`, `p = 3 -> 50`)

Executed end-to-end on Colab 80 GiB GPU (`215` deduplicated telemetry rows from `231` raw, zero kernel `pyqrack` leaks).

### Hypothesis Scorecard (H1-H4)

| Hypothesis | Outcome | Key Evidence |
| :--- | :--- | :--- |
| **H1 (Monotonic Lift & $r_{\text{sat}} < 1$)** | Split (lift confirmed; ceiling not yet reached) | Every geometry climbed strictly monotonically through `p_max` (`50Q 2x25Q`: `0.8700 -> 0.9644`; `56Q 3x19Q`: `0.8785 -> 0.9480`; `93Q 4x23Q`: `0.8887 -> 0.9497`). All 8 free `r_sat` fits pinned at `1.0` (`p = 50` has not yet saturated with Ghost Loom active). |
| **H2 (Ghost Loom Mean-Field Growth)** | Strongly Confirmed (Attribution Reversal) | `56Q 4x14Q` `loom_lift` grew **17.7x** (`p=3`: `+0.00107` -> `p=50`: `+0.01888`). `93Q 6x16Q` `loom_lift` grew **~25x** (`p=3`: `+0.0013` -> `p=50`: `+0.0321`). |
| **H3 (Seam-Field Phase Aliasing)** | Threshold Crossed, No Instability | Gate D1-G tripped on `93Q 6x16Q` at `p=50` ($\theta_{\text{seam}}^{\max} = 3.4596\text{ rad} \ge \pi$), triggering Branch D1-B. No dip or oscillation occurred, Mode 1 (`fwd`) tracked Mode 2 (`sc`) within `0.001133`, and lowering $\Delta \in \{0.15, 0.10\}$ strictly lowered accuracy. |
| **H4 (Anchor-Shift Decay & Gate B)** | Confirmed | On `15Q`, `delta_r_anchor` decayed `+0.03809` (`p=3`) -> `+0.00572` (`p=50`) while exact `15Q` reached `0.99114`. Gate B (`-gamma`) remained deeply negative (`max_r_eff_shots = -0.87404`, `max_r_eff_fac = -0.88516`). |

### Deep-Circuit Attribution Reversal (`Delta = 0.20`, CPU)

| Config | `p = 3` | `p = 15` | `p = 30` | `p = 50` |
| :--- | ---: | ---: | ---: | ---: |
| `56Q 4x14Q` — `kl` decoupled ($\lambda=0$) | `0.8723` | `0.9052` | `0.9156` | `0.9240` |
| `56Q 4x14Q` — `kl` + Ghost Loom ($\lambda=1$) | `0.8734` | `0.9069` | `0.9252` | `0.9429` |
| `56Q 4x14Q` — `loom_lift` on `kl` | `+0.0011` | `+0.0017` | `+0.0096` | `+0.0189` |
| `56Q 4x14Q` — `seq` ($\lambda=0$ / $\lambda=1$) | — | `0.8917` / `0.8976` | — | `0.8986` / `0.9411` (`+0.0425`) |
| `93Q 6x16Q` — `kl` decoupled ($\lambda=0$) | `0.8820` | `0.9045` | `0.9108` | `0.9146` |
| `93Q 6x16Q` — `kl` + Ghost Loom ($\lambda=1$) | `0.8833` | `0.9095` | `0.9282` | `0.9467` |
| `93Q 6x16Q` — `loom_lift` on `kl` | `+0.0013` | `+0.0050` | `+0.0174` | `+0.0321` |

### Depth-vs-VRAM Pareto & Stage D3 Controls

- **Commodity 64 MiB GPU beats 24 GiB `QPager` by 35x-62x:** `93Q 4x23Q` hit `0.9185` at `p=15` (`6.17 s`) vs. `30-30-30-2Q` `p=10` (`0.9142`, `384.19 s`), `0.9246` at `p=20` (`7.37 s`) vs. `29-29-29-5Q` `p=15` (`0.9220`, `259.15 s`), and `0.9497` at `p=50` (`14.46 s`).
- **`50Q 2x25Q` vs. `H2-1`:** `0.8773` at `p=4` (`4.35 s`), `0.9083` at `p=10` (`6.54 s`, where `H2-1` failed $3\sigma$), and `0.9644` at `p=50` (`21.25 s`).
- **Stage D3 Controls:** `56Q 4x14Q` 5-anchor at `p=15` (`0.9064`-`0.9127`, $\sigma = 0.00244$, all 5 > `H2-1`); `20Q 2x10Q` `QrackBridge` had `trunc=0` through `p=15` with growing coherent gain (`+0.0141` -> `+0.0183` -> `+0.0201`, reaching `0.9294`).
- **Convergence Exponent $\alpha$ (`r_sat = 1.0`):** Scales cleanly with `exact_weight_frac` — `50Q 2x25Q` (`0.621`): `0.389`, `56Q 2x28Q` (`0.619`): `0.302`, `56Q 3x19Q` (`0.469`): `0.277`, `56Q 4x14Q` (`0.394`): `0.244`, `93Q 4x23Q` (`0.355`): `0.246`, `93Q 6x16Q` (`0.272`): `0.230`.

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
