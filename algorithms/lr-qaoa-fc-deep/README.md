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

## Five-Stage Execution Protocol (D0-D4)

| Stage | Scope | Key Outputs |
| :--- | :--- | :--- |
| **D0** | 15Q FC Gates A-D at `p in {3, 5, 7, 10, 15, 20, 30, 50}` ($\Delta = 0.63$, CPU subprocess) | `stage_d0_gates_15q_deep.json` |
| **D1** | Fast scout & attribution: `50Q 2x25Q` (`p=3,4,5,10,15,20,30,50`), `56Q 4x14Q` (`lam={0,1}`, `seq` vs `kl` at `p=15,50`), `56Q 3x19Q` (`fwd` + `sc`), `93Q 6x16Q` (`lam={0,1}`), `93Q 4x23Q` (`fwd` + `sc t_max=4`); Gate D1-G + automatic **Branch D1-B** ($\Delta \in \{0.15, 0.10\}$) | `stage_d1_gate_decision.json` |
| **D2** | High-VRAM wide-patch frontier: `56Q 2x28Q`, `93Q 29-29-29-5Q`, `93Q 30-30-30-2Q` (`QPager`). `--track fast` (~15 min A100) or `--track full` (~60 min A100). Capped to `p <= p_opt` if Gate D1-G triggers (override with `--no-d2-cap`). | Streaming `telemetry_fc_depth_frontier.jsonl` |
| **D3** | Deep sanity controls: `56Q 4x14Q` 5-anchor sensitivity at `p=15` (`lam={0,1}`) and `20Q 2x10Q` `QrackBridge` (`B in {0,4,6}`) at `p=3,7,15`. | `stage_d3_controls.json` |
| **D4** | Deduplicated Parquet export, power-law $r_{\text{sat}}(K)$ fits (merging read-only `22269dd` shallow anchors if absent), Decision Matrix report, and Figures D1-D3. | `telemetry_fc_depth_frontier.parquet`, `stage_d4_asymptotic_fits.csv`, `stage_d4_decision_matrix.json`, `fig_d1_depth_frontier.png`, `fig_d2_loom_dynamics_aliasing.png`, `fig_d3_pareto_depth_vs_vram.png` |

---

## Launch Commands

```bash
# 0. Unit tests + live CPU smoke E2E (--stage all --track smoke --gpu-mode cpu)
python3 algorithms/lr-qaoa-fc-deep/test_fc_depth_frontier.py

# 1. Fast Track (~20 min on 1x A100 40 GiB): D0 + D1 + D2 (fast) + D3 + D4
python3 algorithms/lr-qaoa-fc-deep/run_fc_depth_frontier.py --stage all --track fast --gpu-mode single

# 2. Full Frontier Track (~70 min on 1x A100 40 GiB, resumable)
python3 algorithms/lr-qaoa-fc-deep/run_fc_depth_frontier.py --stage all --track full --gpu-mode single --resume

# 3. Generate Figures D1-D3 and Asymptotic r_sat(K) Fits
python3 algorithms/lr-qaoa-fc-deep/plot_fc_depth_frontier.py \
  --parquet algorithms/lr-qaoa-fc-deep/outputs/telemetry_fc_depth_frontier.parquet
```

---

## Decision Matrix (Stage D1 / D2 Outcomes)

| Observed Outcome | Physical Interpretation | Follow-Up Action |
| :--- | :--- | :--- |
| $r_{\text{shots}}(p)$ rises smoothly to $p = 30\text{--}50$ and flattens at $r_{\text{sat}}(K)$ | Clean adiabatic convergence inside KL patches + stable Ghost Loom coordination | Publish $r_{\text{sat}}(K)$ vs. `exact_weight_frac` and depth-vs-VRAM Pareto curve |
| $r_{\text{fac}}(p)$ peaks at $p^* \in [10, 20]$ then dips while $\theta_{\text{seam}}^{\max} \ge \pi$ | Causal forward seam-field phase aliasing (Trotter over-rotation on $E_{\text{loom}}$) | Inspect Branch D1-B ($\Delta \in \{0.15, 0.10\}$) and Mode 2 (`fc_loom_sc`); add seam-field angle clamp for $p > p^*$ |
| `4x23Q` ($p = 15\text{--}30$) surpasses `30-30-30-2Q` ($p = 5$) | Depth scaling on 64 MiB/patch commodity GPUs beats brute-force 24 GiB VRAM widening | Highlight as core commodity-hardware scaling result against Quantinuum `Helios-1` |
| `loom_lift(p)` widens significantly from $p = 5$ to $p = 30$ | Cross-patch mean-field message passing becomes a primary accuracy driver at deep $p$ | Add dedicated attribution panel comparing shallow ($p = 3$) vs. deep ($p = 30$) KL/Loom decomposition |

---

## Verified Local CPU Smoke Baseline

`test_fc_depth_frontier.py` (`pyqrack`, `/tmp/lrqaoa_venv`):
- **ASCII-only check (`3 .py` files):** PASS
- **Pre-import isolation (`'pyqrack'` absent from coordinator `sys.modules`):** PASS
- **`compute_seam_aliasing_metrics` exact math & flags (`nominal` / `high-field` / `aliasing-risk`):** PASS
- **`evaluate_gate_d1g` pass & all 3 Branch D1-B trigger paths:** PASS
- **`DEEP_DEDUP_KEYS` preserves 5 anchors, distinct `t_max`/`stage`, & `--resume` key parity:** PASS
- **`fit_power_law_saturation` synthetic recovery:** `r_sat=0.94500`, `A=0.14000`, `alpha=0.6500`, `R^2=1.000000` (PASS)
- **Live E2E `--stage all --track smoke --gpu-mode cpu --shots 200`:** `parquet_rows=66`, `5-anchor_std=0.001273`, all 3 PNGs (`fig_d1`, `fig_d2`, `fig_d3`) generated, `--resume` skip verified (PASS)
