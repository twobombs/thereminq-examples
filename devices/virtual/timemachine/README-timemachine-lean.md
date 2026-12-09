# timemachine-lean: kernel-checked proofs for the virtual `CHRONO-FOLD` device

Lean 4 proofs for `erepr timemachine` (`devices/virtual/timemachine/timemachine_qrack.py`): Susskind's 6-register Lunch & Blueshift apparatus, deferred-pointer $4\times$ VRAM reduction, the Rindler boost horizon-alignment identity, Type IIB $\text{AdS}_5 \times S^5$ Lin–Lunin–Maldacena / Caldarelli–Klemm–Silva Pauli-exclusion chronology protection, 5D BMPV D1–D5–P enhançon CTC excision, hindsight P-CTC metrology bounds, the `budget` table, and measured `CF_SPEC` verdicts.

| | |
|---|---|
| Archive | [`timemachine-lean.zip`](timemachine-lean.zip) |
| Lean | `leanprover/lean4:v4.36.0`, core only (`no Mathlib`) |
| Build | `lake build`, about 3.3 s (12 jobs) |
| Axioms | `propext`, `Quot.sound`, `Classical.choice` only (`lake env lean Audit.lean`; four data/algebraic theorems use **zero** axioms) |
| Not used | `sorry`, `admit`, `native_decide`, custom axioms |
| Source of definitions | `CF_SPEC`, `ChronoFoldDevice`, `cf_budget_row`, `cf_pctc_hindsight_metrology`, `cf_t3_llm_droplet`, `cf_t3_string_chronology_budget`, and `cmd_selftest` in [`timemachine_qrack.py`](timemachine_qrack.py) |

## 1. Files

| File | Contents |
|---|---|
| `ChronoFold/Apparatus.lean` | 6-register `fullQubits` vs. `deferredQubits`, `bytesFp32`, $4\times$ VRAM reduction for every $(N, n)$, 16 GiB Colab T4/L4 boundary at $N = 28$, and the Rindler boost horizon-alignment identity |
| `ChronoFold/Chronology.lean` | $\text{AdS}_5 \times S^5$ LLM weighted Pauli-exclusion bound (by structural induction over arbitrary shell lists), anti-superstar over-packing violation, 5D D1–D5–P BMPV enhançon excision $0 < r_{\text{CTC}}^2 < r_{\text{enh}}^2$, and Arvidsson-Shukur hindsight metrology $p_{\text{post}}\mathcal{F}_{\text{cond}} = 1$ |
| `ChronoFold/Budget.lean` | `payloadMax N = N / 20`, `payload_zero_below_20`, eternal vs. pulsed logical ebit inequality for every $N \ge 20$, and exact verification of all 7 `budget` table rows ($N = 8 \dots 32$) |
| `ChronoFold/Requirements.lean` | `CF_SPEC` verdict predicates checked against the measured `PyQrack` `selftest` values (`chronofold_baseline_verified`) |
| `Audit.lean` | `#print axioms` audit across all 10 headline theorems |

## 2. Headline Theorems

| Theorem | File | Kernel-checked statement |
|---|---|---|
| `deferred_saves_fourfold_vram` | `Apparatus.lean` | $\forall N, n,\; \text{bytesFp32}(\text{fullQubits}(N, n, 1)) = 4 \cdot \text{bytesFp32}(\text{deferredQubits}(N, n))$ |
| `deferred_28_fits_16GiB` | `Apparatus.lean` | At $N = 28, n = 1$, `--defer-pointers` uses `8 GiB <= 16 GiB`, whereas explicit pointers require `32 GiB > 16 GiB` |
| `rindler_boost_clock_identity` | `Apparatus.lean` | $\forall t_{\text{lunch}} \in \mathbb{Z}$, forward drift $(+t_{\text{lunch}}, +t_{\text{lunch}})$ plus Bob's right-only pre-wind $-2 t_{\text{lunch}}$ restores $\Delta = t_L + t_R = 0$ without reversing $t_L$ |
| `llm_weighted_pauli_bound` | `ChronoFold/Chronology.lean` | For any shell list `[(w_k, u_k)]` with $0 \le u_k \le u_{\max}$, $\sum_k w_k u_k \le (\sum_k w_k)\,u_{\max}$ ($\lvert z\rvert \le 1/2$ in CKS Eq. 8–11) |
| `bmpv_enhancon_excises_ctc` | `ChronoFold/Chronology.lean` | $\forall Q_1, Q_5, Q_p > 0$ and $J^2 > Q_1 Q_5 Q_p$, $0 < r_{\text{CTC}}^2 < r_{\text{enh}}^2$ (stringy enhançon shell always shields the classical CTC region) |
| `hindsight_metrology_net_bound` | `ChronoFold/Chronology.lean` | $\forall 0 < a < b$ ($\varepsilon = a/b$), $a^2 < b^2$ ($\mathcal{F}_{\text{cond}} = b^2/a^2 > 1$) and $(a^2)(b^2) = (b^2)(a^2)$ ($p_{\text{post}}\mathcal{F}_{\text{cond}} = 1$) |
| `payload_zero_below_20` | `ChronoFold/Budget.lean` | $\forall N < 20$, `REQ-TFD-03` allows $0$ payload qubits |
| `eternal_saves_ebits` | `ChronoFold/Budget.lean` | $\forall N \ge 20$, eternal Maldacena–Qi replenishment ($1.5 n$) strictly consumes fewer ebits than pulsed TFD consumption ($0.85 h$) |
| `budget_table_ok` | `ChronoFold/Budget.lean` | Every row of `erepr timemachine budget` ($N = 8, 12, 16, 20, 24, 28, 32$) matches register widths, fp32 bytes, link CZ, payload, and BB block counts |
| `chronofold_baseline_verified` | `ChronoFold/Requirements.lean` | Recomputes all measured `CF_SPEC` pass verdicts from the `PyQrack` `selftest` outputs |

## 3. Run & Audit

```bash
unzip -q timemachine-lean.zip
cd timemachine-lean
lake build
lake env lean Audit.lean
```
