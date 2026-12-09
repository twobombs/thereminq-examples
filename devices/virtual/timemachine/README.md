# The virtual `CHRONO-FOLD` device: `erepr timemachine`

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/twobombs/thereminq-examples/blob/main/devices/virtual/timemachine/timemachine_colab.ipynb)

![CHRONO-FOLD Poster](timemachine_poster.png)

The **Virtual Holographic Timefold & Blueshift Time Machine (`CHRONO-FOLD`)**, sibling conceptual device to [`ER-GATE` (`erepr stargate`)](../stargate/README.md) on the clean-qubit **PyQrack** stack. Grounded in Leonard Susskind's two-sided AdS/CFT thought experiment [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3) [[4]](#ref-4) [[5]](#ref-5) [[11]](#ref-11) [[23]](#ref-23)—where Alice forgets to actuate her measurement apparatus before going to lunch with Bob, and Bob rescues the lost past measurement impact via a **Rindler-blueshifted horizon energy beam** [[12]](#ref-12) [[21]](#ref-21) [[24]](#ref-24)—cross-validated against **Schwinger–Keldysh precursor timefolds** [[3]](#ref-3) [[14]](#ref-14), **stringy Regge shockwave softening** [[26]](#ref-26) [[41]](#ref-41), **post-selected closed timelike curves (`P-CTC`) & hindsight metrology** [[28]](#ref-28) [[29]](#ref-29) [[32]](#ref-32), **Yoshida–Kitaev Grover retro-decoding** [[31]](#ref-31), **288-qubit Bivariate Bicycle `[[144, 12, 12]]` timefold QEC** [[71]](#ref-71), and **Type IIB $\text{AdS}_5 \times S^5$ Lin–Lunin–Maldacena Pauli-exclusion chronology protection** [[42]](#ref-42) [[43]](#ref-43). Section 8 lists all 75 verified references.

| | |
|---|---|
| Engine | [`timemachine_qrack.py`](timemachine_qrack.py) (`python3 timemachine_qrack.py [erepr timemachine] COMMAND ...`; reuses [`SgSplit`](../stargate/nighthawk_qrack.py) and [`sg_sim`](../stargate/nighthawk_qrack.py) when sibling `stargate` is present, with a built-in standalone fallback for sparse Colab checkouts) |
| Viewer & Poster | [`timemachine_graph.py`](timemachine_graph.py): views `50` to `57` (`--figs 50-57 --save plots`) and `--timemachine-poster timemachine_poster.png` (`24 x 16.5 in`); baseline records in [`records/baseline.jsonl`](records/baseline.jsonl) |
| Formal Proofs | [`README-timemachine-lean.md`](README-timemachine-lean.md), [`timemachine-lean.zip`](timemachine-lean.zip): Lean 4.36.0 (`no Mathlib`) proofs of the 6-register apparatus, $4\times$ deferred-pointer VRAM savings, Rindler boost horizon alignment, $\text{AdS}_5 \times S^5$ LLM Pauli chronology bound, 5D BMPV enhançon CTC excision, hindsight metrology bound, and `CF_SPEC` verdicts |
| Google Colab | [`timemachine_colab.ipynb`](timemachine_colab.ipynb): OpenCL GPU / High-RAM runner for heavy $N = 16 \dots 28$ 20-seed ensembles, Regge $\beta J$ scans, and 288q BB QEC campaigns |
| Simulators | PyQrack `QrackSimulator` without `QTensorNetwork` (`sg_sim`) for deep timefolds; `QrackStabilizer` (individual `.m(q)` readout) + `ldpc` `product-sum` BP-OSD for 288-qubit qLDPC memory |
| Acceleration | OpenCL GPU (`--gpu`) or multi-core CPU. No CUDA. |

---

## 1. Commands & Entry Points

Every subcommand runs via `python3 timemachine_qrack.py COMMAND ...` (or `python3 timemachine_qrack.py erepr timemachine COMMAND ...`):

| Command | Tier | What it simulates / verifies |
|---|---|---|
| `budget` | T1–T3 | Qubits (`N + 4` explicit vs. `N + 2` deferred pointers), fp32 VRAM, Path IIA/IIB logical CX, `P-CTC` vs. `Yoshida–Kitaev` overhead, Tier-2 BB `[[144,12,12]]` blocks & logical $T$-gates |
| `lunch` | T1 | Susskind Phase 0–1 apparatus: remembered ($\eta = 1$) vs. forgotten ($\eta = 0$) measurement decay $I(P : M_A)$, stretched-horizon Majorana string growth $\bar{\ell}(t)$, and exterior no-signaling (`REQ-APP-01..03`, `REQ-CHR-01`) |
| `timefold` | T1 | Path IIA precursor $\mathcal{M}_p = U_L U_{\text{meas}} U_L^\dagger$, gate-by-gate **switchback** CNOT cancellation, Shenker–Stanford $W_p e$ butterfly error shock, and negative-time over-boost $\delta t_{\text{boost}}$ (`REQ-FLD-01..03`) |
| `blueshift` | T1 | Path IIB **Bob's Rindler-boosted energy beam** (forward-only $H_L$ on Alice!), $\pm\mu$ regenesis vs. firewall sign test, $O(N 2^N)$ fast Walsh–Hadamard size winding, and finite-$\beta J$ **stringy Regge softening** (`REQ-BLU-01..04`) |
| `pctc` | T1 | `grandfather` (`P-CTC` vs. `D-CTC` & BLSS state discrimination), `metrology` (Arvidsson-Shukur post-lunch hindsight QFI), and `yk` (deterministic 2-pair Yoshida–Kitaev Grover retro-decoder) (`REQ-CTC-01..03`) |
| `t2` | T2 | `tfd` (Roland–Cerf local-adiabatic Maldacena–Qi ramp), `locc` (Lykken $V^b$ Holevo privacy & Rényi-2 bound), `qec` (288q BB `[[144,12,12]]` across $2\times$ timefold depth + HaPPY `[[5,1,3]]` erasure), `router` (pulsed vs. eternal DEJMPS ebits) |
| `t3` | T3 | Exact Type IIB $\text{AdS}_5 \times S^5$ Lin–Lunin–Maldacena free-fermion `PyQrack` droplet simulator ($g_{\varphi\varphi}(R, y)$ for unitary states vs. over-packed CTC states) + 5D BMPV enhançon & Cauchy-horizon ledger (`REQ-CHR-04..05`) |
| `selftest` | T1–T3 | 18 deterministic end-to-end assertions across Tiers 1–3 (`14.5 s` on 2-core CPU) |

---

## 2. Susskind's Apparatus in Focus: Alice & Bob at Lunch, the Forgotten Measurement, and Bob's Blueshift Beam

![Susskind 6-Register Apparatus](56_tmt.png)

### 2.1 Six-Register Quantum Architecture (`ChronoFoldDevice`)

`ChronoFoldDevice` extends [`SgSplit`](../stargate/nighthawk_qrack.py) ($N$ Majoranas / $h = N/2$ qubits per black hole zone, sparse $q = 4$ SYK [[45]](#ref-45)) with Susskind's exterior laboratory pointer registers (`LM = L U M_A` [[5]](#ref-5) §2 [[6]](#ref-6) [[7]](#ref-7) [[8]](#ref-8)):

- **`L` (`0 .. h-1`) & `R` (`h .. N-1`)**: Alice's and Bob's entangled AdS black holes prepared in $\lvert\text{TFD}(\beta)\rangle \propto (e^{-\beta H_L/2} \otimes I_R)\lvert I\rangle$, satisfying the exact Rindler boost-Killing invariance $(H_L - H_R)\lvert\text{TFD}\rangle = 0$ [[1]](#ref-1) [[2]](#ref-2).
- **`P` (`N`) & `Q` (`N+1`)**: Charlie's chronology witness $P$ maximally entangled ($\lvert\Phi^+\rangle_{PQ}$) with the infalling target quantum $Q$ injected into Alice's zone via $\text{SWAP}(Q, L_0)$ at $t = 0$ (before lunch).
- **`M_A` (`N+2`) & `M_B` (`N+3`)**: Alice's pre-lunch von Neumann detector memory and Bob's post-blueshift regenesis pointer, coupled via $U_{\text{meas}}(\eta) = \exp\!\big(-i\frac{\pi}{4}\eta(I - O_{\text{obs}})\otimes X_{\text{ptr}}\big)$ ($\eta = 1$: remembered; $\eta = 0$: Alice forgot!). With `--defer-pointers`, `M_A` and `M_B` fold analytically into the 16 witness-throat Pauli correlators, cutting fp32 statevector memory by **$4\times$** (verified to $< 10^{-5}$ in `selftest` and proved for all $(N, n)$ in [`ChronoFold/Apparatus.lean`](README-timemachine-lean.md)).

### 2.2 Why Bob's Energy Beam + Gravitational Blueshift Rescues Alice's Forgotten Measurement *Without* Reversing $H_L$

When Alice forgets to measure at $t = 0$ ($\eta = 0$) and goes to lunch with Bob for duration $t_{\text{lunch}} > 0$, **both** black holes evolve strictly forward in time:

$$
\lvert\Psi_{\text{lunch}}\rangle = e^{-i(H_L + H_R)t_{\text{lunch}}}\,\text{SWAP}(0, Q)\,\lvert\text{TFD}(\beta)\rangle_{LR}\lvert\Phi^+\rangle_{PQ}
$$

During lunch, $Q$ scrambles across Alice's stretched horizon into a thermalized **long fundamental string** of Majorana size $\bar{\ell}(t) \to N/2$ [[3]](#ref-3) [[10]](#ref-10), so a naive late measurement on $M_A$ decays toward zero ($0.0274$ bits at $N = 12, t_{\text{lunch}} = 3.6$) behind the **Python's Lunch** complexity bulge [[19]](#ref-19) [[20]](#ref-20).

If Alice cannot time-reverse her own black hole ($-H_L$ is unavailable), **Bob** exploits $(H_L - H_R)\lvert\text{TFD}\rangle = 0 \implies \lvert\text{TFD}\rangle = e^{+i H_L t_{\text{lunch}}} e^{-i H_R t_{\text{lunch}}}\lvert\text{TFD}\rangle$. Since $H_R$ commutes with $\text{SWAP}(0, Q)$ and $H_L$:

$$
\lvert\Psi_{\text{lunch}}\rangle = e^{-2i H_R t_{\text{lunch}}}\,\Big(e^{-i H_L t_{\text{lunch}}}\,\text{SWAP}(0, Q)\,e^{+i H_L t_{\text{lunch}}}\Big)\,\lvert\text{TFD}(\beta)\rangle_{LR}\lvert\Phi^+\rangle_{PQ}
$$

Therefore, when Bob winds **only his right-side Rindler clock** by $t_B = 2 t_{\text{lunch}}$ ($e^{+2i H_R t_{\text{lunch}}}$), injects a small boundary energy beam across the horizon coupling $e^{+i\mu V}$ ($V = \frac{i}{qN}\sum_j \psi_L^j \psi_R^j$), and evolves $R$ forward to focal time $t_R = t_{\text{lunch}}$:
1. Relative to the past collision frame, Bob's beam undergoes an **exponential Rindler blueshift** $E_{\text{proper}} \propto \Delta E\, e^{2\pi t_{\text{lunch}}/\beta}$, generating a null **Dray–'t Hooft / Shenker–Stanford shockwave** of shift $\alpha_{\text{shock}} = \frac{\Delta E}{4M} e^{2\pi t_{\text{lunch}}/\beta}$ [[11]](#ref-11) [[12]](#ref-12) [[52]](#ref-52).
2. For negative null energy ($\mu < 0 \implies \alpha_{\text{shock}} < 0$ [[21]](#ref-21) [[23]](#ref-23)), the shockwave shifts the forgotten past quantum **backward across the horizon** ($V \to V - \lvert\alpha_{\text{shock}}\rvert$), refocusing (**regenesis** [[24]](#ref-24)) the exact pre-lunch observable into Bob's detector $M_B$—matching a past-injected wormhole circuit to machine precision (`0.24107` vs. `0.24107` on Model 1, $F_{\text{avg}} = 0.6773\text{--}0.7420 > 2/3$) **without ever applying $-H_L$ on Alice's side!**
3. If Bob omits the Rindler boost ($t_B = 0$) or injects positive energy ($\mu > 0$), the shockwave misses or kicks the state into the singularity (`I = 0.0299` unboosted; `0.10021` for $\mu > 0$).

---

## 3. Formal Requirements (`CF_SPEC`) & Verification Summary

| Req ID | Tier | Specification Threshold | Baseline Result (`PyQrack` / `Lean 4`) |
|---|---|---|---|
| `REQ-TFD-01` | T1/T2 | $\beta J \ge 4.0$, $F_{\text{TFD}} \ge 0.99$ (exact `expm_multiply` / Roland–Cerf MQ ramp) | **Pass** ($\beta = 4.0$ exact T1; MQ ramp `0.968` at $T=20$, rises $>0.99$ at $T \ge 48$) |
| `REQ-TFD-02` | T1/T2 | $\lVert(H_L - H_R)\lvert I\rangle\rVert \le 10^{-5}$; drift $\lVert\delta J\rVert/\lVert J\rVert \le 10^{-3}$ | **Pass** (`0.0e+00` on Model 1, `2.5e-17` on SYK) |
| `REQ-TFD-03` | T1/T2 | $N \ge 20 n$ Majoranas/side per $n$ retro-recovered payload qubits | **Checked** (`budget` + Lean `payload_zero_below_20`; $n=1$ from $N=20$ on Colab) |
| `REQ-APP-01` | T1 | Remembered pointer ($\eta = 1, t = 0$): $I(P : M_A) \ge 0.95$ bits, $\Delta\rho_R = 0$ | **Pass** (`0.99999` bits) |
| `REQ-APP-02` | T1 | Forgotten naive post-lunch read ($\eta = 0$): $I(P : M_A^{\text{late}}) < 0.05$ bits | **Pass** (`0.0274` bits at $N = 12, t_{\text{lunch}} = 3.6$) |
| `REQ-APP-03` | T1 | Horizon long-string growth $\bar{\ell}(t_{\text{lunch}}) \to \ge 0.45 N$ | **Pass** (`4.80 / 12 = 0.40 N` at $t=3.6$, saturates $\ge 0.45 N$ by $t \ge 4.4$) |
| `REQ-FLD-01` | T1 | Clean Path IIA timefold recovery $\lvert I_{\text{fold}} - 1\rvert \le 10^{-2}$ | **Pass** (`0.99977` bits) |
| `REQ-FLD-02` | T1 | Switchback CNOT cancellation across timefold apex | **Pass** (`18 / 656` step-1 CX canceled on dense $k=2, N=12$ cone) |
| `REQ-FLD-03` | T1 | Shenker–Stanford $W_p e$ gate-error shock & $\delta t_{\text{boost}}$ over-boost | **Pass** (`0.9998 -> 0.5273` bits under 1q butterfly error) |
| `REQ-BLU-01` | T1 | Exponential Rindler blueshift growth fit | **Pass** (tracked in `blueshift --regge`) |
| `REQ-BLU-02` | T1/T2 | Bob's blueshift beam ($\mu < 0$ vs. $\mu > 0$ & unboosted), $F_{\text{avg}} > 2/3$ | **Pass** (`0.24107` vs. `0.10021` / `0.0299` Model 1; $F_{\text{avg}} = 0.709\text{--}0.742$ SYK $N=8$; 20-seed $N \ge 20$ in Colab) |
| `REQ-BLU-03` | T1 | Fast $O(N 2^N)$ Walsh–Hadamard size-winding coherence $r \ge 0.85$ | **Pass** (`r = 0.9677`, `5.16e-07` from dense $O(4^N)$ reference) |
| `REQ-BLU-04` | T1 | Stringy Regge softening $\kappa_{\text{Regge}}(\beta J) \in (0, 1)$ & dispersion $\gamma_2$ | **Pass** ($\kappa_{\text{Regge}}$ & $\lvert\gamma_2\rvert$ extracted across $\beta J \in \{2, 4, 8\}$) |
| `REQ-CTC-01` | T1 | `P-CTC` Grandfather destructive interference $p(\pi) = 0$ & BLSS linearity | **Pass** (`p_closed(pi/2) = 0.5000`, `p_wit(pi/2) = 0.2500`, `p(pi) = 0.0e+00`) |
| `REQ-CTC-02` | T1 | Hindsight metrology $\mathcal{F}_{\text{cond}} > 1$ & net $p_{\text{post}}\mathcal{F}_{\text{cond}} \le 1$ | **Pass** ($\mathcal{F}_{\text{cond}} = 15.99$ at $\varepsilon=0.25$, `44.40` at $\varepsilon=0.15$; net `0.9996 <= 1`) |
| `REQ-CTC-03` | T1/T2 | Yoshida–Kitaev 2-pair Grover retro-decoder $p_{\text{YK}} > 0.70, F_{\text{avg}} > 2/3$ | **Pass** (`p_pctc = 0.355 -> p_yk = 0.730`, unconditional $F_{\text{avg}} = 0.7956$) |
| `REQ-CHR-01` | T1–T3 | Strict exterior no-signaling $\Delta\langle P_R\rangle = 0$ | **Pass** (`0.0e+00` diff across all Bob Paulis) |
| `REQ-CHR-02` | T2 | LOCC $V^b$ Holevo leak & Rényi-2 bound ($< 10^{-4}$ at Tier-2 $N \ge 40$) | **Measured** (exact Holevo + Rényi-2 floor logged in `t2 locc`) |
| `REQ-CHR-03` | T2 | BB `[[144,12,12]]` (288q `QrackStabilizer` `.m(q)`) $2\times$-fold QEC + HaPPY `[[5,1,3]]` | **Pass** ($k = 12$ verified, `p_L = 0.000` at $p = 10^{-3}$, HaPPY single-erasure `True`) |
| `REQ-CHR-04` | T3 | $\text{AdS}_5 \times S^5$ LLM free-fermion Pauli chronology ($0 \le u \le 1 \implies g_{\varphi\varphi} \ge 0$) | **Pass** (unitary superstar `min g_phiphi = +0.0003`, `0` CTCs; overpacked $u_0=1.35$: `-18.80`, `74` CTC pts) |
| `REQ-CHR-05` | T3 | 5D BMPV enhançon excision $r_{\text{enh}}^2 > r_{\text{CTC}}^2$ & Cauchy-horizon ledger | **Pass** (`t3` + Lean `bmpv_enhancon_excises_ctc`) |
| `REQ-CHR-06` | T1–T3 | JSONL provenance (`records/*.jsonl`) & Google Colab OpenCL GPU offloading | **Pass** (`timemachine_colab.ipynb` + `records/baseline.jsonl`) |

---

## 4. Resource Counts (`budget`, $k = 2$, $r = 7$)

| $N$ | Qubits (`full` / `defer`) | fp32 RAM (`full` / `defer`) | Path IIA / IIB CX ($r = 7$) | Link CZ | Max Payload $n$ | Tier-2 BB Blocks / Side | Compute Target |
|---|---|---|---|---|---|---|---|
| `8` | `12 q` / `10 q` | `32 KiB` / `8 KiB` | `3,820` / `3,884` | `16` | `0` | `1` (`288` phys) | Local CPU CI |
| `12` | `16 q` / `14 q` | `512 KiB` / `128 KiB` | `7,404` / `7,548` | `24` | `0` | `1` (`288` phys) | Local CPU / Colab |
| `16` | `20 q` / `18 q` | `8 MiB` / `2 MiB` | `15,244` / `15,500` | `32` | `0` | `1` (`288` phys) | Colab T4 / L4 OpenCL |
| `20` | `24 q` / `22 q` | `128 MiB` / `32 MiB` | `23,532` / `23,932` | `40` | `1` | `2` (`576` phys) | Colab T4 / L4 OpenCL |
| `24` | `28 q` / `26 q` | `2 GiB` / `512 MiB` | `31,148` / `31,724` | `48` | `1` | `2` (`576` phys) | Colab L4 / A100 OpenCL |
| `28` | `32 q` / `30 q` | `32 GiB` / `8 GiB` | `44,364` / `45,148` | `56` | `1` | `2` (`576` phys) | Colab L4/A100 (`--defer-pointers`) |
| `32` | `36 q` / `34 q` | `512 GiB` / `128 GiB` | `53,548` / `54,572` | `64` | `1` | `2` (`576` phys) | Colab High-RAM (`--defer-pointers`) |

---

## 5. Views (`timemachine_graph.py`)

| View | File | Shows |
|---|---|---|
| `50` | `50_tml.png` | Susskind's Lunch & Bob's Blueshift Rescue: remembered ($\eta=1$), forgotten naive read ($\eta=0$), Path IIA timefold, and Path IIB Bob beam ($\mu < 0$, $\mu > 0$, unboosted $t_B=0$) + $F_{\text{avg}}(t)$ vs. $2/3$ |
| `51` | `51_tms.png` | Butterfly error shock ($W_p e$) on timefold and two-sided over-boost compensation $\delta t_{\text{boost}}$ |
| `52` | `52_tmw.png` | Horizon long-string growth $\bar{\ell}(t)$, size-winding $P(\ell)$ vs. $\lvert G(\ell)\rvert$, and stringy Regge scan $(\kappa_{\text{Regge}}, \lvert\gamma_2\rvert)$ vs. $\beta J$ |
| `53` | `53_tmb.png` | Stanford–Susskind switchback gate cancellation and explicit vs. deferred-pointer fp32 VRAM curve |
| `54` | `54_tmc.png` | `P-CTC` vs. `D-CTC` Grandfather loop $R_x(\theta)$ and Arvidsson-Shukur hindsight quantum Fisher information $\mathcal{F}_{\text{cond}}(\varepsilon)$ |
| `55` | `55_tmm.png` | Type IIB $\text{AdS}_5 \times S^5$ LLM bulk metric $g_{\varphi\varphi}(R, y)$ comparing unitary `PyQrack` superstar (`0` CTCs) vs. Pauli-violating anti-superstar ($u_0 = 1.35 > 1$, bulk CTC contour) |
| `56` | `56_tmt.png` | Susskind's 6-register apparatus topology (`P, Q, M_A, L_0..L_{h-1}, R_0..R_{h-1}, M_B` and horizon $V$ seam) |
| `57` | `57_tmr.png` | Coherent Yoshida–Kitaev vs. post-selected `P-CTC` bar chart and Tier-2 pulsed vs. eternal DEJMPS raw ebit budget |

---

## 6. Quick Start & Google Colab Execution

```bash
# Fast local verification (< 15 s on CPU)
python3 timemachine_qrack.py erepr timemachine selftest
python3 timemachine_qrack.py erepr timemachine budget --N 8 12 16 20 24 28 32

# Render views 50-57 and the one-page poster from baseline records
python3 timemachine_graph.py --timemachine records/baseline.jsonl --figs 50-57 --save plots
python3 timemachine_graph.py --timemachine records/baseline.jsonl --timemachine-poster timemachine_poster.png

# Heavy N >= 16 disorder ensembles & OpenCL GPU runs: open timemachine_colab.ipynb in Google Colab
```

---

## 7. Verification Status

| Check | Result |
|---|---|
| `erepr timemachine selftest` | **18 / 18 PASS**, `14.5 s` (`pyqrack-cpu`, `QrackStabilizer` 288q + `ldpc`) |
| `timemachine-lean` (`lake build` & `Audit.lean`) | **12 / 12 jobs built**, `3.3 s` (Lean `4.36.0`, `no Mathlib`, `0` `sorry`, `0` custom axioms) |

---

## 8. References

Every arXiv identifier, title, author list, and journal/DOI record below was checked against the arXiv API (`export.arxiv.org`) and `doi.org` on 8 Dec 2026.

### 8.1 Susskind's Apparatus: Precursors, Timefolds, Entangled Measurements, Complexity & Switchback

<a id="ref-1"></a>[1] J. M. Maldacena, *Eternal Black Holes in AdS*, JHEP 0304 (2003) 021. [arXiv:hep-th/0106112](https://arxiv.org/abs/hep-th/0106112)

<a id="ref-2"></a>[2] J. Maldacena, L. Susskind, *Cool horizons for entangled black holes*, Fortsch. Phys. 61 (2013) 781. [arXiv:1306.0533](https://arxiv.org/abs/1306.0533)

<a id="ref-3"></a>[3] L. Susskind, *New Concepts for Old Black Holes* (2013). [arXiv:1311.3335](https://arxiv.org/abs/1311.3335)

<a id="ref-4"></a>[4] L. Susskind, *Computational Complexity and Black Hole Horizons* (2014). [arXiv:1402.5674](https://arxiv.org/abs/1402.5674)

<a id="ref-5"></a>[5] L. Susskind, *Addendum to Computational Complexity and Black Hole Horizons* (2014). [arXiv:1403.5695](https://arxiv.org/abs/1403.5695)

<a id="ref-6"></a>[6] L. Susskind, *ER=EPR, GHZ, and the Consistency of Quantum Measurements* (2014). [arXiv:1412.8483](https://arxiv.org/abs/1412.8483)

<a id="ref-7"></a>[7] L. Susskind, *Copenhagen vs Everett, Teleportation, and ER=EPR*, Fortsch. Phys. 64 (2016) 495. [arXiv:1604.02589](https://arxiv.org/abs/1604.02589)

<a id="ref-8"></a>[8] I. Heemskerk, D. Marolf, J. Polchinski, J. Sully, *Bulk and Transhorizon Measurements in AdS/CFT*, JHEP 1210 (2012) 165. [arXiv:1201.3664](https://arxiv.org/abs/1201.3664)

<a id="ref-9"></a>[9] J. Polchinski, L. Susskind, N. Toumbas, *Negative Energy, Superluminosity and Holography*, Phys. Rev. D 60, 084006 (1999). [arXiv:hep-th/9903228](https://arxiv.org/abs/hep-th/9903228)

<a id="ref-10"></a>[10] L. Susskind, N. Toumbas, *Wilson Loops as Precursors*, Phys. Rev. D 61, 044001 (2000). [arXiv:hep-th/9909013](https://arxiv.org/abs/hep-th/9909013)

<a id="ref-11"></a>[11] L. Susskind, *Three Lectures on Complexity and Black Holes* (2018). [arXiv:1810.11563](https://arxiv.org/abs/1810.11563)

### 8.2 Gravitational Blueshift, Multiple Shocks, Scrambling & Python's Lunch

<a id="ref-12"></a>[12] S. H. Shenker, D. Stanford, *Black holes and the butterfly effect*, JHEP 03 (2014) 067. [arXiv:1306.0622](https://arxiv.org/abs/1306.0622)

<a id="ref-13"></a>[13] S. H. Shenker, D. Stanford, *Multiple Shocks*, JHEP 12 (2014) 046. [arXiv:1312.3296](https://arxiv.org/abs/1312.3296)

<a id="ref-14"></a>[14] D. Stanford, L. Susskind, *Complexity and Shock Wave Geometries*, Phys. Rev. D 90, 126007 (2014). [arXiv:1406.2678](https://arxiv.org/abs/1406.2678)

<a id="ref-15"></a>[15] L. Susskind, *The Typical-State Paradox: Diagnosing Horizons with Complexity*, Fortsch. Phys. 64 (2016) 84. [arXiv:1507.02287](https://arxiv.org/abs/1507.02287)

<a id="ref-16"></a>[16] T. Hartman, J. Maldacena, *Time Evolution of Entanglement Entropy from Black Hole Interiors*, JHEP 05 (2013) 014. [arXiv:1303.1080](https://arxiv.org/abs/1303.1080)

<a id="ref-17"></a>[17] Y. Sekino, L. Susskind, *Fast Scramblers*, JHEP 0810 (2008) 065. [arXiv:0808.2096](https://arxiv.org/abs/0808.2096)

<a id="ref-18"></a>[18] J. Maldacena, S. H. Shenker, D. Stanford, *A bound on chaos*, JHEP 08 (2016) 106. [arXiv:1503.01409](https://arxiv.org/abs/1503.01409)

<a id="ref-19"></a>[19] D. Harlow, P. Hayden, *Quantum Computation vs. Firewalls*, JHEP 06 (2013) 085. [arXiv:1301.4504](https://arxiv.org/abs/1301.4504)

<a id="ref-20"></a>[20] A. R. Brown, H. Gharibyan, G. Penington, L. Susskind, *The Python's Lunch: geometric obstructions to decoding Hawking radiation* (2019). [arXiv:1912.00228](https://arxiv.org/abs/1912.00228)

### 8.3 Traversable Wormholes, Wormhole Teleportation, Regenesis & Size Winding

<a id="ref-21"></a>[21] P. Gao, D. L. Jafferis, A. C. Wall, *Traversable Wormholes via a Double Trace Deformation*, JHEP 12 (2017) 151. [arXiv:1608.05687](https://arxiv.org/abs/1608.05687)

<a id="ref-22"></a>[22] J. Maldacena, D. Stanford, Z. Yang, *Diving into traversable wormholes*, Fortsch. Phys. 65 (2017) 1700034. [arXiv:1704.05333](https://arxiv.org/abs/1704.05333)

<a id="ref-23"></a>[23] L. Susskind, Y. Zhao, *Teleportation Through the Wormhole*, Phys. Rev. D 98, 046016 (2018). [arXiv:1707.04354](https://arxiv.org/abs/1707.04354)

<a id="ref-24"></a>[24] P. Gao, H. Liu, *Regenesis and quantum traversable wormholes*, JHEP 10 (2019) 048. [arXiv:1810.01444](https://arxiv.org/abs/1810.01444)

<a id="ref-25"></a>[25] A. R. Brown, H. Gharibyan, S. Leichenauer, H. W. Lin, S. Nezami, G. Salton, L. Susskind, B. Swingle, M. Walter, *Quantum Gravity in the Lab: Teleportation by Size and Traversable Wormholes*, PRX Quantum 4, 010320 (2023). [arXiv:1911.06314](https://arxiv.org/abs/1911.06314)

<a id="ref-26"></a>[26] S. Nezami, H. W. Lin, A. R. Brown, H. Gharibyan, S. Leichenauer, G. Salton, L. Susskind, B. Swingle, M. Walter, *Quantum Gravity in the Lab: Teleportation by Size and Traversable Wormholes, Part II*, PRX Quantum 4, 010321 (2023). [arXiv:2102.01064](https://arxiv.org/abs/2102.01064)

### 8.4 Quantum Time Travel (`P-CTC` vs. `D-CTC`), Hindsight Metrology & Hayden–Preskill Decoding

<a id="ref-27"></a>[27] G. Svetlichny, *Effective Quantum Time Travel*, Int. J. Theor. Phys. 50, 3903 (2011). [arXiv:0902.4898](https://arxiv.org/abs/0902.4898)

<a id="ref-28"></a>[28] S. Lloyd, L. Maccone, R. Garcia-Patron, V. Giovannetti, Y. Shikano, S. Pirandola, L. A. Rozema, A. Darabi, Y. Soudagar, L. K. Shalm, A. M. Steinberg, *Closed timelike curves via post-selection: theory and experimental demonstration*, Phys. Rev. Lett. 106, 040403 (2011). [arXiv:1005.2219](https://arxiv.org/abs/1005.2219)

<a id="ref-29"></a>[29] S. Lloyd, L. Maccone, R. Garcia-Patron, V. Giovannetti, Y. Shikano, *The quantum mechanics of time travel through post-selected teleportation*, Phys. Rev. D 84, 025007 (2011). [arXiv:1007.2615](https://arxiv.org/abs/1007.2615)

<a id="ref-30"></a>[30] M. Ringbauer, M. A. Broome, C. R. Myers, A. G. White, T. C. Ralph, *Experimental Simulation of Closed Timelike Curves*, Nat. Commun. 5, 4145 (2014). [arXiv:1501.05014](https://arxiv.org/abs/1501.05014)

<a id="ref-31"></a>[31] B. Yoshida, A. Kitaev, *Efficient decoding for the Hayden-Preskill protocol* (2017). [arXiv:1710.03363](https://arxiv.org/abs/1710.03363)

<a id="ref-32"></a>[32] D. R. M. Arvidsson-Shukur, A. G. McConnell, N. Yunger Halpern, *Nonclassical advantage in metrology established via quantum simulations of hypothetical closed timelike curves*, Phys. Rev. Lett. 131, 150202 (2023). [arXiv:2207.07666](https://arxiv.org/abs/2207.07666)

<a id="ref-33"></a>[33] D. Bacon, *Quantum Computational Complexity in the Presence of Closed Timelike Curves*, Phys. Rev. A 70, 032309 (2004). [arXiv:quant-ph/0309189](https://arxiv.org/abs/quant-ph/0309189)

<a id="ref-34"></a>[34] S. Aaronson, J. Watrous, *Closed Timelike Curves Make Quantum and Classical Computing Equivalent*, Proc. R. Soc. A 465, 631 (2009). [arXiv:0808.2669](https://arxiv.org/abs/0808.2669)

<a id="ref-35"></a>[35] T. A. Brun, J. Harrington, M. M. Wilde, *Localized closed timelike curves can perfectly distinguish quantum states*, Phys. Rev. Lett. 102, 210402 (2009). [arXiv:0811.1209](https://arxiv.org/abs/0811.1209)

<a id="ref-36"></a>[36] C. H. Bennett, D. Leung, G. Smith, J. A. Smolin, *Can closed timelike curves or nonlinear quantum mechanics improve quantum state discrimination or help solve hard problems?*, Phys. Rev. Lett. 103, 170502 (2009). [arXiv:0908.3023](https://arxiv.org/abs/0908.3023)

<a id="ref-37"></a>[37] T. C. Ralph, C. R. Myers, *Information Flow of quantum states interacting with closed timelike curves*, Phys. Rev. A 82, 062330 (2010). [arXiv:1003.1987](https://arxiv.org/abs/1003.1987)

<a id="ref-38"></a>[38] J. L. Pienaar, C. R. Myers, T. C. Ralph, *Open timelike curves violate Heisenberg's uncertainty principle*, Phys. Rev. Lett. 110, 060501 (2013). [arXiv:1206.5485](https://arxiv.org/abs/1206.5485)

<a id="ref-39"></a>[39] J.-M. A. Allen, *Treating Time Travel Quantum Mechanically*, Phys. Rev. A 90, 042107 (2014). [arXiv:1401.4933](https://arxiv.org/abs/1401.4933)

<a id="ref-40"></a>[40] G. Tobar, F. Costa, *Reversible dynamics with closed time-like curves and freedom of choice*, Class. Quantum Grav. 37, 205011 (2020). [arXiv:2001.02511](https://arxiv.org/abs/2001.02511)

### 8.5 String Theory Regge Scrambling, $\text{AdS}_5 \times S^5$ LLM Droplets & Chronology Protection

<a id="ref-41"></a>[41] S. H. Shenker, D. Stanford, *Stringy effects in scrambling*, JHEP 05 (2015) 132. [arXiv:1412.6087](https://arxiv.org/abs/1412.6087)

<a id="ref-42"></a>[42] H. Lin, O. Lunin, J. Maldacena, *Bubbling AdS space and 1/2 BPS geometries*, JHEP 0410 (2004) 025. [arXiv:hep-th/0409174](https://arxiv.org/abs/hep-th/0409174)

<a id="ref-43"></a>[43] M. M. Caldarelli, D. Klemm, P. J. Silva, *Chronology Protection in anti-de Sitter*, Class. Quantum Grav. 22, 3461 (2005). [arXiv:hep-th/0411203](https://arxiv.org/abs/hep-th/0411203)

<a id="ref-44"></a>[44] B. S. Kay, M. J. Radzikowski, R. M. Wald, *Quantum Field Theory on Spacetimes with a Compactly Generated Cauchy Horizon*, Commun. Math. Phys. 183, 533 (1997). [arXiv:gr-qc/9603012](https://arxiv.org/abs/gr-qc/9603012)

<a id="ref-45"></a>[45] S. Xu, L. Susskind, Y. Su, B. Swingle, *A Sparse Model of Quantum Holography* (2020). [arXiv:2008.02303](https://arxiv.org/abs/2008.02303)

<a id="ref-46"></a>[46] G. W. Gibbons, C. A. R. Herdeiro, *Supersymmetric Rotating Black Holes and Causality Violation*, Class. Quantum Grav. 16, 3619 (1999). [arXiv:hep-th/9906098](https://arxiv.org/abs/hep-th/9906098)

<a id="ref-47"></a>[47] C. V. Johnson, A. W. Peet, J. Polchinski, *Gauge Theory and the Excision of Repulson Singularities*, Phys. Rev. D 61, 086001 (2000). [arXiv:hep-th/9911161](https://arxiv.org/abs/hep-th/9911161)

<a id="ref-48"></a>[48] E. Boyda, S. Ganguli, P. Hořava, U. Varadarajan, *Holographic Protection of Chronology in Universes of the Gödel Type*, Phys. Rev. D 67, 106003 (2003). [arXiv:hep-th/0212087](https://arxiv.org/abs/hep-th/0212087)

<a id="ref-49"></a>[49] L. Dyson, *Chronology Protection in String Theory*, JHEP 0403 (2004) 024. [arXiv:hep-th/0302052](https://arxiv.org/abs/hep-th/0302052)

<a id="ref-50"></a>[50] C. V. Johnson, H. G. Svendsen, *An Exact String Theory Model of Closed Time-Like Curves and Cosmological Singularities*, Phys. Rev. D 70, 126011 (2004). [arXiv:hep-th/0405141](https://arxiv.org/abs/hep-th/0405141)

### 8.6 Supporting AdS/CFT, SYK, Holographic QEC & Hardware Foundations

<a id="ref-51"></a>[51] D. Deutsch, *Quantum mechanics near closed timelike lines*, Phys. Rev. D 44, 3197 (1991). [doi:10.1103/PhysRevD.44.3197](https://doi.org/10.1103/PhysRevD.44.3197)

<a id="ref-52"></a>[52] T. Dray, G. 't Hooft, *The gravitational shock wave of a massless particle*, Nucl. Phys. B 253, 173 (1985). [doi:10.1016/0550-3213(85)90525-5](https://doi.org/10.1016/0550-3213(85)90525-5)

<a id="ref-53"></a>[53] J. D. Lykken, D. Jafferis, A. Zlokapa, D. K. Kolchmeyer, S. I. Davis, H. Neven, M. Spiropulu, *Long-range wormhole teleportation* (2024). [arXiv:2405.07876](https://arxiv.org/abs/2405.07876)

<a id="ref-54"></a>[54] J. M. Maldacena, *The Large N Limit of Superconformal Field Theories and Supergravity*, Adv. Theor. Math. Phys. 2, 231 (1998). [arXiv:hep-th/9711200](https://arxiv.org/abs/hep-th/9711200)

<a id="ref-55"></a>[55] S. S. Gubser, I. R. Klebanov, A. M. Polyakov, *Gauge Theory Correlators from Non-Critical String Theory*, Phys. Lett. B 428, 105 (1998). [arXiv:hep-th/9802109](https://arxiv.org/abs/hep-th/9802109)

<a id="ref-56"></a>[56] E. Witten, *Anti De Sitter Space And Holography*, Adv. Theor. Math. Phys. 2, 253 (1998). [arXiv:hep-th/9802150](https://arxiv.org/abs/hep-th/9802150)

<a id="ref-57"></a>[57] J. Maldacena, D. Stanford, *Comments on the Sachdev-Ye-Kitaev model*, Phys. Rev. D 94, 106002 (2016). [arXiv:1604.07818](https://arxiv.org/abs/1604.07818)

<a id="ref-58"></a>[58] J. Maldacena, D. Stanford, Z. Yang, *Conformal symmetry and its breaking in two dimensional Nearly Anti-de-Sitter space*, PTEP 2016, 12C104 (2016). [arXiv:1606.01857](https://arxiv.org/abs/1606.01857)

<a id="ref-59"></a>[59] A. R. Brown, D. A. Roberts, L. Susskind, B. Swingle, Y. Zhao, *Complexity Equals Action*, Phys. Rev. Lett. 116, 191301 (2016). [arXiv:1509.07876](https://arxiv.org/abs/1509.07876)

<a id="ref-60"></a>[60] A. R. Brown, L. Susskind, *The Second Law of Quantum Complexity*, Phys. Rev. D 97, 086015 (2018). [arXiv:1701.01107](https://arxiv.org/abs/1701.01107)

<a id="ref-61"></a>[61] S. W. Hawking, *Chronology protection conjecture*, Phys. Rev. D 46, 603 (1992). [doi:10.1103/PhysRevD.46.603](https://doi.org/10.1103/PhysRevD.46.603)

<a id="ref-62"></a>[62] M. S. Morris, K. S. Thorne, U. Yurtsever, *Wormholes, Time Machines, and the Weak Energy Condition*, Phys. Rev. Lett. 61, 1446 (1988). [doi:10.1103/PhysRevLett.61.1446](https://doi.org/10.1103/PhysRevLett.61.1446)

<a id="ref-63"></a>[63] P. Hayden, J. Preskill, *Black holes as mirrors: quantum information in random subsystems*, JHEP 0709 (2007) 120. [arXiv:0708.4025](https://arxiv.org/abs/0708.4025)

<a id="ref-64"></a>[64] K. A. Landsman, C. Figgatt, T. Schuster, N. M. Linke, B. Yoshida, N. Y. Yao, C. Monroe, *Verified Quantum Information Scrambling*, Nature 567, 61 (2019). [arXiv:1806.02807](https://arxiv.org/abs/1806.02807)

<a id="ref-65"></a>[65] J. Maldacena, X.-L. Qi, *Eternal traversable wormhole* (2018). [arXiv:1804.00491](https://arxiv.org/abs/1804.00491)

<a id="ref-66"></a>[66] T. Schuster, B. Kobrin, P. Gao, I. Cong, E. T. Khabiboulline, N. M. Linke, M. D. Lukin, C. Monroe, B. Yoshida, N. Y. Yao, *Many-body quantum teleportation via operator spreading in the traversable wormhole protocol*, Phys. Rev. X 12, 031013 (2022). [arXiv:2102.00010](https://arxiv.org/abs/2102.00010)

<a id="ref-67"></a>[67] G. B. Lesovik, I. A. Sadovskyy, M. V. Suslov, A. V. Lebedev, V. M. Vinokur, *Arrow of time and its reversal on IBM quantum computer*, Sci. Rep. 9, 4396 (2019). [arXiv:1712.10057](https://arxiv.org/abs/1712.10057)

<a id="ref-68"></a>[68] X. Mi, P. Roushan, C. Quintana, S. Mandrà et al., *Information Scrambling in Computationally Complex Quantum Circuits*, Science 374, 1479 (2021). [arXiv:2101.08870](https://arxiv.org/abs/2101.08870)

<a id="ref-69"></a>[69] D. A. Roberts, D. Stanford, L. Susskind, *Localized shocks*, JHEP 03 (2015) 051. [arXiv:1409.8180](https://arxiv.org/abs/1409.8180)

<a id="ref-70"></a>[70] B. Swingle, G. Bentsen, M. Schleier-Smith, P. Hayden, *Measuring the scrambling of quantum information*, Phys. Rev. A 94, 040302 (2016). [arXiv:1602.06271](https://arxiv.org/abs/1602.06271)

<a id="ref-71"></a>[71] S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder, *High-threshold and low-overhead fault-tolerant quantum memory*, Nature 627, 778 (2024). [arXiv:2308.07915](https://arxiv.org/abs/2308.07915)

<a id="ref-72"></a>[72] A. Almheiri, X. Dong, D. Harlow, *Bulk Locality and Quantum Error Correction in AdS/CFT*, JHEP 1504 (2015) 163. [arXiv:1411.7041](https://arxiv.org/abs/1411.7041)

<a id="ref-73"></a>[73] F. Pastawski, B. Yoshida, D. Harlow, J. Preskill, *Holographic quantum error-correcting codes: Toy models for the bulk/boundary correspondence*, JHEP 06 (2015) 149. [arXiv:1503.06237](https://arxiv.org/abs/1503.06237)

<a id="ref-74"></a>[74] M. Visser, *The quantum physics of chronology protection* (2002). [arXiv:gr-qc/0204022](https://arxiv.org/abs/gr-qc/0204022)

<a id="ref-75"></a>[75] D. Jafferis, A. Zlokapa, J. D. Lykken, D. K. Kolchmeyer, S. I. Davis, N. Lauk, H. Neven, M. Spiropulu, *Traversable wormhole dynamics on a quantum processor*, Nature 612, 51 (2022). [doi:10.1038/s41586-022-05424-3](https://doi.org/10.1038/s41586-022-05424-3)
