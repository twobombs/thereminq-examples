# Review: ER-GATE Tier 2 & Tier 3 Requirements Research and Codebase Mapping [Gemini 4 Carbon]

**Reviewed by:** Aryan Blaauw `[Gemini 4 Carbon]` · Nov 29, 2026

**Scope reviewed**
- Research report: [`ER-GATE Tiers 2 and 3 requirements research on PyQrack and ThereminQ.pdf`](ER-GATE%20Tiers%202%20and%203%20requirements%20research%20on%20PyQrack%20and%20ThereminQ.pdf) (commit `e0a4dc5`, Nov 29, 2026)
- Stargate documentation: [`README.md`](README.md), [`README-freeprob.md`](README-freeprob.md), [`README-stargate-lean.md`](README-stargate-lean.md)
- Engine, viewer & formal proofs: [`nighthawk_qrack.py`](nighthawk_qrack.py), [`nighthawk-stargate-qrack.py`](nighthawk-stargate-qrack.py), [`nighthawk_graph.py`](nighthawk_graph.py), [`stargate-lean.zip`](stargate-lean.zip)
- Cross-referenced modules: [`stellarator.py`](../../announced/stellarator/stellarator.py), [`nighthawk_ghz.py`](../../released/nighthawk/ghz-nighthawk/nighthawk_ghz.py), [`dcs_post_select_paralel.py`](../../released/nighthawk/bro-nighthawk/dcs_post_select_paralel.py), [`applications/ising/README.md`](../../../applications/ising/README.md)

---

## 1. Executive Assessment

The research report's core architectural thesis—separating **Tier 2** into three orthogonal simulation layers already present in `thereminq-examples` (exact throat physics at $N \le 24\text{--}32$ via [`sg_sim`](nighthawk_qrack.py#L19137-L19149), Clifford code-level QEC on `QrackStabilizer` + `ldpc` BP-OSD product-sum folded into a logical depolarizing rate, and inter-site routing via [`HBridge`](nighthawk_qrack.py#L7184-L7565) / [`Loom`](nighthawk_qrack.py#L15344) + [`dejmps_link_budget`](../../announced/stellarator/stellarator.py#L7286-L7327)), and treating **Tier 3** strictly as checked analytical bounds (`stargate-lean` + JSONL budget) plus a 2D CFT Casimir proxy—is physically rigorous and well-aligned with the repository.

At the code level, [`nighthawk_qrack.py`](nighthawk_qrack.py#L19696-L19741) currently implements **Tier 1** (`erepr stargate`: `budget`, `run`, `otoc`, `selftest`) and **free probability** (`erepr stargate fp`), while [`README.md`](README.md#L35) still marks Tiers 2 and 3 as unmodelled and the probe scripts (`t2_probes.py`, `mq_adiabatic.py`, `stargate_nullcone.py`) remain uncommitted session files. Cross-checking the proposed 6-step `t2`/`t3` implementation plan against the actual implementations in [`nighthawk_qrack.py`](nighthawk_qrack.py) and sibling folders surfaced **10 concrete findings** (4 implementation blockers, 4 mathematical/sizing refinements, and 2 repository sync issues) summarized below.

```mermaid
flowchart TB
    subgraph T2["Tier 2: Three-Layer Virtual Architecture"]
        L1["Layer 1: Throat Physics (Exact, N <= 32)<br/>sg_sim (no QTN), SgSplit, SgDevice<br/>CPL-01..04, HAM-04, ENT-01, VER-02/03/05"]
        L2["Layer 2: Code-Level QEC (Clifford, 288-576q)<br/>QrackStabilizer per block + ldpc BP-OSD (product-sum)<br/>QEC-02 BB [[144,12,12]], QEC-03 HaPPY [[5,1,3]]"]
        L3["Layer 3: Inter-Site Router & Large-N Proxy<br/>HBridge / QrackBridge (max_bonds) + Loom + Router<br/>stellarator dejmps_link_budget<br/>ENT-03, ENT-04, QEC-01, VER-04 (N >= 40 approx)"]
        L2 -->|"logical error rate p_L & latency param"| L3
        L1 -->|"adiabatic MQ TFD circuit & LOCC protocol"| L3
    end
    subgraph T3["Tier 3: 4D Aperture Bounds & CFT Proxy"]
        B3["Analytical & Kernel-Checked Bounds<br/>erepr stargate t3 budget + Stargate/Tier3.lean<br/>Maldacena-Milekhin 2020 & MMP 2018"]
        C3["2D CFT Casimir Proxy<br/>Critical TFIM Ring (even Z2 parity / NS fermions)<br/>c = 1/2, E_0(L) = e L - pi c v / (6 L)"]
    end
    B3 -.->|"small RS wormhole (r_e ~ R_5) throughput c_2 / l"| L3
```

### Summary of Review Findings

| # | Severity | Area | Finding | Impact on `t2` / `t3` Plan |
|---|---|---|---|---|
| **F1** | **Blocker** | `VER-04`, Step 5 (`t2 router`) | [`_hb_patch_server`](nighthawk_qrack.py#L6740) builds `QrackSimulator` **with** `QTensorNetwork` enabled and ignores `noise`; [`HBridge`](nighthawk_qrack.py#L7184-L7565) lacks `pauli_expectation`, `exp`, `in_ket`, `m`, and [`HBridge.out_ket`](nighthawk_qrack.py#L7551-L7560) allocates a dense $2^n$ statevector ($128\text{ TiB}$ at 44 qubits). | Must switch patch servers to [`sg_sim`](nighthawk_qrack.py#L19137-L19149), add `noise` forwarding, and compute correlators via `measure_shots` or MPS transfer matrices instead of `out_ket()`. |
| **F2** | **Blocker** | `VER-03`, Step 3 (`t2 verify`) | [`string_basis`](nighthawk_qrack.py#L17179-L17189) (called by [`winding_side`](nighthawk_qrack.py#L17217-L17221)) allocates `(2^N, 2^(N/2), 2^(N/2))` `complex128` = $16 \times 4^N$ bytes ($64\text{ GiB}$ at $N=16$, $16\text{ TiB}$ at $N=20$). | Replace [`coeffs`](nighthawk_qrack.py#L17192-L17195) with an $O(N 2^N)$ fast Walsh–Hadamard / Pauli transform on $(O \otimes I)\lvert I\rangle$ ($16\text{ MiB}$ at $N=20$) before calling [`winding_metrics`](nighthawk_qrack.py#L17197-L17215). |
| **F3** | **Blocker** | `QEC-02` / `QEC-03`, Step 4 (`t2 qec`) | `QrackStabilizer.m_all()` has a known uint64 truncation bug that silently corrupts results above 64 qubits (documented in [`dcs_post_select_paralel.py`](../../released/nighthawk/bro-nighthawk/dcs_post_select_paralel.py#L18-L24)). | At 288 and 576 qubits (`[[144,12,12]]`, `[[288,12,18]]`), measure ancillas individually via `.m(q)` and use post-fork process workers. |
| **F4** | **Blocker** | `CPL-03` & `VER-04` (`SgSplit` algebra) | (a) In [`SgSplit`](nighthawk_qrack.py#L19189), `tau` carries the non-local Left parity `par_L = Z_0..Z_{h-1}`; local Right readout in LOCC mode requires a classical parity frame $s_{\text{par}} = \prod_{q < h} s_q$ ($Z_h$ flip when $s_{\text{par}} = -1$). (b) Injecting payload $m \ge 2$ on qubit $q \ge 1$ requires stripping Jordan–Wigner $Z$-tails via $\prod_{r < q} \text{CZ}(r, q)$ around `SWAP(q, Q_m)`. | Explicit classical $Z_h$ parity-frame feedback in `t2 locc`; generalized multi-payload [`message_swap`](nighthawk_qrack.py#L17819-L17828) in `SgSplit`. |
| **F5** | **Math / Spec** | Tier 2 Sizing Table (PDF p. 4) | Column 3 computes logical qubits per side as $h + 3$ (`13, 103, 1,003, 5,003`) instead of scaling $(P, Q, T)$ with $n$ payloads ($h + 2n$ on Left, $h + n$ on Right, or $h + 3n$ symmetric), undercounting BB blocks (`84` vs `100–109` at $n=100$; `417` vs `500–542` at $n=500$) and omitting magic-state factory / adapter blocks. | Fix formula in `t2 budget` to scale ancilla registers with $n$ and add a logical $T$-synthesis / factory budget column ($\approx 3\log_2(1/\epsilon_{\text{syn}})$ $T$-gates per Pauli exponential). |
| **F6** | **Math / Physics** | `CPL-04` Leak Extrapolation (PDF pp. 5–6, 12) | Parity conservation of $H_L$ reduces the Page bath to $d_{\text{eff}} = 2^{h-2}$, giving exact $\beta=0$ floor $I_\infty(P:s) \simeq \frac{3}{\ln 2} 2^{-h}$ (`0.265` at $N=8$, `0.0669` at $N=12$). At $\beta = 4$, decoupling scales as $2^{-S_2(\text{TFD})}$, not $2^{-h}$, pushing full-readout $I < 10^{-4}$ from $N=32$ to $N \approx 36\text{--}40$ unless diluted measurement ($2n \le m_{\text{meas}} < h$) is used. | Support diluted $m_{\text{meas}}$-qubit LOCC readout in `t2 locc` and state the Rényi-2 bound in `SG_SPEC`. |
| **F7** | **Math / Physics** | `CPL-01` / `CPL-02` / `HAM-04` Conventions | (a) $\mu_{\text{pulse}} < 0$ in $e^{+i\mu V}$ and $\mu_{\text{MQ}} > 0$ in $e^{-i(H_L + H_R + \mu_{\text{MQ}} i\sum\psi_L\psi_R)t}$ are the **same** Hamiltonian sign ($-\mu_{\text{pulse}} \leftrightarrow +\mu_{\text{MQ}}$). (b) In `SgSplit`, $(H_L - H_R)\lvert I\rangle = 0$ holds for $J_R = +J_L$, whereas literal computational-basis transpose `H_L.T` negates 1-$Y$/3-$Y$ strings. | Document the exact $-\mu_{\text{pulse}} \leftrightarrow +\mu_{\text{MQ}}$ sign map in `SG_SPEC`; implement `HAM-04` strictly as coefficient perturbation $\delta J_e$, never matrix `.T`. |
| **F8** | **Tier 3 Proxy** | Step 6 (`t3` TFIM Casimir proxy, PDF p. 11) | Existing [`applications/ising`](../../../applications/ising/README.md) tools run Trotter magnetization and `PyQrackIsing` heuristic sampling—none resolve ground-state energy $E_0(L)$ to subleading $O(1/L)$ Casimir precision, and open BCs or odd $\mathbb{Z}_2$ parity alter the $-\frac{\pi c v}{6 L}$ coefficient/sign. | Implement periodic critical-TFIM ring in the even $\mathbb{Z}_2$ (antiperiodic NS) sector via `eigsh` + adiabatic [`sg_sim`](nighthawk_qrack.py#L19137-L19149) prep against exact $-2J / \sin(\pi / 2L)$. |
| **F9** | **Tier 3 Lean** | `stargate-lean` (`Stargate/Tier3.lean`) | [`stargate-lean.zip`](stargate-lean.zip) uses core Lean 4.36.0 (`no Mathlib`, `Nat` arithmetic only). Transcendentals ($\pi$, $\ln s$ in $S = s + \frac{106}{45}\ln s$) are unavailable natively. | Use cleared integer denominators and rational interval bounds on $\pi$ (`31415/10000 < pi < 31416/10000`), mirroring `rounds3` in `Stargate/Budget.lean`. |
| **F10** | **Repo Sync** | Docs & Viewer Scripts | [`README-stargate-lean.md`](README-stargate-lean.md#L12) still states `SgSplit` / `sg_budget_row` are unpublished; [`nighthawk_graph.py`](nighthawk_graph.py) lacks `fp` views 35–39 present in [`nighthawk-stargate-qrack.py`](nighthawk-stargate-qrack.py); `t2_probes.py`, `mq_adiabatic.py`, `stargate_nullcone.py`, and `fp/` records are uncommitted; PDF p. 5 cites `CPL-04` instead of `CPL-03` for `>= 2n` bits. | Update `README-stargate-lean.md`, unify viewer references in `SG_DOC`, and commit probe scripts or fold them into `t2`/`t3`. |

---

## 2. Deep-Dive Review of Tier 2 Requirements & Probes

### 2.1 Coupling, LOCC Privacy & Sign Conventions (`CPL-01` to `CPL-04`, `VER-02`)

#### 1. Exact analytical origin of the `CPL-04` Holevo leak (and a $\beta = 4$ caveat)
Section 4.1 of the report measures the classical channel leak $I(P : s)$ at $N = 8$ ($h = 4$) and $N = 12$ ($h = 6$), finding medians `0.257` bits ($\beta = 0$) / `0.306` bits ($\beta = 4$) at $N = 8, t = 4.0$, and `0.070` bits ($\beta = 0$) / `0.067` bits ($\beta = 4$) at $N = 12, t = 4.0$. We can derive the exact theoretical floor of this protocol directly from [`SgDevice.protocol`](nighthawk_qrack.py#L19382-L19406):

1. `sim.swap(0, enc.Q)` swaps $Q$ (entangled with $P$) into $L_0$ and ejects the old $L_0$ into `enc.Q`, leaving only $h - 1$ qubits in $L_{\text{rest}} = \{L_1, \dots, L_{h-1}\}$ purified by $R \cup Q_{\text{ejected}}$.
2. Because every term of $H_L$ is quartic in Majoranas, $U_L = e^{-i H_L t_0}$ conserves Left fermion parity $\text{par}_L = \prod_{q=0}^{h-1} Z_q$. Projective $Z^{\otimes h}$ measurement always reveals $\text{par}_L = \prod_q s_q$, confining scrambling to parity sectors of effective bath dimension $d_{\text{eff}} = 2^{h-2}$ at $\beta = 0$.
3. Applying Page's theorem for a 1-qubit reference against a $d_{\text{eff}} = 2^{h-2}$ bath gives the exact Haar-scrambled leak floor at $\beta = 0$:

$$
I_\infty(P : s)\big|_{\beta=0} = 1 - \frac{1}{\ln 2}\left(\sum_{k=2^{h-2}+1}^{2^{h-1}} \frac{1}{k} - \frac{1}{2^{h-1}}\right) \simeq \frac{3}{\ln 2}\,2^{-h} \approx 4.328 \times 2^{-N/2}\text{ bits}
$$

Evaluating this closed form gives **`0.2649` bits at $N = 8$** (measured `0.257`) and **`0.0669` bits at $N = 12$** (measured `0.067`–`0.070`).

> [!IMPORTANT]
> **Finite-temperature ($\beta = 4$) scaling at $N \ge 24$:** At $\beta > 0$, $L_{\text{rest}}$ is thermal rather than maximally mixed, so asymptotic decoupling scales with the **Rényi-2 entropy** $2^{-S_2(\text{TFD})}$, not $2^{-h}$. At small $N \in \{8, 12\}$, incomplete sparse-SYK scrambling masks the difference between $\beta = 0$ and $\beta = 4$; at larger $N$, since $S_2(\text{TFD}_{\beta=4}) < S_1(\text{TFD}_{\beta=4}) \approx 0.85 h$, full $h$-bit $Z$ readout at $N = 32$ ($h = 16$) will plateau around $4.3 \times 2^{-0.75 \times 16} \approx 10^{-3}$ bits rather than $< 10^{-4}$, shifting the full-readout crossover to **$N \approx 36\text{--}40$**. However, `CPL-03` only requires sending $\ge 2n$ classical bits: if `t2 locc` supports measuring a **diluted subset** $m_{\text{meas}} < h$ of qubit pairs (with $2n \le m_{\text{meas}} < h$), each unmeasured qubit suppresses $I(P : s)$ by an additional factor, and at actual Tier-2 sizes ($N \ge 200, h \ge 100$) even full readout gives $I(P : s) \lesssim 10^{-22} \ll 10^{-4}$ bits.

#### 2. Why Lykken's $V^b$ shows zero sign asymmetry at $N = 8$
In [`SgSplit`](nighthawk_qrack.py#L19186-L19189), same-qubit Majorana bilinears satisfy $2i\psi_L^{2q}\psi_L^{2q+1} = -Z_q$ and $2i\psi_R^{2q}\psi_R^{2q+1} = -Z_{h+q}$ (the Left parity string $\text{par}_L$ cancels in $\psi_R^{2q}\psi_R^{2q+1}$), and on $\lvert I\rangle$ they satisfy $Z_q Z_{h+q}\lvert I\rangle = -\lvert I\rangle$. Conjugating a Majorana string $\Psi_S$ of odd size $\ell = \lvert S\rvert$ by $e^{i\mu_b \sum_{q=0}^{h-1} Z_q Z_{h+q}}$ multiplies it by $e^{-i\mu_b (h - 2 w_Z(S))}$, where $w_Z(S)$ is the number of pairs $\{2q, 2q+1\}$ with occupancy $1$ in $S$:
- At $N = 8$ ($h = 4$), odd $\ell \in \{1, 3, 5, 7\}$ forces $w_Z(S) \in \{1, 3\}$—only **two** opposite frequencies $\pm 2\mu_b$ exist across the entire odd-fermion operator space. Worse, $\ell = 1$ and $\ell = 7$ both map to $w_Z = 1$, and both $w_Z = 1$ and $w_Z = 3$ subspaces have the exact same mean fermionic size $\bar{\ell} = 4.0$, preventing linear size-winding interference.
- Only when $N \ge 20$ ($h \ge 10$) do early-scrambling sizes $\ell = 1, 3, 5, 7 \ll N/2$ stay predominantly singly-occupied ($w_Z(S) \approx \ell$ up to $O(\ell^2/N)$ pair collisions), recovering multi-frequency winding. This confirms the report's conclusion that $N = 20\text{--}32$ are the deciding runs for `erepr stargate t2 locc`.

#### 3. Non-local `par_L` frame in `CPL-03` Right-side readout
In [`SgSplit`](nighthawk_qrack.py#L19189), the output qubit operators are:
```python
self.tau = [PS(1, {**par, h: "X"}), PS(1, {**par, h: "Y"}), PS(1, {h: "Z"})]
```
where `par = {0: "Z", ..., h-1: "Z"}` lives on **Left**. In a true LOCC implementation (`CPL-03`), Site R cannot directly measure `Z_0 ... Z_{h-1} X_h`. Because Site L measures all $Z_0, \dots, Z_{h-1}$ with outcomes $s_q \in \{\pm 1\}$, `par` collapses to the classical bit $s_{\text{par}} = \prod_{q=0}^{h-1} s_q$. In `erepr stargate t2 locc`, Bob's local classical feedback on Site R must explicitly include a Pauli $Z_h$ gate whenever $s_{\text{par}} = -1$ so that local readout on qubit $h$ (`X_h, Y_h, Z_h`) recovers the teleported state without cross-site operators.

#### 4. Unifying the $\mu$ sign convention (Spec Issue #3) and `HAM-04` transpose convention
- **Pulse vs. eternal $\mu$ sign:** [`SgDevice.protocol`](nighthawk_qrack.py#L19392) calls `sg_pexp(sim, p, -mu, ...)`, which applies $e^{+i\mu V} = e^{-i(-\mu)V}$, whereas the eternal Maldacena–Qi Hamiltonian $H_{\text{MQ}} = H_L + H_R + \mu_{\text{MQ}} (i\sum_j \psi_L^j \psi_R^j)$ generates $e^{-i H_{\text{MQ}} t}$. Since [`sg_prepare_I`](nighthawk_qrack.py#L19312-L19323) prepares $2i\psi_L^j \psi_R^j \lvert I\rangle = -\lvert I\rangle$, $\lvert I\rangle$ is already the ground state of $+i\sum_j \psi_L^j \psi_R^j$. Thus $\mu_{\text{pulse}} < 0$ and $\mu_{\text{MQ}} > 0$ correspond to **the exact same positive coupling sign in the Hamiltonian** ($\delta H = +g\, i\sum_j \psi_L^j \psi_R^j$ with $g > 0$). Recording $\mu_{\text{pulse}} = -qN \int g(t)\,dt$ vs. $\mu_{\text{MQ}} = g$ in `SG_SPEC` eliminates the ambiguity cleanly.
- **`HAM-04` ($H_R = H_L^T$):** On the spin Bell state $\sum_n \lvert n\rangle_L \lvert n\rangle_R$, $(O \otimes I)\lvert\Phi^+\rangle = (I \otimes O^T)\lvert\Phi^+\rangle$. On `SgSplit`'s fermionic pairing state $\lvert I\rangle$, four anticommutations yield $(\psi_R^{j_1}\psi_R^{j_2}\psi_R^{j_3}\psi_R^{j_4})\lvert I\rangle = +(\psi_L^{j_1}\psi_L^{j_2}\psi_L^{j_3}\psi_L^{j_4})\lvert I\rangle$ ([`SgDevice.hlhr`](nighthawk_qrack.py#L19372-L19380)), meaning **identical real coefficients $J_e^R = +J_e^L$**. Taking literal matrix `.T` in the computational basis would negate every 1-$Y$ and 3-$Y$ Pauli string and break the TFD invariance. Keep `HAM-04` defined as coefficient drift $J_e^R = J_e^L (1 + \delta_e)$ with $\lVert\delta J\rVert / \lVert J\rVert \le 10^{-3}$.

---

### 2.2 Sizing, Adiabatic TFD Ramp & QEC Layer (`ENT-01`, `ENT-04`, `QEC-01` to `QEC-04`)

1. **Multi-payload register count in the Tier 2 Sizing Table (PDF p. 4):**
   Column 3 lists logical qubits per side as `13, 103, 1,003, 5,003` for $n = 1, 10, 100, 500$—applying $h + 3$ (a single $P, Q, T$ triple) even when $n = 500$. Carrying $n$ simultaneous logical payloads requires $h + 2n$ logical qubits on Site L ($h$ throat + $n$ reference $P$ + $n$ input $Q$) and $h + n$ on Site R ($h$ throat + $n$ output $T$), or $h + 3n$ if allocated symmetrically:

   | Payload $n$ | $N$ / side | $h$ / side | PDF logical / BB blocks | Corrected Left ($h+2n$) / BB blocks | Corrected Symmetric ($h+3n$) / BB blocks |
   |---|---|---|---|---|---|
   | `1` | `20` | `10` | `13` (`2` blocks, `576` phys) | `12` (`1` block, `288` phys) | `13` (`2` blocks, `576` phys) |
   | `10` | `200` | `100` | `103` (`9` blocks, `2,592` phys) | `120` (`10` blocks, `2,880` phys) | `130` (`11` blocks, `3,168` phys) |
   | `100` | `2,000` | `1,000` | `1,003` (`84` blocks, `24,192` phys) | `1,200` (`100` blocks, `28,800` phys) | `1,300` (`109` blocks, `31,392` phys) |
   | `500` | `10,000` | `5,000` | `5,003` (`417` blocks, `120,096` phys) | `6,000` (`500` blocks, `144,000` phys) | `6,500` (`542` blocks, `156,096` phys) |

2. **Non-Clifford $T$-gate synthesis & qLDPC execution overhead (Spec Issue #7):**
   The `288` physical qubits per `[[144, 12, 12]]` block count pure memory only. Each of the $2kN + N$ arbitrary-angle Pauli exponentials per Trotter step (`1,000` at $N=200$, `50,000` at $N=10^4$) requires Ross–Selinger synthesis into $\approx 3\log_2(1/\epsilon_{\text{syn}}) \approx 35\text{--}50$ logical $T$-gates plus ancillary logical routing/adapter blocks for Pauli-product measurements on BB codes (`~3.5e4` to `5e4` logical $T$-gates per Trotter step at $N=200$). Including a `logical_T_per_step` and magic-state factory column in `erepr stargate t2 budget` will turn Spec Issue #7 into a quantitative gate-and-space budget.

3. **Adiabatic Maldacena–Qi ramp schedule (`ENT-01`, Section 4.3):**
   At $N = 8, \beta^* = 4$, linear $\mu(t)$ ramping reaches overlap `0.990` (state fidelity $F_{\text{TFD}} = \lvert\langle\text{TFD}\vert\psi\rangle\rvert^2 = 0.980$, just shy of `ENT-01`'s $0.99$), and at $N = 12, \beta^* = 8$ reaches overlap `0.964` ($F_{\text{TFD}} = 0.929$). Because the Maldacena–Qi spectral gap scales as $\Delta(\mu) \propto \mu^b$ ($b \approx 2/3$) and is wide near $\mu = 1$ but narrow near $\mu_f \in [0.1, 0.2]$, a **Roland–Cerf local-adiabatic schedule** $\dot{\mu}(t) \propto -\Delta(\mu)^2$ (spending most Trotter steps near $\mu_f$ rather than uniformly across $[0.1, 1.0]$) should lift $F_{\text{TFD}}$ past `0.99` at lower step count before needing QITE.

4. **`ENT-04` pulsed vs. eternal ebit accounting:**
   [`dejmps_link_budget`](../../announced/stellarator/stellarator.py#L7286-L7327) in [`stellarator.py`](../../announced/stellarator/stellarator.py#L7286-L7327) is ready to reuse directly (computing exact Bell-diagonal DEJMPS rounds, `raw_ebits_per_distilled`, and memory coherence ratio $T_{\text{mem}} / t_{\text{round}}$). Note that `ENT-04` (`R_ebit >= 1.5 R_payload`) has two distinct regimes: in **pulsed** mode, each shot consumes the full TFD ($\approx 0.85 h \approx 8.5 n$ logical ebits, so $R_{\text{ebit}} \ge 12.75\, R_{\text{shot}}$), whereas in **eternal** mode (`CPL-02`), the throat is held open and only requires replenishing $\ge 1.5$ ebits per teleported payload qubit to offset backreaction. Reporting both columns in `t2 router` will clarify the operational advantage of `CPL-02`.

> [!WARNING]
> **`QrackStabilizer.m_all()` >64-qubit bug (`QEC-02`, `QEC-03`):** As documented in [`dcs_post_select_paralel.py`](../../released/nighthawk/bro-nighthawk/dcs_post_select_paralel.py#L18-L24), `QrackStabilizer.m_all()` silently corrupts bitmasks for registers with $n \ge 65$ qubits. Because `[[144, 12, 12]]` uses 288 qubits and `[[288, 12, 18]]` uses 576 qubits, `erepr stargate t2 qec` must always read syndrome ancillas individually via `[sim.m(q) for q in ancillas]`, use `product-sum` in `ldpc` 2.4.1 (never `min-sum`, as verified in Section 4.4), and parallelize shots with `multiprocessing` workers that import `pyqrack` after fork.

---

### 2.3 Verification & Inter-Site Router Blockers (`VER-03`, `VER-04`, `HBridge`)

1. **`VER-03` $O(4^N)$ memory wall in [`string_basis`](nighthawk_qrack.py#L17179-L17189):**
   [`winding_side`](nighthawk_qrack.py#L17217-L17221) calls [`coeffs`](nighthawk_qrack.py#L17192-L17195) $\to$ [`string_basis`](nighthawk_qrack.py#L17179-L17189), which materializes all $2^N$ dense $2^{N/2} \times 2^{N/2}$ Majorana string matrices in a single `(2^N, 2^h, 2^h)` `complex128` tensor ($64\text{ GiB}$ at $N = 16$, $16\text{ TiB}$ at $N = 20$).
   - **Fix for `t2 verify`:** Prepare the $2h$-qubit Choi vector $\lvert\psi_O\rangle = \sqrt{2} e^{-\beta H_L / 2} e^{i H_L t} \psi_L^i e^{-i H_L t} \lvert I\rangle$ (length $2^N$: only $16\text{ MiB}$ at $N = 20$ and $256\text{ MiB}$ at $N = 24$), apply an in-place $O(N 2^N)$ fast Pauli / Walsh–Hadamard transform to extract the $2^N$ Majorana coefficients `c` and Hamming weights `sizes`, and pass `(c, sizes, N)` directly to [`winding_metrics`](nighthawk_qrack.py#L17197-L17215) (which is already 1D in `c`).

2. **Step 5 [`HBridge`](nighthawk_qrack.py#L7184-L7565) & `VER-04` ($N \ge 40$) integration gaps:**
   Inspecting [`_hb_patch_server`](nighthawk_qrack.py#L6709-L6807) and [`HBridge`](nighthawk_qrack.py#L7184-L7565) shows four concrete mismatches with Step 5 of the proposed plan:
   - **`QTensorNetwork` enabled on patch servers:** Lines [6740](nighthawk_qrack.py#L6740) and [6786](nighthawk_qrack.py#L6786) instantiate `QrackSimulator(n, **kw)` directly instead of [`sg_sim`](nighthawk_qrack.py#L19137-L19149), re-introducing the `4.2e-2` deep-Trotter error from `QTensorNetwork`.
   - **No `noise` parameter plumbing:** `kw` in `_hb_patch_server` only forwards `is_gpu` and `is_host_pointer`; injecting Step 4's logical error rate requires adding `noise` support to `_hb_patch_server` (or `set_noise_parameter` to [`_HBPatch`](nighthawk_qrack.py#L7165-L7182)).
   - **No `out_ket()` at $N \ge 40$:** [`HBridge.out_ket`](nighthawk_qrack.py#L7551-L7560) contracts all patches into a single $2^n$ statevector on the glue server, which will OOM above ~32 qubits ($N = 40$ with $m = 2$ payloads requires $40 + 4 = 44$ qubits $\to 128\text{ TiB}$). Because `HBridge` also lacks `pauli_expectation`, correlator readout $\langle\sigma_{P_m} \tau_m\rangle$ at $N \ge 40$ must either rotate basis qubits and sample [`HBridge.measure_shots`](nighthawk_qrack.py#L7539-L7550) or add an MPS transfer-matrix expectation call (`"expect"`) on [`_HBGlue`](nighthawk_qrack.py#L6824-L6830).
   - **Multi-payload injection (`m >= 2`):** In [`SgSplit`](nighthawk_qrack.py#L19186-L19189), only qubit `0` carries bare `(X_0, Y_0)` Majoranas; qubit `q >= 1` carries `Z_0 ... Z_{q-1} X_q` and `Z_0 ... Z_{q-1} Y_q`. Generalizing [`message_swap`](nighthawk_qrack.py#L17819-L17828) to inject payload $m$ on qubit $q$ requires conjugating `SWAP(q, Q_m)` by $\prod_{r < q} \text{CZ}(r, q)$ on both sides, and reading out $\tau_m$ on Right qubit $h + q$ with parity string $Z_0 \cdots Z_{h+q-1}$.

---

## 3. Deep-Dive Review of Tier 3 Bounds, Lean Proofs & CFT Proxy

### 3.1 Independent Verification of Section 6.1 Physical Constraints
All derived numbers in Section 6.1 (from Maldacena & Milekhin, `arXiv:2008.06618`, and Maldacena, Milekhin & Popov, `arXiv:1807.04726`) were cross-checked from CODATA constants:
- **Tidal limit ($20g$ across $0.5\text{ m}$):** $r_e > c\sqrt{0.5 / (20 g_0)} = 1.513 \times 10^7\text{ m}$ (matches `> 1.5 x 10^7 m`).
- **Proper transit time:** $\pi r_e / c = 0.157\text{ s}$ (matches `about 0.16 s`).
- **Extremal mouth mass:** $M_e = r_e c^2 / G = 2.02 \times 10^{34}\text{ kg} = 1.02 \times 10^4\,M_\odot$ (matches `2 x 10^34 kg, 10^4 solar masses`).
- **Bekenstein–Hawking entropy per mouth:** $S_{\text{BH}} = \pi r_e^2 / \ell_P^2 = 2.71 \times 10^{84}\text{ nats} = 3.90 \times 10^{84}\text{ qubits}$ (matches `2.7 x 10^84 nats, 3.9 x 10^84 qubits`, sharpening the spec's loose $S_{\text{BH}} \gg 10^{60}$).
- **Randall–Sundrum ($R_5 = 50\ \mu\text{m}$) & small-RS bridge:** Magnetic zero-mode count $c_2 \sim (R_5 / \ell_P)^2 (r_e / R_5) \sim 7 \times 10^{72}$, dark-sector temperature $T < \hbar c / \ell \approx 7 \times 10^{-27}\text{ eV}$ (`< 10^-26 eV`), small-RS mouth mass at $r_e \approx R_5$: $M = R_5 c^2 / G = 6.7 \times 10^{22}\text{ kg}$ (`about 10^23 kg`), and $1\,M_\odot$ Schwarzschild benchmark $1.51 \times 10^{77}\text{ qubits}$ (matches `1.5 x 10^77 qubits`).

### 3.2 Lean 4 Architecture (`stargate-lean`) for Tier 3
Inspecting `Stargate/Budget.lean` and `Stargate/Requirements.lean` inside [`stargate-lean.zip`](stargate-lean.zip) confirms the proof package uses **core Lean 4.36.0 (`no Mathlib`)** with kernel-decidable `Nat` arithmetic (`decide` and `omega`).
- For the proposed Tier 3 theorems ($\pi \ell > d$ causality, $N_f^{\text{req}} > 10^{52} > 10^{32} \ge N_f^{\text{SM}}$, and $S_{\text{BH}} > 10^{84}$), avoid floating-point or axiomatized reals: encode physical ratios as scaled `Nat` inequalities and bracket $\pi$ rationally (`31415 / 10000 < pi < 31416 / 10000`), following the `rounds3` denominator-clearing pattern in `Stargate/Budget.lean`.
- Note that the finite-diamond logarithmic correction $S = s + \frac{106}{45}\ln s$ (`stargate_nullcone.py`) requires rational piecewise bounds on $\ln s$ (e.g., via $2^k \le s < 2^{k+1}$ and rational bounds on $\ln 2$) if included in `Stargate/Tier3.lean`.

### 3.3 2D CFT Casimir Proxy (`applications/ising` vs. `erepr stargate t3`)
Section 6.2 proposes measuring central charge $c = 1/2$ and gap scaling $\Delta \propto 1/L$ from the finite-size ground-state energy $E_0(L) = e_\infty L - \frac{\pi c v}{6 L}$ of a critical transverse-field Ising ring using PyQrack and [`applications/ising`](../../../applications/ising/README.md). Two caveats apply:
1. **Tooling gap in `applications/ising`:** All scripts under `applications/ising/tfim-qrack` and `applications/ising/pyqrackising` implement Trotterized magnetization evolution or heuristic `PyQrackIsing` sampling; none compute ground-state energies or spectral gaps accurate to the subleading $-\frac{\pi}{6 L}$ Casimir shift ($\approx 0.052\,J$ total at $L = 10$).
2. **Boundary and parity sector sensitivity:** On a spin ring $H = -J \sum_{i=0}^{L-1} (Z_i Z_{i+1} + X_i)$ ($v = 2J, c = 1/2$), the negative Casimir energy $-\frac{\pi c v}{6 L} = -\frac{\pi J}{6 L}$ holds **only for periodic spin boundary conditions in the even $\mathbb{Z}_2$ parity sector** ($\prod_i X_i = +1$), which maps under Jordan–Wigner to **antiperiodic (Neveu–Schwarz)** Majorana fermions—matching the antiperiodic fermion circle of MMP! Open chains change the coefficient to $-\frac{\pi c v}{24 L}$ plus an $O(1)$ surface term, while the odd $\mathbb{Z}_2$ sector maps to periodic (Ramond) fermions with **positive** Casimir energy $+\frac{\pi J}{3 L}$.

> [!TIP]
> **Recommended implementation for `erepr stargate t3 casimir`:** Keep the proxy self-contained inside [`nighthawk_qrack.py`](nighthawk_qrack.py) using (a) an adiabatic ramp on [`sg_sim`](nighthawk_qrack.py#L19137-L19149) from $\lvert +\rangle^{\otimes L}$ (automatically preserving even $\mathbb{Z}_2$ parity!) with energy read via `pauli_expectation`, alongside (b) matrix-free `eigsh` for the spectral gap $\Delta_\sigma(L) = \frac{\pi J}{4 L}$ (spin gap) / $\Delta_\epsilon(L) = \frac{2\pi J}{L}$ (even-sector gap), verified in `selftest` against the exact free-fermion closed form $E_0^{\text{NS}}(L) = -2J / \sin(\pi / 2L)$.

---

## 4. Repository & Documentation Hygiene Findings

1. **Stale "unpublished engine" disclaimer in Lean docs:** [`README-stargate-lean.md`](README-stargate-lean.md#L12) and `Stargate/Budget.lean` (committed Nov 28 in `e48f694`) state that `SgSplit` and `sg_budget_row` are not in the repo. Both are now published in [`nighthawk_qrack.py`](nighthawk_qrack.py#L19176-L19525) (committed Nov 29 in `d3b3754`), and `Stargate/Budget.lean`'s `tfdCX` matches [`sg_schmidt_tfd_cx`](nighthawk_qrack.py#L19501-L19504) identically.
2. **Viewer script split:** [`nighthawk-stargate-qrack.py`](nighthawk-stargate-qrack.py#L7057-L7210) includes the `fp` views (`35`–`39`), whereas [`nighthawk_graph.py`](nighthawk_graph.py) in the same folder is an older snapshot without views `35`–`39`, while `SG_DOC` in [`nighthawk_qrack.py`](nighthawk_qrack.py#L19130) still points to `nighthawk_graph.py`. Before adding Tier 2/3 views `40+`, consolidate or sync the viewer reference.
3. **Missing session / artifact files referenced in docs:**
   - PDF pp. 5, 14–15: `t2_probes.py`, `mq_adiabatic.py`, and JSONLs (`locc.jsonl`, `locc_b0.jsonl`, `mq.jsonl`, `mq_adiabatic.jsonl`, `bb.jsonl`) are local-only session files.
   - PDF p. 11: `stargate_nullcone.py` (26 Nov finite-diamond register script) is not in `devices/virtual/stargate/`.
   - [`README-freeprob.md`](README-freeprob.md#L103): image embeds `fp/plots/35_fpa.png` and `fp/plots/37_fps.png` (and `fp/*.jsonl`) are not committed in `devices/virtual/stargate/`.
4. **Minor spec cross-reference typo (PDF p. 5):** Under *Link traffic*, *"meets the >= 2n bits of CPL-04 with a factor 5 to spare"* should reference **`CPL-03`** (`CPL-04` is the `< 10^-4` Holevo leak bound).

---

## 5. Recommendation on the Report's Open Architectural Question

The report closes (p. 14) with a key design decision:
> *"Should Tier 2's physics layer stay at N <= 32 exact and treat everything above as budget, or do you want an approximate large-N path (QrackBridge or MPS) for VER-04 with its fidelity estimate stated next to every number?"*

**Recommendation: Adopt a strict dual-regime split—exact for $N \le 32$ single-payload requirements, plus an explicitly fidelity-tagged `QrackBridge` / `HBridge` path for `VER-04` ($N = 40, m = 2$) and `ENT-03` ($P \ge 3$ apertures).**

1. **Keep `t2 tfd`, `t2 locc`, and `t2 verify` strictly exact at $N \le 32$** (running $N = 20\text{--}32$ on Google Colab GPU / high-RAM instances): `CPL-04` ($< 10^{-4}$ bits) and `VER-02` ($5\sigma$ sign asymmetry) test delicate interference and exponentially small Holevo leaks that bond truncation would distort or spoof.
2. **Enable `QrackBridge` / `HBridge` in `t2 router` specifically for `VER-04` ($N = 40, m = 2$) and `ENT-03` multi-site rings**, always recording `fidelity_estimate`, `peak_bonds`, and `truncations` beside $F_{\text{avg}}$:
   - Because `VER-04` only requires $F_{\text{avg}} > 2/3$ per payload (a macroscopic $O(1)$ threshold, unlike `CPL-04`'s $10^{-4}$), a bond budget `max_bonds >= ceil(S_TFD) + 2` ($\approx 19\text{--}20$ bond qubits across the L|R cut, or sub-patched per site) makes truncation error quantifiable via `fidelity_estimate`.
   - Prerequisite fixes (**F1**, **F4**) are straightforward (~60 lines in [`nighthawk_qrack.py`](nighthawk_qrack.py)): switch `_hb_patch_server` to `sg_sim` (no `QTensorNetwork`), add `noise` support, prepare the TFD unitarily via Step 1's Roland–Cerf adiabatic MQ ramp, strip Jordan–Wigner strings for the second payload, and evaluate the 16 Pauli correlators via basis-rotated `measure_shots` (or glue transfer-matrix contraction) so `out_ket()` is never invoked.
