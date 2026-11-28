# stargate-lean: kernel-checked proofs for the virtual ER-GATE device

Lean 4 proofs for `erepr stargate` (`devices/virtual/stargate`, README section 3.15): the split Jordan-Wigner encoding, the coupling V, Model 1, the `budget` table and the requirement verdicts.

| | |
|---|---|
| Lean | 4.36.0, core only (no Mathlib) |
| Build | `lake build`, about 15 s |
| Axioms | `propext`, `Quot.sound`, `Classical.choice` only (`lake env lean Audit.lean`) |
| Not used | `sorry`, `admit`, `native_decide`, new axioms |
| Source of the definitions | `Encoding("split")`, `PS`, `TFDPrep`, `MODEL1` in `devices/announced/nighthawk-r3/nighthawk_qrack.py` (commit `bba6fa4`); `SG_SPEC` and the tables of `devices/virtual/stargate/README.md` |
| Not in the repo | the `erepr stargate` engine itself (`SgSplit`, `sg_budget_row`, ...): only its README and viewer are published, so its budget formulas are reconstructed (below) |

## 1. Files

| File | Contents |
|---|---|
| `Stargate/Pauli.lean` | Pauli strings with phases, the product table `_PM`; b·a against a·b; a·a = +I; i^p + i^(p+2) = 0 |
| `Stargate/Encoding.lean` | the split encoding for every h (N = 2h Majoranas per side); anticommutation, squares, P and Q, the V link qubits |
| `Stargate/Model1.lean` | bridge to the script's strings at h = 4; Model 1 terms commute; V terms commute at N = 8 to 32 |
| `Stargate/Budget.lean` | register, link CZ, link fidelity, Schmidt-load TFD CX, payload; Tier-1 infeasibility for every N |
| `Stargate/Requirements.lean` | `SG_SPEC` thresholds against the README's measured table |
| `Audit.lean` | `#print axioms` for every headline theorem |
| `tools/gen_split.py` | runs the script's own `PS` / `Encoding` source and prints its strings as Lean literals |

## 2. Theorems

### 2.1 Encoding, every N (no case check: proofs by induction)

| Theorem | Statement |
|---|---|
| `PString.smul_swap` | for strings a, b: b·a has the string of a·b, phase(b·a) = phase(a·b) + 2·clash(a, b) mod 4 |
| `anticommutator_vanishes` | an odd clash count gives a·b + b·a = 0 (as Gaussian integers on one string) |
| `maj_clash_one` | any two distinct Majoranas of the 2N clash on exactly one qubit |
| `maj_anticomm` | {ψ_a, ψ_b} = 0 for a ≠ b, every h |
| `maj_square` | each string squares to +I, so ψ² = 1/2 |
| `maj_PQ_identity` | every Majorana is the identity on P = 2h and Q = 2h + 1 |
| `V_term_holds_link_qubits` | every ψ_L^j ψ_R^j acts on L qubit h - 1 and R qubit h (README: "all of V can cross on one link") |

Where the one clash sits:

| Pair | Qubit |
|---|---|
| L_m, L_m' | min(m/2, m'/2) |
| R_m, R_m' | h + min(m/2, m'/2) |
| L_m, R_m' | m/2 (the L parity string of R) |

### 2.2 Bridge and Model 1, by evaluation in the kernel

| Theorem | Statement |
|---|---|
| `bridge_split_h4` | on all 10 qubits, all 16 Majoranas: Lean's `majLop` / `majROp` at h = 4 equal the strings `Encoding("split")` builds |
| `model1_L_commute`, `model1_R_commute` | the five `MODEL1` quartic terms commute pairwise on each side (README: r = 1) |
| `model1_overlaps` | every pair of `MODEL1` index sets shares exactly two Majoranas |
| `model1_V_commute` | Model 1's seven V terms commute pairwise |
| `V_commute_N8` to `V_commute_N32` | the N terms of V commute pairwise at N = 8, 12, 16, 20, 24, 28, 32 |

### 2.3 Budget

Cost model (reconstruction; it reproduces every entry of the README's `budget` table):

| Column | Formula |
|---|---|
| Register | N + 2 qubits, 8 · 2^(N+2) bytes |
| Link CZ | 2N + N/2: one ZZ rotation (2 CZ) per V term, h copy CNOTs of `TFDPrep` |
| F over links | 0.993^(link CZ), 0.999^(link CZ) |
| Schmidt-load TFD CX | (2^h - h - 1) + h + 2 · (23 · 4^h - 72 · 2^h + 64) / 48: state preparation, copies, W_L and W_R by Qiskit's QSD |
| Payload | N / 20 (REQ-ENT-02) |

| Theorem | Statement |
|---|---|
| `budget_table`, `budget_table_large` | every row: register, bytes, link CZ, TFD CX (exact for N ≤ 24), payload |
| `tfd_table_rounded` | 2.6 × 10⁸ (N = 28), 4.1 × 10⁹ (N = 32) |
| `fidelity_table` | all 14 fidelities round to the table's 3 decimals |
| `payload_zero_iff` | payload 0 iff N < 20, every N |
| `qsd_over_budget`, `tfd_over_budget` | one QSD, and so the TFD preparation, exceeds 10,000 CX for every h ≥ 10 |
| `tier1_infeasible` | for every N: payload ≥ 1 forces TFD CX > 10,000 (REQ-HAM-03) before any Trotter step |
| `fits_one_die_iff` | the dense fp32 register fits 8 GiB iff N ≤ 28 |

### 2.4 Requirement verdicts (README section 3.15, "Measured")

| Requirement | Values | Verdict proved |
|---|---|---|
| REQ-VER-02 | N 8: z 7.4, 0.378 > 0.289; N 12: z 15.4, 0.320 > 0.203; 20 seeds | pass, pass |
| REQ-VER-04 | 0.6773, 0.724, 0.698 against 2/3 | pass (Model 1 by under 0.011) |
| REQ-HAM-03 | 179; 835 to 2,371; 3,315 to 9,003; 14,947 and 15,379 | pass, pass, pass, fail |
| REQ-VER-01 | 95 % (1.000), 29 % (0.948), 22 % (0.787) of pairs revive | fail at every size |
| REQ-ENT-02 | N 8, 8, 12, 16 | payload 0 |
| `tier1_summary` | ENT-02 and HAM-03 cannot hold together under `TFDPrep`; measured CX already fails at N = 16 | proved |

## 3. Scope

| Proved | Not proved |
|---|---|
| the encoding's algebra for every N | H_L\|I⟩ = H_R\|I⟩ (the selftest's check; needs associativity of phased products and the sign of \|I⟩, which lives in the unpublished engine) |
| commutation of Model 1's H terms and of V | that commuting terms make the Trotter error zero (analysis, outside core Lean) |
| V commutes at the seven table sizes | V commutes for every N (checked per size, not by induction) |
| the budget columns that depend on N only | CX per Trotter step (line, all-to-all): they depend on each seed's random hypergraph |
| the infeasibility, given the Schmidt-load TFD | infeasibility for any TFD preparation: the Trotter circuit alone, by a weight bound, stays far below 10,000 at N = 20 |
| verdicts from the README's own numbers | the measured values: they come from Qrack runs and are inputs here |

## 4. Run

```bash
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y
lake build
lake env lean Audit.lean          # axioms of every headline theorem
python3 -I tools/gen_split.py path/to/nighthawk_qrack.py   # regenerate the bridge literals
```
