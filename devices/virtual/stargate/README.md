# The virtual ER-GATE device: `erepr stargate`

The ER=EPR "Stargate" of the *Formal Systems Requirements Specification, Virtual ER=EPR Holographic Stargate Device* (ER-GATE) on the Nighthawk tools: its Tier-1 costs and requirements (`erepr stargate`, section 3) and the free-probability classical algorithm of Ding, King and Schuster [[13]](#ref-13) on the same Hamiltonians (`erepr stargate fp`, section 4). The device is the traversable-wormhole protocol [[1]](#ref-1) [[2]](#ref-2) [[3]](#ref-3) with a sparse SYK Hamiltonian [[9]](#ref-9); section 7 lists every reference.

| | |
|---|---|
| Script | `nighthawk_qrack.py` (the consolidated Nighthawk engine; the device lives in its `erepr stargate` group) |
| Viewer | `nighthawk-stargate-qrack.py`: views 30 to 34 and `--stargate-poster` for `erepr stargate`, views 35 to 39 for `erepr stargate fp`; records through `--stargate FILE` |
| Proofs | [`README-stargate-lean.md`](README-stargate-lean.md), `stargate-lean.zip`: Lean 4 proofs of the encoding, the coupling V, Model 1 and the budget |
| Free probability | [`README-freeprob.md`](README-freeprob.md), records in `fp/` |
| Simulator | PyQrack `QrackSimulator` without the QTensorNetwork layer (`sg_sim`) |
| Acceleration | OpenCL or CPU. No CUDA. |
| OTOC | used here because the device is virtual |

## 1. Commands

Every command is `python3 nighthawk_qrack.py erepr stargate [fp] COMMAND ...`; `-h` works per group (`erepr stargate -h`, `erepr stargate fp -h`) and per command.

| Group | Commands |
|---|---|
| `erepr stargate` | `budget` `run` `otoc` `selftest` (section 3) |
| `erepr stargate fp` | `budget` `cumulants` `loops` `amp` `thermal` `spiked` `toc` `otoc` `syk` `crossover` `selftest` (section 4) |

## 2. Names inside the script

| Group | Names |
|---|---|
| `erepr stargate` | `sg_main`, `cmd_sg_budget`, `cmd_sg_run`, `cmd_sg_otoc`, `cmd_sg_selftest`, `SG_SPEC`, `SgSplit`, `SgDevice`, `sg_sim`, `sg_sparse_syk`, `sg_trotter_r`, `sg_otoc`, `sg_budget_row` |
| `erepr stargate fp` | `fp_main`, `FP_DOC`, `cmd_fp_*` (one per command), `FpPauliSum`, `FpModel`, `FpFreeEngine`, `FpBAlg`, `FpRTransform`, `FpExactRef`, `FpSparseRef`, `FpQrackRef`, `fp_moments_exact`, `fp_free_cumulants`, `fp_fock_amp`, `fp_syk_model`, `fp_budget_row` |

`erepr_main` hands `erepr stargate ...` to `sg_main` before its own parser; `sg_main` hands `fp ...` to `fp_main`.

## 3. The virtual ER-GATE device: `erepr stargate`

A conceptual device that does not exist: the ER=EPR "Stargate" of the *Formal Systems Requirements Specification, Virtual ER=EPR Holographic Stargate Device* (ER-GATE). `erepr stargate` formalises what its Tier 1 (Nighthawk r3 chiplets plus classical simulation) costs on the `erepr` encoding, and runs the requirements a simulator can test. Tiers 2 and 3 of the spec (fault-tolerant inter-site router, 4D aperture) are not modelled.

| | |
|---|---|
| Model | sparse q = 4 SYK [[9]](#ref-9) (SYK [[7]](#ref-7) [[8]](#ref-8)), k N hyperedges on a 4k-regular hypergraph, variance scaled to dense SYK's Tr H² (`--model syk`); `erepr`'s Model 1, the learned Hamiltonian of [[3]](#ref-3) (`--model model1`) |
| Encoding | `erepr`'s split Jordan-Wigner for any even N (`SgSplit`): L on qubits 0 to N/2 - 1, R on N/2 to N - 1 with the L parity in its strings, P = N, Q = N + 1 |
| Coupling | V = (i / qN) Σ ψ_L^j ψ_R^j, q = 4; all N Majoranas (Model 1: 7, qN = 40) |
| Protocol | as `erepr`: e^{+iH_L t₀}, swap(Q, L0), e^{-iH_L t₀}, e^{iμV}, e^{-iH_R t₁}; second-order Trotter. Wormhole teleportation [[2]](#ref-2) [[3]](#ref-3); its reading as operator-size teleportation [[6]](#ref-6) and the exchange on Model 1 [[4]](#ref-4) [[5]](#ref-5) |
| On QrackSimulator | \|I⟩ by `measure_pauli` on the N strings 2iψ_L^j ψ_R^j and a ψ_L^j correction where the outcome is +1; the protocol as native Pauli exponentials (`--gates exp`) or compiled CNOT ladders (`--gates ladder`); 16 correlators by `pauli_expectation`; OTOCs by a Hadamard test on one ancilla |
| Outside Qrack | e^{-βH_L/2} on \|I⟩ (non-unitary: sparse `expm_multiply` on the L index, then `in_ket`; every run clones that simulator); ρ_PT arithmetic (`metrics`) |
| Trotter steps | per seed, smallest r with (4/3)·\|ψ_r - ψ_2r\| ≤ ε_U / 3 on the final protocol state at t = 2.8 (phase-free distance) |
| Simulators | `sg_sim`: the default stack without QTensorNetwork (`--tensor-network` keeps it) |

**Commands**

| Command | Does |
|---|---|
| `erepr stargate budget` | per N, k without simulation: Pauli weight, CX per Trotter step (line and all-to-all), V and TFD traffic across L\|R, l-coupler fidelity, the Schmidt-load TFD cost of `TFDPrep`, payload allowed by N ≥ 20n, register size |
| `erepr stargate run` | ensemble I_PT(t) for ±μ, one Hamiltonian per seed; Trotter steps and logical CX per seed; REQ-VER-02 z-score, REQ-HAM-03, F_avg against 2/3; `--trotter-only` stops after the counts |
| `erepr stargate otoc` | REQ-VER-01: OTOC decay and late revivals over random untrained pairs (Model 1's conserved pad ψ⁸ left out) |
| `erepr stargate selftest` | 13 checks: algebra, \|I⟩, H_L\|I⟩ = H_R\|I⟩, Model 1 against `erepr`'s reference in both gate modes, μ = 0, Trotter convergence, a deep run against exact e^{-iHt}, OTOC at t = 0 |

**Spec thresholds (`SG_SPEC`)**

| Requirement | Threshold | Tested by |
|---|---|---|
| REQ-ENT-01 | βJ ≥ 4 | `--beta` (default 4) |
| REQ-ENT-02 | N ≥ 20n Majoranas per n payload qubits | `budget`, `run` |
| REQ-HAM-01/02 | sparse non-commuting SYK, k ≥ 2 | `--model syk --k` |
| REQ-HAM-03 | ε_U ≤ 10⁻², ≤ 10,000 two-qubit operations | `run` (r, logical CX), `budget` (line routing) |
| REQ-VER-01 | OTOC decay without unit revivals | `otoc` (late \|F\| < 0.5) |
| REQ-VER-02 | I(μ < 0) above I(μ > 0) by ≥ 5σ over ≥ 20 realizations | `run` |
| REQ-VER-04 | F_avg > 2/3 | `run` (single payload qubit only) |
| l-couplers | 10, at 99.3 % (r1) or 99.9 % (target) per operation | `budget` |

**Resource counts (`budget`, k = 2)**

| N | Qubits / side | CX per Trotter step, line / all-to-all | Link CZ (V + TFD copy) | F over links, 99.3 % / 99.9 % | Schmidt-load TFD CX | Payload by N ≥ 20n | Register (fp32) |
|---|---|---|---|---|---|---|---|
| 8 | 4 | 224 / 136 | 20 | 0.869 / 0.980 | 215 | 0 | 10 q, 8 KiB |
| 12 | 6 | 552 / 264 | 30 | 0.810 / 0.970 | 3,799 | 0 | 14 q, 128 KiB |
| 16 | 8 | 996 / 544 | 40 | 0.755 / 0.961 | 62,295 | 0 | 18 q, 2 MiB |
| 20 | 10 | 1,460 / 840 | 50 | 0.704 / 0.951 | 1,002,839 | 1 | 22 q, 32 MiB |
| 24 | 12 | 2,096 / 1,112 | 60 | 0.656 / 0.942 | 16,069,975 | 1 | 26 q, 512 MiB |
| 28 | 14 | 3,320 / 1,584 | 70 | 0.612 / 0.932 | 2.6 × 10⁸ | 1 | 30 q, 8 GiB |
| 32 | 16 | 4,248 / 1,912 | 80 | 0.570 / 0.923 | 4.1 × 10⁹ | 1 | 34 q, 128 GiB |

Every V term holds L qubit N/2 - 1 and R qubit N/2, so all of V can cross on one link; the l-coupler count is not the limit.

**Measured (β = 4, μ = ±12, t from 0 to 6 at 0.4, CPU)**

| Requirement | Model 1 | SYK N = 8, k = 2, 20 seeds | SYK N = 12, k = 2, 20 seeds | SYK N = 16, k = 2, 2 seeds |
|---|---|---|---|---|
| Trotter steps r | 1 (terms commute) | median 3 (2 to 6) | median 7 (4 to 9) | 9, 10 |
| Logical CX per run (REQ-HAM-03, before routing) | 179 | 1,363 (835 to 2,371) | 6,699 (3,315 to 9,003) | 14,947, 15,379: **over 10,000** |
| TFD entanglement (bits) | 3.21 | 3.25 to 3.84 | 4.64 to 5.43 | 6.78, 6.89 |
| REQ-VER-02: mean I(-12) / I(+12) at the ensemble peak | one instance | 0.378 / 0.289 at t 4.0, z 7.4: **pass** | 0.320 / 0.203 at t 3.6, z 15.4: **pass** | |
| REQ-VER-04: best F_avg(-12) | 0.6773 | 0.724 | 0.698 | |
| REQ-VER-01: pairs with \|F\| ≥ 0.5 after t = 4 (t ≤ 8) | 95 %, max 1.000: **fail** | 29 %, max 0.948: **fail** | 22 %, max 0.787: **fail** | |
| REQ-ENT-02: payload allowed | 0 | 0 | 0 | 0 |
| Seconds per seed (2 cores) | 1 | 1 | 37 | about 360 |

| Finding | Numbers |
|---|---|
| Sparse SYK carries the sign asymmetry the spec asks for, across disorder | z 7.4 (N = 8) and 15.4 (N = 12) over 20 seeds each |
| OTOC revivals shrink with N but are still there at N = 12 | largest late \|F\| 1.000 (Model 1), 0.948 (N = 8), 0.787 (N = 12) |
| The gate budget runs out between N = 12 and N = 16 | 6,699 median at N = 12; 14,947 and 15,379 at N = 16, all-to-all and before routing |
| REQ-ENT-02 needs N ≥ 20 for one payload qubit | so no N that fits REQ-HAM-03 can carry a payload: Tier 1 as specified cannot meet ENT-02, HAM-02 and HAM-03 together |
| `TFDPrep`'s Schmidt load does not scale | 3,799 CX at N = 12, 62,295 at N = 16, 10⁶ at N = 20; a scalable TFD preparation decides the Tier-1 budget |

**Records.** `--out` appends JSONL lines, each with `test` and `when`:

| `test` | Written by | One line per | Fields beyond the command's options |
|---|---|---|---|
| `stargate_budget` | `budget` | N, k | the `budget` columns (`step_cx_line`, `step_cx_a2a`, `V_local_cx`, `V_link_cz`, `V_common_qubits`, `tfd_schmidt_cx`, `link_cz`, `link_fidelity`, `n_max_payload`, `register_qubits`, `register_bytes_fp32`) |
| `stargate_run` | `run` | seed | `r`, `trotter_err`, `S_TFD`, `cx_logical`, `cx_link`; with curves `t`, `I_neg`, `I_pos`, `F_neg`, `F_pos`; `topology` |
| `stargate_otoc` | `otoc` | Majorana pair | `seed`, `i`, `j`, `t`, `F` |

`topology` (`sg_topology`) holds the run's interaction hypergraph (`terms`, `majorana_degree`), the qubit `roles`, each qubit's Pauli `load` (H terms whose string touches it), `V_common` (the qubits every V term holds: L{h-1} and R0) and `couplers`: every qubit pair the compiled protocol couples, with its CX count per run and class (`L`, `R`, `cross`, `message`).

**Views (`nighthawk-stargate-qrack.py`).** Stargate records are harvested from `*.jsonl` or given with `--stargate` (several files per flag).

| View | Shows |
|---|---|
| 30 stargate: I_PT(t), both signs | per ensemble, every Hamiltonian instance thin, mean +- sd bold for mu < 0 and mu > 0, the ensemble peak with dI and z (REQ-VER-02); F_avg(t) against 2/3 below |
| 31 stargate: requirements vs N | logical CX per run against 10,000, Trotter steps, z against 5, best F_avg against 2/3, TFD entanglement against N/2, the payload REQ-ENT-02 allows; a dot per seed, the median ringed |
| 32 stargate: OTOC decay | every pair, mean and min-max band, the late window (`--sg-late`) and revival threshold (`--sg-revival`) with REQ-VER-01's verdict |
| 33 stargate: resource budget | CX per Trotter step (line, all-to-all), TFD preparation CX, l-coupler CZ with the product fidelity at 99.3 / 99.9 %, exact memory against `--vram-gb` and six dies |
| 34 stargate: topology | one run (`--sg-model`, `--sg-N`, `--sg-seed`; default the largest N, seed 0): chip A (Q, P, L) over chip B (R, mirrored so R0 sits under L{h-1}), each qubit by role and Pauli load, every coupled pair by CX count and class, the V qubits ringed; the hypergraph on the Majoranas; CX per coupler class |
| `--stargate-poster FILE` | one page (24 x 16.5 in): stat tiles, the largest ensemble's I_PT(t), CX / z / F_avg / payload against N, view 34's register, the OTOC, the hypergraph, TFD and memory budget, "How this was measured" (`--poster-note`) and the commands |
| `--table FILE` | also `FILE_stargate.csv` (one row per run: peaks, best F, r, CX) and the ensemble summary |

```bash
python3 nighthawk-stargate-qrack.py --stargate erepr/stargate/*.jsonl --figs 30-34 --save plots
python3 nighthawk-stargate-qrack.py --stargate erepr/stargate/*.jsonl --stargate-poster stargate.png --poster-note "Host: 6x V340 8 GB"
python3 nighthawk-stargate-qrack.py --stargate erepr/stargate/*.jsonl --figs 34 --sg-N 12 --sg-seed 3 --save plots
```

**PyQrack's QTensorNetwork layer on deep runs.** The `QrackSimulator` constructor always enables it. On this workload it loses accuracy with depth: one e^{-iHt} at N = 8 (10 qubits), 128 Trotter steps (8,192 Pauli exponentials), is 4.2 × 10⁻² from exact with the layer and 9.3 × 10⁻⁶ without (the selftest prints both). At 8 steps both are 2.2 × 10⁻⁴. `sg_sim` builds the default stack without it through `init_count_type`. `ExactEngine` uses the constructor; `erepr`'s routed circuits (about 1,000 CZ) still match the reference to 2.6 × 10⁻⁷.

```bash
python3 nighthawk_qrack.py erepr stargate selftest
python3 nighthawk_qrack.py erepr stargate budget --N 8 12 16 20 24 28 32 --k 2 4
python3 nighthawk_qrack.py erepr stargate budget --N 8 12 16 20 24 28 32 --k 2 4 --out erepr/stargate/budget.jsonl
python3 nighthawk_qrack.py erepr stargate run --N 12 --k 2 --seeds 20 --out erepr/stargate/n12k2.jsonl
python3 nighthawk_qrack.py erepr stargate run --N 16 --k 2 --seeds 20 --gpu --out erepr/stargate/n16k2.jsonl
python3 nighthawk_qrack.py erepr stargate run --N 20 --k 2 --seeds 20 --trotter-only --gpu
python3 nighthawk_qrack.py erepr stargate otoc --N 12 --k 2 --seeds 3 --pairs 6 --out erepr/stargate/otoc.jsonl
```

## 4. The free-probability classical algorithm: `erepr stargate fp`

Ding, King and Schuster [[13]](#ref-13) compute the spectral amplitude, partition function, thermal values, TOCs and OTOCs of sparse random Pauli Hamiltonians classically in (1/eps)^(2+o(1)), the quantum simulation's own scaling, on the sparse Pauli model proposed for average-case quantum advantage [[14]](#ref-14). The `fp` group carries every option of the paper for this device and runs its `syk` command on the device's own H_L (`sg_sparse_syk`, `SgSplit`, same seeds as `run`). Reference document: [`README-freeprob.md`](README-freeprob.md).

| Command | Does |
|---|---|
| `budget --stargate` | Table 1, quantum (qubitization [[15]](#ref-15)) and state-vector costs, error floor and theorem conditions, with the H_L sizes of `erepr stargate budget` |
| `cumulants`, `loops` | exact moments, free cumulants and their decay; loop census and the compressed register [[16]](#ref-16) |
| `amp`, `thermal` | spectral amplitude, log Z(beta), <A>_beta per cutoff l |
| `spiked` | H + lambda Q, the instance's transition lambda_c and its cube-root cusp |
| `toc`, `otoc` | two- and four-point resolvents on a contour (OTOC kept inside `devices/virtual`); other classical OTOC algorithms [[19]](#ref-19) [[20]](#ref-20) [[21]](#ref-21), the OTOC experiment they address [[22]](#ref-22) |
| `syk` | the device's H_L: q_eff, cumulants, free and q-Gaussian (double-scaled SYK [[11]](#ref-11) [[12]](#ref-12) [[10]](#ref-10)) predictions; other classical SYK algorithms [[17]](#ref-17) [[18]](#ref-18) |
| `crossover` | the small-precision regime against state vector on PyQrack (`sg_sim`) |
| `selftest` | 16 checks against dense matrices, sparse typicality, PyQrack and `SgSplit` |

| View (`nighthawk-stargate-qrack.py --stargate FILE`) | Shows |
|---|---|
| 35 stargate fp: amplitude per cutoff | instance fluctuation and error per l against t |
| 36 stargate fp: free cumulants | \|kappa_k\| against k, Pauli model and H_L |
| 37 stargate fp: spiked density | densities per lambda, lambda_c and the cusp exponent |
| 38 stargate fp: TOC / OTOC | each l against the reference |
| 39 stargate fp: H_L predictors | q_eff and predictor errors against N |

| Finding | Numbers |
|---|---|
| The algorithm reproduces the paper inside t = o(n / log n) | n = 12, m = 80, t <= 5: error 0.010, 0.002, 7.4e-04, 1.7e-04 for l = 2, 4, 6, 8 |
| Thermal values and correlators follow | <A>_beta error at beta = 8: 4.8e-03 (l = 2) to 7.0e-05 (l = 6); OTOC at t = 0.5: -0.54910 (l = 4) against -0.54915 exact |
| The device's H_L is outside Theorem 1 | m = 4n terms against m = Omega(n^3); \|kappa_6\| 0.05 to 0.40 on the device's instances; late-time errors 0.005 to 0.095 by N and predictor |
| Below the floor only state vector is known | floor e^(-m / (4 e C)); c = 0.265 at C = 0.5, against the paper's 1/4 threshold for a polynomial quantum advantage |

```bash
python3 nighthawk_qrack.py erepr stargate fp selftest
python3 nighthawk_qrack.py erepr stargate fp budget --stargate
python3 nighthawk_qrack.py erepr stargate fp syk --Ns 12 16 20 24 --k 2 --seeds 3 --out fp/syk.jsonl
python3 nighthawk-stargate-qrack.py --stargate fp/*.jsonl --figs 35-39 --save fp/plots
```

## 5. Verification status

| Check | Result |
|---|---|
| `erepr stargate selftest` | 13 / 13, 2 s (pyqrack-cpu 2.32.0, Qiskit not needed) |
| `erepr stargate fp selftest` | 16 / 16, 44 s (pyqrack-cpu 2.32.0, 2 cores) |

## 6. First run

```bash
python3 nighthawk_qrack.py erepr stargate selftest
python3 nighthawk_qrack.py erepr stargate fp selftest
python3 nighthawk_qrack.py erepr stargate budget --N 8 12 16 20 24 28 32 --k 2 4
python3 nighthawk_qrack.py erepr stargate fp budget --stargate
```

## 7. References

Every arXiv identifier, title and author list below was checked against the arXiv API (export.arxiv.org) on 29 Nov 2026; journals are the ones arXiv records (journal reference or DOI). A title search finds no arXiv version of [3], so its DOI is given (checked to resolve to the Nature article).

### 7.1 ER=EPR and traversable wormholes

<a id="ref-1"></a>[1] J. Maldacena, L. Susskind, *Cool horizons for entangled black holes*, Fortsch. Phys. (2013). [arXiv:1306.0533](https://arxiv.org/abs/1306.0533)

<a id="ref-2"></a>[2] P. Gao, D. L. Jafferis, A. C. Wall, *Traversable wormholes via a double trace deformation*, JHEP 12 (2017) 151. [arXiv:1608.05687](https://arxiv.org/abs/1608.05687)

<a id="ref-3"></a>[3] D. Jafferis, A. Zlokapa, J. D. Lykken, D. K. Kolchmeyer, S. I. Davis, N. Lauk, H. Neven, M. Spiropulu, *Traversable wormhole dynamics on a quantum processor*, Nature 612, 51 (2022). [doi:10.1038/s41586-022-05424-3](https://doi.org/10.1038/s41586-022-05424-3)

<a id="ref-4"></a>[4] B. Kobrin, T. Schuster, N. Y. Yao, *Comment on "Traversable wormhole dynamics on a quantum processor"* (2023). [arXiv:2302.07897](https://arxiv.org/abs/2302.07897)

<a id="ref-5"></a>[5] D. Jafferis, A. Zlokapa, J. D. Lykken, D. K. Kolchmeyer, S. I. Davis, N. Lauk, H. Neven, M. Spiropulu, *Comment on "Comment on 'Traversable wormhole dynamics on a quantum processor'"* (2023). [arXiv:2303.15423](https://arxiv.org/abs/2303.15423)

<a id="ref-6"></a>[6] T. Schuster, B. Kobrin, P. Gao, I. Cong, E. T. Khabiboulline, N. M. Linke, M. D. Lukin, C. Monroe et al., *Many-body quantum teleportation via operator spreading in the traversable wormhole protocol*, Phys. Rev. X 12, 031013 (2022). [arXiv:2102.00010](https://arxiv.org/abs/2102.00010)

### 7.2 SYK, sparse SYK, double-scaled SYK

<a id="ref-7"></a>[7] S. Sachdev, J. Ye, *Gapless spin-fluid ground state in a random quantum Heisenberg magnet*, Phys. Rev. Lett. 70, 3339 (1993). [arXiv:cond-mat/9212030](https://arxiv.org/abs/cond-mat/9212030)

<a id="ref-8"></a>[8] J. Maldacena, D. Stanford, *Comments on the Sachdev-Ye-Kitaev model*, Phys. Rev. D 94, 106002 (2016). [arXiv:1604.07818](https://arxiv.org/abs/1604.07818)

<a id="ref-9"></a>[9] S. Xu, L. Susskind, Y. Su, B. Swingle, *A sparse model of quantum holography* (2020). [arXiv:2008.02303](https://arxiv.org/abs/2008.02303)

<a id="ref-10"></a>[10] V. Narovlansky, H. Verlinde, *Double-scaled SYK and de Sitter holography* (2023). [arXiv:2310.16994](https://arxiv.org/abs/2310.16994)

<a id="ref-11"></a>[11] M. Berkooz, O. Mamroud, *A cordial introduction to double scaled SYK* (2024). [arXiv:2407.09396](https://arxiv.org/abs/2407.09396)

<a id="ref-12"></a>[12] H. W. Lin, *The bulk Hilbert space of double scaled SYK*, JHEP 11 (2022) 060. [arXiv:2208.07032](https://arxiv.org/abs/2208.07032)

### 7.3 Free probability and classical simulation of random Hamiltonians

<a id="ref-13"></a>[13] M. Ding, R. King, T. Schuster, *Classical algorithms for sparse random Hamiltonians via free probability* (2026). [arXiv:2611.33128](https://arxiv.org/abs/2611.33128)

<a id="ref-14"></a>[14] C.-F. Chen, A. M. Dalzell, M. Berta, F. G. S. L. Brandão, J. A. Tropp, *Sparse random Hamiltonians are quantumly easy*, Phys. Rev. X 14, 011014 (2024). [arXiv:2302.03394](https://arxiv.org/abs/2302.03394)

<a id="ref-15"></a>[15] G. H. Low, I. L. Chuang, *Hamiltonian simulation by qubitization*, Quantum 3, 163 (2019). [arXiv:1610.06546](https://arxiv.org/abs/1610.06546)

<a id="ref-16"></a>[16] L. G. Gunderman, A. J. Jena, L. Dellantonio, *Minimal qubit representations of Hamiltonians via conserved charges* (2023). [arXiv:2308.01986](https://arxiv.org/abs/2308.01986)

<a id="ref-17"></a>[17] B. Swingle, *Single-instance observables in the Sachdev-Ye-Kitaev model* (2026). [arXiv:2609.16130](https://arxiv.org/abs/2609.16130)

<a id="ref-18"></a>[18] A. Schmidhuber, A. Zlokapa, *Polynomial-time classical algorithms for mean-field models up to the glass transition* (2026). [arXiv:2610.06807](https://arxiv.org/abs/2610.06807)

### 7.4 OTOCs: classical algorithms and experiment

<a id="ref-19"></a>[19] Y. Liu, Y. Quek, S. Vardhan, T. Zhou, *An efficient classical algorithm for OTOCs in chaotic quantum dynamics* (2026). [arXiv:2611.12773](https://arxiv.org/abs/2611.12773)

<a id="ref-20"></a>[20] L. Lewis, A. A. Mele, R. de Wolf, J. R. McClean, A. Abbas, *A provably efficient classical algorithm for simulating OTOC(1) in 1D* (2026). [arXiv:2611.24640](https://arxiv.org/abs/2611.24640)

<a id="ref-21"></a>[21] T. Schuster, A. Elben, *Probing the classical complexity of quantum dynamics experiments* (2026). [arXiv:2609.31830](https://arxiv.org/abs/2609.31830)

<a id="ref-22"></a>[22] D. A. Abanin, R. Acharya, L. Aghababaie-Beni et al. (Google Quantum AI), *Constructive interference at the edge of quantum ergodic dynamics* (2025). [arXiv:2506.10191](https://arxiv.org/abs/2506.10191)
