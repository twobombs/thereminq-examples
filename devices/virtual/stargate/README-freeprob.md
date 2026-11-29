# erepr stargate fp: the free-probability classical algorithm on the virtual ER-GATE device

Every option of Ding, King and Schuster, *Classical algorithms for sparse random Hamiltonians via free probability* (arXiv:2611.33128), as the `fp` group of `erepr stargate`: the four-step algorithm, its operator-valued extension (thermal values, spiked model, TOC, OTOC), the budget and crossover of its appendix, and the double-scaled SYK route the paper names as next, applied to the ER-GATE side Hamiltonian H_L.

| | |
|---|---|
| Commands | `python3 nighthawk_qrack.py erepr stargate fp COMMAND` (numpy, scipy; PyQrack for references) |
| Views | 35 to 39 of `nighthawk-stargate-qrack.py` (`--stargate FILE`) |
| Names | `fp_`, `Fp` and `cmd_fp_` prefixes in `nighthawk_qrack.py` (section 4 of README.md) |
| Paper | arXiv:2611.33128v1, 24 Nov 2026: Theorems 1 and 2, Table 1, sections 3.3 and 3.4, the small-precision appendix |
| Model | sparse Pauli model H = m^(-1/2) sum J_i P_i (Chen et al.), the spiked model H + lambda Q, and q = 4 SYK: the device's own sparse H_L (`sg_sparse_syk`, `SgSplit` L strings; a seed is the same instance as in `run` and `otoc`) or dense |
| References | dense diagonalisation (n <= 12), sparse typicality with `expm_multiply` (n <= 20), PyQrack Hadamard test (any n the host holds) |
| Acceleration | CPU numpy; PyQrack OpenCL with `--gpu`, CPU otherwise. No CUDA. |
| PyQrack stack | `sg_sim`: `QrackSimulator` without the QTensorNetwork layer |
| OTOC | in scope here because the device is virtual; the `fp` group lives only in `devices/virtual/stargate` |
| Records | `--out FILE` appends JSONL lines with `test` and `when` |
| Versions measured | Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pyqrack-cpu 2.32.0, 2 CPU cores |

## 1. Commands

`python3 nighthawk_qrack.py erepr stargate fp COMMAND -h` lists every option; `erepr stargate fp -h` the group.

| Command | Does | Paper |
|---|---|---|
| `budget` | Table 1 runtimes per observable, Pauli operations n C(m, l), quantum gate counts with and without amplitude estimation, state-vector cost, error floor, theorem conditions; `--stargate` adds the ER-GATE H_L sizes | Table 1, section 2.2, appendix |
| `cumulants` | exact moments tau(H^k) by H^(k/2) in the Pauli basis, free cumulants, fitted C in (C k / m)^(k/4); `--mc S` the Monte Carlo moment estimator | Eq. (8), (12), step 1, discussion |
| `loops` | census of loops (products of L distinct terms proportional to I) against C(m, L) 4^-n; GF(2) rank, commutation rank, compressed register | loop-free approximation, appendix |
| `amp` | spectral amplitude Tr e^{-iHt} per cutoff l by the Fock-space walk, against a reference | section 3.3, Theorem 1 |
| `thermal` | log Z(beta) (Fock walk and contour) and <A>_beta for a term A of H | Theorem 1 items 2, 3 |
| `spiked` | H + lambda Q: colour cumulants, C^2-valued resolvent, density of states, spectral amplitude; `--find-cusp` bisects the instance's transition lambda_c and fits the density exponent there | Theorem 2, section 3.4 |
| `toc` | Tr(A(t) A rho_beta) by a two-point resolvent on a contour | Theorem 1 item 4 |
| `otoc` | Tr(A(t) B A(t) B rho_beta) by a four-point resolvent, A and B commuting or anticommuting | Theorem 1 item 5 |
| `syk` | H_L of the device: q_eff, cumulants, free-cumulant, q-Gaussian (double-scaled SYK) and free-tail predictions | discussion (SYK, q-Gaussian algebras) |
| `crossover` | the regime m = 2n, small eps: cumulant cost against state vector on the compressed register; `--qrack` times a Trotter step | appendix, Fig. 7 |
| `selftest` | 16 checks (section 5) | |

Views in `nighthawk-stargate-qrack.py`:

| View | Shows |
|---|---|
| 35 stargate fp: amplitude per cutoff | the instance's fluctuation about the semicircle, reference and each l; \|Z_pred - Z_ref\| per l with the reference's standard error, the window t < n / log n shaded, the 2^(-n/2) floor |
| 36 stargate fp: free cumulants | \|kappa_k\| against k with the fitted (C k / m)^(k/4); the device's H_L by N |
| 37 stargate fp: spiked density | density of states per lambda (highest l); lambda_c and the exponent of rho at E = 0 per l |
| 38 stargate fp: TOC / OTOC | every cutoff against the reference over t |
| 39 stargate fp: H_L predictors | q_eff against N; median error of each predictor per window |

## 2. The algorithm as implemented

| Step | Paper | Here |
|---|---|---|
| 1. moments to order l | H^(k/2) = sum_R c_R R, tau(H^k) = sum_R c_R^2 | `fp_moments_exact`: packed (x, z) strings, products with phases i^(\|x1z1\| + \|x2z2\| - \|x3z3\| + 2\|z1x2\|), merged by sort |
| 2. free cumulants | moment-cumulant relation, Eq. (11), inverted | `fp_free_cumulants` (recursion on powers of the moment series) |
| 3. high moments | cumulants beyond l set to zero | implicit in step 4 |
| 4. sum | Tr e^{-iHt} = <0\| e^{-i H_eff t} \|0>, H_eff = a^dag + sum kappa_k a^(k-1) | `fp_fock_amp`, `fp_fock_Z`: Fock dimension about 1.5 e max(t, beta) + 40, a uniform t grid stepped by one propagator |
| colour cumulants | words in H interleaved with Q, colour = commutation with Q | `fp_colour_moments`: tau(H_g1 ... H_gk) for colour words by half-words in the Pauli basis; `fp_joint_free_cumulants` over even non-crossing partitions |
| generalised moment-cumulant relation | operator-valued free probability | `FpBAlg` (algebra of Q, or of A and B: dimension 2 or 4), `FpRTransform` (B-valued cumulants as coordinate tensors with the twists sigma_h), `FpFreeEngine.solve`: G = (z - lambda Q - R(G))^(-1) by Newton with continuation in Im z |
| thermal values | A in H as a spike of strength J_A / sqrt(m) on H without A | `cmd_fp_thermal`: tau(A e^{-beta H}) and tau(e^{-beta H}) on one contour |
| TOC, OTOC | colourings of 2 and 4 insertions | `FpFreeEngine.multipoint`: fully matricial resolvent, upper-bidiagonal in M_p(B); blocks solved by interval length (linear in the newest block), the (1, p) block chunked over z_1; p-fold trapezoid on an ellipse |

The contour is an ellipse with foci at +-c (c = 1.04 times the bound 2.1 sqrt(kappa_2) + \|lambda\|). Its rho is the one with the fewest nodes among those whose growth e^{growth} of the integrand keeps round-off (1e-16 e^{growth}) under 1.2e-10; the node count follows from e^{growth} rho^{-N} at the target.

The B-valued cumulant formula (colour words with joint free cumulants and twists by the cumulative colour) is checked against exact resolvents of the spiked model (selftest 8): the error ratio between z = 6i and z = 12i is 38, 120, 380 for l = 2, 4, 6, against 2^(l+3) = 32, 128, 512 for a truncation entering at moment order l + 2.

## 3. Measured

### 3.1 Free cumulants, n = 18, m = 80 (`cumulants`)

| Seed | kappa_4 | kappa_6 | kappa_8 | fitted C | Terms of H, H^2, H^3, H^4 | Seconds |
|---|---|---|---|---|---|---|
| 0 | -0.0231 | 0.0026 | -3.2e-05 | 0.19 | 80, 1,564, 41,238, 391,982 | 1.2 |
| 1 | -0.0225 | 0.0043 | -0.0044 | 0.47 | 80, 1,565, 41,316, 392,563 | 1.2 |
| 2 | -0.0269 | -0.0107 | 0.0028 | 0.57 | 80, 1,558, 41,080, 388,190 | 1.1 |

kappa_2 = 1 and the odd moments vanish (no loops at n = 18). kappa_4 is about -1.9/m: the four-fold collision diagram gives -1/m, the crossing pairing an O(1/m) fluctuation. `budget` and `crossover` default to C = 0.5.

### 3.2 Spectral amplitude (`amp`), max \|Z_pred - Z_ref\| per window

n = 12, m = 80, dense reference (128 s):

| l | t in [0, 5] | [5, 10] | [10, 40] | [40, 100] | Seconds |
|---|---|---|---|---|---|
| 2 (semicircle) | 0.010 | 0.004 | 0.003 | 0.005 | 0.23 |
| 4 | 0.002 | 0.001 | 0.002 | 0.005 | 0.23 |
| 6 | 7.4e-04 | 7.4e-04 | 0.002 | 0.005 | 0.21 |
| 8 | 1.7e-04 | 6.3e-04 | 0.002 | 0.005 | 0.27 |

n = 18, m = 80, sparse typicality reference over 6 states (899 s, standard error 0.001):

| l | t in [0, 10] | [10, 40] | [40, 100] |
|---|---|---|---|
| 2 (semicircle) | 0.010 | 0.004 | 0.003 |
| 4 | 0.002 | 0.002 | 0.002 |
| 6 | 0.001 | 0.002 | 0.002 |
| 8 | 0.001 | 0.002 | 0.002 |

| Finding | Numbers |
|---|---|
| Inside the theorem's window the error falls with l | n = 12, t <= 5: 0.010, 0.002, 7.4e-04, 1.7e-04 for l = 2 to 8 |
| Past it, one instance's discrete spectrum takes over | late-time error 0.005 at n = 12 (2^(-n/2) = 0.016) and 0.002 at n = 18 (2^(-9) = 0.002), the same for every l; the theorem covers t = o(n / log n), 4.8 and 6.2 here |
| Step 4 costs nothing | 0.2 s for 401 times to t = 100 |
| The n = 18 reference is the limit | 6 random states give 0.001 standard error, the size of the l >= 4 errors |

![amplitude](fp/plots/35_fpa.png)

### 3.3 Thermal values, n = 12, m = 80 (`thermal`), A = term 0 (coefficient -0.112)

\|log Z_pred - log Z_ref\| and \|<A>_pred - <A>_ref\|:

| beta | l = 2: log Z, Fock / contour | <A> | l = 4: log Z, Fock / contour | <A> | l = 6: log Z, Fock / contour | <A> |
|---|---|---|---|---|---|---|
| 0.5 | 5.5e-05 / 4.7e-05 | 2.0e-06 | 0 / 0 | 0 | 0 / 0 | 0 |
| 2 | 6.4e-03 / 5.4e-03 | 4.2e-04 | 1.6e-04 / 1.8e-04 | 2.1e-05 | 0 / 1.0e-05 | 9.0e-06 |
| 4 | 0.031 / 0.026 | 2.0e-03 | 2.1e-03 / 2.4e-03 | 1.5e-04 | 1.2e-04 / 1.8e-04 | 2.2e-05 |
| 8 | 0.097 / 0.080 | 4.8e-03 | 0.011 / 0.013 | 2.4e-04 | 1.7e-03 / 2.3e-03 | 7.0e-05 |

Zeros are below the six printed digits. The contour value carries the spike structure of A exactly; the Fock value uses the univariate cumulants of H.

### 3.4 Spiked model, n = 12, m = 80 (`spiked`), Q a fixed random string

Colours against Q: 34 terms commute, 46 anticommute.

| lambda | l | rho(0) | t in [0, 5] | [5, 10] | [10, 30] | Seconds |
|---|---|---|---|---|---|---|
| 0.5 | 2 | 0.257 | 0.006 | 0.004 | 0.004 | 0.5 |
| 0.5 | 4 | 0.259 | 0.002 | 0.001 | 0.003 | 1.1 |
| 0.5 | 6 | 0.260 | 5.5e-04 | 0.002 | 0.003 | 2.8 |
| 0.85 | 2 | 3.5e-04 | 0.005 | 0.006 | 0.005 | 0.7 |
| 0.85 | 4 | 0.069 | 0.003 | 0.003 | 0.004 | 1.2 |
| 0.85 | 6 | 0.069 | 6.9e-04 | 0.003 | 0.004 | 3.4 |
| 1.5 | 2 | 2e-10 (gap) | 0.007 | 0.009 | 0.008 | 0.6 |
| 1.5 | 4 | 2e-10 (gap) | 0.003 | 0.005 | 0.007 | 1.3 |
| 1.5 | 6 | 2e-10 (gap) | 5.7e-04 | 0.007 | 0.006 | 3.2 |

The instance's transition (`--find-cusp`):

| l | lambda_c | slope of log rho near E = 0 at lambda_c |
|---|---|---|
| 2 | 0.850 | 0.329 |
| 4 | 0.872 | 0.332 |
| 6 | 0.874 | 0.338 |

| Finding | Numbers |
|---|---|
| The algorithm is as accurate at the transition as away from it (Theorem 2) | t <= 5 errors 5.5e-04, 6.9e-04, 5.7e-04 at lambda = 0.5, 0.85, 1.5 for l = 6 |
| The cusp keeps its cube-root exponent | slopes 0.329 to 0.338 against 1/3 |
| The transition moves with the instance's colour balance | lambda_c = 0.87 here, against 1 in the GUE limit; 34 / 46 commute / anticommute instead of half and half |

![spiked](fp/plots/37_fps.png)

### 3.5 TOC, n = 12, m = 80, A = Z0, beta = 0 (`toc`)

| l | Nodes, rho | t = 0.5 | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| 2 | 142, 1.30 | 0.73288 | 0.23886 | -0.01113 | 0.00464 | -3.78e-04 | 2.27e-04 |
| 4 | 142, 1.30 | 0.73326 | 0.24257 | -0.00839 | 0.00466 | -5.65e-04 | 2.38e-04 |
| 6 | 142, 1.30 | 0.73326 | 0.24254 | -0.00880 | 0.00470 | -6.33e-04 | 2.59e-04 |
| exact | | 0.73326 | 0.24254 | -0.00917 | 0.00439 | -5.87e-04 | 3.29e-04 |

0.04 to 0.16 s per l for all six times.

### 3.6 OTOC, n = 12, m = 80, beta = 0 (`otoc`)

A = Z0, B = X0 (anticommuting):

| l | Nodes, rho | Seconds | t = 0.5 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|---|
| 2 | 64, 1.66 | 12 | -0.55278 | -0.07039 | -0.00129 | -3.68e-04 | -4.49e-05 |
| 4 | 64, 1.66 | 40 | -0.54910 | -0.05234 | 0.00724 | -5.14e-04 | -3.67e-05 |
| exact | | | -0.54915 | -0.05343 | 0.00512 | -9.44e-04 | 1.79e-04 |

A = Z0, B = X1 (commuting):

| l | Nodes, rho | Seconds | t = 0.5 | 1 | 1.5 | 2 | 3 |
|---|---|---|---|---|---|---|---|
| 2 | 64, 1.66 | 12 | 0.50630 | 0.03275 | -5.87e-04 | -2.41e-04 | -6.59e-05 |
| 4 | 64, 1.66 | 39 | 0.50514 | 0.02551 | -0.00590 | -2.28e-04 | -8.92e-05 |
| exact | | | 0.50511 | 0.02461 | -0.00809 | -6.99e-04 | 1.68e-04 |

The four-point solve costs N^4 small linear solves (64^4 = 1.7e7 here); `--ells 6` is accepted and was not timed. Late values (t >= 2, \|F\| < 1e-3) are where the n = 12 instance's own fluctuations dominate.

### 3.7 The ER-GATE side Hamiltonian H_L (`syk`), unit variance, l = 8

The sparse rows are the device's own H_L, seeds 0 to 2 (the instances `erepr stargate run --model syk` uses). q_eff = tau(H^4) - 2: 0 is the paper's free point, 1 the Gaussian (commuting terms). Errors: max over the three predictors (free cumulants, q-Gaussian tail, free tail) for t in [0, 2]; median over seeds for t in [2, 6].

| N (qubits) | Model | Terms | Seeds | q_eff | \|kappa_6\| | \|kappa_8\| | t in [0, 2] | [2, 6]: semicircle / free cumulants / q-Gaussian / free tail |
|---|---|---|---|---|---|---|---|---|
| 12 (6) | sparse, k = 2 | 24 | 3 | -0.09 to 0.02 | 0.05 to 0.21 | 0.13 to 0.42 | 7.1e-05 | 0.160 / 0.095 / 0.039 / 0.062 |
| 16 (8) | sparse, k = 2 | 32 | 3 | -0.33 to 0.08 | 0.06 to 0.40 | 0.02 to 0.61 | 2.1e-04 | 0.080 / 0.031 / 0.032 / 0.042 |
| 20 (10) | sparse, k = 2 | 40 | 3 | -0.02 to 0.08 | 0.05 to 0.12 | 0.00 to 0.03 | 2.0e-05 | 0.039 / 0.007 / 0.022 / 0.006 |
| 24 (12) | sparse, k = 2 | 48 | 3 | 0.07 to 0.30 | 0.06 to 0.23 | 0.07 to 0.16 | 4.7e-05 | 0.078 / 0.020 / 0.031 / 0.005 |
| 12 (6) | dense | 495 | 2 | -0.09 to -0.08 | 0.03 to 0.04 | 0.00 to 0.02 | 1.0e-04 | 0.071 / 0.074 / 0.083 / 0.065 |
| 16 (8) | dense | 1,820 | 2 | -0.04 to -0.03 | 0.005 | 0.02 to 0.03 | 3.5e-05 | 0.018 / 0.011 / 0.018 / 0.014 |

| Finding | Numbers |
|---|---|
| H_L sits near the free point but its cumulants do not decay | q_eff from -0.33 to 0.30; \|kappa_6\| 0.05 to 0.40 and \|kappa_8\| up to 0.61, against 0.003 and 0.004 for the m = 80 Pauli model |
| Short times are exact from the moments, long times are not controlled | t <= 2 errors at most 2.1e-04 for every predictor; t in [2, 6] medians 0.005 to 0.095, depending on N and predictor |
| The device is outside Theorem 1 | m = k N = 4n terms against the theorem's m = Omega(n^3); kappa_6 about 0.1 at N = 24 (m = 48) corresponds to C about 1.7 and a floor near 0.07 |
| The q-Gaussian (double-scaled) continuation is the route the paper names; from N = 20 a flat free tail beats it | median [2, 6] errors 0.022 and 0.031 against 0.006 and 0.005 at N = 20 and 24; at N = 12 the q-Gaussian tail is ahead (0.039 against 0.062) |

### 3.8 Loops and the compressed register (`loops`)

| n, m | Loops L = 2, 3, 4, 5, 6 | Expected L = 6 | GF(2) rank | Commutation rank 2r | Centre c | Register r + c |
|---|---|---|---|---|---|---|
| 12, 80 | 0, 0, 0, 0, 18 | 17.9 | 24 | 24 | 0 | 12 |
| 18, 80 | 0, 0, 0, 0, 0 | 0.004 | 36 | 36 | 0 | 18 |
| 40, 80 | 0, 0, 0, 0, 0 | 2.5e-16 | 79 | 78 | 1 | 40 (39 x 2 sectors) |

n = 12 has its 18 six-loops in tau(H^6) and beyond, so the selftest and the n = 12 tables measure the algorithm with loops present; n = 18 is loop-free to order 6. At m = 2n = 80 the register compresses to m/2 = 40 qubits, the appendix's state-vector size.

### 3.9 Crossover (`crossover --qrack`), m = 2n, C = 0.5

| m | Register qubits | Floor e^(-m / (4 e C)) | l for eps = 1e-3 | Pauli ops at that l | 2^q | PyQrack s per Trotter step (CPU) |
|---|---|---|---|---|---|---|
| 16 | 7 | 0.053 | floor | - | 128 | 0.005 |
| 24 | 12 | 0.012 | floor | - | 4.1e+03 | 0.077 |
| 32 | 16 | 0.003 | floor | - | 6.6e+04 | 1.85 |
| 40 | 20 | 6.4e-04 | floor | - | 1.0e+06 | 42.7 |
| 48 | 24 | 1.5e-04 | 18 | 5.5e+11 | 1.7e+07 | - |

| Finding | Numbers |
|---|---|
| In the appendix regime the expansion reaches its floor before eps = 1e-3 up to m = 40 | state vector on the compressed register is then the only classical route |
| The floor exponent c = 1 / (4 e C ln 2) sits next to the paper's threshold 1/4 | c = 0.265 at C = 0.5; c < 1/4 (a polynomial quantum advantage below the floor) needs C > 0.53, inside the measured spread 0.19 to 0.57 |
| PyQrack cost per Trotter step doubles per qubit plus the controlled ladders | 1.85 s at 17 qubits, 42.7 s at 21 (ancilla included) |

The floor here is the simple optimum of (C l / m)^(l/4) at l = m / (e C); the paper's Fig. 7 uses the full diagram sums and heuristics that this script does not repeat.

### 3.10 Budget (`budget --stargate`), t = 5, eps = 1e-3, C = 0.5

| Case | l | Pauli ops n C(m, l) | Table 1 amplitude | Quantum gates / with AE | SV qubits | Floor | m >= n^3 | t < n / log n |
|---|---|---|---|---|---|---|---|---|
| Pauli n = 18, m = 80 | 10 | 2.4e+09 | 8.7e+09 | 6.4e+10 / 6.4e+07 | 18 | 4.1e-07 | no | yes |
| Pauli n = 18, m = 6,400 | 2 | 1.2e+05 | 4.0e+09 | 4.6e+13 / 4.6e+10 | 18 | 0 | yes | yes |
| Pauli n = 80, m = 80 | 10 | 1.1e+10 | 3.9e+10 | 2.9e+11 / 2.9e+08 | 40 | 4.1e-07 | no | yes |
| Pauli n = 80, m = 6,400 | 2 | 5.1e+05 | 1.8e+10 | 2.0e+14 / 2.0e+11 | 80 | 0 | no | yes |
| ER-GATE H_L, N = 8, k = 2 | floor | - | 4.8e+09 | 1.3e+09 / 1.3e+06 | 4 | 0.053 | no | no |
| ER-GATE H_L, N = 16, k = 2 | floor | - | 5.9e+09 | 7.2e+09 / 7.2e+06 | 8 | 0.003 | no | no |
| ER-GATE H_L, N = 24, k = 2 | 18 | 2.8e+11 | 7.2e+09 | 2.0e+10 / 2.0e+07 | 12 | 1.5e-04 | no | no |
| ER-GATE H_L, N = 32, k = 2 | 12 | 8.5e+09 | 8.4e+09 | 4.1e+10 / 4.1e+07 | 16 | 7.7e-06 | no | yes |

Table 1 runtimes take the O(1/log m) exponent as 1/log m and delta = 0.01. The ER-GATE rows use the generic C = 0.5; the measured H_L cumulants (3.7) correspond to C near 1.7, where every N here is at its floor. Fast matrix multiplication lowers the exponent of 1/eps to 2 omega / 3 (1.33 to 1.50) when 1/eps is subexponential in m; the paper's combinatorial conjecture lowers m = Omega(n^3) to m = Omega(n).

## 4. What it means for the ER-GATE device

| Question | Answer from these runs |
|---|---|
| Is the device's H_L classically easy by this paper? | Not by its theorem: m = 4n is far below m = Omega(n^3), and the cumulants of H_L do not decay (3.7). The registers that fit REQ-HAM-03 (N <= 12) are small enough for exact diagonalisation anyway. |
| Does the paper reach the observables the spec tests? | Yes in kind: REQ-VER-01 is an OTOC, REQ-ENT-01 a thermal state; `otoc` and `thermal` compute both for sparse Pauli Hamiltonians at polynomial cost, at the paper's accuracy inside t = o(n / log n). |
| Where would a larger ER-GATE stop being classically reproducible? | Below the floor (3.9): at precisions under e^(-m / (4 e C)) only state-vector simulation is known, at 2^(m/2); that is the window the appendix leaves open for a polynomial quantum advantage. |
| What does the spiked model add? | A phase transition is no harder (3.4): the same l gives the same error at lambda_c. The device's coupling V is a sum of N fixed strings, not one Q; the algebra here holds at most two fixed strings, so V itself is not modelled. |

## 5. Selftest (16 / 16, 44 s, 2 cores)

| # | Check | Measured |
|---|---|---|
| 1 | Pauli product and trace against dense matrices | 0 |
| 2 | moments by H^(k/2) against eigenvalues (n = 10, m = 30, k <= 8) | 5.7e-14 |
| 3 | moment-cumulant inversion round trip | 0 |
| 4 | non-crossing partitions are Catalan numbers | 1, 2, 5, 14, 42, 132, 429 |
| 5 | Fock walk at l = 2 is the semicircle 2 J1(2t)/t | 4.9e-16 |
| 6 | density Fourier transform equals the Fock walk (l = 6) | 6.7e-06 |
| 7 | colour cumulants without colours are the free cumulants | 1.1e-15 |
| 8 | spiked C^2-valued resolvent: error ratio z = 6i / 12i above 2^(l+2) | 38, 120, 380 for l = 2, 4, 6 |
| 9 | <A>_beta for a term of H: l = 6 closer than l = 2 | 9.3e-04 to 5.9e-06 |
| 10 | TOC: l = 4 closer than l = 2 | 2.9e-02 to 1.6e-02 |
| 11 | OTOC, anticommuting A, B: l = 4 closer than l = 2 | 3.4e-02 to 1.3e-02 |
| 12 | sparse typicality reference within 4 sigma of dense | max z 2.1 |
| 13 | PyQrack Hadamard test within 4 sigma of dense | max z 1.7 |
| 14 | compressed register: GF(2) rank <= 2n, commutation rank even | 20, 20 |
| 15 | SYK: {psi_a, psi_b} = delta_ab, Hermitian quartic strings | 210 terms |
| 16 | the sparse H_L equals `erepr stargate`'s (`sg_sparse_syk`, `SgSplit` L strings applied through `sg_mask`) for the same seed | 0, 24 terms |

Checks 9 to 11 run at n = 11, m = 30, where loops and kappa_k of order 0.1 keep l = 4 and 6 from reaching the n = 12, m = 80 accuracy of section 3.

## 6. Records

| `test` | Written by | Fields beyond the options |
|---|---|---|
| `fp_budget` | `budget` | `ell`, `classical_pauli_ops`, `table1_runtime` (per observable), `quantum_gates`, `quantum_gates_ae`, `sv_qubits`, `sv_time`, `floor`, `floor_c`, `below_floor`, `poly_advantage_window`, `thm_m_ge_n3`, `t_ok` |
| `fp_cumulants` | `cumulants` | `moments`, `kappa`, `C`, `sizes`, `seconds`; `mc`, `mc_err` with `--mc` |
| `fp_loops` | `loops` | `census`, `expected`, `gf2_rank`, `comm_rank`, `r`, `centre`, `qubits` |
| `fp_amp` | `amp` | `t`, `pred` per l, `semicircle`, `ref`, `ref_val`, `ref_err`, `kappa` |
| `fp_thermal` | `thermal` | `betas`, `pred` per l (`Z_contour`, `Z_fock`, `A`), `ref_Z`, `ref_A` |
| `fp_spiked` | `spiked` | `lam`, `ell`, `t`, `pred`, `E`, `rho`, `rho0`, `ref_val`, `counts` |
| `fp_spiked_cusp` | `spiked --find-cusp` | `ell`, `lambda_c`, `slope` |
| `fp_toc`, `fp_otoc` | `toc`, `otoc` | `t`, `pred` per l, `ref_val`; `anticommuting` for OTOC |
| `fp_syk` | `syk` | `q_eff`, `kappa`, `moments`, `pred_free`, `pred_qgauss`, `pred_freetail`, `ref_val`, `errors`, `windows` |
| `fp_crossover` | `crossover` | `qubits`, `C`, `eps`, `ell`, `ops`, `sv`, `floor`, `qrack_sec_per_trotter_step` |
| `fp_selftest` | `selftest` | `results` |

Complex arrays are stored as `{"re": [...], "im": [...]}`. The records behind sections 3 and 5 are in `fp/`, the PNGs of views 35 to 39 in `fp/plots/`.

## 7. Limits

| Limit | Where it shows |
|---|---|
| Loop-free assumption in the colour moments: words with an odd count of a colour, and words proportional to an element of B, are dropped | holds at n = 18 (no loops to length 6); at n = 12 the 18 six-loops enter the univariate moments exactly and the colour moments only where every colour count is even |
| One instance's discrete spectrum | late-time errors at 2^(-n/2) for every l (3.2) |
| Contour round-off grows as e^{growth} | the node choice caps it at 1.2e-10; OTOC beyond t of about 4 needs more nodes than the N^4 solve affords |
| Moments to l = 8 by default | H^5 at m = 80 has about 2.4e7 strings; l = 10 needs several GB |
| PyQrack `mcexp` | multi-qubit strings are applied as basis change, CNOT ladder and a controlled single-qubit Z exponential (`fp_qrack_cexp`): on pyqrack-cpu 2.32.0 a controlled XX string left the state unchanged in a check, ZX and single-qubit strings were applied |

## 8. First run

```bash
python3 nighthawk_qrack.py erepr stargate fp selftest
python3 nighthawk_qrack.py erepr stargate fp budget --stargate
python3 nighthawk_qrack.py erepr stargate fp cumulants --n 18 --m 80 --seed 0 --out fp/cumulants.jsonl
python3 nighthawk_qrack.py erepr stargate fp amp --n 12 --m 80 --t-max 100 --out fp/amp_n12_m80.jsonl
python3 nighthawk_qrack.py erepr stargate fp amp --n 18 --m 80 --t-max 100 --dt 0.5 --states 6 --out fp/amp_n18_m80.jsonl
python3 nighthawk_qrack.py erepr stargate fp thermal --n 12 --m 80 --out fp/thermal.jsonl
python3 nighthawk_qrack.py erepr stargate fp spiked --n 12 --m 80 --lams 0.5 0.85 1.5 --t-max 30 --windows 0:5 5:10 10:30 --find-cusp --out fp/spiked.jsonl
python3 nighthawk_qrack.py erepr stargate fp toc --n 12 --m 80 --out fp/toc.jsonl
python3 nighthawk_qrack.py erepr stargate fp otoc --n 12 --m 80 --ells 2 4 --out fp/otoc.jsonl
python3 nighthawk_qrack.py erepr stargate fp otoc --n 12 --m 80 --B X1 --ells 2 4 --out fp/otoc.jsonl
python3 nighthawk_qrack.py erepr stargate fp syk --Ns 12 16 20 24 --k 2 --seeds 3 --out fp/syk.jsonl
python3 nighthawk_qrack.py erepr stargate fp crossover --m 16 24 32 40 48 --qrack --max-qubits 20 --out fp/crossover.jsonl
python3 nighthawk-stargate-qrack.py --stargate fp/*.jsonl --figs 35-39 --save fp/plots
```

`--gpu` moves the PyQrack references to OpenCL; `--ref qrack` uses the Hadamard test for `amp` at any n. The records in `fp/` other than `syk.jsonl` and `selftest.jsonl` were written by the same code as a standalone script before the merge; the functions are unchanged apart from their prefixes and the SYK instance source.
