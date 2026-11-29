# Quantum oracle sketching on PyQrack (`qos/`)

Circuit-level runs of the streaming oracle construction from Zhao, Zlokapa, Neven, Babbush, Preskill, McClean and Huang, *Exponential quantum advantage in processing massive classical data*, [arXiv:2604.07639](https://arxiv.org/abs/2604.07639) (v2, 1 Oct 2026).

The paper's application figures (IMDb sentiment, PBMC scRNA-seq) take the quantum accuracy from exact LS-SVM and PCA solutions, on the grounds that the algorithm provably converges to them. Its Appendix A states that the ~60 logical qubit circuits were not simulated, and it lists circuit-level characterisation as future work. This module runs those circuits on PyQrack in two layers:

| Layer | Script | Content |
| --- | --- | --- |
| 1 | `qos_qrack.py` | Boolean phase-oracle sketch gate by gate, Bernstein-Vazirani and Forrelation on sketched oracles, the sketched register across QrackBridge patches, the ghost loom and the hard cut |
| 2 | `qos_linalg.py` | quantum state sketching, sparse-matrix block encodings from sketched oracles, and the LS-SVM and PCA pipelines run end to end through QSVT |

## Files

| File | Content |
| --- | --- |
| `qos_qrack.py` | layer 1 (`oracle`, `stream`, `bv`, `forr`, `seam`, `selftest`) |
| `qos_linalg.py` | layer 2 (`state`, `blockenc`, `lssvm`, `pca`, `seams`, `refcheck`, `selftest`) |
| `qos_tables.py` | markdown tables from the layer 1 JSONL records |
| `data/*.jsonl` | layer 1 records |
| `data2/*.jsonl` | layer 2 records |
| `data/tables.md` | full table dump of `data/*.jsonl` |

## Requirements and quick start

```bash
pip install pyqrack numpy scipy      # OpenCL build; pyqrack-cpu also works
python3 qos_qrack.py selftest        # 11 mechanics checks
python3 qos_qrack.py oracle --n 8 12 16 --ratio 4 16 64 256 1024 --trials 16 --out data/oracle.jsonl
python3 qos_qrack.py stream --n 8 10 12 14 --ratio 16 64 --out data/stream.jsonl
python3 qos_qrack.py bv     --n 10 --ratio 1 4 16 64 --trials 32 --out data/bv.jsonl
python3 qos_qrack.py forr   --n 8 --ratio 4 16 64 --trials 12 --bonds 1 2 3 4 --out data/forr.jsonl
python3 qos_qrack.py seam   --n 8 --ratio 64 --funcs random bv bilinear:1 bilinear:2 bilinear:3 \
                            --bonds 1 2 3 4 --ghosts 1 2 3 4 --out data/seam8.jsonl
python3 qos_tables.py data/*.jsonl

pip install pyqsp                    # QSVT phases for layer 2
python3 qos_linalg.py selftest       # 10 mechanics checks
python3 qos_linalg.py state    --n 8 --ratio 0 16 64 256 1024 4096 --reps 4 --out data2/state.jsonl
python3 qos_linalg.py blockenc --ratio 0 16 64 256 1024 4096 16384 --reps 2 --out data2/blockenc.jsonl
python3 qos_linalg.py lssvm    --ratio 0 16 64 256 1024 4096 16384 65536 262144 --reps 2 --out data2/lssvm.jsonl
python3 qos_linalg.py pca      --ratio 0 16 64 256 1024 4096 16384 65536 262144 --reps 2 --degree 60 --out data2/pca.jsonl
python3 qos_linalg.py seams    --n 8 --vectors product gauss basis flat --out data2/seams.jsonl
```

The script sets `QRACK_LIB_PATH = "/usr/local/lib/qrack/libqrack_pinvoke.so"` and uses it when that file exists. `--gpu` selects OpenCL engines for every PyQrack call and sets `QRACK_OCL_SYNC=1` unless it is already set; the default is CPU. There is no CUDA path. The numbers below come from `pyqrack-cpu` 2.32.0 on 2 CPU cores. The OpenCL path was checked on pocl 5 (CPU device), see section 13.

## Construction

### The sketch gate

Each sample $(x_t, f(x_t))$ with $f(x_t)=1$ applies

$$V_t = \exp\!\left(i\,\frac{\pi N}{M}\,|x_t\rangle\langle x_t|\right)$$

as one `ucmtrx` (n-1 controls with permutation $x_t \gg 1$, diagonal 2x2 on qubit 0). Samples with $f=0$ apply nothing. The sample is then dropped. After $M$ samples the accumulated phase on $|x\rangle$ is $\pi N f(x)\,m_x/M$, with $m_x$ the sample count of $x$. A query algorithm with $Q$ queries consumes $Q$ independent streams.

### Seams

| Engine | What crosses the cut | Per-sample cost across the cut |
| --- | --- | --- |
| `exact` | one `QrackSimulator`, no cut | none |
| `bridge` | entanglement, up to $2^{\text{bonds}}$ Schmidt components | 2 bridged CNOTs per cut |
| `ghost k` | nothing; each chip holds k ghost copies of the far side's qubits | none (hard cut) |
| `cut` | nothing; `ghost 0`, pure mean-field | none (hard cut) |

**Bridge flag chain.** The register is spread over P QrackBridge patches. Each patch holds $n/P$ data qubits plus an `in` and an `out` flag ancilla. For a sample $x$, patch $p$ computes `out_p = in_p AND (data_p == chunk_p(x))` locally. One bridged CNOT copies `out_p` to `in_{p+1}`, and the last patch applies the phase controlled by its data and `in`. The flags are then uncomputed in reverse. The whole sample runs inside `QrackBridge.deferred()`, so truncation to `max_bonds` acts only on the clean state after the uncompute. The bond requirement is therefore the Schmidt rank of the sketched data state, not of the transient flag state.

**Ghost and cut.** Each side is an independent `QrackSimulator` (a product state between chips, as with the loom's hard cut). Chip A holds its own $n_A$ qubits plus $k$ ghosts of B's low qubits. Every sample's phase is applied to the bits chip A can see, with the angle scaled by $2^{-(n_B-k)}$: the unseen bits are replaced by their mean. The chip is read on its own qubits with the ghosts traced out. Global fidelity is $\langle\psi|\rho_A\otimes\rho_B|\psi\rangle$, and local fidelity is the Uhlmann fidelity of $\rho_A$ against the true marginal.

### Test functions

| `--func` | Definition | Schmidt rank of $(-1)^{f}$ across the middle cut |
| --- | --- | --- |
| `random` | uniform truth table | full, $2^{n/2}$ |
| `bv[:s]` | $s\cdot x \bmod 2$ | 1 |
| `bilinear:r` | $a^{T}Rb \bmod 2$, $\mathrm{rank}_{GF(2)}R=r$ | exactly $2^{r}$ |
| Forrelation pair | $f$ random, $g=\mathrm{sgn}(\hat f)$ (or $g$ random) | full |

## Results

### 1. Sample complexity of the Boolean sketch (`oracle`, numpy, 16 trials)

| M/N | $\lVert E[V]-O\rVert$ | $\lVert E[V]-O\rVert\cdot M/N$ | $1-F$ on $\lvert+\rangle$ | single-realisation diamond, N=256 | N=4096 | N=65536 |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 0.712 | 2.85 | 0.580 | 2.000 | 2.000 | 2.000 |
| 16 | 0.265 | 4.24 | 0.246 | 2.000 | 2.000 | 2.000 |
| 64 | 0.074 | 4.75 | 0.072 | 1.636 | 1.931 | 1.999 |
| 256 | 0.019 | 4.89 | 0.019 | 0.982 | 1.220 | 1.451 |
| 1024 | 0.005 | 4.92 | 0.005 | 0.498 | 0.682 | 0.798 |

- The expected-unitary error, which is the paper's Fig. 3b proxy, has the closed form $\lvert(1-\tfrac1N+\tfrac{e^{i\pi N/M}}{N})^M+1\rvert$. It approaches $\tfrac{\pi^2}{2}\,N/M \approx 4.93\,N/M$, independent of N. That matches the claimed $\Theta(N/\epsilon)$ samples per query.
- A single realised unitary is far worse. Its diamond distance falls only as $\sqrt{N/M}$, and at fixed M/N it grows with N, because the worst basis state of N sets it. The $N/M$ guarantee holds for the averaged channel. Every query has to draw a fresh stream, and a quoted per-oracle error refers to the channel, not to any one gate sequence.

### 2. Gate-by-gate stream on `QrackSimulator` (`stream`)

| n | M/N | gates | s | gates/s | F vs dense, same stream | F vs true oracle |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 64 | 8571 | 0.09 | 95649 | 0.999999 | 0.926 |
| 10 | 64 | 31920 | 0.42 | 75580 | 0.999999 | 0.925 |
| 12 | 64 | 126196 | 2.25 | 55980 | 0.999999 | 0.930 |
| 14 | 16 | 131506 | 2.75 | 47903 | 1.000000 | 0.753 |
| 14 | 64 | 527513 | 11.33 | 46567 | 0.999999 | 0.923 |

The gate stream matches the dense reference to float32 precision. Fidelity against the true oracle depends on M/N only (0.75 at 16, 0.92 to 0.93 at 64), consistent with section 1.

### 3. Bernstein-Vazirani on a sketched oracle (`bv`, n = 10, 32 trials)

| M/N | P(s) | single-shot success |
| --- | --- | --- |
| 1 | 0.188 | 0.031 |
| 4 | 0.422 | 0.375 |
| 16 | 0.755 | 0.688 |
| 64 | 0.927 | 0.969 |

### 4. Forrelation end to end (`forr`, n = 8, 12 forrelated + 12 random pairs per row)

Circuit $H^{n}\,O_f\,H^{n}\,O_g\,H^{n}$, read $p_0=\Pr[0^n]$; with exact oracles $p_0=\Phi^2$. Two queries, so total samples are $2M$. Accuracy uses the threshold at the midpoint of the exact $\Phi^2$ means ("fixed") or of the sketched means ("calibrated"). Exact $\Phi^2$: 0.63 to 0.64 forrelated, ~0.004 random.

| M/N per query | engine | bonds | $p_0$ forrelated | $p_0/\Phi^2$ | acc fixed | acc calibrated | bridge `fidelity_estimate` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | exact | | 0.123 | 0.195 | 0.500 | 1.000 | |
| 4 | bridge | 2 | 0.040 | 0.064 | 0.500 | 0.875 | 0.437 |
| 4 | bridge | 4 | 0.122 | 0.190 | 0.500 | 1.000 | 1.000 |
| 16 | exact | | 0.359 | 0.569 | 1.000 | 1.000 | |
| 16 | bridge | 1 | 0.027 | 0.043 | 0.500 | 0.875 | 0.747 |
| 16 | bridge | 2 | 0.078 | 0.125 | 0.500 | 1.000 | 0.767 |
| 16 | bridge | 3 | 0.297 | 0.467 | 0.667 | 1.000 | 0.880 |
| 16 | bridge | 4 | 0.363 | 0.565 | 0.958 | 1.000 | 1.000 |
| 64 | exact | | 0.545 | 0.861 | 1.000 | 1.000 | |
| 64 | bridge | 1 | 0.016 | 0.025 | 0.500 | 0.792 | 0.928 |
| 64 | bridge | 2 | 0.114 | 0.179 | 0.500 | 0.917 | 0.934 |
| 64 | bridge | 3 | 0.425 | 0.664 | 1.000 | 1.000 | 0.967 |
| 64 | bridge | 4 | 0.548 | 0.859 | 1.000 | 1.000 | 1.000 |

- The sketch shrinks the Forrelation signal by roughly the square of the per-query fidelity. The decision survives at M/N = 4 only if the threshold is calibrated to that shrinkage.
- The hard instance needs the full bond dimension across the cut. At 1 to 2 bonds out of 4 the signal is mostly erased. This mirrors the paper's classical lower bound, which is a cut argument (S bits carried across each block boundary): Forrelation is the instance with no low-rank structure to carry.

### 5. Seams, n = 8 (4 + 4), M/N = 64 (`seam`, P = 2)

Fidelity of each engine against the exact sketch of the same stream. Reference fidelity of that sketch against the true oracle: 0.92 to 0.96.

| f | rank | bridge 1 | bridge 2 | bridge 3 | bridge 4 | cut | ghost 4, global | ghost 1 / 2 / 3 / 4, local A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random | 16 | 0.101 | 0.341 | 0.802 | 1.000 | 0.017 | 0.023 | 0.122 / 0.304 / 0.536 / 1.000 |
| bv | 1 | 0.931 | 0.945 | 0.980 | 1.000 | 0.001 | 0.797 | 0.010 / 0.014 / 0.969 / 1.000 |
| bilinear:1 | 2 | 0.969 | 0.984 | 0.999 | 1.000 | 0.479 | 0.230 | 0.489 / 0.504 / 0.527 / 1.000 |
| bilinear:2 | 4 | 0.427 | 0.927 | 0.988 | 1.000 | 0.192 | 0.059 | 0.256 / 0.288 / 0.495 / 1.000 |
| bilinear:3 | 8 | 0.152 | 0.403 | 0.975 | 1.000 | 0.059 | 0.016 | 0.140 / 0.238 / 0.470 / 1.000 |

**Bridge truncation as a denoiser.** The true oracle state has rank $2^r$. The sketched state is full rank, with a small tail of sampling noise. Truncating to the true rank cuts that tail, so the bridge ends up closer to the true oracle than the exact simulation does:

| n | f | bonds | F vs true, exact sketch | F vs true, bridge |
| --- | --- | --- | --- | --- |
| 8 | bv | 1 | 0.920 | 0.986 |
| 8 | bilinear:1 | 1 | 0.961 | 0.990 |
| 8 | bilinear:2 | 3 | 0.945 | 0.951 |
| 10 | bv | 2 | 0.929 | 0.984 |
| 10 | bilinear:2 | 2 | 0.947 | 0.981 |
| 10 | random | 4 of 5 | 0.921 | 0.774 |

### 6. Bridge chain and cost (P = 4 at n = 8; n = 10 at P = 2)

| n | P | f | bonds | F vs same stream | bridge `fidelity_estimate` | s | exact `QrackSimulator` s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 4 | random | 1 | 0.035 | 0.938 | 8.8 | 0.11 |
| 8 | 4 | random | 2 | 0.341 | 0.959 | 27.2 | 0.11 |
| 8 | 4 | random | 4 | 1.000 | 1.000 | 55.1 | 0.11 |
| 8 | 4 | bilinear:2 | 2 | 0.937 | 0.971 | 19.9 | 0.07 |
| 10 | 2 | random | 2 | 0.156 | 0.941 | 56.4 | 0.45 |
| 10 | 2 | random | 4 | 0.825 | 0.980 | 184.1 | 0.45 |
| 10 | 2 | random | 5 | 1.000 | 1.000 | 341.4 | 0.45 |
| 10 | 2 | bilinear:2 | 2 | 0.957 | 0.959 | 41.4 | 0.46 |
| 10 | 2 | cut | 0 | 0.012 | | 0.8 | 0.45 |
| 10 | 2 | ghost 5 | 5 | 0.005 (local A 1.000) | | 1.2 | 0.45 |

## Layer 2: linear algebra (`qos_linalg.py`)

### Construction

All circuits run on a `QrackSimulator` built without the tensor-network and Schmidt layers (`init_count_type` with both off). With the default constructor a single 19-qubit multiplexed diagonal with 15 controls did not finish in 500 s; the plain paged engine takes about 65 ms.

| Piece | Circuit | Samples per query |
| --- | --- | --- |
| state sketch (Thm D.25) | $H^{n}$ on data; per sample $(j,v_j)$ one rotation $\exp(i\theta_j Z_a Z^{(j)})$, $\theta_j = t_0 N s_j v_j/(BM)$, $s=(-1)^{h}$; LCU frame $S X H\,\cdot\,X H T$ on $a$ gives $[[\sin G,\cos G],[\cos G,-\sin G]]$; degree-3 arcsin QSVT; real part by a second LCU ancilla; then $H^{n}$ and $O_h$ | $M_{pre} + 3M$, times $2k+1$ with $k$ AA rounds |
| element oracle | per row sample, $\exp(i\,\arcsin(A_{ij})\,\tfrac{U}{M}\,Z_e\,|i,j\rangle\langle i,j|)$ in the same sine frame | $M$ (rows) |
| row index oracle | XOR sketch $C \mathrel{\oplus}= j(i,k)$: phases $\pi\tfrac{U}{M}$ on $|i,k\rangle|1\rangle_{C_m}$ between Hadamards on $C$ | $M$ (rows) |
| rank-erase oracle | XOR sketch $K \mathrel{\oplus}= k(i,j)$, makes the index oracle in place | $M$ (rows) |
| column oracles | same two XOR sketches on a column stream $(j, \text{column } j)$ | $2M$ (columns) |
| block encoding | $U' = \mathrm{SWAP}_{RC}\,T_{col}^{\dagger}\,E\,T_{row}$, $\langle j|U'|i\rangle = A_{ij}/\sqrt{s_r s_c}$ (Lemma 48 with in-place oracles) | 5 sketches |
| Hermitian embedding | $(HX)_h\,\mathrm{select}_h(U', U'^{\dagger})\,H_h$, block $|-\rangle\langle+|\otimes M + \text{h.c.}$ | 10 sketches |
| QSVT | pyqsp symmetric phases, projector phases on $(C,K,e)=0$, real part by LCU on $b$ (every complex gate conjugated in the $b=1$ branch) | 10 per degree |
| readout | phase-reference qubit $z$: every op runs controlled on $z=1$, so the sign of $\langle x'|w\rangle$ is physical | none |

- **Phase reference.** Qrack does not keep a global phase (one test circuit came back rotated by 0.455 rad), so signed overlaps need the $z$ branch, which is what a Hadamard test measures.
- **Batch and gates modes.** Every sketched operator is a product of commuting per-sample rotations. `--mode gates` applies them one by one, and `--mode batch` applies the accumulated product as one multiplexed diagonal. The two give identical states (selftest, and section 8), and gates mode is about 500 times slower.
- **Deviation from the paper.** Column index oracles come from a column stream, not from the binary-search comparator of Lemma D.21.
- **`refcheck`.** This compares against the authors' JAX code (`haimengzhao/quantum-oracle-sketching`). It imports that repository, so it was not executed here.

### Datasets (synthetic, sparse)

| Task | Data | N x D | nnz | max row nnz | max col nnz | $(s_r, s_c)$ | subnormalisation $\sqrt{s_r s_c}$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LS-SVM | reviews over 8 words (4 positive, 4 negative), 1 to 3 words each, entries $1/\sqrt{k}$, label = sign of weighted sum + noise; 48 test reviews; $\lambda=0.5$ | 24 x 8 (+8 ridge rows) | 50 | 3 | 12 (+1 ridge) | (4, 16) | 8 |
| PCA | 24 cells, two types with marker genes {0,1,2} and {3,4}, sparse noise genes, entries in {0, 0.5, 1}; 32 test cells | 24 x 8 | 57 | 4 | 13 | (4, 16) | 8 |

Both circuits use 20 qubits: R 5, C 5, K 4, e, h, b, two label-sketch ancillas, z. The paper's machine-size formula gives 21 for LS-SVM at this size.

### 7. State sketching (`state`, n = 8, 4 repetitions)

Infidelity of the postselected state against $v/\lVert v\rVert$:

| M/N per sketch | flat | gauss | sparse (1/16 filled) | power law | basis vector | samples, no AA | samples, AA (3 rounds) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact | 1.1e-4 / 1.0e-4 | 3.5e-4 / 1.1e-4 | 1.0e-4 / 1.0e-4 | 1.0e-4 / 9e-5 | 0 / 0 | 0 | 0 |
| 16 | 0.074 / 0.017 | 0.068 / 0.017 | 0.073 / 0.017 | 0.040 / 0.017 | 0 / 0 | 16,384 | 90,112 |
| 64 | 0.020 / 0.0037 | 0.018 / 0.0042 | 0.017 / 0.0037 | 0.012 / 0.0022 | 0 / 0 | 65,536 | 360,448 |
| 256 | 0.0051 / 0.0011 | 0.0047 / 0.0010 | 0.0027 / 0.0008 | 0.0037 / 0.0006 | 0 / 0 | 262,144 | 1,441,792 |
| 1024 | 0.0013 / 3.3e-4 | 0.0014 / 3.0e-4 | 0.0010 / 3.0e-4 | 0.0015 / 2.7e-4 | 0 / 0 | 1,048,576 | 5,767,168 |
| 4096 | 4.0e-4 / 1.6e-4 | 4.6e-4 / 1.5e-4 | 3.9e-4 / 1.5e-4 | 4.7e-4 / 1.0e-4 | 0 / 0 | 4,194,304 | 23,068,672 |

Entries are "no AA / with AA". Success probability is 0.045 without AA, matching $(2t_0/\pi)^2$ for $t_0 = 1/3$. With 3 AA rounds it is 0.87 at M/N = 16 and 0.99 from M/N = 1024.

- The error is the same for flat, Gaussian, sparse and power-law vectors (1.2 to 1.5 $N/M$ without AA). This matches Theorem D.25: after the randomised Hadamard transform, the variance depends on $\lVert v\rVert_2$, not on how flat $v$ is.
- A basis vector comes out exact at every M. Its transformed vector is flat with one random sign pattern, so sampling noise only rescales the norm.
- AA lowers the infidelity 4 to 5 times at the same M per sketch. Its 7 queries draw independent streams, and their errors partly average out.

### 8. Batch against gates (`state`, n = 6, gauss, M/N = 64, 2 repetitions)

| mode | AA | infidelity | success | rotations | s |
| --- | --- | --- | --- | --- | --- |
| batch | off | 0.011953 | 0.04619 | 12,288 | 0.001 |
| gates | off | 0.011953 | 0.04619 | 12,288 | 0.52 |
| batch | on | 0.004733 | 0.9604 | 86,016 | 0.008 |
| gates | on | 0.004733 | 0.9593 | 86,016 | 3.84 |

### 9. Sparse block encoding (`blockenc`, LS-SVM matrix, 32 x 32 embedding, 2 repetitions)

| M/units per sketch | samples per query | $\lVert B - A/8\rVert$ | relative | max imaginary part |
| --- | --- | --- | --- | --- |
| exact | 0 | 0 | 0 | 0 |
| 16 | 1,792 | 0.309 | 0.84 | 0.081 |
| 64 | 7,168 | 0.250 | 0.68 | 0.097 |
| 256 | 28,672 | 0.130 | 0.35 | 0.075 |
| 1024 | 114,688 | 0.060 | 0.16 | 0.041 |
| 4096 | 458,752 | 0.031 | 0.084 | 0.023 |
| 16384 | 1,835,008 | 0.014 | 0.038 | 0.008 |

The error of one realisation falls as $(M/U)^{-1/2}$, as for the Boolean sketch (F2). The real matrix also picks up an imaginary part, which the real-part LCU in the QSVT has to remove.

### 10. LS-SVM end to end (`lssvm`, degree-61 QSVT pseudo-inverse, 2 repetitions)

$\sigma(\tilde X)/8 \in [0.106, 0.366]$ ($\kappa = 3.46$). The QSVT polynomial approximates $\delta/x$ to within 6.1% on $[\delta, 1]$ with $\delta = 0.9\,\sigma_{min}$. Classical ridge test accuracy: 0.917. One run makes 61 QSVT queries, 610 block-encoding sketches plus 21 label-state sketches.

| M/units per sketch | total samples | $\cos(w, w_{ridge})$ | test accuracy | agreement with ridge | success probability |
| --- | --- | --- | --- | --- | --- |
| exact | 0 | 1.000 | 0.917 | 1.000 | 0.059 |
| 16 | 2.3e5 | -0.02 | 0.48 | 0.46 | 0.001 |
| 64 | 9.2e5 | -0.31 | 0.34 | 0.36 | 0.001 |
| 256 | 3.7e6 | 0.02 | 0.45 | 0.43 | 0.006 |
| 1024 | 1.5e7 | 0.37 | 0.62 | 0.70 | 0.020 |
| 4096 | 5.9e7 | 0.71 | 0.72 | 0.72 | 0.045 |
| 16384 | 2.3e8 | 0.92 | 0.91 | 0.93 | 0.084 |
| 65536 | 9.4e8 | 0.98 | 0.91 | 0.97 | 0.066 |
| 262144 | 3.8e9 | 0.99 | 0.90 | 0.96 | 0.061 |

### 11. PCA end to end (`pca`, degree-60 QSVT threshold, guiding vector = gene 0, 2 repetitions)

$\sigma_1/8 = 0.534$, $\sigma_2/8 = 0.350$, $|\langle g|v_1\rangle| = 0.69$. Threshold polynomial: 0.988 at $\sigma_1$, 0.017 at $\sigma_2$.

| M/units per sketch | total samples | $\lvert\langle w|v_1\rangle\rvert^2$ | explained variance (relative) | rel. error of $\xi(x')$ on 32 test cells | success probability |
| --- | --- | --- | --- | --- | --- |
| exact | 0 | 1.000 | 1.000 | 0.001 | 0.414 |
| 16 | 1.7e5 | 0.26 | 0.32 | 0.98 | 0.001 |
| 64 | 6.8e5 | 0.08 | 0.17 | 0.96 | 0.002 |
| 256 | 2.7e6 | 0.04 | 0.09 | 0.90 | 0.013 |
| 1024 | 1.1e7 | 0.31 | 0.35 | 0.53 | 0.075 |
| 4096 | 4.3e7 | 0.94 | 0.94 | 0.072 | 0.336 |
| 16384 | 1.7e8 | 0.97 | 0.97 | 0.055 | 0.356 |
| 65536 | 6.9e8 | 0.99 | 0.99 | 0.036 | 0.408 |
| 262144 | 2.8e9 | 0.998 | 0.998 | 0.015 | 0.404 |

### 12. Bond requirements of a patched layout (`seams`)

**State sketch, n = 8, cut 4 | 4 of the data register** (rank out of 16):

| vector | rank of $v$ | entropy of $v$ (bits) | rank of $v' = H O_h v$ | entropy of $v'$ |
| --- | --- | --- | --- | --- |
| product | 1 | 0 | 16 | 1.99 |
| gauss | 16 | 3.24 | 16 | 3.34 |
| flat | 16 | 3.24 | 16 | 3.26 |
| basis | 1 | 0 | 1 | 0 |

**Pipelines, exact oracles, state recorded after every QSVT query and inside the first $U'$** (rank out of 32 for R and C, 1024 for R+C):

| task | cut | max rank over QSVT | max entropy (bits) | after $T_{row}$: rank / entropy | final rank / entropy |
| --- | --- | --- | --- | --- | --- |
| LS-SVM | R / rest | 25 | 2.66 | 24 / 2.66 | 8 / 2.16 |
| LS-SVM | C / rest | 9 | 1.76 | 9 / 2.16 | 5 / 0.82 |
| LS-SVM | R+C / rest | 16 | 3.00 | 10 / 3.00 | 9 / 2.25 |
| PCA | R / rest | 22 | 2.65 | 21 / 2.45 | 8 / 1.76 |
| PCA | C / rest | 9 | 1.12 | 9 / 2.25 | 5 / 0.25 |
| PCA | R+C / rest | 16 | 2.61 | 10 / 2.60 | 9 / 1.86 |

### 13. OpenCL on pocl

pocl 5.0 (`pocl-opencl-icd`, CPU device), the OpenCL `pyqrack` 2.32.0 wheel, CLBlast 1.6.2.

| check | result |
| --- | --- |
| `qos_qrack.py selftest --gpu` | 11/11 pass, with and without `QRACK_OCL_SYNC` |
| `qos_linalg.py selftest --gpu` | 10/10 pass, 74 s against 3 s on the CPU wheel |
| default `QrackSimulator`, 8 to 20 qubits, no `QRACK_OCL_SYNC` | `out_ket` wrong (overlaps of 1e43 to 1e76 against the CPU engine, NaN at 16) |
| same with `QRACK_OCL_SYNC=1` | fidelity 0.999999 at every width |
| LS-SVM exact, 20 qubits, `--gpu` | not finished after 45 min wall (38 CPU-min), stopped; the CPU wheel takes 71 s. pocl on a 2-core CPU is a correctness check here, not a speed test |

## Findings

| # | Finding |
| --- | --- |
| F1 | The sketch is correct gate by gate. PyQrack reproduces the dense phase accumulation to 1e-6, and the expected-unitary error converges to $\tfrac{\pi^2}{2}N/M$. |
| F2 | The $N/M$ error belongs to the averaged channel. One realised gate sequence has diamond error $\sim\sqrt{N/M}$, rising with N, so fresh samples per query are mandatory, not an implementation detail. |
| F3 | Query algorithms work on sketched oracles at moderate M/N: BV 0.93 and Forrelation $p_0/\Phi^2=0.86$ at M/N = 64. The Forrelation signal shrinks multiplicatively with each query. |
| F4 | Horizontal scaling of the sketch is cheap in communication (2 bridged CNOTs per cut per sample) but not in state. The bond dimension needed across a cut equals the Schmidt rank of the oracle state there, $\log_2\mathrm{rank}((-1)^{f})$. That is exactly $r$ for `bilinear:r` and full for random or Forrelation instances. |
| F5 | For low-rank data the bridge beats exact simulation against the true oracle (0.98 against 0.93 to 0.95). Bond truncation projects out sampling noise. |
| F6 | The hard cut behaves as in nighthawk. Mean-field loses even separable `bv`, because averaging the phase angle over unseen bits destroys the mod-$2\pi$ structure. Full ghosts give exact marginals, but global fidelity is capped at the product of the true marginals (0.81 for `bv` at n = 10, 0.005 to 0.23 for the entangled cases). |
| F7 | `QrackBridge.fidelity_estimate` is over-optimistic for this workload: 0.94 reported against 0.10 to 0.16 measured for random f at 1 to 2 bonds. The likely cause is one truncation per sample inside `deferred()`, many small truncations whose product the estimate does not track. This is worth raising with Dan. |
| F8 | The bridge costs 80 to 760 times the dense simulator at these sizes (host-side tensor work per bridged gate). The bridge is the tool for widths beyond a dense register, not a speedup below it. |
| F9 | State sketching works as Theorem D.25 states: the same $\approx 1.3\,N/M$ infidelity for flat, Gaussian, sparse and power-law vectors, an exact basis vector, and 0.99 success after 3 AA rounds. |
| F10 | The sparse block encoding assembled from five sketched oracles is exact with exact oracles ($2\cdot10^{-8}$). Its single-realisation error falls as $(M/U)^{-1/2}$, and it is no longer real. |
| F11 | End to end, the $Q^2$ cost dominates. LS-SVM needs 631 sketched oracle queries (61 QSVT queries x 10, plus 21 for the label state). Agreement with ridge reaches 0.93 at $M/U = 16384$ and 0.97 at 65536, which is 2.3e8 to 9.4e8 samples for a 24 x 8 matrix with 50 nonzeros. PCA reaches $\lvert\langle w|v_1\rangle\rvert^2 = 0.94$ at 4.3e7 and 0.99 at 6.9e8 samples. Below $M/U \approx 1024$ both outputs are noise. |
| F12 | Column sparsity sets the subnormalisation. Row-sampled data have $s_c \approx N\cdot$density (13 of 24 here), giving $\sqrt{s_r s_c} = 8$ and squeezing the singular values into [0.1, 0.55]. That raises the QSVT degree and so the $Q^2$ sample cost. The paper's machine-size count includes only $\log_2 s$ qubits, not this factor. |
| F13 | The randomised Hadamard transform that makes state sketching vector-agnostic also entangles the register. A product vector (rank 1 across the middle cut) becomes rank 16 of 16 ($v'$), so a patched layout needs full bonds during preparation even when the target state is a product. |
| F14 | In the pipelines the row register R is entangled with the rest at rank 21 to 25 of 32 (2.7 bits) from $T_{row}$ onward. Putting rows and columns on separate patches needs about 5 bonds, the full register width. A hard cut (loom) between R and C would zero the block encoding, because $T_{row}$ writes $\sum_j |i\rangle|j\rangle$ across exactly that cut. |
| F15 | Qrack engine choice matters. The default `QrackSimulator` stack (tensor network + QUnit) stalls on wide multiplexed diagonals, and the plain paged engine is more than 3 orders of magnitude faster here. Global phase is not kept, so signed readout needs an explicit reference branch. On pocl, OpenCL output is wrong without `QRACK_OCL_SYNC=1`. |

## Relation to the paper's claims

| Claim (arXiv:2604.07639) | Status here |
| --- | --- |
| $M=\Theta(N/\epsilon)$ per oracle, Boolean case | reproduced; constant $\pi^2/2$ for the expected unitary |
| $\Theta(NQ^2/\epsilon)$ for Q queries | consistent: the Forrelation (Q = 2) signal scales as the product of the per-query fidelities, so holding output quality fixed needs more samples per query as Q grows |
| poly(log N) qubits | the sketch itself uses n qubits; the bridge adds 2 flags per patch |
| application accuracy from exact LS-SVM / PCA | at circuit level with exact oracles, QSVT reproduces ridge ($\cos = 0.9997$) and the top PC (0.99997). With sketched oracles it needs $M/U \gtrsim 10^4$ per sketch (F11) |
| state sketching for any vector, $\tilde O(N/\epsilon)$ (Thm D.25) | reproduced; the error does not depend on the vector's shape (F9) |
| block encodings from sparse oracles (Thm D.23) | built with in-place index oracles; column oracles from a column stream instead of Lemma D.21 |
| $M = O(RNs^5\ldots)$ for block encodings | the subnormalisation $\sqrt{s_r s_c}$ is set by column sparsity, which grows with N for row-sampled data (F12) |
| commuting gates, room for parallel execution | true for the Boolean case; across patches the limit is the Schmidt rank of the data, not gate scheduling |

## Limits and next steps

- Layer 2 runs at 20 qubits on synthetic 24 x 8 data; the IMDb and PBMC sets are not reproduced at circuit level.
- The column index oracle uses a column stream; the binary-search construction of Lemma D.21 (sign-function QSVT per bit) is not implemented.
- Readout computes $\langle x'|w\rangle$ from the simulated (phase-referenced) state. Interferometric classical shadows, and the shot noise of the Hadamard test, are not simulated. AA for the pipelines' success probability (0.06 for LS-SVM, 0.4 for PCA) is counted, not run.
- `refcheck` (comparison with the authors' JAX code) is provided but was not run here.
- Sizes are 6 to 14 qubits on CPU. On OpenCL (`--gpu`, V340 / MI50 / Radeon Pro VII) the dense `stream` path extends to the high 20s; the bridge path scales by patch count.
- Noisy and time-correlated streams (the paper's repetition number R) are not modelled.
- ACE patches are not wired in. `QrackAceBackend` takes 1- and 2-qubit gates only, so the multi-controlled sketch gate would need a Gray-code or Walsh Z-string decomposition ($2^n$ terms per batch).

## References

1. H. Zhao, A. Zlokapa, H. Neven, R. Babbush, J. Preskill, J. R. McClean, H.-Y. Huang, "Exponential quantum advantage in processing massive classical data," [arXiv:2604.07639](https://arxiv.org/abs/2604.07639) (2026).
2. S. Aaronson and A. Ambainis, "Forrelation: A Problem that Optimally Separates Quantum from Classical Computing," STOC 2015, [arXiv:1411.5729](https://arxiv.org/abs/1411.5729).
3. Qrack / PyQrack, D. Strano and contributors, [github.com/unitaryfund/qrack](https://github.com/unitaryfund/qrack); QrackBridge example `rcs/nn_qb.py` in [vm6502q/pyqrack-examples](https://github.com/vm6502q/pyqrack-examples).
