# Quantum oracle sketching on PyQrack (`qos/`)

Circuit-level runs of the streaming oracle construction from Zhao, Zlokapa, Neven, Babbush, Preskill, McClean and Huang, *Exponential quantum advantage in processing massive classical data*, [arXiv:2604.07639](https://arxiv.org/abs/2604.07639) (v2, 1 Oct 2026).

The paper's application figures (IMDb sentiment, PBMC scRNA-seq) take the quantum accuracy from exact LS-SVM and PCA solutions, on the grounds that the algorithm provably converges to them. Its Appendix A states that the ~60 logical qubit circuits were not simulated, and it lists circuit-level characterisation as future work. This module runs the sketch gate by gate on PyQrack. It runs two query algorithms on top of it, including the Forrelation instance behind the paper's lower bounds, and it places the sketched register across patches with the same seam engines used in `devices/nighthawk`: QrackBridge, the ghost loom and the hard cut.

## Files

| File | Content |
| --- | --- |
| `qos_qrack.py` | all experiments (`oracle`, `stream`, `bv`, `forr`, `seam`, `selftest`) |
| `qos_tables.py` | markdown tables from the JSONL records |
| `data/*.jsonl` | the records behind every table below |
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
```

The script sets `QRACK_LIB_PATH = "/usr/local/lib/qrack/libqrack_pinvoke.so"` and uses it when that file exists. `--gpu` selects OpenCL engines for every PyQrack call; the default is CPU. There is no CUDA path. The numbers below come from `pyqrack-cpu` 2.32.0 on 2 CPU cores.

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

## Relation to the paper's claims

| Claim (arXiv:2604.07639) | Status here |
| --- | --- |
| $M=\Theta(N/\epsilon)$ per oracle, Boolean case | reproduced; constant $\pi^2/2$ for the expected unitary |
| $\Theta(NQ^2/\epsilon)$ for Q queries | consistent: the Forrelation (Q = 2) signal scales as the product of the per-query fidelities, so holding output quality fixed needs more samples per query as Q grows |
| poly(log N) qubits | the sketch itself uses n qubits; the bridge adds 2 flags per patch |
| application accuracy from exact LS-SVM / PCA | not tested here; needs state and matrix sketching (QSVT, block encodings) |
| commuting gates, room for parallel execution | true for the Boolean case; across patches the limit is the Schmidt rank of the data, not gate scheduling |

## Limits and next steps

- Only the Boolean phase oracle is implemented. Vector state sketching and sparse-matrix block encodings (paper Appendix D5), and the LS-SVM / PCA pipelines on top of them, are the next layer.
- Sizes are 6 to 14 qubits on CPU. On OpenCL (`--gpu`, V340 / MI50 / Radeon Pro VII) the dense `stream` path extends to the high 20s; the bridge path scales by patch count.
- Noisy and time-correlated streams (the paper's repetition number R) are not modelled.
- ACE patches are not wired in. `QrackAceBackend` takes 1- and 2-qubit gates only, so the multi-controlled sketch gate would need a Gray-code or Walsh Z-string decomposition ($2^n$ terms per batch).

## References

1. H. Zhao, A. Zlokapa, H. Neven, R. Babbush, J. Preskill, J. R. McClean, H.-Y. Huang, "Exponential quantum advantage in processing massive classical data," [arXiv:2604.07639](https://arxiv.org/abs/2604.07639) (2026).
2. S. Aaronson and A. Ambainis, "Forrelation: A Problem that Optimally Separates Quantum from Classical Computing," STOC 2015, [arXiv:1411.5729](https://arxiv.org/abs/1411.5729).
3. Qrack / PyQrack, D. Strano and contributors, [github.com/unitaryfund/qrack](https://github.com/unitaryfund/qrack); QrackBridge example `rcs/nn_qb.py` in [vm6502q/pyqrack-examples](https://github.com/vm6502q/pyqrack-examples).
