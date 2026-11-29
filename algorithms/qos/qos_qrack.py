#!/usr/bin/env python3
"""qos_qrack.py: quantum oracle sketching on PyQrack, gate by gate.

Circuit-level check of the streaming oracle construction in Zhao, Zlokapa, Neven, Babbush, Preskill,
McClean, Huang, "Exponential quantum advantage in processing massive classical data",
arXiv:2604.07639v2. The paper predicts its quantum accuracy from exact LS-SVM / PCA solutions and
never runs the circuits; this script runs them.

Every classical sample (x, f(x)) becomes one multi-controlled phase exp(i pi N f(x)/M |x><x|) and is
then discarded. After M samples the product approximates the phase oracle O|x> = (-1)^f(x) |x>.

Commands
  oracle    sample-complexity scaling of the Boolean sketch (numpy, large N); three error metrics
  stream    gate-by-gate sketch on QrackSimulator, checked against a dense reference of the same stream
  bv        Bernstein-Vazirani run end to end on sketched oracles (one query)
  forr      Forrelation (the paper's hard NOPE instance) run end to end on sketched oracles (two queries)
  seam      the sketch on a patched register: QrackBridge bonds, ghost loom, hard cut (mean-field)
  selftest  mechanics checks

Seam engines (see README, section "Seams")
  exact   one QrackSimulator holds the whole register
  bridge  QrackBridge, P patches on a chain; each sample's match flag is carried patch to patch by one
          bridged CNOT per cut, the phase lands in the last patch, the flags are uncomputed, and the
          cut is truncated to 2^bonds Schmidt components only after the clean uncompute (deferred())
  ghost   two independent chip simulators (hard cut); chip A also holds k ghost copies of B's qubits
          and applies each sample's phase with the unseen bits replaced by their mean (angle / 2^unseen)
  cut     ghost with k = 0: pure mean-field loom

All PyQrack engines take --gpu to use OpenCL; no CUDA path is used or needed.
"""

import argparse
import cmath
import json
import math
import os
import sys
import time

QRACK_LIB_PATH = "/usr/local/lib/qrack/libqrack_pinvoke.so"
if os.path.exists(QRACK_LIB_PATH):
    os.environ.setdefault("PYQRACK_SHARED_LIB_PATH", QRACK_LIB_PATH)
if "--gpu" in sys.argv:
    # without it, Qrack's OpenCL engine returns unsynchronised state (out_ket garbage from 8 qubits on pocl)
    os.environ.setdefault("QRACK_OCL_SYNC", "1")

import numpy as np

try:
    from pyqrack import QrackSimulator, QrackBridge
    HAVE_QRACK = True
except Exception as _e:  # noqa: BLE001
    HAVE_QRACK = False
    _QRACK_ERR = _e


# ----------------------------------------------------------------------------------------------------
# Boolean functions and data streams
# ----------------------------------------------------------------------------------------------------

def walsh(v):
    """Unnormalised Walsh-Hadamard transform of a length-2^n vector."""
    a = np.array(v, dtype=float).copy()
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2 * h)
        lo, hi = a[:, :h].copy(), a[:, h:].copy()
        a[:, :h], a[:, h:] = lo + hi, lo - hi
        a = a.reshape(-1)
        h *= 2
    return a


def popcount_parity(v):
    v = np.asarray(v, dtype=np.int64)
    p = np.zeros_like(v)
    while np.any(v):
        p ^= v & 1
        v >>= 1
    return p


def make_function(kind, n, rng, n_left=None):
    """Return f as a 0/1 int array of length 2^n.

    random       uniform random truth table
    bv:s         f(x) = s.x mod 2 (s random if omitted); separable across any cut
    bilinear:r   f(a, b) = a^T R b mod 2 with GF(2)-rank(R) = r across the cut at n_left;
                 the sign matrix (-1)^f has rank exactly 2^r, so the exact oracle state needs r bonds
    """
    N = 1 << n
    x = np.arange(N, dtype=np.int64)
    if kind == "random":
        return rng.integers(0, 2, N).astype(np.int64)
    if kind.startswith("bv"):
        parts = kind.split(":")
        s = int(parts[1], 0) if len(parts) > 1 else int(rng.integers(1, N))
        return popcount_parity(x & s)
    if kind.startswith("bilinear"):
        r = int(kind.split(":")[1])
        nl = n_left if n_left is not None else n // 2
        nr = n - nl
        if r > min(nl, nr):
            raise ValueError("bilinear rank exceeds the smaller side of the cut")
        R = np.zeros((nl, nr), dtype=np.int64)
        for i in range(r):  # identity block, then scrambled by random invertible row/col ops
            R[i, i] = 1
        for _ in range(4 * (nl + nr)):
            i, j = rng.integers(0, nl, 2)
            if i != j:
                R[i] ^= R[j]
            i, j = rng.integers(0, nr, 2)
            if i != j:
                R[:, i] ^= R[:, j]
        a = x & ((1 << nl) - 1)
        b = x >> nl
        abits = ((a[:, None] >> np.arange(nl)) & 1)
        bbits = ((b[:, None] >> np.arange(nr)) & 1)
        return (np.einsum("ki,ij,kj->k", abits, R, bbits) & 1).astype(np.int64)
    raise ValueError(f"unknown function kind {kind}")


def forrelated_pair(n, rng, forrelated=True):
    """f random; g = sign of the Walsh spectrum of f (forrelated) or random (not)."""
    N = 1 << n
    f = rng.integers(0, 2, N).astype(np.int64)
    if forrelated:
        spec = walsh(1 - 2 * f)
        g = (spec < 0).astype(np.int64)
        ties = spec == 0
        g[ties] = rng.integers(0, 2, int(ties.sum()))
    else:
        g = rng.integers(0, 2, N).astype(np.int64)
    return f, g


def phi_forrelation(f, g):
    N = len(f)
    return float(np.dot(1 - 2 * f, walsh(1 - 2 * g)) / N ** 1.5)


def sample_stream(f, M, rng):
    """M uniform samples x_t; the stream is (x_t, f(x_t)). Only f = 1 samples rotate anything."""
    xs = rng.integers(0, len(f), M)
    return xs, f[xs]


def sketch_phases(f, xs, M):
    """Accumulated phase per basis state of the gate stream: pi N f(x) count(x) / M."""
    N = len(f)
    counts = np.bincount(xs, minlength=N)
    return math.pi * N * f * counts / M


# ----------------------------------------------------------------------------------------------------
# oracle: error metrics against M (numpy only)
# ----------------------------------------------------------------------------------------------------

def hull_diamond(delta):
    """Diamond distance between two unitaries whose ratio is diag(e^{i delta})."""
    ang = np.sort(np.mod(delta, 2 * math.pi))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * math.pi]]))
    width = 2 * math.pi - gaps.max()
    if width >= math.pi:
        return 2.0
    d = math.cos(width / 2)
    return 2 * math.sqrt(max(0.0, 1 - d * d))


def expected_unitary_err(N, M):
    """|| E[V] - O || for the Boolean sketch, closed form (count ~ Binomial(M, 1/N))."""
    z = (1 - 1 / N + cmath.exp(1j * math.pi * N / M) / N) ** M
    return abs(z + 1)


def cmd_oracle(a):
    rng = np.random.default_rng(a.seed)
    rows = []
    for n in a.n:
        N = 1 << n
        for r in a.ratio:
            M = int(r * N)
            op, dia, inf = [], [], []
            for _ in range(a.trials):
                f = rng.integers(0, 2, N)
                xs, _ = sample_stream(f, M, rng)
                delta = sketch_phases(f, xs, M) - math.pi * f
                op.append(np.max(np.abs(np.exp(1j * delta) - 1)))
                dia.append(hull_diamond(delta))
                inf.append(1 - abs(np.mean(np.exp(1j * delta))) ** 2)
            rec = dict(cmd="oracle", n=n, N=N, M=M, M_over_N=r,
                       err_expected_unitary=expected_unitary_err(N, M),
                       err_op_realised=float(np.mean(op)),
                       err_diamond_realised=float(np.mean(dia)),
                       infid_plus=float(np.mean(inf)), trials=a.trials)
            rows.append(rec)
            emit(a, rec)
    # fits: err = c (N/M)^alpha over all points
    x = np.log(np.array([1 / r["M_over_N"] for r in rows]))
    print("\nfit err = c (N/M)^alpha")
    for key in ("err_expected_unitary", "err_op_realised", "infid_plus"):
        y = np.log(np.array([r[key] for r in rows]))
        alpha, logc = np.polyfit(x, y, 1)
        print(f"  {key:22s} c = {math.exp(logc):7.3f}   alpha = {alpha:6.3f}")


# ----------------------------------------------------------------------------------------------------
# Engines
# ----------------------------------------------------------------------------------------------------

def need_qrack():
    if not HAVE_QRACK:
        sys.exit(f"PyQrack not importable: {_QRACK_ERR}")


def phase_mtrx(bit, theta):
    e = cmath.exp(1j * theta)
    return [1, 0, 0, e] if bit else [e, 0, 0, 1]


def qsim_phase_on(sim, qubits, x, theta):
    """exp(i theta |x><x|) on the listed qubits (bit j of x <-> qubits[j]) with one ucmtrx."""
    if len(qubits) == 1:
        sim.mtrx(phase_mtrx(x & 1, theta), qubits[0])
        return
    sim.ucmtrx(list(qubits[1:]), phase_mtrx(x & 1, theta), qubits[0], x >> 1)


def new_sim(nq, a):
    return QrackSimulator(nq, is_gpu=a.gpu)


def qsim_sketch(sim, qubits, f, xs, M, sign=1.0):
    N = len(f)
    th = sign * math.pi * N / M
    for x, fx in zip(xs.tolist(), f[xs].tolist()):
        if fx:
            qsim_phase_on(sim, qubits, x, th)


class BridgeRegister:
    """n data qubits over P patches of a QrackBridge chain, two flag ancillas per patch."""

    def __init__(self, n, P, bonds, a, seed):
        if n % P:
            raise ValueError("n must be divisible by P")
        self.n, self.P, self.d = n, P, n // P
        self.w = self.d + 2
        self.b = QrackBridge(self.P * self.w, max_bonds=bonds, patches=P, seed=int(seed),
                             is_gpu=a.gpu)
        self.data = [[p * self.w + 1 + j for j in range(self.d)] for p in range(P)]
        self.inq = [p * self.w for p in range(P)]
        self.outq = [p * self.w + self.w - 1 for p in range(P)]
        for p in range(P):  # partition sanity: every patch holds exactly its own block
            assert all(self.b.patch_of(q) == p for q in self.data[p] + [self.inq[p], self.outq[p]])

    def all_data(self):
        return [q for blk in self.data for q in blk]

    def h_all(self):
        for q in self.all_data():
            self.b.h(q)

    def _flip(self, p, bits):
        for j, q in enumerate(self.data[p]):
            if not (bits >> j) & 1:
                self.b.x(q)

    def _and_into_out(self, p, bits):
        ctrl = list(self.data[p]) + ([self.inq[p]] if p > 0 else [])
        self._flip(p, bits)
        self.b.mcx(ctrl, self.outq[p])
        self._flip(p, bits)

    def phase_on(self, x, theta):
        d, P = self.d, self.P
        chunks = [(x >> (p * d)) & ((1 << d) - 1) for p in range(P)]
        with self.b.deferred():
            for p in range(P - 1):
                self._and_into_out(p, chunks[p])
                self.b.mcx([self.outq[p]], self.inq[p + 1])  # the one bridged gate per cut
            last = P - 1
            bits = chunks[last]
            self._flip(last, bits)
            tgt = self.data[last][0]
            ctrl = list(self.data[last][1:]) + ([self.inq[last]] if P > 1 else [])
            m = phase_mtrx(1, theta)
            if ctrl:
                self.b.mcmtrx(ctrl, m, tgt)
            else:
                self.b.mtrx(m, tgt)
            self._flip(last, bits)
            for p in reversed(range(P - 1)):
                self.b.mcx([self.outq[p]], self.inq[p + 1])
                self._and_into_out(p, chunks[p])

    def sketch(self, f, xs, M, sign=1.0):
        N = len(f)
        th = sign * math.pi * N / M
        for x, fx in zip(xs.tolist(), f[xs].tolist()):
            if fx:
                self.phase_on(x, th)

    def data_ket(self):
        """Dense data-register amplitudes (ancillas projected on |0>), plus the leaked weight."""
        full = np.asarray(self.b.out_ket())
        idx = np.zeros(1 << self.n, dtype=np.int64)
        for x in range(1 << self.n):
            k = 0
            for p in range(self.P):
                for j, q in enumerate(self.data[p]):
                    if (x >> (p * self.d + j)) & 1:
                        k |= 1 << q
            idx[x] = k
        v = full[idx]
        return v, float(max(0.0, 1 - np.vdot(v, v).real))


def schmidt(psi, n_left):
    m = psi.reshape(1 << (len(psi).bit_length() - 1 - n_left), 1 << n_left)  # rows: right bits
    s = np.linalg.svd(m, compute_uv=False)
    p = s ** 2 / np.sum(s ** 2)
    p = p[p > 1e-12]
    return int(np.sum(s > 1e-6 * s[0])), float(-np.sum(p * np.log2(p)))


def reduced(psi, n_keep, n_total, keep_low=True):
    """Reduced density matrix of the low (or high) n_keep qubits."""
    m = psi.reshape(1 << (n_total - n_keep), 1 << n_keep) if keep_low else \
        psi.reshape(1 << n_keep, 1 << (n_total - n_keep)).T
    return m.T @ m.conj()


def uhlmann(r, s):
    from scipy.linalg import sqrtm
    q = sqrtm(r)
    v = np.trace(sqrtm(q @ s @ q)).real
    return float(min(1.0, v * v))


# ----------------------------------------------------------------------------------------------------
# stream
# ----------------------------------------------------------------------------------------------------

def cmd_stream(a):
    need_qrack()
    rng = np.random.default_rng(a.seed)
    for n in a.n:
        N = 1 << n
        for r in a.ratio:
            M = int(r * N)
            f = make_function(a.func, n, rng)
            xs, _ = sample_stream(f, M, rng)
            sim = new_sim(n, a)
            for q in range(n):
                sim.h(q)
            t0 = time.time()
            qsim_sketch(sim, list(range(n)), f, xs, M)
            dt = time.time() - t0
            ket = np.asarray(sim.out_ket())
            ref = np.exp(1j * sketch_phases(f, xs, M)) / math.sqrt(N)
            true = (1 - 2 * f) / math.sqrt(N)
            rec = dict(cmd="stream", n=n, N=N, M=M, M_over_N=r, func=a.func,
                       gates=int(f[xs].sum()), seconds=round(dt, 3),
                       gates_per_s=round(int(f[xs].sum()) / max(dt, 1e-9)),
                       F_vs_dense_same_stream=abs(np.vdot(ref, ket)) ** 2,
                       F_vs_true_oracle=abs(np.vdot(true, ket)) ** 2)
            emit(a, rec)


# ----------------------------------------------------------------------------------------------------
# bv / forr
# ----------------------------------------------------------------------------------------------------

def cmd_bv(a):
    need_qrack()
    rng = np.random.default_rng(a.seed)
    n = a.n[0]
    N = 1 << n
    for r in a.ratio:
        M = int(r * N)
        ps, hits = [], 0
        for t in range(a.trials):
            s = int(rng.integers(1, N))
            f = make_function(f"bv:{s}", n, rng)
            xs, _ = sample_stream(f, M, rng)
            sim = new_sim(n, a)
            for q in range(n):
                sim.h(q)
            qsim_sketch(sim, list(range(n)), f, xs, M)
            for q in range(n):
                sim.h(q)
            ps.append(sim.prob_perm(list(range(n)), [bool((s >> q) & 1) for q in range(n)]))
            hits += int(sim.m_all() == s)
        emit(a, dict(cmd="bv", n=n, M=M, M_over_N=r, trials=a.trials,
                     p_success_mean=float(np.mean(ps)), shot_success_rate=hits / a.trials))


def forr_qsim(f, g, Mq, rng, a, n):
    sim = new_sim(n, a)
    qs = list(range(n))
    for q in qs:
        sim.h(q)
    xs, _ = sample_stream(f, Mq, rng)
    qsim_sketch(sim, qs, f, xs, Mq)
    for q in qs:
        sim.h(q)
    ys, _ = sample_stream(g, Mq, rng)
    qsim_sketch(sim, qs, g, ys, Mq)
    for q in qs:
        sim.h(q)
    return float(sim.prob_perm(qs, [False] * n))


def forr_bridge(f, g, Mq, rng, a, n, P, bonds):
    reg = BridgeRegister(n, P, bonds, a, rng.integers(1, 2 ** 31))
    reg.h_all()
    xs, _ = sample_stream(f, Mq, rng)
    reg.sketch(f, xs, Mq)
    reg.h_all()
    ys, _ = sample_stream(g, Mq, rng)
    reg.sketch(g, ys, Mq)
    reg.h_all()
    v, leak = reg.data_ket()
    return float(abs(v[0]) ** 2), reg.b.fidelity_estimate, reg.b.truncations, leak


def cmd_forr(a):
    need_qrack()
    rng = np.random.default_rng(a.seed)
    n = a.n[0]
    N = 1 << n
    engines = [("exact", None)] + [("bridge", b) for b in (a.bonds or [])]
    for r in a.ratio:
        Mq = int(r * N)
        for eng, bonds in engines:
            out = {True: [], False: []}
            exact = {True: [], False: []}
            fest = []
            for t in range(a.trials):
                for fr in (True, False):
                    f, g = forrelated_pair(n, rng, fr)
                    exact[fr].append(phi_forrelation(f, g) ** 2)
                    if eng == "exact":
                        out[fr].append(forr_qsim(f, g, Mq, rng, a, n))
                    else:
                        p0, fe, _, _ = forr_bridge(f, g, Mq, rng, a, n, a.P, bonds)
                        out[fr].append(p0)
                        fest.append(fe)
            def acc_at(thr):
                return (np.sum(np.array(out[True]) > thr) + np.sum(np.array(out[False]) <= thr)) / (2 * a.trials)
            acc = acc_at(0.5 * (np.mean(exact[True]) + np.mean(exact[False])))
            # calibrated: threshold at the midpoint of the sketched means (shrinkage known in advance)
            acc_cal = acc_at(0.5 * (np.mean(out[True]) + np.mean(out[False])))
            rec = dict(cmd="forr", n=n, Mq=Mq, M_over_N=r, queries=2, total_samples=2 * Mq,
                       engine=eng, bonds=bonds, P=a.P if eng == "bridge" else 1, trials=a.trials,
                       phi2_exact_forr=float(np.mean(exact[True])),
                       phi2_exact_rand=float(np.mean(exact[False])),
                       p0_sketch_forr=float(np.mean(out[True])),
                       p0_sketch_rand=float(np.mean(out[False])),
                       acc_fixed_threshold=float(acc), acc_calibrated=float(acc_cal),
                       p0_forr_over_phi2=float(np.mean(out[True]) / np.mean(exact[True])))
            if fest:
                rec["bridge_fid_est"] = float(np.mean(fest))
            emit(a, rec)


# ----------------------------------------------------------------------------------------------------
# seam
# ----------------------------------------------------------------------------------------------------

def ghost_chip(f, xs, M, n_own, n_other, k, own_low, a):
    """One chip of the hard cut: own qubits + k ghosts of the other side, mean-field for the rest.

    Returns the chip's reduced state on its own qubits (ghosts traced out).
    """
    N = len(f)
    nq = n_own + k
    sim = new_sim(nq, a)
    for q in range(nq):
        sim.h(q)
    w = 2.0 ** -(n_other - k)
    th = math.pi * N / M * w
    qs = list(range(nq))
    lo_mask = (1 << n_own) - 1
    for x, fx in zip(xs.tolist(), f[xs].tolist()):
        if not fx:
            continue
        if own_low:
            own, other = x & lo_mask, x >> n_own
        else:
            own, other = x >> n_other, x & ((1 << n_other) - 1)
        g = other & ((1 << k) - 1) if own_low else other >> (n_other - k)
        qsim_phase_on(sim, qs, own | (g << n_own), th)
    psi = np.asarray(sim.out_ket())
    return reduced(psi, n_own, nq, keep_low=True)


def cmd_seam(a):
    need_qrack()
    rng = np.random.default_rng(a.seed)
    n = a.n[0]
    N = 1 << n
    nA = n // 2
    nB = n - nA
    for func in a.func_list:
        for r in a.ratio:
            M = int(r * N)
            f = make_function(func, n, rng, n_left=nA)
            xs, _ = sample_stream(f, M, rng)
            ref = np.exp(1j * sketch_phases(f, xs, M)) / math.sqrt(N)
            true = (1 - 2 * f) / math.sqrt(N)
            rank_true, S_true = schmidt(true, nA)
            rank_sk, S_sk = schmidt(ref, nA)
            base = dict(cmd="seam", n=n, nA=nA, func=func, M=M, M_over_N=r,
                        F_sketch_vs_true=abs(np.vdot(true, ref)) ** 2,
                        schmidt_rank_true=rank_true, S_true_bits=S_true,
                        schmidt_rank_sketch=rank_sk, S_sketch_bits=S_sk)
            # exact single simulator
            if "exact" in a.engines:
                sim = new_sim(n, a)
                for q in range(n):
                    sim.h(q)
                t0 = time.time()
                qsim_sketch(sim, list(range(n)), f, xs, M)
                ket = np.asarray(sim.out_ket())
                emit(a, dict(base, engine="exact", param=None, seconds=round(time.time() - t0, 2),
                             F_global=abs(np.vdot(ref, ket)) ** 2,
                             F_true=abs(np.vdot(true, ket)) ** 2))
            if "bridge" in a.engines:
                for P in a.patches:
                    for b in a.bonds:
                        reg = BridgeRegister(n, P, b, a, rng.integers(1, 2 ** 31))
                        reg.h_all()
                        t0 = time.time()
                        reg.sketch(f, xs, M)
                        v, leak = reg.data_ket()
                        v = v / max(np.linalg.norm(v), 1e-300)
                        emit(a, dict(base, engine="bridge", param=b, P=P,
                                     seconds=round(time.time() - t0, 2),
                                     F_global=abs(np.vdot(ref, v)) ** 2,
                                     F_true=abs(np.vdot(true, v)) ** 2,
                                     ancilla_leak=leak,
                                     fid_estimate=reg.b.fidelity_estimate,
                                     truncations=reg.b.truncations,
                                     peak_bonds=reg.b.peak_bonds))
            ghosts = []
            if "cut" in a.engines:
                ghosts.append(0)
            if "ghost" in a.engines:
                ghosts += [k for k in a.ghosts if 0 < k <= nB]
            if ghosts:
                rhoA_true = reduced(ref, nA, n, keep_low=True)
                rhoB_true = reduced(ref, nB, n, keep_low=False)
                for k in ghosts:
                    kA = min(k, nB)
                    kB = min(k, nA)
                    t0 = time.time()
                    rA = ghost_chip(f, xs, M, nA, nB, kA, True, a)
                    rB = ghost_chip(f, xs, M, nB, nA, kB, False, a)
                    # global product state rho_A (x) rho_B; index = a + 2^nA b
                    m = ref.reshape(1 << nB, 1 << nA)  # m[b, a]
                    Fg = float(np.einsum("ba,ac,bd,dc->", m.conj(), rA, rB, m).real)
                    emit(a, dict(base, engine="cut" if k == 0 else "ghost", param=k,
                                 seconds=round(time.time() - t0, 2), F_global=Fg,
                                 F_local_A=uhlmann(rA, rhoA_true),
                                 F_local_B=uhlmann(rB, rhoB_true),
                                 F_product_of_true_marginals=float(np.einsum(
                                     "ba,ac,bd,dc->", m.conj(), rhoA_true, rhoB_true, m).real)))


# ----------------------------------------------------------------------------------------------------
# selftest
# ----------------------------------------------------------------------------------------------------

def cmd_selftest(a):
    need_qrack()
    rng = np.random.default_rng(7)
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")

    # 1. one ucmtrx puts the phase on exactly one basis state
    n = 5
    sim = new_sim(n, a)
    for q in range(n):
        sim.h(q)
    qsim_phase_on(sim, list(range(n)), 0b10110, 0.9)
    ph = np.angle(np.asarray(sim.out_ket()))
    ph = np.mod(ph - ph[0], 2 * math.pi)
    hit = np.where(np.abs(ph) > 1e-4)[0]
    check("phase lands on |x> only", list(hit) == [0b10110] and abs(ph[0b10110] - 0.9) < 1e-4)

    # 2. gate stream equals dense reference
    n, M = 7, 16 * 128
    f = make_function("random", n, rng)
    xs, _ = sample_stream(f, M, rng)
    sim = new_sim(n, a)
    for q in range(n):
        sim.h(q)
    qsim_sketch(sim, list(range(n)), f, xs, M)
    ref = np.exp(1j * sketch_phases(f, xs, M)) / math.sqrt(1 << n)
    F = abs(np.vdot(ref, np.asarray(sim.out_ket()))) ** 2
    check("QrackSimulator stream = dense reference", F > 1 - 1e-5, f"F={F:.8f}")

    # 3. bridge with enough bonds is exact, ancillas come back clean; P = 2 and 3
    for P, bonds in ((2, 4), (3, 4)):
        n = 6
        reg = BridgeRegister(n, P, bonds, a, 11)
        reg.h_all()
        xs, _ = sample_stream(f[: 1 << n], 8 * 64, rng)
        reg.sketch(f[: 1 << n], xs, 8 * 64)
        v, leak = reg.data_ket()
        ref = np.exp(1j * sketch_phases(f[: 1 << n], xs, 8 * 64)) / 8.0
        F = abs(np.vdot(ref, v)) ** 2
        check(f"bridge P={P} bonds={bonds} exact", F > 1 - 1e-4 and leak < 1e-4,
              f"F={F:.6f} leak={leak:.1e}")

    # 4. bilinear rank r => exact oracle Schmidt rank 2^r; BV => rank 1
    n = 8
    for r in (0, 1, 2, 3):
        fr = make_function(f"bilinear:{r}", n, rng, n_left=4)
        rk, _ = schmidt((1 - 2 * fr) / 16.0, 4)
        check(f"bilinear:{r} Schmidt rank", rk == 2 ** r, f"rank={rk}")
    rk, _ = schmidt((1 - 2 * make_function("bv", n, rng)) / 16.0, 4)
    check("bv Schmidt rank", rk == 1, f"rank={rk}")

    # 5. hard cut: full ghosts give exact marginals, global fidelity = product of true marginals
    n, nA = 6, 3
    f6 = make_function("random", n, rng)
    M = 32 * 64
    xs, _ = sample_stream(f6, M, rng)
    ref = np.exp(1j * sketch_phases(f6, xs, M)) / 8.0
    rA = ghost_chip(f6, xs, M, 3, 3, 3, True, a)
    check("ghost k=nB gives the exact marginal",
          uhlmann(rA, reduced(ref, 3, 6, True)) > 1 - 1e-4)

    # 6. Forrelation identity Pr[0] = Phi^2 with exact oracles
    n = 6
    f, g = forrelated_pair(n, rng, True)
    sim = new_sim(n, a)
    qs = list(range(n))
    for q in qs:
        sim.h(q)
    for x in range(1 << n):
        if f[x]:
            qsim_phase_on(sim, qs, x, math.pi)
    for q in qs:
        sim.h(q)
    for x in range(1 << n):
        if g[x]:
            qsim_phase_on(sim, qs, x, math.pi)
    for q in qs:
        sim.h(q)
    p0 = sim.prob_perm(qs, [False] * n)
    check("Forrelation Pr[0] = Phi^2", abs(p0 - phi_forrelation(f, g) ** 2) < 1e-4,
          f"p0={p0:.4f} phi2={phi_forrelation(f, g) ** 2:.4f}")
    print("selftest", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------

def emit(a, rec):
    clean = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}
    print(json.dumps(clean))
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(clean) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["oracle", "stream", "bv", "forr", "seam", "selftest"])
    ap.add_argument("--n", type=int, nargs="+", default=[8], help="index qubits (N = 2^n)")
    ap.add_argument("--ratio", type=float, nargs="+", default=[4, 16, 64], help="M / N per oracle")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--func", default="random", help="random | bv[:s] | bilinear:r")
    ap.add_argument("--funcs", dest="func_list", nargs="+", default=None,
                    help="seam: several function kinds")
    ap.add_argument("--engines", nargs="+", default=["exact", "bridge", "ghost", "cut"])
    ap.add_argument("--bonds", type=int, nargs="+", default=None)
    ap.add_argument("--patches", type=int, nargs="+", default=[2])
    ap.add_argument("--P", type=int, default=2, help="forr: bridge patches")
    ap.add_argument("--ghosts", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--gpu", action="store_true", help="OpenCL engines (default CPU)")
    ap.add_argument("--seed", type=int, default=2604)
    ap.add_argument("--out", default=None, help="append JSONL records here")
    a = ap.parse_args()
    if a.func_list is None:
        a.func_list = [a.func]
    if a.cmd == "seam" and a.bonds is None:
        a.bonds = [1, 2, 3, 4]
    return {"oracle": cmd_oracle, "stream": cmd_stream, "bv": cmd_bv, "forr": cmd_forr,
            "seam": cmd_seam, "selftest": cmd_selftest}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
