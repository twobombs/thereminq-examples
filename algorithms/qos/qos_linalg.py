#!/usr/bin/env python3
"""qos_linalg.py: the linear-algebra layer of quantum oracle sketching, as PyQrack circuits.

Second layer on top of qos_qrack.py, following Appendix D5 and F of Zhao et al.,
"Exponential quantum advantage in processing massive classical data", arXiv:2604.07639v2:

  state     quantum state sketching (Theorem D.25, IID data): randomised Hadamard transform, Z-string
            rotations per sample, LCU sine block encoding, degree-3 arcsin QSVT, real-part LCU,
            amplitude amplification with fresh sketches per query, inverse transform
  blockenc  sparse-matrix block encoding from sketched oracles: element oracle (sine LCU), row and
            column index oracles (XOR sketches) made in-place by rank-erasing oracles, Lemma-48
            assembly, Hermitian embedding
  lssvm     LS-SVM / ridge classification: state-sketched label vector, block-encoded augmented
            matrix [X; sqrt(lambda) I], QSVT pseudo-inverse, signed readout of <x'|w>
  pca       dimension reduction: block-encoded X, guiding vector, QSVT spectral threshold,
            signed readout of <x'|w>
  seams     bond requirements of a patched register layout (Schmidt rank / entropy across cuts)
  refcheck  cross-check against the authors' JAX reference (github.com/haimengzhao/quantum-oracle-sketching)
  selftest  mechanics checks

Every sketched operator is a product of commuting per-sample rotations. --mode gates applies them one
sample at a time; --mode batch (default) applies the accumulated product as one multiplexed diagonal,
which is the same unitary (checked in selftest). Each query to an oracle draws a fresh sample stream.
--ratio r sets M = r x (number of streamed units) per sketch; --ratio 0 means exact oracles.

Deviation from the paper: the column index oracle is sketched from a column stream (j, column j) in
the same way as the row index oracle, instead of the binary-search construction of Lemma D.21.
"""

import argparse
import contextlib
import io
import json
import math
import os
import sys
import time

QRACK_LIB_PATH = "/usr/local/lib/qrack/libqrack_pinvoke.so"
if os.path.exists(QRACK_LIB_PATH):
    os.environ.setdefault("PYQRACK_SHARED_LIB_PATH", QRACK_LIB_PATH)
if "--gpu" in sys.argv:
    # Qrack's OpenCL path returns unsynchronised kernels without this (seen on pocl and rusticl)
    os.environ.setdefault("QRACK_OCL_SYNC", "1")

import numpy as np

try:
    from pyqrack import QrackSimulator
    HAVE_QRACK = True
except Exception as _e:  # noqa: BLE001
    HAVE_QRACK = False
    _QRACK_ERR = _e

H2 = [1 / math.sqrt(2), 1 / math.sqrt(2), 1 / math.sqrt(2), -1 / math.sqrt(2)]
X2 = [0, 1, 1, 0]


# ----------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------

def walsh(v):
    a = np.array(v, dtype=float).copy()
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2 * h)
        lo, hi = a[:, :h].copy(), a[:, h:].copy()
        a[:, :h], a[:, h:] = lo + hi, lo - hi
        a = a.reshape(-1)
        h *= 2
    return a


def popcount(v):
    v = np.asarray(v, dtype=np.int64).copy()
    c = np.zeros_like(v)
    while np.any(v):
        c += v & 1
        v >>= 1
    return c


def bits(x, k):
    return [(x >> j) & 1 for j in range(k)]


def nbits(v):
    return max(1, int(math.ceil(math.log2(max(2, v)))))


# ----------------------------------------------------------------------------------------------------
# QSVT angles (pyqsp, symmetric QSP, Chebyshev basis; same convention as the reference qsvt.py)
# ----------------------------------------------------------------------------------------------------

def qsvt_angles(func, degree, parity, dom=(-1.0, 1.0), max_abs=0.99, scale=None):
    """Angles with Re<0|QSVT|0> = scale * P(x), P the parity-restricted Chebyshev fit of func on dom."""
    from numpy.polynomial import chebyshev as C
    from pyqsp import angle_sequence
    npts = 8 * degree + 64
    xx = np.cos(np.pi * (np.arange(npts) + 0.5) / npts)
    xx = 0.5 * (dom[1] - dom[0]) * xx + 0.5 * (dom[1] + dom[0])
    c = C.chebfit(xx, func(xx), degree)
    c[(np.arange(degree + 1) % 2) != parity] = 0.0
    if scale is None:
        g = np.linspace(-1, 1, 8001)
        scale = min(1.0, max_abs / np.max(np.abs(C.chebval(g, c))))
    c = c * scale
    with contextlib.redirect_stdout(io.StringIO()):
        phi, _, _ = angle_sequence.QuantumSignalProcessingPhases(c, method="sym_qsp", chebyshev_basis=True)
    phi = np.asarray(phi, dtype=float)
    ang = phi + np.array([0.25] + [0.5] * (len(phi) - 2) + [0.25]) * np.pi
    return ang, c, scale


def cheb(c, x):
    from numpy.polynomial import chebyshev as C
    return C.chebval(x, c)


# ----------------------------------------------------------------------------------------------------
# Engine: registers on one QrackSimulator, ops with select-control context and Re-LCU conjugation
# ----------------------------------------------------------------------------------------------------

def dense_simulator(n, gpu=False):
    """QrackSimulator without the tensor-network and Schmidt (QUnit) layers.

    The default constructor always enables both; on these circuits (wide multiplexed diagonals with
    15+ controls) that stack stalls, while the plain (paged, CPU/GPU hybrid) engine takes ~65 ms per
    2^15-matrix multiplex on 19 qubits.
    """
    from pyqrack.qrack_system import Qrack
    s = QrackSimulator.__new__(QrackSimulator)
    # count, tensor_network, schmidt_multi, schmidt, stabilizer, bdt, paged, noise, cpu_gpu_hybrid,
    # gpu, host_pointer, sparse
    s.sid = Qrack.qrack_lib.init_count_type(n, False, False, False, False, False, True, False, True,
                                            bool(gpu), False, False)
    s._throw_if_error()
    s.is_pure_stabilizer = False
    return s


class Engine:
    def __init__(self, layout, gpu=False, mode="batch", ref=False):
        """ref=True adds a phase-reference qubit z: every op runs controlled on z = 1, the z = 0 branch
        stays |0...0>, so the output phase is physical (Qrack does not keep a global phase)."""
        if not HAVE_QRACK:
            sys.exit(f"PyQrack not importable: {_QRACK_ERR}")
        self.reg, q = {}, 0
        for name, size in list(layout) + ([("z", 1)] if ref else []):
            self.reg[name] = list(range(q, q + size))
            q += size
        self.nq = q
        self.sim = dense_simulator(q, gpu)
        self.base_ctx = ()
        if ref:
            z = self.reg["z"][0]
            self.sim.h(z)
            self.base_ctx = ((z, 1),)
        self.mode = mode
        self.gates = 0           # primitive Qrack calls
        self.sketch_gates = 0    # per-sample rotations (counted in both modes)
        self.samples = 0

    def r(self, *names):
        out = []
        for n in names:
            out += self.reg[n]
        return out

    # -- primitive application --------------------------------------------------------------------

    def _1q(self, m, q, ctx):
        ctx = tuple(self.base_ctx) + tuple(ctx)
        if ctx:
            cq = [c for c, _ in ctx]
            perm = sum(v << i for i, (_, v) in enumerate(ctx))
            self.sim.ucmtrx(cq, m, q, perm)
        else:
            self.sim.mtrx(m, q)
        self.gates += 1

    def h(self, qs, ctx=()):
        for q in qs:
            self._1q(H2, q, ctx)

    def x(self, qs, ctx=()):
        for q in qs:
            self._1q(X2, q, ctx)

    def swap(self, A, B, ctx=()):
        ctx = tuple(self.base_ctx) + tuple(ctx)
        for a, b in zip(A, B):
            if not ctx:
                self.sim.swap(a, b)
                self.gates += 1
                continue
            cq = [c for c, _ in ctx]
            perm = sum(v << (i + 1) for i, (_, v) in enumerate(ctx))
            for s, t in ((a, b), (b, a), (a, b)):
                self.sim.ucmtrx([s] + cq, X2, t, perm | 1)
                self.gates += 1

    def diag(self, qs, tbl, ctx=(), conj=None):
        """diag(e^{i tbl[x]}) on qs (bit j of x <-> qs[j]); only where ctx matches; negated where conj = 1."""
        qs = list(qs)
        ctx = tuple(self.base_ctx) + tuple(ctx)
        tbl = np.asarray(tbl, dtype=float).reshape(-1)
        k, cq = len(qs), [c for c, _ in ctx]
        cv = sum(v << i for i, (_, v) in enumerate(ctx))
        L = qs + cq + ([conj] if conj is not None else [])
        full = np.zeros(1 << len(L))
        base = cv << k
        full[base:base + (1 << k)] = tbl
        if conj is not None:
            off = 1 << (k + len(cq))
            full[off + base: off + base + (1 << k)] = -tbl
        if len(L) == 0:
            ph = np.exp(1j * full[0])
            self.sim.mtrx([ph, 0, 0, ph], 0)
        elif len(L) == 1:
            self.sim.mtrx([np.exp(1j * full[0]), 0, 0, np.exp(1j * full[1])], L[0])
        else:
            e = np.exp(1j * full).reshape(-1, 2)
            m = np.zeros((e.shape[0], 4), dtype=complex)
            m[:, 0], m[:, 3] = e[:, 0], e[:, 1]
            self.sim.multiplex1_mtrx(L[1:], L[0], m.reshape(-1).tolist())
        self.gates += 1

    def ucm_phase(self, ctrl, perm, target, ph0, ph1, ctx=(), conj=None):
        """Phase diag(e^{i ph0}, e^{i ph1}) on target, controlled on ctrl == perm (and ctx), conj-aware."""
        ctx = tuple(self.base_ctx) + tuple(ctx)
        cq = list(ctrl) + [c for c, _ in ctx]
        p = perm + sum(v << (len(ctrl) + i) for i, (_, v) in enumerate(ctx))
        branches = [(0, 1.0)] if conj is None else [(0, 1.0), (1, -1.0)]
        for bval, sgn in branches:
            qq = cq + ([conj] if conj is not None else [])
            pp = p | (bval << len(cq)) if conj is not None else p
            m = [np.exp(1j * sgn * ph0), 0, 0, np.exp(1j * sgn * ph1)]
            if qq:
                self.sim.ucmtrx(qq, m, target, pp)
            else:
                self.sim.mtrx(m, target)
            self.gates += 1

    # -- programs ---------------------------------------------------------------------------------

    def run(self, ops, inverse=False):
        seq = reversed(ops) if inverse else ops
        for op in seq:
            kind = op["kind"]
            if kind == "h":
                self.h(op["qs"], op["ctx"])
            elif kind == "x":
                self.x(op["qs"], op["ctx"])
            elif kind == "swap":
                self.swap(op["A"], op["B"], op["ctx"])
            elif kind == "diag":
                sgn = -1.0 if inverse else 1.0
                self.diag(op["qs"], sgn * np.asarray(op["tbl"]), op["ctx"], op["conj"])
            elif kind == "sketch":
                sk, sgn = op["sk"], (-1.0 if inverse else 1.0)
                self.samples += sk.draw()
                self.sketch_gates += sk.n_events()
                if self.mode == "gates":
                    sk.apply_gates(self, sgn, op["ctx"], op["conj"])
                else:
                    self.diag(sk.qubits, sgn * sk.table(), op["ctx"], op["conj"])
            elif kind == "call":
                op["fn"](self, inverse)
            else:
                raise ValueError(kind)

    def ket(self):
        return np.asarray(self.sim.out_ket())

    def project(self, ket, fixed, free):
        """Amplitudes over `free` qubits (bit j <-> free[j]) with `fixed` {qubit: bit} imposed.

        With a phase reference, the z = 1 branch is returned, rephased against the untouched z = 0
        amplitude and rescaled to unit branch weight."""
        fixed = dict(fixed)
        corr = 1.0
        if self.base_ctx:
            z = self.reg["z"][0]
            fixed[z] = 1
            r = ket[0]
            corr = np.conj(r) / abs(r) * math.sqrt(2)
        idx = np.zeros(1 << len(free), dtype=np.int64)
        base = sum(b << q for q, b in fixed.items())
        for x in range(1 << len(free)):
            idx[x] = base + sum(((x >> j) & 1) << q for j, q in enumerate(free))
        return ket[idx] * corr


def op_h(qs, ctx=()):
    return dict(kind="h", qs=list(qs), ctx=tuple(ctx))


def op_x(qs, ctx=()):
    return dict(kind="x", qs=list(qs), ctx=tuple(ctx))


def op_diag(qs, tbl, ctx=(), conj=None):
    return dict(kind="diag", qs=list(qs), tbl=np.asarray(tbl, dtype=float), ctx=tuple(ctx), conj=conj)


def op_sketch(sk, ctx=(), conj=None):
    return dict(kind="sketch", sk=sk, ctx=tuple(ctx), conj=conj)


def inv_ops(ops):
    """Ops whose forward run equals the inverse of `ops` (fresh samples, negated phases)."""
    return [dict(kind="call", fn=lambda eng, inverse, o=ops: eng.run(o, inverse=not inverse))]


# fixed complex single-qubit gates of the LCU frame, as diagonal ops (conjugated under Re-LCU)
S_TBL = [-math.pi / 2, 0.0]      # S = diag(-i, 1)
T_TBL = [0.0, -math.pi / 2]      # T = diag(1, -i)


def lcu_sine_frame(e, inner, ctx=(), conj=None):
    """S X H (exp(i Z_e G)) X H T on ancilla e: Hermitian block encoding [[sin G, cos G], [cos G, -sin G]]."""
    return ([op_diag([e], T_TBL, ctx, conj), op_h([e], ctx), op_x([e], ctx)] + inner +
            [op_h([e], ctx), op_x([e], ctx), op_diag([e], S_TBL, ctx, conj)])


# ----------------------------------------------------------------------------------------------------
# Sketches: each draw() takes a fresh stream; table() is the accumulated generator; apply_gates()
# applies the same rotations one sample at a time
# ----------------------------------------------------------------------------------------------------

class Stream:
    """Uniform sampling over `units`; ratio 0 = exact (expected counts)."""

    def __init__(self, units, ratio, rng):
        self.units, self.ratio, self.rng = units, ratio, rng

    def counts(self):
        U = self.units
        if self.ratio <= 0:
            return np.ones(U), 0
        M = int(round(self.ratio * U))
        return self.rng.multinomial(M, np.full(U, 1.0 / U)) * (U / M), M  # normalised: E = 1


class ZStringSketch:
    """exp(i Z_a (x) sum_j w_j Z^(j)) from vector samples (j, v_j); the state-sketching rotation."""

    def __init__(self, data_q, a, vec, signs, t0, norm_est, stream):
        self.data_q, self.a, self.vec, self.signs = list(data_q), a, np.asarray(vec, float), signs
        self.t0, self.B, self.stream = t0, norm_est, stream
        self.qubits = self.data_q + [a]
        self.N = len(vec)
        self.cnt, self.M = None, 0

    def draw(self):
        self.cnt, self.M = self.stream.counts()
        return self.M

    def n_events(self):
        return self.M

    def weights(self):
        # per-unit accumulated angle; E[cnt] = 1 so w_j -> t0 s_j v_j / B
        return self.t0 * self.signs * self.vec / self.B * self.cnt

    def table(self):
        f = walsh(self.weights())  # sum_j w_j (-1)^{j.u}
        return np.concatenate([f, -f])  # a = 0: +, a = 1: -

    def apply_gates(self, eng, sgn, ctx, conj):
        if self.M == 0:
            return eng.diag(self.qubits, sgn * self.table(), ctx, conj)
        per = self.t0 * self.signs * self.vec / self.B * (self.N / self.M)
        raw = np.rint(self.cnt * self.M / self.N).astype(int)
        for j in np.nonzero(raw)[0]:
            if per[j] == 0:
                continue
            S = [self.data_q[m] for m in range(len(self.data_q)) if (j >> m) & 1]
            qs = [self.a] + S
            par = popcount(np.arange(1 << len(qs)) >> 1) & 1
            asign = 1 - 2 * (np.arange(1 << len(qs)) & 1)
            tbl = sgn * per[j] * asign * (1 - 2 * par)
            for _ in range(raw[j]):
                eng.diag(qs, tbl, ctx, conj)


class ElementSketch:
    """exp(i Z_e (x) sum_ij theta_ij |i,j><i,j|), theta -> arcsin(A_ij), from row samples."""

    def __init__(self, Rq, Cq, e, rows, stream):
        self.Rq, self.Cq, self.e, self.rows, self.stream = list(Rq), list(Cq), e, rows, stream
        self.qubits = self.Rq + self.Cq + [e]
        self.n = len(Rq)
        self.cnt, self.M = None, 0

    def draw(self):
        self.cnt, self.M = self.stream.counts()
        return self.M

    def n_events(self):
        return int(sum(len([1 for _, v in r if v != 0]) for r in self.rows) * (self.M / max(1, len(self.rows))))

    def table(self):
        n = self.n
        g = np.zeros(1 << (2 * n))
        for i, row in enumerate(self.rows):
            for j, v in row:
                if v != 0:
                    g[i + (j << n)] += math.asin(v) * self.cnt[i]
        return np.concatenate([g, -g])

    def apply_gates(self, eng, sgn, ctx, conj):
        U = len(self.rows)
        raw = np.rint(self.cnt * self.M / U).astype(int) if self.M else None
        for i, row in enumerate(self.rows):
            reps = raw[i] if raw is not None else 1
            scale = (U / self.M) if self.M else 1.0
            for j, v in row:
                if v == 0:
                    continue
                th = sgn * math.asin(v) * scale
                for _ in range(reps):
                    eng.ucm_phase(self.Rq + self.Cq, i + (j << self.n), self.e, th, -th, ctx, conj)


class XorSketch:
    """Phase form of the XOR oracle |p>|z> -> e^{i pi f(p).z}|p>|z> (apply between H's on the target)."""

    def __init__(self, Pq, Tq, units_pairs, stream):
        self.Pq, self.Tq, self.pairs, self.stream = list(Pq), list(Tq), units_pairs, stream
        self.qubits = self.Pq + self.Tq
        self.cnt, self.M = None, 0

    def draw(self):
        self.cnt, self.M = self.stream.counts()
        return self.M

    def n_events(self):
        tot = sum(sum(bin(t).count("1") for _, t in prs) for prs in self.pairs)
        return int(tot * self.M / max(1, len(self.pairs)))

    def table(self):
        kp, kt = len(self.Pq), len(self.Tq)
        th = np.zeros((1 << kt, 1 << kp))
        z = np.arange(1 << kt)
        for u, prs in enumerate(self.pairs):
            for p, t in prs:
                th[:, p] += math.pi * self.cnt[u] * popcount(z & t)
        return th.reshape(-1)  # index p + (z << kp)

    def apply_gates(self, eng, sgn, ctx, conj):
        U = len(self.pairs)
        raw = np.rint(self.cnt * self.M / U).astype(int) if self.M else None
        th = sgn * math.pi * ((U / self.M) if self.M else 1.0)
        for u, prs in enumerate(self.pairs):
            reps = raw[u] if raw is not None else 1
            for p, t in prs:
                for m, q in enumerate(self.Tq):
                    if (t >> m) & 1:
                        for _ in range(reps):
                            eng.ucm_phase(self.Pq, p, q, 0.0, th, ctx, conj)


# ----------------------------------------------------------------------------------------------------
# Quantum state sketching (Theorem D.25, IID)
# ----------------------------------------------------------------------------------------------------

ARCSIN = {}


def arcsin_angles(degree=3):
    if degree not in ARCSIN:
        ARCSIN[degree] = qsvt_angles(lambda x: np.arcsin(x) / np.arcsin(1), degree, 1,
                                     dom=(-math.sin(1), math.sin(1)), scale=1.0)
    return ARCSIN[degree]


class StateSketch:
    """Prepares |v> = v / ||v|| on `data_q` with ancillas a, b2 (postselect a = b2 = 0)."""

    def __init__(self, data_q, a, b2, vec, ratio, rng, t0=1 / 3, degree=3, aa=True, signs=None):
        self.data_q, self.a, self.b2 = list(data_q), a, b2
        self.vec = np.asarray(vec, float)
        self.N = len(self.vec)
        self.ratio, self.rng, self.t0, self.degree = ratio, rng, t0, degree
        self.signs = signs if signs is not None else rng.choice([-1.0, 1.0], self.N)
        self.ang, self.coef, self.scale = arcsin_angles(degree)
        # pre-processing record: norm estimate from its own stream
        st = Stream(self.N, ratio, rng)
        cnt, self.M_pre = st.counts()
        self.B = math.sqrt(np.sum(self.vec ** 2 * cnt))  # E = ||v||
        p = (2 * t0 * self.scale / math.pi * np.linalg.norm(self.vec) / self.B) ** 2
        self.p_theory = min(1.0, p)
        th = math.asin(math.sqrt(self.p_theory))
        self.aa_rounds = max(0, int(round(math.pi / (4 * th) - 0.5))) if aa else 0

    def _v_ops(self):
        a, b2, D = self.a, self.b2, self.data_q
        L = len(self.ang)
        ops = [op_h(D), op_h([b2]), op_diag([], [-math.pi / 2 * L], conj=b2),
               op_diag([a], [self.ang[0], -self.ang[0]], conj=b2)]
        for ang in self.ang[1:]:
            sk = ZStringSketch(D, a, self.vec, self.signs, self.t0, self.B, Stream(self.N, self.ratio, self.rng))
            ops += lcu_sine_frame(a, [op_sketch(sk, conj=b2)], conj=b2)
            ops += [op_diag([a], [ang, -ang], conj=b2)]
        ops += [op_h([b2])]
        return ops

    def ops(self):
        a, b2, D = self.a, self.b2, self.data_q
        V = self._v_ops()
        prog = list(V)
        allq = D + [a, b2]
        zero = np.zeros(1 << len(allq))
        zero[0] = math.pi
        good = np.zeros(4)
        good[0] = math.pi
        for _ in range(self.aa_rounds):
            # Q = -V S_0 V^dagger S_good, fresh samples in every V
            prog += [op_diag([a, b2], good), dict(kind="call", fn=lambda eng, inv: eng.run(self._v_ops(), inverse=not inv)),
                     op_diag(allq, zero), dict(kind="call", fn=lambda eng, inv: eng.run(self._v_ops(), inverse=inv)),
                     op_diag([], [math.pi])]
        sig = np.where(self.signs < 0, math.pi, 0.0)
        prog += [op_h(D), op_diag(D, sig)]
        return prog

    def queries(self):
        return (2 * self.aa_rounds + 1)

    def samples_per_prep(self):
        M = int(round(self.ratio * self.N)) if self.ratio > 0 else 0
        return self.M_pre + self.queries() * (len(self.ang) - 1) * M


# ----------------------------------------------------------------------------------------------------
# Sparse matrices: row/column lists with padded support, Lemma-48 block encoding
# ----------------------------------------------------------------------------------------------------

class SparseMatrix:
    """Real A (rows x cols, |A_ij| <= 1) embedded in 2^n x 2^n, with padded row/column supports."""

    def __init__(self, A):
        self.A = np.asarray(A, float)
        nr, nc = self.A.shape
        self.n = nbits(max(nr, nc))
        self.dim = 1 << self.n
        self.nr, self.nc = nr, nc
        row_nnz = [list(np.nonzero(self.A[i])[0]) for i in range(nr)]
        col_nnz = [list(np.nonzero(self.A[:, j])[0]) for j in range(nc)]
        self.sr = 1 << nbits(max(1, max(len(r) for r in row_nnz)))
        self.sc = 1 << nbits(max(1, max(len(c) for c in col_nnz)))
        if max(len(r) for r in row_nnz) == 1:
            self.sr = 1
        if max(len(c) for c in col_nnz) == 1:
            self.sc = 1
        self.mr, self.mc = int(math.log2(self.sr)), int(math.log2(self.sc))
        self.m = max(self.mr, self.mc, 1)

        def pad(lst, s):
            out = list(lst)
            cand = 0
            while len(out) < s:
                if cand not in out:
                    out.append(cand)
                cand += 1
            return out
        self.J = [pad(r, self.sr) for r in row_nnz]   # J[i][k]
        self.I = [pad(c, self.sc) for c in col_nnz]   # I[j][k]

    def rows_values(self):
        return [[(j, self.A[i, j]) for j in self.J[i]] for i in range(self.nr)]

    def norm_const(self):
        return math.sqrt(self.sr * self.sc)


def blockenc_layout(S, extra=()):
    return [("R", S.n), ("C", S.n), ("K", S.m), ("e", 1)] + list(extra)


def t_row_ops(eng, S, ratio, rng, ctx, conj):
    R, C, K = eng.reg["R"], eng.reg["C"], eng.reg["K"][:S.mr]
    n = S.n
    ops = [op_h(K, ctx)] if S.mr else []
    pairs = [[(i + (k << n), S.J[i][k]) for k in range(S.sr)] for i in range(S.nr)]
    ops += [op_h(C, ctx), op_sketch(XorSketch(R + K, C, pairs, Stream(S.nr, ratio, rng)), ctx, conj), op_h(C, ctx)]
    if S.mr:
        pairs = [[(i + (S.J[i][k] << n), k) for k in range(S.sr)] for i in range(S.nr)]
        ops += [op_h(K, ctx), op_sketch(XorSketch(R + C, K, pairs, Stream(S.nr, ratio, rng)), ctx, conj), op_h(K, ctx)]
    return ops


def t_col_ops(eng, S, ratio, rng, ctx, conj):
    R, C, K = eng.reg["R"], eng.reg["C"], eng.reg["K"][:S.mc]
    n = S.n
    ops = [op_h(K, ctx)] if S.mc else []
    pairs = [[(j + (k << n), S.I[j][k]) for k in range(S.sc)] for j in range(S.nc)]
    ops += [op_h(R, ctx), op_sketch(XorSketch(C + K, R, pairs, Stream(S.nc, ratio, rng)), ctx, conj), op_h(R, ctx)]
    if S.mc:
        pairs = [[(j + (S.I[j][k] << n), k) for k in range(S.sc)] for j in range(S.nc)]
        ops += [op_h(K, ctx), op_sketch(XorSketch(C + R, K, pairs, Stream(S.nc, ratio, rng)), ctx, conj), op_h(K, ctx)]
    return ops


def elem_ops(eng, S, ratio, rng, ctx, conj):
    sk = ElementSketch(eng.reg["R"], eng.reg["C"], eng.reg["e"][0], S.rows_values(), Stream(S.nr, ratio, rng))
    return lcu_sine_frame(eng.reg["e"][0], [op_sketch(sk, ctx, conj)], ctx, conj)


def u_ops(eng, S, ratio, rng, ctx=(), conj=None):
    """U' = SWAP(R,C) T_col^dag E T_row: <0_C 0_K 0_e| <j|_R U' |i>_R |0..> = A_ij / sqrt(sr sc)."""
    tc = t_col_ops(eng, S, ratio, rng, ctx, conj)
    mark = [dict(kind="call", fn=lambda e, inv: record_cuts(e, "after_T_row"))] if RECORDER is not None else []
    return (t_row_ops(eng, S, ratio, rng, ctx, conj) + mark + elem_ops(eng, S, ratio, rng, ctx, conj) +
            inv_ops(tc) + [dict(kind="swap", A=eng.reg["R"], B=eng.reg["C"], ctx=tuple(ctx))])


def v_ops(eng, S, ratio, rng, conj=None):
    """Hermitian embedding on (h, R): (H X)_h select_h(U', U'^dag) H_h, built fresh each call."""
    h = eng.reg["h"][0]

    def body(e, inverse):
        prog = ([op_h([h])] +
                u_ops(e, S, ratio, rng, ctx=((h, 0),), conj=conj) +
                inv_ops(u_ops(e, S, ratio, rng, ctx=((h, 1),), conj=conj)) +
                [op_x([h]), op_h([h])])
        e.run(prog, inverse=inverse)
    return [dict(kind="call", fn=body)]


def anc_zero_qubits(eng):
    return eng.r("C", "K", "e")


RECORDER = None  # list of (step, {cut name: (rank, entropy)}) when seam recording is on


def cut_entropy(ket, nq, part, drop=()):
    """Schmidt rank and entropy (bits) of `part` against the rest; qubits in `drop` are projected on 1
    (the phase-reference branch) first."""
    t = ket.reshape([2] * nq)  # axis a <-> qubit nq - 1 - a
    ax = lambda q: nq - 1 - q  # noqa: E731
    for q in sorted(drop, reverse=True):
        t = np.take(t, 1, axis=ax(q))
        nq -= 1
        part = [p - (1 if p > q else 0) for p in part]
    rest = [q for q in range(nq) if q not in part]
    m = np.transpose(t, [ax(q) for q in part] + [ax(q) for q in rest]).reshape(1 << len(part), -1)
    s = np.linalg.svd(m, compute_uv=False)
    p = s ** 2 / max(np.sum(s ** 2), 1e-300)
    p = p[p > 1e-12]
    return int(np.sum(s > 1e-6 * s[0])), float(-np.sum(p * np.log2(p)))


def record_cuts(eng, step):
    if RECORDER is None:
        return
    ket = eng.ket()
    z = eng.reg["z"] if "z" in eng.reg else []
    cuts = {"R": eng.r("R"), "R+h": eng.r("R", "h"), "C": eng.r("C"), "R+C": eng.r("R", "C")}
    RECORDER.append((step, {k: cut_entropy(ket, eng.nq, v, z) for k, v in cuts.items()}))


def qsvt_ops(eng, S, ang, ratio, rng, conj):
    anc = anc_zero_qubits(eng)
    pi_tbl = lambda a: np.where(np.arange(1 << len(anc)) == 0, a, -a)  # noqa: E731
    ops = [op_diag([], [-math.pi / 2 * len(ang)], conj=conj), op_diag(anc, pi_tbl(ang[0]), conj=conj)]
    for k, a in enumerate(ang[1:]):
        ops += v_ops(eng, S, ratio, rng, conj=conj) + [op_diag(anc, pi_tbl(a), conj=conj)]
        ops += [dict(kind="call", fn=lambda e, inv, k=k: record_cuts(e, k + 1))]
    return ops


def encoded_matrix(S, ratio, rng, gpu=False, mode="batch", hermitian=False):
    """Matrix block-encoded by U' (or by the Hermitian embedding V), column by column."""
    layout = blockenc_layout(S, [("h", 1)])
    D = S.dim
    out = np.zeros((2 * D, 2 * D) if hermitian else (D, D), dtype=complex)
    cols = range(2 * D) if hermitian else range(D)
    samples = 0
    for col in cols:
        eng = Engine(layout, gpu, mode, ref=True)
        R, h = eng.reg["R"], eng.reg["h"][0]
        i, hb = (col % D, col // D) if hermitian else (col, 0)
        eng.x([R[m] for m in range(S.n) if (i >> m) & 1])
        if hb:
            eng.x([h])
        ops = v_ops(eng, S, ratio, rng) if hermitian else u_ops(eng, S, ratio, rng)
        eng.run(ops)
        samples += eng.samples
        ket = eng.ket()
        fixed = {q: 0 for q in anc_zero_qubits(eng)}
        if hermitian:
            v = eng.project(ket, fixed, R + [h])
            out[:, col] = v
        else:
            fixed[h] = 0
            out[:, col] = eng.project(ket, fixed, R)
    return out, samples


# ----------------------------------------------------------------------------------------------------
# Datasets (synthetic, sparse, documented in README)
# ----------------------------------------------------------------------------------------------------

def sentiment_data(rng, n_train=24, n_test=48, D=8, max_words=3):
    """Reviews over a D-word vocabulary; half the words positive, half negative; label = sign of sum."""
    w = np.concatenate([np.linspace(1.0, 0.4, D // 2), -np.linspace(1.0, 0.4, D - D // 2)])

    def draw(n):
        X = np.zeros((n, D))
        y = np.zeros(n)
        for r in range(n):
            while True:
                k = rng.integers(1, min(max_words, D) + 1)
                words = rng.choice(D, k, replace=False)
                s = w[words].sum() + 0.3 * rng.normal()
                if abs(s) > 1e-9:
                    break
            X[r, words] = 1.0 / math.sqrt(k)
            y[r] = 1.0 if s > 0 else -1.0
        return X, y
    Xtr, ytr = draw(n_train)
    Xte, yte = draw(n_test)
    return Xtr, ytr, Xte, yte


def cells_data(rng, n_cells=24, D=8, frac_a=0.65):
    """Two cell types with marker genes; sparse non-negative expression in {0, .5, 1}."""
    X = np.zeros((n_cells, D))
    labels = np.zeros(n_cells, dtype=int)
    for r in range(n_cells):
        a = rng.random() < frac_a
        labels[r] = 0 if a else 1
        markers = [0, 1, 2] if a else [3, 4]
        for g in markers:
            if rng.random() < 0.8:
                X[r, g] = 1.0 if rng.random() < 0.6 else 0.5
        noise = rng.choice([5, 6, 7])
        if rng.random() < 0.3:
            X[r, noise] = 0.5
        if not X[r].any():
            X[r, markers[0]] = 0.5
    Xte = np.zeros((32, D))
    for r in range(32):
        a = r % 2 == 0
        for g in ([0, 1, 2] if a else [3, 4]):
            if rng.random() < 0.8:
                Xte[r, g] = 1.0 if rng.random() < 0.6 else 0.5
        if not Xte[r].any():
            Xte[r, 0 if a else 3] = 0.5
    return X, labels, Xte


# ----------------------------------------------------------------------------------------------------
# Pipelines
# ----------------------------------------------------------------------------------------------------

def inverse_angles(delta, degree):
    f = lambda x: (delta / np.where(x == 0, 1, x)) * (1 - np.exp(-5 * (x / delta) ** 2))  # noqa: E731
    ang, c, sc = qsvt_angles(f, degree, 1, max_abs=0.9)
    xs = np.linspace(delta, 1, 400)
    rel = np.max(np.abs(cheb(c, xs) / sc - delta / xs) / (delta / xs))
    return ang, c, sc, rel


def threshold_angles(tau, width, degree):
    f = lambda x: 0.5 * (1 + np.tanh((x ** 2 - tau ** 2) / width))  # noqa: E731
    ang, c, sc = qsvt_angles(f, degree, 0, max_abs=0.95)
    return ang, c, sc


def run_pipeline(S, prep, ang, ratio, rng, gpu, mode, h_in, label_ratio=None):
    """prep(eng) loads the input on R; returns postselected R vector, success prob, samples, timings."""
    layout = blockenc_layout(S, [("h", 1), ("b", 1), ("as", 1), ("bs", 1)])
    eng = Engine(layout, gpu, mode, ref=True)
    h, b = eng.reg["h"][0], eng.reg["b"][0]
    t0 = time.time()
    prep_info = prep(eng)
    if h_in == 1:
        eng.x([h])
    eng.h([h, b])
    eng.run(qsvt_ops(eng, S, ang, ratio, rng, conj=b))
    eng.h([b, h])
    ket = eng.ket()
    fixed = {q: 0 for q in anc_zero_qubits(eng) + [b] + eng.reg["as"] + eng.reg["bs"]}
    fixed[h] = 1
    v = eng.project(ket, fixed, eng.reg["R"])
    return dict(vec=v, p_success=float(np.vdot(v, v).real), samples=eng.samples,
                sketch_rotations=eng.sketch_gates, qrack_calls=eng.gates, seconds=time.time() - t0,
                qubits=eng.nq, prep=prep_info)


def cmd_lssvm(a):
    rng = np.random.default_rng(a.seed)
    Xtr, ytr, Xte, yte = sentiment_data(rng, a.ntrain, a.ntest, a.D)
    N, D = Xtr.shape
    lam = a.lam
    At = np.vstack([Xtr, math.sqrt(lam) * np.eye(D)])           # augmented (N + D) x D
    S = SparseMatrix(At)
    c = S.norm_const()
    ytil = np.zeros(S.dim)
    ytil[:N] = ytr
    w_cls = np.linalg.lstsq(At, np.concatenate([ytr, np.zeros(D)]), rcond=None)[0]
    sv = np.linalg.svd(At, compute_uv=False) / c
    delta = 0.9 * sv.min()
    ang, coef, sc, rel = inverse_angles(delta, a.degree)
    acc_cls = float(np.mean(np.sign(Xte @ w_cls) == yte))
    base = dict(cmd="lssvm", N=N, D=D, lam=lam, n=S.n, sr=S.sr, sc=S.sc, subnorm=c,
                sv_min=float(sv.min()), sv_max=float(sv.max()), kappa=float(sv.max() / sv.min()),
                degree=len(ang) - 1, poly_rel_err=rel, acc_classical=acc_cls)
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in base.items()}))
    for ratio in a.ratio:
        for rep in range(a.reps if ratio > 0 else 1):
            def prep(eng, ratio=ratio):
                if a.label_prep == "exact":
                    st = ytil / np.linalg.norm(ytil)
                    full = np.zeros(1 << eng.nq, dtype=complex)
                    z = eng.reg["z"][0]
                    full[0] = 1 / math.sqrt(2)
                    for x in range(S.dim):
                        full[(1 << z) + sum(((x >> m) & 1) << q for m, q in enumerate(eng.reg["R"]))] += \
                            st[x] / math.sqrt(2)
                    eng.sim.in_ket(full.tolist())
                    return dict(label_prep="exact")
                ss = StateSketch(eng.reg["R"], eng.reg["as"][0], eng.reg["bs"][0], ytil,
                                 ratio, rng, aa=True)
                eng.run(ss.ops())
                return dict(label_prep="sketch", aa_rounds=ss.aa_rounds, label_queries=ss.queries())
            res = run_pipeline(S, prep, ang, ratio, rng, a.gpu, a.mode, h_in=0)
            w = res["vec"][:D].real
            pred = np.sign(Xte @ w)
            rec = dict(base, ratio=ratio, rep=rep,
                       cos_w=float(np.dot(w, w_cls) / (np.linalg.norm(w) * np.linalg.norm(w_cls) + 1e-300)),
                       acc_quantum=float(np.mean(pred == yte)),
                       agree_classical=float(np.mean(pred == np.sign(Xte @ w_cls))),
                       p_success=res["p_success"], samples=res["samples"],
                       sketch_rotations=res["sketch_rotations"], qrack_calls=res["qrack_calls"],
                       qubits=res["qubits"], seconds=round(res["seconds"], 2), **res["prep"])
            emit(a, rec)


def cmd_pca(a):
    rng = np.random.default_rng(a.seed)
    X, labels, Xte = cells_data(rng, a.ntrain, a.D)
    S = SparseMatrix(X)
    c = S.norm_const()
    U_, s_, Vt = np.linalg.svd(X, full_matrices=False)
    v1 = Vt[0]
    g_idx = int(np.argmax(np.linalg.norm(X, axis=0)))
    g = np.zeros(X.shape[1])
    g[g_idx] = 1.0
    tau = 0.5 * (s_[0] + s_[1]) / c
    width = a.width * ((s_[0] / c) ** 2 - (s_[1] / c) ** 2)
    ang, coef, sc = threshold_angles(tau, width, a.degree - (a.degree % 2))
    target = (v1 @ g) * v1
    xi_cls = Xte @ target
    base = dict(cmd="pca", N=X.shape[0], D=X.shape[1], n=S.n, sr=S.sr, sc=S.sc, subnorm=c,
                sigma1=float(s_[0] / c), sigma2=float(s_[1] / c), gap=float((s_[0] - s_[1]) / c),
                degree=len(ang) - 1, guide=g_idx, overlap_g_v1=float(abs(v1 @ g)),
                poly_at_s1=float(cheb(coef, s_[0] / c) / sc), poly_at_s2=float(cheb(coef, s_[1] / c) / sc))
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in base.items()}))
    for ratio in a.ratio:
        for rep in range(a.reps if ratio > 0 else 1):
            def prep(eng):
                eng.x([q for m, q in enumerate(eng.reg["R"]) if (g_idx >> m) & 1])
                return dict(label_prep="basis")
            res = run_pipeline(S, prep, ang, ratio, rng, a.gpu, a.mode, h_in=1)
            w = res["vec"][:X.shape[1]].real
            wn = w / (np.linalg.norm(w) + 1e-300)
            xi_q = Xte @ wn * np.linalg.norm(target)
            rec = dict(base, ratio=ratio, rep=rep,
                       fid_v1=float(abs(wn @ v1) ** 2),
                       explained_rel=float((wn @ X.T @ X @ wn) / (v1 @ X.T @ X @ v1)),
                       xi_rel_err=float(np.linalg.norm(xi_q - xi_cls) / np.linalg.norm(xi_cls)),
                       type_sep_acc=float(np.mean((np.sign(xi_q) == np.sign(xi_cls)) | (np.abs(xi_cls) < 1e-9))),
                       p_success=res["p_success"], samples=res["samples"],
                       sketch_rotations=res["sketch_rotations"], qrack_calls=res["qrack_calls"],
                       qubits=res["qubits"], seconds=round(res["seconds"], 2))
            emit(a, rec)


def cmd_state(a):
    rng = np.random.default_rng(a.seed)
    n = a.n
    N = 1 << n
    kinds = a.vectors
    for kind in kinds:
        if kind == "flat":
            v = rng.choice([-1.0, 1.0], N)
        elif kind == "gauss":
            v = rng.normal(size=N)
        elif kind == "sparse":
            v = np.zeros(N)
            v[rng.choice(N, max(1, N // 16), replace=False)] = rng.normal(size=max(1, N // 16))
        elif kind == "basis":
            v = np.zeros(N)
            v[rng.integers(N)] = 1.0
        elif kind == "power":
            v = rng.normal(size=N) / (1 + np.arange(N)) ** 0.75
        else:
            raise ValueError(kind)
        target = v / np.linalg.norm(v)
        for ratio in a.ratio:
            for aa in ([False, True] if a.aa == "both" else [a.aa == "on"]):
                fids, ps, samp, secs, rot = [], [], [], [], []
                for rep in range(a.reps):
                    eng = Engine([("D", n), ("a", 1), ("b", 1)], a.gpu, a.mode)
                    ss = StateSketch(eng.reg["D"], eng.reg["a"][0], eng.reg["b"][0], v, ratio, rng, aa=aa)
                    t0 = time.time()
                    eng.run(ss.ops())
                    secs.append(time.time() - t0)
                    ket = eng.ket()
                    psi = eng.project(ket, {eng.reg["a"][0]: 0, eng.reg["b"][0]: 0}, eng.reg["D"])
                    p = float(np.vdot(psi, psi).real)
                    ps.append(p)
                    fids.append(float(abs(np.vdot(target, psi)) ** 2 / max(p, 1e-300)))
                    samp.append(ss.samples_per_prep())
                    rot.append(eng.sketch_gates)
                emit(a, dict(cmd="state", n=n, N=N, vector=kind, ratio=ratio, aa=aa, aa_rounds=ss.aa_rounds,
                             degree=len(ss.ang) - 1, reps=a.reps, mode=a.mode,
                             infid=float(1 - np.mean(fids)), p_success=float(np.mean(ps)),
                             p_theory=ss.p_theory, samples=int(np.mean(samp)),
                             rotations=int(np.mean(rot)), seconds=round(float(np.mean(secs)), 3)))


def cmd_seams(a):
    """Bond requirements of a patched layout: Schmidt rank / entropy across register cuts."""
    global RECORDER
    rng = np.random.default_rng(a.seed)
    n = a.n
    N = 1 << n
    h = n // 2
    for kind in a.vectors:
        if kind == "product":
            v = np.kron(rng.normal(size=1 << (n - h)), rng.normal(size=1 << h))
        elif kind == "gauss":
            v = rng.normal(size=N)
        elif kind == "basis":
            v = np.zeros(N)
            v[rng.integers(N)] = 1.0
        elif kind == "flat":
            v = rng.choice([-1.0, 1.0], N)
        else:
            continue
        s = rng.choice([-1.0, 1.0], N)
        bp = walsh(s * v) / math.sqrt(N)
        rk_b, S_b = cut_entropy(v / np.linalg.norm(v), n, list(range(h)))
        rk_p, S_p = cut_entropy(bp / np.linalg.norm(bp), n, list(range(h)))
        emit(a, dict(cmd="seams", part="state", n=n, vector=kind, rank_b=rk_b, S_b=S_b,
                     rank_bprime=rk_p, S_bprime=S_p, max_rank=1 << h))
    for task in ("lssvm", "pca"):
        RECORDER = []

        class A_:
            pass
        a2 = A_()
        a2.__dict__.update(dict(seed=a.seed, ntrain=a.ntrain, ntest=a.ntest, D=a.D, lam=a.lam, degree=a.degree,
                                width=a.width, ratio=[0], reps=1, gpu=a.gpu, mode="batch",
                                label_prep="exact", out=None))
        capture(cmd_lssvm if task == "lssvm" else cmd_pca, a2)
        rec, RECORDER = RECORDER, None
        for cut in ("R", "R+h", "C", "R+C"):
            steps = [r for st, r in rec if st != "after_T_row"]
            tr = [r for st, r in rec if st == "after_T_row"]
            emit(a, dict(cmd="seams", part=task, cut=cut,
                         max_rank_qsvt=max(r[cut][0] for r in steps),
                         max_S_qsvt=max(r[cut][1] for r in steps),
                         final_rank=steps[-1][cut][0], final_S=steps[-1][cut][1],
                         rank_after_T_row=max(r[cut][0] for r in tr), S_after_T_row=max(r[cut][1] for r in tr)))


def cmd_blockenc(a):
    rng = np.random.default_rng(a.seed)
    if a.matrix == "sentiment":
        Xtr, _, _, _ = sentiment_data(rng, a.ntrain, 0, a.D)
        A = np.vstack([Xtr, math.sqrt(a.lam) * np.eye(a.D)])
    elif a.matrix == "cells":
        A, _, _ = cells_data(rng, a.ntrain, a.D)
    else:
        nn = 1 << a.n
        A = np.zeros((nn, nn))
        for i in range(nn):
            for j in rng.choice(nn, 2, replace=False):
                A[i, j] = rng.uniform(-1, 1)
    S = SparseMatrix(A)
    target = np.zeros((S.dim, S.dim))
    target[:S.nr, :S.nc] = S.A
    target = target / S.norm_const()
    for ratio in a.ratio:
        for rep in range(a.reps if ratio > 0 else 1):
            t0 = time.time()
            B, samples = encoded_matrix(S, ratio, rng, a.gpu, a.mode)
            err = np.linalg.norm(B.T - target, 2)  # B[j, i] = <j|U'|i> ~ A_ij / sqrt(sr sc)
            emit(a, dict(cmd="blockenc", matrix=a.matrix, n=S.n, sr=S.sr, sc=S.sc, ratio=ratio, rep=rep,
                         mode=a.mode, err_op=float(err), err_rel=float(err / np.linalg.norm(target, 2)),
                         imag_max=float(np.abs(B.imag).max()), samples_per_query=samples // S.dim,
                         seconds=round(time.time() - t0, 2)))


# ----------------------------------------------------------------------------------------------------
# Reference cross-check
# ----------------------------------------------------------------------------------------------------

def cmd_refcheck(a):
    sys.path.insert(0, a.ref)
    with contextlib.redirect_stdout(io.StringIO()):
        import jax
        import jax.numpy as jnp
        from jax import random
        import qos_sampling
        import utils as rutils
    rng = np.random.default_rng(a.seed)
    out = []
    # 1. state sketch: same samples, same signs, same arcsin QSVT degree
    for n in (4, 6):
        N = 1 << n
        v = rng.normal(size=N)
        v = v / np.linalg.norm(v)
        deg_ref = 4
        M = 64 * N * deg_ref
        idx = rng.integers(0, N, M)
        key = random.PRNGKey(int(a.seed))
        with contextlib.redirect_stdout(io.StringIO()):
            ref = np.asarray(qos_sampling.q_state_sketch((jnp.asarray(idx), jnp.asarray(v[idx])), N, 1.0, key,
                                                         degree=deg_ref))
        k2, sub = random.split(key)
        signs = np.asarray(random.choice(sub, jnp.array([1.0, -1.0]), shape=(N,)))
        # ours, same three groups the reference uses (it drops the 4th group)
        eng = Engine([("D", n), ("a", 1), ("b", 1)], a.gpu, "batch")
        ss = StateSketch(eng.reg["D"], eng.reg["a"][0], eng.reg["b"][0], v, 0, rng, aa=False, signs=signs)
        L = M // deg_ref
        groups = [np.bincount(idx[g * L:(g + 1) * L], minlength=N) * (N / L) for g in range(deg_ref - 1)]
        it = iter(groups)

        class FixedStream:
            def counts(self):
                return next(it), 0
        ops = ss.ops()
        for op in ops:
            if op["kind"] == "sketch":
                op["sk"].stream = FixedStream()
        eng.run(ops)
        psi = eng.project(eng.ket(), {eng.reg["a"][0]: 0, eng.reg["b"][0]: 0}, eng.reg["D"])
        F = abs(np.vdot(ref / np.linalg.norm(ref), psi / np.linalg.norm(psi))) ** 2
        amp_ratio = np.linalg.norm(psi) / np.linalg.norm(ref)
        out.append(dict(check="state_sketch", n=n, F_ours_vs_ref=float(F), norm_ratio=float(amp_ratio)))
    # 2. Lemma-48 block encoding with exact oracles vs the reference assembly
    Xtr, _, _, _ = sentiment_data(rng, 12, 0, 4)
    A = np.vstack([Xtr, math.sqrt(0.5) * np.eye(4)])
    S = SparseMatrix(A)
    B, _ = encoded_matrix(S, 0, rng)
    target = np.zeros((S.dim, S.dim))
    target[:S.nr, :S.nc] = A
    rows = np.zeros((S.dim, S.sr, S.dim))
    cols = np.zeros((S.dim, S.sc, S.dim))
    for i in range(S.nr):
        for k in range(S.sr):
            rows[i, k, S.J[i][k]] = 1
    for j in range(S.nc):
        for k in range(S.sc):
            cols[j, k, S.I[j][k]] = 1
    refB = np.asarray(rutils.block_encoding_from_sparse_oracles(jnp.asarray(rows), jnp.asarray(cols),
                                                                jnp.asarray(target.reshape(-1))))
    out.append(dict(check="blockenc_exact", err_ours_vs_target=float(np.abs(B.T - target / S.norm_const()).max()),
                    err_ref_vs_target=float(np.abs(refB - target / S.norm_const()).max()),
                    err_ours_vs_ref=float(np.abs(B.T - refB).max())))
    for r in out:
        emit(a, dict(cmd="refcheck", **r))


# ----------------------------------------------------------------------------------------------------
# selftest
# ----------------------------------------------------------------------------------------------------

def cmd_selftest(a):
    rng = np.random.default_rng(5)
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name} {info}")

    # QSVT convention on a scalar sine block encoding
    ang, c, sc = arcsin_angles(3)
    for g in (0.2, 0.6):
        eng = Engine([("e", 1), ("b", 1)], a.gpu, ref=True)
        e, b = 0, 1
        eng.h([b])
        ops = [op_diag([], [-math.pi / 2 * len(ang)], conj=b), op_diag([e], [ang[0], -ang[0]], conj=b)]
        for an in ang[1:]:
            ops += lcu_sine_frame(e, [op_diag([e], [g, -g], conj=b)], conj=b) + [op_diag([e], [an, -an], conj=b)]
        eng.run(ops)
        eng.h([b])
        amp = eng.project(eng.ket(), {}, [e, b])[0]
        want = cheb(c, math.sin(g))
        check(f"arcsin QSVT + Re-LCU at G={g}", abs(amp.real - want) < 1e-4 and abs(amp.imag) < 1e-4,
              f"amp={amp:.5f} want={want:.5f}")

    # gates mode = batch mode, per sketch kind
    for kind in ("zstring", "element", "xor"):
        kets = []
        for mode in ("gates", "batch"):
            r2 = np.random.default_rng(9)
            if kind == "zstring":
                eng = Engine([("D", 3), ("a", 1)], a.gpu, mode)
                for q in range(4):
                    eng.sim.h(q)
                v = r2.normal(size=8)
                sk = ZStringSketch(eng.reg["D"], 3, v, r2.choice([-1.0, 1.0], 8), 1 / 3, np.linalg.norm(v),
                                   Stream(8, 6, r2))
            elif kind == "element":
                eng = Engine([("R", 2), ("C", 2), ("e", 1)], a.gpu, mode)
                for q in range(5):
                    eng.sim.h(q)
                rows = [[(1, 0.4), (3, -0.7)], [(0, 0.9)], [(2, 0.2)], [(1, -0.3)]]
                sk = ElementSketch([0, 1], [2, 3], 4, rows, Stream(4, 6, r2))
            else:
                eng = Engine([("P", 3), ("T", 2)], a.gpu, mode)
                for q in range(5):
                    eng.sim.h(q)
                pairs = [[(0, 1), (4, 2)], [(1, 3), (5, 0)], [(2, 2), (6, 1)], [(3, 3), (7, 2)]]
                sk = XorSketch([0, 1, 2], [3, 4], pairs, Stream(4, 6, r2))
            eng.run([op_sketch(sk)])
            kets.append(eng.ket())
        F = abs(np.vdot(kets[0], kets[1])) ** 2
        check(f"{kind}: per-sample gates = batched diagonal", F > 1 - 1e-5, f"F={F:.7f}")

    # state sketch with exact oracles reproduces |v> up to the degree-3 arcsin fit
    eng = Engine([("D", 4), ("a", 1), ("b", 1)], a.gpu)
    v = rng.normal(size=16)
    ss = StateSketch(eng.reg["D"], 4, 5, v, 0, rng, aa=True)
    eng.run(ss.ops())
    psi = eng.project(eng.ket(), {4: 0, 5: 0}, eng.reg["D"])
    p = np.vdot(psi, psi).real
    F = abs(np.vdot(v / np.linalg.norm(v), psi)) ** 2 / p
    check("state sketch, exact oracles, AA", F > 0.995 and p > 0.8,
          f"F={F:.5f} p={p:.3f} rounds={ss.aa_rounds}")

    # Lemma-48 block encoding with exact oracles, unitary and Hermitian embedding
    Xtr, _, _, _ = sentiment_data(rng, 6, 0, 2)
    A = np.vstack([Xtr, math.sqrt(0.5) * np.eye(2)])
    S = SparseMatrix(A)
    B, _ = encoded_matrix(S, 0, rng)
    tgt = np.zeros((S.dim, S.dim))
    tgt[:S.nr, :S.nc] = A / S.norm_const()
    # encoded_matrix returns B[j, i] = <j|U'|i>, which u_ops defines as A_ij / sqrt(sr sc)
    err = np.abs(B.T - tgt).max()
    check("block encoding <j|U'|i> = A_ij / sqrt(sr sc)", err < 1e-4, f"err={err:.1e} sr={S.sr} sc={S.sc}")
    Bh, _ = encoded_matrix(S, 0, rng, hermitian=True)
    Hm = np.linalg.norm(Bh - Bh.conj().T)
    sv1 = np.sort(np.linalg.svd(tgt, compute_uv=False))
    ev = np.sort(np.abs(np.linalg.eigvalsh((Bh + Bh.conj().T) / 2)))
    ev_ok = np.allclose(np.sort(np.concatenate([sv1, sv1])), ev, atol=1e-4)
    check("Hermitian embedding: Hermitian, eigenvalues +-sigma", Hm < 1e-4 and ev_ok, f"herm_err={Hm:.1e}")

    # gates mode block encoding at a finite ratio = batch mode (same samples)
    Bg, _ = encoded_matrix(S, 4, np.random.default_rng(3), mode="gates")
    Bb, _ = encoded_matrix(S, 4, np.random.default_rng(3), mode="batch")
    check("block encoding gates = batch at M/units = 4", np.abs(Bg - Bb).max() < 1e-4,
          f"diff={np.abs(Bg - Bb).max():.1e}")

    # LS-SVM with exact oracles and exact label state matches the classical ridge direction
    class A_:
        pass
    a2 = A_()
    a2.__dict__.update(dict(seed=1, ntrain=6, ntest=16, D=2, lam=0.5, degree=31, ratio=[0], reps=1,
                            gpu=a.gpu, mode="batch", label_prep="exact", out=None, quiet=True))
    rec = capture(cmd_lssvm, a2)
    check("LS-SVM exact-oracle QSVT ~ classical ridge", rec and rec[-1]["cos_w"] > 0.99,
          f"cos={rec[-1]['cos_w'] if rec else None}")
    print("selftest", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------------

_CAPTURE = None


def capture(fn, a):
    global _CAPTURE
    _CAPTURE = []
    with contextlib.redirect_stdout(io.StringIO()):
        fn(a)
    out, _CAPTURE = _CAPTURE, None
    return out


def emit(a, rec):
    clean = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in rec.items()}
    if _CAPTURE is not None:
        _CAPTURE.append(clean)
    print(json.dumps(clean))
    if getattr(a, "out", None):
        with open(a.out, "a") as fh:
            fh.write(json.dumps(clean) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["state", "blockenc", "lssvm", "pca", "seams", "refcheck", "selftest"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--ratio", type=float, nargs="+", default=[0, 16, 64])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--vectors", nargs="+", default=["flat", "gauss", "sparse", "basis", "power"])
    ap.add_argument("--aa", default="both", choices=["on", "off", "both"])
    ap.add_argument("--matrix", default="sentiment", choices=["sentiment", "cells", "random"])
    ap.add_argument("--ntrain", type=int, default=24)
    ap.add_argument("--ntest", type=int, default=48)
    ap.add_argument("--D", type=int, default=8)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--degree", type=int, default=61)
    ap.add_argument("--width", type=float, default=0.15, help="pca: threshold width / (s1^2 - s2^2)")
    ap.add_argument("--label-prep", dest="label_prep", default="sketch", choices=["sketch", "exact"])
    ap.add_argument("--mode", default="batch", choices=["batch", "gates"])
    ap.add_argument("--ref", default="../../../ext/qos-ref", help="refcheck: path to the reference repo")
    ap.add_argument("--gpu", action="store_true", help="OpenCL (sets QRACK_OCL_SYNC=1)")
    ap.add_argument("--seed", type=int, default=2604)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    return {"state": cmd_state, "blockenc": cmd_blockenc, "lssvm": cmd_lssvm, "pca": cmd_pca, "seams": cmd_seams,
            "refcheck": cmd_refcheck, "selftest": cmd_selftest}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
