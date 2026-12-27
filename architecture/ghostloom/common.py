"""Shared pure-Python reference simulators, lazy PyQrack adapters, and metrics.

All Python source in architecture/ghostloom/ is strictly ASCII-only and
OpenCL/CPU-only (no CUDA dependencies). pyqrack is NEVER imported at module
import time; availability checks use importlib.util.find_spec only.

Qubit indexing is little-endian throughout: basis index ``idx`` encodes qubit
``q`` in bit ``(idx >> q) & 1``, matching PyQrack.
"""

from __future__ import annotations

import cmath
import importlib.util
import inspect
import math
import random
from typing import Any, Iterable, Sequence


def pyqrack_available() -> bool:
    """Return True if pyqrack is importable without importing it."""
    return importlib.util.find_spec("pyqrack") is not None


def _import_pyqrack() -> Any:
    """Lazily import pyqrack inside worker/adapter construction only."""
    import pyqrack  # noqa: PLC0415

    return pyqrack


def _filter_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Filter keyword arguments to those accepted by callable ``fn``."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def resolve_backend(backend: str = "auto") -> str:
    """Resolve backend choice ('auto', 'python', or 'pyqrack')."""
    b = str(backend).lower()
    if b == "auto":
        return "pyqrack" if pyqrack_available() else "python"
    if b == "python":
        return "python"
    if b == "pyqrack":
        if not pyqrack_available():
            raise RuntimeError(
                "Backend 'pyqrack' requested, but pyqrack is not installed. "
                "Use --backend python (or --backend auto) on CPU-only hosts, "
                "or run ghostloom_colab.ipynb on Google Colab."
            )
        return "pyqrack"
    raise ValueError(f"Unsupported backend: {backend!r}")


def _mat2_rz(theta: float) -> list[complex]:
    half = 0.5 * float(theta)
    return [cmath.exp(-1j * half), 0.0j, 0.0j, cmath.exp(1j * half)]


def _mat2_rx(theta: float) -> list[complex]:
    half = 0.5 * float(theta)
    c = math.cos(half)
    s = -1j * math.sin(half)
    return [complex(c, 0.0), s, s, complex(c, 0.0)]


def _mat2_phase(theta: float) -> list[complex]:
    return [1.0 + 0.0j, 0.0j, 0.0j, cmath.exp(1j * float(theta))]


def _mat2_h() -> list[complex]:
    s = 1.0 / math.sqrt(2.0)
    return [complex(s, 0.0), complex(s, 0.0), complex(s, 0.0), complex(-s, 0.0)]


def _mat2_x() -> list[complex]:
    return [0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 0.0j]


def _mat2_z() -> list[complex]:
    return [1.0 + 0.0j, 0.0j, 0.0j, -1.0 + 0.0j]


class PyStatevectorSim:
    """Zero-dependency pure-Python complex128 statevector simulator."""

    def __init__(self, n_qubits: int, max_qubits: int = 14) -> None:
        if n_qubits < 1 or n_qubits > max_qubits:
            raise ValueError(
                f"PyStatevectorSim supports 1..{max_qubits} qubits, got {n_qubits}"
            )
        self.n_qubits = int(n_qubits)
        self.dim = 1 << self.n_qubits
        self.state: list[complex] = [0.0j] * self.dim
        self.state[0] = 1.0 + 0.0j

    def reset_all(self) -> None:
        self.state = [0.0j] * self.dim
        self.state[0] = 1.0 + 0.0j

    def _check_q(self, q: int) -> int:
        qi = int(q)
        if qi < 0 or qi >= self.n_qubits:
            raise IndexError(f"Qubit {qi} out of range 0..{self.n_qubits - 1}")
        return qi

    def u2x2(self, q: int, m: Sequence[complex]) -> None:
        qi = self._check_q(q)
        m00, m01, m10, m11 = m[0], m[1], m[2], m[3]
        step = 1 << qi
        stride = step << 1
        st = self.state
        for base in range(0, self.dim, stride):
            for offset in range(step):
                i0 = base + offset
                i1 = i0 + step
                a0 = st[i0]
                a1 = st[i1]
                st[i0] = m00 * a0 + m01 * a1
                st[i1] = m10 * a0 + m11 * a1

    def h(self, q: int) -> None:
        self.u2x2(q, _mat2_h())

    def x(self, q: int) -> None:
        qi = self._check_q(q)
        step = 1 << qi
        stride = step << 1
        st = self.state
        for base in range(0, self.dim, stride):
            for offset in range(step):
                i0 = base + offset
                i1 = i0 + step
                st[i0], st[i1] = st[i1], st[i0]

    def z(self, q: int) -> None:
        qi = self._check_q(q)
        bit = 1 << qi
        st = self.state
        for idx in range(self.dim):
            if idx & bit:
                st[idx] = -st[idx]

    def rz(self, q: int, theta: float) -> None:
        qi = self._check_q(q)
        half = 0.5 * float(theta)
        e0 = cmath.exp(-1j * half)
        e1 = cmath.exp(1j * half)
        bit = 1 << qi
        st = self.state
        for idx in range(self.dim):
            st[idx] *= e1 if (idx & bit) else e0

    def rx(self, q: int, theta: float) -> None:
        self.u2x2(q, _mat2_rx(theta))

    def phase(self, q: int, theta: float) -> None:
        qi = self._check_q(q)
        e1 = cmath.exp(1j * float(theta))
        bit = 1 << qi
        st = self.state
        for idx in range(self.dim):
            if idx & bit:
                st[idx] *= e1

    def cz(self, a: int, b: int) -> None:
        ai = self._check_q(a)
        bi = self._check_q(b)
        if ai == bi:
            raise ValueError("CZ requires distinct qubits")
        mask = (1 << ai) | (1 << bi)
        st = self.state
        for idx in range(self.dim):
            if (idx & mask) == mask:
                st[idx] = -st[idx]

    def cp(self, a: int, b: int, theta: float) -> None:
        ai = self._check_q(a)
        bi = self._check_q(b)
        if ai == bi:
            raise ValueError("CP requires distinct qubits")
        mask = (1 << ai) | (1 << bi)
        e1 = cmath.exp(1j * float(theta))
        st = self.state
        for idx in range(self.dim):
            if (idx & mask) == mask:
                st[idx] *= e1

    def cx(self, c: int, t: int) -> None:
        ci = self._check_q(c)
        ti = self._check_q(t)
        if ci == ti:
            raise ValueError("CX requires distinct qubits")
        cmask = 1 << ci
        tmask = 1 << ti
        st = self.state
        for idx in range(self.dim):
            if (idx & cmask) and not (idx & tmask):
                j = idx | tmask
                st[idx], st[j] = st[j], st[idx]

    def rzz(self, a: int, b: int, theta: float) -> None:
        ai = self._check_q(a)
        bi = self._check_q(b)
        if ai == bi:
            raise ValueError("RZZ requires distinct qubits")
        half = 0.5 * float(theta)
        ep = cmath.exp(-1j * half)
        em = cmath.exp(1j * half)
        amask = 1 << ai
        bmask = 1 << bi
        st = self.state
        for idx in range(self.dim):
            parity = bool(idx & amask) ^ bool(idx & bmask)
            st[idx] *= em if parity else ep

    def prob1(self, q: int) -> float:
        qi = self._check_q(q)
        bit = 1 << qi
        p = 0.0
        st = self.state
        for idx in range(self.dim):
            if idx & bit:
                a = st[idx]
                p += a.real * a.real + a.imag * a.imag
        return p

    def z_expectation(self, q: int) -> float:
        return 1.0 - 2.0 * self.prob1(q)

    def x_expectation(self, q: int) -> float:
        qi = self._check_q(q)
        step = 1 << qi
        stride = step << 1
        st = self.state
        val = 0.0
        for base in range(0, self.dim, stride):
            for offset in range(step):
                i0 = base + offset
                i1 = i0 + step
                val += 2.0 * (st[i0].conjugate() * st[i1]).real
        return val

    def zz_expectation(self, a: int, b: int) -> float:
        ai = self._check_q(a)
        bi = self._check_q(b)
        if ai == bi:
            return 1.0
        amask = 1 << ai
        bmask = 1 << bi
        st = self.state
        val = 0.0
        for idx in range(self.dim):
            amp = st[idx]
            p = amp.real * amp.real + amp.imag * amp.imag
            parity = bool(idx & amask) ^ bool(idx & bmask)
            val += -p if parity else p
        return val

    def probabilities(self) -> list[float]:
        return [a.real * a.real + a.imag * a.imag for a in self.state]

    def marginal_probabilities(self, qubits: Sequence[int]) -> list[float]:
        qs = [self._check_q(q) for q in qubits]
        out = [0.0] * (1 << len(qs))
        st = self.state
        for idx in range(self.dim):
            amp = st[idx]
            p = amp.real * amp.real + amp.imag * amp.imag
            m_idx = 0
            for pos, q in enumerate(qs):
                if (idx >> q) & 1:
                    m_idx |= 1 << pos
            out[m_idx] += p
        return out

    def bell_fidelity(self, q0: int, q1: int) -> float:
        """Exact overlap <Phi+| rho_{q0, q1} |Phi+> from reduced 2-qubit density matrix."""
        a = self._check_q(q0)
        b = self._check_q(q1)
        if a == b:
            raise ValueError("bell_fidelity requires distinct qubits")
        amask = 1 << a
        bmask = 1 << b
        # Sum over all environment basis states (bits other than a, b).
        rho_00 = 0.0
        rho_33 = 0.0
        rho_03 = 0.0j
        st = self.state
        clear_mask = ~(amask | bmask)
        seen: set[int] = set()
        for idx in range(self.dim):
            env = idx & clear_mask
            if env in seen:
                continue
            seen.add(env)
            c00 = st[env]
            c11 = st[env | amask | bmask]
            rho_00 += c00.real * c00.real + c00.imag * c00.imag
            rho_33 += c11.real * c11.real + c11.imag * c11.imag
            rho_03 += c00 * c11.conjugate()
        return 0.5 * (rho_00 + rho_33) + rho_03.real

    def sample_shots(
        self, qubits: Sequence[int], shots: int, rng: random.Random
    ) -> list[int]:
        """Sample little-endian integer bitmasks on ``qubits``."""
        probs = self.marginal_probabilities(qubits)
        total = sum(probs)
        cdf: list[float] = []
        acc = 0.0
        for p in probs:
            acc += p / total if total > 0.0 else 0.0
            cdf.append(acc)
        cdf[-1] = 1.0
        out: list[int] = []
        for _ in range(int(shots)):
            u = rng.random()
            lo, hi = 0, len(cdf) - 1
            while lo < hi:
                mid = (lo + hi) >> 1
                if cdf[mid] < u:
                    lo = mid + 1
                else:
                    hi = mid
            out.append(lo)
        return out


class PyQrackSimAdapter:
    """Lazy wrapper around pyqrack.QrackSimulator matching PyStatevectorSim API."""

    def __init__(self, n_qubits: int, is_opencl: bool = False) -> None:
        pq = _import_pyqrack()
        self.n_qubits = int(n_qubits)
        self._pq = pq
        self._pauli_x = pq.Pauli.PauliX
        self._pauli_z = pq.Pauli.PauliZ
        candidates: dict[str, Any] = {
            "isOpenCL": bool(is_opencl),
            "isTensorNetwork": False,
            "isSchmidtDecompose": False,
            "isSchmidtDecomposeMulti": False,
            "isStabilizerHybrid": False,
            "isBinaryDecisionTree": False,
            "isPaged": False,
        }
        kw = _filter_kwargs(pq.QrackSimulator.__init__, candidates)
        self._sim = pq.QrackSimulator(self.n_qubits, **kw)

    def reset_all(self) -> None:
        self._sim.reset_all()

    def u2x2(self, q: int, m: Sequence[complex]) -> None:
        self._sim.mtrx([complex(x) for x in m], int(q))

    def h(self, q: int) -> None:
        self._sim.h(int(q))

    def x(self, q: int) -> None:
        self._sim.x(int(q))

    def z(self, q: int) -> None:
        self._sim.z(int(q))

    def rz(self, q: int, theta: float) -> None:
        self._sim.r(self._pauli_z, float(theta), int(q))

    def rx(self, q: int, theta: float) -> None:
        self._sim.r(self._pauli_x, float(theta), int(q))

    def phase(self, q: int, theta: float) -> None:
        self.u2x2(int(q), _mat2_phase(theta))

    def cz(self, a: int, b: int) -> None:
        self._sim.cz(int(a), int(b))

    def cp(self, a: int, b: int, theta: float) -> None:
        self._sim.mcmtrx([int(a)], _mat2_phase(theta), int(b))

    def cx(self, c: int, t: int) -> None:
        self._sim.mcx([int(c)], int(t))

    def rzz(self, a: int, b: int, theta: float) -> None:
        th = float(theta)
        if hasattr(self._sim, "phase_parity"):
            self._sim.phase_parity(th, [self._pauli_z, self._pauli_z], [int(a), int(b)])
        else:
            self._sim.mcx([int(a)], int(b))
            self._sim.r(self._pauli_z, th, int(b))
            self._sim.mcx([int(a)], int(b))

    def prob1(self, q: int) -> float:
        return float(self._sim.prob(int(q)))

    def z_expectation(self, q: int) -> float:
        return 1.0 - 2.0 * self.prob1(q)

    def x_expectation(self, q: int) -> float:
        return float(self._sim.pauli_expectation([int(q)], [self._pauli_x]))

    def zz_expectation(self, a: int, b: int) -> float:
        return float(
            self._sim.pauli_expectation(
                [int(a), int(b)], [self._pauli_z, self._pauli_z]
            )
        )

    def probabilities(self) -> list[float]:
        return list(self._sim.prob_all())

    def marginal_probabilities(self, qubits: Sequence[int]) -> list[float]:
        qs = [int(q) for q in qubits]
        out: list[float] = []
        n = len(qs)
        for perm in range(1 << n):
            mask = [(perm >> pos) & 1 for pos in range(n)]
            out.append(float(self._sim.prob_perm(qs, mask)))
        return out

    def bell_fidelity(self, q0: int, q1: int) -> float:
        # <Phi+| rho |Phi+> = (1 + <XX> - <YY> + <ZZ>) / 4
        px = self._pq.Pauli.PauliX
        py = self._pq.Pauli.PauliY
        pz = self._pq.Pauli.PauliZ
        qs = [int(q0), int(q1)]
        xx = float(self._sim.pauli_expectation(qs, [px, px]))
        yy = float(self._sim.pauli_expectation(qs, [py, py]))
        zz = float(self._sim.pauli_expectation(qs, [pz, pz]))
        return 0.25 * (1.0 + xx - yy + zz)

    def sample_shots(
        self, qubits: Sequence[int], shots: int, rng: random.Random
    ) -> list[int]:
        del rng
        return [int(x) for x in self._sim.measure_shots([int(q) for q in qubits], int(shots))]


def make_simulator(
    n_qubits: int, backend: str = "auto", is_opencl: bool = False
) -> PyStatevectorSim | PyQrackSimAdapter:
    """Create a simulator instance matching the resolved backend."""
    resolved = resolve_backend(backend)
    if resolved == "pyqrack":
        return PyQrackSimAdapter(n_qubits, is_opencl=is_opencl)
    return PyStatevectorSim(n_qubits)


def _jacobi_symmetric_eigen(
    mat: list[list[float]], max_sweeps: int = 80, tol: float = 1e-13
) -> tuple[list[float], list[list[float]]]:
    """Jacobi eigendecomposition of a real symmetric matrix (pure Python).

    Returns ``(eigenvalues, eigenvectors)`` where column ``k`` of
    ``eigenvectors`` corresponds to ``eigenvalues[k]``.
    """
    n = len(mat)
    a = [list(row) for row in mat]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        p, q = 0, 1
        for i in range(n):
            row = a[i]
            for j in range(i + 1, n):
                val = abs(row[j])
                if val > max_off:
                    max_off = val
                    p, q = i, j
        if max_off <= tol:
            break
        app = a[p][p]
        aqq = a[q][q]
        apq = a[p][q]
        if abs(app - aqq) < 1e-15:
            theta = math.pi / 4.0
        else:
            theta = 0.5 * math.atan2(2.0 * apq, aqq - app)
        c = math.cos(theta)
        s = math.sin(theta)
        for i in range(n):
            if i != p and i != q:
                aip = a[i][p]
                aiq = a[i][q]
                a[i][p] = a[p][i] = c * aip - s * aiq
                a[i][q] = a[q][i] = s * aip + c * aiq
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p][q] = a[q][p] = 0.0
        for i in range(n):
            vip = v[i][p]
            viq = v[i][q]
            v[i][p] = c * vip - s * viq
            v[i][q] = s * vip + c * viq

    evals = [a[i][i] for i in range(n)]
    return evals, v


def _hermitian_svd_truncate(
    state: Sequence[complex], n_a: int, n_b: int, chi_max: int
) -> tuple[list[complex], float, bool]:
    """Exact bipartite Schmidt truncation of ``state`` across ``n_a | n_b``.

    Returns ``(truncated_state, retained_weight, did_truncate)``.
    Uses real 2m x 2m block lifting of Hermitian Gram matrix H = M^dagger M.
    """
    dim_a = 1 << n_a
    dim_b = 1 << n_b
    # M[row_a][col_b] = state[row_a | (col_b << n_a)] (little-endian: A lowest)
    m_mat: list[list[complex]] = [
        [state[a | (b << n_a)] for b in range(dim_b)] for a in range(dim_a)
    ]

    # Pick the smaller side for the Gram matrix.
    transpose_mode = dim_a < dim_b
    if transpose_mode:
        # Gram = M * M^dagger (dim_a x dim_a)
        m_dim = dim_a
        k_dim = dim_b
        gram = [[0.0j] * m_dim for _ in range(m_dim)]
        for i in range(m_dim):
            for j in range(i, m_dim):
                s = 0.0j
                for k in range(k_dim):
                    s += m_mat[i][k] * m_mat[j][k].conjugate()
                gram[i][j] = s
                gram[j][i] = s.conjugate()
    else:
        # Gram = M^dagger * M (dim_b x dim_b)
        m_dim = dim_b
        k_dim = dim_a
        gram = [[0.0j] * m_dim for _ in range(m_dim)]
        for i in range(m_dim):
            for j in range(i, m_dim):
                s = 0.0j
                for k in range(k_dim):
                    s += m_mat[k][i].conjugate() * m_mat[k][j]
                gram[i][j] = s
                gram[j][i] = s.conjugate()

    if chi_max >= m_dim:
        return list(state), 1.0, False

    # Real symmetric 2m x 2m block matrix [[Re(G), -Im(G)], [Im(G), Re(G)]].
    size = 2 * m_dim
    rmat = [[0.0] * size for _ in range(size)]
    for i in range(m_dim):
        for j in range(m_dim):
            g = gram[i][j]
            rmat[i][j] = g.real
            rmat[i][j + m_dim] = -g.imag
            rmat[i + m_dim][j] = g.imag
            rmat[i + m_dim][j + m_dim] = g.real

    evals, evecs = _jacobi_symmetric_eigen(rmat)

    # Extract m orthonormal complex eigenvectors (each real eigenvalue appears twice).
    order = sorted(range(size), key=lambda idx: evals[idx], reverse=True)
    basis: list[tuple[float, list[complex]]] = []
    for idx in order:
        ev = max(0.0, evals[idx])
        vec = [complex(evecs[i][idx], evecs[i + m_dim][idx]) for i in range(m_dim)]
        # Gram-Schmidt orthogonalize against already accepted complex vectors.
        for _, u in basis:
            ov = sum(u[i].conjugate() * vec[i] for i in range(m_dim))
            vec = [vec[i] - ov * u[i] for i in range(m_dim)]
        nrm = math.sqrt(sum(c.real * c.real + c.imag * c.imag for c in vec))
        if nrm > 1e-9:
            vec = [c / nrm for c in vec]
            basis.append((ev, vec))
            if len(basis) == m_dim:
                break

    total_w = sum(ev for ev, _ in basis)
    kept = basis[:chi_max]
    kept_w = sum(ev for ev, _ in kept)
    retained = (kept_w / total_w) if total_w > 0.0 else 1.0
    did_trunc = (total_w - kept_w) > 1e-12

    if not did_trunc:
        return list(state), 1.0, False

    # Reconstruct projected matrix P M (if transpose_mode) or M P (otherwise).
    out = [0.0j] * (dim_a * dim_b)
    norm_scale = 1.0 / math.sqrt(kept_w) if kept_w > 0.0 else 1.0
    if transpose_mode:
        # Project rows of M onto kept eigenvectors of M M^dagger.
        for _, u in kept:
            coeff = [
                sum(u[a].conjugate() * m_mat[a][b] for a in range(dim_a))
                for b in range(dim_b)
            ]
            for a in range(dim_a):
                ua = u[a] * norm_scale
                for b in range(dim_b):
                    out[a | (b << n_a)] += ua * coeff[b]
    else:
        # Project columns of M onto kept eigenvectors of M^dagger M.
        for _, v in kept:
            coeff = [
                sum(m_mat[a][b] * v[b] for b in range(dim_b))
                for a in range(dim_a)
            ]
            for a in range(dim_a):
                ca = coeff[a] * norm_scale
                for b in range(dim_b):
                    out[a | (b << n_a)] += ca * v[b].conjugate()

    return out, retained, True


class PyBipartiteBridgeSim:
    """Pure-Python Schmidt-truncated bipartite QrackBridge simulator.

    Models two patches ``[0..n_a-1]`` and ``[n_a..n_a+n_b-1]`` with bounded
    inter-patch bond rank ``chi = 2**max_bonds``. Every cross-patch two-qubit
    gate triggers exact bipartite Schmidt truncation to rank ``chi``, tracking
    ``truncations`` and cumulative ``fidelity_estimate``.
    """

    def __init__(self, n_a: int, n_b: int, max_bonds: int = 2) -> None:
        if n_a + n_b > 8:
            raise ValueError(
                f"PyBipartiteBridgeSim is intended for <= 8 qubits, got {n_a + n_b}"
            )
        self.n_a = int(n_a)
        self.n_b = int(n_b)
        self.n_qubits = self.n_a + self.n_b
        self.max_bonds = int(max_bonds)
        self.chi_max = 1 << self.max_bonds
        self._sim = PyStatevectorSim(self.n_qubits, max_qubits=8)
        self.truncations = 0
        self.fidelity_estimate = 1.0

    def reset_all(self) -> None:
        self._sim.reset_all()
        self.truncations = 0
        self.fidelity_estimate = 1.0

    def _is_cross(self, a: int, b: int) -> bool:
        return (a < self.n_a) != (b < self.n_a)

    def _maybe_truncate(self, a: int, b: int) -> None:
        if not self._is_cross(a, b):
            return
        new_state, retained, did_trunc = _hermitian_svd_truncate(
            self._sim.state, self.n_a, self.n_b, self.chi_max
        )
        self._sim.state = new_state
        if did_trunc:
            self.truncations += 1
            self.fidelity_estimate *= retained

    def h(self, q: int) -> None:
        self._sim.h(q)

    def x(self, q: int) -> None:
        self._sim.x(q)

    def z(self, q: int) -> None:
        self._sim.z(q)

    def rz(self, q: int, theta: float) -> None:
        self._sim.rz(q, theta)

    def rx(self, q: int, theta: float) -> None:
        self._sim.rx(q, theta)

    def phase(self, q: int, theta: float) -> None:
        self._sim.phase(q, theta)

    def u2x2(self, q: int, m: Sequence[complex]) -> None:
        self._sim.u2x2(q, m)

    def cz(self, a: int, b: int) -> None:
        self._sim.cz(a, b)
        self._maybe_truncate(a, b)

    def cp(self, a: int, b: int, theta: float) -> None:
        self._sim.cp(a, b, theta)
        self._maybe_truncate(a, b)

    def cx(self, c: int, t: int) -> None:
        self._sim.cx(c, t)
        self._maybe_truncate(c, t)

    def rzz(self, a: int, b: int, theta: float) -> None:
        self._sim.rzz(a, b, theta)
        self._maybe_truncate(a, b)

    def z_expectation(self, q: int) -> float:
        return self._sim.z_expectation(q)

    def zz_expectation(self, a: int, b: int) -> float:
        return self._sim.zz_expectation(a, b)

    def probabilities(self) -> list[float]:
        return self._sim.probabilities()

    def prob1(self, q: int) -> float:
        return self._sim.prob1(q)


def rzz_1bond_decomposition(sim: Any, a: int, b: int, theta: float) -> None:
    """Apply RZZ(theta) using 1 bridged controlled-phase gate (up to global phase).

    Matches algorithms/lr-qaoa-fc/fc_bridge_loom.py::_bridge_rzz:
        RZZ(theta) = exp(-i*theta/2) * (P(theta) tensor P(theta)) * CP(-2*theta).
    """
    th = float(theta)
    sim.phase(a, th)
    sim.phase(b, th)
    sim.cp(a, b, -2.0 * th)


def haar_single_qubit_u(rng: random.Random) -> list[complex]:
    """Generate a deterministic Haar-distributed 2x2 unitary (row-major)."""
    u = rng.random()
    theta = 2.0 * math.asin(math.sqrt(u))
    phi = rng.uniform(0.0, 2.0 * math.pi)
    lam = rng.uniform(0.0, 2.0 * math.pi)
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return [
        complex(c, 0.0),
        -cmath.exp(1j * lam) * s,
        cmath.exp(1j * phi) * s,
        cmath.exp(1j * (phi + lam)) * c,
    ]


def classical_fidelity(p: Sequence[float], q: Sequence[float]) -> float:
    """Whole-distribution classical fidelity F_c = (sum sqrt(p_x * q_x))^2."""
    if len(p) != len(q):
        raise ValueError("Distributions must have identical length")
    s = 0.0
    for px, qx in zip(p, q):
        if px > 0.0 and qx > 0.0:
            s += math.sqrt(px * qx)
    return s * s


def product_distribution(dists: Sequence[Sequence[float]]) -> list[float]:
    """Outer product of chip distributions in little-endian global bit order.

    Chip 0 occupies the lowest bits, chip 1 the next bits, etc.
    """
    out = [1.0]
    for d in dists:
        nxt: list[float] = []
        for pd in d:
            for po in out:
                nxt.append(po * pd)
        out = nxt
    return out


def exact_maxcut_optimum(
    n: int, edges: Sequence[tuple[int, int, float]]
) -> tuple[float, int]:
    """Exact brute-force Max-Cut optimum C_max (fixing x_0 = 0 via Z2 symmetry)."""
    if n < 2 or n > 16:
        raise ValueError(f"exact_maxcut_optimum supports 2..16 nodes, got {n}")
    best_c = -1e30
    best_mask = 0
    for mask in range(1 << (n - 1)):
        full = mask << 1  # bit 0 fixed to 0
        c = 0.0
        for u, v, w in edges:
            bu = (full >> u) & 1
            bv = (full >> v) & 1
            if bu != bv:
                c += w
        if c > best_c:
            best_c = c
            best_mask = full
    return best_c, best_mask


def evaluate_cut(mask: int, edges: Sequence[tuple[int, int, float]]) -> float:
    """Evaluate weighted Max-Cut value for little-endian integer bitstring."""
    c = 0.0
    for u, v, w in edges:
        if ((mask >> u) & 1) != ((mask >> v) & 1):
            c += w
    return c


def random_threshold_3sigma(
    edges: Sequence[tuple[int, int, float]], c_max: float, shots: int
) -> float:
    """Analytical 3-sigma random-guessing approximation ratio threshold."""
    sum_w = math.fsum(w for _, _, w in edges)
    sum_w2 = math.fsum(w * w for _, _, w in edges)
    mu = 0.5 * sum_w / c_max
    sigma = 0.5 * math.sqrt(sum_w2) / c_max
    return mu + 3.0 * sigma / math.sqrt(max(1, int(shots)))


def compute_r_eff(
    r_shots: float,
    edges: Sequence[tuple[int, int, float]],
    c_max: float,
    shots: int,
) -> float:
    """Normalized performance above the 3-sigma random-guessing floor."""
    r_rand = random_threshold_3sigma(edges, c_max, shots)
    denom = 1.0 - r_rand
    if abs(denom) < 1e-12:
        return 0.0
    return (float(r_shots) - r_rand) / denom


def lr_qaoa_angles(p: int, delta: float) -> tuple[list[float], list[float]]:
    """Standard linear-ramp QAOA schedule {(beta_k, gamma_k)}_{k=0}^{p-1}."""
    betas: list[float] = []
    gammas: list[float] = []
    denom = float(p)
    for k in range(p):
        frac = (k + 0.5) / denom
        gammas.append(delta * frac)
        betas.append(delta * (1.0 - frac))
    return betas, gammas


def canonical_edge(u: int, v: int) -> tuple[int, int]:
    return (u, v) if u < v else (v, u)


def pairwise_disjoint(sets: Iterable[Sequence[tuple[int, int]]]) -> bool:
    seen: set[tuple[int, int]] = set()
    for s in sets:
        for e in s:
            ce = canonical_edge(e[0], e[1])
            if ce in seen:
                return False
            seen.add(ce)
    return True
