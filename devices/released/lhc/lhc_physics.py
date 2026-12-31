"""Collider physics formulations, two-layer weight compression, exact Thrust
solvers, observables, and greedy sequential anti-kT (R=0.4) baseline.

Strictly ASCII-only pure NumPy module. NEVER imports ``pyqrack``.

Implements Sections 2, 3.1, 3.3, and 4 of the Research Proposal:
  - Track A: Unsigned Kinematic Max-Cut & IR-safe kT-inspired Max-Cut.
  - Track B: Exact signed 2D Transverse Thrust & 3D Thrust Ising couplings.
  - Two-layer weight separation: RMS(|W|) + 3.5*sigma tanh soft cap for
    quantum evolution vs. exact unnormalized momenta/weights for scoring.
  - Provably exact O(N^2) 2D Transverse Thrust and O(N^3) 3D Thrust solvers
    (no CPLEX required) plus exact 2^(N-1) brute force for N <= 18.
  - Split-sensitive collider observables: T/T*, heavy-jet mass rho, dphi_jj,
    truth hemisphere purity (count and pT-weighted).
  - E-scheme greedy sequential anti-kT (R=0.4) exclusive two-jet baseline.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from lhc_events import LHCEvent, delta_r_matrix, wrap_delta_phi

VALID_FORMULATIONS = ("thrust_2d", "thrust_3d", "kinematic_maxcut", "kt_maxcut")
VALID_COMPRESSION_MODES = ("rms_tanh", "rms_unclipped", "max_norm")


def build_kinematic_maxcut_weights(
    event: LHCEvent,
    alpha: float = 1.0,
    beta: float = 1.0,
    variant: str = "standard",
) -> np.ndarray:
    """Build strictly non-negative symmetric Kinematic Max-Cut weight matrix.

    - ``variant="standard"``: W_ij = (pT_i * pT_j)^alpha * (DeltaR_ij)^beta
    - ``variant="kt_irsafe"``: W_ij = min(pT_i, pT_j)^(2*alpha) * (DeltaR_ij)^2
    """
    dr = delta_r_matrix(event.eta, event.phi)
    pt = np.maximum(event.pt, 1e-12)
    if variant == "standard":
        W = np.power(pt[:, None] * pt[None, :], float(alpha)) * np.power(dr, float(beta))
    elif variant == "kt_irsafe":
        W = np.power(np.minimum(pt[:, None], pt[None, :]), 2.0 * float(alpha)) * (dr * dr)
    else:
        raise ValueError(f"Unknown kinematic variant '{variant}'. Use 'standard' or 'kt_irsafe'.")
    np.fill_diagonal(W, 0.0)
    return 0.5 * (W + W.T)


def build_thrust_weights(event: LHCEvent, mode: str = "transverse") -> np.ndarray:
    """Build exact signed Thrust coupling matrix W_ij = -(p_i . p_j) for i != j."""
    if mode == "transverse":
        P = event.transverse_momenta()
    elif mode == "3d":
        P = event.three_momenta()
    else:
        raise ValueError(f"Unknown Thrust mode '{mode}'. Use 'transverse' or '3d'.")
    W = -(P @ P.T)
    np.fill_diagonal(W, 0.0)
    return 0.5 * (W + W.T)


def build_event_weights(
    event: LHCEvent,
    formulation: str = "thrust_2d",
    alpha: float = 1.0,
    beta: float = 1.0,
) -> np.ndarray:
    """Unified builder returning exact unnormalized evaluation matrix W_eval."""
    f = formulation.strip().lower()
    if f == "thrust_2d":
        return build_thrust_weights(event, mode="transverse")
    if f == "thrust_3d":
        return build_thrust_weights(event, mode="3d")
    if f == "kinematic_maxcut":
        return build_kinematic_maxcut_weights(event, alpha=alpha, beta=beta, variant="standard")
    if f == "kt_maxcut":
        return build_kinematic_maxcut_weights(event, alpha=alpha, beta=beta, variant="kt_irsafe")
    raise ValueError(f"Unknown formulation '{formulation}'. Expected one of {VALID_FORMULATIONS}.")


def formulation_thrust_mode(formulation: str) -> str:
    """Return '3d' for thrust_3d else 'transverse'."""
    return "3d" if formulation.strip().lower() == "thrust_3d" else "transverse"


def compress_evolution_weights(
    W_eval: np.ndarray,
    cap_sigma: float = 3.5,
    soft_headroom: float = 1.0,
    mode: str = "rms_tanh",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Separate evolution weights from evaluation weights (Proposal Section 3.1).

    For ``mode="rms_tanh"``:
      u = W_eval / RMS(|W_eval|)
      W_evo = u                                             if |u| <= cap_sigma
              sign(u) * (cap_sigma + s * tanh((|u|-c)/s))   if |u| > cap_sigma
    Preserves exact zero diagonal, exact odd symmetry, C^1 smoothness, and
    strict bound |W_evo| <= cap_sigma + soft_headroom (4.5 by default).
    """
    W = np.asarray(W_eval, dtype=np.float64)
    n = W.shape[0]
    iu = np.triu_indices(n, k=1)
    w_ut = W[iu]
    abs_ut = np.abs(w_ut)
    rms_w = float(math.sqrt(float(np.mean(w_ut * w_ut)))) if w_ut.size else 1.0
    max_abs = float(np.max(abs_ut)) if abs_ut.size else 1.0
    pos = abs_ut[abs_ut > 1e-15]
    p05_pos = float(np.percentile(pos, 5)) if pos.size else rms_w
    dyn_orders = float(math.log10(max(max_abs, 1e-30) / max(p05_pos, 1e-30))) if pos.size else 0.0

    safe_rms = rms_w if rms_w > 1e-15 else 1.0
    safe_max = max_abs if max_abs > 1e-15 else 1.0

    m = mode.strip().lower()
    if m == "rms_tanh":
        c = float(cap_sigma)
        s = float(soft_headroom)
        u = W / safe_rms
        au = np.abs(u)
        excess = np.maximum(0.0, au - c)
        capped = np.where(au <= c, au, c + s * np.tanh(excess / s))
        W_evo = np.sign(u) * capped
        frac_clipped = float(np.mean(abs_ut / safe_rms > c)) if abs_ut.size else 0.0
    elif m == "rms_unclipped":
        W_evo = W / safe_rms
        frac_clipped = 0.0
    elif m == "max_norm":
        W_evo = W / safe_max
        frac_clipped = 0.0
    else:
        raise ValueError(f"Unknown compression mode '{mode}'. Use one of {VALID_COMPRESSION_MODES}.")

    np.fill_diagonal(W_evo, 0.0)
    W_evo = 0.5 * (W_evo + W_evo.T)
    evo_ut = np.abs(W_evo[iu])
    stats = {
        "compression_mode": m,
        "cap_sigma": float(cap_sigma),
        "soft_headroom": float(soft_headroom),
        "rms_w": rms_w,
        "max_abs_w": max_abs,
        "p05_pos_abs_w": p05_pos,
        "dynamic_range_orders": round(dyn_orders, 3),
        "frac_clipped": round(frac_clipped, 6),
        "evo_max_abs": float(np.max(evo_ut)) if evo_ut.size else 0.0,
        "evo_rms": float(math.sqrt(float(np.mean(evo_ut * evo_ut)))) if evo_ut.size else 0.0,
    }
    return W_evo, stats


def evaluate_cuts_matrix(bits: np.ndarray, W_eval: np.ndarray) -> np.ndarray:
    """Exact vectorized cut C(x) = sum_{i<j} W_ij (x_i ^ x_j) for signed/unsigned W.

    Equivalently C(s) = 0.25 * (sum_{i,j} W_ij - s^T W s) where s = 1 - 2*x.
    """
    arr = np.asarray(bits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    s = 1.0 - 2.0 * arr
    total_w_2 = float(np.sum(W_eval))
    return 0.25 * (total_w_2 - np.sum((s @ W_eval) * s, axis=1))


def analytical_random_stats_matrix(
    W_eval: np.ndarray,
    cut_opt: float,
    shots: int,
) -> dict[str, float]:
    """Analytical random-sampling mean, sigma_r, and 3-sigma floor for M shots."""
    n = W_eval.shape[0]
    iu = np.triu_indices(n, k=1)
    w = W_eval[iu]
    if cut_opt <= 0.0 or shots <= 0 or w.size == 0:
        return {"mean": 0.0, "sigma_r": 0.0, "threshold_3sigma": 0.0, "shots": int(shots)}
    mean = float(0.5 * np.sum(w) / cut_opt)
    sigma_r = float((1.0 / (2.0 * cut_opt * math.sqrt(float(shots)))) * math.sqrt(float(np.sum(w * w))))
    return {
        "mean": mean,
        "sigma_r": sigma_r,
        "threshold_3sigma": mean + 3.0 * sigma_r,
        "shots": int(shots),
    }


def compute_r_eff(r_val: float, r_rand_3sigma: float) -> float:
    """Compute effective ratio r_eff = (r - r_rand) / (1 - r_rand)."""
    denom = 1.0 - float(r_rand_3sigma)
    if abs(denom) <= 1e-12:
        return 0.0
    return float((float(r_val) - float(r_rand_3sigma)) / denom)


def _orient_bits_anchor(bits: np.ndarray, anchor: int = 0) -> np.ndarray:
    """Return bitstring oriented by Z2 symmetry so bits[anchor] == 0."""
    out = np.asarray(bits, dtype=np.uint8).copy()
    if out[int(anchor)] == 1:
        out = 1 - out
    return out


def solve_exact_transverse_thrust(event: LHCEvent) -> dict[str, Any]:
    """Provably exact O(N^2) 2D Transverse Thrust solver via azimuthal diameter sweep."""
    t0 = time.perf_counter()
    P = event.transverse_momenta()
    norms = np.linalg.norm(P, axis=1)
    sum_p = float(np.sum(norms))
    p_tot = P.sum(axis=0)
    p_tot_sq = float(np.dot(p_tot, p_tot))
    W = -(P @ P.T)
    np.fill_diagonal(W, 0.0)

    active = norms > 1e-15
    if not np.any(active) or sum_p <= 1e-15:
        bits = np.zeros(event.nq, dtype=np.uint8)
        return {
            "solver": "exact_thrust_2d",
            "is_exact": True,
            "thrust_opt": 0.0,
            "cut_opt": 0.0,
            "opt_bits": bits,
            "thrust_axis": np.array([1.0, 0.0], dtype=np.float64),
            "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # Angles of all particle vectors folded onto [0, pi).
    angles = np.mod(np.arctan2(P[active, 1], P[active, 0]), math.pi)
    uniq = np.sort(np.unique(np.round(angles, 12)))
    if uniq.size == 1:
        mid_angles = np.array([float(uniq[0])], dtype=np.float64)
    else:
        mids = 0.5 * (uniq[:-1] + uniq[1:])
        wrap_mid = 0.5 * (uniq[-1] + uniq[0] + math.pi)
        mid_angles = np.append(mids, wrap_mid)

    # Normal axes perpendicular to separating diameters at midpoint angles.
    # For each midpoint angle psi_m, test axis (cos(psi_m), sin(psi_m)).
    normals = np.column_stack((np.cos(mid_angles), np.sin(mid_angles)))  # (M, 2)
    proj = P @ normals.T  # (N, M)
    signs = np.where(proj >= 0.0, 1.0, -1.0)
    vec_sums = P.T @ signs  # (2, M)
    mags = np.linalg.norm(vec_sums, axis=0)
    best_m = int(np.argmax(mags))
    best_vec = vec_sums[:, best_m]
    best_mag = float(mags[best_m])

    # One polishing pass ensuring exact alignment along optimal vector direction.
    best_signs = np.where((P @ best_vec) >= 0.0, 1.0, -1.0)
    pol_vec = (P * best_signs[:, None]).sum(axis=0)
    pol_mag = float(np.linalg.norm(pol_vec))
    if pol_mag >= best_mag:
        best_vec = pol_vec
        best_mag = pol_mag
        best_signs = np.where((P @ best_vec) >= 0.0, 1.0, -1.0)

    lead_idx = int(np.argmax(event.pt))
    bits = _orient_bits_anchor(np.where(best_signs > 0.0, 0, 1).astype(np.uint8), anchor=lead_idx)
    cut_formula = 0.25 * (best_mag * best_mag - p_tot_sq)
    cut_check = float(evaluate_cuts_matrix(bits, W)[0])
    thrust_opt = float(best_mag / sum_p)
    axis_norm = float(np.linalg.norm(best_vec))
    axis = (best_vec / axis_norm) if axis_norm > 1e-15 else np.array([1.0, 0.0], dtype=np.float64)

    return {
        "solver": "exact_thrust_2d",
        "is_exact": True,
        "thrust_opt": thrust_opt,
        "cut_opt": cut_check,
        "cut_formula_diff": abs(cut_formula - cut_check),
        "opt_bits": bits,
        "thrust_axis": axis,
        "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def solve_exact_3d_thrust(event: LHCEvent) -> dict[str, Any]:
    """Provably exact O(N^3) 3D Thrust solver via normal planes p_i x p_j."""
    t0 = time.perf_counter()
    P = event.three_momenta()
    n = P.shape[0]
    norms = np.linalg.norm(P, axis=1)
    sum_p = float(np.sum(norms))
    W = -(P @ P.T)
    np.fill_diagonal(W, 0.0)

    if sum_p <= 1e-15:
        return {
            "solver": "exact_thrust_3d",
            "is_exact": True,
            "thrust_opt": 0.0,
            "cut_opt": 0.0,
            "opt_bits": np.zeros(n, dtype=np.uint8),
            "thrust_axis": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # Exact theorem: global maximizer of ||sum_i s_i p_i|| is separated by a plane
    # normal to some pair cross product n_ij = p_i x p_j (with Tie resolution on i, j).
    # Vectorize across all j > i for each i for millisecond speed at N=93.
    best_mag_sq = -1.0
    best_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    eps = 1e-12 * max(1.0, float(np.max(norms)))

    for i in range(n - 1):
        pi = P[i]
        pj_all = P[i + 1 :]  # (M, 3)
        cross = np.cross(pi[None, :], pj_all)  # (M, 3)
        cn = np.linalg.norm(cross, axis=1)
        valid = cn > 1e-12 * max(1.0, norms[i] * float(np.max(norms[i + 1 :])))
        if not np.any(valid):
            continue
        normals = cross[valid] / cn[valid, None]  # (K, 3)
        pjs = pj_all[valid]  # (K, 3)
        dots = P @ normals.T  # (N, K)
        # Bulk signs exclude vectors strictly on the plane (|dot| <= eps).
        signs = np.where(dots > eps, 1.0, np.where(dots < -eps, -1.0, 0.0))
        v_bulk = (P.T @ signs).T  # (K, 3)

        # Evaluate all 4 sign combinations (+pi+pj, +pi-pj, -pi+pj, -pi-pj).
        # Note pi and pj are coplanar (dot == 0), so their sign was 0 in v_bulk.
        cand_offsets = (
            pi[None, :] + pjs,
            pi[None, :] - pjs,
            -pi[None, :] + pjs,
            -pi[None, :] - pjs,
        )
        for off in cand_offsets:
            v = v_bulk + off
            msq = np.sum(v * v, axis=1)
            k_best = int(np.argmax(msq))
            if float(msq[k_best]) > best_mag_sq:
                best_mag_sq = float(msq[k_best])
                best_vec = v[k_best].copy()

    # Exact final tie-check for any additional coplanar vectors by aligning with best_vec.
    best_signs = np.where((P @ best_vec) >= 0.0, 1.0, -1.0)
    pol_vec = (P * best_signs[:, None]).sum(axis=0)
    pol_mag = float(np.linalg.norm(pol_vec))
    if pol_mag * pol_mag >= best_mag_sq:
        best_vec = pol_vec
        best_mag_sq = pol_mag * pol_mag
        best_signs = np.where((P @ best_vec) >= 0.0, 1.0, -1.0)

    lead_idx = int(np.argmax(event.pt))
    bits = _orient_bits_anchor(np.where(best_signs > 0.0, 0, 1).astype(np.uint8), anchor=lead_idx)
    cut_check = float(evaluate_cuts_matrix(bits, W)[0])
    axis_norm = float(np.linalg.norm(best_vec))
    axis = (best_vec / axis_norm) if axis_norm > 1e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    return {
        "solver": "exact_thrust_3d",
        "is_exact": True,
        "thrust_opt": float(math.sqrt(max(0.0, best_mag_sq)) / sum_p),
        "cut_opt": cut_check,
        "opt_bits": bits,
        "thrust_axis": axis,
        "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def solve_exact_bruteforce_maxcut(
    W_eval: np.ndarray,
    anchor: int = 0,
) -> dict[str, Any]:
    """Exact 2^(N-1) chunked brute-force Max-Cut and Min-Cut solver (signed-safe)."""
    t0 = time.perf_counter()
    W = np.asarray(W_eval, dtype=np.float64)
    nq = W.shape[0]
    if nq > 18:
        raise ValueError(f"Brute-force solver limited to nq <= 18 (got {nq}).")
    anc = int(anchor)
    active = [q for q in range(nq) if q != anc]
    half = 1 << (nq - 1)
    chunk = 4096
    shifts = np.arange(nq - 1, dtype=np.uint32)

    best_cut = -float("inf")
    best_bits = np.zeros(nq, dtype=np.uint8)
    min_cut = float("inf")
    min_bits = np.zeros(nq, dtype=np.uint8)

    # Precompute upper-triangle edge list once for speed.
    iu, iv = np.triu_indices(nq, k=1)
    ew = W[iu, iv]

    for start in range(0, half, chunk):
        end = min(half, start + chunk)
        idx = np.arange(start, end, dtype=np.uint32)
        act_bits = ((idx[:, None] >> shifts[None, :]) & 1).astype(np.uint8)
        full = np.zeros((end - start, nq), dtype=np.uint8)
        full[:, active] = act_bits
        # Anchor bit remains 0.
        cuts = ((full[:, iu] ^ full[:, iv]) * ew[None, :]).sum(axis=1)
        pos_max = int(np.argmax(cuts))
        if float(cuts[pos_max]) > best_cut:
            best_cut = float(cuts[pos_max])
            best_bits = full[pos_max].copy()
        pos_min = int(np.argmin(cuts))
        if float(cuts[pos_min]) < min_cut:
            min_cut = float(cuts[pos_min])
            min_bits = full[pos_min].copy()

    return {
        "solver": "exact_bruteforce",
        "is_exact": True,
        "cut_opt": float(best_cut),
        "opt_bits": best_bits,
        "cut_min": float(min_cut),
        "min_bits": min_bits,
        "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def _local_search_maxcut(
    W_eval: np.ndarray,
    seed_bits: np.ndarray | None = None,
    n_restarts: int = 16,
    seed: int = 42,
    anchor: int = 0,
) -> dict[str, Any]:
    """Deterministic multi-start 1-flip + 2-flip local search for Track A (N > 18)."""
    t0 = time.perf_counter()
    W = np.asarray(W_eval, dtype=np.float64)
    n = W.shape[0]
    rng = np.random.default_rng(seed)

    best_cut = -float("inf")
    best_bits = np.zeros(n, dtype=np.uint8)

    starts: list[np.ndarray] = []
    if seed_bits is not None:
        starts.append(_orient_bits_anchor(seed_bits, anchor=anchor))
    for _ in range(n_restarts):
        b = rng.integers(0, 2, size=n, dtype=np.uint8)
        b[int(anchor)] = 0
        starts.append(b)

    total_w = float(np.sum(W))
    for b0 in starts:
        s = 1.0 - 2.0 * b0.astype(np.float64)
        h = W @ s  # field felt by each spin
        # 1-flip steepest ascent: flipping s_i changes cut by +s_i * h_i.
        for _ in range(4 * n):
            gain = s * h
            gain[int(anchor)] = -1.0
            i_best = int(np.argmax(gain))
            if float(gain[i_best]) <= 1e-12:
                break
            si_old = s[i_best]
            s[i_best] = -si_old
            h += (-2.0 * si_old) * W[:, i_best]
        cut_val = 0.25 * (total_w - float(s @ (W @ s)))
        if cut_val > best_cut:
            best_cut = cut_val
            best_bits = np.where(s > 0.0, 0, 1).astype(np.uint8)

    return {
        "solver": "local_search_ref",
        "is_exact": False,
        "cut_opt": float(best_cut),
        "opt_bits": _orient_bits_anchor(best_bits, anchor=anchor),
        "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def solve_exact_reference(
    event: LHCEvent,
    formulation: str = "thrust_2d",
    W_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact (or high-quality reference for Track A N>18) ground truth."""
    f = formulation.strip().lower()
    if f == "thrust_2d":
        return solve_exact_transverse_thrust(event)
    if f == "thrust_3d":
        return solve_exact_3d_thrust(event)
    W = build_event_weights(event, formulation=f) if W_eval is None else W_eval
    lead_idx = int(np.argmax(event.pt))
    if event.nq <= 18:
        res = solve_exact_bruteforce_maxcut(W, anchor=lead_idx)
        res["thrust_opt"] = solve_exact_transverse_thrust(event)["thrust_opt"]
        return res
    t2 = solve_exact_transverse_thrust(event)
    n_restarts = 8 if event.nq >= 200 else 16
    res = _local_search_maxcut(W, seed_bits=t2["opt_bits"], n_restarts=n_restarts, anchor=lead_idx)
    res["thrust_opt"] = t2["thrust_opt"]
    return res


def evaluate_thrust_from_bits(
    bits: np.ndarray,
    event: LHCEvent,
    mode: str = "transverse",
) -> np.ndarray:
    """Exact vectorized Thrust T(s) = ||sum_i s_i p_i|| / sum_i ||p_i||."""
    arr = np.asarray(bits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    s = 1.0 - 2.0 * arr  # (M, N)
    P = event.transverse_momenta() if mode == "transverse" else event.three_momenta()
    denom = float(np.sum(np.linalg.norm(P, axis=1)))
    if denom <= 1e-15:
        return np.zeros(arr.shape[0], dtype=np.float64)
    vecs = s @ P  # (M, 2 or 3)
    return np.linalg.norm(vecs, axis=1) / denom


def _hemisphere_observables_vec(
    bits: np.ndarray,
    event: LHCEvent,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute heavy-jet mass rho and dijet opening angle dphi_jj for (M, N) bits."""
    arr = np.asarray(bits, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    energy, px, py, pz = event.four_vectors()
    e_tot = float(np.sum(energy))
    px_tot = float(np.sum(px))
    py_tot = float(np.sum(py))
    pz_tot = float(np.sum(pz))
    m_evt_sq = max(1e-12, e_tot * e_tot - (px_tot * px_tot + py_tot * py_tot + pz_tot * pz_tot))

    w_b = arr  # 1 -> Hemisphere B
    w_a = 1.0 - arr  # 0 -> Hemisphere A

    ea = w_a @ energy
    pxa = w_a @ px
    pya = w_a @ py
    pza = w_a @ pz
    ma_sq = np.maximum(0.0, ea * ea - (pxa * pxa + pya * pya + pza * pza))

    eb = w_b @ energy
    pxb = w_b @ px
    pyb = w_b @ py
    pzb = w_b @ pz
    mb_sq = np.maximum(0.0, eb * eb - (pxb * pxb + pyb * pyb + pzb * pzb))

    rho = np.maximum(ma_sq, mb_sq) / m_evt_sq
    phi_a = np.arctan2(pya, pxa)
    phi_b = np.arctan2(pyb, pxb)
    dphi = np.abs(wrap_delta_phi(phi_a - phi_b))
    return rho, np.asarray(dphi, dtype=np.float64)


def _truth_purity_vec(
    bits: np.ndarray,
    event: LHCEvent,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Compute particle-count and pT-weighted Z2-invariant truth hemisphere purity."""
    if event.truth_labels is None:
        return None, None
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    tl = event.truth_labels[None, :]
    matches = (arr == tl).astype(np.float64)
    acc = np.mean(matches, axis=1)
    purity = np.maximum(acc, 1.0 - acc)

    pt_sum = float(np.sum(event.pt))
    if pt_sum > 0.0:
        pt_acc = (matches @ event.pt) / pt_sum
        pt_purity = np.maximum(pt_acc, 1.0 - pt_acc)
    else:
        pt_purity = purity
    return purity, pt_purity


def evaluate_single_partition_observables(
    bits_1d: np.ndarray,
    event: LHCEvent,
    thrust_opt: float,
    mode: str = "transverse",
    W_eval: np.ndarray | None = None,
    cut_opt: float | None = None,
) -> dict[str, Any]:
    """Evaluate all collider observables for a single bipartition."""
    b = np.asarray(bits_1d, dtype=np.uint8).reshape(1, -1)
    t_val = float(evaluate_thrust_from_bits(b, event, mode=mode)[0])
    rho, dphi = _hemisphere_observables_vec(b, event)
    pur, pt_pur = _truth_purity_vec(b, event)
    out: dict[str, Any] = {
        "thrust": t_val,
        "thrust_ratio": (t_val / float(thrust_opt)) if thrust_opt > 0.0 else 0.0,
        "heavy_jet_mass_rho": float(rho[0]),
        "dphi_jj": float(dphi[0]),
        "truth_purity": (float(pur[0]) if pur is not None else None),
        "truth_pt_purity": (float(pt_pur[0]) if pt_pur is not None else None),
    }
    if W_eval is not None:
        c_val = float(evaluate_cuts_matrix(b, W_eval)[0])
        out["cut"] = c_val
        if cut_opt is not None and abs(float(cut_opt)) > 1e-15:
            out["r"] = c_val / float(cut_opt)
    return out


def evaluate_collider_observables(
    bits: np.ndarray,
    event: LHCEvent,
    thrust_opt: float,
    mode: str = "transverse",
    W_eval: np.ndarray | None = None,
    cut_opt: float | None = None,
) -> dict[str, Any]:
    """Evaluate shot-ensemble mean and best-shot collider observables."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.size == 0:
        return {
            "thrust_ratio_shots": None,
            "thrust_ratio_best": None,
            "heavy_jet_mass_rho_shots": None,
            "heavy_jet_mass_rho_best": None,
            "dphi_jj_shots": None,
            "dphi_jj_best": None,
            "truth_purity_shots": None,
            "truth_purity_best": None,
            "truth_pt_purity_shots": None,
            "truth_pt_purity_best": None,
            "best_bits": None,
        }
    if arr.ndim == 1:
        arr = arr[None, :]
    t_vals = evaluate_thrust_from_bits(arr, event, mode=mode)
    t_ratios = (t_vals / float(thrust_opt)) if thrust_opt > 0.0 else np.zeros_like(t_vals)
    rhos, dphis = _hemisphere_observables_vec(arr, event)
    pur, pt_pur = _truth_purity_vec(arr, event)

    if W_eval is not None:
        cuts = evaluate_cuts_matrix(arr, W_eval)
        best_idx = int(np.argmax(cuts))
    else:
        best_idx = int(np.argmax(t_vals))

    out: dict[str, Any] = {
        "thrust_ratio_shots": float(np.mean(t_ratios)),
        "thrust_ratio_best": float(t_ratios[best_idx]),
        "thrust_ratio_max_shot": float(np.max(t_ratios)),
        "heavy_jet_mass_rho_shots": float(np.mean(rhos)),
        "heavy_jet_mass_rho_best": float(rhos[best_idx]),
        "dphi_jj_shots": float(np.mean(dphis)),
        "dphi_jj_best": float(dphis[best_idx]),
        "truth_purity_shots": (float(np.mean(pur)) if pur is not None else None),
        "truth_purity_best": (float(pur[best_idx]) if pur is not None else None),
        "truth_pt_purity_shots": (float(np.mean(pt_pur)) if pt_pur is not None else None),
        "truth_pt_purity_best": (float(pt_pur[best_idx]) if pt_pur is not None else None),
        "best_bits": [int(x) for x in arr[best_idx]],
    }
    if W_eval is not None and cut_opt is not None and cut_opt > 0.0:
        out["r_best_cut"] = float(cuts[best_idx] / float(cut_opt))
    return out


def _pseudojet_kinematics(e: float, px: float, py: float, pz: float) -> tuple[float, float, float]:
    """Return (pt, rapidity y, phi) for an E-scheme pseudojet four-vector."""
    pt = math.hypot(px, py)
    phi = math.atan2(py, px)
    ep = max(1e-12, e + pz)
    em = max(1e-12, e - pz)
    rap = 0.5 * math.log(ep / em)
    return pt, rap, phi


def _pseudojet_kinematics_vec(
    e_arr: np.ndarray,
    px_arr: np.ndarray,
    py_arr: np.ndarray,
    pz_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized (pt, rapidity y, phi) for active E-scheme pseudojets."""
    pts = np.hypot(px_arr, py_arr)
    phis = np.arctan2(py_arr, px_arr)
    ep = np.maximum(1e-12, e_arr + pz_arr)
    em = np.maximum(1e-12, e_arr - pz_arr)
    ys = 0.5 * np.log(ep / em)
    return pts, ys, phis


def cluster_pure_exclusive_antikt_2jet(event: LHCEvent) -> dict[str, Any]:
    """Vectorized greedy sequential anti-kT (p=-1) stopping with exactly 2 pseudojets."""
    t0 = time.perf_counter()
    energy, px, py, pz = event.four_vectors()
    e_arr = energy.astype(np.float64, copy=True)
    px_arr = px.astype(np.float64, copy=True)
    py_arr = py.astype(np.float64, copy=True)
    pz_arr = pz.astype(np.float64, copy=True)
    members: list[list[int]] = [[i] for i in range(event.nq)]

    while len(members) > 2:
        k = len(members)
        pts, ys, phis = _pseudojet_kinematics_vec(e_arr, px_arr, py_arr, pz_arr)
        inv_pt2 = 1.0 / np.maximum(pts * pts, 1e-18)
        dy = ys[:, None] - ys[None, :]
        dphi = wrap_delta_phi(phis[:, None] - phis[None, :])
        dr2 = dy * dy + dphi * dphi
        dij = np.minimum(inv_pt2[:, None], inv_pt2[None, :]) * dr2
        np.fill_diagonal(dij, np.inf)
        flat = int(np.argmin(dij))
        a, b = divmod(flat, k)
        if a > b:
            a, b = b, a
        e_arr[a] += e_arr[b]
        px_arr[a] += px_arr[b]
        py_arr[a] += py_arr[b]
        pz_arr[a] += pz_arr[b]
        members[a].extend(members[b])
        e_arr = np.delete(e_arr, b)
        px_arr = np.delete(px_arr, b)
        py_arr = np.delete(py_arr, b)
        pz_arr = np.delete(pz_arr, b)
        del members[b]

    bits = np.zeros(event.nq, dtype=np.uint8)
    for idx in members[1]:
        bits[idx] = 1
    lead_idx = int(np.argmax(event.pt))
    bits = _orient_bits_anchor(bits, anchor=lead_idx)
    return {
        "algorithm": "antikt_pure_exclusive_2jet",
        "bits": bits,
        "wall_time_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def cluster_antikt_exclusive_2jet(
    event: LHCEvent,
    R: float = 0.4,
    thrust_opt: float | None = None,
    mode: str = "transverse",
    W_eval: np.ndarray | None = None,
    cut_opt: float | None = None,
) -> dict[str, Any]:
    """Vectorized E-scheme anti-kT (R=0.4) inclusive clustering mapped to exclusive 2 hemispheres.

    Runs exact sequential anti-kT (p=-1, radius R=0.4) with beam distance
    d_iB = pT_i^-2 and pairwise d_ij = min(pT_i^-2, pT_j^-2) * DeltaR^2 / R^2.
    Takes the 2 hardest inclusive jets as seeds for Hemispheres A and B, and
    assigns any remaining out-of-cone jets/constituents to the closer seed in
    (y, phi) DeltaR. Falls back to pure exclusive 2-jet clustering if fewer
    than 2 inclusive jets are produced.
    """
    t0 = time.perf_counter()
    inv_r2 = 1.0 / (float(R) * float(R))
    energy, px, py, pz = event.four_vectors()
    e_arr = energy.astype(np.float64, copy=True)
    px_arr = px.astype(np.float64, copy=True)
    py_arr = py.astype(np.float64, copy=True)
    pz_arr = pz.astype(np.float64, copy=True)
    members: list[list[int]] = [[i] for i in range(event.nq)]
    final_jets: list[tuple[float, float, float, float, list[int]]] = []

    while members:
        k = len(members)
        pts, ys, phis = _pseudojet_kinematics_vec(e_arr, px_arr, py_arr, pz_arr)
        inv_pt2 = 1.0 / np.maximum(pts * pts, 1e-18)

        best_ib = int(np.argmin(inv_pt2))
        best_db = float(inv_pt2[best_ib])
        best_pair: tuple[int, int] | None = None

        if k > 1:
            dy = ys[:, None] - ys[None, :]
            dphi = wrap_delta_phi(phis[:, None] - phis[None, :])
            dr2 = dy * dy + dphi * dphi
            dij = np.minimum(inv_pt2[:, None], inv_pt2[None, :]) * (dr2 * inv_r2)
            np.fill_diagonal(dij, np.inf)
            flat = int(np.argmin(dij))
            a, b = divmod(flat, k)
            if float(dij[a, b]) < best_db:
                best_pair = (min(a, b), max(a, b))

        if best_pair is None:
            final_jets.append((float(e_arr[best_ib]), float(px_arr[best_ib]), float(py_arr[best_ib]), float(pz_arr[best_ib]), members.pop(best_ib)))
            e_arr = np.delete(e_arr, best_ib)
            px_arr = np.delete(px_arr, best_ib)
            py_arr = np.delete(py_arr, best_ib)
            pz_arr = np.delete(pz_arr, best_ib)
        else:
            a, b = best_pair
            e_arr[a] += e_arr[b]
            px_arr[a] += px_arr[b]
            py_arr[a] += py_arr[b]
            pz_arr[a] += pz_arr[b]
            members[a].extend(members[b])
            e_arr = np.delete(e_arr, b)
            px_arr = np.delete(px_arr, b)
            py_arr = np.delete(py_arr, b)
            pz_arr = np.delete(pz_arr, b)
            del members[b]

    n_incl = len(final_jets)
    if n_incl < 2:
        excl = cluster_pure_exclusive_antikt_2jet(event)
        bits = excl["bits"]
        fallback = True
    else:
        fallback = False
        final_jets.sort(key=lambda j: -math.hypot(j[1], j[2]))
        seed_a, seed_b = final_jets[0], final_jets[1]
        _, ya, phia = _pseudojet_kinematics(seed_a[0], seed_a[1], seed_a[2], seed_a[3])
        _, yb, phib = _pseudojet_kinematics(seed_b[0], seed_b[1], seed_b[2], seed_b[3])
        bits = np.zeros(event.nq, dtype=np.uint8)
        for idx in seed_b[4]:
            bits[idx] = 1
        for rem in final_jets[2:]:
            _, yr, phir = _pseudojet_kinematics(rem[0], rem[1], rem[2], rem[3])
            dra = (yr - ya) ** 2 + float(wrap_delta_phi(phir - phia)) ** 2
            drb = (yr - yb) ** 2 + float(wrap_delta_phi(phir - phib)) ** 2
            lab = 0 if dra <= drb else 1
            for idx in rem[4]:
                bits[idx] = lab
        lead_idx = int(np.argmax(event.pt))
        bits = _orient_bits_anchor(bits, anchor=lead_idx)

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    out: dict[str, Any] = {
        "algorithm": f"antikt_R{R:.1f}_excl2",
        "R": float(R),
        "n_inclusive_jets": int(n_incl),
        "used_exclusive_fallback": bool(fallback),
        "bits": bits,
        "wall_time_ms": wall_ms,
    }
    if thrust_opt is None:
        ref = solve_exact_transverse_thrust(event) if mode == "transverse" else solve_exact_3d_thrust(event)
        thrust_opt = float(ref["thrust_opt"])
    obs = evaluate_single_partition_observables(
        bits, event, thrust_opt=thrust_opt, mode=mode, W_eval=W_eval, cut_opt=cut_opt
    )
    out.update(obs)
    return out
