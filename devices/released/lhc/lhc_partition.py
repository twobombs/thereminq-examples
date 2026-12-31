"""Absolute-weight Kernighan-Lin partitioning, anchor selection, and dual-weight
edge triage for signed/unsigned dense LHC jet-clustering graphs.

Strictly ASCII-only pure NumPy module. NEVER imports ``pyqrack``.

Implements Section 3.2 of the Research Proposal:
  - Gauge-fixing anchor q0 (default: leading-pT constituent -> Hemisphere A).
  - 5-anchor stratified selector (leading-pT, recoil core, quartiles, soft).
  - Spectral + multi-pass Kernighan-Lin partitioning on |W_eval| so collinear
    jet cores (where signed Thrust W_ij < 0) stay packed inside coherent
    unitary patches rather than being pushed across seams.
  - Strict disjoint edge triage (E_anchor U E_intra U E_loom == E(G)) with
    dual-weight conservation asserted within 1e-12 for BOTH W_eval and W_evo.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from lhc_events import LHCEvent, wrap_delta_phi

VALID_PARTITION_METHODS = ("abs_weight_kl", "signed_kl", "sequential")


def select_lhc_anchor(
    event: LHCEvent,
    W_eval: np.ndarray,
    policy: str = "leading_pt",
) -> int:
    """Select gauge-fixing anchor qubit q0 pinned to Z_0 = +1 (Hemisphere A)."""
    pol = policy.strip().lower()
    if pol == "leading_pt":
        return int(np.argmax(event.pt))
    if pol == "abs_weight_degree":
        deg = np.sum(np.abs(W_eval), axis=1)
        return int(np.argmax(deg))
    raise ValueError(f"Unknown anchor policy '{policy}'. Use 'leading_pt' or 'abs_weight_degree'.")


def select_five_lhc_anchors(event: LHCEvent) -> list[tuple[str, int]]:
    """Select 5 distinct stratified anchors spanning leading-pT to soft particles."""
    order = [int(i) for i in np.argsort(-event.pt, kind="mergesort")]
    n = len(order)
    if n < 5:
        raise ValueError(f"Need at least 5 particles for 5-anchor selection, got {n}.")
    lead = order[0]
    phi_lead = float(event.phi[lead])

    # Hardest constituent in the opposing azimuthal hemisphere.
    recoil = None
    for idx in order[1:]:
        if abs(float(wrap_delta_phi(event.phi[idx] - phi_lead))) > 0.5 * math.pi:
            recoil = idx
            break
    if recoil is None:
        recoil = order[1]

    targets = [
        ("leading_pt", lead),
        ("recoil_core", recoil),
        ("upper_quartile", order[n // 4]),
        ("median_pt", order[n // 2]),
        ("soft_particle", order[int(round(0.88 * (n - 1)))]),
    ]
    used: set[int] = set()
    result: list[tuple[str, int]] = []
    for label, idx in targets:
        if idx not in used:
            result.append((label, idx))
            used.add(idx)
        else:
            for alt in order:
                if alt not in used:
                    result.append((label, alt))
                    used.add(alt)
                    break
    return result


def balanced_patch_sizes(n_active: int, n_patches: int) -> list[int]:
    """Return balanced patch sizes summing to n_active (larger patches first)."""
    if n_patches < 1 or n_patches > n_active:
        raise ValueError(f"Need 1 <= n_patches <= n_active ({n_active}), got {n_patches}.")
    base, rem = divmod(int(n_active), int(n_patches))
    return [base + (1 if p < rem else 0) for p in range(n_patches)]


def _sequential_partition(active_nodes: list[int], sizes: list[int]) -> list[list[int]]:
    patches: list[list[int]] = []
    offset = 0
    for sz in sizes:
        patches.append(sorted(active_nodes[offset : offset + sz]))
        offset += sz
    return patches


def _kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    centers[0] = X[int(rng.integers(0, n))]
    for c in range(1, k):
        dists = np.min(((X[:, None, :] - centers[None, :c, :]) ** 2).sum(axis=2), axis=1)
        total = float(dists.sum())
        if total <= 1e-18:
            idx = int(rng.integers(0, n))
        else:
            idx = int(rng.choice(n, p=dists / total))
        centers[c] = X[idx]
    return centers


def _capacity_assign(X: np.ndarray, centers: np.ndarray, sizes: list[int]) -> list[int]:
    n = X.shape[0]
    k = len(sizes)
    dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    if k > 1:
        part_sorted = np.sort(dists, axis=1)
        margin = part_sorted[:, 1] - part_sorted[:, 0]
        order = np.argsort(-margin, kind="mergesort")
    else:
        order = np.arange(n)
    rem = list(sizes)
    labels = [-1] * n
    for i in order:
        pref = np.argsort(dists[i], kind="mergesort")
        for c in pref:
            ci = int(c)
            if rem[ci] > 0:
                labels[int(i)] = ci
                rem[ci] -= 1
                break
    return labels


def auto_plan_n_patches(
    nq: int,
    gpu_mode: str = "single",
    vram_gib: float | None = None,
    max_patch_qb: int = 0,
) -> tuple[int, int]:
    """Auto-select (n_patches, target_patch_qb) for arbitrary full-event qubit counts."""
    n = int(nq)
    if n <= 1:
        return 1, 1
    n_active = n - 1
    if int(max_patch_qb) > 0:
        target_qb = max(4, min(int(max_patch_qb), n_active))
    elif str(gpu_mode).strip().lower() == "cpu":
        if n <= 16:
            target_qb = n_active
        elif n <= 60:
            target_qb = 14
        elif n <= 100:
            target_qb = 16
        elif n <= 220:
            target_qb = 14
        else:
            target_qb = 12
    else:
        if n <= 60:
            target_qb = 19
        elif n <= 100:
            target_qb = 23
        elif n <= 320:
            target_qb = 19 if (vram_gib is None or float(vram_gib) >= 12.0) else 16
        else:
            target_qb = 16
    target_qb = max(1, min(target_qb, n_active))
    n_patches = max(1, int(math.ceil(float(n_active) / float(target_qb))))
    return n_patches, target_qb


def _spectral_init(
    W_aff: np.ndarray,
    active_nodes: list[int],
    sizes: list[int],
    seed: int = 42,
) -> list[list[int]]:
    """Pure-NumPy spectral clustering on non-negative affinity matrix W_aff."""
    m = len(active_nodes)
    k = len(sizes)
    if k == 1:
        return [list(active_nodes)]

    A = np.maximum(W_aff, 0.0)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(axis=1)
    # Normalized Laplacian fallback for high dynamic range: symmetric D^-1/2 A D^-1/2.
    inv_sqrt = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    L_sym = np.eye(m, dtype=np.float64) - (inv_sqrt[:, None] * A) * inv_sqrt[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    order = np.argsort(eigvals)
    eigvecs = eigvecs[:, order]

    if k == 2:
        fiedler = eigvecs[:, 1]
        node_order = np.argsort(fiedler, kind="mergesort")
        return [
            sorted(active_nodes[int(i)] for i in node_order[: sizes[0]]),
            sorted(active_nodes[int(i)] for i in node_order[sizes[0] :]),
        ]

    cols = min(k, m - 1)
    X = eigvecs[:, 1 : 1 + max(1, cols - 1)].copy()
    row_norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.where(row_norms > 1e-12, row_norms, 1.0)

    rng = np.random.default_rng(seed)
    best_labels: list[int] | None = None
    best_score = -float("inf")
    tri_mask = np.triu(np.ones((m, m), dtype=bool), k=1)
    n_trials = 8 if m <= 200 else 4
    for _ in range(n_trials):
        centers = _kmeans_pp_init(X, k, rng)
        labels = _capacity_assign(X, centers, sizes)
        for _it in range(10):
            new_centers = centers.copy()
            for c in range(k):
                members = [i for i, lab in enumerate(labels) if lab == c]
                if members:
                    new_centers[c] = X[members].mean(axis=0)
            new_labels = _capacity_assign(X, new_centers, sizes)
            if new_labels == labels:
                break
            labels = new_labels
            centers = new_centers
        lab_arr = np.asarray(labels, dtype=np.int32)
        same_mask = (lab_arr[:, None] == lab_arr[None, :]) & tri_mask
        score = float(W_aff[same_mask].sum())
        if score > best_score:
            best_score = score
            best_labels = labels

    assert best_labels is not None
    patches: list[list[int]] = [[] for _ in range(k)]
    for i, lab in enumerate(best_labels):
        patches[lab].append(active_nodes[i])
    return [sorted(p) for p in patches]


def _kl_refine(
    W_obj: np.ndarray,
    active_nodes: list[int],
    patches: list[list[int]],
    max_passes: int = 20,
) -> list[list[int]]:
    """Vectorized multi-pass Kernighan-Lin swap refinement maximizing intra-patch sum(W_obj)."""
    k = len(patches)
    if k <= 1:
        return [sorted(p) for p in patches]

    idx_of = {node: i for i, node in enumerate(active_nodes)}
    loc_patches = [[idx_of[node] for node in p] for p in patches]
    eff_passes = min(int(max_passes), 12 if k <= 12 else 6)
    W = np.asarray(W_obj, dtype=np.float64)

    for _ in range(eff_passes):
        improved_any = False
        for a in range(k):
            for b in range(a + 1, k):
                pa_arr = np.asarray(loc_patches[a], dtype=np.int64)
                pb_arr = np.asarray(loc_patches[b], dtype=np.int64)
                na, nb = pa_arr.size, pb_arr.size
                n_swaps = min(na, nb)
                if n_swaps == 0:
                    continue

                W_ab = W[np.ix_(pa_arr, pb_arr)]
                if k > 10 and float(np.abs(W_ab).sum()) <= 1e-12:
                    continue

                W_aa = W[np.ix_(pa_arr, pa_arr)]
                W_bb = W[np.ix_(pb_arr, pb_arr)]
                in_a = W_aa.sum(axis=1) - np.diag(W_aa)
                ex_b = W_ab.sum(axis=1)
                in_b = W_bb.sum(axis=1) - np.diag(W_bb)
                ex_a = W_ab.sum(axis=0)

                locked_a = np.zeros(na, dtype=bool)
                locked_b = np.zeros(nb, dtype=bool)
                swaps: list[tuple[int, int, float]] = []

                for _s in range(n_swaps):
                    da = ex_b - in_a
                    db = ex_a - in_b
                    gains = da[:, None] + db[None, :] - 2.0 * W_ab
                    gains[locked_a, :] = -np.inf
                    gains[:, locked_b] = -np.inf
                    flat = int(np.argmax(gains))
                    ia, ib = divmod(flat, nb)
                    best_gain = float(gains[ia, ib])
                    if not np.isfinite(best_gain):
                        break
                    locked_a[ia] = True
                    locked_b[ib] = True
                    u_sel = int(pa_arr[ia])
                    v_sel = int(pb_arr[ib])
                    swaps.append((u_sel, v_sel, best_gain))

                    w_au = W_aa[:, ia]
                    w_av = W_ab[:, ib]
                    in_a = in_a + (w_av - w_au)
                    ex_b = ex_b + (w_au - w_av)

                    w_bv = W_bb[:, ib]
                    w_bu = W_ab[ia, :]
                    in_b = in_b + (w_bu - w_bv)
                    ex_a = ex_a + (w_bv - w_bu)

                cum = 0.0
                best_cum = 0.0
                best_idx = 0
                for idx_s, (_u, _v, g) in enumerate(swaps, start=1):
                    cum += g
                    if cum > best_cum + 1e-12:
                        best_cum = cum
                        best_idx = idx_s

                if best_idx > 0:
                    pa_set = set(loc_patches[a])
                    pb_set = set(loc_patches[b])
                    for u_sel, v_sel, _g in swaps[:best_idx]:
                        pa_set.remove(u_sel)
                        pb_set.remove(v_sel)
                        pa_set.add(v_sel)
                        pb_set.add(u_sel)
                    loc_patches[a] = sorted(pa_set)
                    loc_patches[b] = sorted(pb_set)
                    improved_any = True
        if not improved_any:
            break

    return [sorted(active_nodes[i] for i in members) for members in loc_patches]


def estimate_patch_sv_bytes(patches: Sequence[Sequence[int]], bytes_per_amp: int = 8) -> int:
    """Estimate total FP32 statevector footprint across patches (8 bytes per amp)."""
    return int(sum((1 << len(p)) * int(bytes_per_amp) for p in patches))


@dataclass
class LHCPartition:
    """Gauge-fixed dual-weight edge-triaged partition of a dense LHC graph."""

    nq: int
    anchor: int
    anchor_pt_rank: int
    active_nodes: list[int]
    patches: list[list[int]]
    node_to_patch: dict[int, int]
    node_to_local: dict[int, int]
    anchor_edges: list[tuple[int, int, float, float]]
    anchor_eval_map: dict[int, float]
    anchor_evo_map: dict[int, float]
    intra_edges: list[tuple[int, int, float, float]]
    intra_edges_by_patch: list[list[tuple[int, int, float, float]]]
    loom_edges: list[tuple[int, int, float, float]]
    loom_evo_adj: dict[int, list[tuple[int, float]]]
    total_eval_weight: float
    total_evo_weight: float
    total_abs_eval_weight: float
    anchor_abs_eval_weight: float
    intra_abs_eval_weight: float
    loom_abs_eval_weight: float
    partition_method: str
    n_patches: int
    max_patch_qb: int | None

    @property
    def exact_edge_count(self) -> int:
        return len(self.anchor_edges) + len(self.intra_edges)

    @property
    def total_edge_count(self) -> int:
        return len(self.anchor_edges) + len(self.intra_edges) + len(self.loom_edges)

    @property
    def patch_sizes(self) -> list[int]:
        return [len(p) for p in self.patches]

    @property
    def exact_edge_fraction(self) -> float:
        tot = self.total_edge_count
        return (self.exact_edge_count / float(tot)) if tot > 0 else 1.0

    @property
    def exact_abs_weight_fraction(self) -> float:
        if self.total_abs_eval_weight <= 1e-15:
            return 1.0
        return (self.anchor_abs_eval_weight + self.intra_abs_eval_weight) / self.total_abs_eval_weight

    @property
    def est_sv_bytes_fp32(self) -> int:
        return estimate_patch_sv_bytes(self.patches, bytes_per_amp=8)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "nq": self.nq,
            "anchor": self.anchor,
            "anchor_pt_rank": self.anchor_pt_rank,
            "partition_method": self.partition_method,
            "n_patches": self.n_patches,
            "patch_sizes": self.patch_sizes,
            "n_anchor_edges": len(self.anchor_edges),
            "n_intra_edges": len(self.intra_edges),
            "n_loom_edges": len(self.loom_edges),
            "total_edges": self.total_edge_count,
            "exact_edge_frac": round(self.exact_edge_fraction, 6),
            "exact_abs_weight_frac": round(self.exact_abs_weight_fraction, 6),
            "total_abs_eval_weight": round(self.total_abs_eval_weight, 6),
            "est_sv_bytes_fp32": self.est_sv_bytes_fp32,
        }


def partition_lhc_graph(
    event: LHCEvent,
    W_eval: np.ndarray,
    W_evo: np.ndarray,
    n_patches: int = 0,
    method: str = "abs_weight_kl",
    anchor: int | None = None,
    anchor_policy: str = "leading_pt",
    max_patch_qb: int | None = None,
    patch_sizes: Sequence[int] | None = None,
    seed: int = 42,
    gpu_mode: str = "single",
) -> LHCPartition:
    """Partition an LHC dense graph into balanced patches with dual-weight conservation."""
    nq = int(event.nq)
    if W_eval.shape != (nq, nq) or W_evo.shape != (nq, nq):
        raise ValueError("W_eval and W_evo must both have shape (nq, nq).")
    m = method.strip().lower()
    if m not in VALID_PARTITION_METHODS:
        raise ValueError(f"Unknown partition method '{method}'. Expected one of {VALID_PARTITION_METHODS}.")

    if int(n_patches) <= 0:
        n_patches, _target_qb = auto_plan_n_patches(
            nq=nq,
            gpu_mode=gpu_mode,
            max_patch_qb=(int(max_patch_qb) if max_patch_qb is not None else 0),
        )

    q0 = select_lhc_anchor(event, W_eval, policy=anchor_policy) if anchor is None else int(anchor)
    if not (0 <= q0 < nq):
        raise ValueError(f"Anchor index {q0} out of bounds for nq={nq}.")
    pt_order = [int(i) for i in np.argsort(-event.pt, kind="mergesort")]
    anchor_rank = pt_order.index(q0)

    active_nodes = [i for i in range(nq) if i != q0]
    if patch_sizes is not None:
        sizes = [int(s) for s in patch_sizes]
        if len(sizes) != int(n_patches) or sum(sizes) != len(active_nodes) or any(s <= 0 for s in sizes):
            raise ValueError(f"Invalid patch_sizes={sizes} for n_patches={n_patches}, active={len(active_nodes)}.")
    else:
        sizes = balanced_patch_sizes(len(active_nodes), int(n_patches))

    if max_patch_qb is not None and max(sizes) > int(max_patch_qb):
        raise ValueError(
            f"Largest patch {max(sizes)} exceeds max_patch_qb={max_patch_qb}."
        )

    if m == "sequential":
        patches = _sequential_partition(active_nodes, sizes)
    else:
        idx_arr = np.asarray(active_nodes, dtype=np.int64)
        W_sub = W_eval[np.ix_(idx_arr, idx_arr)]
        if m == "abs_weight_kl":
            W_obj = np.abs(W_sub)
            init_p = _spectral_init(W_obj, active_nodes, sizes, seed=seed)
            patches = _kl_refine(W_obj, active_nodes, init_p)
        else:
            # Signed-KL ablation: positive-clamped Laplacian, raw signed KL gain.
            init_p = _spectral_init(np.maximum(W_sub, 0.0), active_nodes, sizes, seed=seed)
            patches = _kl_refine(W_sub, active_nodes, init_p)

    node_to_patch: dict[int, int] = {}
    node_to_local: dict[int, int] = {}
    for pid, members in enumerate(patches):
        for loc, u in enumerate(members):
            node_to_patch[int(u)] = pid
            node_to_local[int(u)] = loc

    anchor_edges: list[tuple[int, int, float, float]] = []
    anchor_eval_map: dict[int, float] = {u: 0.0 for u in active_nodes}
    anchor_evo_map: dict[int, float] = {u: 0.0 for u in active_nodes}
    intra_edges: list[tuple[int, int, float, float]] = []
    intra_edges_by_patch: list[list[tuple[int, int, float, float]]] = [[] for _ in range(int(n_patches))]
    loom_edges: list[tuple[int, int, float, float]] = []
    loom_evo_adj: dict[int, list[tuple[int, float]]] = {u: [] for u in active_nodes}

    all_edges: list[tuple[int, int]] = []
    all_eval_vals: list[float] = []
    all_evo_vals: list[float] = []
    all_abs_eval_vals: list[float] = []

    for u in range(nq):
        for v in range(u + 1, nq):
            we = float(W_eval[u, v])
            wv = float(W_evo[u, v])
            all_edges.append((u, v))
            all_eval_vals.append(we)
            all_evo_vals.append(wv)
            all_abs_eval_vals.append(abs(we))

            if u == q0 or v == q0:
                other = v if u == q0 else u
                anchor_edges.append((u, v, we, wv))
                anchor_eval_map[other] = we
                anchor_evo_map[other] = wv
            elif node_to_patch[u] == node_to_patch[v]:
                pid = node_to_patch[u]
                intra_edges.append((u, v, we, wv))
                intra_edges_by_patch[pid].append((u, v, we, wv))
            else:
                loom_edges.append((u, v, we, wv))
                loom_evo_adj[u].append((v, wv))
                loom_evo_adj[v].append((u, wv))

    # Strict disjointness checks.
    set_a = {(u, v) for u, v, _, _ in anchor_edges}
    set_i = {(u, v) for u, v, _, _ in intra_edges}
    set_l = {(u, v) for u, v, _, _ in loom_edges}
    assert set_a.isdisjoint(set_i) and set_a.isdisjoint(set_l) and set_i.isdisjoint(set_l)
    assert (set_a | set_i | set_l) == set(all_edges)

    # Dual-weight conservation within 1e-12 (relative tolerance for large GeV^2 scale).
    tot_eval = math.fsum(all_eval_vals)
    sum_eval = math.fsum(
        [
            math.fsum(e[2] for e in anchor_edges),
            math.fsum(e[2] for e in intra_edges),
            math.fsum(e[2] for e in loom_edges),
        ]
    )
    tot_evo = math.fsum(all_evo_vals)
    sum_evo = math.fsum(
        [
            math.fsum(e[3] for e in anchor_edges),
            math.fsum(e[3] for e in intra_edges),
            math.fsum(e[3] for e in loom_edges),
        ]
    )
    assert math.isclose(sum_eval, tot_eval, rel_tol=1e-12, abs_tol=1e-12), (
        f"W_eval conservation failed: {sum_eval} vs {tot_eval}"
    )
    assert math.isclose(sum_evo, tot_evo, rel_tol=1e-12, abs_tol=1e-12), (
        f"W_evo conservation failed: {sum_evo} vs {tot_evo}"
    )

    tot_abs_eval = math.fsum(all_abs_eval_vals)
    anc_abs = math.fsum(abs(e[2]) for e in anchor_edges)
    int_abs = math.fsum(abs(e[2]) for e in intra_edges)
    loom_abs = math.fsum(abs(e[2]) for e in loom_edges)

    return LHCPartition(
        nq=nq,
        anchor=q0,
        anchor_pt_rank=anchor_rank,
        active_nodes=active_nodes,
        patches=patches,
        node_to_patch=node_to_patch,
        node_to_local=node_to_local,
        anchor_edges=anchor_edges,
        anchor_eval_map=anchor_eval_map,
        anchor_evo_map=anchor_evo_map,
        intra_edges=intra_edges,
        intra_edges_by_patch=intra_edges_by_patch,
        loom_edges=loom_edges,
        loom_evo_adj=loom_evo_adj,
        total_eval_weight=tot_eval,
        total_evo_weight=tot_evo,
        total_abs_eval_weight=tot_abs_eval,
        anchor_abs_eval_weight=anc_abs,
        intra_abs_eval_weight=int_abs,
        loom_abs_eval_weight=loom_abs,
        partition_method=m,
        n_patches=int(n_patches),
        max_patch_qb=(int(max_patch_qb) if max_patch_qb is not None else None),
    )


def reconstruct_lhc_bitstrings(
    patch_bits_list: Sequence[np.ndarray],
    partition: LHCPartition,
) -> np.ndarray:
    """Reassemble (shots, N) uint8 bitstrings with anchor bit pinned to 0."""
    if len(patch_bits_list) != partition.n_patches:
        raise ValueError(f"Expected {partition.n_patches} patch arrays, got {len(patch_bits_list)}.")
    if not patch_bits_list:
        return np.empty((0, partition.nq), dtype=np.uint8)
    shots = int(patch_bits_list[0].shape[0])
    full = np.zeros((shots, partition.nq), dtype=np.uint8)
    for pid, bits in enumerate(patch_bits_list):
        arr = np.asarray(bits, dtype=np.uint8)
        for loc, global_node in enumerate(partition.patches[pid]):
            full[:, int(global_node)] = arr[:, loc]
    full[:, partition.anchor] = 0
    return full


def compute_partition_seam_degree_max(partition: LHCPartition) -> float:
    """Return static worst-case seam degree D_seam^max over active qubits.

    D_seam^max = max_{i in V_active} (|W_evo[q0, i]| + sum_{(i,j) in E_loom} |W_evo[i, j]|).
    Uses full loom degree (lambda=1) so L1 and L0 share identical delta_eff.
    """
    if not partition.active_nodes:
        return 0.0
    max_deg = 0.0
    for u in partition.active_nodes:
        deg = abs(float(partition.anchor_evo_map.get(u, 0.0)))
        for _v, w_evo in partition.loom_evo_adj.get(u, ()):
            deg += abs(float(w_evo))
        if deg > max_deg:
            max_deg = deg
    return float(max_deg)


def compute_seam_safe_delta(
    delta: float,
    partition: LHCPartition,
    seam_theta_cap: float = 2.6,
) -> tuple[float, float, bool]:
    """Return (delta_eff, d_seam_max, cap_applied) keeping max seam angle <= seam_theta_cap."""
    req = float(delta)
    cap = float(seam_theta_cap)
    d_max = compute_partition_seam_degree_max(partition)
    if cap <= 0.0 or partition.n_patches <= 1 or d_max <= 1e-15:
        return req, d_max, False
    cap_delta = cap / (2.0 * d_max)
    if cap_delta < req:
        return float(cap_delta), d_max, True
    return req, d_max, False

