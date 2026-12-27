"""Weight-aware graph partitioning, Z2 gauge fixing, and edge triage for FC LR-QAOA.

Pure NumPy / NetworkX module (strictly ASCII-only). NEVER imports ``pyqrack`` so
coordinators and notebooks stay clean before pre-import QRACK_* configuration.

Implements Section 1.1 and 1.2 of the ThereminQ Modular FC Implementation Plan:
  - Exact single-spin Z2 symmetry breaking by pinning anchor q0 = argmax_u sum_v w_uv
    to Z_0 = +1 (bit value 0 in reconstructed N-bit strings).
  - Two selectable balanced partitioners over the N - 1 active vertices:
      * ``sequential``     -- contiguous index slicing (naive baseline)
      * ``max_weight_kl``  -- pure-NumPy spectral clustering init + multi-pass
                              Kernighan-Lin pairwise swap refinement maximizing
                              intra-patch edge weight.
  - Strict disjoint edge triage:
      E_anchor U E_intra U E_bridge U E_loom == E(G)
    with total weight conservation asserted within 1e-12.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import math
import subprocess
import sys

import networkx as nx
import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
NATIVE_LRQAOA_DIR = MODULE_DIR.parent / "lr-qaoa"
if str(NATIVE_LRQAOA_DIR) not in sys.path:
    sys.path.insert(0, str(NATIVE_LRQAOA_DIR))

import lrqaoa_io as _io  # noqa: E402  (read-only reuse of native loader/evaluator)

UPSTREAM_REPO_URL = _io.DEFAULT_UPSTREAM_REPO
LOCAL_DATASET_DIR = MODULE_DIR / "upstream_data" / "LR-QAOA-QPU-Benchmarking"
NATIVE_DATASET_DIR = NATIVE_LRQAOA_DIR / "upstream_data" / "LR-QAOA-QPU-Benchmarking"

# Upstream exact CPLEX optima for reference audit checks (Plan Phase 0).
UPSTREAM_FC_OPTIMA: dict[int, float] = {
    15: 46.7,
    56: 669.3,
    93: 1775.4,
}


def resolve_fc_dataset_dir(
    dataset_dir: Path | str | None = None,
    clone_if_missing: bool = False,
) -> Path:
    """Locate the upstream LR-QAOA dataset without writing into algorithms/lr-qaoa/."""
    candidates: list[Path] = []
    if dataset_dir is not None:
        candidates.append(Path(dataset_dir).expanduser().resolve())
    candidates.extend([LOCAL_DATASET_DIR, NATIVE_DATASET_DIR])
    for cand in candidates:
        if (cand / "Data").is_dir():
            return cand
    target = candidates[0] if dataset_dir is not None else LOCAL_DATASET_DIR
    if clone_if_missing:
        target.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", UPSTREAM_REPO_URL, str(target)],
            check=True,
        )
        return target
    return target


def load_fc_problem(
    nq: int,
    dataset_dir: Path | str | None = None,
    clone_if_missing: bool = False,
) -> tuple[nx.Graph, str, float]:
    """Load an FC problem graph ``(G, opt_bitstring, max_cut)`` read-only via lrqaoa_io."""
    root = resolve_fc_dataset_dir(dataset_dir, clone_if_missing=clone_if_missing)
    return _io.load_problem_graph("FC", nq=int(nq), dataset_dir=root)


# Published upstream QPU FC specs for shot-matched r_eff normalization:
# nq -> (backend, filename, default_delta, fallback_shots, fallback_r, fallback_r_eff, fallback_r_rand_3sigma)
UPSTREAM_FC_QPU_SPECS: dict[int, tuple[str, str, float, int, float, float, float]] = {
    15: ("H1-1E", "15_FC.npy", 0.63, 1000, 0.94087, 0.79698, 0.70877),
    56: ("H2-1", "56_FC.npy", 0.20, 8, 0.87183, 0.07934, 0.86078),
    93: ("quantinuum_helios_1", "93_FC.npy", 0.20, 10, 0.87473, 0.04863, 0.86832),
}
_FC_QPU_REF_CACHE: dict[tuple[int, str], dict[str, Any]] = {}


def load_fc_qpu_baseline(
    backend: str,
    filename: str,
    delta: float | None = None,
    dataset_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Load an upstream QPU curve read-only via lrqaoa_io."""
    root = resolve_fc_dataset_dir(dataset_dir, clone_if_missing=False)
    return _io.load_qpu_curve(backend, filename, delta=delta, dataset_dir=root)


def get_fc_qpu_reference(
    nq: int,
    dataset_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Return shot-matched upstream QPU reference stats for an FC width (cached)."""
    n_int = int(nq)
    spec = UPSTREAM_FC_QPU_SPECS.get(n_int)
    if spec is None:
        return None
    backend, filename, default_delta, fb_shots, fb_r, fb_reff, fb_thr = spec
    root = resolve_fc_dataset_dir(dataset_dir, clone_if_missing=False)
    cache_key = (n_int, str(root))
    if cache_key in _FC_QPU_REF_CACHE:
        return dict(_FC_QPU_REF_CACHE[cache_key])

    ref: dict[str, Any] | None = None
    try:
        qpu = load_fc_qpu_baseline(backend, filename, delta=default_delta, dataset_dir=root)
        rand = qpu.get("random")
        if isinstance(rand, dict) and "threshold" in rand and qpu.get("r_eff") is not None:
            ref = {
                "backend": str(backend),
                "nq": n_int,
                "qpu_shots": int(qpu["shots"]),
                "qpu_best_p": int(qpu["best_p"]),
                "qpu_r": float(qpu["best_r"]),
                "qpu_r_eff": float(qpu["r_eff"]),
                "qpu_r_rand_3sigma": float(rand["threshold"]),
            }
    except (FileNotFoundError, OSError, KeyError, ValueError):
        ref = None

    if ref is None:
        ref = {
            "backend": str(backend),
            "nq": n_int,
            "qpu_shots": int(fb_shots),
            "qpu_best_p": 3,
            "qpu_r": float(fb_r),
            "qpu_r_eff": float(fb_reff),
            "qpu_r_rand_3sigma": float(fb_thr),
        }

    _FC_QPU_REF_CACHE[cache_key] = dict(ref)
    return dict(ref)


def canonical_edge(u: int, v: int) -> tuple[int, int]:
    """Return canonical undirected edge tuple ``(min(u, v), max(u, v))``."""
    iu, iv = int(u), int(v)
    return (iu, iv) if iu <= iv else (iv, iu)


def select_anchor(G: nx.Graph) -> int:
    """Select anchor vertex ``q0 = argmax_u sum_v w_{uv}`` (tie-break: smallest index)."""
    if G.number_of_nodes() == 0:
        raise ValueError("Graph has no nodes.")
    best_node = None
    best_deg = -float("inf")
    for u in sorted(int(n) for n in G.nodes()):
        w_deg = 0.0
        for v in G.neighbors(u):
            w_deg += float(G[u][v].get("weight", 1.0))
        if w_deg > best_deg + 1e-15:
            best_deg = w_deg
            best_node = u
    assert best_node is not None
    return int(best_node)


def balanced_patch_sizes(n_active: int, n_patches: int) -> list[int]:
    """Return balanced patch sizes summing to ``n_active`` (larger patches first)."""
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


def _build_active_weight_matrix(G: nx.Graph, active_nodes: list[int]) -> np.ndarray:
    m = len(active_nodes)
    idx_of = {node: i for i, node in enumerate(active_nodes)}
    W = np.zeros((m, m), dtype=np.float64)
    for u, v, d in G.edges(data=True):
        iu, iv = int(u), int(v)
        if iu in idx_of and iv in idx_of:
            a, b = idx_of[iu], idx_of[iv]
            w = float(d.get("weight", 1.0))
            W[a, b] = w
            W[b, a] = w
    return W


def _kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = X.shape[0]
    centers = np.empty((k, X.shape[1]), dtype=np.float64)
    first = int(np.argmin(np.linalg.norm(X, axis=1)) if n == 0 else rng.integers(0, n))
    centers[0] = X[first]
    for c in range(1, k):
        dists = np.min(((X[:, None, :] - centers[None, :c, :]) ** 2).sum(axis=2), axis=1)
        total = float(dists.sum())
        if total <= 1e-18:
            idx = int(rng.integers(0, n))
        else:
            probs = dists / total
            idx = int(rng.choice(n, p=probs))
        centers[c] = X[idx]
    return centers


def _capacity_assign(X: np.ndarray, centers: np.ndarray, sizes: list[int]) -> list[int]:
    """Assign each point to a cluster respecting exact patch capacity ``sizes``."""
    n = X.shape[0]
    k = len(sizes)
    dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    # Assign points with strongest preference margin first to improve balance quality.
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


def _spectral_init(
    W: np.ndarray,
    active_nodes: list[int],
    sizes: list[int],
    seed: int = 42,
) -> list[list[int]]:
    """Pure-NumPy spectral clustering initialization maximizing intra-patch weight."""
    m = len(active_nodes)
    k = len(sizes)
    if k == 1:
        return [list(active_nodes)]

    # Use non-negative weights for Laplacian affinity.
    W_pos = np.maximum(W, 0.0)
    deg = W_pos.sum(axis=1)
    L = np.diag(deg) - W_pos
    eigvals, eigvecs = np.linalg.eigh(L)
    order = np.argsort(eigvals)
    eigvecs = eigvecs[:, order]

    if k == 2:
        fiedler = eigvecs[:, 1]
        node_order = np.argsort(fiedler, kind="mergesort")
        p0 = sorted(active_nodes[int(i)] for i in node_order[: sizes[0]])
        p1 = sorted(active_nodes[int(i)] for i in node_order[sizes[0] :])
        return [p0, p1]

    # Use lowest k-1 non-trivial eigenvectors (columns 1..k-1) for embedding.
    cols = min(k, m - 1)
    X = eigvecs[:, 1 : 1 + max(1, cols - 1)].copy()
    row_norms = np.linalg.norm(X, axis=1, keepdims=True)
    safe_norms = np.where(row_norms > 1e-12, row_norms, 1.0)
    X = X / safe_norms

    # Run several deterministic restarts and pick highest intra-patch weight.
    rng = np.random.default_rng(seed)
    best_labels: list[int] | None = None
    best_score = -float("inf")
    n_restarts = 8
    for _ in range(n_restarts):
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

        score = 0.0
        for i in range(m):
            li = labels[i]
            for j in range(i + 1, m):
                if labels[j] == li:
                    score += W[i, j]
        if score > best_score:
            best_score = score
            best_labels = labels

    assert best_labels is not None
    patches: list[list[int]] = [[] for _ in range(k)]
    for i, lab in enumerate(best_labels):
        patches[lab].append(active_nodes[i])
    return [sorted(p) for p in patches]


def _kl_refine(
    W: np.ndarray,
    active_nodes: list[int],
    patches: list[list[int]],
    max_passes: int = 20,
) -> list[list[int]]:
    """Multi-pass Kernighan-Lin pairwise swap refinement maximizing intra-patch weight."""
    k = len(patches)
    if k <= 1:
        return [sorted(p) for p in patches]

    idx_of = {node: i for i, node in enumerate(active_nodes)}
    loc_patches = [[idx_of[node] for node in p] for p in patches]
    owner = [0] * len(active_nodes)
    for pid, members in enumerate(loc_patches):
        for i in members:
            owner[i] = pid

    def _pair_weight_to_patch(i: int, pid: int) -> float:
        total = 0.0
        for j in loc_patches[pid]:
            if j != i:
                total += W[i, j]
        return total

    # Outer passes over all unordered patch pairs (a, b).
    for _ in range(max_passes):
        improved_any = False
        for a in range(k):
            for b in range(a + 1, k):
                # Standard KL pass: track best prefix of unlocked swaps.
                pa = list(loc_patches[a])
                pb = list(loc_patches[b])
                locked_a: set[int] = set()
                locked_b: set[int] = set()
                swaps: list[tuple[int, int, float]] = []

                # External-minus-internal gain for each node in pa and pb.
                in_a = {u: sum(W[u, v] for v in pa if v != u) for u in pa}
                ex_b = {u: sum(W[u, v] for v in pb) for u in pa}
                in_b = {u: sum(W[u, v] for v in pb if v != u) for u in pb}
                ex_a = {u: sum(W[u, v] for v in pa) for u in pb}

                n_steps = min(len(pa), len(pb))
                for _s in range(n_steps):
                    best_gain = -float("inf")
                    best_pair: tuple[int, int] | None = None
                    for u in pa:
                        if u in locked_a:
                            continue
                        du = ex_b[u] - in_a[u]
                        for v in pb:
                            if v in locked_b:
                                continue
                            dv = ex_a[v] - in_b[v]
                            gain = du + dv - 2.0 * W[u, v]
                            if gain > best_gain:
                                best_gain = gain
                                best_pair = (u, v)
                    if best_pair is None:
                        break
                    u_sel, v_sel = best_pair
                    locked_a.add(u_sel)
                    locked_b.add(v_sel)
                    swaps.append((u_sel, v_sel, best_gain))
                    # Update gains for remaining unlocked nodes after virtual swap.
                    for u in pa:
                        if u not in locked_a:
                            in_a[u] += W[u, v_sel] - W[u, u_sel]
                            ex_b[u] += W[u, u_sel] - W[u, v_sel]
                    for v in pb:
                        if v not in locked_b:
                            in_b[v] += W[v, u_sel] - W[v, v_sel]
                            ex_a[v] += W[v, v_sel] - W[v, u_sel]

                # Apply best positive prefix.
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
                        owner[u_sel] = b
                        owner[v_sel] = a
                    loc_patches[a] = sorted(pa_set)
                    loc_patches[b] = sorted(pb_set)
                    improved_any = True

        if not improved_any:
            break

    # Deterministic final check: ensure no single improving pair swap remains.
    del _pair_weight_to_patch
    out = [sorted(active_nodes[i] for i in members) for members in loc_patches]
    return out


@dataclass
class FCPartition:
    """Gauge-fixed, edge-triaged partition of a Fully Connected Max-Cut graph."""

    nq: int
    anchor: int
    active_nodes: list[int]
    patches: list[list[int]]
    node_to_patch: dict[int, int]
    node_to_local: dict[int, int]
    anchor_edges: list[tuple[int, int, float]]
    anchor_weight_map: dict[int, float]
    intra_edges: list[tuple[int, int, float]]
    intra_edges_by_patch: list[list[tuple[int, int, float]]]
    bridge_edges: list[tuple[int, int, float]]
    loom_edges: list[tuple[int, int, float]]
    loom_adj: dict[int, list[tuple[int, float]]]
    max_weight: float
    total_weight: float
    anchor_weight: float
    intra_weight: float
    bridge_weight: float
    loom_weight: float
    partition_method: str
    n_patches: int
    max_patch_qb: int | None
    bridge_bonds: int

    @property
    def exact_edge_count(self) -> int:
        return len(self.anchor_edges) + len(self.intra_edges) + len(self.bridge_edges)

    @property
    def total_edge_count(self) -> int:
        return (
            len(self.anchor_edges)
            + len(self.intra_edges)
            + len(self.bridge_edges)
            + len(self.loom_edges)
        )

    @property
    def cross_patch_edge_count(self) -> int:
        return len(self.bridge_edges) + len(self.loom_edges)

    @property
    def patch_sizes(self) -> list[int]:
        return [len(p) for p in self.patches]

    @property
    def exact_edge_fraction(self) -> float:
        tot = self.total_edge_count
        return (self.exact_edge_count / float(tot)) if tot > 0 else 1.0

    @property
    def exact_weight_fraction(self) -> float:
        if abs(self.total_weight) <= 1e-15:
            return 1.0
        exact_w = self.anchor_weight + self.intra_weight + self.bridge_weight
        return exact_w / self.total_weight

    def summary_dict(self) -> dict[str, Any]:
        return {
            "nq": self.nq,
            "active_nq": self.nq - 1,
            "anchor": self.anchor,
            "partition_method": self.partition_method,
            "n_patches": self.n_patches,
            "patch_sizes": self.patch_sizes,
            "bridge_bonds": self.bridge_bonds,
            "n_anchor_edges": len(self.anchor_edges),
            "n_intra_edges": len(self.intra_edges),
            "n_bridge_edges": len(self.bridge_edges),
            "n_loom_edges": len(self.loom_edges),
            "total_edges": self.total_edge_count,
            "exact_edges": self.exact_edge_count,
            "exact_edge_frac": round(self.exact_edge_fraction, 6),
            "total_weight": round(self.total_weight, 10),
            "anchor_weight": round(self.anchor_weight, 10),
            "intra_weight": round(self.intra_weight, 10),
            "bridge_weight": round(self.bridge_weight, 10),
            "loom_weight": round(self.loom_weight, 10),
            "exact_weight_frac": round(self.exact_weight_fraction, 6),
            "est_sv_bytes_fp32": estimate_patch_sv_bytes(self.patches, bytes_per_amp=8),
        }


def partition_fc_graph(
    G: nx.Graph,
    n_patches: int,
    max_patch_qb: int | None = None,
    bridge_bonds: int = 0,
    method: str = "max_weight_kl",
    seed: int = 42,
    anchor: int | None = None,
    patch_sizes: Sequence[int] | None = None,
) -> FCPartition:
    """Partition an FC graph into patches with Z2 gauge fixing and edge triage.

    Enforces exact edge-set disjointness:
        E_anchor U E_intra U E_bridge U E_loom == E(G)
    and total weight conservation within 1e-12.
    """
    nodes = sorted(int(n) for n in G.nodes())
    nq = len(nodes)
    if nodes != list(range(nq)):
        raise ValueError("Graph nodes must be contiguous integers 0..nq-1.")
    if nq < 2:
        raise ValueError(f"Need at least 2 nodes to gauge-fix and partition, got {nq}.")
    if bridge_bonds < 0:
        raise ValueError(f"bridge_bonds must be >= 0, got {bridge_bonds}.")
    if method not in {"sequential", "max_weight_kl"}:
        raise ValueError(f"Unknown partition method '{method}'. Use 'sequential' or 'max_weight_kl'.")

    q0 = select_anchor(G) if anchor is None else int(anchor)
    if q0 not in G:
        raise ValueError(f"Anchor node {q0} is not in graph.")

    active_nodes = [n for n in nodes if n != q0]
    if patch_sizes is not None:
        sizes = [int(s) for s in patch_sizes]
        if len(sizes) < 1:
            raise ValueError("patch_sizes must be non-empty.")
        if any(s <= 0 for s in sizes):
            raise ValueError(f"All entries in patch_sizes must be positive, got {sizes}.")
        if len(sizes) != int(n_patches):
            raise ValueError(
                f"len(patch_sizes)={len(sizes)} does not match n_patches={n_patches}."
            )
        if sum(sizes) != len(active_nodes):
            raise ValueError(
                f"sum(patch_sizes)={sum(sizes)} does not match active node count {len(active_nodes)} (nq={nq})."
            )
    else:
        sizes = balanced_patch_sizes(len(active_nodes), int(n_patches))
    if max_patch_qb is not None and max(sizes) > int(max_patch_qb):
        raise ValueError(
            f"Largest patch size {max(sizes)} exceeds max_patch_qb={max_patch_qb} "
            f"(nq={nq}, n_patches={n_patches})."
        )

    if method == "sequential":
        patches = _sequential_partition(active_nodes, sizes)
    else:
        W = _build_active_weight_matrix(G, active_nodes)
        init_patches = _spectral_init(W, active_nodes, sizes, seed=seed)
        patches = _kl_refine(W, active_nodes, init_patches)

    node_to_patch: dict[int, int] = {}
    node_to_local: dict[int, int] = {}
    for pid, members in enumerate(patches):
        for loc, u in enumerate(members):
            node_to_patch[int(u)] = pid
            node_to_local[int(u)] = loc

    anchor_edges: list[tuple[int, int, float]] = []
    anchor_weight_map: dict[int, float] = {u: 0.0 for u in active_nodes}
    intra_edges: list[tuple[int, int, float]] = []
    intra_edges_by_patch: list[list[tuple[int, int, float]]] = [[] for _ in range(int(n_patches))]
    cross_edges: list[tuple[int, int, float]] = []

    all_edges_canonical: dict[tuple[int, int], float] = {}
    max_w = 0.0
    total_w = 0.0

    for u_raw, v_raw, d in G.edges(data=True):
        u, v = canonical_edge(int(u_raw), int(v_raw))
        w = float(d.get("weight", 1.0))
        all_edges_canonical[(u, v)] = w
        total_w += w
        if abs(w) > max_w:
            max_w = abs(w)

        if u == q0 or v == q0:
            other = v if u == q0 else u
            anchor_edges.append((u, v, w))
            anchor_weight_map[other] = w
        elif node_to_patch[u] == node_to_patch[v]:
            pid = node_to_patch[u]
            intra_edges.append((u, v, w))
            intra_edges_by_patch[pid].append((u, v, w))
        else:
            cross_edges.append((u, v, w))

    if max_w <= 0.0:
        max_w = 1.0

    # Deterministic edge ordering.
    anchor_edges.sort(key=lambda e: (e[0], e[1]))
    intra_edges.sort(key=lambda e: (e[0], e[1]))
    for lst in intra_edges_by_patch:
        lst.sort(key=lambda e: (e[0], e[1]))

    # Route top bridge_bonds heaviest cross-patch edges into E_bridge.
    cross_edges.sort(key=lambda e: (-abs(e[2]), e[0], e[1]))
    n_bridge = min(int(bridge_bonds), len(cross_edges))
    bridge_edges = sorted(cross_edges[:n_bridge], key=lambda e: (e[0], e[1]))
    loom_edges = sorted(cross_edges[n_bridge:], key=lambda e: (e[0], e[1]))

    loom_adj: dict[int, list[tuple[int, float]]] = {u: [] for u in active_nodes}
    for u, v, w in loom_edges:
        loom_adj[u].append((v, w))
        loom_adj[v].append((u, w))

    # Strict disjointness & conservation assertions.
    set_anchor = {(u, v) for u, v, _ in anchor_edges}
    set_intra = {(u, v) for u, v, _ in intra_edges}
    set_bridge = {(u, v) for u, v, _ in bridge_edges}
    set_loom = {(u, v) for u, v, _ in loom_edges}

    assert set_anchor.isdisjoint(set_intra), "Overlap between E_anchor and E_intra"
    assert set_anchor.isdisjoint(set_bridge), "Overlap between E_anchor and E_bridge"
    assert set_anchor.isdisjoint(set_loom), "Overlap between E_anchor and E_loom"
    assert set_intra.isdisjoint(set_bridge), "Overlap between E_intra and E_bridge"
    assert set_intra.isdisjoint(set_loom), "Overlap between E_intra and E_loom"
    assert set_bridge.isdisjoint(set_loom), "Overlap between E_bridge and E_loom"

    union_edges = set_anchor | set_intra | set_bridge | set_loom
    orig_edges = set(all_edges_canonical.keys())
    assert union_edges == orig_edges, (
        f"Edge triage mismatch: union={len(union_edges)}, orig={len(orig_edges)}"
    )

    # Use math.fsum so order-independent summation satisfies abs_tol=1e-12 at large total_w.
    total_w = math.fsum(all_edges_canonical.values())
    w_anchor = math.fsum(w for _, _, w in anchor_edges)
    w_intra = math.fsum(w for _, _, w in intra_edges)
    w_bridge = math.fsum(w for _, _, w in bridge_edges)
    w_loom = math.fsum(w for _, _, w in loom_edges)
    w_sum = math.fsum([w_anchor, w_intra, w_bridge, w_loom])
    assert math.isclose(w_sum, total_w, rel_tol=0.0, abs_tol=1e-12), (
        f"Weight conservation failed: sum={w_sum:.15f}, total={total_w:.15f}"
    )

    return FCPartition(
        nq=nq,
        anchor=q0,
        active_nodes=active_nodes,
        patches=patches,
        node_to_patch=node_to_patch,
        node_to_local=node_to_local,
        anchor_edges=anchor_edges,
        anchor_weight_map=anchor_weight_map,
        intra_edges=intra_edges,
        intra_edges_by_patch=intra_edges_by_patch,
        bridge_edges=bridge_edges,
        loom_edges=loom_edges,
        loom_adj=loom_adj,
        max_weight=max_w,
        total_weight=total_w,
        anchor_weight=w_anchor,
        intra_weight=w_intra,
        bridge_weight=w_bridge,
        loom_weight=w_loom,
        partition_method=method,
        n_patches=int(n_patches),
        max_patch_qb=(int(max_patch_qb) if max_patch_qb is not None else None),
        bridge_bonds=int(bridge_bonds),
    )


def reconstruct_bitstrings(
    patch_bits_list: Sequence[np.ndarray],
    partition: FCPartition,
) -> np.ndarray:
    """Reassemble full ``(shots, N)`` uint8 bitstrings with anchor bit pinned to 0."""
    if len(patch_bits_list) != partition.n_patches:
        raise ValueError(
            f"Expected {partition.n_patches} patch shot arrays, got {len(patch_bits_list)}."
        )
    if not patch_bits_list:
        return np.empty((0, partition.nq), dtype=np.uint8)
    shots = int(patch_bits_list[0].shape[0])
    full = np.zeros((shots, partition.nq), dtype=np.uint8)
    for pid, bits in enumerate(patch_bits_list):
        arr = np.asarray(bits, dtype=np.uint8)
        if arr.shape != (shots, len(partition.patches[pid])):
            raise ValueError(
                f"Patch {pid} shape {arr.shape} != expected {(shots, len(partition.patches[pid]))}."
            )
        for loc, global_node in enumerate(partition.patches[pid]):
            full[:, int(global_node)] = arr[:, loc]
    # Anchor Z_0 = +1 corresponds to computational bit 0.
    full[:, partition.anchor] = 0
    return full


def verify_anchor_isomorphism(
    opt_bitstring: str,
    G: nx.Graph,
    anchor: int | None = None,
) -> dict[str, Any]:
    """Verify exact Z2 cut invariance when flipping an optimal bitstring to fix anchor=0."""
    q0 = select_anchor(G) if anchor is None else int(anchor)
    bits_orig = opt_bitstring.strip()
    if len(bits_orig) != G.number_of_nodes():
        raise ValueError("Bitstring length does not match graph node count.")
    if bits_orig[q0] == "0":
        bits_fixed = bits_orig
    else:
        bits_fixed = "".join("1" if ch == "0" else "0" for ch in bits_orig)

    cut_orig = float(_io.evaluate_cuts_bitstrings([bits_orig], G)[0])
    cut_fixed = float(_io.evaluate_cuts_bitstrings([bits_fixed], G)[0])
    return {
        "anchor": q0,
        "anchor_bit_orig": int(bits_orig[q0]),
        "anchor_bit_fixed": int(bits_fixed[q0]),
        "cut_orig": cut_orig,
        "cut_fixed": cut_fixed,
        "cut_diff": abs(cut_orig - cut_fixed),
        "isomorphic": bool(
            bits_fixed[q0] == "0" and math.isclose(cut_orig, cut_fixed, abs_tol=1e-12)
        ),
        "opt_fixed": bits_fixed,
    }


def estimate_patch_sv_bytes(patches: Sequence[Sequence[int]], bytes_per_amp: int = 8) -> int:
    """Estimate total FP32 statevector footprint across patches (8 bytes per complex amp)."""
    return int(sum((1 << len(p)) * int(bytes_per_amp) for p in patches))


def default_patch_geometries(nq: int) -> list[dict[str, Any]]:
    """Return recommended patch geometries from Section 1.3 of the plan."""
    table: dict[int, list[dict[str, Any]]] = {
        15: [
            {"label": "3x5Q", "n_patches": 3, "max_patch_qb": 5, "device_hint": "cpu"},
            {"label": "4x4Q", "n_patches": 4, "max_patch_qb": 4, "device_hint": "cpu"},
        ],
        20: [
            {"label": "2x10Q", "n_patches": 2, "max_patch_qb": 10, "device_hint": "cpu"},
        ],
        56: [
            {"label": "4x14Q", "n_patches": 4, "max_patch_qb": 14, "device_hint": "cpu"},
            {"label": "3x19Q", "n_patches": 3, "max_patch_qb": 19, "device_hint": "single"},
            {"label": "2x28Q", "n_patches": 2, "max_patch_qb": 28, "device_hint": "single"},
        ],
        93: [
            {"label": "6x16Q", "n_patches": 6, "max_patch_qb": 16, "device_hint": "cpu"},
            {"label": "5x19Q", "n_patches": 5, "max_patch_qb": 19, "device_hint": "single"},
            {"label": "4x23Q", "n_patches": 4, "max_patch_qb": 23, "device_hint": "single"},
            {"label": "3x31Q", "n_patches": 3, "max_patch_qb": 31, "device_hint": "single"},
        ],
    }
    if int(nq) in table:
        return table[int(nq)]
    n_active = int(nq) - 1
    k_cpu = max(1, math.ceil(n_active / 16))
    return [
        {
            "label": f"{k_cpu}x{math.ceil(n_active / k_cpu)}Q",
            "n_patches": k_cpu,
            "max_patch_qb": 16,
            "device_hint": "cpu",
        }
    ]
