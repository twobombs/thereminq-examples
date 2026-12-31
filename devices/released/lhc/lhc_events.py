"""Open LHC event loaders and realistic dijet + underlying-event generator.

Strictly ASCII-only pure NumPy module. NEVER imports ``pyqrack``.

Supported zero-credential data sources:
  1. ``sim_dijet``: Realistic sqrt(s) = 13 TeV pp dijet + wide-angle FSR/ISR +
     soft isotropic underlying event (UE) with power-law pT spectrum spanning
     ~2-2.5 orders of magnitude (so pairwise weights span 4-5 orders), recoil
     pT balance, physical pion masses, and exact truth hemisphere labels.
  2. ``jetnet_dijet``: Authentic JetNet150 (Zenodo 6975117) or JetNet30
     (Zenodo 6975118) HDF5 jets paired back-to-back in azimuth into balanced
     dijet events with optional soft UE fill. Reads HDF5 via ``h5py`` (no
     PyTorch or ``jetnet`` package required).
  3. ``cms_opendata``: Local CSV, JSON, Parquet, NPZ (or optional ``uproot``
     ROOT NanoAOD) per-particle (pt, eta, phi, mass) tables selecting the top
     ``nq`` leading-pT constituents with pt > 0.5 GeV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import json
import math
import urllib.request

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = MODULE_DIR / "data"
PION_MASS_GEV = 0.13957

# Public zero-credential Zenodo URLs for JetNet150 (150 max particles) and JetNet30.
JETNET150_URLS: dict[str, str] = {
    "g": "https://zenodo.org/records/6975117/files/g150.hdf5?download=1",
    "q": "https://zenodo.org/records/6975117/files/q150.hdf5?download=1",
    "t": "https://zenodo.org/records/6975117/files/t150.hdf5?download=1",
    "w": "https://zenodo.org/records/6975117/files/w150.hdf5?download=1",
    "z": "https://zenodo.org/records/6975117/files/z150.hdf5?download=1",
}
JETNET30_URLS: dict[str, str] = {
    "g": "https://zenodo.org/records/6975118/files/g.hdf5?download=1",
    "q": "https://zenodo.org/records/6975118/files/q.hdf5?download=1",
    "t": "https://zenodo.org/records/6975118/files/t.hdf5?download=1",
    "w": "https://zenodo.org/records/6975118/files/w.hdf5?download=1",
    "z": "https://zenodo.org/records/6975118/files/z.hdf5?download=1",
}


def wrap_delta_phi(dphi: np.ndarray | float) -> np.ndarray | float:
    """Wrap azimuthal angle difference(s) into [-pi, pi]."""
    wrapped = (np.asarray(dphi, dtype=np.float64) + math.pi) % (2.0 * math.pi) - math.pi
    if np.ndim(dphi) == 0:
        return float(wrapped)
    return wrapped


def delta_r_matrix(eta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Pairwise DeltaR_ij = sqrt((eta_i - eta_j)^2 + wrap(phi_i - phi_j)^2)."""
    e = np.asarray(eta, dtype=np.float64)
    p = np.asarray(phi, dtype=np.float64)
    deta = e[:, None] - e[None, :]
    dphi = wrap_delta_phi(p[:, None] - p[None, :])
    return np.sqrt(deta * deta + dphi * dphi)


@dataclass
class LHCEvent:
    """Single LHC final-state event with exact particle four-momenta."""

    event_id: str
    source: str
    nq: int
    pt: np.ndarray
    eta: np.ndarray
    phi: np.ndarray
    mass: np.ndarray
    truth_labels: np.ndarray | None = None
    is_ue: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pt = np.asarray(self.pt, dtype=np.float64).reshape(-1)
        self.eta = np.asarray(self.eta, dtype=np.float64).reshape(-1)
        self.phi = np.asarray(wrap_delta_phi(self.phi), dtype=np.float64).reshape(-1)
        self.mass = np.asarray(self.mass, dtype=np.float64).reshape(-1)
        n = int(self.pt.size)
        if self.nq != n:
            raise ValueError(f"nq={self.nq} does not match array length {n}.")
        if not (self.eta.size == n and self.phi.size == n and self.mass.size == n):
            raise ValueError("pt, eta, phi, mass must all have identical length.")
        if self.truth_labels is not None:
            tl = np.asarray(self.truth_labels, dtype=np.uint8).reshape(-1)
            if tl.size != n:
                raise ValueError("truth_labels length must match nq.")
            self.truth_labels = tl
        if self.is_ue is not None:
            ue = np.asarray(self.is_ue, dtype=bool).reshape(-1)
            if ue.size != n:
                raise ValueError("is_ue length must match nq.")
            self.is_ue = ue

    def four_vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (E, px, py, pz) float64 arrays of shape (nq,)."""
        px = self.pt * np.cos(self.phi)
        py = self.pt * np.sin(self.phi)
        pz = self.pt * np.sinh(self.eta)
        pt_cosh = self.pt * np.cosh(self.eta)
        energy = np.sqrt(pt_cosh * pt_cosh + np.maximum(0.0, self.mass) ** 2)
        return energy, px, py, pz

    def transverse_momenta(self) -> np.ndarray:
        """Return (nq, 2) array of [px, py]."""
        return np.column_stack((self.pt * np.cos(self.phi), self.pt * np.sin(self.phi)))

    def three_momenta(self) -> np.ndarray:
        """Return (nq, 3) array of [px, py, pz]."""
        return np.column_stack(
            (
                self.pt * np.cos(self.phi),
                self.pt * np.sin(self.phi),
                self.pt * np.sinh(self.eta),
            )
        )

    def pt_imbalance_ratio(self) -> float:
        """Return ||sum pT|| / sum |pT|."""
        p2 = self.transverse_momenta()
        denom = float(np.sum(self.pt))
        if denom <= 0.0:
            return 0.0
        return float(np.linalg.norm(p2.sum(axis=0)) / denom)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dictionary for subprocess IPC."""
        return {
            "event_id": str(self.event_id),
            "source": str(self.source),
            "nq": int(self.nq),
            "pt": [float(x) for x in self.pt],
            "eta": [float(x) for x in self.eta],
            "phi": [float(x) for x in self.phi],
            "mass": [float(x) for x in self.mass],
            "truth_labels": (
                [int(x) for x in self.truth_labels] if self.truth_labels is not None else None
            ),
            "is_ue": [bool(x) for x in self.is_ue] if self.is_ue is not None else None,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LHCEvent":
        """Deserialize from JSON-safe dictionary."""
        tl = data.get("truth_labels")
        ue = data.get("is_ue")
        return cls(
            event_id=str(data["event_id"]),
            source=str(data["source"]),
            nq=int(data["nq"]),
            pt=np.asarray(data["pt"], dtype=np.float64),
            eta=np.asarray(data["eta"], dtype=np.float64),
            phi=np.asarray(data["phi"], dtype=np.float64),
            mass=np.asarray(data["mass"], dtype=np.float64),
            truth_labels=(np.asarray(tl, dtype=np.uint8) if tl is not None else None),
            is_ue=(np.asarray(ue, dtype=bool) if ue is not None else None),
            metadata=dict(data.get("metadata", {})),
        )


def _sample_fragmentation_pt(
    rng: np.random.Generator,
    n_parts: int,
    jet_pt_target: float,
    pt_min: float = 0.5,
    pt_max: float = 200.0,
) -> np.ndarray:
    """Sample realistic power-law + hard-core fragmentation pT spectrum."""
    if n_parts <= 0:
        return np.empty(0, dtype=np.float64)
    # Mix a steep soft-collinear tail with 1-2 harder leading fragments.
    u = rng.uniform(0.0, 1.0, size=n_parts)
    # Inverse-CDF power law p(x) ~ x^-1.65 on [pt_min, pt_max].
    gamma = -0.65
    lo = pt_min ** gamma
    hi = pt_max ** gamma
    raw = (lo + u * (hi - lo)) ** (1.0 / gamma)
    # Inject a hard leading core fragment so pT spans ~2-2.5 orders of magnitude.
    raw[0] = rng.uniform(0.28, 0.44) * jet_pt_target
    if n_parts >= 4:
        raw[1] = rng.uniform(0.14, 0.24) * jet_pt_target
    raw = np.clip(raw, pt_min, pt_max)
    total = float(raw.sum())
    if total > 0.0:
        # Scale gently while preserving soft floor >= pt_min.
        excess = raw - pt_min
        target_excess = max(1e-6, jet_pt_target - n_parts * pt_min)
        if float(excess.sum()) > 1e-9:
            raw = pt_min + excess * (target_excess / float(excess.sum()))
    return np.clip(raw, pt_min, pt_max)


def _balance_dijet_pt(
    pt: np.ndarray,
    phi: np.ndarray,
    labels: np.ndarray,
    max_imbalance: float = 0.075,
) -> np.ndarray:
    """Scale softer hemisphere gently so transverse momentum is nearly balanced."""
    out = pt.copy()
    for _ in range(8):
        px = out * np.cos(phi)
        py = out * np.sin(phi)
        denom = float(np.sum(out))
        if denom <= 0.0:
            break
        imb = float(math.hypot(float(px.sum()), float(py.sum())) / denom)
        if imb <= max_imbalance:
            break
        mask_a = labels == 0
        mask_b = labels == 1
        sum_a = float(np.sum(out[mask_a]))
        sum_b = float(np.sum(out[mask_b]))
        if sum_a <= 0.0 or sum_b <= 0.0:
            break
        # Project total imbalance onto Jet A - Jet B axis and nudge scales.
        pa = np.array([float(px[mask_a].sum()), float(py[mask_a].sum())])
        pb = np.array([float(px[mask_b].sum()), float(py[mask_b].sum())])
        na = float(np.linalg.norm(pa))
        nb = float(np.linalg.norm(pb))
        if na <= 1e-9 or nb <= 1e-9:
            break
        ratio = math.sqrt(nb / na)
        ratio = max(0.82, min(1.22, ratio))
        out[mask_a] *= ratio
        out[mask_b] /= ratio
    return np.maximum(out, 0.5)


def _spread_prong(
    rng: np.random.Generator,
    eta0: float,
    phi0: float,
    n_parts: int,
    pt_arr: np.ndarray,
    fsr_fraction: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-pt_arr)
    etas = np.empty(n_parts, dtype=np.float64)
    phis = np.empty(n_parts, dtype=np.float64)
    n_fsr = max(0, int(round(n_parts * fsr_fraction)))
    fsr_axis_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    fsr_r = float(rng.uniform(0.46, 0.92))
    fsr_eta = eta0 + fsr_r * math.cos(fsr_axis_ang)
    fsr_phi = float(wrap_delta_phi(phi0 + fsr_r * math.sin(fsr_axis_ang)))
    for rank, idx in enumerate(order):
        if rank == 0:
            sig = 0.06
            etas[idx] = eta0 + rng.normal(0.0, sig)
            phis[idx] = float(wrap_delta_phi(phi0 + rng.normal(0.0, sig)))
        elif rank >= max(2, n_parts - n_fsr) and rng.uniform() < 0.85:
            if rng.uniform() < 0.60:
                rad = float(rng.uniform(0.42, 0.95))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                etas[idx] = eta0 + rad * math.cos(ang)
                phis[idx] = float(wrap_delta_phi(phi0 + rad * math.sin(ang)))
            else:
                sig_f = float(rng.uniform(0.09, 0.22))
                etas[idx] = fsr_eta + rng.normal(0.0, sig_f)
                phis[idx] = float(wrap_delta_phi(fsr_phi + rng.normal(0.0, sig_f)))
        else:
            sig = 0.10 + 0.12 * (rank / max(1.0, float(n_parts)))
            etas[idx] = eta0 + rng.normal(0.0, sig)
            phis[idx] = float(wrap_delta_phi(phi0 + rng.normal(0.0, sig)))
    return np.clip(etas, -2.5, 2.5), phis


def _assign_thrust_hemisphere_labels(pt: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Assign exact 2D transverse-momentum hemisphere labels (0/1) for 3-jet truth."""
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    P = np.column_stack((px, py))
    angles = np.mod(np.arctan2(py, px), math.pi)
    uniq = np.sort(np.unique(np.round(angles, 10)))
    mids = np.append(0.5 * (uniq[:-1] + uniq[1:]), 0.5 * (uniq[-1] + uniq[0] + math.pi)) if uniq.size > 1 else np.array([0.0])
    normals = np.column_stack((np.cos(mids), np.sin(mids)))
    signs = np.where((P @ normals.T) >= 0.0, 1.0, -1.0)
    mags = np.linalg.norm(P.T @ signs, axis=0)
    best_vec = (P.T @ signs)[:, int(np.argmax(mags))]
    labels = np.where((P @ best_vec) >= 0.0, 0, 1).astype(np.uint8)
    lead = int(np.argmax(pt))
    if labels[lead] == 1:
        labels = 1 - labels
    return labels


def _balance_3jet_pt(
    pt_a: np.ndarray,
    phi_a: np.ndarray,
    pt_b: np.ndarray,
    phi_b: np.ndarray,
    pt_c: np.ndarray,
    phi_c: np.ndarray,
    pt_ue: np.ndarray,
    phi_ue: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale Jets B & C gently to preserve transverse balance in 3-jet events."""
    pa = np.array([float(np.sum(pt_a * np.cos(phi_a))), float(np.sum(pt_a * np.sin(phi_a)))])
    pb_u = np.array([float(np.sum(pt_b * np.cos(phi_b))), float(np.sum(pt_b * np.sin(phi_b)))])
    pc_u = np.array([float(np.sum(pt_c * np.cos(phi_c))), float(np.sum(pt_c * np.sin(phi_c)))])
    # Solve s_b * pb_u + s_c * pc_u = -pa (2x2 linear system) for near-exact recoil balance.
    M = np.column_stack((pb_u, pc_u))
    det = float(np.linalg.det(M))
    if abs(det) > 1e-6:
        sol = np.linalg.solve(M, -pa)
        sb, sc = float(sol[0]), float(sol[1])
        if 0.35 <= sb <= 2.5 and 0.35 <= sc <= 2.5:
            pt_b = pt_b * sb
            pt_c = pt_c * sc
    del pt_ue, phi_ue
    return np.maximum(pt_a, 0.5), np.maximum(pt_b, 0.5), np.maximum(pt_c, 0.5)


def generate_sim_dijet_event(
    nq: int,
    event_idx: int = 0,
    seed: int = 2026,
    ue_fraction: float = 0.18,
    fsr_fraction: float = 0.25,
    topology: str = "clean_dijet",
) -> LHCEvent:
    """Generate a realistic sqrt(s)=13 TeV dijet (or 3-jet ISR stress) + UE event."""
    topo = topology.strip().lower()
    if topo not in {"clean_dijet", "isr_3jet"}:
        raise ValueError(f"Unknown topology '{topology}'. Use 'clean_dijet' or 'isr_3jet'.")

    is_full_natural = int(nq) <= 0
    if is_full_natural:
        mult_rng = np.random.default_rng(int(seed) + 7919 * int(event_idx) + (17 if topo == "isr_3jet" else 3))
        nq = int(mult_rng.integers(210, 361)) if topo == "isr_3jet" else int(mult_rng.integers(160, 301))
    else:
        nq = int(nq)
    if nq < 6:
        raise ValueError(f"Need nq >= 6 (or nq <= 0 for full natural event), got {nq}.")

    ev_seed = int(seed) + 10007 * int(event_idx) + 31 * int(nq)
    rng = np.random.default_rng(ev_seed)

    if topo == "isr_3jet":
        # 3-jet + UE stress topology: Jet C sits outside R=0.4 of both A & B,
        # opposite in eta to Jet A (closer to B in 2D DeltaR) yet recoiling at
        # intermediate azimuth so greedy R=0.4 cone assignment vs global Thrust diverge.
        n_ue = max(1 if nq >= 12 else 0, int(round(nq * 0.10)))
        n_rem = nq - n_ue
        n_c = max(2, int(round(nq * 0.20)))
        n_a = (n_rem - n_c) // 2 + ((n_rem - n_c) % 2)
        n_b = n_rem - n_c - n_a

        side = -1.0 if (event_idx % 2 == 0) else 1.0
        eta_a = float(side * rng.uniform(0.65, 1.25))
        eta_b = float(-side * rng.uniform(0.55, 1.20))
        phi_a = float(rng.uniform(-math.pi, math.pi))
        dphi_b = float(rng.uniform(0.52, 0.78))
        sign_rot = 1.0 if rng.uniform() < 0.5 else -1.0
        phi_b = float(wrap_delta_phi(phi_a + math.pi + sign_rot * dphi_b))
        # Place Jet C in the opposing transverse hemisphere azimuth (closer to Jet B in DeltaR!)
        # at intermediate angle DeltaPhi(A, C) in [1.45, 1.72] rad where global Thrust splits
        # can flip relative to pure R=0.4 (eta, phi) cone seeding.
        dphi_c = float(rng.uniform(1.18, 1.48))
        phi_c = float(wrap_delta_phi(phi_a - sign_rot * dphi_c))
        eta_c = float(np.clip(eta_b + rng.normal(0.0, 0.15), -2.2, 2.2))

        jet_pt = float(rng.uniform(240.0, 440.0)) if nq >= 30 else float(rng.uniform(140.0, 240.0))
        pt_a = _sample_fragmentation_pt(rng, n_a, jet_pt)
        pt_b = _sample_fragmentation_pt(rng, n_b, jet_pt * float(rng.uniform(0.95, 1.15)))
        pt_c = _sample_fragmentation_pt(rng, n_c, jet_pt * float(rng.uniform(0.45, 0.65)))

        eta_a_arr, phi_a_arr = _spread_prong(rng, eta_a, phi_a, n_a, pt_a, fsr_fraction=0.18)
        eta_b_arr, phi_b_arr = _spread_prong(rng, eta_b, phi_b, n_b, pt_b, fsr_fraction=0.18)
        eta_c_arr, phi_c_arr = _spread_prong(rng, eta_c, phi_c, n_c, pt_c, fsr_fraction=0.08)

        pt_ue = rng.uniform(0.5, 2.2, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)
        eta_ue = rng.uniform(-2.4, 2.4, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)
        phi_ue = rng.uniform(-math.pi, math.pi, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)

        pt_a, pt_b, pt_c = _balance_3jet_pt(pt_a, phi_a_arr, pt_b, phi_b_arr, pt_c, phi_c_arr, pt_ue, phi_ue)

        pt = np.concatenate([pt_a, pt_b, pt_c, pt_ue])
        eta = np.concatenate([eta_a_arr, eta_b_arr, eta_c_arr, eta_ue])
        phi = np.concatenate([phi_a_arr, phi_b_arr, phi_c_arr, phi_ue])
        mass = np.full(nq, PION_MASS_GEV, dtype=np.float64)
        is_ue = np.concatenate([np.zeros(n_a + n_b + n_c, dtype=bool), np.ones(n_ue, dtype=bool)])
        labels = _assign_thrust_hemisphere_labels(pt, phi)

        sort_idx = np.argsort(-pt, kind="mergesort")
        pt = pt[sort_idx]
        eta = eta[sort_idx]
        phi = phi[sort_idx]
        mass = mass[sort_idx]
        labels = labels[sort_idx]
        is_ue = is_ue[sort_idx]
        if labels[0] == 1:
            labels = 1 - labels

        ev = LHCEvent(
            event_id=f"sim_isr3j_{nq}q_{event_idx:03d}",
            source="sim_isr3j",
            nq=nq,
            pt=pt,
            eta=eta,
            phi=phi,
            mass=mass,
            truth_labels=labels,
            is_ue=is_ue,
            metadata={
                "seed": ev_seed,
                "topology": "isr_3jet",
                "n_jet_a": int(n_a),
                "n_jet_b": int(n_b),
                "n_jet_c": int(n_c),
                "n_ue": int(n_ue),
                "dphi_ac_rad": round(dphi_c, 4),
                "pt_min_gev": round(float(pt.min()), 4),
                "pt_max_gev": round(float(pt.max()), 4),
            },
        )
        ev.metadata["pt_imbalance_ratio"] = round(ev.pt_imbalance_ratio(), 5)
        return ev

    # Hard parton recoil geometry (back-to-back in phi with ISR smearing).
    eta_a = float(rng.uniform(-1.4, 1.4))
    eta_b = float(rng.uniform(-1.4, 1.4))
    phi_a = float(rng.uniform(-math.pi, math.pi))
    dphi_isr = float(rng.normal(0.0, 0.18))
    phi_b = float(wrap_delta_phi(phi_a + math.pi + dphi_isr))

    n_ue = max(1 if nq >= 12 else 0, int(round(nq * ue_fraction)))
    n_rem = nq - n_ue
    n_a = n_rem // 2 + (1 if (event_idx % 2 == 0 and n_rem % 2 == 1) else 0)
    n_b = n_rem - n_a

    # Realistic hard-scatter scale giving pT spanning ~[0.5, 200] GeV.
    jet_pt = float(rng.uniform(220.0, 460.0)) if nq >= 30 else float(rng.uniform(140.0, 260.0))
    pt_a = _sample_fragmentation_pt(rng, n_a, jet_pt)
    pt_b = _sample_fragmentation_pt(rng, n_b, jet_pt * float(rng.uniform(0.92, 1.08)))

    eta_a_arr, phi_a_arr = _spread_prong(rng, eta_a, phi_a, n_a, pt_a, fsr_fraction=fsr_fraction)
    eta_b_arr, phi_b_arr = _spread_prong(rng, eta_b, phi_b, n_b, pt_b, fsr_fraction=fsr_fraction)

    # Soft isotropic underlying event (pT in [0.5, 2.5] GeV).
    pt_ue = rng.uniform(0.5, 2.5, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)
    eta_ue = rng.uniform(-2.4, 2.4, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)
    phi_ue = rng.uniform(-math.pi, math.pi, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)

    lab_ue = np.empty(n_ue, dtype=np.uint8)
    for k in range(n_ue):
        dr_a = math.hypot(eta_ue[k] - eta_a, float(wrap_delta_phi(phi_ue[k] - phi_a)))
        dr_b = math.hypot(eta_ue[k] - eta_b, float(wrap_delta_phi(phi_ue[k] - phi_b)))
        lab_ue[k] = 0 if dr_a <= dr_b else 1

    pt = np.concatenate([pt_a, pt_b, pt_ue])
    eta = np.concatenate([eta_a_arr, eta_b_arr, eta_ue])
    phi = np.concatenate([phi_a_arr, phi_b_arr, phi_ue])
    mass = np.full(nq, PION_MASS_GEV, dtype=np.float64)
    labels = np.concatenate(
        [
            np.zeros(n_a, dtype=np.uint8),
            np.ones(n_b, dtype=np.uint8),
            lab_ue,
        ]
    )
    is_ue = np.concatenate(
        [
            np.zeros(n_a + n_b, dtype=bool),
            np.ones(n_ue, dtype=bool),
        ]
    )

    pt = _balance_dijet_pt(pt, phi, labels, max_imbalance=0.075)

    # Sort descending by pT for canonical LHC constituent ordering.
    sort_idx = np.argsort(-pt, kind="mergesort")
    pt = pt[sort_idx]
    eta = eta[sort_idx]
    phi = phi[sort_idx]
    mass = mass[sort_idx]
    labels = labels[sort_idx]
    is_ue = is_ue[sort_idx]

    # Ensure label 0 aligns with the leading-pT particle hemisphere.
    if labels[0] == 1:
        labels = 1 - labels

    ev = LHCEvent(
        event_id=f"sim_dijet_{nq}q_{event_idx:03d}",
        source="sim_dijet",
        nq=nq,
        pt=pt,
        eta=eta,
        phi=phi,
        mass=mass,
        truth_labels=labels,
        is_ue=is_ue,
        metadata={
            "seed": ev_seed,
            "topology": "clean_dijet",
            "jet_pt_target_gev": round(jet_pt, 2),
            "n_jet_a": int(n_a),
            "n_jet_b": int(n_b),
            "n_ue": int(n_ue),
            "dphi_isr_rad": round(dphi_isr, 4),
            "pt_min_gev": round(float(pt.min()), 4),
            "pt_max_gev": round(float(pt.max()), 4),
        },
    )
    ev.metadata["pt_imbalance_ratio"] = round(ev.pt_imbalance_ratio(), 5)
    return ev


def load_sim_dijet_bank(
    nq: int,
    n_events: int = 20,
    seed: int = 2026,
    topology: str = "clean_dijet",
) -> list[LHCEvent]:
    """Generate a deterministic bank of simulated dijet (or 3-jet ISR) + UE events."""
    return [
        generate_sim_dijet_event(nq=int(nq), event_idx=i, seed=int(seed), topology=topology)
        for i in range(int(n_events))
    ]


def _download_file(url: str, dest: Path, timeout_s: float = 180.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ThereminQ-LHC/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def _extract_jetnet_jet(
    p_feat: np.ndarray,
    j_feat: np.ndarray,
    max_take: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract active constituents from one JetNet jet row: (pt, eta, phi)."""
    # particle_features columns: [eta_rel, phi_rel, pt_rel, mask]
    # jet_features columns: [pt, eta, mass, num_particles]
    mask = p_feat[:, 3] > 0.5
    if not np.any(mask):
        return np.empty(0), np.empty(0), np.empty(0)
    eta_rel = p_feat[mask, 0].astype(np.float64)
    phi_rel = p_feat[mask, 1].astype(np.float64)
    pt_rel = np.maximum(p_feat[mask, 2].astype(np.float64), 1e-6)
    jet_pt = float(j_feat[0]) if float(j_feat[0]) > 1.0 else 1000.0
    jet_eta = float(j_feat[1])
    pt = pt_rel * jet_pt
    order = np.argsort(-pt)
    if max_take is not None:
        order = order[: int(max_take)]
    return pt[order], jet_eta + eta_rel[order], phi_rel[order]


def load_jetnet_dijet_bank(
    nq: int,
    n_events: int = 20,
    flavor: str = "t",
    data_dir: Path | str | None = None,
    download: bool = False,
    seed: int = 2026,
    topology: str = "clean_dijet",
) -> list[LHCEvent]:
    """Load real JetNet150/JetNet30 HDF5 jets paired into balanced dijet (or isr_3jet) events.

    Pass ``nq <= 0`` to load **all** valid constituents from JetNet150 jets with
    zero truncation and zero artificial UE padding (variable-length CSR cache).
    Caches extracted arrays as a compact ``.npz`` under ``data_dir/jetnet/``.
    """
    flv = flavor.strip().lower()
    if flv not in JETNET150_URLS:
        raise ValueError(f"Unsupported JetNet flavor '{flavor}'. Choose from {sorted(JETNET150_URLS)}.")
    topo = topology.strip().lower()
    if topo not in {"clean_dijet", "isr_3jet"}:
        raise ValueError(f"Unknown topology '{topology}'. Use 'clean_dijet' or 'isr_3jet'.")

    full_mode = int(nq) <= 0
    root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    jn_dir = root / "jetnet"
    use_150 = full_mode or (int(nq) > 56) or (jn_dir / f"{flv}150.hdf5").exists()
    topo_tag = "" if topo == "clean_dijet" else f"_{topo}"
    nq_tag = "full" if full_mode else f"{int(nq)}q"
    cache_path = jn_dir / f"jetnet_{flv}_{'150' if use_150 else '30'}{topo_tag}_{nq_tag}_{n_events}ev_s{seed}.npz"
    src_name = "jetnet_dijet" if topo == "clean_dijet" else "jetnet_isr3j"
    id_prefix = f"jetnet_{flv}" if topo == "clean_dijet" else f"jetnet_{flv}_isr3j"

    if cache_path.exists():
        npz = np.load(cache_path, allow_pickle=False)
        events: list[LHCEvent] = []
        if "offsets" in npz:
            offsets = np.asarray(npz["offsets"], dtype=np.int64)
            for i in range(int(npz["n_events"])):
                s, e = int(offsets[i]), int(offsets[i + 1])
                ev_nq = e - s
                events.append(
                    LHCEvent(
                        event_id=f"{id_prefix}_full_{ev_nq}q_{i:03d}",
                        source=src_name,
                        nq=ev_nq,
                        pt=npz["pt"][s:e],
                        eta=npz["eta"][s:e],
                        phi=npz["phi"][s:e],
                        mass=npz["mass"][s:e],
                        truth_labels=npz["truth_labels"][s:e],
                        is_ue=npz["is_ue"][s:e],
                        metadata={
                            "flavor": flv,
                            "topology": topo,
                            "full_event": True,
                            "dataset": "JetNet150" if bool(npz["is_150"]) else "JetNet30",
                            "cached": True,
                        },
                    )
                )
        else:
            for i in range(int(npz["n_events"])):
                events.append(
                    LHCEvent(
                        event_id=f"{id_prefix}_{int(nq)}q_{i:03d}",
                        source=src_name,
                        nq=int(nq),
                        pt=npz["pt"][i],
                        eta=npz["eta"][i],
                        phi=npz["phi"][i],
                        mass=npz["mass"][i],
                        truth_labels=npz["truth_labels"][i],
                        is_ue=npz["is_ue"][i],
                        metadata={
                            "flavor": flv,
                            "topology": topo,
                            "dataset": "JetNet150" if bool(npz["is_150"]) else "JetNet30",
                            "cached": True,
                        },
                    )
                )
        return events

    hdf5_name = f"{flv}150.hdf5" if use_150 else f"{flv}.hdf5"
    hdf5_path = jn_dir / hdf5_name
    if not hdf5_path.exists():
        if not download:
            raise FileNotFoundError(
                f"JetNet HDF5 file not found at {hdf5_path}. Pass download=True or --download-jetnet."
            )
        url = JETNET150_URLS[flv] if use_150 else JETNET30_URLS[flv]
        print(f"Downloading {hdf5_name} from Zenodo: {url}", flush=True)
        _download_file(url, hdf5_path)

    try:
        import h5py  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "h5py is required to read JetNet HDF5 files. Install with: pip install h5py"
        ) from exc

    rng = np.random.default_rng(seed)
    n_target_half = None if full_mode else (int(nq) // 2)
    n_other_half = None if full_mode else (int(nq) - int(n_target_half))

    with h5py.File(hdf5_path, "r") as hf:
        pf = hf["particle_features"]
        jf = hf["jet_features"]
        n_total = int(jf.shape[0])
        counts = np.asarray(jf[:, 3], dtype=np.float64)
        if full_mode:
            min_mult = 20
        else:
            min_mult = max(4, min(int(n_target_half), 120 if use_150 else 24))
        eligible = np.where(counts >= min_mult)[0]
        if eligible.size < 3 * n_events:
            eligible = np.arange(n_total)
        perm = rng.permutation(eligible)
        cursor = 0
        events = []

        for ev_idx in range(n_events):
            if topo == "isr_3jet":
                idx_a = int(perm[cursor % perm.size])
                idx_b = int(perm[(cursor + 1) % perm.size])
                idx_c = int(perm[(cursor + 2) % perm.size])
                cursor += 3

                if full_mode:
                    pt_a, eta_a_raw, phi_a_rel = _extract_jetnet_jet(pf[idx_a], jf[idx_a], None)
                    pt_b, eta_b_raw, phi_b_rel = _extract_jetnet_jet(pf[idx_b], jf[idx_b], None)
                    pt_c, eta_c_raw, phi_c_rel = _extract_jetnet_jet(pf[idx_c], jf[idx_c], None)
                else:
                    n_ue_tgt = max(1 if nq >= 12 else 0, int(round(nq * 0.08)))
                    n_c_tgt = max(2, int(round(nq * 0.16)))
                    n_a_tgt = int(round(nq * 0.40))
                    n_b_tgt = max(2, nq - n_a_tgt - n_c_tgt - n_ue_tgt)
                    pt_a, eta_a_raw, phi_a_rel = _extract_jetnet_jet(pf[idx_a], jf[idx_a], n_a_tgt)
                    pt_b, eta_b_raw, phi_b_rel = _extract_jetnet_jet(pf[idx_b], jf[idx_b], n_b_tgt)
                    pt_c, eta_c_raw, phi_c_rel = _extract_jetnet_jet(pf[idx_c], jf[idx_c], n_c_tgt)

                side = -1.0 if (ev_idx % 2 == 0) else 1.0
                eta_a0 = float(side * rng.uniform(0.65, 1.25))
                eta_b0 = float(-side * rng.uniform(0.55, 1.20))
                eta_c0 = float(np.clip(eta_b0 + rng.normal(0.0, 0.15), -2.2, 2.2))

                eta_a = np.clip(eta_a0 + (eta_a_raw - float(np.mean(eta_a_raw))), -2.5, 2.5) if eta_a_raw.size else eta_a_raw
                eta_b = np.clip(eta_b0 + (eta_b_raw - float(np.mean(eta_b_raw))), -2.5, 2.5) if eta_b_raw.size else eta_b_raw
                eta_c = np.clip(eta_c0 + (eta_c_raw - float(np.mean(eta_c_raw))), -2.5, 2.5) if eta_c_raw.size else eta_c_raw

                phi_a0 = float(rng.uniform(-math.pi, math.pi))
                dphi_b = float(rng.uniform(0.52, 0.78))
                sign_rot = 1.0 if rng.uniform() < 0.5 else -1.0
                phi_b0 = float(wrap_delta_phi(phi_a0 + math.pi + sign_rot * dphi_b))
                dphi_c = float(rng.uniform(1.18, 1.48))
                phi_c0 = float(wrap_delta_phi(phi_a0 - sign_rot * dphi_c))

                phi_a = np.asarray(wrap_delta_phi(phi_a0 + phi_a_rel), dtype=np.float64)
                phi_b = np.asarray(wrap_delta_phi(phi_b0 + phi_b_rel), dtype=np.float64)
                phi_c = np.asarray(wrap_delta_phi(phi_c0 + phi_c_rel), dtype=np.float64)

                sa = max(1e-6, float(pt_a.sum()))
                if pt_b.size:
                    pt_b = pt_b * (sa / max(1e-6, float(pt_b.sum())))
                if pt_c.size:
                    pt_c = pt_c * (0.50 * sa / max(1e-6, float(pt_c.sum())))

                n_have = int(pt_a.size + pt_b.size + pt_c.size)
                ev_nq = n_have if full_mode else int(nq)
                n_ue = 0 if full_mode else max(0, ev_nq - n_have)
                pt_ue = rng.uniform(0.5, 2.2, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)
                eta_ue = rng.uniform(-2.3, 2.3, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)
                phi_ue = rng.uniform(-math.pi, math.pi, size=n_ue) if n_ue > 0 else np.empty(0, dtype=np.float64)

                pt_a, pt_b, pt_c = _balance_3jet_pt(pt_a, phi_a, pt_b, phi_b, pt_c, phi_c, pt_ue, phi_ue)

                pt = np.concatenate([pt_a, pt_b, pt_c, pt_ue])[:ev_nq]
                eta = np.concatenate([eta_a, eta_b, eta_c, eta_ue])[:ev_nq]
                phi = np.concatenate([phi_a, phi_b, phi_c, phi_ue])[:ev_nq]
                is_ue = np.concatenate([np.zeros(n_have, dtype=bool), np.ones(n_ue, dtype=bool)])[:ev_nq]
                labels = _assign_thrust_hemisphere_labels(pt, phi)
                pt = np.maximum(pt, 0.5)
                mass = np.full(ev_nq, PION_MASS_GEV, dtype=np.float64)
                order = np.argsort(-pt, kind="mergesort")
                pt, eta, phi, labels, is_ue = pt[order], eta[order], phi[order], labels[order], is_ue[order]
                if labels[0] == 1:
                    labels = 1 - labels
                ev_id = f"{id_prefix}_full_{ev_nq}q_{ev_idx:03d}" if full_mode else f"{id_prefix}_{ev_nq}q_{ev_idx:03d}"
                ev = LHCEvent(
                    event_id=ev_id,
                    source=src_name,
                    nq=ev_nq,
                    pt=pt,
                    eta=eta,
                    phi=phi,
                    mass=mass,
                    truth_labels=labels,
                    is_ue=is_ue,
                    metadata={
                        "flavor": flv,
                        "topology": topo,
                        "full_event": full_mode,
                        "dataset": "JetNet150" if use_150 else "JetNet30",
                        "jet_idx_a": idx_a,
                        "jet_idx_b": idx_b,
                        "jet_idx_c": idx_c,
                        "n_ue_fill": int(n_ue),
                        "pt_min_gev": round(float(pt.min()), 4),
                        "pt_max_gev": round(float(pt.max()), 4),
                    },
                )
                ev.metadata["pt_imbalance_ratio"] = round(ev.pt_imbalance_ratio(), 5)
                events.append(ev)
                continue

            idx_a = int(perm[cursor % perm.size])
            idx_b = int(perm[(cursor + 1) % perm.size])
            cursor += 2
            pt_a, eta_a, phi_a_rel = _extract_jetnet_jet(pf[idx_a], jf[idx_a], n_target_half)
            pt_b, eta_b, phi_b_rel = _extract_jetnet_jet(pf[idx_b], jf[idx_b], n_other_half)

            phi_a0 = float(rng.uniform(-math.pi, math.pi))
            dphi_isr = float(rng.normal(0.0, 0.14))
            phi_b0 = float(wrap_delta_phi(phi_a0 + math.pi + dphi_isr))
            phi_a = np.asarray(wrap_delta_phi(phi_a0 + phi_a_rel), dtype=np.float64)
            phi_b = np.asarray(wrap_delta_phi(phi_b0 + phi_b_rel), dtype=np.float64)

            sa = float(pt_a.sum())
            sb = float(pt_b.sum())
            if sa > 0.0 and sb > 0.0:
                pt_b = pt_b * (sa / sb) * float(rng.uniform(0.95, 1.05))

            n_have = int(pt_a.size + pt_b.size)
            ev_nq = n_have if full_mode else int(nq)
            n_ue = 0 if full_mode else max(0, ev_nq - n_have)
            if n_ue > 0:
                pt_ue = rng.uniform(0.5, 2.2, size=n_ue)
                eta_ue = rng.uniform(-2.3, 2.3, size=n_ue)
                phi_ue = rng.uniform(-math.pi, math.pi, size=n_ue)
                ea_mean = float(np.mean(eta_a)) if eta_a.size else 0.0
                eb_mean = float(np.mean(eta_b)) if eta_b.size else 0.0
                lab_ue = np.array(
                    [
                        0
                        if math.hypot(eta_ue[k] - ea_mean, float(wrap_delta_phi(phi_ue[k] - phi_a0)))
                        <= math.hypot(eta_ue[k] - eb_mean, float(wrap_delta_phi(phi_ue[k] - phi_b0)))
                        else 1
                        for k in range(n_ue)
                    ],
                    dtype=np.uint8,
                )
            else:
                pt_ue = np.empty(0, dtype=np.float64)
                eta_ue = np.empty(0, dtype=np.float64)
                phi_ue = np.empty(0, dtype=np.float64)
                lab_ue = np.empty(0, dtype=np.uint8)

            pt = np.concatenate([pt_a, pt_b, pt_ue])[:ev_nq]
            eta = np.concatenate([eta_a, eta_b, eta_ue])[:ev_nq]
            phi = np.concatenate([phi_a, phi_b, phi_ue])[:ev_nq]
            labels = np.concatenate(
                [
                    np.zeros(pt_a.size, dtype=np.uint8),
                    np.ones(pt_b.size, dtype=np.uint8),
                    lab_ue,
                ]
            )[:ev_nq]
            is_ue = np.concatenate(
                [
                    np.zeros(pt_a.size + pt_b.size, dtype=bool),
                    np.ones(n_ue, dtype=bool),
                ]
            )[:ev_nq]

            pt = np.maximum(pt, 0.5)
            pt = _balance_dijet_pt(pt, phi, labels, max_imbalance=0.08)
            mass = np.full(ev_nq, PION_MASS_GEV, dtype=np.float64)
            order = np.argsort(-pt, kind="mergesort")
            pt = pt[order]
            eta = eta[order]
            phi = phi[order]
            labels = labels[order]
            is_ue = is_ue[order]
            if labels[0] == 1:
                labels = 1 - labels

            ev_id = f"{id_prefix}_full_{ev_nq}q_{ev_idx:03d}" if full_mode else f"{id_prefix}_{ev_nq}q_{ev_idx:03d}"
            ev = LHCEvent(
                event_id=ev_id,
                source=src_name,
                nq=ev_nq,
                pt=pt,
                eta=eta,
                phi=phi,
                mass=mass,
                truth_labels=labels,
                is_ue=is_ue,
                metadata={
                    "flavor": flv,
                    "topology": topo,
                    "full_event": full_mode,
                    "dataset": "JetNet150" if use_150 else "JetNet30",
                    "jet_idx_a": idx_a,
                    "jet_idx_b": idx_b,
                    "n_ue_fill": int(n_ue),
                    "pt_min_gev": round(float(pt.min()), 4),
                    "pt_max_gev": round(float(pt.max()), 4),
                },
            )
            ev.metadata["pt_imbalance_ratio"] = round(ev.pt_imbalance_ratio(), 5)
            events.append(ev)

    jn_dir.mkdir(parents=True, exist_ok=True)
    if full_mode:
        offsets = np.zeros(len(events) + 1, dtype=np.int64)
        for i, ev in enumerate(events):
            offsets[i + 1] = offsets[i] + ev.nq
        np.savez_compressed(
            cache_path,
            n_events=np.int64(len(events)),
            is_150=np.bool_(use_150),
            offsets=offsets,
            pt=np.concatenate([e.pt for e in events]),
            eta=np.concatenate([e.eta for e in events]),
            phi=np.concatenate([e.phi for e in events]),
            mass=np.concatenate([e.mass for e in events]),
            truth_labels=np.concatenate([e.truth_labels for e in events]),
            is_ue=np.concatenate([e.is_ue for e in events]),
        )
    else:
        np.savez_compressed(
            cache_path,
            n_events=np.int64(len(events)),
            is_150=np.bool_(use_150),
            pt=np.stack([e.pt for e in events], axis=0),
            eta=np.stack([e.eta for e in events], axis=0),
            phi=np.stack([e.phi for e in events], axis=0),
            mass=np.stack([e.mass for e in events], axis=0),
            truth_labels=np.stack([e.truth_labels for e in events], axis=0),
            is_ue=np.stack([e.is_ue for e in events], axis=0),
        )
    return events


def load_cms_opendata_bank(
    cms_path: Path | str,
    nq: int,
    n_events: int = 20,
    pt_min_gev: float = 0.5,
) -> list[LHCEvent]:
    """Load CMS Run 2 Open Data per-particle (event_id, pt, eta, phi, mass) tables.

    Pass ``nq <= 0`` to keep **all** constituents with ``pt >= pt_min_gev``
    (minimum 6 particles per event) without truncation.
    """
    path = Path(cms_path)
    if not path.exists():
        raise FileNotFoundError(f"CMS Open Data file not found: {path}")
    suf = path.suffix.lower()
    full_mode = int(nq) <= 0
    min_req = 6 if full_mode else int(nq)

    grouped: dict[str, list[tuple[float, float, float, float]]] = {}
    if suf == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        for row in raw:
            ev_id = str(row.get("event_id", "0"))
            pt = float(row["pt"])
            if pt < pt_min_gev:
                continue
            grouped.setdefault(ev_id, []).append(
                (pt, float(row["eta"]), float(row["phi"]), float(row.get("mass", PION_MASS_GEV)))
            )
    elif suf in {".csv", ".parquet"}:
        import pandas as pd  # noqa: PLC0415

        df = pd.read_csv(path) if suf == ".csv" else pd.read_parquet(path)
        for ev_id, sub in df.groupby("event_id"):
            sub = sub[sub["pt"] >= pt_min_gev].sort_values("pt", ascending=False)
            if len(sub) < min_req:
                continue
            top = sub if full_mode else sub.iloc[: int(nq)]
            m_col = top["mass"].to_numpy(dtype=np.float64) if "mass" in top.columns else np.full(len(top), PION_MASS_GEV)
            grouped[str(ev_id)] = [
                (float(p), float(e), float(ph), float(m))
                for p, e, ph, m in zip(top["pt"], top["eta"], top["phi"], m_col)
            ]
    elif suf == ".npz":
        npz = np.load(path, allow_pickle=False)
        n_avail = int(npz["pt"].shape[0])
        out: list[LHCEvent] = []
        for i in range(min(n_events, n_avail)):
            pt = np.asarray(npz["pt"][i], dtype=np.float64)
            eta = np.asarray(npz["eta"][i], dtype=np.float64)
            phi = np.asarray(npz["phi"][i], dtype=np.float64)
            mass = (
                np.asarray(npz["mass"][i], dtype=np.float64)
                if "mass" in npz
                else np.full_like(pt, PION_MASS_GEV)
            )
            valid = pt >= pt_min_gev
            if int(valid.sum()) < min_req:
                continue
            order = np.argsort(-pt[valid])
            if not full_mode:
                order = order[: int(nq)]
            ev_nq = int(order.size)
            ev_id = f"cms_full_{ev_nq}q_{i:03d}" if full_mode else f"cms_{ev_nq}q_{i:03d}"
            out.append(
                LHCEvent(
                    event_id=ev_id,
                    source="cms_opendata",
                    nq=ev_nq,
                    pt=pt[valid][order],
                    eta=eta[valid][order],
                    phi=phi[valid][order],
                    mass=mass[valid][order],
                    metadata={"file": path.name, "full_event": full_mode},
                )
            )
        if not out:
            raise ValueError(f"No events with >= {min_req} particles (pT >= {pt_min_gev} GeV) in {path}.")
        return out
    elif suf == ".root":
        try:
            import uproot  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "uproot is required for CMS NanoAOD .root files. Install with: pip install uproot awkward"
            ) from exc
        with uproot.open(path) as rf:
            tree = rf["Events"]
            branch = "PFCands" if any(k.startswith("PFCands_pt") for k in tree.keys()) else "GenPart"
            pts = tree[f"{branch}_pt"].array(library="np")
            etas = tree[f"{branch}_eta"].array(library="np")
            phis = tree[f"{branch}_phi"].array(library="np")
            m_key = f"{branch}_mass"
            masses = tree[m_key].array(library="np") if m_key in tree.keys() else None
            out = []
            for i in range(len(pts)):
                if len(out) >= n_events:
                    break
                p = np.asarray(pts[i], dtype=np.float64)
                e = np.asarray(etas[i], dtype=np.float64)
                ph = np.asarray(phis[i], dtype=np.float64)
                m = np.asarray(masses[i], dtype=np.float64) if masses is not None else np.full_like(p, PION_MASS_GEV)
                valid = p >= pt_min_gev
                if int(valid.sum()) < min_req:
                    continue
                order = np.argsort(-p[valid])
                if not full_mode:
                    order = order[: int(nq)]
                ev_nq = int(order.size)
                ev_id = f"cms_nanoaod_full_{ev_nq}q_{i:03d}" if full_mode else f"cms_nanoaod_{ev_nq}q_{i:03d}"
                out.append(
                    LHCEvent(
                        event_id=ev_id,
                        source="cms_opendata",
                        nq=ev_nq,
                        pt=p[valid][order],
                        eta=e[valid][order],
                        phi=ph[valid][order],
                        mass=m[valid][order],
                        metadata={"file": path.name, "branch": branch, "full_event": full_mode},
                    )
                )
            if not out:
                raise ValueError(f"No NanoAOD events with >= {min_req} constituents found in {path}.")
            return out
    else:
        raise ValueError(f"Unsupported CMS Open Data format: {path.suffix}")

    events: list[LHCEvent] = []
    for ev_id, rows in grouped.items():
        if len(rows) < min_req:
            continue
        rows.sort(key=lambda t: -t[0])
        top = rows if full_mode else rows[: int(nq)]
        ev_nq = len(top)
        eid = f"cms_{ev_id}_full_{ev_nq}q" if full_mode else f"cms_{ev_id}_{ev_nq}q"
        events.append(
            LHCEvent(
                event_id=eid,
                source="cms_opendata",
                nq=ev_nq,
                pt=np.array([r[0] for r in top], dtype=np.float64),
                eta=np.array([r[1] for r in top], dtype=np.float64),
                phi=np.array([r[2] for r in top], dtype=np.float64),
                mass=np.array([r[3] for r in top], dtype=np.float64),
                metadata={"file": path.name, "full_event": full_mode},
            )
        )
        if len(events) >= n_events:
            break
    if not events:
        raise ValueError(f"No events with >= {min_req} particles found in {path}.")
    return events


def load_lhc_event_bank(
    nq: int,
    n_events: int = 20,
    source: str = "auto",
    data_dir: Path | str | None = None,
    download: bool = False,
    jetnet_flavor: str = "t",
    cms_path: Path | str | None = None,
    seed: int = 2026,
    topology: str = "clean_dijet",
) -> list[LHCEvent]:
    """Unified LHC event bank loader with graceful, logged fallback."""
    src = source.strip().lower()
    if src == "sim_dijet":
        return load_sim_dijet_bank(nq=nq, n_events=n_events, seed=seed, topology=topology)
    if src == "cms":
        if cms_path is None:
            raise ValueError("source='cms' requires cms_path / --cms-path.")
        return load_cms_opendata_bank(cms_path=cms_path, nq=nq, n_events=n_events)
    if src == "jetnet":
        return load_jetnet_dijet_bank(
            nq=nq,
            n_events=n_events,
            flavor=jetnet_flavor,
            data_dir=data_dir,
            download=download,
            seed=seed,
            topology=topology,
        )
    if src != "auto":
        raise ValueError(f"Unknown data source '{source}'. Expected auto, jetnet, sim_dijet, or cms.")

    if cms_path is not None and Path(cms_path).exists():
        print(f"[events] Loading CMS Open Data from {cms_path} (nq={nq}, n={n_events})", flush=True)
        return load_cms_opendata_bank(cms_path=cms_path, nq=nq, n_events=n_events)
    try:
        evs = load_jetnet_dijet_bank(
            nq=nq,
            n_events=n_events,
            flavor=jetnet_flavor,
            data_dir=data_dir,
            download=download,
            seed=seed,
            topology=topology,
        )
        print(f"[events] Loaded JetNet ({jetnet_flavor}, {topology}) bank (nq={nq}, n={len(evs)})", flush=True)
        return evs
    except Exception as exc:
        print(
            f"[events] JetNet unavailable ({exc}); falling back to realistic sim_dijet "
            f"({topology}, nq={nq}, n={n_events}).",
            flush=True,
        )
        return load_sim_dijet_bank(nq=nq, n_events=n_events, seed=seed, topology=topology)
