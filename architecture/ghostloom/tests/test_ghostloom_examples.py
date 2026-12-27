"""Automated verification suite for architecture/ghostloom/."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path

_ARCH_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _ARCH_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _load_example(filename: str, mod_name: str):
    path = _ARCH_DIR / "examples" / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class TestGhostLoomStructure(unittest.TestCase):
    def test_python_files_are_ascii_only(self) -> None:
        py_files = sorted(_ARCH_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)
        for p in py_files:
            raw = p.read_bytes()
            try:
                raw.decode("ascii")
            except UnicodeDecodeError as exc:
                self.fail(f"Non-ASCII byte in {p}: {exc}")

    def test_pre_import_isolation_no_pyqrack(self) -> None:
        import architecture.ghostloom  # noqa: F401
        import architecture.ghostloom.common  # noqa: F401

        _load_example("01_original_replica_ghost_loom.py", "_test_gl_01")
        _load_example("02_gauge_fixed_mean_field_loom.py", "_test_gl_02")
        _load_example("03_hybrid_qrackbridge_collaboration.py", "_test_gl_03")
        _load_example("04_ace_and_ghostloom_collaboration.py", "_test_gl_04")
        _load_example("05_unified_architecture_selector.py", "_test_gl_05")
        self.assertNotIn("pyqrack", sys.modules)

    def test_bundled_pdf_reports_checksums(self) -> None:
        docs = _ARCH_DIR / "docs"
        p1 = docs / "The_Original_Ghost_Loom_Architecture_(arXiv_Preprint).pdf"
        p2 = docs / "Gauge-Fixed_Mean-Field_Ghost_Loom_and_Heavy-Edge_QrackBridge_Report.pdf"
        self.assertTrue(p1.is_file())
        self.assertTrue(p2.is_file())
        self.assertEqual(
            _sha256(p1),
            "737ba9e2f598fae5e977ecb7fda8d85d744a094bda21ef801170de6f10be70e4",
        )
        self.assertEqual(
            _sha256(p2),
            "6b024d1e9deb5d8552fca4f621024bc539173fe914b468db9b53a58b3cab52a0",
        )

    def test_colab_notebook_valid_json(self) -> None:
        nb_path = _ARCH_DIR / "ghostloom_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 7)


class TestExample01ReplicaGhostLoom(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ex = _load_example("01_original_replica_ghost_loom.py", "_test_ex01")
        cls.res = cls.ex.run_all(backend="python")

    def test_local_unitarity_cz2(self) -> None:
        lu = self.res["local_unitarity_cz2"]
        self.assertAlmostEqual(lu["ghost"], 1.0, places=12)
        self.assertAlmostEqual(lu["mean"], -1.0, places=12)
        self.assertAlmostEqual(lu["cut"], 1.0, places=12)

    def test_haar_plateau_beats_mean_and_cut(self) -> None:
        rows = self.res["haar_fidelity_plateau"]
        deep = [r for r in rows if r["depth"] in (6, 8)]
        self.assertEqual(len(deep), 2)
        for r in deep:
            self.assertGreater(r["fc_ghost"], r["fc_mean"])
            self.assertGreater(r["fc_ghost"], r["fc_cut"])

    def test_ghost_band_bell_and_numa_horizon(self) -> None:
        gb = self.res["ghost_band_bell"]["ghost"]
        self.assertGreater(gb["ghost_band_bell_fidelity"], 0.999999)
        horizon = {r["hops"]: r for r in self.res["quantum_numa_horizon"]}
        self.assertAlmostEqual(horizon[1]["ghost_best_sim_bell"], 1.0, places=9)
        self.assertAlmostEqual(horizon[2]["ghost_best_sim_bell"], 1.0, places=9)
        self.assertIn("chip_1", horizon[2]["ghost_holder_chips"])
        self.assertAlmostEqual(horizon[3]["ghost_best_sim_bell"], 0.25, places=9)
        self.assertEqual(horizon[3]["ghost_holder_chips"], [])


class TestExample02GaugeFixedMeanField(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ex = _load_example("02_gauge_fixed_mean_field_loom.py", "_test_ex02")
        cls.res = cls.ex.run_all(backend="python")

    def test_z2_annihilation_and_anchor_isomorphism(self) -> None:
        self.assertLess(self.res["z2_annihilation_max_abs_z"], 1e-10)
        self.assertAlmostEqual(self.res["anchor_iso_diff"], 0.0, places=12)
        self.assertGreater(self.res["sweeps"][0]["first_layer_max_abs_m"], 1e-3)

    def test_kl_beats_sequential_weight(self) -> None:
        ps = self.res["partition_stats"]
        self.assertGreater(ps["kl_intra_weight"], ps["seq_intra_weight"])

    def test_gates_b_and_d_pass(self) -> None:
        g = self.res["gates"]
        self.assertTrue(g["gate_a_bounded"])
        self.assertTrue(g["gate_b_pass"])
        self.assertLess(g["gate_b_max_neg_r_eff"], 0.0)
        self.assertTrue(g["gate_d_pass"])
        self.assertGreater(g["gate_d_mean_loom_lift"], 0.0)
        self.assertGreater(g["gate_d_mean_kl_vs_seq"], 0.0)


class TestExample03HybridQrackBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ex = _load_example("03_hybrid_qrackbridge_collaboration.py", "_test_ex03")
        cls.res = cls.ex.run_all(backend="python")

    def test_1bond_rzz_equivalence(self) -> None:
        rzz = self.res["rzz_1bond_check"]
        self.assertLess(rzz["max_amplitude_diff_after_global_phase"], 1e-12)
        self.assertAlmostEqual(rzz["state_overlap"], 1.0, places=12)

    def test_full_bridge_matches_exact_k1_and_heavy_bridge_roi(self) -> None:
        for name in ("uniform_dense_k8", "modular_heavy_bridge_k8"):
            info = self.res["mode3_roi"][name]
            full_row = info["sweep"][-1]
            self.assertAlmostEqual(full_row["gap_to_k1"], 0.0, places=9)

        mod_info = self.res["mode3_roi"]["modular_heavy_bridge_k8"]["sweep"]
        b0 = next(r for r in mod_info if r["bridge_edges_B"] == 0)
        b2 = next(r for r in mod_info if r["bridge_edges_B"] == 2)
        self.assertGreater(b2["r_fac"], b0["r_fac"])
        self.assertLess(abs(b2["gap_to_k1"]), 0.5 * abs(b0["gap_to_k1"]))

    def test_depth_vs_bond_crossover(self) -> None:
        rows = {r["depth"]: r for r in self.res["depth_vs_bond_crossover"]}
        # At shallow depth b=1 should be near exact / beat or match Ghost Loom
        self.assertGreaterEqual(rows[2]["fc_bridge_b1"], rows[2]["fc_ghost"] - 1e-6)
        # At deeper depth b=3 (untruncated on 3Q|3Q? 2^3=8 full rank) equals 1.0
        self.assertAlmostEqual(rows[10]["fc_bridge_b3"], 1.0, places=9)


class TestExample04AceAndGhostLoom(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ex = _load_example("04_ace_and_ghostloom_collaboration.py", "_test_ex04")
        cls.res = cls.ex.run_all(backend="python")

    def test_r3_lattice_and_tiling_exact_conservation(self) -> None:
        lat = self.res["r3_lattice_and_tiling"]
        self.assertEqual(lat["r3"]["couplers"], 994)
        self.assertEqual(lat["r3"]["physical"], 2034)
        self.assertTrue(lat["r3t"]["exact_match_r3"])
        self.assertTrue(lat["r3x2t"]["exact_match_r3x2"])
        self.assertEqual(lat["r3x2t"]["total_couplers"], 1998)

    def test_ace_memory_halving_and_stack_savings(self) -> None:
        mp = self.res["ace_memory_planner"]
        self.assertAlmostEqual(mp["ancilla_sv_ratio"], 2.0, places=9)
        self.assertGreater(mp["stack_memory_reduction_pct"], 50.0)

    def test_quadratic_cut_load_law_and_seam_share(self) -> None:
        cl = self.res["cut_load_law"]
        self.assertLess(cl["rms_ln_f"], 0.20)
        self.assertGreater(cl["r3t_w27_seam_share"], 0.90)


class TestExample05ArchitectureSelector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ex = _load_example("05_unified_architecture_selector.py", "_test_ex05")

    def test_matrix_routing(self) -> None:
        rows = self.ex.run_matrix()
        self.assertEqual(len(rows), 6)
        by_name = {r["name"]: r for r in rows}
        self.assertIn("Replica Ghost Loom", by_name["Nighthawk r3x2t Full (1,040Q, 8-tile)"]["stack"])
        self.assertIn("Gauge-Fixed Mean-Field Ghost Loom", by_name["LR-QAOA Dense K_93 (Helios-1 Anchor)"]["stack"])
        self.assertIn("Hybrid Heavy-Edge QrackBridge", by_name["Modular Heavy-Bridge Optimization (56Q)"]["stack"])
        self.assertIn("Localized QrackBridge", by_name["Shor [[9,1,3]] Multi-Round QEC Unit (16Q)"]["stack"])
        for r in rows:
            self.assertTrue(r["cli"].startswith("python3 "))


if __name__ == "__main__":
    unittest.main()
