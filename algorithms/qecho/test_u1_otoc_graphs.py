"""Automated tests for U(1) OTOC CLI outputs, log parsing, and generated graph suite."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import u1_otoc_graph as ug

QRACK_SCRIPT = HERE / "u1_otoc_qrack.py"
GRAPH_SCRIPT = HERE / "u1_otoc_graph.py"


def _assert_valid_png(test_case: unittest.TestCase, path: Path, min_bytes: int = 30_000, min_w: int = 1500, min_h: int = 750) -> None:
    test_case.assertTrue(path.exists(), f"Missing PNG: {path}")
    size = path.stat().st_size
    test_case.assertGreater(size, min_bytes, f"PNG too small ({size} B): {path}")
    with Image.open(path) as img:
        w, h = img.size
        test_case.assertGreaterEqual(w, min_w, f"PNG width {w} < {min_w} for {path}")
        test_case.assertGreaterEqual(h, min_h, f"PNG height {h} < {min_h} for {path}")
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    test_case.assertTrue(np.isfinite(arr).all(), f"Non-finite pixel values in {path}")
    test_case.assertGreater(float(arr.std()), 0.04, f"Nearly uniform/blank image {path}")
    non_white = float(np.mean(np.min(arr, axis=2) < 0.96))
    test_case.assertGreater(non_white, 0.04, f"Sparse non-white pixels ({non_white:.3f}) in {path}")


class TestU1OtocGraphs(unittest.TestCase):
    def test_cli_json_outputs_and_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            th_json = td_p / "theory.jsonl"
            run_json = td_p / "run.jsonl"
            dec_json = td_p / "decomp.jsonl"
            mit_json = td_p / "mitigate.jsonl"

            subprocess.run(
                [sys.executable, str(QRACK_SCRIPT), "theory", "--qubits", "10", "--step", "1", "--out", str(th_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--k",
                    "2",
                    "--engine",
                    "sector",
                    "--charges",
                    "1",
                    "4",
                    "6",
                    "--out",
                    str(run_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "decomp",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--q",
                    "6",
                    "--masks",
                    "8",
                    "--out",
                    str(dec_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "mitigate",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--shots",
                    "120",
                    "--leakage",
                    "0.06",
                    "--out",
                    str(mit_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            gen = ug.render_all(
                [th_json, run_json, dec_json, mit_json],
                out_summary=td_p / "summary.png",
                save_dir=td_p / "plots",
                figs="1,5",
                csv_out=td_p / "summary.csv",
            )
            for key in ("summary", "fig01", "fig05", "csv"):
                self.assertIn(key, gen)
            _assert_valid_png(self, gen["summary"])
            _assert_valid_png(self, gen["fig01"])
            _assert_valid_png(self, gen["fig05"])
            self.assertTrue(gen["csv"].exists() and gen["csv"].stat().st_size > 100)

    def test_cli_stdout_log_parsing_and_graphs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            th_json = td_p / "th.jsonl"
            run_json = td_p / "run.jsonl"
            dec_json = td_p / "dec.jsonl"
            mit_json = td_p / "mit.jsonl"

            p_th = subprocess.run(
                [sys.executable, str(QRACK_SCRIPT), "theory", "--qubits", "10", "--step", "1", "--out", str(th_json)],
                check=True,
                capture_output=True,
                text=True,
            )
            p_run = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "run",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--k",
                    "2",
                    "--engine",
                    "sector",
                    "--charges",
                    "0",
                    "1",
                    "4",
                    "7",
                    "--out",
                    str(run_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            p_dec = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "decomp",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--q",
                    "6",
                    "--masks",
                    "8",
                    "--out",
                    str(dec_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            p_mit = subprocess.run(
                [
                    sys.executable,
                    str(QRACK_SCRIPT),
                    "mitigate",
                    "--qubits",
                    "8",
                    "--depth",
                    "4",
                    "--shots",
                    "120",
                    "--leakage",
                    "0.06",
                    "--out",
                    str(mit_json),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            combined_stdout = "\n".join([p_th.stdout, p_run.stdout, p_dec.stdout, p_mit.stdout])
            parsed = ug.parse_cli_stdout_log(combined_stdout)
            json_secs = ug.load_inputs([th_json, run_json, dec_json, mit_json])

            # Check numeric consistency (< 1e-4) between captured stdout and JSONL records
            self.assertEqual(len(parsed["theory_scan"]), len(json_secs["theory_scan"]))
            th_by_q = {r["q"]: r for r in json_secs["theory_scan"]}
            for row in parsed["theory_scan"]:
                ref = th_by_q[row["q"]]
                self.assertAlmostEqual(row["c4"], ref["c4"], delta=1e-4)
                self.assertAlmostEqual(row["c4_diag"], ref["c4_diag"], delta=1e-4)

            self.assertEqual(len(parsed["run_scan"]), len(json_secs["run_scan"]))
            run_by_q = {r["q"]: r for r in json_secs["run_scan"]}
            for row in parsed["run_scan"]:
                self.assertAlmostEqual(row["val"], run_by_q[row["q"]]["val"], delta=1e-4)

            self.assertEqual(len(parsed["decomp_single"]), 1)
            dec_ref = json_secs["decomp_single"][0]
            self.assertAlmostEqual(parsed["decomp_single"][0]["c4"], dec_ref["c4"], delta=1e-4)
            self.assertAlmostEqual(parsed["decomp_single"][0]["c4_diag_mc"], dec_ref["c4_diag_mc"], delta=1e-4)

            self.assertEqual(len(parsed["mitigate_scan"]), len(json_secs["mitigate_scan"]))
            mit_by_q = {r["q"]: r for r in json_secs["mitigate_scan"]}
            for row in parsed["mitigate_scan"]:
                ref = mit_by_q[row["q"]]
                self.assertAlmostEqual(row["c4_exact"], ref["c4_exact"], delta=1e-4)
                self.assertAlmostEqual(row["ps_raw"], ref["ps_raw"], delta=1e-4)
                self.assertAlmostEqual(row["mitigated"], ref["mitigated"], delta=1e-4)

            # Render directly from captured .log file
            log_file = td_p / "captured_cli.log"
            log_file.write_text(combined_stdout, encoding="utf-8")
            gen = ug.render_all([log_file], out_summary=td_p / "log_summary.png", save_dir=td_p / "log_plots", figs="1,5")
            _assert_valid_png(self, gen["summary"])
            _assert_valid_png(self, gen["fig01"])
            _assert_valid_png(self, gen["fig05"])

    def test_repository_generated_plots_integrity(self) -> None:
        expected_pngs = [
            HERE / "u1_otoc_trapped_ion_summary.png",
            HERE / "plots" / "01_u1_theory_sector_decomposition.png",
            HERE / "plots" / "02_zenodo_n34_n64_validation.png",
            HERE / "plots" / "03_pyqrack_3d_otoc_landscape.png",
            HERE / "plots" / "04_pyqrack_engine_feasibility_scaling.png",
            HERE / "plots" / "05_z4_coherence_and_helios_mitigation.png",
            HERE / "plots" / "06_trapped_ion_rrg_and_lightcone.png",
            HERE / "plots" / "07_nighthawk_patches_bridge_ghost_loom.png",
        ]
        for png in expected_pngs:
            _assert_valid_png(self, png, min_bytes=30_000, min_w=1500, min_h=750)

        csv_path = HERE / "data" / "u1_otoc_summary.csv"
        self.assertTrue(csv_path.exists(), f"Missing summary CSV: {csv_path}")
        with csv_path.open("r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertGreater(len(rows), 100)
        self.assertTrue(
            {"category", "topology", "N", "t", "q", "engine", "metric", "value"}.issubset(rows[0].keys())
        )
        cats = {r["category"] for r in rows}
        self.assertIn("nighthawk_seam_engines", cats)
        self.assertIn("nighthawk61_otoc", cats)

    def test_nighthawk_ace_bridge_and_ghost_loom_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            runs = [
                (
                    td_p / "nd_loom.jsonl",
                    [
                        "--topology", "nighthawk_dual",
                        "--qubits", "8",
                        "--depth", "4",
                        "--l-couplers", "2",
                        "--otoc-dist", "2",
                        "--charges", "0", "1", "4", "7",
                        "--engine", "loom",
                        "--loom", "ghost",
                        "--loom-chips", "2",
                        "--ghost-hops", "1",
                    ],
                ),
                (
                    td_p / "nd_ace.jsonl",
                    [
                        "--topology", "nighthawk_dual",
                        "--qubits", "8",
                        "--depth", "4",
                        "--l-couplers", "2",
                        "--otoc-dist", "2",
                        "--charges", "0", "1", "4", "7",
                        "--engine", "ace",
                        "--ace-max-width", "6",
                        "--ace-layout", "anneal",
                    ],
                ),
                (
                    td_p / "nd_bridge.jsonl",
                    [
                        "--topology", "nighthawk_dual",
                        "--qubits", "8",
                        "--depth", "4",
                        "--l-couplers", "2",
                        "--otoc-dist", "2",
                        "--charges", "0", "1", "4", "7",
                        "--engine", "bridge",
                        "--bonds", "2",
                        "--bridge-rzz", "cp1",
                        "--bridge-order", "bfs",
                    ],
                ),
                (
                    td_p / "nh61_sec.jsonl",
                    [
                        "--topology", "nighthawk61",
                        "--qubits", "61",
                        "--depth", "6",
                        "--otoc-dist", "3",
                        "--charges", "0", "1", "60",
                        "--engine", "sector",
                    ],
                ),
            ]
            stdouts: List[str] = []
            json_paths: List[Path] = []
            for out_p, extra_args in runs:
                proc = subprocess.run(
                    [sys.executable, str(QRACK_SCRIPT), "run", *extra_args, "--out", str(out_p)],
                    cwd=str(REPO_ROOT),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                stdouts.append(proc.stdout)
                json_paths.append(out_p)

            parsed = ug.parse_cli_stdout_log("\n".join(stdouts))
            json_secs = ug.load_inputs(json_paths)
            self.assertEqual(len(parsed["run_scan"]), 15)
            self.assertEqual(len(json_secs["run_scan"]), 15)

            json_by_key = {(r["topology"], r["engine"], int(r["q"])): r for r in json_secs["run_scan"]}
            topos_seen = set()
            engines_seen = set()
            for row in parsed["run_scan"]:
                topos_seen.add(row["topology"])
                engines_seen.add(row["engine"])
                ref = json_by_key[(row["topology"], row["engine"], int(row["q"]))]
                self.assertAlmostEqual(row["val"], ref["val"], delta=1e-4)

            self.assertEqual(topos_seen, {"nighthawk_dual", "nighthawk61"})
            self.assertEqual(engines_seen, {"loom", "ace", "bridge", "sector"})

            bench_p = HERE / "data" / "u1_otoc_benchmark.jsonl"
            if bench_p.exists():
                gen = ug.render_all(
                    [bench_p],
                    out_summary=None,
                    save_dir=td_p / "plots",
                    figs="7",
                    csv_out=td_p / "nh.csv",
                )
                self.assertIn("fig07", gen)
                _assert_valid_png(self, gen["fig07"])

    def test_graph_selftest_cli(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(GRAPH_SCRIPT), "--selftest"],
            cwd=str(REPO_ROOT),
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("u1_otoc_graph.py --selftest PASSED", proc.stdout)


if __name__ == "__main__":
    unittest.main()
