"""Offline checks of the supplied archive, deployment analysis, and scoring helpers."""

import csv
import gzip
import hashlib
import importlib.util
import json
import statistics
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_Scoring"))

import medcalc
import medxpertqa
import reproduce
import verify_resources
from sct import score as sct_score


class StudyChecks(unittest.TestCase):
    def test_source_integrity(self):
        with (ROOT / "SOURCE_FILES.csv").open(encoding="utf-8", newline="") as f:
            inventory = list(csv.DictReader(f))
        self.assertEqual(len(inventory), 427)
        self.assertEqual(len({r["file"] for r in inventory}), len(inventory))
        for row in inventory:
            with self.subTest(file=row["file"]):
                path = ROOT / row["file"]
                opener = open
                if row["file"] == "06_Analysis/data/final_scores.jsonl":
                    path = path.with_suffix(".jsonl.gz")
                    opener = gzip.open
                sha, size = hashlib.sha256(), 0
                with opener(path, "rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        size += len(block)
                        sha.update(block)
                self.assertEqual(size, int(row["bytes"]))
                self.assertEqual(sha.hexdigest(), row["sha256"])

    def test_primary_result(self):
        result = reproduce.reproduce(reproduce.DATA)
        for field, expected in {
            "configurations": 40, "benchmark_cells": 200, "scenarios": 50,
            "unique_feasible_sets": 26, "selection_changed": 38,
            "family_changed": 11, "precision_changed": 34,
            "no_shared_optimum": 45, "strict_task_improvements": 110,
            "task_scenarios": 250,
        }.items():
            self.assertEqual(result[field], expected, field)
        self.assertAlmostEqual(result["mean_gain_pp"], 3.254587, places=5)

    def test_request_replay(self):
        self.assertEqual(verify_resources.verify(), (40, 400, 60))

    def test_precision_tradeoffs(self):
        path = reproduce.DATA / "frozen/3C/RESOURCE_CONFIGS_40.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = {r["config"]: r for r in csv.DictReader(f)}
        pairs = [(r, rows[r["reference"]]) for r in rows.values() if r["precision"] == "q4"]
        self.assertEqual(len(pairs), 10)
        memory = "max_single_gpu_peak_mib"
        latency = "mean_observed_latency_sec"
        throughput = "observed_completion_tokens_per_sec"
        for field in (memory, latency):
            self.assertTrue(all(float(a[field]) < float(b[field]) for a, b in pairs))
        savings = [100 * (1 - float(a[memory]) / float(b[memory])) for a, b in pairs]
        retention = [100 * float(a["macro_pct"]) / float(b["macro_pct"]) for a, b in pairs]
        self.assertAlmostEqual(statistics.median(savings), 38.99, places=2)
        self.assertAlmostEqual(statistics.median(retention), 98.92, places=2)
        pairs = [(r, rows[r["reference"]]) for r in rows.values() if r["precision"] == "q2"]
        self.assertEqual(len(pairs), 10)
        self.assertTrue(all(float(a[throughput]) > float(b[throughput]) for a, b in pairs))
        self.assertEqual(sum(float(a[latency]) > float(b[latency]) for a, b in pairs), 3)

    def test_medcalc(self):
        parsed = medcalc.parse_medcalc(json.dumps({"answer": 2.5}), 2)
        self.assertEqual((parsed.status, parsed.parsed), ("PARSED", "2.5"))

    def test_medxpertqa(self):
        self.assertEqual(medxpertqa.parse_medxpertqa_v3("Answer: B", 4)[0], "B")
        self.assertEqual(medxpertqa.parse_medxpertqa_v3("Answer: E", 4)[0], "")

    def test_sct(self):
        self.assertEqual(sct_score.credit(1, {0: 4, 1: 2}), 0.5)
        self.assertEqual(sct_score.credit(None, {0: 4, 1: 2}), 0)
        self.assertFalse(sct_score.rating_valid(3))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "MedHALT adapter uses optional NumPy")
    def test_medhalt(self):
        import medhalt
        score = medhalt.make_scorer()
        response = json.dumps({"answer": "example"})
        self.assertTrue(score("FCT", "synthetic", response, "example"))
        self.assertFalse(score("FCT", "synthetic", response, "another"))

    def test_healthbench_self_test(self):
        cmd = [sys.executable, "-B", str(ROOT / "04_HealthBench" / "judge.py"), "--self-test"]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
        self.assertIn("SELF_TEST_STATUS=PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
