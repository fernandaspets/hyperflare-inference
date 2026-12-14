#!/usr/bin/env python3
"""Unit tests for scripts/stress_dp_ep_serving.py (zero external dependencies)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import stress_dp_ep_serving as suite  # noqa: E402


class StressSuiteTests(unittest.TestCase):
    def test_validate_strict_tool_json(self) -> None:
        good = json.dumps({
            "action": "edit_file",
            "path": "helios/src/scheduler/policy.rs",
            "line_start": 10,
            "line_end": 25,
            "summary": "rescue aged medium prompts",
            "confidence": 0.95,
        })
        ok, err = suite.validate_strict_tool_json(good)
        self.assertTrue(ok, err)

        # Reject extra keys, wrong enum, boolean masquerading as int/number.
        bad_cases = [
            "not json",
            "[]",
            json.dumps({"action": "edit_file"}),
            json.dumps({
                "action": "delete_file",
                "path": "a",
                "line_start": 1,
                "line_end": 2,
                "summary": "x",
                "confidence": 0.5,
            }),
            json.dumps({
                "action": "read_file",
                "path": "a",
                "line_start": True,
                "line_end": 2,
                "summary": "x",
                "confidence": 0.5,
            }),
            json.dumps({
                "action": "read_file",
                "path": "a",
                "line_start": 1,
                "line_end": 2,
                "summary": "x",
                "confidence": False,
            }),
        ]
        for payload in bad_cases:
            ok, _ = suite.validate_strict_tool_json(payload)
            self.assertFalse(ok, f"expected rejection for {payload}")

    def test_parse_sawtooth_schedule(self) -> None:
        parsed = suite.parse_sawtooth_schedule("4:15s,256:25s,8:15,512:25s")
        self.assertEqual(parsed, [(4, 15.0), (256, 25.0), (8, 15.0), (512, 25.0)])
        with self.assertRaises(ValueError):
            suite.parse_sawtooth_schedule("")
        with self.assertRaises(ValueError):
            suite.parse_sawtooth_schedule("0:10s")
        with self.assertRaises(ValueError):
            suite.parse_sawtooth_schedule("4:0s")

    def test_write_sim_workloads_is_deterministic_and_schema_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            p1 = suite.write_sim_workloads(td1, seed=42)
            p2 = suite.write_sim_workloads(td2, seed=42)
            self.assertEqual(len(p1), 5)
            expected_names = {
                "low_cache_mixed.json",
                "ultra_long_ctx.json",
                "long_reasoning.json",
                "hetero_bimodal.json",
                "kv_pressure_unique.json",
            }
            self.assertEqual({os.path.basename(p) for p in p1}, expected_names)
            for a, b in zip(sorted(p1), sorted(p2)):
                with open(a, encoding="utf-8") as fa, open(b, encoding="utf-8") as fb:
                    raw_a, raw_b = fa.read(), fb.read()
                self.assertEqual(raw_a, raw_b, f"non-deterministic output for {a}")
                doc = json.loads(raw_a)
                self.assertEqual(doc["page_tokens"], 64)
                self.assertIsInstance(doc["shared_head_tokens"], int)
                self.assertGreaterEqual(len(doc["traces"]), 300)
                for trace in doc["traces"][:10]:
                    self.assertIsInstance(trace["shared_head"], bool)
                    self.assertIsInstance(trace["session_boundary"], int)
                    self.assertNotIsInstance(trace["session_boundary"], bool)
                    self.assertTrue(trace["turns"])
                    for turn in trace["turns"]:
                        self.assertGreater(turn["prompt_tokens"], 0)
                        self.assertGreater(turn["output_tokens"], 0)

    def test_cli_self_test_all_six_regimes(self) -> None:
        script = os.path.join(SCRIPT_DIR, "stress_dp_ep_serving.py")
        proc = subprocess.run(
            [sys.executable, script, "--self-test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stdout={proc.stdout}\nstderr={proc.stderr}")
        for regime in (
            "sawtooth",
            "low-cache-mixed",
            "ultra-long-ctx",
            "grammar-sat",
            "long-reasoning",
            "chaos",
        ):
            self.assertIn(f"SELF-TEST OK: {regime}", proc.stdout)


if __name__ == "__main__":
    unittest.main()
