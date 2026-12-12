#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for scripts/dp_ep_predict_rung.py (stdlib only)."""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import dp_ep_predict_rung as pred


class TestDpEpPredictRung(unittest.TestCase):
    def test_synthetic_workload_is_deterministic_and_monotonic(self) -> None:
        w1 = pred.build_synthetic_workload(24, turns_per_trace=4, seed=11)
        w2 = pred.build_synthetic_workload(24, turns_per_trace=4, seed=11)
        self.assertEqual(w1, w2)
        self.assertEqual(len(w1["traces"]), 24)
        for tr in w1["traces"]:
            prompts = [t["prompt_tokens"] for t in tr["turns"]]
            self.assertEqual(prompts, sorted(prompts))
            self.assertTrue(all(b > a for a, b in zip(prompts, prompts[1:])))

    def test_load_traces_from_dir_replicates_and_salts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            for idx in range(3):
                doc = {
                    "id": f"real-0{idx + 1}",
                    "tools": [{"name": "bash"}],
                    "turns": [
                        {"turn_index": 0, "recorded": {"prompt_tokens": 18_500, "completion_tokens": 120}},
                        {"turn_index": 1, "recorded": {"prompt_tokens": 19_200, "completion_tokens": 200}},
                    ],
                }
                with gzip.open(tdir / f"real-0{idx + 1}.json.gz", "wt", encoding="utf-8") as fh:
                    json.dump(doc, fh)

            wl = pred.load_traces_from_dir(tdir, min_pool=8, replicate=True, seed=0)
            self.assertGreaterEqual(len(wl["traces"]), 8)
            ids = [t["id"] for t in wl["traces"]]
            self.assertEqual(len(ids), len(set(ids)))
            salted = [t for t in wl["traces"] if "~r" in t["id"]]
            self.assertTrue(salted, "expected salted replicas when min_pool > base traces")
            base_map = {t["id"]: t for t in wl["traces"] if "~r" not in t["id"]}
            for rep in salted:
                base_id = rep["id"].split("~r")[0]
                self.assertEqual(
                    rep["turns"][0]["prompt_tokens"],
                    base_map[base_id]["turns"][0]["prompt_tokens"] + pred.REPLICA_SALT_TOKENS,
                )

    def test_format_summary_table_with_diff(self) -> None:
        base = {
            "concurrency": 512,
            "hardware_profile": "dsv41-export1f-240w",
            "wall_compute_ms": 1200.0,
            "warm": {"wall_s": 900.0, "cache_at_open": {"kv_free_pct": 25.0}},
            "window": {
                "output_tok_s": 8000.0,
                "turns_completed": 2500,
                "ttft_p50_ms": 200.0,
                "ttft_p95_ms": 400.0,
                "e2e_p50_ms": 8000.0,
                "lane_decode_p50_tok_s": 18.0,
                "cached_pct": 99.5,
            },
        }
        new = {
            **base,
            "window": {
                **base["window"],
                "output_tok_s": 8800.0,
                "ttft_p50_ms": 180.0,
            },
        }
        table = pred.format_summary_table([new], {512: base})
        self.assertIn("+10.0%", table)
        self.assertIn("-10.0%", table)


if __name__ == "__main__":
    unittest.main()
