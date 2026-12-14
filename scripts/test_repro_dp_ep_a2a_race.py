#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and local mock-server tests for ``scripts/repro_dp_ep_a2a_race.py``."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import tempfile
import threading
import time
import unittest

import repro_dp_ep_a2a_race as repro

ROW_RE = re.compile(r"^(R\d{2}) \| code=([A-Z0-9]{8}) \| base=(\d+)$", re.M)
VAULT_RE = re.compile(r"^# VAULT_RECORD (K\d) = ([A-Z0-9]{8})$", re.M)
OK_RE = re.compile(r"Reply with exactly: OK (\d+)")


class _MockFlareState:
    def __init__(
        self,
        *,
        corrupt_after_wide_reqs: int | None = None,
        fallback_nothink: bool = False,
        narrow_only_metrics: bool = False,
        delay_s: float = 0.005,
    ):
        self.lock = threading.Lock()
        self.corrupt_after_wide_reqs = corrupt_after_wide_reqs
        self.fallback_nothink = fallback_nothink
        self.narrow_only_metrics = narrow_only_metrics
        self.delay_s = delay_s
        self.in_flight = 0
        self.wide_reqs = 0
        self.prefill_launches = 0
        self.spec_launches = 0
        self.hetero_hits = 0
        self.completed = 0
        self.failed = 0
        self.spec_rounds_b32 = 0
        self.spec_rounds_b64 = 0
        self.spec_acc = 0
        self.spec_off = 0


def _start_mock_server(state: _MockFlareState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/v1/models":
                self._send_json(
                    200,
                    {"data": [{"id": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}]},
                )
                return
            if self.path == "/metrics":
                with state.lock:
                    active = min(4, state.in_flight) if state.narrow_only_metrics else state.in_flight
                    lines = [
                        f"flare_active_requests {active}",
                        f"flare_active_decode_lanes {active}",
                        f'flare_graph_launches_total{{kind="prefill"}} {state.prefill_launches}',
                        f'flare_graph_launches_total{{kind="speculative"}} {state.spec_launches}',
                        f'flare_graph_launches_total{{kind="decode"}} 0',
                        f'flare_graph_launches_total{{kind="mixed"}} 0',
                        f'flare_graph_launches_total{{kind="resume"}} 0',
                        f"flare_hetero_split_prestage_hits_total {state.hetero_hits}",
                        f"flare_hetero_split_prestage_audits_total {state.hetero_hits}",
                        "flare_hetero_split_prestage_fallbacks_total 0",
                        f'flare_speculative_rounds_total{{batch="32",width="6"}} {state.spec_rounds_b32}',
                        f'flare_speculative_rounds_total{{batch="64",width="6"}} {state.spec_rounds_b64}',
                        f'flare_speculative_drafts_total{{depth="1",source="mtp",outcome="accepted"}} {state.spec_acc}',
                        f'flare_speculative_drafts_total{{depth="1",source="mtp",outcome="offered"}} {state.spec_off}',
                        f"flare_requests_completed_total {state.completed}",
                        f"flare_requests_failed_total {state.failed}",
                        f"flare_prefill_tokens_total {state.completed * 500}",
                        f"flare_generated_tokens_total {state.completed * 120}",
                    ]
                raw = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if state.fallback_nothink and body.get("reasoning_effort") == "none":
                self._send_json(
                    400,
                    {"error": repro.EFFORT_REFUSAL},
                )
                return

            prompt = body["messages"][0]["content"]
            with state.lock:
                state.in_flight += 1
                is_wide = state.in_flight > 4 and not state.narrow_only_metrics
                if is_wide:
                    state.wide_reqs += 1
                wide_idx = state.wide_reqs
                is_long = len(prompt) > 4000
                state.prefill_launches += 2 if is_long else 1
                state.spec_launches += 3
                if is_wide and is_long:
                    state.hetero_hits += 1
                if is_wide:
                    state.spec_rounds_b64 += 1
                else:
                    state.spec_rounds_b32 += 1
                state.spec_off += 5
                state.spec_acc += 4

            try:
                if state.delay_s > 0:
                    time.sleep(state.delay_s)

                should_corrupt = (
                    state.corrupt_after_wide_reqs is not None
                    and is_wide
                    and wide_idx == state.corrupt_after_wide_reqs
                )

                rows = ROW_RE.findall(prompt)
                vault = VAULT_RE.findall(prompt)
                ok_m = OK_RE.search(prompt)

                if rows:
                    arr = [
                        {"id": rid, "code": code, "val": int(base) + 100}
                        for rid, code, base in rows
                    ]
                    if should_corrupt:
                        # Single-character corruption in row 3 code (mimics 1-token EP race).
                        bad = arr[2]["code"]
                        arr[2]["code"] = ("X" if bad[0] != "X" else "Y") + bad[1:]
                    content = json.dumps(arr)
                    prompt_toks = 180
                elif vault:
                    obj = {k: v for k, v in vault}
                    if should_corrupt:
                        obj["K4"] = "ZZZZZZZZ"
                    content = json.dumps(obj)
                    prompt_toks = 6144
                elif ok_m:
                    content = f"OK {ok_m.group(1)}"
                    prompt_toks = 32
                elif "merge_intervals" in prompt:
                    content = (
                        "Step 1: sort intervals. Merging (1,3) and (2,6) gives (1, 6). "
                        "Remaining intervals are (8, 10) and (15, 18). "
                        "Result: [(1, 6), (8, 10), (15, 18)]. "
                        "Edge case: handle float('inf') or empty input safely."
                    )
                    if should_corrupt:
                        content = "corrupt \ufffd gibberish"
                    prompt_toks = 280
                else:
                    content = "OK"
                    prompt_toks = 16

                self._send_json(
                    200,
                    {
                        "id": f"req-{wide_idx}",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": max(1, len(content) // 4),
                        },
                    },
                )
            finally:
                with state.lock:
                    state.in_flight -= 1
                    state.completed += 1

    class _HighBacklogServer(ThreadingHTTPServer):
        request_queue_size = 128

    server = _HighBacklogServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


class ReproDpEpA2aTests(unittest.TestCase):
    def test_table_json_verifier_catches_single_char_and_val_corruption(self):
        spec = repro.make_table_json_probe(stage="s", probe_id="p0", seed=123, rows=6)
        good = json.dumps(spec.expected["rows"])
        self.assertEqual(repro.verify_probe(spec, good), (True, "exact_ok", "ok"))
        self.assertEqual(
            repro.verify_probe(spec, f"```json\n{good}\n```"),
            (True, "format_ok_exact", "ok"),
        )

        # Single character flipped in one code.
        bad_code = json.loads(good)
        orig = bad_code[4]["code"]
        bad_code[4]["code"] = ("Q" if orig[0] != "Q" else "R") + orig[1:]
        ok, verdict, detail = repro.verify_probe(spec, json.dumps(bad_code))
        self.assertFalse(ok)
        self.assertEqual(verdict, "corrupt_data")
        self.assertIn("row_4_mismatch", detail)

        # Arithmetic off by 1.
        bad_val = json.loads(good)
        bad_val[0]["val"] += 1
        ok, verdict, _ = repro.verify_probe(spec, json.dumps(bad_val))
        self.assertFalse(ok)
        self.assertEqual(verdict, "corrupt_data")

        # Truncated JSON / replacement char / nonfinite literal.
        for bad_text, expected_verdict in (
            (good[:30], "corrupt_syntax"),
            (good + "\ufffd", "corrupt_anomaly"),
            ('[{"id":"R01","code":"AAAAAAAA","val":NaN}]', "corrupt_anomaly"),
        ):
            ok, verdict, _ = repro.verify_probe(spec, bad_text)
            self.assertFalse(ok)
            self.assertEqual(verdict, expected_verdict)

    def test_long_needle_spans_chunks_and_verifies_all_six_keys(self):
        spec = repro.make_long_needle_probe(
            stage="wide_hetero_split", probe_id="lng-0", seed=99, target_words=3400
        )
        self.assertGreater(len(spec.prompt.split()), 3300)
        vault = spec.expected["vault"]
        self.assertEqual(sorted(vault.keys()), ["K1", "K2", "K3", "K4", "K5", "K6"])
        for k, code in vault.items():
            self.assertIn(f"# VAULT_RECORD {k} = {code}", spec.prompt)
        self.assertEqual(
            repro.verify_probe(spec, json.dumps(vault)), (True, "exact_ok", "ok")
        )
        bad = dict(vault)
        bad["K6"] = "WRONGCOD"
        ok, verdict, detail = repro.verify_probe(spec, json.dumps(bad))
        self.assertFalse(ok)
        self.assertEqual(verdict, "corrupt_data")
        self.assertIn("key_K6_mismatch", detail)

    def test_greedy_code_allows_inf_in_prose_and_flags_corruption(self):
        spec = repro.make_greedy_code_probe(stage="narrow_baseline", probe_id="grd-0")
        prose = (
            "Merging gives [(1, 6), (8, 10), (15, 18)]. "
            "Edge case: intervals containing float('inf') or NaN."
        )
        self.assertEqual(repro.verify_probe(spec, prose), (True, "exact_ok", "ok"))
        ok, verdict, _ = repro.verify_probe(spec, prose, greedy_min_len=len(prose) + 20)
        self.assertFalse(ok)
        self.assertEqual(verdict, "corrupt_truncated")
        ok, verdict, _ = repro.verify_probe(spec, "Result is [(1, 5), (8, 10), (15, 18)].")
        self.assertFalse(ok)
        self.assertEqual(verdict, "corrupt_data")

    def test_end_to_end_clean_run_and_nothink_fallback(self):
        state = _MockFlareState(fallback_nothink=True, delay_s=0.04)
        server, url = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = repro.main(
                    [
                        "--url",
                        url,
                        "--out",
                        tmp,
                        "--narrow-cap",
                        "4",
                        "--wide-concurrency",
                        "12",
                        "--hetero-concurrency",
                        "12",
                        "--hetero-rounds",
                        "2",
                        "--hetero-long-per-round",
                        "2",
                        "--hetero-stagger-s",
                        "0.0",
                        "--drain-cycles",
                        "2",
                        "--drain-burst",
                        "12",
                        "--drain-survivors",
                        "3",
                        "--drain-stagger-s",
                        "0.0",
                        "--high-concurrency",
                        "20",
                        "--long-words",
                        "600",
                        "--table-rows",
                        "4",
                        "--metrics-poll-s",
                        "0.005",
                    ]
                )
                self.assertEqual(rc, 0)
                summary = json.loads((Path(tmp) / "summary.json").read_text())
                self.assertEqual(summary["verdict"], "CLEAN_NO_CORRUPTION")
                self.assertEqual(summary["nothink"], "chat_template_kwargs.enable_thinking=false")
                self.assertEqual(summary["wide_corrupt_requests"], 0)
                self.assertGreater(summary["wide_peak_active_requests"], 4)
                self.assertGreater(summary["wide_hetero_split_prestage_hits"], 0)
                self.assertGreater(summary["wide_min_target_ep_a2a_rounds_40layers"], 0)
                lines = (Path(tmp) / "results.jsonl").read_text().strip().splitlines()
                self.assertEqual(len(lines), 8 + summary["wide_total_requests"])
        finally:
            server.shutdown()
            server.server_close()

    def test_end_to_end_single_token_wide_corruption_returns_exit_1(self):
        state = _MockFlareState(corrupt_after_wide_reqs=3, delay_s=0.01)
        server, url = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = repro.main(
                    [
                        "--url",
                        url,
                        "--out",
                        tmp,
                        "--narrow-cap",
                        "4",
                        "--wide-concurrency",
                        "12",
                        "--stages",
                        "narrow_baseline,wide_symmetric",
                        "--long-words",
                        "600",
                        "--table-rows",
                        "4",
                    ]
                )
                self.assertEqual(rc, 1)
                summary = json.loads((Path(tmp) / "summary.json").read_text())
                self.assertEqual(summary["verdict"], "CORRUPTION_REPRODUCED")
                self.assertGreaterEqual(summary["wide_corrupt_requests"], 1)
                # Confirm raw_content is persisted for corrupted rows.
                rows = [
                    json.loads(ln)
                    for ln in (Path(tmp) / "results.jsonl").read_text().splitlines()
                ]
                bad_rows = [r for r in rows if not r["ok"]]
                self.assertGreaterEqual(len(bad_rows), 1)
                self.assertTrue(all(r["raw_content"] for r in bad_rows))
        finally:
            server.shutdown()
            server.server_close()

    def test_end_to_end_unproven_wide_mode_returns_exit_2(self):
        state = _MockFlareState(narrow_only_metrics=True, delay_s=0.005)
        server, url = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rc = repro.main(
                    [
                        "--url",
                        url,
                        "--out",
                        tmp,
                        "--narrow-cap",
                        "32",
                        "--wide-concurrency",
                        "12",
                        "--stages",
                        "narrow_baseline,wide_symmetric",
                        "--long-words",
                        "600",
                        "--table-rows",
                        "4",
                    ]
                )
                self.assertEqual(rc, 2)
                summary = json.loads((Path(tmp) / "summary.json").read_text())
                self.assertEqual(summary["verdict"], "WIDE_MODE_UNPROVEN")
        finally:
            server.shutdown()
            server.server_close()

    def test_server_log_fault_and_narrow_baseline_failure(self):
        state = _MockFlareState(delay_s=0.01)
        server, url = _start_mock_server(state)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                log_path = Path(tmp) / "server.log"
                log_path.write_text("[ OK ] Startup complete.\n", encoding="utf-8")
                # Append a CUDA fault line while the run executes.
                def _inject_fault():
                    time.sleep(0.05)
                    with log_path.open("a", encoding="utf-8") as fh:
                        fh.write("ERROR: CUDA illegal memory access on rank 2\n")

                t = threading.Thread(target=_inject_fault)
                t.start()
                rc = repro.main(
                    [
                        "--url",
                        url,
                        "--out",
                        str(Path(tmp) / "out1"),
                        "--narrow-cap",
                        "4",
                        "--wide-concurrency",
                        "12",
                        "--stages",
                        "narrow_baseline,wide_symmetric",
                        "--long-words",
                        "600",
                        "--table-rows",
                        "4",
                        "--server-log",
                        str(log_path),
                    ]
                )
                t.join()
                self.assertEqual(rc, 1)
                summary = json.loads((Path(tmp) / "out1" / "summary.json").read_text())
                self.assertEqual(summary["verdict"], "CORRUPTION_REPRODUCED")
                self.assertEqual(summary["server_log_faults"], 1)
        finally:
            server.shutdown()
            server.server_close()

        # Verify narrow_baseline failure aborts before wide stages with exit 2.
        bad_narrow = _MockFlareState(delay_s=0.002)
        orig_rows_re = ROW_RE
        server2, url2 = _start_mock_server(bad_narrow)
        try:
            # Force narrow failure via corrupt_after_wide_reqs=None and monkeypatching verify_probe once.
            orig_verify = repro.verify_probe
            calls = [0]

            def _fail_first(spec, content, *, greedy_min_len=None):
                calls[0] += 1
                if calls[0] == 1:
                    return False, "corrupt_data", "injected_narrow_failure"
                return orig_verify(spec, content, greedy_min_len=greedy_min_len)

            repro.verify_probe = _fail_first
            try:
                with tempfile.TemporaryDirectory() as tmp2:
                    rc2 = repro.main(
                        [
                            "--url",
                            url2,
                            "--out",
                            tmp2,
                            "--narrow-cap",
                            "4",
                            "--stages",
                            "narrow_baseline,wide_symmetric",
                            "--long-words",
                            "600",
                            "--table-rows",
                            "4",
                        ]
                    )
                    self.assertEqual(rc2, 2)
                    summary2 = json.loads((Path(tmp2) / "summary.json").read_text())
                    self.assertEqual(summary2["verdict"], "NARROW_BASELINE_FAILED")
                    self.assertEqual(len(summary2["stages"]), 1)
            finally:
                repro.verify_probe = orig_verify
                del orig_rows_re
        finally:
            server2.shutdown()
            server2.server_close()


if __name__ == "__main__":
    unittest.main()
