#!/usr/bin/env python3
"""Next-level OpenAI-compatible HTTP stress suite and trace-sim workload generator for Flare DP-EP serving.

Goes beyond steady warm-cache agent-replay rungs by exercising 6 orthogonal
production stress regimes against any live `/v1/chat/completions` server:

  1. sawtooth        — Time-varying concurrency waves (e.g. C4 -> C256 -> C8 -> C512 -> C4)
                       measuring Narrow <-> Wide escalation/downshift spikes and TTFT p99.
  2. low-cache-mixed — Multi-tenant RAG (25-40% prefix hit rate): 4k-20k cold prompts
                       colliding head-on with warm short-suffix decoders.
  3. ultra-long-ctx  — 32k-128k active context Needle-in-a-Haystack under concurrency,
                       checking both KV-pressure latency AND exact needle recall accuracy.
  4. grammar-sat     — 100% strict JSON-schema constrained generation saturation, validating
                       schema compliance on every response alongside aggregate tok/s & ITL.
  5. long-reasoning  — Sustained 2k-4k output-token generation measuring long-horizon ITL
                       p50/p99 stability under simultaneous KV growth.
  6. chaos           — Mixed traffic with configurable mid-stream client disconnects (aborts)
                       and slow SSE readers, verifying zero 5xx/hangs on surviving clients.

Zero third-party dependencies (Python 3.10+ stdlib only, using `http.client` +
`concurrent.futures` for true streaming TTFT/ITL and clean mid-stream socket aborts).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import os
import random
import socket
import sys
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from typing import Any


# Deterministic filler vocabulary (unique-per-index tokens avoid accidental repetition collapse).
_WORDS = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel",
    "india", "juliet", "kilo", "lima", "mike", "november", "oscar", "papa",
    "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu", "amber", "cobalt", "quartz", "granite", "basalt", "obsidian",
)


def make_text_block(seed: int, approx_tokens: int) -> str:
    """Build deterministic prose of ~`approx_tokens` tokens (~1.3 tokens/word)."""
    n_words = max(1, int(approx_tokens / 1.35))
    rng = random.Random(seed)
    parts = [f"{_WORDS[rng.randrange(len(_WORDS))]}-{rng.randrange(10000)}" for _ in range(n_words)]
    return " ".join(parts)


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
    return ordered[idx]


STRICT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["read_file", "edit_file", "run_tests", "search"]},
        "path": {"type": "string"},
        "line_start": {"type": "integer"},
        "line_end": {"type": "integer"},
        "summary": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["action", "path", "line_start", "line_end", "summary", "confidence"],
    "additionalProperties": False,
}


def validate_strict_tool_json(text: str) -> tuple[bool, str]:
    """Validate response matches STRICT_TOOL_SCHEMA without external jsonschema dep."""
    try:
        obj = json.loads(text)
    except Exception as exc:
        return False, f"json decode error: {exc}"
    if not isinstance(obj, dict):
        return False, "root is not object"
    required = {"action", "path", "line_start", "line_end", "summary", "confidence"}
    keys = set(obj.keys())
    if keys != required:
        return False, f"keys mismatch: got {sorted(keys)}"
    if obj["action"] not in {"read_file", "edit_file", "run_tests", "search"}:
        return False, f"invalid action: {obj['action']!r}"
    if not isinstance(obj["path"], str) or not isinstance(obj["summary"], str):
        return False, "path/summary must be str"
    if isinstance(obj["line_start"], bool) or not isinstance(obj["line_start"], int):
        return False, "line_start must be int"
    if isinstance(obj["line_end"], bool) or not isinstance(obj["line_end"], int):
        return False, "line_end must be int"
    if isinstance(obj["confidence"], bool) or not isinstance(obj["confidence"], (int, float)):
        return False, "confidence must be number"
    return True, ""


@dataclass
class RequestOutcome:
    regime: str
    phase: str
    ok: bool
    aborted_intentionally: bool = False
    http_status: int = 0
    error: str = ""
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    itl_ms_samples: list[float] = field(default_factory=list)
    quality_checked: bool = False
    quality_passed: bool = True
    quality_note: str = ""


def discover_model(base_url: str, api_key: str | None, timeout_s: float) -> tuple[str, dict[str, Any]]:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout_s)
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        conn.request("GET", "/v1/models", headers=headers)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models failed: HTTP {resp.status}: {body[:200]!r}")
        data = json.loads(body)
        entry = data["data"][0]
        return entry["id"], entry
    finally:
        conn.close()


def stream_chat_request(
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    *,
    regime: str,
    phase: str,
    timeout_s: float,
    abort_after_chunks: int | None = None,
    slow_reader_ms: float = 0.0,
) -> tuple[RequestOutcome, str]:
    """Execute one streaming `/v1/chat/completions` call, capturing true TTFT/ITL and content."""
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.monotonic()
    first_tok_t: float | None = None
    prev_tok_t: float | None = None
    itl_ms: list[float] = []
    content_parts: list[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    chunks_seen = 0

    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout_s)
    try:
        conn.request("POST", "/v1/chat/completions", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            err_body = resp.read(512).decode("utf-8", errors="replace")
            return (
                RequestOutcome(
                    regime=regime,
                    phase=phase,
                    ok=False,
                    http_status=status,
                    error=f"HTTP {status}: {err_body}",
                    e2e_ms=(time.monotonic() - t0) * 1000.0,
                ),
                "",
            )

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or prompt_tokens)
                completion_tokens = int(
                    usage.get("completion_tokens", completion_tokens) or completion_tokens
                )
                details = usage.get("prompt_tokens_details") or {}
                if isinstance(details, dict) and "cached_tokens" in details:
                    cached_tokens = int(details["cached_tokens"] or 0)

            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    now = time.monotonic()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif prev_tok_t is not None:
                        itl_ms.append((now - prev_tok_t) * 1000.0)
                    prev_tok_t = now
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    chunks_seen += 1
                    if slow_reader_ms > 0.0:
                        time.sleep(slow_reader_ms / 1000.0)
                    if abort_after_chunks is not None and chunks_seen >= abort_after_chunks:
                        conn.close()
                        return (
                            RequestOutcome(
                                regime=regime,
                                phase=phase,
                                ok=True,
                                aborted_intentionally=True,
                                http_status=200,
                                prompt_tokens=prompt_tokens,
                                cached_tokens=cached_tokens,
                                completion_tokens=chunks_seen,
                                ttft_ms=((first_tok_t - t0) * 1000.0) if first_tok_t else 0.0,
                                e2e_ms=(time.monotonic() - t0) * 1000.0,
                                itl_ms_samples=itl_ms,
                            ),
                            "".join(content_parts),
                        )

        t_end = time.monotonic()
        if completion_tokens == 0:
            completion_tokens = chunks_seen
        return (
            RequestOutcome(
                regime=regime,
                phase=phase,
                ok=True,
                http_status=200,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                completion_tokens=completion_tokens,
                ttft_ms=((first_tok_t - t0) * 1000.0) if first_tok_t else (t_end - t0) * 1000.0,
                e2e_ms=(t_end - t0) * 1000.0,
                itl_ms_samples=itl_ms,
            ),
            "".join(content_parts),
        )
    except (OSError, http.client.HTTPException, socket.timeout) as exc:
        return (
            RequestOutcome(
                regime=regime,
                phase=phase,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                e2e_ms=(time.monotonic() - t0) * 1000.0,
            ),
            "",
        )
    finally:
        try:
            conn.close()
        except Exception:
            pass


def summarize_phase(
    regime: str, phase: str, wall_s: float, outcomes: list[RequestOutcome]
) -> dict[str, Any]:
    completed = [o for o in outcomes if o.ok and not o.aborted_intentionally]
    aborted = [o for o in outcomes if o.aborted_intentionally]
    failed = [o for o in outcomes if not o.ok]
    ttfts = [o.ttft_ms for o in completed]
    itls = [x for o in completed for x in o.itl_ms_samples]
    total_out = sum(o.completion_tokens for o in completed)
    total_prompt = sum(o.prompt_tokens for o in completed)
    total_cached = sum(o.cached_tokens for o in completed)
    q_checked = [o for o in completed if o.quality_checked]
    q_passed = [o for o in q_checked if o.quality_passed]
    return {
        "regime": regime,
        "phase": phase,
        "wall_s": round(wall_s, 3),
        "completed": len(completed),
        "aborted_intentionally": len(aborted),
        "failed": len(failed),
        "sample_errors": [o.error for o in failed[:3]],
        "agg_decode_tok_s": round(total_out / max(wall_s, 1e-6), 2),
        "prompt_tokens": total_prompt,
        "cached_tokens": total_cached,
        "cache_hit_pct": round(100.0 * total_cached / max(total_prompt, 1), 2),
        "ttft_p50_ms": round(percentile(ttfts, 0.50), 2),
        "ttft_p95_ms": round(percentile(ttfts, 0.95), 2),
        "ttft_p99_ms": round(percentile(ttfts, 0.99), 2),
        "itl_p50_ms": round(percentile(itls, 0.50), 2),
        "itl_p99_ms": round(percentile(itls, 0.99), 2),
        "quality_checked": len(q_checked),
        "quality_pass_pct": (
            round(100.0 * len(q_passed) / len(q_checked), 2) if q_checked else None
        ),
    }


def run_sustained_phase(
    *,
    base_url: str,
    api_key: str | None,
    regime: str,
    phase: str,
    concurrency: int,
    duration_s: float,
    timeout_s: float,
    make_job,
) -> dict[str, Any]:
    """Maintain `concurrency` active workers issuing jobs for `duration_s` seconds."""
    outcomes: list[RequestOutcome] = []
    lock = threading.Lock()
    deadline = time.monotonic() + duration_s
    t_start = time.monotonic()
    seq = 0

    def next_seq() -> int:
        nonlocal seq
        with lock:
            s = seq
            seq += 1
            return s

    def worker(lane: int) -> None:
        while time.monotonic() < deadline:
            idx = next_seq()
            payload, opts, validator = make_job(lane, idx)
            outcome, text = stream_chat_request(
                base_url,
                api_key,
                payload,
                regime=regime,
                phase=phase,
                timeout_s=timeout_s,
                abort_after_chunks=opts.get("abort_after_chunks"),
                slow_reader_ms=opts.get("slow_reader_ms", 0.0),
            )
            if outcome.ok and not outcome.aborted_intentionally and validator is not None:
                outcome.quality_checked = True
                ok_q, note = validator(text)
                outcome.quality_passed = ok_q
                outcome.quality_note = note
            with lock:
                outcomes.append(outcome)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futs = [pool.submit(worker, lane) for lane in range(concurrency)]
        for f in futs:
            f.result()
    return summarize_phase(regime, phase, time.monotonic() - t_start, outcomes)


def parse_sawtooth_schedule(spec: str) -> list[tuple[int, float]]:
    phases: list[tuple[int, float]] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        c_str, d_str = item.split(":", 1)
        conc = int(c_str)
        dur = float(d_str.rstrip("s"))
        if conc <= 0 or dur <= 0.0:
            raise ValueError(f"invalid sawtooth phase {item!r}: concurrency and duration must be > 0")
        phases.append((conc, dur))
    if not phases:
        raise ValueError("empty sawtooth schedule")
    return phases


def build_base_payload(model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def run_regime(args: argparse.Namespace, model: str) -> list[dict[str, Any]]:
    rng = random.Random(args.seed)
    results: list[dict[str, Any]] = []

    if args.regime == "sawtooth":
        shared_sys = make_text_block(args.seed + 1, 2048)
        schedule = parse_sawtooth_schedule(args.schedule)
        for step_idx, (c, dur_s) in enumerate(schedule):
            def make_job(lane: int, idx: int, _c=c):
                user_msg = (
                    make_text_block(args.seed + 1000 + lane * 37 + idx, 512)
                    + "\nSummarize the key codes in 40 words."
                )
                payload = build_base_payload(
                    model,
                    [{"role": "system", "content": shared_sys}, {"role": "user", "content": user_msg}],
                    args.max_tokens,
                )
                return payload, {}, None

            results.append(
                run_sustained_phase(
                    base_url=args.base_url,
                    api_key=args.api_key,
                    regime="sawtooth",
                    phase=f"step{step_idx}-c{c}",
                    concurrency=c,
                    duration_s=dur_s,
                    timeout_s=args.timeout,
                    make_job=make_job,
                )
            )
    elif args.regime == "low-cache-mixed":
        tenant_docs = [make_text_block(args.seed + 50 + t, 3072) for t in range(16)]

        def make_job(lane: int, idx: int):
            r = random.Random(args.seed + idx * 997 + lane)
            if idx % 3 == 0:
                # 33% completely cold long prompt (8k-18k tokens)
                prompt = make_text_block(args.seed + 10_000 + idx, r.randint(8192, 18432))
                msgs = [{"role": "user", "content": prompt + "\nGive a 3-sentence technical summary."}]
            else:
                # 67% tenant-shared 3k prefix + 3k-8k unique suffix
                doc = tenant_docs[idx % len(tenant_docs)]
                suffix = make_text_block(args.seed + 50_000 + idx, r.randint(3072, 8192))
                msgs = [
                    {"role": "system", "content": doc},
                    {"role": "user", "content": suffix + "\nExtract the primary finding."},
                ]
            return build_base_payload(model, msgs, args.max_tokens), {}, None

        results.append(
            run_sustained_phase(
                base_url=args.base_url,
                api_key=args.api_key,
                regime="low-cache-mixed",
                phase=f"c{args.concurrency}",
                concurrency=args.concurrency,
                duration_s=args.seconds,
                timeout_s=args.timeout,
                make_job=make_job,
            )
        )
    elif args.regime == "ultra-long-ctx":
        ctx_tokens = args.context_tokens
        shared_prefix = make_text_block(args.seed + 77, ctx_tokens // 2)

        def make_job(lane: int, idx: int):
            needle = f"NEEDLE-{args.seed}-{lane}-{idx:05d}"
            left = make_text_block(args.seed + 20_000 + idx * 2, ctx_tokens // 4)
            right = make_text_block(args.seed + 20_001 + idx * 2, ctx_tokens // 4)
            body = f"{left} The exact verification code is {needle}. {right}"
            msgs = [
                {"role": "system", "content": shared_prefix},
                {
                    "role": "user",
                    "content": f"{body}\nWhat is the exact verification code? Reply with only the code.",
                },
            ]
            payload = build_base_payload(model, msgs, max(32, min(args.max_tokens, 64)))
            return payload, {}, (lambda txt, _n=needle: (_n in txt, "" if _n in txt else f"missing {_n}"))

        results.append(
            run_sustained_phase(
                base_url=args.base_url,
                api_key=args.api_key,
                regime="ultra-long-ctx",
                phase=f"ctx{ctx_tokens}-c{args.concurrency}",
                concurrency=args.concurrency,
                duration_s=args.seconds,
                timeout_s=args.timeout,
                make_job=make_job,
            )
        )
    elif args.regime == "grammar-sat":
        sys_prompt = make_text_block(args.seed + 300, 1024)

        def make_job(lane: int, idx: int):
            user_prompt = (
                make_text_block(args.seed + 30_000 + lane * 13 + idx, 384)
                + "\nEmit the next coding-agent tool call as strict JSON."
            )
            payload = build_base_payload(
                model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                args.max_tokens,
            )
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "agent_tool_call", "strict": True, "schema": STRICT_TOOL_SCHEMA},
            }
            return payload, {}, validate_strict_tool_json

        results.append(
            run_sustained_phase(
                base_url=args.base_url,
                api_key=args.api_key,
                regime="grammar-sat",
                phase=f"c{args.concurrency}",
                concurrency=args.concurrency,
                duration_s=args.seconds,
                timeout_s=args.timeout,
                make_job=make_job,
            )
        )
    elif args.regime == "long-reasoning":
        def make_job(lane: int, idx: int):
            prompt = (
                make_text_block(args.seed + 40_000 + idx, 2048)
                + "\nWrite a thorough step-by-step systems design and proof covering every edge case."
            )
            payload = build_base_payload(model, [{"role": "user", "content": prompt}], max(args.max_tokens, 2048))
            return payload, {}, None

        results.append(
            run_sustained_phase(
                base_url=args.base_url,
                api_key=args.api_key,
                regime="long-reasoning",
                phase=f"c{args.concurrency}",
                concurrency=args.concurrency,
                duration_s=args.seconds,
                timeout_s=args.timeout,
                make_job=make_job,
            )
        )
    elif args.regime == "chaos":
        sys_prompt = make_text_block(args.seed + 500, 2048)

        def make_job(lane: int, idx: int):
            r = random.Random(args.seed + idx * 1009 + lane)
            abort = r.random() < args.abort_rate
            slow_ms = args.slow_reader_ms if (not abort and r.random() < 0.15) else 0.0
            opts: dict[str, Any] = {
                "abort_after_chunks": r.randint(1, 5) if abort else None,
                "slow_reader_ms": slow_ms,
            }
            user_prompt = make_text_block(args.seed + 60_000 + idx, r.randint(512, 4096)) + "\nAnalyze in detail."
            payload = build_base_payload(
                model,
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                args.max_tokens,
            )
            return payload, opts, None

        results.append(
            run_sustained_phase(
                base_url=args.base_url,
                api_key=args.api_key,
                regime="chaos",
                phase=f"c{args.concurrency}-abort{int(args.abort_rate * 100)}pct",
                concurrency=args.concurrency,
                duration_s=args.seconds,
                timeout_s=args.timeout,
                make_job=make_job,
            )
        )
    else:
        raise ValueError(f"unknown regime: {args.regime}")
    _ = rng
    return results


def run_self_test() -> None:
    """Hermetic stdlib mock-server self-test exercising all 6 regimes with zero GPUs."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "mock-dsv41-flash"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            if req.get("response_format", {}).get("type") == "json_schema":
                text = json.dumps(
                    {
                        "action": "run_tests",
                        "path": "helios/src/server/runtime.rs",
                        "line_start": 10,
                        "line_end": 42,
                        "summary": "verify strict schema",
                        "confidence": 0.99,
                    }
                )
                chunks = [text[: len(text) // 2], text[len(text) // 2 :]]
            else:
                user_text = req["messages"][-1]["content"]
                marker = "The exact verification code is "
                if marker in user_text:
                    code = user_text.split(marker, 1)[1].split(".", 1)[0]
                    chunks = [code]
                else:
                    chunks = ["tok0 ", "tok1 ", "tok2 ", "tok3 ", "tok4 ", "tok5 "]

            try:
                for piece in chunks:
                    evt = {"choices": [{"delta": {"content": piece}}]}
                    self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.002)
                usage_evt = {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 2048,
                        "completion_tokens": len(chunks),
                        "prompt_tokens_details": {"cached_tokens": 512},
                    },
                }
                self.wfile.write(f"data: {json.dumps(usage_evt)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except BrokenPipeError:
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        model, _ = discover_model(base_url, None, 5.0)
        assert model == "mock-dsv41-flash"
        for regime in (
            "sawtooth",
            "low-cache-mixed",
            "ultra-long-ctx",
            "grammar-sat",
            "long-reasoning",
            "chaos",
        ):
            ns = argparse.Namespace(
                base_url=base_url,
                api_key=None,
                regime=regime,
                concurrency=4,
                seconds=0.25,
                schedule="2:0.15s,6:0.15s,2:0.15s",
                context_tokens=512,
                max_tokens=32,
                abort_rate=0.35,
                slow_reader_ms=1.0,
                seed=7,
                timeout=5.0,
            )
            res = run_regime(ns, model)
            assert res, regime
            for row in res:
                assert row["failed"] == 0, (regime, row)
                if row["quality_checked"] > 0:
                    assert row["quality_pass_pct"] == 100.0, (regime, row)
            print(f"SELF-TEST OK: {regime} -> {len(res)} phase(s), completed={sum(r['completed'] for r in res)}, aborted={sum(r['aborted_intentionally'] for r in res)}")
    finally:
        server.shutdown()
        server.server_close()


def build_sim_workloads(seed: int = 0) -> dict[str, dict[str, Any]]:
    """Build 5 deterministic off-card `dp_ep_trace_sim` stress workloads matching `SimWorkload`."""
    rng = random.Random(seed)
    workloads: dict[str, dict[str, Any]] = {}

    # 1. low_cache_mixed: multi-tenant RAG (25-40% prefix sharing, 2.6k-21.4k prompts).
    traces = []
    for i in range(600):
        shared = i < 400
        group = i % 20 if shared else None
        sp_tokens = 2_048 if shared else 0
        n_turns = rng.randint(1, 3)
        prompt = rng.randint(2_600, 18_500)
        turns = []
        for t in range(n_turns):
            out = rng.randint(120, 420)
            turns.append({
                "turn_index": t,
                "prompt_tokens": prompt,
                "output_tokens": out,
                "max_tokens": 2048,
                "think_ms": round(rng.uniform(40.0, 260.0), 2),
            })
            prompt += out + rng.randint(256, 1_536)
        traces.append({
            "id": f"low-cache-{i:04d}",
            "source_session": f"lc-sess-{i:04d}",
            "replica_index": 0,
            "shared_head": False,
            "session_boundary": 0,
            "has_tools": False,
            "shared_prefix_key": f"tenant-{group:02d}" if group is not None else None,
            "shared_prefix_tokens": sp_tokens,
            "turns": turns,
        })
    workloads["low_cache_mixed.json"] = {
        "page_tokens": 64,
        "shared_head_tokens": 0,
        "traces": traces,
    }

    # 2. ultra_long_ctx: 28k-56k active contexts, 4 turns/session, KV-pressure stress.
    traces = []
    for i in range(300):
        group = i % 15
        prompt = rng.randint(28_672, 48_000)
        turns = []
        for t in range(4):
            out = rng.randint(180, 512)
            turns.append({
                "turn_index": t,
                "prompt_tokens": prompt,
                "output_tokens": out,
                "max_tokens": 2048,
                "think_ms": round(rng.uniform(80.0, 250.0), 2),
            })
            prompt += out + rng.randint(512, 2_048)
        traces.append({
            "id": f"ultra-long-{i:04d}",
            "source_session": f"ul-sess-{i:04d}",
            "replica_index": 0,
            "shared_head": False,
            "session_boundary": 0,
            "has_tools": False,
            "shared_prefix_key": f"doc-corpus-{group:02d}",
            "shared_prefix_tokens": 4_096,
            "turns": turns,
        })
    workloads["ultra_long_ctx.json"] = {
        "page_tokens": 64,
        "shared_head_tokens": 0,
        "traces": traces,
    }

    # 3. long_reasoning: 1.5k-4.1k output tokens/turn, sustained decode & KV growth.
    traces = []
    for i in range(400):
        prompt = rng.randint(2_048, 8_192)
        turns = []
        for t in range(2):
            out = rng.randint(1_536, 4_095)
            turns.append({
                "turn_index": t,
                "prompt_tokens": prompt,
                "output_tokens": out,
                "max_tokens": 8192,
                "think_ms": round(rng.uniform(60.0, 240.0), 2),
            })
            prompt += out + rng.randint(256, 1_024)
        traces.append({
            "id": f"long-reason-{i:04d}",
            "source_session": f"lr-sess-{i:04d}",
            "replica_index": 0,
            "shared_head": True,
            "session_boundary": 0,
            "has_tools": False,
            "shared_prefix_key": None,
            "shared_prefix_tokens": 0,
            "turns": turns,
        })
    workloads["long_reasoning.json"] = {
        "page_tokens": 64,
        "shared_head_tokens": 1_024,
        "traces": traces,
    }

    # 4. hetero_bimodal: 25% cold 16k-32k prompts colliding with 75% warm 4k-12k short-suffix turns.
    traces = []
    for i in range(600):
        is_cold = i < 150
        if is_cold:
            turns = [{
                "turn_index": 0,
                "prompt_tokens": rng.randint(16_384, 32_500),
                "output_tokens": rng.randint(64, 320),
                "max_tokens": 1024,
                "think_ms": 50.0,
            }]
        else:
            prompt = rng.randint(4_352, 8_192)
            turns = []
            for t in range(rng.randint(3, 5)):
                out = rng.randint(64, 256)
                turns.append({
                    "turn_index": t,
                    "prompt_tokens": prompt,
                    "output_tokens": out,
                    "max_tokens": 1024,
                    "think_ms": round(rng.uniform(30.0, 120.0), 2),
                })
                prompt += out + rng.randint(32, 384)
        traces.append({
            "id": f"bimodal-{i:04d}",
            "source_session": f"bm-sess-{i:04d}",
            "replica_index": 0,
            "shared_head": not is_cold,
            "session_boundary": 0,
            "has_tools": not is_cold,
            "shared_prefix_key": None,
            "shared_prefix_tokens": 0,
            "turns": turns,
        })
    workloads["hetero_bimodal.json"] = {
        "page_tokens": 64,
        "shared_head_tokens": 4_096,
        "traces": traces,
    }

    # 5. kv_pressure_unique: 0% cross-session sharing, 40k-63k unique contexts, 3 turns/session.
    traces = []
    for i in range(600):
        prompt = rng.randint(40_000, 58_000)
        turns = []
        for t in range(3):
            out = rng.randint(256, 512)
            turns.append({
                "turn_index": t,
                "prompt_tokens": prompt,
                "output_tokens": out,
                "max_tokens": 2048,
                "think_ms": 0.0,
            })
            prompt += out + rng.randint(512, 2_048)
        traces.append({
            "id": f"kv-unique-{i:04d}",
            "source_session": f"kv-sess-{i:04d}",
            "replica_index": 0,
            "shared_head": False,
            "session_boundary": 0,
            "has_tools": False,
            "shared_prefix_key": None,
            "shared_prefix_tokens": 0,
            "turns": turns,
        })
    workloads["kv_pressure_unique.json"] = {
        "page_tokens": 64,
        "shared_head_tokens": 0,
        "traces": traces,
    }

    return workloads


def write_sim_workloads(out_dir: str, seed: int = 0) -> list[str]:
    """Write all 5 synthetic `dp_ep_trace_sim` workloads into `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    written: list[str] = []
    for filename, doc in build_sim_workloads(seed=seed).items():
        path = os.path.join(out_dir, filename)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Next-level HTTP stress suite and dp_ep_trace_sim workload generator for Flare DP-EP serving."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8011")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--regime",
        choices=["sawtooth", "low-cache-mixed", "ultra-long-ctx", "grammar-sat", "long-reasoning", "chaos"],
        default="sawtooth",
    )
    parser.add_argument("--concurrency", type=int, default=128)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--schedule", default="4:20s,256:30s,8:20s,512:30s,4:20s")
    parser.add_argument("--context-tokens", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--abort-rate", type=float, default=0.15)
    parser.add_argument("--slow-reader-ms", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument(
        "--write-sim-workloads",
        default=None,
        metavar="DIR",
        help="Write the 5 deterministic synthetic dp_ep_trace_sim stress workloads to DIR and exit.",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0

    if args.write_sim_workloads:
        paths = write_sim_workloads(args.write_sim_workloads, seed=args.seed)
        for path in paths:
            print(f"wrote {path}")
        return 0

    model = args.model
    model_meta: dict[str, Any] = {}
    if not model:
        model, model_meta = discover_model(args.base_url, args.api_key, args.timeout)

    results = run_regime(args, model)
    report = {
        "base_url": args.base_url,
        "model": model,
        "model_meta": model_meta,
        "regime": args.regime,
        "results": results,
    }
    text = json.dumps(report, indent=2)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    print(text)
    return 0 if all(r["failed"] == 0 for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
