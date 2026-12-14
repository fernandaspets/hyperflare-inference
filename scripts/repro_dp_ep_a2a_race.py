#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Served-path 4-GPU DP4-EP4 token-corruption reproducer for PCIe EP all-to-all.

Standard library only; targets a running Flare OpenAI-compatible HTTP server
serving a DP4-EP4 model (for example DeepSeek-V4.1-Flash-1017 with
``--dp-ep --ep-dispatch-codec mxfp8 --ep-combine-codec mxfp8`` and dual-catalog
``--dp-ep-narrow-max-fleet-concurrency 32``).

A dual-catalog DP4-EP4 deployment routes low-concurrency traffic (fleet
concurrency ``<= narrow_cap``) to tensor-parallel ``narrow-*`` graphs that do
not execute ``PCIeEpAllToAll`` kernels. This driver uses that property to run a
serial ``narrow_baseline`` calibration check before forcing wide DP4-EP4
execution across four traffic regimes that mirror the conditions under which the
``b12x`` PCIe EP all-to-all graph-replay test fails:

- ``narrow_baseline``: serial C=1 calibration of all probe families on the
  tensor-parallel ``narrow-*`` path (zero ``PCIeEpAllToAll`` invocations).
- ``wide_symmetric``: C=48 (>32) concurrent verifiable requests to force
  Narrow-to-Wide escalation and establish a symmetric wide baseline.
- ``wide_hetero_split``: continuous wide decode (C=48) overlapped with
  staggered cold multi-chunk ``prefill4096`` requests (~6.5k tokens each) so
  ``HeteroSplit`` waves repeatedly swing ``ep_valid_tokens`` from thousands down
  to tens without any host-side scratch reset between graph replays.
- ``wide_zero_live_drain``: repeated burst-and-drain cycles (40 simultaneous
  requests where 37 short escalators finish in 1-2 steps while 1-3 asymmetric
  survivors remain on a strict subset of ranks), forcing 1-3 GPUs into
  ``ZeroLive`` (``live_local_tokens == 0``) inside wide DP4-EP4 waves during the
  cooldown and prefill-reset window.
- ``wide_high_concurrency``: C=112 concurrent verifiable requests + cold
  multi-chunk prefills to exercise large chained ``SplitSpeculative`` graphs
  (aliased draft EP ``topk=3`` followed immediately by target EP ``topk=6`` with
  no midpoint host sync).

Every wide request carries a unique leading ``RunTag`` nonce and unique seeded
payload so KV prefix caching never masks cold prefill or forces identical inputs
onto one rank. Every probe output is verified against an exact high-margin
ground truth (verbatim keyed table transform, multi-chunk vault extraction, and
canonical greedy interval-merge code check) to separate genuine token/state
corruption from benign ``mxfp8`` combine rounding on low-margin prose tokens.

Exit codes:
  0  Narrow calibration passed, wide DP4-EP4 execution was confirmed via
     ``/metrics`` (when available), and zero corruptions occurred.
  1  At least one corruption or serving error occurred in a wide DP4-EP4 stage
     after ``narrow_baseline`` passed.
  2  Setup, server reachability, ``narrow_baseline`` calibration, or wide-mode
     verification failed; results cannot establish clean wide execution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req_or_url: str | urllib.request.Request, *, timeout: float):
    raw_url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else req_or_url
    host = (urllib.parse.urlparse(raw_url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return _NO_PROXY_OPENER.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)

ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
IDENT_NAMES = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "omega",
    "sigma",
    "kappa",
    "theta",
    "lambda_",
    "zeta",
)
ALL_STAGES = (
    "narrow_baseline",
    "wide_symmetric",
    "wide_hetero_split",
    "wide_zero_live_drain",
    "wide_high_concurrency",
)
EFFORT_NONE = {"reasoning_effort": "none"}
KWARGS_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
EFFORT_REFUSAL = "reasoning_effort must be an integer from 1 through 100"

GREEDY_TASK = (
    "Below is a Python module. First explain step by step what `merge_intervals` returns for "
    "[(1,3),(2,6),(8,10),(15,18)] and why, then point out one bug or edge case in the module and give the fix.\n\n"
)
GREEDY_CORE = """def merge_intervals(xs):
    xs = sorted(xs)
    out = []
    for lo, hi in xs:
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out
"""

METRIC_LINE_RE = re.compile(r"^([A-Za-z_:][A-Za-z0-9_:]*)(\{[^}]*\})?\s+(\S+)$")
LABEL_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)="([^"]*)"')
FAULT_LINE_RE = re.compile(r"\b(FAIL|FATAL|ERROR|panic|CUDA|abort|fault)\b", re.I)
FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.S | re.I)
NONFINITE_TOKEN_RE = re.compile(r"\b(?:NaN|-?Infinity|inf)\b")


@dataclass(frozen=True)
class ProbeSpec:
    stage: str
    family: str
    probe_id: str
    nonce: str
    prompt: str
    max_tokens: int
    expected: dict


@dataclass
class ProbeResult:
    stage: str
    family: str
    probe_id: str
    nonce: str
    ok: bool
    verdict: str
    detail: str
    http_status: int | None
    seconds: float
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    sha256: str
    repetition: float
    content_len: int
    reasoning_len: int
    raw_content: str | None = None


def repetition_ratio(text: str) -> float:
    toks = text.split()
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[j : j + 4]) for j in range(len(toks) - 3)]
    return round(1.0 - len(set(grams)) / len(grams), 4)


def detect_hard_text_anomaly(
    text: str, *, rep_limit: float = 0.55, check_nonfinite: bool = True
) -> str | None:
    if not text or not text.strip():
        return "empty_content"
    if "\ufffd" in text:
        return "utf8_replacement_char"
    if check_nonfinite and NONFINITE_TOKEN_RE.search(text):
        return "nonfinite_literal"
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\n", "\r", "\t"):
            return f"control_char_0x{code:02x}"
    rep = repetition_ratio(text)
    if rep > rep_limit:
        return f"repetition_collapse:{rep:.3f}"
    return None


def _reject_json_constant(token: str):
    raise ValueError(f"nonfinite_json_constant:{token}")


def _rand_code(rng: random.Random, length: int = 8) -> str:
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def make_table_json_probe(
    *,
    stage: str,
    probe_id: str,
    seed: int,
    rows: int = 10,
) -> ProbeSpec:
    rng = random.Random(seed)
    nonce = f"{stage}-{probe_id}-{_rand_code(rng, 8)}"
    expected_rows = []
    lines = []
    for i in range(1, rows + 1):
        rid = f"R{i:02d}"
        code = _rand_code(rng, 8)
        base = rng.randint(10, 89)
        expected_rows.append({"id": rid, "code": code, "val": base + 100})
        lines.append(f"{rid} | code={code} | base={base}")
    prompt = (
        f"RunTag: {nonce}\n"
        f"Transform every row below into a JSON array of {rows} objects in the exact same order.\n"
        'For each row, set "id" to the row id, "code" to the exact 8-character code, '
        'and "val" to the integer base + 100.\n'
        "Return ONLY the raw JSON array with no markdown code fences and no extra text.\n\n"
        "Rows:\n" + "\n".join(lines)
    )
    return ProbeSpec(
        stage=stage,
        family="table_json",
        probe_id=probe_id,
        nonce=nonce,
        prompt=prompt,
        max_tokens=max(280, rows * 32),
        expected={"rows": expected_rows},
    )


def make_long_needle_probe(
    *,
    stage: str,
    probe_id: str,
    seed: int,
    target_words: int = 3400,
) -> ProbeSpec:
    """Build a cold multi-chunk (~6k-7.5k token) listing with 6 vault keys across chunks."""
    rng = random.Random(seed)
    nonce = f"{stage}-{probe_id}-{_rand_code(rng, 8)}"
    keys = [f"K{i}" for i in range(1, 7)]
    vault = {k: _rand_code(rng, 8) for k in keys}
    blocks: list[str] = []
    words = 0
    idx = 0
    while words < target_words:
        fn_a = rng.choice(IDENT_NAMES)
        fn_b = rng.choice(IDENT_NAMES)
        k1 = rng.randrange(3, 97)
        k2 = rng.randrange(5, 89)
        tag = _rand_code(rng, 6)
        block = (
            f"def mod_{idx}_{fn_a}_{tag}(items, {fn_b}={k1}):\n"
            f"    acc = {k2}\n"
            f"    for pos, val in enumerate(items):\n"
            f"        acc = (acc + (val * {fn_b}) + pos) % {k1 + k2 + 11}\n"
            f"    return acc\n"
        )
        blocks.append(block)
        words += len(block.split())
        idx += 1

    # Insert 6 unique markers across chunk 0 (<4096 tok) and chunk 1 (>=4096 tok).
    fractions = (0.10, 0.26, 0.42, 0.58, 0.74, 0.90)
    for key, frac in reversed(list(zip(keys, fractions))):
        pos = max(0, min(len(blocks), int(len(blocks) * frac)))
        blocks.insert(pos, f"# VAULT_RECORD {key} = {vault[key]}\n")

    prompt = (
        f"RunTag: {nonce}\n"
        "Below is a Python module listing containing six `# VAULT_RECORD K1 = ...` through "
        "`# VAULT_RECORD K6 = ...` comments.\n"
        "```python\n"
        + "\n".join(blocks)
        + "```\n\n"
        'Extract all six VAULT_RECORD codes and return ONLY a single raw JSON object with keys '
        '"K1", "K2", "K3", "K4", "K5", "K6" mapped to their exact 8-character codes. '
        "No markdown code fences and no extra text."
    )
    return ProbeSpec(
        stage=stage,
        family="long_needle",
        probe_id=probe_id,
        nonce=nonce,
        prompt=prompt,
        max_tokens=192,
        expected={"vault": vault},
    )


def make_greedy_code_probe(
    *,
    stage: str,
    probe_id: str,
    words: int = 200,
    max_tokens: int = 192,
    nonce_tag: str | None = None,
) -> ProbeSpec:
    rng = random.Random(20261213 + words)
    body = [GREEDY_CORE]
    n = len((GREEDY_TASK + GREEDY_CORE).split())
    i = 0
    while n < words:
        f, g = rng.choice(IDENT_NAMES), rng.choice(IDENT_NAMES)
        k = rng.randrange(2, 97)
        fn = (
            f"def helper_{i}_{f}(values, {g}={k}):\n"
            f"    total = 0\n"
            f"    for v in values:\n"
            f"        total += (v * {g}) % {k + 3}\n"
            f"    return total\n"
        )
        body.append(fn)
        n += len(fn.split())
        i += 1
    prefix = f"# RunTag: {nonce_tag}\n" if nonce_tag else ""
    prompt = GREEDY_TASK + "```python\n" + prefix + "\n".join(body) + "```"
    return ProbeSpec(
        stage=stage,
        family="greedy_code",
        probe_id=probe_id,
        nonce=nonce_tag or "canonical-200w",
        prompt=prompt,
        max_tokens=max_tokens,
        expected={"intervals": [(1, 6), (8, 10), (15, 18)]},
    )


def make_escalator_short_probe(
    *,
    stage: str,
    probe_id: str,
    seed: int,
) -> ProbeSpec:
    rng = random.Random(seed)
    nonce = f"{stage}-{probe_id}-{_rand_code(rng, 8)}"
    num = rng.randint(100, 999)
    prompt = f"RunTag: {nonce}\nReply with exactly: OK {num}"
    return ProbeSpec(
        stage=stage,
        family="escalator_short",
        probe_id=probe_id,
        nonce=nonce,
        prompt=prompt,
        max_tokens=12,
        expected={"num": str(num)},
    )


def _strip_optional_fence(text: str) -> tuple[str, bool]:
    stripped = text.strip()
    m = FENCE_RE.match(stripped)
    if m:
        return m.group(1).strip(), True
    return stripped, False


def verify_probe(
    spec: ProbeSpec,
    content: str,
    *,
    greedy_min_len: int | None = None,
) -> tuple[bool, str, str]:
    """Return ``(ok, verdict, detail)`` for a completed probe response."""
    anomaly = detect_hard_text_anomaly(
        content,
        rep_limit=0.50 if spec.family == "greedy_code" else 0.55,
        check_nonfinite=(spec.family != "greedy_code"),
    )
    if anomaly is not None:
        return False, "corrupt_anomaly", anomaly

    if spec.family == "table_json":
        payload, fenced = _strip_optional_fence(content)
        try:
            parsed = json.loads(payload, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return False, "corrupt_syntax", f"json_decode:{exc}"
        if not isinstance(parsed, list):
            return False, "corrupt_syntax", f"expected_list_got_{type(parsed).__name__}"
        expected_rows = spec.expected["rows"]
        if len(parsed) != len(expected_rows):
            return (
                False,
                "corrupt_data",
                f"row_count_mismatch:got={len(parsed)},exp={len(expected_rows)}",
            )
        for idx, (got, exp) in enumerate(zip(parsed, expected_rows)):
            if not isinstance(got, dict):
                return False, "corrupt_syntax", f"row_{idx}_not_object"
            got_id = got.get("id")
            got_code = got.get("code")
            got_val = got.get("val")
            if (
                got_id != exp["id"]
                or got_code != exp["code"]
                or type(got_val) is not int
                or got_val != exp["val"]
            ):
                return (
                    False,
                    "corrupt_data",
                    f"row_{idx}_mismatch:got={got!r},exp={exp!r}",
                )
        return True, ("format_ok_exact" if fenced else "exact_ok"), "ok"

    if spec.family == "long_needle":
        payload, fenced = _strip_optional_fence(content)
        try:
            parsed = json.loads(payload, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return False, "corrupt_syntax", f"json_decode:{exc}"
        if not isinstance(parsed, dict):
            return False, "corrupt_syntax", f"expected_object_got_{type(parsed).__name__}"
        vault = spec.expected["vault"]
        for key, exp_code in vault.items():
            got_code = parsed.get(key)
            if got_code != exp_code:
                return (
                    False,
                    "corrupt_data",
                    f"key_{key}_mismatch:got={got_code!r},exp={exp_code!r}",
                )
        extra = sorted(set(parsed.keys()) - set(vault.keys()))
        if extra:
            return False, "corrupt_data", f"unexpected_keys:{extra}"
        return True, ("format_ok_exact" if fenced else "exact_ok"), "ok"

    if spec.family == "greedy_code":
        if greedy_min_len is not None and len(content) < greedy_min_len:
            return (
                False,
                "corrupt_truncated",
                f"len={len(content)}<min={greedy_min_len}",
            )
        for lo, hi in spec.expected["intervals"]:
            pat = rf"[\(\[]\s*{lo}\s*,\s*{hi}\s*[\)\]]"
            if not re.search(pat, content):
                return False, "corrupt_data", f"missing_interval:({lo},{hi})"
        return True, "exact_ok", "ok"

    if spec.family == "escalator_short":
        num = spec.expected["num"]
        if num not in content:
            return False, "corrupt_data", f"missing_num:{num}:got={content.strip()[:60]!r}"
        return True, "exact_ok", "ok"

    raise ValueError(f"unknown probe family: {spec.family}")


def parse_prometheus(text: str) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    out: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = METRIC_LINE_RE.match(line.strip())
        if not m:
            continue
        name, raw_labels, raw_val = m.groups()
        try:
            val = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        labels = tuple(sorted(LABEL_RE.findall(raw_labels or "")))
        out[(name, labels)] = val
    return out


def fetch_metrics(base_url: str, timeout: float = 10.0) -> dict | None:
    try:
        with _urlopen(base_url + "/metrics", timeout=timeout) as resp:
            return parse_prometheus(resp.read().decode(errors="replace"))
    except (OSError, urllib.error.URLError, ValueError):
        return None


def summarize_metrics_delta(
    before: dict | None,
    after: dict | None,
    *,
    peak_active: int,
    peak_decode_lanes: int,
) -> dict:
    if before is None or after is None:
        return {
            "available": False,
            "peak_active_requests": peak_active,
            "peak_active_decode_lanes": peak_decode_lanes,
        }

    def delta(name: str, label_filter: dict[str, str] | None = None) -> float:
        total = 0.0
        for (m_name, labels), a_val in after.items():
            if m_name != name:
                continue
            ld = dict(labels)
            if label_filter and any(ld.get(k) != v for k, v in label_filter.items()):
                continue
            total += max(0.0, a_val - before.get((m_name, labels), 0.0))
        return total

    graph_launches = {}
    for kind in ("prefill", "speculative", "decode", "mixed", "resume"):
        graph_launches[kind] = int(
            round(delta("flare_graph_launches_total", {"kind": kind}))
        )

    spec_rounds_total = 0
    spec_lane_rounds = 0
    spec_max_batch = 0
    for (m_name, labels), a_val in after.items():
        if m_name != "flare_speculative_rounds_total":
            continue
        d_val = int(round(max(0.0, a_val - before.get((m_name, labels), 0.0))))
        if d_val <= 0:
            continue
        ld = dict(labels)
        batch = int(ld.get("batch", "0") or 0)
        spec_rounds_total += d_val
        spec_lane_rounds += d_val * batch
        if batch > spec_max_batch:
            spec_max_batch = batch

    accepted_total = 0
    offered_total = 0
    per_depth_acc: dict[str, float | None] = {}
    for depth in ("1", "2", "3", "4", "5"):
        acc = int(
            round(
                delta(
                    "flare_speculative_drafts_total",
                    {"depth": depth, "outcome": "accepted"},
                )
            )
        )
        off = int(
            round(
                delta(
                    "flare_speculative_drafts_total",
                    {"depth": depth, "outcome": "offered"},
                )
            )
        )
        accepted_total += acc
        offered_total += off
        per_depth_acc[f"d{depth}"] = round(acc / off, 4) if off > 0 else None

    if offered_total == 0:
        acc_fallback = int(round(delta("flare_accepted_draft_tokens_total")))
        ver_fallback = int(round(delta("flare_verification_draft_tokens_total")))
        accepted_total = acc_fallback
        offered_total = ver_fallback

    hetero_hits = int(round(delta("flare_hetero_split_prestage_hits_total")))
    hetero_audits = int(round(delta("flare_hetero_split_prestage_audits_total")))
    hetero_fallbacks = int(round(delta("flare_hetero_split_prestage_fallbacks_total")))
    req_failed = int(round(delta("flare_requests_failed_total")))
    req_completed = int(round(delta("flare_requests_completed_total")))
    gen_tokens = int(round(delta("flare_generated_tokens_total")))
    prefill_tokens = int(round(delta("flare_prefill_tokens_total")))

    # Lower bound on DeepSeek-V4.1 target MoE PCIe EP all-to-all rounds (40 layers/graph).
    min_target_ep_rounds = 40 * (
        graph_launches["prefill"]
        + graph_launches["speculative"]
        + graph_launches["decode"]
        + graph_launches["mixed"]
    )
    return {
        "available": True,
        "peak_active_requests": peak_active,
        "peak_active_decode_lanes": peak_decode_lanes,
        "graph_launches": graph_launches,
        "min_target_ep_a2a_rounds_40layers": min_target_ep_rounds,
        "hetero_split_prestage_hits": hetero_hits,
        "hetero_split_prestage_audits": hetero_audits,
        "hetero_split_prestage_fallbacks": hetero_fallbacks,
        "speculative_rounds": spec_rounds_total,
        "speculative_lane_rounds": spec_lane_rounds,
        "speculative_max_batch": spec_max_batch,
        "speculative_accepted": accepted_total,
        "speculative_offered": offered_total,
        "speculative_acceptance": (
            round(accepted_total / offered_total, 4) if offered_total > 0 else None
        ),
        "speculative_acceptance_by_depth": per_depth_acc,
        "requests_completed_delta": req_completed,
        "requests_failed_delta": req_failed,
        "prefill_tokens_delta": prefill_tokens,
        "generated_tokens_delta": gen_tokens,
    }


class MetricsSampler:
    """Poll ``/metrics`` during a stage to record peak active fleet concurrency."""

    def __init__(self, base_url: str, interval_s: float = 0.08):
        self.base_url = base_url
        self.interval_s = interval_s
        self.peak_active = 0
        self.peak_decode_lanes = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = fetch_metrics(self.base_url, timeout=2.0)
            if snap is not None:
                self.samples += 1
                active = int(round(snap.get(("flare_active_requests", ()), 0.0)))
                lanes = int(round(snap.get(("flare_active_decode_lanes", ()), 0.0)))
                if active > self.peak_active:
                    self.peak_active = active
                if lanes > self.peak_decode_lanes:
                    self.peak_decode_lanes = lanes
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


def _post_chat(base_url: str, body: dict, timeout: float) -> tuple[int | None, dict | None, str | None]:
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with _urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        err_body = exc.read()[:600].decode(errors="replace")
        return exc.code, None, f"http_{exc.code}:{err_body}"
    except Exception as exc:  # noqa: BLE001
        return None, None, f"{type(exc).__name__}:{exc}"


def resolve_model_and_nothink(base_url: str, model_override: str | None, timeout: float) -> tuple[str, str, dict]:
    if model_override:
        model = model_override
    else:
        with _urlopen(base_url + "/v1/models", timeout=min(15.0, timeout)) as resp:
            models = json.loads(resp.read().decode("utf-8"))
        model = models["data"][0]["id"]

    probe_msg = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 4,
        "temperature": 0,
        "seed": 0,
        "stream": False,
    }
    status, _data, err = _post_chat(base_url, {**probe_msg, **EFFORT_NONE}, timeout=min(120.0, timeout))
    if status == 200:
        return model, "reasoning_effort=none", EFFORT_NONE
    if status == 400 and err and EFFORT_REFUSAL in err:
        status2, _data2, err2 = _post_chat(
            base_url, {**probe_msg, **KWARGS_OFF}, timeout=min(120.0, timeout)
        )
        if status2 == 200:
            return model, "chat_template_kwargs.enable_thinking=false", KWARGS_OFF
        raise RuntimeError(f"nothink probe failed on fallback: status={status2} err={err2}")
    raise RuntimeError(f"nothink probe failed: status={status} err={err}")


def run_probe(
    *,
    base_url: str,
    model: str,
    nothink_fields: dict,
    spec: ProbeSpec,
    timeout: float,
    greedy_min_len: int | None = None,
) -> ProbeResult:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": spec.prompt}],
        "max_tokens": spec.max_tokens,
        "temperature": 0,
        "seed": 0,
        "stream": False,
        **nothink_fields,
    }
    t0 = time.monotonic()
    status, data, err = _post_chat(base_url, body, timeout=timeout)
    elapsed = round(time.monotonic() - t0, 3)

    if status != 200 or data is None:
        return ProbeResult(
            stage=spec.stage,
            family=spec.family,
            probe_id=spec.probe_id,
            nonce=spec.nonce,
            ok=False,
            verdict="http_error",
            detail=err or f"unexpected_status:{status}",
            http_status=status,
            seconds=elapsed,
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason=None,
            sha256="",
            repetition=0.0,
            content_len=0,
            reasoning_len=0,
            raw_content=err,
        )

    try:
        choice = data["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish = choice.get("finish_reason")
        usage = data.get("usage") or {}
        prompt_toks = usage.get("prompt_tokens")
        comp_toks = usage.get("completion_tokens")
    except (KeyError, IndexError, TypeError) as exc:
        return ProbeResult(
            stage=spec.stage,
            family=spec.family,
            probe_id=spec.probe_id,
            nonce=spec.nonce,
            ok=False,
            verdict="corrupt_response_shape",
            detail=f"malformed_openai_reply:{exc}",
            http_status=status,
            seconds=elapsed,
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason=None,
            sha256="",
            repetition=0.0,
            content_len=0,
            reasoning_len=0,
            raw_content=json.dumps(data)[:1200],
        )

    ok, verdict, detail = verify_probe(spec, content, greedy_min_len=greedy_min_len)
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    return ProbeResult(
        stage=spec.stage,
        family=spec.family,
        probe_id=spec.probe_id,
        nonce=spec.nonce,
        ok=ok,
        verdict=verdict,
        detail=detail,
        http_status=status,
        seconds=elapsed,
        prompt_tokens=prompt_toks,
        completion_tokens=comp_toks,
        finish_reason=finish,
        sha256=digest,
        repetition=repetition_ratio(content),
        content_len=len(content),
        reasoning_len=len(reasoning),
        raw_content=None if ok else content[:4000],
    )


def _execute_concurrent(
    specs: list[ProbeSpec],
    *,
    base_url: str,
    model: str,
    nothink_fields: dict,
    timeout: float,
    max_workers: int,
    greedy_min_len: int | None,
    stagger_s: float = 0.0,
) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs: list[Future[ProbeResult]] = []
        for idx, spec in enumerate(specs):
            if stagger_s > 0.0 and idx > 0:
                time.sleep(stagger_s)
            futs.append(
                pool.submit(
                    run_probe,
                    base_url=base_url,
                    model=model,
                    nothink_fields=nothink_fields,
                    spec=spec,
                    timeout=timeout,
                    greedy_min_len=greedy_min_len,
                )
            )
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: r.probe_id)
    return results


def run_narrow_baseline(args, model: str, nothink: dict) -> list[ProbeResult]:
    stage = "narrow_baseline"
    specs = [
        make_table_json_probe(
            stage=stage, probe_id=f"tbl-{i:02d}", seed=args.seed + 100 + i, rows=args.table_rows
        )
        for i in range(4)
    ] + [
        make_long_needle_probe(
            stage=stage, probe_id=f"lng-{i:02d}", seed=args.seed + 200 + i, target_words=args.long_words
        )
        for i in range(2)
    ] + [
        make_greedy_code_probe(stage=stage, probe_id=f"grd-{i:02d}") for i in range(2)
    ]
    out: list[ProbeResult] = []
    for spec in specs:
        out.append(
            run_probe(
                base_url=args.url,
                model=model,
                nothink_fields=nothink,
                spec=spec,
                timeout=args.timeout,
                greedy_min_len=None,
            )
        )
    return out


def run_wide_symmetric(args, model: str, nothink: dict, greedy_min_len: int | None) -> list[ProbeResult]:
    stage = "wide_symmetric"
    n_total = max(args.wide_concurrency, args.narrow_cap + 8)
    n_greedy = min(4, max(1, n_total // 12))
    n_table = n_total - n_greedy
    specs = [
        make_table_json_probe(
            stage=stage, probe_id=f"tbl-{i:03d}", seed=args.seed + 1000 + i, rows=args.table_rows
        )
        for i in range(n_table)
    ] + [
        make_greedy_code_probe(
            stage=stage,
            probe_id=f"grd-{i:03d}",
            nonce_tag=None if i == 0 else f"{stage}-{i:03d}",
        )
        for i in range(n_greedy)
    ]
    return _execute_concurrent(
        specs,
        base_url=args.url,
        model=model,
        nothink_fields=nothink,
        timeout=args.timeout,
        max_workers=n_total,
        greedy_min_len=greedy_min_len,
    )


def run_wide_hetero_split(args, model: str, nothink: dict, greedy_min_len: int | None) -> list[ProbeResult]:
    """Maintain continuous wide decode (>narrow_cap) overlapped with staggered cold prefill4096."""
    stage = "wide_hetero_split"
    decode_workers = max(args.hetero_concurrency, args.narrow_cap + 8)
    total_long = max(1, args.hetero_rounds * args.hetero_long_per_round)
    total_decode = decode_workers * args.hetero_rounds

    decode_queue: list[ProbeSpec] = []
    for i in range(total_decode):
        if i % 20 == 19:
            decode_queue.append(
                make_greedy_code_probe(
                    stage=stage,
                    probe_id=f"grd-{i:04d}",
                    nonce_tag=None if i == 19 else f"{stage}-{i:04d}",
                )
            )
        else:
            decode_queue.append(
                make_table_json_probe(
                    stage=stage,
                    probe_id=f"tbl-{i:04d}",
                    seed=args.seed + 10000 + i,
                    rows=args.table_rows,
                )
            )
    long_specs = [
        make_long_needle_probe(
            stage=stage,
            probe_id=f"lng-{i:04d}",
            seed=args.seed + 20000 + i,
            target_words=args.long_words,
        )
        for i in range(total_long)
    ]

    q_lock = threading.Lock()
    q_idx = [0]
    decode_results: list[ProbeResult] = []
    res_lock = threading.Lock()

    def _decode_worker() -> None:
        while True:
            with q_lock:
                if q_idx[0] >= len(decode_queue):
                    return
                spec = decode_queue[q_idx[0]]
                q_idx[0] += 1
            res = run_probe(
                base_url=args.url,
                model=model,
                nothink_fields=nothink,
                spec=spec,
                timeout=args.timeout,
                greedy_min_len=greedy_min_len,
            )
            with res_lock:
                decode_results.append(res)

    long_results: list[ProbeResult] = []
    long_pool_workers = min(6, total_long)

    def _long_injector() -> None:
        with ThreadPoolExecutor(max_workers=long_pool_workers) as lpool:
            lfuts: list[Future[ProbeResult]] = []
            for idx, spec in enumerate(long_specs):
                if idx > 0 and args.hetero_stagger_s > 0.0:
                    # Stagger arrivals so 1-2 ranks hit prefill4096 while siblings decode.
                    time.sleep(
                        args.hetero_stagger_s
                        if (idx % 2 == 1)
                        else args.hetero_stagger_s * 2.0
                    )
                lfuts.append(
                    lpool.submit(
                        run_probe,
                        base_url=args.url,
                        model=model,
                        nothink_fields=nothink,
                        spec=spec,
                        timeout=args.timeout,
                        greedy_min_len=greedy_min_len,
                    )
                )
            for fut in as_completed(lfuts):
                long_results.append(fut.result())

    threads = [threading.Thread(target=_decode_worker) for _ in range(decode_workers)]
    inj_thread = threading.Thread(target=_long_injector)
    for t in threads:
        t.start()
    if args.hetero_stagger_s > 0.0:
        time.sleep(min(0.05, args.hetero_stagger_s))
    inj_thread.start()
    for t in threads:
        t.join()
    inj_thread.join()

    combined = decode_results + long_results
    combined.sort(key=lambda r: r.probe_id)
    return combined


def run_wide_zero_live_drain(args, model: str, nothink: dict, greedy_min_len: int | None) -> list[ProbeResult]:
    """Repeatedly escalate >narrow_cap then rapidly drain to 1-3 survivors so 1-3 GPUs hit ZeroLive."""
    stage = "wide_zero_live_drain"
    burst_total = max(args.drain_burst, args.narrow_cap + 8)
    max_surv = max(1, min(3, args.drain_survivors))
    survivor_pattern = [3, 2, 1][:max_surv] if max_surv >= 2 else [1]
    all_results: list[ProbeResult] = []

    for cyc in range(args.drain_cycles):
        n_surv = survivor_pattern[cyc % len(survivor_pattern)]
        n_esc = max(1, burst_total - n_surv)
        immediate_specs: list[ProbeSpec] = [
            make_escalator_short_probe(
                stage=stage,
                probe_id=f"c{cyc:02d}-esc-{e_idx:03d}",
                seed=args.seed + 40000 + cyc * 1000 + e_idx,
            )
            for e_idx in range(n_esc)
        ]
        # Primary survivor: cold multi-chunk prefill4096 (resets decode-only downshift streak).
        immediate_specs.append(
            make_long_needle_probe(
                stage=stage,
                probe_id=f"c{cyc:02d}-lng-00",
                seed=args.seed + 30000 + cyc * 100,
                target_words=args.long_words,
            )
        )
        delayed_specs: list[ProbeSpec] = []
        for s_idx in range(1, n_surv):
            if s_idx == 1:
                immediate_specs.append(
                    make_table_json_probe(
                        stage=stage,
                        probe_id=f"c{cyc:02d}-tbl-{s_idx:02d}",
                        seed=args.seed + 30000 + cyc * 100 + s_idx,
                        rows=args.table_rows,
                    )
                )
            else:
                # Arrive after escalators finish to trigger another prefill4096 while peers sit ZeroLive.
                delayed_specs.append(
                    make_long_needle_probe(
                        stage=stage,
                        probe_id=f"c{cyc:02d}-lng-{s_idx:02d}",
                        seed=args.seed + 30000 + cyc * 100 + s_idx,
                        target_words=args.long_words,
                    )
                )
        with ThreadPoolExecutor(max_workers=len(immediate_specs) + len(delayed_specs)) as pool:
            futs: list[Future[ProbeResult]] = [
                pool.submit(
                    run_probe,
                    base_url=args.url,
                    model=model,
                    nothink_fields=nothink,
                    spec=spec,
                    timeout=args.timeout,
                    greedy_min_len=greedy_min_len,
                )
                for spec in immediate_specs
            ]
            if delayed_specs:
                if args.drain_stagger_s > 0.0:
                    time.sleep(args.drain_stagger_s)
                for spec in delayed_specs:
                    futs.append(
                        pool.submit(
                            run_probe,
                            base_url=args.url,
                            model=model,
                            nothink_fields=nothink,
                            spec=spec,
                            timeout=args.timeout,
                            greedy_min_len=greedy_min_len,
                        )
                    )
            for fut in as_completed(futs):
                all_results.append(fut.result())
    all_results.sort(key=lambda r: r.probe_id)
    return all_results


def run_wide_high_concurrency(args, model: str, nothink: dict, greedy_min_len: int | None) -> list[ProbeResult]:
    stage = "wide_high_concurrency"
    total = max(args.high_concurrency, args.narrow_cap + 16)
    n_long = min(8, max(2, total // 14))
    n_greedy = min(8, max(2, total // 14))
    n_table = max(1, total - n_long - n_greedy)
    specs = (
        [
            make_table_json_probe(
                stage=stage,
                probe_id=f"tbl-{i:04d}",
                seed=args.seed + 50000 + i,
                rows=args.table_rows,
            )
            for i in range(n_table)
        ]
        + [
            make_long_needle_probe(
                stage=stage,
                probe_id=f"lng-{i:04d}",
                seed=args.seed + 60000 + i,
                target_words=args.long_words,
            )
            for i in range(n_long)
        ]
        + [
            make_greedy_code_probe(
                stage=stage,
                probe_id=f"grd-{i:04d}",
                nonce_tag=None if i == 0 else f"{stage}-{i:04d}",
            )
            for i in range(n_greedy)
        ]
    )
    return _execute_concurrent(
        specs,
        base_url=args.url,
        model=model,
        nothink_fields=nothink,
        timeout=args.timeout,
        max_workers=total,
        greedy_min_len=greedy_min_len,
    )


def summarize_stage(
    stage: str,
    results: list[ProbeResult],
    metrics_delta: dict,
    elapsed_s: float,
) -> dict:
    by_family: dict[str, dict[str, int]] = {}
    verdicts: dict[str, int] = {}
    long_prompt_toks: list[int] = []
    canonical_hashes: list[str] = []
    corrupt_examples: list[dict] = []

    for r in results:
        fam = by_family.setdefault(r.family, {"total": 0, "ok": 0, "corrupt": 0})
        fam["total"] += 1
        if r.ok:
            fam["ok"] += 1
        else:
            fam["corrupt"] += 1
            if len(corrupt_examples) < 10:
                corrupt_examples.append(
                    {
                        "probe_id": r.probe_id,
                        "family": r.family,
                        "verdict": r.verdict,
                        "detail": r.detail,
                        "finish_reason": r.finish_reason,
                        "prompt_tokens": r.prompt_tokens,
                        "completion_tokens": r.completion_tokens,
                    }
                )
        verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1
        if r.family == "long_needle" and r.prompt_tokens is not None:
            long_prompt_toks.append(r.prompt_tokens)
        if r.family == "greedy_code" and r.nonce == "canonical-200w" and r.sha256:
            canonical_hashes.append(r.sha256)

    total = len(results)
    corrupt = sum(1 for r in results if not r.ok)
    return {
        "stage": stage,
        "elapsed_s": round(elapsed_s, 2),
        "total_requests": total,
        "ok_requests": total - corrupt,
        "corrupt_requests": corrupt,
        "verdicts": verdicts,
        "by_family": by_family,
        "long_needle_prompt_tokens": (
            {"min": min(long_prompt_toks), "max": max(long_prompt_toks)}
            if long_prompt_toks
            else None
        ),
        "canonical_greedy_sha256s": canonical_hashes,
        "corrupt_examples": corrupt_examples,
        "metrics": metrics_delta,
    }


def scan_server_log_faults(path: Path | None, start_offset: int) -> tuple[int, list[str]]:
    if path is None or not path.exists():
        return 0, []
    with path.open("rb") as fh:
        fh.seek(start_offset)
        tail = fh.read().decode(errors="replace")
    faults = [ln.strip()[:240] for ln in tail.splitlines() if FAULT_LINE_RE.search(ln)]
    return len(faults), faults[:10]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8011", help="Flare server origin (no /v1)")
    ap.add_argument("--out", required=True, help="Output directory for results.jsonl and summary.json")
    ap.add_argument("--model", default=None, help="Model ID (default: first entry from /v1/models)")
    ap.add_argument(
        "--narrow-cap",
        type=int,
        default=32,
        help="Dual-catalog narrow max fleet concurrency (32 for Export 3; 0 for pure wide)",
    )
    ap.add_argument("--wide-concurrency", type=int, default=48)
    ap.add_argument("--hetero-concurrency", type=int, default=48)
    ap.add_argument("--hetero-rounds", type=int, default=4)
    ap.add_argument("--hetero-long-per-round", type=int, default=4)
    ap.add_argument("--hetero-stagger-s", type=float, default=0.12)
    ap.add_argument("--drain-cycles", type=int, default=8)
    ap.add_argument("--drain-burst", type=int, default=40)
    ap.add_argument("--drain-survivors", type=int, default=3)
    ap.add_argument("--drain-stagger-s", type=float, default=0.20)
    ap.add_argument("--high-concurrency", type=int, default=112)
    ap.add_argument("--long-words", type=int, default=3400)
    ap.add_argument("--table-rows", type=int, default=10)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument(
        "--stages",
        default=",".join(ALL_STAGES),
        help=f"Comma-separated stages to run from: {','.join(ALL_STAGES)}",
    )
    ap.add_argument("--server-log", default=None, help="Optional Flare server.log path for fault scan")
    ap.add_argument(
        "--metrics-poll-s",
        type=float,
        default=0.08,
        help="Interval in seconds for background /metrics active-request polling",
    )
    ap.add_argument(
        "--allow-unproven-wide",
        action="store_true",
        help="Do not exit 2 when /metrics is absent or peak_active <= narrow_cap",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.url = args.url.rstrip("/")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        print(f"ERROR: unknown stage(s): {unknown}", file=sys.stderr)
        return 2

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "summary.json"

    server_log_path = Path(args.server_log) if args.server_log else None
    log_start_offset = server_log_path.stat().st_size if (server_log_path and server_log_path.exists()) else 0

    try:
        model, nothink_style, nothink_fields = resolve_model_and_nothink(
            args.url, args.model, args.timeout
        )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: server probe failed against {args.url}: {exc}", file=sys.stderr)
        return 2

    print(
        f"[repro] url={args.url} model={model} nothink={nothink_style} stages={stages}",
        flush=True,
    )

    stage_summaries: list[dict] = []
    greedy_min_len: int | None = None
    narrow_failed = False

    with results_path.open("w", encoding="utf-8") as fh:
        for stage in stages:
            m_before = fetch_metrics(args.url)
            sampler = MetricsSampler(args.url, interval_s=args.metrics_poll_s)
            sampler.start()
            t0 = time.monotonic()
            try:
                if stage == "narrow_baseline":
                    stage_res = run_narrow_baseline(args, model, nothink_fields)
                elif stage == "wide_symmetric":
                    stage_res = run_wide_symmetric(args, model, nothink_fields, greedy_min_len)
                elif stage == "wide_hetero_split":
                    stage_res = run_wide_hetero_split(args, model, nothink_fields, greedy_min_len)
                elif stage == "wide_zero_live_drain":
                    stage_res = run_wide_zero_live_drain(args, model, nothink_fields, greedy_min_len)
                elif stage == "wide_high_concurrency":
                    stage_res = run_wide_high_concurrency(args, model, nothink_fields, greedy_min_len)
                else:
                    raise ValueError(f"unhandled stage {stage}")
            finally:
                elapsed = time.monotonic() - t0
                sampler.stop()
            m_after = fetch_metrics(args.url)

            for r in stage_res:
                fh.write(json.dumps(asdict(r), sort_keys=True) + "\n")
            fh.flush()

            if stage == "narrow_baseline":
                greedy_lens = [r.content_len for r in stage_res if r.family == "greedy_code" and r.ok]
                if greedy_lens:
                    greedy_min_len = max(40, int(min(greedy_lens) * 0.4))

            m_delta = summarize_metrics_delta(
                m_before,
                m_after,
                peak_active=sampler.peak_active,
                peak_decode_lanes=sampler.peak_decode_lanes,
            )
            st_summary = summarize_stage(stage, stage_res, m_delta, elapsed)
            stage_summaries.append(st_summary)

            print(
                f"[stage] {stage}: ok={st_summary['ok_requests']}/{st_summary['total_requests']} "
                f"corrupt={st_summary['corrupt_requests']} elapsed={st_summary['elapsed_s']}s "
                f"peak_active={m_delta.get('peak_active_requests')} "
                f"hetero_hits={m_delta.get('hetero_split_prestage_hits')} "
                f"ep_rounds_lb={m_delta.get('min_target_ep_a2a_rounds_40layers')} "
                f"spec_acc={m_delta.get('speculative_acceptance')}",
                flush=True,
            )

            if stage == "narrow_baseline" and st_summary["corrupt_requests"] > 0:
                narrow_failed = True
                break

    wide_stages = [s for s in stage_summaries if s["stage"] != "narrow_baseline"]
    wide_corrupt = sum(s["corrupt_requests"] for s in wide_stages)
    wide_total = sum(s["total_requests"] for s in wide_stages)
    wide_req_failed = sum(
        (s["metrics"].get("requests_failed_delta") or 0) for s in wide_stages
    )
    wide_peak_active = max(
        ((s["metrics"].get("peak_active_requests") or 0) for s in wide_stages),
        default=0,
    )
    wide_ep_rounds_lb = sum(
        (s["metrics"].get("min_target_ep_a2a_rounds_40layers") or 0) for s in wide_stages
    )
    wide_hetero_hits = sum(
        (s["metrics"].get("hetero_split_prestage_hits") or 0) for s in wide_stages
    )
    metrics_available = any(s["metrics"].get("available") for s in wide_stages)
    log_fault_count, log_fault_samples = scan_server_log_faults(
        server_log_path, log_start_offset
    )

    warnings: list[str] = []
    sym = next((s for s in wide_stages if s["stage"] == "wide_symmetric"), None)
    sym_acc = sym["metrics"].get("speculative_acceptance") if sym else None
    if sym_acc is not None:
        for s in wide_stages:
            acc = s["metrics"].get("speculative_acceptance")
            if acc is not None and (sym_acc - acc) > 0.25:
                warnings.append(
                    f"speculative_acceptance_drop:{s['stage']}={acc:.4f}_vs_wide_symmetric={sym_acc:.4f}"
                )
    for s in wide_stages:
        lpt = s.get("long_needle_prompt_tokens")
        if lpt is not None and lpt["min"] <= 4096:
            warnings.append(
                f"long_needle_below_4096_chunk:{s['stage']}_min_prompt_tokens={lpt['min']}"
            )

    wide_proven = True
    if wide_stages and not args.allow_unproven_wide:
        if not metrics_available:
            wide_proven = False
        elif args.narrow_cap > 0 and wide_peak_active <= args.narrow_cap:
            # Allow fallback proof if speculative_max_batch or hetero_split_prestage_hits
            # directly observed wide execution even when 80ms polling missed a brief peak.
            max_spec_batch = max(
                ((s["metrics"].get("speculative_max_batch") or 0) for s in wide_stages),
                default=0,
            )
            if wide_hetero_hits == 0 and max_spec_batch <= args.narrow_cap:
                wide_proven = False
        elif wide_ep_rounds_lb == 0:
            wide_proven = False

    if narrow_failed:
        overall_verdict = "NARROW_BASELINE_FAILED"
        exit_code = 2
    elif wide_corrupt > 0 or wide_req_failed > 0 or log_fault_count > 0:
        overall_verdict = "CORRUPTION_REPRODUCED"
        exit_code = 1
    elif not wide_proven:
        overall_verdict = "WIDE_MODE_UNPROVEN"
        exit_code = 2
    else:
        overall_verdict = "CLEAN_NO_CORRUPTION"
        exit_code = 0

    summary = {
        "verdict": overall_verdict,
        "exit_code": exit_code,
        "url": args.url,
        "model": model,
        "nothink": nothink_style,
        "narrow_cap": args.narrow_cap,
        "wide_total_requests": wide_total,
        "wide_corrupt_requests": wide_corrupt,
        "wide_server_requests_failed_delta": wide_req_failed,
        "wide_peak_active_requests": wide_peak_active,
        "wide_hetero_split_prestage_hits": wide_hetero_hits,
        "wide_min_target_ep_a2a_rounds_40layers": wide_ep_rounds_lb,
        "server_log_faults": log_fault_count,
        "server_log_fault_samples": log_fault_samples,
        "warnings": warnings,
        "stages": stage_summaries,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[verdict] {overall_verdict} (exit={exit_code}) "
        f"wide_corrupt={wide_corrupt}/{wide_total} "
        f"peak_active={wide_peak_active} hetero_hits={wide_hetero_hits} "
        f"ep_rounds_lb={wide_ep_rounds_lb} warnings={warnings}",
        flush=True,
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
