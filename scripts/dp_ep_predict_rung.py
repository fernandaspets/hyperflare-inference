#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""dp_ep_predict_rung.py — Fast CPU predictor for warm DP-EP multi-turn rungs.

Builds a compact token-prefix workload (from a directory of multi-turn agent
traces, a pre-built workload JSON, or a built-in synthetic multi-turn agent
pool) and replays it through Helios's ``dp_ep_trace_sim`` binary on CPU,
exercising the live ``RequestScheduler``, ``DpRouter``, ``decide_dp_ep_wave``,
``SplitDepthController``, and ``DpEpSplitWorldController`` in seconds.

Examples:
    # Quick synthetic C256/C512 prediction (no external trace files required)
    python3 scripts/dp_ep_predict_rung.py --synthetic --concurrency 256,512

    # Replay a real multi-turn trace directory at C512 (240 W and 450 W)
    python3 scripts/dp_ep_predict_rung.py --traces-dir /path/to/traces --replicate --concurrency 512

    # Compare before/after a scheduler or router change
    python3 scripts/dp_ep_predict_rung.py --synthetic --concurrency 512 --json /tmp/base.json
    python3 scripts/dp_ep_predict_rung.py --synthetic --concurrency 512 --diff /tmp/base.json
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SHARED_HEAD_TOKENS = 17_792
DEFAULT_PAGE_TOKENS = 128
DEFAULT_REQUEST_MAX_TOKENS = 8_192
HEAD0_OFFSET = -149
HEAD1_OFFSET = -9
REPLICA_SALT_TOKENS = 9


def _open_json(path: Path) -> Any:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _source_session(trace_id: str) -> str:
    base, sep, replica = trace_id.partition("~r")
    parts = base.split("-")
    if len(parts) >= 3 and len(parts[-1]) == 1 and parts[-1].isalpha():
        stem = "-".join(parts[:-1])
    else:
        stem = base
    return f"{stem}~r{replica}" if sep else stem


def _seeded_order(traces: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    def key(item: dict[str, Any]) -> str:
        raw = f"{seed}:{item['id']}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    return sorted(traces, key=key)


def load_traces_from_dir(
    traces_dir: Path,
    *,
    glob_pattern: str = "real-*.json.gz",
    min_pool: int = 0,
    replicate: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Loads multi-turn session traces from ``traces_dir`` into a SimWorkload dict."""
    paths = sorted(traces_dir.glob(glob_pattern))
    if not paths:
        paths = sorted(traces_dir.glob("*.json.gz")) + sorted(traces_dir.glob("*.json"))
        paths = [p for p in paths if p.name not in ("index.json", "spec.json")]
    if not paths:
        raise FileNotFoundError(f"no trace files found in {traces_dir} (pattern={glob_pattern!r})")

    index_meta: dict[str, dict[str, Any]] = {}
    index_path = traces_dir / "index.json"
    if index_path.is_file():
        idx_doc = _open_json(index_path)
        entries = idx_doc.get("traces", idx_doc) if isinstance(idx_doc, dict) else idx_doc
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, dict) and "id" in entry:
                    index_meta[str(entry["id"])] = entry
        elif isinstance(entries, dict):
            for k, v in entries.items():
                if isinstance(v, dict):
                    index_meta[str(k)] = v

    base_traces: list[dict[str, Any]] = []
    for path in paths:
        doc = _open_json(path)
        trace_id = str(doc.get("id") or path.name.removesuffix(".json.gz").removesuffix(".json"))
        meta = index_meta.get(trace_id, {})
        raw_turns = doc.get("turns") or []
        if not raw_turns:
            continue

        # Detect whether this trace uses the standard shared system+tools preamble.
        tools = doc.get("tools") or meta.get("tools")
        has_tools = bool(tools) if tools is not None else (
            int(raw_turns[0].get("recorded", raw_turns[0]).get("prompt_tokens", 0)) >= 12_000
        )
        shared_head = has_tools and int(
            raw_turns[0].get("recorded", raw_turns[0]).get("prompt_tokens", 0)
        ) >= 12_000
        offset = HEAD0_OFFSET if shared_head else HEAD1_OFFSET
        raw_req_max = meta.get("request_max_tokens")
        if isinstance(raw_req_max, list):
            raw_req_max = max((int(x) for x in raw_req_max if isinstance(x, (int, float))), default=DEFAULT_REQUEST_MAX_TOKENS)
        req_max = int(raw_req_max or DEFAULT_REQUEST_MAX_TOKENS)

        turns: list[dict[str, Any]] = []
        prev_prompt = 0
        for idx, t in enumerate(raw_turns):
            rec = t.get("recorded") if isinstance(t.get("recorded"), dict) else t
            raw_prompt = int(rec.get("prompt_tokens") or t.get("prompt_tokens") or 0)
            raw_out = int(
                rec.get("completion_tokens")
                or rec.get("output_tokens")
                or t.get("output_tokens")
                or 64
            )
            prompt_tokens = max(prev_prompt + 16, raw_prompt + offset) if raw_prompt > 0 else max(256, prev_prompt + 128)
            prev_prompt = prompt_tokens
            think_ms = float(t.get("think_ms") or 0.0)
            turns.append(
                {
                    "turn_index": int(t.get("turn_index", idx)),
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": max(1, raw_out),
                    "max_tokens": int(t.get("max_tokens") or req_max),
                    "think_ms": max(0.0, think_ms),
                }
            )

        base_traces.append(
            {
                "id": trace_id,
                "source_session": _source_session(trace_id),
                "replica_index": 0,
                "shared_head": shared_head,
                "session_boundary": DEFAULT_SHARED_HEAD_TOKENS if shared_head else 0,
                "has_tools": has_tools,
                "shared_prefix_key": None,
                "shared_prefix_tokens": 0,
                "turns": turns,
            }
        )

    if not base_traces:
        raise ValueError(f"no non-empty traces loaded from {traces_dir}")

    pool = list(base_traces)
    if replicate and min_pool > len(pool):
        copies = (min_pool + len(base_traces) - 1) // len(base_traces)
        for rep in range(1, copies):
            for base in base_traces:
                rep_id = f"{base['id']}~r{rep}"
                rep_turns = [
                    {
                        **turn,
                        "prompt_tokens": turn["prompt_tokens"] + REPLICA_SALT_TOKENS,
                    }
                    for turn in base["turns"]
                ]
                pool.append(
                    {
                        **base,
                        "id": rep_id,
                        "source_session": _source_session(rep_id),
                        "replica_index": rep,
                        "turns": rep_turns,
                    }
                )

    ordered = _seeded_order(pool, seed)
    return {
        "page_tokens": DEFAULT_PAGE_TOKENS,
        "shared_head_tokens": DEFAULT_SHARED_HEAD_TOKENS,
        "traces": ordered,
    }


def build_synthetic_workload(
    num_traces: int,
    *,
    turns_per_trace: int = 8,
    shared_head_tokens: int = DEFAULT_SHARED_HEAD_TOKENS,
    seed: int = 0,
) -> dict[str, Any]:
    """Generates a deterministic multi-turn agent-trace pool with shared system+tools head."""
    rng = random.Random(seed)
    traces: list[dict[str, Any]] = []
    for i in range(max(1, num_traces)):
        shared_head = (i % 20) != 19
        boundary = shared_head_tokens if shared_head else 0
        prompt = (boundary + rng.randint(256, 3_072)) if shared_head else rng.randint(512, 2_048)
        turns: list[dict[str, Any]] = []
        for t in range(turns_per_trace):
            out_tok = rng.choice([64, 96, 128, 192, 256, 384, 512])
            turns.append(
                {
                    "turn_index": t,
                    "prompt_tokens": prompt,
                    "output_tokens": out_tok,
                    "max_tokens": DEFAULT_REQUEST_MAX_TOKENS,
                    "think_ms": 0.0 if t == 0 else float(rng.choice([10, 25, 50, 100])),
                }
            )
            # Tool response + prior assistant turn grows prompt monotonically.
            prompt += out_tok + rng.randint(192, 1_536)
        tid = f"synth-{i:04d}"
        traces.append(
            {
                "id": tid,
                "source_session": tid,
                "replica_index": 0,
                "shared_head": shared_head,
                "session_boundary": boundary,
                "has_tools": shared_head,
                "shared_prefix_key": None,
                "shared_prefix_tokens": 0,
                "turns": turns,
            }
        )
    return {
        "page_tokens": DEFAULT_PAGE_TOKENS,
        "shared_head_tokens": shared_head_tokens,
        "traces": traces,
    }


def ensure_sim_binary(explicit_bin: Path | None) -> Path:
    if explicit_bin is not None:
        if not explicit_bin.is_file():
            raise FileNotFoundError(f"--sim-bin not found: {explicit_bin}")
        return explicit_bin

    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", REPO_ROOT / "target"))
    candidate = target_dir / "release" / "dp_ep_trace_sim"
    cmd = [
        "cargo",
        "build",
        "--manifest-path",
        str(REPO_ROOT / "helios" / "Cargo.toml"),
        "--features",
        "runtime-core,server,test-tools",
        "--bin",
        "dp_ep_trace_sim",
        "--release",
        "--offline",
        "--locked",
    ]
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(target_dir)
    subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, check=True)
    if not candidate.is_file():
        raise RuntimeError(f"expected compiled binary at {candidate}")
    return candidate


def run_single_rung(
    sim_bin: Path,
    workload_path: Path,
    concurrency: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    cmd = [
        str(sim_bin),
        "--input",
        str(workload_path),
        "--hardware-profile",
        args.hardware_profile,
        "--concurrency",
        str(concurrency),
        "--seconds",
        str(args.seconds),
        "--warm-turns",
        str(args.warm_turns),
        "--output-scale",
        str(args.output_scale),
        "--seed",
        str(args.seed),
    ]
    if args.no_warm:
        cmd.append("--no-warm")
    elif args.warm_full_pool or args.replicate:
        cmd.append("--warm-full-pool")
    if args.max_concurrency_per_rank is not None:
        cmd.extend(["--max-concurrency-per-rank", str(args.max_concurrency_per_rank)])
    if args.draft_tokens is not None:
        cmd.extend(["--draft-tokens", str(args.draft_tokens)])
    if args.kv_pages_per_rank:
        cmd.extend(["--kv-pages-per-rank", args.kv_pages_per_rank])
    if args.snapshots_per_rank is not None:
        cmd.extend(["--snapshots-per-rank", str(args.snapshots_per_rank)])
    if args.snapshot_alias_pages is not None:
        cmd.extend(["--snapshot-alias-pages", str(args.snapshot_alias_pages)])
    if args.no_split_spec:
        cmd.append("--no-split-spec")
    if args.no_narrow:
        cmd.append("--no-narrow")
    if args.no_coalesce:
        cmd.append("--no-coalesce")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"dp_ep_trace_sim failed (rc={proc.returncode}) for C{concurrency}:\n{proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def format_summary_table(
    reports: Sequence[dict[str, Any]],
    baseline_by_c: dict[int, dict[str, Any]] | None = None,
) -> str:
    lines: list[str] = []
    if baseline_by_c:
        lines.append(
            "| C | profile | tok/s (Δ vs base) | TTFT p50 ms (Δ%) | E2E p50 ms | lane dec p50 | cached % | KV free % | warm wall s | sim ms |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append(
            "| C | profile | tok/s | turns | TTFT p50/p95 ms | E2E p50 ms | lane dec p50 | cached % | KV free % | warm wall s | sim ms |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for r in reports:
        c = int(r["concurrency"])
        w = r["window"]
        warm = r["warm"]
        kv_free = warm["cache_at_open"]["kv_free_pct"]
        if baseline_by_c and c in baseline_by_c:
            bw = baseline_by_c[c]["window"]
            base_tps = float(bw["output_tok_s"])
            cur_tps = float(w["output_tok_s"])
            tps_pct = ((cur_tps - base_tps) / base_tps * 100.0) if base_tps > 0 else 0.0
            base_ttft = float(bw["ttft_p50_ms"])
            cur_ttft = float(w["ttft_p50_ms"])
            ttft_pct = ((cur_ttft - base_ttft) / base_ttft * 100.0) if base_ttft > 0 else 0.0
            lines.append(
                f"| C{c} | `{r['hardware_profile']}` | "
                f"{cur_tps:,.1f} ({tps_pct:+.1f}%) | "
                f"{cur_ttft:.1f} ({ttft_pct:+.1f}%) | "
                f"{w['e2e_p50_ms']:,.1f} | "
                f"{w['lane_decode_p50_tok_s']:.2f} | "
                f"{w['cached_pct']:.2f}% | "
                f"{kv_free:.1f}% | "
                f"{warm['wall_s']:.1f} | "
                f"{r['wall_compute_ms']:.0f} |"
            )
        else:
            lines.append(
                f"| C{c} | `{r['hardware_profile']}` | "
                f"{w['output_tok_s']:,.1f} | "
                f"{w['turns_completed']} | "
                f"{w['ttft_p50_ms']:.1f} / {w['ttft_p95_ms']:.1f} | "
                f"{w['e2e_p50_ms']:,.1f} | "
                f"{w['lane_decode_p50_tok_s']:.2f} | "
                f"{w['cached_pct']:.2f}% | "
                f"{kv_free:.1f}% | "
                f"{warm['wall_s']:.1f} | "
                f"{r['wall_compute_ms']:.0f} |"
            )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--traces-dir", type=Path, help="Directory of multi-turn *.json.gz trace files")
    src.add_argument("--workload-json", type=Path, help="Pre-built SimWorkload JSON file")
    src.add_argument("--synthetic", action="store_true", help="Use deterministic synthetic multi-turn agent pool")

    p.add_argument("--glob", default="real-*.json.gz", help="Glob pattern inside --traces-dir")
    p.add_argument("--replicate", action="store_true", help="Replicate & salt trace pool to cover max concurrency")
    p.add_argument("--synthetic-turns", type=int, default=8, help="Turns per trace when --synthetic is set")
    p.add_argument("--concurrency", default="512", help="Comma-separated fleet concurrencies (e.g. 256,512)")
    p.add_argument("--hardware-profile", default="dsv41-export1f-240w", help="Calibrated hardware profile name")
    p.add_argument("--seconds", type=float, default=90.0, help="Measured window duration in simulated seconds")
    p.add_argument("--warm-turns", type=int, default=2, help="Warm turns per trace before window opens")
    p.add_argument("--warm-full-pool", action="store_true", help="Replay every trace in pool to completion during warm pass")
    p.add_argument("--no-warm", action="store_true", help="Skip warm pass")
    p.add_argument("--output-scale", type=float, default=1.0, help="Scale factor for turn output tokens")
    p.add_argument("--seed", type=int, default=0, help="Deterministic seed")
    p.add_argument("--max-concurrency-per-rank", type=int, default=None)
    p.add_argument("--draft-tokens", type=int, default=None, help="Override speculative draft depth (1..=7)")
    p.add_argument("--kv-pages-per-rank", type=str, default=None)
    p.add_argument("--snapshots-per-rank", type=int, default=None)
    p.add_argument("--snapshot-alias-pages", type=int, default=None, help="KV pages aliased per snapshot slot (0 = un-aliased)")
    p.add_argument("--no-split-spec", action="store_true")
    p.add_argument("--no-narrow", action="store_true")
    p.add_argument("--no-coalesce", action="store_true")
    p.add_argument("--sim-bin", type=Path, default=None, help="Path to prebuilt dp_ep_trace_sim binary")
    p.add_argument("--json", type=Path, default=None, help="Write full JSON output to this file")
    p.add_argument("--diff", type=Path, default=None, help="Compare against a prior --json output file")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    concurrencies = [int(tok.strip()) for tok in args.concurrency.split(",") if tok.strip()]
    if not concurrencies or any(c <= 0 for c in concurrencies):
        raise ValueError(f"invalid --concurrency: {args.concurrency!r}")
    max_c = max(concurrencies)

    sim_bin = ensure_sim_binary(args.sim_bin)

    tmp_file: Path | None = None
    try:
        if args.workload_json is not None:
            workload_path = args.workload_json
        else:
            if args.synthetic:
                pool_size = max(max_c, int(max_c * 1.25))
                workload = build_synthetic_workload(
                    pool_size,
                    turns_per_trace=args.synthetic_turns,
                    seed=args.seed,
                )
            else:
                workload = load_traces_from_dir(
                    args.traces_dir,
                    glob_pattern=args.glob,
                    min_pool=max_c,
                    replicate=args.replicate,
                    seed=args.seed,
                )
            fd, tmp_name = tempfile.mkstemp(prefix="dp_ep_workload_", suffix=".json")
            os.close(fd)
            tmp_file = Path(tmp_name)
            tmp_file.write_text(json.dumps(workload), encoding="utf-8")
            workload_path = tmp_file

        reports = [run_single_rung(sim_bin, workload_path, c, args) for c in concurrencies]
    finally:
        if tmp_file is not None and tmp_file.exists():
            tmp_file.unlink()

    baseline_by_c: dict[int, dict[str, Any]] | None = None
    if args.diff is not None:
        base_doc = json.loads(args.diff.read_text(encoding="utf-8"))
        base_reports = base_doc.get("reports", [base_doc] if "concurrency" in base_doc else [])
        baseline_by_c = {int(r["concurrency"]): r for r in base_reports}

    print(format_summary_table(reports, baseline_by_c))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"reports": reports}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
