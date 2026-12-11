# Direct execution: reproducing model faults without Helios

`ignition debug-serve --direct` is a diagnostic Python execution path for
bisecting model-level faults; it is not for production serving or runtime
comparisons (use `ignition export` and `flare run CORE`). Only
`ignition debug-serve` accepts `--direct`, `--eager`, and `--graph-times`
(`--eager` and `--graph-times` require `--direct`). Every run prepares directly
from the checkpoint without exporting a core.

Bisect faults across four levels:

1. `flare run CORE` — native Helios scheduling, transport, and graph replay.
2. `ignition debug-serve MODEL --direct` — Python scheduler/packer replaying
   captured CUDA graphs on every rank (isolates Helios).
3. `ignition debug-serve MODEL --direct --eager` — invokes each graph's
   prepared forward directly (isolates graph capture/replay).
4. Add `--no-compile` to `--direct` or `--direct --eager` — runs uncompiled
   Python forwards (isolates Inductor compilation).

Both modes replay referenced startup tuning graphs before accepting requests,
agree on producer order and binding schemas, verify producer status, and freeze
bindings; `--eager` releases graph executables only after startup tuning ends.

## Usage

Run via `ignition` (recipe packages such as `hyperflare-recipes`) or
`ignition-core` (recipe-free core fixtures). Single-host and multi-host
([multi-host.md](multi-host.md)) usage:

```sh
.venv/bin/ignition debug-serve MODEL --gpus 0 --max-concurrency 8 --direct --graph-times times.json
.venv/bin/ignition debug-serve MODEL --gpus 0 --max-concurrency 8 --direct --eager --graph-times times.json

# Multi-host: peers learn execution mode from rank zero.
.venv/bin/ignition debug-serve MODEL --ranks 4 --rendezvous ADDR:PORT --gpus 0 --host 0.0.0.0 --direct
.venv/bin/ignition join ADDR:PORT --rank 1 --ranks 4
```

Preparation flags apply as without `--direct`; `--verbose` logs each step's
graph, row count, and GPU time. `--graph-times PATH` persists graph-replay
duration estimates every 10 s and on exit; `--eager` reads an existing file to
select decode rounds. The server answers non-streaming
`POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, and
`GET /metrics`, splitting `<think>` reasoning from content. Device errors
return HTTP 500 with `prepared model reported device error N` and
`flare_direct.device_error`. `/metrics` exposes
`flare_speculative_rounds_total{batch,width}` plus `flare_direct_*` counters,
and retired requests log one summary line on stderr. `/v1/models` exposes
`flare.core_parameters`; chat requests resolve `core_parameters` against
defaults and ranges before prefix lookup (verified by CPU tests and SM120 GPU
fixture tests in `tests/direct/test_core_parameters_cuda.py`).

## Design

- **Scheduler (`ignition/direct/scheduler.py`).** FIFO admission places a
  request in a free slot only when the page pool satisfies its full upfront
  reservation—`ceil(min(prompt + max_new_tokens + max_width - 1, context) / page_tokens) - shared + draft_pages`—unlike
  Helios's growable output page reservation (`helios/src/server/runtime.rs`).
  Pages are refcounted smallest-first. Admitted requests batch `init` or
  exact-prompt `restore` (followed by `resume`), alternate single-chunk prefill
  with decode rounds, and publish prompt-endpoint snapshots sharing full pages.
  When wide and `narrow-*` graphs share a prepared signature, `Layout.of`
  selects the narrow variant deterministically, including for exact-prompt
  resume, so catalog order never chooses a different execution arithmetic path.
- **Decode policy (`ignition/direct/policy.py`) and scheduling clock.**
  Rectangular decode-round selection mirrors Helios's `select_plan`
  (`helios/src/scheduler/policy.rs`,
  [scheduling-runtime-design.md](scheduling-runtime-design.md)) and service
  accounting (`helios/src/scheduler/service.rs`), verified by
  `tests/direct/test_helios_decode_rounds.py`. Unlike Helios—which retains
  stale costs and uses median replay observations with funded refresh
  ([duration estimates](scheduling-runtime-design.md#duration-estimates))—direct
  policy uses a 7/8 moving average expiring back to unmeasured after 30 s
  (`ESTIMATE_TTL_NS`), exploring unmeasured shapes first. The scheduling clock
  advances by slowest-rank graph time (and by wall time only while waiting for
  requests) so Python host overhead does not age requests or expire estimates.
- **Packing and execution (`ignition/direct/executor.py`).** Uploads follow the
  typed bindings in [the prepared model contract](../helios/model-contract.md),
  preserving unwritten device bytes and keying prefix hits by canonical
  `core_parameters`. Completion records validate before mutating state. Rank
  zero broadcasts steps over peer executor connections; ranks stage uploads on
  one stream, replay, check collective health, and time graphs with CUDA events
  after uploads. Rank zero alone reads completions; SIGINT/SIGTERM drains
  cleanly between steps.
- **Replay vs `--eager` divergences.** Eager mode preserves scheduling,
  packing, and completion handling, with four concrete differences:
  1. Replay uses fixed CUDA graph pool addresses; eager allocates temporaries
     from PyTorch's caching allocator at varying addresses, changing stale or
     uninitialized scratch behavior.
  2. Replay follows recorded graph dependencies without launch gaps; eager
     orders branches by Python stream/event launches, altering race timing.
  3. Collectives that self-order across streams or check transport health per
     call do so immediately in eager mode rather than under graph order with
     post-step checks.
  4. Eager wall time measures Python launch overhead and never feeds the
     scheduler. With `--graph-times`, eager replays saved durations on the cost
     model and clock (diverging only when acceptance or context-dependent times
     differ); without `--graph-times`, shapes stay unmeasured so decode rounds
     run widest verification for all decoding requests
     (`--no-mtp-adaptive-verification` fixes width in both modes).

## Limits

- Exact full-prompt prefix hits only (no partial prefixes, message boundaries,
  or terminal checkpoints); upfront full-output page reservation and 7/8 moving
  average with 30 s expiration rather than Helios's growable reservation,
  retained medians, and funded refresh.
- Single-step loop (no two-frame pipelining or mixed prefill/decode graphs)
  with fixed step-kind priority outside decode-round selection.
- No streaming, grammar masks, tool-call parsing, raw completions, Responses or
  Messages APIs, images, or copied proposals.
- Eager temporaries allocate from PyTorch's caching allocator after graphs
  release their pool, so large prefill chunks may need higher `[memory] reserve`.
- `--eager` requires a recipe populating `PreparedModel.forwards`; otherwise
  startup fails after preparation with
  `this recipe retains no prepared forwards; --eager requires them`.
