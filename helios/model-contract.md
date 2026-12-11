# Prepared model contract

Helios serves captured programs through one `ModelRuntime` and one `Server`.
Ignition recipes declare inputs, storage, frontend syntax, and capacities in a
typed Protobuf `ServingContract` (`DeploymentBody.contract` in payload cores;
`ModelIndex.contract` in legacy cores; see
[core carriers](../docs/runtime-core-design.md#2-the-preparation-boundary)).
`ModelContract` decodes to `model::PreparedContract` with no per-model native
implementation or model-name dispatch. Wire types live in
[proto/runtime_core.proto](proto/runtime_core.proto), physical transport in
[manifest.md](manifest.md), and loading/ownership in
[runtime-core-design.md](../docs/runtime-core-design.md).

## Ownership and bootstrap

Recipes in external packages such as
[`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)
declare semantic metadata alongside captured catalogs;
`ignition/preparation/contract.py` provides reusable declarations for shared
admission, sampling, state transfer, and paged-text components. Recipes may bind
multiple buffer names to one value source but cannot install native scheduling
or state-update code.

Build Helios with `server,runtime-core`. `NativeModel::load` selects graph
capacities, loads rank resources, and backs cache storage (`NativeModel::manifests`
exposes the resulting geometry); `Bootstrap::load` validates the contract and
loads tokenizer, chat template, and frontend settings; `Server::start` starts
workers and listener (`RankPeers::Threads` on one host, `RankPeers::Processes`
across hosts). The native owner retains graphs, CUDA contexts, weights, caches,
mapped allocations, and workspaces through confirmed drain, with no Python
calls, CUDA allocation, compilation, or capture during serving. Missing variants
or inconsistent contracts fail startup; out-of-capacity requests fail admission.

Signed deployment preparation metadata may declare `dp_ep = true` (and optional
`ep_hetero_recv_tokens`, `ep_max_local_tokens`, `ep_ping_pong`, and
`dp_ep_narrow_max_fleet_concurrency`) on a single-host multi-rank core
(`world_size >= 2`). For compatibility with earlier dual-catalog cores,
`parallelism_from_preparation` also accepts the `dp_ep_narrow_lanes` deployment
parameter when `dp_ep_narrow_max_fleet_concurrency` is absent or carries an
identical value, and rejects manifests where the two keys disagree or either is
malformed. `NativeModel::load` parses these into `ParallelismContract::DpEp`
(normalizing serialized output to `dp_ep_narrow_max_fleet_concurrency`), rejects
multi-host `dp_ep`, host prefix-cache offload with `dp_ep`, and a positive
narrow concurrency bound or `ep_ping_pong = true` without `dp_ep`, allocates an
independent per-rank Engram delivery queue backed by per-process deduplicated
read-only host weight and scale planes (`ResidentPlanes`), and
`ExecutionManifest::collective_class` classifies each graph structurally
(`RankLocal`, `EncoderOnly`, `FullMainOnly`, `DraftAndMain`). Single-strip
heterogeneous collective wave eligibility requires `ep_hetero_recv_tokens > 0`
(failing closed to homogeneous waves when `ep_hetero_recv_tokens == 0`) and uses
the declared `ep_max_local_tokens` strip cap when positive, `2047` when
`ep_ping_pong = true` omits `ep_max_local_tokens`, and the exporter default
`4096` otherwise.
Multi-rank DP-EP serving also rejects host-hashed Engram tables (tables lacking
a device request mailbox), non-empty `persistent_workers`, and mismatched
per-rank graph or tuning-graph catalogs at startup, and rejects
`prompt_logprobs` (`ScoredPrefill`) requests at admission. When
`dp_ep_narrow_max_fleet_concurrency > 0`, the deployment carries a `narrow-*`
compute graph family (`Prefill`, optional `TerminalPrefill` / packed prefill,
`Resume`, and `Speculative` or `Decode` up to
`dp_ep_narrow_max_fleet_concurrency` fleet-wide simultaneous requests) alongside
the wide catalog while sharing `Init`, `Restore`, `Snapshot`, and `Vision`;
load-time selection and catalog validation partition the wide and narrow
families independently, reject `narrow-*` graphs on non-dual-catalog cores, and
classify `narrow-resume*` as `FullMainOnly` because narrow resume runs
collective sharded-head sampling across all ranks.

Execution ABI, prepared model contract, and container payload format are
independent version domains. ABI labels do not gate loading; Helios validates
declared layouts and operations so engine upgrades load supported cores without
re-export. Container framing, compression, and signatures are specified in
[the core format design](../docs/core-format-design.md).

## Serving metadata

`ServingContract` declares served names/aliases, cache identity, context and
prefill extents, prepared page/snapshot capacities, selected concurrency,
speculative widths, and serving defaults. Load-time selection may narrow
concurrency and speculative width, ignores any `COPY_DRAFT` graphs, and packs
inactive sentinels into bound `COPY_TOKEN_*` or `COPY_GRAMMAR_*` inputs.
Physical cache capacities replace preparation counts after graph load. Core
defaults fill missing settings while explicit startup options win. Except for
the signed DP-EP topology parameters (`dp_ep`, `ep_hetero_recv_tokens`,
`ep_max_local_tokens`, `ep_ping_pong`, `dp_ep_narrow_max_fleet_concurrency`)
described above, optional preparation metadata and weight
catalogs do not affect serving even when absent or using unfamiliar versions
(and cores omitting `dp_ep` default to tensor parallelism).

`ModelContract` (`proto/runtime_core.proto`) carries semantic version 1, 2, or 3
(exporters write 3), `vocabulary`, `input_vocabulary`, `vision`, `cache`,
`graphs`, `frontend`, and optional `core_parameters`. Enum zero is unspecified,
unknown identifiers/versions/semantic JSON fields are rejected, enum numbers are
stable, and removed wire fields or values must be reserved. Two fields require
strict structural validation:

- `vision` (`VisionCapacity` / `VisionCapabilities`) must decode non-null:
  text-only cores encode explicit zeros (`feature_slots`, `features_per_request`,
  `max_images`, `patches_per_feature` equal to `0` and empty `patch_capacities`),
  and absent/null `vision` fails with `invalid type: null, expected struct
  VisionCapabilities`.
- Every graph contract's `embedding_tables` indices are checked against the
  core's embedding-table catalog length; cores without embedding-table resources
  require empty `embedding_tables` on every graph, and out-of-range entries fail
  with `graph requires an absent embedding-table resource`.

## Host values and graph state

Each `GraphContract` names a captured program whose operation agrees with the
execution catalog and binds transport destinations to `ValueSource` entries
(`proto/runtime_core.proto`). `InputIndexing` is explicit (`SCALAR`,
`SUBMISSION_ROW`, `ACTIVE_ROW`, `REQUEST_ROW`, `PACKED_TOKEN`) with explicit
offsets and padding: active rows omit inactive tails, submission rows pad across
request capacity, packed-token indices follow lane token counts, omitted
transfers retain device bytes, and scratch needs no host source. Transport owns
`frame_index` and `submission_sequence`.

`CORE_PARAMETER` (`ValueSource` 43) binds a nonempty `ValueBinding.parameter`
matching a unique `ModelContract.core_parameters` entry (nonempty name, finite
FP32 default, optional inclusive range); other sources leave `parameter` empty.
Destinations must be contiguous width-one FP32 buffers covering request capacity
with `SUBMISSION_ROW`, `ACTIVE_ROW`, or `REQUEST_ROW` indexing, zero offset and
padding, and empty `tensor`. Only text forward graphs (`PREFILL`,
`TERMINAL_PREFILL`, `SCORED_PREFILL`, `RESUME`, `DECODE`, `SPECULATIVE`,
`MIXED`) may bind it (never `VISION`, `INIT`, `RESTORE`, `SNAPSHOT`), every
selected text forward graph must bind every declared parameter, and declarations
require at least one such graph. Inactive `SUBMISSION_ROW` lanes get `0.0`.
Admission applies defaults, clamps finite FP32 values to inclusive ranges
(accepting any finite FP32 when `range` is omitted), canonicalizes `-0.0` to
`+0.0`, and rejects unknown names or out-of-range numbers (non-finite, above
`f32::MAX`, or nonzero underflow to FP32 zero). `SAMPLING_PARAMETERS` remains
six columns.

Prefill-capable graphs (`PREFILL`, `TERMINAL_PREFILL`, `SCORED_PREFILL`,
`MIXED`) may bind paired advisory lookahead inputs (`PROMPT_LOOKAHEAD_TOKEN` 41
on `lookahead_token_ids`, `PACKED_TOKEN`; `PROMPT_LOOKAHEAD_LENGTH` 42 on
`lookahead_query_lengths`, `Int32`, `SUBMISSION_ROW`, zero offset/padding).
Packing supplies prompt tokens following each active prefill lane's chunk up to
buffer capacity (bounded per lane in multi-lane prefill by chunk length and
remaining budget); lanes with no following chunk and non-prefill mixed lanes get
zero.

`GraphContract.tuned_bindings` references startup tuning graphs whose outputs
execute before serving and cannot overlap inputs, writable state, or caches
([startup tuning bindings](manifest.md#startup-tuning-bindings)). Packing
resolves bindings once at startup with bounded staging, builds prompt histograms
once, uploads only fresh page-table entries (invalidated on slot generation
change), and retains buffers through drain. `StateView` declares offset, stride,
and extent in persistent buffers with `READ`/`WRITE`/`READ_WRITE` accesses;
device-owned pending tokens name a readable `StateView` written by producing
graphs, host-owned ones use a `ValueBinding`, and completion dependencies derive
per selected graph from its own inputs.

### Optional terminal prefill

Under contract version 3, `TERMINAL_PREFILL` (`GraphOperation` 14) may pair with
`PREFILL` on a subset of aligned prefill capacities so asymmetric
encoder/decoder models skip trailing continuation layers on intermediate chunks
and rebuild full state at prompt ends, checkpoint boundaries,
conditioned-window boundaries, and penultimate chunks leaving at most the
tail-protection window. Helios derives that tail-protection window as the
largest `PREFILL` capacity absent from `TERMINAL_PREFILL` (those smaller
`PREFILL` graphs compute complete state); absent `TERMINAL_PREFILL` capacities
fall back to `PREFILL`.

### Optional packed multi-request prefill

Under contract version 3, a prepared model may additionally declare multi-request
`PREFILL` and `TERMINAL_PREFILL` graphs (`2 <= B <= request_slots`,
`1 <= W <= P`, 64-aligned `max(64, B) <= P <= B * W`,
`P <= prefill_chunk_size`, `draft_tokens == 0`). Single-request prefill (`B == 1`)
retains `packed_token_capacity == 0`, and `SCORED_PREFILL` stays `B == 1`.
Packed prefill is text-only: Ignition exports omit `IMAGE_FEATURE_SLOT`,
`IMAGE_FEATURE_INDEX`, `IMAGE_LEFT_CONTEXT`, and `IMAGE_RIGHT_CONTEXT` when
`B >= 2` and declare the per-request query ceiling directly in `token_capacity`
(`W`). For permanent core compatibility
([core-principles.md](../docs/core-principles.md#6-permanent-model-core-compatibility))
with packed prefill cores exported before separate per-request `token_capacity`
declarations, Helios accepts optional neutral vision metadata bindings (never
`IMAGE_TENSOR`) on `B >= 2` prefill graphs, unconditionally stages `-1` for
slot/index and `0` for context metadata while rejecting image-conditioned lanes,
and clamps per-lane scheduled and packed query length to `min(W, 1024)` when
`W == P` alongside neutral vision metadata bindings. `PACKED_TOKEN` spans `P`
rows; shared packing sets per-lane `QUERY_LENGTH` and `SAMPLE_ENABLED`
(enabling sampling independently per completing lane), packs active tokens
contiguously within `P`, and rejects image-conditioned lanes or sums exceeding
`P` ([packed-prefill-design.md](../docs/packed-prefill-design.md)).

### Complete speculative generation

`SPECULATIVE` runs proposal generation, optional GPU confidence/prefix
allocation, verification, and commit in one captured graph (no standalone
proposal or verification operations exist); `DECODE` is single-token generation,
and width-one speculative graphs draw zero proposals (`D = 0`) while keeping
draft context. Physical extents `B`, `D`, `W`, and `P` are declared in
[manifest.md#serving-graph-transport](manifest.md#serving-graph-transport). Lane
limits cannot exceed `min(D + 1, W)` or request output/context limits; the host
selects cohort and program from completed observations before proposal draws.

Each speculative graph binds either `QUERY_LENGTH` (exact host lengths summing
to `<= P`) or `SPECULATIVE_PREFIX_LIMIT` (immutable ceilings for GPU causal
allocation within `P`, with cache reservations covering full ceilings that may
sum above `P`). GPU allocation multiplies fresh causal FP32 confidence in FP64
from one pending position per lane, selecting the highest immediate-frontier
survival probability (ties break by shorter prefix, then original slot; later
confidence cannot admit a predecessor). Rank-zero confidence broadcasts before
allocation, cross-rank validation suppresses commit on any rejection, and
allocation uses no RNG draws. Confidence-producing graphs set
`confidence_width == D` and write contiguous FP32
`proposal_confidence[2, request_capacity, draft_capacity]` (`request_capacity =
Execution.max_active.next_power_of_two()`, `draft_capacity` in
`1..=completion_token_capacity - 1`) by frame and submission row.

The terminal completion reports offers, accepted drafts, and emitted tokens,
validated against lane ceilings and `P` before advancing state. Compatible
decode, speculative, and barrier-free non-terminal prefill graphs may occupy
both frames; grammar constraints, host-fed pending tokens, history inputs,
unknown/stale costs, checkpoint/logprobs barriers, and phase transitions require
completion feedback. String and token-sequence host stops do not disable
two-frame pipelining or force width one (a matched stop retires any in-flight
frame without leaking output or publishing a checkpoint). Cancellation keeps
slots, pages, mailboxes, scratch, and owners through the terminal fence. Engram
uses two host staging frames per table, reused only after all participating
ranks retire. Execution and snapshot rows partition by the maximum
`state_rows_per_request` across selected graphs; graphs own all state updates.

## Sampling and RNG

Sampling executes inside captured graphs. With replicated TP sampling state,
rank zero's sample and validity drive every rank via captured broadcasts before
dependent work or state commits: learned draft proposals broadcast chosen token
and exact FP32 proposal distribution (at most 64 token/probability pairs), and
verification broadcasts accepted prefix, output tokens, validity, and RNG
reservation (replicated floating-point math need not be bit-identical).

Temperature, top-k, top-p, min-p, and penalties share one captured FlashInfer
sampling path: temperature must be positive (zero is rejected), ABI 6 accepts
only `sampling_mode="general"`, bounded top-k is unimplemented, and threshold
ties must never truncate to a fixed candidate count. A captured operation builds
each slot's penalty histogram from the full prompt token buffer exactly once at
admission (including on prefix hits); prefill never increments prompt counts
again, each sampled output token increments once after sampling (including
prefill and resume-sampling graphs, not on subsequent decode consumption), and
the histogram stays outside every checkpoint.

Server-owned device state stores per-request seeds and counters passed to
FlashInfer's sampler: each request draws one row with Philox subsequence `0` and
word offset `4 * counter` for batch-invariant RNG streams, advancing counters
once per successful live sample and leaving inactive, invalid, or terminal lanes
unchanged. Never capture PyTorch generator-backed RNG in graphs launched
directly by Rust because raw replay bypasses PyTorch's replay wrapper
bookkeeping. Recipes declare complete model-card defaults in
`DefaultSamplingParameters` (ignoring `generation_config.json` and
`config.json`; unspecified filters disabled, penalties neutral; missing/invalid
defaults reject load). Optional inclusive `ranges` (each containing its default
with valid endpoints) clamp numeric request values; absent ranges fix parameters
at declared defaults (including cores without range metadata), while seed stays
request-controlled.

## Attention histories and cache policy

`CacheContract.page_tokens` sets logical tokens per page ID. History regions
declare paged KV, paged latent, sliding-window, recurrent, or continuation
storage (naming cache planes, tokens per record, or window extent); each
`PageTableView` names its buffer and page offset, supporting shifted draft views
without model-family branching. Shared allocation, prefix reuse, eviction,
preemption, readmission, and offload consume this storage contract.

`CompletionCursor` declares committed state and lag behind target consumption:
successful speculative lanes report draft cursor `max(consumed_tokens -
lag_tokens, 0)` (or `-1` without a draft cache), sampled IDs must fit
`vocabulary`, ABI 6 field 12 remains `-1`, and the scheduler independently
validates generations, submission order, accepted counts, and endpoints.
Snapshots preserve committed state at exact consumed endpoints; immutable
checkpoints own complete pages while continuation storage holds partial-page
payloads copied to private writable pages on restore. Cancellation and
preemption hold resources through their final GPU fence; failed execution never
publishes a checkpoint.

Prefix-history roots hash every declared `CoreParameter` in declaration order
(including zeros) as length-prefixed name bytes and canonical FP32 bits (`-0.0`
-> `+0.0`); cores without parameters hash only domain tag and core identity.
Admission retains the resolved parameter map across pool retries, preemption,
and readmission, and packing verifies bit-exact agreement on every upload.

## Frontend implementations

Independent enums in `proto/runtime_core.proto` (lines 455–501) select tool
parsers, reasoning parsers, image preparation, and image layouts as reusable
algorithms. `TAGGED_JSON` and `THINK_TAGS` require nonempty distinct `open` and
`close` delimiters; `DSML` pairs only with fixed `<think>`/`</think>` or no
reasoning; `XTML` and `XTML_THINK` require each other; and `RECIPIENT_HEADERS`
pairs with `ATEM`. Wrapping newlines, tag separators, assistant boundaries, and
reasoning terminal markers (matching the declared tool opener) are explicit
data. Single-token reasoning delimiters act only when emitted as that token (the
first close token ends reasoning, later close tokens drop as protocol markup,
plain-text spellings stay text, and structured answers stay opaque).

Initial reasoning derives from an open assistant envelope excluding completed
messages (after an embedded tool response, only text past the last message end
marker opens reasoning). Jinja prompts skip spellings inside
`RenderedPrompt::ordinary`; segmented Jinja, DeepSeek native encoders (requiring
a trailing generation header and rejecting continuation), and the TML encoder
(deciding from control token IDs and tokenizing request text as ordinary) record
no ordinary ranges. Image layout data declares feature IDs and atomic spans;
layout code produces positions, mappings, and vision tensors for generic packing.

Recipient-header reasoning uses `<|start|>assistant to=RECIPIENT<|message|>`
frames (`self` = reasoning; `commentary`/`user` = visible content; tool
recipients hold one ATEM `<atem:function_calls>` invocation per frame with
parallel calls in consecutive frames; `tool` accepts any registered name, named
tools require exact match; `<|eom|>` closes an internal message while generation
stops only on core EOS IDs). Header controls delimit only as tokenizer tokens;
open `<|start|>assistant` accepts the recipient suffix, continuation begins
inside the prepared body, and structured-output grammars preserve frames while
constraining user answers and allowing registered tool recipients.

`OutputPipeline` drives JSON/SSE emission (preserving streamed tool IDs and
argument fragments) and llguidance constraints with distinct termination
semantics. Only `tokenizer.json` and the chat template are frontend payload
assets (EOS/template tokens, image settings, and sampling defaults are typed
Protobuf metadata; explicit request values win). Per
[the core principles](../docs/core-principles.md), frontend identifiers never
select scheduling, cache, text-graph packing, or completion policy. For HTTP
validation, stops, observation, admission, status codes, and `/metrics`, see
[the native inference APIs](../docs/api.md).
