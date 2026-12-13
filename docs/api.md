# Native inference APIs

Helios serves the loaded runtime core through four generation protocols, two
classification/decision routes, and OpenAI/Ollama discovery endpoints sharing
one tokenizer, prompt encoder, image processor, sampling contract, scheduler,
prefix cache, and CUDA graph catalog. Clients execute tools and return results
in subsequent turns.

| Route | Input | Output |
| --- | --- | --- |
| `POST /v1/chat/completions` | Chat messages | Assistant message or chat SSE chunks |
| `POST /v1/completions` | Raw text or token IDs (optionally batched) | Text choices or completion SSE chunks |
| `POST /v1/messages` | Anthropic messages and system blocks | Content blocks or named SSE events |
| `POST /v1/messages/count_tokens` | Anthropic message request | Exact prepared input token count |
| `POST /v1/responses` | Stateless Responses input items and instructions | Ordered output items or named SSE events |
| `GET /v1/responses` | WebSocket upgrade (`response.create`, `response.cancel`) | Named Responses JSON events over the persistent socket |
| `POST /v1/systemone` / `POST /v1/decisions` | Structured classification questions | Exact-ID logprob probabilities and scores |

## Model discovery

- **OpenAI (`GET /v1/models`, `GET /v1/models/{model}`).** Authenticated when a
  serving key is configured. Returns one vLLM-compatible card (`id` is first
  nonempty alias or checkpoint ID, `root` is loaded model ID, `parent: null`,
  `owned_by: "local"`, `max_model_len` is effective prompt+output limit,
  `allow_logprobs` reflects prepared logprob outputs; slashes supported on
  `{model}`; unknown names return HTTP 404 `model_not_found`). The `flare`
  sub-object exposes `vocab_size`, `max_top_logprobs`, `max_concurrency`
  (effective per-model concurrency `max_active` on TP / single-GPU cores; on
  DP-EP cores, total fleet slots `max_active * world_size`), optional
  `max_concurrency_per_rank` (emitted only on DP-EP cores for the per-rank cap
  `max_active` under the native in-process DP-EP serving runtime dispatched from
  `ModelRuntime::start_retaining_drain`; four-rank DP-EP live serving is not yet
  qualified on hardware, see [same-process-tp.md](same-process-tp.md)), `prefill_chunk_size`, `default_max_tokens`, `sampling_defaults`,
  `sampling_ranges`, `thinking_token_budget`, `core_parameters`, image budgets,
  and modalities (`helios/src/server/models.rs`). Generation requests always
  run on the loaded model and echo its advertised `id`.
- **Ollama (`GET /api/tags`, `POST /api/show`).** Authenticated with bearer key
  (auth errors use OpenAI JSON; discovery errors use `{"error": "message"}`).
  `/api/show` accepts uncompressed JSON `{"model": "NAME", "verbose": bool?}`
  (400 malformed, 404 unknown), reporting `completion` plus contract-declared
  `vision`/`tools`/`thinking`, `model_info` (`general.name`,
  `flare.context_length`, `flare.vocab_size`), `details.format: "flare"`, and a
  SHA-256 discovery cache key as `digest`. `/api/chat` and `/api/generate` are
  unsupported.

## Generation log probabilities

Logprobs report raw full-vocabulary `logit(token) - logsumexp(logits)` in FP32
before temperature, penalties, grammar masks, or filters (using the target
distribution at each committed speculative position). The chosen token is
always included; natural alternatives sort by decreasing logprob, then
increasing token ID. Cores provide up to 20 alternatives (`flare.max_top_logprobs`;
requesting more returns HTTP 400).

- **Chat Completions.** `logprobs: true`, optional `top_logprobs: 0..20`
  (positive requires `logprobs: true`). One entry per returned generated token
  (including reasoning, tool-call, and control tokens). SSE chunks may carry
  entries with empty text deltas across multi-token UTF-8; concatenate in
  order. Terminating EOS and token-ID stops omit entries (EOS under `ignore_eos`
  keeps its entry); string-stop-clipped tokens keep their entry and full
  `bytes`, tokens beyond the stop omit entries.
- **Completions.** Integer `logprobs: 0..20` returns parallel `tokens`,
  `token_logprobs`, `top_logprobs`, and Unicode-character `text_offset` arrays.
- **Responses.** `include: ["message.output_text.logprobs"]` + optional
  `top_logprobs: 0..20` attaches Chat-shaped entries to `output_text` parts and
  `response.output_text.delta` events only for tokens whose first text byte is
  output text (tokens starting on a delimiter are excluded even if their suffix
  is answer text; delimiters spelled in answer text are included).
- **Token-ID formatting & explicit candidate IDs.** On Chat, Completions, and
  Responses, `return_tokens_as_token_ids: true` formats strings as
  `token_id:<id>` while keeping `bytes` exact. `logprob_token_ids` (<=128 valid
  vocab IDs, deduplicated in first-occurrence order; null/empty omits; requires
  generation logprobs) replaces natural alternatives in caller order, appending
  the sampled token only when absent (<=129 entries; unaffected by numeric
  top-k). Completions `top_logprobs` keeps the first entry on decoded-string
  collision unless `return_tokens_as_token_ids: true`. Cores without explicit-ID
  inputs reject nonempty selections with HTTP 400. `/v1/messages` rejects all
  logprob fields (HTTP 400).
- **Chat token observation (`return_token_ids`, `return_token_timestamps`).**
  Flags accept boolean or null (`null == false`). `return_token_ids: true` adds
  top-level `prompt_token_ids` and `choices[0].token_ids` in JSON, and in SSE
  emits `prompt_token_ids` on the first chunk plus one metadata-only chunk
  (`delta: {}`, `choices[0].token_ids: [id]`) per generated token (including
  EOS and stop-omitted tokens). `return_token_timestamps: true` (requires
  `return_token_ids: true`) adds `choices[0].token_timestamps_ns` (monotonic
  nanoseconds since native startup, recorded immediately after
  `scheduler.complete` before grammar/stop/parsing; unobserved requests read no
  per-token clock) and top-level `performance` (`ingress_ns`, `enqueue_ns`,
  `reused_prompt_tokens`; observed terminal responses also carry
  `reused_prompt_tokens`). `stream_options.include_usage: true` emits a final
  usage-only chunk (`choices: []`) before `[DONE]` (preceding chunks carry
  `usage: null`); without it, observed terminal chunks keep usage details.

### Prompt log probabilities

Requires a core exported with `--prompt-logprobs` (else HTTP 400). Chat and
Completions accept non-streaming integer `prompt_logprobs: 0..20` (streaming
rejected even for `0`), placing a prompt-aligned list at top-level
`prompt_logprobs` (Chat) or `choices[i].prompt_logprobs` (Completions). Index 0
and image positions are `null`; others map token ID strings to `{logprob, rank,
decoded_token}` (`rank` = 1 + count of strictly greater logprobs; non-finite as
`-9999.0`; `decoded_token` stays decoded text under `return_tokens_as_token_ids`).
Completions `echo: true` + integer `logprobs: 0..20` enables prompt scoring
(streaming echo emits one logprob frame per prompt chunk) and supports
`max_tokens: 0` (`finish_reason: "length"`); Chat requires positive
`max_tokens`. Scoring starts uncached and may publish checkpoints. Responses
and Messages reject `prompt_logprobs`.

## Transport and admission

Generation uses HTTP JSON, `stream: true` SSE, or persistent WebSockets on
`GET /v1/responses`. Non-WebSocket `GET /v1/responses` returns HTTP 400
`invalid_request_error`; background execution, `conversation`, and hosted tools
are unsupported. Anthropic requires `anthropic-version: 2023-06-01`.
When a serving key is configured (`--api-key-file` overrides `[server]
api_key`), OpenAI routes require `Authorization: Bearer KEY`; Anthropic accepts
Bearer and/or `x-api-key: KEY` (if both are present, both must match).
`/health`, `/metrics`, and `/v1/worker` are unauthenticated.

Generation bodies accept `identity`, `gzip`, `deflate`, `br`, and `zstd`
bounded to `max_body_bytes` (default `32 MiB`) encoded and decoded, with a 60 s
body-read timeout (`helios/src/server/http.rs`). OpenAI/Responses errors use
`{"error": {"type", "message", "param": null, "code"}}`; Messages uses
`{"type": "error", "error": {"type", "message"}}`. Submitted requests return
`x-request-id`. Status codes: `400` `invalid_request_error` (typed
`error.code`: `context_length_exceeded`, `unsupported_feature`,
`invalid_grammar`, `invalid_image`), `401` `authentication_error`, `408`
`REQUEST_TIMEOUT` (60 s body-read timeout), `413` `request_too_large`, `415`
unsupported `Content-Encoding` (or compressed System One multipart), `429`
`rate_limit_error` (HTTP admission slots full), `500` `server_error` /
`api_error` (execution or tool/grammar validation failure), `503` (queue full,
admission paused, or runtime unavailable).

Streaming returns HTTP 200 after validation and bounded enqueue (post-enqueue
admission failures emit terminal SSE errors under HTTP 200). Chat emits its
initial `{"role":"assistant","content":""}` delta only after the first
generated token arrives (including hidden/buffered tokens); prefill/restore
emits no chat chunks, pre-first-token failures emit no role chunk or `[DONE]`,
and keepalive comments appear on waits >15 s. Batched completions reserve one
admission slot per choice and validate all children before submission. Client
disconnect cancels all unfinished children and drains native work before
reclamation. Slow readers pause without dropping output up to allowed output
length; finished unread responses hold admission slots but no model slots or
live KV pages.

## Health and metrics

`/health`, `/metrics`, and `/v1/worker` are unauthenticated and expose aggregate
state only:

- `GET /health`: `{"status":"ok"}` when healthy and awake,
  `{"status":"sleeping","level":1|2}` (HTTP 200; readiness probes that route
  generation traffic should inspect `status == "ok"` or `GET /v1/sleep`) while
  in VMM sleep, else HTTP 503.
- `GET /v1/worker`: persistent-worker telemetry JSON when configured, else HTTP
  404 `not_found_error` (`helios/src/server.rs`).
- `GET /metrics`: Prometheus text 0.0.4 by default, or JSON via `?format=json`
  or `Accept` ranking `application/json` ahead of `text/plain` (`?format=prometheus`
  forces text; invalid `format` returns HTTP 400). `flare_helios::server::Snapshot`
  deserializes JSON (including `first_response`, input/image metrics,
  `grammar_cache`, and optional `persistent_worker`); `flare_helios::server::view` keeps rate history.

See `helios/src/server/metrics.rs` and
[tiered prefix cache offload](prefix-cache-offload.md) for full counter, gauge,
offload, and async-transfer series. Key invariants:

- **Histograms.** Four host prefix-cache histograms:
  `flare_host_cache_retirement_seconds`, `flare_host_cache_missing_tokens`,
  `flare_host_cache_estimated_transfer_ns`, and
  `flare_host_cache_estimated_prefill_ns`.
- **Terminal counters.** Every request increments at most one of
  `flare_requests_completed_total`, `flare_requests_cancelled_total`, or
  `flare_requests_failed_total`.
- **First-response window (`first_response`).** `median_seconds` (null when
  empty), `samples`, `window_seconds` (60 s), `capacity` (4,096), `truncated`
  (HTTP admission to first offered answer or reasoning text).
- **Dashboard `DEPTH`.** `Δverification_drafts / Δverification_rounds` over the
  window (planned per-request draft lengths including zero-draft rounds,
  excluding prefill, resume sampling, padding, failed lanes, and non-progressing
  terminal rounds).
- **Grammar metrics.** `flare_mixed_grammar_decode_steps_total` (successful
  decode/speculative submissions mixing constrained and unconstrained lanes),
  `flare_constrained_max_inflight` (max outstanding executor frames right
  after a constrained submission: `0` before any constrained submission, must
  stay `1` afterward), and per-pool (`pool="request"|"text"|"validation_regex"`)
  compiler cache series: `flare_grammar_cache_hits_total`,
  `flare_grammar_cache_misses_total`, `flare_grammar_cache_coalesced_total`,
  `flare_grammar_cache_evictions_total`,
  `flare_grammar_cache_skipped_oversize_total` (`reason="key"|"value"`),
  `flare_grammar_cache_entries`, and `flare_grammar_cache_resident_bytes`.
  Under `?format=json`, the same pools appear under top-level `grammar_cache`
  as `{"request": Pool, "text": Pool, "validation_regex": Pool}`, where each
  `Pool` object has integer fields `hits`, `misses`, `coalesced`, `evictions`,
  `skipped_oversize_key`, `skipped_oversize_value`, `entries`, and
  `resident_bytes` (`GrammarCacheStats` / `GrammarCachePoolStats` in
  `helios/src/grammar.rs`).

## Administration: VMM sleep, wake, and cache reset

Administration routes require `Authorization: Bearer KEY` when a serving key is
configured and bypass generation admission limits so operators can manage a
paused or sleeping server (`helios/src/server.rs`,
`helios/src/runtime_core/sleep.rs`):

- `GET /v1/sleep`: returns `{"is_sleeping", "level", "reclaimed_bytes", "kept_mapped_bytes", "host_backup_bytes"}` (HTTP 503 if the runtime is unavailable).
- `POST /v1/sleep`: accepts optional `level` (`1` or `2`, default `1`) and
  `timeout_seconds` (`1..=3600`, default `30`) in query parameters or JSON body.
  Pauses HTTP admission, waits up to `timeout_seconds` for in-flight requests and
  any attached Selene offload transfers to drain (returning HTTP 409 Conflict
  and resuming admission on drain timeout or pinned-checkpoint conflict), evicts
  GPU prefix-cache checkpoints, pauses persistent workers, synchronizes CUDA
  contexts across ranks, and unmaps unpinned CUDA VMM physical allocations
  while preserving fixed device virtual address reservations, captured
  `CUgraphExec` instances, mapped-host buffers (including RoCE RDMA memory
  regions), and RoCE device counters. Returns
  `{"is_sleeping": true, "level", "reclaimed_bytes", "kept_mapped_bytes", "host_backup_bytes", "evicted_checkpoints", "evicted_pages", "elapsed_ms"}`.
  Level `1` backs up weight slabs to host RAM for H2D restore on wake (rolling
  back with HTTP 503 if host RAM allocation fails); level `2` drops weight
  backing and reloads from local core files on wake. Transitioning from level
  `1` to level `2` while sleeping drops the host backup without waking; level
  `2` to level `1` returns HTTP 400. Cores using non-VMM device allocations
  (`cuMemAlloc_v2`) or declaring `Execution.async_transfers` channels reject
  sleep with HTTP 400 (`unsupported_feature`). While sleeping, generation
  routes return HTTP 503 (`server is sleeping`).
- `POST /v1/wake_up`: recreates VMM physical handles across the retained fixed
  virtual addresses (preserving multi-VA physical aliasing in shared KV/state
  pools and cross-GPU P2P access grants), restores weights (host RAM for level
  `1`, direct-I/O core reload plus relocations and saved startup tuning outputs
  for level `2`), zeroes scratch/KV/state pools, restarts persistent workers,
  and resumes HTTP admission if sleep paused it (preserving any explicit
  `Server::pause_admission()`). If CUDA memory allocation fails
  with OOM during wake, newly mapped ranges roll back cleanly and backups stay
  intact so `POST /v1/wake_up` can be retried once VRAM is free. Idempotent when
  already awake.
- `POST /v1/cache/reset`: evicts all unpinned GPU prefix-cache checkpoints,
  notifies any attached host store, and returns
  `{"reset": true, "evicted_checkpoints", "evicted_pages", "evicted_snapshots", "remaining_checkpoints"}`.

## mDNS advertisement

Serving processes advertise one `_ai-gateway._tcp.local.` instance
([`draft-su-ai-gateway-discovery-00`](https://datatracker.ietf.org/doc/html/draft-su-ai-gateway-discovery-00/),
not IANA-registered): single-process `flare run` and multi-host rank 0 by
default, desktop client only when `[server] advertise = true`; peer ranks and
`ignition debug-serve` never advertise. Clients read `/v1/models` for model IDs.

| Bind address | Advertised addresses |
| --- | --- |
| Loopback (`127.0.0.1`, `::1`) | None |
| `0.0.0.0` | IPv4 addresses of up, non-loopback, non-point-to-point interfaces |
| `::` | Non-link-local (`fe80::/10` excluded) IPv6, plus IPv4 when dual-stack (Linux unless `bindv6only=1`; never Windows) |
| Specific address | That address on its owning interface |

Wildcard listeners exclude IPv6 link-local addresses and track interface
changes (`--no-advertise` or `[server] advertise = false` disables on
`flare run`). Instance name is `<hostname>:<port>` (host up to first dot, max
57 bytes; conflicts append ` (N)`, so key on TXT `id`). SRV targets
`flare-<id>.local.` on the bound port without publishing `<hostname>.local.`.

| TXT key | Value |
| --- | --- |
| `txtvers` / `path` / `tls` | `1` / `/` / `0` (plain HTTP) |
| `auth` | `1` when API key is configured, else `0` |
| `protocols` | `chat-completions,responses,messages,completions,count-tokens` |
| `product` / `id` | `flare` / 16 lowercase hex digits (random 64-bit server-start ID, shared with request IDs like `chatcmpl-<id>-<n>`) |

Per-protocol DNS-SD subtypes (`_responses._sub._ai-gateway._tcp`) are not
published. Registers after listener and runtime readiness and sends mDNS
goodbye on stop/failure (killed processes leave SRV/address cached up to 120 s
and PTR/TXT up to 75 min). Startup failures (UDP 5353, no multicast interface,
hostname error) log `Could not advertise over mDNS: REASON` once without
delaying serving. mDNS does not cross routers or Docker bridge networks.

## Conversation and tool semantics

`helios/src/server/inference.rs` holds neutral conversation parts,
`server/request.rs` lowers directly into the prepared template/native encoder,
and `server/output.rs` accumulates neutral output events for JSON and SSE.

- **System instructions & control-token re-encoding.** Developer messages merge
  with system instructions into one leading system message preserving role
  labels and order; if a one-time template probe shows inline system messages
  are unsupported, noninitial system messages convert to user messages wrapped
  in `<system>...</system>`. Request text, instructions, schemas, and arguments
  spelling control tokens (special tokens, template/default markers,
  reasoning/tool/image syntax markers) tokenize as ordinary characters so only
  template-emitted controls keep control IDs (non-control added tokens such as
  GLM `/nothink` or FIM stay lexical). Exception: RADIO image layout (Nemotron
  C-RADIO) lets text `<image>` place attached images when spelled plus template
  placeholders match total attached images. Re-encoding increases token counts,
  changes prefix keys, and prevents Jinja continuation prefills from entering
  reasoning/tool mode via raw `<think>` or DSML text; native DeepSeek/Inkling
  encoders likewise treat request text as ordinary text.
- **Tool IDs, DSML, tagged parsers, and missing-closer recovery.** Missing tool
  IDs synthesize a 37-char `call_<32 lowercase hex>` hashed from request ID,
  choice index, and call index (within OpenAI's 40-char limit and
  `[a-zA-Z0-9_-]+`, distinct across calls/choices/requests/restarts/hosts).
  General tool arguments cap at `8 MiB`. DeepSeek DSML (`deepseek-recipe` state
  machine) streams function arguments once the name completes, buffers custom
  calls until complete, buffers `string="false"` privately and falls back to
  JSON string on parse failure or >126-level nesting, discards parameter tags
  closing before `string`, caps UTF-8 name+arguments at `1 MiB` (enforced on
  the crossing append without retracting streamed fragments), discards text
  after the closing calls block, and switches to verbatim structured answers
  once answer content starts. Tagged parsers emit only complete envelopes;
  truncated announced calls omit from buffered bodies (except natural EOS) and
  report `incomplete` on Responses (empty input for custom calls), failing
  required/named `tool_choice` with HTTP 500 or terminal SSE error. At natural
  completion only, non-strict calls omitting their wrapper closer recover when
  arguments are self-delimited with no trailing non-whitespace: GLM (≥1 closed
  `<arg_key>...</arg_key><arg_value>...</arg_value>` without `</tool_call>`),
  function-tag (≥1 closed `<parameter=...>...</parameter>` without `</function>`
  or closed by `</tool_call>`), Gemma 4 (balanced `{...}` without `<tool_call|>`),
  MiniMax XML (≥1 closed parameter without `</invoke>` or closed by
  `</tool_call>`), and `TAGGED_JSON` (complete JSON object, `arguments`
  object/JSON-object string/null/omitted `{}`). Bare headers, undecided openers,
  unclosed args, strict calls, and limit/stop-truncated calls never recover.
  Literal outer closers inside non-JSON values stay argument text under the
  `1 MiB` bound. Qwen strips one leading/trailing wrapping newline from
  parameter values; MiMo keeps values verbatim. XTML retains the original text
  of a typed argument (`number`, `boolean`, `object`, `array`, or `null`) that
  is not valid JSON as a string, while rejecting unknown `type` attributes,
  valid JSON values mismatching their declared `type`, duplicate keys, and
  invalid JSON in a whole argument document (including XTML `<|open|>json`).
- **Delimiters & termination.** Single-token reasoning delimiters (`<think>`,
  `</think>`, `</mm:think>`, `<channel|>`, contract tokens) toggle only on that
  token ID (never ordinary text pieces, including under grammars); multi-token
  delimiters (`<|channel>thought`, DeepSeek) match as text. Qwen `<tool_call>`
  implicitly ends reasoning; Qwen `<tool_call>`/`<function=` and GLM
  `<tool_call>` open a call only with a valid header + parameter/closer (Gemma 4
  `<|tool_call>`, MiniMax, and `TAGGED_JSON` always open; missing `</parameter>`
  closes at the next parameter/function boundary). Output limits report `length`
  (Chat/Completions), `max_tokens` (Messages), or `incomplete`/`max_output_tokens`
  (Responses), overriding completed tool calls; otherwise completed calls
  report `tool_calls`/`tool_use`, string stops report Messages `stop_sequence`,
  and other stops/EOS report `stop`/`end_turn`/`completed`. Stops/EOS on the
  final allowed token win over output limit; `ignore_eos` or page exhaustion
  reports the limit reason.
- **`tool_choice`, parallelism, and result ordering.** Supports `"auto"`
  (returns parseable undeclared tool calls), `"none"`, `"required"` (Anthropic
  `{"type":"any"}`), and named function/custom/namespace tools. Named selection
  shows only that tool, hides answer text (keeping reasoning and usage), fails
  on wrong-tool calls, and requires ≥1 completed call. Required mode adds a
  system prompt instruction on Jinja/TMLv0 (none on DeepSeek V4/V4.1: thinking
  renders like `"auto"`, non-thinking opens the DSML block) and validates ≥1
  completed declared call (missing -> HTTP 500 or terminal SSE error).
  Responses maps text custom tools via `{"input": string}` (post-completion
  Lark/regex validation, unconstrained during generation) and flattens
  namespaces to unique `namespace__name` (400 on collision/duplicate; empty
  wrappers omitted). `parallel_tool_calls: false` / `disable_parallel_tool_use:
  true` discards any second call (before name check) and cancels at submission
  boundaries, completing normally with the first call (reader-paced cancel;
  may increment `flare_requests_cancelled_total` and include opening tokens in
  token IDs/logprobs). Parallel tool results with unique IDs matching the
  preceding assistant message reorder to call order (text+images together;
  missing/duplicate/unknown IDs keep supplied order; never cross another
  assistant message).
- **Strict function tools (`strict: true`).** Chat/Responses only on DSML,
  Qwen/ChatML, GLM, and TMLv0 (rejected on Messages, custom tools, `TAGGED_JSON`,
  and with Lark answer grammars on DSML/Qwen/GLM). All declared strict schemas
  validate at admission even when unselected: root/nested objects require
  `"type": "object"`, `"additionalProperties": false`, every property in
  `"required"`, no mixed `"string"` + non-string top-level types on
  function-tag/GLM, property names excluding `<`, `>`, whitespace (plus control
  chars, `"`, `'`, `&`, `\`, `｜` at top level), `enum`/`const` combinable only
  with a compatible `type`, and numeric `enum`/`const` strictly `< 2^53`
  (`±9,007,199,254,740,991`). **Exact decimal range bounds:**
  `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` validate against
  the exact decimal value in the HTTP request JSON before grammar compilation.
  Every admitted bound of either sign is enforced at its exact decimal value;
  any bound that binary64 conversion, integer exclusive-bound adjustment, or
  the grammar compiler cannot represent and enforce exactly (including
  unrepresentable `integer` endpoints at `>= 2^53`, fractional `number` bounds
  beyond binary64 formatting, bounds outside compiler range such as `2^60` on
  `number`, or sub-unit exclusive integer-boundary ranges like
  `exclusiveMinimum: 0` with `maximum: 0.5`) returns HTTP 400
  (`invalid_grammar`, or `invalid_request_error` on binary64 JSON overflow such
  as `1e400`). Admitted bounded `number` schemas retain `llguidance` decimal
  spelling rules (no scientific notation; fixed-prefix fractional spellings
  like `0.20` for `maximum: 0.25`). Under active strict tools, TMLv0 recognizes
  declared tool names only.
  Reserved delimiters in top-level raw string parameters are rejected in
  `const`/`enum` and excluded by generation grammar:

| Tool syntax | Reserved delimiters in top-level raw string parameters |
| --- | --- |
| DeepSeek DSML | `｜DSML｜` control token (schema literals also exclude `｜DSML｜` text) |
| Qwen function tags | `</parameter>`, `<parameter=`, `</function>`, `</tool_call>` |
| GLM argument tags | `</arg_value>`, `</tool_call>` |

  Strict calls buffer until validated (no partial SSE; limit/stop omits
  incomplete calls, EOS inside errors). Active strict tools attach a
  whole-generation grammar: inside open reasoning, tokens validate on host
  without mask recomputation (non-speculative keeps 1 step in flight with
  all-ones mask and toggles in place; speculative keeps full widths and
  two-frame pipelining and transitions via toggle or terminal-checkpoint
  restore with rollback fallback); outside open reasoning (including `"auto"`
  prose), device grammar enforcement runs at MTP width 1 with 1 step in flight
  for any batch containing the request ([execution manifest](../helios/manifest.md)).
  Unconstrained TMLv0 chat requests (without a request grammar or raw prompt)
  attach an always-on O(1) lazy frame guard (`TmlFrameGuard`) with zero
  common-path device masking; on a frame violation, Helios rolls back and either
  injects the unique legal control token (without logprobs) or parks for a
  single width-1 masked step (`one_shot_mask`), terminating cleanly via
  `Termination::ProtocolStop` on empty-frame spin or intervention-cap overflow.
- **Multi-window vision & Anthropic specifics.** Accepts base64 PNG, JPEG,
  static WebP, and non-animated GIF (no remote fetch/animation). Images encode
  sequentially into bounded feature windows reused across chunked prefill via
  private snapshot/restore (not counted as cached tokens). Admission costs all
  images before rejecting (never downscales for history); framing tokens count
  in `prompt_tokens` not `multimodal_tokens.image`. Full-span prefix hits skip
  vision graphs; partial hits recompute; host cache skips decode/preprocess
  without persistent GPU embeddings. On Messages: `context_management` accepts
  `clear_thinking_20251015` with `keep: "all"` only; `cache_control` on the
  first four user-message `text`/`image`/`tool_result` blocks marks advisory
  checkpoint candidates without overriding anchor priority
  ([exact endpoint capture](gpu-prefix-cache.md#exact-endpoint-capture));
  thinking blocks carry a `flare-thinking-v1:` local round-trip check (readable
  thinking from other providers replays normally).

## Stateless Responses and WebSocket mode

`store` defaults to `false`; `store: true`, `conversation`, background
requests, and automatic truncation are rejected. On HTTP `POST /v1/responses`,
`previous_response_id` is also rejected (`unsupported_feature`).

`GET /v1/responses` accepts authenticated WebSocket upgrades (bounded by
`max_body_bytes` per frame/message). Clients send `{"type": "response.create",
...}` JSON text frames sequentially and receive the standard `Protocol::Responses`
JSON event stream (`response.created` through `response.completed`,
`response.incomplete`, `response.failed`, or `response.cancelled`). Setting
`stream: false` in a WebSocket `response.create` frame is rejected (`status: 400`).
Each `response.create` turn acquires an HTTP generation admission slot only while
running (idle sockets hold no generation slots). Sending a second
`response.create` while a response is already running emits a `status: 400`
WebSocket error event while leaving the active turn and socket open. Each
WebSocket connection retains at most one connection-local response entry (capped
at `64 MiB`, dropped on disconnect, never shared across sockets or HTTP) holding
canonical conversation items (excluding per-request top-level `instructions`) and
a verified rendered-prompt prefix handle. The connection-local entry updates only
after the terminal `response.completed` or `response.incomplete` event is sent;
if the completed entry exceeds `64 MiB`, the connection-local entry is cleared so
a subsequent chained turn returns `previous_response_not_found`. Chaining
`previous_response_id` over the same socket splices only the delta `input` items
and reuses verified rendered token prefixes without re-tokenizing unchanged prior
turns; unresolved IDs return a WebSocket error event with `status: 400`,
`code: "previous_response_not_found"`, and `param: "previous_response_id"`.
Setting `generate: false` validates and tokenizes the request (updating the
connection-local entry) without submitting GPU decode, completing with
`output: []`. Sending `{"type": "response.cancel"}` while a turn is active
cancels the active generation immediately, drains native work without modifying
connection-local state, and emits `{"type": "response.cancelled",
"sequence_number": N, "response": {"id": "...", "object": "response",
"status": "cancelled"}}`; sending `response.cancel` when no response is active
emits a `status: 400` WebSocket error event. Closing the socket cancels active
generation immediately and drops connection-local state. Pre-generation WebSocket
rejections emit `{"type": "error", "status": <HTTP status>, "error": {...}}`.

Output items keep stable IDs across SSE and WebSocket events
(`response.completed`, `response.incomplete`/`max_output_tokens`,
`response.failed`, and WebSocket `response.cancelled`; no `[DONE]`). Responses
echo `store: false`, `previous_response_id`, `tools`, and `text.format` (default
`{"type":"text"}`); `function_call_output` / `custom_tool_call_output` honor
optional boolean `is_error`. Readable reasoning emits as `reasoning_text` with
empty summary; opaque encrypted-only histories are rejected. Plaintext
`agent_message` input items decode as user turns; `agent_message` items carrying
`encrypted_content` are rejected.

## Reasoning, sampling, and usage

- **Sampling & `core_parameters`.** Core defaults fill omitted fields; numeric
  sampling fields clamp to core-declared inclusive ranges (range-free fields
  stay fixed; `temperature > 0`; integer `top_k` with `-1`/`0` disabled; `seed`
  request-controlled; per-recipe defaults in
  [`local-inference-lab/hyperflare-recipes`](https://github.com/local-inference-lab/hyperflare-recipes)).
  Optional top-level `core_parameters` maps declared FP32 names (`flare.core_parameters`)
  to finite FP32 values (400 on undeclared/non-numeric/boolean/non-finite/
  `> f32::MAX`/nonzero underflow to zero), clamps to declared `range`,
  canonicalizes `-0.0` to `+0.0`, and hashes name + FP32 bits in declaration
  order into the prefix root so distinct values never share checkpoints (cores
  without declared core parameters hash only domain tag and core identity;
  tracked items in [TODO.txt](TODO.txt)).
- **Grammars & stops.** JSON Schema (`response_format`, `text.format`,
  `output_config.format`) and Lark `grammar` constrain final answers while
  permitting reasoning and tool calls (conversational JSON injects schema +
  JSON-only instruction into system prompt). Schema nodes must pass the closed
  allowlist in `helios/src/grammar.rs` (`validate_schema_nodes`), same-document
  `#` `$ref` only, `<= 262,144` bytes, depth `<= 64`, `<= 8,192` nodes (400 on
  violation). Active tools, thinking, and string stops (`stop`, `stop_sequences`)
  stay available under output constraints; assistant continuation, custom token
  stops (`stop_token_ids`, `stop_token_sequences`), and `ignore_eos` cannot be
  combined with output constraints.
  String stops (`stop`, `stop_sequences`): `<= 4` nonempty strings totaling
  `<= 4,096` UTF-8 bytes. Token stops (`stop_token_ids`, `stop_token_sequences`):
  explicit vocab IDs, `<= 16` nonempty sequences of `<= 64` tokens; matched
  tokens omit from presentation, pending prefixes buffer, and host stop cancels
  remaining scheduling and discards unpublished private candidate tokens without
  rewriting consumed history or freeing in-flight storage. String and token
  stops are mutually exclusive.
- **`thinking_token_budget` & reasoning effort.** Positive 32-bit integer on
  Chat, Responses, and Messages (defaultable via `[server] thinking_token_budget`;
  raw Completions rejects it). At the cap, if reasoning is open with remaining
  budget and grammar allows, Helios trims incomplete UTF-8 tail tokens from the
  re-prefilled continuation context and injects the single-token close
  delimiter (counted in usage, omitted from logprobs); on TMLv0 `ContentHeaders`
  with no active tools/grammar and remaining capacity, it also emits
  `<|message_model|><|content_text|>` after `<|end_message|>`. On Messages,
  `thinking.budget_tokens` enforces the same hard cap on supported formats
  (must match `thinking_token_budget` if both present; `<= 5,000` -> low,
  `<= 20,000` -> high, `> 20,000` -> max unless `output_config.effort` wins).
  Named levels (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) map
  per encoder: Qwen `low/medium/xhigh`, GLM/Kimi `low/high/max` (Kimi K3 ignores
  thinking-off, default `max`), TMLv0 `medium=0.7` on Chat vs `high=0.9` on
  Responses `medium`, DeepSeek V4/V4.1 `low/high/xhigh/max` (default thinking
  on, high; V4.1 also accepts integer `1..100` via `reasoning_effort` or
  `chat_template_kwargs` with `low=50`, `high/xhigh=75`, `max=100`; both reject
  `drop_thinking`, continuation, `add_generation_prompt=false`). Chat assistant
  messages accept prior reasoning via `reasoning_content`, `thinking`, or
  `reasoning` (in precedence order) and nested `reasoning.effort` when top-level
  `reasoning_effort` is absent/null.
- **Usage.** Counts native prompt and generated tokens including controls:
  Chat/Completions include `prompt_tokens_details.cached_tokens` (plus
  `multimodal_tokens.image`), Chat adds `completion_tokens_details.reasoning_tokens`,
  Responses includes `input_tokens_details.cached_tokens` and
  `output_tokens_details.reasoning_tokens`, and Anthropic splits prompt across
  `cache_read_input_tokens` + `input_tokens` (`cache_creation_input_tokens: 0`;
  SSE `message_start` starts at 0 cache reads, `message_delta` reports finals;
  string stops set `stop_sequence`). Chat/Completions SSE
  `stream_options: {"include_usage": true, "continuous_usage_stats": true}`
  emits cumulative usage on every chunk plus the final usage chunk.

## Raw completions

`POST /v1/completions` accepts string, string array, token-ID array, or array
of token-ID arrays (empty text needs BOS; empty token arrays fail) without chat
templates or parsers. `n` generates choices indexed `prompt_index * n +
choice_index` with advancing seed (`best_of == n`; rejects `suffix`, `tools`,
`tool_choice`, `thinking_token_budget`). `max_tokens: 0` tokenizes/echoes
without GPU submission unless prompt scoring is requested.

## Clients and tests

OpenAI SDK uses `base_url="http://127.0.0.1:8000/v1"`; Anthropic SDK uses
`base_url="http://127.0.0.1:8000"`. Client configs:
[Claude Code](clients/claude-code.json), [Codex](clients/codex.toml), and
[Codex catalog](clients/codex-models.json).

The Responses and Messages routes are qualified with Codex 0.162.1 and Claude
Code 2.1.296; other client versions are not qualified. Update this declaration
and rerun `tests/server/test_coding_clients.py` when qualifying other versions:

```sh
FLARE_API_TEST_URL=http://127.0.0.1:8000 .venv/bin/python -m pytest tests/server/test_protocols.py -q
FLARE_API_TEST_URL=http://127.0.0.1:8000 FLARE_RUN_CLIENT_TESTS=1 .venv/bin/python -m pytest tests/server/test_coding_clients.py -q
cargo test --manifest-path helios/Cargo.toml --features server,runtime-core --lib
```

Use `FLARE_API_TEST_KEY` for authenticated endpoints, and `FLARE_RUN_CUDA_TESTS=1`
with `FLARE_SCHEDULER_TEST_URL` for `tests/server/test_scheduler.py` (idle
service with 4 slots and 4,096-token prefill chunk).

## System One decisions

`POST /v1/systemone` implements the
[TypeSafe System One schema](https://api.typesafe.ai/openapi.json) for `noul`,
`choice` (1–128 criteria), and `score` (1–10 nonnull levels) across 1–64 named
questions over a string/object/array `state`, returning `model`, `answers`
(confidence via [Jev formulas](https://docs.typesafe.ai/confidence), first-option
tie break, singleton confidence 1; uncalibrated), and `usage: {input_tokens,
output_tokens}` (HTTP 422 `detail` on schema errors; 400 on malformed JSON or
unsupported cores). Questions run sequentially after a shared state message
(reusing prefix) with thinking disabled where supported, an `Answer:` cue, and
verified single-token labels (`A`..`Z`, `AA`..`ZZ`, no leading space) read via
one-token `logprob_token_ids` (requires explicit-ID logprob inputs). PNG/JPEG
image assets require `TypeSafe-Danger-Zone-Images: true`, a vision core, and
base64 or uncompressed `multipart/form-data` (`request` JSON part first,
uniquely named image parts each referenced once; `part` takes precedence over
`data_base64`; unused assets are rejected; compressed multipart returns
415). Box, audio/video, and custom question types are unsupported.

## Decisions

`POST /v1/decisions` adapts the shared System One scorer to the text-only vLLM
Decisions protocol (`model`, text `input` or user text/`input_text` messages,
nullable `safety_identifier` `<= 128` chars, 1–64 ordered `questions`:
`predicate`, `choice` with 2–128 distinct string/boolean values, `score` with
2–10 labeled levels; optional non-null `name`; 400 on unknown fields, images,
non-user roles, or multipart). Choice/Score `confidence` is the winning label's
full-vocabulary probability (uncalibrated). Usage sums logical prompt and
generated read tokens (`input_tokens_details.cached_tokens`,
`output_tokens_details.reasoning_tokens: 0`, `total_tokens`). Input/instruction
text spelling control tokens tokenizes as ordinary text, and every label is
verified against the rendered prompt suffix to encode as one additional
non-special token.
