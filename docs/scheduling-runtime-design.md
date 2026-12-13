# Prepared-graph scheduling in Helios

Helios selects prepared physical CUDA graphs by expected useful value per
execution time, combining token and delivery fairness prices with a decode-age
continuation term for nonpreemptible execution. `helios/src/scheduler.rs` owns
admission, commit, completion, and request resources; its submodules in
`helios/src/scheduler/` partition policy and state:

| Module | Responsibility |
|---|---|
| `policy.rs`, `utility.rs`, `service.rs` | Candidate selection, padding dominance, `ServicePrice`/`LaneValue`/`ValueRate`, exact cohort solvers, rate normalizers, and delivery references |
| `cost.rs`, `refresh.rs`, `learning.rs` | Retained duration estimates, prefill NNLS/interpolation, timing-refresh and acceptance-learning ledgers, and acceptance probes |
| `rounds.rs`, `speculation.rs` | Packed speculative pricing, hierarchical drafter calibration, allocation surplus, and per-request acceptance estimates |
| `checkpoints.rs`, `cache_memory.rs`, `sharing.rs` | Exact-prefix cut selection and work accounting, snapshot-alias/KV-page quoting, and shared-pool eviction notices, export chains, and headroom checks |
| `valuation.rs` (`#[cfg(test)]`) | Test-only serial continuation composition mirroring the simulator; not called by the Helios selector |

The simulator and mathematical references live in `scripts/scheduling_sim/`
([scheduling simulator and mathematical references](scheduling-theory.md)) and
never execute in Helios. Diagnostic `ignition debug-serve --direct` runs
`ignition/direct/policy.py`, which fixes step-kind order and uses a simplified
decode score (per-event delivery pricing, `K*T/b` references without
excluded-only waiting savings, no `rebase`/`rebase_upward`, and an expiring 7/8
moving average reverting to unmeasured after 30 s) rather than Helios parity.
The native catalog covers solo and optional packed multi-request `PREFILL` and
`TERMINAL_PREFILL` ([packed-prefill-design.md](packed-prefill-design.md)),
`SCORED_PREFILL`, `DECODE`, complete `SPECULATIVE` (proposals, optional GPU
confidence/prefix allocation, verification, and commit as one quantum),
`MIXED`, `VISION`, `RESUME`, `INIT`, `RESTORE`, and `SNAPSHOT`. Ignition
captures mixed graphs only with `--mixed-prefill` for recipes declaring mixed
capture.

## Speculative graph coverage

A speculative physical program declares four explicit extents: request capacity
`B`, proposal depth `D` (counting all produced candidates including greedy for
learned proposals), per-request target capacity `W` (including the pending
token), and aggregate target capacity `P` (`P = B * W` for rectangular shapes;
`W` and `P` do not imply `D`). Width-one programs (`D = 0`) maintain draft
context to resume wider rounds and compete at every captured request capacity.
Ignition prepares request buckets `(1, 2, 4, 6, 8, 16, 32, 64)` through padded
concurrency (`ignition/components/capacity.py`); Helios enumerates valid batch
capacities (`1..=request_slots`) from core metadata without hardcoded bucket
lists. `--speculative-token-capacity R` bounds wider shapes (`B * W <= R`
rectangular, `P <= R` ragged); load-time reductions require matching captured
programs. Fixed selection supports host-allocated ragged shapes; GPU confidence
allocation requires adaptive selection.

- **`QueryLength` (host allocation):** host fixes exact per-lane lengths
  summing within `P` before proposal draws from completed observations and
  measured complete-program costs.
- **`SpeculativePrefixLimit` (GPU allocation):** host passes immutable ceilings
  `<= min(D + 1, W, request limit)` whose sum may exceed `P` (reservations
  cover all ceilings and cache draft extent). The GPU generates `D` proposals,
  evaluates causal confidence, and admits the highest joint-probability
  frontier step within `P` (ties: shorter prefix, original slot) without
  altering cohort membership; frozen host prices rank cohorts, not the GPU
  frontier.

Both paths price the complete physical program including unused rows and never
split proposal/verification dispatches or retain proposals across rounds.

## Completed confidence and acceptance

For prefix-survival estimates `s_i`, expected output at width `W` is
`1 + sum(s_1..s_(W-1))` (bounded by proposal work, output limit, and context);
selection raises each `s_i` to `adaptive_verification_alpha` (default `1`).
Accepted prefixes supply positive observations, rejection zeroes longer offered
prefixes, termination censors the suffix, and width-one rounds measure cost
without acceptance observations. Confidence-producing programs declare
`confidence_width = D` and write FP32 `proposal_confidence`
`[2, request_capacity, draft_capacity]` (`request_capacity =
Execution.max_active.next_power_of_two()`, depths `1..=completion_token_capacity
- 1`). Only completed rounds update forecasts; rank zero drives host decisions
while peers supply valid probabilities without bitwise equality (identities,
consumption, emitted prefixes, and committed state match across ranks).

The population prior starts at `0.5^d` (weight `4.0`, EWMA cap `64.0`) and
updates once per round: from completed sidecars on models with any
GPU-allocating graph, or along the survival-weighted conditional chain rule
(`w_0 = 1.0`, `w_d > 1e-6`, live non-error lanes) otherwise. Per-request step
estimates seed at weight `2` (population without GPU confidence; conditional
`0.5` with it), cap at `128`, age with a 128-token half-life, and keep
unobserved suffixes at conditional means. On GPU-confidence models (`rounds.rs`),
two completed-round corrections adjust pricing:

- **Hierarchical calibration (`DepthCalibration` + `RequestCalibration`):**
  models per-step conditional ratio `clamp(realized / predicted, 0.0, 4.0)`
  (`1.0` when `predicted <= 1e-6`) from offered outcomes computed once in
  `complete_inner` (Rao-Blackwellized with `completion_speculative_survival`
  cumulative `min(1, p/q)` when reported, else binary acceptance). Global
  `DepthCalibration` (unobserved `0.5`, prior `4.0`, cap `64.0`) updates once
  per round with weight `clamp(sum(w_d)/count, 0, 1)`; per-request
  `RequestCalibration` seeds at `anchor = max(cond_pred, 0.05)` (decayed prior
  `2.0`, cap `32.0`, 128-token half-life). Unobserved depths fall back to
  observed global depth, then deepest observed shallower depth (local over
  global), else `1.0`; pricing applies the cumulative product, clamps `[0, 1]`,
  and enforces nonincreasing survival.
- **Allocation surplus (`SurplusHistory`):** for crowded GPU-allocated rounds
  (`B >= 2`, `P < B * W`, `depth >= 1`) with cohort size `b`, dual 256-entry
  rings (deep `>= 2` and dedicated `depth == 1`, min 4 samples, deepest
  `eff_depth <= depth` without extrapolation) compute the normalized Lorenz
  ratio at quota `r = (P - b)/b`, scaled by `(1 - 1/b) * min(alpha, 1.0)`
  (where `alpha` is `adaptive_verification_alpha`), clamped `[1.0, 2.0]`, and
  capped by `draft_budget` (identically `1.0` for `b = 1`, uncrowded shapes,
  mean shifts, and between-request heterogeneity).

Ordinary selection uses calibrated means plus surplus; funded acceptance
learning adds Hoeffding UCB `min(1, calibrated_mean + sqrt(ln(20) / (2 *
aged_weight)))` using the minimum aged weight of forecast and calibration.
Traces record `B/D/W/P`, duration, age, reason, and exploration credit;
`flare_speculative_*` counters cover complete speculative programs.

## Useful service and selection

Prompt progress counts consumed uncached prompt tokens; output progress counts
committed target tokens (accepted drafts plus replacement or bonus); padding,
rejected drafts, inactive rows, restored history, and state copies earn zero.
Delivery service tracks dimensionless served delivery-time share `s_i in (0, 1]`
(normalizer `1.0`): a round of duration `T` publishing visible output earns `T`
ms regardless of burst token count; an excluded round earns zero.

With token rate `x_i` (normalizer `m_i`), delivery share `s_i`, output-token
value `beta`, token fairness `f`, and delivery fairness `g`, stationary rate
utility `F = intrinsic work/ms + sum_i f*log(x_i/m_i) + sum_{decode} g*log(s_i)`
gives gradient prices `1 + f/x_i` (prefill token), `beta + f/x_i` (output
token), and `g/s_i` (delivery, value per served ms). `ServicePrice`
(`utility.rs`) implements entropy mirror descent storing `log(p/f)` for
physical price `p = q/m` (normalized price `q = p * m`), integrating
`dp/dt = (f - p*y)/(m*tau)` (normalized rate `u = y/m`, adaptation time `tau`)
exactly over duration `T` and delivered service `Y`:

```text
q' = q * exp(-u*T/tau) + (f/u) * (1 - exp(-u*T/tau)),   Y > 0
q' = q + f * T / tau,                                   Y = 0
```

Unserved intervals grow linearly and equal-rate splits compose invariantly.
Token histories initialize at `ServicePrice::initial(m / n)` across `n`
runnable participants. Across prefill chunks when feasible token rate changes,
`ServicePrice::rebase(prev, curr)` rescales physical price by `prev / curr` so
`p * m` stays continuous; entering decode after prompt completion,
`ServicePrice::rebase_upward(prev, curr)` caps upward jumps (`curr > prev`),
clears `prefill_rate`, and leaves equal or downward transitions unchanged
(later decode timing/acceptance updates leave physical prices intact until
service occurs). Prefill normalizers read only the eligible prefill catalog
(`PREFILL`, `TERMINAL_PREFILL`, `SCORED_PREFILL`), excluding `MIXED` for
`prompt_logprobs` and `deferred_prefill` requests.

When active decoders are under-batched relative to the measured decode catalog
and queued prefills can enter decode (`max_new_tokens > 1`, not
`prompt_logprobs`), each prefiller adds a per-token coalescing continuation
bonus valuing the `K -> K + m` decode-batch throughput surplus at intrinsic
`output_token_value` over a bounded cohort-mean horizon
(`coalescing_horizon_tokens`, default `64.0`, clamping each decoder's remaining
budget and expected speculative output to the prefiller's post-prefill budget
and configured horizon), amortized uniformly across `initial_prefill` uncached
tokens (1x total regardless of chunking; zero when saturated or
`max_new_tokens == 1`).

Only excluded decoders pay linear waiting cost `c_j*(A_j*T + T^2/2)` over `T`
(`A_j' = A_j + T`); served decoders pay zero during service and reset `A_i' = 0`
at completion. Across `K` delivery-bearing streams (`Decode`, `Speculative`,
`Resume`, terminal `Snapshot`; prefill-only excluded), each family of `k`
streams selects the measured graph minimizing `T / min(batch_capacity, k)`
(ties: larger `b = min(batch_capacity, k)`), yielding served share `s_i = b/K`
and excluded-only waiting reference `sigma_i = (K - b)*T/b` (`0` when `b == K`;
multistage blocked streams use `b = 1`). For horizon `H` and prerequisite wait
`preceding_ms` (`service_ms = H - preceding_ms`), `LaneValue::decode_within`
credits `output_token*E[out] + delivery_price*service_ms + c_i*sigma_i*(A_i + H)
+ c_i*service_ms*(A_i + (H + preceding_ms)/2)` to the served lane's numerator.
For a ready single-stage graph (`preceding_ms = 0`, `service_ms = H = T`),
selection maximizes:

```text
[sum of expected priced token service
 + sum_{served decode i} (delivery_price_i*T + c_i*sigma_i*(A_i + T)
                          + c_i*T*(A_i + T/2))
 + sum_{served waiting prompt p} decode_age_price*(b_served*T_dec)*A_first*frac] / T
- (T / 2) * sum_{active age-priced j} c_j
```

When all active decoders are served and `sigma_i = 0`, `+delivery_price_i` and
`+c_i*A_i` are independent of `T`, maximizing priced throughput; duration
trade-offs scale strictly with excluded active decoders.

Waiting prompts (`max_new_tokens > 0`, not `prompt_logprobs`) hold no delivery
coordinate and omit `-(T/2)*sum c_j`. Under `decode_age_price > 0` with a
measured active decoder, they earn the first-output credit above: `b_served *
T_dec` is the fastest pure incumbent `Decode`/`Speculative` stream-ms
(excluding `Mixed`), `A_first` is elapsed ms from `first_output_wait_ns` (set
at arrival, advanced on progress, projected across queued prefills, anchored to
most recent output publication across preemption/readmission including forced
reasoning closure), and `frac` is `1` on completion or `work / initial_prefill`
on partial chunks (propagated through `Init`/`Restore`/`Vision`/`Snapshot`
lookahead). `first_output_wait_ns` is preserved across progress on (1) an armed
interior `RetentionRole::Anchor` split and boundary snapshot when the pre-chunk
remainder fits in one eligible prefill graph (even if anchor equals chosen
capacity), and (2) an age-priced non-terminal `Prefill` chunk without capture
when the admission uncached prompt fit in one eligible prefill graph; if a
`deferred_prefill` request lands `TerminalPrefill` on an interior cut before
`prompt_tokens`, `first_output_value` credits `(end - prefix_tokens) /
initial_prefill` while token credit stays proportional to chunk tokens.

Decisions share one positive scaling factor (`ScheduledPlan::selection_value_rate()`,
`selection_log_scale()`); unknown duration (`0`) scores optimistically by value.
Selection is bounded to 64 slots without exponential subset search, hardcoded
batch buckets, duration ceilings, or oldest-request filters. Unconstrained
shapes take top additive lanes (`best_cohort`), host ragged fits `B` and `P`,
and adaptive GPU ragged checks cohort prefixes under three orderings (total
value, pending-token delivery value, value per target row) priced with their
causal allocation. `prune_padding` discards physically dominated shapes for the
same kind, cohort, prefill row, and logical prefixes (plus `D` for speculative
and prompt work for mixed), keeping dominated candidates only in the tail for
timing refresh.

Prefill planning predicts checkpoint-cut work without quoting storage (estimate
and quote selections cache separately per planning scope, reusing entries with
non-anchor cuts or unreached guarded/charged/spent anchors); submission quotes
storage for the winning row. If storage shortage changes quoted work, mixed
plans and pure prefills with `age_price == 0` or required terminal completion
advance toward the cut up to catalog max, while age-priced non-terminal prefills
cap growth at the winning capacity; both pick the smallest eligible capacity
(restricting `deferred_prefill` to `TERMINAL_PREFILL`) and recompute duration/value
(mixed resizes only prompt capacity; unavailable lookups, refresh, and discovery
keep capacity and clip work). Atomic spans, feature windows, and prompt length
bound logical work. When `TERMINAL_PREFILL` covers a subset of aligned prefill
capacities, the tail-protection window is the largest ordinary `PREFILL`
capacity absent from `TERMINAL_PREFILL`. On terminal-catalog capacities,
`TERMINAL_PREFILL` runs at prompt completion, checkpoint cuts, conditioned-window
boundaries, and penultimate chunks leaving `<=` tail-protection window; earlier
chunks run `PREFILL` and set `deferred_prefill` until a `TERMINAL_PREFILL`
completes (excluding `MIXED` and non-terminal-catalog capacities and suppressing
checkpoints/early retirement). Under active age-priced streams, prompts fitting
the largest terminal capacity still allow non-terminal `PREFILL` chunks leaving
more than the tail-protection window; cut budgeting uses separate non-terminal
and terminal durations (with sibling fallback).

## Prerequisites and completion

When `Init`, `Restore`, `Vision`, or nonterminal `Snapshot` immediately enables
inference, `best_two_stage_cohort` jointly solves every prerequisite/following
shape pair via sorted prefix sums over `k >= 1` newly ready rows, filling
remaining following capacity with ready rows and remaining prerequisite
capacity with terminal completions. Both stage-1 prefix and full `T + F`
sequence are scored (ready decoders wait `[0, T]` and serve `[T, T + F]`;
terminal rows stop aging at `T`; ties advance more rows). Only stage one runs
with duration `T` (lookahead `F` never enters timing or cost learning; setup
earns no tokens). Longer chains rank cohorts by individual continuation
`V * T / (T + F)` over `T` minus decoder waiting (including remaining image
ops; unknown durations compare by value).

Image dependencies group into feature-storage windows with atomic spans inside
one prefill chunk. Multi-window requests reserve one private snapshot row: work
drains at each boundary before snapshotting exact consumed state, restore binds
a fresh generation, and the next window writes feature offsets from zero while
preserving prompt, seed, sampling, usage, partial pages, and continuation state
(neither publishing prefix-cache entries nor requiring host caching).

Terminal snapshots enable visible completion and release resources under
independent `terminal_value` (`v`) and `terminal_age_price` (`c`), with clock
`A` starting at validated termination or preemption initiation (not reset by
queued work or final-token publication). Over horizon `H` (`T`, or `T + F` if
retired in stage one) with snapshot-family excluded-wait reference `sigma`,
`LaneValue::finish` adds `v + c*sigma*(A + H) + c*H*(A + H/2)` against
`-(H/2)*sum c_j`, competing on the same value-rate score without priority
overrides in both `balanced` and `throughput` presets, earning no token or
delivery credit, and publishing before immediate continuation admission; errors
and cancellations preserve fenced ownership.

## Duration estimates

`estimated_duration_ns` starts at `0` (indeterminate) in Helios, ignoring
nonzero manifest values. `cost.rs` keys entries by `(kind, batch, tokens,
drafts, prefill, packed)`—where `packed` identifies packed verification or
packed multi-request prefill—independent of active row count (smaller captured
producers retain actual `B/D/W/P`). Observations take max positive rank-local
CUDA replay interval minus exposed frame-owned embedding-readiness delay
(RAM/disk/mailbox); service charges and throughput use raw replay/wall times,
host dispatch/polling are excluded, and missing/zero intervals neither update
nor freshen estimates.

Fixed-work graphs and packed multi-request prefill graphs (`batch >= 2`) take
the flat 9-sample rolling median (middle-pair mean for even counts `< 9`). Solo
(`batch == 1`) pure prefill (`PREFILL`, `TERMINAL_PREFILL`, `SCORED_PREFILL`)
and `MIXED` graphs define fill fraction `u = clamp(work, 1, capacity) / capacity`
and context feature `h = u * (start_position / 4096)`, stratifying 9-sample
medians across 6 positive-fill × context buckets (`u <= 0.5`/`u > 0.5` ×
`< 4096`, `4096..32768`, `>= 32768`) plus 1 `zero_fill` bucket for decode-only
`MIXED` (`work == 0`), fitting `theta_0 + theta_1*u + theta_2*h` by
relative-error NNLS: narrow positive-fill spans (`pos_u_max - pos_u_min < 0.15`)
floor base cost for `u > pos_u_max` at `pos_t_at_umax * min(u / pos_u_max, 4)`
before adding `theta_2*h`; decode-only `MIXED` uses `theta_0` only when anchored
by `zero_fill` with `theta_0 > 0` (else `t_at_umin`, and zero-fill-only entries
keep `work > 0` at `0`); capacities without `start_position >= 4096` borrow
`theta_2 / peer_capacity` from the largest fresh strictly larger peer of the
same kind (and `(batch, width)` for `MIXED`). Entries turn stale after 30 s
(`estimate_ttl_ns`), remain usable for ranking and normalizers, and clear/replace
on the next valid sample (time never turns a measured graph unknown). Packed
`(batch, width)` lookups take the minimum positive duration (`0` only when all
matching shapes are unmeasured).

Cold pure-prefill discovery (no active age-priced stream) restricts unmeasured
graphs to natural fit: the smallest catalog capacity achieving max single-step
work through the next cut, atomic span, or endpoint (excluding larger padded
shapes; smaller unmeasured shapes do not preempt larger fitting graphs except
under the active-age cold-seed rule). When active age-priced streams (decoding,
resume, or terminal cleanup, including under `throughput` while terminal cleanup
carries `terminal_age_price > 0`) exist and a full forward-pass decode step
(`Decode` or `Speculative`) is measured before any pure-prefill peer of that
family, cold discovery seeds from the smallest eligible legal catalog capacity
across both solo (`B == 1`) and packed (`B >= 2`) shapes by aggregate token
capacity (preferring solo on ties, respecting atomic spans and
terminal/deferred-prefill constraints). If a cold-seed discovery completes with
missing or zero usable GPU timing while that family still lacks a measured peer,
the family backs off whenever an emitted age-priced service candidate (`Decode`,
`Speculative`, `Resume`, `Mixed` with at least one decode/speculative/resume
lane, or terminal-cleanup `Snapshot` including terminal boundary captures) is
available, yielding until such a service step completes (prompt-only `Mixed`,
`Init`, `Restore`, `Vision`, and interior-anchor `Snapshot` neither trigger
yield nor clear backoff; when none is emitted, the seed stays runnable). After
two consecutive unmeasured cold-seed failures in a family, the seed yields once
more to any emitted service candidate and then falls back to natural-fit (and
packed) discovery; any positive pure-prefill GPU sample (solo or packed) resets
backoff and the failure counter. Once at least one pure-prefill peer (solo or
packed) is measured, unmeasured solo capacities `<= natural_fit` and unmeasured
packed prefill shapes compete by `ValueRate` via a positive GPU-derived
estimate: first a measured equal-capacity peer (preferring same batch class,
then same graph kind), else linear interpolation between the nearest smaller
peer (or fastest measured decode) and nearest strictly larger peer, else upward
secant extrapolation from two smaller measured anchors (two largest smaller
peers, or decode floor and largest smaller peer) whenever the larger anchor is
strictly slower. (Checkpoint work-budget planning in `checkpoints.rs` uses a
stricter bounded peer policy for unmeasured smaller ordinary prefill capacities:
it requires two bounding points — bracketing peers `(c_lo, c_hi)`, `(0, decode_floor)`
with `c_hi`, or two upper peers `(c_hi, c_hi2)` clamped below by the
proportional floor — and never extrapolates above the largest measured catalog
capacity so unmeasured larger shapes stay unknown until executed.) First execution drains the queue (`!is_fresh`), commits as
`TimingOrigin::Discovery` without earning refresh credit, and records actual GPU
duration. Indeterminate (`0`) outranks determinate by useful value, then shorter
time, more requests, less recently used requests, and smaller padding; unknown
and stale dispatches drain the queue and recheck freshness on commit.

## Funded timing refresh

Ordinary valid completions earn `(0.002 / 0.998) * duration` (queued: max rank
GPU; isolated: `max(GPU, wall)`), capped at 5 ms; discovery earns none. Full
credit (2,495 ms cumulative credited ordinary execution across idle gaps, as
bounded credit `<= 5 ms` and debt survive idle) allows one stale alternative to
displace the ordinary winner, ordered by `max(observed_at_ns, last_attempt_ns)`
then useful-value rank. Attempts advance on commit, invalid timings pay
isolated wall time without freshening, ordinary winners refresh for free,
speculative refreshes pay one complete program once, cancellation suppresses
publication without inventing timing, and one probe may be active. Expense
obeys `P <= (0.002 / 0.998) * O + D` (aggregate bound with one nonpreemptible
overrun; not a decode-stall cap).

## Funded acceptance learning

Ordinary completions earn a separate `(0.01 / 0.99) * raw_duration`, capped at
5 ms. Full credit permits one acceptance probe (disabled in fixed-width mode;
timing refresh takes precedence; one active probe total) offering at least one
lane depth beyond the ordinary choice, beating it under Hoeffding optimistic
yield, and leaving output and context to use the observation; probes rank by
optimistic gain per physical duration, then least-informed added prefix,
shorter duration, and smaller geometry. A probe pays incremental duration
beyond the displaced ordinary baseline, floored at `min(duration, 5 ms)`:
`charge = max(duration - ordinary_duration, min(duration, 5 ms))` (including
readiness stalls), bounding cumulative charges by
`C <= (0.01 / 0.99) * O + D_extra`. Observations stop at each lane's
`min(D + 1, W)` ceiling; ledgers never double-charge, retain bounded credit and
debt across idle, and on abort discard positive credit while keeping debt. Cost
models subtract readiness stalls whereas ledgers use raw physical time.
`flare_scheduler_execution_nanoseconds_total` and
`flare_scheduler_executions_total` report ordinary, discovery, refresh, and
acceptance-learning executions separately.

## Service accounting and publication

`commit` records resident runnable handles, generations, and measured catalog
normalizers (excluding later admissions and external-restore waiters;
generation checks prevent cancelled handles from charging slot replacements).
`complete` validates every lane before mutating costs, acceptance, prices, or
committed state. Useful service uses deltas against committed counters; each
positive-device frame adds one service interval (queued: max rank GPU;
isolated: `max(GPU, wall)`), crediting zero to unselected participants without
invalidating unrelated plans.

Completion initially records zero deliveries; the first visible
`published_output` for that fence replaces the interval's delivery update with
one served delivery (`delivered = duration_ms`, normalizer `1.0`), ignoring
later burst tokens. Publication must precede the next completion so price
correction never rewinds across frames; output age uses host publication time
independently of device accounting. Missing delivery history on a first visible
burst initializes from `ServicePrice::initial(1.0)` and applies the served
interval; token prices follow `rebase`/`rebase_upward`
([Useful service and selection](#useful-service-and-selection)).

## Planning and the execution queue

Scheduling runs through `advance_to`, `plan`, `commit`, `complete` (plus
`complete_packed_round`, `complete_with_survival`, and
`complete_packed_round_with_survival` for GPU allocation or survival sidecars),
and `published_output`. Plans freeze shape, lane work, epochs, duration, and
score; `commit` verifies ownership, epochs, resources, and feedback
dependencies without rerunning selection. Cancellation stops selection
immediately while pinning pages and slots through the last submitted fence.

The transport has two frame slots. Ordinary decode, complete speculative
generation, and consecutive nonterminal `PREFILL` chunks may fill both only
when neither reaching prompt completion/conditioned-window limit nor arming or
landing on a checkpoint cut, and only with no active age-priced stream so
decoders re-compete after every prefill chunk. `RequestScheduler` separates
empty-queue admission (`plan_requires_empty_queue`) from trailing feedback
barriers (`plan_requires_feedback`): `TERMINAL_PREFILL` and sampling `PREFILL`
tail chunks still set `requires_feedback = true` so nothing can follow them
until completion, but may chain behind a preceding non-feedback `PREFILL` chunk
when no age-priced stream, grammar constraint, prompt-logprobs barrier,
already-armed checkpoint capture, completion input, probe, or stale cost barrier
is active. Armed checkpoint captures record their arming fence so completing an
earlier pipelined `PREFILL` chunk preserves captures armed for a chained tail
chunk (while still releasing unconsumed captures whose fence has completed).
`SCORED_PREFILL`, `MIXED`, `RESUME`, `VISION`, state ops, unknown/stale costs,
grammar, copy-only proposals, host-fed pending tokens/committed cursors,
history inputs, and phase transitions drain the window before replay. Note that
multi-process / cross-node `RankPeers::Processes` (`TensorParallelExecutor`)
conservatively collapses both flags to an empty-queue drain; tail chaining
applies to single-rank `GraphExecutor` and same-process `ThreadedExecutor`. Checkpoint cuts budget
exact frontend endpoints against `checkpoint_extra_work_fraction`
(`checkpoints.rs`, `cache_memory.rs`) using retained prefill/snapshot-copy
durations (pricing unmeasured smaller ordinary capacities from measured catalog
peers and the fastest decode floor via the bounded two-point policy above with
no upward extrapolation above the largest measured capacity, skipping remaining
unmeasured extras while keeping the anchor, allowing at
most one zero-priced terminal discovery capture when snapshot-copy cost is
unmeasured, and earning terminal budget from productive completed decode). For
packed multi-request prefill steps, `plan_checkpoints` advances a read-only
snapshot pool simulation (`SnapshotQuotePool`) sequentially across lanes so
each lane quotes disjoint destinations against preceding lanes' simulated
victim evictions and aliased backing pages, and `checkpoint_anchor_waiting`
checks pending resources against cumulative preceding claims plus one
(`wait_snapshots`) rather than dropping unguarded `Anchor` captures; see
[exact endpoint capture](gpu-prefix-cache.md#exact-endpoint-capture),
[branching and lifetime](gpu-prefix-cache.md#branching-and-lifetime), and
[packed-prefill-design.md](packed-prefill-design.md).

Feedback-dependent winners stay visible while ordinary work is queued, scored
from projected service and projected delivery ages at the queue's expected end
without mutating observed history, visible age, or committed state; if the
winner requires an empty window (including discovery and probes), submission
waits until drain and replans. Frames have no millisecond cap (overruns suspend
queueing until feedback without disqualifying the graph). A queued speculative
lane advances at most `min(lane ceiling, P)` tokens; page reservations cover
full ceiling and draft storage through the last submitted fence.

## Page growth, preemption, and readmission

Context limit bounds one request; aggregate page capacity bounds all active and
cached histories. Cache management follows declared attention storage:

| Attention mechanism | Growing history | Continuation state |
|---|---|---|
| Causal full or sparse attention | Append logical KV or latent/index pages | Partial page and saved hidden state |
| Compressed latent attention | Append pages at declared compression geometry | Compression interval, overlap, partial pages, and sliding window |
| Recurrent linear attention | No token-proportional pages for the recurrence | Recurrent matrices and convolution history |
| Sliding-window attention | Fixed window in a continuation row | Window contents and position |

Hybrid models combine these requirements; every prepared model shares one
page-growth policy driven by page size, draft-page headroom, and
continuation-row extent (never model names or per-model flags). Admission
reserves the prompt plus one output page (including image/conditioned requests)
without pre-reserving full output history; reservations grow a page ahead of
decode rounds, evicting unpinned prefix pages first while admission waits in
the bounded queue during shortage. Blocked reservations never prevent smaller queued requests from using available
resources; initial reservations exceeding the whole pool fail admission. In
`server::ModelRuntime`, pending admission takes an O(1) FIFO fast path when
`eligible_count <= 1`, when request slots and KV headroom are uncontested, when
the prefix cache is empty and KV headroom is comfortable (`!has_cached_prefixes
&& !kv_tight`), or once `PENDING_ADMISSION_FIFO_BYPASS_LIMIT` (`3`) consecutive
bypasses have occurred. Under slot contention (`eligible_count > free_slots`) or
tight KV headroom (`< 25%` free pages or a pending capacity block), it scans up
to `PENDING_ADMISSION_SCAN_WINDOW` (`128`) eligible queued requests to prioritize
warm prefix continuations (breaking ties by smaller uncached KV footprint when
cached or KV is tight) while skipping permanently invalid or unsupported entries
behind the FIFO head up to `PENDING_ADMISSION_INVALID_PROBE_LIMIT` (`512`) per
pass; if a larger invalid burst precedes a warm continuation, the scan stops at
that bound and falls back to the best candidate found so far (or the FIFO head)
so per-pass host work remains strictly O(1). When a running request still cannot
continue,
the newest eligible decoder publishes its terminal checkpoint when backing
allows and is readmitted with its history and remaining output budget (eviction
can require recomputing history; shared handling extends text-position and
image-index metadata before readmission). Output stream, stop/grammar state,
and penalty counts continue; device RNG restarts from a seed derived from
request seed and pre-preemption generated count. Requests exceeding the whole
pool end at that length. Image and conditioned requests retain reconstructible
sources and re-plan image work from the restored endpoint
([multimodal identity](gpu-prefix-cache.md#multimodal-identity)).

## Policy preferences

`PolicyConfig` (`helios/src/scheduler/policy.rs`), set before admission via
`configure_policy`:

| Field | Default | Meaning |
|---|---:|---|
| `output_token_value` | 64 | Prompt-value units per output token |
| `token_fairness` | 16 | Token-rate log-utility coefficient, value/ms |
| `delivery_fairness` | 4 | Delivery-share log-utility coefficient, value/ms |
| `decode_age_price` | 0.1 | Linear output-age cost coefficient, value/ms² |
| `terminal_value` | 256 | Value per terminal retirement, in prompt-token units |
| `terminal_age_price` | 1 | Linear terminal-wait cost coefficient, value/ms² |
| `adaptation_ms` | 100 | Service-price adaptation time |
| `estimate_ttl_ns` | 30,000,000,000 | Timing freshness interval (30 s) |
| `adaptive_verification_alpha` | 1 | Exponent on prefix-survival estimates (`> 0`) |
| `checkpoint_extra_work_fraction` | 0.05 | Fraction (`0..=1`) of prefill/decode time budgeted for optional checkpoint splits and copies |
| `coalescing_horizon_tokens` | 64 | Output-token horizon for decode-batch coalescing bonus on queued prefills |

Coefficients express throughput/cadence preferences, not latency guarantees
(zero disables a term). `flare run` defaults to `--scheduler-policy balanced`;
`--scheduler-policy throughput` zeroes `delivery_fairness` and
`decode_age_price` while keeping token fairness, output-token value, and
terminal terms. `--scheduler-terminal-value`, `--scheduler-terminal-age-price`,
and `--mtp-adaptive-verification-alpha` override those fields ([CLI design](cli-design.md)).

## Mixed execution contract

Mixed graphs declare `batch_capacity` in `2..=request_slots` (`<= 64`,
enumerated from core metadata), decode `token_capacity` in
`1..=completion_token_capacity` (`8` when omitted), and positive 64-aligned
`prefill_capacity` (`0` on non-mixed families). Core selection retains the
`speculation_enabled` variant matching the loaded mode (including width one
with draft-state maintenance); fixed-width limits apply identically to mixed
and separate graphs. At most one active row prefills, identified by `int32[1]`
`prefill_row` (`-1` for none) via `ScheduledStep::mixed`; prefix sums of
logical query lengths give packed offsets independent of slot IDs, inactive
rows and unused capacity perform no state mutation, and max packed extent is
`prefill_capacity + (batch_capacity - 1) * token_capacity` (`prefill_capacity >=
token_capacity` so decode-only cohorts fit).

Selection compares decode-only cohorts against best prompt row plus top
decoders (prompt-only is legal), keyed by `(kind, batch, width,
prefill_capacity)`, and includes mixed shapes in service-rate references and
two-stage lookahead (prompt absent, ready, or newly enabled). Completion
commits prompt work plus optional first token on the prompt row and accepted
prefixes on decode rows, drains feedback before queueing another frame, and
shares all checkpoint, acceptance, publication, cancellation, and
fenced-retirement contracts; state-row reservations cover max verification
width across separate and mixed catalogs. Captured mixed forwards share packed
target execution across phases (proposals, commit, output projection,
collectives, sampling); Helios never synthesizes mixed steps. With
`--mixed-prefill`, `ignition/components/capacity.py::mixed_shapes` pairs each
batch `>= 2` with every prompt bucket at width one and one multiplicative-midpoint
anchor prompt bucket per wider width inside the target-token envelope.

## DP-EP wave election and routing

For single-host data-parallel / expert-parallel (`ParallelismContract::DpEp`)
cores, each rank thread owns an independent `RequestScheduler` and KV pool
while synchronizing every cross-rank collective graph through
[`helios/src/execution/dp_ep.rs`](../helios/src/execution/dp_ep.rs) and
[`helios/src/server/runtime/dp_ep_runtime.rs`](../helios/src/server/runtime/dp_ep_runtime.rs):

- **Prefix-affinity routing (`DpRouter`):** computes chained `XxHash3_64`
  fingerprints at 64-token (`HASH_BLOCK_TOKENS`) boundaries plus the exact
  prompt length into a bounded LRU prefix directory
  (`ROUTER_MAX_DIRECTORY_ENTRIES = 65_536`). On routing, it scans deepest to
  shallowest for the deepest cached prefix held by a strict subset of ranks
  within `min_load + ROUTER_MAX_SKEW` (`ROUTER_MAX_SKEW = 2`) and per-rank
  `max_active`; when every rank already holds the deepest matching prefix (for
  example, a shared system prompt) or no warm rank is eligible, it selects a
  least-loaded rank with zero skew tie-broken by the full-prompt hash.
  Narrow-mode replicated admissions record fleet-wide residency in one pass via
  `route_replicated` / `route_group_replicated`, and multi-item groups (such as
  `/v1/completions` `n > 1`) route atomically to one rank via `route_group`.
- **Shared single-host DP-EP prefix offload (`SharedDpEpRankStore`):** in Wide
  mode, any rank publishes and restores checkpoints through the shared
  single-host store (routing DMA exclusively to the calling rank's GPU); in
  Narrow lockstep mode, only Rank 0 publishes checkpoints (`0×` duplicate D2H)
  and performs host lookup, broadcasting any agreed hit via
  `agree_narrow_host_hit` so all `W` GPUs restore the immutable host record in
  parallel and commit lockstep once every rank completes (with a cycle-latched
  `HostStore::has_records()` gate skipping the host-hit barrier completely while
  the shared store is empty).
- **Per-rank DP-EP planning (`helios/src/scheduler/policy.rs`):** rank-local
  steps (`Snapshot`, `Init`, `Restore`, `Vision`, `Resume`) run independently
  via `plan_rank_local` (yielding after one step whenever a sibling waits at
  the collective barrier). Collective proposals read one `dp_ep_ready_summary`
  snapshot per wave and plan candidate cohorts through `plan_packed_prefill`,
  `plan_single_prefill`, `plan_speculative_shape`, and `plan_decode_shape`.
  Idle peers in a collective wave stage `live_rows = 0` via
  `Inputs::pack_zero_live` (`ScoredPrefill` / `prompt_logprobs` is rejected at
  admission).
- **Deterministic wave election (`decide_dp_ep_wave`):** elects `Stop`, `Idle`,
  same-`CollectiveClass` single-strip `Hetero` waves (gated strictly on
  `ep_max_local_tokens > 0` and fleet effective tokens `<= ep_hetero_recv_tokens`,
  failing closed to `Homogeneous` when `ep_max_local_tokens == 0`), or
  `Homogeneous` waves. Bounded starvation guards (`should_choose_prefill`, shared
  with Narrow mode) prefer decode while `max_prefill_wait < MAX_PREFILL_WAIT_WAVES`
  (`2`) and yield to prefill once prefill reaches that bound while
  `max_decode_wait < MAX_DECODE_WAIT_WAVES` (`1`), keeping `decode_wait_waves`
  incrementing when `SpecWidthOne` runs as a fallback for a proposed multi-token
  decode graph and ranking `FullMainOnly` prefills ahead of `work_tokens` among
  non-starved proposals while wait-age ordering prevents starvation across
  incompatible prefill classes.

## Verification

CPU unit/phase tests and live HTTP integration against an idle 4-slot /
4096-prefill native service (run for ordinary, fixed-width, and adaptive
speculative modes):

```sh
cargo test --manifest-path helios/Cargo.toml --features server --lib scheduler::
cargo test --manifest-path helios/Cargo.toml --features server --lib \
  server::runtime::phase_tests::
cargo test --locked --release --manifest-path helios/Cargo.toml \
  --features runtime-core,server --target-dir flare-cli/target

FLARE_RUN_CUDA_TESTS=1 FLARE_SCHEDULER_TEST_URL=http://127.0.0.1:18131 \
  .venv/bin/python -m pytest -q -s tests/server/test_scheduler.py
```

Synthetic scheduler traces and client SSE arrival gaps do not establish GPU
throughput or per-token GPU latency; mixed capture correctness requires a core
containing mixed forwards.
