/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    collections::{HashMap, HashSet, VecDeque, hash_map::Entry},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
        mpsc,
    },
    thread::{self, JoinHandle},
};

use tokio::sync::{mpsc as async_mpsc, oneshot};

use crate::{
    AdmissionError, Error, ExecutionError, Failure, Result, Shutdown,
    cache::ConditioningEvent,
    execution::{ExecutionManifest, GraphKind, RankExecutor, SamplingMode},
    model::{ModelConfig, SamplingParameters},
    scheduler::{
        RequestHandle, RequestPhase, RequestScheduler, RequestSpec, ScheduledPlan, ScheduledStep,
    },
};

pub struct Prompt {
    pub tokens: Vec<u32>,
    /// Sorted token counts of exact rendered message prefixes.
    pub message_boundaries: Vec<usize>,
    pub data: crate::model::PromptData,
    pub conditioned_inputs: Vec<crate::frontend::images::PreparedImageInput>,
    pub conditioning: Vec<ConditioningEvent>,
    pub sampling: SamplingParameters,
    pub core_parameters: crate::model::CoreParameters,
    pub max_new_tokens: u32,
    pub reasoning_cut: Option<ReasoningCut>,
    pub stop_sequences: Vec<Vec<u32>>,
    pub stop_strings: Vec<String>,
    pub grammar: Option<crate::grammar::RequestGrammar>,
    /// Output framing used to track open reasoning while `grammar` is active.
    pub grammar_reasoning: Option<crate::output::OutputConfig>,
    /// Lazy O(1) TMLv0 frame-protocol guard for unconstrained TMLv0 requests.
    pub(crate) tml_guard: Option<crate::output::tml::TmlFrameGuard>,
    /// Lazy zero-DMA-outside-invoke DSML duplicate-parameter guard for unconstrained DSML requests.
    pub(crate) dsml_guard: Option<crate::output::dsml::DsmlParameterGuard>,
    /// Generate through end-of-sequence tokens until the output limit, as vLLM's `ignore_eos`.
    pub ignore_eos: bool,
    pub logprobs: bool,
    pub logprob_token_ids: Vec<u32>,
    pub prompt_logprobs: bool,
    /// Retain the last eligible interior message boundary as the conversation anchor
    /// under nonzero `checkpoint_extra_work_fraction`.
    pub preserve_message_anchor: bool,
}

#[derive(Clone)]
pub struct ReasoningCut {
    /// Forced token sequence emitted when reasoning is still open at the cap
    /// (the contract's close token, optionally followed by silent text-frame
    /// opener control tokens such as TMLv0 `<|message_model|><|content_text|>`).
    pub close: Vec<u32>,
    /// Output tokens available after the budget pass.
    pub after: u32,
    pub output: Option<crate::output::OutputConfig>,
}

impl Prompt {
    pub(super) fn clone_for_replica(&self) -> Self {
        Self {
            tokens: self.tokens.clone(),
            message_boundaries: self.message_boundaries.clone(),
            data: self.data.clone(),
            conditioned_inputs: self.conditioned_inputs.clone(),
            conditioning: self.conditioning.clone(),
            sampling: self.sampling.clone(),
            core_parameters: self.core_parameters.clone(),
            max_new_tokens: self.max_new_tokens,
            reasoning_cut: self.reasoning_cut.clone(),
            stop_sequences: self.stop_sequences.clone(),
            stop_strings: self.stop_strings.clone(),
            grammar: self
                .grammar
                .as_ref()
                .map(crate::grammar::RequestGrammar::deep_clone),
            grammar_reasoning: self.grammar_reasoning.clone(),
            tml_guard: self.tml_guard.clone(),
            dsml_guard: self.dsml_guard.clone(),
            ignore_eos: self.ignore_eos,
            logprobs: self.logprobs,
            logprob_token_ids: self.logprob_token_ids.clone(),
            prompt_logprobs: self.prompt_logprobs,
            preserve_message_anchor: self.preserve_message_anchor,
        }
    }

    fn output_event_capacity(&self, minimum: usize, observed: bool) -> Result<usize> {
        // Each generated token produces at most one presentation event and one
        // optional observation. A reasoning cut's forced tokens are part of `after`.
        // Prompt-score chunks cover disjoint, nonempty ranges of the original prompt.
        let tokens = u64::from(self.max_new_tokens)
            + u64::from(self.reasoning_cut.as_ref().map_or(0, |cut| cut.after));
        let events = usize::try_from(tokens)
            .ok()
            .and_then(|tokens| tokens.checked_mul(if observed { 2 } else { 1 }))
            .and_then(|events| {
                events.checked_add(if self.prompt_logprobs { self.tokens.len() } else { 0 })
            })
            // Text-stop flush, terminal completion, and the first failure.
            .and_then(|events| events.checked_add(3))
            .map(|events| events.max(minimum))
            .filter(|events| *events <= tokio::sync::Semaphore::MAX_PERMITS)
            .ok_or_else(|| {
                Error::admission(AdmissionError::Invalid, "output event budget is too large")
            })?;
        Ok(events)
    }
}

#[derive(Clone, Debug)]
pub enum GenerationEvent {
    Token(u32),
    LogprobToken(crate::execution::TokenLogprobs),
    Protocol(Vec<crate::output::Piece>),
    PromptLogprobs { start: usize, tokens: Vec<u32>, values: Vec<Option<crate::execution::PromptLogprobs>> },
    ObservedToken {
        token: u32,
        timestamp_ns: Option<u64>,
    },
    Finished {
        prompt_tokens: usize,
        generated_tokens: u32,
        reused_prompt_tokens: u64,
        reason: &'static str,
        termination: crate::output::Termination,
        stop_sequence: Option<String>,
    },
    AdmissionRejected(Error),
    Error(Error),
}

const OUTCOME_PENDING: u8 = 0;
const OUTCOME_GENERATED: u8 = 1;
const OUTCOME_READER_DROPPED: u8 = 2;
const OUTCOME_COMPLETED: u8 = 3;
const OUTCOME_CANCELLED: u8 = 4;
const OUTCOME_FAILED: u8 = 5;

/// Atomic outcome state shared between the model worker (`Incoming`) and the
/// response consumer (`Generation`). Each request increments at most one of
/// `completed`, `cancelled`, or `failed` without decrementing counters.
#[derive(Clone)]
struct RequestOutcome {
    state: Arc<AtomicU8>,
    metrics: Arc<super::metrics::Metrics>,
    /// When true, normal worker completion parks in `OUTCOME_GENERATED` until
    /// the response consumer confirms output processing succeeded, rejects
    /// output as failed, or drops the reader.
    defer_completion: bool,
}

impl RequestOutcome {
    fn new(metrics: Arc<super::metrics::Metrics>, defer_completion: bool) -> Self {
        Self {
            state: Arc::new(AtomicU8::new(OUTCOME_PENDING)),
            metrics,
            defer_completion,
        }
    }

    fn transition<'a>(&'a self, next: impl Fn(u8) -> Option<(u8, Option<&'a AtomicU64>)>) {
        let mut current = self.state.load(Ordering::Acquire);
        while let Some((target, counter)) = next(current) {
            match self.state.compare_exchange_weak(
                current,
                target,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    if let Some(counter) = counter {
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                    return;
                }
                Err(actual) => current = actual,
            }
        }
    }

    fn record_generated(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING if self.defer_completion => Some((OUTCOME_GENERATED, None)),
            OUTCOME_PENDING => Some((OUTCOME_COMPLETED, Some(&self.metrics.completed))),
            OUTCOME_READER_DROPPED if self.defer_completion => {
                Some((OUTCOME_CANCELLED, Some(&self.metrics.cancelled)))
            }
            OUTCOME_READER_DROPPED => Some((OUTCOME_COMPLETED, Some(&self.metrics.completed))),
            _ => None,
        });
    }

    fn record_completed(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_GENERATED => {
                Some((OUTCOME_COMPLETED, Some(&self.metrics.completed)))
            }
            _ => None,
        });
    }

    fn record_cancelled(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_READER_DROPPED => {
                Some((OUTCOME_CANCELLED, Some(&self.metrics.cancelled)))
            }
            _ => None,
        });
    }

    fn record_failed(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING | OUTCOME_GENERATED | OUTCOME_READER_DROPPED => {
                Some((OUTCOME_FAILED, Some(&self.metrics.failed)))
            }
            _ => None,
        });
    }

    fn on_reader_drop(&self) {
        self.transition(|current| match current {
            OUTCOME_PENDING => Some((OUTCOME_READER_DROPPED, None)),
            // Deferred consumers explicitly call `complete_output()` on validated
            // delivery; dropping in `OUTCOME_GENERATED` means the response was
            // aborted or disconnected before validation.
            OUTCOME_GENERATED => Some((OUTCOME_CANCELLED, Some(&self.metrics.cancelled))),
            _ => None,
        });
    }
}

pub struct Generation {
    pub events: async_mpsc::Receiver<GenerationEvent>,
    // Finished responses still consume host admission capacity until their reader
    // releases them. GPU request slots and cache pages have a separate lifetime.
    _capacity: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    admission: oneshot::Receiver<Result<()>>,
    /// Completes before stop matching or decoding can hide the first token,
    /// carrying the request's finalized reused prompt token count.
    first_token: Option<oneshot::Receiver<Result<u64>>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
    outcome: RequestOutcome,
    pub(super) enqueue_ns: Option<u64>,
}

/// A buffered group starts consuming output after one choice is admitted;
/// other choices may still be waiting for model capacity.
pub(super) async fn await_admission(generations: &mut [Generation]) -> Result<()> {
    use std::{future::Future, pin::Pin, task::Poll};
    std::future::poll_fn(|cx| {
        let mut admitted = generations.is_empty();
        for generation in generations.iter_mut() {
            if let Some(error) = generation
                .failure
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
            {
                return Poll::Ready(Err(error));
            }
            match Pin::new(&mut generation.admission).poll(cx) {
                Poll::Ready(Ok(Ok(()))) => admitted = true,
                Poll::Ready(Ok(Err(error))) => return Poll::Ready(Err(error)),
                Poll::Ready(Err(_)) => return Poll::Ready(Err(generation.failure())),
                Poll::Pending => {}
            }
        }
        if admitted {
            Poll::Ready(Ok(()))
        } else {
            Poll::Pending
        }
    })
    .await
}

impl Generation {
    pub(super) fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub(super) fn complete_output(&self) {
        self.outcome.record_completed();
    }

    pub(super) fn fail_output(&self) {
        // Record failure before signalling cancellation so the worker cannot
        // classify the aborted request as cancelled.
        self.outcome.record_failed();
        self.cancel();
    }

    pub(super) async fn wait_for_first_token(&mut self) -> Result<u64> {
        match self.first_token.take() {
            Some(receiver) => receiver.await.unwrap_or_else(|_| Err(self.failure())),
            None => Ok(0),
        }
    }

    pub(super) fn has_pending_first_token(&self) -> bool {
        self.first_token.is_some()
    }

    pub(super) fn take_reused_prompt_tokens(&mut self) -> Option<u64> {
        let receiver = self.first_token.as_mut()?;
        match receiver.try_recv() {
            Ok(Ok(reused)) => {
                self.first_token = None;
                Some(reused)
            }
            Ok(Err(_)) | Err(oneshot::error::TryRecvError::Closed) => {
                self.first_token = None;
                None
            }
            Err(oneshot::error::TryRecvError::Empty) => None,
        }
    }

    pub fn failure(&self) -> Error {
        self.failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "model worker closed without a terminal completion",
                )
            })
    }
}
impl Drop for Generation {
    fn drop(&mut self) {
        self.outcome.on_reader_drop();
        self.cancel();
    }
}

struct Incoming {
    _capacity: Option<Arc<tokio::sync::OwnedSemaphorePermit>>,
    _rank_load: Option<crate::execution::dp_ep::RankLoadGuard>,
    arrival_ns: u64,
    publications: std::cell::Cell<u64>,
    prompt: Prompt,
    events: async_mpsc::Sender<GenerationEvent>,
    admission: Mutex<Option<oneshot::Sender<Result<()>>>>,
    first_token: std::cell::Cell<Option<oneshot::Sender<Result<u64>>>>,
    cancelled: Arc<AtomicBool>,
    failure: Arc<Mutex<Option<Error>>>,
    outcome: RequestOutcome,
    metrics: Arc<super::metrics::Metrics>,
    observation: Option<bool>,
    /// Consult the host prefix store at admission; cleared after a failed restore.
    host_lookup: bool,
    /// Admitted once already, so the admission counter is not advanced again.
    readmitted: bool,
    prompt_score_end: usize,
    prompt_scored: usize,
    /// Retry admission only after the relevant progress event occurs.
    blocked: Option<AdmissionBlock>,
    /// Pool lookup started on arrival. A ticket that will never be answered is
    /// replaced when next selected for admission; pending tickets survive until
    /// prefill submission.
    /// Cancellation drops the ticket with the `Incoming`.
    pool_lookup: Option<flare_selene::pool::LookupTicket>,
    /// Start of the pending ticket's admission grace period; reset on replacement.
    pool_lookup_started: Option<std::time::Instant>,
    /// Bounds stale-ticket refreshes after GPU prefix eviction to one per admission episode.
    pool_lookup_reissued: bool,
    /// Replaced on readmission and counted once when this request ends.
    host_lookup_outcome: Option<crate::offload::LookupOutcome>,
    pool_plan: Option<crate::scheduler::AdmissionPlan>,
    restore_wait: RestoreWait,
    /// Device grammar-enforcement mode when `prompt.grammar` is present.
    /// `None` derives the initial mode from `prompt.grammar_reasoning`;
    /// `Some(true)` validates reasoning tokens on the host so speculation and
    /// two-frame pipelining stay enabled; `Some(false)` enforces masks on GPU.
    grammar_reasoning_mode: Option<bool>,
    /// Single-step vocabulary bitmask requested by `prompt.tml_guard` after a
    /// multi-token header/protocol violation. Consumed on the next generated token
    /// so the request immediately returns to unconstrained pipelined decoding.
    one_shot_mask: Option<Vec<i32>>,
    /// True on non-owner ranks holding a lockstep Narrow-mode replica; suppresses all
    /// HTTP channel writes, admission notifications, outcome counters, and client-side
    /// cancellation side effects while keeping scheduler/KV/grammar state bit-identical.
    shadow_replica: bool,
    /// Monotonic identifier assigned identically to the owner and every shadow replica when a
    /// request enters lockstep DP-EP narrow mode (`0` outside dual-mode ingress assignment).
    pub(super) narrow_request_id: u64,
}

/// Reason an [`Incoming`] request is parked until admission can make progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdmissionBlock {
    /// Waiting on scheduler GPU capacity; wakes when resource counts or completed fence advance.
    Capacity((crate::cache::Fence, usize, usize, usize)),
    /// Waiting on a host-store inbound restore slot; wakes only on `StoreEvent::Fetched`,
    /// restore-wait deadline expiry, or pool-lookup completion.
    StoreInbound,
    /// Coalesced behind an active in-flight leader prefilling the same uncached prefix boundary;
    /// wakes as soon as the leader publishes or passes `target_tokens`, exits prefill, or cancels.
    InFlightPrefix {
        leader: RequestHandle,
        target_tokens: usize,
    },
}

impl AdmissionBlock {
    fn is_blocked(
        self,
        resources: (crate::cache::Fence, usize, usize, usize),
        scheduler: &RequestScheduler,
    ) -> bool {
        match self {
            Self::Capacity(saved) => saved == resources,
            Self::StoreInbound => true,
            Self::InFlightPrefix {
                leader,
                target_tokens,
            } => prefix_coalesce::leader_pending(scheduler, leader, target_tokens),
        }
    }

    fn waits_on_resources(self) -> bool {
        matches!(self, Self::Capacity(_) | Self::StoreInbound)
    }
}

/// Maximum consecutive times contested pending admission may admit a cached
/// continuation or smaller uncached-footprint request ahead of the oldest
/// eligible FIFO request before forcing FIFO progress.
const PENDING_ADMISSION_FIFO_BYPASS_LIMIT: usize = 3;

/// Free KV page divisor (`1 / 4 = 25%`) below which pending admission treats
/// KV headroom as contested even while request slots remain available.
const PENDING_ADMISSION_LOW_FREE_PAGES_DIVISOR: usize = 4;

/// Maximum eligible pending requests inspected during one contested admission
/// priority scan to bound worst-case host work under deep arrival queues while
/// still seeing past C1024/C2048 cold-arrival bursts.
const PENDING_ADMISSION_SCAN_WINDOW: usize = 128;

/// Maximum invalid or unsupported queued entries skipped behind `first_eligible`
/// in a single contested admission scan, keeping worst-case per-pass traversal
/// strictly O(1) even on queues dominated by invalid requests while still
/// seeing past invalid bursts larger than [`PENDING_ADMISSION_SCAN_WINDOW`].
const PENDING_ADMISSION_INVALID_PROBE_LIMIT: usize = 512;

/// Permanent admission-planning failures safe to cache in `pending_invalid_plans`.
///
/// Only `AdmissionError::Invalid` (request/parameter/scored-catalog validation)
/// and `ExecutionError::State` (returned by `PrefixHistory::append` on invalid
/// conditioning-event ordering/bounds) are permanently unplannable for an
/// immutable queued prompt; transient variants (`Capacity`, `Unavailable`,
/// `Context`, `Conflict`) are never cached.
#[inline]
fn is_permanent_plan_rejection(err: &Error) -> bool {
    matches!(
        err,
        Error::Admission(AdmissionError::Invalid(_))
            | Error::Execution(crate::ExecutionError::State(_))
    )
}

enum HostAdmission {
    Admitted(
        RequestHandle,
        Option<crate::offload::LookupOutcome>,
        Option<crate::cache::PrefixKey>,
    ),
    DeferredStoreInbound,
    DeferredInFlightPrefix {
        leader: RequestHandle,
        target_tokens: usize,
    },
}

/// Capacity waiting is charged once per admission episode. Expiry wakes a blocked request
/// once; a failed recompute admission still waits for resources instead of polling lookups.
#[derive(Default)]
struct RestoreWait {
    started: Option<std::time::Instant>,
    retry_at: Option<std::time::Instant>,
}

impl RestoreWait {
    fn defer(&mut self, transfer_seconds: f64, prefill_saved_seconds: f64) -> bool {
        let now = std::time::Instant::now();
        let started = *self.started.get_or_insert(now);
        let waited = now.duration_since(started).as_secs_f64();
        let budget = 0.5 * prefill_saved_seconds - transfer_seconds;
        self.retry_at = None;
        if flare_selene::worth_restore(transfer_seconds + waited, prefill_saved_seconds)
            && let Ok(remaining) = std::time::Duration::try_from_secs_f64(budget - waited)
        {
            self.retry_at = now.checked_add(remaining);
        }
        self.retry_at.is_some()
    }
}

/// Source class for row-only host restores so slow remote or NVMe claims cannot
/// raise the admission floor for fast local DRAM hits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RowRestoreSource {
    pooled: bool,
    tier: flare_selene::Tier,
}

fn row_restore_source(hit: &flare_selene::HostHit) -> RowRestoreSource {
    RowRestoreSource {
        pooled: hit.pooled,
        tier: hit.tier,
    }
}

#[derive(Default)]
struct RowRestoreBucket {
    in_flight: usize,
    samples: [f64; 3],
    count: usize,
    next: usize,
    last_median: Option<(f64, std::time::Instant)>,
}

/// Observed end-to-end setup and transfer latency for row-only host restores
/// (`pages == 0`), tracked per source tier and separately from bulk page transfer
/// bandwidth so tiny row-only fetches neither distort bulk bandwidth medians nor
/// let slow remote/NVMe claims raise the admission floor for fast local DRAM hits.
#[derive(Default)]
struct RowRestoreLatency {
    in_flight: HashMap<crate::cache::PrefixKey, (RowRestoreSource, std::time::Instant)>,
    buckets: HashMap<RowRestoreSource, RowRestoreBucket>,
}

impl RowRestoreLatency {
    const RECOVERY_SECONDS: f64 = 10.0;

    fn start(&mut self, key: crate::cache::PrefixKey, source: RowRestoreSource) {
        let now = std::time::Instant::now();
        if let Some((previous, _)) = self.in_flight.insert(key, (source, now))
            && let Some(bucket) = self.buckets.get_mut(&previous)
        {
            bucket.in_flight = bucket.in_flight.saturating_sub(1);
        }
        let bucket = self.buckets.entry(source).or_default();
        bucket.in_flight += 1;
    }

    fn finish(&mut self, key: &crate::cache::PrefixKey, ok: bool) {
        let Some((source, started)) = self.in_flight.remove(key) else {
            return;
        };
        if let Some(bucket) = self.buckets.get_mut(&source) {
            bucket.in_flight = bucket.in_flight.saturating_sub(1);
        }
        if !ok {
            return;
        }
        self.observe(source, started.elapsed().as_secs_f64());
    }

    fn observe(&mut self, source: RowRestoreSource, seconds: f64) {
        if !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let bucket = self.buckets.entry(source).or_default();
        bucket.samples[bucket.next] = seconds;
        bucket.next = (bucket.next + 1) % bucket.samples.len();
        bucket.count = (bucket.count + 1).min(bucket.samples.len());
        let mut ordered = bucket.samples;
        ordered[..bucket.count].sort_by(f64::total_cmp);
        // Lower median on even sample counts (symmetric with Rate's upper median for
        // throughput) so a single slow spike clears on the first fast recovery probe.
        bucket.last_median = Some((ordered[(bucket.count - 1) / 2], std::time::Instant::now()));
    }

    fn estimate_seconds(&self, source: RowRestoreSource) -> f64 {
        let Some(bucket) = self.buckets.get(&source) else {
            return 0.0;
        };
        let Some((median, last)) = bucket.last_median else {
            return 0.0;
        };
        if bucket.in_flight > 0 {
            return median;
        }
        median * 0.5f64.powf(last.elapsed().as_secs_f64() / Self::RECOVERY_SECONDS)
    }
}
impl Drop for Incoming {
    fn drop(&mut self) {
        if self.shadow_replica {
            return;
        }
        if let Some(outcome) = self.host_lookup_outcome {
            self.metrics.host_lookup_outcome(outcome);
        }
    }
}

impl Incoming {
    pub(super) fn clone_shadow_replica(&self) -> Self {
        let (events, _unused_rx) = async_mpsc::channel(1);
        Self {
            _capacity: None,
            _rank_load: None,
            arrival_ns: self.arrival_ns,
            publications: Default::default(),
            prompt: self.prompt.clone_for_replica(),
            events,
            admission: Mutex::new(None),
            first_token: std::cell::Cell::new(None),
            cancelled: self.cancelled.clone(),
            failure: Arc::new(Mutex::new(None)),
            outcome: RequestOutcome::new(self.metrics.clone(), false),
            metrics: self.metrics.clone(),
            observation: self.observation,
            host_lookup: self.host_lookup,
            readmitted: self.readmitted,
            prompt_score_end: self.prompt_score_end,
            prompt_scored: self.prompt_scored,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: RestoreWait::default(),
            grammar_reasoning_mode: self.grammar_reasoning_mode,
            one_shot_mask: self.one_shot_mask.clone(),
            shadow_replica: true,
            narrow_request_id: self.narrow_request_id,
        }
    }

    fn speculative_grammar_reasoning(&self) -> bool {
        self.prompt.grammar.is_some()
            && self.grammar_reasoning_mode.unwrap_or_else(|| {
                self.prompt.grammar_reasoning.as_ref().is_some_and(|out| {
                    out.content.start == crate::output::tagged::OutputStart::Reasoning
                })
            })
    }

    fn allow_reasoning_reentry(&self) -> bool {
        self.prompt.grammar.is_some()
            && self.prompt.grammar_reasoning.as_ref().is_some_and(|out| {
                matches!(
                    out.syntax.tools.as_ref().map(|t| t.kind),
                    Some(
                        crate::model::contract::ToolParserKind::Atem
                            | crate::model::contract::ToolParserKind::TmlJson
                    )
                )
            })
    }

    fn spec(&self, speculative: bool) -> RequestSpec {
        RequestSpec {
            message_boundaries: self.prompt.message_boundaries.clone(),
            prompt: self.prompt.tokens.clone(),
            conditioning: self.prompt.conditioning.clone(),
            max_new_tokens: self.prompt.max_new_tokens,
            // Non-speculative models gain no multi-token verification from unmasked
            // reasoning; disabling two-frame pipelining avoids in-flight overshoot at
            // `</think>` and lets the grammar mask toggle in place without parking.
            grammar_constrained: self.one_shot_mask.is_some()
                || (self.prompt.grammar.is_some()
                    && (!speculative || !self.speculative_grammar_reasoning())),
            prompt_logprobs: self.prompt_scored < self.prompt_score_end,
            growable_output: true,
            preserve_message_anchor: self.prompt.preserve_message_anchor,
        }
    }

    fn clear_pool_lookup(&mut self) {
        self.pool_lookup = None;
        self.pool_lookup_started = None;
        self.pool_lookup_reissued = false;
        self.pool_plan = None;
    }

    fn poll_pool_lookup(&mut self) {
        if self.pool_lookup_started.is_some()
            && self.pool_lookup.as_ref().is_some_and(|ticket| {
                !matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            })
        {
            self.pool_lookup_started = None;
            self.blocked = None;
        }
    }

    fn poll_restore_wait(&mut self, now: std::time::Instant) {
        if self.restore_wait.retry_at.is_some_and(|deadline| now >= deadline) {
            self.restore_wait.retry_at = None;
            self.blocked = None;
        }
    }

    fn awaits_pool(&self, now: std::time::Instant) -> bool {
        self.pool_lookup.as_ref().is_some_and(|ticket| {
            matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
                && self
                    .pool_lookup_started
                    .is_some_and(|started| now.saturating_duration_since(started) < ticket.grace())
        })
    }

    fn prompt_score_range(&self, start: usize, tokens: usize) -> std::ops::Range<usize> {
        let first = (if start == 0 { 0 } else { start + 1 }).max(self.prompt_scored);
        first..(start + tokens + 1).min(self.prompt_score_end)
    }

    fn finish_cancelled(&self, carried: Carried) {
        if self.shadow_replica {
            return;
        }
        self.outcome.record_cancelled();
        self.emit(GenerationEvent::Finished {
            prompt_tokens: carried.prompt_tokens.unwrap_or(self.prompt.tokens.len()),
            generated_tokens: carried.generated_tokens,
            reused_prompt_tokens: carried.reused_prompt_tokens.unwrap_or(0),
            reason: "stop",
            termination: crate::output::Termination::Cancelled,
            stop_sequence: None,
        });
    }

    fn notify_admission(&self, result: Result<()>) {
        if self.shadow_replica {
            return;
        }
        if let Some(sender) = self
            .admission
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = sender.send(result);
        }
    }
    fn fail(&self, error: Error) {
        if self.shadow_replica {
            return;
        }
        self.finish_error(error, GenerationEvent::Error);
    }
    fn reject_admission(&self, error: Error) {
        if self.shadow_replica {
            return;
        }
        self.finish_error(error, GenerationEvent::AdmissionRejected);
    }
    fn record_cancelled(&self) {
        if self.shadow_replica {
            return;
        }
        self.outcome.record_cancelled();
    }
    fn emit_finished(&self, event: GenerationEvent) {
        if self.shadow_replica {
            return;
        }
        if self
            .failure
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
        {
            return;
        }
        match self.events.try_reserve() {
            Ok(permit) => {
                // Record worker completion after reserving the channel slot so
                // an event-budget overflow fails instead of marking completed,
                // and before sending so the consumer observes the settled state.
                self.outcome.record_generated();
                permit.send(event);
            }
            Err(async_mpsc::error::TrySendError::Closed(())) => {
                self.cancelled.store(true, Ordering::Release);
                // Settles `READER_DROPPED -> CANCELLED` when `defer_completion` is true
                // and preserves `READER_DROPPED -> COMPLETED` for direct `generate`/`generate_many` callers.
                self.outcome.record_generated();
            }
            Err(async_mpsc::error::TrySendError::Full(())) => {
                self.event_budget_exceeded();
            }
        }
    }
    fn event_budget_exceeded(&self) {
        if self.shadow_replica {
            return;
        }
        // Admission budgets the complete response, so a full queue is a
        // producer invariant violation, not a slow or disconnected reader.
        self.fail(Error::execution(
            ExecutionError::Completion,
            "generation exceeded its output event budget",
        ));
        self.cancelled.store(true, Ordering::Release);
    }
    fn finish_error(&self, error: Error, event: fn(Error) -> GenerationEvent) {
        if self.shadow_replica {
            return;
        }
        let mut failure = self.failure.lock().unwrap_or_else(|e| e.into_inner());
        if failure.is_some() {
            return;
        }
        *failure = Some(error.clone());
        self.outcome.record_failed();
        self.notify_admission(Err(error.clone()));
        if let Some(sender) = self.first_token.take() {
            let _ = sender.send(Err(error.clone()));
        }
        let _ = self.events.try_send(event(error));
    }
    #[cfg(test)]
    fn emit_token(&self, token: u32) {
        self.emit(GenerationEvent::Token(token));
    }
    fn observe_token(&self, token: u32, reused_prompt_tokens: u64) {
        let _ = self.observe_token_with(token, || Ok(reused_prompt_tokens));
    }
    fn observe_token_with(
        &self,
        token: u32,
        reused_prompt_tokens: impl FnOnce() -> Result<u64>,
    ) -> Result<()> {
        if self.shadow_replica {
            return Ok(());
        }
        if let Some(sender) = self.first_token.take() {
            let _ = sender.send(Ok(reused_prompt_tokens()?));
        }
        if let Some(timestamps) = self.observation {
            let timestamp_ns = timestamps.then(super::observation::monotonic_ns);
            self.emit(GenerationEvent::ObservedToken {
                token,
                timestamp_ns,
            });
        }
        Ok(())
    }
    fn emit(&self, event: GenerationEvent) {
        let publishes = matches!(
            &event,
            GenerationEvent::Token(_) | GenerationEvent::LogprobToken(_) | GenerationEvent::Protocol(_)
        );
        if self.shadow_replica {
            if publishes {
                self.publications
                    .set(self.publications.get().saturating_add(1));
            }
            return;
        }
        match self.events.try_send(event) {
            Ok(()) if publishes => {
                self.publications
                    .set(self.publications.get().saturating_add(1));
            }
            Ok(()) => {}
            Err(async_mpsc::error::TrySendError::Closed(_)) => {
                self.cancelled.store(true, Ordering::Release);
            }
            Err(async_mpsc::error::TrySendError::Full(_)) => {
                self.event_budget_exceeded();
            }
        }
    }
}

struct GrammarPark {
    exact_len: usize,
    emitted: u32,
    remaining: u32,
    speculative_reasoning: bool,
    drop_reasoning: bool,
}

enum GrammarTransitionAction {
    ToggleInPlace,
    CheckpointPark { pause_for_drain: bool },
    Rollback,
}

fn decide_grammar_transition(
    live: &crate::scheduler::LiveRequest,
    skipped: u32,
    extra: u32,
    can_toggle_in_place: bool,
) -> GrammarTransitionAction {
    let can_toggle_live = skipped == 0
        && live.pending() == 0
        && extra == 0
        && live.error_code.is_none()
        && can_toggle_in_place
        && !matches!(live.phase, RequestPhase::Inbound | RequestPhase::Finishing)
        && !(live.phase == RequestPhase::Snapshot && live.terminal_snapshot.is_some());
    if can_toggle_live {
        GrammarTransitionAction::ToggleInPlace
    } else if skipped == 0 && live.error_code.is_none() && !live.deferred_prefill() {
        GrammarTransitionAction::CheckpointPark {
            pause_for_drain: live.pending() > 0,
        }
    } else {
        GrammarTransitionAction::Rollback
    }
}

fn sampling_graphs_bind_grammar_enabled(config: &ModelConfig) -> bool {
    use crate::model::contract::{GraphOperation, ValueSource};

    let mut saw_sampling = false;
    for graph in &config.contract.graphs {
        if matches!(
            graph.kind,
            GraphOperation::Prefill
                | GraphOperation::TerminalPrefill
                | GraphOperation::ScoredPrefill
                | GraphOperation::Decode
                | GraphOperation::Speculative
                | GraphOperation::Mixed
                | GraphOperation::Resume
        ) {
            saw_sampling = true;
            if !graph
                .inputs
                .iter()
                .any(|binding| binding.source == ValueSource::GrammarEnabled)
            {
                return false;
            }
        }
    }
    saw_sampling
}

struct Active<'a> {
    request: RequestHandle,
    incoming: Incoming,
    last_token: Option<u32>,
    next_image: usize,
    selected_images: Vec<crate::frontend::images::PreparedImageInput>,
    prepared_image: Option<crate::frontend::images::ProcessedImages>,
    stops: super::stops::TokenStops,
    text_stops: Option<super::stops::TextStops<'a>>,
    carried: Carried,
    checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    held_logprobs: VecDeque<Option<crate::execution::TokenLogprobs>>,
    // The client decoder runs on another thread; the worker needs reasoning state at the cut.
    reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
    pending_grammar_park: Option<GrammarPark>,
}

/// Output accounting retained across admissions.
#[derive(Clone, Copy, Default)]
pub(super) struct Carried {
    prompt_tokens: Option<usize>,
    reused_prompt_tokens: Option<u64>,
    generated_tokens: u32,
    /// The request's own sampling seed, from which each continuation's seed derives.
    seed: Option<u64>,
    /// Most recent output publication time carried across preemption/readmission so
    /// readmitted streams do not inherit stale pre-generation arrival age.
    last_output_ns: Option<u64>,
    /// Monotonic completion timestamp of the most recent step that emitted >= 1
    /// token for this request, used for server-side `flare_inter_token_seconds`.
    last_token_ns: Option<u64>,
}

/// The sampling seed of a preempted request's continuation after `generated` tokens.
/// Readmission restarts the device's random streams, so the continuation draws from
/// a stream that depends on the seed and the preemption point instead of repeating
/// the first one; the same preemption point gives the same continuation.
fn continuation_seed(seed: u64, generated: u32) -> u64 {
    // SplitMix64 over the seed and the generated-token count.
    let mut value = seed ^ u64::from(generated).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

/// Drops trailing generated tokens (at indices `>= prompt_tokens`) that form an
/// incomplete multi-byte UTF-8 suffix (`Utf8Error::error_len().is_none()`).
/// Valid characters—including a legitimately generated literal U+FFFD—are preserved.
fn trim_incomplete_utf8_tail(
    frontend: &crate::frontend::Frontend,
    tokens: &mut Vec<u32>,
    prompt_tokens: usize,
) {
    if tokens.len() <= prompt_tokens {
        return;
    }
    // A UTF-8 character is at most 4 bytes, so an incomplete suffix spans at most 3 bytes.
    let window_start = tokens.len().saturating_sub(8).max(prompt_tokens);
    let mut raw = Vec::new();
    let mut token_ends = Vec::with_capacity(tokens.len() - window_start);
    for &token in &tokens[window_start..] {
        let Ok(bytes) = frontend.token_bytes(token) else {
            return;
        };
        raw.extend_from_slice(bytes);
        token_ends.push(raw.len());
    }
    let mut pos = 0;
    let mut incomplete_start = None;
    while pos < raw.len() {
        match std::str::from_utf8(&raw[pos..]) {
            Ok(_) => break,
            Err(error) => {
                pos += error.valid_up_to();
                match error.error_len() {
                    Some(len) => pos += len,
                    None => {
                        incomplete_start = Some(pos);
                        break;
                    }
                }
            }
        }
    }
    if let Some(start) = incomplete_start
        && let Some(offset) = token_ends.iter().position(|&end| end > start)
    {
        tokens.truncate(window_start + offset);
    }
}

/// The output state of a preempted request whose history waits for readmission.
pub(super) struct Parked<'a> {
    pub(super) last_token: Option<u32>,
    pub(super) stops: super::stops::TokenStops,
    pub(super) text_stops: Option<super::stops::TextStops<'a>>,
    pub(super) carried: Carried,
    pub(super) checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    pub(super) held_logprobs: VecDeque<Option<crate::execution::TokenLogprobs>>,
    pub(super) reasoning: Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
    /// Exact `OutputConfig` option passed to `output::Decoder::new` when `reasoning` was
    /// built (`Some(cfg)` when `reasoning.is_some()`, `None` when `reasoning.is_none()`),
    /// preserved even after a grammar transition clears `prompt.reasoning_cut` with
    /// `drop_reasoning == false`.
    pub(super) reasoning_config: Option<Option<crate::output::OutputConfig>>,
    /// True exclusively for continuations parked by `park_wide_slots_for_narrow_downshift`
    /// (and their reconstructed lockstep shadows) so `narrow_owned_prefill_work` skips
    /// only live-downshift continuations without excluding general Narrow readmissions.
    pub(super) downshift_readmitted: bool,
}

impl Active<'_> {
    fn close_reasoning(
        &mut self,
        close: u32,
        eos: &[u32],
        reused_prompt_tokens: u64,
    ) -> Result<bool> {
        if let Some(grammar) = &mut self.incoming.prompt.grammar {
            grammar.advance(close).map_err(|error| {
                Error::from(ExecutionError::Completion(Failure::caused_by(
                    format!("thinking_token_budget grammar advancement failed: {error}"),
                    error,
                )))
            })?;
        }
        if let Some(guard) = &mut self.incoming.prompt.tml_guard {
            guard.advance_injected(close);
        }
        if let Some(guard) = &mut self.incoming.prompt.dsml_guard {
            guard.advance_injected(close);
        }
        self.incoming.observe_token(close, reused_prompt_tokens);
        self.last_token = Some(close);
        self.carried.generated_tokens += 1;
        self.emit_output(close, eos, None)
    }

    fn emit_output(
        &mut self,
        token: u32,
        eos: &[u32],
        logprob: Option<crate::execution::TokenLogprobs>,
    ) -> Result<bool> {
        if let Some(stops) = &mut self.text_stops {
            let silent = eos.contains(&token);
            let (pieces, matched) = if let Some(value) = logprob {
                stops.push_logprob(token, value, silent)?
            } else {
                if silent {
                    return Ok(false);
                }
                stops.push(token)?
            };
            if !pieces.is_empty() {
                self.incoming.emit(GenerationEvent::Protocol(pieces));
            }
            Ok(matched)
        } else {
            if self.incoming.prompt.logprobs {
                self.held_logprobs.push_back(logprob);
            }
            let (visible, matched) = self.stops.push(token);
            for token in visible {
                let value = self.held_logprobs.pop_front().flatten();
                self.incoming.emit(match value {
                    Some(value) => GenerationEvent::LogprobToken(value),
                    None => GenerationEvent::Token(token),
                });
            }
            Ok(matched)
        }
    }
}

enum RuntimeIngress {
    Single(mpsc::SyncSender<Vec<Incoming>>),
    DpEp {
        senders: Vec<mpsc::SyncSender<Vec<Incoming>>>,
        router: Arc<crate::execution::dp_ep::DpRouter>,
        coordinator: Arc<crate::execution::dp_ep::DpEpCoordinator>,
        dual_ingress: Option<Arc<dp_ep_runtime::DualModeIngress>>,
    },
}

impl RuntimeIngress {
    fn is_dp_ep(&self) -> bool {
        matches!(self, Self::DpEp { .. })
    }

    fn wake_coordinator(&self) {
        if let Self::DpEp { coordinator, .. } = self {
            coordinator.wake_all();
        }
    }

    fn send(&self, mut incoming_group: Vec<Incoming>) -> Result<()> {
        match self {
            Self::Single(sender) => send_incoming_group(
                sender,
                incoming_group,
                "native request queue is full",
                "native model worker disconnected",
            ),
            Self::DpEp {
                senders,
                router,
                coordinator,
                dual_ingress,
            } => {
                if let Some(dual) = dual_ingress {
                    dual.try_enqueue(incoming_group)?;
                    coordinator.wake_all();
                    return Ok(());
                }
                // Multi-item groups (such as `/v1/completions` `n > 1` choices sharing one
                // prompt, or multi-prompt batches) hash the leading prompt's prefix and route
                // atomically to one rank so group admission is all-or-nothing and shared
                // prompts reuse one rank's KV cache.
                let chosen = if incoming_group.len() == 1 {
                    let (chosen, guard) = router.route(&incoming_group[0].prompt.tokens);
                    incoming_group[0]._rank_load = Some(guard);
                    chosen
                } else {
                    let (chosen, guards) =
                        router.route_group(&incoming_group[0].prompt.tokens, incoming_group.len());
                    for (incoming, guard) in incoming_group.iter_mut().zip(guards) {
                        incoming._rank_load = Some(guard);
                    }
                    chosen
                };
                send_incoming_group(
                    &senders[chosen],
                    incoming_group,
                    "native DP-EP rank request queue is full",
                    "native DP-EP rank worker disconnected",
                )?;
                coordinator.wake_all();
                Ok(())
            }
        }
    }
}

/// Result of transitioning the runtime into GPU VMM sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SleepReport {
    pub level: u8,
    pub reclaimed_bytes: u64,
    pub kept_mapped_bytes: u64,
    pub host_backup_bytes: u64,
    pub evicted_checkpoints: usize,
    pub evicted_pages: usize,
}

/// Result of waking the runtime from GPU VMM sleep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WakeReport {
    pub restored_bytes: u64,
}

enum AdminCommand {
    CacheReset(mpsc::SyncSender<Result<crate::execution::CacheResetReport>>),
    Sleep {
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
        reply: mpsc::SyncSender<Result<SleepReport>>,
    },
    Wake(mpsc::SyncSender<Result<WakeReport>>),
}

pub struct ModelRuntime {
    ingress: RuntimeIngress,
    admin_tx: mpsc::SyncSender<AdminCommand>,
    stop: Arc<AtomicBool>,
    healthy: Arc<AtomicBool>,
    config: Arc<ModelConfig>,
    event_capacity: usize,
    capacity: Arc<tokio::sync::Semaphore>,
    threads: Mutex<Vec<JoinHandle<Shutdown>>>,
    shutdown: Mutex<Option<Shutdown>>,
    finished: Arc<(Mutex<bool>, Condvar)>,
    metrics: Arc<super::metrics::Metrics>,
    input_store: Option<flare_selene::input::InputStore>,
    sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
    sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
    sleep_transitioning: Arc<AtomicBool>,
}

/// Collect unique local Engram metric stores across rank 0 and in-process peer ranks.
///
/// Replicated tables share one `engram::Shared` (and one `Stats`) across every participating
/// rank, so deduplicating by pointer identity avoids double-counting while rank-partitioned
/// tables contribute every local rank's independent store. Multi-process peers own separate
/// stores in their own processes, so `RankPeers::Processes` reports only the local rank.
fn collect_engram_stats(
    manifest: &ExecutionManifest,
    peers: Option<&crate::execution::RankPeers>,
) -> Vec<Arc<crate::engram::Stats>> {
    let mut stats: Vec<Arc<crate::engram::Stats>> = Vec::new();
    let mut push_unique = |binding: &crate::engram::Binding| {
        let store = binding.shared.stats();
        if !stats.iter().any(|existing| Arc::ptr_eq(existing, &store)) {
            stats.push(store);
        }
    };
    if let Some(binding) = &manifest.engram {
        push_unique(binding);
    }
    if let Some(crate::execution::RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(binding) = &peer.engram {
                push_unique(binding);
            }
        }
    }
    stats
}

fn collect_async_transfer_health(
    manifest: &ExecutionManifest,
    peers: Option<&crate::execution::RankPeers>,
) -> Vec<crate::execution::AsyncTransferHealth> {
    let mut checks = Vec::new();
    if let Some(health) = &manifest.async_transfers {
        checks.push(health.clone());
    }
    if let Some(crate::execution::RankPeers::Threads(peer_manifests)) = peers {
        for peer in peer_manifests {
            if let Some(health) = &peer.async_transfers {
                checks.push(health.clone());
            }
        }
    }
    checks
}

fn check_async_transfers_health(metrics: &super::metrics::Metrics) -> Result<()> {
    for health in &metrics.async_transfer_health {
        health.check()?;
    }
    #[cfg(feature = "runtime-core")]
    if let Some(channels) = metrics.async_transfers.get() {
        for channel in channels {
            crate::async_transfer::validate_channel_health(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )?;
        }
    }
    Ok(())
}

/// While the runtime is in VMM sleep or a sleep/wake transition, `AsyncTransfer` channels may
/// intentionally be `Draining` or `Idle`. Still fail health immediately if any channel latched
/// a fatal fault or entered `Stopped` / `FailedDrain`.
fn check_async_transfers_fatal_only(metrics: &super::metrics::Metrics) -> Result<()> {
    for health in &metrics.async_transfer_health {
        health.check_allowing_paused()?;
    }
    #[cfg(feature = "runtime-core")]
    if let Some(channels) = metrics.async_transfers.get() {
        for channel in channels {
            crate::async_transfer::validate_channel_health_paused(
                channel.name(),
                channel.rank(),
                channel.state(),
                channel.fatal_error(),
            )?;
        }
    }
    Ok(())
}

struct SleepTransitionGuard<'a>(Option<&'a AtomicBool>);

impl<'a> SleepTransitionGuard<'a> {
    fn new(flag: Option<&'a AtomicBool>) -> Self {
        if let Some(flag) = flag {
            flag.store(true, Ordering::Release);
        }
        Self(flag)
    }
}

impl Drop for SleepTransitionGuard<'_> {
    fn drop(&mut self) {
        if let Some(flag) = self.0 {
            flag.store(false, Ordering::Release);
        }
    }
}

fn validate_rank_process_offload(
    peers: Option<&crate::execution::RankPeers>,
    offload: Option<&crate::offload::Binding>,
) -> Result<()> {
    if let Some(crate::execution::RankPeers::Processes(streams)) = peers
        && offload.is_some_and(|binding| !binding.supports_rank_processes(streams.len()))
    {
        return Err(Error::execution(
            ExecutionError::Manifest,
            "the host prefix store requires every rank in one process",
        ));
    }
    Ok(())
}

/// Startup/shutdown hardware step-curve persistence binding shared across single-worker
/// and DP-EP Wide/Narrow scheduler families.
#[derive(Clone, Debug)]
pub(super) struct CostCacheBinding {
    path: std::path::PathBuf,
    world_size: u32,
    device_arch: String,
    power_cap_watts: u32,
    log_to_stderr: bool,
}

impl CostCacheBinding {
    pub(super) fn detect(
        path: std::path::PathBuf,
        world_size: u32,
        log_to_stderr: bool,
    ) -> Self {
        let world_size = world_size.max(1);
        let (device_arch, power_cap_watts) = detect_cost_cache_hardware(world_size);
        Self {
            path,
            world_size,
            device_arch,
            power_cap_watts,
            log_to_stderr,
        }
    }

    #[cfg(test)]
    pub(super) fn for_test(
        path: std::path::PathBuf,
        world_size: u32,
        device_arch: impl Into<String>,
        power_cap_watts: u32,
    ) -> Self {
        Self {
            path,
            world_size: world_size.max(1),
            device_arch: device_arch.into(),
            power_cap_watts,
            log_to_stderr: false,
        }
    }

    pub(super) fn fingerprint(
        &self,
        config: &ModelConfig,
        catalog_tag: &str,
    ) -> crate::scheduler::CostCurveFingerprint {
        let mut digest = String::with_capacity(config.identity.len() * 2);
        for &byte in &config.identity {
            use std::fmt::Write as _;
            let _ = write!(&mut digest, "{byte:02x}");
        }
        let world_size = match config.parallelism {
            crate::model::ParallelismContract::DpEp { world_size, .. } => world_size as u32,
            crate::model::ParallelismContract::Tp => self.world_size,
        };
        crate::scheduler::CostCurveFingerprint::new(
            digest,
            world_size,
            self.device_arch.clone(),
            self.power_cap_watts,
            catalog_tag,
        )
    }

    pub(super) fn load_scheduler(
        &self,
        scheduler: &mut RequestScheduler,
        config: &ModelConfig,
        catalog_tag: &str,
    ) -> crate::scheduler::CostCurveLoadOutcome {
        let fingerprint = self.fingerprint(config, catalog_tag);
        let cache_file = fingerprint.resolve_cache_path(&self.path);
        // Restore under `StaleRefresh` so Wave-1 durations are immediately usable while
        // `stale_keys()` queues background verification and clean shutdown never re-stamps
        // un-reverified curves with a fresh TTL.
        let policy = crate::scheduler::CostCurveCachePolicy::boot_stale_refresh();
        let outcome =
            scheduler.load_cost_profile_fail_open(&cache_file, &fingerprint, &policy, unix_now_s());
        if self.log_to_stderr {
            match outcome {
                crate::scheduler::CostCurveLoadOutcome::Applied {
                    applied_entries,
                    skipped_unmatched_entries,
                    ..
                } => {
                    eprintln!(
                        "cost-cache[{catalog_tag}]: restored {applied_entries} curve(s) from {} (StaleRefresh, unmatched={skipped_unmatched_entries}, arch={}, power_cap={}W)",
                        cache_file.display(),
                        fingerprint.device_arch,
                        fingerprint.power_cap_bucket_w,
                    );
                }
                crate::scheduler::CostCurveLoadOutcome::Skipped(
                    crate::scheduler::CostCurveSkipReason::Missing,
                ) => {}
                crate::scheduler::CostCurveLoadOutcome::Skipped(reason) => {
                    eprintln!(
                        "cost-cache[{catalog_tag}]: skipped {} ({reason:?}; falling back to cold measurement)",
                        cache_file.display(),
                    );
                }
            }
        }
        outcome
    }

    pub(super) fn save_scheduler(
        &self,
        scheduler: &RequestScheduler,
        config: &ModelConfig,
        catalog_tag: &str,
    ) {
        let fingerprint = self.fingerprint(config, catalog_tag);
        let snapshot = scheduler.export_cost_profile(fingerprint.clone(), unix_now_s());
        self.write_snapshot_if_non_empty(&snapshot, &fingerprint, catalog_tag);
    }

    pub(super) fn save_catalog(
        &self,
        catalog: &crate::scheduler::SchedulerCatalog,
        config: &ModelConfig,
        catalog_tag: &str,
    ) {
        let fingerprint = self.fingerprint(config, catalog_tag);
        let snapshot = catalog.export_cost_profile(fingerprint.clone(), unix_now_s());
        self.write_snapshot_if_non_empty(&snapshot, &fingerprint, catalog_tag);
    }

    /// When `--cost-cache-path` points to an explicit file (rather than a directory),
    /// detect whether `cache_file` already holds valid curves for a different
    /// configuration before overwriting it.
    fn detect_foreign_overwrite(
        &self,
        cache_file: &std::path::Path,
        fingerprint: &crate::scheduler::CostCurveFingerprint,
    ) -> Option<crate::scheduler::CostCurveFingerprint> {
        if crate::scheduler::CostCurveFingerprint::is_directory_cache_path(&self.path) {
            return None;
        }
        let existing = crate::scheduler::CostCurveSnapshot::read_fail_open(cache_file).ok()?;
        (existing.fingerprint != *fingerprint).then_some(existing.fingerprint)
    }

    fn write_snapshot_if_non_empty(
        &self,
        snapshot: &crate::scheduler::CostCurveSnapshot,
        fingerprint: &crate::scheduler::CostCurveFingerprint,
        catalog_tag: &str,
    ) {
        if snapshot.entries.is_empty() {
            return;
        }
        let cache_file = fingerprint.resolve_cache_path(&self.path);
        if self.log_to_stderr
            && let Some(prev) = self.detect_foreign_overwrite(&cache_file, fingerprint)
        {
            eprintln!(
                "warning: cost-cache[{catalog_tag}]: overwriting {} previously written for package={} world={} arch={} power_cap={}W; pass a directory to --cost-cache-path to isolate caches per configuration",
                cache_file.display(),
                prev.package_digest,
                prev.world_size,
                prev.device_arch,
                prev.power_cap_bucket_w,
            );
        }
        match snapshot.write_atomic(&cache_file) {
            Ok(summary) if self.log_to_stderr => {
                eprintln!(
                    "cost-cache[{catalog_tag}]: saved {} curve(s) ({} B) to {}",
                    summary.entries_written,
                    summary.bytes_written,
                    cache_file.display(),
                );
            }
            Ok(_) => {}
            Err(error) if self.log_to_stderr => {
                eprintln!(
                    "warning: cost-cache[{catalog_tag}] save to {} failed: {error}",
                    cache_file.display(),
                );
            }
            Err(_) => {}
        }
    }
}

fn unix_now_s() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ProbedGpu {
    nvml_index: u32,
    pci_location: Option<(u32, u32, u32)>,
    name: String,
    compute_capability: Option<(i32, i32)>,
    power_limit_watts: Option<u32>,
}

impl ProbedGpu {
    fn arch_label(&self) -> String {
        match self.compute_capability {
            Some((major, minor)) => format!("{}/sm_{major}{minor}", self.name),
            None => self.name.clone(),
        }
    }

    fn normalized_power_w(&self) -> u32 {
        self.power_limit_watts.filter(|&w| w > 0).unwrap_or(0)
    }

    fn quantized_power_bucket(&self) -> u32 {
        crate::scheduler::CostCurveFingerprint::quantize_power_cap_w(self.normalized_power_w())
    }
}

trait CostCacheHardwareProbe {
    fn enumerate_gpus(&self) -> Vec<ProbedGpu>;
    fn gpu_by_uuid(&self, uuid: &str) -> Option<ProbedGpu>;
}

struct NvmlHardwareProbe<'a>(&'a crate::nvml::Nvml);

impl NvmlHardwareProbe<'_> {
    fn inspect_device(&self, nvml_index: u32, dev: crate::nvml::Device) -> ProbedGpu {
        let pci_location = self.0.device_pci_info(dev).ok().map(|p| p.pci_location());
        let name = self
            .0
            .device_name(dev)
            .unwrap_or_else(|_| "unknown".to_owned());
        let compute_capability = self
            .0
            .device_cuda_compute_capability(dev)
            .and_then(|res| res.ok());
        let power_limit_watts = self
            .0
            .device_enforced_power_limit_watts(dev)
            .and_then(|res| res.ok())
            .filter(|&w| w > 0);
        ProbedGpu {
            nvml_index,
            pci_location,
            name,
            compute_capability,
            power_limit_watts,
        }
    }
}

impl CostCacheHardwareProbe for NvmlHardwareProbe<'_> {
    fn enumerate_gpus(&self) -> Vec<ProbedGpu> {
        let count = self.0.device_count().unwrap_or(0);
        let mut gpus = Vec::with_capacity(count as usize);
        for idx in 0..count {
            if let Ok(dev) = self.0.device_by_index(idx) {
                gpus.push(self.inspect_device(idx, dev));
            }
        }
        gpus
    }

    fn gpu_by_uuid(&self, uuid: &str) -> Option<ProbedGpu> {
        let c_uuid = std::ffi::CString::new(uuid).ok()?;
        let dev = self.0.device_by_uuid(&c_uuid).ok()?;
        let idx = self
            .0
            .device_index(dev)
            .and_then(|res| res.ok())
            .unwrap_or(u32::MAX);
        Some(self.inspect_device(idx, dev))
    }
}

fn resolve_cost_cache_hardware(
    probe: &impl CostCacheHardwareProbe,
    world_size: u32,
    cuda_visible_devices: Option<&str>,
    cuda_device_order: Option<&str>,
) -> (String, u32) {
    let max_devices = world_size.max(1) as usize;
    let all_gpus = probe.enumerate_gpus();
    let mut pci_ordered = all_gpus.clone();
    pci_ordered.sort_by_key(|gpu| {
        (
            gpu.pci_location.unwrap_or((u32::MAX, u32::MAX, u32::MAX)),
            gpu.nvml_index,
        )
    });
    let host_homogeneous = pci_ordered.first().is_some_and(|first| {
        let first_arch = first.arch_label();
        let first_power = first.quantized_power_bucket();
        pci_ordered.iter().skip(1).all(|gpu| {
            gpu.arch_label() == first_arch && gpu.quantized_power_bucket() == first_power
        })
    });
    let pci_bus_order =
        cuda_device_order.is_some_and(|order| order.trim().eq_ignore_ascii_case("PCI_BUS_ID"));

    let mut selected = Vec::with_capacity(max_devices);
    let mut used_numeric_index = false;
    let mut numeric_tokens = Vec::new();
    let mut valid_numeric_indices = std::collections::BTreeSet::new();

    if let Some(visible) = cuda_visible_devices {
        let trimmed = visible.trim();
        if trimmed.is_empty() {
            return ("unknown".to_owned(), 0);
        }
        for raw in trimmed.split(',').map(str::trim) {
            if selected.len() >= max_devices {
                break;
            }
            if raw.is_empty() {
                break;
            }
            if let Ok(idx) = raw.parse::<u32>() {
                used_numeric_index = true;
                let Some(gpu) = pci_ordered.get(idx as usize) else {
                    // CUDA stops parsing CUDA_VISIBLE_DEVICES at the first invalid entry.
                    break;
                };
                numeric_tokens.push(idx);
                valid_numeric_indices.insert(idx);
                selected.push(gpu.clone());
            } else if raw.starts_with("GPU-") || raw.starts_with("MIG-") {
                let Some(gpu) = probe.gpu_by_uuid(raw) else {
                    break;
                };
                selected.push(gpu);
            } else {
                // Invalid / negative token (e.g. "-1", "NoDevFiles"): CUDA stops parsing here.
                break;
            }
        }
        if selected.is_empty() {
            return ("unknown".to_owned(), 0);
        }
    } else {
        used_numeric_index = true;
        for (idx, gpu) in pci_ordered.iter().take(max_devices).enumerate() {
            numeric_tokens.push(idx as u32);
            valid_numeric_indices.insert(idx as u32);
            selected.push(gpu.clone());
        }
        if selected.is_empty() {
            return ("unknown".to_owned(), 0);
        }
    }

    // When a heterogeneous host uses numeric CUDA_VISIBLE_DEVICES without
    // CUDA_DEVICE_ORDER=PCI_BUS_ID, NVML cannot prove CUDA's FASTEST_FIRST ordinal
    // permutation. If the selection covers every host GPU, the fleet set and minimum
    // power cap are exact; otherwise isolate deterministically by selector so a
    // subset never reuses curves recorded for a different GPU.
    if used_numeric_index && !pci_bus_order && !host_homogeneous {
        let all_host_selected =
            !pci_ordered.is_empty() && valid_numeric_indices.len() == pci_ordered.len();
        if all_host_selected {
            let mut sigs: Vec<String> = pci_ordered.iter().map(ProbedGpu::arch_label).collect();
            sigs.sort();
            let power_w = pci_ordered
                .iter()
                .filter_map(|gpu| gpu.power_limit_watts.filter(|&w| w > 0))
                .min()
                .unwrap_or(0);
            return (format!("heterogeneous[{}]", sigs.join("+")), power_w);
        }
        let selector = numeric_tokens
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        return (format!("unpinned-cuda-order({selector})"), 0);
    }

    let arch = selected[0].arch_label();
    // Collective/lockstep latency tracks the lowest power-capped visible GPU in the fleet.
    let power_w = selected
        .iter()
        .filter_map(|gpu| gpu.power_limit_watts.filter(|&w| w > 0))
        .min()
        .unwrap_or(0);
    (arch, power_w)
}

fn detect_cost_cache_hardware(world_size: u32) -> (String, u32) {
    let Ok(nvml) = crate::nvml::Nvml::load() else {
        return ("unknown".to_owned(), 0);
    };
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let order = std::env::var("CUDA_DEVICE_ORDER").ok();
    resolve_cost_cache_hardware(
        &NvmlHardwareProbe(nvml),
        world_size,
        visible.as_deref(),
        order.as_deref(),
    )
}

/// Finalize single-worker shutdown after `worker.fail_all` and `executor.close()`,
/// persisting live-verified step curves only when shutdown drained cleanly without error.
fn finish_single_worker_shutdown(
    worker: &mut Worker<'_>,
    worker_config: &ModelConfig,
    cost_cache: Option<&CostCacheBinding>,
    worker_metrics: &super::metrics::Metrics,
    error: Option<Error>,
    mut shutdown: Shutdown,
) -> Shutdown {
    worker.close_store(&mut shutdown);
    if shutdown.drained {
        if error.is_none()
            && shutdown.error.is_none()
            && let Some(binding) = cost_cache
        {
            binding.save_scheduler(&worker.scheduler, worker_config, "default");
        }
        let _ = worker.scheduler.release_after_shutdown(&shutdown);
        worker_metrics.scheduler(worker.scheduler.stats());
    }
    worker_metrics.pending.store(0, Ordering::Relaxed);
    if shutdown.error.is_none() {
        shutdown.error = error;
    }
    shutdown
}

/// Build and configure a [`RequestScheduler`] from `config`, `manifest`, and `policy`.
/// Shared between single-rank/TP workers and per-rank wide DP-EP workers so graph-catalog
/// wiring cannot drift across serving modes.
///
/// Dual-catalog manifests carry both wide and `narrow-*` graphs; the default scheduler tracks
/// only the wide (`!is_narrow()`) family so graph shape keys remain unique.
fn configure_scheduler(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: crate::scheduler::PolicyConfig,
) -> Result<RequestScheduler> {
    configure_scheduler_with_cost_cache(config, manifest, policy, None, "default")
}

fn configure_scheduler_with_cost_cache(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    policy: crate::scheduler::PolicyConfig,
    cost_cache: Option<&CostCacheBinding>,
    catalog_tag: &str,
) -> Result<RequestScheduler> {
    let wide_graphs: Vec<_> = manifest
        .graphs
        .iter()
        .filter(|graph| !graph.is_narrow())
        .cloned()
        .collect();
    configure_scheduler_for_graphs_with_options_and_cost_cache(
        config,
        manifest,
        &wide_graphs,
        false,
        policy,
        None,
        false,
        cost_cache,
        catalog_tag,
    )
}

#[allow(dead_code)]
fn configure_scheduler_for_graphs(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    graphs: &[crate::execution::GraphDescriptor],
    narrow: bool,
    policy: crate::scheduler::PolicyConfig,
) -> Result<RequestScheduler> {
    configure_scheduler_for_graphs_with_options(config, manifest, graphs, narrow, policy, None, false)
}

fn configure_scheduler_for_graphs_with_options(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    graphs: &[crate::execution::GraphDescriptor],
    narrow: bool,
    policy: crate::scheduler::PolicyConfig,
    max_snapshot_restore_batch: Option<usize>,
    skip_snapshot_aliases: bool,
) -> Result<RequestScheduler> {
    configure_scheduler_for_graphs_with_options_and_cost_cache(
        config,
        manifest,
        graphs,
        narrow,
        policy,
        max_snapshot_restore_batch,
        skip_snapshot_aliases,
        None,
        if narrow { "narrow" } else { "default" },
    )
}

#[allow(clippy::too_many_arguments)]
fn configure_scheduler_for_graphs_with_options_and_cost_cache(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    graphs: &[crate::execution::GraphDescriptor],
    narrow: bool,
    policy: crate::scheduler::PolicyConfig,
    max_snapshot_restore_batch: Option<usize>,
    skip_snapshot_aliases: bool,
    cost_cache: Option<&CostCacheBinding>,
    catalog_tag: &str,
) -> Result<RequestScheduler> {
    let filtered: Vec<_>;
    let graphs = if let Some(max_batch) = max_snapshot_restore_batch {
        filtered = graphs
            .iter()
            .filter(|g| {
                !matches!(g.kind, GraphKind::Snapshot | GraphKind::Restore)
                    || g.batch_capacity <= max_batch
            })
            .cloned()
            .collect();
        &filtered
    } else {
        graphs
    };
    let capabilities = crate::model::scheduler_capabilities_for_graphs(config, manifest, graphs)?;
    let split_catalog =
        super::split_speculative::SplitCatalog::from_manifest_family(manifest, narrow);
    let mut scheduler = RequestScheduler::new(config.identity, config.limits, capabilities)?;
    scheduler.graph_durations(graphs)?;
    scheduler.configure_policy(policy)?;
    if let Some(binding) = cost_cache {
        let _ = binding.load_scheduler(&mut scheduler, config, catalog_tag);
    }
    if !skip_snapshot_aliases
        && let Some(cache) = &manifest.cache
        && !cache.snapshot_pages.is_empty()
    {
        scheduler.share_snapshot_pages(&cache.snapshot_pages)?;
    }
    scheduler.enable_speculation(&config.speculative_widths)?;
    scheduler.fixed_speculative_width(config.speculative_fixed_width)?;
    scheduler.set_packed_grammar_shapes(&split_catalog.packed_grammar_shapes())?;
    scheduler.mixed_graphs(
        &graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Mixed)
            .map(|g| (g.batch_capacity, g.token_capacity, g.prefill_capacity))
            .collect::<Vec<_>>(),
    )?;
    let mut scored = Vec::new();
    let mut terminal = Vec::new();
    let mut prefill = Vec::new();
    let mut packed = Vec::new();
    for graph in graphs {
        match (graph.kind, graph.batch_capacity) {
            (GraphKind::ScoredPrefill, 1) => scored.push(graph.token_capacity),
            (GraphKind::TerminalPrefill, 1) => terminal.push(graph.token_capacity),
            (GraphKind::Prefill, 1) => prefill.push(graph.token_capacity),
            (GraphKind::Prefill | GraphKind::TerminalPrefill, 2..) => packed.push((
                graph.kind,
                graph.batch_capacity,
                graph.token_capacity,
                graph.packed_token_capacity,
            )),
            _ => {}
        }
    }
    scheduler.scored_prefill_graphs(&scored)?;
    scheduler.terminal_prefill_graphs(&terminal)?;
    scheduler.prefill_graphs(&prefill)?;
    scheduler.packed_prefill_graphs(&packed)?;
    scheduler.speculative_graphs(
        &graphs
            .iter()
            .filter(|graph| {
                graph.kind == GraphKind::Speculative && !manifest.is_split_proposal(graph)
            })
            .map(|graph| (graph.batch_capacity, graph.token_capacity))
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>(),
    )?;
    Ok(scheduler)
}

fn send_incoming_group(
    sender: &mpsc::SyncSender<Vec<Incoming>>,
    incoming_group: Vec<Incoming>,
    full_message: &'static str,
    disconnected_message: &'static str,
) -> Result<()> {
    sender.try_send(incoming_group).map_err(|error| match error {
        mpsc::TrySendError::Full(_) => Error::admission(AdmissionError::Capacity, full_message),
        mpsc::TrySendError::Disconnected(_) => {
            Error::admission(AdmissionError::Unavailable, disconnected_message)
        }
    })
}

/// Upper bound matching `ignition/cli/serve.py` (`_server_options`: `4 * plan.concurrency`).
const MAX_REQUEST_QUEUE_CAPACITY: usize = 4 * crate::execution::REQUEST_LANES;

impl ModelRuntime {
    /// # Safety
    /// The caller retains every prepared graph/context/allocation until close
    /// confirms drain, and grants this runtime exclusive graph mutation access.
    /// Startup errors do not confirm drain; retain owners conservatively on error,
    /// or use `start_retaining_drain` to inspect explicit startup drain status.
    pub unsafe fn start(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
    ) -> Result<Self> {
        unsafe { Self::start_retaining_drain(manifest, config, queue_capacity, event_capacity, frontend, peers, policy, true) }
            .map_err(|failure| failure.message)
    }

    /// # Safety
    /// Prepared resources remain exclusive and retained until confirmed drain,
    /// including when startup returns a failure with `drained` set to false.
    pub unsafe fn start_retaining_drain(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        log_to_stderr: bool,
    ) -> std::result::Result<Self, super::StartFailure> {
        unsafe {
            Self::start_retaining_drain_with_cost_cache(
                manifest,
                config,
                queue_capacity,
                event_capacity,
                frontend,
                peers,
                policy,
                log_to_stderr,
                None,
            )
        }
    }

    /// # Safety
    /// Prepared resources remain exclusive and retained until confirmed drain,
    /// including when startup returns a failure with `drained` set to false.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn start_retaining_drain_with_cost_cache(
        manifest: ExecutionManifest,
        config: ModelConfig,
        queue_capacity: usize,
        event_capacity: usize,
        frontend: Arc<crate::frontend::Frontend>,
        peers: Option<crate::execution::RankPeers>,
        policy: crate::scheduler::PolicyConfig,
        log_to_stderr: bool,
        cost_cache_path: Option<std::path::PathBuf>,
    ) -> std::result::Result<Self, super::StartFailure> {
        crate::model::catalog::validate(&config, &manifest)?;
        super::observation::initialize_clock();
        if !(1..=MAX_REQUEST_QUEUE_CAPACITY).contains(&queue_capacity)
            || !(2..=4096).contains(&event_capacity)
        {
            return Err("invalid native request/event queue capacity".into());
        }
        config.parallelism.validate()?;
        let effective_world_size = match config.parallelism {
            crate::model::ParallelismContract::DpEp { world_size, .. } => world_size as u32,
            crate::model::ParallelismContract::Tp => {
                1 + match peers.as_ref() {
                    Some(crate::execution::RankPeers::Threads(v)) => v.len() as u32,
                    Some(crate::execution::RankPeers::Processes(v)) => v.len() as u32,
                    None => 0,
                }
            }
        };
        let cost_cache = cost_cache_path.map(|path| {
            Arc::new(CostCacheBinding::detect(
                path,
                effective_world_size,
                log_to_stderr,
            ))
        });
        if config.parallelism.is_dp_ep() {
            return unsafe {
                dp_ep_runtime::start_dp_ep_runtime_with_cost_cache(
                    manifest,
                    config,
                    queue_capacity,
                    event_capacity,
                    frontend,
                    peers,
                    policy,
                    cost_cache,
                )
            };
        }
        let ingress_capacity = super::http_ingress_capacity(
            queue_capacity,
            config.limits.max_active,
            config.parallelism,
        )?;
        let capacity = Arc::new(tokio::sync::Semaphore::new(ingress_capacity));
        let input_store = manifest
            .offload
            .as_ref()
            .and_then(|binding| binding.inputs());
        let worker_input_store = input_store.clone();
        let config = Arc::new(config);
        let (sender, receiver) = mpsc::sync_channel(queue_capacity);
        let (admin_tx, admin_rx) = mpsc::sync_channel(4);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let healthy = Arc::new(AtomicBool::new(false));
        let sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>> =
            Arc::new(Mutex::new(None));
        let sleep_state = Arc::new(Mutex::new(crate::execution::SleepStatus::default()));
        let sleep_transitioning = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let worker_health = healthy.clone();
        let worker_config = config.clone();
        let worker_sleep_controller = sleep_controller.clone();
        let worker_sleep_state = sleep_state.clone();
        let worker_sleep_transitioning = sleep_transitioning.clone();
        let finished = Arc::new((Mutex::new(false), Condvar::new()));
        let worker_finished = finished.clone();
        let mut metrics =
            super::metrics::Metrics::with_request_capacity(
                config.limits.pages,
                config.contract.cache.page_tokens,
                config.decode_weight_bytes,
                config.completion_token_capacity,
                config.limits.request_capacity(),
            );
        metrics.engram = collect_engram_stats(&manifest, peers.as_ref());
        metrics.async_transfer_health = collect_async_transfer_health(&manifest, peers.as_ref());
        metrics.persistent_worker = manifest
            .persistent_workers
            .first()
            .and_then(crate::execution::PersistentWorkerDescriptor::reader);
        let metrics = Arc::new(metrics);
        metrics.scheduler_trace.configure(&manifest.graphs);
        let worker_metrics = metrics.clone();
        let thread = thread::Builder::new()
            .name("flare-model".into())
            .spawn(move || {
                if let Err(error) =
                    validate_rank_process_offload(peers.as_ref(), manifest.offload.as_ref())
                {
                    let _ = ready_tx.send(Err(error.clone()));
                    return Shutdown {
                        drained: true,
                        error: Some(error),
                    };
                }
                // Open the host prefix store before RankExecutor::new starts any
                // persistent worker graph: GPU codec initialization calls
                // cuModuleLoadData, which can deadlock in the CUDA driver while
                // a persistent worker kernel is resident.
                let store = match manifest
                    .offload
                    .as_ref()
                    .and_then(|binding| {
                        let copy_gate = binding.copy_gate();
                        binding
                            .take()
                            .map(|(prepared, gpu_cubins)| (prepared, gpu_cubins, copy_gate))
                    })
                    .map(|(prepared, gpu_cubins, copy_gate)| {
                        if let Some(rank) = prepared.geometry.first() {
                            worker_metrics.codec_placement(rank.placement);
                        }
                        if let Some(warning) = prepared.intake_warning() {
                            if log_to_stderr {
                                eprintln!("warning: {warning}");
                            }
                        }
                        crate::offload::open(prepared, gpu_cubins, copy_gate)
                    })
                    .transpose()
                {
                    Ok(store) => store,
                    Err(error) => {
                        let _ = ready_tx.send(Err(error.clone()));
                        return Shutdown {
                            drained: true,
                            error: Some(error),
                        };
                    }
                };
                // SAFETY: start's caller retains all prepared resources through
                // confirmed drain. This thread exclusively owns the executor;
                // construction binds both streams to the manifest's context.
                let mut executor = match unsafe { RankExecutor::new(manifest, peers) } {
                    Ok(executor) => executor,
                    Err(error) => {
                        let mut shutdown = Shutdown {
                            drained: true,
                            error: Some(error.clone()),
                        };
                        close_store(store, &mut shutdown);
                        let _ = ready_tx.send(Err(error));
                        return shutdown;
                    }
                };
                let scheduler = match configure_scheduler_with_cost_cache(
                    &worker_config,
                    executor.manifest(),
                    policy,
                    cost_cache.as_deref(),
                    "default",
                ) {
                    Ok(scheduler) => scheduler,
                    Err(error) => {
                        let mut shutdown = executor.close();
                        close_store(store, &mut shutdown);
                        shutdown.error.get_or_insert(error.clone());
                        let _ = ready_tx.send(Err(error));
                        return shutdown;
                    }
                };
                let mut worker = Worker::new(
                    &worker_config,
                    &frontend,
                    &worker_stop,
                    &worker_metrics,
                    scheduler,
                    receiver,
                    admin_rx,
                    worker_sleep_controller,
                    worker_sleep_state,
                    queue_capacity,
                );
                worker.attach_store(store);
                worker.attach_health(&worker_health);
                worker.attach_sleep_transitioning(&worker_sleep_transitioning);
                if worker.config.contract.vision.enabled() {
                    worker.image_preparation = Some(ImagePreparation::new(worker_input_store));
                }
                worker_metrics.scheduler(worker.scheduler.stats());
                worker_health.store(true, Ordering::Release);
                let _ = ready_tx.send(Ok(()));
                let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker.run(&mut executor)
                }));
                worker_health.store(false, Ordering::Release);
                let error = match run {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(error),
                    Err(_) => Some(Error::execution(
                        ExecutionError::Worker,
                        "native model worker panicked",
                    )),
                };
                let final_error = error.clone().unwrap_or_else(|| {
                    Error::execution(ExecutionError::Closed, "model runtime stopped")
                });
                worker.fail_all(&final_error);
                let shutdown = finish_single_worker_shutdown(
                    &mut worker,
                    &worker_config,
                    cost_cache.as_deref(),
                    &worker_metrics,
                    error,
                    executor.close(),
                );
                *worker_finished.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
                worker_finished.1.notify_all();
                shutdown
            })
            .map_err(|error| {
                Error::Execution(ExecutionError::Worker(Failure::caused_by(
                    format!("cannot start native model thread: {error}"),
                    error,
                )))
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                ingress: RuntimeIngress::Single(sender),
                admin_tx,
                stop,
                healthy,
                config,
                event_capacity,
                input_store,
                capacity,
                threads: Mutex::new(vec![thread]),
                shutdown: Mutex::new(None),
                finished,
                metrics,
                sleep_controller,
                sleep_state,
                sleep_transitioning,
            }),
            result => {
                let shutdown = thread.join().unwrap_or_else(|_| Shutdown {
                    drained: false,
                    error: Some(Error::execution(ExecutionError::Worker, "model thread panicked before readiness")),
                });
                let message = match result {
                    Ok(Err(error)) => error,
                    Err(disconnected) => super::readiness_failure(
                        "model worker exited before readiness",
                        disconnected,
                        shutdown.error,
                    ),
                    Ok(Ok(())) => unreachable!("ready success handled above"),
                };
                Err(super::StartFailure { message, drained: shutdown.drained })
            }
        }
    }

    pub(super) fn input_store(&self) -> Option<&flare_selene::input::InputStore> {
        self.input_store.as_ref()
    }

    pub(super) fn sleep_or_transitioning(&self) -> bool {
        self.sleep_status().is_sleeping || self.sleep_transitioning.load(Ordering::Acquire)
    }

    pub fn healthy(&self) -> bool {
        if !self.healthy.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire) {
            return false;
        }
        if self.sleep_or_transitioning() {
            return check_async_transfers_fatal_only(&self.metrics).is_ok();
        }
        check_async_transfers_health(&self.metrics).is_ok()
    }
    pub(super) fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.ingress.wake_coordinator();
    }
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
    pub(super) fn metrics(&self) -> &super::metrics::Metrics {
        &self.metrics
    }
    pub(super) fn metrics_handle(&self) -> Arc<super::metrics::Metrics> {
        self.metrics.clone()
    }
    pub fn persistent_worker_snapshot(&self) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.metrics.persistent_worker_snapshot()
    }
    #[cfg(feature = "runtime-core")]
    pub fn attach_async_transfers(
        &self,
        channels: Vec<Arc<crate::async_transfer::AsyncTransferRuntime>>,
    ) {
        if !channels.is_empty() {
            let _ = self.metrics.async_transfers.set(channels);
        }
    }
    /// Attach a VMM sleep/wake controller owned by the model loader.
    pub fn attach_sleep_controller(&self, controller: Arc<dyn crate::execution::SleepController>) {
        *self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(controller);
    }
    /// Current VMM sleep state sampled without blocking the model worker loop.
    pub fn sleep_status(&self) -> crate::execution::SleepStatus {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Pre-validate sleep feasibility before pausing HTTP admission.
    pub fn validate_sleep(&self, level: crate::execution::SleepLevel) -> Result<()> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        if self.ingress.is_dp_ep() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "VMM GPU sleep/wake and prefix cache reset are not supported for DP-EP runtimes",
            ));
        }
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "VMM GPU sleep is not configured for this runtime",
                )
            })?;
        let current = self.sleep_status();
        if current.is_sleeping
            && current.level == Some(2)
            && level == crate::execution::SleepLevel::Level1
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "server is already sleeping at level 2; wake before sleeping at level 1",
            ));
        }
        controller.validate(level)
    }
    fn admin_request<T>(
        &self,
        build: impl FnOnce(mpsc::SyncSender<Result<T>>) -> AdminCommand,
    ) -> Result<T> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        if self.ingress.is_dp_ep() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "VMM GPU sleep/wake and prefix cache reset are not supported for DP-EP runtimes",
            ));
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        self.admin_tx.send(build(reply_tx)).map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native model worker disconnected",
            )
        })?;
        reply_rx.recv().map_err(|_| {
            Error::admission(
                AdmissionError::Unavailable,
                "native model worker exited before completing admin command",
            )
        })?
    }
    /// Evict all unpinned GPU prefix-cache checkpoints and notify any attached host store.
    pub fn reset_cache(&self) -> Result<crate::execution::CacheResetReport> {
        self.admin_request(AdminCommand::CacheReset)
    }
    /// Drain native execution and Selene transfers, evict GPU KV, and release VMM physical backing.
    pub fn sleep(
        &self,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        self.admin_request(|reply| AdminCommand::Sleep {
            level,
            timeout,
            reply,
        })
    }
    /// Re-create VMM physical backing, restore weights and multi-VA cache aliases, and resume workers.
    pub fn wake_up(&self) -> Result<WakeReport> {
        self.admin_request(AdminCommand::Wake)
    }
    pub fn wait(&self, timeout: std::time::Duration) -> bool {
        let finished = self.finished.0.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .finished
            .1
            .wait_timeout_while(finished, timeout, |finished| !*finished);
        self.healthy()
    }
    pub fn generate(&self, prompt: Prompt) -> Result<Generation> {
        self.enqueue(prompt, None)
    }

    #[cfg(test)]
    pub(super) fn generate_observed(&self, prompt: Prompt, timestamps: bool) -> Result<Generation> {
        self.enqueue(prompt, Some(timestamps))
    }

    fn enqueue(&self, prompt: Prompt, observation: Option<bool>) -> Result<Generation> {
        self.enqueue_many(vec![prompt], observation, false)
            .map(|mut group| group.remove(0))
    }

    pub fn generate_many(&self, prompts: Vec<Prompt>) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, None, false)
    }

    pub(super) fn generate_for_output(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
    ) -> Result<Vec<Generation>> {
        self.enqueue_many(prompts, observation, true)
    }

    fn enqueue_many(
        &self,
        prompts: Vec<Prompt>,
        observation: Option<bool>,
        defer_completion: bool,
    ) -> Result<Vec<Generation>> {
        if !self.healthy() {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "prepared model runtime is unavailable",
            ));
        }
        if self.sleep_status().is_sleeping || self.sleep_transitioning.load(Ordering::Acquire) {
            return Err(Error::admission(
                AdmissionError::Unavailable,
                "server is sleeping",
            ));
        }
        let count = u32::try_from(prompts.len())
            .ok()
            .filter(|n| *n > 0)
            .ok_or("generation group must be nonempty and bounded")?;
        let capacity = Arc::new(
            self.capacity
                .clone()
                .try_acquire_many_owned(count)
                .map_err(|_| {
                    Error::admission(
                        AdmissionError::Capacity,
                        "native generation capacity is full",
                    )
                })?,
        );
        let mut incoming_group = Vec::with_capacity(prompts.len());
        let mut generations = Vec::with_capacity(prompts.len());
        for prompt in prompts {
            if self.ingress.is_dp_ep() && prompt.prompt_logprobs {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "prompt logprobs are not supported with data-parallel expert-parallel serving",
                ));
            }
            prompt
                .sampling
                .validate()
                .map_err(|error| error.admission_context(AdmissionError::Invalid))?;
            super::stops::TokenStops::new(
                prompt.stop_sequences.clone(),
                self.config.contract.vocabulary,
            )?;
            super::stops::validate_strings(
                &prompt.stop_strings,
                !prompt.stop_sequences.is_empty(),
            )?;
            crate::model::admission::validate_prompt(&self.config, &prompt)
                .map_err(|error| error.admission_context(AdmissionError::Invalid))?;
            // Tokio allocates queue blocks as events arrive, not at this capacity.
            let event_capacity =
                prompt.output_event_capacity(self.event_capacity, observation.is_some())?;
            let (events, receiver) = async_mpsc::channel(event_capacity);
            let (admission, admitted) = oneshot::channel();
            let (first_token, first_token_ready) = oneshot::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let failure = Arc::new(Mutex::new(None));
            let outcome = RequestOutcome::new(self.metrics.clone(), defer_completion);
            let incoming = Incoming {
                _capacity: Some(capacity.clone()),
                _rank_load: None,
                arrival_ns: super::observation::monotonic_ns(),
                publications: Default::default(),
                prompt_score_end: if prompt.prompt_logprobs { prompt.tokens.len() } else { 0 },
                prompt_scored: 0,
                prompt,
                events,
                admission: Mutex::new(Some(admission)),
                first_token: std::cell::Cell::new(Some(first_token)),
                cancelled: cancelled.clone(),
                failure: failure.clone(),
                outcome: outcome.clone(),
                metrics: self.metrics.clone(),
                observation,
                host_lookup: true,
                readmitted: false,
                blocked: None,
                pool_lookup: None,
                pool_lookup_started: None,
                pool_lookup_reissued: false,
                host_lookup_outcome: None,
                pool_plan: None,
                restore_wait: RestoreWait::default(),
                grammar_reasoning_mode: None,
                one_shot_mask: None,
                shadow_replica: false,
                narrow_request_id: 0,
            };
            let enqueue_ns = observation
                .filter(|timestamps| *timestamps)
                .map(|_| super::observation::monotonic_ns());
            incoming_group.push(incoming);
            generations.push(Generation {
                events: receiver,
                _capacity: Some(capacity.clone()),
                admission: admitted,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns,
            });
        }
        self.ingress.send(incoming_group)?;
        Ok(generations)
    }
    pub fn close(&self) -> Shutdown {
        // Join serialization precedes the cached result lock; request callbacks never use either.
        let mut threads = self.threads.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(shutdown) = self
            .shutdown
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
        {
            return shutdown;
        }
        self.stop.store(true, Ordering::Release);
        self.ingress.wake_coordinator();
        let handles = std::mem::take(&mut *threads);
        let shutdown = if handles.is_empty() {
            Shutdown {
                drained: false,
                error: Some(Error::execution(
                    ExecutionError::Closed,
                    "missing model worker shutdown state",
                )),
            }
        } else {
            let mut all_drained = true;
            let mut first_error = None;
            for thread in handles {
                let s = thread.join().unwrap_or_else(|_| Shutdown {
                    drained: false,
                    error: Some(Error::execution(
                        ExecutionError::Worker,
                        "model thread panicked outside its drain boundary",
                    )),
                });
                all_drained &= s.drained;
                if first_error.is_none() {
                    first_error = s.error;
                }
            }
            Shutdown {
                drained: all_drained,
                error: first_error,
            }
        };
        *self.shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(shutdown.clone());
        shutdown
    }
}
impl Drop for ModelRuntime {
    fn drop(&mut self) {
        self.close();
    }
}

type ImagePreparationJob = (
    RequestHandle,
    crate::frontend::images::PreparedImageInput,
    Arc<AtomicBool>,
);
type ImagePreparationResult = (
    RequestHandle,
    Result<Option<crate::frontend::images::ProcessedImages>>,
);

struct ImagePreparation {
    sender: Option<mpsc::SyncSender<ImagePreparationJob>>,
    receiver: Option<mpsc::Receiver<ImagePreparationResult>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ImagePreparation {
    fn new(store: Option<flare_selene::input::InputStore>) -> Self {
        let (sender, jobs) = mpsc::sync_channel::<ImagePreparationJob>(1);
        let (results, receiver) = mpsc::sync_channel(1);
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = stop.clone();
        let thread = thread::spawn(move || {
            while let Ok((handle, image, cancelled)) = jobs.recv() {
                if worker_stop.load(Ordering::Acquire) {
                    break;
                }
                let prepared = if cancelled.load(Ordering::Acquire) {
                    Ok(None)
                } else {
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        image.materialize_cached(store.as_ref()).map(Some)
                    })) {
                        Ok(result) => result,
                        Err(_) => Err(Error::execution(
                            ExecutionError::Worker,
                            "image preparation panicked",
                        )),
                    }
                };
                if results.send((handle, prepared)).is_err() {
                    break;
                }
            }
        });
        Self {
            sender: Some(sender),
            receiver: Some(receiver),
            stop,
            thread: Some(thread),
        }
    }
}

impl Drop for ImagePreparation {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.sender.take();
        self.receiver.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct CopyoutResources {
    completed: crate::cache::Fence,
    scheduler: crate::scheduler::SchedulerStats,
    exports: usize,
    next: Option<(usize, u32, bool)>,
}

struct PendingSplitRound {
    fence: crate::cache::Fence,
    confidence: Vec<Vec<f32>>,
    proposal_timing: crate::execution::ExecutionTiming,
}

fn ptr_hash_seed() -> u64 {
    static SEED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *SEED.get_or_init(|| {
        use std::hash::BuildHasher;
        std::collections::hash_map::RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64)
    })
}

#[derive(Clone, Copy, Default)]
struct FastPtrBuildHasher;

struct FastPtrHasher {
    state: u64,
}

impl std::hash::BuildHasher for FastPtrBuildHasher {
    type Hasher = FastPtrHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FastPtrHasher {
            state: ptr_hash_seed(),
        }
    }
}

impl std::hash::Hasher for FastPtrHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.state = self
                .state
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                .wrapping_add(u64::from(b));
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        let mut x = (i as u64).wrapping_add(self.state);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.state = x ^ (x >> 31);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }
}

type FastPtrMap<V> = HashMap<usize, V, FastPtrBuildHasher>;
type FastPtrSet = HashSet<usize, FastPtrBuildHasher>;

#[derive(Default)]
struct PendingEligibleCache {
    valid: bool,
    resources: (crate::cache::Fence, usize, usize, usize),
    ready_gen: u64,
    any_capacity_blocked: bool,
    eligible_count: usize,
    cursor: usize,
}

impl PendingEligibleCache {
    #[inline]
    fn invalidate(&mut self) {
        self.valid = false;
    }

    #[inline]
    fn tombstone(&mut self, indices: &mut [usize], pos: usize) {
        if self.valid && pos < indices.len() && indices[pos] != usize::MAX {
            indices[pos] = usize::MAX;
            self.eligible_count = self.eligible_count.saturating_sub(1);
            if pos == self.cursor {
                self.cursor += 1;
            }
        }
    }
}

struct PendingAdmissionPlan {
    /// Holds a weak reference to `incoming.failure` so the allocator cannot
    /// reuse the key address while a cached plan remains in the map.
    owner: std::sync::Weak<Mutex<Option<Error>>>,
    plan: crate::scheduler::AdmissionPlan,
    /// Value of `PrefixCheckpointCache::ready_generation()` when `plan.lookup`
    /// was last built or refreshed (`0` forces a refresh on next use).
    refreshed_generation: u64,
}

struct Worker<'a> {
    config: &'a ModelConfig,
    frontend: &'a crate::frontend::Frontend,
    stop: &'a AtomicBool,
    metrics: &'a super::metrics::Metrics,
    receiver: mpsc::Receiver<Vec<Incoming>>,
    admin_rx: mpsc::Receiver<AdminCommand>,
    sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
    sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
    worker_health: Option<&'a AtomicBool>,
    sleep_transitioning: Option<&'a AtomicBool>,
    draining_for_sleep: bool,
    scheduler: RequestScheduler,
    pending: VecDeque<Incoming>,
    /// Consecutive times contested pending admission selected a cached or
    /// smaller-footprint request ahead of the oldest eligible FIFO request.
    ///
    /// Preempted `parked` readmissions always precede `pending` and neither
    /// increment nor reset this counter, so the
    /// [`PENDING_ADMISSION_FIFO_BYPASS_LIMIT`] starvation bound applies
    /// strictly across `pending`-sourced admissions.
    pending_admission_bypass_streak: usize,
    /// Cached [`crate::scheduler::AdmissionPlan`] per queued [`Incoming`] (keyed
    /// by the unique allocation address of `incoming.failure` and guarded by a
    /// `Weak` handle against pointer reuse) so contested admission scans reuse
    /// or refresh GPU prefix residency in place without rebuilding `PrefixHistory`.
    pending_admission_plans: FastPtrMap<PendingAdmissionPlan>,
    /// Queued [`Incoming`] entries already observed to fail planning permanently
    /// (non-`Capacity` errors) behind `first_eligible`, so subsequent contested
    /// scans skip them in O(1) without re-validating or hashing.
    pending_invalid_plans: FastPtrMap<std::sync::Weak<Mutex<Option<Error>>>>,
    /// Cached [`crate::scheduler::AdmissionPlan`] per preempted/parked [`Incoming`]
    /// so `Capacity` and host-store readmission retries reuse `PrefixHistory`
    /// instead of re-hashing the prompt+emitted sequence on every retry.
    parked_admission_plans: FastPtrMap<PendingAdmissionPlan>,
    /// Reusable live-key scratch set for `reap_pending_admission_plans_to_queue`.
    reap_live_keys: FastPtrSet,
    /// Reusable eligible pending-queue indices populated once per admission
    /// resource epoch so deferral bursts avoid O(P^2) eligibility re-scans.
    admit_eligible_indices: Vec<usize>,
    /// Reusable ascending list of active non-shadow slots currently in a
    /// potential prefix-coalescing leader phase (`Initialize | Restore | Prefill | Snapshot`).
    admit_leader_slots: Vec<usize>,
    /// Test-only switch for full `Lookup` parity assertions on every skipped
    /// refresh (enabled in both debug and `--release` unit tests; disabled only
    /// inside timed `#[ignore]` microbenchmarks).
    #[cfg(test)]
    verify_cached_plan_parity: bool,
    /// Preempted requests, readmitted before new ones.
    parked: VecDeque<(Incoming, Parked<'a>)>,
    active: Vec<Option<Active<'a>>>,
    admissions: Vec<Option<crate::model::Admission>>,
    /// Per-slot tag mirroring `Parked::downshift_readmitted` for active Narrow slots.
    active_downshift_readmitted: Vec<bool>,
    /// Per-slot exact `OutputConfig` option used to construct `active[slot].reasoning`.
    active_reasoning_config: Vec<Option<Option<crate::output::OutputConfig>>>,
    inputs: Option<crate::model::Inputs>,
    split_catalog: super::split_speculative::SplitCatalog,
    split_depth: super::split_speculative::SplitDepthController,
    pending_split: Option<PendingSplitRound>,
    queue_capacity: usize,
    store: Option<Box<dyn flare_selene::HostStore>>,
    deferred_stores: Vec<(crate::cache::CheckpointId, flare_selene::StoreReason)>,
    store_progress: u64,
    deferred_copyouts: Vec<crate::cache::CheckpointId>,
    copyout_resources: Option<CopyoutResources>,
    /// The checkpoint each served export pins, until its `ExportEnded`: the only
    /// place an export's pin is released.
    exports: HashMap<flare_selene::ExportId, crate::cache::CheckpointId>,
    /// Cold fallback prefill tokens per second used only when the scheduler's
    /// prepared prefill graph timings are not yet measured.
    prefill_rate: f64,
    /// Separate latency tracker for row-only host restores (`pages == 0`).
    row_restore_latency: RowRestoreLatency,
    /// Last completed compute graph (`Prefill`/`TerminalPrefill`/`Speculative`/`Decode`)
    /// `(graph_index, duration_ns)` recorded by `complete_with_metrics` for fleet sharing.
    last_completed_graph_duration: Option<(usize, u64)>,
    image_preparation: Option<ImagePreparation>,
    preparing_image: Option<RequestHandle>,
    image_preparation_cursor: usize,
    can_toggle_grammar_in_place: bool,
    store_outbound_in_flight: usize,
    offload_background_urgent: bool,
    dual_catalog: Option<(
        crate::execution::dp_ep::ExecutionMode,
        crate::scheduler::SchedulerCatalog,
    )>,
    /// When set, `complete_with_metrics` keeps Prometheus/trace GPU metrics intact while
    /// withholding the peer-stretched timing sample from `scheduler.costs` and `prefill_rate`.
    suppress_cost_observation: bool,
    /// When set (DP-EP Wide serving), records freshly submitted local host-DRAM inbound
    /// restore keys during `admit()` so the rank can poll them in a bounded pre-wave window
    /// instead of stranding completed DMA replies unpolled across a collective wave.
    track_fresh_dram_inbound: bool,
    fresh_dram_inbound_keys: Vec<crate::cache::PrefixKey>,
}

fn close_store(store: Option<Box<dyn flare_selene::HostStore>>, shutdown: &mut Shutdown) {
    let Some(store) = store else {
        return;
    };
    // Retain registered slabs if either drain fails, including an unwind
    // inside the store's close operation.
    let mut store = std::mem::ManuallyDrop::new(store);
    if !shutdown.drained {
        return;
    }
    shutdown.drained = false;
    match store.close() {
        Ok(()) => {
            shutdown.drained = true;
            drop(std::mem::ManuallyDrop::into_inner(store));
        }
        Err(error) => {
            shutdown.error.get_or_insert(error.into());
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum NarrowAdmitOutcome {
    Admitted { owned_cache_delta: (u64, u64, u64) },
    CapacityDeferred,
    PrefixDeferred,
    Rejected,
    EscalateToWide { deepest_ranks: Vec<usize> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum NarrowRetryOutcome {
    Completed {
        hit_capacity: bool,
        has_blocked_prefix: bool,
    },
    EscalateToWide {
        deepest_ranks: Vec<usize>,
    },
}

impl<'a> Worker<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        config: &'a ModelConfig,
        frontend: &'a crate::frontend::Frontend,
        stop: &'a AtomicBool,
        metrics: &'a super::metrics::Metrics,
        scheduler: RequestScheduler,
        receiver: mpsc::Receiver<Vec<Incoming>>,
        admin_rx: mpsc::Receiver<AdminCommand>,
        sleep_controller: Arc<Mutex<Option<Arc<dyn crate::execution::SleepController>>>>,
        sleep_state: Arc<Mutex<crate::execution::SleepStatus>>,
        queue_capacity: usize,
    ) -> Self {
        Self {
            config,
            frontend,
            stop,
            metrics,
            scheduler,
            receiver,
            admin_rx,
            sleep_controller,
            sleep_state,
            worker_health: None,
            sleep_transitioning: None,
            draining_for_sleep: false,
            queue_capacity,
            store: None,
            deferred_stores: Vec::new(),
            store_progress: 0,
            deferred_copyouts: Vec::new(),
            copyout_resources: None,
            exports: HashMap::new(),
            pending: VecDeque::with_capacity(queue_capacity),
            pending_admission_bypass_streak: 0,
            pending_admission_plans: FastPtrMap::default(),
            pending_invalid_plans: FastPtrMap::default(),
            parked_admission_plans: FastPtrMap::default(),
            reap_live_keys: FastPtrSet::default(),
            admit_eligible_indices: Vec::new(),
            admit_leader_slots: Vec::new(),
            #[cfg(test)]
            verify_cached_plan_parity: true,
            parked: VecDeque::new(),
            active: (0..config.limits.max_active).map(|_| None).collect(),
            admissions: (0..config.limits.max_active).map(|_| None).collect(),
            active_downshift_readmitted: vec![false; config.limits.max_active],
            active_reasoning_config: vec![None; config.limits.max_active],
            inputs: None,
            split_catalog: super::split_speculative::SplitCatalog::default(),
            split_depth: super::split_speculative::SplitDepthController::default(),
            pending_split: None,
            prefill_rate: flare_selene::INITIAL_PREFILL_RATE,
            row_restore_latency: RowRestoreLatency::default(),
            last_completed_graph_duration: None,
            image_preparation: None,
            preparing_image: None,
            image_preparation_cursor: 0,
            can_toggle_grammar_in_place: config.speculative_widths.is_empty()
                || sampling_graphs_bind_grammar_enabled(config),
            store_outbound_in_flight: 0,
            offload_background_urgent: false,
            dual_catalog: None,
            suppress_cost_observation: false,
            track_fresh_dram_inbound: false,
            fresh_dram_inbound_keys: Vec::new(),
        }
    }

    pub(super) fn enable_fresh_dram_inbound_tracking(&mut self) {
        self.track_fresh_dram_inbound = true;
    }

    pub(super) fn retain_active_fresh_dram_inbound(&mut self) -> bool {
        let scheduler = &self.scheduler;
        self.fresh_dram_inbound_keys
            .retain(|key| scheduler.has_inbound_ticket(key));
        !self.fresh_dram_inbound_keys.is_empty()
    }

    pub(super) fn fresh_dram_inbound_len(&self) -> usize {
        self.fresh_dram_inbound_keys.len()
    }

    pub(super) fn clear_fresh_dram_inbound(&mut self) {
        self.fresh_dram_inbound_keys.clear();
    }

    fn update_offload_gate_urgency(&mut self, executor: &RankExecutor) {
        if !executor.has_copy_gate() || self.store.is_none() {
            return;
        }
        let urgent = self.wants_offload_background_urgent();
        if urgent != self.offload_background_urgent {
            self.offload_background_urgent = urgent;
            executor.set_offload_background_urgent(urgent);
        }
    }

    fn wants_offload_background_urgent(&self) -> bool {
        if self.store.is_none() {
            return false;
        }
        let outbound_active = self.store_outbound_in_flight > 0 || !self.exports.is_empty();
        outbound_active
            && self.scheduler.has_pinned_checkpoints()
            && (!self.deferred_copyouts.is_empty()
                || self.scheduler.has_pinned_eviction_pressure()
                || self
                    .pending
                    .iter()
                    .any(|r| r.blocked.is_some_and(AdmissionBlock::waits_on_resources))
                || self
                    .parked
                    .iter()
                    .any(|(r, _)| r.blocked.is_some_and(AdmissionBlock::waits_on_resources)))
    }

    fn has_store_in_flight(&self) -> bool {
        self.store.as_ref().is_some_and(|store| {
            let stats = store.stats();
            stats.outbound_in_flight > 0
                || stats.inbound_in_flight > 0
                || !self.exports.is_empty()
                || self.scheduler.stats().inbound_waiting > 0
        })
    }

    /// Forward eviction and reuse notices to an attached local host store during
    /// active Narrow execution without pinning GPU checkpoints or submitting new
    /// outbound transfers mid-wave.
    fn drain_narrow_store_notices(&mut self) {
        let Some(store) = self.store.as_mut() else {
            return;
        };
        for evicted in self.scheduler.take_evictions() {
            store.evicted(evicted.key, evicted.heir.as_ref());
        }
        if self.scheduler.take_evictions_lost() {
            store.evictions_lost();
        }
        for key in self.scheduler.take_reused() {
            store.reused(key);
        }
    }

    fn check_async_transfers(&self) -> Result<()> {
        check_async_transfers_health(self.metrics)
    }

    fn attach_health(&mut self, healthy: &'a AtomicBool) {
        self.worker_health = Some(healthy);
    }

    fn attach_sleep_transitioning(&mut self, transitioning: &'a AtomicBool) {
        self.sleep_transitioning = Some(transitioning);
    }

    fn sleeping_level(&self) -> Option<crate::execution::SleepLevel> {
        let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
        if !status.is_sleeping {
            return None;
        }
        status
            .level
            .and_then(|level| crate::execution::SleepLevel::from_u8(level).ok())
    }

    fn set_sleep_status(&self, status: crate::execution::SleepStatus) {
        *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    fn run(&mut self, executor: &mut RankExecutor) -> Result<()> {
        // Input construction stays inside the worker's unwind and drain boundary.
        self.inputs = Some(crate::model::Inputs::new(self.config, executor.manifest())?);
        self.split_catalog =
            super::split_speculative::SplitCatalog::from_manifest(executor.manifest());
        while !self.stop.load(Ordering::Acquire) {
            if self.sleeping_level().is_some() {
                if self.sleep_step(executor)?.is_break() {
                    return Ok(());
                }
                continue;
            }
            self.check_async_transfers()?;
            if self.poll_admin_command(executor)? {
                continue;
            }
            let std::ops::ControlFlow::Continue(mut progress) = self.admit()? else {
                return Ok(());
            };
            if let Some(completion) = executor.poll()? {
                let kind = executor.manifest().graphs[completion.graph_index].kind;
                self.complete(kind, completion)?;
                progress = true;
            }
            progress |= self.publish()?;
            progress |= self.service_store()?;
            let (step, planned) = self.plan()?;
            progress |= planned;
            if progress {
                self.update_offload_gate_urgency(executor);
            }
            if let Some(step) = step {
                let submitted = self.submit(executor, &step)?;
                progress |= submitted;
            }
            if progress {
                self.metrics.scheduler(self.scheduler.stats());
                self.metrics
                    .pending
                    .store(self.pending.len() as u64, Ordering::Relaxed);
            }
            self.metrics.scheduler_trace.details(|| {
                use super::metrics::scheduler::{RequestDetail, SchedulerDetail};
                SchedulerDetail {
                    at_ns: super::observation::monotonic_ns(),
                    outstanding: executor.outstanding(),
                    requests: (0..self.active.len())
                        .map(|slot| {
                            let active = self.active.get(slot)?.as_ref()?;
                            let live = self.scheduler.request(active.request).ok()?;
                            let accounting = live.accounting();
                            Some(RequestDetail {
                                handle: live.handle,
                                phase: live.phase,
                                consumed: live.consumed_tokens,
                                prompt: live.prompt_tokens,
                                generated: live.generated_tokens,
                                last_progress_ns: accounting.last_progress_ns,
                                last_output_ns: accounting.last_output_ns,
                                published_deliveries: accounting.published_deliveries,
                            })
                        })
                        .collect(),
                }
            });
            if !progress {
                if executor.outstanding() > 0 {
                    // A park is bounded; the yield keeps the old loop's cooperative handoff.
                    if !executor.park() {
                        std::hint::spin_loop();
                    }
                    thread::yield_now();
                } else {
                    self.scheduler.assert_idle()?;
                    let wait = self.idle_wait();
                    match self.receiver.recv_timeout(wait) {
                        Ok(request) => self.enqueue(request),
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                }
            }
        }
        Ok(())
    }

    fn flush_store_evictions(&mut self) {
        let Some(store) = self.store.as_mut() else {
            let _ = self.scheduler.take_evictions();
            let _ = self.scheduler.take_evictions_lost();
            return;
        };
        for evicted in self.scheduler.take_evictions() {
            store.evicted(evicted.key, evicted.heir.as_ref());
        }
        if self.scheduler.take_evictions_lost() {
            store.evictions_lost();
        }
    }

    fn poll_admin_command(&mut self, executor: &mut RankExecutor) -> Result<bool> {
        let command = match self.admin_rx.try_recv() {
            Ok(command) => command,
            Err(mpsc::TryRecvError::Empty) | Err(mpsc::TryRecvError::Disconnected) => {
                return Ok(false);
            }
        };
        self.handle_admin_command(executor, command)?;
        Ok(true)
    }

    fn handle_admin_command(
        &mut self,
        executor: &mut RankExecutor,
        command: AdminCommand,
    ) -> Result<()> {
        match command {
            AdminCommand::CacheReset(reply) => {
                if self.sleeping_level().is_some() {
                    let _ = reply.send(Ok(crate::execution::CacheResetReport::default()));
                    return Ok(());
                }
                let result = self.scheduler.reset_prefix_cache();
                self.flush_store_evictions();
                self.metrics.scheduler(self.scheduler.stats());
                let _ = reply.send(result);
                Ok(())
            }
            AdminCommand::Sleep {
                level,
                timeout,
                reply,
            } => {
                let result = self.handle_sleep(executor, level, timeout);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                // Clear worker health BEFORE sending a fatal reply so HTTP handlers never
                // observe stale healthy=true and re-enable admission during unwind.
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
            AdminCommand::Wake(reply) => {
                let result = self.handle_wake(executor);
                let fatal = result
                    .as_ref()
                    .err()
                    .is_some_and(|error| matches!(error, Error::Execution(_)));
                if fatal && let Some(health) = self.worker_health {
                    health.store(false, Ordering::Release);
                }
                let _ = reply.send(result.clone());
                if fatal {
                    result.map(|_| ())
                } else {
                    Ok(())
                }
            }
        }
    }

    fn handle_sleep(
        &mut self,
        executor: &mut RankExecutor,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        let result = self.handle_sleep_inner(executor, level, timeout);
        if self.sleeping_level().is_none() {
            self.draining_for_sleep = false;
        }
        result
    }

    fn handle_sleep_inner(
        &mut self,
        executor: &mut RankExecutor,
        level: crate::execution::SleepLevel,
        timeout: std::time::Duration,
    ) -> Result<SleepReport> {
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::admission(
                    AdmissionError::Feature,
                    "VMM GPU sleep is not configured for this runtime",
                )
            })?;
        if let Some(current) = self.sleeping_level() {
            if current == level {
                let status = *self.sleep_state.lock().unwrap_or_else(|e| e.into_inner());
                return Ok(SleepReport {
                    level: level.as_u8(),
                    reclaimed_bytes: status.reclaimed_bytes,
                    kept_mapped_bytes: status.kept_mapped_bytes,
                    host_backup_bytes: status.host_backup_bytes,
                    evicted_checkpoints: 0,
                    evicted_pages: 0,
                });
            }
            if current == crate::execution::SleepLevel::Level2
                && level == crate::execution::SleepLevel::Level1
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "server is already sleeping at level 2; wake before sleeping at level 1",
                ));
            }
            // Level 1 -> Level 2 downgrade while already sleeping.
            controller.validate(level)?;
            executor.validate_peers_sleep(level)?;
            let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
            // Run local downgrade first: rank 0 prepares all tuning slices before mutating, so a
            // recoverable host OOM leaves rank 0 and every peer untouched at level 1.
            let local = controller.sleep(level)?;
            let peer = match executor.downgrade_peers(timeout) {
                Ok(peer) => peer,
                Err(err) => {
                    // Rank 0 already dropped its level-1 host backups; fail closed rather than
                    // leaving rank 0 at level 2 while peers stay at level 1.
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "multi-rank level-1 -> level-2 downgrade failed on peers after rank 0 committed: {err}"
                        ),
                    ));
                }
            };
            let reclaimed_bytes = local
                .reclaimed_bytes
                .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
            let kept_mapped_bytes = local
                .kept_mapped_bytes
                .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
            let host_backup_bytes = local
                .host_backup_bytes
                .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
            self.set_sleep_status(crate::execution::SleepStatus {
                is_sleeping: true,
                level: Some(level.as_u8()),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
            });
            return Ok(SleepReport {
                level: level.as_u8(),
                reclaimed_bytes,
                kept_mapped_bytes,
                host_backup_bytes,
                evicted_checkpoints: 0,
                evicted_pages: 0,
            });
        }
        controller.validate(level)?;
        let started = std::time::Instant::now();
        // Drain any remaining requests or in-flight GPU frames before touching VMM mappings.
        while !self.pending.is_empty()
            || !self.parked.is_empty()
            || self.active.iter().any(Option::is_some)
            || executor.outstanding() > 0
        {
            if self.stop.load(Ordering::Acquire) {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native model runtime is stopping",
                ));
            }
            if started.elapsed() >= timeout {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "timed out waiting for active requests to drain before sleep",
                ));
            }
            let std::ops::ControlFlow::Continue(mut progress) = self.admit()? else {
                return Err(Error::admission(
                    AdmissionError::Unavailable,
                    "native model runtime is stopping",
                ));
            };
            if let Some(completion) = executor.poll()? {
                let kind = executor.manifest().graphs[completion.graph_index].kind;
                self.complete(kind, completion)?;
                progress = true;
            }
            progress |= self.publish()?;
            progress |= self.service_store()?;
            let (step, planned) = self.plan()?;
            progress |= planned;
            if let Some(step) = step {
                progress |= self.submit(executor, &step)?;
            }
            if !progress {
                if executor.outstanding() > 0 {
                    if !executor.park() {
                        std::hint::spin_loop();
                    }
                    thread::yield_now();
                } else {
                    thread::sleep(std::time::Duration::from_millis(1));
                }
            }
        }
        // Validate peer ranks once idle BEFORE draining Selene / evicting GPU KV cache or
        // unmapping any memory.
        executor.validate_peers_sleep(level)?;
        // Drain any in-flight Selene host prefix-cache copy-outs, restores, and exports while
        // refusing new export pins so GPU KV cache can be evicted completely without UAF.
        if self.store.is_some() {
            self.draining_for_sleep = true;
            loop {
                let _ = self.service_store()?;
                let stats = self.store.as_ref().unwrap().stats();
                if stats.outbound_in_flight == 0
                    && stats.inbound_in_flight == 0
                    && self.exports.is_empty()
                {
                    break;
                }
                if self.stop.load(Ordering::Acquire) {
                    return Err(Error::admission(
                        AdmissionError::Unavailable,
                        "native model runtime is stopping",
                    ));
                }
                if started.elapsed() >= timeout {
                    return Err(Error::admission(
                        AdmissionError::Conflict,
                        "timed out waiting for host prefix-cache transfers to drain before sleep",
                    ));
                }
                thread::sleep(std::time::Duration::from_millis(1));
            }
            self.deferred_stores.clear();
            self.deferred_copyouts.clear();
        }
        let reset = self.scheduler.reset_prefix_cache()?;
        self.flush_store_evictions();
        self.metrics.scheduler(self.scheduler.stats());
        if reset.remaining_checkpoints != 0 || !self.scheduler.prefix_cache_empty() {
            return Err(Error::admission(
                AdmissionError::Conflict,
                format!(
                    "cannot sleep while {} GPU prefix-cache checkpoints remain pinned",
                    reset.remaining_checkpoints
                ),
            ));
        }
        self.scheduler.assert_idle()?;
        executor.synchronize_idle()?;
        let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
        let peer = executor.sleep_peers(level, timeout)?;
        let local = match controller.sleep(level) {
            Ok(local) => local,
            Err(err) => {
                // If peers slept and rank 0 rejected with a recoverable admission/OOM rollback,
                // wake peers back up so the cluster returns cleanly to awake.
                if peer.is_some()
                    && matches!(err, Error::Admission(_))
                    && let Err(wake_err) =
                        executor.wake_peers(level, std::time::Duration::from_secs(600))
                {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "sleep rollback failed to wake already-sleeping peers after rank 0 rejected ({err}): {wake_err}"
                        ),
                    ));
                }
                return Err(err);
            }
        };
        let reclaimed_bytes = local
            .reclaimed_bytes
            .saturating_add(peer.map_or(0, |p| p.reclaimed_bytes));
        let kept_mapped_bytes = local
            .kept_mapped_bytes
            .saturating_add(peer.map_or(0, |p| p.kept_mapped_bytes));
        let host_backup_bytes = local
            .host_backup_bytes
            .saturating_add(peer.map_or(0, |p| p.host_backup_bytes));
        self.set_sleep_status(crate::execution::SleepStatus {
            is_sleeping: true,
            level: Some(level.as_u8()),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
        });
        Ok(SleepReport {
            level: level.as_u8(),
            reclaimed_bytes,
            kept_mapped_bytes,
            host_backup_bytes,
            evicted_checkpoints: reset.evicted_checkpoints,
            evicted_pages: reset.evicted_pages,
        })
    }

    fn handle_wake(&mut self, executor: &mut RankExecutor) -> Result<WakeReport> {
        let Some(current_level) = self.sleeping_level() else {
            self.draining_for_sleep = false;
            return Ok(WakeReport { restored_bytes: 0 });
        };
        let controller = self
            .sleep_controller
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                Error::execution(
                    ExecutionError::Worker,
                    "VMM GPU sleep controller missing during wake",
                )
            })?;
        let wake_timeout = std::time::Duration::from_secs(600);
        let _transition = SleepTransitionGuard::new(self.sleep_transitioning);
        let peer = executor.wake_peers(current_level, wake_timeout)?;
        let local = match controller.wake() {
            Ok(local) => local,
            Err(err) => {
                // If peers woke and rank 0 hit a recoverable CUDA OOM rollback, return peers to
                // sleep so the cluster stays consistently sleeping and retryable.
                if peer.is_some()
                    && matches!(err, Error::Admission(_))
                    && let Err(resleep_err) = executor.sleep_peers(current_level, wake_timeout)
                {
                    return Err(Error::execution(
                        ExecutionError::Worker,
                        format!(
                            "wake rollback failed to re-sleep already-awake peers after rank 0 rejected ({err}): {resleep_err}"
                        ),
                    ));
                }
                return Err(err);
            }
        };
        let restored_bytes = local
            .restored_bytes
            .saturating_add(peer.map_or(0, |p| p.restored_bytes));
        // GPU sleep/wake reallocates or zeroes VMM device buffers, so invalidate host-side
        // input shadow caches (`sampling_grammar_mask`, `packed_grammar_mask`, `LiveStateRows`).
        if let Some(inputs) = self.inputs.as_mut() {
            inputs.invalidate_mask_caches();
        }
        self.draining_for_sleep = false;
        self.set_sleep_status(crate::execution::SleepStatus::default());
        Ok(WakeReport { restored_bytes })
    }

    fn sleep_step(&mut self, executor: &mut RankExecutor) -> Result<std::ops::ControlFlow<()>> {
        self.poll_sleep_channels(|worker, command| worker.handle_admin_command(executor, command))
    }

    fn poll_sleep_channels(
        &mut self,
        handle_admin: impl FnOnce(&mut Self, AdminCommand) -> Result<()>,
    ) -> Result<std::ops::ControlFlow<()>> {
        // Reject any stray requests queued concurrently while sleeping.
        loop {
            match self.receiver.try_recv() {
                Ok(group) => {
                    let err = Error::admission(AdmissionError::Unavailable, "server is sleeping");
                    for incoming in group {
                        incoming.reject_admission(err.clone());
                    }
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Ok(std::ops::ControlFlow::Break(()));
                }
            }
        }
        if self.store.is_some() {
            let _ = self.service_store()?;
        }
        match self
            .admin_rx
            .recv_timeout(std::time::Duration::from_millis(10))
        {
            Ok(command) => {
                handle_admin(self, command)?;
                Ok(std::ops::ControlFlow::Continue(()))
            }
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(std::ops::ControlFlow::Continue(())),
            Err(mpsc::RecvTimeoutError::Disconnected) => Ok(std::ops::ControlFlow::Break(())),
        }
    }

    fn idle_wait(&self) -> std::time::Duration {
        if self
            .store
            .as_ref()
            .is_some_and(|store| store.stats().inbound_in_flight > 0)
            || self.scheduler.stats().inbound_waiting > 0
        {
            return std::time::Duration::from_micros(50);
        }
        let now = std::time::Instant::now();
        if self
            .pending
            .iter()
            .any(|incoming| incoming.awaits_pool(now))
            || self
                .parked
                .iter()
                .any(|(incoming, _)| incoming.awaits_pool(now))
        {
            std::time::Duration::from_micros(100)
        } else {
            std::time::Duration::from_millis(2)
        }
    }

    fn attach_store(&mut self, store: Option<Box<dyn flare_selene::HostStore>>) {
        if store.is_some() {
            self.scheduler.enable_publications();
            self.scheduler.enable_evictions();
        }
        self.store = store;
    }

    /// Queue arriving requests, starting each one's pool lookup so its answer is
    /// ready by admission.
    fn enqueue(&mut self, mut requests: Vec<Incoming>) {
        self.begin_pool_lookups(&mut requests);
        self.pending.extend(requests);
    }

    /// Starts a pool lookup for each request that will consult the store. Nothing
    /// is built unless the store shares prefixes.
    fn begin_pool_lookups(&mut self, requests: &mut [Incoming]) {
        let Some(store) = self.store.as_mut().filter(|store| store.pooled()) else {
            return;
        };
        for incoming in requests {
            begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
        }
    }

    fn close_store(&mut self, shutdown: &mut Shutdown) {
        close_store(self.store.take(), shutdown);
    }

    fn initial_reasoning_config(
        incoming: &Incoming,
    ) -> Option<Option<crate::output::OutputConfig>> {
        if let Some(cut) = incoming.prompt.reasoning_cut.as_ref() {
            Some(
                cut.output
                    .clone()
                    .or_else(|| incoming.prompt.grammar_reasoning.clone()),
            )
        } else {
            incoming
                .prompt
                .grammar_reasoning
                .as_ref()
                .map(|output| Some(output.clone()))
        }
    }

    fn build_initial_reasoning(
        &self,
        incoming: &Incoming,
    ) -> (
        Option<super::output::Decoder<'a, crate::output::OutputPipeline>>,
        Option<Option<crate::output::OutputConfig>>,
    ) {
        let config = Self::initial_reasoning_config(incoming);
        let decoder = config.as_ref().map(|output| {
            super::output::Decoder::new(self.frontend, &self.config.eos_token_ids, output.clone())
        });
        (decoder, config)
    }

    fn clear_active_slot(&mut self, slot: usize) -> Option<Active<'a>> {
        self.active_downshift_readmitted[slot] = false;
        self.active_reasoning_config[slot] = None;
        clear_active_entry(
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
            slot,
        )
    }

    fn take_active_slot_with_reasoning_config(
        &mut self,
        slot: usize,
    ) -> Option<(Active<'a>, Option<Option<crate::output::OutputConfig>>)> {
        let reasoning_config = self.active_reasoning_config[slot].take();
        let active = self.clear_active_slot(slot)?;
        let reasoning_config = if active.reasoning.is_some() {
            reasoning_config.or_else(|| Self::initial_reasoning_config(&active.incoming))
        } else {
            None
        };
        Some((active, reasoning_config))
    }

    fn complete_image_preparation(&mut self) -> Result<bool> {
        let mut progress = false;
        loop {
            let Some(worker) = self.image_preparation.as_ref() else {
                break;
            };
            let result = match worker.receiver.as_ref().unwrap().try_recv() {
                Ok(result) => result,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err("image preparation worker disconnected".into());
                }
            };
            let (handle, prepared) = result;
            let slot = handle.slot as usize;
            let Some(active) = self.active[slot]
                .as_mut()
                .filter(|active| active.request == handle)
            else {
                if self.preparing_image == Some(handle) {
                    self.preparing_image = None;
                }
                continue;
            };
            match prepared {
                Ok(Some(images)) => {
                    active.prepared_image = Some(images);
                    self.scheduler.conditioned_inputs_ready(handle, true)?;
                }
                Ok(None) => {
                    self.preparing_image = None;
                }
                Err(error) => {
                    self.preparing_image = None;
                    self.scheduler.cancel(handle)?;
                    let active = self.clear_active_slot(slot).unwrap();
                    active.incoming.fail(error);
                }
            }
            progress = true;
        }
        Ok(progress)
    }

    fn pending_plan_key(incoming: &Incoming) -> usize {
        Arc::as_ptr(&incoming.failure) as usize
    }

    fn remove_pending_admission_plan(&mut self, incoming: &Incoming) {
        let key = Self::pending_plan_key(incoming);
        let _ = self.pending_admission_plans.remove(&key);
        let _ = self.pending_invalid_plans.remove(&key);
    }

    fn reap_pending_admission_plans_to_queue(&mut self) {
        if self.pending.is_empty() {
            self.pending_admission_plans.clear();
            self.pending_invalid_plans.clear();
            self.pending_admission_bypass_streak = 0;
        } else if !self.pending_admission_plans.is_empty() || !self.pending_invalid_plans.is_empty()
        {
            self.reap_live_keys.clear();
            self.reap_live_keys
                .extend(self.pending.iter().map(Self::pending_plan_key));
            let live_keys = &self.reap_live_keys;
            self.pending_admission_plans
                .retain(|key, entry| entry.owner.strong_count() > 0 && live_keys.contains(key));
            self.pending_invalid_plans
                .retain(|key, owner| owner.strong_count() > 0 && live_keys.contains(key));
            self.reap_live_keys.clear();
        }
        if self.parked.is_empty() {
            self.parked_admission_plans.clear();
        } else if !self.parked_admission_plans.is_empty() {
            self.reap_live_keys.clear();
            self.reap_live_keys.extend(
                self.parked
                    .iter()
                    .map(|(incoming, _)| Self::pending_plan_key(incoming)),
            );
            let live_parked_keys = &self.reap_live_keys;
            self.parked_admission_plans.retain(|key, entry| {
                entry.owner.strong_count() > 0 && live_parked_keys.contains(key)
            });
            self.reap_live_keys.clear();
        }
    }

    fn insert_pending_admission_plan_at(
        &mut self,
        index: usize,
        plan: crate::scheduler::AdmissionPlan,
        refreshed_generation: u64,
    ) {
        let incoming = &self.pending[index];
        let key = Self::pending_plan_key(incoming);
        let owner = Arc::downgrade(&incoming.failure);
        let _ = self.pending_invalid_plans.remove(&key);
        self.pending_admission_plans.insert(
            key,
            PendingAdmissionPlan {
                owner,
                plan,
                refreshed_generation,
            },
        );
    }

    fn insert_parked_admission_plan_at(
        &mut self,
        index: usize,
        plan: crate::scheduler::AdmissionPlan,
        refreshed_generation: u64,
    ) {
        let incoming = &self.parked[index].0;
        let key = Self::pending_plan_key(incoming);
        let owner = Arc::downgrade(&incoming.failure);
        self.parked_admission_plans.insert(
            key,
            PendingAdmissionPlan {
                owner,
                plan,
                refreshed_generation,
            },
        );
    }

    fn take_fresh_admission_plan_from(
        scheduler: &mut RequestScheduler,
        plans: &mut FastPtrMap<PendingAdmissionPlan>,
        incoming: &Incoming,
        #[cfg(test)] verify_cached_plan_parity: bool,
    ) -> Option<(crate::scheduler::AdmissionPlan, u64)> {
        let key = Self::pending_plan_key(incoming);
        let expected_ptr = Arc::as_ptr(&incoming.failure);
        let mut entry = plans.remove(&key)?;
        if entry.owner.strong_count() == 0
            || std::sync::Weak::as_ptr(&entry.owner) != expected_ptr
            || entry.plan.history().token_count() as usize != incoming.prompt.tokens.len()
        {
            return None;
        }
        let ready_gen = scheduler.cache().ready_generation();
        if entry.refreshed_generation != ready_gen {
            match scheduler.refresh_admission_plan_in_place(&mut entry.plan) {
                Ok(()) => {
                    entry.refreshed_generation = ready_gen;
                }
                Err(_) => {
                    let prompt_logprobs = incoming.prompt_scored < incoming.prompt_score_end;
                    entry.plan = scheduler
                        .plan_admission_slices(
                            &incoming.prompt.tokens,
                            &incoming.prompt.message_boundaries,
                            &incoming.prompt.conditioning,
                            incoming.prompt.max_new_tokens,
                            prompt_logprobs,
                            &incoming.prompt.core_parameters,
                        )
                        .ok()?;
                    entry.refreshed_generation = ready_gen;
                }
            }
        } else {
            #[cfg(test)]
            if verify_cached_plan_parity {
                assert_cached_plan_lookup_parity(scheduler, &entry.plan);
            }
        }
        Some((entry.plan, entry.refreshed_generation))
    }

    fn take_fresh_pending_admission_plan(
        &mut self,
        incoming_idx: usize,
    ) -> Option<(crate::scheduler::AdmissionPlan, u64)> {
        Self::take_fresh_admission_plan_from(
            &mut self.scheduler,
            &mut self.pending_admission_plans,
            &self.pending[incoming_idx],
            #[cfg(test)]
            self.verify_cached_plan_parity,
        )
    }

    /// Selects the next eligible request from `self.pending`, taking an O(1)
    /// FIFO fast path when slots and KV headroom are uncontested or the bypass
    /// streak has reached [`PENDING_ADMISSION_FIFO_BYPASS_LIMIT`].
    ///
    /// Under slot contention or tight KV headroom (`< 25%` free pages or a
    /// pending capacity block), prefers returning cached continuations ahead of
    /// cold uncached arrivals (breaking ties by smaller uncached KV page demand,
    /// then arrival order) so warm multi-turn sessions avoid stalling behind
    /// cold arrival bursts and protect resident checkpoints from eviction.
    ///
    /// Validation and unsupported-logprobs errors at `idx > first_eligible` are
    /// skipped during priority scans without consuming
    /// [`PENDING_ADMISSION_SCAN_WINDOW`] (up to
    /// [`PENDING_ADMISSION_INVALID_PROBE_LIMIT`] skipped invalid entries per pass
    /// so worst-case scan work remains O(1) even on queues dominated by invalid
    /// requests), so later invalid requests never jump ahead of older eligible
    /// admissions and moderate invalid bursts cannot starve valid warm
    /// continuations behind them; invalid entries surface in arrival order once
    /// they become `first_eligible` or on a forced FIFO turn.
    #[allow(clippy::too_many_arguments)]
    fn select_pending_admission(
        &mut self,
        resources: (crate::cache::Fence, usize, usize, usize),
        ready_gen: u64,
        now: std::time::Instant,
        known_capacity_block: bool,
        has_newly_received_cancelled: bool,
        fifo_scan_start: &mut usize,
        eligible_cache: &mut PendingEligibleCache,
    ) -> Option<(usize, usize, bool)> {
        let free_pages = resources.1;
        let free_slots = resources.3;
        let total_pages = self.config.limits.pages as usize;
        let kv_pages_tight = total_pages > 0
            && free_pages.saturating_mul(PENDING_ADMISSION_LOW_FREE_PAGES_DIVISOR) < total_pages;
        let has_cached_prefixes = !self.scheduler.cache().is_empty();

        // O(1)-amortized FIFO fast path: when no Capacity block is present, KV page
        // headroom is comfortable, and either slots are uncontested (`pending.len() <=
        // free_slots`), the GPU prefix cache is empty, or the FIFO bypass streak hit its
        // cap, the oldest eligible pending entry is guaranteed to win without scanning the
        // rest of the queue.
        let guaranteed_fifo = !eligible_cache.valid
            && !known_capacity_block
            && !kv_pages_tight
            && !has_newly_received_cancelled
            && (self.pending.len() <= free_slots
                || !has_cached_prefixes
                || self.pending_admission_bypass_streak >= PENDING_ADMISSION_FIFO_BYPASS_LIMIT);
        if guaranteed_fifo {
            let start = (*fifo_scan_start).min(self.pending.len());
            for idx in start..self.pending.len() {
                let incoming = &self.pending[idx];
                let cancelled = incoming.cancelled.load(Ordering::Acquire);
                let cancelled_coalesced = matches!(
                    incoming.blocked,
                    Some(AdmissionBlock::InFlightPrefix { .. })
                ) && cancelled;
                let is_eligible = (cancelled_coalesced
                    || !incoming
                        .blocked
                        .is_some_and(|block| block.is_blocked(resources, &self.scheduler)))
                    && !incoming.awaits_pool(now);
                if is_eligible {
                    *fifo_scan_start = idx;
                    let key = Self::pending_plan_key(incoming);
                    let _ = self.pending_invalid_plans.remove(&key);
                    if cancelled {
                        let _ = self.pending_admission_plans.remove(&key);
                    }
                    return Some((idx, usize::MAX, false));
                }
            }
            *fifo_scan_start = self.pending.len();
            return None;
        }

        if !eligible_cache.valid
            || eligible_cache.resources != resources
            || eligible_cache.ready_gen != ready_gen
        {
            self.admit_eligible_indices.clear();
            let mut first_cancelled: Option<usize> = None;
            let mut any_capacity_blocked = false;
            for (idx, incoming) in self.pending.iter().enumerate() {
                if matches!(incoming.blocked, Some(AdmissionBlock::Capacity(_))) {
                    any_capacity_blocked = true;
                }
                let cancelled = incoming.cancelled.load(Ordering::Acquire);
                let cancelled_coalesced = matches!(
                    incoming.blocked,
                    Some(AdmissionBlock::InFlightPrefix { .. })
                ) && cancelled;
                let is_eligible = (cancelled_coalesced
                    || !incoming
                        .blocked
                        .is_some_and(|block| block.is_blocked(resources, &self.scheduler)))
                    && !incoming.awaits_pool(now);
                if is_eligible {
                    if cancelled && first_cancelled.is_none() {
                        first_cancelled = Some(idx);
                    }
                    self.admit_eligible_indices.push(idx);
                }
            }
            eligible_cache.valid = true;
            eligible_cache.resources = resources;
            eligible_cache.ready_gen = ready_gen;
            eligible_cache.any_capacity_blocked = any_capacity_blocked;
            eligible_cache.eligible_count = self.admit_eligible_indices.len();
            eligible_cache.cursor = 0;

            if let Some(cancelled_idx) = first_cancelled {
                let key = Self::pending_plan_key(&self.pending[cancelled_idx]);
                let _ = self.pending_admission_plans.remove(&key);
                let _ = self.pending_invalid_plans.remove(&key);
                return Some((cancelled_idx, usize::MAX, false));
            }
        } else {
            while eligible_cache.cursor < self.admit_eligible_indices.len()
                && self.admit_eligible_indices[eligible_cache.cursor] == usize::MAX
            {
                eligible_cache.cursor += 1;
            }
        }

        let first_elig_pos = eligible_cache.cursor;
        let first_eligible = *self.admit_eligible_indices.get(first_elig_pos)?;
        let eligible_count = eligible_cache.eligible_count;
        let kv_tight = eligible_cache.any_capacity_blocked || kv_pages_tight;
        let slot_contested = eligible_count > free_slots;

        if eligible_count <= 1
            || (!slot_contested && !kv_tight)
            || (!has_cached_prefixes && !kv_tight)
            || self.pending_admission_bypass_streak >= PENDING_ADMISSION_FIFO_BYPASS_LIMIT
        {
            let key = Self::pending_plan_key(&self.pending[first_eligible]);
            let _ = self.pending_invalid_plans.remove(&key);
            return Some((first_eligible, first_elig_pos, false));
        }

        if self.pending_admission_plans.len() > self.pending.len()
            || self.pending_invalid_plans.len() > self.pending.len()
            || self.parked_admission_plans.len() > self.parked.len()
        {
            self.reap_pending_admission_plans_to_queue();
        }

        let page_tokens = self.config.contract.cache.page_tokens.max(1) as u64;
        let has_scored_prefill_catalog = self.scheduler.has_scored_prefill_catalog();
        let mut best: Option<(usize, usize, (u8, u64, usize))> = None;
        let mut scanned = 0usize;
        let mut invalid_probes = 0usize;

        let mut pos = first_elig_pos;
        while pos < self.admit_eligible_indices.len() {
            let elig_pos = pos;
            let idx = self.admit_eligible_indices[pos];
            pos += 1;
            if idx == usize::MAX {
                continue;
            }
            let incoming = &self.pending[idx];
            let key = Self::pending_plan_key(incoming);
            let expected_ptr = Arc::as_ptr(&incoming.failure);
            let prompt_logprobs = incoming.prompt_scored < incoming.prompt_score_end;
            if (incoming.prompt.logprobs && self.config.max_top_logprobs == 0)
                || (prompt_logprobs && !has_scored_prefill_catalog)
            {
                let _ = self.pending_admission_plans.remove(&key);
                let _ = self.pending_invalid_plans.remove(&key);
                if idx == first_eligible {
                    return Some((idx, elig_pos, false));
                }
                invalid_probes += 1;
                if invalid_probes >= PENDING_ADMISSION_INVALID_PROBE_LIMIT {
                    break;
                }
                continue;
            }
            if idx > first_eligible
                && self.pending_invalid_plans.get(&key).is_some_and(|owner| {
                    owner.strong_count() > 0 && std::sync::Weak::as_ptr(owner) == expected_ptr
                })
            {
                invalid_probes += 1;
                if invalid_probes >= PENDING_ADMISSION_INVALID_PROBE_LIMIT {
                    break;
                }
                continue;
            }
            let prompt_tokens = incoming.prompt.tokens.len() as u64;
            let (resident_tokens, has_prefix_hit) = if prompt_logprobs {
                // Prompt-logprobs requests intentionally skip GPU prefix reuse.
                (0u64, false)
            } else if let Some(pool_plan) = incoming.pool_plan.as_ref() {
                (pool_plan.resident_tokens(), pool_plan.has_prefix_hit())
            } else if let Some(entry) = self.pending_admission_plans.get_mut(&key).filter(|entry| {
                entry.owner.strong_count() > 0
                    && std::sync::Weak::as_ptr(&entry.owner) == expected_ptr
                    && entry.plan.history().token_count() as usize == incoming.prompt.tokens.len()
            }) {
                if entry.refreshed_generation == ready_gen {
                    #[cfg(test)]
                    if self.verify_cached_plan_parity {
                        assert_cached_plan_lookup_parity(&self.scheduler, &entry.plan);
                    }
                    (entry.plan.resident_tokens(), entry.plan.has_prefix_hit())
                } else if self
                    .scheduler
                    .refresh_admission_plan_in_place(&mut entry.plan)
                    .is_ok()
                {
                    entry.refreshed_generation = ready_gen;
                    (entry.plan.resident_tokens(), entry.plan.has_prefix_hit())
                } else {
                    match self.scheduler.plan_admission_slices(
                        &incoming.prompt.tokens,
                        &incoming.prompt.message_boundaries,
                        &incoming.prompt.conditioning,
                        incoming.prompt.max_new_tokens,
                        prompt_logprobs,
                        &incoming.prompt.core_parameters,
                    ) {
                        Ok(plan) => {
                            let info = (plan.resident_tokens(), plan.has_prefix_hit());
                            entry.plan = plan;
                            entry.refreshed_generation = ready_gen;
                            info
                        }
                        Err(err) => {
                            let _ = self.pending_admission_plans.remove(&key);
                            if idx == first_eligible {
                                let _ = self.pending_invalid_plans.remove(&key);
                                return Some((idx, elig_pos, false));
                            }
                            if is_permanent_plan_rejection(&err) {
                                self.pending_invalid_plans
                                    .insert(key, Arc::downgrade(&incoming.failure));
                            }
                            invalid_probes += 1;
                            if invalid_probes >= PENDING_ADMISSION_INVALID_PROBE_LIMIT {
                                break;
                            }
                            continue;
                        }
                    }
                }
            } else {
                match self.scheduler.plan_admission_slices(
                    &incoming.prompt.tokens,
                    &incoming.prompt.message_boundaries,
                    &incoming.prompt.conditioning,
                    incoming.prompt.max_new_tokens,
                    prompt_logprobs,
                    &incoming.prompt.core_parameters,
                ) {
                    Ok(plan) => {
                        let info = (plan.resident_tokens(), plan.has_prefix_hit());
                        let owner = Arc::downgrade(&incoming.failure);
                        self.pending_admission_plans.insert(
                            key,
                            PendingAdmissionPlan {
                                owner,
                                plan,
                                refreshed_generation: ready_gen,
                            },
                        );
                        info
                    }
                    Err(err) => {
                        if idx == first_eligible {
                            let _ = self.pending_invalid_plans.remove(&key);
                            // Oldest eligible entry fails in FIFO order.
                            return Some((idx, elig_pos, false));
                        }
                        if is_permanent_plan_rejection(&err) {
                            self.pending_invalid_plans
                                .insert(key, Arc::downgrade(&incoming.failure));
                        }
                        invalid_probes += 1;
                        if invalid_probes >= PENDING_ADMISSION_INVALID_PROBE_LIMIT {
                            break;
                        }
                        continue;
                    }
                }
            };
            let resident = resident_tokens.min(prompt_tokens);
            let uncached = prompt_tokens.saturating_sub(resident);
            let uncached_pages = uncached.div_ceil(page_tokens);
            // Require at least one full cached KV page (or an exact match on a
            // short prompt) so sub-page / 1-token BOS checkpoints do not
            // misclassify brand-new cold arrivals as warm continuations.
            let tier = if has_prefix_hit && (resident >= page_tokens || resident == prompt_tokens) {
                0u8
            } else {
                1u8
            };
            // Keep cold arrivals FIFO relative to each other while KV headroom
            // is comfortable; order by smaller uncached page demand once KV is tight.
            let footprint_key = if tier == 0 || kv_tight {
                uncached_pages
            } else {
                0
            };
            let rank = (tier, footprint_key, idx);
            if best.is_none_or(|(_, _, best_rank)| rank < best_rank) {
                best = Some((idx, elig_pos, rank));
                if tier == 0 && footprint_key == 0 {
                    // An exact cached prefix hit at the earliest eligible index
                    // achieves the global minimum rank `(0, 0, idx)`.
                    break;
                }
            }
            scanned += 1;
            if scanned >= PENDING_ADMISSION_SCAN_WINDOW {
                break;
            }
        }

        let (chosen, chosen_elig_pos) =
            best.map_or((first_eligible, first_elig_pos), |(idx, ep, _)| (idx, ep));
        let bypassed = chosen > first_eligible;
        let key = Self::pending_plan_key(&self.pending[chosen]);
        let _ = self.pending_invalid_plans.remove(&key);
        Some((chosen, chosen_elig_pos, bypassed))
    }

    fn admit(&mut self) -> Result<std::ops::ControlFlow<(), bool>> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let mut progress = self.complete_image_preparation()?;
        let pending_plans = &mut self.pending_admission_plans;
        let pending_invalid = &mut self.pending_invalid_plans;
        self.pending.retain(|request| {
            let cancelled = request.cancelled.load(Ordering::Acquire);
            if cancelled {
                let key = Arc::as_ptr(&request.failure) as usize;
                pending_plans.remove(&key);
                pending_invalid.remove(&key);
                request.record_cancelled();
                progress = true;
            }
            !cancelled
        });
        let mut has_newly_received_cancelled = false;
        while self.pending.len() < self.queue_capacity {
            match self.receiver.try_recv() {
                Ok(request) => {
                    if !has_newly_received_cancelled
                        && request.iter().any(|r| r.cancelled.load(Ordering::Acquire))
                    {
                        has_newly_received_cancelled = true;
                    }
                    self.enqueue(request);
                    progress = true;
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Ok(std::ops::ControlFlow::Break(()));
                }
            }
        }
        let parked_plans = &mut self.parked_admission_plans;
        self.parked.retain(|(incoming, parked)| {
            let cancelled = incoming.cancelled.load(Ordering::Acquire);
            if cancelled {
                parked_plans.remove(&(Arc::as_ptr(&incoming.failure) as usize));
                incoming.finish_cancelled(parked.carried);
                progress = true;
            }
            !cancelled
        });
        for slot in 0..self.active.len() {
            if self.active[slot]
                .as_ref()
                .is_some_and(|a| a.incoming.cancelled.load(Ordering::Acquire))
            {
                let active = self.clear_active_slot(slot).unwrap();
                let live = self.scheduler.request(active.request)?;
                let generated = active
                    .pending_grammar_park
                    .as_ref()
                    .map_or(live.generated_tokens, |park| park.emitted);
                active.incoming.finish_cancelled(Carried {
                    prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(live.prompt_tokens)),
                    generated_tokens: active.carried.generated_tokens + generated,
                    reused_prompt_tokens: Some(
                        active
                            .carried
                            .reused_prompt_tokens
                            .unwrap_or(live.reused_prompt_tokens()),
                    ),
                    ..active.carried
                });
                self.scheduler.cancel(active.request)?;
                progress = true;
            }
        }

        if self.scheduler.has_available_slot()
            && (!self.pending.is_empty() || !self.parked.is_empty())
        {
            // Populate ascending active prefill-leader slots lazily on the first multi-probe
            // coalesce check so single-slot (`free_slots == 1`) warm admissions never scan
            // `self.active` up front, while burst coalescing and steady-state decode arrivals
            // still build the index at most once and skip all `Decode` slots in O(1).
            let mut admit_leader_slots_built = false;
            let mut leader_probe_count: usize = 0;

            // Single entry pass: start/poll pool lookups and restore-wait deadlines once,
            // tracking whether any pending/parked entry still needs per-iteration polling
            // or already holds an `AdmissionBlock::Capacity`.
            let has_pooled_store = self.store.as_ref().is_some_and(|store| store.pooled());
            let mut any_pool_or_restore_wait = false;
            let mut pending_has_capacity_block = false;
            let entry_now = std::time::Instant::now();
            for incoming in self.pending.iter_mut() {
                if has_pooled_store
                    && incoming.pool_plan.is_none()
                    && let Some(store) = self.store.as_mut()
                {
                    begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
                }
                if incoming.pool_lookup_started.is_some() {
                    incoming.poll_pool_lookup();
                }
                if incoming.restore_wait.retry_at.is_some() {
                    incoming.poll_restore_wait(entry_now);
                }
                if incoming.pool_lookup_started.is_some()
                    || incoming.restore_wait.retry_at.is_some()
                    || (has_pooled_store && incoming.pool_plan.is_none())
                {
                    any_pool_or_restore_wait = true;
                }
                if matches!(incoming.blocked, Some(AdmissionBlock::Capacity(_))) {
                    pending_has_capacity_block = true;
                }
            }
            for (incoming, _) in self.parked.iter_mut() {
                if has_pooled_store
                    && incoming.pool_plan.is_none()
                    && let Some(store) = self.store.as_mut()
                {
                    begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
                }
                if incoming.pool_lookup_started.is_some() {
                    incoming.poll_pool_lookup();
                }
                if incoming.restore_wait.retry_at.is_some() {
                    incoming.poll_restore_wait(entry_now);
                }
                if incoming.pool_lookup_started.is_some()
                    || incoming.restore_wait.retry_at.is_some()
                    || (has_pooled_store && incoming.pool_plan.is_none())
                {
                    any_pool_or_restore_wait = true;
                }
            }

            let mut can_publish_cache: Option<(usize, u64, bool)> = None;
            let mut eligible_cache = PendingEligibleCache::default();
            let mut fifo_scan_start: usize = 0;
            let mut fifo_state: Option<((crate::cache::Fence, usize, usize, usize), u64)> = None;
            let mut first_iter = true;

            while self.scheduler.has_available_slot() {
                let now = if first_iter {
                    first_iter = false;
                    entry_now
                } else if any_pool_or_restore_wait {
                    let poll_now = std::time::Instant::now();
                    let mut still_waiting = false;
                    for incoming in self
                        .pending
                        .iter_mut()
                        .chain(self.parked.iter_mut().map(|(incoming, _)| incoming))
                    {
                        if has_pooled_store
                            && incoming.pool_plan.is_none()
                            && let Some(store) = self.store.as_mut()
                        {
                            begin_pool_lookup(&mut self.scheduler, store.as_mut(), incoming);
                        }
                        if incoming.pool_lookup_started.is_some() {
                            incoming.poll_pool_lookup();
                        }
                        if incoming.restore_wait.retry_at.is_some() {
                            incoming.poll_restore_wait(poll_now);
                        }
                        if incoming.pool_lookup_started.is_some()
                            || incoming.restore_wait.retry_at.is_some()
                            || (has_pooled_store && incoming.pool_plan.is_none())
                        {
                            still_waiting = true;
                        }
                    }
                    any_pool_or_restore_wait = still_waiting;
                    eligible_cache.invalidate();
                    fifo_scan_start = 0;
                    poll_now
                } else {
                    entry_now
                };
                // Full scheduler stats would scan every cached checkpoint on each pass.
                let resources = (
                    self.scheduler.completed(),
                    self.scheduler.free_page_count(),
                    self.scheduler.free_snapshot_count(),
                    self.scheduler.free_slot_count(),
                );
                let ready_gen = self.scheduler.cache().ready_generation();
                if fifo_state != Some((resources, ready_gen)) {
                    fifo_scan_start = 0;
                    fifo_state = Some((resources, ready_gen));
                }

                enum CandidateSource {
                    Parked(usize),
                    Pending {
                        index: usize,
                        elig_pos: usize,
                        bypassed: bool,
                    },
                }

                let parked_idx = self.parked.iter().position(|(incoming, _)| {
                    let cancelled_coalesced = matches!(
                        incoming.blocked,
                        Some(AdmissionBlock::InFlightPrefix { .. })
                    ) && incoming.cancelled.load(Ordering::Acquire);
                    (cancelled_coalesced
                        || !incoming
                            .blocked
                            .is_some_and(|block| block.is_blocked(resources, &self.scheduler)))
                        && !incoming.awaits_pool(now)
                });
                let source = match parked_idx {
                    Some(index) => CandidateSource::Parked(index),
                    None => {
                        let Some((index, elig_pos, bypassed)) = self.select_pending_admission(
                            resources,
                            ready_gen,
                            now,
                            pending_has_capacity_block,
                            has_newly_received_cancelled,
                            &mut fifo_scan_start,
                            &mut eligible_cache,
                        ) else {
                            break;
                        };
                        CandidateSource::Pending {
                            index,
                            elig_pos,
                            bypassed,
                        }
                    }
                };

                // Handle cancellation and unsupported logprobs before touching plans or
                // admission state, removing only terminated requests from the deque.
                let (is_cancelled, unsupported_logprobs) = match source {
                    CandidateSource::Parked(index) => {
                        let inc = &self.parked[index].0;
                        (
                            inc.cancelled.load(Ordering::Acquire),
                            inc.prompt.logprobs && self.config.max_top_logprobs == 0,
                        )
                    }
                    CandidateSource::Pending { index, .. } => {
                        let inc = &self.pending[index];
                        (
                            inc.cancelled.load(Ordering::Acquire),
                            inc.prompt.logprobs && self.config.max_top_logprobs == 0,
                        )
                    }
                };
                if is_cancelled {
                    match source {
                        CandidateSource::Parked(index) => {
                            let (incoming, parked) = self.parked.remove(index).unwrap();
                            let _ = self
                                .parked_admission_plans
                                .remove(&Self::pending_plan_key(&incoming));
                            incoming.finish_cancelled(parked.carried);
                        }
                        CandidateSource::Pending { index, .. } => {
                            let incoming = self.pending.remove(index).unwrap();
                            self.remove_pending_admission_plan(&incoming);
                            incoming.record_cancelled();
                            eligible_cache.invalidate();
                            fifo_scan_start = 0;
                        }
                    }
                    progress = true;
                    continue;
                }
                if unsupported_logprobs {
                    match source {
                        CandidateSource::Parked(index) => {
                            let (incoming, _parked) = self.parked.remove(index).unwrap();
                            let _ = self
                                .parked_admission_plans
                                .remove(&Self::pending_plan_key(&incoming));
                            incoming.reject_admission(
                                "logprobs are not available in this model core".into(),
                            );
                        }
                        CandidateSource::Pending { index, .. } => {
                            let incoming = self.pending.remove(index).unwrap();
                            self.remove_pending_admission_plan(&incoming);
                            incoming.reject_admission(
                                "logprobs are not available in this model core".into(),
                            );
                            eligible_cache.invalidate();
                            fifo_scan_start = 0;
                        }
                    }
                    progress = true;
                    continue;
                }

                // Pool lookup refresh & `awaits_pool` deferral strictly IN PLACE (zero
                // VecDeque::remove/insert and zero cached-plan map churn).
                let plan_refreshed = if has_pooled_store && let Some(store) = self.store.as_mut() {
                    let inc = match source {
                        CandidateSource::Parked(index) => &mut self.parked[index].0,
                        CandidateSource::Pending { index, .. } => &mut self.pending[index],
                    };
                    let refreshed = begin_pool_lookup(&mut self.scheduler, store.as_mut(), inc);
                    if inc.pool_lookup_started.is_some() {
                        any_pool_or_restore_wait = true;
                    }
                    refreshed
                } else {
                    false
                };
                let awaiting_pool = if any_pool_or_restore_wait || has_pooled_store {
                    let check_now = std::time::Instant::now();
                    match source {
                        CandidateSource::Parked(index) => {
                            self.parked[index].0.awaits_pool(check_now)
                        }
                        CandidateSource::Pending { index, .. } => {
                            self.pending[index].awaits_pool(check_now)
                        }
                    }
                } else {
                    false
                };
                if awaiting_pool {
                    any_pool_or_restore_wait = true;
                    if let CandidateSource::Pending {
                        index, elig_pos, ..
                    } = source
                    {
                        eligible_cache.tombstone(&mut self.admit_eligible_indices, elig_pos);
                        if fifo_scan_start == index {
                            fifo_scan_start = index + 1;
                        }
                    }
                    continue;
                }

                let speculative = !self.config.speculative_widths.is_empty();
                let (
                    pending_pool_answer,
                    checkpoint_accounting,
                    spec,
                    grammar_mask_active,
                    device_grammar_enabled,
                    fresh_prompt,
                    use_host_store,
                    prompt_logprobs,
                    has_pool_plan,
                    plan_key,
                    expected_ptr,
                ) = match source {
                    CandidateSource::Parked(index) => {
                        let (incoming, parked) = &self.parked[index];
                        let unmasked = incoming.speculative_grammar_reasoning();
                        let spec = incoming.spec(speculative);
                        let use_host =
                            self.store.is_some() && incoming.host_lookup && !spec.prompt_logprobs;
                        (
                            incoming.pool_lookup.as_ref().is_some_and(|ticket| {
                                matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
                            }),
                            Some(parked.checkpoint_accounting.clone()),
                            spec,
                            incoming.prompt.grammar.is_some() && !unmasked,
                            incoming.prompt.grammar.is_some() && (!unmasked || !speculative),
                            parked.carried.generated_tokens == 0
                                && parked.carried.prompt_tokens.is_none(),
                            use_host,
                            incoming.prompt_scored < incoming.prompt_score_end,
                            incoming.pool_plan.is_some(),
                            Self::pending_plan_key(incoming),
                            Arc::as_ptr(&incoming.failure),
                        )
                    }
                    CandidateSource::Pending { index, .. } => {
                        let incoming = &self.pending[index];
                        let unmasked = incoming.speculative_grammar_reasoning();
                        let spec = incoming.spec(speculative);
                        let use_host =
                            self.store.is_some() && incoming.host_lookup && !spec.prompt_logprobs;
                        (
                            incoming.pool_lookup.as_ref().is_some_and(|ticket| {
                                matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
                            }),
                            None,
                            spec,
                            incoming.prompt.grammar.is_some() && !unmasked,
                            incoming.prompt.grammar.is_some() && (!unmasked || !speculative),
                            true,
                            use_host,
                            incoming.prompt_scored < incoming.prompt_score_end,
                            incoming.pool_plan.is_some(),
                            Self::pending_plan_key(incoming),
                            Arc::as_ptr(&incoming.failure),
                        )
                    }
                };

                let free_snapshots = resources.2;
                let can_publish_checkpoint = if free_snapshots > 0 {
                    true
                } else if let Some((fs, rg, cached)) = can_publish_cache
                    && fs == free_snapshots
                    && rg == ready_gen
                {
                    cached
                } else {
                    let v = prefix_coalesce::scheduler_can_publish_checkpoint(&self.scheduler);
                    can_publish_cache = Some((free_snapshots, ready_gen, v));
                    v
                };

                self.scheduler
                    .advance_to(super::observation::monotonic_ns())?;

                let mut cached_plan: Option<(crate::scheduler::AdmissionPlan, u64)> = None;
                let admission = if use_host_store {
                    let skip_cache = prompt_logprobs || has_pool_plan;
                    if !skip_cache {
                        cached_plan = match source {
                            CandidateSource::Parked(index) => Self::take_fresh_admission_plan_from(
                                &mut self.scheduler,
                                &mut self.parked_admission_plans,
                                &self.parked[index].0,
                                #[cfg(test)]
                                self.verify_cached_plan_parity,
                            ),
                            CandidateSource::Pending { index, .. } => {
                                self.take_fresh_pending_admission_plan(index)
                            }
                        };
                    } else {
                        match source {
                            CandidateSource::Parked(_) => {
                                let _ = self.parked_admission_plans.remove(&plan_key);
                            }
                            CandidateSource::Pending { .. } => {
                                let _ = self.pending_admission_plans.remove(&plan_key);
                            }
                        }
                    }
                    if fresh_prompt && can_publish_checkpoint && !admit_leader_slots_built {
                        self.admit_leader_slots.clear();
                        for (slot, entry) in self.active.iter().enumerate() {
                            if let Some(active) = entry.as_ref()
                                && !active.incoming.shadow_replica
                                && prefix_coalesce::slot_is_potential_leader(
                                    &self.scheduler,
                                    active.request,
                                )
                            {
                                self.admit_leader_slots.push(slot);
                            }
                        }
                        admit_leader_slots_built = true;
                    }
                    let store = self.store.as_mut().unwrap();
                    let incoming = match source {
                        CandidateSource::Parked(index) => &mut self.parked[index].0,
                        CandidateSource::Pending { index, .. } => &mut self.pending[index],
                    };
                    let (queued_plan, effective_plan_refreshed) = if incoming.pool_plan.is_some() {
                        (incoming.pool_plan.as_ref(), plan_refreshed)
                    } else {
                        (None, cached_plan.is_some())
                    };
                    let res = admit_with_host_store(
                        &mut self.scheduler,
                        store.as_mut(),
                        HostAdmissionProbe {
                            spec,
                            prefill_spans: &incoming.prompt.data.spans,
                            conditioned_images: &incoming.prompt.conditioned_inputs,
                            core_parameters: &incoming.prompt.core_parameters,
                            pool_lookup: incoming.pool_lookup.as_ref(),
                            queued_plan,
                            owned_plan: &mut cached_plan,
                            plan_refreshed: effective_plan_refreshed,
                            accounting: checkpoint_accounting,
                            coalesce: fresh_prompt.then_some((
                                &self.active[..],
                                &self.admit_leader_slots[..],
                                can_publish_checkpoint,
                                self.config.contract.cache.page_tokens,
                                &incoming.prompt,
                            )),
                            #[cfg(test)]
                            verify_cached_plan_parity: self.verify_cached_plan_parity,
                        },
                        self.prefill_rate,
                        &mut self.row_restore_latency,
                        self.metrics,
                        &mut incoming.restore_wait,
                    );
                    if incoming.restore_wait.retry_at.is_some() {
                        any_pool_or_restore_wait = true;
                    }
                    res
                } else {
                    let current_ready_gen = self.scheduler.cache().ready_generation();
                    let can_coalesce_now = fresh_prompt
                        && !prompt_logprobs
                        && can_publish_checkpoint
                        && (!admit_leader_slots_built || !self.admit_leader_slots.is_empty());
                    let mut coalesced_in_place = false;
                    if can_coalesce_now && !has_pool_plan {
                        // Borrow any already-cached plan in place so repeated coalescing checks
                        // perform zero HashMap remove/reinsert churn.
                        let plans_map = match source {
                            CandidateSource::Parked(_) => &mut self.parked_admission_plans,
                            CandidateSource::Pending { .. } => &mut self.pending_admission_plans,
                        };
                        let incoming_prompt_len = match source {
                            CandidateSource::Parked(index) => {
                                self.parked[index].0.prompt.tokens.len()
                            }
                            CandidateSource::Pending { index, .. } => {
                                self.pending[index].prompt.tokens.len()
                            }
                        };
                        let mut resident_opt: Option<usize> = None;
                        if let Some(entry) = plans_map.get_mut(&plan_key)
                            && entry.owner.strong_count() > 0
                            && std::sync::Weak::as_ptr(&entry.owner) == expected_ptr
                            && entry.plan.history().token_count() as usize == incoming_prompt_len
                        {
                            if entry.refreshed_generation == current_ready_gen {
                                #[cfg(test)]
                                if self.verify_cached_plan_parity {
                                    assert_cached_plan_lookup_parity(&self.scheduler, &entry.plan);
                                }
                                resident_opt = Some(entry.plan.resident_tokens() as usize);
                            } else if self
                                .scheduler
                                .refresh_admission_plan_in_place(&mut entry.plan)
                                .is_ok()
                            {
                                entry.refreshed_generation = current_ready_gen;
                                resident_opt = Some(entry.plan.resident_tokens() as usize);
                            }
                        }
                        if let Some(resident_tokens) = resident_opt {
                            let page_tokens = self.config.contract.cache.page_tokens;
                            let prompt = match source {
                                CandidateSource::Parked(index) => &self.parked[index].0.prompt,
                                CandidateSource::Pending { index, .. } => {
                                    &self.pending[index].prompt
                                }
                            };
                            let found_leader = if !prefix_coalesce::prompt_can_coalesce(
                                page_tokens,
                                prompt,
                                resident_tokens,
                            ) {
                                None
                            } else if !admit_leader_slots_built
                                && leader_probe_count == 0
                                && self.scheduler.free_slot_count() <= 1
                            {
                                leader_probe_count += 1;
                                prefix_coalesce::find_leader(
                                    &self.active,
                                    &self.scheduler,
                                    page_tokens,
                                    prompt,
                                    resident_tokens,
                                    None,
                                )
                            } else {
                                if !admit_leader_slots_built {
                                    self.admit_leader_slots.clear();
                                    for (slot, entry) in self.active.iter().enumerate() {
                                        if let Some(active) = entry.as_ref()
                                            && !active.incoming.shadow_replica
                                            && prefix_coalesce::slot_is_potential_leader(
                                                &self.scheduler,
                                                active.request,
                                            )
                                        {
                                            self.admit_leader_slots.push(slot);
                                        }
                                    }
                                    admit_leader_slots_built = true;
                                }
                                leader_probe_count += 1;
                                prefix_coalesce::find_leader_in_slots(
                                    &self.active,
                                    &self.admit_leader_slots,
                                    &self.scheduler,
                                    can_publish_checkpoint,
                                    page_tokens,
                                    prompt,
                                    resident_tokens,
                                    None,
                                )
                            };
                            if let Some((leader, target_tokens)) = found_leader {
                                match source {
                                    CandidateSource::Parked(index) => {
                                        self.parked[index].0.blocked =
                                            Some(AdmissionBlock::InFlightPrefix {
                                                leader,
                                                target_tokens,
                                            });
                                    }
                                    CandidateSource::Pending {
                                        index, elig_pos, ..
                                    } => {
                                        self.pending[index].blocked =
                                            Some(AdmissionBlock::InFlightPrefix {
                                                leader,
                                                target_tokens,
                                            });
                                        eligible_cache
                                            .tombstone(&mut self.admit_eligible_indices, elig_pos);
                                        if fifo_scan_start == index {
                                            fifo_scan_start = index + 1;
                                        }
                                    }
                                }
                                coalesced_in_place = true;
                            }
                        }
                    }
                    if coalesced_in_place {
                        continue;
                    }

                    let skip_cache = prompt_logprobs || has_pool_plan;
                    if !skip_cache {
                        cached_plan = match source {
                            CandidateSource::Parked(index) => Self::take_fresh_admission_plan_from(
                                &mut self.scheduler,
                                &mut self.parked_admission_plans,
                                &self.parked[index].0,
                                #[cfg(test)]
                                self.verify_cached_plan_parity,
                            ),
                            CandidateSource::Pending { index, .. } => {
                                self.take_fresh_pending_admission_plan(index)
                            }
                        };
                    } else {
                        match source {
                            CandidateSource::Parked(_) => {
                                let _ = self.parked_admission_plans.remove(&plan_key);
                            }
                            CandidateSource::Pending { .. } => {
                                let _ = self.pending_admission_plans.remove(&plan_key);
                            }
                        }
                    }

                    let core_parameters = match source {
                        CandidateSource::Parked(index) => {
                            &self.parked[index].0.prompt.core_parameters
                        }
                        CandidateSource::Pending { index, .. } => {
                            &self.pending[index].prompt.core_parameters
                        }
                    };
                    let planned = match cached_plan.take() {
                        Some((mut plan, plan_gen)) if !prompt_logprobs => {
                            if plan_gen != current_ready_gen {
                                match self.scheduler.refresh_admission_plan_in_place(&mut plan) {
                                    Ok(()) => Ok((plan, current_ready_gen)),
                                    Err(_) => self
                                        .scheduler
                                        .plan_admission_with_core_parameters(&spec, core_parameters)
                                        .map(|plan| (plan, current_ready_gen)),
                                }
                            } else {
                                #[cfg(test)]
                                if self.verify_cached_plan_parity {
                                    assert_cached_plan_lookup_parity(&self.scheduler, &plan);
                                }
                                Ok((plan, plan_gen))
                            }
                        }
                        _ => self
                            .scheduler
                            .plan_admission_with_core_parameters(&spec, core_parameters)
                            .map(|plan| (plan, current_ready_gen)),
                    };
                    match planned {
                        Ok((plan, plan_gen)) => {
                            let prompt = match source {
                                CandidateSource::Parked(index) => &self.parked[index].0.prompt,
                                CandidateSource::Pending { index, .. } => {
                                    &self.pending[index].prompt
                                }
                            };
                            let page_tokens = self.config.contract.cache.page_tokens;
                            let resident_tokens = plan.resident_tokens() as usize;
                            let found_leader = if !fresh_prompt
                                || !can_publish_checkpoint
                                || !prefix_coalesce::prompt_can_coalesce(
                                    page_tokens,
                                    prompt,
                                    resident_tokens,
                                ) {
                                None
                            } else if !admit_leader_slots_built
                                && leader_probe_count == 0
                                && self.scheduler.free_slot_count() <= 1
                            {
                                leader_probe_count += 1;
                                prefix_coalesce::find_leader(
                                    &self.active,
                                    &self.scheduler,
                                    page_tokens,
                                    prompt,
                                    resident_tokens,
                                    None,
                                )
                            } else {
                                if !admit_leader_slots_built {
                                    self.admit_leader_slots.clear();
                                    for (slot, entry) in self.active.iter().enumerate() {
                                        if let Some(active) = entry.as_ref()
                                            && !active.incoming.shadow_replica
                                            && prefix_coalesce::slot_is_potential_leader(
                                                &self.scheduler,
                                                active.request,
                                            )
                                        {
                                            self.admit_leader_slots.push(slot);
                                        }
                                    }
                                    admit_leader_slots_built = true;
                                }
                                leader_probe_count += 1;
                                prefix_coalesce::find_leader_in_slots(
                                    &self.active,
                                    &self.admit_leader_slots,
                                    &self.scheduler,
                                    can_publish_checkpoint,
                                    page_tokens,
                                    prompt,
                                    resident_tokens,
                                    None,
                                )
                            };
                            if let Some((leader, target_tokens)) = found_leader {
                                if !prompt_logprobs {
                                    match source {
                                        CandidateSource::Parked(index) => {
                                            self.insert_parked_admission_plan_at(
                                                index, plan, plan_gen,
                                            );
                                        }
                                        CandidateSource::Pending { index, .. } => {
                                            self.insert_pending_admission_plan_at(
                                                index, plan, plan_gen,
                                            );
                                        }
                                    }
                                }
                                match source {
                                    CandidateSource::Parked(index) => {
                                        self.parked[index].0.blocked =
                                            Some(AdmissionBlock::InFlightPrefix {
                                                leader,
                                                target_tokens,
                                            });
                                    }
                                    CandidateSource::Pending {
                                        index, elig_pos, ..
                                    } => {
                                        self.pending[index].blocked =
                                            Some(AdmissionBlock::InFlightPrefix {
                                                leader,
                                                target_tokens,
                                            });
                                        eligible_cache
                                            .tombstone(&mut self.admit_eligible_indices, elig_pos);
                                        if fifo_scan_start == index {
                                            fifo_scan_start = index + 1;
                                        }
                                    }
                                }
                                continue;
                            }
                            match self.scheduler.admit_planned_or_return(
                                spec,
                                plan,
                                None,
                                checkpoint_accounting,
                            ) {
                                Ok(admitted) => {
                                    Ok(HostAdmission::Admitted(admitted.handle, None, None))
                                }
                                Err((error, maybe_plan)) => {
                                    if !prompt_logprobs
                                        && matches!(
                                            error,
                                            Error::Admission(AdmissionError::Capacity(_))
                                        )
                                        && let Some(plan) = maybe_plan
                                    {
                                        cached_plan = Some((plan, plan_gen));
                                    }
                                    Err(error)
                                }
                            }
                        }
                        Err(error) => Err(error),
                    }
                };

                let (handle, outcome, fresh_dram_inbound) = match admission {
                    Ok(HostAdmission::Admitted(handle, outcome, fresh_dram_inbound)) => {
                        (handle, outcome, fresh_dram_inbound)
                    }
                    Ok(HostAdmission::DeferredStoreInbound) => {
                        if !has_pool_plan && let Some((plan, plan_gen)) = cached_plan {
                            match source {
                                CandidateSource::Parked(index) => {
                                    self.insert_parked_admission_plan_at(index, plan, plan_gen);
                                }
                                CandidateSource::Pending { index, .. } => {
                                    self.insert_pending_admission_plan_at(index, plan, plan_gen);
                                }
                            }
                        }
                        match source {
                            CandidateSource::Parked(index) => {
                                self.parked[index].0.blocked = Some(AdmissionBlock::StoreInbound);
                            }
                            CandidateSource::Pending {
                                index, elig_pos, ..
                            } => {
                                self.pending[index].blocked = Some(AdmissionBlock::StoreInbound);
                                eligible_cache
                                    .tombstone(&mut self.admit_eligible_indices, elig_pos);
                                if fifo_scan_start == index {
                                    fifo_scan_start = index + 1;
                                }
                            }
                        }
                        continue;
                    }
                    Ok(HostAdmission::DeferredInFlightPrefix {
                        leader,
                        target_tokens,
                    }) => {
                        if !has_pool_plan && let Some((plan, plan_gen)) = cached_plan {
                            match source {
                                CandidateSource::Parked(index) => {
                                    self.insert_parked_admission_plan_at(index, plan, plan_gen);
                                }
                                CandidateSource::Pending { index, .. } => {
                                    self.insert_pending_admission_plan_at(index, plan, plan_gen);
                                }
                            }
                        }
                        match source {
                            CandidateSource::Parked(index) => {
                                self.parked[index].0.blocked =
                                    Some(AdmissionBlock::InFlightPrefix {
                                        leader,
                                        target_tokens,
                                    });
                            }
                            CandidateSource::Pending {
                                index, elig_pos, ..
                            } => {
                                self.pending[index].blocked =
                                    Some(AdmissionBlock::InFlightPrefix {
                                        leader,
                                        target_tokens,
                                    });
                                eligible_cache
                                    .tombstone(&mut self.admit_eligible_indices, elig_pos);
                                if fifo_scan_start == index {
                                    fifo_scan_start = index + 1;
                                }
                            }
                        }
                        continue;
                    }
                    // Pages are short: wait for running requests to finish or yield theirs.
                    Err(Error::Admission(AdmissionError::Capacity(_))) => {
                        if !has_pool_plan && let Some((plan, plan_gen)) = cached_plan {
                            // Preserve the exact `ready_generation` at which `plan.lookup`
                            // was computed: if `ensure_resources` evicted checkpoints
                            // before returning `Capacity`, `cache.ready_generation()` has
                            // already advanced past `plan_gen`, forcing a refresh next scan.
                            match source {
                                CandidateSource::Parked(index) => {
                                    self.insert_parked_admission_plan_at(index, plan, plan_gen);
                                }
                                CandidateSource::Pending { index, .. } => {
                                    self.insert_pending_admission_plan_at(index, plan, plan_gen);
                                }
                            }
                        }
                        let post_ready_gen = self.scheduler.cache().ready_generation();
                        let post_resources = (
                            self.scheduler.completed(),
                            self.scheduler.free_page_count(),
                            self.scheduler.free_snapshot_count(),
                            self.scheduler.free_slot_count(),
                        );
                        let state_unchanged =
                            post_ready_gen == ready_gen && post_resources == resources;
                        if !state_unchanged {
                            can_publish_cache = None;
                        }
                        match source {
                            CandidateSource::Parked(index) => {
                                self.parked[index].0.blocked =
                                    Some(AdmissionBlock::Capacity(resources));
                                if !state_unchanged {
                                    eligible_cache.invalidate();
                                    fifo_scan_start = 0;
                                }
                            }
                            CandidateSource::Pending {
                                index, elig_pos, ..
                            } => {
                                self.pending[index].blocked =
                                    Some(AdmissionBlock::Capacity(resources));
                                pending_has_capacity_block = true;
                                if state_unchanged {
                                    eligible_cache
                                        .tombstone(&mut self.admit_eligible_indices, elig_pos);
                                    eligible_cache.any_capacity_blocked = true;
                                    if fifo_scan_start == index {
                                        fifo_scan_start = index + 1;
                                    }
                                } else {
                                    eligible_cache.invalidate();
                                    fifo_scan_start = 0;
                                }
                            }
                        }
                        continue;
                    }
                    Err(error) => {
                        match source {
                            CandidateSource::Parked(index) => {
                                let (incoming, _parked) = self.parked.remove(index).unwrap();
                                let _ = self.parked_admission_plans.remove(&plan_key);
                                incoming.reject_admission(error);
                            }
                            CandidateSource::Pending { index, .. } => {
                                let incoming = self.pending.remove(index).unwrap();
                                self.remove_pending_admission_plan(&incoming);
                                incoming.reject_admission(error);
                                eligible_cache.invalidate();
                                fifo_scan_start = 0;
                            }
                        }
                        progress = true;
                        continue;
                    }
                };

                // Admission succeeded: now remove `incoming` from its queue and activate it.
                let (mut incoming, parked, position, bypassed_fifo) = match source {
                    CandidateSource::Parked(index) => {
                        let (incoming, parked) = self.parked.remove(index).unwrap();
                        (incoming, Some(parked), index, false)
                    }
                    CandidateSource::Pending {
                        index, bypassed, ..
                    } => {
                        let incoming = self.pending.remove(index).unwrap();
                        (incoming, None, index, bypassed)
                    }
                };
                eligible_cache.invalidate();
                can_publish_cache = None;
                fifo_scan_start = 0;
                if outcome.is_some() {
                    incoming.host_lookup_outcome = outcome;
                }
                if self.track_fresh_dram_inbound
                    && let Some(key) = fresh_dram_inbound
                    && !self.fresh_dram_inbound_keys.contains(&key)
                {
                    self.fresh_dram_inbound_keys.push(key);
                }
                let from_pending = parked.is_none();
                incoming.blocked = None;
                self.scheduler.set_arrival(
                    handle,
                    incoming.arrival_ns,
                    parked
                        .as_ref()
                        .and_then(|parked| parked.carried.last_output_ns),
                )?;
                let slot = handle.slot as usize;
                if let Err(error) = self
                    .scheduler
                    .set_prefill_spans(handle, &incoming.prompt.data.spans)
                {
                    self.scheduler.cancel(handle)?;
                    incoming.fail(error);
                    progress = true;
                    continue;
                }
                let consumed = self.scheduler.request(handle)?.consumed_tokens as usize;
                for image in incoming
                    .prompt
                    .conditioned_inputs
                    .iter()
                    .filter(|image| image.token_span.end <= consumed)
                {
                    image.release_decoded();
                }
                let selected_images: Vec<_> = incoming
                    .prompt
                    .conditioned_inputs
                    .iter()
                    .filter(|input| input.token_span.end > consumed)
                    .cloned()
                    .collect();
                let inputs = conditioned_inputs_from_images(&selected_images);
                if let Err(error) = self.scheduler.set_conditioned_inputs(handle, &inputs) {
                    self.scheduler.cancel(handle)?;
                    if matches!(error, Error::Admission(AdmissionError::Capacity(_))) {
                        incoming.blocked = Some(AdmissionBlock::Capacity(resources));
                        match parked {
                            Some(parked) => self.parked.insert(position, (incoming, parked)),
                            None => {
                                self.pending.insert(position, incoming);
                                pending_has_capacity_block = true;
                            }
                        }
                    } else {
                        incoming.fail(error);
                        progress = true;
                    }
                    continue;
                }
                let initial_prompt_tokens = parked
                    .as_ref()
                    .and_then(|parked| parked.carried.prompt_tokens)
                    .unwrap_or(incoming.prompt.tokens.len());
                let request_admission = match crate::model::Admission::from_continuation_with_mask(
                    self.config,
                    handle,
                    &incoming.prompt,
                    initial_prompt_tokens,
                    incoming.prompt.ignore_eos,
                    grammar_mask_active,
                    device_grammar_enabled,
                    incoming.one_shot_mask.clone(),
                ) {
                    Ok(admission) => admission,
                    Err(error) => {
                        self.scheduler.cancel(handle)?;
                        incoming.fail(error);
                        progress = true;
                        continue;
                    }
                };
                let parked = match parked {
                    Some(parked) => parked,
                    None => {
                        let stops = match super::stops::TokenStops::new(
                            incoming.prompt.stop_sequences.clone(),
                            self.config.contract.vocabulary,
                        ) {
                            Ok(stops) => stops,
                            Err(error) => {
                                self.scheduler.cancel(handle)?;
                                incoming.fail(error);
                                progress = true;
                                continue;
                            }
                        };
                        let text_stops = if incoming.prompt.stop_strings.is_empty() {
                            None
                        } else {
                            match super::stops::TextStops::new(
                                self.frontend,
                                incoming.prompt.stop_strings.clone(),
                            ) {
                                Ok(mut stops) => {
                                    if incoming.prompt.logprobs {
                                        stops.track(self.frontend);
                                    }
                                    Some(stops)
                                }
                                Err(error) => {
                                    self.scheduler.cancel(handle)?;
                                    incoming.fail(error);
                                    progress = true;
                                    continue;
                                }
                            }
                        };
                        let (reasoning, reasoning_config) = self.build_initial_reasoning(&incoming);
                        Parked {
                            stops,
                            text_stops,
                            last_token: None,
                            carried: Carried::default(),
                            checkpoint_accounting: Default::default(),
                            reasoning,
                            reasoning_config,
                            held_logprobs: VecDeque::new(),
                            downshift_readmitted: false,
                        }
                    }
                };
                let shadow_replica = incoming.shadow_replica;
                self.admissions[slot] = Some(request_admission);
                if !incoming.readmitted && !shadow_replica {
                    self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
                }
                if !pending_pool_answer {
                    incoming.clear_pool_lookup();
                }
                incoming.restore_wait = RestoreWait::default();
                incoming.notify_admission(Ok(()));
                self.active_downshift_readmitted[slot] = parked.downshift_readmitted;
                self.active_reasoning_config[slot] = parked.reasoning_config;
                self.active[slot] = Some(Active {
                    request: handle,
                    stops: parked.stops,
                    text_stops: parked.text_stops,
                    incoming,
                    last_token: parked.last_token,
                    next_image: 0,
                    selected_images,
                    prepared_image: None,
                    carried: parked.carried,
                    checkpoint_accounting: self.scheduler.request(handle)?.checkpoint_accounting(),
                    held_logprobs: parked.held_logprobs,
                    reasoning: parked.reasoning,
                    pending_grammar_park: None,
                });
                if admit_leader_slots_built
                    && !shadow_replica
                    && prefix_coalesce::slot_is_potential_leader(&self.scheduler, handle)
                {
                    let insert_pos = self.admit_leader_slots.partition_point(|&s| s < slot);
                    if self.admit_leader_slots.get(insert_pos) != Some(&slot) {
                        self.admit_leader_slots.insert(insert_pos, slot);
                    }
                }
                if from_pending {
                    if bypassed_fifo {
                        self.pending_admission_bypass_streak =
                            self.pending_admission_bypass_streak.saturating_add(1);
                    } else {
                        self.pending_admission_bypass_streak = 0;
                    }
                }
                progress = true;
            }
        }
        if self.pending.is_empty() {
            self.pending_admission_plans.clear();
            self.pending_invalid_plans.clear();
            self.pending_admission_bypass_streak = 0;
        }
        if self.parked.is_empty() {
            self.parked_admission_plans.clear();
        }
        if self.preparing_image.is_none() {
            if let Some(preparation) = &self.image_preparation {
                for offset in 0..self.active.len() {
                    let slot = (self.image_preparation_cursor + offset) % self.active.len();
                    let Some(active) = &self.active[slot] else {
                        continue;
                    };
                    if self.scheduler.request(active.request)?.phase == RequestPhase::Inbound {
                        continue;
                    }
                    if active.next_image
                        >= self
                            .scheduler
                            .request(active.request)?
                            .conditioned_input_end()
                    {
                        continue;
                    }
                    let Some(image) = active.selected_images.get(active.next_image) else {
                        continue;
                    };
                    let job = (
                        active.request,
                        image.clone(),
                        active.incoming.cancelled.clone(),
                    );
                    match preparation.sender.as_ref().unwrap().try_send(job) {
                        Ok(()) => {
                            self.preparing_image = Some(active.request);
                            self.image_preparation_cursor = (slot + 1) % self.active.len();
                            progress = true;
                            break;
                        }
                        Err(mpsc::TrySendError::Full(_)) => break,
                        Err(mpsc::TrySendError::Disconnected(_)) => {
                            return Err("image preparation worker disconnected".into());
                        }
                    }
                }
            }
        }
        Ok(std::ops::ControlFlow::Continue(progress))
    }

    fn active_count(&self) -> usize {
        self.active.iter().filter(|slot| slot.is_some()).count()
    }

    fn owned_active_count(&self) -> usize {
        self.active
            .iter()
            .filter(|slot| slot.as_ref().is_some_and(|a| !a.incoming.shadow_replica))
            .count()
    }

    fn owned_active_phase_counts(&self) -> (usize, usize) {
        let (mut decode, mut prefill) = (0, 0);
        for active in self.active.iter().flatten() {
            if active.incoming.shadow_replica {
                continue;
            }
            if let Ok(live) = self.scheduler.request(active.request) {
                if live.is_decode_phase() {
                    decode += 1;
                } else if live.is_prefill_phase() {
                    prefill += 1;
                }
            }
        }
        (decode, prefill)
    }

    fn owned_pending_count(&self) -> usize {
        self.pending
            .iter()
            .filter(|inc| !inc.shadow_replica)
            .count()
    }

    fn narrow_cancel_masks(&self) -> crate::execution::dp_ep::NarrowCancelMasks {
        use crate::execution::dp_ep::NarrowCancelMasks;
        let mut active = Vec::new();
        for (slot, entry) in self.active.iter().enumerate() {
            if entry
                .as_ref()
                .is_some_and(|a| a.incoming.cancelled.load(Ordering::Acquire))
            {
                NarrowCancelMasks::set_word_bit(&mut active, slot);
            }
        }
        let mut parked = Vec::new();
        for (idx, (inc, _)) in self.parked.iter().enumerate() {
            if inc.cancelled.load(Ordering::Acquire) {
                NarrowCancelMasks::set_word_bit(&mut parked, idx);
            }
        }
        let mut pending = Vec::new();
        for (idx, inc) in self.pending.iter().enumerate() {
            if inc.cancelled.load(Ordering::Acquire) {
                NarrowCancelMasks::set_word_bit(&mut pending, idx);
            }
        }
        NarrowCancelMasks {
            active,
            parked,
            pending,
        }
    }

    /// Computes a deterministic order-sensitive FNV-1a digest across active Narrow slot
    /// identities, lifecycle phases, and token positions followed by `parked` and `pending` FIFO
    /// queues so cross-rank queue permutations fail closed at the cycle barrier.
    fn narrow_queue_fingerprint(&self) -> Result<u64> {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mix_bytes = |hash: &mut u64, bytes: &[u8]| {
            for &byte in bytes {
                *hash ^= u64::from(byte);
                *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let mix_incoming = |hash: &mut u64, inc: &Incoming| {
            mix_bytes(hash, &inc.narrow_request_id.to_le_bytes());
            mix_bytes(hash, &(inc.prompt.tokens.len() as u64).to_le_bytes());
            mix_bytes(hash, &inc.prompt.max_new_tokens.to_le_bytes());
            mix_bytes(hash, &inc.prompt.sampling.seed.to_le_bytes());
            mix_bytes(
                hash,
                &inc.prompt.tokens.first().copied().unwrap_or(0).to_le_bytes(),
            );
            mix_bytes(
                hash,
                &inc.prompt.tokens.last().copied().unwrap_or(0).to_le_bytes(),
            );
        };
        for (slot, entry) in self.active.iter().enumerate() {
            let Some(active) = entry.as_ref() else {
                continue;
            };
            let live = self.scheduler.request(active.request)?;
            let phase_tag: u8 = match live.phase {
                RequestPhase::Initialize => 1,
                RequestPhase::Restore => 2,
                RequestPhase::Vision => 3,
                RequestPhase::Prefill => 4,
                RequestPhase::Resume => 5,
                RequestPhase::Decode => 6,
                RequestPhase::Snapshot => 7,
                RequestPhase::Finishing => 8,
                RequestPhase::Inbound => 9,
            };
            mix_bytes(&mut hash, &[0x01, phase_tag]);
            mix_bytes(&mut hash, &(slot as u64).to_le_bytes());
            mix_incoming(&mut hash, &active.incoming);
            mix_bytes(&mut hash, &live.consumed_tokens.to_le_bytes());
            mix_bytes(&mut hash, &live.scheduled_consumed().to_le_bytes());
            mix_bytes(
                &mut hash,
                &[
                    u8::from(live.preempted()),
                    u8::from(live.paused_for_park()),
                    u8::from(active.pending_grammar_park.is_some()),
                ],
            );
        }
        for (incoming, _) in &self.parked {
            mix_bytes(&mut hash, &[0x02]);
            mix_incoming(&mut hash, incoming);
        }
        for incoming in &self.pending {
            mix_bytes(&mut hash, &[0x03]);
            mix_incoming(&mut hash, incoming);
        }
        Ok(hash)
    }

    /// Collects surviving owned (`!shadow_replica`) active Narrow requests that still carry
    /// uncached prompt tokens needing prefill.
    ///
    /// Uses the already-captured `cancels` mask so cancelled requests are excluded atomically
    /// with `NarrowSurvivingCounts`, excludes live-downshift continuations
    /// (`active_downshift_readmitted`) while keeping pre-existing Narrow readmissions
    /// (preemption recovery, grammar-park, prefix-coalescing), and inspects only admitted
    /// active slots whose `consumed_tokens` already reflects exact cross-rank prefix-cache
    /// consensus.
    fn narrow_owned_prefill_work(
        &self,
        cancels: &crate::execution::dp_ep::NarrowCancelMasks,
    ) -> Result<Vec<crate::execution::dp_ep::NarrowOwnedPrefillWork>> {
        use crate::execution::dp_ep::{NarrowCancelMasks, NarrowOwnedPrefillWork};
        let chunk_tokens = self.config.limits.prefill_chunk_size.max(1);
        let mut work = Vec::new();
        for (slot, entry) in self.active.iter().enumerate() {
            let Some(active) = entry.as_ref() else {
                continue;
            };
            if active.incoming.shadow_replica
                || self.active_downshift_readmitted[slot]
                || NarrowCancelMasks::has_word_bit(&cancels.active, slot)
            {
                continue;
            }
            let live = self.scheduler.request(active.request)?;
            if live.preempted()
                || live.paused_for_park()
                || !matches!(
                    live.phase,
                    RequestPhase::Initialize
                        | RequestPhase::Restore
                        | RequestPhase::Inbound
                        | RequestPhase::Prefill
                )
            {
                continue;
            }
            let prompt = &active.incoming.prompt.tokens;
            let consumed = (live.consumed_tokens as usize).min(prompt.len());
            let uncached_tokens = live.prompt_tokens.saturating_sub(consumed);
            if uncached_tokens == 0 {
                continue;
            }
            // Hash the leading chunk from the stable admission-time cached prefix
            // (`live.reused_prompt_tokens()`), not advancing `live.consumed_tokens`, so a
            // shared-prefix cold stampede keeps one deduplicated `prefix_hash`
            // while its leading request prefills chunks toward a shared checkpoint.
            let prefix_start = (live.reused_prompt_tokens() as usize).min(prompt.len());
            let end = prompt.len().min(prefix_start.saturating_add(chunk_tokens));
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for byte in (prefix_start as u64).to_le_bytes() {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            for &token in &prompt[prefix_start..end] {
                for byte in token.to_le_bytes() {
                    hash ^= u64::from(byte);
                    hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            work.push(NarrowOwnedPrefillWork {
                prefix_hash: hash,
                uncached_tokens,
            });
        }
        Ok(work)
    }

    fn cancel_narrow_queues(
        &mut self,
        cancels: crate::execution::dp_ep::NarrowCancelMasks,
    ) -> Result<bool> {
        use crate::execution::dp_ep::NarrowCancelMasks;
        let mut cancelled_any = false;
        for slot in 0..self.active.len() {
            if !NarrowCancelMasks::has_word_bit(&cancels.active, slot) {
                continue;
            }
            if let Some(active) = self.clear_active_slot(slot) {
                let live = self.scheduler.request(active.request)?;
                let generated = active
                    .pending_grammar_park
                    .as_ref()
                    .map_or(live.generated_tokens, |park| park.emitted);
                active.incoming.finish_cancelled(Carried {
                    prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(live.prompt_tokens)),
                    generated_tokens: active.carried.generated_tokens + generated,
                    reused_prompt_tokens: Some(
                        active
                            .carried
                            .reused_prompt_tokens
                            .unwrap_or(live.reused_prompt_tokens()),
                    ),
                    ..active.carried
                });
                self.scheduler.cancel(active.request)?;
                cancelled_any = true;
            }
        }
        if !cancels.parked.is_empty() {
            let mut idx = 0usize;
            let old = std::mem::take(&mut self.parked);
            for (incoming, parked) in old {
                if NarrowCancelMasks::has_word_bit(&cancels.parked, idx) {
                    incoming.finish_cancelled(parked.carried);
                    cancelled_any = true;
                } else {
                    self.parked.push_back((incoming, parked));
                }
                idx += 1;
            }
        }
        if !cancels.pending.is_empty() {
            let mut idx = 0usize;
            let old = std::mem::take(&mut self.pending);
            for incoming in old {
                if NarrowCancelMasks::has_word_bit(&cancels.pending, idx) {
                    self.remove_pending_admission_plan(&incoming);
                    incoming.record_cancelled();
                    cancelled_any = true;
                } else {
                    self.pending.push_back(incoming);
                }
                idx += 1;
            }
            if self.pending.is_empty() {
                self.pending_admission_plans.clear();
                self.pending_admission_bypass_streak = 0;
            }
        }
        Ok(cancelled_any)
    }

    /// Zero-copy Narrow -> Wide handoff helper: drops non-owned shadow-replica slots
    /// silently without touching HTTP channels or published shared prefix snapshots, and
    /// re-queues any surviving owned active Narrow request that has emitted zero tokens when
    /// this rank's local prefix cache holds a strictly deeper ready checkpoint than its
    /// current Narrow-agreed `consumed_tokens`.
    fn drop_shadow_replica_slots(&mut self) -> Result<()> {
        for slot in 0..self.active.len() {
            if self.active[slot]
                .as_ref()
                .is_some_and(|a| a.incoming.shadow_replica)
            {
                let active = self.clear_active_slot(slot).unwrap();
                self.scheduler.cancel(active.request)?;
            }
        }
        self.parked.retain(|(incoming, _)| !incoming.shadow_replica);
        self.pending.retain(|incoming| !incoming.shadow_replica);
        self.reap_pending_admission_plans_to_queue();
        for (incoming, _) in &mut self.parked {
            incoming.blocked = None;
        }
        for incoming in &mut self.pending {
            incoming.blocked = None;
        }

        let speculative = !self.config.speculative_widths.is_empty();
        let mut recovered = Vec::new();
        for slot in 0..self.active.len() {
            let (handle, consumed_tokens, checkpoint_accounting, spec, core_parameters) = {
                let Some(active) = self.active[slot].as_ref() else {
                    continue;
                };
                let live = self.scheduler.request(active.request)?;
                let recoverable = !active.incoming.shadow_replica
                    && active.carried.generated_tokens == 0
                    && active.carried.prompt_tokens.is_none()
                    && active.carried.reused_prompt_tokens.is_none()
                    && active.last_token.is_none()
                    && active.pending_grammar_park.is_none()
                    && active.incoming.prompt_scored == 0
                    && active.incoming.prompt.conditioned_inputs.is_empty()
                    && live.generated_tokens == 0
                    && live.last_use() <= self.scheduler.completed()
                    && matches!(
                        live.phase,
                        RequestPhase::Initialize | RequestPhase::Restore | RequestPhase::Prefill
                    )
                    && live.consumed_tokens < active.incoming.prompt.tokens.len() as u64;
                if !recoverable {
                    continue;
                }
                (
                    active.request,
                    live.consumed_tokens,
                    live.checkpoint_accounting(),
                    active.incoming.spec(speculative),
                    active.incoming.prompt.core_parameters.clone(),
                )
            };
            let deeper_local_hit = self
                .scheduler
                .plan_admission_with_core_parameters(&spec, &core_parameters)
                .ok()
                .is_some_and(|plan| plan.resident_tokens() > consumed_tokens);
            if !deeper_local_hit {
                continue;
            }
            let (mut active, reasoning_config) = self
                .take_active_slot_with_reasoning_config(slot)
                .unwrap();
            self.scheduler.cancel(handle)?;
            active.incoming.readmitted = true;
            active.incoming.blocked = None;
            active.incoming.clear_pool_lookup();
            active.incoming.restore_wait = RestoreWait::default();
            let parked = Parked {
                last_token: active.last_token,
                stops: active.stops,
                text_stops: active.text_stops,
                carried: active.carried,
                checkpoint_accounting,
                held_logprobs: active.held_logprobs,
                reasoning: active.reasoning,
                reasoning_config,
                downshift_readmitted: false,
            };
            recovered.push((active.incoming, parked));
        }
        for item in recovered.into_iter().rev() {
            self.parked.push_front(item);
        }

        // If multiple cold owned requests entered during Narrow mode before escalation to Wide
        // and have not yet executed a single prefill chunk, coalesce duplicates behind their
        // rank's active shared-prefix leader so only one leader prefills the shared prefix.
        // Iterating slots in reverse keeps lower-slot FIFO leaders active while still letting
        // any unstarted slot coalesce behind a higher slot that already started prefilling.
        let mut coalesced = Vec::new();
        for slot in (0..self.active.len()).rev() {
            let candidate = {
                let Some(active) = self.active[slot].as_ref() else {
                    continue;
                };
                let live = self.scheduler.request(active.request)?;
                let unstarted = !active.incoming.shadow_replica
                    && active.carried.generated_tokens == 0
                    && active.carried.prompt_tokens.is_none()
                    && active.carried.reused_prompt_tokens.is_none()
                    && active.last_token.is_none()
                    && active.pending_grammar_park.is_none()
                    && active.incoming.prompt_scored == 0
                    && live.generated_tokens == 0
                    && live.consumed_tokens == 0
                    && live.last_use() <= self.scheduler.completed()
                    && matches!(live.phase, RequestPhase::Initialize | RequestPhase::Prefill);
                if !unstarted {
                    continue;
                }
                prefix_coalesce::find_leader(
                    &self.active,
                    &self.scheduler,
                    self.config.contract.cache.page_tokens,
                    &active.incoming.prompt,
                    0,
                    Some(slot),
                )
                .map(|(leader, target_tokens)| {
                    (
                        active.request,
                        live.checkpoint_accounting(),
                        leader,
                        target_tokens,
                    )
                })
            };
            let Some((handle, checkpoint_accounting, leader, target_tokens)) = candidate else {
                continue;
            };
            let (mut active, reasoning_config) = self
                .take_active_slot_with_reasoning_config(slot)
                .unwrap();
            self.scheduler.cancel(handle)?;
            active.incoming.readmitted = true;
            active.incoming.blocked = Some(AdmissionBlock::InFlightPrefix {
                leader,
                target_tokens,
            });
            active.incoming.clear_pool_lookup();
            active.incoming.restore_wait = RestoreWait::default();
            let parked = Parked {
                last_token: active.last_token,
                stops: active.stops,
                text_stops: active.text_stops,
                carried: active.carried,
                checkpoint_accounting,
                held_logprobs: active.held_logprobs,
                reasoning: active.reasoning,
                reasoning_config,
                downshift_readmitted: false,
            };
            coalesced.push((active.incoming, parked));
        }
        for item in coalesced {
            self.parked.push_front(item);
        }
        Ok(())
    }

    /// Returns `true` when `self.parked` is non-empty or `self.pending` contains any request
    /// deferred for capacity rather than waiting on an in-flight Narrow prefix leader.
    fn has_narrow_capacity_deferred(&self) -> bool {
        !self.parked.is_empty()
            || self
                .pending
                .iter()
                .any(|incoming| !matches!(incoming.blocked, Some(AdmissionBlock::InFlightPrefix { .. })))
    }

    /// Returns `true` when `self.parked` is empty and at least one prefix-coalesced pending
    /// Narrow request ahead of any capacity-deferred item has an unblocked leader.
    ///
    /// Called after `drain_narrow_local_snapshots_and_publish`, so active slot phases and
    /// `consumed_tokens` are lockstep-identical across all ranks and this check returns the
    /// same boolean unanimously without a barrier.
    fn has_unblocked_narrow_prefix_waiter(&self) -> bool {
        if !self.parked.is_empty() {
            return false;
        }
        for incoming in &self.pending {
            let Some(AdmissionBlock::InFlightPrefix {
                leader,
                target_tokens,
            }) = incoming.blocked
            else {
                // A capacity-deferred request sits ahead of any remaining prefix waiters;
                // wait for slot/snapshot progress instead of spinning RetryDeferred.
                return false;
            };
            if !prefix_coalesce::leader_pending(&self.scheduler, leader, target_tokens) {
                return true;
            }
        }
        false
    }

    /// Runs one bounded FIFO retry pass over `self.parked` and, once `self.parked` drains,
    /// over `self.pending`. Stops at the first `CapacityDeferred` entry without spinning so
    /// active requests can step and free KV pages, skips still-blocked in-flight prefix
    /// waiters without head-of-line blocking unrelated prompts, or immediately returns
    /// [`NarrowRetryOutcome::EscalateToWide`] when a fresh pending request matches a
    /// Wide-warmed per-rank checkpoint (leaving that request at the front of `self.pending`).
    /// If a single request hits capacity while zero requests are active on the fleet, rejects
    /// it explicitly instead of stalling forever.
    fn retry_narrow_deferred_once(
        &mut self,
        rank: usize,
        coordinator: &crate::execution::dp_ep::DpEpCoordinator,
        fleet_metrics: &dp_ep_runtime::DpEpFleetMetrics,
        dual: &dp_ep_runtime::DualModeIngress,
    ) -> Result<NarrowRetryOutcome> {
        let mut hit_capacity = false;
        let mut has_blocked_prefix = false;
        let parked_len = self.parked.len();
        for _ in 0..parked_len {
            let Some((incoming, parked)) = self.parked.pop_front() else {
                break;
            };
            match self.admit_narrow_item(rank, incoming, Some(parked), coordinator, Some(dual))? {
                NarrowAdmitOutcome::Admitted { owned_cache_delta } => {
                    fleet_metrics.record_owned_cache(owned_cache_delta);
                }
                NarrowAdmitOutcome::Rejected => {}
                NarrowAdmitOutcome::PrefixDeferred => {
                    has_blocked_prefix = true;
                }
                NarrowAdmitOutcome::EscalateToWide { deepest_ranks } => {
                    return Ok(NarrowRetryOutcome::EscalateToWide { deepest_ranks });
                }
                NarrowAdmitOutcome::CapacityDeferred => {
                    if self.active_count() == 0
                        && let Some((inc, _)) = self.parked.pop_front()
                    {
                        inc.reject_admission(Error::admission(
                            AdmissionError::Capacity,
                            "request exceeds per-rank KV cache capacity when fleet is idle",
                        ));
                    } else {
                        hit_capacity = true;
                        break;
                    }
                }
            }
        }
        if !hit_capacity && self.parked.is_empty() {
            let pending_len = self.pending.len();
            for _ in 0..pending_len {
                let Some(mut incoming) = self.pending.pop_front() else {
                    break;
                };
                self.remove_pending_admission_plan(&incoming);
                if let Some(AdmissionBlock::InFlightPrefix {
                    leader,
                    target_tokens,
                }) = incoming.blocked
                    && prefix_coalesce::leader_pending(&self.scheduler, leader, target_tokens)
                {
                    self.pending.push_back(incoming);
                    has_blocked_prefix = true;
                    continue;
                }
                incoming.blocked = None;
                match self.admit_narrow_item(rank, incoming, None, coordinator, Some(dual))? {
                    NarrowAdmitOutcome::Admitted { owned_cache_delta } => {
                        fleet_metrics.record_owned_cache(owned_cache_delta);
                    }
                    NarrowAdmitOutcome::Rejected => {}
                    NarrowAdmitOutcome::PrefixDeferred => {
                        has_blocked_prefix = true;
                    }
                    NarrowAdmitOutcome::EscalateToWide { deepest_ranks } => {
                        return Ok(NarrowRetryOutcome::EscalateToWide { deepest_ranks });
                    }
                    NarrowAdmitOutcome::CapacityDeferred => {
                        if self.active_count() == 0
                            && let Some(inc) = self.pending.pop_front()
                        {
                            self.remove_pending_admission_plan(&inc);
                            inc.reject_admission(Error::admission(
                                AdmissionError::Capacity,
                                "request exceeds per-rank KV cache capacity when fleet is idle",
                            ));
                        } else {
                            hit_capacity = true;
                            break;
                        }
                    }
                }
            }
        }
        Ok(NarrowRetryOutcome::Completed {
            hit_capacity,
            has_blocked_prefix,
        })
    }

    /// Lockstep Narrow-mode admission with unanimous cross-rank prefix-cache consensus.
    ///
    /// Every rank runs `plan_admission_with_core_parameters` independently and exchanges its
    /// `Result<Option<u64>, Error>` across `agree_narrow_prefix`. Non-capacity rejections
    /// propagate to the owner rank so no request is silently dropped; `Capacity` defers
    /// unanimously on every rank; `Restore` runs only when all `W` ranks match an identical
    /// nonzero consumed prefix length in Stage 1 and preserve the identical committed
    /// `(slot, phase, consumed_tokens)` tuple in Stage 2 (`agree_narrow_commit`). If a subset of
    /// ranks falls back to cold `Initialize` during Stage 2 reservation (for example, under
    /// asymmetric snapshot-page aliasing), every rank cancels its tentative handle and retries
    /// admission cold (`Lookup::default()`) together.
    fn admit_narrow_item(
        &mut self,
        rank: usize,
        mut incoming: Incoming,
        parked: Option<Parked<'a>>,
        coordinator: &crate::execution::dp_ep::DpEpCoordinator,
        dual: Option<&dp_ep_runtime::DualModeIngress>,
    ) -> Result<NarrowAdmitOutcome> {
        use crate::execution::dp_ep::{
            NarrowCommitConsensus, NarrowCommittedAdmission, NarrowPrefixConsensus,
        };
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let mut stats_before = self.scheduler.stats();
        let speculative = !self.config.speculative_widths.is_empty();
        let spec = incoming.spec(speculative);
        let unmasked_reasoning = incoming.speculative_grammar_reasoning();
        let grammar_mask_active = incoming.prompt.grammar.is_some() && !unmasked_reasoning;
        let device_grammar_enabled =
            incoming.prompt.grammar.is_some() && (!unmasked_reasoning || !speculative);
        let plan_result = if incoming.prompt.prompt_logprobs {
            Err(Error::admission(
                AdmissionError::Feature,
                "prompt logprobs are not supported with data-parallel expert-parallel serving",
            ))
        } else if incoming.prompt.logprobs && self.config.max_top_logprobs == 0 {
            Err(Error::admission(
                AdmissionError::Invalid,
                "logprobs are not available in this model core",
            ))
        } else {
            self.scheduler
                .plan_admission_with_core_parameters(&spec, &incoming.prompt.core_parameters)
        };
        let local_proposal = match &plan_result {
            Ok(plan) => self.scheduler.matching_prefix_lengths_for_plan(plan),
            Err(error) => Err(error.clone()),
        };
        let (common_prefix, deepest_prefix, deepest_ranks) =
            match coordinator.agree_narrow_prefix(rank, local_proposal)? {
                NarrowPrefixConsensus::Admit {
                    common_prefix,
                    deepest_prefix,
                    deepest_ranks,
                } => (common_prefix, deepest_prefix, deepest_ranks),
                NarrowPrefixConsensus::Rejected(error) => {
                    incoming.reject_admission(error);
                    return Ok(NarrowAdmitOutcome::Rejected);
                }
                NarrowPrefixConsensus::CapacityDeferred => {
                    match parked {
                        Some(parked) => self.parked.push_front((incoming, parked)),
                        None => self.pending.push_front(incoming),
                    }
                    return Ok(NarrowAdmitOutcome::CapacityDeferred);
                }
            };
        if parked.is_none()
            && !deepest_ranks.is_empty()
            && crate::execution::dp_ep::should_escalate_narrow_prefix(
                common_prefix,
                deepest_prefix,
                self.config.contract.cache.page_tokens as u64,
                self.config.limits.prefill_chunk_size as u64,
            )
        {
            self.pending.push_front(incoming);
            return Ok(NarrowAdmitOutcome::EscalateToWide { deepest_ranks });
        }
        if parked.is_none()
            && let Some((leader, target_tokens)) = prefix_coalesce::find_narrow_leader(
                &self.active,
                &self.scheduler,
                self.config.contract.cache.page_tokens,
                self.config.limits.snapshots,
                &incoming.prompt,
                common_prefix.unwrap_or(0) as usize,
            )
        {
            incoming.blocked = Some(AdmissionBlock::InFlightPrefix {
                leader,
                target_tokens,
            });
            self.pending.push_back(incoming);
            return Ok(NarrowAdmitOutcome::PrefixDeferred);
        }
        let mut plan = plan_result.expect("Admit consensus guarantees local plan succeeded");
        if let Some(target_prefix) = common_prefix {
            if plan.resident_tokens() != target_prefix
                && let Err(err) = self
                    .scheduler
                    .retarget_admission_plan_prefix(&mut plan, target_prefix)
            {
                coordinator.abort(err.clone());
                return Err(err);
            }
        } else {
            plan.clear_lookup();
        }
        let use_prefix = common_prefix.is_some() && plan.has_prefix_hit();
        let mut host_hit: Option<flare_selene::HostHit> = None;
        if let Some(dual) = dual
            && dual.shared_host_store()
            && dual.narrow_cycle_store_nonempty()
            && incoming.prompt.conditioned_inputs.is_empty()
            && plan.resident_tokens() < plan.history().token_count()
        {
            let rank0_hit = if rank == 0 && incoming.host_lookup && self.store.is_some() {
                let store = self.store.as_mut().unwrap();
                let mut before = u64::MAX;
                let mut selected = None;
                let mut cost_samples = Vec::new();
                while let Some(hit) =
                    store.lookup(plan.history(), plan.resident_tokens(), before)
                {
                    let missing_tokens = hit.consumed_tokens.saturating_sub(plan.resident_tokens());
                    let prefill_saved_seconds = estimated_prefill_saved_seconds(
                        &self.scheduler,
                        &spec,
                        &incoming.prompt.data.spans,
                        &[],
                        plan.resident_tokens(),
                        hit.consumed_tokens,
                        self.prefill_rate,
                    );
                    let source = row_restore_source(&hit);
                    let transfer_seconds = if hit.pages == 0 {
                        hit.estimated_seconds
                            .max(self.row_restore_latency.estimate_seconds(source))
                    } else {
                        hit.estimated_seconds
                    };
                    cost_samples.push((missing_tokens, transfer_seconds, prefill_saved_seconds));
                    if flare_selene::worth_restore(transfer_seconds, prefill_saved_seconds) {
                        if self.scheduler.has_inbound_ticket(&hit.key)
                            || store.can_fetch_ranks(&hit, dual.world_size())
                        {
                            selected = Some(hit);
                        }
                        break;
                    }
                    before = hit.consumed_tokens;
                }
                for &(missing, transfer, saved) in &cost_samples {
                    self.metrics.host_lookup_cost(missing, transfer, saved);
                }
                self.scheduler.record_host_lookup();
                selected
            } else {
                None
            };
            host_hit = dual.agree_narrow_host_hit(rank, coordinator, rank0_hit)?;
        }
        let expected_prefix = host_hit
            .as_ref()
            .map_or(plan.resident_tokens(), |hit| hit.consumed_tokens);
        let mut cold_retry = if use_prefix || host_hit.is_some() {
            let mut cold_plan = plan.clone();
            cold_plan.clear_lookup();
            Some((spec.clone(), cold_plan))
        } else {
            plan.clear_lookup();
            None
        };
        let checkpoint_accounting = parked
            .as_ref()
            .map(|parked| parked.checkpoint_accounting.clone());
        let describe_commit = |scheduler: &RequestScheduler,
                               admitted: &Result<crate::scheduler::Admitted>|
         -> std::result::Result<NarrowCommittedAdmission, Error> {
            match admitted {
                Ok(admitted) => {
                    let live = scheduler.request(admitted.handle)?;
                    let is_restore = match live.phase {
                        RequestPhase::Restore | RequestPhase::Inbound => true,
                        RequestPhase::Initialize => false,
                        other => {
                            return Err(Error::execution(
                                ExecutionError::State,
                                format!(
                                    "unexpected narrow admission phase {other:?} on slot {}",
                                    admitted.handle.slot
                                ),
                            ));
                        }
                    };
                    Ok(NarrowCommittedAdmission {
                        slot: admitted.handle.slot,
                        is_restore,
                        consumed_tokens: live.consumed_tokens,
                    })
                }
                Err(error) => Err(error.clone()),
            }
        };
        let rollback_tentative = |scheduler: &mut RequestScheduler,
                                  admitted: &mut Result<crate::scheduler::Admitted>| {
            if let Ok(adm) = admitted {
                if let Some(ticket) = adm.ticket.take() {
                    let _ = scheduler.finish_inbound(ticket.key, false);
                } else {
                    let _ = scheduler.cancel(adm.handle);
                }
            }
        };
        let abort_state = |scheduler: &mut RequestScheduler,
                           mut admitted: Result<crate::scheduler::Admitted>,
                           msg: String|
         -> Error {
            rollback_tentative(scheduler, &mut admitted);
            let err = Error::execution(ExecutionError::State, msg);
            coordinator.abort(err.clone());
            err
        };
        let inbound_req = host_hit
            .as_ref()
            .map(|hit| crate::scheduler::InboundRequest {
                key: hit.key,
                consumed_tokens: hit.consumed_tokens,
                pages: hit.pages,
            });
        let mut admitted = self.scheduler.admit_planned_with_checkpoint_accounting(
            spec,
            plan,
            inbound_req,
            checkpoint_accounting.clone(),
        );
        let mut retried_cold = false;
        let (handle, mut inbound_ticket) = loop {
            let local_commit = describe_commit(&self.scheduler, &admitted);
            match coordinator.agree_narrow_commit(rank, local_commit)? {
                NarrowCommitConsensus::Committed(committed) => {
                    let restore_allowed = (use_prefix || host_hit.is_some()) && !retried_cold;
                    let valid = if committed.is_restore {
                        restore_allowed && committed.consumed_tokens == expected_prefix
                    } else {
                        committed.consumed_tokens == 0
                    };
                    if !valid {
                        return Err(abort_state(
                            &mut self.scheduler,
                            admitted,
                            format!(
                                "narrow admission committed unexpected prefix state (is_restore={}, consumed_tokens={}, restore_allowed={restore_allowed}, expected_prefix={expected_prefix})",
                                committed.is_restore, committed.consumed_tokens
                            ),
                        ));
                    }
                    let committed_adm = admitted.expect("Committed consensus guarantees handle");
                    break (committed_adm.handle, committed_adm.ticket);
                }
                NarrowCommitConsensus::RetryCold => {
                    rollback_tentative(&mut self.scheduler, &mut admitted);
                    host_hit = None;
                    let Some((cold_spec, cold_plan)) = cold_retry.take() else {
                        let err = Error::execution(
                            ExecutionError::State,
                            "DP-EP narrow cold admission phase or prefix length diverged across ranks",
                        );
                        coordinator.abort(err.clone());
                        return Err(err);
                    };
                    // Reset baseline so owned cache telemetry counts the committed cold admission
                    // rather than the cancelled tentative prefix restore.
                    stats_before = self.scheduler.stats();
                    retried_cold = true;
                    admitted = self.scheduler.admit_planned_with_checkpoint_accounting(
                        cold_spec,
                        cold_plan,
                        None,
                        checkpoint_accounting.clone(),
                    );
                }
                NarrowCommitConsensus::Rejected(error) => {
                    rollback_tentative(&mut self.scheduler, &mut admitted);
                    incoming.reject_admission(error);
                    return Ok(NarrowAdmitOutcome::Rejected);
                }
                NarrowCommitConsensus::CapacityDeferred => {
                    rollback_tentative(&mut self.scheduler, &mut admitted);
                    match parked {
                        Some(parked) => self.parked.push_front((incoming, parked)),
                        None => self.pending.push_front(incoming),
                    }
                    return Ok(NarrowAdmitOutcome::CapacityDeferred);
                }
                NarrowCommitConsensus::Diverged(msg) => {
                    return Err(abort_state(&mut self.scheduler, admitted, msg));
                }
            }
        };
        incoming.blocked = None;
        let setup: Result<(
            Vec<crate::frontend::images::PreparedImageInput>,
            crate::model::Admission,
            Parked<'a>,
        )> = (|| {
            self.scheduler.set_arrival(
                handle,
                incoming.arrival_ns,
                parked
                    .as_ref()
                    .and_then(|parked| parked.carried.last_output_ns),
            )?;
            self.scheduler
                .set_prefill_spans(handle, &incoming.prompt.data.spans)?;
            let consumed = self.scheduler.request(handle)?.consumed_tokens as usize;
            for image in incoming
                .prompt
                .conditioned_inputs
                .iter()
                .filter(|image| image.token_span.end <= consumed)
            {
                image.release_decoded();
            }
            let selected_images: Vec<_> = incoming
                .prompt
                .conditioned_inputs
                .iter()
                .filter(|input| input.token_span.end > consumed)
                .cloned()
                .collect();
            let inputs = conditioned_inputs_from_images(&selected_images);
            self.scheduler.set_conditioned_inputs(handle, &inputs)?;
            let initial_prompt_tokens = parked
                .as_ref()
                .and_then(|parked| parked.carried.prompt_tokens)
                .unwrap_or(incoming.prompt.tokens.len());
            let request_admission = crate::model::Admission::from_continuation_with_mask(
                self.config,
                handle,
                &incoming.prompt,
                initial_prompt_tokens,
                incoming.prompt.ignore_eos,
                grammar_mask_active,
                device_grammar_enabled,
                incoming.one_shot_mask.clone(),
            )?;
            let parked = match parked {
                Some(parked) => parked,
                None => {
                    let stops = super::stops::TokenStops::new(
                        incoming.prompt.stop_sequences.clone(),
                        self.config.contract.vocabulary,
                    )?;
                    let text_stops = if incoming.prompt.stop_strings.is_empty() {
                        None
                    } else {
                        let mut stops = super::stops::TextStops::new(
                            self.frontend,
                            incoming.prompt.stop_strings.clone(),
                        )?;
                        if incoming.prompt.logprobs {
                            stops.track(self.frontend);
                        }
                        Some(stops)
                    };
                    let (reasoning, reasoning_config) = self.build_initial_reasoning(&incoming);
                    Parked {
                        stops,
                        text_stops,
                        last_token: None,
                        carried: Carried::default(),
                        checkpoint_accounting: Default::default(),
                        reasoning,
                        reasoning_config,
                        held_logprobs: VecDeque::new(),
                        downshift_readmitted: false,
                    }
                }
            };
            Ok((selected_images, request_admission, parked))
        })();
        let local_setup = match &setup {
            Ok(_) => Ok(Vec::new()),
            Err(error) => Err(error.clone()),
        };
        match coordinator.agree_narrow_prefix(rank, local_setup)? {
            NarrowPrefixConsensus::Admit { .. } => {}
            NarrowPrefixConsensus::Rejected(error) => {
                if let Some(ticket) = inbound_ticket.take() {
                    let _ = self.scheduler.finish_inbound(ticket.key, false);
                } else {
                    self.scheduler.cancel(handle)?;
                }
                incoming.fail(error);
                return Ok(NarrowAdmitOutcome::Rejected);
            }
            NarrowPrefixConsensus::CapacityDeferred => {
                if let Some(ticket) = inbound_ticket.take() {
                    let _ = self.scheduler.finish_inbound(ticket.key, false);
                } else {
                    self.scheduler.cancel(handle)?;
                }
                incoming.fail(Error::admission(
                    AdmissionError::Capacity,
                    "narrow admission setup failed due to capacity",
                ));
                return Ok(NarrowAdmitOutcome::Rejected);
            }
        }
        let (selected_images, request_admission, parked) =
            setup.expect("Admit consensus guarantees setup succeeded");
        let slot = handle.slot as usize;
        self.admissions[slot] = Some(request_admission);
        let stats_after = self.scheduler.stats();
        let owned_cache_delta = if !incoming.shadow_replica {
            if !incoming.readmitted {
                self.metrics.admitted.fetch_add(1, Ordering::Relaxed);
            }
            (
                stats_after
                    .cache_lookups
                    .saturating_sub(stats_before.cache_lookups),
                stats_after
                    .cache_hits
                    .saturating_sub(stats_before.cache_hits),
                stats_after
                    .reused_tokens
                    .saturating_sub(stats_before.reused_tokens),
            )
        } else {
            (0, 0, 0)
        };
        incoming.clear_pool_lookup();
        incoming.restore_wait = RestoreWait::default();
        incoming.notify_admission(Ok(()));
        self.active_downshift_readmitted[slot] = parked.downshift_readmitted;
        self.active_reasoning_config[slot] = parked.reasoning_config;
        self.active[slot] = Some(Active {
            request: handle,
            stops: parked.stops,
            text_stops: parked.text_stops,
            incoming,
            last_token: parked.last_token,
            next_image: 0,
            selected_images,
            prepared_image: None,
            carried: parked.carried,
            checkpoint_accounting: self.scheduler.request(handle)?.checkpoint_accounting(),
            held_logprobs: parked.held_logprobs,
            reasoning: parked.reasoning,
            pending_grammar_park: None,
        });
        if let (Some(hit), Some(ticket), Some(dual)) = (host_hit, inbound_ticket.take(), dual) {
            let key = ticket.key;
            let row_only = hit.pages == 0;
            let source = row_restore_source(&hit);
            dual.register_narrow_fetch(key);
            if row_only {
                self.row_restore_latency.start(key, source);
            }
            let fetch_res = self
                .store
                .as_mut()
                .ok_or_else(|| Error::from("shared host store missing during Narrow fetch"))?
                .fetch(hit, ticket);
            if fetch_res.is_err() {
                if row_only {
                    self.row_restore_latency.finish(&key, false);
                }
                let (_, all_done) = dual.record_narrow_fetch_done_if_tracked(rank, key, false);
                if all_done {
                    coordinator.wake_all();
                }
            }
        }
        Ok(NarrowAdmitOutcome::Admitted { owned_cache_delta })
    }

    fn complete(
        &mut self,
        kind: GraphKind,
        completion: crate::execution::FrameCompletion,
    ) -> Result<()> {
        self.complete_with_metrics(kind, completion, true)
    }

    fn take_last_completed_graph_duration(&mut self) -> Option<(usize, u64)> {
        self.last_completed_graph_duration.take()
    }

    fn complete_with_metrics(
        &mut self,
        kind: GraphKind,
        mut completion: crate::execution::FrameCompletion,
        record_step_metrics: bool,
    ) -> Result<()> {
        // Reject completions if an async weight-transfer channel faulted during or before replay
        // so outputs computed over stale or invalidated VRAM weights are never published.
        self.check_async_transfers()?;
        let completed_at_ns = super::observation::monotonic_ns();
        self.scheduler.advance_to(completed_at_ns)?;
        if self
            .pending_split
            .as_ref()
            .is_some_and(|pending| pending.fence == completion.fence)
        {
            let pending = self.pending_split.take().unwrap();
            if completion.proposal_confidence.is_none() {
                completion.proposal_confidence = Some(pending.confidence);
            }
            super::split_speculative::merge_phase_timing(
                &mut completion.timing,
                pending.proposal_timing,
            );
        }
        let measured_step = self.scheduler.submitted_step(completion.fence)?.clone();
        let selection = self.scheduler.submitted_timing(completion.fence)?;
        if measured_step.kind != kind {
            return Err("completion graph kind differs from submitted step".into());
        }
        if measured_step
            .lanes
            .iter()
            .any(|lane| completion.records[lane.request.slot as usize].status != 0)
        {
            let contract = self
                .inputs
                .as_ref()
                .unwrap()
                .completion_contract_for_graph(completion.graph_index, &measured_step)?;
            for (row, lane) in measured_step.lanes.iter().enumerate() {
                let record = &completion.records[lane.request.slot as usize];
                if record.status != 0 {
                    crate::model::validate_completion(
                        self.config,
                        contract,
                        measured_step.lane_kind(row),
                        record,
                    )?;
                }
            }
        }
        if kind.is_prefill() || matches!(kind, GraphKind::Speculative | GraphKind::Decode) {
            let duration_ns = completion
                .timing
                .gpu_ns
                .iter()
                .flatten()
                .copied()
                .max()
                .filter(|&ns| ns > 0)
                .unwrap_or(completion.timing.wall_ns);
            if duration_ns > 0 {
                self.last_completed_graph_duration = Some((completion.graph_index, duration_ns));
            }
        }
        let mut prefill = 0;
        let mut accepted = 0;
        let mut draft_rounds = 0;
        let mut verification_drafts = 0;
        let mut verification_rounds = 0;
        if matches!(
            kind,
            GraphKind::Prefill
                | GraphKind::TerminalPrefill
                | GraphKind::ScoredPrefill
                | GraphKind::Decode
                | GraphKind::Speculative
                | GraphKind::Mixed
        ) {
            let step = self.scheduler.submitted_step(completion.fence)?;
            for (row, lane) in step.lanes.iter().enumerate() {
                let kind = step.lane_kind(row);
                let slot = lane.request.slot as usize;
                let is_shadow = self.active[slot]
                    .as_ref()
                    .is_some_and(|active| active.incoming.shadow_replica);
                if is_shadow {
                    continue;
                }
                let Ok(live) = self.scheduler.request(lane.request) else {
                    continue;
                };
                let record = &completion.records[slot];
                if !matches!(record.status, 1 | 2) {
                    continue;
                }
                if kind.is_prefill() {
                    prefill += (record.consumed_tokens.max(0) as u64)
                        .saturating_sub(live.consumed_tokens)
                        .min(lane.tokens as u64);
                } else if record.generated_tokens > live.generated_tokens as i64 {
                    verification_rounds += 1;
                    if let Some(vector) = record.vector.as_ref() {
                        let offered =
                            (vector.offered_drafts as usize).min(lane.tokens.saturating_sub(1));
                        verification_drafts += offered as u64;
                        if offered > 0 {
                            accepted += (vector.accepted_drafts as usize).min(offered) as u64;
                            draft_rounds += 1;
                        }
                    }
                }
            }
        }
        let observe_cost = !std::mem::take(&mut self.suppress_cost_observation);
        let scheduler_timing = if observe_cost {
            completion.timing
        } else {
            crate::execution::ExecutionTiming::default()
        };
        let generated = if let Some(confidence) = completion.proposal_confidence.as_ref() {
            self.scheduler.complete_packed_round_with_survival(
                completion.fence, &completion.records, scheduler_timing,
                &confidence[..measured_step.batch_capacity],
                completion.speculative_survival.as_ref().map(|rows| rows.as_slice()),
            )?
        } else {
            self.scheduler.complete_with_survival(
                completion.fence, &completion.records, scheduler_timing,
                completion.speculative_survival.as_ref().map(|rows| rows.as_slice()),
            )?
        };
        let owned_generated = generated
            .iter()
            .filter(|token| {
                !self.active[token.request.slot as usize]
                    .as_ref()
                    .is_some_and(|active| active.incoming.shadow_replica)
            })
            .count();
        self.metrics
            .progress(prefill, owned_generated, accepted, draft_rounds,
                verification_drafts, verification_rounds);
        if record_step_metrics {
            self.metrics
                .replay_completed_for_kind(kind, completed_at_ns, completion.timing, prefill);
        }
        if prefill > 0 && observe_cost && self.store.is_some() {
            self.observe_prefill_rate(&measured_step, prefill, completion.timing);
        }
        if record_step_metrics {
            self.metrics.scheduler_trace.completed(
                super::observation::monotonic_ns(),
                completion.fence,
                completion.graph_index,
                &measured_step,
                completion.timing,
                selection,
                if matches!(selection.origin, crate::scheduler::TimingOrigin::Acceptance) {
                    self.scheduler.acceptance_credit_ns()
                } else { self.scheduler.refresh_credit_ns() },
            );
            if kind == GraphKind::Speculative {
                self.metrics.speculative_completed(
                    measured_step.batch_capacity, measured_step.token_capacity,
                    measured_step.draft_tokens,
                    completion.timing.gpu_ns.into_iter().flatten().max().unwrap_or(0),
                    &completion.records,
                );
            }
        }
        if kind == GraphKind::ScoredPrefill {
            let lane = &measured_step.lanes[0];
            let slot = lane.request.slot as usize;
            if completion.records[slot].status != 3
                && let Some(request) = self.active[slot].as_mut().filter(|r| r.request == lane.request)
            {
                let prompt = &request.incoming.prompt;
                let range = request.incoming.prompt_score_range(lane.start_position as usize, lane.tokens);
                let (first, end) = (range.start, range.end);
                let payload = completion.prompt_logprobs.as_ref().ok_or("scored prefill lacks results")?;
                let values = (first..end).map(|position| {
                    if position == 0 || prompt.data.is_image_position(position) {
                        return Ok(None);
                    }
                    let value = payload.get(position - lane.start_position as usize - 1)
                        .and_then(Option::as_ref).ok_or("scored prefill omitted a prompt token")?;
                    if value.value.token != prompt.tokens[position] || value.rank as usize > self.config.contract.vocabulary
                        || value.value.top.iter().any(|(t, _)| *t as usize >= self.config.contract.vocabulary) {
                        return Err(crate::Error::from("scored prefill returned an invalid token or rank"));
                    }
                    Ok(Some(value.clone()))
                }).collect::<Result<Vec<_>>>()?;
                if first < end {
                    request.incoming.prompt_scored = end;
                    request.incoming.emit(GenerationEvent::PromptLogprobs {
                        start: first, tokens: prompt.tokens[first..end].to_vec(), values,
                    });
                }
            }
        }
        enum GuardAction {
            Inject(u32),
            Mask(Option<Vec<i32>>),
        }
        struct GuardTransition {
            slot: usize,
            handle: RequestHandle,
            exact_len: usize,
            emitted: u32,
            remaining: u32,
            action: GuardAction,
        }
        struct CompleteFollowUps {
            stopped: Vec<RequestHandle>,
            transitions: Vec<(usize, RequestHandle, GrammarPark)>,
            checkpoint_parks: Vec<(usize, RequestHandle, GrammarPark, bool)>,
            guard_transitions: Vec<GuardTransition>,
            skip_mask: crate::execution::LaneMask,
        }
        impl CompleteFollowUps {
            fn new() -> Self {
                Self {
                    stopped: Vec::new(),
                    transitions: Vec::new(),
                    checkpoint_parks: Vec::new(),
                    guard_transitions: Vec::new(),
                    skip_mask: crate::execution::LaneMask::EMPTY,
                }
            }
            #[inline]
            fn is_skipped(&self, slot: usize) -> bool {
                self.skip_mask.contains(slot)
            }
            #[inline]
            fn push_stopped(&mut self, handle: RequestHandle) {
                self.skip_mask.insert(handle.slot as usize);
                self.stopped.push(handle);
            }
            #[inline]
            fn push_transition(&mut self, entry: (usize, RequestHandle, GrammarPark)) {
                self.skip_mask.insert(entry.0);
                self.transitions.push(entry);
            }
            #[inline]
            fn push_checkpoint_park(&mut self, entry: (usize, RequestHandle, GrammarPark, bool)) {
                self.skip_mask.insert(entry.0);
                self.checkpoint_parks.push(entry);
            }
            #[inline]
            fn push_guard_transition(&mut self, transition: GuardTransition) {
                self.skip_mask.insert(transition.slot);
                self.guard_transitions.push(transition);
            }
        }
        let mut follow_ups = CompleteFollowUps::new();
        if !generated.is_empty() {
            let mut burst_counts = [0u32; crate::execution::REQUEST_LANES];
            let mut burst_mask = crate::execution::LaneMask::EMPTY;
            for token in &generated {
                let slot = token.request.slot as usize;
                burst_counts[slot] += 1;
                burst_mask.insert(slot);
            }
            for slot in burst_mask.iter() {
                if let Some(request) = self.active[slot].as_mut()
                    && !request.incoming.shadow_replica
                {
                    if let Some(prev_ns) = request.carried.last_token_ns {
                        self.metrics
                            .record_inter_token_ns(completed_at_ns.saturating_sub(prev_ns));
                    }
                    request.carried.last_token_ns = Some(completed_at_ns);
                }
            }
        let burst_geometry = |live: &crate::scheduler::LiveRequest,
                              slot: usize,
                              kept_in_burst: usize,
                              max_new_tokens: u32| {
            let skipped = burst_counts[slot].saturating_sub(kept_in_burst as u32);
            let emitted = live.generated_tokens.saturating_sub(skipped);
            let remaining = max_new_tokens.saturating_sub(emitted);
            let exact_len = live.prompt_tokens + emitted as usize;
            (skipped, emitted, remaining, exact_len)
        };
        let finish_guard = |request: &mut Active<'_>,
                            prompt_tokens: usize,
                            emitted: u32,
                            reused: u64,
                            default_reason: &'static str,
                            default_termination: crate::output::Termination| {
            let user_stop = if let Some(stops) = &mut request.text_stops {
                match stops.finish(None) {
                    Ok((pieces, matched)) => {
                        if !pieces.is_empty() {
                            request.incoming.emit(GenerationEvent::Protocol(pieces));
                        }
                        matched
                    }
                    Err(error) => {
                        request.incoming.fail(error);
                        return;
                    }
                }
            } else {
                false
            };
            for held in request.stops.finish() {
                request.incoming.emit(
                    match request.held_logprobs.pop_front().flatten() {
                        Some(value) => GenerationEvent::LogprobToken(value),
                        None => GenerationEvent::Token(held),
                    },
                );
            }
            let (reason, termination) = if user_stop {
                ("stop", crate::output::Termination::UserStop)
            } else {
                (default_reason, default_termination)
            };
            request.incoming.emit_finished(GenerationEvent::Finished {
                prompt_tokens: request.carried.prompt_tokens.unwrap_or(prompt_tokens),
                generated_tokens: request.carried.generated_tokens + emitted,
                reused_prompt_tokens: request.carried.reused_prompt_tokens.unwrap_or(reused),
                reason,
                termination,
                stop_sequence: request
                    .text_stops
                    .as_ref()
                    .and_then(|s| s.matched().map(str::to_owned)),
            });
        };
        let speculative = !self.config.speculative_widths.is_empty();
        let can_toggle_in_place = self.can_toggle_grammar_in_place;
        let mut positions = [0usize; crate::execution::REQUEST_LANES];
        let mut published_mask = crate::execution::LaneMask::EMPTY;
        let mut publication_advanced = false;
        for token in generated {
            let slot = token.request.slot as usize;
            let position = positions[slot];
            positions[slot] += 1;
            if follow_ups.is_skipped(slot) {
                continue;
            }
            if let Some(request) = self.active[slot]
                .as_mut()
                .filter(|a| a.request == token.request)
            {
                if request.pending_grammar_park.is_some() {
                    continue;
                }
                let was_one_shot_mask = request.incoming.one_shot_mask.take().is_some();
                let guard_decision = request
                    .incoming
                    .prompt
                    .tml_guard
                    .as_mut()
                    .map(|guard| guard.check(token.token))
                    .or_else(|| {
                        request
                            .incoming
                            .prompt
                            .dsml_guard
                            .as_mut()
                            .map(|guard| guard.check(token.token))
                    });
                if let Some(decision) = guard_decision {
                    match decision {
                        crate::output::tml::TmlGuardDecision::Allow => {}
                        crate::output::tml::TmlGuardDecision::InjectToken(injected) => {
                            let live = self.scheduler.request(token.request)?;
                            let (_, emitted, remaining, exact_len) = burst_geometry(
                                live,
                                slot,
                                position,
                                request.incoming.prompt.max_new_tokens,
                            );
                            let (prompt_tokens, reused) =
                                (live.prompt_tokens, live.reused_prompt_tokens());
                            let budget_after = if remaining == 1 {
                                request
                                    .incoming
                                    .prompt
                                    .reasoning_cut
                                    .as_ref()
                                    .map_or(0, |cut| cut.after)
                            } else {
                                0
                            };
                            let next_remaining =
                                remaining.saturating_sub(1).saturating_add(budget_after);
                            if remaining > 0
                                && next_remaining > 0
                                && exact_len + 1 < self.config.limits.max_sequence_tokens
                            {
                                if let Some(guard) = &mut request.incoming.prompt.tml_guard {
                                    guard.advance_injected(injected);
                                }
                                request.incoming.observe_token(
                                    injected,
                                    request.carried.reused_prompt_tokens.unwrap_or(reused),
                                );
                                request.last_token = Some(injected);
                                if let Some(reasoning) = &mut request.reasoning {
                                    if let Err(error) = reasoning.push(injected) {
                                        request.incoming.fail(error);
                                        follow_ups.push_stopped(token.request);
                                        continue;
                                    }
                                }
                                let before = request.incoming.publications.get();
                                let stop = match request.emit_output(
                                    injected,
                                    &self.config.eos_token_ids,
                                    None,
                                ) {
                                    Ok(matched) => matched,
                                    Err(error) => {
                                        request.incoming.fail(error);
                                        follow_ups.push_stopped(token.request);
                                        continue;
                                    }
                                };
                                if request.incoming.publications.get() != before
                                    && !published_mask.contains(slot)
                                {
                                    if !publication_advanced {
                                        self.scheduler
                                            .advance_to(super::observation::monotonic_ns())?;
                                        publication_advanced = true;
                                    }
                                    self.scheduler
                                        .published_output(token.request, completion.fence)?;
                                    published_mask.insert(slot);
                                }
                                if stop {
                                    request.incoming.emit_finished(GenerationEvent::Finished {
                                        prompt_tokens: request
                                            .carried
                                            .prompt_tokens
                                            .unwrap_or(prompt_tokens),
                                        generated_tokens: request.carried.generated_tokens
                                            + emitted
                                            + 1,
                                        reused_prompt_tokens: request
                                            .carried
                                            .reused_prompt_tokens
                                            .unwrap_or(reused),
                                        reason: "stop",
                                        termination: crate::output::Termination::UserStop,
                                        stop_sequence: request
                                            .text_stops
                                            .as_ref()
                                            .and_then(|s| s.matched().map(str::to_owned)),
                                    });
                                    follow_ups.push_stopped(token.request);
                                } else {
                                    if budget_after > 0 {
                                        request.incoming.prompt.reasoning_cut = None;
                                        request.reasoning = None;
                                        self.active_reasoning_config[slot] = None;
                                    }
                                    follow_ups.push_guard_transition(GuardTransition {
                                        slot,
                                        handle: token.request,
                                        exact_len,
                                        emitted: emitted + 1,
                                        remaining: next_remaining,
                                        action: GuardAction::Inject(injected),
                                    });
                                }
                            } else {
                                finish_guard(
                                    request,
                                    prompt_tokens,
                                    emitted,
                                    reused,
                                    "length",
                                    crate::output::Termination::OutputLimit,
                                );
                                follow_ups.push_stopped(token.request);
                            }
                            continue;
                        }
                        crate::output::tml::TmlGuardDecision::MaskSingleStep(mask) => {
                            let live = self.scheduler.request(token.request)?;
                            let (_, emitted, remaining, exact_len) = burst_geometry(
                                live,
                                slot,
                                position,
                                request.incoming.prompt.max_new_tokens,
                            );
                            let (prompt_tokens, reused) =
                                (live.prompt_tokens, live.reused_prompt_tokens());
                            if remaining > 0 && exact_len < self.config.limits.max_sequence_tokens {
                                follow_ups.push_guard_transition(GuardTransition {
                                    slot,
                                    handle: token.request,
                                    exact_len,
                                    emitted,
                                    remaining,
                                    action: GuardAction::Mask(Some(mask)),
                                });
                            } else {
                                finish_guard(
                                    request,
                                    prompt_tokens,
                                    emitted,
                                    reused,
                                    "length",
                                    crate::output::Termination::OutputLimit,
                                );
                                follow_ups.push_stopped(token.request);
                            }
                            continue;
                        }
                        crate::output::tml::TmlGuardDecision::Terminate => {
                            let live = self.scheduler.request(token.request)?;
                            let (_, emitted, _, _) = burst_geometry(
                                live,
                                slot,
                                position,
                                request.incoming.prompt.max_new_tokens,
                            );
                            let (prompt_tokens, reused) =
                                (live.prompt_tokens, live.reused_prompt_tokens());
                            finish_guard(
                                request,
                                prompt_tokens,
                                emitted,
                                reused,
                                "stop",
                                crate::output::Termination::ProtocolStop,
                            );
                            follow_ups.push_stopped(token.request);
                            continue;
                        }
                    }
                }
                let speculative_grammar = request.incoming.speculative_grammar_reasoning();
                if speculative_grammar {
                    let allowed = match request
                        .incoming
                        .prompt
                        .grammar
                        .as_mut()
                        .unwrap()
                        .try_advance_unmasked(token.token)
                    {
                        Ok(allowed) => allowed,
                        Err(error) => {
                            request.incoming.fail(
                                ExecutionError::Completion(Failure::caused_by(
                                    format!("grammar advancement failed: {error}"),
                                    error,
                                ))
                                .into(),
                            );
                            follow_ups.push_stopped(token.request);
                            continue;
                        }
                    };
                    if !allowed {
                        if let Err(error) = request
                            .incoming
                            .prompt
                            .grammar
                            .as_mut()
                            .unwrap()
                            .sync_mask()
                        {
                            request.incoming.fail(
                                ExecutionError::Completion(Failure::caused_by(
                                    format!("grammar advancement failed: {error}"),
                                    error,
                                ))
                                .into(),
                            );
                            follow_ups.push_stopped(token.request);
                            continue;
                        }
                        let live = self.scheduler.request(token.request)?;
                        let skipped = burst_counts[slot].saturating_sub(position as u32);
                        let emitted = live.generated_tokens.saturating_sub(skipped);
                        let remaining = request.incoming.prompt.max_new_tokens.saturating_sub(emitted);
                        let exact_len = live.prompt_tokens + emitted as usize;
                        if remaining > 0 && exact_len < self.config.limits.max_sequence_tokens {
                            follow_ups.push_transition((
                                slot,
                                token.request,
                                GrammarPark {
                                    exact_len,
                                    emitted,
                                    remaining,
                                    speculative_reasoning: false,
                                    drop_reasoning: false,
                                },
                            ));
                        } else {
                            request.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                "grammar rejected token with no remaining output capacity",
                            ));
                            follow_ups.push_stopped(token.request);
                        }
                        continue;
                    }
                }
                request.incoming.observe_token_with(token.token, || {
                    Ok(match request.carried.reused_prompt_tokens {
                        Some(reused) => reused,
                        None => self.scheduler.request(token.request)?.reused_prompt_tokens(),
                    })
                })?;
                request.last_token = Some(token.token);
                let was_open = request
                    .reasoning
                    .as_ref()
                    .is_some_and(|reasoning| reasoning.reasoning_open());
                if let Some(reasoning) = &mut request.reasoning {
                    if let Err(error) = reasoning.push(token.token) {
                        // The budget tracker surfaces errors the client decoder would also report.
                        request.incoming.fail(error);
                        follow_ups.push_stopped(token.request);
                        continue;
                    }
                }
                let is_open = request
                    .reasoning
                    .as_ref()
                    .is_some_and(|reasoning| reasoning.reasoning_open());
                if !speculative_grammar
                    && let Some(grammar) = &mut request.incoming.prompt.grammar
                {
                    if let Err(error) = grammar.advance(token.token) {
                        request.incoming.fail(
                            ExecutionError::Completion(Failure::caused_by(
                                format!("grammar advancement failed: {error}"),
                                error,
                            ))
                            .into(),
                        );
                        follow_ups.push_stopped(token.request);
                        continue;
                    }
                    self.admissions[slot]
                        .as_mut()
                        .unwrap()
                        .grammar_updated(grammar.mask());
                }
                let before = request.incoming.publications.get();
                let terminating_eos = !request.incoming.prompt.ignore_eos
                    && self.config.eos_token_ids.contains(&token.token);
                let logprob = if request.incoming.prompt.logprobs && !terminating_eos {
                    match completion.logprobs.as_mut().and_then(|v| v[slot][position].take()) {
                        Some(value) if value.token == token.token
                            && value.top.iter().all(|(id, _)| (*id as usize) < self.config.contract.vocabulary) => Some(value),
                        _ => {
                            request.incoming.fail(Error::execution(
                                ExecutionError::Completion,
                                "generated token is missing its raw logprob record",
                            ));
                            follow_ups.push_stopped(token.request);
                            continue;
                        }
                    }
                } else {
                    None
                };
                let stop = match request.emit_output(token.token, &self.config.eos_token_ids, logprob) {
                    Ok(matched) => matched,
                    Err(error) => {
                        request.incoming.fail(error);
                        follow_ups.push_stopped(token.request);
                        continue;
                    }
                };
                if request.incoming.publications.get() != before
                    && !published_mask.contains(slot)
                {
                    if !publication_advanced {
                        self.scheduler
                            .advance_to(super::observation::monotonic_ns())?;
                        publication_advanced = true;
                    }
                    self.scheduler
                        .published_output(token.request, completion.fence)?;
                    published_mask.insert(slot);
                }
                if !stop && was_one_shot_mask && !terminating_eos {
                    let live = self.scheduler.request(token.request)?;
                    let (skipped, emitted, remaining, exact_len) = burst_geometry(
                        live,
                        slot,
                        positions[slot],
                        request.incoming.prompt.max_new_tokens,
                    );
                    let skip_clear = live.error_code.is_some()
                        || live.preempted()
                        || matches!(live.phase, RequestPhase::Finishing);
                    if !skip_clear
                        && remaining > 0
                        && exact_len < self.config.limits.max_sequence_tokens
                    {
                        match decide_grammar_transition(live, skipped, 0, can_toggle_in_place) {
                            GrammarTransitionAction::ToggleInPlace => {
                                self.scheduler
                                    .set_grammar_constrained(token.request, false)?;
                                self.admissions[slot]
                                    .as_mut()
                                    .unwrap()
                                    .set_grammar(crate::model::AdmissionGrammar::Disabled);
                            }
                            GrammarTransitionAction::CheckpointPark { pause_for_drain } => {
                                follow_ups.push_checkpoint_park((
                                    slot,
                                    token.request,
                                    GrammarPark {
                                        exact_len,
                                        emitted,
                                        remaining,
                                        speculative_reasoning: false,
                                        drop_reasoning: false,
                                    },
                                    pause_for_drain,
                                ));
                            }
                            GrammarTransitionAction::Rollback => {
                                follow_ups.push_guard_transition(GuardTransition {
                                    slot,
                                    handle: token.request,
                                    exact_len,
                                    emitted,
                                    remaining,
                                    action: GuardAction::Mask(None),
                                });
                            }
                        }
                    }
                }
                if stop {
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    request
                        .incoming
                        .emit_finished(GenerationEvent::Finished {
                            prompt_tokens: request
                                .carried
                                .prompt_tokens
                                .unwrap_or(live.prompt_tokens),
                            generated_tokens: request.carried.generated_tokens
                                + live.generated_tokens.saturating_sub(skipped),
                            reused_prompt_tokens: request
                                .carried
                                .reused_prompt_tokens
                                .unwrap_or(live.reused_prompt_tokens()),
                            reason: "stop",
                            termination: crate::output::Termination::UserStop,
                            stop_sequence: request
                                .text_stops
                                .as_ref()
                                .and_then(|s| s.matched().map(str::to_owned)),
                        });
                    follow_ups.push_stopped(token.request);
                } else if speculative_grammar && !is_open {
                    let grammar_stopped = request
                        .incoming
                        .prompt
                        .grammar
                        .as_ref()
                        .is_some_and(|grammar| grammar.is_stopped());
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    let emitted = live.generated_tokens.saturating_sub(skipped);
                    let exact_len = live.prompt_tokens + emitted as usize;
                    // If reasoning closed on the final token of a thinking-budget pass
                    // with no overshoot, let `publish()` publish the terminal checkpoint
                    // and transition with KV reuse.
                    let let_publish_cut = skipped == 0
                        && emitted == request.incoming.prompt.max_new_tokens
                        && request.incoming.prompt.reasoning_cut.is_some();
                    if !terminating_eos && !grammar_stopped && !let_publish_cut {
                        let extra = request
                            .incoming
                            .prompt
                            .reasoning_cut
                            .as_ref()
                            .map_or(0, |cut| cut.after);
                        let remaining = request
                            .incoming
                            .prompt
                            .max_new_tokens
                            .saturating_sub(emitted)
                            .saturating_add(extra);
                        if remaining > 0 && exact_len < self.config.limits.max_sequence_tokens {
                            if let Err(error) = request
                                .incoming
                                .prompt
                                .grammar
                                .as_mut()
                                .unwrap()
                                .sync_mask()
                            {
                                request.incoming.fail(
                                    ExecutionError::Completion(Failure::caused_by(
                                        format!("grammar advancement failed: {error}"),
                                        error,
                                    ))
                                    .into(),
                                );
                                follow_ups.push_stopped(token.request);
                                continue;
                            }
                            request.incoming.prompt.reasoning_cut = None;
                            let drop_reasoning = !request.incoming.allow_reasoning_reentry();
                            match decide_grammar_transition(
                                live,
                                skipped,
                                extra,
                                can_toggle_in_place,
                            ) {
                                GrammarTransitionAction::ToggleInPlace => {
                                    let mask = request
                                        .incoming
                                        .prompt
                                        .grammar
                                        .as_ref()
                                        .unwrap()
                                        .mask()
                                        .to_vec();
                                    self.scheduler
                                        .set_grammar_constrained(token.request, true)?;
                                    request.incoming.grammar_reasoning_mode = Some(false);
                                    if drop_reasoning {
                                        request.reasoning = None;
                                        self.active_reasoning_config[slot] = None;
                                    }
                                    self.admissions[slot]
                                        .as_mut()
                                        .unwrap()
                                        .set_grammar(crate::model::AdmissionGrammar::Masked(mask));
                                }
                                GrammarTransitionAction::CheckpointPark { pause_for_drain } => {
                                    follow_ups.push_checkpoint_park((
                                        slot,
                                        token.request,
                                        GrammarPark {
                                            exact_len,
                                            emitted,
                                            remaining,
                                            speculative_reasoning: false,
                                            drop_reasoning,
                                        },
                                        pause_for_drain,
                                    ));
                                }
                                GrammarTransitionAction::Rollback => {
                                    follow_ups.push_transition((
                                        slot,
                                        token.request,
                                        GrammarPark {
                                            exact_len,
                                            emitted,
                                            remaining,
                                            speculative_reasoning: false,
                                            drop_reasoning,
                                        },
                                    ));
                                }
                            }
                        }
                    }
                } else if !speculative_grammar
                    && request.incoming.allow_reasoning_reentry()
                    && !was_open
                    && is_open
                {
                    let grammar_ready = request
                        .incoming
                        .prompt
                        .grammar
                        .as_ref()
                        .is_some_and(|grammar| !grammar.is_stopped() && !grammar.is_accepting());
                    let live = self.scheduler.request(token.request)?;
                    let skipped = burst_counts[slot].saturating_sub(positions[slot] as u32);
                    let emitted = live.generated_tokens.saturating_sub(skipped);
                    let remaining = request.incoming.prompt.max_new_tokens.saturating_sub(emitted);
                    let exact_len = live.prompt_tokens + emitted as usize;
                    if !terminating_eos
                        && grammar_ready
                        && remaining > 1
                        && exact_len + 1 < self.config.limits.max_sequence_tokens
                    {
                        match decide_grammar_transition(live, skipped, 0, can_toggle_in_place) {
                            GrammarTransitionAction::ToggleInPlace => {
                                if speculative {
                                    self.scheduler
                                        .set_grammar_constrained(token.request, false)?;
                                    self.admissions[slot].as_mut().unwrap().set_grammar(
                                        crate::model::AdmissionGrammar::Disabled,
                                    );
                                } else {
                                    self.admissions[slot].as_mut().unwrap().set_grammar(
                                        crate::model::AdmissionGrammar::UnmaskedEnabled,
                                    );
                                }
                                request.incoming.grammar_reasoning_mode = Some(true);
                            }
                            GrammarTransitionAction::CheckpointPark { pause_for_drain } => {
                                follow_ups.push_checkpoint_park((
                                    slot,
                                    token.request,
                                    GrammarPark {
                                        exact_len,
                                        emitted,
                                        remaining,
                                        speculative_reasoning: true,
                                        drop_reasoning: false,
                                    },
                                    pause_for_drain,
                                ));
                            }
                            GrammarTransitionAction::Rollback => {
                                follow_ups.push_transition((
                                    slot,
                                    token.request,
                                    GrammarPark {
                                        exact_len,
                                        emitted,
                                        remaining,
                                        speculative_reasoning: true,
                                        drop_reasoning: false,
                                    },
                                ));
                            }
                        }
                    }
                }
            }
        }
        }
        let CompleteFollowUps {
            stopped,
            mut transitions,
            checkpoint_parks,
            guard_transitions,
            ..
        } = follow_ups;
        self.retire(&stopped)?;
        for lane in &measured_step.lanes {
            let slot = lane.request.slot as usize;
            let Some(active) = self.active[slot].as_ref() else {
                continue;
            };
            if active.request != lane.request || active.pending_grammar_park.is_none() {
                continue;
            }
            let live = self.scheduler.request(lane.request)?;
            if !live.paused_for_park() || live.pending() != 0 {
                continue;
            }
            let exact_len = active.pending_grammar_park.as_ref().unwrap().exact_len;
            if live.error_code.is_some() {
                self.active[slot].as_mut().unwrap().pending_grammar_park = None;
                self.scheduler.finish_for_park(lane.request)?;
            } else if live.consumed_tokens <= exact_len as u64 && !live.deferred_prefill() {
                self.scheduler.finish_for_park(lane.request)?;
            } else {
                let park = self.active[slot]
                    .as_mut()
                    .unwrap()
                    .pending_grammar_park
                    .take()
                    .unwrap();
                transitions.push((slot, lane.request, park));
            }
        }
        for (slot, handle, park, pause_for_drain) in checkpoint_parks {
            if pause_for_drain {
                self.scheduler.pause_for_park(handle)?;
            } else {
                self.scheduler.finish_for_park(handle)?;
            }
            self.active[slot].as_mut().unwrap().pending_grammar_park = Some(park);
        }
        for (slot, _, park) in transitions {
            self.park_grammar_transition(slot, &park)?;
        }
        for transition in guard_transitions {
            let mut tokens =
                self.scheduler.request(transition.handle)?.tokens()[..transition.exact_len]
                    .to_vec();
            let one_shot_mask = match transition.action {
                GuardAction::Inject(token) => {
                    tokens.push(token);
                    None
                }
                GuardAction::Mask(mask) => mask,
            };
            self.park_with_tokens_and_mask(
                transition.slot,
                tokens,
                transition.emitted,
                transition.remaining,
                false,
                None,
                false,
                one_shot_mask,
            )?;
        }
        Ok(())
    }

    fn publish(&mut self) -> Result<bool> {
        self.publish_inner(true)
    }

    /// Publishes completions during lockstep Narrow mode without branching on raw
    /// unsynchronized `incoming.cancelled` flags; cancellations are synchronized at the
    /// next `agree_narrow_cycle` barrier across all ranks.
    fn publish_narrow(&mut self) -> Result<bool> {
        self.publish_inner(false)
    }

    fn publish_inner(&mut self, check_cancel: bool) -> Result<bool> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let mut progress = false;
        for slot in 0..self.active.len() {
            if let Some(active) = &mut self.active[slot] {
                if self
                    .scheduler
                    .request(active.request)?
                    .conditioned_window_ready()
                {
                    active.request = self.scheduler.resume_conditioned_window(active.request)?;
                    self.admissions[slot]
                        .as_mut()
                        .ok_or("conditioned window lacks admission")?
                        .handle = active.request;
                    progress = true;
                }
            }
            if let Some(request) = &mut self.active[slot] {
                let live = self.scheduler.request(request.request)?;
                if live.phase == RequestPhase::Finishing
                    && live.last_use() <= self.scheduler.completed()
                    && !live.paused_for_park()
                    && let Some(park) = request.pending_grammar_park.take()
                {
                    if let Some(error) = live.error_code {
                        let handle = request.request;
                        request
                            .incoming
                            .fail(ExecutionError::Device { code: error }.into());
                        self.scheduler.finish(handle)?;
                        self.clear_active_slot(slot);
                    } else {
                        let tokens = live.tokens()[..park.exact_len].to_vec();
                        self.park_with_tokens(
                            slot,
                            tokens,
                            park.emitted,
                            park.remaining,
                            true,
                            Some(park.speculative_reasoning),
                            park.drop_reasoning,
                        )?;
                    }
                    progress = true;
                    continue;
                }
            }
            if self.park_if_preempted(slot)? {
                progress = true;
                continue;
            }
            if let Some(request) = &mut self.active[slot] {
                let live = self.scheduler.request(request.request)?;
                if live.phase == RequestPhase::Finishing
                    && live.last_use() <= self.scheduler.completed()
                {
                    let (generated, prompt_tokens, reused) = (
                        live.generated_tokens,
                        live.prompt_tokens,
                        live.reused_prompt_tokens(),
                    );
                    if let Some(error) = live.error_code {
                        request
                            .incoming
                            .fail(ExecutionError::Device { code: error }.into());
                    } else {
                        let mut budget_stop = false;
                        if request.incoming.prompt.reasoning_cut.is_some()
                            && generated == request.incoming.prompt.max_new_tokens
                            && (!check_cancel || !request.incoming.cancelled.load(Ordering::Acquire))
                            && (request.incoming.prompt.ignore_eos
                                || !request.last_token.is_some_and(|token| {
                                    self.config.eos_token_ids.contains(&token)
                                }))
                        {
                            let cut = request.incoming.prompt.reasoning_cut.take().unwrap();
                            if let Some(grammar) = &mut request.incoming.prompt.grammar {
                                if let Err(error) = grammar.sync_mask() {
                                    let handle = request.request;
                                    request.incoming.fail(
                                        ExecutionError::Completion(Failure::caused_by(
                                            format!(
                                                "thinking_token_budget grammar advancement failed: {error}"
                                            ),
                                            error,
                                        ))
                                        .into(),
                                    );
                                    self.scheduler.cancel(handle)?;
                                    self.clear_active_slot(slot);
                                    progress = true;
                                    continue;
                                }
                            }
                            let close_allowed = !cut.close.is_empty()
                                && request.incoming.prompt.grammar.as_ref().is_none_or(
                                    |grammar| cut.close.len() == 1 && grammar.allows(cut.close[0]),
                                );
                            self.active_reasoning_config[slot] = None;
                            let forced =
                                request.reasoning.take().unwrap().reasoning_open() && close_allowed;
                            let publications_before = request.incoming.publications.get();
                            let mut injected = Vec::new();
                            let mut abandon = false;
                            if forced {
                                let reused_prompt_tokens =
                                    request.carried.reused_prompt_tokens.unwrap_or(reused);
                                for token in cut.close {
                                    match request.close_reasoning(
                                        token,
                                        &self.config.eos_token_ids,
                                        reused_prompt_tokens,
                                    )
                                    {
                                        Ok(stopped) => {
                                            injected.push(token);
                                            if stopped {
                                                budget_stop = true;
                                                break;
                                            }
                                        }
                                        Err(error) => {
                                            request.incoming.fail(error);
                                            abandon = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if forced && !abandon {
                                if request.incoming.publications.get() != publications_before {
                                    let published_ns = super::observation::monotonic_ns();
                                    self.scheduler.advance_to(published_ns)?;
                                    request.carried.last_output_ns = Some(
                                        request
                                            .carried
                                            .last_output_ns
                                            .map_or(published_ns, |prev| prev.max(published_ns)),
                                    );
                                }
                                if !request.incoming.shadow_replica {
                                    self.metrics
                                        .reasoning_budget_cuts
                                        .fetch_add(1, Ordering::Relaxed);
                                    self.metrics.progress(0, injected.len(), 0, 0, 0, 0);
                                }
                            }
                            if !abandon
                                && check_cancel
                                && request.incoming.cancelled.load(Ordering::Acquire)
                            {
                                continue;
                            }
                            if abandon {
                                let handle = request.request;
                                self.scheduler.cancel(handle)?;
                                self.clear_active_slot(slot);
                                progress = true;
                                continue;
                            }
                            let remaining = cut.after.saturating_sub(injected.len() as u32);
                            if remaining > 0 && !budget_stop {
                                if request.incoming.prompt.grammar.is_some() {
                                    request.incoming.grammar_reasoning_mode = Some(false);
                                }
                                let appended: &[u32] = if forced { &injected } else { &[] };
                                self.park(slot, appended, remaining)?;
                                progress = true;
                                continue;
                            }
                        }
                        let user_stop = if let Some(stops) = &mut request.text_stops {
                            let eos = request
                                .last_token
                                .filter(|token| !request.incoming.prompt.ignore_eos && self.config.eos_token_ids.contains(token));
                            match stops.finish(eos) {
                                Ok((pieces, matched)) => {
                                    if !pieces.is_empty() {
                                        request.incoming.emit(GenerationEvent::Protocol(pieces));
                                    }
                                    matched
                                }
                                Err(error) => {
                                    let handle = request.request;
                                    request.incoming.fail(error);
                                    self.scheduler.cancel(handle)?;
                                    self.clear_active_slot(slot);
                                    progress = true;
                                    continue;
                                }
                            }
                        } else {
                            false
                        } || budget_stop;
                        for token in request.stops.finish() {
                            request
                                .incoming
                                .emit(match request.held_logprobs.pop_front().flatten() {
                                    Some(value) => GenerationEvent::LogprobToken(value),
                                    None => GenerationEvent::Token(token),
                                });
                        }
                        let eos = !request.incoming.prompt.ignore_eos
                            && request
                                .last_token
                                .is_some_and(|token| self.config.eos_token_ids.contains(&token));
                        let reason = if user_stop || eos { "stop" } else { "length" };
                        request
                            .incoming
                            .emit_finished(GenerationEvent::Finished {
                                prompt_tokens: request
                                    .carried
                                    .prompt_tokens
                                    .unwrap_or(prompt_tokens),
                                generated_tokens: request.carried.generated_tokens + generated,
                                reused_prompt_tokens: request
                                    .carried
                                    .reused_prompt_tokens
                                    .unwrap_or(reused),
                                reason,
                                stop_sequence: request
                                    .text_stops
                                    .as_ref()
                                    .and_then(|s| s.matched().map(str::to_owned)),
                                termination: if user_stop {
                                    crate::output::Termination::UserStop
                                } else if reason == "stop" {
                                    crate::output::Termination::Eos
                                } else {
                                    crate::output::Termination::OutputLimit
                                },
                            });
                        if user_stop {
                            let handle = request.request;
                            self.scheduler.cancel(handle)?;
                            self.clear_active_slot(slot);
                            progress = true;
                            continue;
                        }
                    }
                    let handle = request.request;
                    self.scheduler.finish(handle)?;
                    self.clear_active_slot(slot);
                    progress = true;
                }
            }
        }
        Ok(progress)
    }

    /// Parks a preempted request once its terminal checkpoint is published: its history
    /// becomes the prompt, its output limit drops by what it generated, and its output
    /// state and counters carry over to the next admission.
    fn park_if_preempted(&mut self, slot: usize) -> Result<bool> {
        let Some(active) = self.active[slot].as_ref() else {
            return Ok(false);
        };
        if active.pending_grammar_park.is_some() {
            return Ok(false);
        }
        let handle = active.request;
        let live = self.scheduler.request(handle)?;
        if !live.preempted()
            || live.phase != RequestPhase::Finishing
            || live.error_code.is_some()
            || live.last_use() > self.scheduler.completed()
        {
            return Ok(false);
        }
        let remaining = self.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .prompt
            .max_new_tokens
            - live.generated_tokens;
        self.park(slot, &[], remaining)?;
        Ok(true)
    }

    fn park(&mut self, slot: usize, appended: &[u32], remaining: u32) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let mut tokens = live.tokens().to_vec();
        if !appended.is_empty() {
            trim_incomplete_utf8_tail(&self.frontend, &mut tokens, live.prompt_tokens);
        }
        tokens.extend_from_slice(appended);
        let generated = live.generated_tokens;
        self.park_with_tokens(slot, tokens, generated, remaining, true, None, false)
    }

    fn park_grammar_transition(&mut self, slot: usize, park: &GrammarPark) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let tokens = live.tokens()[..park.exact_len].to_vec();
        self.park_with_tokens(
            slot,
            tokens,
            park.emitted,
            park.remaining,
            false,
            Some(park.speculative_reasoning),
            park.drop_reasoning,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn park_with_tokens(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
        grammar_reasoning_mode: Option<bool>,
        drop_reasoning: bool,
    ) -> Result<()> {
        self.park_with_tokens_and_mask(
            slot,
            tokens,
            generated,
            remaining,
            publish_terminal,
            grammar_reasoning_mode,
            drop_reasoning,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn park_with_tokens_and_mask(
        &mut self,
        slot: usize,
        tokens: Vec<u32>,
        generated: u32,
        remaining: u32,
        publish_terminal: bool,
        grammar_reasoning_mode: Option<bool>,
        drop_reasoning: bool,
        one_shot_mask: Option<Vec<i32>>,
    ) -> Result<()> {
        let handle = self.active[slot].as_ref().unwrap().request;
        let live = self.scheduler.request(handle)?;
        let (prompt_tokens, reused) = (live.prompt_tokens, live.reused_prompt_tokens());
        let checkpoint_accounting = live.checkpoint_accounting();
        let live_last_output_ns = live.accounting().last_output_ns;
        if publish_terminal {
            self.scheduler.finish(handle)?;
        } else {
            self.scheduler.cancel(handle)?;
        }
        let (mut active, mut reasoning_config) = self
            .take_active_slot_with_reasoning_config(slot)
            .unwrap();
        let last_output_ns = live_last_output_ns
            .into_iter()
            .chain(active.carried.last_output_ns)
            .max();
        if drop_reasoning {
            active.reasoning = None;
            reasoning_config = None;
        }
        let mut incoming = active.incoming;
        crate::model::prompt_metadata(&mut incoming.prompt.data)
            .extend_text(incoming.prompt.tokens.len(), tokens.len())?;
        incoming.prompt.tokens = tokens;
        incoming.prompt.max_new_tokens = remaining;
        if let Some(mode) = grammar_reasoning_mode {
            incoming.grammar_reasoning_mode = Some(mode);
        }
        incoming.one_shot_mask = one_shot_mask;
        incoming.readmitted = true;
        incoming.blocked = None;
        incoming.clear_pool_lookup();
        incoming.restore_wait = RestoreWait::default();
        self.begin_pool_lookups(std::slice::from_mut(&mut incoming));
        let seed = active.carried.seed.unwrap_or(incoming.prompt.sampling.seed);
        let generated_tokens = active.carried.generated_tokens + generated;
        incoming.prompt.sampling.seed = continuation_seed(seed, generated_tokens);
        let parked = Parked {
            checkpoint_accounting,
            last_token: active.last_token,
            stops: active.stops,
            text_stops: active.text_stops,
            held_logprobs: active.held_logprobs,
            reasoning: active.reasoning,
            reasoning_config,
            downshift_readmitted: false,
            carried: Carried {
                prompt_tokens: Some(active.carried.prompt_tokens.unwrap_or(prompt_tokens)),
                reused_prompt_tokens: Some(active.carried.reused_prompt_tokens.unwrap_or(reused)),
                generated_tokens,
                seed: Some(seed),
                last_output_ns,
                last_token_ns: active.carried.last_token_ns,
            },
        };
        self.parked.push_back((incoming, parked));
        Ok(())
    }

    /// Computes this rank's Wide-mode eligibility snapshot for sustained low-occupancy
    /// mid-wave `Wide -> Narrow` downshift.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn wide_downshift_rank_status(
        &self,
    ) -> Result<crate::execution::dp_ep::WideDownshiftRankStatus> {
        self.wide_downshift_rank_status_for_cap(usize::MAX)
    }

    /// Computes this rank's Wide-mode eligibility snapshot for mid-wave `Wide -> Narrow`
    /// downshift, short-circuiting `plan_rank_local()` and the active-slot scan whenever
    /// `max_eligible_active == 0` (wide-only DP-EP) or `active_slots > max_eligible_active`
    /// (where fleet occupancy already exceeds the Narrow ceiling).
    pub(super) fn wide_downshift_rank_status_for_cap(
        &self,
        max_eligible_active: usize,
    ) -> Result<crate::execution::dp_ep::WideDownshiftRankStatus> {
        if max_eligible_active == 0 {
            return Ok(crate::execution::dp_ep::WideDownshiftRankStatus::default());
        }
        let active_slots = self.active_count();
        if active_slots > max_eligible_active {
            return Ok(crate::execution::dp_ep::WideDownshiftRankStatus {
                rank_idle: false,
                active_slots,
                active_context_tokens: 0,
                max_remaining_tokens: 0,
                eligible: false,
            });
        }
        let rank_idle = active_slots == 0
            && self.parked.is_empty()
            && self.pending.is_empty()
            && !self.has_store_in_flight()
            && self.scheduler.plan_rank_local().is_none()
            && self.preparing_image.is_none();
        if rank_idle {
            return Ok(crate::execution::dp_ep::WideDownshiftRankStatus {
                rank_idle: true,
                active_slots: 0,
                active_context_tokens: 0,
                max_remaining_tokens: 0,
                eligible: true,
            });
        }
        let mut eligible = self.parked.is_empty()
            && self.pending.is_empty()
            && !self.has_store_in_flight()
            && self.scheduler.plan_rank_local().is_none()
            && self.preparing_image.is_none();
        let mut active_context_tokens = 0usize;
        let mut max_remaining_tokens = 0usize;
        if eligible {
            let completed = self.scheduler.completed();
            for entry in &self.active {
                let Some(active) = entry.as_ref() else {
                    continue;
                };
                let live = self.scheduler.request(active.request)?;
                let remaining = active
                    .incoming
                    .prompt
                    .max_new_tokens
                    .saturating_sub(live.generated_tokens);
                let token_len = live.tokens().len();
                let initial_prompt_tokens = active
                    .carried
                    .prompt_tokens
                    .unwrap_or(live.prompt_tokens);
                let total_generated = active
                    .carried
                    .generated_tokens
                    .saturating_add(live.generated_tokens);
                let has_stateful_output = !active.incoming.prompt.stop_sequences.is_empty()
                    || !active.incoming.prompt.stop_strings.is_empty()
                    || active.reasoning.is_some();
                let replayable = !has_stateful_output
                    || token_len == initial_prompt_tokens.saturating_add(total_generated as usize);
                if live.phase != RequestPhase::Decode
                    || live.pending() != 0
                    || live.last_use() > completed
                    || live.preempted()
                    || live.paused_for_park()
                    || live.error_code.is_some()
                    || active.pending_grammar_park.is_some()
                    || active.incoming.cancelled.load(Ordering::Acquire)
                    || !active.incoming.prompt.conditioned_inputs.is_empty()
                    || active.incoming.prompt.prompt_logprobs
                    || active.incoming.shadow_replica
                    || remaining == 0
                    || token_len.saturating_add(1) >= self.config.limits.max_sequence_tokens
                    || !replayable
                {
                    eligible = false;
                    break;
                }
                active_context_tokens = active_context_tokens.saturating_add(token_len);
                max_remaining_tokens = max_remaining_tokens.max(remaining as usize);
            }
        }
        Ok(crate::execution::dp_ep::WideDownshiftRankStatus {
            rank_idle: false,
            active_slots,
            active_context_tokens,
            max_remaining_tokens,
            eligible,
        })
    }

    /// Parks every live Wide active slot on this rank (in ascending slot order) for
    /// lockstep `Wide -> Narrow` downshift handoff, returning `(wide_slot, Incoming, Parked)`.
    pub(super) fn park_wide_slots_for_narrow_downshift(
        &mut self,
    ) -> Result<Vec<(usize, Incoming, Parked<'a>)>> {
        let mut parked_slots = Vec::new();
        for slot in 0..self.active.len() {
            let Some(active) = self.active[slot].as_ref() else {
                continue;
            };
            let handle = active.request;
            let live = self.scheduler.request(handle)?;
            let tokens = live.tokens().to_vec();
            let generated = live.generated_tokens;
            let remaining = active
                .incoming
                .prompt
                .max_new_tokens
                .saturating_sub(generated);
            let one_shot_mask = active.incoming.one_shot_mask.clone();
            self.park_with_tokens_and_mask(
                slot,
                tokens,
                generated,
                remaining,
                false,
                None,
                false,
                one_shot_mask,
            )?;
            let (mut incoming, mut parked) = self
                .parked
                .pop_back()
                .expect("park_with_tokens_and_mask pushed parked entry");
            // Narrow mode uses synchronized lockstep host lookups rather than per-rank Wide lookups.
            incoming.clear_pool_lookup();
            parked.downshift_readmitted = true;
            parked_slots.push((slot, incoming, parked));
        }
        Ok(parked_slots)
    }

    /// Reconstructs lockstep shadow-replica [`Parked`] state on non-owner ranks for a
    /// live Wide request migrating into Narrow mode by replaying its emitted token suffix
    /// through fresh `TokenStops`, `TextStops`, and `output::Decoder` instances.
    pub(super) fn reconstruct_shadow_parked_for_downshift(
        &self,
        incoming: &Incoming,
        meta: &dp_ep_downshift::DownshiftShadowMeta,
    ) -> Result<Parked<'a>> {
        let emitted = incoming
            .prompt
            .tokens
            .get(meta.initial_prompt_tokens..)
            .unwrap_or(&[]);
        let mut stops = super::stops::TokenStops::new(
            incoming.prompt.stop_sequences.clone(),
            self.config.contract.vocabulary,
        )?;
        let mut text_stops = if incoming.prompt.stop_strings.is_empty() {
            None
        } else {
            let mut ts = super::stops::TextStops::new(
                self.frontend,
                incoming.prompt.stop_strings.clone(),
            )?;
            if incoming.prompt.logprobs {
                ts.track(self.frontend);
            }
            Some(ts)
        };
        let mut reasoning = meta.reasoning_config.as_ref().map(|output_cfg| {
            super::output::Decoder::new(
                self.frontend,
                &self.config.eos_token_ids,
                output_cfg.clone(),
            )
        });
        for &tok in emitted {
            if let Some(decoder) = &mut reasoning {
                let _ = decoder.push(tok)?;
            }
            if let Some(ts) = &mut text_stops {
                if !self.config.eos_token_ids.contains(&tok) {
                    let _ = ts.push(tok)?;
                }
            } else {
                let _ = stops.push(tok);
            }
        }
        if let Some(expected_open) = meta.reasoning_open {
            let actual_open = reasoning
                .as_ref()
                .is_some_and(super::output::Decoder::reasoning_open);
            if actual_open != expected_open {
                return Err(Error::execution(
                    ExecutionError::State,
                    format!(
                        "DP-EP downshift shadow reasoning state mismatch (expected open={expected_open}, got {actual_open})"
                    ),
                ));
            }
        }
        Ok(Parked {
            last_token: meta.last_token,
            stops,
            text_stops,
            carried: meta.carried,
            checkpoint_accounting: meta.checkpoint_accounting.clone(),
            held_logprobs: meta.held_logprobs.clone(),
            reasoning,
            reasoning_config: meta.reasoning_config.clone(),
            downshift_readmitted: true,
        })
    }

    fn retire(&mut self, stopped: &[RequestHandle]) -> Result<()> {
        let res = cancel_stopped(
            stopped,
            &mut self.scheduler,
            &mut self.active,
            &mut self.admissions,
            &mut self.preparing_image,
        );
        for &handle in stopped {
            let slot = handle.slot as usize;
            if self.active.get(slot).is_some_and(Option::is_none) {
                self.active_downshift_readmitted[slot] = false;
                self.active_reasoning_config[slot] = None;
            }
        }
        res
    }

    fn plan(&mut self) -> Result<(Option<ScheduledPlan>, bool)> {
        if self.retry_late_pool_answers()? {
            return Ok((None, true));
        }
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        Ok((self.scheduler.plan(), false))
    }

    #[cfg(test)]
    fn reserve_and_pack(&mut self, step: &ScheduledPlan, fence: crate::cache::Fence) -> Result<()> {
        self.reserve_and_pack_graph(step, fence, None)
    }

    fn reserve_and_pack_graph(
        &mut self,
        step: &ScheduledPlan,
        fence: crate::cache::Fence,
        graph_index: Option<usize>,
    ) -> Result<()> {
        self.scheduler.commit(step, fence)?;
        let inputs = self
            .inputs
            .as_mut()
            .expect("worker inputs initialized before submission");
        if step.kind == GraphKind::Vision {
            let request = self.active[step.lanes[0].request.slot as usize]
                .as_mut()
                .ok_or("missing active vision request")?;
            inputs.pack_vision(
                step,
                self.config,
                request.request,
                self.scheduler.request(request.request)?.image_slot
                    .ok_or("vision request lacks an image feature slot")?,
                request
                    .prepared_image
                    .as_ref()
                    .ok_or("missing selected vision inputs")?,
                0,
                usize::try_from(
                    self.scheduler.request(request.request)?.feature_index(
                        i32::try_from(
                            request.selected_images[request.next_image]
                                .feature_range
                                .start,
                        )
                        .map_err(|_| "conditioned feature index exceeds integer range")?,
                    )?,
                )
                .map_err(|_| "conditioned feature destination is negative")?,
            )?;
            request.prepared_image = None;
            request.next_image += 1;
            self.preparing_image = None;
            self.scheduler
                .conditioned_inputs_ready(request.request, false)?;
        } else if let Some(graph_index) = graph_index {
            crate::model::pack_inputs_for_graph(
                inputs,
                self.config,
                &self.scheduler,
                step,
                &self.admissions,
                graph_index,
            )?;
        } else {
            crate::model::pack_inputs(
                inputs,
                self.config,
                &self.scheduler,
                step,
                &self.admissions,
            )?;
        }
        Ok(())
    }

    fn submit(&mut self, executor: &mut RankExecutor, step: &ScheduledPlan) -> Result<bool> {
        self.check_async_transfers()?;
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        if step.kind == GraphKind::Speculative
            && step.token_capacity > 1
            && let Some(ladder) = self
                .split_catalog
                .ladder(
                    false,
                    step.batch_capacity,
                    step.token_capacity,
                    step.draft_tokens,
                )
                .cloned()
        {
            return self.submit_split_round(executor, step, &ladder);
        }
        let graph = crate::model::catalog::select_shape_with_drafts(
            self.config,
            executor.manifest(),
            step.kind,
            step.batch_capacity,
            step.token_capacity,
            step.prefill_capacity(),
            step.packed_token_capacity,
            step.draft_tokens,
            SamplingMode::General,
        )?;
        let empty_queue = self.scheduler.plan_requires_empty_queue(step);
        let feedback = self.scheduler.plan_requires_feedback(step);
        if !executor.can_submit_step(graph, empty_queue, feedback)
            || !self
                .scheduler
                .submission_window_available(step.estimated_duration_ns())
        {
            return Ok(false);
        }
        validate_sampling_admissions(step, &self.admissions)?;
        let fence = executor.next_fence()?;
        self.reserve_and_pack_graph(step, fence, Some(graph))?;
        debug_assert_eq!(
            self.scheduler
                .submitted_step(fence)
                .ok()
                .map(|submitted| submitted.requires_feedback),
            Some(feedback),
        );
        self.submit_staged(executor, graph, step, fence, empty_queue, feedback, true)?;
        observe_submission(self.metrics, &self.scheduler, step, executor.outstanding())?;
        self.metrics
            .scheduler_trace
            .submitted(super::observation::monotonic_ns(), graph, step, feedback);
        Ok(true)
    }

    fn submit_split_round(
        &mut self,
        executor: &mut RankExecutor,
        step: &ScheduledPlan,
        ladder: &super::split_speculative::SplitLadder,
    ) -> Result<bool> {
        if !executor.can_submit_step(ladder.proposal_graph, true, true)
            || !self
                .scheduler
                .submission_window_available(step.estimated_duration_ns())
        {
            return Ok(false);
        }
        validate_sampling_admissions(step, &self.admissions)?;
        // Promote any reserved pages needed for the full draft/verify horizon before
        // phase 1 packs its page tables.
        let mut step = step.clone();
        self.scheduler.prepare_step_pages(&mut step)?;
        let proposal_fence = executor.next_fence()?;
        {
            let inputs = self
                .inputs
                .as_mut()
                .expect("worker inputs initialized before submission");
            crate::model::pack_inputs_for_graph_with_packed_grammar(
                inputs,
                self.config,
                &self.scheduler,
                &step,
                &self.admissions,
                ladder.proposal_graph,
                &[],
            )?;
        }
        self.submit_staged(
            executor,
            ladder.proposal_graph,
            &step,
            proposal_fence,
            true,
            true,
            false,
        )?;
        let prop_completion = loop {
            if let Some(completion) = executor.poll()? {
                if completion.fence != proposal_fence {
                    return Err("split proposal completion fence mismatch".into());
                }
                break completion;
            }
            self.check_async_transfers()?;
            if !executor.park() {
                std::hint::spin_loop();
            }
            thread::yield_now();
        };
        self.check_async_transfers()?;
        for lane in &step.lanes {
            let record = &prop_completion.records[lane.request.slot as usize];
            if record.status == 3 {
                return Err(ExecutionError::Device {
                    code: record.error_code,
                }
                .into());
            }
        }
        let confidence = prop_completion
            .proposal_confidence
            .ok_or("split proposal completion lacks proposal_confidence")?;
        let lane_ceilings: Vec<usize> = step.lanes.iter().map(|lane| lane.tokens).collect();
        let verify = super::split_speculative::select_verify_entry(
            ladder,
            &confidence,
            &lane_ceilings,
            usize::MAX,
            |packed| {
                self.scheduler.speculative_duration_ns(
                    ladder.batch_capacity,
                    ladder.token_capacity,
                    ladder.draft_tokens,
                    packed,
                )
            },
        );
        let verify_plan = self.scheduler.retarget_split_verify(
            &step,
            ladder.batch_capacity,
            ladder.draft_tokens,
            verify.packed_token_capacity,
        )?;
        let packed_buffers = if verify.binds_packed_grammar_mask {
            let any_constrained = verify_plan.lanes.iter().any(|lane| {
                self.admissions
                    .get(lane.request.slot as usize)
                    .and_then(Option::as_ref)
                    .is_some_and(|admission| admission.grammar.mask().is_some())
            });
            if any_constrained {
                let layout = self
                    .split_catalog
                    .packed_grammar_layout()
                    .ok_or("split verifier binds packed_grammar_mask without a validated layout")?;
                let drafts = prop_completion
                    .packed_grammar_drafts
                    .as_deref()
                    .ok_or("split proposal completion lacks packed_grammar_drafts")?;
                let active = &mut self.active;
                let admissions = &self.admissions;
                super::split_speculative::build_packed_grammar_buffers(
                    layout,
                    &verify_plan,
                    drafts,
                    admissions,
                    |slot, draft_row, prefix_limit, out| {
                        let grammar = active
                            .get_mut(slot)
                            .and_then(Option::as_mut)
                            .and_then(|entry| entry.incoming.prompt.grammar.as_mut());
                        let admission_mask = admissions
                            .get(slot)
                            .and_then(Option::as_ref)
                            .and_then(|admission| admission.grammar.mask());
                        super::split_speculative::fill_packed_grammar_for_lane(
                            layout,
                            grammar,
                            admission_mask,
                            draft_row,
                            prefix_limit,
                            out,
                        )
                    },
                )?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let verify_fence = executor.next_fence()?;
        self.scheduler.commit(&verify_plan, verify_fence)?;
        {
            let inputs = self
                .inputs
                .as_mut()
                .expect("worker inputs initialized before submission");
            let packed_rows =
                super::split_speculative::borrow_packed_grammar_rows(&packed_buffers);
            crate::model::pack_inputs_for_graph_with_packed_grammar(
                inputs,
                self.config,
                &self.scheduler,
                &verify_plan,
                &self.admissions,
                verify.graph_index,
                &packed_rows,
            )?;
        }
        let feedback = self.scheduler.submitted_step(verify_fence)?.requires_feedback;
        self.submit_staged(
            executor,
            verify.graph_index,
            &verify_plan,
            verify_fence,
            true,
            feedback,
            true,
        )?;
        self.pending_split = Some(PendingSplitRound {
            fence: verify_fence,
            confidence,
            proposal_timing: prop_completion.timing,
        });
        observe_submission(
            self.metrics,
            &self.scheduler,
            &verify_plan,
            executor.outstanding(),
        )?;
        self.metrics.scheduler_trace.submitted(
            super::observation::monotonic_ns(),
            verify.graph_index,
            &verify_plan,
            feedback,
        );
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_staged(
        &mut self,
        executor: &mut RankExecutor,
        graph: usize,
        step: &ScheduledStep,
        fence: crate::cache::Fence,
        empty_queue: bool,
        feedback: bool,
        include_logprobs: bool,
    ) -> Result<()> {
        let gate_bytes = self.config.limits.request_capacity() * size_of::<i32>();
        let mut flags = if self.config.max_top_logprobs != 0 {
            vec![0u8; gate_bytes]
        } else {
            Vec::new()
        };
        let mut counts = if self.config.logprob_token_id_capacity != 0 {
            vec![0u8; gate_bytes]
        } else {
            Vec::new()
        };
        let mut selections = Vec::new();
        if include_logprobs && (!flags.is_empty() || !counts.is_empty()) {
            for lane in &step.lanes {
                let slot = lane.request.slot as usize;
                if let Some(active) = &self.active[slot] {
                    let start = slot * size_of::<i32>();
                    let end = start + size_of::<i32>();
                    if !flags.is_empty() && active.incoming.prompt.logprobs {
                        flags[start..end].copy_from_slice(&1i32.to_ne_bytes());
                    }
                    if !counts.is_empty() {
                        let ids = &active.incoming.prompt.logprob_token_ids;
                        counts[start..end].copy_from_slice(&(ids.len() as i32).to_ne_bytes());
                        if !ids.is_empty() {
                            selections.push((
                                slot,
                                ids.iter()
                                    .flat_map(|id| id.to_ne_bytes())
                                    .collect::<Vec<_>>(),
                            ));
                        }
                    }
                }
            }
        }
        if let Err(err) = self.check_async_transfers() {
            if let Some(inputs) = self.inputs.as_mut() {
                inputs.invalidate_mask_caches();
            }
            return Err(err);
        }
        let result = {
            let mut uploads = crate::model::Inputs::uploads(
                self.inputs
                    .as_ref()
                    .expect("worker inputs initialized before submission"),
            );
            let graph_desc = &executor.manifest().graphs[graph];
            let binds = |name: &str| {
                graph_desc
                    .input_bindings
                    .iter()
                    .any(|binding| binding.buffer_name == name)
            };
            if self.config.max_top_logprobs != 0 && binds("logprob_requested") {
                uploads.push(crate::execution::Upload {
                    buffer: "logprob_requested",
                    offset: 0,
                    bytes: &flags[..self.config.limits.request_capacity() * size_of::<i32>()],
                });
            }
            if self.config.logprob_token_id_capacity != 0 && binds("logprob_token_id_counts") {
                uploads.push(crate::execution::Upload {
                    buffer: "logprob_token_id_counts",
                    offset: 0,
                    bytes: &counts[..self.config.limits.request_capacity() * size_of::<i32>()],
                });
                if binds("logprob_token_ids") {
                    for (slot, bytes) in &selections {
                        uploads.push(crate::execution::Upload {
                            buffer: "logprob_token_ids",
                            offset: slot
                                * crate::execution::MAX_LOGPROB_TOKEN_IDS
                                * size_of::<i32>(),
                            bytes,
                        });
                    }
                }
            }
            executor.submit_step(graph, &uploads, empty_queue, feedback)
        };
        match result {
            Ok(Some(submitted)) if submitted == fence => Ok(()),
            Ok(_) => {
                if let Some(inputs) = self.inputs.as_mut() {
                    inputs.invalidate_mask_caches();
                }
                Err("executor refused a reserved scheduler submission".into())
            }
            Err(err) => {
                if let Some(inputs) = self.inputs.as_mut() {
                    inputs.invalidate_mask_caches();
                }
                Err(err)
            }
        }
    }

    /// Copy newly ready checkpoints out and apply finished host transfers.
    /// Re-admit the waiters of a failed restore without the host store.
    fn service_store(&mut self) -> Result<bool> {
        let (progress, _) = self.service_store_inner(true, None)?;
        Ok(progress)
    }

    /// Like [`Self::service_store`], returning this rank's [`flare_selene::StoreStats`]
    /// snapshot so DP-EP can aggregate store gauges across all independent rank stores
    /// before publishing to shared fleet [`Metrics`].
    fn service_store_for_dp_ep(&mut self) -> Result<(bool, Option<flare_selene::StoreStats>)> {
        self.service_store_inner(false, None)
    }

    /// Services a shared DP-EP host prefix store during Narrow mode: polls completions
    /// (routing tracked Narrow lockstep `Fetched` completions into `dual`'s barrier latch),
    /// forwards eviction/reuse notices, and publishes Narrow checkpoints solely from
    /// Rank 0 to eliminate `W`-way duplicate D2H copies.
    fn service_narrow_store_for_dp_ep(
        &mut self,
        rank: usize,
        dual: &dp_ep_runtime::DualModeIngress,
    ) -> Result<(bool, Option<flare_selene::StoreStats>)> {
        self.service_store_inner(false, Some((rank, dual)))
    }

    /// Applies lockstep-completed Narrow host-KV restores latched across all `W` ranks.
    fn apply_narrow_fetched_completions(
        &mut self,
        completions: &[(flare_selene::PrefixKey, bool)],
    ) -> Result<bool> {
        let mut applied = false;
        let mut requeued = Vec::new();
        for &(key, ok) in completions {
            if self.scheduler.has_inbound_ticket(&key) {
                requeued.extend(self.scheduler.finish_inbound(key, ok)?);
                applied = true;
            }
        }
        if applied {
            for incoming in self
                .pending
                .iter_mut()
                .chain(self.parked.iter_mut().map(|(incoming, _)| incoming))
            {
                if matches!(
                    incoming.blocked,
                    Some(AdmissionBlock::Capacity(_) | AdmissionBlock::StoreInbound)
                ) {
                    incoming.blocked = None;
                }
            }
            for handle in requeued {
                self.requeue(handle, false);
            }
        }
        Ok(applied)
    }

    fn service_store_inner(
        &mut self,
        publish_metrics: bool,
        narrow_mode: Option<(usize, &dp_ep_runtime::DualModeIngress)>,
    ) -> Result<(bool, Option<flare_selene::StoreStats>)> {
        self.scheduler
            .advance_to(super::observation::monotonic_ns())?;
        let Some(store) = self.store.as_mut() else {
            return Ok((false, None));
        };
        use flare_selene::{PublishedCheckpoint, StoreEvent, StoreOutcome, StoreReason};
        let mut events = Vec::new();
        store.poll(&mut events)?;
        let mut progress = !events.is_empty();
        let mut requeued = Vec::new();
        let mut released = false;
        let mut fetched = false;
        for event in events {
            match event {
                StoreEvent::Stored {
                    checkpoint, result, ..
                } => {
                    if let Err(error) = &result {
                        eprintln!(
                            "HOST_CACHE_STORE_ERROR checkpoint={} error={error}",
                            checkpoint.value()
                        );
                    }
                    self.metrics.host_retry_abandoned[5]
                        .fetch_add(u64::from(result.is_err()), Ordering::Relaxed);
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                }
                StoreEvent::Deferred { checkpoint, reason } => {
                    self.scheduler.unpin_checkpoint(checkpoint)?;
                    released = true;
                    if !self.deferred_stores.iter().any(|(id, _)| *id == checkpoint) {
                        self.deferred_stores.push((checkpoint, reason));
                    }
                }
                StoreEvent::Fetched { key, result } => {
                    self.row_restore_latency.finish(&key, result.is_ok());
                    if let Some((rank, dual)) = narrow_mode {
                        let (tracked, all_done) =
                            dual.record_narrow_fetch_done_if_tracked(rank, key, result.is_ok());
                        if tracked {
                            // Hold `finish_inbound` until `decide_narrow_leader` latches
                            // completion across all `W` ranks in lockstep.
                            progress |= all_done;
                            continue;
                        }
                    }
                    requeued.extend(self.scheduler.finish_inbound(key, result.is_ok())?);
                    // A ticket without waiters can become an evictable checkpoint without
                    // changing free counts. Its completion must still wake admissions.
                    released = true;
                    fetched = true;
                }
                StoreEvent::ExportRequested {
                    export,
                    key,
                    begin_tokens,
                    want_row,
                    ..
                } => {
                    let is_sleeping = self
                        .sleep_state
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .is_sleeping;
                    if self.draining_for_sleep || is_sleeping {
                        store.export_refused(export, flare_selene::ExportRefusal::Busy);
                    } else {
                        let next = next_admission(&self.scheduler, &self.parked, &self.pending);
                        serve_export(
                            &mut self.scheduler,
                            store.as_mut(),
                            &mut self.exports,
                            next,
                            export,
                            (key, begin_tokens, want_row),
                        )?;
                    }
                }
                StoreEvent::ExportEnded { export } => {
                    // A second end for the same export finds nothing: one unpin.
                    if let Some(id) = self.exports.remove(&export) {
                        self.scheduler.unpin_checkpoint(id)?;
                        released = true;
                    }
                }
            }
        }
        // Eviction notices precede the next `store`, so a pool never learns of a
        // replacement before the removal it replaces.
        for evicted in self.scheduler.take_evictions() {
            store.evicted(evicted.key, evicted.heir.as_ref());
        }
        if self.scheduler.take_evictions_lost() {
            store.evictions_lost();
        }
        for key in self.scheduler.take_reused() {
            store.reused(key);
        }
        if released || fetched {
            for incoming in self
                .pending
                .iter_mut()
                .chain(self.parked.iter_mut().map(|(incoming, _)| incoming))
            {
                let clear = match incoming.blocked {
                    Some(AdmissionBlock::Capacity(_)) => released,
                    Some(AdmissionBlock::StoreInbound) => fetched,
                    Some(AdmissionBlock::InFlightPrefix { .. }) | None => false,
                };
                if clear {
                    incoming.blocked = None;
                }
            }
        }
        struct PendingStore {
            publication: PublishedCheckpoint,
            prior_retry: Option<StoreReason>,
            fresh: bool,
        }
        struct Pending {
            list: Vec<PendingStore>,
            at: HashMap<crate::cache::CheckpointId, usize>,
        }
        impl Pending {
            fn new() -> Self {
                Self {
                    list: Vec::new(),
                    at: HashMap::new(),
                }
            }

            fn claim(
                &mut self,
                publication: PublishedCheckpoint,
                prior_retry: Option<StoreReason>,
                fresh: bool,
            ) {
                match self.at.entry(publication.id) {
                    Entry::Vacant(entry) => {
                        entry.insert(self.list.len());
                        self.list.push(PendingStore {
                            publication,
                            prior_retry,
                            fresh,
                        });
                    }
                    Entry::Occupied(entry) => {
                        let pending = &mut self.list[*entry.get()];
                        pending.publication = publication;
                        pending.fresh |= fresh;
                        if prior_retry.is_some() {
                            pending.prior_retry = prior_retry;
                        }
                    }
                }
            }
        }

        let skip_narrow_peer_publish = narrow_mode
            .is_some_and(|(rank, dual)| dual.shared_host_store() && rank != 0);
        if skip_narrow_peer_publish {
            // Rank 0 owns publishing identical Narrow checkpoints into the single
            // shared host store; peer ranks discard duplicate publication notices
            // without pinning GPU cache slots or issuing redundant D2H copies.
            let _ = self.scheduler.take_publications();
            let latest_stats = store.stats();
            self.store_outbound_in_flight = latest_stats.outbound_in_flight;
            self.store_progress = latest_stats.progress;
            for handle in requeued {
                self.requeue(handle, false);
            }
            return Ok((progress, Some(latest_stats)));
        }

        let store_stats = store.stats();
        let current_progress = store_stats.progress;
        self.store_outbound_in_flight = store_stats.outbound_in_flight;
        let retry = current_progress != self.store_progress;
        self.store_progress = current_progress;
        let mut pending = Pending::new();
        for publication in self.scheduler.take_publications() {
            pending.claim(publication, None, true);
        }
        let mut waiting = Vec::new();
        let mut seen_waiting = HashSet::new();
        for (id, reason) in self.deferred_stores.drain(..) {
            if let Some(&idx) = pending.at.get(&id) {
                pending.list[idx].prior_retry = Some(reason);
                continue;
            }
            if let Some(publication) = self.scheduler.publication(id) {
                if retry {
                    pending.claim(publication, Some(reason), false);
                } else if seen_waiting.insert(id) {
                    waiting.push((id, reason));
                }
            } else {
                self.metrics
                    .host_retry_abandoned[reason as usize]
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let resources = CopyoutResources {
            completed: self.scheduler.completed(),
            scheduler: self.scheduler.stats(),
            exports: self.exports.len(),
            next: next_admission(&self.scheduler, &self.parked, &self.pending)
                .map(|next| (next.prompt_tokens, next.max_new_tokens, next.growable)),
        };
        let retry_copyouts = retry || progress || self.copyout_resources != Some(resources);
        self.copyout_resources = Some(resources);
        let deferred_copyouts = std::mem::take(&mut self.deferred_copyouts);
        let prev_deferred_copyouts: HashSet<crate::cache::CheckpointId> =
            deferred_copyouts.iter().copied().collect();
        let mut seen_copyouts = HashSet::new();
        for id in deferred_copyouts {
            if !pending.at.contains_key(&id)
                && !seen_waiting.contains(&id)
                && let Some(publication) = self.scheduler.publication(id)
            {
                if retry_copyouts {
                    pending.claim(publication, None, false);
                } else if seen_copyouts.insert(id) {
                    self.deferred_copyouts.push(id);
                }
            }
        }
        for PendingStore {
            mut publication,
            prior_retry,
            fresh,
        } in pending.list
        {
            if !fresh
                && prior_retry == Some(StoreReason::Slabs)
                && !store.can_retry_slabs(&publication)
            {
                if seen_waiting.insert(publication.id) {
                    waiting.push((publication.id, StoreReason::Slabs));
                }
                continue;
            }
            let next = next_admission(&self.scheduler, &self.parked, &self.pending);
            if !self.scheduler.export_fits(publication.id, next) {
                if !prev_deferred_copyouts.contains(&publication.id) {
                    self.metrics
                        .copyout_headroom_deferrals
                        .fetch_add(1, Ordering::Relaxed);
                    progress = true;
                }
                if seen_copyouts.insert(publication.id) {
                    self.deferred_copyouts.push(publication.id);
                }
                continue;
            }
            let c = publication.key.consumed_tokens;
            publication.prefill_saved_ns = estimated_prefill_saved_ns(
                &self.scheduler,
                c as usize,
                0,
                c,
                false,
                &[],
                &[],
                self.prefill_rate,
            );
            for evicted in self.scheduler.compacted_ancestors(publication.id) {
                store.compacted(evicted, publication.key);
            }
            self.scheduler.pin_checkpoint(publication.id)?;
            let outcome = store.store(&publication);
            if self.scheduler.submitted_reoffer(
                publication.id,
                matches!(outcome, Ok(StoreOutcome::Retry(_))),
            ) {
                self.metrics
                    .host_reoffer_calls
                    .fetch_add(1, Ordering::Relaxed);
                if matches!(outcome, Ok(StoreOutcome::Present)) {
                    self.metrics
                        .host_reoffer_present
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            if !matches!(outcome, Ok(StoreOutcome::Queued)) {
                self.scheduler.unpin_checkpoint(publication.id)?;
            }
            if let Err(error) = &outcome {
                eprintln!(
                    "HOST_CACHE_STORE_SUBMIT_ERROR checkpoint={} error={error}",
                    publication.id.value()
                );
            }
            if let Ok(outcome) = outcome {
                self.metrics.host_store_outcome(outcome);
                match outcome {
                    StoreOutcome::Queued => {
                        self.store_outbound_in_flight += 1;
                        progress = true;
                    }
                    StoreOutcome::Present
                    | StoreOutcome::Oversize
                    | StoreOutcome::Unprofitable => {
                        progress = true;
                    }
                    StoreOutcome::Retry(reason) => {
                        if prior_retry != Some(reason) {
                            progress = true;
                        }
                        if seen_waiting.insert(publication.id) {
                            waiting.push((publication.id, reason));
                        }
                        continue;
                    }
                }
                if outcome == StoreOutcome::Oversize {
                    self.metrics.host_retry_abandoned[4].fetch_add(1, Ordering::Relaxed);
                } else if outcome != StoreOutcome::Unprofitable && prior_retry.is_some() {
                    self.metrics
                        .host_retry_success
                        .fetch_add(1, Ordering::Relaxed);
                }
            } else {
                progress = true;
                self.metrics.host_retry_abandoned[5].fetch_add(1, Ordering::Relaxed);
            }
        }
        self.deferred_stores = waiting;
        // Store gauges change without events, so they are refreshed every pass.
        let latest_stats = store.stats();
        if publish_metrics {
            self.metrics.store(latest_stats);
        }
        for handle in requeued {
            self.requeue(handle, false);
        }
        Ok((progress, Some(latest_stats)))
    }

    /// Reuse the ordinary admission path when an answer beats the first prefill.
    fn retry_late_pool_answers(&mut self) -> Result<bool> {
        use flare_selene::pool::LookupState;
        let mut progress = false;
        for slot in 0..self.active.len() {
            let Some(active) = self.active[slot].as_mut() else {
                continue;
            };
            let Some(ticket) = active.incoming.pool_lookup.as_ref() else {
                continue;
            };
            let live = self.scheduler.request(active.request)?;
            let eligible = matches!(
                live.phase,
                RequestPhase::Initialize | RequestPhase::Restore | RequestPhase::Prefill
            ) && live.consumed_tokens == live.reused_prompt_tokens()
                && live.generated_tokens == 0
                && !(live.phase == RequestPhase::Prefill
                    && live.last_use() > self.scheduler.completed())
                && active.incoming.prompt.conditioned_inputs.is_empty();
            let state = ticket.state();
            if !eligible || matches!(state, LookupState::None) {
                active.incoming.clear_pool_lookup();
                continue;
            }
            let LookupState::Ready(answer) = state else {
                continue;
            };
            if !answer
                .candidates
                .iter()
                .any(|candidate| candidate.plan.key.consumed_tokens > live.reused_prompt_tokens())
            {
                active.incoming.clear_pool_lookup();
                continue;
            }
            // Initialization or restoration may still own the slot.
            if live.last_use() > self.scheduler.completed() {
                continue;
            }
            let handle = active.request;
            active.checkpoint_accounting = live.checkpoint_accounting();
            self.scheduler.cancel(handle)?;
            self.requeue(handle, true);
            progress = true;
        }
        Ok(progress)
    }

    /// Return a retired request to the front of the queue for another admission.
    fn requeue(&mut self, handle: RequestHandle, host_lookup: bool) {
        let slot = handle.slot as usize;
        if !self.active[slot]
            .as_ref()
            .is_some_and(|active| active.request == handle)
        {
            return;
        }
        let (active, reasoning_config) = self
            .take_active_slot_with_reasoning_config(slot)
            .unwrap();
        let mut incoming = active.incoming;
        incoming.host_lookup = host_lookup;
        if !host_lookup {
            incoming.clear_pool_lookup();
        }
        incoming.readmitted = true;
        self.parked.push_front((
            incoming,
            Parked {
                checkpoint_accounting: active.checkpoint_accounting,
                last_token: active.last_token,
                stops: active.stops,
                text_stops: active.text_stops,
                carried: active.carried,
                held_logprobs: active.held_logprobs,
                reasoning: active.reasoning,
                reasoning_config,
                downshift_readmitted: false,
            },
        ));
    }

    fn observe_prefill_rate(
        &mut self,
        step: &ScheduledStep,
        tokens: u64,
        timing: crate::execution::ExecutionTiming,
    ) {
        let capacity = step.token_capacity as u64;
        if !step.kind.is_prefill()
            || step.lanes.len() != 1
            || capacity == 0
            || (step.lanes[0].tokens as u64).saturating_mul(2) < capacity
        {
            return;
        }
        let Some(duration_ns) = crate::scheduler::observed_duration_ns(timing)
            .or((timing.wall_ns > 0).then_some(timing.wall_ns))
        else {
            return;
        };
        let seconds = duration_ns as f64 * 1e-9;
        if tokens > 0 && seconds > 0.0 {
            self.prefill_rate = 0.8 * self.prefill_rate + 0.2 * (tokens as f64 / seconds);
        }
    }

    fn fail_all(&self, error: &Error) {
        for request in self.active.iter().flatten() {
            request.incoming.fail(error.clone());
        }
        for (request, _) in &self.parked {
            request.fail(error.clone());
        }
        for request in &self.pending {
            request.fail(error.clone());
        }
        while let Ok(group) = self.receiver.try_recv() {
            for request in group {
                request.fail(error.clone());
            }
        }
    }
}

/// The request admission would take next, as the export headroom check sees it:
/// the first eligible one, parked before pending, as the admission loop picks.
fn next_admission(
    scheduler: &RequestScheduler,
    parked: &VecDeque<(Incoming, Parked<'_>)>,
    pending: &VecDeque<Incoming>,
) -> Option<crate::scheduler::NextAdmission> {
    let resources = (
        scheduler.completed(),
        scheduler.free_page_count(),
        scheduler.free_snapshot_count(),
        scheduler.free_slot_count(),
    );
    parked
        .iter()
        .map(|(incoming, _)| incoming)
        .chain(pending)
        .find(|incoming| {
            !incoming
                .blocked
                .is_some_and(|block| block.is_blocked(resources, scheduler))
        })
        .map(|incoming| crate::scheduler::NextAdmission {
            prompt_tokens: incoming.prompt.tokens.len(),
            max_new_tokens: incoming.prompt.max_new_tokens,
            growable: true,
        })
}

/// Answers one export request in the iteration it arrived: validate, check
/// headroom, pin, then describe the chain to the store. Nothing is pinned after
/// a refusal, and the pin is recorded before the store hears of the export.
fn serve_export(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    exports: &mut HashMap<flare_selene::ExportId, crate::cache::CheckpointId>,
    next: Option<crate::scheduler::NextAdmission>,
    export: flare_selene::ExportId,
    (key, begin_tokens, want_row): (crate::cache::PrefixKey, u64, bool),
) -> Result<()> {
    use flare_selene::ExportRefusal;
    let refuse = |store: &mut dyn flare_selene::HostStore, reason| {
        store.export_refused(export, reason);
        Ok(())
    };
    if exports.contains_key(&export) {
        return refuse(store, ExportRefusal::Busy);
    }
    let id = match scheduler.checkpoint_by_key(&key) {
        Ok(id) => id,
        Err(reason) => return refuse(store, reason),
    };
    let Some(chain) = scheduler.export_chain(id, begin_tokens, want_row) else {
        return refuse(store, ExportRefusal::ChainGap);
    };
    if !scheduler.export_fits(id, next) {
        return refuse(store, ExportRefusal::NoHeadroom);
    }
    scheduler.pin_checkpoint(id)?;
    exports.insert(export, id);
    if store.export_pinned(export, chain).is_err() {
        // The store will not serve it and sends no end: release the pin here.
        exports.remove(&export);
        scheduler.unpin_checkpoint(id)?;
    }
    Ok(())
}

fn issue_pool_lookup(incoming: &mut Incoming, store: &mut dyn flare_selene::HostStore) {
    // Drop any previous ticket before requesting a replacement so a full lookup
    // registry releases its slot before admitting the replacement lookup.
    drop(incoming.pool_lookup.take());
    let plan = incoming.pool_plan.as_ref().unwrap();
    incoming.pool_lookup = store.begin_lookup(plan.history(), plan.resident_tokens());
    incoming.pool_lookup_started = incoming.pool_lookup.as_ref().and_then(|ticket| {
        matches!(ticket.state(), flare_selene::pool::LookupState::Pending)
            .then(std::time::Instant::now)
    });
}

fn begin_pool_lookup(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    incoming: &mut Incoming,
) -> bool {
    if !incoming.host_lookup || incoming.prompt_scored < incoming.prompt_score_end {
        return false;
    }
    let retry = incoming.pool_lookup.as_ref().is_some_and(|ticket| {
        matches!(ticket.state(), flare_selene::pool::LookupState::None)
    });
    if incoming.pool_plan.is_some() && !retry {
        let Some(ticket_resident) = incoming
            .pool_lookup
            .as_ref()
            .map(flare_selene::pool::LookupTicket::resident)
        else {
            // Arrived as a full GPU hit (or dropped a twice-shrunk ticket): refresh the
            // queued plan and issue a pool lookup if the GPU prefix was evicted while
            // waiting, unless a replacement lookup was already spent.
            if incoming.pool_lookup_reissued {
                return false;
            }
            let needs_lookup = {
                let plan = incoming.pool_plan.as_mut().unwrap();
                if scheduler.refresh_admission_plan_in_place(plan).is_err() {
                    return false;
                }
                plan.resident_tokens() < plan.history().token_count()
            };
            if needs_lookup {
                issue_pool_lookup(incoming, store);
            }
            return true;
        };
        if ticket_resident == 0 {
            return false;
        }
        let plan = incoming.pool_plan.as_mut().unwrap();
        if scheduler.refresh_admission_plan_in_place(plan).is_err() {
            return false;
        }
        if ticket_resident > plan.resident_tokens() {
            if !incoming.pool_lookup_reissued {
                incoming.pool_lookup_reissued = true;
                issue_pool_lookup(incoming, store);
            } else {
                drop(incoming.pool_lookup.take());
                incoming.pool_lookup_started = None;
            }
        }
        return true;
    }
    if let Some(plan) = incoming.pool_plan.as_mut() {
        if scheduler.refresh_admission_plan_in_place(plan).is_err() {
            return false;
        }
    } else {
        let Ok(plan) = scheduler.plan_admission_with_core_parameters(
            &incoming.spec(false),
            &incoming.prompt.core_parameters,
        ) else {
            return false;
        };
        incoming.pool_plan = Some(plan);
    }
    if incoming.pool_plan.as_ref().unwrap().resident_tokens() < incoming.prompt.tokens.len() as u64
    {
        issue_pool_lookup(incoming, store);
    }
    true
}

#[cfg(test)]
fn assert_cached_plan_lookup_parity(
    scheduler: &RequestScheduler,
    plan: &crate::scheduler::AdmissionPlan,
) {
    let live = scheduler
        .cache()
        .lookup(plan.history())
        .expect("cached pending plan history matches scheduler cache");
    assert_eq!(
        plan.lookup(),
        &live,
        "cached admission plan ready_generation skipped refresh on stale cache state"
    );
}

fn admit_with_checkpoint_accounting(
    scheduler: &mut RequestScheduler,
    spec: RequestSpec,
    core_parameters: &crate::model::CoreParameters,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
) -> Result<RequestHandle> {
    let plan = scheduler.plan_admission_with_core_parameters(&spec, core_parameters)?;
    Ok(scheduler.admit_planned_with_checkpoint_accounting(spec, plan, None, accounting)?.handle)
}

/// Estimated GPU prefill nanoseconds saved by starting at `candidate_tokens` instead of
/// `resident_tokens`. Uses the scheduler's read-only graph-timing model when measured,
/// falling back to `gained / fallback_prefill_rate` only while prefill costs are cold.
#[allow(clippy::too_many_arguments)]
fn estimated_prefill_saved_ns(
    scheduler: &RequestScheduler,
    prompt_len: usize,
    resident_tokens: u64,
    candidate_tokens: u64,
    prompt_logprobs: bool,
    prefill_spans: &[std::ops::Range<usize>],
    conditioned_inputs: &[crate::scheduler::ConditionedInput],
    fallback_prefill_rate: f64,
) -> u64 {
    scheduler
        .estimate_prefill_delta_ns(
            prompt_len,
            resident_tokens as usize,
            candidate_tokens as usize,
            prompt_logprobs,
            prefill_spans,
            conditioned_inputs,
        )
        .unwrap_or_else(|| {
            let gained = candidate_tokens.saturating_sub(resident_tokens);
            ((gained as f64 / fallback_prefill_rate.max(1.0)) * 1e9) as u64
        })
}

/// Estimated GPU prefill seconds saved by starting at `candidate_tokens` instead of
/// `resident_tokens`.
fn estimated_prefill_saved_seconds(
    scheduler: &RequestScheduler,
    spec: &RequestSpec,
    prefill_spans: &[std::ops::Range<usize>],
    conditioned_inputs: &[crate::scheduler::ConditionedInput],
    resident_tokens: u64,
    candidate_tokens: u64,
    fallback_prefill_rate: f64,
) -> f64 {
    estimated_prefill_saved_ns(
        scheduler,
        spec.prompt.len(),
        resident_tokens,
        candidate_tokens,
        spec.prompt_logprobs,
        prefill_spans,
        conditioned_inputs,
        fallback_prefill_rate,
    ) as f64
        * 1e-9
}

fn conditioned_inputs_from_images(
    images: &[crate::frontend::images::PreparedImageInput],
) -> Vec<crate::scheduler::ConditionedInput> {
    images
        .iter()
        .map(crate::frontend::images::PreparedImageInput::conditioned_input)
        .collect()
}

struct HostAdmissionProbe<'w, 'a> {
    spec: RequestSpec,
    prefill_spans: &'a [std::ops::Range<usize>],
    conditioned_images: &'a [crate::frontend::images::PreparedImageInput],
    core_parameters: &'a crate::model::CoreParameters,
    pool_lookup: Option<&'a flare_selene::pool::LookupTicket>,
    queued_plan: Option<&'a crate::scheduler::AdmissionPlan>,
    owned_plan: &'a mut Option<(crate::scheduler::AdmissionPlan, u64)>,
    plan_refreshed: bool,
    accounting: Option<crate::scheduler::CheckpointAccounting>,
    coalesce: Option<(
        &'a [Option<Active<'w>>],
        &'a [usize],
        bool,
        usize,
        &'a Prompt,
    )>,
    #[cfg(test)]
    verify_cached_plan_parity: bool,
}

/// Plan the admission, look the history up in the host store above the GPU
/// checkpoint, and start a restore when the transfer beats recomputation.
///
/// Deferring behind an active in-flight prefix leader (`DeferredInFlightPrefix`)
/// returns before recording host-lookup metrics or `store.reused(key)`, matching
/// `DeferredStoreInbound` and non-store prefix coalescing so lookup metrics and
/// reuse notifications fire once per admitted request (including when a deferred
/// follower later admits on a full GPU prefix hit).
fn admit_with_host_store(
    scheduler: &mut RequestScheduler,
    store: &mut dyn flare_selene::HostStore,
    probe: HostAdmissionProbe<'_, '_>,
    prefill_rate: f64,
    row_restore_latency: &mut RowRestoreLatency,
    metrics: &super::metrics::Metrics,
    restore_wait: &mut RestoreWait,
) -> Result<HostAdmission> {
    let HostAdmissionProbe {
        spec,
        prefill_spans,
        conditioned_images,
        core_parameters,
        pool_lookup,
        queued_plan,
        owned_plan,
        plan_refreshed,
        accounting,
        coalesce,
        #[cfg(test)]
        verify_cached_plan_parity,
    } = probe;
    let current_ready_gen = scheduler.cache().ready_generation();
    let (plan, plan_gen) = if let Some(plan) = queued_plan {
        if plan_refreshed {
            (plan.clone(), current_ready_gen)
        } else {
            let mut plan = plan.clone();
            scheduler.refresh_admission_plan_in_place(&mut plan)?;
            (plan, current_ready_gen)
        }
    } else if let Some((mut plan, mut plan_gen)) = owned_plan.take() {
        if !plan_refreshed || plan_gen != current_ready_gen {
            match scheduler.refresh_admission_plan_in_place(&mut plan) {
                Ok(()) => {
                    plan_gen = current_ready_gen;
                    (plan, plan_gen)
                }
                Err(_) => (
                    scheduler.plan_admission_with_core_parameters(&spec, core_parameters)?,
                    current_ready_gen,
                ),
            }
        } else {
            #[cfg(test)]
            if verify_cached_plan_parity {
                assert_cached_plan_lookup_parity(scheduler, &plan);
            }
            (plan, plan_gen)
        }
    } else {
        (
            scheduler.plan_admission_with_core_parameters(&spec, core_parameters)?,
            current_ready_gen,
        )
    };
    let return_owned_plan = queued_plan.is_none();
    let reused = (plan.resident_tokens() != 0)
        .then(|| plan.history().key_at(plan.resident_tokens()))
        .flatten();
    let result = (|| {
        use crate::offload::LookupOutcome;
        if plan.resident_tokens() == plan.history().token_count() {
            let admitted =
                match scheduler.admit_planned_or_return(spec, plan, None, accounting.clone()) {
                    Ok(admitted) => admitted,
                    Err((error, maybe_plan)) => {
                        if return_owned_plan
                            && matches!(error, Error::Admission(AdmissionError::Capacity(_)))
                            && let Some(plan) = maybe_plan
                        {
                            *owned_plan = Some((plan, plan_gen));
                        }
                        return Err(error);
                    }
                };
            return Ok(HostAdmission::Admitted(admitted.handle, None, None));
        }
        let conditioned_inputs = conditioned_inputs_from_images(conditioned_images);
        let mut outcome = LookupOutcome::NoMatch;
        let mut before = u64::MAX;
        let mut cost_samples = Vec::new();
        let selected = loop {
            let Some(hit) =
                store.lookup_for(pool_lookup, plan.history(), plan.resident_tokens(), before)
            else {
                break None;
            };
            let missing_tokens = hit.consumed_tokens.saturating_sub(plan.resident_tokens());
            let prefill_saved_seconds = estimated_prefill_saved_seconds(
                scheduler,
                &spec,
                prefill_spans,
                &conditioned_inputs,
                plan.resident_tokens(),
                hit.consumed_tokens,
                prefill_rate,
            );
            let source = row_restore_source(&hit);
            let transfer_seconds = if hit.pages == 0 {
                hit.estimated_seconds
                    .max(row_restore_latency.estimate_seconds(source))
            } else {
                hit.estimated_seconds
            };
            cost_samples.push((missing_tokens, transfer_seconds, prefill_saved_seconds));
            if flare_selene::worth_restore(transfer_seconds, prefill_saved_seconds) {
                break Some((hit, source, transfer_seconds, prefill_saved_seconds));
            }
            // A slow pooled row-only source can be ranked ahead of an affordable local copy
            // at the same endpoint. Check the local store before shrinking `before` past it.
            if hit.pooled
                && hit.pages == 0
                && let Some(local_hit) =
                    store.lookup(plan.history(), plan.resident_tokens(), before)
                && !local_hit.pooled
                && local_hit.consumed_tokens == hit.consumed_tokens
            {
                let local_source = row_restore_source(&local_hit);
                let local_transfer_seconds = if local_hit.pages == 0 {
                    local_hit
                        .estimated_seconds
                        .max(row_restore_latency.estimate_seconds(local_source))
                } else {
                    local_hit.estimated_seconds
                };
                cost_samples.push((
                    missing_tokens,
                    local_transfer_seconds,
                    prefill_saved_seconds,
                ));
                if flare_selene::worth_restore(local_transfer_seconds, prefill_saved_seconds) {
                    break Some((
                        local_hit,
                        local_source,
                        local_transfer_seconds,
                        prefill_saved_seconds,
                    ));
                }
            }
            outcome = LookupOutcome::CostRejected;
            before = hit.consumed_tokens;
        };
        let record_cost_samples = |samples: &[(u64, f64, f64)]| {
            for &(missing, transfer, saved) in samples {
                metrics.host_lookup_cost(missing, transfer, saved);
            }
        };
        let Some((hit, source, transfer_seconds, prefill_saved_seconds)) = selected else {
            if let Some((active, leader_slots, can_publish, page_tokens, prompt)) = coalesce
                && let Some((leader, target_tokens)) = prefix_coalesce::find_leader_in_slots(
                    active,
                    leader_slots,
                    scheduler,
                    can_publish,
                    page_tokens,
                    prompt,
                    plan.resident_tokens() as usize,
                    None,
                )
            {
                if return_owned_plan {
                    *owned_plan = Some((plan, plan_gen));
                }
                return Ok(HostAdmission::DeferredInFlightPrefix {
                    leader,
                    target_tokens,
                });
            }
            let handle =
                match scheduler.admit_planned_or_return(spec, plan, None, accounting.clone()) {
                    Ok(admitted) => admitted.handle,
                    Err((error, maybe_plan)) => {
                        if return_owned_plan
                            && matches!(error, Error::Admission(AdmissionError::Capacity(_)))
                            && let Some(plan) = maybe_plan
                        {
                            *owned_plan = Some((plan, plan_gen));
                        }
                        return Err(error);
                    }
                };
            // Lookups and cost histograms count once per admitted request, not per waiting probe.
            record_cost_samples(&cost_samples);
            scheduler.record_host_lookup();
            return Ok(HostAdmission::Admitted(handle, Some(outcome), None));
        };
        if !scheduler.has_inbound_ticket(&hit.key) && !store.can_fetch(&hit) {
            if store.inbound_in_flight() > 0
                && restore_wait.defer(transfer_seconds, prefill_saved_seconds)
            {
                if return_owned_plan {
                    *owned_plan = Some((plan, plan_gen));
                }
                return Ok(HostAdmission::DeferredStoreInbound);
            }
            if let Some((active, leader_slots, can_publish, page_tokens, prompt)) = coalesce
                && let Some((leader, target_tokens)) = prefix_coalesce::find_leader_in_slots(
                    active,
                    leader_slots,
                    scheduler,
                    can_publish,
                    page_tokens,
                    prompt,
                    plan.resident_tokens() as usize,
                    None,
                )
            {
                if return_owned_plan {
                    *owned_plan = Some((plan, plan_gen));
                }
                return Ok(HostAdmission::DeferredInFlightPrefix {
                    leader,
                    target_tokens,
                });
            }
            restore_wait.retry_at = None;
            let handle =
                match scheduler.admit_planned_or_return(spec, plan, None, accounting.clone()) {
                    Ok(admitted) => admitted.handle,
                    Err((error, maybe_plan)) => {
                        if return_owned_plan
                            && matches!(error, Error::Admission(AdmissionError::Capacity(_)))
                            && let Some(plan) = maybe_plan
                        {
                            *owned_plan = Some((plan, plan_gen));
                        }
                        return Err(error);
                    }
                };
            record_cost_samples(&cost_samples);
            scheduler.record_host_lookup();
            return Ok(HostAdmission::Admitted(
                handle,
                Some(LookupOutcome::EnqueueRejected),
                None,
            ));
        }
        let inbound = crate::scheduler::InboundRequest {
            key: hit.key,
            consumed_tokens: hit.consumed_tokens,
            pages: hit.pages,
        };
        let admitted = match scheduler.admit_planned_or_return(
            spec.clone(),
            plan,
            Some(inbound),
            accounting.clone(),
        ) {
            Ok(admitted) => admitted,
            Err((Error::Admission(AdmissionError::Capacity(failure)), maybe_plan)) => {
                // Resource holders may release snapshot backing without another admission.
                // Bound that wait by the same restore advantage used for fetch gating.
                if scheduler.resources_in_flight()
                    && restore_wait.defer(transfer_seconds, prefill_saved_seconds)
                {
                    if return_owned_plan && let Some(plan) = maybe_plan {
                        *owned_plan = Some((plan, plan_gen));
                    }
                    return Err(Error::Admission(AdmissionError::Capacity(failure)));
                }
                restore_wait.retry_at = None;
                let handle = if let Some(mut plan) = maybe_plan {
                    // Reuse the already-built `PrefixHistory` after refreshing its GPU
                    // lookup against any evictions performed during `ensure_resources`.
                    let post_gen = scheduler.cache().ready_generation();
                    let (plan, plan_gen) = if post_gen != plan_gen {
                        match scheduler.refresh_admission_plan_in_place(&mut plan) {
                            Ok(()) => (plan, post_gen),
                            Err(_) => (
                                scheduler.plan_admission_with_core_parameters(
                                    &spec,
                                    core_parameters,
                                )?,
                                post_gen,
                            ),
                        }
                    } else {
                        #[cfg(test)]
                        if verify_cached_plan_parity {
                            assert_cached_plan_lookup_parity(scheduler, &plan);
                        }
                        (plan, plan_gen)
                    };
                    match scheduler.admit_planned_or_return(spec, plan, None, accounting.clone()) {
                        Ok(admitted) => admitted.handle,
                        Err((error, maybe_plan)) => {
                            if return_owned_plan
                                && matches!(error, Error::Admission(AdmissionError::Capacity(_)))
                                && let Some(plan) = maybe_plan
                            {
                                *owned_plan = Some((plan, plan_gen));
                            }
                            return Err(error);
                        }
                    }
                } else {
                    admit_with_checkpoint_accounting(
                        scheduler,
                        spec,
                        core_parameters,
                        accounting.clone(),
                    )?
                };
                record_cost_samples(&cost_samples);
                scheduler.record_host_lookup();
                return Ok(HostAdmission::Admitted(
                    handle,
                    Some(LookupOutcome::CapacityRejected),
                    None,
                ));
            }
            Err((error, _maybe_plan)) => return Err(error),
        };
        record_cost_samples(&cost_samples);
        scheduler.record_host_lookup();
        let Some(ticket) = admitted.ticket else {
            return Ok(HostAdmission::Admitted(
                admitted.handle,
                Some(LookupOutcome::Admitted),
                None,
            ));
        };
        let key = ticket.key;
        let row_only = hit.pages == 0;
        let local_dram_inbound =
            (hit.tier == flare_selene::Tier::Dram && !hit.pooled).then_some(key);
        let admitted_accounting = scheduler.request(admitted.handle)?.checkpoint_accounting();
        if row_only {
            row_restore_latency.start(key, source);
        }
        if store.fetch(hit, ticket).is_err() {
            if row_only {
                row_restore_latency.finish(&key, false);
            }
            // No event follows a rejected fetch; this request is the ticket's only
            // waiter, so retire it and admit the request again without the store.
            scheduler.finish_inbound(key, false)?;
            return admit_with_checkpoint_accounting(
                scheduler,
                spec,
                core_parameters,
                Some(admitted_accounting),
            )
            .map(|handle| {
                HostAdmission::Admitted(handle, Some(LookupOutcome::EnqueueRejected), None)
            });
        }
        Ok(HostAdmission::Admitted(
            admitted.handle,
            Some(LookupOutcome::Admitted),
            local_dram_inbound,
        ))
    })();
    if matches!(result, Ok(HostAdmission::Admitted(..))) && let Some(key) = reused {
        store.reused(key);
    }
    result
}

fn clear_active_entry<'a>(
    active: &mut [Option<Active<'a>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
    slot: usize,
) -> Option<Active<'a>> {
    admissions[slot] = None;
    let removed = active[slot].take()?;
    // When the worker already delivered `prepared_image`, no reply remains in flight to
    // clear `preparing_image`, so releasing the slot must release the global preparation slot.
    // When `prepared_image` is `None`, any in-flight worker reply clears `preparing_image`
    // once drained by `complete_image_preparation`.
    if removed.prepared_image.is_some() {
        *preparing_image = None;
    }
    Some(removed)
}

fn cancel_stopped(
    stopped: &[RequestHandle],
    scheduler: &mut RequestScheduler,
    active: &mut [Option<Active<'_>>],
    admissions: &mut [Option<crate::model::Admission>],
    preparing_image: &mut Option<RequestHandle>,
) -> Result<()> {
    for (index, &handle) in stopped.iter().enumerate() {
        // Several tokens from one completion can encounter the same poisoned grammar.
        if stopped[..index].contains(&handle) {
            continue;
        }
        scheduler.cancel(handle)?;
        clear_active_entry(active, admissions, preparing_image, handle.slot as usize);
    }
    Ok(())
}

fn validate_sampling_admissions(
    step: &ScheduledStep,
    admissions: &[Option<crate::model::Admission>],
) -> Result<()> {
    if !step.kind.samples() {
        return Ok(());
    }
    if step.lanes.is_empty() {
        return Err("sampling submission has no request lanes".into());
    }
    for lane in &step.lanes {
        admissions
            .get(lane.request.slot as usize)
            .and_then(Option::as_ref)
            .filter(|admission| admission.handle == lane.request)
            .ok_or("sampling submission lacks its matching admission")?;
    }
    Ok(())
}

fn observe_submission(
    metrics: &super::metrics::Metrics,
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    outstanding: usize,
) -> Result<()> {
    metrics.launched(step.kind);
    let (mut constrained, mut unconstrained) = (false, false);
    for lane in &step.lanes {
        if scheduler.request(lane.request)?.grammar_constrained {
            constrained = true;
        } else {
            unconstrained = true;
        }
    }
    if constrained {
        metrics.constrained_submission(
            outstanding,
            matches!(step.kind, GraphKind::Decode | GraphKind::Speculative) && unconstrained,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Admission, PromptData};
    use crate::scheduler::SchedulerCapabilities;

    #[test]
    fn general_sampler_handles_mixed_positive_temperatures_with_matching_epochs() {
        use crate::scheduler::ScheduledLane;

        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|slot| {
            Some(Admission {
                handle: RequestHandle {
                    slot: slot as u32,
                    generation: 17 + slot as u64,
                },
                sampling: SamplingParameters {
                    temperature: if slot == 0 { 1. } else { 0.5 },
                    top_k: 1,
                    ..Default::default()
                },
                core_parameters: Default::default(),
                max_new_tokens: 16,
                prompt: vec![7],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: crate::model::AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            })
        });
        let lane = |slot: usize| ScheduledLane {
            request: RequestHandle {
                slot: slot as u32,
                generation: 17 + slot as u64,
            },
            start_position: 64,
            tokens: 1,
        };
        for kind in [
            GraphKind::Prefill,
            GraphKind::Decode,
            GraphKind::Resume,
            GraphKind::Speculative,
        ] {
            let mut step = ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
                kind,
                batch_capacity: 4,
                token_capacity: 1,
                mixed: None,
                lanes: vec![lane(3), lane(1)],
                requires_feedback: true,
            };
            validate_sampling_admissions(&step, &admissions).unwrap();
            let before = step.clone();
            step.lanes.push(lane(0));
            validate_sampling_admissions(&step, &admissions).unwrap();
            step.lanes.remove(2);
            assert_eq!(step, before);
            step.lanes.reverse();
            validate_sampling_admissions(&step, &admissions).unwrap();
            step.lanes[0].request.generation += 1;
            assert!(matches!(
                validate_sampling_admissions(&step, &admissions).unwrap_err(),
                Error::Execution(ExecutionError::State(_))
            ));
        }
        let mut step = ScheduledStep { draft_tokens: 0, packed_token_capacity: 0,
            kind: GraphKind::Decode,
            batch_capacity: 1,
            token_capacity: 1,
            mixed: None,
            lanes: vec![lane(0)],
            requires_feedback: false,
        };
        validate_sampling_admissions(&step, &admissions).unwrap();
        admissions[0] = None;
        assert!(validate_sampling_admissions(&step, &admissions).is_err());
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Vision,
        ] {
            step.kind = kind;
            validate_sampling_admissions(&step, &admissions).unwrap();
        }
    }

    #[test]
    fn grammar_metrics_count_submitted_lanes_and_ignore_unconstrained_pipeline_depth() {
        use crate::{cache::Fence, execution::CompletionRecord, scheduler::SchedulerLimits};

        fn submit(
            scheduler: &mut RequestScheduler,
            metrics: &super::super::metrics::Metrics,
            sequence: u64,
            outstanding: usize,
            kind: GraphKind,
        ) -> ScheduledPlan {
            let step = scheduler.phase_plan(kind, None);
            let fence = Fence(sequence * 2);
            scheduler.commit(&step, fence).unwrap();
            observe_submission(metrics, scheduler, &step, outstanding).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            for lane in &step.lanes {
                let live = scheduler.request(lane.request).unwrap();
                let samples = matches!(step.kind, GraphKind::Prefill | GraphKind::Decode);
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: (lane.start_position + lane.tokens as u64) as i64,
                    generated_tokens: live.generated_tokens as i64 + i64::from(samples),
                    token_id: if samples { 17 } else { -1 },
                    status: 1,
                    ..CompletionRecord::default()
                };
            }
            scheduler
                .complete(fence, &records, Default::default())
                .unwrap();
            if step.kind.is_prefill() {
                let capture = scheduler.phase_plan(GraphKind::Snapshot, None);
                assert_eq!(capture.kind, GraphKind::Snapshot);
                let copy_fence = Fence(fence.0 + 1);
                scheduler.commit(&capture, copy_fence).unwrap();
                let mut copies = vec![CompletionRecord::default(); 4];
                for lane in &capture.lanes {
                    let live = scheduler.request(lane.request).unwrap();
                    copies[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: copy_fence.0 as i64,
                        consumed_tokens: live.consumed_tokens as i64,
                        generated_tokens: live.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                scheduler
                    .complete(copy_fence, &copies, Default::default())
                    .unwrap();
            }
            step
        }

        let metrics = super::super::metrics::Metrics::new(0, 0, 0, 16);
        let mut scheduler = RequestScheduler::new(
            [5; 32],
            SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 4,
                snapshots: 40,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                packed_prefill_query_limits: vec![],
                vocabulary: 248320,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&crate::scheduler::tests::duration_graphs(4))
            .unwrap();
        let spec = |token, grammar_constrained| RequestSpec {
            message_boundaries: vec![],
            prompt: vec![token],
            conditioning: vec![],
            max_new_tokens: 20,
            grammar_constrained,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let constrained = scheduler.admit(spec(7, true)).unwrap();
        assert_eq!(
            submit(&mut scheduler, &metrics, 1, 1, GraphKind::Init).kind,
            GraphKind::Init
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 2, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        let only_constrained = submit(&mut scheduler, &metrics, 3, 1, GraphKind::Decode);
        assert_eq!(only_constrained.kind, GraphKind::Decode);
        assert_eq!(only_constrained.lanes.len(), 1);
        assert!(
            metrics
                .render()
                .contains("flare_mixed_grammar_decode_steps_total 0\n")
        );

        for token in [8, 9] {
            scheduler.admit(spec(token, false)).unwrap();
        }
        assert_eq!(
            submit(&mut scheduler, &metrics, 4, 1, GraphKind::Init).kind,
            GraphKind::Init
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 5, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        assert_eq!(
            submit(&mut scheduler, &metrics, 6, 1, GraphKind::Prefill).kind,
            GraphKind::Prefill
        );
        let mixed = submit(&mut scheduler, &metrics, 7, 1, GraphKind::Decode);
        assert_eq!(mixed.kind, GraphKind::Decode);
        assert_eq!(mixed.lanes.len(), 3);
        assert!(
            metrics
                .render()
                .contains("flare_mixed_grammar_decode_steps_total 1\n")
        );
        scheduler.cancel(constrained).unwrap();
        let unconstrained = submit(&mut scheduler, &metrics, 8, 2, GraphKind::Decode);
        assert_eq!(unconstrained.kind, GraphKind::Decode);
        assert_eq!(unconstrained.lanes.len(), 2);
        assert!(!unconstrained.requires_feedback);
        let text = metrics.render();
        assert!(text.contains("flare_mixed_grammar_decode_steps_total 1\n"));
        assert!(text.contains("flare_constrained_max_inflight 1\n"));
        assert!(text.contains("flare_graph_launches_total{kind=\"decode\"} 3\n"));
    }

    fn stream(capacity: usize) -> (Incoming, Generation) {
        let (events, receiver) = async_mpsc::channel(capacity);
        let (admission, admitted) = oneshot::channel();
        let (first_token, first_token_ready) = oneshot::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let failure = Arc::new(Mutex::new(None));
        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
        let outcome = RequestOutcome::new(metrics.clone(), false);
        let incoming = Incoming {
            _capacity: None,
            _rank_load: None,
            arrival_ns: super::super::observation::monotonic_ns(),
            publications: Default::default(),
            prompt: Prompt {
                tokens: vec![7],
                message_boundaries: vec![],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                conditioned_inputs: vec![],
                conditioning: vec![],
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 10,
                reasoning_cut: None,
                stop_sequences: vec![],
                stop_strings: vec![],
                logprobs: false,
                logprob_token_ids: vec![],
                prompt_logprobs: false,
                ignore_eos: false,
                grammar: None,
                grammar_reasoning: None,
                tml_guard: None,
                dsml_guard: None,
                preserve_message_anchor: false,
            },
            events,
            admission: Mutex::new(Some(admission)),
            first_token: std::cell::Cell::new(Some(first_token)),
            cancelled: cancelled.clone(),
            failure: failure.clone(),
            outcome: outcome.clone(),
            metrics,
            observation: None,
            host_lookup: true,
            readmitted: false,
            prompt_score_end: 0,
            prompt_scored: 0,
            blocked: None,
            pool_lookup: None,
            pool_lookup_started: None,
            pool_lookup_reissued: false,
            host_lookup_outcome: None,
            pool_plan: None,
            restore_wait: RestoreWait::default(),
            grammar_reasoning_mode: None,
            one_shot_mask: None,
            shadow_replica: false,
            narrow_request_id: 0,
        };
        (
            incoming,
            Generation {
                events: receiver,
                _capacity: None,
                admission: admitted,
                first_token: Some(first_token_ready),
                cancelled,
                failure,
                outcome,
                enqueue_ns: None,
            },
        )
    }

    #[test]
    fn response_event_budget_covers_observation_scores_and_reasoning_continuation() {
        let (mut incoming, _generation) = stream(2);
        let prompt = &mut incoming.prompt;
        prompt.max_new_tokens = 1_000_000;
        assert_eq!(prompt.output_event_capacity(128, false).unwrap(), 1_000_003);
        assert_eq!(prompt.output_event_capacity(128, true).unwrap(), 2_000_003);
        prompt.reasoning_cut = Some(ReasoningCut {
            close: vec![8],
            after: 20,
            output: None,
        });
        prompt.prompt_logprobs = true;
        assert_eq!(prompt.output_event_capacity(128, true).unwrap(), 2_000_044);
        prompt.max_new_tokens = 0;
        prompt.reasoning_cut = None;
        assert_eq!(prompt.output_event_capacity(128, false).unwrap(), 128);
        assert!(prompt.output_event_capacity(usize::MAX, true).is_err());
    }

    #[test]
    fn readmission_omits_published_scores_and_preserves_the_original_prompt_end() {
        let (mut incoming, _generation) = stream(2);
        incoming.prompt_score_end = 8193;
        assert_eq!(incoming.prompt_score_range(0, 4096), 0..4097);
        incoming.prompt_scored = 4097;
        incoming.readmitted = true;
        assert!(incoming.prompt_score_range(0, 4096).is_empty());
        assert_eq!(incoming.prompt_score_range(4096, 4096), 4097..8193);
        incoming.prompt_scored = 8193;
        assert!(incoming.prompt_score_range(8192, 4096).is_empty());
    }

    #[test]
    fn only_successful_output_events_count_as_publication() {
        let (mut incoming, mut generation) = stream(2);
        incoming.observation = Some(false);
        incoming.observe_token(7, 0);
        assert_eq!(incoming.publications.get(), 0);
        incoming.emit_token(7);
        assert_eq!(incoming.publications.get(), 1);
        incoming.emit_token(8);
        assert_eq!(incoming.publications.get(), 1);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken { .. })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(7))
        ));
    }

    #[tokio::test]
    async fn admission_waits_for_one_choice_and_preserves_later_failures() {
        let (first, first_generation) = stream(2);
        let (second, second_generation) = stream(2);
        let mut generations = [first_generation, second_generation];
        let mut admission = Box::pin(await_admission(&mut generations));
        assert!(futures_util::poll!(&mut admission).is_pending());
        first.notify_admission(Ok(()));
        admission.await.unwrap();
        second.reject_admission(Error::admission(AdmissionError::Capacity, "full"));
        assert!(matches!(
            generations[1].events.recv().await,
            Some(GenerationEvent::AdmissionRejected(Error::Admission(
                AdmissionError::Capacity(_)
            )))
        ));
        first.fail(Error::execution(ExecutionError::Worker, "stopped"));
        assert!(matches!(
            generations[0].events.recv().await,
            Some(GenerationEvent::Error(Error::Execution(
                ExecutionError::Worker(_)
            )))
        ));
    }

    #[tokio::test]
    async fn admission_reports_rejection_and_worker_disconnect_before_output() {
        let (incoming, generation) = stream(2);
        incoming.reject_admission(Error::admission(AdmissionError::Context, "too long"));
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Admission(AdmissionError::Context(_)))
        ));
        let (incoming, generation) = stream(2);
        drop(incoming);
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Execution(ExecutionError::Worker(_)))
        ));
        let (incoming, generation) = stream(2);
        incoming.notify_admission(Ok(()));
        incoming.fail(Error::execution(ExecutionError::Worker, "stopped"));
        assert!(matches!(
            await_admission(&mut [generation]).await,
            Err(Error::Execution(ExecutionError::Worker(_)))
        ));
        await_admission(&mut []).await.unwrap();
    }

    fn retirement_scheduler() -> RequestScheduler {
        let mut scheduler = RequestScheduler::new(
            [3; 32],
            crate::scheduler::SchedulerLimits {
                request_slots: 2,
                max_active: 2,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 4,
                snapshots: 40,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                packed_prefill_query_limits: vec![],
                vocabulary: 6,
                page_tokens: 64,
                vision: crate::model::testing::metadata().vision,

                draft_pages_per_request: 0,
                completion_inputs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        scheduler
            .measured_graph_durations(&crate::scheduler::tests::duration_graphs(2))
            .unwrap();
        scheduler
    }

    #[test]
    fn continuation_seeds_depend_on_the_seed_and_the_preemption_point() {
        assert_eq!(continuation_seed(7, 100), continuation_seed(7, 100));
        assert_ne!(continuation_seed(7, 100), continuation_seed(7, 101));
        assert_ne!(continuation_seed(7, 100), continuation_seed(8, 100));
        assert_ne!(continuation_seed(7, 100), 7);
    }

    fn retirement_spec(grammar_constrained: bool) -> RequestSpec {
        RequestSpec {
            message_boundaries: vec![],
            prompt: vec![0],
            conditioning: vec![],
            max_new_tokens: 10,
            grammar_constrained,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        }
    }

    #[test]
    fn poisoned_grammar_vector_retires_once_and_preserves_other_request() {
        use crate::{
            cache::Fence,
            execution::{CompletionRecord, TokenVector},
        };

        let vocab: tokenizers::models::bpe::Vocab = ["a", "b", "c", "d", "x"]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_owned(), id as u32))
            .collect();
        let mut tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("<eos>", true)])
            .unwrap();
        let compiler = crate::grammar::GrammarCompiler::new(&tokenizer, 6, &[5], &[]).unwrap();
        let mut grammar = compiler.compile_lark("start: \"abcd\"").unwrap();
        grammar.advance(0).unwrap();

        let mut scheduler = retirement_scheduler();
        scheduler.enable_speculation(&[1, 4]).unwrap();
        scheduler.fixed_speculative_width(Some(4)).unwrap();
        let failed = scheduler.admit(retirement_spec(false)).unwrap();
        for (sequence, expected) in [
            (1, GraphKind::Init),
            (2, GraphKind::Prefill),
            (3, GraphKind::Snapshot),
        ] {
            let step = scheduler.plan().unwrap();
            assert_eq!(step.kind, expected);
            scheduler.commit(&step, Fence(sequence)).unwrap();
            let sampled = expected != GraphKind::Init;
            let mut records = vec![CompletionRecord::default(); 4];
            records[failed.slot as usize] = CompletionRecord {
                generation: failed.generation as i64,
                submission_sequence: sequence as i64,
                consumed_tokens: i64::from(sampled),
                generated_tokens: i64::from(sampled),
                token_id: if expected == GraphKind::Prefill {
                    0
                } else {
                    -1
                },
                status: 1,
                ..Default::default()
            };
            scheduler
                .complete(Fence(sequence), &records, Default::default())
                .unwrap();
        }
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.kind, step.token_capacity),
            (GraphKind::Speculative, 4)
        );
        scheduler.commit(&step, Fence(4)).unwrap();
        let other = scheduler.admit(retirement_spec(false)).unwrap();
        let other_pages = scheduler
            .request(other)
            .unwrap()
            .pages()
            .collect::<Vec<_>>();
        let mut records = vec![CompletionRecord::default(); 4];
        records[failed.slot as usize] = CompletionRecord {
            generation: failed.generation as i64,
            submission_sequence: 4,
            consumed_tokens: 4,
            generated_tokens: 4,
            token_id: 2,
            status: 1,
            vector: Some(TokenVector {
                emitted_count: 3,
                offered_drafts: 3,
                accepted_drafts: 2,
                draft_cache_consumed: 3,
                verification_width: 4,
                tokens: vec![4, 1, 2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1].into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let generated = scheduler
            .complete(Fence(4), &records, Default::default())
            .unwrap();
        assert_eq!(
            generated
                .iter()
                .map(|token| token.token)
                .collect::<Vec<_>>(),
            [4, 1, 2]
        );
        let (mut incoming, mut generation) = stream(16);
        incoming.observation = Some(false);
        incoming.prompt.grammar = Some(grammar);
        let failure_metrics = incoming.metrics.clone();
        let (other_incoming, mut other_generation) = stream(16);
        let make_active = |handle, incoming| Active {
            request: handle,
            incoming,
            last_token: None,
            next_image: 0,
            selected_images: vec![],
            prepared_image: None,
            stops: super::super::stops::TokenStops::new(vec![], 6).unwrap(),
            text_stops: None,
            held_logprobs: VecDeque::new(),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            pending_grammar_park: None,
        };
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        active[failed.slot as usize] = Some(make_active(failed, incoming));
        active[other.slot as usize] = Some(make_active(other, other_incoming));
        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
        for handle in [failed, other] {
            admissions[handle.slot as usize] = Some(Admission {
                handle,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 10,
                prompt: vec![0],
                data: PromptData {
                    positions: vec![[0; 3]],
                    vision_token_indices: vec![-1],
                    ..Default::default()
                },
                grammar: crate::model::AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
        }
        let mut stopped = Vec::new();
        for token in generated {
            let request = active[token.request.slot as usize].as_mut().unwrap();
            request.incoming.observe_token(token.token, 0);
            let error = request
                .incoming
                .prompt
                .grammar
                .as_mut()
                .unwrap()
                .advance(token.token)
                .unwrap_err();
            assert_eq!(
                error.to_string(),
                "token 4 is forbidden by the grammar mask"
            );
            request.incoming.fail(
                ExecutionError::Completion(Failure::caused_by(
                    format!("grammar advancement failed: {error}"),
                    error,
                ))
                .into(),
            );
            stopped.push(token.request);
        }
        assert_eq!(stopped, [failed; 3]);
        assert_eq!(failure_metrics.failed.load(Ordering::Relaxed), 1);
        let mut preparing_image = Some(failed);
        active[failed.slot as usize].as_mut().unwrap().prepared_image =
            Some(crate::frontend::images::ProcessedImages::default());
        cancel_stopped(
            &stopped,
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut preparing_image,
        )
        .unwrap();
        assert_eq!(preparing_image, None);
        assert!(scheduler.request(failed).is_err());
        assert!(active[failed.slot as usize].is_none());
        assert!(admissions[failed.slot as usize].is_none());
        assert_eq!(scheduler.stats().active_requests, 1);
        assert_eq!(
            scheduler
                .request(other)
                .unwrap()
                .pages()
                .collect::<Vec<_>>(),
            other_pages
        );
        assert_eq!(scheduler.request(other).unwrap().generated_tokens, 0);
        assert_eq!(active[other.slot as usize].as_ref().unwrap().request, other);
        assert_eq!(
            admissions[other.slot as usize].as_ref().unwrap().handle,
            other
        );
        assert_eq!(scheduler.plan().unwrap().lanes[0].request, other);
        assert!(matches!(
            other_generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        let mut observed = Vec::new();
        let mut errors = 0;
        while let Ok(event) = generation.events.try_recv() {
            match event {
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns: None,
                } => observed.push(token),
                GenerationEvent::Error(Error::Execution(ExecutionError::Completion(_))) => {
                    errors += 1
                }
                other => panic!("unexpected event: {other:?}"),
            }
        }
        assert_eq!(observed, [4, 1, 2]);
        assert_eq!(errors, 1);
    }

    #[test]
    fn duplicate_retirement_keeps_resources_until_pending_fence_completes() {
        use crate::{cache::Fence, execution::CompletionRecord};

        let mut scheduler = retirement_scheduler();
        let handle = scheduler.admit(retirement_spec(false)).unwrap();
        let step = scheduler.plan().unwrap();
        scheduler.commit(&step, Fence(1)).unwrap();
        let free_pages = scheduler.free_page_count();
        let free_snapshots = scheduler.free_snapshot_count();
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        cancel_stopped(
            &[handle, handle],
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut None,
        )
        .unwrap();
        assert_eq!(scheduler.stats().retiring_slots, 1);
        assert_eq!(scheduler.free_page_count(), free_pages);
        assert_eq!(scheduler.free_snapshot_count(), free_snapshots);
        let mut records = vec![CompletionRecord::default(); 4];
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: 1,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        assert!(
            scheduler
                .complete(Fence(1), &records, Default::default())
                .unwrap()
                .is_empty()
        );
        assert_eq!(scheduler.stats().retiring_slots, 0);
        assert_eq!(scheduler.free_page_count(), 4);
        assert_eq!(scheduler.free_snapshot_count(), 40);
        let reused = scheduler.admit(retirement_spec(false)).unwrap();
        assert_eq!(reused.slot, handle.slot);
        assert!(reused.generation > handle.generation);
    }

    #[test]
    fn retirement_deduplication_preserves_generation_and_first_occurrence_order() {
        let mut scheduler = retirement_scheduler();
        let first = scheduler.admit(retirement_spec(false)).unwrap();
        let second = scheduler.admit(retirement_spec(false)).unwrap();
        let different_epoch = RequestHandle {
            generation: first.generation + 1,
            ..first
        };
        let mut active: [Option<Active<'_>>; 4] = std::array::from_fn(|_| None);
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        let error = cancel_stopped(
            &[first, first, different_epoch, second],
            &mut scheduler,
            &mut active,
            &mut admissions,
            &mut None,
        )
        .unwrap_err();
        assert!(matches!(error, Error::Execution(ExecutionError::State(_))));
        assert!(scheduler.request(first).is_err());
        assert!(scheduler.request(second).is_ok());
    }

    #[test]
    fn worker_string_stop_keeps_raw_final_token_and_suppresses_subtoken_suffix() {
        let frontend = super::super::stops::string_tests::frontend();
        let (mut incoming, mut generation) = stream(16);
        incoming.observation = Some(false);
        incoming.prompt.stop_strings = vec!["END".into()];
        let mut request = Active {
            request: RequestHandle {
                slot: 0,
                generation: 1,
            },
            incoming,
            last_token: None,
            next_image: 0,
            selected_images: vec![],
            prepared_image: None,
            stops: super::super::stops::TokenStops::new(vec![], 248320).unwrap(),
            held_logprobs: VecDeque::new(),
            text_stops: Some(
                super::super::stops::TextStops::new(&frontend, vec!["END".into()]).unwrap(),
            ),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            reasoning: None,
            pending_grammar_park: None,
        };
        request.incoming.observe_token(0, 0);
        assert!(!request.emit_output(0, &[248046], None).unwrap());
        request.incoming.observe_token(1, 0);
        assert!(request.emit_output(1, &[248046], None).unwrap());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 0,
                timestamp_ns: None
            })
        ));
        assert!(
            matches!(generation.events.try_recv(), Ok(GenerationEvent::Protocol(pieces)) if pieces == vec![crate::output::Piece::Token(0),crate::output::Piece::Text("before".into())])
        );
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 1,
                timestamp_ns: None
            })
        ));
        assert!(generation.events.try_recv().is_err());
        assert_eq!(
            request.text_stops.as_mut().unwrap().finish(None).unwrap(),
            (vec![], true)
        );
    }

    #[test]
    fn an_undersized_event_budget_cancels_and_preserves_the_first_failure() {
        let (incoming, mut generation) = stream(2);
        incoming.emit_token(11);
        incoming.emit_token(12);
        assert!(!incoming.cancelled.load(Ordering::Acquire));
        incoming.emit_token(13);
        incoming.emit_token(14);
        incoming.fail("a later shutdown error".into());
        assert!(incoming.cancelled.load(Ordering::Acquire));
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
        assert_eq!(
            generation.failure().to_string(),
            "generation exceeded its output event budget"
        );
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(11))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(12))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
    }

    #[test]
    fn observations_keep_raw_stop_and_eos_ids_without_changing_visible_tokens() {
        let (mut incoming, mut generation) = stream(16);
        incoming.observe_token(9, 0);
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        incoming.observation = Some(false);
        let mut stops =
            super::super::stops::TokenStops::new(vec![vec![10, 248046]], 248320).unwrap();
        for token in [9, 10, 248046] {
            incoming.observe_token(token, 0);
            let (visible, _) = stops.push(token);
            for value in visible {
                incoming.emit_token(value);
            }
        }
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 9,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Token(9))
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 10,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::ObservedToken {
                token: 248046,
                timestamp_ns: None
            })
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        assert!(!incoming.cancelled.load(Ordering::Acquire));
    }

    #[test]
    fn observation_timestamps_are_monotonic_and_count_toward_the_event_budget() {
        let (mut incoming, mut generation) = stream(2);
        incoming.observation = Some(true);
        let start = super::super::observation::monotonic_ns();
        incoming.observe_token(248044, 0);
        incoming.observe_token(17, 0);
        incoming.observe_token(18, 0);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        let mut previous = start;
        for expected in [248044, 17] {
            let GenerationEvent::ObservedToken {
                token,
                timestamp_ns: Some(timestamp),
            } = generation.events.try_recv().unwrap()
            else {
                panic!("missing raw observation")
            };
            assert_eq!(token, expected);
            assert!(timestamp >= previous);
            previous = timestamp;
        }
        assert!(matches!(
            generation.failure(),
            Error::Execution(ExecutionError::Completion(_))
        ));
    }

    #[test]
    fn outcome_terminal_budget_overflow_and_deferred_drop_orderings() {
        let finished_event = || GenerationEvent::Finished {
            prompt_tokens: 1,
            generated_tokens: 2,
            reused_prompt_tokens: 0,
            reason: "stop",
            stop_sequence: None,
            termination: crate::output::Termination::Eos,
        };

        // Event-budget overflow during token emission or terminal `Finished`
        // emission must record `failed` (never `completed` or `cancelled`) for
        // both direct (`defer_completion = false`) and deferred (`true`) streams.
        for defer_completion in [false, true] {
            // Overflow on the terminal `Finished` event itself.
            let (mut incoming, mut generation) = stream(2);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), defer_completion);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.emit_token(1);
            incoming.emit_token(2);
            incoming.emit_finished(finished_event());
            assert!(incoming.cancelled.load(Ordering::Acquire));
            incoming.record_cancelled();
            assert_eq!(
                generation.failure().to_string(),
                "generation exceeded its output event budget"
            );
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);
            // Draining buffered tokens and dropping `generation` must not double-count.
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(1))));
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(2))));
            assert!(generation.events.try_recv().is_err());
            drop(generation);
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);

            // Overflow on a trailing stop token just before `emit_finished` must
            // suppress the terminal `Finished` event even if space later opens.
            let (mut incoming, mut generation) = stream(1);
            let outcome = RequestOutcome::new(incoming.metrics.clone(), defer_completion);
            incoming.outcome = outcome.clone();
            generation.outcome = outcome;
            incoming.emit_token(1);
            incoming.emit_token(2);
            assert!(matches!(generation.events.try_recv(), Ok(GenerationEvent::Token(1))));
            incoming.emit_finished(finished_event());
            assert!(generation.events.try_recv().is_err());
            assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(incoming.metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(incoming.metrics.cancelled.load(Ordering::Relaxed), 0);
        }

        // Deferred reader drop without output validation settles as `cancelled`
        // regardless of whether the drop precedes or follows worker completion.
        for drop_first in [false, true] {
            let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
            let outcome = RequestOutcome::new(metrics.clone(), true);
            if drop_first {
                outcome.on_reader_drop();
                outcome.record_generated();
            } else {
                outcome.record_generated();
                outcome.on_reader_drop();
            }
            assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(metrics.failed.load(Ordering::Relaxed), 0);
        }

        // Direct callers (`defer_completion = false`) still count worker
        // completion as `completed` even if the reader dropped concurrently.
        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
        let outcome = RequestOutcome::new(metrics.clone(), false);
        outcome.on_reader_drop();
        outcome.record_generated();
        assert_eq!(metrics.completed.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
        assert_eq!(metrics.failed.load(Ordering::Relaxed), 0);

        // Output failure settles as `failed` whether it runs before or after worker
        // completion, and blocks any subsequent worker cancellation or completion.
        for generated_first in [false, true] {
            let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
            let outcome = RequestOutcome::new(metrics.clone(), true);
            if generated_first {
                outcome.record_generated();
            }
            outcome.record_failed();
            outcome.record_generated();
            outcome.record_cancelled();
            outcome.record_completed();
            outcome.on_reader_drop();
            assert_eq!(metrics.failed.load(Ordering::Relaxed), 1);
            assert_eq!(metrics.completed.load(Ordering::Relaxed), 0);
            assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn outcome_concurrent_worker_and_consumer_transitions_record_exactly_one_metric() {
        use std::sync::Barrier;

        #[derive(Clone, Copy)]
        enum WorkerOp {
            Generated,
            Cancelled,
            Failed,
        }
        #[derive(Clone, Copy)]
        enum ConsumerOp {
            Complete,
            Fail,
            Drop,
        }

        let worker_ops = [WorkerOp::Generated, WorkerOp::Cancelled, WorkerOp::Failed];
        let consumer_ops = [ConsumerOp::Complete, ConsumerOp::Fail, ConsumerOp::Drop];

        for defer_completion in [false, true] {
            for &w_op in &worker_ops {
                for &c_op in &consumer_ops {
                    for _ in 0..128 {
                        let metrics = Arc::new(super::super::metrics::Metrics::new(0, 0, 0, 16));
                        let outcome = RequestOutcome::new(metrics.clone(), defer_completion);
                        let barrier = Barrier::new(2);
                        std::thread::scope(|scope| {
                            let worker_outcome = outcome.clone();
                            let b1 = &barrier;
                            scope.spawn(move || {
                                b1.wait();
                                match w_op {
                                    WorkerOp::Generated => worker_outcome.record_generated(),
                                    WorkerOp::Cancelled => worker_outcome.record_cancelled(),
                                    WorkerOp::Failed => worker_outcome.record_failed(),
                                }
                            });
                            let consumer_outcome = outcome.clone();
                            let b2 = &barrier;
                            scope.spawn(move || {
                                b2.wait();
                                match c_op {
                                    ConsumerOp::Complete => consumer_outcome.record_completed(),
                                    ConsumerOp::Fail => consumer_outcome.record_failed(),
                                    ConsumerOp::Drop => consumer_outcome.on_reader_drop(),
                                }
                            });
                        });
                        let counts = (
                            metrics.completed.load(Ordering::Relaxed),
                            metrics.cancelled.load(Ordering::Relaxed),
                            metrics.failed.load(Ordering::Relaxed),
                        );
                        assert_eq!(
                            counts.0 + counts.1 + counts.2,
                            1,
                            "expected exactly one counter increment for defer={defer_completion}, counts={counts:?}"
                        );
                        if defer_completion {
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Drop)) {
                                assert_eq!(counts, (0, 1, 0));
                            }
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Fail)) {
                                assert_eq!(counts, (0, 0, 1));
                            }
                            if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Complete)) {
                                assert_eq!(counts, (1, 0, 0));
                            }
                        } else if matches!((w_op, c_op), (WorkerOp::Generated, ConsumerOp::Drop)) {
                            assert_eq!(counts, (1, 0, 0));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn disconnected_output_cancels_without_reporting_an_execution_failure() {
        let (incoming, generation) = stream(2);
        let failure = generation.failure.clone();
        drop(generation);
        assert!(incoming.cancelled.load(Ordering::Acquire));
        incoming.emit_token(11);
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 0);
        assert!(failure.lock().unwrap().is_none());
    }

    #[test]
    fn resource_rejection_is_distinct_from_execution_failure_and_retains_first_error() {
        let mut scheduler = RequestScheduler::new(
            [7; 32],
            crate::scheduler::SchedulerLimits {
                request_slots: 2,
                max_active: 2,
                max_sequence_tokens: 64,
                prefill_chunk_size: 64,
                pages: 1,
                snapshots: 2,
            },
            SchedulerCapabilities {
                completion_token_capacity: 16,
                speculative_allocations: vec![],
                packed_prefill_query_limits: vec![],
                vocabulary: 248320,
                page_tokens: 64,
                vision: crate::model::VisionCapabilities {
                    feature_slots: 4,
                    features_per_request: 16384,
                    max_images: 4,
                    patches_per_feature: 4,
                    patch_capacities: vec![256, 1024, 4096, 16384],
                },

                draft_pages_per_request: 1,
                completion_inputs: vec![],

                state_rows_per_request: None,
                core_parameters: vec![],
            },
        )
        .unwrap();
        let spec = || RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7],
            conditioning: vec![],
            max_new_tokens: 10,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };
        let active = scheduler.admit(spec()).unwrap();
        let rejected = scheduler.admit(spec()).unwrap_err();
        let (incoming, mut generation) = stream(2);
        incoming.reject_admission(rejected.clone());
        incoming.fail("later runtime error".into());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::AdmissionRejected(message)) if matches!(message, Error::Admission(AdmissionError::Capacity(_))) && message.to_string() == rejected.to_string()
        ));
        assert!(matches!(
            generation.events.try_recv(),
            Err(async_mpsc::error::TryRecvError::Empty)
        ));
        assert!(matches!(
            generation.failure(),
            Error::Admission(AdmissionError::Capacity(_))
        ));
        assert_eq!(generation.failure().to_string(), rejected.to_string());
        assert_eq!(incoming.metrics.failed.load(Ordering::Relaxed), 1);
        assert_eq!(scheduler.stats().active_requests, 1);
        assert_eq!(scheduler.free_page_count(), 0);
        assert_eq!(scheduler.free_snapshot_count(), 2);

        let (execution, mut generation) = stream(2);
        execution.fail(rejected.clone());
        assert!(matches!(
            generation.events.try_recv(),
            Ok(GenerationEvent::Error(message)) if matches!(message, Error::Admission(AdmissionError::Capacity(_))) && message.to_string() == rejected.to_string()
        ));
        scheduler.cancel(active).unwrap();
        assert_eq!(scheduler.free_page_count(), 1);
        assert_eq!(scheduler.free_snapshot_count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn rank_process_offload_gate_accepts_joined_pool_only_and_rejects_single_process() {
        use flare_selene::{
            offload::{self, Binding as SeleneBinding, PrefixCacheOffload, PrepareInputs, Startup},
            pool::{Budget, PoolBuilder, PoolOffer, PoolOptions, pool_peer, pool_rank_zero},
            testing::{IdentityRegistrar, geometry},
        };
        use std::{
            net::{TcpListener, TcpStream},
            sync::Arc,
        };

        let make_stream = || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            (
                crate::execution::RankStream::Tcp(server),
                crate::execution::RankStream::Tcp(client),
            )
        };

        // 1. None offload is always allowed with RankPeers::Processes.
        let (s0, _c0) = make_stream();
        let peers_one = crate::execution::RankPeers::Processes(vec![s0]);
        assert!(validate_rank_process_offload(Some(&peers_one), None).is_ok());

        // 2. Single-process memory store is rejected with RankPeers::Processes,
        //    and allowed when peers is None.
        let geo = geometry(64, &[("kv", 4096)], 4096);
        let mem_layout = flare_selene::Layout::new(std::slice::from_ref(&geo)).unwrap();
        let mem_prep = offload::prepare_with_inputs(
            &PrefixCacheOffload {
                memory_bytes: Some(mem_layout.page_record_bytes * 4),
                compression: offload::KvCompression::Cpu,
                ..Default::default()
            },
            [5; 32],
            vec![geo.clone()],
            vec![(0, 0)],
            PrepareInputs {
                max_active: 1,
                input_staging: 0,
                shard: None,
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        let mem_shared = mem_prep.into_shared().unwrap();
        let mem_binding =
            crate::offload::Binding::new(SeleneBinding::new(mem_shared, 0), Vec::new(), None);
        assert!(validate_rank_process_offload(None, Some(&mem_binding)).is_ok());
        let err = validate_rank_process_offload(Some(&peers_one), Some(&mem_binding))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("the host prefix store requires every rank in one process"),
            "{err}"
        );

        // 3. Multi-host pool-only binding: rejected before join_rank_zero,
        //    accepted for exact peer count after join_rank_zero, rejected for mismatched count.
        let mut manager = selene_manager::testing::Manager::new();
        manager.run();
        let pool_opts = PoolOptions {
            address: manager.address(),
            ca: None,
        };
        let fp = flare_selene::geometry::fingerprint(std::slice::from_ref(&geo));
        let offer0 = PoolOffer {
            enabled: true,
            identity: [6; 32],
            layout: fp,
            codec_profile: None,
            rank: 0,
            world: 2,
            gpu_uuid: [1; 16],
        };
        let offer1 = PoolOffer {
            enabled: true,
            identity: [6; 32],
            layout: fp,
            codec_profile: None,
            rank: 1,
            world: 2,
            gpu_uuid: [2; 16],
        };
        let records = vec![offer0.encode(), offer1.encode()];
        let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
        let peer_records = records.clone();
        let peer_peers_handle = std::thread::spawn(move || {
            pool_peer(offer1, &peer_records, || {
                Ok(vec![rx.recv().unwrap(), Vec::new()])
            })
            .unwrap()
            .unwrap()
        });
        let addr: std::net::SocketAddr = "127.0.0.1:1".parse().unwrap();
        let zero_peers = pool_rank_zero(offer0, &records, &[(addr, addr)], |mut offers| {
            tx.send(offers.remove(1)).unwrap();
            Ok(())
        })
        .unwrap()
        .unwrap();
        let peer_peers = peer_peers_handle.join().unwrap();

        let peer_pool_opts = pool_opts.clone();
        let peer_geo = geo.clone();
        let peer_handle = std::thread::spawn(move || {
            let (mut pool, _) = PoolBuilder {
                options: &peer_pool_opts,
                identity: [6; 32],
                geometry: std::slice::from_ref(&peer_geo),
                gpu_uuids: vec![[2; 16]],
                registration_context: 1,
                budget: Budget {
                    host: Ok(u64::MAX),
                    devices: vec![(u64::MAX, false)],
                },
                peers: Some(peer_peers),
                disk: false,
            }
            .start(Arc::new(IdentityRegistrar))
            .unwrap();
            pool.close().unwrap();
        });

        struct NoCopies;
        impl offload::CopierFactory for NoCopies {
            fn mapped(
                &self,
                _: &[(usize, i32)],
                _: Vec<flare_selene::CacheGeometry>,
                _: &flare_selene::slab::SlabPool,
            ) -> flare_selene::Result<flare_selene::SharedCopier> {
                panic!("no mapped copier expected")
            }
            fn unmapped(
                &self,
                _: &[(usize, i32)],
                _: Vec<flare_selene::CacheGeometry>,
            ) -> flare_selene::Result<Box<dyn flare_selene::PageCopier>> {
                panic!("no unmapped copier expected")
            }
        }

        let mut startup = Startup::default();
        startup
            .start_pool(
                PoolBuilder {
                    options: &pool_opts,
                    identity: [6; 32],
                    geometry: std::slice::from_ref(&geo),
                    gpu_uuids: vec![[1; 16]],
                    registration_context: 0,
                    budget: Budget {
                        host: Ok(u64::MAX),
                        devices: vec![(u64::MAX, false)],
                    },
                    peers: Some(zero_peers),
                    disk: false,
                },
                Arc::new(IdentityRegistrar),
                Ok,
            )
            .unwrap();
        let prep = offload::prepare_with_inputs(
            &PrefixCacheOffload {
                memory_bytes: Some(0),
                pool: Some(pool_opts),
                ..Default::default()
            },
            [6; 32],
            vec![geo],
            vec![(0, 0)],
            PrepareInputs {
                max_active: 1,
                input_staging: 0,
                shard: Some((0, 2)),
                integrated: false,
                max_sequence_pages: None,
            },
            &IdentityRegistrar,
        )
        .unwrap();
        startup.attach(prep, &NoCopies).unwrap();
        let pool_binding =
            crate::offload::Binding::new(startup.binding(0).unwrap(), Vec::new(), None);

        // Before join_rank_zero: rejected with the single-process error.
        let pre_join_err = validate_rank_process_offload(Some(&peers_one), Some(&pool_binding))
            .unwrap_err()
            .to_string();
        assert!(
            pre_join_err.contains("the host prefix store requires every rank in one process"),
            "{pre_join_err}"
        );

        // Join rank zero with 1 peer agreeing no disk store.
        let summary = offload::sharded::join_rank_zero(startup.shared(), &[(addr, addr)], |_| {
            Ok(vec![Vec::new(), vec![0]])
        })
        .unwrap();
        assert_eq!(summary.as_deref(), Some("pool only, restores only"));

        // After join_rank_zero: accepted for 1 peer, rejected for 2 peers.
        assert!(validate_rank_process_offload(Some(&peers_one), Some(&pool_binding)).is_ok());
        let (s1, _c1) = make_stream();
        let (s2, _c2) = make_stream();
        let peers_two = crate::execution::RankPeers::Processes(vec![s1, s2]);
        let mismatch_err = validate_rank_process_offload(Some(&peers_two), Some(&pool_binding))
            .unwrap_err()
            .to_string();
        assert!(
            mismatch_err.contains("the host prefix store requires every rank in one process"),
            "{mismatch_err}"
        );

        peer_handle.join().unwrap();
    }

    #[test]
    fn collect_engram_stats_deduplicates_shared_and_aggregates_partitioned_local_ranks() {
        use crate::engram::{Binding, Index, Plane, Planes, Shared, Table};
        use crate::execution::{ExecutionManifest, RankPeers};

        let empty_manifest = |device: i32, engram: Option<Binding>| ExecutionManifest {
            engram,
            collectives: None,
            async_transfers: None,
            cache: None,
            offload: None,
            abi_version: 1,
            completion_token_capacity: 64,
            context: device as usize + 1,
            device,
            max_active: 1,
            input_frame_bytes: 0,
            buffers: Vec::new(),
            graphs: Vec::new(),
            async_transfer_channels: 0,
            queued_upload_module: None,
            peer_copy_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            persistent_workers: Vec::new(),
        };

        let make_shared = |partition: Option<usize>, ranks: usize| {
            Shared::layout_fixture(
                Index {
                    tables: vec![Table {
                        planes: Planes::two(
                            Plane::single(partition.unwrap_or(0), 0, 2560, 256),
                            Plane::single(partition.unwrap_or(0), 2560, 80, 8),
                        ),
                        partition,
                        heads: 8,
                        weights: "w".into(),
                        scales: Some("s".into()),
                        hashes: "h".into(),
                        event: "ready".into(),
                        request: Some("req".into()),
                        prefetch: Some(("prefetch".into(), 64)),
                    }],
                },
                ranks,
            )
        };

        // 1. No Engram binding -> empty Vec and zero flare_engram_ metrics rendered.
        let none_stats = collect_engram_stats(&empty_manifest(0, None), None);
        assert!(none_stats.is_empty());
        let mut metrics = super::super::metrics::Metrics::new(16, 16, 0, 64);
        metrics.engram = none_stats;
        assert!(!metrics.render().contains("flare_engram_"));

        // 2. Single rank -> 1 store.
        let single = make_shared(None, 1);
        let single_stats = collect_engram_stats(
            &empty_manifest(
                0,
                Some(Binding {
                    shared: single.clone(),
                    rank: 0,
                    events: vec![1],
                }),
            ),
            None,
        );
        assert_eq!(single_stats.len(), 1);
        assert!(Arc::ptr_eq(&single_stats[0], &single.stats()));

        // 3. Replicated/shared 4-rank in-process TP -> deduplicated to 1 (no double-counting).
        let shared4 = make_shared(None, 4);
        shared4.stats().record_for_test(12, 8192, 0, 0);
        let shared_manifests: Vec<_> = (0..4)
            .map(|r| {
                empty_manifest(
                    r as i32,
                    Some(Binding {
                        shared: shared4.clone(),
                        rank: r,
                        events: vec![r + 1],
                    }),
                )
            })
            .collect();
        let peers_shared = RankPeers::Threads(shared_manifests[1..].to_vec());
        let dedup_stats = collect_engram_stats(&shared_manifests[0], Some(&peers_shared));
        assert_eq!(dedup_stats.len(), 1);
        metrics.engram = dedup_stats;
        let rendered_shared = metrics.render();
        assert!(rendered_shared.contains("flare_engram_gathers_total 12\n"));
        assert!(rendered_shared.contains("flare_engram_row_cache_bytes 8192\n"));

        // 4. Rank-partitioned 4-rank in-process TP -> all 4 distinct rank stores collected & summed.
        let partitioned: Vec<_> = (0..4)
            .map(|r| {
                let s = make_shared(Some(r), 1);
                s.stats().record_for_test(
                    (r as u64 + 1) * 5,
                    4096,
                    (r as u64 + 1) * 100,
                    u64::from(r == 3),
                );
                s
            })
            .collect();
        let part_manifests: Vec<_> = partitioned
            .iter()
            .enumerate()
            .map(|(r, shared)| {
                empty_manifest(
                    r as i32,
                    Some(Binding {
                        shared: shared.clone(),
                        rank: 0,
                        events: vec![r + 1],
                    }),
                )
            })
            .collect();
        let peers_part = RankPeers::Threads(part_manifests[1..].to_vec());
        let part_stats = collect_engram_stats(&part_manifests[0], Some(&peers_part));
        assert_eq!(part_stats.len(), 4);
        for (got, expected) in part_stats.iter().zip(&partitioned) {
            assert!(Arc::ptr_eq(got, &expected.stats()));
        }
        metrics.engram = part_stats;
        let rendered_part = metrics.render();
        assert!(rendered_part.contains("flare_engram_gathers_total 50\n"));
        assert!(rendered_part.contains("flare_engram_row_cache_bytes 16384\n"));
        assert!(rendered_part.contains("flare_engram_prefetch_rows_loaded_total 1000\n"));
        assert!(rendered_part.contains("flare_engram_prefetch_errors_total 1\n"));

        // 5. Partial sharing (2 delivery groups across 4 ranks) -> deduplicated to 2 stores.
        let group_a = make_shared(Some(0), 2);
        let group_b = make_shared(Some(1), 2);
        let mixed_manifests = vec![
            empty_manifest(
                0,
                Some(Binding {
                    shared: group_a.clone(),
                    rank: 0,
                    events: vec![1],
                }),
            ),
            empty_manifest(
                1,
                Some(Binding {
                    shared: group_a.clone(),
                    rank: 1,
                    events: vec![2],
                }),
            ),
            empty_manifest(
                2,
                Some(Binding {
                    shared: group_b.clone(),
                    rank: 0,
                    events: vec![3],
                }),
            ),
            empty_manifest(
                3,
                Some(Binding {
                    shared: group_b.clone(),
                    rank: 1,
                    events: vec![4],
                }),
            ),
        ];
        let peers_mixed = RankPeers::Threads(mixed_manifests[1..].to_vec());
        let mixed_stats = collect_engram_stats(&mixed_manifests[0], Some(&peers_mixed));
        assert_eq!(mixed_stats.len(), 2);
        assert!(Arc::ptr_eq(&mixed_stats[0], &group_a.stats()));
        assert!(Arc::ptr_eq(&mixed_stats[1], &group_b.stats()));

        // 6. Multi-process peers -> only rank 0's local store is in-process.
        let (peer_stream, _client) = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = std::net::TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            (crate::execution::RankStream::Tcp(server), client)
        };
        let peers_proc = RankPeers::Processes(vec![peer_stream]);
        let proc_stats = collect_engram_stats(&part_manifests[0], Some(&peers_proc));
        assert_eq!(proc_stats.len(), 1);
        assert!(Arc::ptr_eq(&proc_stats[0], &partitioned[0].stats()));
    }

    #[test]
    fn async_transfer_health_rejects_fatal_fault_or_non_running_channel() {
        use crate::async_transfer::{ChannelState, ErrorCode, validate_channel_health};

        assert!(validate_channel_health("experts", 0, ChannelState::Running, None).is_ok());

        let io_err = validate_channel_health(
            "experts",
            1,
            ChannelState::Running,
            Some(ErrorCode::IoFailure),
        )
        .expect_err("fatal IoFailure must fail step health check");
        assert!(io_err.to_string().contains("IoFailure"));

        let cuda_err = validate_channel_health(
            "experts",
            0,
            ChannelState::Draining,
            Some(ErrorCode::CudaFailure),
        )
        .expect_err("fatal CudaFailure must fail step health check");
        assert!(cuda_err.to_string().contains("CudaFailure"));

        let stopped_err =
            validate_channel_health("experts", 2, ChannelState::Stopped, None)
                .expect_err("unexpectedly stopped channel must fail step health check");
        assert!(stopped_err.to_string().contains("Stopped"));
    }

    #[test]
    fn start_retaining_drain_rejects_dp_ep_without_matching_peers() {
        use sha2::{Digest, Sha256};
        let config = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 128,
            contract: crate::model::testing::metadata(),
            identity: [29; 32],
            model_id: "dp-ep-reject".into(),
            limits: crate::scheduler::SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 128,
                prefill_chunk_size: 64,
                pages: 16,
                snapshots: 16,
            },
            eos_token_ids: vec![0],
            sampling_defaults: Default::default(),
            sampling_ranges: Default::default(),
            max_new_tokens: 16,
            speculative_widths: (1..=8).collect(),
            speculative_fixed_width: None,
            speculative_token_capacity: 32,
            decode_weight_bytes: 0,
            parallelism: crate::model::ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        };
        let mut manifest = crate::model::testing::manifest(&config);
        for (idx, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = idx + 1;
        }
        let dir = std::env::temp_dir().join(format!(
            "helios-dpep-start-reject-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = [("<eos>", 0u32), ("a", 1u32)]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        let tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let tpl_bytes = b"{% mark %}{{ messages[0].content }}";
        let tpl_path = dir.join("chat.jinja");
        std::fs::write(&tpl_path, tpl_bytes).unwrap();
        let frontend = Arc::new(
            crate::frontend::Frontend::load(
                crate::frontend::FrontendAssets {
                    tokenizer: crate::frontend::Asset {
                        range: None,
                        path: tok_path,
                        sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                    },
                    tokens: Default::default(),
                    chat_template: Some(crate::frontend::Asset {
                        range: None,
                        path: tpl_path,
                        sha256: format!("{:x}", Sha256::digest(tpl_bytes)),
                    }),
                },
                Default::default(),
            )
            .unwrap(),
        );
        let _ = std::fs::remove_dir_all(&dir);
        let err = unsafe {
            ModelRuntime::start_retaining_drain(
                manifest,
                config,
                4,
                8,
                frontend,
                None,
                crate::scheduler::PolicyConfig::default(),
                false,
            )
        }
        .err()
        .expect("DP-EP serving without matching peer manifests must be rejected");
        assert!(err.drained);
        assert!(
            err.message
                .to_string()
                .contains("mismatched rank manifests"),
            "{}",
            err.message
        );
    }

    #[test]
    fn cost_cache_startup_restore_shutdown_save_and_dual_catalog_isolation() {
        use crate::cache::Fence;
        use crate::execution::dp_ep::ExecutionMode;
        use crate::execution::{CompletionRecord, ExecutionTiming};
        use crate::model::ParallelismContract;
        use crate::scheduler::{PolicyConfig, RequestSpec, SchedulerLimits};

        let make_config = |parallelism: ParallelismContract, id_byte: u8| ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 128,
            contract: crate::model::testing::metadata(),
            identity: [id_byte; 32],
            model_id: "cost-cache-e2e".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 128,
                prefill_chunk_size: 64,
                pages: 32,
                snapshots: 16,
            },
            eos_token_ids: vec![0],
            sampling_defaults: Default::default(),
            sampling_ranges: Default::default(),
            max_new_tokens: 16,
            speculative_widths: (1..=8).collect(),
            speculative_fixed_width: None,
            speculative_token_capacity: 32,
            decode_weight_bytes: 0,
            parallelism,
        };

        let make_spec = |prompt_len: usize, token_id: u32| RequestSpec {
            prompt: vec![token_id; prompt_len],
            message_boundaries: Vec::new(),
            conditioning: Vec::new(),
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        };

        let run_one_step = |scheduler: &mut RequestScheduler,
                            req_cap: usize,
                            fence: &mut u64,
                            now_ns: &mut u64,
                            dur_fn: &dyn Fn(GraphKind) -> u64|
         -> Option<GraphKind> {
            scheduler.advance_to(*now_ns).unwrap();
            let plan = scheduler.plan()?;
            let kind = plan.kind;
            let f = Fence(*fence);
            scheduler.commit(&plan, f).unwrap();
            let mut records = vec![CompletionRecord::default(); req_cap];
            let mut produced_output = false;
            for (row, lane) in plan.lanes.iter().enumerate() {
                let r = scheduler.request(lane.request).unwrap();
                let lane_kind = plan.lane_kind(row);
                let end = lane.start_position + lane.tokens as u64;
                let emitted = match lane_kind {
                    GraphKind::Prefill | GraphKind::TerminalPrefill => {
                        usize::from(end == r.prompt_tokens as u64)
                    }
                    GraphKind::Decode | GraphKind::Resume => 1,
                    _ => 0,
                };
                if emitted > 0 {
                    produced_output = true;
                }
                let consumed = if matches!(
                    lane_kind,
                    GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
                ) {
                    r.consumed_tokens
                } else {
                    end
                };
                let generated = r.generated_tokens + emitted as u32;
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: f.0 as i64,
                    consumed_tokens: consumed as i64,
                    generated_tokens: generated as i64,
                    token_id: if emitted > 0 { 42 } else { -1 },
                    status: if emitted > 0 && generated == 4 {
                        2
                    } else {
                        1
                    },
                    ..Default::default()
                };
            }
            let dur_ns = dur_fn(kind);
            *now_ns += dur_ns;
            scheduler.advance_to(*now_ns).unwrap();
            let mut exec_timing = ExecutionTiming::default();
            exec_timing.gpu_ns[0] = Some(dur_ns);
            scheduler.complete(f, &records, exec_timing).unwrap();
            if produced_output {
                for lane in &plan.lanes {
                    let _ = scheduler.published_output(lane.request, f);
                }
            }
            *fence += 1;
            Some(kind)
        };

        let dir = std::env::temp_dir().join(format!(
            "helios-cost-cache-runtime-e2e-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Single-worker cold boot: missing cache fails open and saving an idle 0-observation
        //    scheduler must not create an empty cache file.
        let single_cfg = make_config(ParallelismContract::Tp, 71);
        let single_manifest = crate::model::testing::manifest(&single_cfg);
        let binding_240w = CostCacheBinding::for_test(dir.clone(), 1, "RTX PRO 6000/sm_120", 240);
        let mut sched1 = configure_scheduler_with_cost_cache(
            &single_cfg,
            &single_manifest,
            PolicyConfig::default(),
            Some(&binding_240w),
            "default",
        )
        .unwrap();
        let fp_240w = binding_240w.fingerprint(&single_cfg, "default");
        let cache_file_240w = fp_240w.resolve_cache_path(&dir);
        binding_240w.save_scheduler(&sched1, &single_cfg, "default");
        assert!(
            !cache_file_240w.exists(),
            "idle scheduler with zero live observations must not write an empty cache file"
        );

        // Observe live Init + Prefill + Decode durations through real RequestScheduler submission.
        let _req = sched1.admit(make_spec(24, 10)).unwrap();
        let mut fence = 1u64;
        let mut now_ns = 1_000_000u64;
        let req_cap = single_cfg.limits.request_capacity();
        for _ in 0..8 {
            let Some(_) = run_one_step(&mut sched1, req_cap, &mut fence, &mut now_ns, &|kind| {
                match kind {
                    GraphKind::Init => 250_000,
                    GraphKind::Prefill | GraphKind::TerminalPrefill => 3_500_000,
                    GraphKind::Snapshot => 400_000,
                    GraphKind::Decode => 1_800_000,
                    _ => 500_000,
                }
            }) else {
                break;
            };
            if sched1.export_cost_profile(fp_240w.clone(), 1).entries.len() >= 2 {
                break;
            }
        }
        let learned_entries = sched1.export_cost_profile(fp_240w.clone(), 1).entries;
        assert!(
            learned_entries.len() >= 2,
            "expected live observations across multiple graph kinds, got {}",
            learned_entries.len()
        );

        // Clean-shutdown save writes atomically to the fingerprinted cache file.
        binding_240w.save_scheduler(&sched1, &single_cfg, "default");
        assert!(cache_file_240w.exists());

        // 2. Fresh restart on the same binding restores every learned curve automatically at boot
        //    under `StaleRefresh`: durations are immediately active, queued in `stale_keys()`, and
        //    excluded from export (leaving the on-disk file untouched) until re-observed live.
        let mut sched2 = configure_scheduler_with_cost_cache(
            &single_cfg,
            &single_manifest,
            PolicyConfig::default(),
            Some(&binding_240w),
            "default",
        )
        .unwrap();
        let (restored_measured, restored_stale) = sched2.measured_and_stale_cost_counts();
        assert_eq!(restored_measured, learned_entries.len());
        assert_eq!(restored_stale, learned_entries.len());
        for learned in &learned_entries {
            assert!(
                sched2.has_cost_curve(learned.key.kind, learned.nanos),
                "expected restored curve {:?}={} ns to be active on Wave 1",
                learned.key.kind,
                learned.nanos
            );
        }
        assert!(
            sched2
                .export_cost_profile(fp_240w.clone(), 1)
                .entries
                .is_empty(),
            "un-reverified StaleRefresh curves must not re-export before live re-observation"
        );
        // Re-observing live clears `StaleRefresh` and makes the verified curves exportable again.
        let _req2 = sched2.admit(make_spec(24, 11)).unwrap();
        let mut fence2 = 1u64;
        let mut now_ns2 = 2_000_000u64;
        for _ in 0..8 {
            let Some(_) = run_one_step(
                &mut sched2,
                req_cap,
                &mut fence2,
                &mut now_ns2,
                &|kind| match kind {
                    GraphKind::Init => 260_000,
                    GraphKind::Prefill | GraphKind::TerminalPrefill => 3_600_000,
                    GraphKind::Snapshot => 410_000,
                    GraphKind::Decode => 1_850_000,
                    _ => 510_000,
                },
            ) else {
                break;
            };
            if !sched2
                .export_cost_profile(fp_240w.clone(), 2)
                .entries
                .is_empty()
            {
                break;
            }
        }
        assert!(
            !sched2
                .export_cost_profile(fp_240w.clone(), 2)
                .entries
                .is_empty(),
            "live re-observation must clear StaleRefresh so verified curves export cleanly"
        );

        // 3. Different power-cap bucket (450 W vs 240 W) and different TP world size (TP=4 vs TP=1)
        //    each isolate into separate cache files and start cold cleanly (fail-open).
        let binding_450w = CostCacheBinding::for_test(dir.clone(), 1, "RTX PRO 6000/sm_120", 450);
        let sched_450w = configure_scheduler_with_cost_cache(
            &single_cfg,
            &single_manifest,
            PolicyConfig::default(),
            Some(&binding_450w),
            "default",
        )
        .unwrap();
        assert_eq!(
            sched_450w.measured_and_stale_cost_counts().0,
            0,
            "450 W boot must not inherit 240 W persisted step curves"
        );
        let binding_tp4 = CostCacheBinding::for_test(dir.clone(), 4, "RTX PRO 6000/sm_120", 240);
        let sched_tp4 = configure_scheduler_with_cost_cache(
            &single_cfg,
            &single_manifest,
            PolicyConfig::default(),
            Some(&binding_tp4),
            "default",
        )
        .unwrap();
        assert_eq!(
            sched_tp4.measured_and_stale_cost_counts().0,
            0,
            "TP=4 boot must not inherit TP=1 persisted step curves"
        );

        // 4. Dual-catalog Wide + Narrow DP-EP isolation: configure_dual_rank_scheduler_with_overflow_and_cost_cache
        //    loads and persists Wide and Narrow catalogs under strictly distinct files & fingerprints.
        let mut dual_cfg = make_config(
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
            72,
        );
        let mut dual_manifest = crate::model::testing::manifest(&dual_cfg);
        let narrow_batch_cap = 4usize;
        let mut narrow_extras = Vec::new();
        let mut narrow_contracts = Vec::new();
        for g in &dual_manifest.graphs {
            let mirror = matches!(
                g.kind,
                GraphKind::Prefill
                    | GraphKind::TerminalPrefill
                    | GraphKind::Decode
                    | GraphKind::Resume
                    | GraphKind::Speculative
            ) && g.batch_capacity <= narrow_batch_cap;
            if mirror {
                let mut n = g.clone();
                n.name = format!("narrow-{}", g.name);
                narrow_extras.push(n);
                if let Ok(sem) = dual_cfg.contract.graph(&g.name) {
                    let mut n_sem = sem.clone();
                    n_sem.graph = format!("narrow-{}", g.name);
                    narrow_contracts.push(n_sem);
                }
            }
        }
        dual_manifest.graphs.extend(narrow_extras);
        dual_cfg.contract.graphs.extend(narrow_contracts);
        for (i, g) in dual_manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }

        let (mut active_narrow, dual_state) =
            dp_ep_runtime::configure_dual_rank_scheduler_with_overflow_and_cost_cache(
                &dual_cfg,
                &dual_manifest,
                PolicyConfig::default(),
                None,
                false,
                Some(&binding_240w),
            )
            .unwrap();
        let (mode, mut standby_wide) = dual_state.expect("dual catalog expected");
        assert_eq!(mode, ExecutionMode::Narrow);

        // Observe Init + Prefill on Narrow (Prefill = 111 us), swap to Wide, and observe
        // Prefill on Wide (Prefill = 999 us). Init is a shared maintenance graph copied on
        // swap_catalog, whereas Prefill/Decode/Speculative curves must stay strictly isolated
        // per catalog across save and restart.
        let fp_narrow = binding_240w.fingerprint(&dual_cfg, "narrow");
        let fp_wide = binding_240w.fingerprint(&dual_cfg, "wide");
        assert_ne!(
            fp_narrow.resolve_cache_path(&dir),
            fp_wide.resolve_cache_path(&dir)
        );
        let mut dual_fence = 1u64;
        let mut dual_now_ns = 10_000u64;
        let dual_req_cap = dual_cfg.limits.request_capacity();
        let narrow_req = active_narrow.admit(make_spec(64, 1)).unwrap();
        let mut saw_narrow_prefill = false;
        for _ in 0..4 {
            let kind = run_one_step(
                &mut active_narrow,
                dual_req_cap,
                &mut dual_fence,
                &mut dual_now_ns,
                &|k| match k {
                    GraphKind::Prefill | GraphKind::TerminalPrefill => 111_000,
                    _ => 50_000,
                },
            )
            .unwrap();
            if matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill) {
                saw_narrow_prefill = true;
                break;
            }
        }
        assert!(saw_narrow_prefill, "expected Narrow Prefill observation");
        active_narrow.cancel(narrow_req).unwrap();

        active_narrow.swap_catalog(&mut standby_wide).unwrap();
        let _ = active_narrow.admit(make_spec(64, 2)).unwrap();
        let mut saw_wide_prefill = false;
        for _ in 0..4 {
            let kind = run_one_step(
                &mut active_narrow,
                dual_req_cap,
                &mut dual_fence,
                &mut dual_now_ns,
                &|k| match k {
                    GraphKind::Prefill | GraphKind::TerminalPrefill => 999_000,
                    _ => 50_000,
                },
            )
            .unwrap();
            if matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill) {
                saw_wide_prefill = true;
                break;
            }
        }
        assert!(saw_wide_prefill, "expected Wide Prefill observation");

        // Save both active Wide and standby Narrow catalogs (mirroring rank-0 shutdown).
        binding_240w.save_scheduler(&active_narrow, &dual_cfg, "wide");
        binding_240w.save_catalog(&standby_wide, &dual_cfg, "narrow");

        // Fresh dual-catalog restart restores Wide and Narrow independently.
        let (restarted_narrow, restarted_dual) =
            dp_ep_runtime::configure_dual_rank_scheduler_with_overflow_and_cost_cache(
                &dual_cfg,
                &dual_manifest,
                PolicyConfig::default(),
                None,
                false,
                Some(&binding_240w),
            )
            .unwrap();
        let (_, restarted_wide) = restarted_dual.unwrap();
        assert!(
            restarted_narrow.has_cost_curve(GraphKind::Prefill, 111_000)
                || restarted_narrow.has_cost_curve(GraphKind::TerminalPrefill, 111_000),
            "Narrow restart must restore its own 111 us Prefill curve under StaleRefresh"
        );
        assert!(
            restarted_wide.has_cost_curve(GraphKind::Prefill, 999_000)
                || restarted_wide.has_cost_curve(GraphKind::TerminalPrefill, 999_000),
            "Wide restart must restore its own 999 us Prefill curve under StaleRefresh"
        );
        assert!(
            !restarted_narrow.has_cost_curve(GraphKind::Prefill, 999_000)
                && !restarted_narrow.has_cost_curve(GraphKind::TerminalPrefill, 999_000),
            "Wide curves must never leak into Narrow catalog"
        );
        assert!(
            !restarted_wide.has_cost_curve(GraphKind::Prefill, 111_000)
                && !restarted_wide.has_cost_curve(GraphKind::TerminalPrefill, 111_000),
            "Narrow curves must never leak into Wide catalog"
        );
        assert_eq!(
            restarted_narrow.measured_and_stale_cost_counts().0,
            restarted_narrow.measured_and_stale_cost_counts().1,
            "all restored Narrow curves must start queued in stale_keys()"
        );
        assert_eq!(
            restarted_wide.measured_and_stale_cost_counts().0,
            restarted_wide.measured_and_stale_cost_counts().1,
            "all restored Wide curves must start queued in stale_keys()"
        );
        assert!(
            restarted_narrow
                .export_cost_profile(fp_narrow, 1)
                .entries
                .is_empty()
        );
        assert!(
            restarted_wide
                .export_cost_profile(fp_wide, 1)
                .entries
                .is_empty()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn single_worker_shutdown_hook_persists_only_on_clean_drained_exit() {
        use crate::cache::Fence;
        use crate::execution::{CompletionRecord, ExecutionTiming};
        use crate::model::ParallelismContract;
        use crate::scheduler::{PolicyConfig, RequestSpec, SchedulerLimits};
        use sha2::{Digest, Sha256};

        let config = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 128,
            contract: crate::model::testing::metadata(),
            identity: [73; 32],
            model_id: "cost-cache-shutdown-hook".into(),
            limits: SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 128,
                prefill_chunk_size: 64,
                pages: 32,
                snapshots: 16,
            },
            eos_token_ids: vec![0],
            sampling_defaults: Default::default(),
            sampling_ranges: Default::default(),
            max_new_tokens: 16,
            speculative_widths: (1..=8).collect(),
            speculative_fixed_width: None,
            speculative_token_capacity: 32,
            decode_weight_bytes: 0,
            parallelism: ParallelismContract::Tp,
        };
        let manifest = crate::model::testing::manifest(&config);

        let dir = std::env::temp_dir().join(format!(
            "helios-cost-cache-shutdown-hook-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let vocab: tokenizers::models::bpe::Vocab = [("<eos>", 0u32), ("a", 1u32)]
            .into_iter()
            .map(|(k, v)| (k.to_owned(), v))
            .collect();
        let tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tok_path = dir.join("tokenizer.json");
        std::fs::write(&tok_path, &tok_bytes).unwrap();
        let tpl_bytes = b"{% mark %}{{ messages[0].content }}";
        let tpl_path = dir.join("chat.jinja");
        std::fs::write(&tpl_path, tpl_bytes).unwrap();
        let frontend = Arc::new(
            crate::frontend::Frontend::load(
                crate::frontend::FrontendAssets {
                    tokenizer: crate::frontend::Asset {
                        range: None,
                        path: tok_path,
                        sha256: format!("{:x}", Sha256::digest(&tok_bytes)),
                    },
                    tokens: Default::default(),
                    chat_template: Some(crate::frontend::Asset {
                        range: None,
                        path: tpl_path,
                        sha256: format!("{:x}", Sha256::digest(tpl_bytes)),
                    }),
                },
                Default::default(),
            )
            .unwrap(),
        );

        let cache_dir = dir.join("cache");
        let binding = CostCacheBinding::for_test(cache_dir.clone(), 1, "RTX PRO 6000/sm_120", 240);
        let fp = binding.fingerprint(&config, "default");
        let cache_file = fp.resolve_cache_path(&cache_dir);

        let make_observed_scheduler = || {
            let mut sched = configure_scheduler_with_cost_cache(
                &config,
                &manifest,
                PolicyConfig::default(),
                Some(&binding),
                "default",
            )
            .unwrap();
            let _req = sched
                .admit(RequestSpec {
                    prompt: vec![1; 24],
                    message_boundaries: Vec::new(),
                    conditioning: Vec::new(),
                    max_new_tokens: 4,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap();
            let req_cap = config.limits.request_capacity();
            let mut fence = 1u64;
            let mut now_ns = 1_000_000u64;
            for _ in 0..4 {
                sched.advance_to(now_ns).unwrap();
                let Some(plan) = sched.plan() else {
                    break;
                };
                let f = Fence(fence);
                sched.commit(&plan, f).unwrap();
                let mut records = vec![CompletionRecord::default(); req_cap];
                let mut produced_output = false;
                for (row, lane) in plan.lanes.iter().enumerate() {
                    let r = sched.request(lane.request).unwrap();
                    let lane_kind = plan.lane_kind(row);
                    let end = lane.start_position + lane.tokens as u64;
                    let emitted = match lane_kind {
                        GraphKind::Prefill | GraphKind::TerminalPrefill => {
                            usize::from(end == r.prompt_tokens as u64)
                        }
                        GraphKind::Decode | GraphKind::Resume => 1,
                        _ => 0,
                    };
                    if emitted > 0 {
                        produced_output = true;
                    }
                    let consumed = if matches!(
                        lane_kind,
                        GraphKind::Init
                            | GraphKind::Restore
                            | GraphKind::Snapshot
                            | GraphKind::Vision
                    ) {
                        r.consumed_tokens
                    } else {
                        end
                    };
                    let generated = r.generated_tokens + emitted as u32;
                    records[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: f.0 as i64,
                        consumed_tokens: consumed as i64,
                        generated_tokens: generated as i64,
                        token_id: if emitted > 0 { 42 } else { -1 },
                        status: if emitted > 0 && generated == 4 { 2 } else { 1 },
                        ..Default::default()
                    };
                }
                now_ns += 750_000;
                sched.advance_to(now_ns).unwrap();
                let mut exec_timing = ExecutionTiming::default();
                exec_timing.gpu_ns[0] = Some(750_000);
                sched.complete(f, &records, exec_timing).unwrap();
                if produced_output {
                    for lane in &plan.lanes {
                        let _ = sched.published_output(lane.request, f);
                    }
                }
                fence += 1;
                if sched.export_cost_profile(fp.clone(), 1).entries.len() >= 2 {
                    break;
                }
            }
            assert!(!sched.export_cost_profile(fp.clone(), 1).entries.is_empty());
            sched
        };

        let run_hook = |sched: RequestScheduler, error: Option<Error>, shutdown: Shutdown| {
            let stop = Arc::new(AtomicBool::new(true));
            let metrics = Arc::new(crate::server::metrics::Metrics::with_request_capacity(
                config.limits.pages,
                config.contract.cache.page_tokens,
                config.decode_weight_bytes,
                config.completion_token_capacity,
                config.limits.request_capacity(),
            ));
            let (_tx, rx) = mpsc::sync_channel(4);
            let (_admin_tx, admin_rx) = mpsc::channel();
            let mut worker = Worker::new(
                &config,
                &frontend,
                &stop,
                &metrics,
                sched,
                rx,
                admin_rx,
                Arc::new(Mutex::new(None)),
                Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
                4,
            );
            finish_single_worker_shutdown(
                &mut worker,
                &config,
                Some(&binding),
                &metrics,
                error,
                shutdown,
            )
        };

        // 1. Undrained shutdown must NOT persist.
        let out_undrained = run_hook(
            make_observed_scheduler(),
            None,
            Shutdown {
                drained: false,
                error: None,
            },
        );
        assert!(!out_undrained.drained);
        assert!(!cache_file.exists());

        // 2. Worker error must NOT persist even when drained.
        let out_worker_err = run_hook(
            make_observed_scheduler(),
            Some(Error::execution(
                ExecutionError::Worker,
                "simulated failure",
            )),
            Shutdown {
                drained: true,
                error: None,
            },
        );
        assert!(out_worker_err.error.is_some());
        assert!(!cache_file.exists());

        // 3. Executor shutdown error must NOT persist even when drained.
        let out_shutdown_err = run_hook(
            make_observed_scheduler(),
            None,
            Shutdown {
                drained: true,
                error: Some(Error::execution(ExecutionError::Worker, "close error")),
            },
        );
        assert!(out_shutdown_err.error.is_some());
        assert!(!cache_file.exists());

        // 4. Clean drained shutdown with zero errors MUST persist via production hook.
        let out_clean = run_hook(
            make_observed_scheduler(),
            None,
            Shutdown {
                drained: true,
                error: None,
            },
        );
        assert!(out_clean.drained && out_clean.error.is_none());
        assert!(
            cache_file.exists(),
            "clean drained single-worker shutdown must persist cost curves"
        );
        let saved_before = crate::scheduler::CostCurveSnapshot::read_fail_open(&cache_file)
            .expect("persisted snapshot must parse cleanly");
        assert!(!saved_before.entries.is_empty());

        // 5. Idle restart + clean shutdown must NOT overwrite or re-stamp un-reverified curves.
        let restored_idle = configure_scheduler_with_cost_cache(
            &config,
            &manifest,
            PolicyConfig::default(),
            Some(&binding),
            "default",
        )
        .unwrap();
        assert!(restored_idle.measured_and_stale_cost_counts().0 > 0);
        assert_eq!(
            restored_idle.measured_and_stale_cost_counts().0,
            restored_idle.measured_and_stale_cost_counts().1
        );
        let original_bytes = std::fs::read(&cache_file).unwrap();
        let _ = run_hook(
            restored_idle,
            None,
            Shutdown {
                drained: true,
                error: None,
            },
        );
        assert_eq!(
            std::fs::read(&cache_file).unwrap(),
            original_bytes,
            "idle restart under StaleRefresh must preserve original on-disk file without re-stamping"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn detect_cost_cache_hardware_handles_pci_order_uuids_mig_and_heterogeneous_hosts() {
        struct MockProbe {
            gpus: Vec<ProbedGpu>,
            uuids: std::collections::HashMap<String, ProbedGpu>,
        }
        impl CostCacheHardwareProbe for MockProbe {
            fn enumerate_gpus(&self) -> Vec<ProbedGpu> {
                self.gpus.clone()
            }
            fn gpu_by_uuid(&self, uuid: &str) -> Option<ProbedGpu> {
                self.uuids.get(uuid).cloned()
            }
        }

        let rtx_pro = |nvml_index, bus, power| ProbedGpu {
            nvml_index,
            pci_location: Some((0, bus, 0)),
            name: "RTX PRO 6000".into(),
            compute_capability: Some((12, 0)),
            power_limit_watts: power,
        };
        let rtx_5090 = |nvml_index, bus, power| ProbedGpu {
            nvml_index,
            pci_location: Some((0, bus, 0)),
            name: "RTX 5090".into(),
            compute_capability: Some((12, 0)),
            power_limit_watts: power,
        };

        // 1. Homogeneous 4x fleet: order-invariant regardless of CUDA_DEVICE_ORDER.
        let homogeneous = MockProbe {
            gpus: vec![
                rtx_pro(0, 0x01, Some(240)),
                rtx_pro(1, 0x21, Some(240)),
                rtx_pro(2, 0x81, Some(240)),
                rtx_pro(3, 0xa1, Some(240)),
            ],
            uuids: Default::default(),
        };
        assert_eq!(
            resolve_cost_cache_hardware(&homogeneous, 4, None, None),
            ("RTX PRO 6000/sm_120".into(), 240)
        );
        assert_eq!(
            resolve_cost_cache_hardware(&homogeneous, 2, Some("2,3"), None),
            ("RTX PRO 6000/sm_120".into(), 240)
        );

        // 2. Heterogeneous host with inverted NVML vs PCI bus order:
        //    NVML index 0 is bus 0x81 (RTX PRO 6000 @ 240 W),
        //    NVML index 1 is bus 0x01 (RTX 5090 @ 450 W).
        let gpu_uuid = "GPU-11111111-2222-3333-4444-555555555555";
        let mig_uuid = "MIG-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee";
        let mig_gpu = ProbedGpu {
            nvml_index: u32::MAX,
            pci_location: None,
            name: "H100 3g.40gb".into(),
            compute_capability: Some((9, 0)),
            power_limit_watts: None,
        };
        let mut uuids = std::collections::HashMap::new();
        uuids.insert(gpu_uuid.into(), rtx_pro(0, 0x81, Some(240)));
        uuids.insert(mig_uuid.into(), mig_gpu);
        let hetero = MockProbe {
            gpus: vec![rtx_pro(0, 0x81, Some(240)), rtx_5090(1, 0x01, Some(450))],
            uuids,
        };

        // Under PCI_BUS_ID, CUDA ordinal 0 is bus 0x01 (RTX 5090), ordinal 1 is bus 0x81 (RTX PRO 6000).
        assert_eq!(
            resolve_cost_cache_hardware(&hetero, 1, Some("0"), Some("PCI_BUS_ID")),
            ("RTX 5090/sm_120".into(), 450)
        );
        assert_eq!(
            resolve_cost_cache_hardware(&hetero, 1, Some("1"), Some("PCI_BUS_ID")),
            ("RTX PRO 6000/sm_120".into(), 240)
        );
        // Fleet min power tracks the lowest power-capped visible GPU.
        assert_eq!(
            resolve_cost_cache_hardware(&hetero, 2, Some("0,1"), Some("PCI_BUS_ID")),
            ("RTX 5090/sm_120".into(), 240)
        );

        // Under unset / FASTEST_FIRST on a heterogeneous host, proper subsets isolate
        // deterministically without mis-attributing PCI index 0 to FASTEST_FIRST ordinal 0.
        let sub0 = resolve_cost_cache_hardware(&hetero, 1, Some("0"), None);
        let sub1 = resolve_cost_cache_hardware(&hetero, 1, Some("1"), Some("FASTEST_FIRST"));
        assert_eq!(sub0, ("unpinned-cuda-order(0)".into(), 0));
        assert_eq!(sub1, ("unpinned-cuda-order(1)".into(), 0));
        assert_ne!(sub0, sub1);
        // Selecting all host GPUs knows the exact set and minimum fleet power cap.
        assert_eq!(
            resolve_cost_cache_hardware(&hetero, 2, Some("0,1"), None),
            (
                "heterogeneous[RTX 5090/sm_120+RTX PRO 6000/sm_120]".into(),
                240
            )
        );

        // GPU- and MIG- UUID entries resolve directly regardless of CUDA_DEVICE_ORDER.
        assert_eq!(
            resolve_cost_cache_hardware(&hetero, 1, Some(gpu_uuid), None),
            ("RTX PRO 6000/sm_120".into(), 240)
        );
        assert_eq!(
            resolve_cost_cache_hardware(&hetero, 1, Some(mig_uuid), None),
            ("H100 3g.40gb/sm_90".into(), 0)
        );

        // Empty or negative CUDA_VISIBLE_DEVICES hides GPUs (never silently falls back to GPU 0),
        // and invalid trailing tokens truncate parsing just like the CUDA runtime.
        assert_eq!(
            resolve_cost_cache_hardware(&homogeneous, 1, Some(""), None),
            ("unknown".into(), 0)
        );
        assert_eq!(
            resolve_cost_cache_hardware(&homogeneous, 1, Some("-1"), None),
            ("unknown".into(), 0)
        );
        assert_eq!(
            resolve_cost_cache_hardware(&hetero, 2, Some("0,-1,1"), Some("PCI_BUS_ID")),
            ("RTX 5090/sm_120".into(), 450)
        );

        // Smoke-check live CostCacheBinding::detect (fail-open with or without NVML installed).
        let detected =
            CostCacheBinding::detect(std::path::PathBuf::from("/tmp/cost-cache"), 1, false);
        assert!(!detected.device_arch.is_empty());
    }

    #[test]
    fn explicit_file_cost_cache_detects_foreign_fingerprint_overwrite() {
        let dir = std::env::temp_dir().join(format!(
            "helios-cost-cache-foreign-overwrite-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let explicit_file = dir.join("shared.helios-cache");
        let fp_240w = crate::scheduler::CostCurveFingerprint::new(
            "pkg-a",
            1,
            "RTX PRO 6000/sm_120",
            240,
            "default",
        );
        let fp_450w = crate::scheduler::CostCurveFingerprint::new(
            "pkg-a",
            1,
            "RTX PRO 6000/sm_120",
            450,
            "default",
        );
        let snapshot = crate::scheduler::CostCurveSnapshot {
            fingerprint: fp_240w.clone(),
            saved_at_unix_s: 1_797_000_000,
            entries: Vec::new(),
        };
        snapshot.write_atomic(&explicit_file).unwrap();

        let file_binding =
            CostCacheBinding::for_test(explicit_file.clone(), 1, "RTX PRO 6000/sm_120", 450);
        assert_eq!(
            file_binding.detect_foreign_overwrite(&explicit_file, &fp_240w),
            None,
            "same-fingerprint refresh must not trigger foreign overwrite warning"
        );
        assert_eq!(
            file_binding.detect_foreign_overwrite(&explicit_file, &fp_450w),
            Some(fp_240w.clone()),
            "explicit file save must detect pre-existing foreign configuration"
        );

        let dir_binding = CostCacheBinding::for_test(dir.clone(), 1, "RTX PRO 6000/sm_120", 450);
        assert_eq!(
            dir_binding.detect_foreign_overwrite(&explicit_file, &fp_450w),
            None,
            "directory-mode caches isolate by fingerprint and never trigger foreign overwrite"
        );
        assert_ne!(
            fp_240w.resolve_cache_path(&dir),
            fp_450w.resolve_cache_path(&dir)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn complete_follow_ups_lane_mask_and_batched_publication_match_legacy_semantics() {
        use crate::execution::{LaneMask, REQUEST_LANES};
        use crate::scheduler::RequestHandle;

        // Simulate a C2048 (`512` lanes/rank, up to 4 tokens/lane) speculative wave where
        // every 16th lane stops/transitions mid-burst and every other lane publishes 3..4 tokens.
        let mut generated = Vec::with_capacity(REQUEST_LANES * 4);
        for slot in 0..REQUEST_LANES {
            let count = if slot % 3 == 0 { 4 } else { 3 };
            for tok in 0..count {
                generated.push((
                    RequestHandle {
                        slot: slot as u32,
                        generation: 10 + slot as u64,
                    },
                    100 + tok as u32,
                ));
            }
        }

        // Legacy oracle: 4-way linear Vec scan + per-token publication checks.
        let mut legacy_stopped = Vec::new();
        let mut legacy_trans = Vec::new();
        let mut legacy_cp = Vec::new();
        let mut legacy_guard = Vec::new();
        let mut legacy_pos = vec![0usize; REQUEST_LANES];
        let mut legacy_emitted = vec![0u32; REQUEST_LANES];
        let mut legacy_pub_slots = LaneMask::EMPTY;
        for &(handle, _) in &generated {
            let slot = handle.slot as usize;
            let pos = legacy_pos[slot];
            legacy_pos[slot] += 1;
            if legacy_stopped.contains(&handle)
                || legacy_trans.iter().any(|h| *h == handle)
                || legacy_cp.iter().any(|h| *h == handle)
                || legacy_guard.iter().any(|h| *h == handle)
            {
                continue;
            }
            legacy_emitted[slot] += 1;
            legacy_pub_slots.insert(slot);
            if pos == 1 {
                match slot % 64 {
                    0 => legacy_stopped.push(handle),
                    16 => legacy_trans.push(handle),
                    32 => legacy_cp.push(handle),
                    48 => legacy_guard.push(handle),
                    _ => {}
                }
            }
        }

        // Optimized path: `LaneMask` `skip_mask` + stack `positions` + once-per-slot `published_mask`.
        let mut skip_mask = LaneMask::EMPTY;
        let mut published_mask = LaneMask::EMPTY;
        let mut opt_stopped = Vec::new();
        let mut opt_trans = Vec::new();
        let mut opt_cp = Vec::new();
        let mut opt_guard = Vec::new();
        let mut opt_pos = [0usize; REQUEST_LANES];
        let mut opt_emitted = [0u32; REQUEST_LANES];
        let mut clock_calls = 0usize;
        let mut published_calls = 0usize;
        for &(handle, _) in &generated {
            let slot = handle.slot as usize;
            let pos = opt_pos[slot];
            opt_pos[slot] += 1;
            if skip_mask.contains(slot) {
                continue;
            }
            opt_emitted[slot] += 1;
            if !published_mask.contains(slot) {
                if clock_calls == 0 {
                    clock_calls += 1;
                }
                published_calls += 1;
                published_mask.insert(slot);
            }
            if pos == 1 {
                match slot % 64 {
                    0 => {
                        skip_mask.insert(slot);
                        opt_stopped.push(handle);
                    }
                    16 => {
                        skip_mask.insert(slot);
                        opt_trans.push(handle);
                    }
                    32 => {
                        skip_mask.insert(slot);
                        opt_cp.push(handle);
                    }
                    48 => {
                        skip_mask.insert(slot);
                        opt_guard.push(handle);
                    }
                    _ => {}
                }
            }
        }

        assert_eq!(opt_stopped, legacy_stopped);
        assert_eq!(opt_trans, legacy_trans);
        assert_eq!(opt_cp, legacy_cp);
        assert_eq!(opt_guard, legacy_guard);
        assert_eq!(opt_emitted.as_slice(), legacy_emitted.as_slice());
        assert_eq!(published_mask, legacy_pub_slots);
        assert_eq!(clock_calls, 1);
        assert_eq!(published_calls, REQUEST_LANES);
    }

    #[test]
    #[ignore = "off-card CPU release A/B microbenchmark; run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_worker_complete_loop_hotpath_ab() {
        use crate::execution::{LaneMask, REQUEST_LANES};
        use crate::scheduler::RequestHandle;
        use std::hint::black_box;
        use std::time::Instant;

        const ITERS: usize = 5_000;
        let mut generated = Vec::with_capacity(REQUEST_LANES * 4);
        for slot in 0..REQUEST_LANES {
            let count = if slot % 2 == 0 { 4 } else { 3 };
            for tok in 0..count {
                generated.push((
                    RequestHandle {
                        slot: slot as u32,
                        generation: 100 + slot as u64,
                    },
                    tok as u32,
                ));
            }
        }

        // Legacy oracle: per-wave heap `burst_counts`/`positions`, 4-way Vec linear scans,
        // and per-token `monotonic_ns()` clock sampling.
        let mut legacy_sum = 0u64;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let mut burst_counts = vec![0u32; REQUEST_LANES];
            for &(handle, _) in black_box(&generated) {
                burst_counts[handle.slot as usize] += 1;
            }
            for (slot, &count) in burst_counts.iter().enumerate() {
                if count != 0 {
                    legacy_sum = legacy_sum.wrapping_add(slot as u64);
                }
            }
            let mut stopped = Vec::new();
            let mut trans = Vec::new();
            let mut cp = Vec::new();
            let mut guard = Vec::new();
            let mut positions = vec![0usize; REQUEST_LANES];
            let mut last_ns = 0u64;
            for &(handle, _) in black_box(&generated) {
                let slot = handle.slot as usize;
                let pos = positions[slot];
                positions[slot] += 1;
                if stopped.contains(&handle)
                    || trans.iter().any(|h| *h == handle)
                    || cp.iter().any(|h| *h == handle)
                    || guard.iter().any(|h| *h == handle)
                {
                    continue;
                }
                last_ns = crate::server::observation::monotonic_ns();
                legacy_sum = legacy_sum.wrapping_add(pos as u64);
                if pos == 1 {
                    match slot % 64 {
                        0 => stopped.push(handle),
                        16 => trans.push(handle),
                        32 => cp.push(handle),
                        48 => guard.push(handle),
                        _ => {}
                    }
                }
            }
            black_box(last_ns);
        }
        let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        // Optimized path: stack arrays + `LaneMask` (`burst_mask`, `skip_mask`, `published_mask`)
        // + once-per-wave `monotonic_ns()`.
        let mut opt_sum = 0u64;
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let mut burst_counts = [0u32; REQUEST_LANES];
            let mut burst_mask = LaneMask::EMPTY;
            for &(handle, _) in black_box(&generated) {
                let slot = handle.slot as usize;
                burst_counts[slot] += 1;
                burst_mask.insert(slot);
            }
            for slot in burst_mask.iter() {
                opt_sum = opt_sum.wrapping_add(slot as u64);
            }
            let mut skip_mask = LaneMask::EMPTY;
            let mut published_mask = LaneMask::EMPTY;
            let mut publication_advanced = false;
            let mut stopped = Vec::new();
            let mut trans = Vec::new();
            let mut cp = Vec::new();
            let mut guard = Vec::new();
            let mut positions = [0usize; REQUEST_LANES];
            let mut last_ns = 0u64;
            for &(handle, _) in black_box(&generated) {
                let slot = handle.slot as usize;
                let pos = positions[slot];
                positions[slot] += 1;
                if skip_mask.contains(slot) {
                    continue;
                }
                if !published_mask.contains(slot) {
                    if !publication_advanced {
                        last_ns = crate::server::observation::monotonic_ns();
                        publication_advanced = true;
                    }
                    published_mask.insert(slot);
                }
                opt_sum = opt_sum.wrapping_add(pos as u64);
                if pos == 1 {
                    match slot % 64 {
                        0 => {
                            skip_mask.insert(slot);
                            stopped.push(handle);
                        }
                        16 => {
                            skip_mask.insert(slot);
                            trans.push(handle);
                        }
                        32 => {
                            skip_mask.insert(slot);
                            cp.push(handle);
                        }
                        48 => {
                            skip_mask.insert(slot);
                            guard.push(handle);
                        }
                        _ => {}
                    }
                }
            }
            black_box((last_ns, stopped.len(), trans.len(), cp.len(), guard.len()));
        }
        let opt_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        assert_eq!(legacy_sum, opt_sum);
        eprintln!(
            "BENCH_WORKER_COMPLETE_C2048 (B=512, {} tokens/wave, 32 follow-ups, iters={ITERS}): \
             legacy={legacy_us:.2}us/wave opt={opt_us:.2}us/wave speedup={:.2}x checksum={opt_sum}",
            generated.len(),
            legacy_us / opt_us
        );
    }
}

#[path = "runtime/dp_ep_downshift.rs"]
mod dp_ep_downshift;

#[path = "runtime/dp_ep_runtime.rs"]
pub(super) mod dp_ep_runtime;

#[path = "runtime/prefix_coalesce.rs"]
mod prefix_coalesce;

#[cfg(test)]
#[path = "runtime/phase_tests.rs"]
mod phase_tests;

#[cfg(test)]
#[path = "runtime/admission_priority_tests.rs"]
mod admission_priority_tests;

#[cfg(all(test, feature = "runtime-core"))]
mod prompt_tests;
