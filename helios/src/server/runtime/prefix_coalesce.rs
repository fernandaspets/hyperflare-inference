/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! In-flight shared-prefix coalescing at admission.
//!
//! When a cold burst of concurrent requests arrives sharing an uncached system prompt or
//! message-boundary prefix, eagerly admitting all of them before the first leader finishes
//! prefilling causes every request to recompute the same prefix from scratch. Deferring
//! matching followers in `Worker::pending` until the active leader crosses and publishes its
//! shared checkpoint lets followers immediately restore the published prefix without holding
//! scheduler slots or KV pages and without head-of-line blocking unrelated prompts.

use super::{Active, Prompt};
use crate::scheduler::{LiveRequest, RequestHandle, RequestPhase, RequestScheduler};

/// Minimum uncached prefix tokens saved to justify waiting for an active prefilling leader.
/// Scales with page size (at least 4 KV pages, floored at 256 tokens) so tiny prompts never stall.
pub(super) fn min_coalesce_gain(page_tokens: usize) -> usize {
    page_tokens.saturating_mul(4).max(256)
}

fn prompt_is_coalesceable(prompt: &Prompt) -> bool {
    !prompt.prompt_logprobs
        && prompt.conditioned_inputs.is_empty()
        && prompt.conditioning.is_empty()
        && prompt.data.spans.is_empty()
}

#[inline]
pub(super) fn prompt_can_coalesce(
    page_tokens: usize,
    prompt: &Prompt,
    resident_tokens: usize,
) -> bool {
    prompt_is_coalesceable(prompt)
        && prompt.tokens.len().saturating_sub(resident_tokens) >= min_coalesce_gain(page_tokens)
}

pub(super) fn scheduler_can_publish_checkpoint(scheduler: &RequestScheduler) -> bool {
    scheduler.free_snapshot_count() > 0
        || scheduler
            .cache()
            .evictable_snapshots(None, true, None)
            .next()
            .is_some()
}

/// Returns `true` when `handle` is live in a phase where [`live_pending_at`] can
/// still return `true` for some future checkpoint boundary (`Initialize`, `Restore`,
/// `Prefill`, or `Snapshot`). Active slots already in `Decode` (or `Inbound`) can
/// never act as in-flight prefix leaders and may be skipped in O(1).
#[inline]
pub(super) fn slot_is_potential_leader(
    scheduler: &RequestScheduler,
    handle: RequestHandle,
) -> bool {
    scheduler.request(handle).is_ok_and(|live| {
        matches!(
            live.phase,
            RequestPhase::Initialize
                | RequestPhase::Restore
                | RequestPhase::Prefill
                | RequestPhase::Snapshot
        )
    })
}

/// Phase-level pending predicate shared by per-boundary checks and the per-leader
/// `max_target` upper-bound filter in [`find_leader_inner`].
///
/// Monotone in `target_tokens` across every [`RequestPhase`]: if `phase_pending_at`
/// is `false` at `max_target`, it is guaranteed `false` for every `target <= max_target`.
#[inline]
fn phase_pending_at(
    phase: RequestPhase,
    consumed_tokens: u64,
    scheduled_consumed: u64,
    target_tokens: usize,
) -> bool {
    let target = target_tokens as u64;
    match phase {
        RequestPhase::Initialize | RequestPhase::Restore => consumed_tokens < target,
        RequestPhase::Prefill => consumed_tokens < target && scheduled_consumed <= target,
        RequestPhase::Snapshot => consumed_tokens <= target,
        _ => false,
    }
}

#[inline]
fn live_pending_at(live: &LiveRequest, target_tokens: usize) -> bool {
    phase_pending_at(
        live.phase,
        live.consumed_tokens,
        live.scheduled_consumed(),
        target_tokens,
    )
}

/// Returns `true` while `leader` is still actively prefilling toward `target_tokens` or running
/// its `Snapshot` capture at `target_tokens`. Returns `false` the instant the checkpoint is
/// published (leaving `Snapshot` at `consumed_tokens >= target_tokens`), a prefill chunk is
/// scheduled past `target_tokens` without cutting there, or the leader exits prefill / cancels /
/// completes.
pub(super) fn leader_pending(
    scheduler: &RequestScheduler,
    leader: RequestHandle,
    target_tokens: usize,
) -> bool {
    scheduler
        .request(leader)
        .is_ok_and(|live| live_pending_at(live, target_tokens))
}

/// Compares two equal-length token slices, returning `None` when identical or
/// `Some(offset)` for the earliest index where `a[offset] != b[offset]`.
///
/// Scanning in 256-token (1 KiB) blocks preserves vectorized slice equality on
/// matching ranges while stopping at the first differing block on divergence.
#[inline]
fn compare_prefix_chunked(a: &[u32], b: &[u32]) -> Option<usize> {
    assert_eq!(
        a.len(),
        b.len(),
        "compare_prefix_chunked requires equal-length slices"
    );
    const CHUNK: usize = 256;
    let mut offset = 0usize;
    let mut a_chunks = a.chunks_exact(CHUNK);
    let mut b_chunks = b.chunks_exact(CHUNK);
    for (ac, bc) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        if ac != bc {
            let local = ac.iter().zip(bc).position(|(x, y)| x != y).unwrap_or(0);
            return Some(offset + local);
        }
        offset += CHUNK;
    }
    if let Some(local) = a_chunks
        .remainder()
        .iter()
        .zip(b_chunks.remainder())
        .position(|(x, y)| x != y)
    {
        return Some(offset + local);
    }
    None
}

/// Finds an active prefilling leader whose upcoming checkpoint boundary matches a substantial
/// uncached prefix of `candidate` (`target - resident_tokens >= min_coalesce_gain`), returning
/// `(leader_handle, target_tokens)` where [`leader_pending`] is guaranteed to hold.
pub(super) fn find_leader<'a>(
    active: &[Option<Active<'a>>],
    scheduler: &RequestScheduler,
    page_tokens: usize,
    candidate: &Prompt,
    resident_tokens: usize,
    exclude_slot: Option<usize>,
) -> Option<(RequestHandle, usize)> {
    if !scheduler_can_publish_checkpoint(scheduler) {
        return None;
    }
    find_leader_over_slots(
        0..active.len(),
        active,
        scheduler,
        page_tokens,
        candidate,
        resident_tokens,
        exclude_slot,
        true,
        true,
    )
}

/// Fast path of [`find_leader`] restricted to a caller-supplied ascending slice of
/// active non-shadow slots currently in a potential leader phase
/// (`Initialize | Restore | Prefill | Snapshot`) and a precomputed
/// `can_publish_checkpoint` predicate.
///
/// Bit-exact identical to [`find_leader`] when `leader_slots` is sorted ascending
/// and contains every active non-shadow slot for which [`slot_is_potential_leader`]
/// holds; exits in O(1) during steady-state decode when no slot is prefilling.
pub(super) fn find_leader_in_slots<'a>(
    active: &[Option<Active<'a>>],
    leader_slots: &[usize],
    scheduler: &RequestScheduler,
    can_publish: bool,
    page_tokens: usize,
    candidate: &Prompt,
    resident_tokens: usize,
    exclude_slot: Option<usize>,
) -> Option<(RequestHandle, usize)> {
    if !can_publish || leader_slots.is_empty() {
        return None;
    }
    find_leader_over_slots(
        leader_slots.iter().copied(),
        active,
        scheduler,
        page_tokens,
        candidate,
        resident_tokens,
        exclude_slot,
        true,
        true,
    )
}

/// Lockstep Narrow-mode leader lookup for in-flight shared-prefix coalescing.
///
/// Unlike [`find_leader`], this inspects ONLY cross-rank identical state after
/// `agree_narrow_prefix` and `drain_narrow_local_snapshots_and_publish` have completed:
/// static `snapshots_limit > 0`, unanimous `resident_tokens`, every lockstep active slot
/// (including shadow replicas, which run the identical TP prefill and snapshot steps), and
/// slot-ordered tie-breaking. Because every rank holds identical prompts, slot occupancy,
/// phases, and `consumed_tokens` at this point, all ranks return the exact same leader slot
/// and `target_tokens` without an extra barrier.
pub(super) fn find_narrow_leader<'a>(
    active: &[Option<Active<'a>>],
    scheduler: &RequestScheduler,
    page_tokens: usize,
    snapshots_limit: u32,
    candidate: &Prompt,
    resident_tokens: usize,
) -> Option<(RequestHandle, usize)> {
    if snapshots_limit == 0 {
        return None;
    }
    find_leader_over_slots(
        0..active.len(),
        active,
        scheduler,
        page_tokens,
        candidate,
        resident_tokens,
        None,
        false,
        false,
    )
}

#[cfg(test)]
fn find_leader_inner<'a>(
    active: &[Option<Active<'a>>],
    scheduler: &RequestScheduler,
    page_tokens: usize,
    candidate: &Prompt,
    resident_tokens: usize,
    exclude_slot: Option<usize>,
    skip_shadow_replicas: bool,
    check_local_plan: bool,
) -> Option<(RequestHandle, usize)> {
    find_leader_over_slots(
        0..active.len(),
        active,
        scheduler,
        page_tokens,
        candidate,
        resident_tokens,
        exclude_slot,
        skip_shadow_replicas,
        check_local_plan,
    )
}

#[allow(clippy::too_many_arguments)]
fn find_leader_over_slots<'a, I: Iterator<Item = usize>>(
    slots: I,
    active: &[Option<Active<'a>>],
    scheduler: &RequestScheduler,
    page_tokens: usize,
    candidate: &Prompt,
    resident_tokens: usize,
    exclude_slot: Option<usize>,
    skip_shadow_replicas: bool,
    check_local_plan: bool,
) -> Option<(RequestHandle, usize)> {
    if !prompt_is_coalesceable(candidate) {
        return None;
    }
    let min_gain = min_coalesce_gain(page_tokens);
    let c_tokens = &candidate.tokens;
    if c_tokens.len().saturating_sub(resident_tokens) < min_gain {
        return None;
    }
    // Every valid target satisfies `target >= min_target >= 256` and `min_target <= c_tokens.len()`.
    let min_target = resident_tokens + min_gain;

    // Score tuple: (is_anchor, target_tokens, Reverse(remaining_to_target), Reverse(slot)).
    type LeaderScore = (
        bool,
        usize,
        std::cmp::Reverse<u64>,
        std::cmp::Reverse<usize>,
    );
    let mut best: Option<(LeaderScore, RequestHandle, usize)> = None;

    for slot in slots {
        if exclude_slot == Some(slot) {
            continue;
        }
        let Some(leader) = active.get(slot).and_then(Option::as_ref) else {
            continue;
        };
        let a_tokens = &leader.incoming.prompt.tokens;
        let max_target = a_tokens.len().min(c_tokens.len());
        if max_target < min_target {
            continue;
        }
        // Reject unrelated leaders on token 0 in O(1) before comparing full
        // `core_parameters` structs or touching scheduler state.
        if a_tokens[0] != c_tokens[0]
            || a_tokens[min_target - 1] != c_tokens[min_target - 1]
            || a_tokens[min_target / 2] != c_tokens[min_target / 2]
        {
            continue;
        }
        if (skip_shadow_replicas && leader.incoming.shadow_replica)
            || !prompt_is_coalesceable(&leader.incoming.prompt)
            || leader.incoming.prompt.core_parameters != candidate.core_parameters
        {
            continue;
        }

        let a_bounds = &leader.incoming.prompt.message_boundaries;
        let anchor = a_bounds.last().copied().unwrap_or(a_tokens.len());

        // Upper-bound score pruning before touching scheduler state or full token scans.
        if let Some((best_score, _, _)) = best {
            if best_score.0 {
                // Once any anchor match exists, only an anchor match can beat it.
                if anchor < min_target || anchor > max_target {
                    continue;
                }
                let anchor_upper = (
                    true,
                    anchor,
                    std::cmp::Reverse(0u64),
                    std::cmp::Reverse(slot),
                );
                if anchor_upper <= best_score {
                    continue;
                }
            } else if !(min_target <= anchor && anchor <= max_target) {
                let non_anchor_upper = (
                    false,
                    max_target,
                    std::cmp::Reverse(0u64),
                    std::cmp::Reverse(slot),
                );
                if non_anchor_upper <= best_score {
                    continue;
                }
            }
        }

        let Ok(live) = scheduler.request(leader.request) else {
            continue;
        };
        // Never wait behind a leader that has less progress toward the shared prefix than the
        // candidate already hits in the GPU cache, or whose phase has already passed `max_target`.
        // Because `live_pending_at` is monotone in `target_tokens`, rejecting when
        // `!live_pending_at(live, max_target)` skips only leaders for which no boundary in
        // `[min_target..=max_target]` can be pending.
        if live.consumed_tokens < resident_tokens as u64 || !live_pending_at(live, max_target) {
            continue;
        }

        // Per-leader prefix bounds guarantee each token index in `[0..max_target)` is
        // chunk-compared at most once across all candidate boundaries of this leader
        // (individual boundary-interior probes below may re-read up to four probe indices
        // before scanning).
        let mut verified_match = 0usize;
        let mut first_mismatch = usize::MAX;

        let mut consider = |target: usize, is_anchor: bool| -> bool {
            if target < min_target
                || target > max_target
                || target > first_mismatch
                || !live_pending_at(live, target)
            {
                return best.is_some_and(|(best_score, _, _)| best_score.0);
            }
            let remaining = (target as u64).saturating_sub(live.consumed_tokens);
            let score = (
                is_anchor,
                target,
                std::cmp::Reverse(remaining),
                std::cmp::Reverse(slot),
            );
            if best.is_some_and(|(best_score, _, _)| score <= best_score) {
                return best.is_some_and(|(best_score, _, _)| best_score.0);
            }
            if target > verified_match {
                if a_tokens[target - 1] != c_tokens[target - 1] {
                    first_mismatch = first_mismatch.min(target - 1);
                    return best.is_some_and(|(best_score, _, _)| best_score.0);
                }
                // Message boundaries frequently end in identical turn delimiters
                // (e.g., `<|im_end|>`), so also probe just before the delimiter and
                // at 1/2 and 3/4 of the unverified span before scanning or checking
                // scheduler checkpoint cost.
                if target >= 2 && a_tokens[target - 2] != c_tokens[target - 2] {
                    first_mismatch = first_mismatch.min(target - 2);
                    return best.is_some_and(|(best_score, _, _)| best_score.0);
                }
                let span = target - verified_match;
                let mid = verified_match + span / 2;
                if a_tokens[mid] != c_tokens[mid] {
                    first_mismatch = first_mismatch.min(mid);
                    return best.is_some_and(|(best_score, _, _)| best_score.0);
                }
                let q3 = verified_match + (span * 3) / 4;
                if a_tokens[q3] != c_tokens[q3] {
                    first_mismatch = first_mismatch.min(q3);
                    return best.is_some_and(|(best_score, _, _)| best_score.0);
                }
            }
            if check_local_plan && !scheduler.may_publish_checkpoint_at(leader.request, target) {
                return best.is_some_and(|(best_score, _, _)| best_score.0);
            }
            if target > verified_match {
                if let Some(offset) = compare_prefix_chunked(
                    &a_tokens[verified_match..target],
                    &c_tokens[verified_match..target],
                ) {
                    let mismatch = verified_match + offset;
                    verified_match = mismatch;
                    first_mismatch = first_mismatch.min(mismatch);
                    return best.is_some_and(|(best_score, _, _)| best_score.0);
                }
                verified_match = target;
            }
            best = Some((score, leader.request, target));
            is_anchor
        };

        if consider(anchor, true) {
            continue;
        }
        for &boundary in a_bounds.iter().rev() {
            if boundary != anchor {
                consider(boundary, false);
            }
        }
        if a_tokens.len() != anchor {
            consider(a_tokens.len(), false);
        }
    }

    best.map(|(_, handle, target)| (handle, target))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cache::Fence,
        execution::{CompletionRecord, FrameCompletion, GraphKind},
        frontend::{Asset, Frontend, FrontendAssets},
        model::{ModelConfig, PromptData, SamplingParameters},
        scheduler::SchedulerLimits,
        server::{
            Generation,
            metrics::Metrics,
            runtime::{AdmissionBlock, Incoming, RequestOutcome, RestoreWait, Worker},
        },
    };
    use sha2::{Digest, Sha256};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    };
    use tokio::sync::{mpsc as async_mpsc, oneshot};

    struct TestHarness {
        config: ModelConfig,
        frontend: Frontend,
        stop: AtomicBool,
        metrics: Arc<Metrics>,
    }

    impl TestHarness {
        fn new(max_active: usize, pages: u32, snapshots: u32, prefill_chunk_size: usize) -> Self {
            Self::with_max_sequence(max_active, pages, snapshots, prefill_chunk_size, 4096)
        }

        fn with_max_sequence(
            max_active: usize,
            pages: u32,
            snapshots: u32,
            prefill_chunk_size: usize,
            max_sequence_tokens: usize,
        ) -> Self {
            static SERIAL: AtomicUsize = AtomicUsize::new(0);
            let directory = std::env::temp_dir().join(format!(
                "flare-prefix-coalesce-{}-{}",
                std::process::id(),
                SERIAL.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&directory).unwrap();
            let vocabulary: tokenizers::models::bpe::Vocab = ["a", "b", "c", "d", "x"]
                .into_iter()
                .enumerate()
                .map(|(id, token)| (token.to_owned(), id as u32))
                .collect();
            let mut tokenizer = tokenizers::Tokenizer::new(
                tokenizers::models::bpe::BPE::builder()
                    .vocab_and_merges(vocabulary, vec![])
                    .build()
                    .unwrap(),
            );
            tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
            tokenizer
                .add_special_tokens([tokenizers::AddedToken::from("<eos>", true)])
                .unwrap();
            let eos = tokenizer.token_to_id("<eos>").unwrap();
            let asset = |name: &str, bytes: &[u8]| {
                let path = directory.join(name);
                std::fs::write(&path, bytes).unwrap();
                Asset {
                    range: None,
                    path,
                    sha256: format!("{:x}", Sha256::digest(bytes)),
                }
            };
            let frontend = Frontend::load(
                FrontendAssets {
                    tokenizer: asset(
                        "tokenizer.json",
                        tokenizer.to_string(false).unwrap().as_bytes(),
                    ),
                    tokens: Default::default(),
                    chat_template: Some(asset(
                        "chat.jinja",
                        b"{% mark %}{{ messages[0].content }}",
                    )),
                },
                Default::default(),
            )
            .unwrap();
            std::fs::remove_dir_all(directory).unwrap();
            let mut contract = crate::model::testing::metadata();
            for graph in &mut contract.graphs {
                graph.inputs.retain(|binding| {
                    !matches!(
                        binding.source,
                        crate::model::contract::ValueSource::ImageFeatureIndex
                            | crate::model::contract::ValueSource::ImageFeatureSlot
                    )
                });
            }
            Self {
                config: ModelConfig {
                    completion_token_capacity: 16,
                    max_top_logprobs: 0,
                    logprob_token_id_capacity: 0,
                    prepared_sequence_tokens: max_sequence_tokens,
                    contract,
                    identity: [37; 32],
                    model_id: "prefix-coalesce-test".into(),
                    limits: SchedulerLimits {
                        request_slots: max_active,
                        max_active,
                        max_sequence_tokens,
                        prefill_chunk_size,
                        pages,
                        snapshots,
                    },
                    eos_token_ids: vec![eos],
                    sampling_ranges: Default::default(),
                    sampling_defaults: SamplingParameters::default(),
                    max_new_tokens: 16,
                    speculative_widths: vec![],
                    speculative_fixed_width: None,
                    speculative_token_capacity: 512,
                    decode_weight_bytes: 0,
                    parallelism: Default::default(),
                },
                frontend,
                stop: AtomicBool::new(false),
                metrics: Arc::new(Metrics::new(0, 0, 0, 16)),
            }
        }

        fn worker(&self) -> (Worker<'_>, mpsc::Sender<Vec<Incoming>>) {
            let (tx, rx) = mpsc::channel();
            let manifest = crate::model::testing::manifest(&self.config);
            let mut scheduler = RequestScheduler::new(
                self.config.identity,
                self.config.limits,
                crate::model::scheduler_capabilities_with_manifest(&self.config, &manifest)
                    .unwrap(),
            )
            .unwrap();
            let mut graphs = manifest.graphs.clone();
            for graph in &mut graphs {
                graph.estimated_duration_ns = match graph.kind {
                    GraphKind::Init => 10_000,
                    GraphKind::Prefill | GraphKind::TerminalPrefill => 500_000,
                    GraphKind::Decode => 100_000,
                    GraphKind::Snapshot | GraphKind::Restore | GraphKind::Resume => 50_000,
                    _ => 100_000,
                };
            }
            scheduler.measured_graph_durations(&graphs).unwrap();
            let (_admin_tx, admin_rx) = mpsc::channel();
            let mut worker = Worker::new(
                &self.config,
                &self.frontend,
                &self.stop,
                &self.metrics,
                scheduler,
                rx,
                admin_rx,
                Arc::new(Mutex::new(None)),
                Arc::new(Mutex::new(crate::execution::SleepStatus::default())),
                self.config.limits.max_active,
            );
            worker.inputs = Some(crate::model::Inputs::new(&self.config, &manifest).unwrap());
            (worker, tx)
        }

        fn incoming(&self, tokens: Vec<u32>, limit: u32) -> (Incoming, Generation) {
            let length = tokens.len();
            let data = PromptData {
                positions: (0..length).map(|n| [n as i64; 3]).collect(),
                vision_token_indices: vec![-1; length],
                ..Default::default()
            };
            let (events, receiver) = async_mpsc::channel(64);
            let (admission, admitted) = oneshot::channel();
            let (first_token, first_token_ready) = oneshot::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let failure = Arc::new(Mutex::new(None));
            let outcome = RequestOutcome::new(self.metrics.clone(), false);
            (
                Incoming {
                    _capacity: None,
                    _rank_load: None,
                    arrival_ns: crate::server::observation::monotonic_ns(),
                    publications: Default::default(),
                    prompt: Prompt {
                        tokens,
                        message_boundaries: vec![],
                        data,
                        conditioned_inputs: vec![],
                        conditioning: vec![],
                        sampling: SamplingParameters::default(),
                        core_parameters: Default::default(),
                        max_new_tokens: limit,
                        reasoning_cut: None,
                        stop_sequences: vec![],
                        stop_strings: vec![],
                        logprobs: false,
                        logprob_token_ids: vec![],
                        prompt_logprobs: false,
                        preserve_message_anchor: false,
                        ignore_eos: false,
                        grammar: None,
                        grammar_reasoning: None,
                        tml_guard: None,
                        dsml_guard: None,
                    },
                    events,
                    admission: Mutex::new(Some(admission)),
                    first_token: std::cell::Cell::new(Some(first_token)),
                    cancelled: cancelled.clone(),
                    failure: failure.clone(),
                    outcome: outcome.clone(),
                    metrics: self.metrics.clone(),
                    observation: Some(false),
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
                },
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
    }

    fn drive_worker_to_completion(worker: &mut Worker<'_>, slots: usize) {
        let mut steps = 0usize;
        let mut sequence = 0u64;
        while worker.active_count() > 0 || !worker.pending.is_empty() || !worker.parked.is_empty() {
            steps += 1;
            assert!(steps < 1000, "cold burst simulation did not converge");
            let _ = worker.admit().unwrap();
            let _ = worker.publish().unwrap();
            let (step, _) = worker.plan().unwrap();
            let Some(step) = step else {
                if worker.active_count() == 0
                    && worker.pending.is_empty()
                    && worker.parked.is_empty()
                {
                    break;
                }
                panic!(
                    "scheduler stalled with active={} pending={} parked={}",
                    worker.active_count(),
                    worker.pending.len(),
                    worker.parked.len()
                );
            };
            sequence += 1;
            let fence = Fence(sequence);
            worker.reserve_and_pack(&step, fence).unwrap();
            let mut records = vec![CompletionRecord::default(); slots];
            for lane in &step.lanes {
                let live = worker.scheduler.request(lane.request).unwrap();
                let new_consumed = lane.start_position + lane.tokens as u64;
                let sampled = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                    || (matches!(step.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && new_consumed == live.prompt_tokens as u64);
                let new_generated = live.generated_tokens as i64 + i64::from(sampled);
                let max_new = worker.active[lane.request.slot as usize]
                    .as_ref()
                    .map_or(0, |a| a.incoming.prompt.max_new_tokens as i64);
                let done = sampled && new_generated >= max_new;
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: sequence as i64,
                    consumed_tokens: new_consumed as i64,
                    generated_tokens: new_generated,
                    token_id: if sampled { 1 } else { -1 },
                    status: if done { 2 } else { 1 },
                    ..Default::default()
                };
            }
            let frame = FrameCompletion {
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                packed_grammar_drafts: None,
                fence,
                graph_index: worker
                    .inputs
                    .as_ref()
                    .and_then(|inputs| inputs.unique_graph_index(&step))
                    .unwrap_or(0),
                timing: Default::default(),
                records: records.into(),
            };
            worker.complete(step.kind, frame).unwrap();
            let _ = worker.publish().unwrap();
        }
    }

    #[test]
    fn leader_pending_tracks_prefill_snapshot_and_cancel_transitions() {
        let harness = TestHarness::new(16, 1024, 8, 512);
        let (mut worker, _tx) = harness.worker();
        let prompt: Vec<u32> = (0..640).map(|i| i % 5).collect();
        let (mut inc, _stream) = harness.incoming(prompt, 4);
        inc.prompt.message_boundaries = vec![512];
        worker.enqueue(vec![inc]);
        let _ = worker.admit().unwrap();
        let h = worker.active[0].as_ref().unwrap().request;

        assert!(
            leader_pending(&worker.scheduler, h, 512),
            "Initialize must keep follower pending"
        );

        let mut sequence = 0u64;
        let run_one = |worker: &mut Worker<'_>, expected_kind: GraphKind, sequence: &mut u64| {
            let (step, _) = worker.plan().unwrap();
            let step = step.expect("expected scheduled step");
            assert_eq!(step.kind, expected_kind);
            *sequence += 1;
            let fence = Fence(*sequence);
            worker.reserve_and_pack(&step, fence).unwrap();
            let mut records = vec![CompletionRecord::default(); 16];
            for lane in &step.lanes {
                let live = worker.scheduler.request(lane.request).unwrap();
                let new_consumed = match step.kind {
                    GraphKind::Prefill | GraphKind::TerminalPrefill => {
                        lane.start_position + lane.tokens as u64
                    }
                    _ => live.consumed_tokens,
                };
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: *sequence as i64,
                    consumed_tokens: new_consumed as i64,
                    generated_tokens: live.generated_tokens as i64,
                    token_id: -1,
                    status: 1,
                    ..Default::default()
                };
            }
            let frame = FrameCompletion {
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                packed_grammar_drafts: None,
                fence,
                graph_index: worker
                    .inputs
                    .as_ref()
                    .and_then(|inputs| inputs.unique_graph_index(&step))
                    .unwrap_or(0),
                timing: Default::default(),
                records: records.into(),
            };
            worker.complete(step.kind, frame).unwrap();
        };

        // Init -> Prefill (consumed = 0 < 512).
        run_one(&mut worker, GraphKind::Init, &mut sequence);
        assert_eq!(
            worker.scheduler.request(h).unwrap().phase,
            RequestPhase::Prefill
        );
        assert!(
            leader_pending(&worker.scheduler, h, 512),
            "Prefill before boundary must keep follower pending"
        );

        // Chunk 0..512 completes and arms anchor Snapshot at 512.
        run_one(&mut worker, GraphKind::Prefill, &mut sequence);
        assert_eq!(
            worker.scheduler.request(h).unwrap().phase,
            RequestPhase::Snapshot
        );
        assert!(
            leader_pending(&worker.scheduler, h, 512),
            "Snapshot at boundary 512 must keep follower pending until publication"
        );

        // Snapshot completes and publishes boundary 512 -> phase returns to Prefill at consumed=512.
        run_one(&mut worker, GraphKind::Snapshot, &mut sequence);
        assert_eq!(
            worker.scheduler.request(h).unwrap().phase,
            RequestPhase::Prefill
        );
        assert_eq!(worker.scheduler.request(h).unwrap().consumed_tokens, 512);
        assert!(
            !leader_pending(&worker.scheduler, h, 512),
            "published boundary 512 must immediately unblock waiting followers"
        );

        // Cancellation unblocks immediately regardless of target.
        assert!(leader_pending(&worker.scheduler, h, 640));
        worker.scheduler.cancel(h).unwrap();
        assert!(!leader_pending(&worker.scheduler, h, 640));
    }

    #[test]
    fn find_leader_enforces_snapshot_capacity_min_gain_and_progress_guards() {
        // Without snapshot slots, coalescing must not defer followers.
        let no_snap = TestHarness::new(16, 1024, 0, 512);
        let (mut worker, _tx) = no_snap.worker();
        let shared: Vec<u32> = (0..896).map(|i| i % 5).collect();
        let (mut r0, _g0) = no_snap.incoming(shared.clone(), 2);
        let (mut r1, _g1) = no_snap.incoming(shared.clone(), 2);
        r0.prompt.message_boundaries = vec![896];
        r1.prompt.message_boundaries = vec![896];
        worker.enqueue(vec![r0, r1]);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 2);
        assert_eq!(worker.pending.len(), 0);

        // Prompts shorter than min_coalesce_gain (256 at page_tokens=64) must not coalesce.
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();
        let short: Vec<u32> = (0..192).map(|i| i % 5).collect();
        let (s0, _sg0) = harness.incoming(short.clone(), 2);
        let (s1, _sg1) = harness.incoming(short, 2);
        worker.enqueue(vec![s0, s1]);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 2);
        assert_eq!(worker.pending.len(), 0);

        // A candidate whose existing resident hit exceeds the leader's progress must not wait.
        let (mut worker, _tx) = harness.worker();
        let mut leader_tokens = shared.clone();
        leader_tokens.extend((0..128).map(|i| i % 5));
        let (mut l0, _lg0) = harness.incoming(leader_tokens.clone(), 2);
        l0.prompt.message_boundaries = vec![896];
        l0.prompt.preserve_message_anchor = true;
        worker.enqueue(vec![l0]);
        let _ = worker.admit().unwrap();
        let (cand, _cg) = harness.incoming(shared.clone(), 2);
        assert!(
            find_leader(
                &worker.active,
                &worker.scheduler,
                64,
                &cand.prompt,
                512,
                None
            )
            .is_none(),
            "must not coalesce behind a leader at consumed=0 when candidate already has resident=512"
        );
        assert_eq!(
            find_leader(&worker.active, &worker.scheduler, 64, &cand.prompt, 0, None)
                .map(|(_, target)| target),
            Some(896)
        );

        // When known timings show the leader's interior boundary 896 is budget-skipped
        // (`preserve_message_anchor = false`), find_leader must not stall followers behind it.
        let (mut worker, _tx) = harness.worker();
        let (mut skipped_leader, _slg) = harness.incoming(leader_tokens, 2);
        skipped_leader.prompt.message_boundaries = vec![896];
        skipped_leader.prompt.preserve_message_anchor = false;
        worker.enqueue(vec![skipped_leader]);
        let _ = worker.admit().unwrap();
        let (cand2, _cg2) = harness.incoming(shared, 2);
        assert!(
            find_leader(
                &worker.active,
                &worker.scheduler,
                64,
                &cand2.prompt,
                0,
                None
            )
            .is_none(),
            "must not coalesce behind an interior boundary already excluded by known checkpoint budget"
        );
    }

    #[test]
    fn single_rank_cold_burst_coalesces_shared_prefix_without_blocking_unrelated() {
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();

        let shared_sys: Vec<u32> = (0..896).map(|i| 10 + (i % 50)).collect();
        let mut burst = Vec::new();
        let mut streams = Vec::new();
        for i in 0..8u32 {
            let mut tokens = shared_sys.clone();
            tokens.extend((0..128).map(|k| 100 + i * 200 + k));
            let (mut inc, stream) = harness.incoming(tokens, 2);
            inc.prompt.message_boundaries = vec![896];
            inc.prompt.preserve_message_anchor = true;
            burst.push(inc);
            streams.push(stream);
        }
        // Two completely unrelated prompts behind the shared burst must not be head-of-line blocked.
        for u in 0..2u32 {
            let tokens: Vec<u32> = (0..400).map(|k| 5000 + u * 500 + k).collect();
            let (inc, stream) = harness.incoming(tokens, 2);
            burst.push(inc);
            streams.push(stream);
        }
        worker.enqueue(burst);
        let _ = worker.admit().unwrap();

        assert_eq!(
            worker.active_count(),
            3,
            "expected 1 shared leader + 2 unrelated active requests"
        );
        assert_eq!(
            worker.pending.len(),
            7,
            "expected 7 shared-prefix followers coalesced in pending"
        );

        drive_worker_to_completion(&mut worker, 16);

        let stats = worker.scheduler.stats();
        assert_eq!(
            stats.cache_hits, 7,
            "all 7 coalesced followers must hit the leader's published 896-token checkpoint (stats={stats:?})"
        );
        assert_eq!(
            stats.reused_tokens,
            7 * 896,
            "each of the 7 followers must reuse all 896 shared prefix tokens"
        );
        for (idx, mut stream) in streams.into_iter().enumerate() {
            let mut finished = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, crate::server::GenerationEvent::Finished { .. }) {
                    finished = true;
                    break;
                }
            }
            assert!(finished, "stream {idx} must finish cleanly");
        }
    }

    #[test]
    fn budget_skipped_interior_boundary_unblocks_followers_without_deadlock() {
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();

        // With preserve_message_anchor = false and known flat 500us prefill costs, splitting 1024
        // at 896 exceeds the extra-work budget so the scheduler will not publish 896.
        // Wide find_leader checks `may_publish_checkpoint_at` and admits all 4 immediately
        // instead of stalling 3 followers for a full wave behind a skipped checkpoint.
        let shared_sys: Vec<u32> = (0..896).map(|i| 10 + (i % 50)).collect();
        let mut burst = Vec::new();
        let mut streams = Vec::new();
        for i in 0..4u32 {
            let mut tokens = shared_sys.clone();
            tokens.extend((0..128).map(|k| 100 + i * 200 + k));
            let (mut inc, stream) = harness.incoming(tokens, 2);
            inc.prompt.message_boundaries = vec![896];
            inc.prompt.preserve_message_anchor = false;
            burst.push(inc);
            streams.push(stream);
        }
        worker.enqueue(burst);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 4);
        assert_eq!(worker.pending.len(), 0);

        drive_worker_to_completion(&mut worker, 16);
        for (idx, mut stream) in streams.into_iter().enumerate() {
            let mut finished = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, crate::server::GenerationEvent::Finished { .. }) {
                    finished = true;
                    break;
                }
            }
            assert!(
                finished,
                "stream {idx} must complete cleanly when interior boundary is budget-skipped"
            );
        }
    }

    #[test]
    fn leader_pending_unblocks_early_when_prefill_chunk_schedules_past_skipped_target() {
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();

        // Leader has prompt_len = 1024 with budget-skipped boundary 896 (chunk size 512 ->
        // chunk 1 schedules 0..512, chunk 2 schedules 512..1024 past 896 without cutting at 896).
        let prompt: Vec<u32> = (0..1024).map(|i| i % 5).collect();
        let (mut inc, _stream) = harness.incoming(prompt, 4);
        inc.prompt.message_boundaries = vec![896];
        inc.prompt.preserve_message_anchor = false;
        worker.enqueue(vec![inc]);
        let _ = worker.admit().unwrap();
        let h = worker.active[0].as_ref().unwrap().request;

        let mut sequence = 0u64;
        let step_and_complete =
            |worker: &mut Worker<'_>, expected: GraphKind, sequence: &mut u64| {
                let (step, _) = worker.plan().unwrap();
                let step = step.expect("step");
                assert_eq!(step.kind, expected);
                *sequence += 1;
                let fence = Fence(*sequence);
                worker.reserve_and_pack(&step, fence).unwrap();
                let mut records = vec![CompletionRecord::default(); 16];
                for lane in &step.lanes {
                    let live = worker.scheduler.request(lane.request).unwrap();
                    let new_consumed = match step.kind {
                        GraphKind::Prefill | GraphKind::TerminalPrefill => {
                            lane.start_position + lane.tokens as u64
                        }
                        _ => live.consumed_tokens,
                    };
                    records[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: *sequence as i64,
                        consumed_tokens: new_consumed as i64,
                        generated_tokens: live.generated_tokens as i64,
                        token_id: -1,
                        status: 1,
                        ..Default::default()
                    };
                }
                let frame = FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    packed_grammar_drafts: None,
                    fence,
                    graph_index: worker
                        .inputs
                        .as_ref()
                        .and_then(|inputs| inputs.unique_graph_index(&step))
                        .unwrap_or(0),
                    timing: Default::default(),
                    records: records.into(),
                };
                worker.complete(step.kind, frame).unwrap();
            };

        // Complete Init + first 0..512 prefill chunk.
        step_and_complete(&mut worker, GraphKind::Init, &mut sequence);
        step_and_complete(&mut worker, GraphKind::Prefill, &mut sequence);
        assert_eq!(worker.scheduler.request(h).unwrap().consumed_tokens, 512);
        assert_eq!(
            worker.scheduler.request(h).unwrap().scheduled_consumed(),
            512
        );
        assert!(leader_pending(&worker.scheduler, h, 896));

        // Plan & reserve chunk 2 (512..1024) WITHOUT completing it yet: scheduled_consumed
        // immediately advances to 1024 > 896 while consumed_tokens is still 512 < 896.
        // leader_pending must unblock waiting followers right away instead of stalling until completion.
        let (step, _) = worker.plan().unwrap();
        let step = step.expect("second prefill chunk");
        assert!(matches!(
            step.kind,
            GraphKind::Prefill | GraphKind::TerminalPrefill
        ));
        sequence += 1;
        worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        let live = worker.scheduler.request(h).unwrap();
        assert_eq!(live.consumed_tokens, 512);
        assert_eq!(live.scheduled_consumed(), 1024);
        assert!(
            !leader_pending(&worker.scheduler, h, 896),
            "scheduling a prefill chunk past a skipped target must immediately unblock followers"
        );
        assert!(
            leader_pending(&worker.scheduler, h, 1024),
            "target matching the scheduled chunk end (1024) must still stay pending"
        );
    }

    #[test]
    fn find_leader_falls_back_to_planned_boundary_when_deeper_boundary_is_skipped() {
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();

        // Leader has prompt_len = 1024 with two message boundaries:
        // - 512 (zero split overhead at chunk boundary -> planned!)
        // - 896 (sub-chunk trailing boundary with preserve_message_anchor = false -> budget-skipped!)
        // Even though candidate shares 896 tokens, find_leader must skip 896 and fall back to
        // the planned 512-token boundary (or 1024 for identical prompts).
        let shared_512: Vec<u32> = (0..512).map(|i| 10 + (i % 50)).collect();
        let mut shared_896 = shared_512.clone();
        shared_896.extend((0..384).map(|i| 100 + (i % 50)));
        let mut leader_tokens = shared_896.clone();
        leader_tokens.extend((0..128).map(|k| 1000 + k));
        let (mut l0, _lg0) = harness.incoming(leader_tokens, 2);
        l0.prompt.message_boundaries = vec![512, 896];
        l0.prompt.preserve_message_anchor = false;
        worker.enqueue(vec![l0]);
        let _ = worker.admit().unwrap();

        let mut follower_tokens = shared_896;
        follower_tokens.extend((0..128).map(|k| 2000 + k));
        let (cand, _cg) = harness.incoming(follower_tokens, 2);
        let picked = find_leader(&worker.active, &worker.scheduler, 64, &cand.prompt, 0, None);
        assert_eq!(
            picked.map(|(_, target)| target),
            Some(512),
            "find_leader must fall back from budget-skipped 896 to planned boundary 512"
        );
    }

    #[test]
    fn leader_cancellation_immediately_promotes_next_follower_without_deadlock() {
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();

        let shared_sys: Vec<u32> = (0..896).map(|i| 10 + (i % 50)).collect();
        let mut burst = Vec::new();
        let mut streams = Vec::new();
        for i in 0..4u32 {
            let mut tokens = shared_sys.clone();
            tokens.extend((0..128).map(|k| 100 + i * 200 + k));
            let (mut inc, stream) = harness.incoming(tokens, 2);
            inc.prompt.message_boundaries = vec![896];
            inc.prompt.preserve_message_anchor = true;
            burst.push(inc);
            streams.push(stream);
        }
        let leader_cancel = burst[0].cancelled.clone();
        let follower_cancel = burst[3].cancelled.clone();
        worker.enqueue(burst);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);
        assert_eq!(worker.pending.len(), 3);

        // Cancelling a waiting follower while the leader is still prefilling must retire that
        // follower immediately without waiting for the leader to publish.
        follower_cancel.store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);
        assert_eq!(
            worker.pending.len(),
            2,
            "cancelled follower must be retired from pending immediately"
        );

        // Cancel the active leader before it finishes prefill -> next follower must promote to
        // leader immediately and remaining follower must re-coalesce behind it.
        leader_cancel.store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        assert_eq!(
            worker.active_count(),
            1,
            "next waiting follower must become the new active leader immediately"
        );
        assert_eq!(
            worker.pending.len(),
            1,
            "remaining follower must re-attach to the new leader"
        );

        drive_worker_to_completion(&mut worker, 16);
        let stats = worker.scheduler.stats();
        assert_eq!(stats.cache_hits, 1);
        assert_eq!(stats.reused_tokens, 896);
        drop(streams);
    }

    #[test]
    fn identical_prompts_without_message_boundaries_coalesce_at_prompt_end() {
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();

        let prompt: Vec<u32> = (0..768).map(|i| 20 + (i % 60)).collect();
        let mut burst = Vec::new();
        let mut streams = Vec::new();
        for _ in 0..4 {
            let (inc, stream) = harness.incoming(prompt.clone(), 2);
            burst.push(inc);
            streams.push(stream);
        }
        worker.enqueue(burst);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);
        assert_eq!(worker.pending.len(), 3);

        drive_worker_to_completion(&mut worker, 16);
        let stats = worker.scheduler.stats();
        assert_eq!(stats.cache_hits, 3);
        assert_eq!(stats.reused_tokens, 3 * 768);
        for (idx, mut stream) in streams.into_iter().enumerate() {
            let mut finished = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, crate::server::GenerationEvent::Finished { .. }) {
                    finished = true;
                    break;
                }
            }
            assert!(finished, "stream {idx} must finish cleanly");
        }
    }

    #[test]
    fn narrow_to_wide_handoff_coalesces_unstarted_duplicate_owned_slots() {
        let harness = TestHarness::new(16, 1024, 32, 512);
        let (mut worker, _tx) = harness.worker();

        // Directly admit 1 shadow slot + 3 owned slots sharing an 896-token system prompt,
        // simulating multiple Narrow requests admitted in lockstep prior to escalating to Wide.
        let shared_sys: Vec<u32> = (0..896).map(|i| 30 + (i % 45)).collect();
        let mut streams = Vec::new();
        for i in 0..4u32 {
            let mut tokens = shared_sys.clone();
            tokens.extend((0..128).map(|k| 100 + i * 200 + k));
            let (mut inc, stream) = harness.incoming(tokens, 2);
            inc.prompt.message_boundaries = vec![896];
            inc.prompt.preserve_message_anchor = true;
            if i == 0 {
                inc.shadow_replica = true;
            }
            let spec = inc.spec(false);
            let handle = worker.scheduler.admit(spec).unwrap();
            let slot = handle.slot as usize;
            let request_admission = crate::model::Admission::from_continuation_with_mask(
                &harness.config,
                handle,
                &inc.prompt,
                inc.prompt.tokens.len(),
                inc.prompt.ignore_eos,
                false,
                false,
                None,
            )
            .unwrap();
            worker.admissions[slot] = Some(request_admission);
            worker.active[slot] = Some(crate::server::runtime::Active {
                request: handle,
                stops: crate::server::stops::TokenStops::new(vec![], 248320).unwrap(),
                text_stops: None,
                incoming: inc,
                last_token: None,
                next_image: 0,
                selected_images: vec![],
                prepared_image: None,
                carried: Default::default(),
                checkpoint_accounting: worker
                    .scheduler
                    .request(handle)
                    .unwrap()
                    .checkpoint_accounting(),
                held_logprobs: Default::default(),
                reasoning: None,
                pending_grammar_park: None,
            });
            if i > 0 {
                streams.push(stream);
            }
        }
        assert_eq!(worker.active_count(), 4);

        worker.drop_shadow_replica_slots().unwrap();

        // Shadow slot dropped; lowest owned slot stays active as leader; 2 duplicate owned slots
        // coalesce into `worker.parked` with `AdmissionBlock::InFlightPrefix`.
        assert_eq!(worker.active_count(), 1);
        assert_eq!(worker.parked.len(), 2);
        assert!(
            worker.parked.iter().all(|(inc, _)| matches!(
                inc.blocked,
                Some(AdmissionBlock::InFlightPrefix {
                    target_tokens: 896,
                    ..
                })
            )),
            "unstarted owned duplicates must be parked behind the active leader"
        );

        drive_worker_to_completion(&mut worker, 16);
        let stats = worker.scheduler.stats();
        assert_eq!(stats.cache_hits, 2);
        assert_eq!(stats.reused_tokens, 2 * 896);
        for (idx, mut stream) in streams.into_iter().enumerate() {
            let mut finished = false;
            while let Some(ev) = stream.events.blocking_recv() {
                if matches!(ev, crate::server::GenerationEvent::Finished { .. }) {
                    finished = true;
                    break;
                }
            }
            assert!(finished, "owned stream {idx} must finish cleanly");
        }
    }

    /// Reference unpruned leader selector preserving exact prior semantics for
    /// differential testing and apples-to-apples CPU A/B benchmarks.
    fn find_leader_naive_reference<'a>(
        active: &[Option<Active<'a>>],
        scheduler: &RequestScheduler,
        page_tokens: usize,
        candidate: &Prompt,
        resident_tokens: usize,
        exclude_slot: Option<usize>,
        skip_shadow_replicas: bool,
        check_local_plan: bool,
    ) -> Option<(RequestHandle, usize)> {
        if !prompt_is_coalesceable(candidate) {
            return None;
        }
        let min_gain = min_coalesce_gain(page_tokens);
        let c_tokens = &candidate.tokens;
        if c_tokens.len().saturating_sub(resident_tokens) < min_gain {
            return None;
        }
        let mut best: Option<(
            (
                bool,
                usize,
                std::cmp::Reverse<u64>,
                std::cmp::Reverse<usize>,
            ),
            RequestHandle,
            usize,
        )> = None;
        for (slot, entry) in active.iter().enumerate() {
            if exclude_slot == Some(slot) {
                continue;
            }
            let Some(leader) = entry.as_ref() else {
                continue;
            };
            if (skip_shadow_replicas && leader.incoming.shadow_replica)
                || !prompt_is_coalesceable(&leader.incoming.prompt)
                || leader.incoming.prompt.core_parameters != candidate.core_parameters
            {
                continue;
            }
            let Ok(live) = scheduler.request(leader.request) else {
                continue;
            };
            // Independent exhaustive 9-variant phase predicate so the differential
            // oracle does not share `phase_pending_at` with the production path.
            let oracle_pending = |target: usize| -> bool {
                let target = target as u64;
                let scheduled = live.scheduled_consumed();
                match live.phase {
                    RequestPhase::Initialize | RequestPhase::Restore => {
                        live.consumed_tokens < target
                    }
                    RequestPhase::Prefill => live.consumed_tokens < target && scheduled <= target,
                    RequestPhase::Snapshot => live.consumed_tokens <= target,
                    RequestPhase::Inbound
                    | RequestPhase::Vision
                    | RequestPhase::Resume
                    | RequestPhase::Decode
                    | RequestPhase::Finishing => false,
                }
            };
            if !matches!(
                live.phase,
                RequestPhase::Initialize
                    | RequestPhase::Restore
                    | RequestPhase::Prefill
                    | RequestPhase::Snapshot
            ) {
                continue;
            }
            if live.consumed_tokens < resident_tokens as u64 {
                continue;
            }
            let a_tokens = &leader.incoming.prompt.tokens;
            let a_bounds = &leader.incoming.prompt.message_boundaries;
            let anchor = a_bounds.last().copied().unwrap_or(a_tokens.len());
            let mut consider = |target: usize, is_anchor: bool| {
                if target <= resident_tokens
                    || target.saturating_sub(resident_tokens) < min_gain
                    || target > a_tokens.len()
                    || target > c_tokens.len()
                    || !oracle_pending(target)
                    || (check_local_plan
                        && !scheduler.may_publish_checkpoint_at(leader.request, target))
                    || target == 0
                    || a_tokens[target - 1] != c_tokens[target - 1]
                    || a_tokens[0] != c_tokens[0]
                    || a_tokens[target / 2] != c_tokens[target / 2]
                    || a_tokens[..target] != c_tokens[..target]
                {
                    return;
                }
                let remaining = (target as u64).saturating_sub(live.consumed_tokens);
                let score = (
                    is_anchor,
                    target,
                    std::cmp::Reverse(remaining),
                    std::cmp::Reverse(slot),
                );
                if best.is_none_or(|(best_score, _, _)| score > best_score) {
                    best = Some((score, leader.request, target));
                }
            };
            consider(anchor, true);
            for &boundary in a_bounds.iter().rev() {
                if boundary != anchor {
                    consider(boundary, false);
                }
            }
            if a_tokens.len() != anchor {
                consider(a_tokens.len(), false);
            }
        }
        best.map(|(_, handle, target)| (handle, target))
    }

    fn admit_active_slot<'a>(
        harness: &'a TestHarness,
        worker: &mut Worker<'a>,
        mut inc: Incoming,
    ) -> RequestHandle {
        let spec = inc.spec(false);
        let handle = worker.scheduler.admit(spec).unwrap();
        let slot = handle.slot as usize;
        let request_admission = crate::model::Admission::from_continuation_with_mask(
            &harness.config,
            handle,
            &inc.prompt,
            inc.prompt.tokens.len(),
            inc.prompt.ignore_eos,
            false,
            false,
            None,
        )
        .unwrap();
        worker.admissions[slot] = Some(request_admission);
        inc.blocked = None;
        let checkpoint_accounting = worker
            .scheduler
            .request(handle)
            .unwrap()
            .checkpoint_accounting();
        worker.active[slot] = Some(crate::server::runtime::Active {
            request: handle,
            stops: crate::server::stops::TokenStops::new(vec![], 248320).unwrap(),
            text_stops: None,
            incoming: inc,
            last_token: None,
            next_image: 0,
            selected_images: vec![],
            prepared_image: None,
            carried: Default::default(),
            checkpoint_accounting,
            held_logprobs: Default::default(),
            reasoning: None,
            pending_grammar_park: None,
        });
        handle
    }

    #[test]
    fn compare_prefix_chunked_finds_exact_first_mismatch_across_chunk_boundaries() {
        for len in [0usize, 1, 7, 255, 256, 257, 511, 512, 513, 1024] {
            let a: Vec<u32> = (0..len).map(|i| (i as u32).wrapping_mul(31) + 7).collect();
            let b = a.clone();
            assert_eq!(compare_prefix_chunked(&a, &b), None);
            if len == 0 {
                continue;
            }
            let mut probe_indices = vec![0, len - 1, len / 2];
            for boundary in [254, 255, 256, 257, 511, 512, 513] {
                if boundary < len {
                    probe_indices.push(boundary);
                }
            }
            for idx in probe_indices {
                let mut mutated = a.clone();
                mutated[idx] ^= 1;
                // Also mutate a later index to confirm the earliest mismatch is returned.
                if idx + 1 < len {
                    mutated[len - 1] ^= 2;
                }
                assert_eq!(
                    compare_prefix_chunked(&a, &mutated),
                    Some(idx),
                    "len={len} idx={idx}"
                );
            }
        }
    }

    #[test]
    fn find_leader_optimized_matches_naive_reference_across_randomized_workloads() {
        // Deterministic xorshift64* PRNG for reproducible differential verification.
        let mut seed: u64 = 0x5EED_C0A1_E5CE_2026;
        let mut next_u64 = || -> u64 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };

        let harness = TestHarness::with_max_sequence(32, 4096, 64, 512, 4096);
        let (mut worker, _tx) = harness.worker();
        let mut _streams = Vec::new();

        // Shared base prompt with identical closing delimiter (9999) at every 256-token boundary,
        // exercising the real-chat pattern where `a[boundary - 1] == c[boundary - 1]` passes
        // naive 3-point quick-reject across every message boundary.
        let base_prompt: Vec<u32> = (0..3584)
            .map(|i| {
                if (i + 1) % 256 == 0 {
                    9999
                } else {
                    100 + ((i as u32 * 17) % 8000)
                }
            })
            .collect();

        // Populate 24 active slots covering matching prefixes, diverging prefixes (including at
        // exact boundary edges), unrelated salts, shadow replicas, unsorted/duplicate boundaries,
        // and different scheduler phases (Initialize, Prefill at multiple progress steps).
        for slot_i in 0..24usize {
            let mut tokens = base_prompt.clone();
            let len = 512 + ((next_u64() as usize) % 12) * 256;
            tokens.truncate(len);
            let mode = slot_i % 6;
            match mode {
                0 => {
                    // Exact shared prefix up to a random divergence point inside the prompt.
                    let div = 256 + ((next_u64() as usize) % (len - 256));
                    for (k, tok) in tokens[div..].iter_mut().enumerate() {
                        if (div + k + 1) % 256 != 0 {
                            *tok = 50_000 + (slot_i as u32) * 1000 + (k as u32 % 900);
                        }
                    }
                }
                1 => {
                    // Completely unrelated first token (cold churn salt).
                    tokens[0] = 90_000 + slot_i as u32;
                }
                2 => {
                    // Diverges right at `min_target - 1` or `min_target / 2`.
                    let pos = if slot_i % 2 == 0 { 255 } else { 128 };
                    tokens[pos] ^= 0x55;
                }
                3 => {
                    // Pure shared prefix (matches up to `len`).
                }
                4 => {
                    // Shared prefix except a single differing token just before a mid boundary.
                    let pos = (len / 2).max(260) - 3;
                    tokens[pos] ^= 0xAA;
                }
                _ => {
                    // Diverges only after 75% of the prompt, keeping boundary delimiters equal.
                    let div = (len * 3) / 4;
                    for (k, tok) in tokens[div..].iter_mut().enumerate() {
                        if (div + k + 1) % 256 != 0 {
                            *tok = 70_000 + (slot_i as u32) * 500 + (k as u32 % 400);
                        }
                    }
                }
            }

            let mut boundaries = Vec::new();
            let mut b = 256usize;
            while b < len {
                if next_u64() % 3 != 0 {
                    boundaries.push(b);
                }
                b += 256;
            }
            let mut extra_mutated_boundaries = boundaries.clone();
            // Inject unsorted, duplicate, and out-of-range boundaries after admission
            // to verify find_leader handles non-canonical boundary lists identically.
            if slot_i % 5 == 0 && extra_mutated_boundaries.len() >= 2 {
                extra_mutated_boundaries.swap(0, 1);
                let dup = extra_mutated_boundaries[0];
                extra_mutated_boundaries.push(dup);
            }
            if slot_i % 7 == 0 {
                extra_mutated_boundaries.push(len + 512);
            }

            let (mut inc, stream) = harness.incoming(tokens, 4);
            inc.prompt.message_boundaries = boundaries;
            inc.prompt.preserve_message_anchor = slot_i % 3 != 0;
            inc.shadow_replica = slot_i % 4 == 3;
            if slot_i % 11 == 0 {
                inc.prompt.prompt_logprobs = true;
            }
            _streams.push(stream);
            let handle = admit_active_slot(&harness, &mut worker, inc);
            worker.active[handle.slot as usize]
                .as_mut()
                .unwrap()
                .incoming
                .prompt
                .message_boundaries = extra_mutated_boundaries;
        }

        // Advance a subset of slots into Prefill / partial progress using real worker steps.
        let mut sequence = 0u64;
        for _ in 0..8 {
            let (step, _) = worker.plan().unwrap();
            let Some(step) = step else {
                break;
            };
            sequence += 1;
            let fence = Fence(sequence);
            worker.reserve_and_pack(&step, fence).unwrap();
            let mut records = vec![CompletionRecord::default(); 32];
            for lane in &step.lanes {
                let live = worker.scheduler.request(lane.request).unwrap();
                let new_consumed = lane.start_position + lane.tokens as u64;
                let sampled = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                    || (matches!(step.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && new_consumed == live.prompt_tokens as u64);
                let new_generated = live.generated_tokens as i64 + i64::from(sampled);
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: sequence as i64,
                    consumed_tokens: new_consumed as i64,
                    generated_tokens: new_generated,
                    token_id: if sampled { 1 } else { -1 },
                    status: 1,
                    ..Default::default()
                };
            }
            let frame = FrameCompletion {
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                packed_grammar_drafts: None,
                fence,
                graph_index: worker
                    .inputs
                    .as_ref()
                    .and_then(|inputs| inputs.unique_graph_index(&step))
                    .unwrap_or(0),
                timing: Default::default(),
                records: records.into(),
            };
            worker.complete(step.kind, frame).unwrap();
        }
        // Reserve one in-flight prefill step without completing it so `scheduled_consumed() > consumed_tokens`.
        if let (Some(step), _) = worker.plan().unwrap() {
            sequence += 1;
            worker.reserve_and_pack(&step, Fence(sequence)).unwrap();
        }

        // Compare optimized vs naive reference across 200 randomized candidate queries x 2
        // `(skip_shadow, check_local)` configurations (400 differential comparisons) covering
        // varied `(resident_tokens, exclude_slot)` inputs.
        for q in 0..200usize {
            let mut cand_tokens = base_prompt.clone();
            let cand_len = 256 + ((next_u64() as usize) % 13) * 256;
            cand_tokens.truncate(cand_len);
            match q % 5 {
                0 => {}
                1 => {
                    let div = 256 + ((next_u64() as usize) % (cand_len.saturating_sub(256).max(1)));
                    for (k, tok) in cand_tokens[div..].iter_mut().enumerate() {
                        if (div + k + 1) % 256 != 0 {
                            *tok = 80_000 + (q as u32) * 37 + (k as u32 % 500);
                        }
                    }
                }
                2 => {
                    cand_tokens[0] = 90_000 + ((next_u64() as u32) % 30);
                }
                3 => {
                    let idx = (next_u64() as usize) % cand_len;
                    cand_tokens[idx] ^= 0xFF;
                }
                _ => {
                    // Copy an existing active slot's prefix with a divergent tail.
                    if let Some(Some(src)) = worker.active.get(q % 24) {
                        cand_tokens = src.incoming.prompt.tokens.clone();
                        let cut = (cand_tokens.len() / 2).max(1);
                        for (k, tok) in cand_tokens[cut..].iter_mut().enumerate() {
                            if (cut + k + 1) % 256 != 0 {
                                *tok ^= 0x0F0F;
                            }
                        }
                    }
                }
            }
            let (cand, _cg) = harness.incoming(cand_tokens, 2);
            let resident = match q % 4 {
                0 => 0,
                1 => 128,
                2 => 512,
                _ => 1024,
            };
            let exclude = if q % 3 == 0 { Some(q % 24) } else { None };

            for (skip_shadow, check_local) in [(true, true), (false, false)] {
                let got = find_leader_inner(
                    &worker.active,
                    &worker.scheduler,
                    64,
                    &cand.prompt,
                    resident,
                    exclude,
                    skip_shadow,
                    check_local,
                );
                let expected = find_leader_naive_reference(
                    &worker.active,
                    &worker.scheduler,
                    64,
                    &cand.prompt,
                    resident,
                    exclude,
                    skip_shadow,
                    check_local,
                );
                assert_eq!(
                    got, expected,
                    "mismatch at query={q} resident={resident} exclude={exclude:?} skip_shadow={skip_shadow} check_local={check_local}"
                );
            }
        }
    }

    /// Verifies `phase_pending_at` monotonicity across all 9 `RequestPhase` variants on
    /// both a dense low-token grid (`0..=384`) and extreme `usize`/`u64` boundaries.
    #[test]
    fn phase_pending_at_is_monotone_in_target_across_all_phases() {
        let phases = [
            RequestPhase::Initialize,
            RequestPhase::Inbound,
            RequestPhase::Restore,
            RequestPhase::Vision,
            RequestPhase::Prefill,
            RequestPhase::Resume,
            RequestPhase::Decode,
            RequestPhase::Snapshot,
            RequestPhase::Finishing,
        ];
        // 1. Dense prefix-length grid: exact equivalence `at(max_target) == any(t <= max_target)`.
        for phase in phases {
            for consumed in [0u64, 1, 64, 128, 256] {
                for scheduled_delta in [0u64, 1, 64, 128] {
                    let scheduled = consumed.saturating_add(scheduled_delta);
                    for max_target in [0usize, 1, 64, 128, 256, 384] {
                        let any_le_max = (0..=max_target)
                            .any(|t| phase_pending_at(phase, consumed, scheduled, t));
                        let at_max = phase_pending_at(phase, consumed, scheduled, max_target);
                        assert_eq!(
                            at_max, any_le_max,
                            "monotonicity violated for phase={phase:?} consumed={consumed} scheduled={scheduled} max_target={max_target}"
                        );
                    }
                }
            }
        }
        // 2. Extreme `usize`/`u64` boundary monotonicity: for every ordered target pair
        //    `t1 <= t2`, `phase_pending_at(..., t1) => phase_pending_at(..., t2)`.
        let boundary_counts = [
            0u64,
            1,
            64,
            (usize::MAX as u64).saturating_sub(1),
            usize::MAX as u64,
            u64::MAX - 1,
            u64::MAX,
        ];
        let boundary_targets = [
            0usize,
            1,
            64,
            65,
            usize::MAX / 2,
            usize::MAX - 1,
            usize::MAX,
        ];
        for phase in phases {
            for &consumed in &boundary_counts {
                for &delta in &[0u64, 1, 64, u64::MAX] {
                    let scheduled = consumed.saturating_add(delta);
                    let mut seen_true = false;
                    for &target in &boundary_targets {
                        let pending = phase_pending_at(phase, consumed, scheduled, target);
                        assert!(
                            !seen_true || pending,
                            "boundary monotonicity violated for phase={phase:?} consumed={consumed} scheduled={scheduled} target={target}"
                        );
                        seen_true |= pending;
                    }
                }
            }
        }
    }

    /// Locks in exact equivalence between `phase_pending_at` and an explicit exhaustive
    /// 9-variant `match` oracle (no wildcard arm, so future `RequestPhase` additions must
    /// be classified explicitly).
    #[test]
    fn phase_pending_at_matches_explicit_nine_phase_oracle() {
        let oracle =
            |phase: RequestPhase, consumed: u64, scheduled: u64, target_tokens: usize| -> bool {
                let target = target_tokens as u64;
                match phase {
                    RequestPhase::Initialize | RequestPhase::Restore => consumed < target,
                    RequestPhase::Prefill => consumed < target && scheduled <= target,
                    RequestPhase::Snapshot => consumed <= target,
                    RequestPhase::Inbound
                    | RequestPhase::Vision
                    | RequestPhase::Resume
                    | RequestPhase::Decode
                    | RequestPhase::Finishing => false,
                }
            };
        let phases = [
            RequestPhase::Initialize,
            RequestPhase::Inbound,
            RequestPhase::Restore,
            RequestPhase::Vision,
            RequestPhase::Prefill,
            RequestPhase::Resume,
            RequestPhase::Decode,
            RequestPhase::Snapshot,
            RequestPhase::Finishing,
        ];
        let counts = [
            0u64,
            1,
            63,
            64,
            65,
            (usize::MAX as u64).saturating_sub(1),
            usize::MAX as u64,
            u64::MAX - 1,
            u64::MAX,
        ];
        let targets = [0usize, 1, 63, 64, 65, usize::MAX - 1, usize::MAX];
        for phase in phases {
            for &consumed in &counts {
                for &scheduled in &counts {
                    for &target in &targets {
                        assert_eq!(
                            phase_pending_at(phase, consumed, scheduled, target),
                            oracle(phase, consumed, scheduled, target),
                            "phase oracle mismatch for phase={phase:?} consumed={consumed} scheduled={scheduled} target={target}"
                        );
                    }
                }
            }
        }
    }

    /// Enforces the unconditional `assert_eq!` length check in `compare_prefix_chunked`.
    /// Note: this test only distinguishes `assert_eq!` from `debug_assert_eq!` when executed
    /// under `--release` (`cfg(not(debug_assertions))`).
    #[test]
    #[should_panic(expected = "equal-length slices")]
    fn compare_prefix_chunked_panics_on_mismatched_lengths() {
        let a = [1u32, 2, 3];
        let b = [1u32, 2];
        let _ = compare_prefix_chunked(&a, &b);
    }

    #[test]
    #[ignore = "CPU release microbenchmark for prefix_coalesce::find_leader A/B"]
    fn bench_find_leader_cold_storm_and_churn_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        const PROMPT_LEN: usize = 32_768;
        const BOUNDARY_STRIDE: usize = 1024;
        const PAGE_TOKENS: usize = 64;
        const DELIM: u32 = 9999;

        let make_base = |seed_off: u32| -> Vec<u32> {
            (0..PROMPT_LEN)
                .map(|i| {
                    if (i + 1) % BOUNDARY_STRIDE == 0 {
                        DELIM
                    } else {
                        100 + seed_off + ((i as u32).wrapping_mul(13) % 4096)
                    }
                })
                .collect()
        };
        let boundaries: Vec<usize> = (BOUNDARY_STRIDE..PROMPT_LEN)
            .step_by(BOUNDARY_STRIDE)
            .collect();

        // Build 3 realistic high-concurrency battle-test regimes at C256..C2048 (64..512 slots/rank).
        for slots in [64usize, 128, 256, 512] {
            let harness = TestHarness::with_max_sequence(
                slots,
                (slots as u32) * 512 + 4096,
                (slots as u32) * 2 + 64,
                2048,
                PROMPT_LEN + 1024,
            );
            let (mut worker, _tx) = harness.worker();
            let mut _streams = Vec::with_capacity(slots);
            let shared_base = make_base(0);

            // Populate active slots:
            //   - slots 0..slots/4 share the full 31k anchor prefix (cold-storm shared system + repo)
            //   - slots slots/4..slots/2 share 16k prefix then diverge (keeping identical DELIM at boundaries)
            //   - slots slots/2..slots are salted unrelated cold sessions (continuous churn)
            for s in 0..slots {
                let mut tokens = shared_base.clone();
                if s < slots / 4 {
                    // Shared through anchor = 31_744, distinct final user turn.
                    for (k, tok) in tokens[31_744..].iter_mut().enumerate() {
                        if (31_744 + k + 1) % BOUNDARY_STRIDE != 0 {
                            *tok = 50_000 + ((s as u32 * 997 + k as u32) % 40_000);
                        }
                    }
                } else if s < slots / 2 {
                    // Shares 16k tokens, diverges at 16_384 with identical boundary delimiters.
                    for (k, tok) in tokens[16_384..].iter_mut().enumerate() {
                        if (16_384 + k + 1) % BOUNDARY_STRIDE != 0 {
                            *tok = 100_000 + ((s as u32 * 997 + k as u32) % 40_000);
                        }
                    }
                } else {
                    // Salted cold-churn arrival: unrelated first message.
                    tokens[0] = 200_000 + (s as u32);
                }
                let (mut inc, stream) = harness.incoming(tokens, 4);
                inc.prompt.message_boundaries = boundaries.clone();
                inc.prompt.preserve_message_anchor = true;
                _streams.push(stream);
                admit_active_slot(&harness, &mut worker, inc);
            }

            // Scenario 1: Shared-anchor cold-storm follower (matches slot 0 anchor = 31_744).
            let mut anchor_cand_toks = shared_base.clone();
            for (k, tok) in anchor_cand_toks[31_744..].iter_mut().enumerate() {
                *tok = 150_000 + (k as u32 % 10_000);
            }
            let (anchor_cand, _g1) = harness.incoming(anchor_cand_toks, 4);

            // Scenario 2: Diverging multi-turn agentic prompt (matches 16_384 interior boundary,
            // identical boundary delimiter tokens up to 31_744).
            let mut diverge_cand_toks = shared_base.clone();
            for (k, tok) in diverge_cand_toks[16_384..].iter_mut().enumerate() {
                if (16_384 + k + 1) % BOUNDARY_STRIDE != 0 {
                    *tok = 170_000 + (k as u32 % 10_000);
                }
            }
            let (diverge_cand, _g2) = harness.incoming(diverge_cand_toks, 4);

            // Scenario 3: Unrelated salted cold-churn arrival (no matching leader).
            let mut churn_cand_toks = shared_base.clone();
            churn_cand_toks[0] = 240_000;
            let (churn_cand, _g3) = harness.incoming(churn_cand_toks, 4);

            const TARGET_ARM_NS: u128 = 5_000_000;
            const MIN_CALIBRATED_ITERS: usize = 16;
            const MAX_CALIBRATED_ITERS: usize = 200_000;
            fn calibrate(mut f: impl FnMut()) -> usize {
                let mut probe = 4usize;
                loop {
                    let t0 = Instant::now();
                    for _ in 0..probe {
                        f();
                    }
                    let elapsed = t0.elapsed().as_nanos();
                    if elapsed >= 500_000 || probe >= MAX_CALIBRATED_ITERS {
                        let scaled = ((TARGET_ARM_NS.saturating_mul(probe as u128))
                            / elapsed.max(1)) as usize;
                        return scaled.clamp(MIN_CALIBRATED_ITERS, MAX_CALIBRATED_ITERS);
                    }
                    probe = (probe * 4).min(MAX_CALIBRATED_ITERS);
                }
            }

            for (label, cand, narrow) in [
                ("cold_storm_anchor", &anchor_cand.prompt, false),
                ("multiturn_diverge_16k", &diverge_cand.prompt, false),
                ("narrow_diverge_16k", &diverge_cand.prompt, true),
                ("churn_unrelated_salt", &churn_cand.prompt, false),
            ] {
                let ref_res = find_leader_naive_reference(
                    &worker.active,
                    &worker.scheduler,
                    PAGE_TOKENS,
                    cand,
                    0,
                    None,
                    !narrow,
                    !narrow,
                );
                let opt_res = if narrow {
                    find_narrow_leader(
                        &worker.active,
                        &worker.scheduler,
                        PAGE_TOKENS,
                        harness.config.limits.snapshots,
                        cand,
                        0,
                    )
                } else {
                    find_leader(
                        &worker.active,
                        &worker.scheduler,
                        PAGE_TOKENS,
                        cand,
                        0,
                        None,
                    )
                };
                assert_eq!(opt_res, ref_res, "parity mismatch on slots={slots} {label}");

                let base_iters = calibrate(|| {
                    black_box(find_leader_naive_reference(
                        &worker.active,
                        &worker.scheduler,
                        PAGE_TOKENS,
                        cand,
                        0,
                        None,
                        !narrow,
                        !narrow,
                    ));
                });
                let opt_iters = calibrate(|| {
                    if narrow {
                        black_box(find_narrow_leader(
                            &worker.active,
                            &worker.scheduler,
                            PAGE_TOKENS,
                            harness.config.limits.snapshots,
                            cand,
                            0,
                        ));
                    } else {
                        black_box(find_leader(
                            &worker.active,
                            &worker.scheduler,
                            PAGE_TOKENS,
                            cand,
                            0,
                            None,
                        ));
                    }
                });

                let mut base_runs = [0.0f64; 3];
                let mut opt_runs = [0.0f64; 3];
                for r in 0..3 {
                    let t0 = Instant::now();
                    for _ in 0..base_iters {
                        black_box(find_leader_naive_reference(
                            &worker.active,
                            &worker.scheduler,
                            PAGE_TOKENS,
                            cand,
                            0,
                            None,
                            !narrow,
                            !narrow,
                        ));
                    }
                    base_runs[r] = t0.elapsed().as_nanos() as f64 / base_iters as f64;

                    let t1 = Instant::now();
                    for _ in 0..opt_iters {
                        if narrow {
                            black_box(find_narrow_leader(
                                &worker.active,
                                &worker.scheduler,
                                PAGE_TOKENS,
                                harness.config.limits.snapshots,
                                cand,
                                0,
                            ));
                        } else {
                            black_box(find_leader(
                                &worker.active,
                                &worker.scheduler,
                                PAGE_TOKENS,
                                cand,
                                0,
                                None,
                            ));
                        }
                    }
                    opt_runs[r] = t1.elapsed().as_nanos() as f64 / opt_iters as f64;
                }
                base_runs.sort_by(f64::total_cmp);
                opt_runs.sort_by(f64::total_cmp);
                let base_us = base_runs[1] / 1000.0;
                let opt_us = opt_runs[1] / 1000.0;
                let speedup = base_us / opt_us.max(1e-9);
                eprintln!(
                    "C{:4} (slots={:3}) {:22} | base={:9.2} us (n={:4}, range={:.2}..{:.2}) | opt={:7.3} us (n={:6}, range={:.3}..{:.3}) | speedup={:7.1}x | res={:?}",
                    slots * 4,
                    slots,
                    label,
                    base_us,
                    base_iters,
                    base_runs[0] / 1000.0,
                    base_runs[2] / 1000.0,
                    opt_us,
                    opt_iters,
                    opt_runs[0] / 1000.0,
                    opt_runs[2] / 1000.0,
                    speedup,
                    opt_res.map(|(_, t)| t),
                );
            }
        }
    }

    #[test]
    fn runtime_admit_in_place_deferral_and_leader_slots_match_reference_behavior() {
        let make_shared = |id: u32, len: usize| -> Vec<u32> {
            let mut tokens: Vec<u32> = (0..len).map(|i| (i as u32) % 5).collect();
            for j in 0..8 {
                tokens[len - 1 - j] = ((id >> (j * 2)) & 3) + 1;
            }
            tokens
        };
        let make_distinct = |id: u32, len: usize| -> Vec<u32> {
            let mut tokens: Vec<u32> = (0..len)
                .map(|i| ((i as u32).wrapping_add(id.wrapping_mul(3))) % 5)
                .collect();
            tokens[0] = (id % 4) + 1;
            tokens[1] = ((id / 4) % 4) + 1;
            tokens[2] = ((id / 16) % 4) + 1;
            tokens[3] = ((id / 64) % 4) + 1;
            tokens
        };

        // 1. Differential parity of `find_leader_in_slots` + `slot_is_potential_leader`
        //    against full-scan `find_leader` across mixed phases (Initialize, Prefill,
        //    Decode, empty gaps) and both zero-snapshot and positive-snapshot limits.
        let harness = TestHarness::new(16, 2048, 32, 512);
        let (mut worker, _tx) = harness.worker();
        let mut decode_streams = Vec::new();
        for i in 0..3u32 {
            let (inc, stream) = harness.incoming(make_distinct(100 + i, 64), 32);
            decode_streams.push(stream);
            worker.enqueue(vec![inc]);
        }
        let _ = worker.admit().unwrap();
        let mut seq = 0u64;
        loop {
            let all_decode = (0..3).all(|slot| {
                worker.active[slot].as_ref().is_some_and(|a| {
                    worker
                        .scheduler
                        .request(a.request)
                        .is_ok_and(|live| live.phase == RequestPhase::Decode)
                })
            });
            if all_decode {
                break;
            }
            let (step, _) = worker.plan().unwrap();
            let step = step.expect("step to advance decoders");
            seq += 1;
            let fence = Fence(seq);
            worker.reserve_and_pack(&step, fence).unwrap();
            let mut records = vec![CompletionRecord::default(); 16];
            for lane in &step.lanes {
                let live = worker.scheduler.request(lane.request).unwrap();
                let new_consumed = lane.start_position + lane.tokens as u64;
                let sampled = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                    || (matches!(step.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && new_consumed == live.prompt_tokens as u64);
                records[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: seq as i64,
                    consumed_tokens: new_consumed as i64,
                    generated_tokens: live.generated_tokens as i64 + i64::from(sampled),
                    token_id: if sampled { 1 } else { -1 },
                    status: 1,
                    ..Default::default()
                };
            }
            let frame = FrameCompletion {
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                packed_grammar_drafts: None,
                fence,
                graph_index: worker
                    .inputs
                    .as_ref()
                    .and_then(|inputs| inputs.unique_graph_index(&step))
                    .unwrap_or(0),
                timing: Default::default(),
                records: records.into(),
            };
            worker.complete(step.kind, frame).unwrap();
            let _ = worker.publish().unwrap();
        }
        // Leave an empty slot gap at slot 1 while adding two Initialize/Prefill leaders.
        if let Some(active) = worker.clear_active_slot(1) {
            worker.scheduler.cancel(active.request).unwrap();
        }
        let (mut l_a, _la_stream) = harness.incoming(make_shared(1, 1024), 4);
        l_a.prompt.message_boundaries = vec![512];
        l_a.prompt.preserve_message_anchor = true;
        let (mut l_b, _lb_stream) = harness.incoming(make_distinct(200, 1024), 4);
        l_b.prompt.message_boundaries = vec![512];
        l_b.prompt.preserve_message_anchor = true;
        worker.enqueue(vec![l_a, l_b]);
        let _ = worker.admit().unwrap();

        let expected_slots: Vec<usize> = worker
            .active
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                slot.as_ref()
                    .is_some_and(|active| {
                        slot_is_potential_leader(&worker.scheduler, active.request)
                    })
                    .then_some(idx)
            })
            .collect();
        assert_eq!(
            expected_slots.len(),
            2,
            "only the 2 non-Decode slots are potential leaders"
        );
        let can_publish = scheduler_can_publish_checkpoint(&worker.scheduler);
        assert!(can_publish);
        for probe_tokens in [
            make_shared(99, 1024),
            make_distinct(200, 1024),
            make_distinct(999, 1024),
            make_shared(5, 192),
        ] {
            let (mut probe, _ps) = harness.incoming(probe_tokens, 4);
            probe.prompt.message_boundaries = vec![512];
            for resident in [0usize, 256, 512, 896] {
                let reference = find_leader(
                    &worker.active,
                    &worker.scheduler,
                    64,
                    &probe.prompt,
                    resident,
                    None,
                );
                let indexed = find_leader_in_slots(
                    &worker.active,
                    &expected_slots,
                    &worker.scheduler,
                    can_publish,
                    64,
                    &probe.prompt,
                    resident,
                    None,
                );
                assert_eq!(
                    indexed, reference,
                    "find_leader_in_slots diverged from find_leader (resident={resident})"
                );
            }
        }
        drop(decode_streams);

        // 2. In-place deferral preserves exact FIFO ordering across coalesced followers,
        //    admits unrelated requests behind them without HOL blocking, and cleanly
        //    reaps mid-burst cancelled followers (leaving zero stale plan cache entries).
        let (mut worker, _tx) = harness.worker();
        assert!(worker.verify_cached_plan_parity);
        let mut streams = Vec::new();
        let mut batch = Vec::new();
        for i in 0..6u32 {
            let (mut inc, stream) = harness.incoming(make_shared(i, 1024), 2);
            inc.prompt.message_boundaries = vec![512];
            inc.prompt.preserve_message_anchor = true;
            streams.push(Some(stream));
            batch.push(inc);
        }
        // Two unrelated requests queued behind the shared burst must bypass in-place.
        for u in 0..2u32 {
            let (inc, stream) = harness.incoming(make_distinct(500 + u, 384), 2);
            streams.push(Some(stream));
            batch.push(inc);
        }
        worker.enqueue(batch);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 3, "1 shared leader + 2 unrelated");
        assert_eq!(worker.pending.len(), 5, "5 followers deferred in place");
        let order_before: Vec<Vec<u32>> = worker
            .pending
            .iter()
            .map(|req| req.prompt.tokens[1016..].to_vec())
            .collect();
        let expected_order: Vec<Vec<u32>> = (1..6u32)
            .map(|i| make_shared(i, 1024)[1016..].to_vec())
            .collect();
        assert_eq!(
            order_before, expected_order,
            "in-place deferral must preserve exact FIFO order"
        );

        // Cancel follower index 2 (id=3) mid-deferral and re-run admit() with unblocked flags.
        streams[3].take();
        for req in worker.pending.iter_mut() {
            req.blocked = None;
        }
        let _ = worker.admit().unwrap();
        assert_eq!(worker.pending.len(), 4, "cancelled follower must be reaped");
        let order_after_cancel: Vec<Vec<u32>> = worker
            .pending
            .iter()
            .map(|req| req.prompt.tokens[1016..].to_vec())
            .collect();
        let expected_after_cancel: Vec<Vec<u32>> = [1u32, 2, 4, 5]
            .into_iter()
            .map(|i| make_shared(i, 1024)[1016..].to_vec())
            .collect();
        assert_eq!(
            order_after_cancel, expected_after_cancel,
            "reaping a cancelled follower must preserve FIFO order of remaining followers"
        );
        drive_worker_to_completion(&mut worker, 16);
        assert_eq!(worker.pending.len(), 0);
        assert_eq!(
            worker.scheduler.stats().cache_hits,
            4,
            "all 4 surviving followers must hit the leader's published 512-token checkpoint"
        );
        drop(streams);

        // 3. Contested warm-cache capacity queue: exercises PendingEligibleCache tombstoning,
        //    in-place Capacity deferral, cached plan parity verification, and rejection of an
        //    invalid prompt queued among capacity-blocked entries without corrupting cursor state.
        let tight = TestHarness::new(16, 40, 32, 512);
        let (mut worker, _tx) = tight.worker();
        assert!(worker.verify_cached_plan_parity);
        let (mut warm, _wg) = tight.incoming(make_shared(777, 512), 1);
        warm.prompt.message_boundaries = vec![512];
        worker.enqueue(vec![warm]);
        drive_worker_to_completion(&mut worker, 16);
        assert!(!worker.scheduler.cache().is_empty());

        let mut contested_streams = Vec::new();
        let mut contested = Vec::new();
        for i in 0..10u32 {
            let prompt = if i % 3 == 0 {
                make_shared(800 + i, 1024)
            } else {
                make_distinct(800 + i, 1024)
            };
            let (inc, stream) = tight.incoming(prompt, 4);
            contested_streams.push(stream);
            contested.push(inc);
        }
        // Append an over-length prompt (> max_sequence_tokens = 4096) to exercise invalid-plan
        // caching alongside in-place capacity deferrals, and verify it preserves FIFO error
        // surfacing order behind capacity-blocked entries and rejects cleanly once reached.
        let (too_long, mut too_long_stream) = tight.incoming(make_distinct(999, 4500), 4);
        contested.push(too_long);
        worker.enqueue(contested);
        let _ = worker.admit().unwrap();
        let blocked_count = worker
            .pending
            .iter()
            .filter(|r| matches!(r.blocked, Some(AdmissionBlock::Capacity(_))))
            .count();
        assert!(
            blocked_count >= 5,
            "expected capacity-blocked queue, got {blocked_count}"
        );
        // Verify the over-length prompt received a rejection event (or was rejected cleanly once
        // prior entries were blocked and FIFO reached it).
        let mut rejected = false;
        while let Ok(ev) = too_long_stream.events.try_recv() {
            if matches!(
                ev,
                crate::server::GenerationEvent::AdmissionRejected(_)
                    | crate::server::GenerationEvent::Error(_)
            ) {
                rejected = true;
                break;
            }
        }
        assert!(
            rejected,
            "over-length prompt must be failed cleanly once reached during contested admission"
        );
        assert_eq!(
            worker.pending.len(),
            blocked_count,
            "every remaining pending request must be capacity-blocked (invalid prompt rejected)"
        );

        // Re-run admit() after clearing blocked flags to exercise tombstoning across a full
        // capacity-blocked pass with verify_cached_plan_parity enabled.
        let pending_order: Vec<Vec<u32>> = worker
            .pending
            .iter()
            .map(|r| r.prompt.tokens[..4].to_vec())
            .collect();
        for req in worker.pending.iter_mut() {
            req.blocked = None;
        }
        let _ = worker.admit().unwrap();
        let pending_order_after: Vec<Vec<u32>> = worker
            .pending
            .iter()
            .map(|r| r.prompt.tokens[..4].to_vec())
            .collect();
        assert_eq!(
            pending_order_after, pending_order,
            "re-evaluating capacity-blocked queue in place must preserve exact FIFO order"
        );
        drop(contested_streams);
    }

    #[test]
    #[ignore = "CPU release A/B benchmark: Worker::admit burst coalescing, contested capacity queue, and steady-state decode admission"]
    fn bench_runtime_admit_burst_and_coalesce_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let make_shared_prompt = |id: u32, len: usize| -> Vec<u32> {
            let mut tokens: Vec<u32> = (0..len).map(|i| (i as u32) % 5).collect();
            for j in 0..8 {
                tokens[len - 1 - j] = ((id >> (j * 2)) & 3) + 1;
            }
            tokens
        };
        let make_distinct_prompt = |id: u32, len: usize| -> Vec<u32> {
            let mut tokens: Vec<u32> = (0..len)
                .map(|i| ((i as u32).wrapping_add(id.wrapping_mul(3))) % 5)
                .collect();
            tokens[0] = (id % 4) + 1;
            tokens[1] = ((id / 4) % 4) + 1;
            tokens[2] = ((id / 16) % 4) + 1;
            tokens[3] = ((id / 64) % 4) + 1;
            tokens
        };

        // 1 & 2: Cold shared-prefix coalescing burst at C256 and C512 (1 active leader + N-1 followers).
        for &(case_name, total_reqs, reps) in &[
            ("cold_coalesce_burst_c256", 256usize, 40usize),
            ("cold_coalesce_burst_c512", 512usize, 15usize),
        ] {
            let harness = TestHarness::new(total_reqs, (total_reqs as u32) * 32, 512, 512);
            let (mut worker, _tx) = harness.worker();
            worker.verify_cached_plan_parity = false;
            let mut gens = Vec::with_capacity(total_reqs);
            let (mut leader_inc, leader_gen) = harness.incoming(make_shared_prompt(0, 1024), 4);
            leader_inc.prompt.message_boundaries = vec![512];
            gens.push(leader_gen);
            worker.enqueue(vec![leader_inc]);
            let _ = worker.admit().unwrap();
            assert_eq!(worker.active_count(), 1);

            let mut followers = Vec::with_capacity(total_reqs - 1);
            for i in 1..total_reqs {
                let (mut inc, stream) = harness.incoming(make_shared_prompt(i as u32, 1024), 4);
                inc.prompt.message_boundaries = vec![512];
                gens.push(stream);
                followers.push(inc);
            }
            worker.enqueue(followers);

            // Warmup + parity check
            let _ = worker.admit().unwrap();
            let in_flight_count = worker
                .pending
                .iter()
                .filter(|r| matches!(r.blocked, Some(AdmissionBlock::InFlightPrefix { .. })))
                .count();
            assert_eq!(worker.active_count(), 1);
            assert_eq!(worker.pending.len(), total_reqs - 1);
            assert_eq!(in_flight_count, total_reqs - 1);

            let mut total_ns = 0u128;
            let mut checksum = 0usize;
            for _ in 0..reps {
                for req in worker.pending.iter_mut() {
                    req.blocked = None;
                }
                let t0 = Instant::now();
                let _ = black_box(worker.admit().unwrap());
                total_ns += t0.elapsed().as_nanos();
                checksum = checksum.wrapping_add(worker.pending.len());
            }
            let us_per_burst = (total_ns as f64 / reps as f64) / 1_000.0;
            println!("BENCH {case_name} us={us_per_burst:.3} reps={reps} checksum={checksum}");
            drop(gens);
        }

        // 3: Warm contested capacity-blocked queue at C256 (warm GPU cache + tight KV + 256 queued).
        {
            let total_reqs = 256usize;
            let reps = 20usize;
            let harness = TestHarness::new(total_reqs, 64, 64, 512);
            let (mut worker, _tx) = harness.worker();
            worker.verify_cached_plan_parity = false;

            // Warm one shared prefix into the GPU cache so `has_cached_prefixes == true`.
            let (mut warm_inc, _warm_gen) = harness.incoming(make_shared_prompt(999, 512), 1);
            warm_inc.prompt.message_boundaries = vec![512];
            worker.enqueue(vec![warm_inc]);
            drive_worker_to_completion(&mut worker, total_reqs);
            assert!(
                !worker.scheduler.cache().is_empty(),
                "cache must be warm for contested priority scan"
            );

            // Fill remaining KV pages with distinct long active prompts until capacity blocks.
            let mut gens = Vec::new();
            let mut batch = Vec::with_capacity(total_reqs);
            for i in 0..total_reqs {
                let prompt = if i % 4 == 0 {
                    make_shared_prompt(10_000 + i as u32, 1024)
                } else {
                    make_distinct_prompt(10_000 + i as u32, 1024)
                };
                let (inc, stream) = harness.incoming(prompt, 4);
                gens.push(stream);
                batch.push(inc);
            }
            worker.enqueue(batch);
            let _ = worker.admit().unwrap();
            let cap_blocked = worker
                .pending
                .iter()
                .filter(|r| matches!(r.blocked, Some(AdmissionBlock::Capacity(_))))
                .count();
            assert!(
                cap_blocked >= 200,
                "expected >= 200 capacity-blocked entries, got {cap_blocked}"
            );

            let mut total_ns = 0u128;
            let mut checksum = 0usize;
            for _ in 0..reps {
                for req in worker.pending.iter_mut() {
                    req.blocked = None;
                }
                let t0 = Instant::now();
                let _ = black_box(worker.admit().unwrap());
                total_ns += t0.elapsed().as_nanos();
                let blocked_now = worker
                    .pending
                    .iter()
                    .filter(|r| matches!(r.blocked, Some(AdmissionBlock::Capacity(_))))
                    .count();
                assert_eq!(blocked_now, cap_blocked);
                checksum = checksum.wrapping_add(blocked_now);
            }
            let us_per_burst = (total_ns as f64 / reps as f64) / 1_000.0;
            println!(
                "BENCH warm_contested_capacity_c256 us={us_per_burst:.3} reps={reps} checksum={checksum}"
            );
            drop(gens);
        }

        // 4: Steady-state decode admission at C256 active decoding slots + 128 new arrivals.
        {
            let max_active = 512usize;
            let active_decoders = 256usize;
            let arrivals = 128usize;
            let reps = 20usize;
            let harness = TestHarness::new(max_active, 32768, 512, 512);
            let (mut worker, _tx) = harness.worker();
            worker.verify_cached_plan_parity = false;

            // Admit 256 short prompts and advance them past Initialize + Prefill into Decode.
            // Temporarily price Decode high during fixture setup so all 256 slots finish
            // Init/Prefill before any slot runs Decode.
            let manifest = crate::model::testing::manifest(&harness.config);
            let mut setup_graphs = manifest.graphs.clone();
            for graph in &mut setup_graphs {
                graph.estimated_duration_ns = match graph.kind {
                    GraphKind::Init => 10_000,
                    GraphKind::Prefill | GraphKind::TerminalPrefill => 500_000,
                    GraphKind::Decode => 500_000_000,
                    GraphKind::Snapshot | GraphKind::Restore | GraphKind::Resume => 50_000,
                    _ => 100_000,
                };
            }
            worker
                .scheduler
                .measured_graph_durations(&setup_graphs)
                .unwrap();

            let mut decoder_gens = Vec::with_capacity(active_decoders);
            let mut decoder_batch = Vec::with_capacity(active_decoders);
            for i in 0..active_decoders {
                let (inc, stream) = harness.incoming(make_distinct_prompt(i as u32, 64), 2048);
                decoder_gens.push(stream);
                decoder_batch.push(inc);
            }
            worker.enqueue(decoder_batch);
            let _ = worker.admit().unwrap();
            assert_eq!(worker.active_count(), active_decoders);

            let mut seq = 0u64;
            loop {
                let all_decode = (0..active_decoders).all(|s| {
                    worker.active[s].as_ref().is_some_and(|a| {
                        worker
                            .scheduler
                            .request(a.request)
                            .is_ok_and(|live| live.phase == RequestPhase::Decode)
                    })
                });
                if all_decode {
                    break;
                }
                assert!(seq < 4096, "decoder fixture did not reach Decode phase");
                let (step, _) = worker.plan().unwrap();
                let step = step.expect("advance decoders to Decode phase");
                seq += 1;
                let fence = Fence(seq);
                worker.reserve_and_pack(&step, fence).unwrap();
                let mut records = vec![CompletionRecord::default(); max_active];
                for lane in &step.lanes {
                    let live = worker.scheduler.request(lane.request).unwrap();
                    let new_consumed = lane.start_position + lane.tokens as u64;
                    let sampled = matches!(step.kind, GraphKind::Decode | GraphKind::Resume)
                        || (matches!(step.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                            && new_consumed == live.prompt_tokens as u64);
                    let new_generated = live.generated_tokens as i64 + i64::from(sampled);
                    records[lane.request.slot as usize] = CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: seq as i64,
                        consumed_tokens: new_consumed as i64,
                        generated_tokens: new_generated,
                        token_id: if sampled { 1 } else { -1 },
                        status: 1,
                        ..Default::default()
                    };
                }
                let frame = FrameCompletion {
                    logprobs: None,
                    prompt_logprobs: None,
                    proposal_confidence: None,
                    speculative_survival: None,
                    packed_grammar_drafts: None,
                    fence,
                    graph_index: worker
                        .inputs
                        .as_ref()
                        .and_then(|inputs| inputs.unique_graph_index(&step))
                        .unwrap_or(0),
                    timing: Default::default(),
                    records: records.into(),
                };
                worker.complete(step.kind, frame).unwrap();
                let _ = worker.publish().unwrap();
                for g in &mut decoder_gens {
                    while g.events.try_recv().is_ok() {}
                }
            }

            let mut total_ns = 0u128;
            let mut checksum = 0usize;
            for rep in 0..reps {
                let mut arr_gens = Vec::with_capacity(arrivals);
                let mut arr_batch = Vec::with_capacity(arrivals);
                for j in 0..arrivals {
                    let id = 50_000 + (rep as u32) * 512 + j as u32;
                    let (inc, stream) = harness.incoming(make_distinct_prompt(id, 512), 4);
                    arr_gens.push(stream);
                    arr_batch.push(inc);
                }
                worker.enqueue(arr_batch);
                let t0 = Instant::now();
                let _ = black_box(worker.admit().unwrap());
                total_ns += t0.elapsed().as_nanos();
                let active_now = worker.active_count();
                assert_eq!(active_now, active_decoders + arrivals);
                checksum = checksum.wrapping_add(active_now);

                // Cancel only the newly admitted slots so the 256 decoders stay in Decode.
                for slot in active_decoders..max_active {
                    if let Some(active) = worker.clear_active_slot(slot) {
                        worker.scheduler.cancel(active.request).unwrap();
                    }
                }
                drop(arr_gens);
            }
            let us_per_burst = (total_ns as f64 / reps as f64) / 1_000.0;
            println!(
                "BENCH steady_decode_admit_c256 us={us_per_burst:.3} reps={reps} checksum={checksum}"
            );
            drop(decoder_gens);
        }
    }
}
