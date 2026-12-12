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
use crate::scheduler::{RequestHandle, RequestPhase, RequestScheduler};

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

fn scheduler_can_publish_checkpoint(scheduler: &RequestScheduler) -> bool {
    scheduler.free_snapshot_count() > 0
        || scheduler
            .cache()
            .evictable_snapshots(None, true, None)
            .next()
            .is_some()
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
    let Ok(live) = scheduler.request(leader) else {
        return false;
    };
    let target = target_tokens as u64;
    match live.phase {
        RequestPhase::Initialize | RequestPhase::Restore => live.consumed_tokens < target,
        RequestPhase::Prefill => {
            live.consumed_tokens < target && live.scheduled_consumed() <= target
        }
        RequestPhase::Snapshot => live.consumed_tokens <= target,
        _ => false,
    }
}

#[inline]
fn prefix_matches(a: &[u32], b: &[u32], len: usize) -> bool {
    if len == 0 || a.len() < len || b.len() < len {
        return false;
    }
    // O(1) 3-point quick-reject avoids scanning unrelated prompts.
    if a[len - 1] != b[len - 1] || a[0] != b[0] || a[len / 2] != b[len / 2] {
        return false;
    }
    a[..len] == b[..len]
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
    find_leader_inner(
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
    find_leader_inner(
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
    if !prompt_is_coalesceable(candidate) {
        return None;
    }
    let min_gain = min_coalesce_gain(page_tokens);
    let c_tokens = &candidate.tokens;
    if c_tokens.len().saturating_sub(resident_tokens) < min_gain {
        return None;
    }

    // Score tuple: (is_guaranteed_anchor, target_tokens, Reverse(remaining_to_target), Reverse(slot)).
    let mut best: Option<((bool, usize, std::cmp::Reverse<u64>, std::cmp::Reverse<usize>), RequestHandle, usize)> = None;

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
        if !matches!(
            live.phase,
            RequestPhase::Initialize
                | RequestPhase::Restore
                | RequestPhase::Prefill
                | RequestPhase::Snapshot
        ) {
            continue;
        }
        // Never wait behind a leader that has less progress toward the shared prefix than the
        // candidate already hits in the GPU cache.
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
                || !leader_pending(scheduler, leader.request, target)
                || (check_local_plan
                    && !scheduler.may_publish_checkpoint_at(leader.request, target))
                || !prefix_matches(a_tokens, c_tokens, target)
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
        fn new(
            max_active: usize,
            pages: u32,
            snapshots: u32,
            prefill_chunk_size: usize,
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
                    chat_template: Some(asset("chat.jinja", b"{% mark %}{{ messages[0].content }}")),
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
                    prepared_sequence_tokens: 4096,
                    contract,
                    identity: [37; 32],
                    model_id: "prefix-coalesce-test".into(),
                    limits: SchedulerLimits {
                        request_slots: max_active,
                        max_active,
                        max_sequence_tokens: 4096,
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
        assert_eq!(worker.scheduler.request(h).unwrap().phase, RequestPhase::Prefill);
        assert!(
            leader_pending(&worker.scheduler, h, 512),
            "Prefill before boundary must keep follower pending"
        );

        // Chunk 0..512 completes and arms anchor Snapshot at 512.
        run_one(&mut worker, GraphKind::Prefill, &mut sequence);
        assert_eq!(worker.scheduler.request(h).unwrap().phase, RequestPhase::Snapshot);
        assert!(
            leader_pending(&worker.scheduler, h, 512),
            "Snapshot at boundary 512 must keep follower pending until publication"
        );

        // Snapshot completes and publishes boundary 512 -> phase returns to Prefill at consumed=512.
        run_one(&mut worker, GraphKind::Snapshot, &mut sequence);
        assert_eq!(worker.scheduler.request(h).unwrap().phase, RequestPhase::Prefill);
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
            find_leader(&worker.active, &worker.scheduler, 64, &cand.prompt, 512, None).is_none(),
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
            find_leader(&worker.active, &worker.scheduler, 64, &cand2.prompt, 0, None).is_none(),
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
        let step_and_complete = |worker: &mut Worker<'_>, expected: GraphKind, sequence: &mut u64| {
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
        assert_eq!(worker.scheduler.request(h).unwrap().scheduled_consumed(), 512);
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
}
