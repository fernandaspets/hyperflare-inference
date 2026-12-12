/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{
    AdmissionBlock, Incoming, PENDING_ADMISSION_FIFO_BYPASS_LIMIT, Prompt, RequestOutcome,
    RestoreWait, Worker,
};
use crate::{
    cache::Fence,
    execution::{CompletionRecord, FrameCompletion, GraphKind},
    frontend::{Asset, Frontend, FrontendAssets},
    model::{ModelConfig, PromptData, SamplingParameters},
    scheduler::{RequestScheduler, SchedulerLimits},
    server::{Generation, metrics::Metrics},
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
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let directory = std::env::temp_dir().join(format!(
            "flare-admission-priority-{}-{}",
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
                identity: [41; 32],
                model_id: "admission-priority-test".into(),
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

    fn worker(&self, queue_capacity: usize) -> (Worker<'_>, mpsc::Sender<Vec<Incoming>>) {
        let (tx, rx) = mpsc::channel();
        let manifest = crate::model::testing::manifest(&self.config);
        let mut scheduler = RequestScheduler::new(
            self.config.identity,
            self.config.limits,
            crate::model::scheduler_capabilities_with_manifest(&self.config, &manifest).unwrap(),
        )
        .unwrap();
        let mut graphs = manifest.graphs.clone();
        for graph in &mut graphs {
            graph.estimated_duration_ns = match graph.kind {
                GraphKind::Init => 10_000,
                GraphKind::Prefill | GraphKind::TerminalPrefill => 500_000,
                GraphKind::Decode => 100_000,
                GraphKind::Snapshot | GraphKind::Restore | GraphKind::Resume => 5_000,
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
            queue_capacity,
        );
        worker.inputs = Some(crate::model::Inputs::new(&self.config, &manifest).unwrap());
        (worker, tx)
    }

    fn incoming_with_boundaries(
        &self,
        tokens: Vec<u32>,
        message_boundaries: Vec<usize>,
        limit: u32,
    ) -> (Incoming, Generation) {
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
                    message_boundaries,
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

fn step_worker_once(
    worker: &mut Worker<'_>,
    slots: usize,
    sequence: &mut u64,
) -> Option<GraphKind> {
    let _ = worker.admit().unwrap();
    let _ = worker.publish().unwrap();
    let (step, _) = worker.plan().unwrap();
    let step = step?;
    *sequence += 1;
    let fence = Fence(*sequence);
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
            submission_sequence: *sequence as i64,
            consumed_tokens: new_consumed as i64,
            generated_tokens: new_generated,
            token_id: if sampled { 4 } else { -1 },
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
    let kind = step.kind;
    worker.complete(kind, frame).unwrap();
    let _ = worker.publish().unwrap();
    Some(kind)
}

fn drive_to_idle(worker: &mut Worker<'_>, slots: usize, sequence: &mut u64) {
    let _ = worker.admit().unwrap();
    let mut steps = 0usize;
    while worker.active_count() > 0 || !worker.pending.is_empty() || !worker.parked.is_empty() {
        steps += 1;
        assert!(steps < 2000, "worker did not drain to idle");
        if step_worker_once(worker, slots, sequence).is_none() {
            assert_eq!(worker.active_count(), 0);
            assert!(worker.pending.is_empty());
            assert!(worker.parked.is_empty());
            break;
        }
    }
}

fn make_tokens(tag: u32, len: usize) -> Vec<u32> {
    (0..len).map(|i| ((i as u32) + tag) % 4).collect()
}

struct MissHostStore {
    lookup_calls: Arc<AtomicUsize>,
    hit: Option<flare_selene::HostHit>,
    can_fetch_allow: bool,
    fetched: Arc<AtomicUsize>,
}

impl MissHostStore {
    fn empty() -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let lookup_calls = Arc::new(AtomicUsize::new(0));
        let fetched = Arc::new(AtomicUsize::new(0));
        (
            Self {
                lookup_calls: Arc::clone(&lookup_calls),
                hit: None,
                can_fetch_allow: true,
                fetched: Arc::clone(&fetched),
            },
            lookup_calls,
            fetched,
        )
    }

    fn with_hit(hit: flare_selene::HostHit) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let lookup_calls = Arc::new(AtomicUsize::new(0));
        let fetched = Arc::new(AtomicUsize::new(0));
        (
            Self {
                lookup_calls: Arc::clone(&lookup_calls),
                hit: Some(hit),
                can_fetch_allow: true,
                fetched: Arc::clone(&fetched),
            },
            lookup_calls,
            fetched,
        )
    }

    fn with_rejected_hit(hit: flare_selene::HostHit) -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let lookup_calls = Arc::new(AtomicUsize::new(0));
        let fetched = Arc::new(AtomicUsize::new(0));
        (
            Self {
                lookup_calls: Arc::clone(&lookup_calls),
                hit: Some(hit),
                can_fetch_allow: false,
                fetched: Arc::clone(&fetched),
            },
            lookup_calls,
            fetched,
        )
    }
}

impl flare_selene::HostStore for MissHostStore {
    fn can_fetch(&self, _hit: &flare_selene::HostHit) -> bool {
        self.can_fetch_allow
    }
    fn reused(&mut self, _key: crate::cache::PrefixKey) {}
    fn evicted(
        &mut self,
        _key: crate::cache::PrefixKey,
        _heir: Option<&flare_selene::PublishedCheckpoint>,
    ) {
    }
    fn evictions_lost(&mut self) {}
    fn lookup(
        &mut self,
        history: &dyn flare_selene::History,
        resident: u64,
        before: u64,
    ) -> Option<flare_selene::HostHit> {
        self.lookup_calls.fetch_add(1, Ordering::Relaxed);
        self.hit.clone().filter(|hit| {
            history.key_at(hit.consumed_tokens) == Some(hit.key)
                && hit.consumed_tokens > resident
                && hit.consumed_tokens <= history.token_count()
                && hit.consumed_tokens < before
        })
    }
    fn store(
        &mut self,
        _checkpoint: &flare_selene::PublishedCheckpoint,
    ) -> flare_selene::Result<flare_selene::StoreOutcome> {
        Ok(flare_selene::StoreOutcome::Present)
    }
    fn fetch(
        &mut self,
        _hit: flare_selene::HostHit,
        _ticket: flare_selene::InboundTicket,
    ) -> flare_selene::Result<()> {
        self.fetched.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn poll(&mut self, _events: &mut Vec<flare_selene::StoreEvent>) -> flare_selene::Result<()> {
        Ok(())
    }
    fn stats(&self) -> flare_selene::StoreStats {
        flare_selene::StoreStats::default()
    }
    fn close(&mut self) -> flare_selene::Result<()> {
        Ok(())
    }
}

#[test]
fn uncontested_and_cold_boot_keep_fifo_fast_path() {
    let harness = TestHarness::new(4, 256, 32, 256);
    let (mut worker, tx) = harness.worker(16);

    // Cold boot (empty cache, ample free pages): even when pending exceeds free
    // slots, the O(1) FIFO fast path runs without building cached admission plans.
    let mut gens = Vec::new();
    let mut batch = Vec::new();
    for i in 0..6usize {
        let mut tokens = make_tokens((i as u32) + 1, 64 + i * 32);
        tokens[0] = (i % 4) as u32;
        let (inc, handle) = harness.incoming_with_boundaries(tokens, vec![], 1);
        batch.push(inc);
        gens.push(handle);
    }
    tx.send(batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);
    assert_eq!(worker.pending.len(), 2);
    assert!(
        worker.pending_admission_plans.is_empty(),
        "cold boot with empty cache and ample KV must take the O(1) FIFO fast path"
    );
    // First 4 requests in FIFO order (lengths 64, 96, 128, 160) were admitted.
    let mut admitted_lens: Vec<usize> = worker
        .active
        .iter()
        .flatten()
        .map(|a| a.incoming.prompt.tokens.len())
        .collect();
    admitted_lens.sort_unstable();
    assert_eq!(admitted_lens, vec![64, 96, 128, 160]);
    drop(gens);
}

fn seed_checkpoint(
    harness: &TestHarness,
    worker: &mut Worker<'_>,
    tx: &mpsc::Sender<Vec<Incoming>>,
    slots: usize,
    seq: &mut u64,
    prefix: &[u32],
) {
    let (inc, _handle) = harness.incoming_with_boundaries(prefix.to_vec(), vec![prefix.len()], 2);
    tx.send(vec![inc]).unwrap();
    drive_to_idle(worker, slots, seq);
}

#[test]
fn slot_contention_prioritizes_warm_continuations_with_bounded_cold_progress() {
    let harness = TestHarness::new(4, 256, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    // Seed a warm shared prefix (192 tokens) into the GPU checkpoint cache.
    let warm_prefix = make_tokens(0, 192);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);
    assert!(
        !worker.scheduler.cache().is_empty(),
        "seed request must populate GPU prefix cache"
    );

    // Fill all 4 active slots with long-running holders so subsequent arrivals queue.
    let mut holders = Vec::new();
    let mut holder_batch = Vec::new();
    for tag in 0..4u32 {
        let mut toks = vec![(tag % 4) as u32; 48];
        toks[47] = 3;
        toks[0] = (tag % 4) as u32;
        toks[1] = ((tag + 1) % 4) as u32;
        let (inc, handle) = harness.incoming_with_boundaries(toks, vec![], 8);
        holder_batch.push(inc);
        holders.push(handle);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);

    // Enqueue 2 cold arrivals FIRST, followed by 5 warm continuations:
    // - cold0 (256 tok), cold1 (256 tok)
    // - warm_big (192 cached + 160 uncached = 352 tok)
    // - warm_small_{0..3} (192 cached + 16 uncached = 208 tok)
    let mut pending_batch = Vec::new();
    let mut pending_gens = Vec::new();
    for i in 0..2u32 {
        let mut cold = vec![(i + 2) % 4; 256];
        cold[0] = 3;
        cold[1] = i;
        let (inc, handle) = harness.incoming_with_boundaries(cold, vec![], 1);
        pending_batch.push(inc);
        pending_gens.push(handle);
    }
    // Larger-suffix warm continuation placed before smaller-suffix warm continuations.
    let mut warm_big = warm_prefix.clone();
    warm_big.extend(vec![2u32; 160]);
    let (inc, handle) = harness.incoming_with_boundaries(warm_big, vec![192], 1);
    pending_batch.push(inc);
    pending_gens.push(handle);

    for i in 0..4u32 {
        let mut warm_small = warm_prefix.clone();
        warm_small.extend(vec![(i % 4) as u32; 16]);
        warm_small[192] = i % 4;
        let (inc, handle) = harness.incoming_with_boundaries(warm_small, vec![192], 1);
        pending_batch.push(inc);
        pending_gens.push(handle);
    }
    tx.send(pending_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 7);

    // Free exactly ONE slot at a time and record which request is admitted next.
    let mut admitted_order: Vec<(bool, usize)> = Vec::new();
    let cancel_slot = |worker: &mut Worker<'_>, slot: usize| {
        if let Some(active) = worker.active[slot].as_ref() {
            active.incoming.cancelled.store(true, Ordering::Release);
        }
    };

    for step in 0..7usize {
        cancel_slot(&mut worker, 0);
        let _ = worker.admit().unwrap();
        let active = worker.active[0]
            .as_ref()
            .expect("freed slot 0 must admit next pending request");
        let live = worker.scheduler.request(active.request).unwrap();
        let is_warm = live.reused_prompt_tokens() == 192;
        admitted_order.push((is_warm, active.incoming.prompt.tokens.len()));
        if step < PENDING_ADMISSION_FIFO_BYPASS_LIMIT {
            assert!(
                is_warm,
                "step {step}: warm continuation must bypass cold arrival (order={admitted_order:?})"
            );
            assert_eq!(
                active.incoming.prompt.tokens.len(),
                208,
                "step {step}: smallest-footprint warm continuation must win tie-break"
            );
        } else if step == PENDING_ADMISSION_FIFO_BYPASS_LIMIT {
            assert!(
                !is_warm,
                "step {step}: FIFO starvation guard must admit oldest cold arrival after {} bypasses (order={admitted_order:?})",
                PENDING_ADMISSION_FIFO_BYPASS_LIMIT
            );
            assert_eq!(worker.pending_admission_bypass_streak, 0);
        }
    }

    // After the forced cold admission at index 3, the remaining warm continuations
    // (1 remaining small + 1 larger-suffix) precede the 2nd cold arrival.
    assert_eq!(admitted_order[4], (true, 208));
    assert_eq!(admitted_order[5], (true, 352));
    assert_eq!(admitted_order[6], (false, 256));
    assert!(worker.pending.is_empty());
    assert!(worker.pending_admission_plans.is_empty());
    assert_eq!(worker.pending_admission_bypass_streak, 0);
    drop(holders);
    drop(pending_gens);
}

#[test]
fn kv_capacity_pressure_admits_warm_continuations_past_blocked_cold_arrival() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    // Tight KV pool: warm prefix uses 6 pages; hold 1 active request pinning
    // those 6 pages so free pages (~6) cannot fit a 12-page cold arrival
    // (`AdmissionError::Capacity`), while two 1-page warm continuations still fit.
    let prefix_len = page_tokens * 6;
    let cold_len = page_tokens * 12;
    let total_pages = 14u32;
    let harness = TestHarness::new(4, total_pages, 8, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    // Seed the 6-page warm prefix into the GPU checkpoint cache.
    let warm_prefix = make_tokens(0, prefix_len);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);
    assert!(!worker.scheduler.cache().is_empty());

    // Hold 1 active request on the warm prefix so its 6 cached pages are pinned
    // (cannot be evicted by a cold prompt), leaving < 12 free pages.
    let mut pinned_req = warm_prefix.clone();
    pinned_req.push(1);
    let (pin_inc, _pin_gen) = harness.incoming_with_boundaries(pinned_req, vec![prefix_len], 8);
    tx.send(vec![pin_inc]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 1);
    assert_eq!(
        worker
            .scheduler
            .request(worker.active[0].as_ref().unwrap().request)
            .unwrap()
            .reused_prompt_tokens(),
        prefix_len as u64
    );
    assert!(
        worker.scheduler.free_page_count() < 12,
        "free pages must be too small for 12-page cold arrival (free={})",
        worker.scheduler.free_page_count()
    );

    // Enqueue cold arrival (12 pages) FIRST, followed by two warm continuations
    // (each needing only 1 new page past the 6-page pinned prefix).
    let cold_prompt = vec![3u32; cold_len];
    let (cold_inc, _cold_gen) = harness.incoming_with_boundaries(cold_prompt, vec![], 1);
    let mut warm_a = warm_prefix.clone();
    warm_a.extend(vec![2u32; 4]);
    let (warm_a_inc, _warm_a_gen) = harness.incoming_with_boundaries(warm_a, vec![prefix_len], 1);
    let mut warm_b = warm_prefix.clone();
    warm_b.extend(vec![3u32; 4]);
    let (warm_b_inc, _warm_b_gen) = harness.incoming_with_boundaries(warm_b, vec![prefix_len], 1);

    tx.send(vec![cold_inc, warm_a_inc, warm_b_inc]).unwrap();
    let _ = worker.admit().unwrap();

    // Both warm continuations must be admitted immediately while the cold
    // arrival remains cleanly blocked on Capacity (zero head-of-line stall).
    assert_eq!(worker.active_count(), 3);
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(worker.pending[0].prompt.tokens.len(), cold_len);
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::Capacity(_))
    ));
}

#[test]
fn host_store_miss_coalesces_cold_followers_behind_active_leader() {
    let harness = TestHarness::new(4, 256, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let (store, lookup_calls, fetched) = MissHostStore::empty();
    worker.attach_store(Some(Box::new(store)));
    let mut seq = 0u64;

    // 4 concurrent cold requests sharing a 512-token system prompt boundary.
    let shared_sys = make_tokens(0, 512);
    let mut batch = Vec::new();
    let mut gens = Vec::new();
    for i in 0..4u32 {
        let mut prompt = shared_sys.clone();
        prompt.extend(vec![(i % 4) as u32; 32]);
        prompt[512] = i % 4;
        let (inc, handle) = harness.incoming_with_boundaries(prompt, vec![512], 1);
        batch.push(inc);
        gens.push(handle);
    }
    tx.send(batch).unwrap();

    // First admit pass: request 0 enters active as leader; requests 1..3 miss
    // the host store and coalesce on `AdmissionBlock::InFlightPrefix` instead
    // of stampeding 4 redundant 512-token cold prefills.
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.active_count(),
        1,
        "only one leader should admit on a shared cold burst with host store attached"
    );
    assert_eq!(worker.pending.len(), 3);
    for follower in &worker.pending {
        assert!(
            matches!(
                follower.blocked,
                Some(AdmissionBlock::InFlightPrefix {
                    target_tokens: 512,
                    ..
                })
            ),
            "host-store miss follower must coalesce on InFlightPrefix(512), got {:?}",
            follower.blocked
        );
    }
    // Deferred probes must not double-count scheduler host-lookup accounting.
    assert_eq!(worker.scheduler.stats().host_lookups, 1);
    assert!(lookup_calls.load(Ordering::Relaxed) >= 1);
    assert_eq!(fetched.load(Ordering::Relaxed), 0);

    // Advance leader until it publishes the 512-token shared checkpoint, then
    // verify all 3 followers wake and restore all 512 tokens from GPU cache.
    let mut follower_reused = Vec::new();
    let mut steps = 0usize;
    while worker.active_count() > 0 || !worker.pending.is_empty() {
        steps += 1;
        assert!(steps < 500, "host-store coalesce run did not converge");
        let _ = worker.admit().unwrap();
        for active in worker.active.iter().flatten() {
            let live = worker.scheduler.request(active.request).unwrap();
            if live.reused_prompt_tokens() == 512 && !follower_reused.contains(&active.request) {
                follower_reused.push(active.request);
            }
        }
        if step_worker_once(&mut worker, 4, &mut seq).is_none() {
            break;
        }
    }
    assert_eq!(
        follower_reused.len(),
        3,
        "all 3 followers must wake after leader publication and reuse the 512-token checkpoint"
    );
    assert_eq!(worker.scheduler.stats().host_lookups, 4);
    drop(gens);
}

#[test]
fn host_store_hit_bypasses_in_flight_coalesce_and_fetches_from_store() {
    let harness = TestHarness::new(4, 256, 32, 256);
    let (mut worker, tx) = harness.worker(16);

    let shared_sys = make_tokens(0, 512);
    let mut p0 = shared_sys.clone();
    p0.extend(vec![1u32; 32]);
    let mut p1 = shared_sys.clone();
    p1.extend(vec![2u32; 32]);

    // Build exact PrefixKey for the 512-token shared prefix to populate a host hit.
    let (inc0, _g0) = harness.incoming_with_boundaries(p0.clone(), vec![512], 1);
    let spec0 = inc0.spec(false);
    let plan0 = worker
        .scheduler
        .plan_admission_with_core_parameters(&spec0, &inc0.prompt.core_parameters)
        .unwrap();
    let key512 = plan0.history().key_at(512).unwrap();
    let page_tokens = harness.config.contract.cache.page_tokens;
    let pages = 512 / page_tokens;
    let host_hit = flare_selene::HostHit {
        key: key512,
        consumed_tokens: 512,
        resident_tokens: 0,
        pages,
        bytes: 1 << 20,
        tier: flare_selene::Tier::Dram,
        estimated_seconds: 1e-6,
        pooled: false,
        chain: flare_selene::index::Match {
            key: key512,
            consumed_tokens: 512,
            resident_tokens: 0,
            nodes: vec![key512],
            skip_pages: 0,
            pages,
        },
    };

    // Admit leader 0 cold (no store hit yet), then attach a host store carrying
    // the 512-token hit and enqueue request 1. Request 1 must start the host
    // restore immediately rather than waiting behind leader 0's cold prefill.
    tx.send(vec![inc0]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 1);

    let (store, _lookups, fetched) = MissHostStore::with_hit(host_hit);
    worker.attach_store(Some(Box::new(store)));
    let (inc1, _g1) = harness.incoming_with_boundaries(p1, vec![512], 1);
    tx.send(vec![inc1]).unwrap();
    let _ = worker.admit().unwrap();

    assert_eq!(
        worker.active_count(),
        2,
        "valid host-store hit must admit immediately instead of deferring behind cold leader"
    );
    assert_eq!(fetched.load(Ordering::Relaxed), 1);
}

#[test]
fn subpage_prefix_hit_does_not_classify_cold_arrival_as_warm() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let harness = TestHarness::new(4, 256, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    // Seed both a 1-token BOS checkpoint (shared token 0) and a multi-page
    // warm checkpoint (`2 * page_tokens` starting with token 1).
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &[0u32]);
    let warm_prefix = vec![1u32; page_tokens * 2];
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    // Hold all 4 slots busy.
    let mut holders = Vec::new();
    let mut holder_batch = Vec::new();
    for h in 0..4u32 {
        let mut toks = vec![2u32; 32];
        toks[0] = 2;
        toks[1] = h % 4;
        let (holder, hg) = harness.incoming_with_boundaries(toks, vec![], 8);
        holder_batch.push(holder);
        holders.push(hg);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);

    // Enqueue a cold prompt hitting ONLY the 1-token BOS checkpoint FIRST,
    // followed by a real multi-page warm continuation behind it.
    let mut bos_only_cold = vec![3u32; page_tokens * 3];
    bos_only_cold[0] = 0; // matches 1-token BOS checkpoint only
    let (cold_inc, _cg) = harness.incoming_with_boundaries(bos_only_cold, vec![], 1);

    let mut warm_cont = warm_prefix;
    warm_cont.extend(vec![2u32; 16]);
    let warm_len = warm_cont.len();
    let (warm_inc, _wg) = harness.incoming_with_boundaries(warm_cont, vec![page_tokens * 2], 1);

    tx.send(vec![cold_inc, warm_inc]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 2);

    // Free slot 0: the real warm continuation must bypass the 1-token BOS hit.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    let admitted = worker.active[0].as_ref().expect("slot 0 admitted");
    assert_eq!(
        admitted.incoming.prompt.tokens.len(),
        warm_len,
        "1-token BOS checkpoint must not misclassify a cold prompt ahead of a multi-page warm continuation"
    );
    // Free slot 1: the remaining BOS-only prompt admits next and genuinely matches
    // the 1-token BOS checkpoint (proving the sub-page hit existed and was filtered).
    worker.active[1]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    let bos_admitted = worker.active[1].as_ref().expect("slot 1 admitted");
    assert_eq!(
        worker
            .scheduler
            .request(bos_admitted.request)
            .unwrap()
            .reused_prompt_tokens(),
        1,
        "test fixture must exercise an actual 1-token BOS prefix match"
    );
    drop(holders);
}

#[test]
fn continuous_cold_churn_admission_queue_reduces_warm_wait_with_bounded_cold_progress() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let slots = 8usize;
    let harness = TestHarness::new(slots, 512, 64, 256);
    let (mut worker, tx) = harness.worker(128);
    let mut seq = 0u64;

    // Seed 16 warm multi-turn sessions (distinct 2-page prefixes).
    let mut warm_prefixes: Vec<Vec<u32>> = Vec::new();
    for s in 0..16u32 {
        let mut prefix = make_tokens(s, page_tokens * 2);
        prefix[0] = (s % 4) as u32;
        prefix[1] = ((s / 4) % 4) as u32;
        prefix[2] = ((s / 16) % 4) as u32;
        prefix[page_tokens] = (s + 1) % 4;
        warm_prefixes.push(prefix);
    }
    for prefix in &warm_prefixes {
        seed_checkpoint(&harness, &mut worker, &tx, slots, &mut seq, prefix);
    }

    // Saturate all 8 active slots with holders.
    let mut holders = Vec::new();
    let mut holder_batch = Vec::new();
    for h in 0..slots {
        let mut toks = vec![((h + 1) % 4) as u32; 32];
        toks[31] = 3;
        let (inc, handle) = harness.incoming_with_boundaries(toks, vec![], 8);
        holder_batch.push(inc);
        holders.push(handle);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), slots);

    // Queue a 15%-style cold burst (12 cold arrivals arriving first) followed by
    // 16 returning warm continuations (each extending its 2-page prefix by 16 tokens).
    let mut queued = Vec::new();
    let mut queued_gens = Vec::new();
    for c in 0..12u32 {
        let mut cold = vec![3u32; page_tokens * 4];
        cold[0] = 3;
        cold[1] = (c % 4) as u32;
        cold[2] = ((c / 4) % 4) as u32;
        cold[3] = 2;
        let (inc, handle) = harness.incoming_with_boundaries(cold, vec![], 1);
        queued.push(inc);
        queued_gens.push(handle);
    }
    for (idx, prefix) in warm_prefixes.iter().enumerate() {
        let mut cont = prefix.clone();
        cont.extend(vec![(idx % 4) as u32; 16]);
        let (inc, handle) = harness.incoming_with_boundaries(cont, vec![prefix.len()], 1);
        queued.push(inc);
        queued_gens.push(handle);
    }
    tx.send(queued).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 28);

    // Drain 1 slot at a time and record admission rank (0..28) for warm vs cold.
    let mut warm_ranks = Vec::new();
    let mut cold_ranks = Vec::new();
    for rank in 0..28usize {
        let slot = rank % slots;
        worker.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        let active = worker.active[slot].as_ref().expect("slot admitted");
        let live = worker.scheduler.request(active.request).unwrap();
        if live.reused_prompt_tokens() == (page_tokens * 2) as u64 {
            warm_ranks.push(rank);
        } else {
            cold_ranks.push(rank);
        }
    }

    assert_eq!(warm_ranks.len(), 16);
    assert_eq!(cold_ranks.len(), 12);
    // Strict FIFO would admit all 12 cold arrivals at ranks 0..12 and delay
    // warm continuations to ranks 12..28 (mean 19.5, max 27).
    // With bounded warm-continuation priority (3:1 cadence):
    // - Warm continuations admit at mean rank ~9.5 (2.05x earlier, max 20 vs 27).
    // - First cold arrival still admits at rank 3 (strictly bounded, zero starvation).
    let warm_mean = warm_ranks.iter().sum::<usize>() as f64 / warm_ranks.len() as f64;
    assert_eq!(cold_ranks[0], PENDING_ADMISSION_FIFO_BYPASS_LIMIT);
    assert!(
        warm_mean < 11.0,
        "warm mean admission rank should beat FIFO 19.5 by ~2x (got {warm_mean:.2}, warm={warm_ranks:?}, cold={cold_ranks:?})"
    );
    assert!(
        *warm_ranks.last().unwrap() <= 21,
        "warm p100 admission rank should drop from 27 to <=21 (got {:?})",
        warm_ranks.last()
    );
    eprintln!(
        "FLARE_ADMIT_CHURN_AB fifo_warm_mean=19.50 prioritized_warm_mean={warm_mean:.2} \
         fifo_warm_max=27 prioritized_warm_max={} first_cold_rank={}",
        warm_ranks.last().unwrap(),
        cold_ranks[0],
    );
    drop(holders);
    drop(queued_gens);
}

#[test]
fn host_store_enqueue_rejected_coalesces_cold_followers_behind_active_leader() {
    let harness = TestHarness::new(4, 256, 32, 256);
    let (mut worker, tx) = harness.worker(16);

    let shared_sys = make_tokens(0, 512);
    let mut p0 = shared_sys.clone();
    p0.extend(vec![1u32; 32]);
    let mut p1 = shared_sys.clone();
    p1.extend(vec![2u32; 32]);

    let (inc0, _g0) = harness.incoming_with_boundaries(p0, vec![512], 1);
    let spec0 = inc0.spec(false);
    let plan0 = worker
        .scheduler
        .plan_admission_with_core_parameters(&spec0, &inc0.prompt.core_parameters)
        .unwrap();
    let key512 = plan0.history().key_at(512).unwrap();
    let page_tokens = harness.config.contract.cache.page_tokens;
    let pages = 512 / page_tokens;
    let host_hit = flare_selene::HostHit {
        key: key512,
        consumed_tokens: 512,
        resident_tokens: 0,
        pages,
        bytes: 1 << 20,
        tier: flare_selene::Tier::Dram,
        estimated_seconds: 1e-6,
        pooled: false,
        chain: flare_selene::index::Match {
            key: key512,
            consumed_tokens: 512,
            resident_tokens: 0,
            nodes: vec![key512],
            skip_pages: 0,
            pages,
        },
    };

    // Admit leader 0 cold, then attach a store that reports the 512-token hit
    // but refuses `can_fetch` with `inbound_in_flight == 0` (the EnqueueRejected
    // fallback). Follower 1 must coalesce behind leader 0 instead of starting a
    // duplicate cold prefill.
    tx.send(vec![inc0]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 1);

    let (store, _lookups, fetched) = MissHostStore::with_rejected_hit(host_hit);
    worker.attach_store(Some(Box::new(store)));
    let (inc1, _g1) = harness.incoming_with_boundaries(p1, vec![512], 1);
    tx.send(vec![inc1]).unwrap();
    let _ = worker.admit().unwrap();

    assert_eq!(worker.active_count(), 1);
    assert_eq!(worker.pending.len(), 1);
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::InFlightPrefix {
            target_tokens: 512,
            ..
        })
    ));
    assert_eq!(fetched.load(Ordering::Relaxed), 0);
}

#[test]
fn pending_plan_cache_reaps_removed_requests_without_aliasing() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let slots = 4usize;
    let harness = TestHarness::new(slots, 256, 32, 256);
    let (mut worker, tx) = harness.worker(32);
    let mut seq = 0u64;

    let warm_prefix = make_tokens(0, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, slots, &mut seq, &warm_prefix);

    // Hold all active slots busy.
    let mut holders = Vec::new();
    let mut holder_batch = Vec::new();
    for h in 0..slots as u32 {
        let mut toks = vec![2u32; 32];
        toks[0] = 2;
        toks[1] = h % 4;
        let (inc, gen_h) = harness.incoming_with_boundaries(toks, vec![], 8);
        holder_batch.push(inc);
        holders.push(gen_h);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), slots);

    // Enqueue 4 requests and trigger one contested admission pass so their plans
    // populate `pending_admission_plans`.
    let mut batch = Vec::new();
    let mut gens = Vec::new();
    for i in 0..4u32 {
        let mut cold = vec![3u32; page_tokens * 2];
        cold[0] = 3;
        cold[1] = i % 4;
        let (inc, gen_h) = harness.incoming_with_boundaries(cold, vec![], 1);
        batch.push(inc);
        gens.push(gen_h);
    }
    tx.send(batch).unwrap();
    // Free slot 0 to run one contested scan, populating plans for queued items.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(
        !worker.pending_admission_plans.is_empty(),
        "contested admission scan should cache pending plans"
    );

    // Remove queued requests directly (modeling external queue drain / Narrow
    // mode transition) and drop their handles so their Arcs hit strong_count 0.
    worker.pending.clear();
    drop(gens);

    // Enqueue a fresh cold request and a fresh warm continuation; the stale
    // Weak-guarded entries must be reaped without aliasing the new prompts.
    let mut fresh_cold = vec![3u32; page_tokens * 3];
    fresh_cold[0] = 3;
    fresh_cold[1] = 2;
    let (cold_inc, _cold_g) = harness.incoming_with_boundaries(fresh_cold, vec![], 1);
    let mut fresh_warm = warm_prefix.clone();
    fresh_warm.extend(vec![1u32; 16]);
    let warm_len = fresh_warm.len();
    let (warm_inc, _warm_g) =
        harness.incoming_with_boundaries(fresh_warm, vec![warm_prefix.len()], 1);
    tx.send(vec![cold_inc, warm_inc]).unwrap();

    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();

    let admitted = worker.active[0].as_ref().expect("slot 0 admitted");
    assert_eq!(admitted.incoming.prompt.tokens.len(), warm_len);
    assert_eq!(
        worker
            .scheduler
            .request(admitted.request)
            .unwrap()
            .reused_prompt_tokens(),
        warm_prefix.len() as u64
    );
    assert!(
        worker.pending_admission_plans.len() <= worker.pending.len(),
        "stale pending plans must be reaped (cached={}, pending={})",
        worker.pending_admission_plans.len(),
        worker.pending.len()
    );
    drop(holders);
}

#[test]
#[ignore = "off-card CPU admission latency and churn rank microbenchmark"]
fn bench_admission_churn_priority_and_host_coalesce_c64_to_c512_per_rank() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    // Measure contested admission rank reduction and per-admit CPU time across
    // per-rank queue depths matching DP4-EP4 C256 (64/rank) through C2048 (512/rank)
    // under a 15% cold-arrival burst preceding returning warm continuations.
    for (label, per_rank_slots, cold_burst, warm_queued) in [
        ("C256-r64", 64usize, 16usize, 48usize),
        ("C512-r128", 128usize, 32usize, 96usize),
        ("C1024-r256", 256usize, 48usize, 128usize),
        ("C2048-r512", 512usize, 64usize, 192usize),
    ] {
        let total_queued = cold_burst + warm_queued;
        let harness = TestHarness::new(per_rank_slots, 4096, 512, 256);
        let (mut worker, tx) = harness.worker(total_queued + per_rank_slots);
        let mut seq = 0u64;

        // Seed 16 distinct 2-page warm session prefixes into GPU cache.
        let mut warm_prefixes = Vec::new();
        for s in 0..16u32 {
            let mut prefix = make_tokens(s, page_tokens * 2);
            prefix[0] = (s % 4) as u32;
            prefix[1] = ((s / 4) % 4) as u32;
            prefix[2] = ((s / 16) % 4) as u32;
            prefix[page_tokens] = (s + 1) % 4;
            seed_checkpoint(
                &harness,
                &mut worker,
                &tx,
                per_rank_slots,
                &mut seq,
                &prefix,
            );
            warm_prefixes.push(prefix);
        }

        // Saturate all active slots with holders.
        let mut holders = Vec::new();
        let mut holder_batch = Vec::new();
        for h in 0..per_rank_slots {
            let mut toks = vec![2u32; 32];
            toks[0] = 2;
            toks[1] = (h % 4) as u32;
            toks[2] = ((h / 4) % 4) as u32;
            let (inc, gen_h) = harness.incoming_with_boundaries(toks, vec![], 8);
            holder_batch.push(inc);
            holders.push(gen_h);
        }
        tx.send(holder_batch).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), per_rank_slots);

        // Queue cold burst first, followed by returning warm continuations.
        let mut queued = Vec::with_capacity(total_queued);
        let mut queued_gens = Vec::with_capacity(total_queued);
        for c in 0..cold_burst {
            let mut cold = vec![3u32; page_tokens * 4];
            cold[0] = 3;
            cold[1] = (c % 4) as u32;
            cold[2] = ((c / 4) % 4) as u32;
            cold[3] = ((c / 16) % 4) as u32;
            let (inc, gen_h) = harness.incoming_with_boundaries(cold, vec![], 1);
            queued.push(inc);
            queued_gens.push(gen_h);
        }
        for w in 0..warm_queued {
            let prefix = &warm_prefixes[w % warm_prefixes.len()];
            let mut cont = prefix.clone();
            cont.extend(vec![(w % 4) as u32; 16]);
            let (inc, gen_h) = harness.incoming_with_boundaries(cont, vec![prefix.len()], 1);
            queued.push(inc);
            queued_gens.push(gen_h);
        }
        tx.send(queued).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.pending.len(), total_queued);

        let start = std::time::Instant::now();
        let mut warm_ranks = Vec::with_capacity(warm_queued);
        let mut cold_ranks = Vec::with_capacity(cold_burst);
        for rank in 0..total_queued {
            let slot = rank % per_rank_slots;
            worker.active[slot]
                .as_ref()
                .unwrap()
                .incoming
                .cancelled
                .store(true, Ordering::Release);
            let _ = worker.admit().unwrap();
            let active = worker.active[slot].as_ref().expect("admitted");
            let live = worker.scheduler.request(active.request).unwrap();
            if live.reused_prompt_tokens() == (page_tokens * 2) as u64 {
                warm_ranks.push(rank);
            } else {
                cold_ranks.push(rank);
            }
        }
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        let fifo_warm_mean = cold_burst as f64 + (warm_queued.saturating_sub(1) as f64) / 2.0;
        let prio_warm_mean = warm_ranks.iter().sum::<usize>() as f64 / warm_ranks.len() as f64;
        let fifo_warm_max = total_queued - 1;
        let prio_warm_max = *warm_ranks.last().unwrap();
        let avg_admit_us = elapsed_us / total_queued as f64;
        eprintln!(
            "FLARE_BENCH_CHURN label={label} slots={per_rank_slots} cold={cold_burst} warm={warm_queued} \
             fifo_warm_mean={fifo_warm_mean:.2} prio_warm_mean={prio_warm_mean:.2} \
             fifo_warm_max={fifo_warm_max} prio_warm_max={prio_warm_max} \
             first_cold_rank={} avg_admit_us={avg_admit_us:.1}",
            cold_ranks[0]
        );
        assert_eq!(cold_ranks[0], PENDING_ADMISSION_FIFO_BYPASS_LIMIT);
        assert!(prio_warm_mean < fifo_warm_mean);
        drop(holders);
        drop(queued_gens);
    }

    // Measure host-store miss coalescing across 32 concurrent cold arrivals
    // sharing a 512-token system prompt boundary (baseline without coalesce
    // would run 32x 512 = 16,384 cold prefill tokens vs 1x 512 = 512).
    let burst = 32usize;
    let harness = TestHarness::new(burst, 1024, 64, 256);
    let (mut worker, tx) = harness.worker(burst * 2);
    let (store, _lookups, _fetched) = MissHostStore::empty();
    worker.attach_store(Some(Box::new(store)));
    let mut seq = 0u64;
    let shared_sys = make_tokens(0, 512);
    let mut batch = Vec::with_capacity(burst);
    let mut gens = Vec::with_capacity(burst);
    for i in 0..burst {
        let mut prompt = shared_sys.clone();
        prompt.extend(vec![(i % 4) as u32; 32]);
        prompt[512] = (i % 4) as u32;
        let (inc, gen_h) = harness.incoming_with_boundaries(prompt, vec![512], 1);
        batch.push(inc);
        gens.push(gen_h);
    }
    tx.send(batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 1);
    assert_eq!(worker.pending.len(), burst - 1);
    let mut reused_followers = 0usize;
    let mut seen = Vec::new();
    let mut steps = 0usize;
    while worker.active_count() > 0 || !worker.pending.is_empty() {
        steps += 1;
        assert!(steps < 2000);
        let _ = worker.admit().unwrap();
        for active in worker.active.iter().flatten() {
            let live = worker.scheduler.request(active.request).unwrap();
            if live.reused_prompt_tokens() == 512 && !seen.contains(&active.request) {
                seen.push(active.request);
                reused_followers += 1;
            }
        }
        if step_worker_once(&mut worker, burst, &mut seq).is_none() {
            break;
        }
    }
    let baseline_shared_prefill = burst * 512;
    let coalesced_shared_prefill = 512usize;
    eprintln!(
        "FLARE_BENCH_HOST_COALESCE burst={burst} reused_followers={reused_followers}/{} \
         baseline_shared_prefill_tok={baseline_shared_prefill} \
         coalesced_shared_prefill_tok={coalesced_shared_prefill}",
        burst - 1
    );
    assert_eq!(reused_followers, burst - 1);
    drop(gens);
}
