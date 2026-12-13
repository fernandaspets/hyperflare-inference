/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{
    AdmissionBlock, Incoming, PENDING_ADMISSION_FIFO_BYPASS_LIMIT,
    PENDING_ADMISSION_INVALID_PROBE_LIMIT, PENDING_ADMISSION_SCAN_WINDOW, Prompt, RequestOutcome,
    RestoreWait, Worker, is_permanent_plan_rejection,
};
use crate::{
    AdmissionError, Error,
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
    reused_calls: Arc<AtomicUsize>,
}

impl MissHostStore {
    fn empty() -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let (store, lookups, fetched, _) = Self::empty_with_reused();
        (store, lookups, fetched)
    }

    fn empty_with_reused() -> (Self, Arc<AtomicUsize>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let lookup_calls = Arc::new(AtomicUsize::new(0));
        let fetched = Arc::new(AtomicUsize::new(0));
        let reused_calls = Arc::new(AtomicUsize::new(0));
        (
            Self {
                lookup_calls: Arc::clone(&lookup_calls),
                hit: None,
                can_fetch_allow: true,
                fetched: Arc::clone(&fetched),
                reused_calls: Arc::clone(&reused_calls),
            },
            lookup_calls,
            fetched,
            reused_calls,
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
                reused_calls: Arc::new(AtomicUsize::new(0)),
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
                reused_calls: Arc::new(AtomicUsize::new(0)),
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
    fn reused(&mut self, _key: crate::cache::PrefixKey) {
        self.reused_calls.fetch_add(1, Ordering::Relaxed);
    }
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
fn contested_scan_preserves_fifo_error_surfacing_order() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    // Fill all 4 slots with holders.
    let mut holder_batch = Vec::new();
    let mut holders = Vec::new();
    for h in 0..4u32 {
        let (inc, gen_h) = harness.incoming_with_boundaries(make_tokens(h + 1, 32), vec![], 8);
        holder_batch.push(inc);
        holders.push(gen_h);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);

    // Queue: [valid_cold, unsupported_logprobs, invalid_max_new_0, valid_warm].
    let mut cold = vec![3u32; page_tokens * 3];
    cold[0] = 3;
    cold[1] = 2;
    let cold_len = cold.len();
    let (cold_inc, mut cold_gen) = harness.incoming_with_boundaries(cold, vec![], 1);

    let (mut lp_inc, mut lp_gen) = harness.incoming_with_boundaries(make_tokens(0, 64), vec![], 1);
    lp_inc.prompt.logprobs = true;

    let (inv_inc, mut inv_gen) = harness.incoming_with_boundaries(make_tokens(1, 64), vec![], 0);

    let mut warm = warm_prefix.clone();
    warm.extend(vec![1u32; 16]);
    let warm_len = warm.len();
    let (warm_inc, mut warm_gen) =
        harness.incoming_with_boundaries(warm, vec![warm_prefix.len()], 1);

    tx.send(vec![cold_inc, lp_inc, inv_inc, warm_inc]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 4);

    // Open slot 0: valid warm continuation is prioritized, and neither later
    // invalid request is rejected ahead of the older valid cold request.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .prompt
            .tokens
            .len(),
        warm_len
    );
    assert!(warm_gen.admission.try_recv().is_ok());
    assert!(
        lp_gen.admission.try_recv().is_err(),
        "later logprobs-error request must not reject ahead of older valid cold request"
    );
    assert!(
        inv_gen.admission.try_recv().is_err(),
        "later invalid request must not reject ahead of older valid cold request"
    );
    assert_eq!(worker.pending.len(), 3);

    // Open slot 1: older valid cold request admits before the invalid entries.
    worker.active[1]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.active[1]
            .as_ref()
            .unwrap()
            .incoming
            .prompt
            .tokens
            .len(),
        cold_len
    );
    assert!(cold_gen.admission.try_recv().is_ok());
    assert!(lp_gen.admission.try_recv().is_err());
    assert!(inv_gen.admission.try_recv().is_err());
    assert_eq!(worker.pending.len(), 2);

    // Open slot 0 again: now unsupported_logprobs is first_eligible=0, followed
    // immediately by invalid_max_new_0; both reject in arrival order without
    // consuming the freed slot.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(lp_gen.admission.try_recv().unwrap().is_err());
    assert!(inv_gen.admission.try_recv().unwrap().is_err());
    assert!(worker.pending.is_empty());
    assert!(worker.active[0].is_none());

    // Case B: when an invalid request is already at first_eligible=0 ahead of a
    // valid warm request, it rejects immediately in FIFO order and the valid
    // warm request admits in the same pass.
    let (h4, _g4) = harness.incoming_with_boundaries(make_tokens(2, 32), vec![], 8);
    tx.send(vec![h4]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);

    let (mut head_lp, mut head_lp_gen) =
        harness.incoming_with_boundaries(make_tokens(0, 64), vec![], 1);
    head_lp.prompt.logprobs = true;
    let mut warm2 = warm_prefix.clone();
    warm2.extend(vec![2u32; 16]);
    let (warm2_inc, mut warm2_gen) =
        harness.incoming_with_boundaries(warm2, vec![warm_prefix.len()], 1);
    tx.send(vec![head_lp, warm2_inc]).unwrap();
    let _ = worker.admit().unwrap();

    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(head_lp_gen.admission.try_recv().unwrap().is_err());
    assert!(warm2_gen.admission.try_recv().unwrap().is_ok());
    assert!(worker.pending.is_empty());
    drop(holders);
}

#[test]
fn drop_shadow_replica_slots_reaps_cached_pending_plans_promptly() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    let mut holder_batch = Vec::new();
    let mut holders = Vec::new();
    for h in 0..4u32 {
        let (inc, gen_h) = harness.incoming_with_boundaries(make_tokens(h + 1, 32), vec![], 8);
        holder_batch.push(inc);
        holders.push(gen_h);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();

    let (mut shadow_a, _gsa) =
        harness.incoming_with_boundaries(make_tokens(0, page_tokens * 2), vec![], 1);
    shadow_a.shadow_replica = true;
    let (mut shadow_b, _gsb) =
        harness.incoming_with_boundaries(make_tokens(3, page_tokens * 2), vec![], 1);
    shadow_b.shadow_replica = true;
    let (owned_cold, _goc) =
        harness.incoming_with_boundaries(make_tokens(2, page_tokens * 2), vec![], 1);
    let mut warm = warm_prefix.clone();
    warm.extend(vec![1u32; 16]);
    let (owned_warm, _gow) = harness.incoming_with_boundaries(warm, vec![warm_prefix.len()], 1);

    tx.send(vec![shadow_a, shadow_b, owned_cold, owned_warm])
        .unwrap();
    let _ = worker.admit().unwrap();

    // Open one slot so contested scan populates cached plans for all queued entries,
    // admits owned_warm, and leaves [shadow_a, shadow_b, owned_cold] cached.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), 3);
    assert_eq!(worker.pending_admission_plans.len(), 3);

    // Narrow -> Wide shadow strip immediately drops shadow_a and shadow_b plans.
    worker.drop_shadow_replica_slots().unwrap();
    assert_eq!(worker.pending.len(), 1);
    assert_eq!(
        worker.pending_admission_plans.len(),
        1,
        "dropped shadow replicas must be reaped from pending_admission_plans immediately"
    );

    // Modeling dp_ep_runtime's Narrow -> Wide drain (`worker.pending.drain(..)`)
    // followed immediately by `drop_shadow_replica_slots()`.
    let _drained: Vec<_> = worker.pending.drain(..).collect();
    worker.drop_shadow_replica_slots().unwrap();
    assert!(worker.pending_admission_plans.is_empty());
    assert_eq!(worker.pending_admission_bypass_streak, 0);
    drop(holders);
}

#[test]
fn admission_plan_epoch_reuses_fresh_plans_and_invalidates_on_cache_change() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    // Fill slots with holders.
    let mut holder_batch = Vec::new();
    let mut holders = Vec::new();
    for h in 0..4u32 {
        let (inc, gen_h) = harness.incoming_with_boundaries(make_tokens(h + 1, 32), vec![], 8);
        holder_batch.push(inc);
        holders.push(gen_h);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();

    // Queue 2 cold prompts (one of which will later match a newly published prefix)
    // plus 2 warm continuations.
    let mut cold_stay = vec![3u32; page_tokens * 3];
    cold_stay[0] = 3;
    cold_stay[1] = 2;
    let mut cold_becomes_warm_prefix = vec![0u32; page_tokens * 2];
    cold_becomes_warm_prefix[0] = 0;
    cold_becomes_warm_prefix[1] = 3;
    cold_becomes_warm_prefix[page_tokens] = 2;
    let mut cold_becomes_warm = cold_becomes_warm_prefix.clone();
    cold_becomes_warm.extend(vec![1u32; 16]);
    let cbw_len = cold_becomes_warm.len();

    let (c0, _gc0) = harness.incoming_with_boundaries(cold_stay, vec![], 1);
    let (c1, _gc1) = harness.incoming_with_boundaries(
        cold_becomes_warm,
        vec![cold_becomes_warm_prefix.len()],
        1,
    );
    let mut w0_toks = warm_prefix.clone();
    w0_toks.extend(vec![1u32; 16]);
    let mut w1_toks = warm_prefix.clone();
    w1_toks.extend(vec![2u32; 16]);
    let (w0, _gw0) = harness.incoming_with_boundaries(w0_toks, vec![warm_prefix.len()], 1);
    let (w1, _gw1) = harness.incoming_with_boundaries(w1_toks, vec![warm_prefix.len()], 1);
    tx.send(vec![c0, c1, w0, w1]).unwrap();
    let _ = worker.admit().unwrap();

    // First contested admission populates cached plans stamped with `ready_generation`.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    let gen_after_first = worker.scheduler.cache().ready_generation();
    assert_eq!(worker.pending.len(), 3);
    assert_eq!(worker.pending_admission_plans.len(), 3);
    assert!(
        worker
            .pending_admission_plans
            .values()
            .all(|entry| entry.refreshed_generation == gen_after_first)
    );

    // Second contested admission with an eviction-free cancellation (no
    // publication or checkpoint eviction) must preserve `ready_generation`
    // and reuse cached plans without redundant refreshes.
    worker.active[1]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.scheduler.cache().ready_generation(),
        gen_after_first,
        "eviction-free cancel+admit must preserve cache ready_generation"
    );
    assert_eq!(worker.pending.len(), 2);

    // Keep `[c0, c1]` and their stale cached plans (resident_tokens == 0,
    // refreshed_generation == gen_after_first) in `worker.pending` while
    // seeding a new checkpoint matching `cold_becomes_warm_prefix` on slot 0.
    for inc in &mut worker.pending {
        inc.blocked = Some(AdmissionBlock::StoreInbound);
    }
    for slot in 0..4 {
        worker.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .store(true, Ordering::Release);
    }
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending_admission_plans.len(), 2);
    let (seed_inc, _gseed) = harness.incoming_with_boundaries(
        cold_becomes_warm_prefix.clone(),
        vec![cold_becomes_warm_prefix.len()],
        1,
    );
    tx.send(vec![seed_inc]).unwrap();
    let _ = worker.admit().unwrap();
    let mut seed_steps = 0usize;
    while worker.active_count() > 0 {
        seed_steps += 1;
        assert!(seed_steps < 500);
        if step_worker_once(&mut worker, 4, &mut seq).is_none() {
            break;
        }
    }
    assert_eq!(worker.pending_admission_plans.len(), 2);
    let mut refill_batch = Vec::new();
    let mut refill_holders = Vec::new();
    for h in 0..4u32 {
        let (inc, gen_h) = harness.incoming_with_boundaries(make_tokens(h + 1, 32), vec![], 8);
        refill_batch.push(inc);
        refill_holders.push(gen_h);
    }
    tx.send(refill_batch).unwrap();
    let _ = worker.admit().unwrap();
    for inc in &mut worker.pending {
        inc.blocked = None;
    }
    // Cached stale plan for `c1` (from `gen_after_first`, 0 resident) must
    // refresh after the new checkpoint publication and win over `c0`.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert_ne!(worker.scheduler.cache().ready_generation(), gen_after_first);
    let admitted = worker.active[0].as_ref().expect("slot 0 admitted");
    assert_eq!(admitted.incoming.prompt.tokens.len(), cbw_len);
    assert_eq!(
        worker
            .scheduler
            .request(admitted.request)
            .unwrap()
            .reused_prompt_tokens(),
        cold_becomes_warm_prefix.len() as u64
    );
    drop(holders);
    drop(refill_holders);
}

#[test]
fn evicting_cancel_bumps_ready_generation_and_refreshes_cached_pending_plan() {
    use crate::scheduler::RequestPhase;
    use crate::server::GenerationEvent;

    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    // Pool has 11 pages: 2 pages for `warm_prefix`, 2 pages each for two
    // growable decoders (`dec0`, `dec1`), 4 pages for a large filler, and 1
    // page for a small exact-hit holder (`warm_exact`) so cancelling the 1-page
    // holder gives 1 page to `dec0` and forces `refill_reservations` to evict
    // `warm_prefix` for `dec1` inside `Scheduler::cancel`.
    let harness = TestHarness::new(4, 11, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    // 1. Seed a 2-page ready checkpoint `warm_prefix`.
    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);
    let initial_published = worker.scheduler.cache().stats().published_checkpoints;
    assert!(initial_published >= 1);

    // 2. Admit two growable decoders (`dec0`, `dec1`, 1-page prompts -> 2 pages
    //    reserved each) and step until both enter `Decode`.
    let (dec0, _gdec0) = harness.incoming_with_boundaries(make_tokens(2, page_tokens), vec![], 128);
    let (dec1, _gdec1) = harness.incoming_with_boundaries(make_tokens(3, page_tokens), vec![], 128);
    tx.send(vec![dec0, dec1]).unwrap();
    let _ = worker.admit().unwrap();
    let mut prep_steps = 0usize;
    loop {
        prep_steps += 1;
        assert!(prep_steps < 64, "dec0 and dec1 must reach Decode");
        let h0 = worker.active[0].as_ref().unwrap().request;
        let h1 = worker.active[1].as_ref().unwrap().request;
        if worker.scheduler.request(h0).unwrap().phase == RequestPhase::Decode
            && worker.scheduler.request(h1).unwrap().phase == RequestPhase::Decode
        {
            break;
        }
        assert!(step_worker_once(&mut worker, 4, &mut seq).is_some());
    }
    // Fill slots 2 and 3 to leave `free_pages == 0` while `warm_prefix` stays
    // resident.
    let free_after_decode = worker.scheduler.free_page_count();
    assert!(
        free_after_decode >= 3,
        "expected >= 3 free pages after dec0/dec1 reach Decode, got {free_after_decode}"
    );
    let filler_prompt_pages = free_after_decode - 2; // +1 growable leaves 1 page for slot 3
    let (filler2, _gf2) = harness.incoming_with_boundaries(
        make_tokens(0, page_tokens * filler_prompt_pages),
        vec![],
        16,
    );
    // Slot 3 holder: exact hit on `warm_prefix` -> reserves only 1 output page
    // (`free_pages` drops to 0).
    let (holder3, _gh3) =
        harness.incoming_with_boundaries(warm_prefix.clone(), vec![warm_prefix.len()], 128);
    tx.send(vec![filler2, holder3]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);
    assert_eq!(worker.scheduler.free_page_count(), 0);

    // 3. Queue `[cold, warm_target, warm_exact]` and cancel slot 3 (`holder3`)
    //    so a REAL contested scan runs: `warm_target` (2 uncached pages on
    //    `warm_prefix`) is planned and cached in `worker.pending_admission_plans`
    //    pointing at `warm_prefix`'s `CheckpointId`, while `warm_exact` (0
    //    uncached pages, 1 output page) wins slot 3 and keeps `free_pages == 0`.
    let mut cold_toks = vec![0u32; page_tokens * 2];
    cold_toks[0] = 3;
    cold_toks[1] = 2;
    let (cold, _gc) = harness.incoming_with_boundaries(cold_toks, vec![], 1);
    let mut warm_toks = warm_prefix.clone();
    warm_toks.extend(vec![2u32; page_tokens + 4]);
    let (warm_target, mut warm_gen) =
        harness.incoming_with_boundaries(warm_toks, vec![warm_prefix.len()], 1);
    let warm_key = Worker::pending_plan_key(&warm_target);
    let (warm_exact, _gwe) =
        harness.incoming_with_boundaries(warm_prefix.clone(), vec![warm_prefix.len()], 128);
    tx.send(vec![cold, warm_target, warm_exact]).unwrap();

    worker.active[3]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    let pre_cancel_gen = worker.scheduler.cache().ready_generation();
    let cached_warm = worker
        .pending_admission_plans
        .get(&warm_key)
        .expect("contested scan must cache warm_target's AdmissionPlan");
    assert!(
        cached_warm.plan.has_prefix_hit(),
        "warm_target's cached plan must point at ready warm_prefix checkpoint"
    );
    let cached_ckpt_id = worker
        .scheduler
        .cache()
        .lookup(cached_warm.plan.history())
        .unwrap()
        .checkpoint
        .expect("warm_prefix checkpoint id");
    assert_eq!(cached_warm.refreshed_generation, pre_cancel_gen);
    assert_eq!(worker.scheduler.free_page_count(), 0);

    // 4. Advance `dec0` and `dec1` by one page of decode tokens so BOTH have
    //    `want >= 1` while `warm_prefix` is still pinned by `warm_exact` on slot 3
    //    (cannot be evicted yet).
    let mut advance_steps = 0usize;
    loop {
        advance_steps += 1;
        assert!(advance_steps < 64, "dec0 and dec1 must starve for a page");
        let h0 = worker.active[0].as_ref().unwrap().request;
        let h1 = worker.active[1].as_ref().unwrap().request;
        let r0 = worker.scheduler.request(h0).unwrap();
        let r1 = worker.scheduler.request(h1).unwrap();
        let ahead = 1 + page_tokens as u64;
        let w0 = (r0.scheduled_consumed() + ahead)
            .div_ceil(page_tokens as u64)
            .saturating_sub(r0.pages().count() as u64);
        let w1 = (r1.scheduled_consumed() + ahead)
            .div_ceil(page_tokens as u64)
            .saturating_sub(r1.pages().count() as u64);
        if w0 >= 1 && w1 >= 1 {
            break;
        }
        if step_worker_once(&mut worker, 4, &mut seq).is_none() {
            break;
        }
    }
    assert!(
        worker.scheduler.cache().checkpoint(cached_ckpt_id).is_ok(),
        "cached checkpoint must still be resident while pinned by warm_exact"
    );

    // 5. Cancel `warm_exact` on slot 3 (releases pin on `warm_prefix` + frees 1
    //    page): `Scheduler::cancel -> refill_reservations` gives that 1 page to
    //    `dec0`, then calls `evict_for_pressure_cached` for `dec1`, evicting
    //    `cached_ckpt_id` INSIDE `cancel` and bumping `cache().ready_generation()`.
    let gen_before_evicting_cancel = worker.scheduler.cache().ready_generation();
    worker.active[3]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(
        worker.scheduler.cache().checkpoint(cached_ckpt_id).is_err(),
        "Scheduler::cancel -> refill_reservations must have evicted warm_target's cached checkpoint"
    );
    assert_ne!(
        worker.scheduler.cache().ready_generation(),
        gen_before_evicting_cancel,
        "evicting cancel must bump PrefixCheckpointCache::ready_generation"
    );

    // 6. Free slots 0 and 2 so `warm_target` (which needs 5 pages cold) has
    //    enough pages to admit: its cached plan MUST refresh to `Lookup::default()`
    //    instead of calling `cache.pin` on the retired checkpoint and rejecting.
    for slot in [0usize, 2] {
        if let Some(active) = worker.active[slot].as_ref() {
            active.incoming.cancelled.store(true, Ordering::Release);
        }
    }
    let mut admitted_cleanly = false;
    for _ in 0..32 {
        let _ = worker.admit().unwrap();
        if let Ok(event) = warm_gen.events.try_recv() {
            assert!(
                !matches!(event, GenerationEvent::Error(_)),
                "warm_target must refresh stale plan after evicting cancel instead of rejecting: {event:?}"
            );
            admitted_cleanly = true;
            break;
        }
        if let Some(active) = worker
            .active
            .iter()
            .flatten()
            .find(|a| Worker::pending_plan_key(&a.incoming) == warm_key)
        {
            assert_eq!(
                worker
                    .scheduler
                    .request(active.request)
                    .unwrap()
                    .reused_prompt_tokens(),
                0,
                "warm_target must admit cold after its cached checkpoint was evicted"
            );
            admitted_cleanly = true;
            break;
        }
        if step_worker_once(&mut worker, 4, &mut seq).is_none() {
            break;
        }
    }
    assert!(
        admitted_cleanly,
        "warm_target must admit cleanly after evicting cancel"
    );
}

#[test]
fn exact_prefix_hit_exits_contested_scan_early() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let mut seq = 0u64;

    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    let mut holder_batch = Vec::new();
    let mut holders = Vec::new();
    for h in 0..4u32 {
        let (inc, gen_h) = harness.incoming_with_boundaries(make_tokens(h + 1, 32), vec![], 8);
        holder_batch.push(inc);
        holders.push(gen_h);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();

    // Queue: [cold_0, exact_hit(warm_prefix), cold_1, cold_2, cold_3].
    let (c0, _gc0) = harness.incoming_with_boundaries(make_tokens(3, page_tokens * 3), vec![], 1);
    let (exact, _ge) =
        harness.incoming_with_boundaries(warm_prefix.clone(), vec![warm_prefix.len()], 1);
    let (c1, _gc1) = harness.incoming_with_boundaries(make_tokens(0, page_tokens * 3), vec![], 1);
    let (c2, _gc2) = harness.incoming_with_boundaries(make_tokens(2, page_tokens * 3), vec![], 1);
    let (c3, _gc3) = harness.incoming_with_boundaries(make_tokens(1, page_tokens * 3), vec![], 1);
    tx.send(vec![c0, exact, c1, c2, c3]).unwrap();
    let _ = worker.admit().unwrap();

    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();

    let admitted = worker.active[0].as_ref().expect("slot 0 admitted");
    assert_eq!(
        worker
            .scheduler
            .request(admitted.request)
            .unwrap()
            .reused_prompt_tokens(),
        warm_prefix.len() as u64
    );
    // Only `c0` (before `exact`) should have been planned; `c1..c3` after the
    // exact hit must be skipped by the early exit.
    assert_eq!(
        worker.pending_admission_plans.len(),
        1,
        "exact prefix hit must exit contested scan before planning trailing cold entries"
    );
    drop(holders);
}

#[test]
fn coalesced_host_store_follower_notifies_reused_on_full_gpu_hit_admission() {
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(16);
    let (store, _lookups, _fetched, reused_calls) = MissHostStore::empty_with_reused();
    worker.attach_store(Some(Box::new(store)));
    let mut seq = 0u64;

    let shared_prompt = make_tokens(0, 512);
    let (leader, _gl) =
        harness.incoming_with_boundaries(shared_prompt.clone(), vec![shared_prompt.len()], 1);
    let (follower, _gf) =
        harness.incoming_with_boundaries(shared_prompt.clone(), vec![shared_prompt.len()], 1);

    tx.send(vec![leader, follower]).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 1);
    assert_eq!(worker.pending.len(), 1);
    assert!(matches!(
        worker.pending[0].blocked,
        Some(AdmissionBlock::InFlightPrefix { .. })
    ));
    assert_eq!(
        reused_calls.load(Ordering::Relaxed),
        0,
        "deferred follower must not notify store.reused before admission"
    );
    assert_eq!(
        worker.pending_admission_plans.len(),
        1,
        "zero-clone owned_plan handoff should preserve deferred follower's plan"
    );

    let mut follower_reused_full = false;
    let mut steps = 0usize;
    while worker.active_count() > 0 || !worker.pending.is_empty() {
        steps += 1;
        assert!(steps < 500);
        let _ = worker.admit().unwrap();
        for active in worker.active.iter().flatten() {
            let live = worker.scheduler.request(active.request).unwrap();
            if live.reused_prompt_tokens() == shared_prompt.len() as u64 {
                follower_reused_full = true;
            }
        }
        if step_worker_once(&mut worker, 4, &mut seq).is_none() {
            break;
        }
    }
    assert!(follower_reused_full);
    assert_eq!(
        reused_calls.load(Ordering::Relaxed),
        1,
        "coalesced follower admitting on a full GPU prefix hit must call store.reused once"
    );
}

#[test]
fn capacity_retry_preserves_cached_plan_without_host_store_and_with_host_store() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;

    for with_store in [false, true] {
        // 4 slots, 8 pages total: 1 active holder consumes 5 pages (3 free),
        // so a pending 5-page request hits `AdmissionError::Capacity` inside
        // `admit_planned_or_return` and must retain its cached `AdmissionPlan`.
        let harness = TestHarness::new(4, 8, 8, 256);
        let (mut worker, tx) = harness.worker(16);
        if with_store {
            let (store, _lookups, _fetched) = MissHostStore::empty();
            worker.attach_store(Some(Box::new(store)));
        }

        let (holder, _gh) =
            harness.incoming_with_boundaries(make_tokens(0, page_tokens * 4), vec![], 16);
        tx.send(vec![holder]).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);

        let (blocked_req, _gb) =
            harness.incoming_with_boundaries(make_tokens(1, page_tokens * 4), vec![], 16);
        let blocked_key = Worker::pending_plan_key(&blocked_req);
        tx.send(vec![blocked_req]).unwrap();
        let _ = worker.admit().unwrap();

        assert_eq!(worker.pending.len(), 1);
        assert!(
            matches!(worker.pending[0].blocked, Some(AdmissionBlock::Capacity(_))),
            "request must be capacity-blocked (with_store={with_store})"
        );
        assert!(
            worker.pending_admission_plans.contains_key(&blocked_key),
            "Capacity failure must preserve cached AdmissionPlan without re-hashing (with_store={with_store})"
        );

        // Free the holder and verify the blocked request admits cleanly using its cached plan.
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        assert_eq!(worker.pending.len(), 0);
        assert_eq!(worker.active_count(), 1);
        assert!(worker.pending_admission_plans.is_empty());
    }

    // Host-store inbound-hit `Capacity` deferral:
    // While another request holds pages (`resources_in_flight() == true`), an
    // inbound restore that hits `Capacity` defers (`restore_wait.retry_at.is_some()`)
    // and preserves `cached_plan` in `pending_admission_plans`.
    {
        let harness = TestHarness::new(4, 16, 8, 256);
        let (mut worker, tx) = harness.worker(16);

        let hit_tokens = 512u64;
        let hit_pages = (hit_tokens as usize) / page_tokens;
        let prompt = make_tokens(2, hit_tokens as usize + page_tokens);
        let mut hist = crate::cache::PrefixHistory::new(harness.config.identity);
        hist.append(&prompt, &[]).unwrap();
        let hit_key = hist.key_at(hit_tokens).unwrap();
        let hit = flare_selene::HostHit {
            key: hit_key,
            consumed_tokens: hit_tokens,
            resident_tokens: 0,
            pages: hit_pages,
            bytes: 1 << 20,
            tier: flare_selene::Tier::Dram,
            estimated_seconds: 1e-6,
            pooled: false,
            chain: flare_selene::index::Match {
                key: hit_key,
                consumed_tokens: hit_tokens,
                resident_tokens: 0,
                nodes: vec![hit_key],
                skip_pages: 0,
                pages: hit_pages,
            },
        };
        let (store, lookups, _fetched) = MissHostStore::with_hit(hit);
        worker.attach_store(Some(Box::new(store)));

        // Holder occupies 10 pages (6 free): the inbound restore needs 8 inbound
        // pages + 2 reserved tail pages = 10 > 6 pages and defers on Capacity.
        let (holder, _gh) =
            harness.incoming_with_boundaries(make_tokens(0, page_tokens * 9), vec![], 16);
        tx.send(vec![holder]).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);

        let (inbound_req, _gi) = harness.incoming_with_boundaries(prompt, vec![], 1);
        let inbound_key = Worker::pending_plan_key(&inbound_req);
        tx.send(vec![inbound_req]).unwrap();
        let _ = worker.admit().unwrap();

        assert!(
            lookups.load(Ordering::Relaxed) >= 1,
            "host store lookup must have run before inbound Capacity deferral"
        );
        assert_eq!(worker.pending.len(), 1);
        assert!(matches!(
            worker.pending[0].blocked,
            Some(AdmissionBlock::Capacity(_))
        ));
        assert!(
            worker.pending[0].restore_wait.retry_at.is_some(),
            "inbound Capacity path must enter restore_wait deferral while resources are in flight"
        );
        assert!(
            worker.pending_admission_plans.contains_key(&inbound_key),
            "host-store inbound Capacity deferral must preserve cached AdmissionPlan"
        );

        // Release the active holder and re-admit the deferred request: must reuse
        // the preserved plan (exercising parity/refresh + full host admission)
        // and leave `pending_admission_plans` empty (#287 rev=8621 Note 4).
        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        assert!(
            worker.pending.is_empty(),
            "deferred host-store inbound request must re-admit once capacity frees"
        );
        assert!(
            worker.pending_admission_plans.is_empty(),
            "re-admitted host-store inbound request must consume its cached plan"
        );
        assert_eq!(worker.active_count(), 1);
        let readmitted = worker.active[0].as_ref().expect("inbound request admitted");
        assert_eq!(
            readmitted.incoming.host_lookup_outcome,
            Some(crate::offload::LookupOutcome::Admitted)
        );
    }

    // Host-store inbound `Capacity` -> non-inbound fallback (`LookupOutcome::CapacityRejected`)
    // when no snapshots are free (`snapshots = 0`) and `resources_in_flight() == false`:
    // must reuse the already-built `plan` in place and admit cleanly.
    {
        let harness = TestHarness::new(4, 32, 0, 256);
        let (mut worker, tx) = harness.worker(16);
        let hit_tokens = 512u64;
        let hit_pages = (hit_tokens as usize) / page_tokens;
        let prompt = make_tokens(3, hit_tokens as usize + page_tokens);
        let mut hist = crate::cache::PrefixHistory::new(harness.config.identity);
        hist.append(&prompt, &[]).unwrap();
        let hit_key = hist.key_at(hit_tokens).unwrap();
        let hit = flare_selene::HostHit {
            key: hit_key,
            consumed_tokens: hit_tokens,
            resident_tokens: 0,
            pages: hit_pages,
            bytes: 1 << 20,
            tier: flare_selene::Tier::Dram,
            estimated_seconds: 1e-6,
            pooled: false,
            chain: flare_selene::index::Match {
                key: hit_key,
                consumed_tokens: hit_tokens,
                resident_tokens: 0,
                nodes: vec![hit_key],
                skip_pages: 0,
                pages: hit_pages,
            },
        };
        let (store, _lookups, _fetched) = MissHostStore::with_hit(hit);
        worker.attach_store(Some(Box::new(store)));

        let (req, _gr) = harness.incoming_with_boundaries(prompt, vec![], 1);
        tx.send(vec![req]).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);
        let admitted = worker.active[0].as_ref().expect("fallback admitted");
        assert_eq!(
            admitted.incoming.host_lookup_outcome,
            Some(crate::offload::LookupOutcome::CapacityRejected)
        );
    }
}

#[test]
fn skipped_invalid_burst_exceeding_scan_window_does_not_starve_warm_continuation() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let invalid_burst = PENDING_ADMISSION_SCAN_WINDOW + 16;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(invalid_burst + 16);
    let mut seq = 0u64;

    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    // Fill all 4 slots with active holders.
    let mut holders = Vec::new();
    let mut holder_batch = Vec::new();
    for h in 0..4u32 {
        let (inc, gen_h) = harness.incoming_with_boundaries(make_tokens(h, 32), vec![], 8);
        holder_batch.push(inc);
        holders.push(gen_h);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);

    // Queue: [valid cold head, 144 invalid entries (> PENDING_ADMISSION_SCAN_WINDOW), warm cont].
    let mut queued = Vec::with_capacity(invalid_burst + 2);
    let mut invalid_gens = Vec::with_capacity(invalid_burst);
    let (cold_head, _gc) =
        harness.incoming_with_boundaries(make_tokens(3, page_tokens * 3), vec![], 4);
    queued.push(cold_head);
    for i in 0..invalid_burst {
        let (mut bad, gbad) = if i % 2 == 0 {
            harness.incoming_with_boundaries(make_tokens(2, 32), vec![], 0)
        } else {
            let (mut inc, g) = harness.incoming_with_boundaries(make_tokens(2, 32), vec![], 4);
            inc.prompt.logprobs = true;
            (inc, g)
        };
        if i % 2 == 0 {
            bad.prompt.max_new_tokens = 0;
        }
        queued.push(bad);
        invalid_gens.push(gbad);
    }
    let mut warm_cont = warm_prefix.clone();
    warm_cont.extend(vec![2u32; 16]);
    let (warm_req, _gw) = harness.incoming_with_boundaries(warm_cont, vec![warm_prefix.len()], 4);
    queued.push(warm_req);
    tx.send(queued).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), invalid_burst + 2);

    // Free slot 0: the scan must skip all 144 invalid entries without exhausting
    // `PENDING_ADMISSION_SCAN_WINDOW` and admit the warm continuation ahead of
    // the cold head, leaving the invalid entries un-rejected in FIFO order.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    let admitted = worker.active[0].as_ref().expect("slot 0 admitted");
    assert_eq!(
        worker
            .scheduler
            .request(admitted.request)
            .unwrap()
            .reused_prompt_tokens(),
        warm_prefix.len() as u64,
        "warm continuation behind >128 invalid entries must still be selected"
    );
    assert_eq!(
        worker.pending.len(),
        invalid_burst + 1,
        "invalid entries behind cold head must stay queued in FIFO order"
    );
    for g in &mut invalid_gens {
        assert!(
            g.admission.try_recv().is_err(),
            "invalid entries must not be rejected ahead of the older cold head"
        );
    }

    // Free slot 1: cold head admits first, and the invalid burst then drains/rejects
    // in FIFO order once it reaches `first_eligible`.
    worker.active[1]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.pending.len(),
        invalid_burst,
        "after warm and cold head admit, invalid burst sits at queue head"
    );
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(
        worker.pending.is_empty(),
        "all invalid entries must drain and reject once at first_eligible"
    );
    for g in &mut invalid_gens {
        assert!(
            matches!(g.admission.try_recv(), Ok(Err(_))),
            "every invalid entry must receive an admission rejection"
        );
    }
    drop(holders);
}

#[test]
fn prioritized_churn_rank_and_bounded_starvation_regression() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let per_rank_slots = 16usize;
    let cold_burst = 8usize;
    let warm_queued = 24usize;
    let total_queued = cold_burst + warm_queued;

    let run = |force_fifo: bool| {
        let harness = TestHarness::new(per_rank_slots, 1024, 128, 256);
        let (mut worker, tx) = harness.worker(total_queued + per_rank_slots);
        let mut seq = 0u64;

        let mut warm_prefixes = Vec::new();
        for s in 0..4u32 {
            let mut prefix = make_tokens(s, page_tokens * 2);
            prefix[0] = (s % 4) as u32;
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

        let mut holders = Vec::new();
        let mut holder_batch = Vec::new();
        for h in 0..per_rank_slots {
            let mut toks = vec![2u32; 32];
            toks[0] = 2;
            toks[1] = (h % 4) as u32;
            let (inc, gen_h) = harness.incoming_with_boundaries(toks, vec![], 8);
            holder_batch.push(inc);
            holders.push(gen_h);
        }
        tx.send(holder_batch).unwrap();
        let _ = worker.admit().unwrap();

        let mut queued = Vec::with_capacity(total_queued);
        let mut queued_gens = Vec::with_capacity(total_queued);
        for c in 0..cold_burst {
            let mut cold = vec![3u32; page_tokens * 4];
            cold[0] = 3;
            cold[1] = (c % 4) as u32;
            cold[2] = ((c / 4) % 4) as u32;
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
            if force_fifo {
                worker.pending_admission_bypass_streak = PENDING_ADMISSION_FIFO_BYPASS_LIMIT;
            }
            let _ = worker.admit().unwrap();
            let active = worker.active[slot].as_ref().expect("admitted");
            let live = worker.scheduler.request(active.request).unwrap();
            if live.reused_prompt_tokens() == (page_tokens * 2) as u64 {
                warm_ranks.push(rank);
            } else {
                cold_ranks.push(rank);
            }
        }
        drop(holders);
        drop(queued_gens);
        let warm_mean = warm_ranks.iter().sum::<usize>() as f64 / warm_ranks.len() as f64;
        (warm_mean, cold_ranks[0])
    };

    let (fifo_warm_mean, fifo_first_cold) = run(true);
    let (prio_warm_mean, prio_first_cold) = run(false);
    assert_eq!(fifo_first_cold, 0);
    assert_eq!(prio_first_cold, PENDING_ADMISSION_FIFO_BYPASS_LIMIT);
    assert!(
        prio_warm_mean < fifo_warm_mean,
        "prioritized warm mean ({prio_warm_mean:.2}) must beat FIFO ({fifo_warm_mean:.2})"
    );
}

#[test]
#[ignore = "off-card CPU admission latency and churn rank microbenchmark"]
fn bench_admission_churn_priority_and_host_coalesce_c64_to_c512_per_rank() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let run_tier = |per_rank_slots: usize,
                    cold_burst: usize,
                    warm_queued: usize,
                    exact_warm: bool,
                    force_fifo: bool,
                    batch_free: usize| {
        let total_queued = cold_burst + warm_queued;
        let harness = TestHarness::new(per_rank_slots, 4096, 512, 256);
        let (mut worker, tx) = harness.worker(total_queued + per_rank_slots);
        worker.verify_cached_plan_parity = false;
        let mut seq = 0u64;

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
            if !exact_warm {
                cont.extend(vec![(w % 4) as u32; 16]);
            }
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
        let mut rank = 0usize;
        while rank < total_queued {
            let step = batch_free.min(total_queued - rank);
            let mut freed_slots = Vec::with_capacity(step);
            for offset in 0..step {
                let slot = (rank + offset) % per_rank_slots;
                worker.active[slot]
                    .as_ref()
                    .unwrap()
                    .incoming
                    .cancelled
                    .store(true, Ordering::Release);
                freed_slots.push(slot);
            }
            if force_fifo {
                worker.pending_admission_bypass_streak = PENDING_ADMISSION_FIFO_BYPASS_LIMIT;
            }
            let _ = worker.admit().unwrap();
            for (offset, slot) in freed_slots.into_iter().enumerate() {
                let active = worker.active[slot].as_ref().expect("admitted");
                let live = worker.scheduler.request(active.request).unwrap();
                if live.reused_prompt_tokens() == (page_tokens * 2) as u64 {
                    warm_ranks.push(rank + offset);
                } else {
                    cold_ranks.push(rank + offset);
                }
            }
            rank += step;
        }
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        let avg_admit_us = elapsed_us / total_queued as f64;
        let warm_mean = warm_ranks.iter().sum::<usize>() as f64 / warm_ranks.len() as f64;
        let warm_max = *warm_ranks.last().unwrap();
        let first_cold = cold_ranks[0];
        drop(holders);
        drop(queued_gens);
        (avg_admit_us, warm_mean, warm_max, first_cold)
    };

    // Measure prioritized admission against a same-head forced-FIFO reference
    // (`force_fifo = true`, pinning `pending_admission_bypass_streak` to
    // `PENDING_ADMISSION_FIFO_BYPASS_LIMIT` at this same build) across per-rank
    // queue depths matching DP4-EP4 C256 (64/rank) through C2048 (512/rank).
    // For cross-commit A/B against an earlier commit, graft this benchmark
    // function onto a clean scratch worktree of the baseline commit with zero
    // baseline production edits and compare 3-run `--release --test-threads=1`
    // medians.
    for (label, per_rank_slots, cold_burst, warm_queued, exact_warm) in [
        ("C256-r64", 64usize, 16usize, 48usize, false),
        ("C512-r128", 128usize, 32usize, 96usize, false),
        ("C1024-r256", 256usize, 48usize, 128usize, false),
        ("C2048-r512", 512usize, 64usize, 192usize, false),
        ("C512-r128-exact", 128usize, 32usize, 96usize, true),
    ] {
        let (same_head_fifo_us, fifo_warm_mean, fifo_warm_max, fifo_first_cold) =
            run_tier(per_rank_slots, cold_burst, warm_queued, exact_warm, true, 1);
        assert_eq!(
            fifo_first_cold, 0,
            "FIFO baseline must admit cold head first"
        );
        let (prio_us, prio_warm_mean, prio_warm_max, first_cold) = run_tier(
            per_rank_slots,
            cold_burst,
            warm_queued,
            exact_warm,
            false,
            1,
        );
        eprintln!(
            "FLARE_BENCH_CHURN label={label} slots={per_rank_slots} cold={cold_burst} warm={warm_queued} \
             batch_free=1 fifo_warm_mean={fifo_warm_mean:.2} prio_warm_mean={prio_warm_mean:.2} \
             fifo_warm_max={fifo_warm_max} prio_warm_max={prio_warm_max} first_cold_rank={first_cold} \
             same_head_fifo_us={same_head_fifo_us:.2} prio_admit_us={prio_us:.2} \
             prio_vs_same_head_fifo={:.2}x",
            prio_us / same_head_fifo_us.max(0.01)
        );
        assert_eq!(first_cold, PENDING_ADMISSION_FIFO_BYPASS_LIMIT);
        assert!(prio_warm_mean < fifo_warm_mean);
    }

    // Measure multi-slot wave drain (32 slots freed per `admit()` call).
    for (label, per_rank_slots, cold_burst, warm_queued, batch_free) in [
        ("C1024-r256-wave32", 256usize, 48usize, 128usize, 32usize),
        ("C2048-r512-wave64", 512usize, 64usize, 192usize, 64usize),
    ] {
        let fifo_warm_mean = cold_burst as f64 + (warm_queued.saturating_sub(1) as f64) / 2.0;
        let (prio_us, prio_warm_mean, prio_warm_max, first_cold) = run_tier(
            per_rank_slots,
            cold_burst,
            warm_queued,
            false,
            false,
            batch_free,
        );
        eprintln!(
            "FLARE_BENCH_WAVE label={label} slots={per_rank_slots} cold={cold_burst} warm={warm_queued} \
             batch_free={batch_free} fifo_warm_mean={fifo_warm_mean:.2} prio_warm_mean={prio_warm_mean:.2} \
             prio_warm_max={prio_warm_max} first_cold_rank={first_cold} prio_admit_us={prio_us:.2}"
        );
        assert!(prio_warm_mean < fifo_warm_mean);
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

#[test]
#[ignore = "off-card CPU Capacity-retry AdmissionPlan reuse microbenchmark"]
fn bench_capacity_retry_plan_reuse_non_store_and_host_store() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens; // 64
    let retries = 256usize;

    for (label, prompt_pages, with_store) in [
        ("non-store-1024tok", 16usize, false),
        ("host-store-1024tok", 16usize, true),
        ("non-store-3840tok", 60usize, false),
        ("host-store-3840tok", 60usize, true),
    ] {
        let prompt_len = page_tokens * prompt_pages;
        // 4 slots, `prompt_pages + 4` total pages: holder occupies `prompt_pages / 2 + 2`
        // pages, leaving fewer free pages than `prompt_pages + 1`, so each unblocked
        // admission retry hits `Capacity` until the holder releases.
        let total_pages = (prompt_pages + 4) as u32;
        let holder_pages = prompt_pages / 2 + 1;
        let harness = TestHarness::new(4, total_pages, 16, 256);
        let (mut worker, tx) = harness.worker(16);
        worker.verify_cached_plan_parity = false;
        if with_store {
            let (store, _lookups, _fetched) = MissHostStore::empty();
            worker.attach_store(Some(Box::new(store)));
        }

        let (holder, _gh) = harness.incoming_with_boundaries(
            make_tokens(0, page_tokens * holder_pages),
            vec![],
            16,
        );
        tx.send(vec![holder]).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);

        let (retrying, _gr) =
            harness.incoming_with_boundaries(make_tokens(1, prompt_len), vec![], 16);
        tx.send(vec![retrying]).unwrap();
        // Warm initial attempt so the first Capacity failure populates/drops the cache.
        let _ = worker.admit().unwrap();
        assert_eq!(worker.pending.len(), 1);

        let start = std::time::Instant::now();
        for _ in 0..retries {
            worker.pending[0].blocked = None;
            let _ = worker.admit().unwrap();
            assert!(matches!(
                worker.pending[0].blocked,
                Some(AdmissionBlock::Capacity(_))
            ));
        }
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        let us_per_retry = elapsed_us / retries as f64;
        eprintln!(
            "FLARE_BENCH_CAPACITY_RETRY label={label} prompt_tokens={prompt_len} retries={retries} \
             total_us={elapsed_us:.1} us_per_retry={us_per_retry:.2} cached_plans={}",
            worker.pending_admission_plans.len()
        );
    }
}

#[test]
fn take_fresh_pending_admission_plan_falls_back_on_refresh_failure() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let harness = TestHarness::new(4, 64, 16, 256);
    let (mut worker, _tx) = harness.worker(16);

    let prompt = make_tokens(1, page_tokens * 2);
    let (incoming, _gen) = harness.incoming_with_boundaries(prompt.clone(), vec![], 4);
    let key = Worker::pending_plan_key(&incoming);

    // Build an `AdmissionPlan` from a scheduler with a different `ModelIdentity`
    // so `refresh_admission_plan_in_place` returns `Err(identity mismatch)` when
    // `refreshed_generation` is stale (`0`).
    let mut foreign_harness = TestHarness::new(4, 64, 16, 256);
    foreign_harness.config.identity[0] ^= 0xff;
    let (mut foreign_worker, _ftx) = foreign_harness.worker(16);
    let stale_plan = foreign_worker
        .scheduler
        .plan_admission(&incoming.spec(false))
        .unwrap();
    worker.pending.push_back(incoming);
    worker.pending_admission_plans.insert(
        key,
        super::PendingAdmissionPlan {
            owner: Arc::downgrade(&worker.pending[0].failure),
            plan: stale_plan,
            refreshed_generation: 0,
        },
    );

    let (rebuilt, plan_gen) = worker
        .take_fresh_pending_admission_plan(0)
        .expect("refresh failure must fall back to borrowed plan rebuild (#287 rev=8621 Note 1)");
    assert_eq!(plan_gen, worker.scheduler.cache().ready_generation());
    assert_eq!(rebuilt.history().token_count(), prompt.len() as u64);
    super::assert_cached_plan_lookup_parity(&worker.scheduler, &rebuilt);
    assert!(worker.pending_admission_plans.is_empty());
}

#[test]
fn prompt_logprobs_without_scored_catalog_fails_pre_hash_and_invalid_burst_caches_in_o1() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let invalid_burst = PENDING_ADMISSION_SCAN_WINDOW + 16;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(invalid_burst + 16);
    let mut seq = 0u64;
    assert!(
        !worker.scheduler.has_scored_prefill_catalog(),
        "test core has empty scored_prefill_catalog"
    );

    // Structural proof that `prompt_logprobs && scored_prefill_catalog.is_empty()`
    // fails BEFORE `history.append` (#287 rev=8621 Note 2): with an out-of-bounds
    // conditioning event, running `history.append` first would return a conditioning
    // ordering error rather than `AdmissionError::Invalid` for prompt logprobs.
    let bad_prompt_logprobs_spec = crate::scheduler::RequestSpec {
        prompt: make_tokens(0, 64),
        message_boundaries: vec![],
        conditioning: vec![crate::cache::ConditioningEvent {
            position: 999,
            identity: [7u8; 32],
        }],
        max_new_tokens: 4,
        grammar_constrained: false,
        prompt_logprobs: true,
        growable_output: true,
        preserve_message_anchor: false,
    };
    let err = worker
        .scheduler
        .plan_admission(&bad_prompt_logprobs_spec)
        .err()
        .expect("unsupported prompt_logprobs must be rejected");
    assert!(
        matches!(
            err,
            crate::Error::Admission(crate::AdmissionError::Invalid(_))
        ) && err.to_string().contains("prompt logprobs"),
        "prompt_logprobs check must precede PrefixHistory::append, got: {err}"
    );

    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    let mut holders = Vec::new();
    let mut holder_batch = Vec::new();
    for h in 0..4u32 {
        let (inc, gen_h) = harness.incoming_with_boundaries(make_tokens(h, 32), vec![], 8);
        holder_batch.push(inc);
        holders.push(gen_h);
    }
    tx.send(holder_batch).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.active_count(), 4);

    // Queue: [cold_head, 144 invalid entries (half doomed prompt_logprobs with
    // empty scored_prefill_catalog, half out-of-bounds conditioning that fail in
    // plan_admission_slices), warm_cont_0, warm_cont_1].
    let mut queued = Vec::with_capacity(invalid_burst + 3);
    let mut invalid_gens = Vec::with_capacity(invalid_burst);
    let (cold_head, _gc) =
        harness.incoming_with_boundaries(make_tokens(3, page_tokens * 3), vec![], 4);
    queued.push(cold_head);
    for i in 0..invalid_burst {
        let (mut bad, gbad) = harness.incoming_with_boundaries(make_tokens(2, 32), vec![], 4);
        if i % 2 == 0 {
            // Doomed prompt_logprobs on an empty scored_prefill_catalog core.
            bad.prompt_scored = 0;
            bad.prompt_score_end = bad.prompt.tokens.len();
        } else {
            // Invalid conditioning event: fails inside plan_admission_slices and
            // must be cached in `pending_invalid_plans` for O(1) subsequent skips.
            bad.prompt.conditioning = vec![crate::cache::ConditioningEvent {
                position: 999,
                identity: [i as u8; 32],
            }];
        }
        queued.push(bad);
        invalid_gens.push(gbad);
    }
    let mut warm_gens = Vec::new();
    for w in 0..2u32 {
        let mut warm_cont = warm_prefix.clone();
        warm_cont.extend(vec![(w + 1) % 4; 16]);
        let (warm_req, gw) =
            harness.incoming_with_boundaries(warm_cont, vec![warm_prefix.len()], 4);
        queued.push(warm_req);
        warm_gens.push(gw);
    }
    tx.send(queued).unwrap();
    let _ = worker.admit().unwrap();
    assert_eq!(worker.pending.len(), invalid_burst + 3);

    // Free slot 0: must skip all 144 doomed prompt_logprobs + invalid-conditioning
    // entries without starving warm_cont_0, and cache every conditioning-invalid
    // key in `pending_invalid_plans`.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    let admitted0 = worker.active[0].as_ref().expect("slot 0 admitted");
    assert_eq!(
        worker
            .scheduler
            .request(admitted0.request)
            .unwrap()
            .reused_prompt_tokens(),
        warm_prefix.len() as u64
    );
    assert_eq!(
        worker.pending_invalid_plans.len(),
        invalid_burst / 2,
        "conditioning-invalid entries behind first_eligible must be cached for O(1) skips"
    );

    // Free slot 1: second contested scan hits cached `pending_invalid_plans` and
    // admits warm_cont_1 while keeping all invalid entries queued behind cold_head.
    worker.active[1]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    let admitted1 = worker.active[1].as_ref().expect("slot 1 admitted");
    assert_eq!(
        worker
            .scheduler
            .request(admitted1.request)
            .unwrap()
            .reused_prompt_tokens(),
        warm_prefix.len() as u64
    );
    for g in &mut invalid_gens {
        assert!(
            g.admission.try_recv().is_err(),
            "invalid entries must wait behind older cold_head"
        );
    }

    // Free slots 2 & 3: cold_head admits first, then all 144 invalid entries reject
    // in FIFO order and clear `pending_invalid_plans`.
    worker.active[2]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    worker.active[3]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert!(worker.pending.is_empty());
    assert!(worker.pending_invalid_plans.is_empty());
    for g in &mut invalid_gens {
        assert!(matches!(g.admission.try_recv(), Ok(Err(_))));
    }
    drop(holders);
}

#[test]
fn parked_capacity_retry_preserves_cached_plan_and_guards_prompt_growth() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;

    for with_store in [false, true] {
        // 4 slots, 8 pages total: admit `victim` (5 pages), requeue it into
        // `worker.parked`, then occupy 5 pages with `holder` so `victim` hits
        // `AdmissionError::Capacity` on readmission retries and preserves its
        // cached `AdmissionPlan` in `worker.parked_admission_plans` (#287 rev=8621 Note 5).
        let harness = TestHarness::new(4, 8, 8, 256);
        let (mut worker, tx) = harness.worker(16);
        if with_store {
            let (store, _lookups, _fetched) = MissHostStore::empty();
            worker.attach_store(Some(Box::new(store)));
        }

        let (victim, _gv) =
            harness.incoming_with_boundaries(make_tokens(1, page_tokens * 4), vec![], 16);
        let victim_key = Worker::pending_plan_key(&victim);
        tx.send(vec![victim]).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);
        let victim_handle = worker.active[0].as_ref().unwrap().request;
        worker.scheduler.cancel(victim_handle).unwrap();
        worker.requeue(victim_handle, with_store);
        assert_eq!(worker.parked.len(), 1);
        worker.parked[0].0.blocked = Some(AdmissionBlock::StoreInbound);

        let (holder, _gh) =
            harness.incoming_with_boundaries(make_tokens(0, page_tokens * 4), vec![], 16);
        tx.send(vec![holder]).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);

        // Unblock parked victim -> hits Capacity and caches its AdmissionPlan.
        worker.parked[0].0.blocked = None;
        let _ = worker.admit().unwrap();
        assert_eq!(worker.parked.len(), 1);
        assert!(
            matches!(
                worker.parked[0].0.blocked,
                Some(AdmissionBlock::Capacity(_))
            ),
            "parked request must be capacity-blocked (with_store={with_store})"
        );
        assert!(
            worker.parked_admission_plans.contains_key(&victim_key),
            "parked Capacity failure must preserve cached AdmissionPlan (with_store={with_store})"
        );

        // Second Capacity retry reuses the cached plan (and executes full Lookup
        // parity in both debug and `--release` tests) and preserves it again.
        worker.parked[0].0.blocked = None;
        let _ = worker.admit().unwrap();
        assert!(worker.parked_admission_plans.contains_key(&victim_key));

        // Guard test: if a parked request's prompt grew since a cached plan was
        // built, `take_fresh_admission_plan_from` must reject the stale plan.
        let mut grown = worker.parked[0].0.prompt.tokens.clone();
        grown.push(0);
        let orig_tokens = std::mem::replace(&mut worker.parked[0].0.prompt.tokens, grown);
        assert!(
            Worker::take_fresh_admission_plan_from(
                &mut worker.scheduler,
                &mut worker.parked_admission_plans,
                &worker.parked[0].0,
                true,
            )
            .is_none(),
            "cached plan with mismatched prompt length must be rejected"
        );
        worker.parked[0].0.prompt.tokens = orig_tokens;
        // Re-populate via one more Capacity retry, then release holder and admit.
        worker.parked[0].0.blocked = None;
        let _ = worker.admit().unwrap();
        assert!(worker.parked_admission_plans.contains_key(&victim_key));

        worker.active[0]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        assert!(worker.parked.is_empty());
        assert!(worker.parked_admission_plans.is_empty());
        assert_eq!(worker.active_count(), 1);

        // Verify cancelling a parked request with a cached plan clears `parked_admission_plans`.
        let h2 = worker.active[0].as_ref().unwrap().request;
        worker.scheduler.cancel(h2).unwrap();
        worker.requeue(h2, with_store);
        let (holder2, _gh2) =
            harness.incoming_with_boundaries(make_tokens(2, page_tokens * 4), vec![], 16);
        worker.parked[0].0.blocked = Some(AdmissionBlock::StoreInbound);
        tx.send(vec![holder2]).unwrap();
        let _ = worker.admit().unwrap();
        worker.parked[0].0.blocked = None;
        let _ = worker.admit().unwrap();
        assert_eq!(worker.parked_admission_plans.len(), 1);
        worker.parked[0].0.cancelled.store(true, Ordering::Release);
        let _ = worker.admit().unwrap();
        assert!(worker.parked.is_empty());
        assert!(worker.parked_admission_plans.is_empty());
    }
}

#[test]
#[ignore = "off-card CPU parked Capacity-retry AdmissionPlan reuse microbenchmark"]
fn bench_parked_capacity_retry_plan_reuse() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens; // 64
    let retries = 2_048usize;

    for (label, prompt_pages, with_store) in [
        ("parked-non-store-1024tok", 16usize, false),
        ("parked-host-store-1024tok", 16usize, true),
        ("parked-non-store-3840tok", 60usize, false),
        ("parked-host-store-3840tok", 60usize, true),
    ] {
        let prompt_len = page_tokens * prompt_pages;
        let total_pages = (prompt_pages + 4) as u32;
        let holder_pages = prompt_pages / 2 + 1;
        let harness = TestHarness::new(4, total_pages, 16, 256);
        let (mut worker, tx) = harness.worker(16);
        worker.verify_cached_plan_parity = false;
        if with_store {
            let (store, _lookups, _fetched) = MissHostStore::empty();
            worker.attach_store(Some(Box::new(store)));
        }

        let (victim, _gv) =
            harness.incoming_with_boundaries(make_tokens(1, prompt_len), vec![], 16);
        tx.send(vec![victim]).unwrap();
        let _ = worker.admit().unwrap();
        let handle = worker.active[0].as_ref().unwrap().request;
        worker.scheduler.cancel(handle).unwrap();
        worker.requeue(handle, with_store);
        worker.parked[0].0.blocked = Some(AdmissionBlock::StoreInbound);

        let (holder, _gh) = harness.incoming_with_boundaries(
            make_tokens(0, page_tokens * holder_pages),
            vec![],
            16,
        );
        tx.send(vec![holder]).unwrap();
        let _ = worker.admit().unwrap();
        assert_eq!(worker.active_count(), 1);

        // Warm initial attempt so the first Capacity failure populates/drops the cache.
        worker.parked[0].0.blocked = None;
        let _ = worker.admit().unwrap();
        assert_eq!(worker.parked.len(), 1);

        let start = std::time::Instant::now();
        for _ in 0..retries {
            worker.parked[0].0.blocked = None;
            let _ = worker.admit().unwrap();
            assert!(matches!(
                worker.parked[0].0.blocked,
                Some(AdmissionBlock::Capacity(_))
            ));
        }
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        let us_per_retry = elapsed_us / retries as f64;
        eprintln!(
            "FLARE_BENCH_PARKED_CAPACITY_RETRY label={label} prompt_tokens={prompt_len} retries={retries} \
             total_us={elapsed_us:.1} us_per_retry={us_per_retry:.2} cached_parked_plans={} parked_history_bytes={}",
            worker.parked_admission_plans.len(),
            worker
                .parked_admission_plans
                .values()
                .map(|entry| entry.plan.history().heap_bytes())
                .sum::<usize>(),
        );
    }
}

#[test]
fn permanent_plan_rejection_predicate_excludes_transient_variants() {
    assert!(is_permanent_plan_rejection(&Error::admission(
        AdmissionError::Invalid,
        "bad request",
    )));
    assert!(is_permanent_plan_rejection(&Error::from(
        "conditioning events must be ordered within the appended token segment",
    )));
    for transient in [
        Error::admission(AdmissionError::Capacity, "full"),
        Error::admission(AdmissionError::Unavailable, "unavailable"),
        Error::admission(AdmissionError::Context, "context"),
        Error::admission(AdmissionError::Conflict, "conflict"),
    ] {
        assert!(
            !is_permanent_plan_rejection(&transient),
            "transient admission error must not be cached in pending_invalid_plans: {transient}"
        );
    }
}

#[test]
fn contested_scan_caps_invalid_probes_to_prevent_unbounded_queue_traversal() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let invalid_count = PENDING_ADMISSION_INVALID_PROBE_LIMIT + 32;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(invalid_count + 16);
    let mut seq = 0u64;

    let warm_prefix = make_tokens(1, page_tokens * 2);
    seed_checkpoint(&harness, &mut worker, &tx, 4, &mut seq, &warm_prefix);

    let mut holders = Vec::new();
    for i in 0..4 {
        let (inc, g) = harness.incoming_with_boundaries(make_tokens(10 + i, 32), vec![], 8);
        tx.send(vec![inc]).unwrap();
        let _ = worker.admit().unwrap();
        holders.push(g);
    }
    assert_eq!(worker.active_count(), 4);

    // Queue: [cold_head, (PENDING_ADMISSION_INVALID_PROBE_LIMIT + 32) invalid entries, warm_cont].
    let mut queued = Vec::with_capacity(invalid_count + 2);
    let (cold_head, _gcold) = harness.incoming_with_boundaries(make_tokens(20, 32), vec![], 8);
    queued.push(cold_head);
    let mut bad_gens = Vec::with_capacity(invalid_count);
    for i in 0..invalid_count {
        let (mut bad, gbad) = harness.incoming_with_boundaries(make_tokens(21, 32), vec![], 4);
        bad.prompt.conditioning = vec![crate::cache::ConditioningEvent {
            position: 999,
            identity: [(i & 0xFF) as u8; 32],
        }];
        queued.push(bad);
        bad_gens.push(gbad);
    }
    let mut warm_tokens = warm_prefix.clone();
    warm_tokens.extend(make_tokens(30, 16));
    let (warm_cont, _gwarm) = harness.incoming_with_boundaries(warm_tokens, vec![], 8);
    queued.push(warm_cont);
    tx.send(queued).unwrap();
    let _ = worker.admit().unwrap();

    // Free slot 0: scan must stop after `PENDING_ADMISSION_INVALID_PROBE_LIMIT` invalid probes
    // (caching at most that many invalid keys) instead of traversing all `invalid_count` entries,
    // so `cold_head` admits without O(queue) work.
    worker.active[0]
        .as_ref()
        .unwrap()
        .incoming
        .cancelled
        .store(true, Ordering::Release);
    let _ = worker.admit().unwrap();
    assert_eq!(
        worker.pending_invalid_plans.len(),
        PENDING_ADMISSION_INVALID_PROBE_LIMIT,
        "invalid probe cap must halt traversal at PENDING_ADMISSION_INVALID_PROBE_LIMIT"
    );
    let admitted = worker.active[0]
        .as_ref()
        .expect("slot 0 admitted cold_head");
    assert_eq!(
        worker
            .scheduler
            .request(admitted.request)
            .unwrap()
            .reused_prompt_tokens(),
        0
    );
    drop(holders);
    drop(bad_gens);
}

#[test]
fn scheduler_retirement_harvests_prefix_history_seed_for_returning_turn() {
    let page_tokens = crate::model::testing::metadata().cache.page_tokens;
    let harness = TestHarness::new(4, 512, 32, 256);
    let (mut worker, tx) = harness.worker(8);

    // Turn 0: 8 blocks (512 tokens) with a system boundary at block 4 (256 tokens).
    let sys_len = page_tokens * 4;
    let turn0_tokens = make_tokens(7, page_tokens * 8 + 13);
    let turn0_bounds = vec![sys_len, turn0_tokens.len()];
    let (inc0, _g0) =
        harness.incoming_with_boundaries(turn0_tokens.clone(), turn0_bounds.clone(), 8);
    tx.send(vec![inc0]).unwrap();
    let _ = worker.admit().unwrap();
    let h0 = worker.active[0].as_ref().unwrap().request;

    // Retire Turn 0 cleanly (cancel harvests the history seed without cloning).
    worker.scheduler.cancel(h0).unwrap();
    let _ = worker.clear_active_slot(0);
    let stats_after_t0 = worker.scheduler.prefix_history_cache_stats();
    assert!(stats_after_t0.entries >= 1);

    // Turn 1 extends Turn 0 with 128 new tokens: must hit Turn 0's harvested seed
    // and reuse all 8 aligned blocks (512 tokens) without re-hashing them.
    let mut turn1_tokens = turn0_tokens.clone();
    turn1_tokens.extend(make_tokens(8, page_tokens * 2 + 5));
    let turn1_bounds = vec![sys_len, turn0_tokens.len(), turn1_tokens.len()];
    let (inc1, _g1) = harness.incoming_with_boundaries(turn1_tokens.clone(), turn1_bounds, 8);
    tx.send(vec![inc1]).unwrap();
    let _ = worker.admit().unwrap();
    let stats_after_t1 = worker.scheduler.prefix_history_cache_stats();
    assert_eq!(
        stats_after_t1.hits - stats_after_t0.hits,
        1,
        "Turn 1 must hit Turn 0's cached PrefixHistory seed"
    );
    assert_eq!(
        stats_after_t1.reused_blocks - stats_after_t0.reused_blocks,
        8,
        "Turn 1 must reuse all 8 aligned blocks from Turn 0"
    );
    assert_eq!(
        stats_after_t1.hashed_blocks - stats_after_t0.hashed_blocks,
        2,
        "Turn 1 must hash only the 2 newly appended blocks"
    );

    // Confirm bit-exact history match against a fresh uncached PrefixHistory.
    let mut expected = crate::cache::PrefixHistory::new(harness.config.identity);
    expected.append(&turn1_tokens, &[]).unwrap();
    let plan = worker
        .scheduler
        .plan_admission_with_core_parameters(
            &worker.active[0].as_ref().unwrap().incoming.spec(false),
            &Default::default(),
        )
        .unwrap();
    assert_eq!(
        plan.history().aligned_boundaries(),
        expected.aligned_boundaries()
    );
    assert!(plan.history().heap_bytes() >= turn1_tokens.len() * std::mem::size_of::<u32>());
}
