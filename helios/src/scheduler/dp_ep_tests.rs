/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(feature = "server")]

use super::tests::{scheduler, spec};
use super::*;

fn records(
    handle: RequestHandle,
    fence: u64,
    consumed: i64,
    generated: i64,
    token: i64,
    status: i64,
) -> Vec<CompletionRecord> {
    let mut records = vec![CompletionRecord::default(); 4];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: fence as i64,
        consumed_tokens: consumed,
        generated_tokens: generated,
        token_id: token,
        status,
        error_code: 0,
        reserved: 0,
        vector: None,
    };
    records
}

fn state_records(
    scheduler: &RequestScheduler,
    step: &ScheduledStep,
    fence: u64,
) -> Vec<CompletionRecord> {
    let mut output = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        let request = scheduler.request(lane.request).unwrap();
        let slot = lane.request.slot as usize;
        output[slot] = records(
            lane.request,
            fence,
            request.consumed_tokens as i64,
            request.generated_tokens as i64,
            -1,
            1,
        )[slot]
            .clone();
    }
    output
}

fn init(scheduler: &mut RequestScheduler, fence: u64) {
    let step = scheduler.plan().unwrap();
    assert!(matches!(step.kind, GraphKind::Init | GraphKind::Restore));
    scheduler.commit(&step, Fence(fence)).unwrap();
    let completions = state_records(scheduler, &step, fence);
    scheduler
        .complete(Fence(fence), &completions, Default::default())
        .unwrap();
}

fn freeze(scheduler: &mut RequestScheduler, handle: RequestHandle, fence: u64) {
    assert!(scheduler.finish(handle).is_err());
    let step = scheduler.phase_plan(GraphKind::Snapshot, Some(handle));
    assert_eq!(step.kind, GraphKind::Snapshot);
    scheduler.commit(&step, Fence(fence)).unwrap();
    assert!(scheduler.finish(handle).is_err());
    let completions = state_records(scheduler, &step, fence);
    scheduler
        .complete(Fence(fence), &completions, Default::default())
        .unwrap();
}

#[test]
fn plan_rank_local_resume_and_vision_use_zero_consumed_tokens() {
    // Device Resume samples token 0 from the restored hidden state without advancing
    // consumed_tokens, so lane.tokens must be 0 matching materialize().
    let mut s = scheduler(2, 16, 2);
    let seed = s.admit(spec(64, 1)).unwrap();
    init(&mut s, 1);
    let prefill = s.plan().unwrap();
    s.commit(&prefill, Fence(2)).unwrap();
    s.complete(
        Fence(2),
        &records(seed, 2, 64, 1, 99, 2),
        Default::default(),
    )
    .unwrap();
    freeze(&mut s, seed, 3);
    let _checkpoint = s.finish(seed).unwrap().unwrap();

    let hit = s.admit(spec(64, 4)).unwrap();
    let restore = s.plan_rank_local().unwrap();
    assert_eq!(restore.kind, GraphKind::Restore);
    assert_eq!(restore.lanes[0].tokens, 0);
    s.commit(&restore, Fence(4)).unwrap();
    s.complete(
        Fence(4),
        &records(hit, 4, 64, 0, -1, 1),
        Default::default(),
    )
    .unwrap();

    let tp_resume = s.plan().unwrap();
    let local_resume = s.plan_rank_local().unwrap();
    assert_eq!(tp_resume.kind, GraphKind::Resume);
    assert_eq!(local_resume.kind, GraphKind::Resume);
    assert_eq!(tp_resume.lanes[0].tokens, 0);
    assert_eq!(local_resume.lanes[0].tokens, 0);
    assert_eq!(local_resume.lanes[0].start_position, 64);
    s.commit(&local_resume, Fence(5)).unwrap();
    assert_eq!(s.request(hit).unwrap().scheduled_consumed, 64);
    s.complete(
        Fence(5),
        &records(hit, 5, 64, 1, 77, 1),
        Default::default(),
    )
    .unwrap();
    assert_eq!(s.request(hit).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(hit).unwrap().consumed_tokens, 64);
    s.cancel(hit).unwrap();

    // Vision runs image encoding before prompt tokens are consumed, so lane.tokens must be 0.
    let mut v = scheduler(1, 8, 2);
    v.capabilities.vision.features_per_request = 5 * 64;
    let vh = v.admit(spec(65, 2)).unwrap();
    v.set_vision_images(vh, &[256]).unwrap();
    init(&mut v, 1);
    let tp_vis = v.plan().unwrap();
    let local_vis = v.plan_rank_local().unwrap();
    assert_eq!(
        (tp_vis.kind, tp_vis.token_capacity),
        (GraphKind::Vision, 256)
    );
    assert_eq!(
        (local_vis.kind, local_vis.token_capacity),
        (GraphKind::Vision, 256)
    );
    assert_eq!(tp_vis.lanes[0].tokens, 0);
    assert_eq!(local_vis.lanes[0].tokens, 0);
    v.commit(&local_vis, Fence(2)).unwrap();
    assert_eq!(v.request(vh).unwrap().scheduled_consumed, 0);
    v.complete(Fence(2), &records(vh, 2, 0, 0, -1, 1), Default::default())
        .unwrap();
    assert_eq!(v.request(vh).unwrap().phase, RequestPhase::Prefill);
}

#[test]
fn plan_packed_prefill_uses_packed_catalog_twin_and_terminal_only_semantics() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_packed_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| {
        GraphDescriptor {
            name: format!("{kind:?}-{batch}x{width}-p{packed}"),
            kind,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            prefill_capacity: 0,
            packed_token_capacity: packed,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 1_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    };

    // Case A: Packed (Prefill | TerminalPrefill, 4, 256, 512) pair exists, while single-lane
    // terminal_prefill_catalog contains ONLY 512 (not 256). A 128-token prompt finishing in one
    // step must NOT be scheduled onto non-terminal encoder-only packed Prefill.
    let mut s = scheduler(4, 64, 4);
    s.prefill_graphs(&[256, 512]).unwrap();
    s.terminal_prefill_graphs(&[512]).unwrap();
    s.packed_prefill_graphs(&[
        (GraphKind::Prefill, 4, 256, 512),
        (GraphKind::TerminalPrefill, 4, 256, 512),
    ])
    .unwrap();
    let mut graphs = tests::duration_graphs(4);
    graphs.push(make_packed_graph(GraphKind::Prefill, 4, 256, 512));
    graphs.push(make_packed_graph(GraphKind::TerminalPrefill, 4, 256, 512));
    s.measured_graph_durations(&graphs).unwrap();

    let h = s.admit(spec(128, 4)).unwrap();
    init(&mut s, 1);
    assert!(s.is_non_terminal_prefill_step(GraphKind::Prefill, 4, 256, 512));
    assert!(
        s.plan_packed_prefill(GraphKind::Prefill, 4, 256, 512)
            .is_none(),
        "finishing prompt must not run on non-terminal packed Prefill when packed twin exists"
    );
    let term_plan = s
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 256, 512)
        .expect("finishing prompt must schedule on packed TerminalPrefill twin");
    assert_eq!(term_plan.kind, GraphKind::TerminalPrefill);
    assert_eq!(term_plan.lanes.len(), 1);
    assert_eq!(term_plan.lanes[0].request, h);
    assert_eq!(term_plan.lanes[0].tokens, 128);

    // Case B (converse): Standalone packed (Prefill, 4, 256, 512) with NO packed TerminalPrefill
    // twin, even though single-lane terminal_prefill_catalog contains 256. Finishing prompt MUST
    // be accepted on the standalone packed Prefill graph.
    let mut standalone = scheduler(4, 64, 4);
    standalone.prefill_graphs(&[256, 512]).unwrap();
    standalone.terminal_prefill_graphs(&[256, 512]).unwrap();
    standalone
        .packed_prefill_graphs(&[(GraphKind::Prefill, 4, 256, 512)])
        .unwrap();
    let mut standalone_graphs = tests::duration_graphs(4);
    standalone_graphs.push(make_packed_graph(GraphKind::Prefill, 4, 256, 512));
    standalone
        .measured_graph_durations(&standalone_graphs)
        .unwrap();
    let hs = standalone.admit(spec(128, 4)).unwrap();
    init(&mut standalone, 1);
    assert!(!standalone.is_non_terminal_prefill_step(GraphKind::Prefill, 4, 256, 512));
    let standalone_plan = standalone
        .plan_packed_prefill(GraphKind::Prefill, 4, 256, 512)
        .expect("standalone packed Prefill without packed twin must accept finishing prompt");
    assert_eq!(standalone_plan.lanes[0].request, hs);
    assert_eq!(standalone_plan.lanes[0].tokens, 128);

    // Case C: Non-terminal prompt chunk where single-lane terminal_prefill_catalog = [1024] or
    // remaining <= terminal_prefill_window forces terminal-only completion via
    // prefill_requires_terminal_completion. With single-lane prefill [256, 512] and terminal [512],
    // terminal_prefill_window is 256; a 384-token prompt taking 256 leaves 128 <= 256, so
    // non-terminal packed Prefill must reject it.
    let mut w = scheduler(4, 64, 4);
    w.prefill_graphs(&[256, 512]).unwrap();
    w.terminal_prefill_graphs(&[512]).unwrap();
    w.packed_prefill_graphs(&[
        (GraphKind::Prefill, 4, 256, 512),
        (GraphKind::TerminalPrefill, 4, 256, 512),
    ])
    .unwrap();
    w.measured_graph_durations(&graphs).unwrap();
    let _hw = w.admit(spec(384, 4)).unwrap();
    init(&mut w, 1);
    assert!(
        w.plan_packed_prefill(GraphKind::Prefill, 4, 256, 512)
            .is_none(),
        "prompt ending within terminal_prefill_window must not run on non-terminal packed Prefill"
    );
    assert!(
        w.plan_packed_prefill(GraphKind::TerminalPrefill, 4, 256, 512)
            .is_some()
    );
}

#[test]
fn plan_decode_shape_rotates_slots_by_last_use_without_starving_high_slots() {
    let mut s = scheduler(3, 64, 0);
    let h0 = s.admit(spec(64, 8)).unwrap();
    let h1 = s.admit(spec(64, 8)).unwrap();
    let h2 = s.admit(spec(64, 8)).unwrap();
    let mut fence = 1u64;
    for h in [h0, h1, h2] {
        let step = s.phase_plan(GraphKind::Init, Some(h));
        s.commit(&step, Fence(fence)).unwrap();
        let recs = state_records(&s, &step, fence);
        s.complete(Fence(fence), &recs, Default::default()).unwrap();
        fence += 1;
        let pf = s.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
        s.commit(&pf, Fence(fence)).unwrap();
        s.complete(
            Fence(fence),
            &records(pf.lanes[0].request, fence, 64, 1, 10, 1),
            Default::default(),
        )
        .unwrap();
        fence += 1;
    }
    assert_eq!(s.request(h0).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(h1).unwrap().phase, RequestPhase::Decode);
    assert_eq!(s.request(h2).unwrap().phase, RequestPhase::Decode);
    let mut counts = [0usize; 3];
    for _ in 0..6 {
        let dec = s.plan_decode_shape(2).unwrap();
        assert_eq!(dec.lanes.len(), 2);
        // Lanes remain sorted in ascending slot order.
        assert!(dec.lanes[0].request.slot < dec.lanes[1].request.slot);
        s.commit(&dec, Fence(fence)).unwrap();
        let mut recs = vec![CompletionRecord::default(); 4];
        for lane in &dec.lanes {
            let slot = lane.request.slot as usize;
            counts[slot] += 1;
            let req = s.request(lane.request).unwrap();
            recs[slot] = records(
                lane.request,
                fence,
                (req.consumed_tokens + 1) as i64,
                (req.generated_tokens + 1) as i64,
                11,
                1,
            )[slot]
                .clone();
        }
        s.complete(Fence(fence), &recs, Default::default()).unwrap();
        fence += 1;
    }
    assert_eq!(counts, [4, 4, 4], "every decode slot must make equal progress");
}

#[test]
fn plan_single_prefill_guards_standalone_full_main_and_prioritizes_prompt_completion() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_single = |kind: GraphKind, width: usize| GraphDescriptor {
        name: format!("{kind:?}-1x{width}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: 1,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    // Catalog with standalone FullMainOnly Prefill(256) + paired Prefill/TerminalPrefill(512),
    // matching `scheduler()`'s `prefill_chunk_size = 512`.
    let mut s = scheduler(4, 256, 8);
    s.prefill_graphs(&[256, 512]).unwrap();
    s.terminal_prefill_graphs(&[512]).unwrap();
    let mut graphs = tests::duration_graphs(4);
    for (kind, width) in [
        (GraphKind::Prefill, 256),
        (GraphKind::Prefill, 512),
        (GraphKind::TerminalPrefill, 512),
    ] {
        if !graphs.iter().any(|g| {
            g.kind == kind
                && g.batch_capacity == 1
                && g.token_capacity == width
                && g.packed_token_capacity == 0
        }) {
            graphs.push(make_single(kind, width));
        }
    }
    s.measured_graph_durations(&graphs).unwrap();

    // 1. Slot 0 has a 900-token prompt (needs EncoderOnly Prefill(512) since 900 - 512 = 388 > 256);
    //    Slot 1 has a 180-token prompt fitting standalone FullMainOnly Prefill(256).
    //    `plan_single_prefill(Prefill, 256)` must select Slot 1 (180 tokens) rather than slicing
    //    a 256-token sliver off Slot 0.
    let h_long = s.admit(spec(900, 4)).unwrap();
    let h_short = s.admit(spec(180, 4)).unwrap();
    init(&mut s, 1);
    let summary = s.dp_ep_ready_summary();
    assert_eq!(summary.ready_encoder_prefill_lanes, 1);
    assert_eq!(summary.max_encoder_single_prefill_tokens, 512);
    assert_eq!(summary.ready_terminal_prefill_lanes, 1);
    assert_eq!(summary.max_terminal_single_prefill_tokens, 180);

    let p256 = s
        .plan_single_prefill(GraphKind::Prefill, 256)
        .expect("standalone Prefill(256) must select fitting 180-token prompt");
    assert_eq!(p256.lanes[0].request, h_short);
    assert_eq!(p256.lanes[0].tokens, 180);

    // 2. When Slot 1 completes and only Slot 0 (900 tokens) remains, standalone Prefill(256)
    //    must refuse to slice Slot 0 because larger Prefill(512) covers more work.
    s.commit(&p256, Fence(2)).unwrap();
    s.complete(
        Fence(2),
        &records(h_short, 2, 180, 1, 7, 1),
        Default::default(),
    )
    .unwrap();
    assert!(
        s.plan_single_prefill(GraphKind::Prefill, 256).is_none(),
        "standalone FullMainOnly Prefill(256) must not chop partial chunks off a 900-token prompt"
    );
    let p512 = s
        .plan_single_prefill(GraphKind::Prefill, 512)
        .expect("EncoderOnly Prefill(512) must cover the 900-token prompt");
    assert_eq!(p512.lanes[0].request, h_long);
    assert_eq!(p512.lanes[0].tokens, 512);
    // Advance h_long by 512 tokens so `deferred_prefill = true` with 388 tokens remaining, then
    // verify `deferred_prefill` tail is still rejected by Prefill(256) and uses TerminalPrefill(512).
    s.commit(&p512, Fence(3)).unwrap();
    s.complete(
        Fence(3),
        &records(h_long, 3, 512, 0, -1, 1),
        Default::default(),
    )
    .unwrap();
    assert!(s.request(h_long).unwrap().deferred_prefill);
    assert!(s.plan_single_prefill(GraphKind::Prefill, 256).is_none());
    let term_tail = s
        .plan_single_prefill(GraphKind::TerminalPrefill, 512)
        .expect("deferred_prefill tail must still use TerminalPrefill");
    assert_eq!(term_tail.lanes[0].request, h_long);
    assert_eq!(term_tail.lanes[0].tokens, 388);
    s.cancel(h_long).unwrap();
    s.cancel(h_short).unwrap();

    // 3. Prompt completion priority: when Slot 0 has a larger non-prompt-completing chunk
    //    (`prompt = 700`, `work = 512`, `prefers = true` for TerminalPrefill since 700 - 512 <= 256,
    //    `completes_prompt = false`) and Slot 1 has only a 2-token prompt-completing tail
    //    (`prompt = 514`, `consumed = 512`, `work = 2`, `completes_prompt = true`),
    //    `plan_single_prefill` must finish Slot 1 first so it enters Decode immediately.
    let h_mid = s.admit(spec(700, 4)).unwrap();
    let h_tail = s.admit(spec(514, 4)).unwrap();
    init(&mut s, 4);
    // Advance h_tail by 512 tokens first so only 2 tokens remain before prompt completion.
    let tail_chunk0 = ScheduledPlan {
        step: ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::TerminalPrefill,
            batch_capacity: 1,
            token_capacity: 512,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![ScheduledLane {
                request: h_tail,
                start_position: 0,
                tokens: 512,
            }],
            requires_feedback: true,
        },
        ..s.plan_single_prefill(GraphKind::TerminalPrefill, 512).unwrap()
    };
    let mut tail_chunk0 = tail_chunk0;
    tail_chunk0.epochs = vec![s.request(h_tail).unwrap().epoch];
    s.commit(&tail_chunk0, Fence(5)).unwrap();
    s.complete(
        Fence(5),
        &records(h_tail, 5, 512, 0, -1, 1),
        Default::default(),
    )
    .unwrap();

    let next = s
        .plan_single_prefill(GraphKind::TerminalPrefill, 512)
        .expect("expected TerminalPrefill plan");
    assert_eq!(
        next.lanes[0].request, h_tail,
        "2-token prompt-completing tail must beat larger non-prompt-completing chunk on {h_mid:?}"
    );
    assert_eq!(next.lanes[0].tokens, 2);
}


#[test]
fn multi_chunk_deferred_prefill_stays_encoder_only_until_terminal_chunk() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_single = |kind: GraphKind, width: usize| GraphDescriptor {
        name: format!("{kind:?}-1x{width}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: 1,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    // Case A: Paired single-lane Prefill and TerminalPrefill at [256, 512].
    // A 1,600-token prompt spans four chunks (512, 512, 512, 64). Setting
    // `deferred_prefill = true` after chunk 0 must keep non-terminal chunks 1 and 2
    // on EncoderOnly `GraphKind::Prefill` until chunk 3 fits in `max_terminal = 512`.
    let mut s = scheduler(2, 256, 0);
    s.prefill_graphs(&[256, 512]).unwrap();
    s.terminal_prefill_graphs(&[256, 512]).unwrap();
    let mut graphs = tests::duration_graphs(2);
    for width in [256, 512] {
        for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
            if !graphs.iter().any(|g| {
                g.kind == kind
                    && g.batch_capacity == 1
                    && g.token_capacity == width
                    && g.packed_token_capacity == 0
            }) {
                graphs.push(make_single(kind, width));
            }
        }
    }
    s.measured_graph_durations(&graphs).unwrap();

    let h = s.admit(spec(1600, 4)).unwrap();
    init(&mut s, 1);

    let mut fence = 2u64;
    for chunk_idx in 0..3 {
        let summary = s.dp_ep_ready_summary();
        assert_eq!(
            summary.ready_encoder_prefill_lanes, 1,
            "chunk {chunk_idx} should be classified as encoder-only prefill (deferred_prefill={})",
            s.request(h).unwrap().deferred_prefill
        );
        assert_eq!(
            summary.ready_terminal_prefill_lanes, 0,
            "chunk {chunk_idx} must not be forced onto terminal prefill"
        );
        let plan = s
            .plan_single_prefill(GraphKind::Prefill, 512)
            .unwrap_or_else(|| {
                panic!(
                    "chunk {chunk_idx} should schedule on non-terminal Prefill(512) (deferred_prefill={})",
                    s.request(h).unwrap().deferred_prefill
                )
            });
        assert_eq!(plan.kind, GraphKind::Prefill);
        assert_eq!(plan.lanes[0].tokens, 512);
        s.commit(&plan, Fence(fence)).unwrap();
        let consumed = ((chunk_idx + 1) * 512) as i64;
        s.complete(
            Fence(fence),
            &records(h, fence, consumed, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
        assert!(
            s.request(h).unwrap().deferred_prefill,
            "non-terminal chunk {chunk_idx} should leave deferred_prefill set"
        );
        fence += 1;
    }

    // Final chunk (64 tokens remaining <= max_terminal 512) requires TerminalPrefill.
    let final_summary = s.dp_ep_ready_summary();
    assert_eq!(final_summary.ready_encoder_prefill_lanes, 0);
    assert_eq!(final_summary.ready_terminal_prefill_lanes, 1);
    assert!(
        s.plan_single_prefill(GraphKind::Prefill, 256).is_none(),
        "final chunk must not schedule on non-terminal Prefill"
    );
    let final_plan = s
        .plan_single_prefill(GraphKind::TerminalPrefill, 256)
        .expect("final chunk must schedule on TerminalPrefill(256)");
    assert_eq!(final_plan.lanes[0].tokens, 64);

    // Case B: Unpaired standalone Prefill (no TerminalPrefill twin) is FullMainOnly,
    // so dp_ep_ready_summary must not classify it into ready_encoder_prefill_*.
    let mut standalone = scheduler(2, 256, 0);
    standalone.prefill_graphs(&[256, 512]).unwrap();
    standalone.measured_graph_durations(&graphs).unwrap();
    let _hs = standalone.admit(spec(1600, 4)).unwrap();
    init(&mut standalone, 1);
    let standalone_summary = standalone.dp_ep_ready_summary();
    assert_eq!(standalone_summary.ready_encoder_prefill_lanes, 0);
    assert_eq!(standalone_summary.ready_terminal_prefill_lanes, 1);
}

#[cfg(feature = "server")]
#[test]
fn coordinated_early_finish_mask_covers_slots_above_64() {
    use crate::execution::{GraphDescriptor, LaneMask, SamplingMode};

    let page_tokens = 4usize;
    let total_pages = 74u32;
    let limits = SchedulerLimits {
        request_slots: 128,
        max_active: 128,
        max_sequence_tokens: 512,
        prefill_chunk_size: 64,
        pages: total_pages,
        snapshots: 0,
    };
    let mut caps = scheduler(2, 16, 0).capabilities;
    caps.page_tokens = page_tokens;
    caps.completion_token_capacity = 1;
    let mut s = RequestScheduler::new([7u8; 32], limits, caps).unwrap();
    let graphs = vec![
        GraphDescriptor {
            name: "init-128".into(),
            kind: GraphKind::Init,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: 128,
            token_capacity: 1,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 1_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        },
        GraphDescriptor {
            name: "prefill-64".into(),
            kind: GraphKind::Prefill,
            sampling_mode: SamplingMode::General,
            handle: 2,
            batch_capacity: 1,
            token_capacity: 64,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 1_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        },
        GraphDescriptor {
            name: "decode-1".into(),
            kind: GraphKind::Decode,
            sampling_mode: SamplingMode::General,
            handle: 3,
            batch_capacity: 1,
            token_capacity: 1,
            prefill_capacity: 0,
            packed_token_capacity: 0,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 1_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        },
    ];
    s.graph_durations(&graphs).unwrap();
    s.prefill_graphs(&[64]).unwrap();

    // Occupy slots 0..70 so the target growable decode request lands in slot 70 (> 64).
    let mut placeholders = Vec::with_capacity(70);
    for _ in 0..70 {
        placeholders.push(s.admit(spec(1, 1)).unwrap());
    }
    let mut target_spec = spec(1, total_pages * (page_tokens as u32) + 8);
    target_spec.growable_output = true;
    let target = s.admit(target_spec).unwrap();
    assert_eq!(target.slot, 70);
    for h in placeholders {
        s.cancel(h).unwrap();
    }

    // Initialize and prefill slot 70, then decode under coordinated preemption until its next
    // decode horizon exceeds `limits.pages`.
    let make_records = |handle: RequestHandle, fence: u64, consumed: i64, generated: i64, token: i64| {
        let mut out = vec![CompletionRecord::default(); 128];
        out[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: consumed,
            generated_tokens: generated,
            token_id: token,
            status: 1,
            error_code: 0,
            reserved: 0,
            vector: None,
        };
        out
    };
    let mut fence = 1u64;
    let init_step = s.plan_rank_local().unwrap();
    s.commit(&init_step, Fence(fence)).unwrap();
    s.complete(Fence(fence), &make_records(target, fence, 0, 0, -1), Default::default())
        .unwrap();
    fence += 1;

    let pf = s.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
    s.commit(&pf, Fence(fence)).unwrap();
    s.complete(Fence(fence), &make_records(target, fence, 1, 1, 42), Default::default())
        .unwrap();
    fence += 1;

    s.set_coordinated_preemption(true).unwrap();
    let mut consumed = 1i64;
    let mut generated = 1i64;
    let pressure = loop {
        let pressure = s.inspect_reservation_pressure().unwrap();
        if !pressure.finish_early_mask.is_empty() {
            break pressure;
        }
        let step = s.plan_decode_shape(1).unwrap();
        s.commit(&step, Fence(fence)).unwrap();
        consumed += 1;
        generated += 1;
        s.complete(
            Fence(fence),
            &make_records(target, fence, consumed, generated, 42),
            Default::default(),
        )
        .unwrap();
        fence += 1;
        assert!(
            consumed <= (total_pages as i64) * (page_tokens as i64) + 4,
            "expected finish_early_mask once slot 70 exceeds total_pages"
        );
    };
    assert_eq!(pressure.finish_early_mask, LaneMask::default().with(70));
    s.apply_coordinated_pressure(pressure.finish_early_mask, None)
        .unwrap();
    assert_eq!(s.request(target).unwrap().phase, RequestPhase::Finishing);
    assert_eq!(s.stats().preemptions, 0);
}

#[test]
fn split_speculative_packed_grammar_width_swap_prepare_pages_and_retarget() {
    let make_graph = |name: &str, kind: GraphKind, b: usize, w: usize, p: usize, d: usize, conf: usize| {
        crate::execution::GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: b,
            token_capacity: w,
            prefill_capacity: 0,
            packed_token_capacity: p,
            draft_tokens: d,
            confidence_width: conf,
            estimated_duration_ns: 1_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    };
    let graphs = vec![
        make_graph("init", GraphKind::Init, 1, 1, 0, 0, 0),
        make_graph("snapshot", GraphKind::Snapshot, 1, 1, 0, 0, 0),
        make_graph("prefill64", GraphKind::Prefill, 1, 64, 0, 0, 0),
        make_graph("speculative1x1", GraphKind::Speculative, 1, 1, 1, 0, 0),
        make_graph("packed-proposal1x8-drafts7", GraphKind::Speculative, 1, 8, 1, 7, 7),
        make_graph("packed-verify1x8-drafts7-tokens2", GraphKind::Speculative, 1, 8, 2, 7, 0),
        make_graph("packed-verify1x8-drafts7-tokens8", GraphKind::Speculative, 1, 8, 8, 7, 0),
    ];

    let limits = SchedulerLimits {
        request_slots: 2,
        max_active: 2,
        max_sequence_tokens: 256,
        prefill_chunk_size: 64,
        pages: 16,
        snapshots: 2,
    };
    let mut caps = scheduler(2, 16, 2).capabilities;
    caps.completion_token_capacity = 8;
    caps.vocabulary = 128;
    caps.page_tokens = 8;
    caps.vision = crate::model::VisionCapabilities::disabled();
    caps.draft_pages_per_request = 1;
    caps.completion_inputs = Vec::new();
    caps.speculative_allocations = vec![
        (1, 7, 8, 2, crate::execution::PrefixAllocation::Gpu),
        (1, 7, 8, 8, crate::execution::PrefixAllocation::Gpu),
    ];
    caps.state_rows_per_request = Some(1);
    caps.core_parameters = Vec::new();

    let mut wide = RequestScheduler::new([1u8; 32], limits, caps.clone()).unwrap();
    wide.graph_durations(&graphs).unwrap();
    wide.enable_speculation(&[1, 8]).unwrap();
    wide.prefill_graphs(&[64]).unwrap();
    wide.speculative_graphs(&[(1, 1), (1, 8)]).unwrap();
    assert!(wide.set_packed_grammar_shapes(&[(1, 7, 8, 8, 9)]).is_err());
    assert!(wide.set_packed_grammar_shapes(&[(1, 7, 8, 8, 0)]).is_err());
    assert!(
        wide.set_packed_grammar_shapes(&[(1, 7, 8, 8, 4), (1, 7, 8, 8, 8)])
            .is_err()
    );
    wide.set_packed_grammar_shapes(&[(1, 7, 8, 2, 8), (1, 7, 8, 8, 8)])
        .unwrap();
    assert_eq!(wide.packed_grammar_width_for_shape(1, 7, 8, 8), 8);
    assert_eq!(wide.packed_grammar_width_for_shape(1, 7, 8, 2), 8);
    assert_eq!(wide.packed_grammar_width_for_shape(2, 7, 8, 16), 0);

    let mut narrow = RequestScheduler::new([1u8; 32], limits, caps).unwrap();
    narrow.graph_durations(&graphs).unwrap();
    narrow.enable_speculation(&[1, 8]).unwrap();
    narrow.prefill_graphs(&[64]).unwrap();
    narrow.speculative_graphs(&[(1, 1), (1, 8)]).unwrap();
    narrow.set_packed_grammar_shapes(&[]).unwrap();
    assert_eq!(narrow.packed_grammar_width_for_shape(1, 7, 8, 8), 0);

    let mut narrow_cat = narrow.into_catalog();
    wide.swap_catalog(&mut narrow_cat).unwrap();
    assert_eq!(wide.packed_grammar_width_for_shape(1, 7, 8, 8), 0);
    wide.swap_catalog(&mut narrow_cat).unwrap();
    assert_eq!(wide.packed_grammar_width_for_shape(1, 7, 8, 8), 8);

    // Admit a grammar-constrained request positioned at a page boundary (15 tokens, page_tokens=8
    // -> 2 pages initially, 8-token decode horizon reaches 23 -> requires promoting 1 extra page).
    let mut gspec = spec(15, 16);
    gspec.grammar_constrained = true;
    let handle = wide.admit(gspec).unwrap();
    assert!(
        wide.set_packed_grammar_shapes(&[(1, 7, 8, 8, 4)]).is_err(),
        "cannot change packed grammar shapes post-admission"
    );
    init(&mut wide, 1);
    let pf = wide.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
    wide.commit(&pf, Fence(2)).unwrap();
    wide.complete(Fence(2), &records(handle, 2, 15, 1, 7, 1), Default::default()).unwrap();
    let mut next_fence = 3u64;
    while let Some(local) = wide.plan_rank_local() {
        wide.commit(&local, Fence(next_fence)).unwrap();
        let recs = state_records(&wide, &local, next_fence);
        wide.complete(Fence(next_fence), &recs, Default::default()).unwrap();
        next_fence += 1;
    }

    // With packed_grammar_width = 8, grammar lane lifts to width 8; swapping to narrow (width = 0)
    // clamps grammar lane back to width 1 without leaking state.
    let summary_wide = wide.dp_ep_ready_summary();
    assert_eq!(summary_wide.max_decode_width, 8);
    wide.swap_catalog(&mut narrow_cat).unwrap();
    assert_eq!(wide.dp_ep_ready_summary().max_decode_width, 1);
    wide.swap_catalog(&mut narrow_cat).unwrap();
    assert_eq!(wide.dp_ep_ready_summary().max_decode_width, 8);

    // Plan for max verifier (packed=8), promote pages ahead of SplitProposal, then retarget to packed=2.
    let mut plan = wide.plan_speculative_shape(1, 8, 7, 8).unwrap();
    assert_eq!(plan.lanes[0].tokens, 8);
    let pages_before = wide.request(handle).unwrap().private_pages.len();
    wide.prepare_step_pages(&mut plan).unwrap();
    let pages_after = wide.request(handle).unwrap().private_pages.len();
    assert!(pages_after > pages_before, "prepare_step_pages must promote page for 8-token horizon");

    let verify_plan = wide.retarget_split_verify(&plan, 1, 7, 2).unwrap();
    assert_eq!(verify_plan.packed_token_capacity, 2);
    assert!(verify_plan.requires_feedback);
    assert!(wide.speculative_duration_ns(1, 8, 7, 2).is_some());
    assert!(wide.retarget_split_verify(&plan, 1, 7, 99).is_err());

    wide.commit(&verify_plan, Fence(next_fence)).unwrap();
    assert_eq!(
        wide.request(handle).unwrap().private_pages.len(),
        pages_after,
        "commit after prepare_step_pages must not double-allocate pages"
    );
}

#[test]
fn retarget_split_verify_locked_enforces_agreed_lengths_and_host_budget() {
    let make_graph = |name: &str, kind: GraphKind, b: usize, w: usize, p: usize, d: usize, conf: usize| {
        crate::execution::GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: b,
            token_capacity: w,
            prefill_capacity: 0,
            packed_token_capacity: p,
            draft_tokens: d,
            confidence_width: conf,
            estimated_duration_ns: 1_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    };
    let graphs = vec![
        make_graph("init", GraphKind::Init, 2, 1, 0, 0, 0),
        make_graph("snapshot", GraphKind::Snapshot, 2, 1, 0, 0, 0),
        make_graph("prefill64", GraphKind::Prefill, 1, 64, 0, 0, 0),
        make_graph("speculative2x1", GraphKind::Speculative, 2, 1, 2, 0, 0),
        make_graph("packed-proposal2x8-drafts7", GraphKind::Speculative, 2, 8, 2, 7, 7),
        make_graph("packed-verify2x8-drafts7-tokens4", GraphKind::Speculative, 2, 8, 4, 7, 0),
        make_graph("packed-verify2x8-drafts7-tokens16", GraphKind::Speculative, 2, 8, 16, 7, 0),
    ];
    let limits = SchedulerLimits {
        request_slots: 2,
        max_active: 2,
        max_sequence_tokens: 256,
        prefill_chunk_size: 64,
        pages: 16,
        snapshots: 2,
    };
    let mut caps = scheduler(2, 16, 2).capabilities;
    caps.completion_token_capacity = 8;
    caps.vocabulary = 128;
    caps.page_tokens = 8;
    caps.vision = crate::model::VisionCapabilities::disabled();
    caps.draft_pages_per_request = 1;
    caps.completion_inputs = Vec::new();
    // P=4 uses Host allocation (sum <= 4); P=16 uses Gpu allocation (per-lane ceilings allowed).
    caps.speculative_allocations = vec![
        (2, 7, 8, 4, crate::execution::PrefixAllocation::Host),
        (2, 7, 8, 16, crate::execution::PrefixAllocation::Gpu),
    ];
    caps.state_rows_per_request = Some(1);
    caps.core_parameters = Vec::new();

    let mut sched = RequestScheduler::new([1u8; 32], limits, caps).unwrap();
    sched.graph_durations(&graphs).unwrap();
    sched.enable_speculation(&[1, 8]).unwrap();
    sched.prefill_graphs(&[64]).unwrap();
    sched.speculative_graphs(&[(2, 1), (2, 8)]).unwrap();

    let h0 = sched.admit(spec(8, 16)).unwrap();
    let h1 = sched.admit(spec(8, 16)).unwrap();
    init(&mut sched, 1);
    let mut fence = 2u64;
    for h in [h0, h1] {
        let pf = sched.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
        sched.commit(&pf, Fence(fence)).unwrap();
        sched
            .complete(Fence(fence), &records(h, fence, 8, 1, 7, 1), Default::default())
            .unwrap();
        fence += 1;
        while let Some(local) = sched.plan_rank_local() {
            sched.commit(&local, Fence(fence)).unwrap();
            let recs = state_records(&sched, &local, fence);
            sched.complete(Fence(fence), &recs, Default::default()).unwrap();
            fence += 1;
        }
    }

    let mut plan = sched.plan_speculative_shape(2, 8, 7, 16).unwrap();
    assert_eq!(plan.lanes.len(), 2);
    assert_eq!(plan.lanes[0].tokens, 8);
    assert_eq!(plan.lanes[1].tokens, 8);
    sched.prepare_step_pages(&mut plan).unwrap();

    // Host allocation: exact agreed lengths within packed capacity succeed without recomputing.
    let locked_host = sched
        .retarget_split_verify_locked(&plan, 2, 7, 4, &[1, 3])
        .unwrap();
    assert_eq!(locked_host.lanes[0].tokens, 1);
    assert_eq!(locked_host.lanes[1].tokens, 3);

    // Reject mismatched lane count, zero length, > ceiling, and Host sum > packed_token_capacity.
    assert!(sched.retarget_split_verify_locked(&plan, 2, 7, 4, &[2]).is_err());
    assert!(sched.retarget_split_verify_locked(&plan, 2, 7, 4, &[0, 4]).is_err());
    assert!(sched.retarget_split_verify_locked(&plan, 2, 7, 16, &[9, 1]).is_err());
    assert!(sched.retarget_split_verify_locked(&plan, 2, 7, 4, &[3, 2]).is_err());

    // Gpu allocation: per-lane ceilings summing up to 2 * 8 succeed.
    let locked_gpu = sched
        .retarget_split_verify_locked(&plan, 2, 7, 16, &[8, 8])
        .unwrap();
    assert_eq!(locked_gpu.lanes[0].tokens, 8);
    assert_eq!(locked_gpu.lanes[1].tokens, 8);
}

#[test]
fn retarget_split_verify_and_packed_grammar_cover_slots_above_64() {
    let make_graph =
        |name: &str, kind: GraphKind, b: usize, w: usize, p: usize, d: usize, conf: usize| {
            crate::execution::GraphDescriptor {
                name: name.into(),
                kind,
                sampling_mode: crate::execution::SamplingMode::General,
                handle: 1,
                batch_capacity: b,
                token_capacity: w,
                prefill_capacity: 0,
                packed_token_capacity: p,
                draft_tokens: d,
                confidence_width: conf,
                estimated_duration_ns: 1_000,
                input_bindings: Vec::new(),
                tuned_bindings: Vec::new(),
            }
        };
    let graphs = vec![
        make_graph("init", GraphKind::Init, 128, 1, 0, 0, 0),
        make_graph("snapshot", GraphKind::Snapshot, 128, 1, 0, 0, 0),
        make_graph("prefill64", GraphKind::Prefill, 1, 64, 0, 0, 0),
        make_graph("speculative2x1", GraphKind::Speculative, 2, 1, 2, 0, 0),
        make_graph(
            "speculative128x1",
            GraphKind::Speculative,
            128,
            1,
            128,
            0,
            0,
        ),
        make_graph(
            "packed-proposal2x8-drafts7",
            GraphKind::Speculative,
            2,
            8,
            2,
            7,
            7,
        ),
        make_graph(
            "packed-verify2x8-drafts7-tokens4",
            GraphKind::Speculative,
            2,
            8,
            4,
            7,
            0,
        ),
        make_graph(
            "packed-verify2x8-drafts7-tokens12",
            GraphKind::Speculative,
            2,
            8,
            12,
            7,
            0,
        ),
        make_graph(
            "packed-verify2x8-drafts7-tokens16",
            GraphKind::Speculative,
            2,
            8,
            16,
            7,
            0,
        ),
        make_graph(
            "packed-proposal128x8-drafts7",
            GraphKind::Speculative,
            128,
            8,
            128,
            7,
            7,
        ),
        make_graph(
            "packed-verify128x8-drafts7-tokens256",
            GraphKind::Speculative,
            128,
            8,
            256,
            7,
            0,
        ),
    ];
    let limits = SchedulerLimits {
        request_slots: 128,
        max_active: 128,
        max_sequence_tokens: 256,
        prefill_chunk_size: 64,
        pages: 512,
        snapshots: 0,
    };
    let mut caps = scheduler(2, 16, 0).capabilities;
    caps.completion_token_capacity = 8;
    caps.vocabulary = 128;
    caps.page_tokens = 8;
    caps.vision = crate::model::VisionCapabilities::disabled();
    caps.draft_pages_per_request = 1;
    caps.completion_inputs = Vec::new();
    // P=4 and P=12 use Host prefix allocation; P=16 uses Gpu allocation.
    caps.speculative_allocations = vec![
        (2, 7, 8, 4, crate::execution::PrefixAllocation::Host),
        (2, 7, 8, 12, crate::execution::PrefixAllocation::Host),
        (2, 7, 8, 16, crate::execution::PrefixAllocation::Gpu),
        (128, 7, 8, 256, crate::execution::PrefixAllocation::Host),
    ];
    caps.state_rows_per_request = Some(1);
    caps.core_parameters = Vec::new();

    let mut sched = RequestScheduler::new([2u8; 32], limits, caps).unwrap();
    sched.graph_durations(&graphs).unwrap();
    sched.enable_speculation(&[1, 8]).unwrap();
    sched.prefill_graphs(&[64]).unwrap();
    sched
        .speculative_graphs(&[(2, 1), (2, 8), (128, 1), (128, 8)])
        .unwrap();
    // Bind packed_grammar_mask on B=2 P=4, P=16 and B=128 P=256 (> 64 batch), leaving B=2 P=12 unbound.
    sched
        .set_packed_grammar_shapes(&[(2, 7, 8, 4, 8), (2, 7, 8, 16, 8), (128, 7, 8, 256, 8)])
        .unwrap();
    assert_eq!(sched.packed_grammar_width_for_shape(128, 7, 8, 256), 8);

    // Occupy slots 0..70, then admit plain slot 70 and grammar-constrained slot 71, then cancel 0..70
    // so only slots >= 64 participate in split verification retargeting.
    let mut placeholders = Vec::new();
    for _ in 0..70 {
        placeholders.push(sched.admit(spec(8, 16)).unwrap());
    }
    let plain = sched.admit(spec(8, 16)).unwrap();
    let mut gspec = spec(8, 16);
    gspec.grammar_constrained = true;
    let grammar = sched.admit(gspec).unwrap();
    assert_eq!(plain.slot, 70);
    assert_eq!(grammar.slot, 71);
    for h in placeholders {
        sched.cancel(h).unwrap();
    }

    let make_records =
        |handle: RequestHandle, fence: u64, consumed: i64, generated: i64, token: i64| {
            let mut out = vec![CompletionRecord::default(); 128];
            out[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: consumed,
                generated_tokens: generated,
                token_id: token,
                status: 1,
                error_code: 0,
                reserved: 0,
                vector: None,
            };
            out
        };

    let mut fence = 1u64;
    let init_step = sched.plan_rank_local().unwrap();
    sched.commit(&init_step, Fence(fence)).unwrap();
    let mut init_recs = vec![CompletionRecord::default(); 128];
    for h in [plain, grammar] {
        init_recs[h.slot as usize] = CompletionRecord {
            generation: h.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: 0,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            error_code: 0,
            reserved: 0,
            vector: None,
        };
    }
    sched
        .complete(Fence(fence), &init_recs, Default::default())
        .unwrap();
    fence += 1;

    for h in [plain, grammar] {
        let pf = sched.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
        sched.commit(&pf, Fence(fence)).unwrap();
        sched
            .complete(
                Fence(fence),
                &make_records(h, fence, 8, 1, 7),
                Default::default(),
            )
            .unwrap();
        fence += 1;
        while let Some(local) = sched.plan_rank_local() {
            sched.commit(&local, Fence(fence)).unwrap();
            let recs = state_records(&sched, &local, fence);
            sched.complete(Fence(fence), &recs, Default::default()).unwrap();
            fence += 1;
        }
    }

    let mut plan = sched.plan_speculative_shape(2, 8, 7, 16).unwrap();
    assert_eq!(plan.lanes.len(), 2);
    assert_eq!(plan.lanes[0].request, plain);
    assert_eq!(plan.lanes[1].request, grammar);
    assert_eq!(plan.lanes[0].tokens, 8);
    assert_eq!(plan.lanes[1].tokens, 8);
    sched.prepare_step_pages(&mut plan).unwrap();

    // Tight Host-allocated bound shape (P=4 < 8+8): forces prefix_lengths_with_values across
    // LaneMask bits 70 & 71 without u64 shift overflow, allocating exact budget 4 across both.
    let retarget_tight = sched.retarget_split_verify(&plan, 2, 7, 4).unwrap();
    assert_eq!(
        retarget_tight.lanes[0].tokens + retarget_tight.lanes[1].tokens,
        4
    );
    assert!(retarget_tight.lanes[0].tokens >= 1 && retarget_tight.lanes[1].tokens >= 1);

    // Host-allocated unbound shape (P=12): grammar slot 71 clamps back to 1 while plain slot 70 stays 8.
    let retarget_unbound = sched.retarget_split_verify(&plan, 2, 7, 12).unwrap();
    assert_eq!(retarget_unbound.lanes[0].tokens, 8);
    assert_eq!(retarget_unbound.lanes[1].tokens, 1);

    // Host-allocated B=128 bound shape (P=256): both slots >= 64 retain width 8.
    let retarget_wide = sched.retarget_split_verify(&plan, 128, 7, 256).unwrap();
    assert_eq!(retarget_wide.lanes[0].tokens, 8);
    assert_eq!(retarget_wide.lanes[1].tokens, 8);

    // Locked retarget on slots >= 64 enforces agreed lengths, Host budget, and per-shape grammar caps.
    let locked_bound = sched
        .retarget_split_verify_locked(&plan, 2, 7, 4, &[1, 3])
        .unwrap();
    assert_eq!(locked_bound.lanes[0].tokens, 1);
    assert_eq!(locked_bound.lanes[1].tokens, 3);
    assert!(
        sched
            .retarget_split_verify_locked(&plan, 2, 7, 12, &[5, 3])
            .is_err(),
        "unbound shape must reject grammar length > 1 on slot 71"
    );
    let locked_unbound = sched
        .retarget_split_verify_locked(&plan, 2, 7, 12, &[8, 1])
        .unwrap();
    assert_eq!(locked_unbound.lanes[0].tokens, 8);
    assert_eq!(locked_unbound.lanes[1].tokens, 1);
}

#[test]
fn cold_burst_late_prefix_rebind_skips_duplicate_prefill_and_frees_pages() {
    let make_graph = |name: &str, kind: GraphKind, b: usize, w: usize, p: usize| {
        crate::execution::GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: crate::execution::SamplingMode::General,
            handle: 1,
            batch_capacity: b,
            token_capacity: w,
            prefill_capacity: 0,
            packed_token_capacity: p,
            draft_tokens: 0,
            confidence_width: 0,
            estimated_duration_ns: 1_000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    };
    let graphs = vec![
        make_graph("init", GraphKind::Init, 16, 1, 0),
        make_graph("restore", GraphKind::Restore, 16, 1, 0),
        make_graph("snapshot", GraphKind::Snapshot, 16, 1, 0),
        make_graph("prefill64", GraphKind::Prefill, 1, 64, 0),
        make_graph("prefill256", GraphKind::Prefill, 1, 256, 0),
        make_graph("packed-prefill4x64-tokens256", GraphKind::Prefill, 4, 64, 256),
        make_graph("decode16", GraphKind::Decode, 16, 1, 0),
    ];
    let limits = SchedulerLimits {
        request_slots: 16,
        max_active: 16,
        max_sequence_tokens: 512,
        prefill_chunk_size: 256,
        pages: 256,
        snapshots: 8,
    };
    let mut caps = scheduler(2, 16, 2).capabilities;
    caps.page_tokens = 64;
    caps.vision = crate::model::VisionCapabilities::disabled();
    caps.draft_pages_per_request = 0;
    caps.completion_inputs = Vec::new();
    caps.speculative_allocations = Vec::new();
    caps.packed_prefill_query_limits = Vec::new();
    caps.state_rows_per_request = Some(1);
    caps.core_parameters = Vec::new();

    let mut sched = RequestScheduler::new([7u8; 32], limits, caps).unwrap();
    super::tests::permissive_checkpoint_costs(&mut sched, 16, None);
    sched.graph_durations(&graphs).unwrap();
    sched.prefill_graphs(&[64, 256]).unwrap();

    let make_prompt = |prefix_seed: u32, user_seed: u32| -> RequestSpec {
        let mut prompt: Vec<u32> = (0..192u32).map(|i| prefix_seed + i).collect();
        prompt.extend((0..64u32).map(|i| 10_000 + user_seed * 100 + i));
        RequestSpec {
            prompt,
            conditioning: Vec::new(),
            message_boundaries: vec![192],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        }
    };

    // Admit 8 cold requests sharing the same 192-token system prompt + 1 unrelated-prefix peer.
    let mut shared = Vec::new();
    for i in 0..8u32 {
        shared.push(sched.admit(make_prompt(100, i)).unwrap());
    }
    let unrelated = sched.admit(make_prompt(50_000, 99)).unwrap();

    let mut fence = 1u64;
    let complete_step = |s: &mut RequestScheduler, step: &ScheduledPlan, fence: u64| {
        let mut recs = vec![CompletionRecord::default(); 16];
        for lane in &step.lanes {
            let r = s.request(lane.request).unwrap();
            let end = lane.start_position + lane.tokens as u64;
            let emitted = usize::from(step.kind == GraphKind::Prefill && end == r.prompt_tokens as u64);
            recs[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: end as i64,
                generated_tokens: (r.generated_tokens as usize + emitted) as i64,
                token_id: if emitted > 0 { 42 } else { -1 },
                status: 1,
                error_code: 0,
                reserved: 0,
                vector: None,
            };
        }
        s.complete(Fence(fence), &recs, Default::default()).unwrap();
    };

    // All 9 cold sessions run Init together (matching production DP-EP cold-burst arrival).
    let init_plan = sched.plan_rank_local().unwrap();
    assert_eq!(init_plan.kind, GraphKind::Init);
    assert_eq!(init_plan.lanes.len(), 9);
    sched.commit(&init_plan, Fence(fence)).unwrap();
    complete_step(&mut sched, &init_plan, fence);
    fence += 1;

    // On chunk 1 (0..64 < cut 192), packed prefill selects the shared-prefix leader (slot 0)
    // and the distinct-prefix peer (slot 8), deferring all 7 unstarted duplicate followers.
    let packed = sched
        .plan_packed_prefill(GraphKind::Prefill, 4, 64, 256)
        .unwrap();
    let packed_handles: Vec<RequestHandle> = packed.lanes.iter().map(|l| l.request).collect();
    assert_eq!(packed_handles, vec![shared[0], unrelated]);

    // Drive shared[0] alone through its 3 prefix chunks (0..64, 64..128, 128..192); verify
    // plan_single_prefill keeps selecting in-progress shared[0] on every chunk.
    for expected_start in [0u64, 64, 128] {
        let step = sched.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
        assert_eq!(step.lanes[0].request, shared[0]);
        assert_eq!(step.lanes[0].start_position, expected_start);
        assert_eq!(step.lanes[0].tokens, 64);
        sched.commit(&step, Fence(fence)).unwrap();
        complete_step(&mut sched, &step, fence);
        fence += 1;
    }

    // Leader now captures its 192-token message boundary snapshot.
    let free_before_publish = sched.free_page_count();
    let snap = sched.plan_rank_local().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    assert_eq!(snap.lanes[0].request, shared[0]);
    sched.commit(&snap, Fence(fence)).unwrap();
    complete_step(&mut sched, &snap, fence);
    fence += 1;

    // All 7 unstarted duplicate-prefix followers immediately rebind to Restore at 192 tokens,
    // releasing 3 reserved KV pages each (21 pages total) back to free_pages.
    let boundary_id = sched.request(shared[0]).unwrap().prefix().unwrap();
    assert_eq!(sched.free_page_count(), free_before_publish + 7 * 3);
    assert_eq!(sched.stats().cache_hits, 7);
    assert_eq!(sched.stats().reused_tokens, 7 * 192);
    for &follower in &shared[1..] {
        let req = sched.request(follower).unwrap();
        assert_eq!(req.phase, RequestPhase::Restore);
        assert_eq!(req.prefix(), Some(boundary_id));
        assert_eq!(req.prefix_tokens, 192);
        assert_eq!(req.consumed_tokens, 192);
        assert_eq!(req.scheduled_consumed, 192);
        assert_eq!(req.reused_prompt_tokens(), 192);
    }
    // Unrelated-prefix peer was untouched.
    let unrel_req = sched.request(unrelated).unwrap();
    assert_eq!(unrel_req.phase, RequestPhase::Prefill);
    assert_eq!(unrel_req.prefix(), None);
    assert_eq!(unrel_req.consumed_tokens, 0);

    // Batch-restore all 7 followers in one Restore wave, then verify they pack together
    // cleanly for their distinct 64-token user suffixes (192..256).
    let restore = sched.plan_rank_local().unwrap();
    assert_eq!(restore.kind, GraphKind::Restore);
    assert_eq!(restore.lanes.len(), 7);
    sched.commit(&restore, Fence(fence)).unwrap();
    complete_step(&mut sched, &restore, fence);
    fence += 1;

    let suffix_packed = sched
        .plan_packed_prefill(GraphKind::Prefill, 4, 64, 256)
        .unwrap();
    assert_eq!(suffix_packed.lanes.len(), 4);
    assert!(suffix_packed.lanes.iter().all(|l| l.start_position == 192 && l.tokens == 64));
    let _ = fence;
}

#[test]
fn late_prefix_rebind_guards_coordinated_preemption_and_ineligible_slots() {
    let mut sched = scheduler(4, 64, 4);
    super::tests::permissive_checkpoint_costs(&mut sched, 4, None);
    let make_req = |prompt_len: usize, boundary: usize, logprobs: bool| RequestSpec {
        prompt: (0..prompt_len as u32).collect(),
        conditioning: Vec::new(),
        message_boundaries: vec![boundary],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: logprobs,
        growable_output: false,
        preserve_message_anchor: false,
    };

    // Under coordinated_preemption (Narrow DP-EP lockstep), rank-local rebinding stays disabled.
    sched.set_coordinated_preemption(true).unwrap();
    let leader = sched.admit(make_req(128, 64, false)).unwrap();
    let narrow_peer = sched.admit(make_req(128, 64, false)).unwrap();
    let mut fence = 1u64;
    let init_step = sched.plan_rank_local().unwrap();
    sched.commit(&init_step, Fence(fence)).unwrap();
    let recs = state_records(&sched, &init_step, fence);
    sched.complete(Fence(fence), &recs, Default::default()).unwrap();
    fence += 1;

    let pf = sched.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
    assert_eq!(pf.lanes[0].request, leader);
    sched.commit(&pf, Fence(fence)).unwrap();
    sched
        .complete(
            Fence(fence),
            &records(leader, fence, 64, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    fence += 1;

    let snap = sched.plan_rank_local().unwrap();
    assert_eq!(snap.kind, GraphKind::Snapshot);
    sched.commit(&snap, Fence(fence)).unwrap();
    let recs = state_records(&sched, &snap, fence);
    sched.complete(Fence(fence), &recs, Default::default()).unwrap();
    assert_eq!(sched.request(narrow_peer).unwrap().phase, RequestPhase::Prefill);
    assert_eq!(sched.request(narrow_peer).unwrap().prefix(), None);
    assert_eq!(sched.stats().cache_hits, 0);

    // Disable coordinated_preemption; verify prompt_logprobs and exact-length prompts never rebind,
    // while an eligible strict-prefix peer DOES rebind on terminal retirement.
    let mut wide = scheduler(4, 64, 4);
    let chunk = wide.limits.prefill_chunk_size;
    wide.scored_prefill_graphs(&[64, chunk]).unwrap();
    wide.capabilities.completion_inputs = Vec::new();
    let mut scored_spec = make_req(128, 64, true);
    scored_spec.prompt_logprobs = true;
    let l = wide.admit(make_req(64, 64, false)).unwrap();
    let exact_peer = wide.admit(make_req(64, 64, false)).unwrap();
    let scored_peer = wide.admit(scored_spec).unwrap();
    let longer_peer = wide.admit(make_req(128, 64, false)).unwrap();

    let mut f = 1u64;
    let init_step = wide.plan_rank_local().unwrap();
    wide.commit(&init_step, Fence(f)).unwrap();
    let recs = state_records(&wide, &init_step, f);
    wide.complete(Fence(f), &recs, Default::default()).unwrap();
    f += 1;

    // Finish `l` (prompt 64 -> terminal checkpoint at 64).
    let pf = wide.plan_single_prefill(GraphKind::Prefill, 64).unwrap();
    assert_eq!(pf.lanes[0].request, l);
    wide.commit(&pf, Fence(f)).unwrap();
    wide.complete(Fence(f), &records(l, f, 64, 1, 7, 2), Default::default())
        .unwrap();
    f += 1;
    freeze(&mut wide, l, f);
    let terminal_id = wide.finish(l).unwrap().unwrap();

    // `longer_peer` (128 > 64) rebounds; `exact_peer` (64 == 64) and `scored_peer` do NOT.
    assert_eq!(wide.request(longer_peer).unwrap().phase, RequestPhase::Restore);
    assert_eq!(wide.request(longer_peer).unwrap().prefix(), Some(terminal_id));
    assert_eq!(wide.request(longer_peer).unwrap().reused_prompt_tokens(), 64);
    assert_eq!(wide.request(exact_peer).unwrap().phase, RequestPhase::Prefill);
    assert_eq!(wide.request(exact_peer).unwrap().prefix(), None);
    assert_eq!(wide.request(scored_peer).unwrap().phase, RequestPhase::Prefill);
    assert_eq!(wide.request(scored_peer).unwrap().prefix(), None);
}

#[test]
fn late_prefix_rebind_triggers_on_finish_inbound() {
    let mut sched = scheduler(4, 32, 4);
    let mut inbound_spec = spec(128, 2);
    inbound_spec.prompt = (0..128u32).collect();
    let mut waiting_spec = spec(128, 2);
    waiting_spec.prompt = (0..128u32).collect();
    waiting_spec.prompt[100] = 9999;

    // Admit cold waiting follower first, then admit a second request via host inbound restore at 64.
    let follower = sched.admit(waiting_spec).unwrap();
    let plan = sched.plan_admission(&inbound_spec).unwrap();
    let key = plan.history.key_at(64).unwrap();
    let inbound = InboundRequest {
        key,
        consumed_tokens: 64,
        pages: 1,
    };
    let admitted = sched.admit_planned(inbound_spec, plan, Some(inbound)).unwrap();
    let ticket = admitted.ticket.unwrap();
    assert_eq!(sched.request(follower).unwrap().phase, RequestPhase::Initialize);

    // Completing inbound restore publishes the 64-token GPU checkpoint and immediately rebinds
    // the cold waiting follower to Restore with 1 freed KV page.
    let free_before = sched.free_page_count();
    let failed = sched.finish_inbound(ticket.key, true).unwrap();
    assert!(failed.is_empty());
    let cp_id = sched.request(admitted.handle).unwrap().prefix().unwrap();
    let f_req = sched.request(follower).unwrap();
    assert_eq!(f_req.phase, RequestPhase::Restore);
    assert_eq!(f_req.prefix(), Some(cp_id));
    assert_eq!(f_req.prefix_tokens, 64);
    assert_eq!(f_req.reused_prompt_tokens(), 64);
    assert_eq!(sched.free_page_count(), free_before + 1);
    assert_eq!(sched.stats().cache_hits, 1);
    assert_eq!(sched.stats().reused_tokens, 64);
}

#[test]
fn prefill_proposal_plans_defer_checkpoint_quoting_and_match_eager_plans() {
    let mut sched = scheduler(4, 128, 8);
    let ranges: Vec<std::ops::Range<u32>> = (0..8).map(|i| (i * 4)..((i + 1) * 4)).collect();
    sched.share_snapshot_pages(&ranges).unwrap();
    sched
        .packed_prefill_graphs(&[
            (GraphKind::Prefill, 2, 64, 128),
            (GraphKind::TerminalPrefill, 2, 64, 128),
            (GraphKind::Prefill, 4, 128, 512),
            (GraphKind::TerminalPrefill, 4, 128, 512),
        ])
        .unwrap();
    super::tests::permissive_checkpoint_costs(&mut sched, 4, None);

    for i in 0..4u32 {
        let mut s = spec(128, 4);
        s.prompt = (0..128u32).map(|t| 1000 * (i + 1) + t).collect();
        s.message_boundaries = vec![64];
        sched.admit(s).unwrap();
    }
    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // Exact parity between eager plan_packed_prefill / plan_single_prefill and
    // proposal + into_scheduled_plan.
    for (kind, batch, tok, packed) in [
        (GraphKind::Prefill, 2, 64, 128),
        (GraphKind::TerminalPrefill, 2, 64, 128),
        (GraphKind::Prefill, 4, 128, 512),
    ] {
        let eager = sched.plan_packed_prefill(kind, batch, tok, packed);
        let lazy = sched
            .plan_packed_prefill_for_proposal(kind, batch, tok, packed)
            .map(|p| p.into_scheduled_plan(&sched));
        match (eager, lazy) {
            (Some(a), Some(b)) => {
                assert_eq!(a.step, b.step);
                assert_eq!(a.epochs, b.epochs);
                assert_eq!(a.estimated_duration_ns(), b.estimated_duration_ns());
                assert_eq!(a.checkpoint_plans.len(), b.checkpoint_plans.len());
                for (ca, cb) in a.checkpoint_plans.iter().zip(&b.checkpoint_plans) {
                    assert_eq!(ca.quote(), cb.quote());
                    assert_eq!(ca.wait_snapshots(), cb.wait_snapshots());
                    assert_eq!(ca.requires_feedback(), cb.requires_feedback());
                }
            }
            (None, None) => {}
            (a, b) => panic!("eager ({}) vs lazy ({}) mismatch", a.is_some(), b.is_some()),
        }
    }
    for (kind, cap) in [(GraphKind::Prefill, 64), (GraphKind::TerminalPrefill, 256)] {
        let eager = sched.plan_single_prefill(kind, cap);
        let lazy = sched
            .plan_single_prefill_for_proposal(kind, cap)
            .map(|p| p.into_scheduled_plan(&sched));
        match (eager, lazy) {
            (Some(a), Some(b)) => {
                assert_eq!(a.step, b.step);
                assert_eq!(a.checkpoint_plans.len(), b.checkpoint_plans.len());
                for (ca, cb) in a.checkpoint_plans.iter().zip(&b.checkpoint_plans) {
                    assert_eq!(ca.quote(), cb.quote());
                }
            }
            (None, None) => {}
            (a, b) => panic!("single eager ({}) vs lazy ({}) mismatch", a.is_some(), b.is_some()),
        }
    }
}

#[test]
fn wave_checkpoint_planning_scope_shares_selections_and_avoids_proposal_pool_clones() {
    let mut sched = scheduler(4, 256, 8);
    let ranges: Vec<std::ops::Range<u32>> = (0..8).map(|i| (i * 8)..((i + 1) * 8)).collect();
    sched.share_snapshot_pages(&ranges).unwrap();
    sched
        .packed_prefill_graphs(&[
            (GraphKind::Prefill, 2, 64, 128),
            (GraphKind::TerminalPrefill, 2, 64, 128),
            (GraphKind::Prefill, 4, 64, 256),
            (GraphKind::TerminalPrefill, 4, 64, 256),
            (GraphKind::Prefill, 4, 128, 512),
            (GraphKind::TerminalPrefill, 4, 128, 512),
        ])
        .unwrap();
    super::tests::permissive_checkpoint_costs(&mut sched, 4, None);

    for i in 0..4u32 {
        let mut s = spec(128, 4);
        s.prompt = (0..128u32).map(|t| 2000 * (i + 1) + t).collect();
        s.message_boundaries = vec![64];
        sched.admit(s).unwrap();
    }
    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // Inside one wave-level scope, the selection cache stays active across summary + all
    // candidate shapes (never cleared by nested scopes) and proposal-only planning triggers
    // zero SnapshotQuotePool clones and zero redundant storage simulations.
    super::cache_memory::SNAPSHOT_POOL_CLONES.set(0);
    super::cache_memory::STORAGE_SIMULATIONS.set(0);
    sched.with_checkpoint_planning_scope(|| {
        assert!(sched.checkpoint_selections.borrow().is_some());
        let _ = sched.dp_ep_ready_summary();
        super::cache_memory::STORAGE_SIMULATIONS.set(0);
        sched.with_checkpoint_planning_scope(|| {
            let _ = sched.plan_packed_prefill_for_proposal(GraphKind::Prefill, 2, 64, 128);
        });
        assert!(
            sched.checkpoint_selections.borrow().is_some(),
            "nested with_checkpoint_planning_scope must not clear the outer wave scope"
        );
        let _ = sched.plan_packed_prefill_for_proposal(GraphKind::Prefill, 4, 64, 256);
        let _ = sched.plan_packed_prefill_for_proposal(GraphKind::Prefill, 4, 128, 512);
        assert_eq!(
            super::cache_memory::STORAGE_SIMULATIONS.get(),
            0,
            "nested plan_packed_prefill_for_proposal calls must reuse the outer wave scope"
        );
    });
    assert!(
        sched.checkpoint_selections.borrow().is_none(),
        "outer wave planning scope must clear cache on drop"
    );
    assert_eq!(
        super::cache_memory::SNAPSHOT_POOL_CLONES.get(),
        0,
        "proposal-only packed prefill must not run multi-lane SnapshotQuotePool"
    );
}

#[test]
fn packed_and_single_prefill_promote_starved_longer_prompts_in_fifo_order() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    let mut sched = scheduler(4, 256, 8);
    sched.prefill_graphs(&[256, 512]).unwrap();
    sched.terminal_prefill_graphs(&[256, 512]).unwrap();
    sched
        .packed_prefill_graphs(&[
            (GraphKind::Prefill, 4, 256, 256),
            (GraphKind::TerminalPrefill, 4, 256, 256),
        ])
        .unwrap();
    let mut graphs = tests::duration_graphs(4);
    graphs.push(make_graph(GraphKind::TerminalPrefill, 1, 256, 0));
    graphs.push(make_graph(GraphKind::Prefill, 4, 256, 256));
    graphs.push(make_graph(GraphKind::TerminalPrefill, 4, 256, 256));
    sched.measured_graph_durations(&graphs).unwrap();

    // Admit two longer prompts at t = 0 and a fresh short prompt at t = 1.0 s.
    let mut long_a_spec = spec(220, 4);
    long_a_spec.prompt = (0..220u32).map(|t| 10_000 + t).collect();
    let long_a = sched.admit(long_a_spec).unwrap();

    let mut long_b_spec = spec(200, 4);
    long_b_spec.prompt = (0..200u32).map(|t| 20_000 + t).collect();
    let _long_b = sched.admit(long_b_spec).unwrap();

    sched.advance_to(1_000_000_000).unwrap();
    let mut short_spec = spec(64, 4);
    short_spec.prompt = (0..64u32).map(|t| 30_000 + t).collect();
    let short_fresh = sched.admit(short_spec).unwrap();

    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // Before the 2.0 s starvation age threshold (at t = 1.5 s), SJF still packs the
    // shortest prompt (`short_fresh`, 64 tok) first.
    sched.advance_to(1_500_000_000).unwrap();
    let sjf = sched
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 256, 256)
        .unwrap();
    assert_eq!(
        sjf.lanes[0].request, short_fresh,
        "below starvation threshold, packed prefill must preserve SJF order"
    );

    // Once `long_a` and `_long_b` reach 2.0 s wait without progress (t = 2.1 s), while
    // `short_fresh` has waited only 1.1 s, the oldest starved prompt (`long_a`, admitted
    // before `_long_b`) must jump ahead of both `short_fresh` and `_long_b` in FIFO order.
    sched.advance_to(2_100_000_000).unwrap();
    let aged_packed = sched
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 256, 256)
        .unwrap();
    assert_eq!(
        aged_packed.lanes[0].request, long_a,
        "aged prompt must preempt fresh short arrival in FIFO admission order"
    );
    let aged_single = sched
        .plan_single_prefill(GraphKind::TerminalPrefill, 256)
        .unwrap();
    assert_eq!(
        aged_single.lanes[0].request, long_a,
        "single-lane prefill must also promote the oldest aged prompt first"
    );
}

#[test]
fn packed_prefill_reserves_single_aged_lane_and_fills_rest_sjf() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    let mut sched = scheduler(8, 512, 8);
    sched.prefill_graphs(&[256, 512]).unwrap();
    sched.terminal_prefill_graphs(&[256, 512]).unwrap();
    sched
        .packed_prefill_graphs(&[
            (GraphKind::Prefill, 4, 384, 384),
            (GraphKind::TerminalPrefill, 4, 384, 384),
        ])
        .unwrap();
    let mut graphs = tests::duration_graphs(8);
    graphs.push(make_graph(GraphKind::TerminalPrefill, 1, 256, 0));
    graphs.push(make_graph(GraphKind::Prefill, 4, 384, 384));
    graphs.push(make_graph(GraphKind::TerminalPrefill, 4, 384, 384));
    sched.measured_graph_durations(&graphs).unwrap();

    // Admit three longer prompts first, then three shorter prompts 0.5 s later.
    let admit_unique = |s: &mut RequestScheduler, len: usize, base: u32| {
        let mut sp = spec(len, 4);
        sp.prompt = (0..len as u32).map(|t| base + t).collect();
        s.admit(sp).unwrap()
    };
    let long_a = admit_unique(&mut sched, 200, 10_000);
    let _long_b = admit_unique(&mut sched, 180, 20_000);
    let _long_c = admit_unique(&mut sched, 170, 30_000);

    sched.advance_to(500_000_000).unwrap();
    let short_3 = admit_unique(&mut sched, 60, 40_000);
    let short_1 = admit_unique(&mut sched, 40, 50_000);
    let short_2 = admit_unique(&mut sched, 50, 60_000);

    let mut fence = 1u64;
    while let Some(init_step) = sched.plan_rank_local() {
        sched.commit(&init_step, Fence(fence)).unwrap();
        let mut recs = vec![CompletionRecord::default(); 8];
        for lane in &init_step.lanes {
            let req = sched.request(lane.request).unwrap();
            recs[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: req.consumed_tokens as i64,
                generated_tokens: req.generated_tokens as i64,
                token_id: -1,
                status: 1,
                error_code: 0,
                reserved: 0,
                vector: None,
            };
        }
        sched.complete(Fence(fence), &recs, Default::default()).unwrap();
        fence += 1;
    }

    // Advance to t = 5.0 s so EVERY waiting prompt exceeds the 2.0 s packed starvation
    // threshold. Under all-aged FIFO, `[long_a (200), long_b (180)]` would fill 380/384
    // tokens and lock out all three short turns; reserving at most one oldest aged lane
    // (`long_a`) and filling the rest by SJF must pack `[long_a, short_1, short_2, short_3]`.
    sched.advance_to(5_000_000_000).unwrap();
    let plan = sched
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 384, 384)
        .unwrap();
    let packed_reqs: Vec<_> = plan.lanes.iter().map(|l| l.request).collect();
    assert_eq!(
        packed_reqs,
        vec![long_a, short_1, short_2, short_3],
        "packed wave must reserve lane 0 for oldest aged prompt and fill remaining lanes by SJF"
    );
}

#[test]
fn single_prefill_waits_for_single_starvation_threshold_before_fifo_promotion() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    let mut sched = scheduler(4, 256, 8);
    sched.prefill_graphs(&[256, 512]).unwrap();
    sched.terminal_prefill_graphs(&[256, 512]).unwrap();
    let mut graphs = tests::duration_graphs(4);
    graphs.push(make_graph(GraphKind::TerminalPrefill, 1, 256, 0));
    sched.measured_graph_durations(&graphs).unwrap();

    let mut older_small_spec = spec(100, 4);
    older_small_spec.prompt = (0..100u32).map(|t| 10_000 + t).collect();
    let older_small = sched.admit(older_small_spec).unwrap();

    sched.advance_to(1_000_000_000).unwrap();
    let mut newer_big_spec = spec(220, 4);
    newer_big_spec.prompt = (0..220u32).map(|t| 20_000 + t).collect();
    let newer_big = sched.admit(newer_big_spec).unwrap();

    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // At t = 3.0 s (> 2 s packed threshold, < 8 s single-lane threshold), single-lane
    // prefill still prefers the larger throughput-maximal work (`newer_big`, 220 tok).
    sched.advance_to(3_000_000_000).unwrap();
    let mid = sched
        .plan_single_prefill(GraphKind::TerminalPrefill, 256)
        .unwrap();
    assert_eq!(
        mid.lanes[0].request, newer_big,
        "below 8 s single-lane starvation threshold, larger work must remain preferred"
    );

    // At t = 8.1 s (>= 8 s single-lane starvation threshold), `older_small` is promoted.
    sched.advance_to(8_100_000_000).unwrap();
    let aged = sched
        .plan_single_prefill(GraphKind::TerminalPrefill, 256)
        .unwrap();
    assert_eq!(
        aged.lanes[0].request, older_small,
        "at >= 8 s wait, single-lane prefill must promote the oldest starved prompt"
    );
}

#[test]
fn single_prefill_storm_interleaves_srpt_with_periodic_oldest_aged_rescue() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    let mut sched = scheduler(4, 256, 8);
    sched.prefill_graphs(&[256, 512]).unwrap();
    sched.terminal_prefill_graphs(&[256, 512]).unwrap();
    let mut graphs = tests::duration_graphs(4);
    graphs.push(make_graph(GraphKind::TerminalPrefill, 1, 256, 0));
    sched.measured_graph_durations(&graphs).unwrap();

    // Admit an older large prompt (240 tokens) followed by a newer short prompt (96 tokens).
    let mut older_big_spec = spec(240, 4);
    older_big_spec.prompt = (0..240u32).map(|t| 30_000 + t).collect();
    let older_big = sched.admit(older_big_spec).unwrap();

    sched.advance_to(500_000_000).unwrap();
    let mut newer_short_spec = spec(96, 4);
    newer_short_spec.prompt = (0..96u32).map(|t| 40_000 + t).collect();
    let newer_short = sched.admit(newer_short_spec).unwrap();

    // Init consumes Fence(1), leaving `submitted = Fence(1)` (1 % 3 != 0 => SRPT wave).
    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // Advance past 8 s so BOTH prompts are aged (`aged_count == 2`).
    sched.advance_to(10_000_000_000).unwrap();
    let srpt_pick = sched
        .plan_single_prefill(GraphKind::TerminalPrefill, 256)
        .unwrap();
    assert_eq!(
        srpt_pick.lanes[0].request, newer_short,
        "on non-rescue storm waves (submitted % 3 != 0) with >= 2 aged lanes, SRPT must pick shortest completing prompt"
    );

    // Admit a third request and init it twice? Simpler: check rescue cadence by advancing
    // `submitted` to a multiple of 3 (Fence(3)) with a third prompt's init/restore.
    let mut third_spec = spec(180, 4);
    third_spec.prompt = (0..180u32).map(|t| 50_000 + t).collect();
    let _third = sched.admit(third_spec).unwrap();
    let init2 = sched.plan_rank_local().unwrap();
    sched.commit(&init2, Fence(2)).unwrap();
    let recs2 = state_records(&sched, &init2, 2);
    sched.complete(Fence(2), &recs2, Default::default()).unwrap();

    // Now admit a fourth request so init3 moves `submitted` to Fence(3) (3 % 3 == 0 => rescue wave).
    let mut fourth_spec = spec(160, 4);
    fourth_spec.prompt = (0..160u32).map(|t| 60_000 + t).collect();
    let _fourth = sched.admit(fourth_spec).unwrap();
    let init3 = sched.plan_rank_local().unwrap();
    sched.commit(&init3, Fence(3)).unwrap();
    let recs3 = state_records(&sched, &init3, 3);
    sched.complete(Fence(3), &recs3, Default::default()).unwrap();

    let rescue_pick = sched
        .plan_single_prefill(GraphKind::TerminalPrefill, 256)
        .unwrap();
    assert_eq!(
        rescue_pick.lanes[0].request, older_big,
        "on rescue waves (submitted % 3 == 0), oldest aged prompt must be promoted in FIFO order"
    );
}

#[test]
fn single_prefill_unshared_cold_srpt_prefers_shortest_without_preempting_boundary_pioneer() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    let mut sched = scheduler(4, 512, 256);
    sched.prefill_graphs(&[256, 512]).unwrap();
    sched.terminal_prefill_graphs(&[256, 512]).unwrap();
    let mut graphs = tests::duration_graphs(4);
    graphs.push(make_graph(GraphKind::TerminalPrefill, 1, 512, 0));
    sched.measured_graph_durations(&graphs).unwrap();

    // 1. Two unshared cold prompts (`prefix_tokens == 0`, no interior message boundaries)
    //    both taking a full 512-token chunk: slot 0 is 2,000 tokens, slot 1 is 1,000 tokens.
    let mut long_cold_spec = spec(2_000, 4);
    long_cold_spec.prompt = (0..2_000u32).map(|t| 10_000 + t).collect();
    let long_cold = sched.admit(long_cold_spec).unwrap();

    sched.advance_to(100_000_000).unwrap();
    let mut short_cold_spec = spec(1_000, 4);
    short_cold_spec.prompt = (0..1_000u32).map(|t| 20_000 + t).collect();
    let short_cold = sched.admit(short_cold_spec).unwrap();

    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // Pre-8 s: equal-work unshared cold prompts select shortest-remaining first (SRPT).
    sched.advance_to(1_000_000_000).unwrap();
    let pick_unshared = sched.plan_single_prefill(GraphKind::Prefill, 512).unwrap();
    assert_eq!(
        pick_unshared.lanes[0].request, short_cold,
        "pre-8 s equal-work unshared cold prefills must pick shortest remaining prompt"
    );

    // 2. Admit a longer cold prompt (1,800 tok) carrying an interior message boundary (1,024),
    //    representing a shared-preamble pioneer. The boundary-bearing pioneer must NOT be
    //    preempted by an unshared cold prompt even though `1,800 > 1,000`.
    let mut pioneer_spec = spec(1_800, 4);
    pioneer_spec.prompt = (0..1_800u32).map(|t| 30_000 + t).collect();
    pioneer_spec.message_boundaries = vec![1_024];
    let pioneer = sched.admit(pioneer_spec).unwrap();

    let init2 = sched.plan_rank_local().unwrap();
    sched.commit(&init2, Fence(2)).unwrap();
    let recs2 = state_records(&sched, &init2, 2);
    sched.complete(Fence(2), &recs2, Default::default()).unwrap();

    let pick_pioneer = sched.plan_single_prefill(GraphKind::Prefill, 512).unwrap();
    assert_eq!(
        pick_pioneer.lanes[0].request, pioneer,
        "shared-preamble boundary pioneer must stay ahead of unshared cold SRPT"
    );

    // 3. Once `long_cold` alone crosses the 8 s starvation threshold, oldest-first FIFO
    //    starvation rescue promotes `long_cold` ahead of both `pioneer` and `short_cold`.
    sched.advance_to(8_050_000_000).unwrap();
    let pick_starved = sched.plan_single_prefill(GraphKind::Prefill, 512).unwrap();
    assert_eq!(
        pick_starved.lanes[0].request, long_cold,
        "at >= 8 s wait, starvation rescue must still promote the oldest waiting prompt"
    );
}

#[test]
fn dp_ep_homogeneous_rescue_plans_live_on_all_ranks_through_request_scheduler() {
    use crate::{
        execution::{
            CollectiveClass, ExecutionManifest, GraphDescriptor, SamplingMode,
            dp_ep::{
                DpEpCatalog, DpEpRankProposal, DpEpWaveDecision, PrefillProposal, decide_dp_ep_wave,
            },
        },
        model::ParallelismContract,
    };

    let make_desc = |handle: usize, name: &str, kind: GraphKind, cap: usize| GraphDescriptor {
        name: name.to_string(),
        kind,
        sampling_mode: SamplingMode::General,
        handle,
        batch_capacity: 1,
        token_capacity: cap,
        prefill_capacity: 0,
        packed_token_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };
    let manifest = ExecutionManifest {
        abi_version: 6,
        context: 1,
        device: 0,
        max_active: 4,
        graphs: vec![
            make_desc(1, "prefill256", GraphKind::Prefill, 256),
            make_desc(2, "prefill2048", GraphKind::Prefill, 2048),
            make_desc(3, "prefill4096", GraphKind::Prefill, 4096),
            make_desc(4, "terminal_prefill2048", GraphKind::TerminalPrefill, 2048),
            make_desc(5, "terminal_prefill4096", GraphKind::TerminalPrefill, 4096),
            make_desc(6, "decode1", GraphKind::Decode, 1),
        ],
        peer_copy_graphs: Vec::new(),
        tuning_graphs: Vec::new(),
        buffers: Vec::new(),
        input_frame_bytes: 0,
        async_transfer_channels: 0,
        queued_upload_module: None,
        completion_token_capacity: 8,
        cache: None,
        collectives: None,
        async_transfers: None,
        engram: None,
        offload: None,
        persistent_workers: Vec::new(),
    };
    let catalog = DpEpCatalog::from_manifest(
        &manifest,
        ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 4096,
            dp_ep_narrow_max_fleet_concurrency: 0,
        },
    )
    .unwrap();
    let pf256_idx = catalog
        .graphs
        .iter()
        .position(|g| {
            g.kind == GraphKind::Prefill
                && g.collective_class == CollectiveClass::FullMainOnly
                && g.token_capacity == 256
        })
        .unwrap();
    let enc2048_idx = catalog
        .graphs
        .iter()
        .position(|g| {
            g.kind == GraphKind::Prefill
                && g.collective_class == CollectiveClass::EncoderOnly
                && g.token_capacity == 2048
        })
        .unwrap();
    let enc4096_idx = catalog
        .graphs
        .iter()
        .position(|g| {
            g.kind == GraphKind::Prefill
                && g.collective_class == CollectiveClass::EncoderOnly
                && g.token_capacity == 4096
        })
        .unwrap();
    let term2048_idx = catalog
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::TerminalPrefill && g.token_capacity == 2048)
        .unwrap();
    let term4096_idx = catalog
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::TerminalPrefill && g.token_capacity == 4096)
        .unwrap();

    let make_rank_sched_with_spans = |prompt_tokens: usize, spans: &[std::ops::Range<usize>]| {
        let mut s = scheduler(4, 1024, 256);
        s.limits.prefill_chunk_size = 4096;
        s.limits.max_sequence_tokens = 16_384;
        s.prefill_graphs(&[256, 2048, 4096]).unwrap();
        s.terminal_prefill_graphs(&[2048, 4096]).unwrap();
        let mut durations = manifest.graphs.clone();
        durations.push(make_desc(7, "init", GraphKind::Init, 1));
        s.measured_graph_durations(&durations).unwrap();
        let mut sp = spec(prompt_tokens, 4);
        sp.prompt = (0..prompt_tokens as u32).map(|t| 10_000 + t).collect();
        let h = s.admit(sp).unwrap();
        if !spans.is_empty() {
            s.set_prefill_spans(h, spans).unwrap();
        }
        let init = s.plan_rank_local().unwrap();
        s.commit(&init, Fence(1)).unwrap();
        let recs = state_records(&s, &init, 1);
        s.complete(Fence(1), &recs, Default::default()).unwrap();
        (s, h)
    };
    let make_rank_sched = |prompt_tokens: usize| make_rank_sched_with_spans(prompt_tokens, &[]);

    // 1. TerminalPrefill homogeneous rescue: ranks 0..1 on terminal_prefill4096 (3800, 3600),
    //    rank 2 on terminal_prefill2048 (1900), rank 3 on standalone FullMainOnly prefill256 (200).
    //    Wave election rescues all 4 ranks onto Homogeneous { terminal_prefill4096 }, and EVERY
    //    rank's live `RequestScheduler::plan_single_prefill` returns Some (zero ZeroLive GPUs).
    let term_prompts = [3800usize, 3600, 1900, 200];
    let term_graphs = [term4096_idx, term4096_idx, term2048_idx, pf256_idx];
    let mut term_scheds: Vec<RequestScheduler> = term_prompts
        .iter()
        .map(|&n| make_rank_sched(n).0)
        .collect();
    let term_props: Vec<DpEpRankProposal> = term_scheds
        .iter()
        .zip(term_graphs)
        .map(|(s, gi)| {
            let info = catalog.graph(gi);
            let step = s
                .plan_single_prefill_for_proposal(info.kind, info.token_capacity)
                .expect("rank must plan its own native proposal");
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: gi,
                    lanes: 1,
                    work_tokens: step.lanes()[0].tokens,
                    packed: false,
                }),
                has_prefill_spans: s.has_any_prefill_spans(),
                ..Default::default()
            }
        })
        .collect();
    assert_eq!(
        decide_dp_ep_wave(&catalog, &term_props, false),
        DpEpWaveDecision::Homogeneous {
            graph_index: term4096_idx,
        }
    );
    let elected_term = catalog.graph(term4096_idx);
    for (rank, (s, &expected_toks)) in term_scheds.iter_mut().zip(&term_prompts).enumerate() {
        let step = s
            .plan_single_prefill(elected_term.kind, elected_term.token_capacity)
            .unwrap_or_else(|| panic!("rank {rank} unexpectedly fell back to ZeroLive"));
        assert_eq!(step.lanes[0].tokens, expected_toks);
    }

    // 2. EncoderOnly down-bucket homogeneous rescue: ranks 0..1 on enc4096 (10k prompts),
    //    ranks 2..3 on enc2048 (6k prompts). Wave election rescues all 4 ranks onto
    //    Homogeneous { enc2048 }, and EVERY rank's live `plan_single_prefill(Prefill, 2048)`
    //    returns Some with 2048 tokens (zero ZeroLive GPUs).
    let enc_prompts = [10_000usize, 10_000, 6_000, 6_000];
    let enc_graphs = [enc4096_idx, enc4096_idx, enc2048_idx, enc2048_idx];
    let mut enc_scheds: Vec<(RequestScheduler, RequestHandle)> = enc_prompts
        .iter()
        .map(|&n| make_rank_sched(n))
        .collect();
    let enc_props: Vec<DpEpRankProposal> = enc_scheds
        .iter()
        .zip(enc_graphs)
        .map(|((s, _), gi)| {
            let info = catalog.graph(gi);
            let step = s
                .plan_single_prefill_for_proposal(info.kind, info.token_capacity)
                .expect("rank must plan its own EncoderOnly proposal");
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: gi,
                    lanes: 1,
                    work_tokens: step.lanes()[0].tokens,
                    packed: false,
                }),
                has_prefill_spans: s.has_any_prefill_spans(),
                ..Default::default()
            }
        })
        .collect();
    assert_eq!(
        decide_dp_ep_wave(&catalog, &enc_props, false),
        DpEpWaveDecision::Homogeneous {
            graph_index: enc2048_idx,
        }
    );
    let elected_enc = catalog.graph(enc2048_idx);
    for (rank, (s, _)) in enc_scheds.iter_mut().enumerate() {
        let step = s
            .plan_single_prefill(elected_enc.kind, elected_enc.token_capacity)
            .unwrap_or_else(|| panic!("rank {rank} unexpectedly fell back to ZeroLive on enc2048"));
        assert_eq!(step.lanes[0].tokens, 2048);
    }

    // 3. When ranks 0..1 carry an indivisible 3,000-token prefill span, `plan_single_prefill(Prefill, 2048)`
    //    cannot advance that request (returns None), and `has_prefill_spans` blocks down-bucketing.
    let mut span_scheds: Vec<(RequestScheduler, RequestHandle)> = enc_prompts
        .iter()
        .enumerate()
        .map(|(r, &n)| {
            if r < 2 {
                make_rank_sched_with_spans(n, &[0..3000])
            } else {
                make_rank_sched(n)
            }
        })
        .collect();
    for (s, _) in &mut span_scheds[..2] {
        assert!(s.has_any_prefill_spans());
        assert!(
            s.plan_single_prefill(GraphKind::Prefill, 2048).is_none(),
            "3000-token indivisible span must yield None at cap=2048"
        );
    }
    let span_props: Vec<DpEpRankProposal> = span_scheds
        .iter()
        .zip(enc_graphs)
        .map(|((s, _), gi)| {
            let info = catalog.graph(gi);
            let step = s
                .plan_single_prefill_for_proposal(info.kind, info.token_capacity)
                .unwrap();
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: gi,
                    lanes: 1,
                    work_tokens: step.lanes()[0].tokens,
                    packed: false,
                }),
                has_prefill_spans: s.has_any_prefill_spans(),
                ..Default::default()
            }
        })
        .collect();
    assert_ne!(
        decide_dp_ep_wave(&catalog, &span_props, false),
        DpEpWaveDecision::Homogeneous {
            graph_index: enc2048_idx,
        }
    );
}

#[test]
fn packed_terminal_prefill_excludes_encoder_only_prompts_while_keeping_terminal_continuations() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    // Split catalog matching recipes#159 / Export 1f: single-lane EncoderOnly/TerminalPrefill
    // up to 4096 plus packed TerminalPrefill shapes (`4x256`, `4x1024`) with NO packed
    // `Prefill` twin.
    let mut sched = scheduler(4, 1024, 128);
    sched.limits.prefill_chunk_size = 4096;
    sched.limits.max_sequence_tokens = 16_384;
    sched.prefill_graphs(&[256, 512, 1024, 2048, 4096]).unwrap();
    sched
        .terminal_prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    sched
        .packed_prefill_graphs(&[
            (GraphKind::TerminalPrefill, 4, 256, 1024),
            (GraphKind::TerminalPrefill, 4, 1024, 4096),
        ])
        .unwrap();
    let mut graphs = tests::duration_graphs(4);
    let push_unique = |graphs: &mut Vec<GraphDescriptor>, g: GraphDescriptor| {
        if !graphs.iter().any(|x| {
            x.kind == g.kind
                && x.batch_capacity == g.batch_capacity
                && x.token_capacity == g.token_capacity
                && x.packed_token_capacity == g.packed_token_capacity
                && x.prefill_capacity == g.prefill_capacity
                && x.draft_tokens == g.draft_tokens
        }) {
            graphs.push(g);
        }
    };
    for &cap in &[256usize, 512, 1024, 2048, 4096] {
        push_unique(&mut graphs, make_graph(GraphKind::Prefill, 1, cap, 0));
        push_unique(
            &mut graphs,
            make_graph(GraphKind::TerminalPrefill, 1, cap, 0),
        );
    }
    push_unique(
        &mut graphs,
        make_graph(GraphKind::TerminalPrefill, 4, 256, 1024),
    );
    push_unique(
        &mut graphs,
        make_graph(GraphKind::TerminalPrefill, 4, 1024, 4096),
    );
    sched.measured_graph_durations(&graphs).unwrap();

    // Admit 2 giant multi-chunk cold prompts (10,000 tokens -> EncoderOnly under max_chunk=4096),
    // 1 warm continuation > lane_limit (1,500 tokens -> TerminalPrefill under max_chunk=4096),
    // and 1 short warm continuation (200 tokens -> completes within lane_limit).
    let admit_prompt = |sched: &mut RequestScheduler, len: usize, base: u32| {
        let mut s = spec(len, 4);
        s.prompt = (0..len as u32).map(|t| base + t).collect();
        sched.admit(s).unwrap()
    };
    let cold_a = admit_prompt(&mut sched, 10_000, 100_000);
    let cold_b = admit_prompt(&mut sched, 10_000, 200_000);
    let warm_mid = admit_prompt(&mut sched, 1_500, 300_000);
    let warm_short = admit_prompt(&mut sched, 200, 400_000);

    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // Verify dp_ep_ready_summary classifies the 2 cold prompts as EncoderOnly and the 2 warm
    // turns as TerminalPrefill.
    let summary = sched.dp_ep_ready_summary();
    assert_eq!(summary.ready_encoder_prefill_lanes, 2);
    assert_eq!(summary.ready_terminal_prefill_lanes, 2);

    // Packed TerminalPrefill (`4x1024`) must exclude both EncoderOnly cold prompts while
    // keeping BOTH warm_short (200) and warm_mid (1,500 > lane_limit, TerminalPrefill-class),
    // ordering completing warm_short ahead of partial warm_mid.
    let plan = sched
        .plan_packed_prefill_for_proposal(GraphKind::TerminalPrefill, 4, 1024, 4096)
        .expect("TerminalPrefill-class warm lanes must pack cleanly");
    let slots: Vec<u32> = plan.lanes().iter().map(|l| l.request.slot).collect();
    assert_eq!(
        slots,
        vec![warm_short.slot, warm_mid.slot],
        "packed TerminalPrefill must exclude EncoderOnly cold prompts and put completing warm_short first"
    );
    assert!(!slots.contains(&cold_a.slot));
    assert!(!slots.contains(&cold_b.slot));

    // 2. When only 1 TerminalPrefill-class warm lane is ready alongside EncoderOnly cold
    //    prompts, packed TerminalPrefill keeps the warm lane first and preserves a >= 2-lane
    //    cohort (needed for single-completion packed tiers).
    let mut one_warm = scheduler(4, 1024, 128);
    one_warm.limits.prefill_chunk_size = 4096;
    one_warm.limits.max_sequence_tokens = 16_384;
    one_warm
        .prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    one_warm
        .terminal_prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    one_warm
        .packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 4, 512, 2048)])
        .unwrap();
    push_unique(
        &mut graphs,
        make_graph(GraphKind::TerminalPrefill, 4, 512, 2048),
    );
    one_warm.measured_graph_durations(&graphs).unwrap();
    let ow_cold_a = admit_prompt(&mut one_warm, 10_000, 500_000);
    let ow_cold_b = admit_prompt(&mut one_warm, 10_000, 600_000);
    let ow_warm = admit_prompt(&mut one_warm, 300, 700_000);
    let init_ow = one_warm.plan_rank_local().unwrap();
    one_warm.commit(&init_ow, Fence(1)).unwrap();
    let recs_ow = state_records(&one_warm, &init_ow, 1);
    one_warm
        .complete(Fence(1), &recs_ow, Default::default())
        .unwrap();
    let ow_plan = one_warm
        .plan_packed_prefill_for_proposal(GraphKind::TerminalPrefill, 4, 512, 2048)
        .expect("1-warm + 2-cold queue must still form a >= 2-lane packed cohort");
    assert_eq!(ow_plan.lanes()[0].request.slot, ow_warm.slot);
    assert!(
        ow_plan.lanes().len() >= 2
            && (ow_plan
                .lanes()
                .iter()
                .any(|l| l.request.slot == ow_cold_a.slot)
                || ow_plan
                    .lanes()
                    .iter()
                    .any(|l| l.request.slot == ow_cold_b.slot)),
        "1-warm queue must retain EncoderOnly fallback lanes to reach >= 2 lanes"
    );

    // 3. When ONLY EncoderOnly cold prompts remain, packed TerminalPrefill preserves a
    //    liveness-fallback plan (suppressed in wide selection whenever single-lane exists)
    //    while single-lane EncoderOnly `prefill-4096` plans full 4,096-token chunks cleanly.
    let mut cold_only = scheduler(4, 1024, 128);
    cold_only.limits.prefill_chunk_size = 4096;
    cold_only.limits.max_sequence_tokens = 16_384;
    cold_only
        .prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    cold_only
        .terminal_prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    cold_only
        .packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 4, 1024, 4096)])
        .unwrap();
    cold_only.measured_graph_durations(&graphs).unwrap();
    admit_prompt(&mut cold_only, 10_000, 800_000);
    admit_prompt(&mut cold_only, 10_000, 900_000);
    let init2 = cold_only.plan_rank_local().unwrap();
    cold_only.commit(&init2, Fence(1)).unwrap();
    let recs2 = state_records(&cold_only, &init2, 1);
    cold_only
        .complete(Fence(1), &recs2, Default::default())
        .unwrap();
    let fallback_plan = cold_only
        .plan_packed_prefill_for_proposal(GraphKind::TerminalPrefill, 4, 1024, 4096)
        .expect("pure EncoderOnly queue must retain packed liveness fallback");
    assert_eq!(fallback_plan.lanes().len(), 2);
    let enc_step = cold_only
        .plan_single_prefill_for_proposal(GraphKind::Prefill, 4096)
        .expect("single-lane EncoderOnly prefill-4096 must still plan cleanly");
    assert_eq!(enc_step.lanes()[0].tokens, 4096);
}

#[test]
fn sub_window_packed_terminal_skips_oversized_and_tracks_aged_rescue_slots() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    let admit_prompt = |sched: &mut RequestScheduler, len: usize, base: u32| {
        let mut s = spec(len, 8);
        s.prompt = (0..len as u32).map(|t| base + t).collect();
        sched.admit(s).unwrap()
    };

    // 1. Multi-width packed TerminalPrefill catalog (`b16-w128`, `b4-w512`, `b4-w1024`):
    //    `b16-w128` must NOT woodchip unstarted >256-token prompts (neither aged 400-token nor
    //    aged 2,800-token) once >=2 short <=128-token lanes pack, while `b4-w512` completes the
    //    400-token prompt and skips the 2,800-token prompt. `dp_ep_ready_summary` tracks both
    //    `oldest_aged_terminal_slot` (2,800-tok) and `oldest_aged_packable_terminal_slot`
    //    (400-tok), and `plan_single_prefill_for_slot` rescues the 2,800-tok slot directly in O(1)
    //    without storm-SRPT redirection onto short prompts.
    let mut multi = scheduler(16, 2048, 128);
    multi.limits.prefill_chunk_size = 4096;
    multi.limits.max_sequence_tokens = 16_384;
    multi.prefill_graphs(&[256, 512, 1024, 2048, 4096]).unwrap();
    multi
        .terminal_prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    multi
        .packed_prefill_graphs(&[
            (GraphKind::TerminalPrefill, 16, 128, 2048),
            (GraphKind::TerminalPrefill, 4, 512, 2048),
            (GraphKind::TerminalPrefill, 4, 1024, 4096),
        ])
        .unwrap();
    let mut graphs = tests::duration_graphs(16);
    let push_unique = |graphs: &mut Vec<GraphDescriptor>, g: GraphDescriptor| {
        if !graphs.iter().any(|x| {
            x.kind == g.kind
                && x.batch_capacity == g.batch_capacity
                && x.token_capacity == g.token_capacity
                && x.packed_token_capacity == g.packed_token_capacity
                && x.prefill_capacity == g.prefill_capacity
                && x.draft_tokens == g.draft_tokens
        }) {
            graphs.push(g);
        }
    };
    for cap in [256, 512, 1024, 2048, 4096] {
        push_unique(&mut graphs, make_graph(GraphKind::Prefill, 1, cap, 0));
        push_unique(
            &mut graphs,
            make_graph(GraphKind::TerminalPrefill, 1, cap, 0),
        );
    }
    push_unique(
        &mut graphs,
        make_graph(GraphKind::TerminalPrefill, 16, 128, 2048),
    );
    push_unique(
        &mut graphs,
        make_graph(GraphKind::TerminalPrefill, 4, 512, 2048),
    );
    push_unique(
        &mut graphs,
        make_graph(GraphKind::TerminalPrefill, 4, 1024, 4096),
    );
    multi.measured_graph_durations(&graphs).unwrap();

    let complete_init = |sched: &mut RequestScheduler, step: &ScheduledStep, fence_id: u64| {
        let mut recs = vec![CompletionRecord::default(); sched.limits.request_slots];
        for lane in &step.lanes {
            let req = sched.request(lane.request).unwrap();
            recs[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence_id as i64,
                consumed_tokens: req.consumed_tokens as i64,
                generated_tokens: req.generated_tokens as i64,
                token_id: -1,
                status: 1,
                ..Default::default()
            };
        }
        sched.complete(Fence(fence_id), &recs, Default::default()).unwrap();
    };

    multi.now_ns = 1_000_000_000;
    let large_aged = admit_prompt(&mut multi, 2800, 10_000);
    let med_aged = admit_prompt(&mut multi, 400, 20_000);
    let init1 = multi.plan_rank_local().unwrap();
    multi.commit(&init1, Fence(1)).unwrap();
    complete_init(&mut multi, &init1, 1);

    // Advance past PACKED_PREFILL_STARVATION_AGE_NS (2s) and admit 3 fresh short prompts.
    multi.now_ns = 4_000_000_000;
    let short_a = admit_prompt(&mut multi, 64, 30_000);
    let short_b = admit_prompt(&mut multi, 64, 40_000);
    let short_c = admit_prompt(&mut multi, 64, 50_000);
    let init2 = multi.plan_rank_local().unwrap();
    multi.commit(&init2, Fence(2)).unwrap();
    complete_init(&mut multi, &init2, 2);

    let summary = multi.dp_ep_ready_summary();
    assert_eq!(summary.oldest_aged_terminal_slot, Some(large_aged.slot));
    assert_eq!(summary.oldest_aged_terminal_work, 2800);
    assert_eq!(
        summary.oldest_aged_packable_terminal_slot,
        Some(med_aged.slot),
        "oldest_aged_packable_terminal_slot must track the oldest aged prompt <= max packed lane limit (1024)"
    );

    let p128 = multi
        .plan_packed_prefill_for_proposal(GraphKind::TerminalPrefill, 16, 128, 2048)
        .expect("b16-w128 must still pack the 3 short prompts");
    let slots_128: Vec<u32> = p128.lanes().iter().map(|l| l.request.slot).collect();
    assert!(slots_128.contains(&short_a.slot) && slots_128.contains(&short_b.slot) && slots_128.contains(&short_c.slot));
    assert!(
        !slots_128.contains(&med_aged.slot) && !slots_128.contains(&large_aged.slot),
        "b16-w128 must not woodchip >256-token unstarted prompts when w=512/w=1024 exist (got {slots_128:?})"
    );
    assert!(!multi.prefill_plan_completes_slot(&p128, med_aged.slot));

    let p512 = multi
        .plan_packed_prefill_for_proposal(GraphKind::TerminalPrefill, 4, 512, 2048)
        .expect("b4-w512 must pack aged 400-token prompt alongside short lanes");
    assert!(
        multi.prefill_plan_completes_slot(&p512, med_aged.slot),
        "b4-w512 must complete aged 400-token prompt in one wave"
    );
    assert!(
        !p512.lanes().iter().any(|l| l.request.slot == large_aged.slot),
        "b4-w512 must not slice unstarted 2,800-token prompt"
    );

    // Direct O(1) single-lane rescue targets `large_aged` (all 2,800 tokens) regardless of storm SRPT.
    let rescue = multi
        .plan_single_prefill_for_slot(GraphKind::TerminalPrefill, 4096, large_aged.slot)
        .expect("plan_single_prefill_for_slot must directly rescue large_aged");
    assert_eq!(rescue.lanes().len(), 1);
    assert_eq!(rescue.lanes()[0].request.slot, large_aged.slot);
    assert_eq!(rescue.lanes()[0].tokens, 2800);
    assert!(multi.prefill_plan_completes_slot(&rescue, large_aged.slot));

    // 2. Narrow-only packed catalog (`b16-w128` ONLY, no `w=512`/`w=1024`):
    //    `oversized_threshold = max(2*128, 1024) = 1024`, so `b16-w128` keeps packing 400-token
    //    prompts (3-4 waves amortized 16-wide beats 1-lane) while skipping 2,800-token woodchipping.
    let mut narrow_only = scheduler(16, 2048, 128);
    narrow_only.limits.prefill_chunk_size = 4096;
    narrow_only.limits.max_sequence_tokens = 16_384;
    narrow_only
        .prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    narrow_only
        .terminal_prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    narrow_only
        .packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 16, 128, 2048)])
        .unwrap();
    narrow_only.measured_graph_durations(&graphs).unwrap();

    narrow_only.now_ns = 1_000_000_000;
    let no_large = admit_prompt(&mut narrow_only, 2800, 100_000);
    let no_med = admit_prompt(&mut narrow_only, 400, 110_000);
    let no_s1 = admit_prompt(&mut narrow_only, 64, 120_000);
    let no_s2 = admit_prompt(&mut narrow_only, 64, 130_000);
    let init_no = narrow_only.plan_rank_local().unwrap();
    narrow_only.commit(&init_no, Fence(1)).unwrap();
    complete_init(&mut narrow_only, &init_no, 1);

    let p128_no = narrow_only
        .plan_packed_prefill_for_proposal(GraphKind::TerminalPrefill, 16, 128, 2048)
        .expect("w=128-only catalog must pack short + <=1024 prompts");
    let no_slots: Vec<u32> = p128_no.lanes().iter().map(|l| l.request.slot).collect();
    assert!(
        no_slots.contains(&no_s1.slot)
            && no_slots.contains(&no_s2.slot)
            && no_slots.contains(&no_med.slot),
        "w=128-only catalog must keep packing 400-token prompts alongside short lanes (got {no_slots:?})"
    );
    assert!(
        !no_slots.contains(&no_large.slot),
        "w=128-only catalog must not woodchip 2,800-token prompts (>1024) once >=2 lanes pack"
    );
}

#[test]
fn packed_prefill_prefers_completing_turns_and_shortest_remaining_prompt() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    // Unsplit packed Prefill (`batch=2, width=512, packed=1024`) to test completion-first
    // and equal-chunk `remaining_prompt` SRPT ordering independently of the EncoderOnly guard.
    let mut sched = scheduler(4, 512, 64);
    sched.limits.prefill_chunk_size = 4096;
    sched.limits.max_sequence_tokens = 16_384;
    sched.prefill_graphs(&[512, 4096]).unwrap();
    sched
        .packed_prefill_graphs(&[(GraphKind::Prefill, 2, 512, 1024)])
        .unwrap();
    let mut graphs = tests::duration_graphs(4);
    for g in [
        make_graph(GraphKind::Prefill, 1, 512, 0),
        make_graph(GraphKind::Prefill, 1, 4096, 0),
        make_graph(GraphKind::Prefill, 2, 512, 1024),
    ] {
        if !graphs.iter().any(|x| {
            x.kind == g.kind
                && x.batch_capacity == g.batch_capacity
                && x.token_capacity == g.token_capacity
                && x.packed_token_capacity == g.packed_token_capacity
                && x.prefill_capacity == g.prefill_capacity
                && x.draft_tokens == g.draft_tokens
        }) {
            graphs.push(g);
        }
    }
    sched.measured_graph_durations(&graphs).unwrap();

    let admit_prompt = |sched: &mut RequestScheduler, len: usize, base: u32| {
        let mut s = spec(len, 4);
        s.prompt = (0..len as u32).map(|t| base + t).collect();
        sched.admit(s).unwrap()
    };
    // Admit in reverse-SRPT order:
    // 1. long_partial (4,000 tokens -> chunk=512, does NOT complete)
    // 2. med_partial  (1,200 tokens -> chunk=512, does NOT complete, shorter remaining_prompt)
    // 3. exact_complete (512 tokens -> chunk=512, COMPLETES this wave!)
    let long_partial = admit_prompt(&mut sched, 4_000, 10_000);
    let med_partial = admit_prompt(&mut sched, 1_200, 20_000);
    let exact_complete = admit_prompt(&mut sched, 512, 30_000);

    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();

    // All three have identical `max_work == 512`. With batch capacity 2, completion-first
    // SRPT must pick `exact_complete` (completes_prompt=true) and `med_partial`
    // (`remaining_prompt=1200 < 4000`), leaving `long_partial` for the next wave.
    let plan = sched
        .plan_packed_prefill_for_proposal(GraphKind::Prefill, 2, 512, 1024)
        .expect("expected 2-lane packed prefill plan");
    let slots: Vec<u32> = plan.lanes().iter().map(|l| l.request.slot).collect();
    assert_eq!(
        slots,
        vec![exact_complete.slot, med_partial.slot],
        "expected completing lane first, then shorter remaining_prompt ahead of long_partial ({})",
        long_partial.slot
    );
}

#[test]
fn packed_terminal_prefill_sub_window_tiers_tail_window_and_midflight_deferred_lanes() {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    // Split catalog with terminal tail-protection window = 256 so a 4,200-token prompt
    // (> max_chunk = 4096) has `4200 - 4096 = 104 <= 256` -> neither `terminal_only` nor
    // `EncoderOnly`, while a mid-flight `deferred_prefill` 10,000-token prompt after chunk 0
    // (5,904 remaining) remains `EncoderOnly` (`!can_use_non_terminal`, advances on `Prefill(4096)`).
    let mut sched = scheduler(4, 1024, 128);
    sched.limits.prefill_chunk_size = 4096;
    sched.limits.max_sequence_tokens = 16_384;
    sched.prefill_graphs(&[256, 512, 1024, 2048, 4096]).unwrap();
    sched
        .terminal_prefill_graphs(&[256, 512, 1024, 2048, 4096])
        .unwrap();
    sched.terminal_prefill_window = 256;
    sched
        .packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 4, 1024, 4096)])
        .unwrap();
    let mut graphs = tests::duration_graphs(4);
    for &cap in &[256usize, 512, 1024, 2048, 4096] {
        for kind in [GraphKind::Prefill, GraphKind::TerminalPrefill] {
            let g = make_graph(kind, 1, cap, 0);
            if !graphs.iter().any(|x| {
                x.kind == g.kind
                    && x.batch_capacity == g.batch_capacity
                    && x.token_capacity == g.token_capacity
                    && x.packed_token_capacity == g.packed_token_capacity
            }) {
                graphs.push(g);
            }
        }
    }
    let packed_g = make_graph(GraphKind::TerminalPrefill, 4, 1024, 4096);
    if !graphs.iter().any(|x| {
        x.kind == packed_g.kind
            && x.batch_capacity == packed_g.batch_capacity
            && x.token_capacity == packed_g.token_capacity
            && x.packed_token_capacity == packed_g.packed_token_capacity
    }) {
        graphs.push(packed_g);
    }
    sched.measured_graph_durations(&graphs).unwrap();

    let admit_prompt = |sched: &mut RequestScheduler, len: usize, base: u32| {
        let mut s = spec(len, 4);
        s.prompt = (0..len as u32).map(|t| base + t).collect();
        sched.admit(s).unwrap()
    };

    // 1. Mid-flight `deferred_prefill` cold prompt: run chunk 0 (4,096 tokens) so
    //    `deferred_prefill = true` with 5,904 tokens still remaining (EncoderOnly).
    let mid_deferred = admit_prompt(&mut sched, 10_000, 100_000);
    let init0 = sched.plan_rank_local().unwrap();
    sched.commit(&init0, Fence(1)).unwrap();
    let recs0 = state_records(&sched, &init0, 1);
    sched.complete(Fence(1), &recs0, Default::default()).unwrap();
    let chunk0 = sched
        .plan_single_prefill(GraphKind::Prefill, 4096)
        .expect("chunk 0 on EncoderOnly Prefill(4096)");
    sched.commit(&chunk0, Fence(2)).unwrap();
    sched
        .complete(
            Fence(2),
            &records(mid_deferred, 2, 4096, 0, -1, 1),
            Default::default(),
        )
        .unwrap();
    assert!(sched.request(mid_deferred).unwrap().deferred_prefill);

    // 2. Admit a short warm terminal lane (300 tokens), a tail-window non-terminal-only lane
    //    (4,200 tokens, `4200 - 4096 = 104 <= window=256`), and another warm terminal lane (400).
    let warm_a = admit_prompt(&mut sched, 300, 200_000);
    let tail_window = admit_prompt(&mut sched, 4_200, 300_000);
    let warm_b = admit_prompt(&mut sched, 400, 400_000);
    let init1 = sched.plan_rank_local().unwrap();
    sched.commit(&init1, Fence(3)).unwrap();
    let recs1 = state_records(&sched, &init1, 3);
    sched.complete(Fence(3), &recs1, Default::default()).unwrap();

    // `tail_window` is neither `terminal_only` nor `EncoderOnly` -> stays in preferred tier
    // alongside `warm_a` and `warm_b`; `mid_deferred` (`deferred_prefill = true`, 5,904 rem)
    // remains `EncoderOnly` and is kept out of the >= 2-preferred packed TerminalPrefill wave.
    let plan = sched
        .plan_packed_prefill_for_proposal(GraphKind::TerminalPrefill, 4, 1024, 4096)
        .expect("preferred warm + tail-window lanes must pack cleanly");
    let slots: Vec<u32> = plan.lanes().iter().map(|l| l.request.slot).collect();
    assert_eq!(
        slots,
        vec![warm_a.slot, warm_b.slot, tail_window.slot],
        "tail-window non-EncoderOnly lane must stay in preferred tier while mid-flight deferred EncoderOnly stays excluded"
    );
    assert!(!slots.contains(&mid_deferred.slot));
    let single_enc = sched
        .plan_single_prefill_for_proposal(GraphKind::Prefill, 4096)
        .expect("mid-flight deferred EncoderOnly lane must still advance via single-lane Prefill(4096)");
    assert_eq!(single_enc.lanes()[0].request.slot, mid_deferred.slot);
}

fn build_packed_prefill_budget_test_scheduler(
    packed_shapes: &[(GraphKind, usize, usize, usize)],
) -> RequestScheduler {
    use crate::execution::{GraphDescriptor, SamplingMode};

    let make_graph = |kind: GraphKind, batch: usize, width: usize, packed: usize| GraphDescriptor {
        name: format!("{kind:?}-{batch}x{width}-p{packed}"),
        kind,
        sampling_mode: SamplingMode::General,
        handle: 1,
        batch_capacity: batch,
        token_capacity: width,
        prefill_capacity: 0,
        packed_token_capacity: packed,
        draft_tokens: 0,
        confidence_width: 0,
        estimated_duration_ns: (width.max(1) as u64) * 1_000,
        input_bindings: Vec::new(),
        tuned_bindings: Vec::new(),
    };

    let mut sched = scheduler(4, 512, 64);
    sched.limits.prefill_chunk_size = 4096;
    sched.limits.max_sequence_tokens = 16_384;
    sched.policy.checkpoint_extra_work_fraction = 1.0;
    sched.prefill_graphs(&[256, 512, 4096]).unwrap();
    sched.packed_prefill_graphs(packed_shapes).unwrap();
    let mut graphs = tests::duration_graphs(4);
    let mut overrides = vec![
        make_graph(GraphKind::Prefill, 1, 256, 0),
        make_graph(GraphKind::Prefill, 1, 512, 0),
        make_graph(GraphKind::Prefill, 1, 4096, 0),
    ];
    for &(kind, batch, width, packed) in packed_shapes {
        overrides.push(make_graph(kind, batch, width, packed));
    }
    for g in overrides {
        graphs.retain(|x| {
            !(x.kind == g.kind
                && x.batch_capacity == g.batch_capacity
                && x.token_capacity == g.token_capacity
                && x.packed_token_capacity == g.packed_token_capacity
                && x.prefill_capacity == g.prefill_capacity
                && x.draft_tokens == g.draft_tokens)
        });
        graphs.push(g);
    }
    sched.measured_graph_durations(&graphs).unwrap();
    sched
}

fn admit_prompt_with_cut(
    sched: &mut RequestScheduler,
    len: usize,
    base: u32,
    cut_at: Option<usize>,
) -> RequestHandle {
    let mut s = spec(len, 4);
    s.prompt = (0..len as u32).map(|t| base + t).collect();
    if let Some(pos) = cut_at {
        s.message_boundaries = vec![pos];
    }
    sched.admit(s).unwrap()
}

#[test]
fn packed_prefill_completion_priority_uses_remaining_packed_budget() {
    // Packed Prefill `batch=3, width=512, packed=1024` with a shared checkpoint cut at 256.
    // After admitting `first_complete` (300 tokens) and `second_complete` (400 tokens),
    // only `remaining = 324 < lane_limit (512)` tokens remain in `packed_token_capacity`:
    // - `no_longer_completes` (500 tokens, no cut) had `completes_prompt=true` at `lane_limit=512`,
    //   but under `remaining=324` it CANNOT complete (only takes 324 < 500).
    // - `shorter_cut` (400 tokens remaining with a checkpoint cut at 256) had `max_work=256`,
    //   `completes_prompt=false`, `remaining_prompt=400 < 500`, and takes a clean 256-token cut.
    // Because neither completes under `lane_limit.min(remaining) == 324`, `shorter_cut`
    // (`work.min(324) = 256 < 324` and `rem_prompt = 400 < 500`) must beat `no_longer_completes`.
    let mut sched =
        build_packed_prefill_budget_test_scheduler(&[(GraphKind::Prefill, 3, 512, 1024)]);

    let first_complete = admit_prompt_with_cut(&mut sched, 300, 10_000, None);
    let second_complete = admit_prompt_with_cut(&mut sched, 400, 20_000, None);
    let no_longer_completes = admit_prompt_with_cut(&mut sched, 500, 30_000, None);
    let shorter_cut = admit_prompt_with_cut(&mut sched, 400, 40_000, Some(256));

    let init = sched.plan_rank_local().unwrap();
    sched.commit(&init, Fence(1)).unwrap();
    let recs = state_records(&sched, &init, 1);
    sched.complete(Fence(1), &recs, Default::default()).unwrap();
    assert_eq!(
        sched.checkpoint_cut(sched.request(shorter_cut).unwrap()),
        Some(256),
        "test setup must anchor a 256-token checkpoint cut on shorter_cut"
    );

    let plan = sched
        .plan_packed_prefill_for_proposal(GraphKind::Prefill, 3, 512, 1024)
        .expect("expected 3-lane packed prefill plan");
    let slots: Vec<(u32, usize)> = plan
        .lanes()
        .iter()
        .map(|l| (l.request.slot, l.tokens))
        .collect();
    assert_eq!(
        slots,
        vec![
            (first_complete.slot, 300),
            (second_complete.slot, 400),
            (shorter_cut.slot, 256),
        ],
        "under remaining=324, no_longer_completes (slot={}, max_work=500>324) must not leapfrog shorter_cut (256<=324)",
        no_longer_completes.slot
    );
}

#[test]
fn packed_prefill_in_progress_lanes_enforce_remaining_budget_completion_and_clamped_work_order() {
    let build_sched = || {
        build_packed_prefill_budget_test_scheduler(&[
            (GraphKind::Prefill, 4, 256, 1024),
            (GraphKind::Prefill, 3, 512, 1024),
        ])
    };

    // Helper: initialize all 4 admitted lanes and advance each by one 256-token prefill chunk
    // so every lane is already started (`in_progress == true`, `consumed_tokens == 256 > 0`),
    // then drain any rank-local checkpoint snapshots.
    let advance_all_to_in_progress = |sched: &mut RequestScheduler, handles: [RequestHandle; 4]| {
        let mut fence = 1u64;
        let init = sched.plan_rank_local().unwrap();
        sched.commit(&init, Fence(fence)).unwrap();
        let recs = state_records(sched, &init, fence);
        sched.complete(Fence(fence), &recs, Default::default()).unwrap();
        fence += 1;

        let chunk = sched
            .plan_packed_prefill_for_proposal(GraphKind::Prefill, 4, 256, 1024)
            .expect("expected 4-lane 256-token chunk plan")
            .into_scheduled_plan(sched);
        assert_eq!(chunk.lanes.len(), 4);
        sched.commit(&chunk, Fence(fence)).unwrap();
        let mut chunk_recs = vec![CompletionRecord::default(); 4];
        for lane in &chunk.lanes {
            assert_eq!(lane.tokens, 256);
            let slot = lane.request.slot as usize;
            chunk_recs[slot] = records(lane.request, fence, 256, 0, -1, 1)[slot].clone();
        }
        sched
            .complete(Fence(fence), &chunk_recs, Default::default())
            .unwrap();
        fence += 1;

        while let Some(local) = sched.plan_rank_local() {
            sched.commit(&local, Fence(fence)).unwrap();
            let recs = state_records(sched, &local, fence);
            sched.complete(Fence(fence), &recs, Default::default()).unwrap();
            fence += 1;
        }
        for h in handles {
            let live = sched.request(h).unwrap();
            assert_eq!(live.consumed_tokens, 256);
            assert_eq!(live.prefix_tokens, 0);
        }
    };

    // Scenario A (pins step 1a `work <= remaining` demotion on already-started lanes):
    // All 4 lanes have already consumed 256 tokens (`in_progress == true`).
    // After admitting `first_complete` (300 rem) and `second_complete` (400 rem), only
    // `remaining = 324 < lane_limit (512)` remains in `packed_token_capacity = 1024`:
    // - `no_longer_completes` (500 rem, no cut) had `comp=true` at `lane_limit=512` but
    //   `work=500 > remaining=324`, so step 1a must NOT admit it.
    // - `shorter_cut` (400 rem, cut at 512 -> 256 work) has `work.min(324) = 256 < 324`,
    //   so step 1b must select `shorter_cut` ahead of `no_longer_completes`.
    {
        let mut sched = build_sched();
        let first_complete = admit_prompt_with_cut(&mut sched, 256 + 300, 100_000, None);
        let second_complete = admit_prompt_with_cut(&mut sched, 256 + 400, 200_000, None);
        let no_longer_completes = admit_prompt_with_cut(&mut sched, 256 + 500, 300_000, None);
        let shorter_cut = admit_prompt_with_cut(&mut sched, 256 + 400, 400_000, Some(256 + 256));
        advance_all_to_in_progress(
            &mut sched,
            [
                first_complete,
                second_complete,
                no_longer_completes,
                shorter_cut,
            ],
        );
        assert_eq!(
            sched.checkpoint_cut(sched.request(shorter_cut).unwrap()),
            Some(512),
            "test setup must anchor a checkpoint cut at token 512 (256 remaining work)"
        );

        let plan = sched
            .plan_packed_prefill_for_proposal(GraphKind::Prefill, 3, 512, 1024)
            .expect("expected 3-lane packed prefill plan for in-progress lanes");
        let slots: Vec<(u32, usize)> = plan
            .lanes()
            .iter()
            .map(|l| (l.request.slot, l.tokens))
            .collect();
        assert_eq!(
            slots,
            vec![
                (first_complete.slot, 300),
                (second_complete.slot, 400),
                (shorter_cut.slot, 256),
            ],
            "step 1a/1b must demote in-progress no_longer_completes (slot={}, work=500>324) behind shorter_cut (256<=324)",
            no_longer_completes.slot
        );
    }

    // Scenario B (pins step 1b `work.min(remaining)` clamping vs raw `work` on already-started lanes):
    // After `first_complete` (300 rem) and `second_complete` (400 rem), `remaining = 324`.
    // Both remaining in-progress lanes are non-completing (`comp == false`) and exceed `remaining = 324`:
    // - `earlier_long_cut` (1100 rem, cut at 256+384 -> `work=384`, earlier admission order)
    // - `later_short_rem` (700 rem, cut at 256+448 -> `work=448`, later admission order)
    // Raw `work` (`384 < 448`) would pick `earlier_long_cut`, but clamped `work.min(324) == 324`
    // ties both lanes and breaks by shorter `remaining_prompt` (`700 < 1100`), picking `later_short_rem`.
    {
        let mut sched = build_sched();
        let first_complete = admit_prompt_with_cut(&mut sched, 256 + 300, 500_000, None);
        let second_complete = admit_prompt_with_cut(&mut sched, 256 + 400, 600_000, None);
        let earlier_long_cut =
            admit_prompt_with_cut(&mut sched, 256 + 1100, 700_000, Some(256 + 384));
        let later_short_rem =
            admit_prompt_with_cut(&mut sched, 256 + 700, 800_000, Some(256 + 448));
        advance_all_to_in_progress(
            &mut sched,
            [
                first_complete,
                second_complete,
                earlier_long_cut,
                later_short_rem,
            ],
        );
        assert_eq!(
            sched.checkpoint_cut(sched.request(earlier_long_cut).unwrap()),
            Some(256 + 384),
            "test setup must anchor a checkpoint cut at token 640 (384 remaining work)"
        );
        assert_eq!(
            sched.checkpoint_cut(sched.request(later_short_rem).unwrap()),
            Some(256 + 448),
            "test setup must anchor a checkpoint cut at token 704 (448 remaining work)"
        );

        let plan = sched
            .plan_packed_prefill_for_proposal(GraphKind::Prefill, 3, 512, 1024)
            .expect("expected 3-lane packed prefill plan for clamped in-progress tie-break");
        let slots: Vec<(u32, usize)> = plan
            .lanes()
            .iter()
            .map(|l| (l.request.slot, l.tokens))
            .collect();
        assert_eq!(
            slots,
            vec![
                (first_complete.slot, 300),
                (second_complete.slot, 400),
                (later_short_rem.slot, 324),
            ],
            "step 1b must rank clamped non-completing in-progress lanes by (work.min(324), rem_p), selecting later_short_rem (700<1100) over earlier_long_cut (slot={}, work=384)",
            earlier_long_cut.slot
        );
    }

    // Scenario C (non-vacuously pins step 1a's `!comp` gate in `policy.rs`):
    // After `first_complete` (304 rem) and `second_complete` (400 rem), `remaining = 320`.
    // - `demoted_shorter_rem` (500 rem, no cut) has `comp == true` at `lane_limit=512`, `work=500 > 320`,
    //   so step 1a skips it and step 1b scores it at `(work.min(320), rem_p) = (320, 500)`.
    // - `non_completing_exact_fit` (1000 rem, cut at 256+320=576 -> `work=320`) has `comp == false`
    //   and `work == 320 <= remaining`. If step 1a dropped `!comp`, it would greedily admit
    //   `non_completing_exact_fit` in step 1a before step 1b compares `(320, 500)` vs `(320, 1000)`.
    // With `!comp` enforced, both lanes reach step 1b and `demoted_shorter_rem` wins on shorter
    // remaining prompt (`500 < 1000`).
    {
        let mut sched = build_sched();
        let first_complete = admit_prompt_with_cut(&mut sched, 256 + 304, 900_000, None);
        let second_complete = admit_prompt_with_cut(&mut sched, 256 + 400, 1_000_000, None);
        let demoted_shorter_rem = admit_prompt_with_cut(&mut sched, 256 + 500, 1_100_000, None);
        let non_completing_exact_fit =
            admit_prompt_with_cut(&mut sched, 256 + 1000, 1_200_000, Some(256 + 320));
        advance_all_to_in_progress(
            &mut sched,
            [
                first_complete,
                second_complete,
                demoted_shorter_rem,
                non_completing_exact_fit,
            ],
        );
        assert_eq!(
            sched.checkpoint_cut(sched.request(non_completing_exact_fit).unwrap()),
            Some(256 + 320),
            "test setup must anchor a checkpoint cut at token 576 (320 remaining work == remaining budget)"
        );

        let plan = sched
            .plan_packed_prefill_for_proposal(GraphKind::Prefill, 3, 512, 1024)
            .expect("expected 3-lane packed prefill plan for step 1a !comp gate pin");
        let slots: Vec<(u32, usize)> = plan
            .lanes()
            .iter()
            .map(|l| (l.request.slot, l.tokens))
            .collect();
        assert_eq!(
            slots,
            vec![
                (first_complete.slot, 304),
                (second_complete.slot, 400),
                (demoted_shorter_rem.slot, 320),
            ],
            "step 1a must exclude non-completing non_completing_exact_fit (slot={}, work=320==remaining, rem_p=1000) so step 1b picks demoted_shorter_rem (rem_p=500)",
            non_completing_exact_fit.slot
        );
    }
}
