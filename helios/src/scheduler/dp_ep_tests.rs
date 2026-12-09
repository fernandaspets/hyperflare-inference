/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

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
