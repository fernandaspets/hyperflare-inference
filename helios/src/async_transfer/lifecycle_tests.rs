/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Bounded trace conformance against `verification/helios-lifecycle/AsyncTransfer.tla`.

use std::{
    collections::{BTreeSet, VecDeque},
    fs,
    path::Path,
};

use super::{
    ring::{
        COMPLETION_ERROR_BIT, ChannelState, ErrorCode, ExtentEntry, Priority, ValidatedCommand,
        completion_error_sentinel,
    },
    scheduler::TransferScheduler,
};

/// Compact 23-integer projection shared with `AsyncTransfer.tla`.
///
/// `[phase, active_epoch, q_io, q_dma, in_dem_io, in_bg_io, in_dem_dma, in_bg_dma,
///   b_in_io, b_q_dma, b_in_dma, free_bounce, can_release, faulted_dma, unflushed_io,
///   hw_signaled_faulted, q_d2h, in_d2h, faulted_d2h, hw_signaled_faulted_d2h,
///   bg_b_in_io, bg_b_q_dma, bg_b_in_dma]`
type Projection = [i64; 23];

fn project(sched: &TransferScheduler) -> Projection {
    let in_bg_io = sched.bg_io_inflight();
    let in_dem_io = sched.inflight_io_count() - in_bg_io;
    let in_bg_dma = sched.bg_dma_inflight();
    let in_dem_dma = sched.inflight_dma_count() - in_bg_dma;
    [
        sched.state() as i64,
        sched.active_epoch() as i64,
        sched.queued_io_count() as i64,
        sched.queued_dma_count() as i64,
        in_dem_io as i64,
        in_bg_io as i64,
        in_dem_dma as i64,
        in_bg_dma as i64,
        sched.bounce_in_io() as i64,
        sched.bounce_in_qdma() as i64,
        sched.bounce_in_dma() as i64,
        sched.free_bounce_count() as i64,
        i64::from(sched.can_release_memory()),
        sched.faulted_dma_count() as i64,
        sched.unflushed_io_count() as i64,
        sched.hw_signaled_faulted_dma_count() as i64,
        sched.queued_d2h_count() as i64,
        sched.inflight_d2h_count() as i64,
        sched.faulted_d2h_count() as i64,
        sched.hw_signaled_faulted_d2h_count() as i64,
        sched.bg_bounce_in_io() as i64,
        sched.bg_bounce_in_qdma() as i64,
        sched.bg_bounce_in_dma() as i64,
    ]
}

fn format_json_vec(v: &Projection) -> String {
    format!("{v:?}")
}

fn dummy_extent() -> ExtentEntry {
    ExtentEntry {
        file_index: 0,
        offset: 4096,
        nbytes: 4096,
    }
}

/// Explore bounded operation sequences on the production [`TransferScheduler`] and assert every
/// lifecycle, priority-preemption, epoch-cancellation, bounce-slot, and drain safety invariant.
///
/// Emits `ASYNC_TRANSFER_EDGE [before, [action_kind, 0, 0], after]` lines on stdout for
/// `verification/helios-lifecycle/check.py` observed-edge conformance against `AsyncTransfer.tla`.
#[test]
fn async_transfer_scheduler_matches_lifecycle_model() {
    let max_total_io = 2usize;
    let max_bg_io = 1usize;
    let max_total_dma = 2usize;
    let max_bg_dma = 1usize;
    let max_d2h = 1usize;
    let bounce_slots = 2usize;

    let initial = TransferScheduler::new(
        max_total_io,
        max_bg_io,
        max_total_dma,
        max_bg_dma,
        bounce_slots,
    )
    .with_max_d2h(max_d2h);

    let mut edges: BTreeSet<(Projection, i64, Projection)> = BTreeSet::new();
    let mut visited: BTreeSet<(Projection, (usize, usize, usize, usize), usize, usize, usize)> =
        BTreeSet::new();
    let mut frontier: VecDeque<(TransferScheduler, Vec<u64>, Vec<u64>, Vec<u64>, usize)> =
        VecDeque::from([(initial, Vec::new(), Vec::new(), Vec::new(), 0)]);

    while let Some((sched, io_ids, dma_ids, d2h_ids, depth)) = frontier.pop_front() {
        let before = project(&sched);
        // Core safety assertions on every reachable Rust state.
        assert!(
            sched.bg_io_inflight() <= max_bg_io,
            "background IO depth exceeded cap"
        );
        assert!(
            sched.bg_dma_inflight() <= max_bg_dma,
            "background DMA depth exceeded cap"
        );
        assert!(sched.inflight_io_count() <= max_total_io);
        assert!(sched.inflight_dma_count() <= max_total_dma);
        assert!(sched.inflight_d2h_count() <= max_d2h);
        assert!(
            sched.faulted_dma_count() <= sched.inflight_dma_count(),
            "faulted DMA count exceeded inflight DMA count"
        );
        assert!(
            sched.faulted_d2h_count() <= sched.inflight_d2h_count(),
            "faulted D2H count exceeded inflight D2H count"
        );
        assert!(
            sched.hw_signaled_faulted_dma_count() <= sched.faulted_dma_count(),
            "hw-signaled faulted DMA count exceeded faulted DMA count"
        );
        assert!(
            sched.hw_signaled_faulted_d2h_count() <= sched.faulted_d2h_count(),
            "hw-signaled faulted D2H count exceeded faulted D2H count"
        );
        assert!(
            sched.unflushed_io_count() <= sched.inflight_io_count(),
            "unflushed IO count exceeded inflight IO count"
        );
        if sched.faulted_dma_count() > 0
            || sched.faulted_d2h_count() > 0
            || sched.unflushed_io_count() > 0
        {
            assert!(
                !sched.can_release_memory(),
                "faulted DMA and unflushed IO must retain inflight and bounce ownership"
            );
        }
        assert_eq!(
            sched.free_bounce_count()
                + sched.bounce_in_io()
                + sched.bounce_in_qdma()
                + sched.bounce_in_dma(),
            bounce_slots,
            "bounce slot conservation violated"
        );
        assert!(
            sched.bg_bounce_held() <= sched.max_bg_bounce_slots(),
            "background bounce residency exceeded cap"
        );
        if sched.inflight_io_count() > 0
            || sched.inflight_dma_count() > 0
            || sched.inflight_d2h_count() > 0
        {
            assert!(
                !sched.can_release_memory(),
                "in-flight work must block memory release"
            );
        }
        if sched.state() == ChannelState::FailedDrain {
            assert!(
                !sched.can_release_memory(),
                "failed drain must retain pinned memory"
            );
        }
        if sched.state() == ChannelState::Stopped {
            assert_eq!(sched.inflight_io_count(), 0);
            assert_eq!(sched.inflight_dma_count(), 0);
            assert_eq!(sched.inflight_d2h_count(), 0);
            assert_eq!(
                sched.free_bounce_count(),
                bounce_slots,
                "stopped channel leaked bounce slot"
            );
            assert!(sched.can_release_memory());
        }

        if depth >= 7 {
            continue;
        }
        let key = (
            before,
            sched.queue_shape_key(),
            io_ids.len(),
            dma_ids.len(),
            d2h_ids.len(),
        );
        if !visited.insert(key) {
            continue;
        }

        let mut push_next = |action: i64,
                             next: TransferScheduler,
                             next_io: Vec<u64>,
                             next_dma: Vec<u64>,
                             next_d2h: Vec<u64>| {
            let after = project(&next);
            edges.insert((before, action, after));
            frontier.push_back((next, next_io, next_dma, next_d2h, depth + 1));
        };

        // 1. Start
        if sched.state() == ChannelState::Idle {
            let mut n = sched.clone();
            n.start().unwrap();
            push_next(1, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
        }

        // 2. Enqueue commands while Running (bounded queue size for finite exploration).
        if sched.state() == ChannelState::Running
            && sched.queued_io_count() + sched.queued_dma_count() + sched.queued_d2h_count() < 2
        {
            for (prio, epoch) in [
                (Priority::Demand, 0u64),
                (Priority::Prefetch, 0u64),
                (Priority::Warm, 1u64),
            ] {
                // DiskToHost
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::DiskToHost {
                    priority: prio,
                    extent: dummy_extent(),
                    host_offset: 0,
                    epoch,
                    completion_slot: Some(0),
                    signal_value: 1,
                });
                push_next(2, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());

                // HostToDev
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::HostToDev {
                    priority: prio,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: 4096,
                    epoch,
                    completion_slot: Some(0),
                    signal_value: 2,
                });
                push_next(2, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());

                // Fused DiskToDev (bounce slot)
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::DiskToDev {
                    priority: prio,
                    extent: dummy_extent(),
                    host_offset: None,
                    device_offset: 0,
                    epoch,
                    completion_slot: Some(0),
                    signal_value: 3,
                });
                push_next(2, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());

                // DevToHost
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::DevToHost {
                    priority: prio,
                    host_offset: 0,
                    device_offset: 0,
                    nbytes: 4096,
                    epoch,
                    completion_slot: Some(0),
                    signal_value: 4,
                });
                push_next(2, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
            }

            // 3. CancelEpoch (0 -> 1 -> 2)
            if sched.active_epoch() < 2 {
                let mut n = sched.clone();
                n.enqueue(ValidatedCommand::CancelEpoch {
                    min_epoch: sched.active_epoch() + 1,
                    completion_slot: None,
                    signal_value: 0,
                });
                push_next(3, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
            }
        }

        // 4. Dispatch IO
        {
            let mut n = sched.clone();
            if let Some(op) = n.pop_next_io() {
                if op.priority.is_background() {
                    assert!(op.epoch >= sched.active_epoch());
                }
                let mut n_io = io_ids.clone();
                n_io.push(op.op_id);
                push_next(4, n, n_io, dma_ids.clone(), d2h_ids.clone());
            }
        }

        // 5. Dispatch DMA
        {
            let mut n = sched.clone();
            if let Some(op) = n.pop_next_dma() {
                if op.priority.is_background() {
                    assert!(op.epoch >= sched.active_epoch());
                }
                let mut n_dma = dma_ids.clone();
                n_dma.push(op.op_id);
                push_next(5, n, io_ids.clone(), n_dma, d2h_ids.clone());
            }
        }

        // 13. Dispatch D2H
        {
            let mut n = sched.clone();
            if let Some(op) = n.pop_next_d2h() {
                if op.priority.is_background() {
                    assert!(op.epoch >= sched.active_epoch());
                }
                let mut n_d2h = d2h_ids.clone();
                n_d2h.push(op.op_id);
                push_next(13, n, io_ids.clone(), dma_ids.clone(), n_d2h);
            }
        }

        // 12. Flush staged IO SQEs (partial and full flush).
        if matches!(sched.state(), ChannelState::Running | ChannelState::Draining)
            && sched.unflushed_io_count() > 0
        {
            for count in 1..=sched.unflushed_io_count() {
                let mut n = sched.clone();
                let marked = n.mark_io_flushed(count);
                assert_eq!(marked, count);
                push_next(12, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
            }
        }

        // 6. Complete any in-flight IO (both ok=true for flushed ops and ok=false for any op).
        for (idx, &op_id) in io_ids.iter().enumerate() {
            let is_flushed = sched.is_io_flushed(op_id);
            for ok in [true, false] {
                let mut n = sched.clone();
                let before_count = n.inflight_io_count();
                let notice = n.complete_io(op_id, ok);
                if ok && !is_flushed {
                    assert!(
                        notice.is_none() && n.inflight_io_count() == before_count,
                        "unflushed IO must not complete with ok=true before kernel submission"
                    );
                    continue;
                }
                if !ok {
                    let notice = notice.expect("failed IO must emit an error completion notice");
                    assert_eq!(notice.error, ErrorCode::IoFailure);
                    assert_eq!(
                        notice.signal_value,
                        completion_error_sentinel(ErrorCode::IoFailure),
                        "failed transfer must signal error sentinel, not success value"
                    );
                    assert_ne!(notice.signal_value & COMPLETION_ERROR_BIT, 0);
                }
                let mut n_io = io_ids.clone();
                n_io.remove(idx);
                push_next(6, n, n_io, dma_ids.clone(), d2h_ids.clone());
            }
        }

        // 7. Complete any in-flight DMA
        for (idx, &op_id) in dma_ids.iter().enumerate() {
            let was_faulted = sched.is_dma_faulted(op_id);
            for ok in [true, false] {
                let mut n = sched.clone();
                let notice = n.complete_dma(op_id, ok);
                if was_faulted {
                    assert!(
                        notice.is_none(),
                        "already-faulted DMA must not emit a duplicate or success notice on drain"
                    );
                } else if !ok {
                    let notice = notice.expect("failed DMA must emit an error completion notice");
                    assert_eq!(notice.error, ErrorCode::CudaFailure);
                    assert_eq!(
                        notice.signal_value,
                        completion_error_sentinel(ErrorCode::CudaFailure),
                        "failed transfer must signal error sentinel, not success value"
                    );
                    assert_ne!(notice.signal_value & COMPLETION_ERROR_BIT, 0);
                }
                let mut n_dma = dma_ids.clone();
                n_dma.remove(idx);
                push_next(7, n, io_ids.clone(), n_dma, d2h_ids.clone());
            }
        }

        // 14. Complete any in-flight D2H
        for (idx, &op_id) in d2h_ids.iter().enumerate() {
            let was_faulted = sched.is_d2h_faulted(op_id);
            for ok in [true, false] {
                let mut n = sched.clone();
                let notice = n.complete_d2h(op_id, ok);
                if was_faulted {
                    assert!(
                        notice.is_none(),
                        "already-faulted D2H must not emit a duplicate or success notice on drain"
                    );
                } else if !ok {
                    let notice = notice.expect("failed D2H must emit an error completion notice");
                    assert_eq!(notice.error, ErrorCode::CudaFailure);
                    assert_eq!(
                        notice.signal_value,
                        completion_error_sentinel(ErrorCode::CudaFailure),
                        "failed transfer must signal error sentinel, not success value"
                    );
                    assert_ne!(notice.signal_value & COMPLETION_ERROR_BIT, 0);
                }
                let mut n_d2h = d2h_ids.clone();
                n_d2h.remove(idx);
                push_next(14, n, io_ids.clone(), dma_ids.clone(), n_d2h);
            }
        }

        // 11. Mark an in-flight DMA faulted after partial CUDA submission failure,
        // both before and after `cuStreamWriteValue64_v2` hardware signaling.
        if matches!(sched.state(), ChannelState::Running | ChannelState::Draining) {
            for &op_id in &dma_ids {
                if sched.is_dma_faulted(op_id) {
                    continue;
                }
                for hardware_signaled in [false, true] {
                    let mut n = sched.clone();
                    let notice = n
                        .mark_dma_faulted(op_id, hardware_signaled)
                        .expect("unfaulted in-flight DMA must transition to faulted");
                    assert_eq!(notice.error, ErrorCode::CudaFailure);
                    if hardware_signaled {
                        assert!(
                            notice.completion_slot.is_none(),
                            "hardware-signaled faulted DMA must not overwrite live/reused completion slot"
                        );
                    } else {
                        assert!(
                            notice.completion_slot.is_some(),
                            "un-signaled faulted DMA must report its completion slot for error sentinel"
                        );
                        assert_eq!(
                            notice.signal_value,
                            completion_error_sentinel(ErrorCode::CudaFailure),
                            "failed transfer must signal error sentinel, not success value"
                        );
                    }
                    assert_eq!(
                        n.inflight_dma_count(),
                        sched.inflight_dma_count(),
                        "faulted DMA must retain inflight and bounce ownership"
                    );
                    assert_eq!(
                        n.free_bounce_count(),
                        sched.free_bounce_count(),
                        "faulted DMA must retain inflight and bounce ownership"
                    );
                    assert_eq!(
                        n.bounce_in_dma(),
                        sched.bounce_in_dma(),
                        "faulted DMA must retain inflight and bounce ownership"
                    );
                    assert!(!n.can_release_memory());
                    push_next(11, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
                }
            }

            // 15. Mark an in-flight D2H faulted after partial CUDA submission failure.
            for &op_id in &d2h_ids {
                if sched.is_d2h_faulted(op_id) {
                    continue;
                }
                for hardware_signaled in [false, true] {
                    let mut n = sched.clone();
                    let notice = n
                        .mark_d2h_faulted(op_id, hardware_signaled)
                        .expect("unfaulted in-flight D2H must transition to faulted");
                    assert_eq!(notice.error, ErrorCode::CudaFailure);
                    if hardware_signaled {
                        assert!(
                            notice.completion_slot.is_none(),
                            "hardware-signaled faulted D2H must not overwrite live/reused completion slot"
                        );
                    } else {
                        assert!(
                            notice.completion_slot.is_some(),
                            "un-signaled faulted D2H must report its completion slot for error sentinel"
                        );
                        assert_eq!(
                            notice.signal_value,
                            completion_error_sentinel(ErrorCode::CudaFailure),
                            "failed transfer must signal error sentinel, not success value"
                        );
                    }
                    assert_eq!(
                        n.inflight_d2h_count(),
                        sched.inflight_d2h_count(),
                        "faulted D2H must retain inflight ownership"
                    );
                    assert!(!n.can_release_memory());
                    push_next(15, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
                }
            }
        }

        // 8. BeginDrain
        if matches!(sched.state(), ChannelState::Idle | ChannelState::Running) {
            let mut n = sched.clone();
            n.begin_drain().unwrap();
            push_next(8, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
        }

        // 9 / 10 / 16. FinishDrain and FinishPause (confirmed and unconfirmed)
        if sched.state() == ChannelState::Draining {
            for stream_drained in [true, false] {
                let mut n = sched.clone();
                let res = n.finish_drain(stream_drained);
                if stream_drained && io_ids.is_empty() && dma_ids.is_empty() && d2h_ids.is_empty() {
                    assert!(res.is_ok());
                    assert_eq!(n.state(), ChannelState::Stopped);
                    push_next(9, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
                } else {
                    assert!(
                        res.is_err(),
                        "unconfirmed drain must not complete into Stopped"
                    );
                    assert_eq!(n.state(), ChannelState::FailedDrain);
                    push_next(10, n, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
                }

                let mut p = sched.clone();
                let pause_res = p.finish_pause(stream_drained);
                if stream_drained && io_ids.is_empty() && dma_ids.is_empty() && d2h_ids.is_empty() {
                    assert!(pause_res.is_ok());
                    assert_eq!(p.state(), ChannelState::Idle);
                    push_next(16, p, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
                } else {
                    assert!(
                        pause_res.is_err(),
                        "unconfirmed pause drain must not return to Idle"
                    );
                    assert_eq!(p.state(), ChannelState::FailedDrain);
                    push_next(10, p, io_ids.clone(), dma_ids.clone(), d2h_ids.clone());
                }
            }
        }
    }

    // Explicit guard check: CancelEpoch must drop stale Prefetch/Warm but preserve Demand.
    {
        let mut s = TransferScheduler::new(2, 1, 2, 1, 1);
        s.start().unwrap();
        s.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Demand,
            host_offset: 0,
            device_offset: 0,
            nbytes: 4096,
            epoch: 0,
            completion_slot: Some(0),
            signal_value: 7,
        });
        s.enqueue(ValidatedCommand::HostToDev {
            priority: Priority::Prefetch,
            host_offset: 4096,
            device_offset: 4096,
            nbytes: 4096,
            epoch: 0,
            completion_slot: Some(0),
            signal_value: 8,
        });
        s.advance_epoch(1);
        assert_eq!(
            s.queued_dma_count(),
            1,
            "cancel_epoch must preserve Demand and drop stale Prefetch"
        );
    }

    assert!(
        edges.len() >= 200,
        "expected rich explored transition graph, observed only {} edges",
        edges.len()
    );

    for (before, action, after) in &edges {
        println!(
            "ASYNC_TRANSFER_EDGE [{}, [{action}, 0, 0], {}]",
            format_json_vec(before),
            format_json_vec(after)
        );
    }

    if let Ok(path) = std::env::var("FLARE_ASYNC_TRANSFER_TRACE") {
        let mut out = String::new();
        for (before, action, after) in &edges {
            out.push_str(&format!(
                "[{}, [{action}, 0, 0], {}]\n",
                format_json_vec(before),
                format_json_vec(after)
            ));
        }
        fs::write(Path::new(&path), out).expect("write AsyncTransfer trace edges");
    }
}
