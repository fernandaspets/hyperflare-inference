/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lockstep mid-wave `Wide -> Narrow` downshift orchestration for dual-catalog
//! DP-EP serving.
//!
//! When a dual-catalog DP-EP deployment drains down to sustained low concurrency in Wide
//! mode (e.g., `<= 16` lanes without a shared host store, or `<= 24` with one),
//! [`DpEpCoordinator::agree_wave_with_downshift`] transitions the fleet unanimously to
//! [`ExecutionMode::Narrow`] with `live_downshift = true`. Every rank then calls
//! [`execute_wide_to_narrow_downshift`] in lockstep:
//!
//! 1. Each rank parks its live Wide `Decode` slots via `park_with_tokens_and_mask`,
//!    preserving the client SSE channel, output accounting, seed continuation, and
//!    grammar/stop/reasoning state without interrupting the stream.
//! 2. Ranks stage shadow templates and `'static` replay metadata into [`DownshiftStaging`]
//!    inside `DualModeIngress` and synchronize at an abort-aware coordinator barrier whose
//!    release callback orders all migrated requests canonically by `(owner_rank, owner_slot)`
//!    and assigns identical `narrow_request_id`s across all `W` ranks.
//! 3. Every rank flushes Wide gauges, swaps its scheduler catalog to `Narrow`, pairs
//!    owned deliveries with its rank-local `Parked<'a>` and reconstructs lockstep shadow
//!    `Parked<'a>` on peer ranks, pushes all entries into `worker.parked` in identical
//!    order, and enters the Narrow loop where `RetryDeferred -> admit_narrow_item`
//!    unanimously re-admits them (automatically taking the 4-rank parallel host restore
//!    path when `shared_host_store()` is attached).

use std::collections::HashMap;

use crate::{
    Error, Result,
    execution::{
        dp_ep::{DpEpCoordinator, ExecutionMode},
        split_chain::DpEpSplitChain,
    },
};

use super::{
    Carried, Incoming, Parked, Worker,
    dp_ep_runtime::{DpEpFleetMetrics, DualModeIngress, sync_scheduler_mode},
};

/// `'static` per-request metadata broadcast to shadow ranks during mid-wave
/// `Wide -> Narrow` downshift so each shadow rank reconstructs lockstep `Parked<'a>` state.
#[derive(Clone)]
pub(super) struct DownshiftShadowMeta {
    pub(super) last_token: Option<u32>,
    pub(super) carried: Carried,
    pub(super) checkpoint_accounting: crate::scheduler::CheckpointAccounting,
    pub(super) initial_prompt_tokens: usize,
    pub(super) held_logprobs: std::collections::VecDeque<Option<crate::execution::TokenLogprobs>>,
    /// Exact `OutputConfig` option passed to `output::Decoder::new` on the owner
    /// (`Some(cfg)` when a reasoning decoder is live, `None` when none is active).
    pub(super) reasoning_config: Option<Option<crate::output::OutputConfig>>,
    pub(super) reasoning_open: Option<bool>,
}

/// Per-rank delivery produced by the downshift barrier release callback in canonical
/// `(owner_rank, owner_slot)` order.
pub(super) enum DownshiftDelivery {
    Owned {
        owner_slot: usize,
        narrow_request_id: u64,
    },
    Shadow {
        incoming: Incoming,
        meta: DownshiftShadowMeta,
    },
}

struct StagedWideRequest {
    owner_rank: usize,
    owner_slot: usize,
    shadow_template: Incoming,
    meta: DownshiftShadowMeta,
}

/// Cross-rank staging state held inside `DualIngressInner` for lockstep mid-wave
/// `Wide -> Narrow` handoff.
pub(super) struct DownshiftStaging {
    staged: Vec<StagedWideRequest>,
    deliveries: Vec<Vec<DownshiftDelivery>>,
}

impl DownshiftStaging {
    pub(super) fn new(world_size: usize) -> Self {
        Self {
            staged: Vec::new(),
            deliveries: (0..world_size).map(|_| Vec::new()).collect(),
        }
    }

    pub(super) fn push_staged(
        &mut self,
        owner_rank: usize,
        owner_slot: usize,
        shadow_template: Incoming,
        meta: DownshiftShadowMeta,
    ) {
        self.staged.push(StagedWideRequest {
            owner_rank,
            owner_slot,
            shadow_template,
            meta,
        });
    }

    /// Canonically orders all staged Wide requests by `(owner_rank, owner_slot)`, assigns
    /// sequential `narrow_request_id`s, and populates identical-order per-rank deliveries.
    pub(super) fn finalize(&mut self, world_size: usize, next_narrow_request_id: &mut u64) {
        self.staged
            .sort_by_key(|entry| (entry.owner_rank, entry.owner_slot));
        for q in &mut self.deliveries {
            q.clear();
        }
        let drained: Vec<StagedWideRequest> = std::mem::take(&mut self.staged);
        for mut entry in drained {
            let request_id = *next_narrow_request_id;
            *next_narrow_request_id = request_id.wrapping_add(1).max(1);
            entry.shadow_template.narrow_request_id = request_id;
            for dst_rank in 0..world_size {
                if dst_rank == entry.owner_rank {
                    self.deliveries[dst_rank].push(DownshiftDelivery::Owned {
                        owner_slot: entry.owner_slot,
                        narrow_request_id: request_id,
                    });
                } else {
                    self.deliveries[dst_rank].push(DownshiftDelivery::Shadow {
                        incoming: entry.shadow_template.clone_shadow_replica(),
                        meta: entry.meta.clone(),
                    });
                }
            }
        }
    }

    pub(super) fn take_deliveries(&mut self, rank: usize) -> Vec<DownshiftDelivery> {
        self.deliveries
            .get_mut(rank)
            .map(std::mem::take)
            .unwrap_or_default()
    }

    pub(super) fn close_and_fail_all(&mut self, error: &Error) {
        for entry in self.staged.drain(..) {
            entry.shadow_template.fail(error.clone());
        }
        for q in &mut self.deliveries {
            for delivery in q.drain(..) {
                if let DownshiftDelivery::Shadow { incoming, .. } = delivery {
                    incoming.fail(error.clone());
                }
            }
        }
    }
}

fn fail_local_owned(local_owned: &mut HashMap<usize, (Incoming, Parked<'_>)>, err: &Error) {
    for (_, (incoming, _)) in local_owned.drain() {
        incoming.fail(err.clone());
    }
}

/// Executes the lockstep mid-wave `Wide -> Narrow` downshift handoff across all
/// `W` ranks after [`DpEpCoordinator::agree_wave_with_downshift`] returns
/// `DpEpWaveDecision::ReturnToNarrow` with `live_downshift == true`.
pub(super) fn execute_wide_to_narrow_downshift(
    rank: usize,
    worker: &mut Worker<'_>,
    coordinator: &DpEpCoordinator,
    fleet_metrics: &DpEpFleetMetrics,
    dual: &DualModeIngress,
    split_chain: Option<&DpEpSplitChain>,
) -> Result<()> {
    if rank == 0
        && let Some(chain) = split_chain
    {
        chain.clear_settled();
    }

    let mut local_owned: HashMap<usize, (Incoming, Parked<'_>)> = HashMap::new();
    let local_stage_res: Result<()> = (|| {
        let parked_slots = worker.park_wide_slots_for_narrow_downshift()?;
        let mut staged = Vec::with_capacity(parked_slots.len());
        for (wide_slot, incoming, parked) in parked_slots {
            let initial_prompt_tokens = parked
                .carried
                .prompt_tokens
                .unwrap_or(incoming.prompt.tokens.len());
            debug_assert_eq!(
                parked.reasoning.is_some(),
                parked.reasoning_config.is_some(),
                "downshift parked reasoning decoder and recorded config must stay in sync"
            );
            let meta = DownshiftShadowMeta {
                last_token: parked.last_token,
                carried: parked.carried,
                checkpoint_accounting: parked.checkpoint_accounting.clone(),
                initial_prompt_tokens,
                held_logprobs: parked.held_logprobs.clone(),
                reasoning_config: parked.reasoning_config.clone(),
                reasoning_open: parked
                    .reasoning
                    .as_ref()
                    .map(super::super::output::Decoder::reasoning_open),
            };
            let shadow_template = incoming.clone_shadow_replica();
            staged.push((wide_slot, shadow_template, meta));
            local_owned.insert(wide_slot, (incoming, parked));
        }
        dual.stage_wide_downshift(rank, staged);
        Ok(())
    })();
    if let Err(err) = local_stage_res {
        fail_local_owned(&mut local_owned, &err);
        coordinator.abort(err.clone());
        return Err(err);
    }

    // Barrier: wait for all `W` ranks to park & stage, then canonically sort and
    // broadcast deliveries in `(owner_rank, owner_slot)` order before any rank wakes.
    if let Err(err) = coordinator.startup_barrier_with_release(rank, || {
        dual.finalize_wide_downshift();
    }) {
        fail_local_owned(&mut local_owned, &err);
        return Err(err);
    }

    // Flush Wide-mode slot counts (`0` active after parking), swap scheduler catalog
    // to Narrow, and install all migrated `(Incoming, Parked)` items in identical order.
    fleet_metrics.update_worker(rank, worker, false);
    let post_barrier: Result<()> = (|| {
        sync_scheduler_mode(worker, ExecutionMode::Narrow)?;
        let deliveries = dual.take_wide_downshift_deliveries(rank);
        for delivery in deliveries {
            match delivery {
                DownshiftDelivery::Owned {
                    owner_slot,
                    narrow_request_id,
                } => {
                    let (mut incoming, parked) = local_owned.remove(&owner_slot).ok_or_else(|| {
                        Error::execution(
                            crate::ExecutionError::State,
                            format!(
                                "DP-EP downshift rank {rank} missing owned slot {owner_slot} after barrier"
                            ),
                        )
                    })?;
                    incoming.narrow_request_id = narrow_request_id;
                    worker.parked.push_back((incoming, parked));
                }
                DownshiftDelivery::Shadow { incoming, meta } => {
                    let parked =
                        worker.reconstruct_shadow_parked_for_downshift(&incoming, &meta)?;
                    worker.parked.push_back((incoming, parked));
                }
            }
        }
        if !local_owned.is_empty() {
            return Err(Error::execution(
                crate::ExecutionError::State,
                format!(
                    "DP-EP downshift rank {rank} left {} unconsumed owned slot(s) after delivery",
                    local_owned.len()
                ),
            ));
        }
        Ok(())
    })();
    if let Err(err) = post_barrier {
        fail_local_owned(&mut local_owned, &err);
        coordinator.abort(err.clone());
        return Err(err);
    }
    fleet_metrics.update_worker(rank, worker, true);
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashMap,
        sync::{Arc, Mutex, atomic::Ordering},
        thread,
        time::Duration,
    };

    use crate::{
        execution::dp_ep::{ExecutionMode, WideDownshiftConfig},
        server::{
            runtime::{
                Carried, GenerationEvent, Incoming, ReasoningCut,
                dp_ep_runtime::{DpEpFleetMetrics, DualModeIngress},
            },
            stops::TokenStops,
        },
    };

    use super::super::dp_ep_runtime::tests::{
        MockEpFabric, assert_prometheus_idle_slot_gauges, dual_catalog_fixture, make_dual_incoming,
        plain_prompt, spawn_dual_mode_cluster_with_chain,
    };

    fn collect_stream(
        mut stream: super::super::Generation,
    ) -> (Vec<u32>, Option<(usize, u32, &'static str, Option<String>)>) {
        let mut tokens = Vec::new();
        let mut finished = None;
        while let Some(ev) = stream.events.blocking_recv() {
            match ev {
                GenerationEvent::Token(t) => tokens.push(t),
                GenerationEvent::LogprobToken(lp) => tokens.push(lp.token),
                GenerationEvent::Protocol(pieces) => {
                    for p in pieces {
                        if let crate::output::Piece::Text(text) = p {
                            tokens.extend(text.bytes().map(u32::from));
                        }
                    }
                }
                GenerationEvent::Finished {
                    prompt_tokens,
                    generated_tokens,
                    reason,
                    stop_sequence,
                    ..
                } => {
                    finished = Some((prompt_tokens, generated_tokens, reason, stop_sequence));
                }
                GenerationEvent::Error(err) | GenerationEvent::AdmissionRejected(err) => {
                    panic!("unexpected stream failure: {err}");
                }
                GenerationEvent::ObservedToken { .. } | GenerationEvent::PromptLogprobs { .. } => {}
            }
        }
        (tokens, finished)
    }

    #[test]
    fn dp4_ep4_midwave_wide_to_narrow_downshift_preserves_multi_rank_streams_without_interruption()
    {
        // `narrow_lanes = 4` -> without host store `max_active_lanes = 2`.
        // Enqueue 8 requests (> 4) so the fleet escalates to Wide across all 4 ranks:
        // 6 short requests (`max_new_tokens = 2`) finish quickly in Wide, leaving 2 long
        // straggler requests (`max_new_tokens = 48`) on distinct owning ranks.
        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.limits.pages = 256;
        let total_slots = (config.limits.max_active * 4) as u64;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(
                config,
                manifest,
                frontend,
                fabric.clone(),
                Vec::new(),
            );
        coordinator.set_wide_downshift_config(WideDownshiftConfig {
            hysteresis_waves: 2,
            cooldown_waves: 2,
            max_reprefill_tokens: 512_000,
            min_remaining_tokens: 8,
            shared_host_store: false,
        });

        let mut short_streams = Vec::new();
        let mut long_streams = Vec::new();
        for i in 0..8usize {
            let is_long = i == 0 || i == 1;
            let max_new = if is_long { 48 } else { 2 };
            let prompt: Vec<u32> = (0..12).map(|k| 65 + ((i * 3 + k) % 26) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, max_new, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            if is_long {
                long_streams.push((12usize, max_new, s));
            } else {
                short_streams.push((12usize, max_new, s));
            }
        }
        coordinator.wake_all();

        for (plen, max_new, s) in short_streams {
            let (toks, fin) = collect_stream(s);
            assert_eq!(toks.len(), max_new as usize);
            let (p_toks, g_toks, reason, _) = fin.expect("short stream finished");
            assert_eq!(p_toks, plen);
            assert_eq!(g_toks, max_new);
            assert_eq!(reason, "length");
        }
        for (plen, max_new, s) in long_streams {
            let (toks, fin) = collect_stream(s);
            assert_eq!(
                toks.len(),
                max_new as usize,
                "long stream must receive every token seamlessly across mid-wave Wide -> Narrow downshift"
            );
            let (p_toks, g_toks, reason, _) = fin.expect("long stream finished");
            assert_eq!(p_toks, plen);
            assert_eq!(g_toks, max_new);
            assert_eq!(reason, "length");
        }

        // Verify the cluster genuinely executed Wide graphs AND mid-generation Narrow decode
        // graphs (live_lanes == 2 in Narrow before the two stragglers finished!).
        let saw_wide_decode = fabric.has_decode_launch(false, 1);
        let saw_narrow_midwave_decode_two = fabric.has_decode_launch(true, 2);
        assert!(
            saw_wide_decode,
            "expected Wide decode waves during the 8-request burst"
        );
        assert!(
            saw_narrow_midwave_decode_two,
            "expected live mid-wave Wide -> Narrow downshift to decode both stragglers on Narrow graphs"
        );
        assert_eq!(coordinator.mode(), ExecutionMode::Narrow);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert!(coordinator.is_aborted().is_none());

        thread::sleep(Duration::from_millis(20));
        assert_prometheus_idle_slot_gauges(&metrics, total_slots, "mid-wave downshift drain");

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_midwave_downshift_preserves_stop_sequences_and_reasoning_cut_in_lockstep() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.limits.pages = 256;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(
                config,
                manifest,
                frontend,
                fabric.clone(),
                Vec::new(),
            );
        coordinator.set_wide_downshift_config(WideDownshiftConfig {
            hysteresis_waves: 2,
            cooldown_waves: 1,
            max_reprefill_tokens: 512_000,
            min_remaining_tokens: 8,
            shared_host_store: false,
        });

        // 6 short Wide burst requests + 1 long request with multi-token `stop_sequences`
        // + 1 long request with `reasoning_cut` (`after = 4`).
        let mut short_streams = Vec::new();
        for i in 0..6usize {
            let prompt: Vec<u32> = (0..10).map(|k| 65 + ((i * 5 + k) % 26) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 2, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            short_streams.push(s);
        }
        // Long request A: carries a multi-token stop sequence (`[99, 98]` not emitted by mock)
        // so `TokenStops` must replay identically on shadow ranks without diverging.
        let mut p_stops = plain_prompt((0..10).map(|k| 70 + k as u32).collect(), 36, None);
        p_stops.stop_sequences = vec![vec![99, 98]];
        let (inc_a, stream_a) = make_dual_incoming(p_stops, metrics.clone());
        dual_ingress.try_enqueue(vec![inc_a]).unwrap();

        // Long request B: carries a `reasoning_cut` (`close = [42]`, `after = 4`) so
        // `output::Decoder` + `ReasoningCut` must survive Wide -> Narrow downshift intact.
        let mut p_cut = plain_prompt((0..10).map(|k| 80 + k as u32).collect(), 32, None);
        p_cut.reasoning_cut = Some(ReasoningCut {
            close: vec![42],
            after: 4,
            output: None,
        });
        let (inc_b, stream_b) = make_dual_incoming(p_cut, metrics.clone());
        dual_ingress.try_enqueue(vec![inc_b]).unwrap();
        coordinator.wake_all();

        for s in short_streams {
            let (toks, fin) = collect_stream(s);
            assert_eq!(toks.len(), 2);
            assert!(fin.is_some());
        }
        let (toks_a, fin_a) = collect_stream(stream_a);
        assert_eq!(toks_a.len(), 36);
        assert_eq!(fin_a.expect("stream_a finished").1, 36);

        let (toks_b, fin_b) = collect_stream(stream_b);
        assert_eq!(
            toks_b.len(),
            36,
            "32 budget + 4 post-cut tokens must complete in Narrow"
        );
        assert_eq!(fin_b.expect("stream_b finished").1, 36);

        assert!(fabric.has_decode_launch(true, 2));
        assert!(coordinator.is_aborted().is_none());
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_midwave_downshift_handles_late_burst_reescalation_and_cancellation() {
        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.limits.pages = 256;
        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(
                config,
                manifest,
                frontend,
                fabric.clone(),
                Vec::new(),
            );
        coordinator.set_wide_downshift_config(WideDownshiftConfig {
            hysteresis_waves: 2,
            cooldown_waves: 1,
            max_reprefill_tokens: 512_000,
            min_remaining_tokens: 8,
            shared_host_store: false,
        });

        // Wave 1: 6 short requests + 2 very long stragglers (`max_new_tokens = 240`).
        let mut short_streams = Vec::new();
        for i in 0..6usize {
            let prompt: Vec<u32> = (0..10).map(|k| 65 + ((i * 3 + k) % 26) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 2, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            short_streams.push(s);
        }
        let (inc_keep, stream_keep) = make_dual_incoming(
            plain_prompt((0..10).map(|k| 70 + k as u32).collect(), 64, None),
            metrics.clone(),
        );
        let (inc_cancel, stream_cancel) = make_dual_incoming(
            plain_prompt((0..10).map(|k| 80 + k as u32).collect(), 240, None),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_keep]).unwrap();
        dual_ingress.try_enqueue(vec![inc_cancel]).unwrap();
        coordinator.wake_all();

        for s in short_streams {
            let (_, fin) = collect_stream(s);
            assert!(fin.is_some());
        }

        // Wait until cluster downshifts live into Narrow while both long streams decode.
        let mut saw_narrow_live = false;
        for _ in 0..400 {
            if coordinator.mode() == ExecutionMode::Narrow && fabric.has_decode_launch(true, 1) {
                saw_narrow_live = true;
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            saw_narrow_live,
            "cluster must downshift live into Narrow during the 2-stream straggler tail"
        );

        // Cancel one downshifted stream mid-Narrow and simultaneously inject a fresh 6-request
        // burst (> narrow_lanes=4) forcing immediate re-escalation back to Wide!
        stream_cancel.cancel();
        drop(stream_cancel);
        let mut wave2_streams = Vec::new();
        for i in 0..6usize {
            let prompt: Vec<u32> = (0..10).map(|k| 90 + ((i * 5 + k) % 20) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 4, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            wave2_streams.push(s);
        }
        coordinator.wake_all();

        for s in wave2_streams {
            let (toks, fin) = collect_stream(s);
            assert_eq!(toks.len(), 4);
            assert!(fin.is_some());
        }
        let (keep_toks, keep_fin) = collect_stream(stream_keep);
        assert_eq!(
            keep_toks.len(),
            64,
            "surviving stream must complete cleanly across Wide -> Narrow -> Wide round-trip"
        );
        assert_eq!(keep_fin.expect("keep stream finished").1, 64);

        for _ in 0..400 {
            if coordinator.mode() == ExecutionMode::Narrow
                && router.loads() == vec![0, 0, 0, 0]
                && metrics.cancelled.load(Ordering::Relaxed) >= 1
            {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(coordinator.is_aborted().is_none());
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
        assert_eq!(metrics.cancelled.load(Ordering::Relaxed), 1);

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn dp4_ep4_midwave_downshift_preserves_text_stops_and_grammar_in_lockstep() {
        use crate::grammar::GrammarCompiler;
        use serde_json::json;

        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.limits.pages = 256;
        let tok = super::super::dp_ep_runtime::tests::byte_tokenizer();
        let compiler = GrammarCompiler::new(&tok, config.contract.vocabulary, &[256], &[]).unwrap();
        let schema = json!({
            "type": "object",
            "properties": { "status": { "const": "downshift_ok_verified_stream" } },
            "required": ["status"],
            "additionalProperties": false
        });
        let expected_json = "{\"status\":\"downshift_ok_verified_stream\"}";
        let grammar_target: Vec<u32> = expected_json.bytes().map(u32::from).collect();
        let matcher = compiler.compile_json_schema(&schema).unwrap();

        let config = Arc::new(config);
        let frontend = Arc::new(frontend);
        let fabric = Arc::new(MockEpFabric::new(4, 1024));
        let (coordinator, _chain, router, dual_ingress, metrics, stop, senders, threads) =
            spawn_dual_mode_cluster_with_chain(
                config,
                manifest,
                frontend,
                fabric.clone(),
                grammar_target,
            );
        coordinator.set_wide_downshift_config(WideDownshiftConfig {
            hysteresis_waves: 2,
            cooldown_waves: 1,
            max_reprefill_tokens: 512_000,
            min_remaining_tokens: 8,
            shared_host_store: false,
        });

        // 6 short Wide burst requests + 1 long request with a 6-char `TextStops` stop string
        // (`"XYZABC"`, never reached during the brief Wide burst, guaranteed to match mid-Narrow
        // decode in lockstep across all 4 ranks) + 1 long grammar-constrained JSON request
        // (`42` bytes + EOS).
        let mut short_streams = Vec::new();
        for i in 0..6usize {
            let prompt: Vec<u32> = (0..10).map(|k| 65 + ((i * 3 + k) % 26) as u32).collect();
            let (inc, s) = make_dual_incoming(plain_prompt(prompt, 2, None), metrics.clone());
            dual_ingress.try_enqueue(vec![inc]).unwrap();
            short_streams.push(s);
        }
        let stop_str = "XYZABC".to_string();
        let mut p_text_stop = plain_prompt((0..10).map(|k| 70 + k as u32).collect(), 96, None);
        p_text_stop.stop_strings = vec![stop_str.clone()];
        let (inc_ts, stream_ts) = make_dual_incoming(p_text_stop, metrics.clone());
        dual_ingress.try_enqueue(vec![inc_ts]).unwrap();

        let (inc_gram, stream_gram) = make_dual_incoming(
            plain_prompt((0..10).map(|k| 80 + k as u32).collect(), 64, Some(matcher)),
            metrics.clone(),
        );
        dual_ingress.try_enqueue(vec![inc_gram]).unwrap();
        coordinator.wake_all();

        for s in short_streams {
            let (toks, fin) = collect_stream(s);
            assert_eq!(toks.len(), 2);
            assert!(fin.is_some());
        }

        // `TextStops` must survive mid-wave downshift in lockstep across all 4 ranks and
        // stop cleanly on `"XYZABC"` inside Narrow decode.
        let (ts_toks, ts_fin) = collect_stream(stream_ts);
        let (_, ts_gen, ts_reason, ts_stop_seq) = ts_fin.expect("text_stops stream finished");
        let ts_rendered: String = ts_toks.iter().map(|&t| t as u8 as char).collect();
        assert_eq!(
            ts_reason, "stop",
            "expected stop match, got gen={ts_gen} rendered={ts_rendered:?}"
        );
        assert_eq!(ts_stop_seq.as_deref(), Some(stop_str.as_str()));
        assert!(
            ts_gen > 29 && ts_gen < 96,
            "expected Narrow TextStops match on XYZABC after downshift, got gen={ts_gen}"
        );
        assert_eq!(
            ts_toks.len() + stop_str.len(),
            ts_gen as usize,
            "all tokens prior to the matched stop string must be emitted cleanly"
        );

        // `RequestGrammar` must preserve its exact mid-JSON parser state on owner and shadow ranks
        // (even rejecting `MockRankBackend`'s restarted `'{'` and enforcing schema-valid JSON to EOS).
        let (gram_toks, gram_fin) = collect_stream(stream_gram);
        let (_, _, gram_reason, _) = gram_fin.expect("grammar stream finished");
        assert_eq!(gram_reason, "stop");
        let rendered: String = gram_toks
            .iter()
            .filter(|&&t| t < 256)
            .map(|&t| t as u8 as char)
            .collect();
        let parsed: serde_json::Value = serde_json::from_str(&rendered)
            .unwrap_or_else(|e| panic!("grammar output must be valid JSON ({e}): {rendered:?}"));
        assert_eq!(parsed, json!({ "status": "downshift_ok_verified_stream" }));
        assert_eq!(gram_toks.last().copied(), Some(256));

        assert!(fabric.has_decode_launch(true, 2));
        assert!(coordinator.is_aborted().is_none());
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        stop.store(true, Ordering::Release);
        drop(senders);
        coordinator.wake_all();
        for h in threads {
            h.join().unwrap().unwrap();
        }
    }

    #[test]
    fn shadow_reconstruction_replays_partial_text_stops_and_token_stops_prefix() {
        use crate::scheduler::PolicyConfig;
        use std::sync::{atomic::AtomicBool, mpsc};

        let (config, manifest, frontend) = dual_catalog_fixture(4);
        let (scheduler, _) = super::super::dp_ep_runtime::configure_dual_rank_scheduler(
            &config,
            &manifest,
            PolicyConfig::default(),
        )
        .unwrap();
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(4);
        let worker = super::super::dp_ep_runtime::new_dp_ep_worker(
            &config, &frontend, &stop, &metrics, scheduler, rx, 4,
        );

        // 1. Partial `TextStops` prefix `"ABCD"` emitted in Wide -> shadow replay must hold
        //    `"ABCD"` so pushing `'E'`, `'F'` completes `"ABCDEF"` immediately!
        let mut p_text = plain_prompt(
            vec![
                88,
                89,
                90,
                b'A' as u32,
                b'B' as u32,
                b'C' as u32,
                b'D' as u32,
            ],
            16,
            None,
        );
        p_text.stop_strings = vec!["ABCDEF".into()];
        let (inc_text, _s_text) = make_dual_incoming(p_text, metrics.clone());
        let meta_text = super::DownshiftShadowMeta {
            last_token: Some(b'D' as u32),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            initial_prompt_tokens: 3,
            held_logprobs: std::collections::VecDeque::new(),
            reasoning_config: None,
            reasoning_open: None,
        };
        let mut parked_text = worker
            .reconstruct_shadow_parked_for_downshift(&inc_text, &meta_text)
            .unwrap();
        let ts = parked_text.text_stops.as_mut().expect("text_stops present");
        let (_, m1) = ts.push(b'E' as u32).unwrap();
        assert!(!m1, "partial prefix ABCDE must not match yet");
        let (_, m2) = ts.push(b'F' as u32).unwrap();
        assert!(
            m2,
            "shadow TextStops must match ABCDEF using replayed ABCD prefix"
        );
        assert_eq!(ts.matched(), Some("ABCDEF"));

        // 2. Partial `TokenStops` prefix `[70, 71]` emitted in Wide -> shadow replay must hold
        //    `[70, 71]` so pushing `72` completes `[70, 71, 72]` immediately!
        let mut p_tok = plain_prompt(vec![88, 89, 70, 71], 16, None);
        p_tok.stop_sequences = vec![vec![70, 71, 72]];
        let (inc_tok, _s_tok) = make_dual_incoming(p_tok, metrics.clone());
        let meta_tok = super::DownshiftShadowMeta {
            last_token: Some(71),
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            initial_prompt_tokens: 2,
            held_logprobs: std::collections::VecDeque::new(),
            reasoning_config: None,
            reasoning_open: None,
        };
        let mut parked_tok = worker
            .reconstruct_shadow_parked_for_downshift(&inc_tok, &meta_tok)
            .unwrap();
        let (_, matched) = parked_tok.stops.push(72);
        assert!(
            matched,
            "shadow TokenStops must match [70, 71, 72] using replayed [70, 71] prefix"
        );
    }

    #[test]
    fn dp4_ep4_midwave_downshift_vetoes_vision_conditioned_and_ineligible_slots() {
        use crate::{
            execution::dp_ep::DpRouter,
            frontend::images::{
                ImageDescription, ImageEncoding, ImageGeometry, ImageInput, ImageLimits,
                ImageProcessor, ImageSettings, PreparedImageInput,
            },
            scheduler::PolicyConfig,
        };
        use std::sync::{atomic::AtomicBool, mpsc};

        let (config, manifest, frontend) = dual_catalog_fixture(4);
        let router = Arc::new(DpRouter::new(4, config.limits.max_active));
        let dual = DualModeIngress::new(router, 4, 16);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let processor = Arc::new(
            ImageProcessor::load(ImageSettings::Moonvit {}, ImageLimits::default()).unwrap(),
        );
        let make_image = || {
            PreparedImageInput::new(
                ImageInput {
                    description: ImageDescription {
                        identity: [7; 32],
                        width: 112,
                        height: 112,
                        geometry: ImageGeometry {
                            height: 112,
                            width: 112,
                            grid_thw: [1, 8, 8],
                            patches: 64,
                            tokens: 16,
                        },
                    },
                    source: processor.encoded_source(
                        ImageEncoding::Png,
                        Arc::from(&b"png"[..]),
                        None,
                    ),
                },
                4..20,
                0..16,
                processor.clone(),
            )
        };

        // 1. Queued image-conditioned prompt vetoes `DualModeIngress::can_downshift_narrow`.
        assert!(dual.can_downshift_narrow(1, 2));
        let mut vision_prompt = plain_prompt(vec![65; 24], 32, None);
        vision_prompt.conditioned_inputs.push(make_image());
        let (vision_inc, _vision_stream) = make_dual_incoming(vision_prompt, metrics.clone());
        dual.try_enqueue(vec![vision_inc]).unwrap();
        assert!(
            !dual.can_downshift_narrow(1, 2),
            "queued vision-conditioned prompt must veto mid-wave Wide -> Narrow downshift"
        );

        // 2. Active live Decode slot on a Wide worker: eligible when clean, vetoed by
        //    `conditioned_inputs`, `pending`, or `cancelled`.
        let (mut scheduler, dual_catalog_state) =
            super::super::dp_ep_runtime::configure_dual_rank_scheduler(
                &config,
                &manifest,
                PolicyConfig::default(),
            )
            .unwrap();
        let (mut active_mode, mut inactive_catalog) = dual_catalog_state.unwrap();
        if active_mode != ExecutionMode::Wide {
            scheduler.swap_catalog(&mut inactive_catalog).unwrap();
            active_mode = ExecutionMode::Wide;
        }
        let stop = AtomicBool::new(false);
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(8);
        let mut worker = super::super::dp_ep_runtime::new_dp_ep_worker(
            &config, &frontend, &stop, &metrics, scheduler, rx, 8,
        );
        worker.dual_catalog = Some((active_mode, inactive_catalog));

        // Idle worker is trivially idle & eligible.
        let idle = worker.wide_downshift_rank_status().unwrap();
        assert!(idle.rank_idle && idle.eligible && idle.active_slots == 0);

        // Admit a clean request and drive it into settled `Decode` phase.
        let (inc, _stream) =
            make_dual_incoming(plain_prompt(vec![65; 16], 32, None), metrics.clone());
        let spec = inc.spec(false);
        let plan = worker
            .scheduler
            .plan_admission_with_core_parameters(&spec, &inc.prompt.core_parameters)
            .unwrap();
        let adm = worker
            .scheduler
            .admit_planned_with_checkpoint_accounting(spec, plan, None, None)
            .unwrap();
        let init = worker.scheduler.plan_rank_local().unwrap();
        worker
            .scheduler
            .commit(&init, crate::cache::Fence(1))
            .unwrap();
        let mut recs =
            vec![crate::execution::CompletionRecord::default(); config.limits.request_capacity()];
        recs[adm.handle.slot as usize] = crate::execution::CompletionRecord {
            generation: adm.handle.generation as i64,
            submission_sequence: 1,
            consumed_tokens: 0,
            generated_tokens: 0,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(crate::cache::Fence(1), &recs, Default::default())
            .unwrap();
        let pf = worker.scheduler.plan().unwrap();
        worker
            .scheduler
            .commit(&pf, crate::cache::Fence(2))
            .unwrap();
        recs[adm.handle.slot as usize] = crate::execution::CompletionRecord {
            generation: adm.handle.generation as i64,
            submission_sequence: 2,
            consumed_tokens: 16,
            generated_tokens: 1,
            token_id: 65,
            status: 1,
            ..Default::default()
        };
        worker
            .scheduler
            .complete(crate::cache::Fence(2), &recs, Default::default())
            .unwrap();
        let mut fence = 3u64;
        while let Some(local_plan) = worker.scheduler.plan_rank_local() {
            worker
                .scheduler
                .commit(&local_plan, crate::cache::Fence(fence))
                .unwrap();
            let mut local_recs = vec![
                crate::execution::CompletionRecord::default();
                config.limits.request_capacity()
            ];
            for lane in &local_plan.lanes {
                let s = lane.request.slot as usize;
                let live = worker.scheduler.request(lane.request).unwrap();
                local_recs[s] = crate::execution::CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence as i64,
                    consumed_tokens: live.consumed_tokens as i64,
                    generated_tokens: live.generated_tokens as i64,
                    token_id: -1,
                    status: 1,
                    ..Default::default()
                };
            }
            worker
                .scheduler
                .complete(crate::cache::Fence(fence), &local_recs, Default::default())
                .unwrap();
            fence += 1;
        }

        let slot = adm.handle.slot as usize;
        worker.active[slot] = Some(super::super::Active {
            request: adm.handle,
            stops: TokenStops::new(vec![], config.contract.vocabulary).unwrap(),
            text_stops: None,
            incoming: inc,
            last_token: Some(65),
            next_image: 0,
            selected_images: Vec::new(),
            prepared_image: None,
            carried: Carried::default(),
            checkpoint_accounting: Default::default(),
            held_logprobs: std::collections::VecDeque::new(),
            reasoning: None,
            pending_grammar_park: None,
        });

        let clean = worker.wide_downshift_rank_status().unwrap();
        assert!(!clean.rank_idle && clean.eligible);
        assert_eq!(clean.active_slots, 1);
        assert_eq!(clean.max_remaining_tokens, 31);

        // Attaching an image-conditioned input to the live slot vetoes downshift.
        worker.active[slot]
            .as_mut()
            .unwrap()
            .incoming
            .prompt
            .conditioned_inputs
            .push(make_image());
        assert!(
            !worker.wide_downshift_rank_status().unwrap().eligible,
            "live vision-conditioned Decode slot must veto mid-wave downshift"
        );
        worker.active[slot]
            .as_mut()
            .unwrap()
            .incoming
            .prompt
            .conditioned_inputs
            .clear();
        assert!(worker.wide_downshift_rank_status().unwrap().eligible);

        // Marking the live slot cancelled vetoes downshift.
        worker.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .store(true, Ordering::Release);
        assert!(
            !worker.wide_downshift_rank_status().unwrap().eligible,
            "cancelled live Decode slot must veto mid-wave downshift"
        );
        worker.active[slot]
            .as_ref()
            .unwrap()
            .incoming
            .cancelled
            .store(false, Ordering::Release);

        // Non-empty `pending` queue vetoes downshift.
        let (p_inc, _p_stream) =
            make_dual_incoming(plain_prompt(vec![66; 8], 4, None), metrics.clone());
        worker.pending.push_back(p_inc);
        assert!(
            !worker.wide_downshift_rank_status().unwrap().eligible,
            "non-empty worker.pending must veto mid-wave downshift"
        );
    }

    #[test]
    fn dp4_ep4_midwave_downshift_uses_shared_host_store_fast_restore() {
        use crate::{
            execution::dp_ep::{DpEpCatalog, DpEpCoordinator, DpRouter},
            scheduler::PolicyConfig,
        };
        use flare_selene::{
            History, HostHit, HostStore, InboundTicket, PrefixKey, PublishedCheckpoint, StoreEvent,
            StoreOutcome, StoreStats, Tier, index::Match,
        };
        use std::sync::{atomic::AtomicBool, mpsc};

        struct DownshiftSharedMockStore {
            page_tokens: u64,
            saved: HashMap<PrefixKey, usize>,
            events: Vec<(Option<usize>, StoreEvent)>,
            stats: StoreStats,
            active_rank: Option<usize>,
            store_count: Arc<std::sync::atomic::AtomicUsize>,
            fetch_ranks: Arc<Mutex<Vec<Option<usize>>>>,
            closed: Arc<AtomicBool>,
        }

        impl HostStore for DownshiftSharedMockStore {
            fn set_target_rank(&mut self, rank: Option<usize>) {
                self.active_rank = rank;
            }
            fn lookup(
                &mut self,
                history: &dyn History,
                resident: u64,
                before: u64,
            ) -> Option<HostHit> {
                self.stats.lookups += 1;
                let mut best: Option<(PrefixKey, usize)> = None;
                for (&key, &pages) in &self.saved {
                    if key.consumed_tokens > resident
                        && key.consumed_tokens < before
                        && history.key_at(key.consumed_tokens) == Some(key)
                        && best.is_none_or(|(b, _)| key.consumed_tokens > b.consumed_tokens)
                    {
                        best = Some((key, pages));
                    }
                }
                let (key, _) = best?;
                self.stats.hits += 1;
                let pages = ((key.consumed_tokens / self.page_tokens)
                    - (resident / self.page_tokens)) as usize;
                let bytes = (pages as u64) * 4096 + 4096;
                Some(HostHit {
                    key,
                    consumed_tokens: key.consumed_tokens,
                    resident_tokens: resident,
                    pages,
                    bytes,
                    tier: Tier::Dram,
                    pooled: false,
                    estimated_seconds: 1e-6,
                    chain: Match {
                        key,
                        consumed_tokens: key.consumed_tokens,
                        resident_tokens: resident,
                        pages,
                        nodes: vec![key],
                        skip_pages: 0,
                    },
                })
            }
            fn store(
                &mut self,
                checkpoint: &PublishedCheckpoint,
            ) -> flare_selene::Result<StoreOutcome> {
                self.store_count.fetch_add(1, Ordering::Relaxed);
                if self.saved.contains_key(&checkpoint.key) {
                    return Ok(StoreOutcome::Present);
                }
                let pages = checkpoint.chain_pages.len();
                self.saved.insert(checkpoint.key, pages);
                self.stats.stored += 1;
                self.stats.memory_records = self.saved.len();
                self.stats.progress += 1;
                self.events.push((
                    None,
                    StoreEvent::Stored {
                        checkpoint: checkpoint.id,
                        key: checkpoint.key,
                        result: Ok((pages as u64) * 4096),
                    },
                ));
                Ok(StoreOutcome::Queued)
            }
            fn can_fetch(&self, _hit: &HostHit) -> bool {
                true
            }
            fn fetch(&mut self, hit: HostHit, _ticket: InboundTicket) -> flare_selene::Result<()> {
                let target = self.active_rank;
                self.fetch_ranks.lock().unwrap().push(target);
                self.stats.fetched += 1;
                self.stats.restores_by_tier[1] += 1;
                self.stats.bytes_in += hit.bytes;
                self.stats.progress += 1;
                self.events.push((
                    target,
                    StoreEvent::Fetched {
                        key: hit.key,
                        result: Ok(hit.bytes),
                    },
                ));
                Ok(())
            }
            fn poll(&mut self, events: &mut Vec<StoreEvent>) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..).map(|(_, ev)| ev));
                Ok(())
            }
            fn poll_with_ranks(
                &mut self,
                events: &mut Vec<(Option<usize>, StoreEvent)>,
            ) -> flare_selene::Result<()> {
                events.extend(self.events.drain(..));
                Ok(())
            }
            fn stats(&self) -> StoreStats {
                self.stats
            }
            fn close(&mut self) -> flare_selene::Result<()> {
                self.closed.store(true, Ordering::Release);
                Ok(())
            }
        }

        // `narrow_lanes = 4` + `shared_host_store = true` -> `max_active_lanes(4) == 3`
        // (higher than `2` without a shared host store).
        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.limits.pages = 256;
        let world_size = 4usize;
        let catalog = DpEpCatalog::from_manifest(&manifest, config.parallelism).unwrap();
        let coordinator = Arc::new(DpEpCoordinator::new(catalog));
        coordinator.set_wide_downshift_config(WideDownshiftConfig {
            hysteresis_waves: 2,
            cooldown_waves: 1,
            max_reprefill_tokens: 512_000,
            min_remaining_tokens: 8,
            shared_host_store: true,
        });
        let router = Arc::new(DpRouter::new(world_size, config.limits.max_active));
        let dual_ingress = Arc::new(DualModeIngress::new_with_shared_host_store(
            router.clone(),
            world_size,
            64,
            true,
        ));
        let fabric = Arc::new(MockEpFabric::new(world_size, 1024));
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * world_size as u32,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let fleet_metrics = Arc::new(DpEpFleetMetrics::new_with_shared_store(
            metrics.clone(),
            world_size,
            true,
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let store_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let fetch_ranks = Arc::new(Mutex::new(Vec::new()));
        let shared_closed = Arc::new(AtomicBool::new(false));
        let shared_handles = flare_selene::offload::share_across_dp_ep_ranks(
            Box::new(DownshiftSharedMockStore {
                page_tokens: config.contract.cache.page_tokens as u64,
                saved: HashMap::new(),
                events: Vec::new(),
                stats: StoreStats::default(),
                active_rank: None,
                store_count: store_count.clone(),
                fetch_ranks: fetch_ranks.clone(),
                closed: shared_closed.clone(),
            }),
            world_size,
        )
        .unwrap();

        let mut txs = Vec::new();
        thread::scope(|scope| {
            let mut threads = Vec::new();
            for (rank, store_handle) in shared_handles.into_iter().enumerate() {
                let cfg = &config;
                let man = manifest.clone();
                let fe = &frontend;
                let st = &stop;
                let met = &metrics;
                let fmet = &fleet_metrics;
                let coord = &coordinator;
                let dual = &dual_ingress;
                let fab = fabric.clone();
                let (tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(32);
                txs.push(tx);
                threads.push(scope.spawn(move || {
                    let (scheduler, dual_catalog_state) =
                        super::super::dp_ep_runtime::configure_dual_rank_scheduler(
                            cfg,
                            &man,
                            PolicyConfig::default(),
                        )
                        .unwrap();
                    let mut worker = super::super::dp_ep_runtime::new_dp_ep_worker(
                        cfg, fe, st, met, scheduler, rx, 32,
                    );
                    worker.inputs = Some(crate::model::Inputs::new(cfg, &man).unwrap());
                    worker.dual_catalog = dual_catalog_state;
                    worker.attach_store(Some(Box::new(store_handle)));
                    fmet.update_worker(rank, &worker, coord.mode() == ExecutionMode::Narrow);
                    let mut backend = super::super::dp_ep_runtime::tests::MockRankBackend::new(
                        rank,
                        man,
                        cfg,
                        fab,
                        Vec::new(),
                    );
                    super::super::dp_ep_runtime::run_dp_ep_rank_with_chain(
                        rank,
                        &mut worker,
                        &mut backend,
                        coord,
                        fmet,
                        Some(dual),
                        None,
                    )
                    .unwrap();
                    let mut shutdown = super::super::Shutdown {
                        drained: true,
                        error: None,
                    };
                    worker.close_store(&mut shutdown);
                    assert!(shutdown.drained);
                }));
            }

            // Enqueue 6 short requests + 3 long stragglers (`128`-token prompts >= 4 pages so
            // Wide publishes checkpoints to the shared HostStore; `3` stragglers requires the
            // higher `shared_host_store = true` threshold `max_active_lanes(4) == 3`).
            let mut short_streams = Vec::new();
            let mut long_streams = Vec::new();
            for i in 0..9usize {
                let is_long = i < 3;
                let max_new = if is_long { 48 } else { 2 };
                let prompt: Vec<u32> = (0..128).map(|k| 65 + ((i * 7 + k) % 26) as u32).collect();
                let (mut inc, s) =
                    make_dual_incoming(plain_prompt(prompt, max_new, None), metrics.clone());
                inc.host_lookup = true;
                dual_ingress.try_enqueue(vec![inc]).unwrap();
                if is_long {
                    long_streams.push((128usize, max_new, s));
                } else {
                    short_streams.push(s);
                }
            }
            coordinator.wake_all();

            for s in short_streams {
                let (toks, fin) = collect_stream(s);
                assert_eq!(toks.len(), 2);
                assert!(fin.is_some());
            }
            for (plen, max_new, s) in long_streams {
                let (toks, fin) = collect_stream(s);
                assert_eq!(toks.len(), max_new as usize);
                let (p_toks, g_toks, reason, _) = fin.expect("shared-store straggler finished");
                assert_eq!(p_toks, plen);
                assert_eq!(g_toks, max_new);
                assert_eq!(reason, "length");
            }

            // Verify Wide published checkpoints, mid-wave downshift ran with 3 live Narrow lanes,
            // AND Narrow re-admission restored from the shared HostStore across all 4 ranks!
            assert!(
                store_count.load(Ordering::Relaxed) >= 3,
                "Wide mode must publish checkpoints to shared HostStore"
            );
            let fetched = fetch_ranks.lock().unwrap().clone();
            assert!(
                fetched.len() >= 4,
                "expected 4-rank parallel shared HostStore restore on mid-wave downshift, got {fetched:?}"
            );
            assert!(
                fabric.has_decode_launch(true, 3),
                "expected all 3 downshifted stragglers to decode on Narrow graphs (shared-store 3/4 threshold)"
            );
            assert!(coordinator.is_aborted().is_none());
            assert_eq!(router.loads(), vec![0, 0, 0, 0]);

            stop.store(true, Ordering::Release);
            drop(txs);
            coordinator.wake_all();
            for t in threads {
                t.join().unwrap();
            }
        });
        assert!(shared_closed.load(Ordering::Acquire));
    }

    #[test]
    fn narrow_owned_prefill_work_excludes_only_downshift_readmitted_not_general_readmissions() {
        use crate::{
            execution::dp_ep::NarrowCancelMasks,
            scheduler::PolicyConfig,
        };
        use std::sync::{atomic::AtomicBool, mpsc};

        let (config, manifest, frontend) = dual_catalog_fixture(4);
        let (scheduler, _) = super::super::dp_ep_runtime::configure_dual_rank_scheduler(
            &config,
            &manifest,
            PolicyConfig::default(),
        )
        .unwrap();
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(4);
        let mut worker = super::super::dp_ep_runtime::new_dp_ep_worker(
            &config, &frontend, &stop, &metrics, scheduler, rx, 8,
        );

        // 1. Put one request through the real `park_wide_slots_for_narrow_downshift` path so it
        //    becomes a live-downshift continuation (`downshift_readmitted == true`).
        let (inc_downshift, _s_downshift) = make_dual_incoming(
            plain_prompt((0..40).map(|k| 10 + k as u32).collect(), 16, None),
            metrics.clone(),
        );
        worker.pending.push_back(inc_downshift);
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        let mut parked_downshift = worker.park_wide_slots_for_narrow_downshift().unwrap();
        assert_eq!(parked_downshift.len(), 1);
        let (_, downshift_inc, downshift_parked) = parked_downshift.pop().unwrap();
        assert!(downshift_inc.readmitted);
        assert!(downshift_parked.downshift_readmitted);

        // 2. Switch scheduler to Narrow and admit three owned slots with uncached prompt tokens:
        //    - `downshift`: live-downshift continuation (`readmitted = true, downshift_readmitted = true`)
        //    - `general_readmit`: pre-existing preemption/grammar/requeue readmission (`readmitted = true, downshift_readmitted = false`)
        //    - `fresh`: brand-new request (`readmitted = false, downshift_readmitted = false`)
        super::super::dp_ep_runtime::sync_scheduler_mode(&mut worker, ExecutionMode::Narrow)
            .unwrap();
        let (mut inc_general_readmit, _s_gen) = make_dual_incoming(
            plain_prompt((0..40).map(|k| 60 + k as u32).collect(), 16, None),
            metrics.clone(),
        );
        inc_general_readmit.readmitted = true;
        let (inc_fresh, _s_fresh) = make_dual_incoming(
            plain_prompt((0..40).map(|k| 110 + k as u32).collect(), 16, None),
            metrics.clone(),
        );

        worker.parked.push_back((downshift_inc, downshift_parked));
        worker.pending.push_back(inc_general_readmit);
        worker.pending.push_back(inc_fresh);
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        assert_eq!(worker.active_count(), 3);

        // Identify slots by `active_downshift_readmitted` vs `incoming.readmitted`.
        let downshift_slot = (0..worker.active.len())
            .find(|&s| worker.active[s].is_some() && worker.active_downshift_readmitted[s])
            .expect("downshift continuation active slot");
        let general_readmit_slot = (0..worker.active.len())
            .find(|&s| {
                worker.active[s]
                    .as_ref()
                    .is_some_and(|a| a.incoming.readmitted && !worker.active_downshift_readmitted[s])
            })
            .expect("general readmitted active slot");
        let fresh_slot = (0..worker.active.len())
            .find(|&s| {
                worker.active[s]
                    .as_ref()
                    .is_some_and(|a| !a.incoming.readmitted)
            })
            .expect("fresh active slot");

        let work = worker
            .narrow_owned_prefill_work(&NarrowCancelMasks::default())
            .unwrap();
        assert_eq!(
            work.len(),
            2,
            "narrow_owned_prefill_work must include both fresh (slot {fresh_slot}) and general readmitted (slot {general_readmit_slot}) while excluding only live-downshift slot {downshift_slot}, got {work:?}"
        );

        // 3. Re-queuing the downshift continuation through a non-downshift park resets
        //    `downshift_readmitted` to false so a subsequent Narrow readmission is no longer
        //    excluded.
        let downshift_handle = worker.active[downshift_slot].as_ref().unwrap().request;
        worker.scheduler.cancel(downshift_handle).unwrap();
        worker.requeue(downshift_handle, false);
        assert_eq!(worker.parked.len(), 1);
        assert!(worker.parked[0].0.readmitted);
        assert!(
            !worker.parked[0].1.downshift_readmitted,
            "non-downshift requeue must reset downshift_readmitted to false"
        );
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        let work_after_requeue = worker
            .narrow_owned_prefill_work(&NarrowCancelMasks::default())
            .unwrap();
        assert_eq!(
            work_after_requeue.len(),
            3,
            "after non-downshift requeue + readmission, all 3 owned Narrow prefill slots must be reported"
        );
    }

    #[test]
    fn downshift_shadow_reconstruction_preserves_held_logprobs_and_reasoning_config_after_cut_cleared()
    {
        use crate::{
            execution::TokenLogprobs,
            model::contract::{ReasoningParser, ReasoningParserKind},
            output::{
                OutputConfig,
                tagged::{OutputConfig as TaggedConfig, OutputStart},
            },
            scheduler::PolicyConfig,
        };
        use std::sync::{atomic::AtomicBool, mpsc};

        let (mut config, manifest, frontend) = dual_catalog_fixture(4);
        config.max_top_logprobs = 4;
        let (scheduler, _) = super::super::dp_ep_runtime::configure_dual_rank_scheduler(
            &config,
            &manifest,
            PolicyConfig::default(),
        )
        .unwrap();
        let stop = AtomicBool::new(false);
        let metrics = Arc::new(super::super::super::metrics::Metrics::new(
            config.limits.pages * 4,
            config.contract.cache.page_tokens,
            0,
            config.completion_token_capacity,
        ));
        let (_tx, rx) = mpsc::sync_channel::<Vec<Incoming>>(4);
        let mut worker = super::super::dp_ep_runtime::new_dp_ep_worker(
            &config, &frontend, &stop, &metrics, scheduler, rx, 4,
        );

        let mut think_syntax = config.contract.frontend.clone();
        think_syntax.reasoning = Some(ReasoningParser {
            kind: ReasoningParserKind::ThinkTags,
            open: "<think>".into(),
            close: "</think>".into(),
            wrapping_newlines: 0,
            terminal_markers: Vec::new(),
        });
        // Owner decoder config: starts in Reasoning (`reasoning_open() == true`).
        let cut_output_cfg = OutputConfig {
            syntax: think_syntax.clone(),
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Reasoning,
                tools: Vec::new(),
            },
            control_tokens: Vec::new(),
        };
        // Distinct fallback `grammar_reasoning` config: starts in Content (`reasoning_open() == false`).
        let grammar_output_cfg = OutputConfig {
            syntax: think_syntax,
            content: TaggedConfig {
                structured: false,
                start: OutputStart::Content,
                tools: Vec::new(),
            },
            control_tokens: Vec::new(),
        };

        let mut prompt = plain_prompt(vec![88, 89, 90], 16, None);
        prompt.logprobs = true;
        prompt.reasoning_cut = Some(ReasoningCut {
            close: vec![42],
            after: 8,
            output: Some(cut_output_cfg),
        });
        prompt.grammar_reasoning = Some(grammar_output_cfg);
        let (inc, _stream) = make_dual_incoming(prompt, metrics.clone());
        worker.pending.push_back(inc);
        assert!(matches!(
            worker.admit().unwrap(),
            std::ops::ControlFlow::Continue(true)
        ));
        let slot = (0..worker.active.len())
            .find(|&s| worker.active[s].is_some())
            .expect("admitted active slot");

        // Attach non-empty `held_logprobs` frames (both `Some` and `None`) and simulate a
        // grammar transition clearing `incoming.prompt.reasoning_cut = None` while retaining
        // the owner's reasoning decoder (`drop_reasoning == false`, `runtime.rs:6414`).
        let expected_logprobs: std::collections::VecDeque<Option<TokenLogprobs>> = vec![
            Some(TokenLogprobs {
                token: 65,
                logprob: -0.25,
                top: vec![(65, -0.25), (66, -1.75)],
            }),
            None,
            Some(TokenLogprobs {
                token: 67,
                logprob: -0.5,
                top: vec![(67, -0.5)],
            }),
        ]
        .into();
        {
            let active = worker.active[slot].as_mut().unwrap();
            active.held_logprobs = expected_logprobs.clone();
            let decoder = active.reasoning.as_mut().expect("owner reasoning decoder");
            let _ = decoder.push(b'A' as u32).unwrap();
            assert!(
                decoder.reasoning_open(),
                "owner reasoning decoder built from cut.output must stay open on ordinary text"
            );
            active.incoming.prompt.reasoning_cut = None;
        }

        // Park via the production live-downshift helper and construct `DownshiftShadowMeta`
        // identically to `execute_wide_to_narrow_downshift`.
        let mut parked_slots = worker.park_wide_slots_for_narrow_downshift().unwrap();
        assert_eq!(parked_slots.len(), 1);
        let (_, owner_incoming, owner_parked) = parked_slots.pop().unwrap();
        assert!(owner_incoming.prompt.reasoning_cut.is_none());
        assert!(owner_parked.reasoning.is_some());
        assert!(owner_parked.reasoning_config.is_some());
        assert_eq!(owner_parked.held_logprobs, expected_logprobs);

        let mut shadow_incoming = owner_incoming.clone_shadow_replica();
        shadow_incoming.prompt.tokens.push(b'A' as u32);
        let meta = super::DownshiftShadowMeta {
            last_token: Some(b'A' as u32),
            carried: owner_parked.carried,
            checkpoint_accounting: owner_parked.checkpoint_accounting.clone(),
            initial_prompt_tokens: 3,
            held_logprobs: owner_parked.held_logprobs.clone(),
            reasoning_config: owner_parked.reasoning_config.clone(),
            reasoning_open: owner_parked
                .reasoning
                .as_ref()
                .map(crate::server::output::Decoder::reasoning_open),
        };
        assert_eq!(meta.reasoning_open, Some(true));

        let shadow_parked = worker
            .reconstruct_shadow_parked_for_downshift(&shadow_incoming, &meta)
            .expect("recorded reasoning_config must reconstruct matching shadow decoder even after reasoning_cut is cleared");
        assert_eq!(
            shadow_parked.held_logprobs, expected_logprobs,
            "shadow Parked must preserve owner's held_logprobs queue bit-identically"
        );
        assert!(
            shadow_parked
                .reasoning
                .as_ref()
                .is_some_and(crate::server::output::Decoder::reasoning_open),
            "shadow reasoning decoder must match owner's reasoning_open == true"
        );
        assert!(shadow_parked.downshift_readmitted);

        // Negative control: reconstructing from the cleared `incoming.prompt` fallback
        // (`grammar_reasoning`, `OutputStart::Content`) instead of the recorded config trips
        // the `reasoning_open` parity abort — proving the recorded config is load-bearing.
        let mut stale_fallback_meta = meta;
        stale_fallback_meta.reasoning_config = Some(shadow_incoming.prompt.grammar_reasoning.clone());
        let err = worker
            .reconstruct_shadow_parked_for_downshift(&shadow_incoming, &stale_fallback_meta)
            .err()
            .expect("stale grammar_reasoning fallback must trip reasoning_open parity check");
        assert!(
            err.to_string()
                .contains("DP-EP downshift shadow reasoning state mismatch"),
            "unexpected error: {err}"
        );
    }
}
