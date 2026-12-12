/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Completion-timed service accounting for prepared graph submissions.

use super::{utility::ServicePrice, *};
use crate::execution::ExecutionTiming;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ServiceAccounting {
    pub tokens: Option<ServicePrice>,
    pub deliveries: Option<ServicePrice>,
    pub prefill_rate: Option<f64>,
    pending_delivery: Option<DeliveryObservation>,
}

#[derive(Clone, Copy, Debug)]
struct DeliveryObservation {
    fence: Fence,
    before: ServicePrice,
    duration_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DeliveryReference {
    /// Expected excluded wait per served round under the batch-feasible reference: `(K - b) * T / b`.
    pub excluded_wait_ms: f64,
    /// Fraction of wall time served under the batch-feasible reference: `b / K`.
    pub served_share: f64,
}

#[derive(Clone, Copy)]
pub(super) struct ServiceParticipant {
    handle: RequestHandle,
    token_rate: Option<f64>,
    delivery_rate: Option<f64>,
}

type VmmPressureKey = u8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ServiceRateKey {
    TerminalCleanup {
        handle: RequestHandle,
        catalog_gen: u64,
        snapshot_cost_gen: u64,
    },
    Prefill {
        handle: RequestHandle,
        epoch: u64,
        catalog_gen: u64,
        prefill_cost_gen: u64,
        checkpoint_extra_work_fraction_bits: u64,
        vmm_pressure_key: VmmPressureKey,
        consumed_tokens: u64,
        scheduled_consumed: u64,
        prefill_limit: usize,
        prefix_tokens: u64,
        admission_reused_tokens: u64,
        deferred_prefill: bool,
        anchor_guard_present: bool,
        suppressed_trailing_anchor: Option<usize>,
        initial_prefill_ns: Option<u64>,
        extra_spent_ns: u64,
        demand_epoch: u64,
    },
    DecodeOrResume {
        handle: RequestHandle,
        epoch: u64,
        catalog_gen: u64,
        decode_cost_gen: u64,
        adaptive_verification_alpha_bits: u64,
        consumed_tokens: u64,
        scheduled_consumed: u64,
        generated_tokens: u32,
        max_new_tokens: u32,
        grammar_constrained: bool,
        acceptance_rounds: u64,
        forecast_gen: u64,
    },
}

#[derive(Clone, Copy)]
struct CachedServiceRate {
    key: ServiceRateKey,
    /// For `Prefill` entries, `Some(val)` when `terminal_only` depended on
    /// `has_active_age_priced_stream() == val`; `None` when insensitive.
    age_priced_used: Option<bool>,
    rates: (Option<f64>, Option<f64>),
}

pub(super) struct ServiceRateCache {
    entries: Vec<Option<CachedServiceRate>>,
    spec_table_gen: Option<(u64, u64)>,
    spec_min_by_width: Vec<(usize, u64)>,
    spec_min_by_width_grammar: Vec<(usize, usize, u64)>,
    spec_grammar_built: bool,
}

impl ServiceRateCache {
    pub(super) fn with_slots(slots: usize) -> Self {
        Self {
            entries: vec![None; slots],
            spec_table_gen: None,
            spec_min_by_width: Vec::new(),
            spec_min_by_width_grammar: Vec::new(),
            spec_grammar_built: false,
        }
    }

    #[inline]
    pub(super) fn invalidate_slot(&mut self, slot: usize) {
        if let Some(entry) = self.entries.get_mut(slot) {
            *entry = None;
        }
    }

    pub(super) fn clear(&mut self) {
        self.entries.fill(None);
        self.spec_table_gen = None;
        self.spec_min_by_width.clear();
        self.spec_min_by_width_grammar.clear();
        self.spec_grammar_built = false;
    }

    fn ensure_spec_min_by_width(&mut self, scheduler: &RequestScheduler) {
        let gen_key = (scheduler.catalog_gen, scheduler.costs.decode_cost_gen());
        if self.spec_table_gen == Some(gen_key) {
            return;
        }
        self.spec_table_gen = Some(gen_key);
        self.spec_min_by_width.clear();
        self.spec_min_by_width_grammar.clear();
        self.spec_grammar_built = false;
        for &(batch, ref widths) in &scheduler.speculative_catalog {
            for &width in widths {
                let Some(ns) = scheduler
                    .costs
                    .packed_round_duration(batch, width)
                    .filter(|n| *n > 0)
                else {
                    continue;
                };
                if let Some(entry) = self.spec_min_by_width.iter_mut().find(|(w, _)| *w == width) {
                    entry.1 = entry.1.min(ns);
                } else {
                    self.spec_min_by_width.push((width, ns));
                }
            }
        }
    }

    fn ensure_spec_min_by_width_grammar(&mut self, scheduler: &RequestScheduler) {
        self.ensure_spec_min_by_width(scheduler);
        if self.spec_grammar_built {
            return;
        }
        self.spec_grammar_built = true;
        self.spec_min_by_width_grammar.clear();
        for &(batch, ref widths) in &scheduler.speculative_catalog {
            for &width in widths {
                let Some(ns) = scheduler
                    .costs
                    .packed_round_duration(batch, width)
                    .filter(|n| *n > 0)
                else {
                    continue;
                };
                let gw = scheduler
                    .packed_grammar_width_for_batch_width(batch, width)
                    .max(1);
                if let Some(entry) = self
                    .spec_min_by_width_grammar
                    .iter_mut()
                    .find(|(w, g, _)| *w == width && *g == gw)
                {
                    entry.2 = entry.2.min(ns);
                } else {
                    self.spec_min_by_width_grammar.push((width, gw, ns));
                }
            }
        }
    }

    #[inline]
    fn get(
        &self,
        slot: usize,
        key: &ServiceRateKey,
        has_age_priced: &mut impl FnMut() -> bool,
    ) -> Option<(Option<f64>, Option<f64>)> {
        let cached = (*self.entries.get(slot)?)?;
        if cached.key != *key {
            return None;
        }
        if let Some(required) = cached.age_priced_used
            && has_age_priced() != required
        {
            return None;
        }
        Some(cached.rates)
    }

    #[inline]
    fn insert(&mut self, slot: usize, entry: CachedServiceRate) {
        if let Some(dst) = self.entries.get_mut(slot) {
            *dst = Some(entry);
        }
    }
}

/// Precomputed per-pass lookup state shared across slots in [`RequestScheduler::service_participants`].
struct ServiceRatesContext {
    vmm_pressure_key: Option<VmmPressureKey>,
    gpu_confidence: bool,
    has_age_priced: Option<bool>,
}

impl ServiceRatesContext {
    fn new(scheduler: &RequestScheduler) -> Self {
        Self {
            vmm_pressure_key: None,
            gpu_confidence: scheduler.gpu_confidence(),
            has_age_priced: None,
        }
    }

    #[inline]
    fn vmm_pressure_key(&mut self, scheduler: &RequestScheduler) -> VmmPressureKey {
        *self
            .vmm_pressure_key
            .get_or_insert_with(|| scheduler.vmm_pressure_cache_key())
    }

    #[inline]
    fn has_age_priced(&mut self, scheduler: &RequestScheduler) -> bool {
        *self
            .has_age_priced
            .get_or_insert_with(|| scheduler.has_active_age_priced_stream())
    }
}

/// Computes the per-lane `served` count for a fixed-width packed speculative shape whose
/// aggregate eligible token lengths exceed `shape.tokens`, in O(N log N) time using prefix sums
/// over sorted lengths, matching the exact per-lane greedy scan bit-for-bit.
#[inline]
fn fixed_width_served_for_lane(
    lengths: &[usize],
    prefix: &[usize],
    max_served: usize,
    shape_batch: usize,
    shape_tokens: usize,
    lane_len: usize,
) -> usize {
    if shape_batch <= 1 || max_served == 0 {
        return 1;
    }
    if lane_len <= lengths[max_served - 1] {
        max_served
    } else {
        let budget = shape_tokens - lane_len;
        let limit = (max_served - 1).min(shape_batch - 1);
        let k = prefix[..=limit].partition_point(|&p| p <= budget) - 1;
        1 + k
    }
}

impl ServiceAccounting {
    pub fn publish(&mut self, fence: Fence, adaptation_ms: f64) {
        if let Some(observation) = self.pending_delivery.take() {
            debug_assert_eq!(observation.fence, fence);
            let mut price = observation.before;
            price.observe(
                observation.duration_ms,
                observation.duration_ms,
                1.0,
                adaptation_ms,
            );
            self.deliveries = Some(price);
        }
    }
}

impl RequestScheduler {
    pub(super) fn delivery_references(
        &self,
        rates: &[Option<f64>],
    ) -> Vec<Option<DeliveryReference>> {
        self.delivery_references_and_decode_batch(rates).0
    }

    /// Computes batch-feasible delivery references for all delivery-eligible slots
    /// together with the incumbent decode cohort's fastest round work-time
    /// `b_served * T_dec` (in stream-ms, or `0.0` when no measured decoder is active).
    pub(super) fn delivery_references_and_decode_batch(
        &self,
        rates: &[Option<f64>],
    ) -> (Vec<Option<DeliveryReference>>, f64) {
        let lanes = self.slots.len();
        let count = rates.iter().flatten().count() as f64;
        let mut references: Vec<_> = rates
            .iter()
            .copied()
            .map(|r| {
                r.map(|r| DeliveryReference {
                    excluded_wait_ms: (count - 1.0).max(0.0) / r,
                    served_share: (1.0 / count).min(1.0),
                })
            })
            .collect();
        let mut best_decode = (f64::INFINITY, 0.0f64, 0u64);
        let family = |r: &LiveRequest| match r.phase {
            RequestPhase::Decode if self.speculative_widths.is_empty() => Some(GraphKind::Decode),
            RequestPhase::Decode => Some(GraphKind::Speculative),
            RequestPhase::Resume => Some(GraphKind::Resume),
            RequestPhase::Snapshot if policy::terminal_cleanup(r) => Some(GraphKind::Snapshot),
            _ => None,
        };
        for kind in [
            GraphKind::Decode,
            GraphKind::Speculative,
            GraphKind::Resume,
            GraphKind::Snapshot,
        ] {
            let mask: LaneMask = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(slot, entry)| {
                    entry
                        .request
                        .as_ref()
                        .filter(|r| rates[slot].is_some() && family(r) == Some(kind))
                        .map(|_| slot)
                })
                .collect();
            let streams = mask.count_ones() as usize;
            if streams == 0 {
                continue;
            }
            let update_best = |entry: &mut (f64, f64), nanos: u64, served: usize| {
                if nanos == 0 || served == 0 {
                    return;
                }
                let served = served as f64;
                let cost = nanos as f64 / 1e6 / served;
                if cost < entry.0 || (cost == entry.0 && served > entry.1) {
                    *entry = (cost, served);
                }
            };
            let mut consider_decode = |nanos: u64, served: usize| {
                if !matches!(kind, GraphKind::Decode | GraphKind::Speculative)
                    || nanos == 0
                    || served == 0
                {
                    return;
                }
                let served = served as f64;
                let cost = nanos as f64 / 1e6 / served;
                if cost < best_decode.0 || (cost == best_decode.0 && served > best_decode.1) {
                    best_decode = (cost, served, nanos);
                }
            };
            let mut uniform_best = (f64::INFINITY, 0.0f64);
            let mut per_slot_best: Option<Vec<(f64, f64)>> = None;
            if matches!(kind, GraphKind::Speculative) {
                if self.speculative_fixed_width.is_some() {
                    let mut best = vec![(f64::INFINITY, 0.0f64); lanes];
                    let mut eligible_lanes = vec![(0usize, 0usize); streams];
                    let mut sorted_lengths = vec![0usize; streams];
                    let mut prefix = Vec::with_capacity(streams + 1);
                    for shape in self.costs.packed_round_shapes() {
                        if shape.nanos == 0 {
                            continue;
                        }
                        let ns = shape.nanos;
                        let grammar_width = self.packed_grammar_width_for_shape(
                            shape.batch,
                            shape.drafts,
                            shape.width,
                            shape.tokens,
                        );
                        let max_tokens = shape.width.min(shape.drafts.saturating_add(1));
                        let mut n = 0usize;
                        let mut total_tokens = 0usize;
                        for slot in policy::bits(mask) {
                            let length = self.speculative_tokens_with_grammar(
                                self.slots[slot].request.as_ref().unwrap(),
                                max_tokens,
                                grammar_width,
                            );
                            if shape.drafts + 1 >= length && shape.tokens >= length {
                                eligible_lanes[n] = (slot, length);
                                sorted_lengths[n] = length;
                                total_tokens += length;
                                n += 1;
                            }
                        }
                        if n == 0 {
                            continue;
                        }
                        if total_tokens <= shape.tokens {
                            let served = shape.batch.min(n);
                            consider_decode(ns, served);
                            for &(slot, _) in &eligible_lanes[..n] {
                                update_best(&mut best[slot], ns, served);
                            }
                        } else {
                            let lengths = &mut sorted_lengths[..n];
                            lengths.sort_unstable();
                            prefix.clear();
                            prefix.push(0);
                            let (mut max_served, mut used) = (0usize, 0usize);
                            for &length in lengths.iter() {
                                if max_served < shape.batch && used + length <= shape.tokens {
                                    used += length;
                                    max_served += 1;
                                    prefix.push(used);
                                } else {
                                    break;
                                }
                            }
                            consider_decode(ns, max_served);
                            for &(slot, lane_len) in &eligible_lanes[..n] {
                                let served = fixed_width_served_for_lane(
                                    lengths,
                                    &prefix,
                                    max_served,
                                    shape.batch,
                                    shape.tokens,
                                    lane_len,
                                );
                                update_best(&mut best[slot], ns, served);
                            }
                        }
                    }
                    per_slot_best = Some(best);
                } else {
                    for &(batch, ref widths) in &self.speculative_catalog {
                        let served = batch.min(streams);
                        for &width in widths {
                            if let Some(ns) = self.costs.packed_round_duration(batch, width) {
                                update_best(&mut uniform_best, ns, served);
                                consider_decode(ns, served);
                            }
                        }
                    }
                }
            } else {
                for &batch in self.costs.batches(kind) {
                    if let Some(ns) = self.costs.duration(kind, batch, 1) {
                        let served = batch.min(streams);
                        update_best(&mut uniform_best, ns, served);
                        consider_decode(ns, served);
                    }
                }
            }
            if matches!(kind, GraphKind::Decode | GraphKind::Speculative) {
                for &(batch, width, prefill) in &self.mixed_catalog {
                    if let Some(ns) = self
                        .costs
                        .mixed_duration(batch, width, prefill, 0, 0)
                        .filter(|ns| *ns > 0)
                    {
                        update_best(&mut uniform_best, ns, batch.min(streams));
                    }
                }
            }
            if let Some(best) = per_slot_best {
                for slot in policy::bits(mask) {
                    let mut entry = best[slot];
                    if uniform_best.0 < entry.0
                        || (uniform_best.0 == entry.0 && uniform_best.1 > entry.1)
                    {
                        entry = uniform_best;
                    }
                    let (per_delivery_ms, served) = entry;
                    if per_delivery_ms.is_finite() {
                        references[slot] = Some(DeliveryReference {
                            excluded_wait_ms: (count - served).max(0.0) * per_delivery_ms,
                            served_share: (served / count).min(1.0),
                        });
                    }
                }
            } else if uniform_best.0.is_finite() {
                let (per_delivery_ms, served) = uniform_best;
                let reference = Some(DeliveryReference {
                    excluded_wait_ms: (count - served).max(0.0) * per_delivery_ms,
                    served_share: (served / count).min(1.0),
                });
                for slot in policy::bits(mask) {
                    references[slot] = reference;
                }
            }
        }
        let incumbent_decode_batch_ms = if best_decode.0.is_finite() {
            best_decode.1 * (best_decode.2 as f64 / 1e6)
        } else {
            0.0
        };
        (references, incumbent_decode_batch_ms)
    }

    #[inline]
    fn vmm_pressure_cache_key(&self) -> VmmPressureKey {
        let alias_pages = self.snapshot_alias_index.max_alias_pages;
        if alias_pages < 8 || self.limits.pages == 0 {
            return 0;
        }
        let total_pages = self.limits.pages as usize;
        let backing_pages = self.stats.snapshot_backing_pages;
        if backing_pages.saturating_mul(4) < total_pages {
            return 0;
        }
        let cached_pages = self.cache.stats().cached_pages;
        let persistent_free =
            total_pages.saturating_sub(backing_pages.saturating_add(cached_pages));
        if persistent_free.saturating_mul(100) < total_pages.saturating_mul(12)
            || backing_pages.saturating_mul(100) >= total_pages.saturating_mul(62)
        {
            3
        } else if persistent_free.saturating_mul(100) < total_pages.saturating_mul(18)
            || backing_pages.saturating_mul(100) >= total_pages.saturating_mul(56)
        {
            2
        } else if persistent_free.saturating_mul(100) < total_pages.saturating_mul(24)
            || backing_pages.saturating_mul(100) >= total_pages.saturating_mul(50)
        {
            1
        } else {
            0
        }
    }

    #[inline]
    fn service_rate_key(
        &self,
        request: &LiveRequest,
        vmm_pressure_key: impl FnOnce() -> VmmPressureKey,
        gpu_confidence: impl FnOnce() -> bool,
    ) -> ServiceRateKey {
        if policy::terminal_cleanup(request) {
            ServiceRateKey::TerminalCleanup {
                handle: request.handle,
                catalog_gen: self.catalog_gen,
                snapshot_cost_gen: self.costs.snapshot_cost_gen(),
            }
        } else if request.consumed_tokens < request.prompt_tokens as u64 {
            ServiceRateKey::Prefill {
                handle: request.handle,
                epoch: request.epoch,
                catalog_gen: self.catalog_gen,
                prefill_cost_gen: self.costs.prefill_cost_gen(),
                checkpoint_extra_work_fraction_bits: self
                    .policy
                    .checkpoint_extra_work_fraction
                    .to_bits(),
                vmm_pressure_key: vmm_pressure_key(),
                consumed_tokens: request.consumed_tokens,
                scheduled_consumed: request.scheduled_consumed,
                prefill_limit: request.prefill_limit(),
                prefix_tokens: request.prefix_tokens,
                admission_reused_tokens: request.admission_reused_tokens,
                deferred_prefill: request.deferred_prefill,
                anchor_guard_present: request.anchor_guard.is_some(),
                suppressed_trailing_anchor: request.suppressed_trailing_anchor,
                initial_prefill_ns: request.checkpoints.initial_prefill_ns,
                extra_spent_ns: request.checkpoints.extra_spent_ns,
                demand_epoch: request.checkpoints.demand_epoch,
            }
        } else {
            ServiceRateKey::DecodeOrResume {
                handle: request.handle,
                epoch: request.epoch,
                catalog_gen: self.catalog_gen,
                decode_cost_gen: self.costs.decode_cost_gen(),
                adaptive_verification_alpha_bits: self
                    .policy
                    .adaptive_verification_alpha
                    .to_bits(),
                consumed_tokens: request.consumed_tokens,
                scheduled_consumed: request.scheduled_consumed,
                generated_tokens: request.generated_tokens,
                max_new_tokens: request.max_new_tokens,
                grammar_constrained: request.grammar_constrained,
                acceptance_rounds: request.acceptance.rounds(),
                forecast_gen: if gpu_confidence() {
                    self.forecasts.generation()
                } else {
                    0
                },
            }
        }
    }

    /// Individually feasible service rates, in tokens and deliveries per millisecond.
    /// Unknown or expired graph times contribute no normalization evidence.
    pub(super) fn service_rates(&self, request: &LiveRequest) -> (Option<f64>, Option<f64>) {
        let key = self.service_rate_key(
            request,
            || self.vmm_pressure_cache_key(),
            || self.gpu_confidence(),
        );
        let slot = request.handle.slot as usize;
        let mut lazy_age: Option<bool> = None;
        let mut get_age = || *lazy_age.get_or_insert_with(|| self.has_active_age_priced_stream());
        if let Some(hit) = self.service_rate_cache.borrow().get(slot, &key, &mut get_age) {
            return hit;
        }
        let (rates, age_priced_used) = self.compute_service_rates(request, None, &mut get_age);
        self.service_rate_cache.borrow_mut().insert(
            slot,
            CachedServiceRate {
                key,
                age_priced_used,
                rates,
            },
        );
        rates
    }

    fn service_rates_with_context(
        &self,
        request: &LiveRequest,
        ctx: &mut ServiceRatesContext,
    ) -> (Option<f64>, Option<f64>) {
        let gpu_conf = ctx.gpu_confidence;
        let key = self.service_rate_key(
            request,
            || ctx.vmm_pressure_key(self),
            || gpu_conf,
        );
        let slot = request.handle.slot as usize;
        if let Some(hit) = self
            .service_rate_cache
            .borrow()
            .get(slot, &key, &mut || ctx.has_age_priced(self))
        {
            return hit;
        }
        let mut dummy_age = || false;
        let (rates, age_priced_used) = self.compute_service_rates(request, Some(ctx), &mut dummy_age);
        self.service_rate_cache.borrow_mut().insert(
            slot,
            CachedServiceRate {
                key,
                age_priced_used,
                rates,
            },
        );
        rates
    }

    fn compute_service_rates(
        &self,
        request: &LiveRequest,
        mut ctx: Option<&mut ServiceRatesContext>,
        fallback_age: &mut impl FnMut() -> bool,
    ) -> ((Option<f64>, Option<f64>), Option<bool>) {
        let mut token_rate = 0.0f64;
        let mut delivery_rate = 0.0f64;
        let mut age_priced_used = None;
        let cleanup = policy::terminal_cleanup(request);
        let prefill = request.consumed_tokens < request.prompt_tokens as u64;
        // A prefill stops at the same estimated cut whatever capacity is tried, so it is
        // selected once here rather than once per capacity and mixed shape.
        let cut = if !cleanup && prefill {
            self.estimated_checkpoint_cut(request)
        } else {
            None
        };
        let mut curve: Option<super::rounds::StackCurve> = None;
        let mut consider = |kind, batch, capacity, tokens: f64, delivery: bool| {
            let ns = if kind == GraphKind::Speculative {
                self.speculative_duration(request, batch, capacity)
            } else {
                self.costs.duration(kind, batch, capacity)
            };
            if let Some(ns) = ns.filter(|n| *n > 0) {
                let per_ms = 1e6 / ns as f64;
                token_rate = token_rate.max(tokens * per_ms);
                if delivery {
                    delivery_rate = delivery_rate.max(per_ms);
                }
            }
        };
        if cleanup {
            for &batch in self.costs.batches(GraphKind::Snapshot) {
                consider(GraphKind::Snapshot, batch, 1, 0.0, true);
            }
        } else if prefill {
            let start = request.consumed_tokens as usize;
            let catalog = if request.prompt_logprobs {
                &self.scored_prefill_catalog
            } else {
                &self.prefill_catalog
            };
            let requires_terminal =
                self.prefill_requires_terminal_completion_from(request, start, cut);
            let terminal_only = if !requires_terminal {
                false
            } else if self.prefill_must_complete_terminally_from(request, start, cut) {
                true
            } else {
                let active_age = match ctx.as_deref_mut() {
                    Some(c) => c.has_age_priced(self),
                    None => fallback_age(),
                };
                age_priced_used = Some(active_age);
                !active_age
            };
            for &capacity in catalog {
                let work = self.prefill_work_from(request, start, capacity, cut);
                if work == 0 {
                    continue;
                }
                let first_output = start + work == request.prompt_tokens;
                let kind = self.resolve_prefill_kind_from(request, start, capacity, work, cut);
                if terminal_only && kind == GraphKind::Prefill {
                    continue;
                }
                if let Some(ns) = self
                    .costs
                    .prefill_duration(kind, capacity, work, request.consumed_tokens)
                    .filter(|n| *n > 0)
                {
                    let per_ms = 1e6 / ns as f64;
                    token_rate = token_rate.max((work as f64 + f64::from(first_output)) * per_ms);
                }
            }
        } else if request.generated_tokens == 0 {
            for &batch in self.costs.batches(GraphKind::Resume) {
                consider(GraphKind::Resume, batch, 1, 1.0, true);
            }
        } else if request.generated_tokens < request.max_new_tokens {
            if self.speculative_widths.is_empty() {
                for &batch in self.costs.batches(GraphKind::Decode) {
                    consider(GraphKind::Decode, batch, 1, 1.0, true);
                }
            } else if self.speculative_fixed_width.is_none() {
                if request.grammar_constrained {
                    self.service_rate_cache
                        .borrow_mut()
                        .ensure_spec_min_by_width_grammar(self);
                    let cache = self.service_rate_cache.borrow();
                    for &(width, gw, ns) in &cache.spec_min_by_width_grammar {
                        let tokens = self.speculative_tokens_with_grammar(request, width, gw);
                        if tokens > 0 {
                            let curve_ref = curve
                                .get_or_insert_with(|| self.powered_curve_stack(request, false));
                            let expected =
                                super::rounds::forecast_tokens(curve_ref.as_slice(), tokens);
                            let per_ms = 1e6 / ns as f64;
                            token_rate = token_rate.max(expected * per_ms);
                            delivery_rate = delivery_rate.max(per_ms);
                        }
                    }
                } else {
                    self.service_rate_cache
                        .borrow_mut()
                        .ensure_spec_min_by_width(self);
                    let cache = self.service_rate_cache.borrow();
                    for &(width, ns) in &cache.spec_min_by_width {
                        let tokens = self.speculative_tokens_with_grammar(request, width, 0);
                        if tokens > 0 {
                            let curve_ref = curve
                                .get_or_insert_with(|| self.powered_curve_stack(request, false));
                            let expected =
                                super::rounds::forecast_tokens(curve_ref.as_slice(), tokens);
                            let per_ms = 1e6 / ns as f64;
                            token_rate = token_rate.max(expected * per_ms);
                            delivery_rate = delivery_rate.max(per_ms);
                        }
                    }
                }
            } else {
                for &(batch, ref widths) in &self.speculative_catalog {
                    for &width in widths {
                        let grammar_width = if request.grammar_constrained {
                            self.packed_grammar_width_for_batch_width(batch, width)
                        } else {
                            0
                        };
                        let tokens =
                            self.speculative_tokens_with_grammar(request, width, grammar_width);
                        if tokens > 0 {
                            let curve_ref = curve
                                .get_or_insert_with(|| self.powered_curve_stack(request, false));
                            consider(
                                GraphKind::Speculative,
                                batch,
                                width,
                                super::rounds::forecast_tokens(curve_ref.as_slice(), tokens),
                                true,
                            );
                        }
                    }
                }
            }
        }
        if !cleanup && !self.mixed_catalog.is_empty() {
            let prefill_mixed_eligible = prefill
                && !request.prompt_logprobs
                && !request.deferred_prefill
                && !self.prefill_requires_terminal_completion_from(
                    request,
                    request.consumed_tokens as usize,
                    cut,
                );
            let decode_mixed_eligible = !prefill
                && request.generated_tokens > 0
                && request.generated_tokens < request.max_new_tokens;
            if prefill_mixed_eligible || decode_mixed_eligible {
                for &(batch, width, capacity) in &self.mixed_catalog {
                    let Some(predictor) = self
                        .costs
                        .mixed_entry(batch, width, capacity)
                        .flatten()
                    else {
                        continue;
                    };
                    if prefill_mixed_eligible {
                        let start = request.consumed_tokens as usize;
                        let work = self.prefill_work_from(request, start, capacity, cut);
                        if work > 0 {
                            let ns = predictor.predict(work, request.consumed_tokens);
                            if ns > 0 {
                                let per_ms = 1e6 / ns as f64;
                                let first = start + work == request.prompt_tokens;
                                token_rate =
                                    token_rate.max((work as f64 + f64::from(first)) * per_ms);
                            }
                        }
                    } else {
                        let ns = predictor.predict(0, 0);
                        let tokens = self.speculative_tokens(request, width);
                        if tokens > 0 && ns > 0 {
                            let per_ms = 1e6 / ns as f64;
                            let expected = if self.speculative_widths.is_empty() {
                                1.0
                            } else {
                                let curve_ref = curve.get_or_insert_with(|| {
                                    self.powered_curve_stack(request, false)
                                });
                                super::rounds::forecast_tokens(curve_ref.as_slice(), tokens)
                            };
                            token_rate = token_rate.max(expected * per_ms);
                            delivery_rate = delivery_rate.max(per_ms);
                        }
                    }
                }
            }
        }
        (
            (
                (token_rate > 0.0).then_some(token_rate),
                (delivery_rate > 0.0).then_some(delivery_rate),
            ),
            age_priced_used,
        )
    }

    pub(super) fn projected_service(&self, request: &LiveRequest) -> ServiceAccounting {
        let mut service = request.accounting.service;
        let slot = request.handle.slot as usize;
        for submission in self.submissions.values() {
            let Some(participant) = submission.participants[slot]
                .filter(|p| p.handle == request.handle)
            else {
                continue;
            };
            let dt = submission.estimated_duration_ns as f64 / 1e6;
            if dt <= 0.0 {
                continue;
            }
            let in_step = submission.lane_mask.contains(slot);
            debug_assert_eq!(
                in_step,
                submission.lanes.iter().any(|l| l.request == request.handle)
            );
            let (tokens, delivery) = if in_step {
                match submission.kind {
                    GraphKind::Prefill
                    | GraphKind::TerminalPrefill
                    | GraphKind::ScoredPrefill => (submission.expected_tokens[slot], 0.0),
                    GraphKind::Decode | GraphKind::Speculative => {
                        (submission.expected_tokens[slot], dt)
                    }
                    _ => (0.0, 0.0),
                }
            } else {
                (0.0, 0.0)
            };
            if let (Some(price), Some(rate)) = (&mut service.tokens, participant.token_rate) {
                price.observe(dt, tokens, rate, self.policy.adaptation_ms);
            }
            if let (Some(price), Some(_)) = (&mut service.deliveries, participant.delivery_rate)
            {
                price.observe(dt, delivery, 1.0, self.policy.adaptation_ms);
            }
        }
        service
    }

    pub(super) fn service_participants(&mut self) -> Vec<Option<ServiceParticipant>> {
        let mut participants = vec![None; self.slots.len()];
        let mut count = 0;
        let mut ctx = ServiceRatesContext::new(self);
        for (slot, entry) in self.slots.iter().enumerate() {
            let Some(request) = entry
                .request
                .as_ref()
                .filter(|r| !matches!(r.phase, RequestPhase::Inbound | RequestPhase::Finishing))
            else {
                continue;
            };
            count += 1;
            let (token_rate, delivery_rate) = self.service_rates_with_context(request, &mut ctx);
            participants[slot] = Some(ServiceParticipant {
                handle: request.handle,
                token_rate,
                delivery_rate,
            });
        }
        let delivery_rates: Vec<_> = participants
            .iter()
            .map(|p| p.and_then(|p| p.delivery_rate))
            .collect();
        let references = self.delivery_references(&delivery_rates);
        for (slot, participant) in participants
            .iter()
            .enumerate()
            .filter_map(|(s, p)| p.map(|p| (s, p)))
        {
            let request = self.slots[participant.handle.slot as usize]
                .request
                .as_mut()
                .unwrap();
            let prefill = request.consumed_tokens < request.prompt_tokens as u64;
            let service = &mut request.accounting.service;
            if let Some(rate) = participant.token_rate {
                let price = service
                    .tokens
                    .get_or_insert_with(|| ServicePrice::initial(rate / count as f64));
                if prefill {
                    if let Some(previous) = service.prefill_rate {
                        price.rebase(previous, rate);
                    }
                    service.prefill_rate = Some(rate);
                } else if let Some(previous) = service.prefill_rate.take() {
                    price.rebase_upward(previous, rate);
                }
            } else if !prefill {
                service.prefill_rate = None;
            }
            if let Some(reference) = references[slot] {
                service
                    .deliveries
                    .get_or_insert_with(|| ServicePrice::initial(reference.served_share));
            }
        }
        participants
    }

    pub(super) fn observe_service(
        &mut self,
        fence: Fence,
        participants: &[Option<ServiceParticipant>],
        useful_tokens: &[u64],
        timing: ExecutionTiming,
    ) {
        for request in self.slots.iter_mut().filter_map(|s| s.request.as_mut()) {
            request.accounting.service.pending_delivery = None;
        }
        let Some(ns) = cost::observed_duration_ns(timing) else {
            return;
        };
        let duration_ms = ns as f64 / 1e6;
        let adaptation_ms = self.policy.adaptation_ms;
        for participant in participants.iter().flatten() {
            let Some(request) = self.slots[participant.handle.slot as usize]
                .request
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            else {
                continue;
            };
            let output = request.accounting.pending_publication_fence == Some(fence)
                && useful_tokens[participant.handle.slot as usize] > 0;
            let service = &mut request.accounting.service;
            if let (Some(price), Some(rate)) = (&mut service.tokens, participant.token_rate) {
                price.observe(
                    duration_ms,
                    useful_tokens[participant.handle.slot as usize] as f64,
                    rate,
                    adaptation_ms,
                );
            }
            if let (Some(price), Some(_)) = (&mut service.deliveries, participant.delivery_rate)
            {
                if output {
                    service.pending_delivery = Some(DeliveryObservation {
                        fence,
                        before: *price,
                        duration_ms,
                    });
                }
                price.observe(duration_ms, 0.0, 1.0, adaptation_ms);
            } else if output && service.deliveries.is_none() {
                service.pending_delivery = Some(DeliveryObservation {
                    fence,
                    before: ServicePrice::initial(1.0),
                    duration_ms,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_fixed_width_served(
        lengths: &[usize],
        shape_batch: usize,
        shape_tokens: usize,
        lane_len: usize,
    ) -> usize {
        let (mut served, mut used, mut skipped_self) = (1usize, lane_len, false);
        for &length in lengths {
            if !skipped_self && length == lane_len {
                skipped_self = true;
                continue;
            }
            if served < shape_batch && used + length <= shape_tokens {
                used += length;
                served += 1;
            } else {
                break;
            }
        }
        served
    }

    #[test]
    fn fixed_width_served_for_lane_matches_naive_scan_exhaustively() {
        let cases: &[&[usize]] = &[
            &[1, 1, 1, 1, 1],
            &[0, 0, 2, 5, 10],
            &[1, 2, 3, 4, 5, 6, 7, 8],
            &[2, 2, 3, 3, 5, 5, 8, 8],
            &[1, 1, 2, 2, 2, 4, 7, 7, 8],
            &[0, 1, 1, 1, 8, 8, 8, 8],
            &[3, 3, 3, 8, 8],
        ];
        for &raw in cases {
            let mut lengths = raw.to_vec();
            lengths.sort_unstable();
            let max_len = *lengths.last().unwrap();
            let sum_len: usize = lengths.iter().sum();
            for shape_batch in 1..=lengths.len() + 2 {
                for shape_tokens in max_len..=sum_len {
                    let mut prefix = Vec::with_capacity(lengths.len() + 1);
                    prefix.push(0);
                    let (mut max_served, mut used) = (0usize, 0usize);
                    for &length in &lengths {
                        if max_served < shape_batch && used + length <= shape_tokens {
                            used += length;
                            max_served += 1;
                            prefix.push(used);
                        } else {
                            break;
                        }
                    }
                    for &lane_len in &lengths {
                        let expected =
                            naive_fixed_width_served(&lengths, shape_batch, shape_tokens, lane_len);
                        let got = fixed_width_served_for_lane(
                            &lengths,
                            &prefix,
                            max_served,
                            shape_batch,
                            shape_tokens,
                            lane_len,
                        );
                        assert_eq!(
                            got, expected,
                            "mismatch for lengths={lengths:?} batch={shape_batch} tokens={shape_tokens} lane_len={lane_len}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn service_rate_cache_matches_uncached_across_mutations_and_cost_updates() {
        use crate::execution::{GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode};
        let caps = SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![
                (8, 7, 8, 64, PrefixAllocation::Gpu),
                (16, 3, 4, 48, PrefixAllocation::Gpu),
            ],
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut s = RequestScheduler::new(
            [23; 32],
            SchedulerLimits {
                max_active: 16,
                request_slots: 16,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 1024,
                pages: 2048,
                snapshots: 64,
            },
            caps,
        )
        .unwrap();
        let make_g = |name: &str, kind, batch, drafts, width, packed, prefill| GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: prefill,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let graphs = vec![
            make_g("init", GraphKind::Init, 1, 0, 1, 0, 0),
            make_g("pref512", GraphKind::Prefill, 1, 0, 512, 0, 0),
            make_g("pref1024", GraphKind::Prefill, 1, 0, 1024, 0, 0),
            make_g("tpref512", GraphKind::TerminalPrefill, 1, 0, 512, 0, 0),
            make_g("tpref1024", GraphKind::TerminalPrefill, 1, 0, 1024, 0, 0),
            make_g("resume", GraphKind::Resume, 4, 0, 1, 0, 0),
            make_g("spec_b8w8", GraphKind::Speculative, 8, 7, 8, 64, 0),
            make_g("spec_b16w4", GraphKind::Speculative, 16, 3, 4, 48, 0),
            make_g("mixed", GraphKind::Mixed, 4, 0, 4, 0, 512),
            make_g("snap", GraphKind::Snapshot, 1, 0, 1, 0, 0),
        ];
        s.graph_durations(&graphs).unwrap();
        s.prefill_graphs(&[512, 1024]).unwrap();
        s.terminal_prefill_graphs(&[512, 1024]).unwrap();
        s.enable_speculation(&[1, 4, 8]).unwrap();
        s.speculative_graphs(&[(8, 8), (16, 4)]).unwrap();
        s.mixed_graphs(&[(4, 4, 512)]).unwrap();
        s.set_packed_grammar_shapes(&[(8, 7, 8, 64, 3), (16, 3, 4, 48, 2)])
            .unwrap();

        let step_of = |kind, batch, drafts, width, packed, prefill| ScheduledStep {
            draft_tokens: drafts,
            kind,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: (prefill > 0).then_some(MixedStep {
                prefill_capacity: prefill,
                prefill_row: Some(0),
                speculative: true,
            }),
            lanes: vec![],
            requires_feedback: false,
        };
        s.costs
            .set_measured(&step_of(GraphKind::Prefill, 1, 0, 512, 0, 0), 4_000_000);
        s.costs
            .set_measured(&step_of(GraphKind::Prefill, 1, 0, 1024, 0, 0), 7_000_000);
        s.costs.set_measured(
            &step_of(GraphKind::TerminalPrefill, 1, 0, 512, 0, 0),
            6_000_000,
        );
        s.costs.set_measured(
            &step_of(GraphKind::TerminalPrefill, 1, 0, 1024, 0, 0),
            10_000_000,
        );
        s.costs
            .set_measured(&step_of(GraphKind::Speculative, 8, 7, 8, 64, 0), 3_000_000);
        s.costs
            .set_measured(&step_of(GraphKind::Speculative, 16, 3, 4, 48, 0), 2_000_000);
        s.costs
            .set_measured(&step_of(GraphKind::Mixed, 4, 0, 4, 0, 512), 5_000_000);
        s.costs
            .set_measured(&step_of(GraphKind::Snapshot, 1, 0, 1, 0, 0), 400_000);
        s.costs
            .set_measured(&step_of(GraphKind::Resume, 4, 0, 1, 0, 0), 300_000);

        let p_short = s.admit(super::super::tests::spec(512, 32)).unwrap();
        let p_long = s.admit(super::super::tests::spec(1024, 32)).unwrap();
        let d_free = s.admit(super::super::tests::spec(64, 32)).unwrap();
        let d_gram = s.admit(super::super::tests::spec(64, 32)).unwrap();
        s.request_mut(p_short).unwrap().phase = RequestPhase::Prefill;
        s.request_mut(p_long).unwrap().phase = RequestPhase::Prefill;
        for (h, gram) in [(d_free, false), (d_gram, true)] {
            let r = s.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 2;
            r.grammar_constrained = gram;
        }

        let assert_exact_parity = |sched: &mut RequestScheduler, tag: &str| {
            let mut ctx = ServiceRatesContext::new(sched);
            let handles = [p_short, p_long, d_free, d_gram];
            for &h in &handles {
                let req = sched.request(h).unwrap();
                let cached = sched.service_rates(req);
                let cached_ctx = sched.service_rates_with_context(req, &mut ctx);
                let mut age_fn = || sched.has_active_age_priced_stream();
                let (uncached, _) = sched.compute_service_rates(req, None, &mut age_fn);
                assert_eq!(
                    cached.0.map(f64::to_bits),
                    uncached.0.map(f64::to_bits),
                    "{tag} token_rate mismatch (direct) for {h:?}"
                );
                assert_eq!(
                    cached.1.map(f64::to_bits),
                    uncached.1.map(f64::to_bits),
                    "{tag} delivery_rate mismatch (direct) for {h:?}"
                );
                assert_eq!(
                    cached_ctx.0.map(f64::to_bits),
                    uncached.0.map(f64::to_bits),
                    "{tag} token_rate mismatch (ctx) for {h:?}"
                );
                assert_eq!(
                    cached_ctx.1.map(f64::to_bits),
                    uncached.1.map(f64::to_bits),
                    "{tag} delivery_rate mismatch (ctx) for {h:?}"
                );
            }
        };

        assert_exact_parity(&mut s, "initial");
        // Second pass exercises warm cache hits.
        assert_exact_parity(&mut s, "warm-hit");
        // Toggle grammar constraint on a live decode lane.
        s.set_grammar_constrained(d_free, true).unwrap();
        assert_exact_parity(&mut s, "after-grammar-toggle");
        // Mutate speculative cost and calibration.
        s.costs.set_measured(
            &step_of(GraphKind::Speculative, 8, 7, 8, 64, 0),
            1_500_000,
        );
        s.forecasts.observe_calibration_weighted(0, 0.95, 0.7, 1.0);
        assert_exact_parity(&mut s, "after-spec-cost-and-cal");
        // Remove all active age-priced streams by switching decoders back to Prefill -> must
        // invalidate age-priced-sensitive prefill entries.
        for h in [d_free, d_gram] {
            s.request_mut(h).unwrap().phase = RequestPhase::Prefill;
        }
        assert_exact_parity(&mut s, "after-no-age-priced");
        // Change policy alpha & checkpoint extra work fraction.
        s.policy.adaptive_verification_alpha = 0.65;
        s.policy.checkpoint_extra_work_fraction = 0.0;
        assert_exact_parity(&mut s, "after-policy-tweak");
        // Update Snapshot cost & switch a slot to terminal cleanup.
        s.costs
            .set_measured(&step_of(GraphKind::Snapshot, 1, 0, 1, 0, 0), 200_000);
        {
            let r = s.request_mut(d_gram).unwrap();
            r.phase = RequestPhase::Snapshot;
            r.boundary_capture = None;
        }
        assert_exact_parity(&mut s, "after-terminal-cleanup");
    }
}
