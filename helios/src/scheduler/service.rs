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

/// Precomputed fixed-width packed speculative shape entry cached per
/// `(catalog_gen, decode_cost_gen)` so `apply_fixed_width_speculative_delivery_references`
/// avoids repeated `ActionCosts::packed_round_shapes` iteration and linear
/// `packed_grammar_width_for_shape` scans.
#[derive(Clone, Copy)]
struct CachedPackedShape {
    batch: usize,
    drafts: usize,
    tokens: usize,
    nanos: u64,
    max_tokens: usize,
    grammar_proposal: usize,
}

/// Dominance-pruned `(tok_cap, valid_max_base_cap, min_nanos)` entry for
/// `compute_service_rates` under `speculative_fixed_width.is_some()`.
///
/// A request with remaining token budget `base_cap` may use this entry iff
/// `base_cap <= valid_max_base_cap`, yielding `tokens = base_cap.min(tok_cap)`
/// at duration `min_nanos`.
#[derive(Clone, Copy)]
struct FixedSpecMinEntry {
    tok_cap: usize,
    valid_max_base_cap: usize,
    nanos: u64,
}

/// Maximum per-shape speculative token length handled by the O(N + W) counting
/// histogram in `apply_fixed_width_speculative_delivery_references` before
/// falling back to the sorted-lengths path.
const DELIVERY_HIST_MAX_TOKENS: usize = 64;

/// Reusable per-call scratch buffers held inside `ServiceRateCache` to avoid
/// heap allocations and per-shape stack zeroing in
/// `apply_fixed_width_speculative_delivery_references`.
struct DeliveryRefScratch {
    lanes: Vec<(usize, usize, bool)>,
    eligible: Vec<(usize, usize)>,
    sorted_lengths: Vec<usize>,
    prefix: Vec<usize>,
    best: Vec<(f64, f64)>,
    hist: [usize; DELIVERY_HIST_MAX_TOKENS + 1],
    served_by_len: [usize; DELIVERY_HIST_MAX_TOKENS + 1],
}

impl Default for DeliveryRefScratch {
    fn default() -> Self {
        Self {
            lanes: Vec::new(),
            eligible: Vec::new(),
            sorted_lengths: Vec::new(),
            prefix: Vec::new(),
            best: Vec::new(),
            hist: [0; DELIVERY_HIST_MAX_TOKENS + 1],
            served_by_len: [0; DELIVERY_HIST_MAX_TOKENS + 1],
        }
    }
}

impl DeliveryRefScratch {
    fn clear_and_shrink(&mut self) {
        self.lanes.clear();
        self.lanes.shrink_to_fit();
        self.eligible.clear();
        self.eligible.shrink_to_fit();
        self.sorted_lengths.clear();
        self.sorted_lengths.shrink_to_fit();
        self.prefix.clear();
        self.prefix.shrink_to_fit();
        self.best.clear();
        self.best.shrink_to_fit();
        self.hist.fill(0);
        self.served_by_len.fill(0);
    }
}

pub(super) struct ServiceRateCache {
    entries: Vec<Option<CachedServiceRate>>,
    spec_table_gen: Option<(u64, u64)>,
    spec_min_by_width: Vec<(usize, u64)>,
    spec_min_by_width_grammar: Vec<(usize, usize, u64)>,
    spec_grammar_built: bool,
    spec_fixed_shapes_gen: Option<(u64, u64)>,
    spec_fixed_shapes: Vec<CachedPackedShape>,
    spec_fixed_min_gen: Option<(u64, u64)>,
    spec_fixed_min: Vec<FixedSpecMinEntry>,
    spec_fixed_min_grammar: Vec<FixedSpecMinEntry>,
    spec_fixed_min_grammar_built: bool,
    delivery_scratch: DeliveryRefScratch,
}

impl ServiceRateCache {
    pub(super) fn with_slots(slots: usize) -> Self {
        Self {
            entries: vec![None; slots],
            spec_table_gen: None,
            spec_min_by_width: Vec::new(),
            spec_min_by_width_grammar: Vec::new(),
            spec_grammar_built: false,
            spec_fixed_shapes_gen: None,
            spec_fixed_shapes: Vec::new(),
            spec_fixed_min_gen: None,
            spec_fixed_min: Vec::new(),
            spec_fixed_min_grammar: Vec::new(),
            spec_fixed_min_grammar_built: false,
            delivery_scratch: DeliveryRefScratch::default(),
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
        self.spec_min_by_width.shrink_to_fit();
        self.spec_min_by_width_grammar.clear();
        self.spec_min_by_width_grammar.shrink_to_fit();
        self.spec_grammar_built = false;
        self.spec_fixed_shapes_gen = None;
        self.spec_fixed_shapes.clear();
        self.spec_fixed_shapes.shrink_to_fit();
        self.spec_fixed_min_gen = None;
        self.spec_fixed_min.clear();
        self.spec_fixed_min.shrink_to_fit();
        self.spec_fixed_min_grammar.clear();
        self.spec_fixed_min_grammar.shrink_to_fit();
        self.spec_fixed_min_grammar_built = false;
        self.delivery_scratch.clear_and_shrink();
    }

    /// Rebuilds the flat packed-shape descriptor cache when `(catalog_gen, decode_cost_gen)`
    /// advances. `ActionCosts::note_cost_update` bumps `decode_cost_gen` on each changed
    /// measured speculative/decode duration, so rebuilds amortize across all delivery-reference
    /// calls within a wave and between cost updates.
    fn ensure_spec_fixed_shapes(&mut self, scheduler: &RequestScheduler) {
        let gen_key = (scheduler.catalog_gen, scheduler.costs.decode_cost_gen());
        if self.spec_fixed_shapes_gen == Some(gen_key) {
            return;
        }
        self.spec_fixed_shapes_gen = Some(gen_key);
        self.spec_fixed_shapes.clear();
        for shape in scheduler.costs.packed_round_shapes() {
            if shape.nanos == 0 {
                continue;
            }
            let max_tokens = shape.width.min(shape.drafts.saturating_add(1));
            let grammar_width = scheduler.packed_grammar_width_for_shape(
                shape.batch,
                shape.drafts,
                shape.width,
                shape.tokens,
            );
            let grammar_proposal = max_tokens.min(grammar_width.max(1));
            self.spec_fixed_shapes.push(CachedPackedShape {
                batch: shape.batch,
                drafts: shape.drafts,
                tokens: shape.tokens,
                nanos: shape.nanos,
                max_tokens,
                grammar_proposal,
            });
        }
    }

    fn insert_pruned_fixed_min(
        table: &mut Vec<FixedSpecMinEntry>,
        tok_cap: usize,
        valid_max_base_cap: usize,
        nanos: u64,
    ) {
        // Skip if an existing entry for the same `tok_cap` has >= cap and <= nanos.
        for existing in table.iter_mut() {
            if existing.tok_cap != tok_cap {
                continue;
            }
            if existing.valid_max_base_cap == valid_max_base_cap {
                existing.nanos = existing.nanos.min(nanos);
                return;
            }
            if existing.valid_max_base_cap >= valid_max_base_cap && existing.nanos <= nanos {
                return;
            }
        }
        // Remove any existing entries strictly dominated by the new entry.
        table.retain(|e| {
            !(e.tok_cap == tok_cap
                && e.valid_max_base_cap <= valid_max_base_cap
                && e.nanos >= nanos)
        });
        table.push(FixedSpecMinEntry {
            tok_cap,
            valid_max_base_cap,
            nanos,
        });
    }

    fn populate_spec_fixed_min(
        table: &mut Vec<FixedSpecMinEntry>,
        scheduler: &RequestScheduler,
        grammar_constrained: bool,
    ) {
        table.clear();
        for &(batch, ref widths) in &scheduler.speculative_catalog {
            for &width in widths {
                if width == 0 {
                    continue;
                }
                let tok_cap = if grammar_constrained {
                    let batch_gw = scheduler.packed_grammar_width_for_batch_width(batch, width);
                    width.min(batch_gw.max(1))
                } else {
                    width
                };
                for shape in scheduler.costs.packed_round_shapes() {
                    if shape.nanos == 0 || shape.batch != batch || shape.width != width {
                        continue;
                    }
                    let max_tokens = shape.width.min(shape.drafts.saturating_add(1));
                    let proposal = if grammar_constrained {
                        let shape_gw = scheduler.packed_grammar_width_for_shape(
                            shape.batch,
                            shape.drafts,
                            shape.width,
                            shape.tokens,
                        );
                        max_tokens.min(shape_gw.max(1))
                    } else {
                        max_tokens
                    };
                    let valid_max_base_cap = if proposal <= shape.tokens {
                        usize::MAX
                    } else {
                        shape.tokens
                    };
                    Self::insert_pruned_fixed_min(table, tok_cap, valid_max_base_cap, shape.nanos);
                }
            }
        }
    }

    /// Rebuilds the dominance-pruned unconstrained fixed-width decode table when
    /// `(catalog_gen, decode_cost_gen)` advances. Because `ActionCosts::note_cost_update`
    /// bumps `decode_cost_gen` on each changed measured speculative/decode duration, table
    /// construction amortizes across all cache misses within a wave or between cost updates.
    fn ensure_spec_fixed_min(&mut self, scheduler: &RequestScheduler) {
        let gen_key = (scheduler.catalog_gen, scheduler.costs.decode_cost_gen());
        if self.spec_fixed_min_gen == Some(gen_key) {
            return;
        }
        self.spec_fixed_min_gen = Some(gen_key);
        self.spec_fixed_min_grammar.clear();
        self.spec_fixed_min_grammar_built = false;
        Self::populate_spec_fixed_min(&mut self.spec_fixed_min, scheduler, false);
    }

    /// Lazily builds the grammar-constrained counterpart to `spec_fixed_min` for the current
    /// `(catalog_gen, decode_cost_gen)` generation.
    fn ensure_spec_fixed_min_grammar(&mut self, scheduler: &RequestScheduler) {
        self.ensure_spec_fixed_min(scheduler);
        if self.spec_fixed_min_grammar_built {
            return;
        }
        self.spec_fixed_min_grammar_built = true;
        Self::populate_spec_fixed_min(&mut self.spec_fixed_min_grammar, scheduler, true);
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

/// Precomputed per-pass lookup state shared across slots in [`RequestScheduler::service_participants_into`].
struct ServiceRatesContext {
    catalog_gen: u64,
    decode_cost_gen: u64,
    prefill_cost_gen: u64,
    snapshot_cost_gen: u64,
    adaptive_verification_alpha_bits: u64,
    checkpoint_extra_work_fraction_bits: u64,
    vmm_pressure_key: Option<VmmPressureKey>,
    forecast_gen: u64,
    has_age_priced: Option<bool>,
}

impl ServiceRatesContext {
    fn new(scheduler: &RequestScheduler) -> Self {
        let gpu_confidence = scheduler.gpu_confidence();
        Self {
            catalog_gen: scheduler.catalog_gen,
            decode_cost_gen: scheduler.costs.decode_cost_gen(),
            prefill_cost_gen: scheduler.costs.prefill_cost_gen(),
            snapshot_cost_gen: scheduler.costs.snapshot_cost_gen(),
            adaptive_verification_alpha_bits: scheduler
                .policy
                .adaptive_verification_alpha
                .to_bits(),
            checkpoint_extra_work_fraction_bits: scheduler
                .policy
                .checkpoint_extra_work_fraction
                .to_bits(),
            vmm_pressure_key: None,
            forecast_gen: if gpu_confidence {
                scheduler.forecasts.generation()
            } else {
                0
            },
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

    #[inline]
    fn key_for(&mut self, scheduler: &RequestScheduler, request: &LiveRequest) -> ServiceRateKey {
        if policy::terminal_cleanup(request) {
            ServiceRateKey::TerminalCleanup {
                handle: request.handle,
                catalog_gen: self.catalog_gen,
                snapshot_cost_gen: self.snapshot_cost_gen,
            }
        } else if request.consumed_tokens < request.prompt_tokens as u64 {
            ServiceRateKey::Prefill {
                handle: request.handle,
                epoch: request.epoch,
                catalog_gen: self.catalog_gen,
                prefill_cost_gen: self.prefill_cost_gen,
                checkpoint_extra_work_fraction_bits: self.checkpoint_extra_work_fraction_bits,
                vmm_pressure_key: self.vmm_pressure_key(scheduler),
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
                decode_cost_gen: self.decode_cost_gen,
                adaptive_verification_alpha_bits: self.adaptive_verification_alpha_bits,
                consumed_tokens: request.consumed_tokens,
                scheduled_consumed: request.scheduled_consumed,
                generated_tokens: request.generated_tokens,
                max_new_tokens: request.max_new_tokens,
                grammar_constrained: request.grammar_constrained,
                acceptance_rounds: request.acceptance.rounds(),
                forecast_gen: self.forecast_gen,
            }
        }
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

/// Per-family input parameters for [`RequestScheduler::apply_fixed_width_speculative_delivery_references`].
struct FixedSpecDeliveryInput<'a> {
    mask: LaneMask,
    rates: &'a [Option<f64>],
    uniform_best: (f64, f64),
    count: f64,
    base_excluded: f64,
    base_share: f64,
}

impl RequestScheduler {
    #[cfg(test)]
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
        let mut references = vec![None; rates.len()];
        let batch_ms = self.fill_delivery_references_and_decode_batch(rates, &mut references);
        (references, batch_ms)
    }

    /// Fixed-width speculative per-slot best-cost scan used when
    /// `self.speculative_fixed_width.is_some()`. Uses cached packed shape descriptors,
    /// an O(1)-per-shape uniform fast path, a bounded `0..=64` counting histogram on
    /// heterogeneous waves (with automatic sorted fallback above 64), and recycled
    /// scratch buffers inside `ServiceRateCache`.
    #[inline(never)]
    fn apply_fixed_width_speculative_delivery_references(
        &self,
        input: FixedSpecDeliveryInput<'_>,
        best_decode: &mut (f64, f64, u64),
        references: &mut [Option<DeliveryReference>],
    ) {
        let FixedSpecDeliveryInput {
            mask,
            rates,
            mut uniform_best,
            count,
            base_excluded,
            base_share,
        } = input;
        let streams = mask.count_ones() as usize;
        let lanes = self.slots.len();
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
            if nanos == 0 || served == 0 {
                return;
            }
            let served = served as f64;
            let cost = nanos as f64 / 1e6 / served;
            if cost < best_decode.0 || (cost == best_decode.0 && served > best_decode.1) {
                *best_decode = (cost, served, nanos);
            }
        };

        let mut has_per_slot_best = false;
        {
            let mut cache_guard = self.service_rate_cache.borrow_mut();
            cache_guard.ensure_spec_fixed_shapes(self);
            let ServiceRateCache {
                ref spec_fixed_shapes,
                ref mut delivery_scratch,
                ..
            } = *cache_guard;

            // Pre-extract per-lane remaining budget once instead of calling
            // `speculative_tokens_with_grammar` O(shapes * streams) times.
            delivery_scratch.lanes.clear();
            let mut grammar_count = 0usize;
            let mut min_unconstrained_cap = usize::MAX;
            let mut max_unconstrained_cap = 0usize;
            let mut min_grammar_cap = usize::MAX;
            let mut max_grammar_cap = 0usize;
            for slot in policy::bits(mask) {
                let req = self.slots[slot].request.as_ref().unwrap();
                let context = self.limits.max_sequence_tokens - req.scheduled_consumed as usize;
                let output = ((req.max_new_tokens - req.generated_tokens) as usize)
                    .saturating_sub(self.pending_ceiling(req));
                let base_cap = context.min(output);
                let gram = req.grammar_constrained;
                if gram {
                    grammar_count += 1;
                    min_grammar_cap = min_grammar_cap.min(base_cap);
                    max_grammar_cap = max_grammar_cap.max(base_cap);
                } else {
                    min_unconstrained_cap = min_unconstrained_cap.min(base_cap);
                    max_unconstrained_cap = max_unconstrained_cap.max(base_cap);
                }
                delivery_scratch.lanes.push((slot, base_cap, gram));
            }

            for &shape in spec_fixed_shapes {
                let ns = shape.nanos;
                // Determine if every lane in `mask` produces the exact same
                // speculative token length for this shape.
                let uniform_len = if grammar_count == 0 {
                    if min_unconstrained_cap >= shape.max_tokens {
                        Some(shape.max_tokens)
                    } else if min_unconstrained_cap == max_unconstrained_cap {
                        Some(min_unconstrained_cap)
                    } else {
                        None
                    }
                } else if grammar_count == streams {
                    if min_grammar_cap >= shape.grammar_proposal {
                        Some(shape.grammar_proposal)
                    } else if min_grammar_cap == max_grammar_cap {
                        Some(min_grammar_cap)
                    } else {
                        None
                    }
                } else if shape.grammar_proposal == shape.max_tokens {
                    let min_all = min_unconstrained_cap.min(min_grammar_cap);
                    let max_all = max_unconstrained_cap.max(max_grammar_cap);
                    if min_all >= shape.max_tokens {
                        Some(shape.max_tokens)
                    } else if min_all == max_all {
                        Some(min_all)
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(u_len) = uniform_len
                    && shape.batch >= 1
                {
                    if shape.drafts + 1 >= u_len && shape.tokens >= u_len {
                        let served = if streams.saturating_mul(u_len) <= shape.tokens {
                            shape.batch.min(streams)
                        } else {
                            shape.batch.min(shape.tokens / u_len).min(streams)
                        };
                        consider_decode(ns, served);
                        update_best(&mut uniform_best, ns, served);
                    }
                    continue;
                }

                // Heterogeneous path: scan pre-extracted lane tuples once.
                let use_hist = shape.max_tokens <= DELIVERY_HIST_MAX_TOKENS;
                if use_hist {
                    delivery_scratch.hist[..=shape.max_tokens].fill(0);
                    delivery_scratch.served_by_len[..=shape.max_tokens].fill(0);
                } else {
                    delivery_scratch.sorted_lengths.clear();
                }
                delivery_scratch.eligible.clear();
                let mut total_tokens = 0usize;
                for &(slot, base_cap, gram) in &delivery_scratch.lanes {
                    let length = if gram {
                        base_cap.min(shape.grammar_proposal)
                    } else {
                        base_cap.min(shape.max_tokens)
                    };
                    if shape.drafts + 1 >= length && shape.tokens >= length {
                        delivery_scratch.eligible.push((slot, length));
                        if use_hist {
                            delivery_scratch.hist[length] += 1;
                        } else {
                            delivery_scratch.sorted_lengths.push(length);
                        }
                        total_tokens += length;
                    }
                }
                let n = delivery_scratch.eligible.len();
                if n == 0 {
                    continue;
                }
                if total_tokens <= shape.tokens {
                    let served = shape.batch.min(n);
                    consider_decode(ns, served);
                    if n == streams {
                        update_best(&mut uniform_best, ns, served);
                    } else {
                        if !has_per_slot_best {
                            delivery_scratch.best.clear();
                            delivery_scratch.best.resize(lanes, (f64::INFINITY, 0.0f64));
                            has_per_slot_best = true;
                        }
                        for &(slot, _) in &delivery_scratch.eligible {
                            update_best(&mut delivery_scratch.best[slot], ns, served);
                        }
                    }
                } else if use_hist {
                    if !has_per_slot_best {
                        delivery_scratch.best.clear();
                        delivery_scratch.best.resize(lanes, (f64::INFINITY, 0.0f64));
                        has_per_slot_best = true;
                    }
                    let max_t = shape.max_tokens;
                    delivery_scratch.prefix.clear();
                    delivery_scratch.prefix.push(0);
                    let (mut max_served, mut used, mut cutoff_len) = (0usize, 0usize, 0usize);
                    'hist: for (len, &cnt) in delivery_scratch.hist[..=max_t].iter().enumerate() {
                        if cnt == 0 {
                            continue;
                        }
                        for _ in 0..cnt {
                            if max_served < shape.batch && used + len <= shape.tokens {
                                used += len;
                                max_served += 1;
                                cutoff_len = len;
                                delivery_scratch.prefix.push(used);
                            } else {
                                break 'hist;
                            }
                        }
                    }
                    consider_decode(ns, max_served);
                    let prefix = &delivery_scratch.prefix;
                    for (len, &cnt) in delivery_scratch.hist[..=max_t].iter().enumerate() {
                        if cnt == 0 {
                            continue;
                        }
                        delivery_scratch.served_by_len[len] = if shape.batch <= 1 || max_served == 0
                        {
                            1
                        } else if len <= cutoff_len {
                            max_served
                        } else {
                            let budget = shape.tokens - len;
                            let limit = (max_served - 1).min(shape.batch - 1);
                            let k = prefix[..=limit].partition_point(|&p| p <= budget) - 1;
                            1 + k
                        };
                    }
                    for &(slot, lane_len) in &delivery_scratch.eligible {
                        debug_assert!(delivery_scratch.hist[lane_len] != 0);
                        let served = delivery_scratch.served_by_len[lane_len];
                        update_best(&mut delivery_scratch.best[slot], ns, served);
                    }
                } else {
                    if !has_per_slot_best {
                        delivery_scratch.best.clear();
                        delivery_scratch.best.resize(lanes, (f64::INFINITY, 0.0f64));
                        has_per_slot_best = true;
                    }
                    let lengths = &mut delivery_scratch.sorted_lengths;
                    lengths.sort_unstable();
                    delivery_scratch.prefix.clear();
                    delivery_scratch.prefix.push(0);
                    let (mut max_served, mut used) = (0usize, 0usize);
                    for &length in lengths.iter() {
                        if max_served < shape.batch && used + length <= shape.tokens {
                            used += length;
                            max_served += 1;
                            delivery_scratch.prefix.push(used);
                        } else {
                            break;
                        }
                    }
                    consider_decode(ns, max_served);
                    for &(slot, lane_len) in &delivery_scratch.eligible {
                        let served = fixed_width_served_for_lane(
                            lengths,
                            &delivery_scratch.prefix,
                            max_served,
                            shape.batch,
                            shape.tokens,
                            lane_len,
                        );
                        update_best(&mut delivery_scratch.best[slot], ns, served);
                    }
                }
            }
        }

        if has_per_slot_best {
            let cache_guard = self.service_rate_cache.borrow();
            let best = &cache_guard.delivery_scratch.best;
            for slot in policy::bits(mask) {
                let mut entry = best[slot];
                if uniform_best.0 < entry.0
                    || (uniform_best.0 == entry.0 && uniform_best.1 > entry.1)
                {
                    entry = uniform_best;
                }
                let (per_delivery_ms, served) = entry;
                references[slot] = if per_delivery_ms.is_finite() {
                    Some(DeliveryReference {
                        excluded_wait_ms: (count - served).max(0.0) * per_delivery_ms,
                        served_share: (served / count).min(1.0),
                    })
                } else {
                    let r = rates[slot].unwrap();
                    Some(DeliveryReference {
                        excluded_wait_ms: base_excluded / r,
                        served_share: base_share,
                    })
                };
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
        } else {
            for slot in policy::bits(mask) {
                let r = rates[slot].unwrap();
                references[slot] = Some(DeliveryReference {
                    excluded_wait_ms: base_excluded / r,
                    served_share: base_share,
                });
            }
        }
    }

    /// Populates `references` (must be pre-filled with `None` and match `rates.len()`) in a
    /// single pass over `rates`/`self.slots` and returns the incumbent decode cohort's fastest
    /// round work-time `b_served * T_dec` in stream-ms (`0.0` when no measured decoder is active).
    ///
    /// Computes fallback `(count - 1.0) / r` divisions only for slots not covered by a measured
    /// family reference, avoiding redundant per-slot floating-point divisions and double writes.
    pub(super) fn fill_delivery_references_and_decode_batch(
        &self,
        rates: &[Option<f64>],
        references: &mut [Option<DeliveryReference>],
    ) -> f64 {
        assert_eq!(rates.len(), references.len());
        debug_assert!(references.iter().all(Option::is_none));
        let lanes = self.slots.len();
        let has_spec = !self.speculative_widths.is_empty();
        let mut count_usize = 0usize;
        let mut unclassified_mask = LaneMask::EMPTY;
        let mut has_high_unclassified = false;
        let mut family_masks = [LaneMask::EMPTY; 4];
        for (slot, &rate) in rates.iter().enumerate() {
            if rate.is_some() {
                count_usize += 1;
                let family_idx = if slot < lanes
                    && let Some(request) = self.slots[slot].request.as_ref()
                {
                    match request.phase {
                        RequestPhase::Decode if !has_spec => Some(0),
                        RequestPhase::Decode => Some(1),
                        RequestPhase::Resume => Some(2),
                        RequestPhase::Snapshot if policy::terminal_cleanup(request) => Some(3),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(idx) = family_idx {
                    family_masks[idx].insert(slot);
                } else if slot < REQUEST_LANES {
                    unclassified_mask.insert(slot);
                } else {
                    has_high_unclassified = true;
                }
            }
        }
        if count_usize == 0 {
            return 0.0;
        }
        let count = count_usize as f64;
        let base_excluded = (count - 1.0).max(0.0);
        let base_share = (1.0 / count).min(1.0);
        for slot in policy::bits(unclassified_mask) {
            let r = rates[slot].unwrap();
            references[slot] = Some(DeliveryReference {
                excluded_wait_ms: base_excluded / r,
                served_share: base_share,
            });
        }
        if has_high_unclassified {
            for (slot, &rate) in rates.iter().enumerate().skip(REQUEST_LANES) {
                if let Some(r) = rate {
                    references[slot] = Some(DeliveryReference {
                        excluded_wait_ms: base_excluded / r,
                        served_share: base_share,
                    });
                }
            }
        }
        let mut best_decode = (f64::INFINITY, 0.0f64, 0u64);
        const FAMILIES: [GraphKind; 4] = [
            GraphKind::Decode,
            GraphKind::Speculative,
            GraphKind::Resume,
            GraphKind::Snapshot,
        ];
        for (fam_idx, kind) in FAMILIES.into_iter().enumerate() {
            let mask = family_masks[fam_idx];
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
            if matches!(kind, GraphKind::Speculative) && self.speculative_fixed_width.is_some() {
                self.apply_fixed_width_speculative_delivery_references(
                    FixedSpecDeliveryInput {
                        mask,
                        rates,
                        uniform_best,
                        count,
                        base_excluded,
                        base_share,
                    },
                    &mut best_decode,
                    references,
                );
                continue;
            }
            if matches!(kind, GraphKind::Speculative) {
                for &(batch, ref widths) in &self.speculative_catalog {
                    let served = batch.min(streams);
                    for &width in widths {
                        if let Some(ns) = self.costs.packed_round_duration(batch, width) {
                            update_best(&mut uniform_best, ns, served);
                            consider_decode(ns, served);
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
            if uniform_best.0.is_finite() {
                let (per_delivery_ms, served) = uniform_best;
                let reference = Some(DeliveryReference {
                    excluded_wait_ms: (count - served).max(0.0) * per_delivery_ms,
                    served_share: (served / count).min(1.0),
                });
                for slot in policy::bits(mask) {
                    references[slot] = reference;
                }
            } else {
                for slot in policy::bits(mask) {
                    let r = rates[slot].unwrap();
                    references[slot] = Some(DeliveryReference {
                        excluded_wait_ms: base_excluded / r,
                        served_share: base_share,
                    });
                }
            }
        }
        if best_decode.0.is_finite() {
            best_decode.1 * (best_decode.2 as f64 / 1e6)
        } else {
            0.0
        }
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

    #[cfg(test)]
    fn service_rates_with_context(
        &self,
        request: &LiveRequest,
        ctx: &mut ServiceRatesContext,
    ) -> (Option<f64>, Option<f64>) {
        let key = ctx.key_for(self, request);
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
                let context = self.limits.max_sequence_tokens - request.scheduled_consumed as usize;
                let output = ((request.max_new_tokens - request.generated_tokens) as usize)
                    .saturating_sub(self.pending_ceiling(request));
                let base_cap = context.min(output);
                if base_cap > 0 {
                    {
                        let mut cache_mut = self.service_rate_cache.borrow_mut();
                        if request.grammar_constrained {
                            cache_mut.ensure_spec_fixed_min_grammar(self);
                        } else {
                            cache_mut.ensure_spec_fixed_min(self);
                        }
                    }
                    let cache = self.service_rate_cache.borrow();
                    let table = if request.grammar_constrained {
                        &cache.spec_fixed_min_grammar
                    } else {
                        &cache.spec_fixed_min
                    };
                    for &entry in table {
                        if base_cap > entry.valid_max_base_cap {
                            continue;
                        }
                        let tokens = base_cap.min(entry.tok_cap);
                        if tokens > 0 {
                            let curve_ref = curve
                                .get_or_insert_with(|| self.powered_curve_stack(request, false));
                            let expected =
                                super::rounds::forecast_tokens(curve_ref.as_slice(), tokens);
                            let per_ms = 1e6 / entry.nanos as f64;
                            token_rate = token_rate.max(expected * per_ms);
                            delivery_rate = delivery_rate.max(per_ms);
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
        if self.submissions.is_empty() {
            return service;
        }
        let slot = request.handle.slot as usize;
        if service.tokens.is_none() && service.deliveries.is_none() {
            #[cfg(debug_assertions)]
            for submission in self.submissions.values() {
                if submission.participants[slot].is_some_and(|p| p.handle == request.handle)
                    && submission.estimated_duration_ns > 0
                {
                    debug_assert_eq!(
                        submission.lane_mask.contains(slot),
                        submission.lanes.iter().any(|l| l.request == request.handle)
                    );
                }
            }
            return service;
        }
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

    /// Cold path for [`RequestScheduler::service_participants_into`]: computes batch-feasible
    /// delivery references and initializes `service.deliveries` for newly delivery-eligible slots.
    /// Kept out-of-line so steady-state steps never reserve stack buffers for `delivery_rates` or
    /// `references`.
    #[inline(never)]
    fn init_service_deliveries(
        &mut self,
        active_mask: LaneMask,
        participants: &[Option<ServiceParticipant>],
    ) {
        let lanes = self.slots.len();
        let mut delivery_rates = [None; REQUEST_LANES];
        for slot in policy::bits(active_mask) {
            delivery_rates[slot] = participants[slot].and_then(|p| p.delivery_rate);
        }
        let mut references = [None; REQUEST_LANES];
        self.fill_delivery_references_and_decode_batch(
            &delivery_rates[..lanes],
            &mut references[..lanes],
        );
        for slot in policy::bits(active_mask) {
            if let Some(reference) = references[slot] {
                let participant = participants[slot].unwrap();
                debug_assert_eq!(participant.handle.slot as usize, slot);
                let request = self.slots[slot].request.as_mut().unwrap();
                request
                    .accounting
                    .service
                    .deliveries
                    .get_or_insert_with(|| ServicePrice::initial(reference.served_share));
            }
        }
    }

    /// Populates `participants` with all active non-inbound/non-finishing slots and updates
    /// initial service prices, skipping `delivery_references` completely when every
    /// delivery-eligible participant already has `service.deliveries` initialized.
    pub(super) fn service_participants_into(
        &mut self,
        participants: &mut Vec<Option<ServiceParticipant>>,
    ) -> LaneMask {
        let lanes = self.slots.len();
        if participants.len() != lanes {
            participants.clear();
            participants.resize(lanes, None);
        }
        debug_assert!(participants.iter().all(Option::is_none));
        let mut active_mask = LaneMask::EMPTY;
        let mut miss_mask = LaneMask::EMPTY;
        let mut count = 0usize;
        let mut needs_delivery_init = false;
        let mut ctx = ServiceRatesContext::new(self);
        {
            let cache = self.service_rate_cache.borrow();
            for (slot, entry) in self.slots.iter().enumerate() {
                let Some(request) = entry
                    .request
                    .as_ref()
                    .filter(|r| !matches!(r.phase, RequestPhase::Inbound | RequestPhase::Finishing))
                else {
                    continue;
                };
                debug_assert_eq!(request.handle.slot as usize, slot);
                count += 1;
                active_mask.insert(slot);
                let key = ctx.key_for(self, request);
                if let Some((token_rate, delivery_rate)) =
                    cache.get(slot, &key, &mut || ctx.has_age_priced(self))
                {
                    if delivery_rate.is_some() && request.accounting.service.deliveries.is_none() {
                        needs_delivery_init = true;
                    }
                    participants[slot] = Some(ServiceParticipant {
                        handle: request.handle,
                        token_rate,
                        delivery_rate,
                    });
                } else {
                    miss_mask.insert(slot);
                }
            }
        }
        if !miss_mask.is_empty() {
            let mut dummy_age = || false;
            for slot in policy::bits(miss_mask) {
                let request = self.slots[slot].request.as_ref().unwrap();
                let key = ctx.key_for(self, request);
                let ((token_rate, delivery_rate), age_priced_used) =
                    self.compute_service_rates(request, Some(&mut ctx), &mut dummy_age);
                self.service_rate_cache.borrow_mut().insert(
                    slot,
                    CachedServiceRate {
                        key,
                        age_priced_used,
                        rates: (token_rate, delivery_rate),
                    },
                );
                if delivery_rate.is_some() && request.accounting.service.deliveries.is_none() {
                    needs_delivery_init = true;
                }
                participants[slot] = Some(ServiceParticipant {
                    handle: request.handle,
                    token_rate,
                    delivery_rate,
                });
            }
        }
        if count == 0 {
            return LaneMask::EMPTY;
        }
        if needs_delivery_init {
            self.init_service_deliveries(active_mask, participants);
        }
        for slot in policy::bits(active_mask) {
            let participant = participants[slot].unwrap();
            debug_assert_eq!(participant.handle.slot as usize, slot);
            let request = self.slots[slot].request.as_mut().unwrap();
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
        }
        active_mask
    }

    pub(super) fn observe_service(
        &mut self,
        fence: Fence,
        participants: &[Option<ServiceParticipant>],
        participants_mask: LaneMask,
        useful_tokens: &[u64],
        timing: ExecutionTiming,
    ) {
        let prev_pending = self.pending_delivery_mask;
        self.pending_delivery_mask = LaneMask::EMPTY;
        for slot in policy::bits(prev_pending) {
            if let Some(request) = self.slots[slot].request.as_mut() {
                request.accounting.service.pending_delivery = None;
            }
        }
        debug_assert!(self.slots.iter().all(|s| {
            s.request
                .as_ref()
                .is_none_or(|r| r.accounting.service.pending_delivery.is_none())
        }));
        let Some(ns) = cost::observed_duration_ns(timing) else {
            return;
        };
        let duration_ms = ns as f64 / 1e6;
        let adaptation_ms = self.policy.adaptation_ms;
        for slot in policy::bits(participants_mask) {
            let Some(participant) = participants[slot] else {
                continue;
            };
            let target_slot = participant.handle.slot as usize;
            let Some(request) = self.slots[target_slot]
                .request
                .as_mut()
                .filter(|r| r.handle == participant.handle)
            else {
                continue;
            };
            let output = request.accounting.pending_publication_fence == Some(fence)
                && useful_tokens[target_slot] > 0;
            let service = &mut request.accounting.service;
            if let (Some(price), Some(rate)) = (&mut service.tokens, participant.token_rate) {
                price.observe(
                    duration_ms,
                    useful_tokens[target_slot] as f64,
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
                    self.pending_delivery_mask.insert(target_slot);
                }
                price.observe(duration_ms, 0.0, 1.0, adaptation_ms);
            } else if output && service.deliveries.is_none() {
                service.pending_delivery = Some(DeliveryObservation {
                    fence,
                    before: ServicePrice::initial(1.0),
                    duration_ms,
                });
                self.pending_delivery_mask.insert(target_slot);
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

    /// Verbatim pre-optimization 4-pass reference oracle for `delivery_references_and_decode_batch`.
    fn legacy_delivery_references_and_decode_batch(
        scheduler: &RequestScheduler,
        rates: &[Option<f64>],
    ) -> (Vec<Option<DeliveryReference>>, f64) {
        let lanes = scheduler.slots.len();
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
            RequestPhase::Decode if scheduler.speculative_widths.is_empty() => {
                Some(GraphKind::Decode)
            }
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
            let mask: LaneMask = scheduler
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
                if scheduler.speculative_fixed_width.is_some() {
                    let mut best = vec![(f64::INFINITY, 0.0f64); lanes];
                    let mut eligible_lanes = vec![(0usize, 0usize); streams];
                    let mut sorted_lengths = vec![0usize; streams];
                    let mut prefix = Vec::with_capacity(streams + 1);
                    for shape in scheduler.costs.packed_round_shapes() {
                        if shape.nanos == 0 {
                            continue;
                        }
                        let ns = shape.nanos;
                        let grammar_width = scheduler.packed_grammar_width_for_shape(
                            shape.batch,
                            shape.drafts,
                            shape.width,
                            shape.tokens,
                        );
                        let max_tokens = shape.width.min(shape.drafts.saturating_add(1));
                        let mut n = 0usize;
                        let mut total_tokens = 0usize;
                        for slot in policy::bits(mask) {
                            let length = scheduler.speculative_tokens_with_grammar(
                                scheduler.slots[slot].request.as_ref().unwrap(),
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
                    for &(batch, ref widths) in &scheduler.speculative_catalog {
                        let served = batch.min(streams);
                        for &width in widths {
                            if let Some(ns) = scheduler.costs.packed_round_duration(batch, width) {
                                update_best(&mut uniform_best, ns, served);
                                consider_decode(ns, served);
                            }
                        }
                    }
                }
            } else {
                for &batch in scheduler.costs.batches(kind) {
                    if let Some(ns) = scheduler.costs.duration(kind, batch, 1) {
                        let served = batch.min(streams);
                        update_best(&mut uniform_best, ns, served);
                        consider_decode(ns, served);
                    }
                }
            }
            if matches!(kind, GraphKind::Decode | GraphKind::Speculative) {
                for &(batch, width, prefill) in &scheduler.mixed_catalog {
                    if let Some(ns) = scheduler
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

    fn build_high_concurrency_service_scheduler(
        slots: usize,
        active: usize,
        fixed_width: bool,
    ) -> (RequestScheduler, Vec<RequestHandle>, Vec<Option<f64>>) {
        use crate::execution::{GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode};
        let spec_shapes: Vec<(usize, usize, usize, usize, usize)> = [
            (64usize, 5usize, 6usize, 384usize, 3usize),
            (128, 5, 6, 512, 3),
            (256, 5, 6, 768, 2),
            (512, 5, 6, 1536, 2),
        ]
        .into_iter()
        .filter(|&(b, _, _, _, _)| b <= slots)
        .collect();
        let caps = SchedulerCapabilities {
            completion_token_capacity: 6,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: spec_shapes
                .iter()
                .map(|&(b, d, w, p, _)| (b, d, w, p, PrefixAllocation::Gpu))
                .collect(),
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut s = RequestScheduler::new(
            [41; 32],
            SchedulerLimits {
                max_active: slots,
                request_slots: slots,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 1024,
                pages: (slots * 16).max(4096) as u32,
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
        let mut graphs = vec![
            make_g("init", GraphKind::Init, 1, 0, 1, 0, 0),
            make_g("pref512", GraphKind::Prefill, 1, 0, 512, 0, 0),
            make_g("pref1024", GraphKind::Prefill, 1, 0, 1024, 0, 0),
            make_g("tpref512", GraphKind::TerminalPrefill, 1, 0, 512, 0, 0),
            make_g("resume", GraphKind::Resume, 32, 0, 1, 0, 0),
            make_g("decode64", GraphKind::Decode, 64, 0, 1, 0, 0),
            make_g("mixed", GraphKind::Mixed, 32, 0, 6, 0, 512),
            make_g("snap", GraphKind::Snapshot, 1, 0, 1, 0, 0),
        ];
        for &(b, d, w, p, _) in &spec_shapes {
            graphs.push(make_g(&format!("spec{b}"), GraphKind::Speculative, b, d, w, p, 0));
        }
        s.graph_durations(&graphs).unwrap();
        s.prefill_graphs(&[512, 1024]).unwrap();
        s.terminal_prefill_graphs(&[512]).unwrap();
        s.enable_speculation(&[1, 6]).unwrap();
        let spec_pairs: Vec<(usize, usize)> = spec_shapes.iter().map(|&(b, _, w, _, _)| (b, w)).collect();
        s.speculative_graphs(&spec_pairs).unwrap();
        if fixed_width {
            s.fixed_speculative_width(Some(6)).unwrap();
        }
        s.mixed_graphs(&[(32, 6, 512)]).unwrap();
        s.set_packed_grammar_shapes(&spec_shapes).unwrap();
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
        s.costs
            .set_measured(&step_of(GraphKind::Resume, 32, 0, 1, 0, 0), 600_000);
        s.costs
            .set_measured(&step_of(GraphKind::Decode, 64, 0, 1, 0, 0), 1_200_000);
        for &(b, d, w, p, _) in &spec_shapes {
            let ns = match b {
                64 => 4_000_000,
                128 => 5_800_000,
                256 => 8_500_000,
                _ => 15_500_000,
            };
            s.costs
                .set_measured(&step_of(GraphKind::Speculative, b, d, w, p, 0), ns);
        }
        s.costs
            .set_measured(&step_of(GraphKind::Mixed, 32, 0, 6, 0, 512), 5_000_000);
        s.costs
            .set_measured(&step_of(GraphKind::Snapshot, 1, 0, 1, 0, 0), 350_000);

        let mut handles = Vec::with_capacity(active);
        let mut rates = vec![None; slots];
        for i in 0..active {
            let max_new = match i % 5 {
                0 => 64,
                1 => 4,
                2 => 3,
                3 => 2,
                _ => 128,
            };
            let h = s.admit(super::super::tests::spec(64, max_new)).unwrap();
            handles.push(h);
            let slot = h.slot as usize;
            let r = s.request_mut(h).unwrap();
            match i % 16 {
                14 => {
                    r.phase = RequestPhase::Resume;
                    r.consumed_tokens = 64;
                    r.scheduled_consumed = 64;
                    r.generated_tokens = 0;
                    rates[slot] = Some(1.5);
                }
                15 => {
                    r.phase = RequestPhase::Snapshot;
                    r.consumed_tokens = 66;
                    r.scheduled_consumed = 66;
                    r.generated_tokens = 2;
                    r.boundary_capture = None;
                    rates[slot] = Some(2.8);
                }
                13 => {
                    r.phase = RequestPhase::Prefill;
                    r.consumed_tokens = 0;
                    r.scheduled_consumed = 0;
                    rates[slot] = None;
                }
                _ => {
                    r.phase = RequestPhase::Decode;
                    r.consumed_tokens = 65;
                    r.scheduled_consumed = 65;
                    r.generated_tokens = 1;
                    r.grammar_constrained = i % 3 == 0;
                    rates[slot] = Some(0.25 + (i % 7) as f64 * 0.05);
                }
            }
        }
        (s, handles, rates)
    }

    #[test]
    fn delivery_references_single_pass_matches_legacy_oracle_across_regimes() {
        for &(slots, active, fixed) in &[
            (64, 0, false),
            (64, 16, false),
            (64, 16, true),
            (256, 256, false),
            (256, 256, true),
            (512, 256, false),
            (512, 512, false),
            (512, 512, true),
        ] {
            let (s, _, rates) = build_high_concurrency_service_scheduler(slots, active, fixed);
            let (exp_refs, exp_batch_ms) = legacy_delivery_references_and_decode_batch(&s, &rates);
            let (got_refs, got_batch_ms) = s.delivery_references_and_decode_batch(&rates);
            assert_eq!(
                got_batch_ms.to_bits(),
                exp_batch_ms.to_bits(),
                "batch_ms mismatch for slots={slots} active={active} fixed={fixed}"
            );
            assert_eq!(got_refs.len(), exp_refs.len());
            for (slot, (got, exp)) in got_refs.iter().zip(exp_refs.iter()).enumerate() {
                match (got, exp) {
                    (Some(g), Some(e)) => {
                        assert_eq!(
                            g.excluded_wait_ms.to_bits(),
                            e.excluded_wait_ms.to_bits(),
                            "excluded_wait_ms mismatch at slot={slot} slots={slots} active={active} fixed={fixed}"
                        );
                        assert_eq!(
                            g.served_share.to_bits(),
                            e.served_share.to_bits(),
                            "served_share mismatch at slot={slot} slots={slots} active={active} fixed={fixed}"
                        );
                    }
                    (None, None) => {}
                    _ => panic!(
                        "presence mismatch at slot={slot} slots={slots} active={active} fixed={fixed}: got={got:?} exp={exp:?}"
                    ),
                }
            }
        }
    }

    #[test]
    fn service_participants_into_and_observe_service_match_legacy_cold_and_warm() {
        let legacy_step = |sched: &mut RequestScheduler,
                           fence: Fence,
                           useful: &[u64],
                           timing: ExecutionTiming|
         -> Vec<Option<ServiceParticipant>> {
            let mut participants = vec![None; sched.slots.len()];
            let mut count = 0usize;
            let mut ctx = ServiceRatesContext::new(sched);
            for (slot, entry) in sched.slots.iter().enumerate() {
                let Some(request) = entry
                    .request
                    .as_ref()
                    .filter(|r| !matches!(r.phase, RequestPhase::Inbound | RequestPhase::Finishing))
                else {
                    continue;
                };
                debug_assert_eq!(request.handle.slot as usize, slot);
                count += 1;
                let (token_rate, delivery_rate) = sched.service_rates_with_context(request, &mut ctx);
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
            let (references, _) =
                legacy_delivery_references_and_decode_batch(sched, &delivery_rates);
            for (slot, participant) in participants
                .iter()
                .enumerate()
                .filter_map(|(s, p)| p.map(|p| (s, p)))
            {
                let request = sched.slots[participant.handle.slot as usize]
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
            for request in sched.slots.iter_mut().filter_map(|s| s.request.as_mut()) {
                request.accounting.service.pending_delivery = None;
            }
            if let Some(ns) = cost::observed_duration_ns(timing) {
                let duration_ms = ns as f64 / 1e6;
                let adaptation_ms = sched.policy.adaptation_ms;
                for participant in participants.iter().flatten() {
                    let Some(request) = sched.slots[participant.handle.slot as usize]
                        .request
                        .as_mut()
                        .filter(|r| r.handle == participant.handle)
                    else {
                        continue;
                    };
                    let output = request.accounting.pending_publication_fence == Some(fence)
                        && useful[participant.handle.slot as usize] > 0;
                    let service = &mut request.accounting.service;
                    if let (Some(price), Some(rate)) = (&mut service.tokens, participant.token_rate)
                    {
                        price.observe(
                            duration_ms,
                            useful[participant.handle.slot as usize] as f64,
                            rate,
                            adaptation_ms,
                        );
                    }
                    if let (Some(price), Some(_)) =
                        (&mut service.deliveries, participant.delivery_rate)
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
            participants
        };

        let assert_same_state = |label: &str,
                                 leg: &RequestScheduler,
                                 opt: &RequestScheduler,
                                 leg_p: &[Option<ServiceParticipant>],
                                 opt_p: &[Option<ServiceParticipant>]| {
            assert_eq!(leg_p.len(), opt_p.len(), "{label}: participants len");
            for slot in 0..leg_p.len() {
                match (leg_p[slot], opt_p[slot]) {
                    (Some(l), Some(o)) => {
                        assert_eq!(l.handle, o.handle, "{label} slot={slot} handle");
                        assert_eq!(
                            l.token_rate.map(f64::to_bits),
                            o.token_rate.map(f64::to_bits),
                            "{label} slot={slot} token_rate"
                        );
                        assert_eq!(
                            l.delivery_rate.map(f64::to_bits),
                            o.delivery_rate.map(f64::to_bits),
                            "{label} slot={slot} delivery_rate"
                        );
                    }
                    (None, None) => {}
                    _ => panic!("{label} slot={slot} participant presence mismatch"),
                }
                let lr = leg.slots[slot].request.as_ref();
                let or = opt.slots[slot].request.as_ref();
                if let (Some(l), Some(o)) = (lr, or) {
                    let ls = &l.accounting.service;
                    let os = &o.accounting.service;
                    assert_eq!(
                        ls.tokens.map(|p| p.log_price(1.0).to_bits()),
                        os.tokens.map(|p| p.log_price(1.0).to_bits()),
                        "{label} slot={slot} tokens price"
                    );
                    assert_eq!(
                        ls.deliveries.map(|p| p.log_price(1.0).to_bits()),
                        os.deliveries.map(|p| p.log_price(1.0).to_bits()),
                        "{label} slot={slot} deliveries price"
                    );
                    assert_eq!(
                        ls.prefill_rate.map(f64::to_bits),
                        os.prefill_rate.map(f64::to_bits),
                        "{label} slot={slot} prefill_rate"
                    );
                    assert_eq!(
                        ls.pending_delivery.map(|d| (
                            d.fence,
                            d.before.log_price(1.0).to_bits(),
                            d.duration_ms.to_bits()
                        )),
                        os.pending_delivery.map(|d| (
                            d.fence,
                            d.before.log_price(1.0).to_bits(),
                            d.duration_ms.to_bits()
                        )),
                        "{label} slot={slot} pending_delivery"
                    );
                    assert_eq!(
                        opt.pending_delivery_mask.contains(slot),
                        os.pending_delivery.is_some(),
                        "{label} slot={slot} pending_delivery_mask"
                    );
                }
            }
        };

        for fixed in [false, true] {
            let (mut leg, handles, _) = build_high_concurrency_service_scheduler(256, 128, fixed);
            let (mut opt, _, _) = build_high_concurrency_service_scheduler(256, 128, fixed);
            let mut timing = ExecutionTiming::default();
            timing.gpu_ns[0] = Some(950_000);
            let mut useful = [0u64; REQUEST_LANES];
            for (idx, &h) in handles.iter().enumerate() {
                if idx % 2 == 0 {
                    let slot = h.slot as usize;
                    useful[slot] = 3;
                    leg.request_mut(h).unwrap().accounting.pending_publication_fence = Some(Fence(1));
                    opt.request_mut(h).unwrap().accounting.pending_publication_fence = Some(Fence(1));
                }
            }
            let mut pooled = vec![None; opt.slots.len()];

            // Step 1: cold (cache misses + all delivery-eligible slots need delivery init).
            let leg_p1 = legacy_step(&mut leg, Fence(1), &useful[..256], timing);
            let mask1 = opt.service_participants_into(&mut pooled);
            opt.observe_service(Fence(1), &pooled, mask1, &useful[..256], timing);
            assert_same_state(&format!("cold fixed={fixed}"), &leg, &opt, &leg_p1, &pooled);
            for slot in policy::bits(mask1) {
                pooled[slot] = None;
            }

            // Step 2: warm steady state (cache hits + needs_delivery_init == false, skips refs).
            for (idx, &h) in handles.iter().enumerate() {
                let fence = (idx % 3 == 0).then_some(Fence(2));
                leg.request_mut(h).unwrap().accounting.pending_publication_fence = fence;
                opt.request_mut(h).unwrap().accounting.pending_publication_fence = fence;
            }
            let leg_p2 = legacy_step(&mut leg, Fence(2), &useful[..256], timing);
            let mask2 = opt.service_participants_into(&mut pooled);
            opt.observe_service(Fence(2), &pooled, mask2, &useful[..256], timing);
            assert_same_state(&format!("warm fixed={fixed}"), &leg, &opt, &leg_p2, &pooled);
            for slot in policy::bits(mask2) {
                pooled[slot] = None;
            }

            // Step 3: mixed warm + newly admitted decode request (triggers partial delivery init).
            for sched in [&mut leg, &mut opt] {
                let h = sched.admit(super::super::tests::spec(64, 64)).unwrap();
                let r = sched.request_mut(h).unwrap();
                r.phase = RequestPhase::Decode;
                r.consumed_tokens = 65;
                r.scheduled_consumed = 65;
                r.generated_tokens = 1;
                r.accounting.pending_publication_fence = Some(Fence(3));
                useful[h.slot as usize] = 2;
            }
            let leg_p3 = legacy_step(&mut leg, Fence(3), &useful[..256], timing);
            let mask3 = opt.service_participants_into(&mut pooled);
            opt.observe_service(Fence(3), &pooled, mask3, &useful[..256], timing);
            assert_same_state(
                &format!("mixed-new-slot fixed={fixed}"),
                &leg,
                &opt,
                &leg_p3,
                &pooled,
            );
        }
    }

    #[test]
    fn commit_complete_pool_pending_mask_and_depth2_pipeline_parity() {
        use crate::execution::{
            CompletionRecord, ExecutionTiming, GraphDescriptor, GraphKind, SamplingMode,
            TokenVector,
        };

        // 1. Depth-2 pipelined decode + mid-flight cancel + buffer pool reuse + pending_delivery_mask.
        let slots = 256;
        let active = 128;
        let caps = SchedulerCapabilities {
            completion_token_capacity: 6,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: vec![],
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut s = RequestScheduler::new(
            [77; 32],
            SchedulerLimits {
                max_active: slots,
                request_slots: slots,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 1024,
                pages: 4096,
                snapshots: 64,
            },
            caps,
        )
        .unwrap();
        let make_g = |name: &str, kind, batch, drafts, width| GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: 0,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        s.graph_durations(&[
            make_g("init", GraphKind::Init, 1, 0, 1),
            make_g("pref512", GraphKind::Prefill, 1, 0, 512),
            make_g("pref1024", GraphKind::Prefill, 1, 0, 1024),
            make_g("dec128", GraphKind::Decode, 128, 0, 1),
            make_g("spec128", GraphKind::Speculative, 128, 5, 6),
        ])
        .unwrap();
        s.prefill_graphs(&[512, 1024]).unwrap();
        let dec_step = ScheduledStep {
            draft_tokens: 0,
            kind: GraphKind::Decode,
            batch_capacity: 128,
            token_capacity: 1,
            packed_token_capacity: 0,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        s.costs.set_measured(&dec_step, 500_000);
        let mut handles = Vec::with_capacity(active);
        for _ in 0..active {
            let h = s.admit(super::super::tests::spec(64, 128)).unwrap();
            let r = s.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
            handles.push(h);
        }
        // Commit two depth-2 pipelined Decode steps back-to-back.
        let plan1 = s.plan().unwrap();
        assert_eq!(plan1.kind, GraphKind::Decode);
        assert_eq!(plan1.lanes.len(), active);
        s.commit(&plan1, Fence(1)).unwrap();
        let plan2 = s.plan().unwrap();
        assert_eq!(plan2.kind, GraphKind::Decode);
        assert_eq!(plan2.lanes.len(), active);
        s.commit(&plan2, Fence(2)).unwrap();
        assert_eq!(s.submissions.len(), 2);

        // Cancel one lane while both submissions are in flight.
        let cancelled = handles[7];
        s.cancel(cancelled).unwrap();

        let make_records = |sched: &RequestScheduler, plan: &ScheduledPlan, fence: u64, tok: i64| {
            let mut recs = vec![CompletionRecord::default(); sched.limits.request_capacity()];
            for lane in &plan.lanes {
                let slot = lane.request.slot as usize;
                let (consumed, generated) = match sched.request(lane.request) {
                    Ok(r) => (r.consumed_tokens as i64 + 1, r.generated_tokens as i64 + 1),
                    Err(_) => (65, 2),
                };
                recs[slot] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence as i64,
                    consumed_tokens: consumed,
                    generated_tokens: generated,
                    token_id: tok,
                    status: 1,
                    error_code: 0,
                    reserved: 0,
                    vector: None,
                };
            }
            recs
        };

        let recs1 = make_records(&s, &plan1, 1, 42);
        let mut timing = ExecutionTiming::default();
        timing.gpu_ns[0] = Some(450_000);
        let gen1 = s.complete(Fence(1), &recs1, timing).unwrap();
        assert_eq!(gen1.len(), active - 1);
        assert_eq!(s.submission_participants_pool.len(), 1);
        assert_eq!(s.submission_expected_tokens_pool.len(), 1);
        assert_eq!(s.pending_delivery_mask.count_ones() as usize, active - 1);
        for &h in &handles {
            if h == cancelled {
                continue;
            }
            let r = s.request(h).unwrap();
            assert_eq!(r.scheduled_consumed, r.consumed_tokens + 1);
        }

        // Complete fence 2 -> pools reach capacity 2, all lanes settle to pending == 0.
        let recs2 = make_records(&s, &plan2, 2, 43);
        let gen2 = s.complete(Fence(2), &recs2, timing).unwrap();
        assert_eq!(gen2.len(), active - 1);
        assert_eq!(s.submission_participants_pool.len(), 2);
        assert_eq!(s.submission_expected_tokens_pool.len(), 2);
        for &h in &handles {
            if h == cancelled {
                continue;
            }
            let r = s.request(h).unwrap();
            assert_eq!(r.scheduled_consumed, r.consumed_tokens);
        }

        // 2. Speculative multi-token emission verifies batched history.append bit-exactness
        //    across a 64-token hash block boundary AND inline host_population updates.
        let mut s_spec = super::super::tests::scheduler(active, 4096, 64);
        s_spec.enable_speculation(&[1, 6]).unwrap();
        s_spec.speculative_graphs(&[(128, 1), (128, 6)]).unwrap();
        s_spec.fixed_speculative_width(Some(6)).unwrap();
        let mut spec_handles = Vec::with_capacity(active);
        for _ in 0..active {
            let h = s_spec.admit(super::super::tests::spec(64, 128)).unwrap();
            let r = s_spec.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 1;
            spec_handles.push(h);
        }
        let spec_plan = s_spec.plan().unwrap();
        assert_eq!(spec_plan.kind, GraphKind::Speculative);
        assert!(!spec_plan.lanes.is_empty());
        let h0 = spec_plan.lanes[0].request;
        let mut expected_history = s_spec.request(h0).unwrap().history.clone();
        s_spec.commit(&spec_plan, Fence(1)).unwrap();

        let mut spec_recs = vec![CompletionRecord::default(); s_spec.limits.request_capacity()];
        let emit_tokens = [101i64, 102, 103, 104, 105, 106];
        for lane in &spec_plan.lanes {
            let slot = lane.request.slot as usize;
            let r = s_spec.request(lane.request).unwrap();
            spec_recs[slot] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: 1,
                consumed_tokens: r.consumed_tokens as i64 + 6,
                generated_tokens: r.generated_tokens as i64 + 6,
                token_id: emit_tokens[5],
                status: 1,
                error_code: 0,
                reserved: 0,
                vector: Some(TokenVector {
                    emitted_count: 6,
                    accepted_drafts: 5,
                    offered_drafts: 5,
                    verification_width: 6,
                    tokens: emit_tokens.to_vec(),
                    ..TokenVector::default()
                }),
            };
        }
        let prev_forecast_gen = s_spec.forecasts.generation();
        let gen3 = s_spec.complete(Fence(1), &spec_recs, timing).unwrap();
        assert_eq!(gen3.len(), spec_plan.lanes.len() * 6);
        assert!(
            s_spec.forecasts.generation() > prev_forecast_gen,
            "inline host_population observation must advance Forecasts"
        );
        for &tok in &emit_tokens {
            expected_history.append(&[tok as u32], &[]).unwrap();
        }
        let got_h0 = &s_spec.request(h0).unwrap().history;
        assert_eq!(got_h0.token_count(), expected_history.token_count());
        assert_eq!(
            got_h0.aligned_boundaries(),
            expected_history.aligned_boundaries()
        );
        assert_eq!(
            got_h0.key_at(64),
            expected_history.key_at(64),
            "batched history.append must produce bit-exact block hash boundaries"
        );
        assert_eq!(s_spec.submission_participants_pool.len(), 1);
        assert_eq!(s_spec.submission_expected_tokens_pool.len(), 1);
    }

    #[test]
    #[ignore = "CPU release A/B benchmark: scheduler service delivery references, depth-2 pending reconcile, and commit/complete cycle"]
    fn bench_scheduler_commit_complete_and_service_references_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. delivery_references_and_decode_batch at C512 (fixed-width & adaptive)
        for &(label, fixed, iters) in &[
            ("delivery_refs_c512_fixed", true, 500usize),
            ("delivery_refs_c512_adaptive", false, 4_000usize),
        ] {
            let (s, _, rates) = build_high_concurrency_service_scheduler(512, 512, fixed);
            let mut base_us = Vec::with_capacity(3);
            let mut opt_us = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                let mut acc = 0.0f64;
                for _ in 0..iters {
                    let (refs, ms) =
                        legacy_delivery_references_and_decode_batch(black_box(&s), black_box(&rates));
                    acc += ms + refs[0].map_or(0.0, |r| r.served_share);
                }
                black_box(acc);
                base_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

                let t1 = Instant::now();
                let mut acc = 0.0f64;
                let mut stack_refs = [None; REQUEST_LANES];
                for _ in 0..iters {
                    stack_refs[..s.slots.len()].fill(None);
                    let ms = s.fill_delivery_references_and_decode_batch(
                        black_box(&rates),
                        &mut stack_refs[..s.slots.len()],
                    );
                    acc += ms + stack_refs[0].map_or(0.0, |r| r.served_share);
                }
                black_box(acc);
                opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            base_us.sort_by(f64::total_cmp);
            opt_us.sort_by(f64::total_cmp);
            eprintln!(
                "AB {label}: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
                base_us[1],
                opt_us[1],
                base_us[1] / opt_us[1]
            );
        }

        // 2. Depth-2 pending_token_ceiling O(N^2) vs O(N) pending_by_slot at C512 (512 slots).
        let (mut s, handles, _) = build_high_concurrency_service_scheduler(512, 512, false);
        let lanes: Vec<ScheduledLane> = handles
            .iter()
            .map(|&h| ScheduledLane {
                request: h,
                start_position: 65,
                tokens: 6,
            })
            .collect();
        let mut lane_mask = LaneMask::EMPTY;
        for l in &lanes {
            lane_mask.insert(l.request.slot as usize);
        }
        let step = ScheduledStep {
            draft_tokens: 5,
            kind: GraphKind::Speculative,
            batch_capacity: 512,
            token_capacity: 6,
            packed_token_capacity: 1536,
            mixed: None,
            lanes: lanes.clone(),
            requires_feedback: false,
        };
        s.submissions.insert(
            Fence(2),
            Submission {
                step: step.clone(),
                lane_mask,
                expected_finish_ns: 1_000_000,
                estimated_duration_ns: 1_000_000,
                participants: vec![None; 512],
                participants_mask: LaneMask::EMPTY,
                expected_tokens: vec![0.0; 512],
                origin: PlanOrigin::Ordinary,
                timing: SubmittedTiming {
                    retained_ns: 1_000_000,
                    observed_at_ns: Some(0),
                    freshness: CostFreshness::Fresh,
                    origin: TimingOrigin::Ordinary,
                    credit_ns: 0.0,
                    commit_ns: 0,
                    selected_at_ns: 0,
                    refresh_episode: None,
                },
                cold_seed_prefill: false,
            },
        );
        let iters = 2_000usize;
        let mut base_us = Vec::with_capacity(3);
        let mut opt_us = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let mut sum = 0u64;
            for _ in 0..iters {
                for lane in black_box(&lanes) {
                    sum = sum.wrapping_add(s.pending_token_ceiling(lane.request) as u64);
                }
            }
            black_box(sum);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);

            let t1 = Instant::now();
            let mut sum = 0u64;
            for _ in 0..iters {
                let mut pending_by_slot = [0u64; REQUEST_LANES];
                for sub in s.submissions.values() {
                    for sub_lane in &sub.lanes {
                        let slot = sub_lane.request.slot as usize;
                        if s.slots[slot]
                            .request
                            .as_ref()
                            .is_some_and(|r| r.handle == sub_lane.request)
                        {
                            pending_by_slot[slot] = pending_by_slot[slot]
                                .saturating_add(sub.lane_advance_ceiling(sub_lane) as u64);
                        }
                    }
                }
                for lane in black_box(&lanes) {
                    sum = sum.wrapping_add(pending_by_slot[lane.request.slot as usize]);
                }
            }
            black_box(sum);
            opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        eprintln!(
            "AB depth2_pending_reconcile_c512: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
            base_us[1],
            opt_us[1],
            base_us[1] / opt_us[1]
        );

        // 3. service_participants + observe_service (C256 on 512-slot scheduler):
        //    legacy allocating Vec<Option<ServiceParticipant>> + Vec<Option<f64>> + 4-pass refs
        //    + full-slot pending clear vs pooled zero-alloc participants_into + single-pass refs + bitmask observe.
        let (mut s_svc, _, _) = build_high_concurrency_service_scheduler(512, 256, false);
        let mut timing = ExecutionTiming::default();
        timing.gpu_ns[0] = Some(1_000_000);
        let useful_tokens = [4u64; REQUEST_LANES];
        let svc_iters = 1_500usize;
        let mut base_us = Vec::with_capacity(3);
        let mut opt_us = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let mut acc = 0usize;
            for iter in 0..svc_iters {
                let fence = Fence(iter as u64 + 1);
                let mut participants = vec![None; s_svc.slots.len()];
                let mut count = 0usize;
                let mut ctx = ServiceRatesContext::new(&s_svc);
                for (slot, entry) in s_svc.slots.iter().enumerate() {
                    let Some(request) = entry.request.as_ref().filter(|r| {
                        !matches!(r.phase, RequestPhase::Inbound | RequestPhase::Finishing)
                    }) else {
                        continue;
                    };
                    count += 1;
                    let (token_rate, delivery_rate) =
                        s_svc.service_rates_with_context(request, &mut ctx);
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
                let (references, _) =
                    legacy_delivery_references_and_decode_batch(&s_svc, &delivery_rates);
                for (slot, participant) in participants
                    .iter()
                    .enumerate()
                    .filter_map(|(s, p)| p.map(|p| (s, p)))
                {
                    let request = s_svc.slots[participant.handle.slot as usize]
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
                for request in s_svc.slots.iter_mut().filter_map(|s| s.request.as_mut()) {
                    request.accounting.service.pending_delivery = None;
                }
                if let Some(ns) = cost::observed_duration_ns(timing) {
                    let duration_ms = ns as f64 / 1e6;
                    let adaptation_ms = s_svc.policy.adaptation_ms;
                    for participant in participants.iter().flatten() {
                        let Some(request) = s_svc.slots[participant.handle.slot as usize]
                            .request
                            .as_mut()
                            .filter(|r| r.handle == participant.handle)
                        else {
                            continue;
                        };
                        let output = request.accounting.pending_publication_fence == Some(fence)
                            && useful_tokens[participant.handle.slot as usize] > 0;
                        let service = &mut request.accounting.service;
                        if let (Some(price), Some(rate)) =
                            (&mut service.tokens, participant.token_rate)
                        {
                            price.observe(
                                duration_ms,
                                useful_tokens[participant.handle.slot as usize] as f64,
                                rate,
                                adaptation_ms,
                            );
                        }
                        if let (Some(price), Some(_)) =
                            (&mut service.deliveries, participant.delivery_rate)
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
                acc = acc.wrapping_add(count + fence.0 as usize);
            }
            black_box(acc);
            base_us.push(t0.elapsed().as_secs_f64() * 1e6 / svc_iters as f64);

            let t1 = Instant::now();
            let mut acc = 0usize;
            let mut pooled = vec![None; s_svc.slots.len()];
            for iter in 0..svc_iters {
                let fence = Fence(iter as u64 + 1);
                let mask = s_svc.service_participants_into(&mut pooled);
                s_svc.observe_service(
                    fence,
                    &pooled,
                    mask,
                    &useful_tokens[..s_svc.slots.len()],
                    timing,
                );
                for slot in policy::bits(mask) {
                    pooled[slot] = None;
                }
                acc = acc.wrapping_add(mask.count_ones() as usize);
            }
            black_box(acc);
            opt_us.push(t1.elapsed().as_secs_f64() * 1e6 / svc_iters as f64);
        }
        base_us.sort_by(f64::total_cmp);
        opt_us.sort_by(f64::total_cmp);
        eprintln!(
            "AB service_participants_observe_c256_of_512: base={:.3}us opt={:.3}us speedup={:.2}x (base_runs={base_us:.3?} opt_runs={opt_us:.3?})",
            base_us[1],
            opt_us[1],
            base_us[1] / opt_us[1]
        );
    }

    /// Reference implementation of the pre-optimization fixed-width `compute_service_rates`
    /// decode branch (`speculative_fixed_width.is_some()`, `generated_tokens > 0 && generated_tokens < max_new_tokens`),
    /// including the mixed-catalog decode contribution.
    fn reference_fixed_spec_decode_rates(
        scheduler: &RequestScheduler,
        request: &LiveRequest,
    ) -> (Option<f64>, Option<f64>) {
        let mut token_rate = 0.0f64;
        let mut delivery_rate = 0.0f64;
        let mut curve: Option<super::rounds::StackCurve> = None;
        for &(batch, ref widths) in &scheduler.speculative_catalog {
            for &width in widths {
                let grammar_width = if request.grammar_constrained {
                    scheduler.packed_grammar_width_for_batch_width(batch, width)
                } else {
                    0
                };
                let tokens =
                    scheduler.speculative_tokens_with_grammar(request, width, grammar_width);
                if tokens > 0 {
                    let curve_ref =
                        curve.get_or_insert_with(|| scheduler.powered_curve_stack(request, false));
                    if let Some(ns) = scheduler
                        .speculative_duration(request, batch, width)
                        .filter(|n| *n > 0)
                    {
                        let per_ms = 1e6 / ns as f64;
                        let expected = super::rounds::forecast_tokens(curve_ref.as_slice(), tokens);
                        token_rate = token_rate.max(expected * per_ms);
                        delivery_rate = delivery_rate.max(per_ms);
                    }
                }
            }
        }
        if !scheduler.mixed_catalog.is_empty() {
            for &(batch, width, capacity) in &scheduler.mixed_catalog {
                let Some(predictor) = scheduler
                    .costs
                    .mixed_entry(batch, width, capacity)
                    .flatten()
                else {
                    continue;
                };
                let ns = predictor.predict(0, 0);
                let tokens = scheduler.speculative_tokens(request, width);
                if tokens > 0 && ns > 0 {
                    let per_ms = 1e6 / ns as f64;
                    let expected = if scheduler.speculative_widths.is_empty() {
                        1.0
                    } else {
                        let curve_ref = curve
                            .get_or_insert_with(|| scheduler.powered_curve_stack(request, false));
                        super::rounds::forecast_tokens(curve_ref.as_slice(), tokens)
                    };
                    token_rate = token_rate.max(expected * per_ms);
                    delivery_rate = delivery_rate.max(per_ms);
                }
            }
        }
        (
            (token_rate > 0.0).then_some(token_rate),
            (delivery_rate > 0.0).then_some(delivery_rate),
        )
    }

    fn build_packed_spec_scheduler(max_active: usize) -> RequestScheduler {
        use crate::execution::{GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode};
        let mut batches = vec![1, 2, 4, 8, 16, 32, 64];
        if max_active >= 128 {
            batches.push(128);
        }
        if max_active >= 256 {
            batches.push(256);
        }
        if max_active >= 512 {
            batches.push(512);
        }
        batches.retain(|&b| b <= max_active);

        let mut spec_allocs = Vec::new();
        let mut graphs = Vec::new();
        let make_g = |name: String, kind, batch, drafts, width, packed, prefill| GraphDescriptor {
            name,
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
        graphs.push(make_g("init".into(), GraphKind::Init, 1, 0, 1, 0, 0));
        graphs.push(make_g(
            "pref512".into(),
            GraphKind::Prefill,
            1,
            0,
            512,
            0,
            0,
        ));
        graphs.push(make_g(
            "tpref512".into(),
            GraphKind::TerminalPrefill,
            1,
            0,
            512,
            0,
            0,
        ));
        graphs.push(make_g("resume".into(), GraphKind::Resume, 4, 0, 1, 0, 0));
        graphs.push(make_g("snap".into(), GraphKind::Snapshot, 1, 0, 1, 0, 0));

        let mut spec_graph_pairs = Vec::new();
        let mut grammar_shapes = Vec::new();
        let mut measured_specs = Vec::new();

        for &batch in &batches {
            // Multiple packed rungs per batch mimicking DeepSeek V4.1 wide/narrow catalogs,
            // including a tight `packed < width` shape on batch=1 to stress cap-gated shapes.
            let rung_packeds: Vec<(usize, usize, usize)> = if batch == 1 {
                vec![(7, 8, 3), (7, 8, 8), (3, 4, 4)]
            } else {
                let full_p = batch * 8;
                let mid_p = (batch * 4).max(batch);
                let tight_p = (batch * 2).max(batch);
                vec![
                    (7, 8, full_p),
                    (7, 8, mid_p),
                    (5, 6, tight_p),
                    (3, 4, mid_p),
                ]
            };
            for &(drafts, width, packed) in &rung_packeds {
                spec_allocs.push((batch, drafts, width, packed, PrefixAllocation::Gpu));
                graphs.push(make_g(
                    format!("spec_b{batch}_d{drafts}_w{width}_p{packed}"),
                    GraphKind::Speculative,
                    batch,
                    drafts,
                    width,
                    packed,
                    0,
                ));
                if !spec_graph_pairs.contains(&(batch, width)) {
                    spec_graph_pairs.push((batch, width));
                }
                let gw = if packed <= batch * 2 {
                    2
                } else if width >= 8 {
                    4
                } else {
                    3
                };
                if !grammar_shapes
                    .iter()
                    .any(|&(b, d, w, p, _)| (b, d, w, p) == (batch, drafts, width, packed))
                {
                    grammar_shapes.push((batch, drafts, width, packed, gw));
                }
                let ns = 850_000u64
                    + (batch as u64) * 35_000
                    + (packed as u64) * 9_500
                    + (width as u64) * 20_000;
                measured_specs.push((batch, drafts, width, packed, ns));
            }
        }

        let caps = SchedulerCapabilities {
            completion_token_capacity: 8,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: spec_allocs,
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut s = RequestScheduler::new(
            [41; 32],
            SchedulerLimits {
                max_active,
                request_slots: max_active,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: (max_active as u32) * 8 + 1024,
                snapshots: (max_active as u32) * 2 + 64,
            },
            caps,
        )
        .unwrap();
        s.graph_durations(&graphs).unwrap();
        s.prefill_graphs(&[512]).unwrap();
        s.terminal_prefill_graphs(&[512]).unwrap();
        s.enable_speculation(&[1, 4, 6, 8]).unwrap();
        s.speculative_graphs(&spec_graph_pairs).unwrap();
        s.set_packed_grammar_shapes(&grammar_shapes).unwrap();
        s.speculative_fixed_width = Some(8);

        let step_of = |kind, batch, drafts, width, packed| ScheduledStep {
            draft_tokens: drafts,
            kind,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            mixed: None,
            lanes: vec![],
            requires_feedback: false,
        };
        s.costs
            .set_measured(&step_of(GraphKind::Prefill, 1, 0, 512, 0), 4_000_000);
        s.costs.set_measured(
            &step_of(GraphKind::TerminalPrefill, 1, 0, 512, 0),
            6_000_000,
        );
        s.costs
            .set_measured(&step_of(GraphKind::Resume, 4, 0, 1, 0), 300_000);
        s.costs
            .set_measured(&step_of(GraphKind::Snapshot, 1, 0, 1, 0), 400_000);
        for (batch, drafts, width, packed, ns) in measured_specs {
            s.costs.set_measured(
                &step_of(GraphKind::Speculative, batch, drafts, width, packed),
                ns,
            );
        }
        s
    }

    #[test]
    fn delivery_references_and_fixed_spec_rates_match_reference_bit_for_bit() {
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for &scale in &[16usize, 64, 256] {
            let mut s = build_packed_spec_scheduler(scale);
            let mut handles = Vec::with_capacity(scale);
            for _ in 0..scale {
                let mut sp = super::super::tests::spec(64, 64);
                sp.grammar_constrained = false;
                let h = s.admit(sp).unwrap();
                let r = s.request_mut(h).unwrap();
                r.phase = RequestPhase::Decode;
                r.consumed_tokens = 64;
                r.scheduled_consumed = 64;
                r.generated_tokens = 2;
                r.max_new_tokens = 64;
                handles.push(h);
            }

            let scenarios = [
                "uniform_all_unconstrained",
                "uniform_all_grammar",
                "uniform_tight_cap_3",
                "hetero_mixed_caps_and_grammar",
                "hetero_with_zero_remaining_and_resume_cleanup",
                "after_cost_mutation",
            ];
            for (sc_idx, tag) in scenarios.iter().enumerate() {
                match sc_idx {
                    0 => {
                        for &h in &handles {
                            let r = s.request_mut(h).unwrap();
                            r.phase = RequestPhase::Decode;
                            r.grammar_constrained = false;
                            r.generated_tokens = 2;
                            r.max_new_tokens = 64;
                            r.consumed_tokens = 64;
                            r.scheduled_consumed = 64;
                        }
                    }
                    1 => {
                        for &h in &handles {
                            let r = s.request_mut(h).unwrap();
                            r.phase = RequestPhase::Decode;
                            r.grammar_constrained = true;
                            r.generated_tokens = 2;
                            r.max_new_tokens = 64;
                        }
                    }
                    2 => {
                        for &h in &handles {
                            let r = s.request_mut(h).unwrap();
                            r.phase = RequestPhase::Decode;
                            r.grammar_constrained = false;
                            r.generated_tokens = 61;
                            r.max_new_tokens = 64; // base_cap == 3 everywhere
                        }
                    }
                    3 => {
                        for &h in &handles {
                            let r = s.request_mut(h).unwrap();
                            r.phase = RequestPhase::Decode;
                            let v = next_u64();
                            r.grammar_constrained = (v & 3) == 0;
                            let rem = ((v >> 4) % 12) as u32 + 1;
                            r.generated_tokens = 10;
                            r.max_new_tokens = 10 + rem;
                        }
                    }
                    4 => {
                        for (idx, &h) in handles.iter().enumerate() {
                            let r = s.request_mut(h).unwrap();
                            let v = next_u64();
                            if idx % 11 == 0 {
                                r.phase = RequestPhase::Resume;
                                r.generated_tokens = 0;
                                r.max_new_tokens = 32;
                            } else if idx % 13 == 0 {
                                r.phase = RequestPhase::Snapshot;
                                r.boundary_capture = None;
                                r.consumed_tokens = 64;
                                r.scheduled_consumed = 64;
                                r.generated_tokens = 10;
                                r.max_new_tokens = 10;
                            } else {
                                r.phase = RequestPhase::Decode;
                                r.grammar_constrained = (v & 1) == 0;
                                let rem = ((v >> 3) % 10) as u32; // includes rem == 0
                                r.generated_tokens = 10;
                                r.max_new_tokens = 10 + rem;
                            }
                        }
                    }
                    5 => {
                        let step = ScheduledStep {
                            draft_tokens: 7,
                            kind: crate::execution::GraphKind::Speculative,
                            batch_capacity: 1,
                            token_capacity: 8,
                            packed_token_capacity: 3,
                            mixed: None,
                            lanes: vec![],
                            requires_feedback: false,
                        };
                        // Make the `packed=3 < width=8` shape fastest so cap-gated entries are exercised.
                        s.costs.set_measured(&step, 50_000);
                    }
                    _ => unreachable!(),
                }

                // Clear cache before comparing fixed-spec `compute_service_rates` vs verbatim reference.
                s.service_rate_cache.borrow_mut().clear();
                let mut rates = vec![None; s.slots.len()];
                for (slot, entry) in s.slots.iter().enumerate() {
                    let Some(req) = entry.request.as_ref() else {
                        continue;
                    };
                    let got = s.service_rates(req);
                    if req.phase == RequestPhase::Decode
                        && req.generated_tokens > 0
                        && req.generated_tokens < req.max_new_tokens
                    {
                        let expected = reference_fixed_spec_decode_rates(&s, req);
                        assert_eq!(
                            got.0.map(f64::to_bits),
                            expected.0.map(f64::to_bits),
                            "token_rate mismatch scale={scale} scenario={tag} slot={slot}"
                        );
                        assert_eq!(
                            got.1.map(f64::to_bits),
                            expected.1.map(f64::to_bits),
                            "delivery_rate mismatch scale={scale} scenario={tag} slot={slot}"
                        );
                    }
                    rates[slot] = got.1;
                }

                let (got_refs, got_batch_ms) = s.delivery_references_and_decode_batch(&rates);
                let (ref_refs, ref_batch_ms) =
                    legacy_delivery_references_and_decode_batch(&s, &rates);
                assert_eq!(
                    got_batch_ms.to_bits(),
                    ref_batch_ms.to_bits(),
                    "incumbent_decode_batch_ms mismatch scale={scale} scenario={tag}"
                );
                assert_eq!(got_refs.len(), ref_refs.len());
                for (slot, (g, r)) in got_refs.iter().zip(ref_refs.iter()).enumerate() {
                    assert_eq!(
                        g.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                        r.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                        "delivery_reference mismatch scale={scale} scenario={tag} slot={slot}"
                    );
                }

                // Exercise `service_participants_into()` on both cold delivery init and steady-state skip.
                let mut first_parts = vec![None; s.slots.len()];
                let mask1 = s.service_participants_into(&mut first_parts);
                let deliveries_after_first: Vec<Option<u64>> = s
                    .slots
                    .iter()
                    .map(|e| {
                        e.request
                            .as_ref()
                            .and_then(|r| r.accounting.service.deliveries)
                            .map(|p| p.log_price(1.0).to_bits())
                    })
                    .collect();
                let mut second_parts = vec![None; s.slots.len()];
                let mask2 = s.service_participants_into(&mut second_parts);
                assert_eq!(mask1, mask2);
                for (slot, (a, b)) in first_parts.iter().zip(second_parts.iter()).enumerate() {
                    assert_eq!(
                        a.map(|p| (
                            p.handle,
                            p.token_rate.map(f64::to_bits),
                            p.delivery_rate.map(f64::to_bits)
                        )),
                        b.map(|p| (
                            p.handle,
                            p.token_rate.map(f64::to_bits),
                            p.delivery_rate.map(f64::to_bits)
                        )),
                        "steady-state service_participants_into mismatch scale={scale} scenario={tag} slot={slot}"
                    );
                }
                let deliveries_after_second: Vec<Option<u64>> = s
                    .slots
                    .iter()
                    .map(|e| {
                        e.request
                            .as_ref()
                            .and_then(|r| r.accounting.service.deliveries)
                            .map(|p| p.log_price(1.0).to_bits())
                    })
                    .collect();
                assert_eq!(deliveries_after_first, deliveries_after_second);
            }
        }
    }

    #[test]
    fn delivery_references_fixed_spec_wide_fallback_over_64_matches_reference_bit_for_bit() {
        use crate::execution::{GraphDescriptor, GraphKind, PrefixAllocation, SamplingMode};
        // Exercises the `use_hist == false` (`shape.max_tokens > 64`) sorted-lengths fallback
        // inside `apply_fixed_width_speculative_delivery_references` under heterogeneous budgets
        // and tight `shape.tokens < total_tokens`.
        let scale = 32usize;
        let shapes = [
            (1usize, 71usize, 72usize, 40usize, 32usize, 400_000u64),
            (8usize, 71usize, 72usize, 180usize, 32usize, 900_000u64),
            (16usize, 71usize, 72usize, 360usize, 48usize, 1_400_000u64),
            (32usize, 71usize, 72usize, 500usize, 66usize, 2_100_000u64),
        ];
        let make_g = |name: String, kind, batch, drafts, width, packed| GraphDescriptor {
            name,
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: batch,
            token_capacity: width,
            packed_token_capacity: packed,
            prefill_capacity: 0,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        };
        let mut graphs = vec![
            make_g("init".into(), GraphKind::Init, 1, 0, 1, 0),
            make_g("pref512".into(), GraphKind::Prefill, 1, 0, 512, 0),
            make_g("tpref512".into(), GraphKind::TerminalPrefill, 1, 0, 512, 0),
        ];
        let mut spec_allocs = Vec::new();
        let mut spec_pairs = Vec::new();
        let mut grammar_shapes = Vec::new();
        for &(b, d, w, p, gw, _) in &shapes {
            spec_allocs.push((b, d, w, p, PrefixAllocation::Gpu));
            graphs.push(make_g(
                format!("spec_b{b}_d{d}_w{w}_p{p}"),
                GraphKind::Speculative,
                b,
                d,
                w,
                p,
            ));
            spec_pairs.push((b, w));
            grammar_shapes.push((b, d, w, p, gw));
        }
        let caps = SchedulerCapabilities {
            completion_token_capacity: 72,
            vocabulary: 1024,
            page_tokens: 64,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: vec![],
            speculative_allocations: spec_allocs,
            packed_prefill_query_limits: vec![],
            state_rows_per_request: None,
            core_parameters: vec![],
        };
        let mut s = RequestScheduler::new(
            [43; 32],
            SchedulerLimits {
                max_active: scale,
                request_slots: scale,
                max_sequence_tokens: 4096,
                prefill_chunk_size: 512,
                pages: 1024,
                snapshots: 64,
            },
            caps,
        )
        .unwrap();
        s.graph_durations(&graphs).unwrap();
        s.prefill_graphs(&[512]).unwrap();
        s.terminal_prefill_graphs(&[512]).unwrap();
        s.enable_speculation(&[1, 72]).unwrap();
        s.speculative_graphs(&spec_pairs).unwrap();
        s.set_packed_grammar_shapes(&grammar_shapes).unwrap();
        s.speculative_fixed_width = Some(72);

        for &(b, d, w, p, _, ns) in &shapes {
            let step = ScheduledStep {
                draft_tokens: d,
                kind: GraphKind::Speculative,
                batch_capacity: b,
                token_capacity: w,
                packed_token_capacity: p,
                mixed: None,
                lanes: vec![],
                requires_feedback: false,
            };
            s.costs.set_measured(&step, ns);
        }

        let mut rates = vec![None; s.slots.len()];
        for i in 0..scale {
            let rem = ((i * 7 + 5) % 80) as u32 + 1; // spans 1..=80 including > 64 and > 72
            let h = s.admit(super::super::tests::spec(64, 10 + rem)).unwrap();
            let slot = h.slot as usize;
            {
                let r = s.request_mut(h).unwrap();
                r.phase = RequestPhase::Decode;
                r.consumed_tokens = 64;
                r.scheduled_consumed = 64;
                r.generated_tokens = 10;
                r.grammar_constrained = i % 3 == 0;
            }
            let r = s.request(h).unwrap();
            let got = s.service_rates(r);
            let expected = reference_fixed_spec_decode_rates(&s, r);
            assert_eq!(got.0.map(f64::to_bits), expected.0.map(f64::to_bits));
            assert_eq!(got.1.map(f64::to_bits), expected.1.map(f64::to_bits));
            rates[slot] = got.1;
        }

        let (got_refs, got_batch_ms) = s.delivery_references_and_decode_batch(&rates);
        let (ref_refs, ref_batch_ms) = legacy_delivery_references_and_decode_batch(&s, &rates);
        assert_eq!(got_batch_ms.to_bits(), ref_batch_ms.to_bits());
        assert_eq!(got_refs.len(), ref_refs.len());
        for (slot, (g, r)) in got_refs.iter().zip(ref_refs.iter()).enumerate() {
            assert_eq!(
                g.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                r.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                "wide fallback mismatch at slot={slot}"
            );
        }
    }

    #[test]
    fn service_rate_cache_clear_resets_tables_and_delivery_scratch_best() {
        let mut s = build_packed_spec_scheduler(16);
        let mut rates = vec![None; s.slots.len()];
        for i in 0..16 {
            let rem = ((i % 6) + 1) as u32;
            let h = s.admit(super::super::tests::spec(64, 10 + rem)).unwrap();
            let r = s.request_mut(h).unwrap();
            r.phase = RequestPhase::Decode;
            r.consumed_tokens = 64;
            r.scheduled_consumed = 64;
            r.generated_tokens = 10;
            r.grammar_constrained = i % 3 == 0;
            let r = s.request(h).unwrap();
            rates[h.slot as usize] = s.service_rates(r).1;
        }
        // Populate both `spec_fixed_*` tables and `delivery_scratch.best` via heterogeneous scan.
        let _ = s.delivery_references_and_decode_batch(&rates);
        {
            let cache = s.service_rate_cache.borrow();
            assert!(!cache.spec_fixed_shapes.is_empty());
            assert!(!cache.spec_fixed_min.is_empty());
            assert!(!cache.spec_fixed_min_grammar.is_empty());
            assert!(!cache.delivery_scratch.best.is_empty());
        }
        s.service_rate_cache.borrow_mut().clear();
        {
            let cache = s.service_rate_cache.borrow();
            assert!(cache.spec_fixed_shapes.is_empty());
            assert!(cache.spec_fixed_min.is_empty());
            assert!(cache.spec_fixed_min_grammar.is_empty());
            assert!(cache.delivery_scratch.best.is_empty());
            assert!(cache.delivery_scratch.lanes.is_empty());
            assert!(cache.delivery_scratch.eligible.is_empty());
            assert!(cache.delivery_scratch.sorted_lengths.is_empty());
            assert!(cache.delivery_scratch.prefix.is_empty());
            assert!(cache.delivery_scratch.hist.iter().all(|&c| c == 0));
            assert!(cache.delivery_scratch.served_by_len.iter().all(|&c| c == 0));
        }
        // Post-clear recalculation must remain bit-exact against reference.
        let (got_refs, got_ms) = s.delivery_references_and_decode_batch(&rates);
        let (ref_refs, ref_ms) = legacy_delivery_references_and_decode_batch(&s, &rates);
        assert_eq!(got_ms.to_bits(), ref_ms.to_bits());
        for (g, r) in got_refs.iter().zip(ref_refs.iter()) {
            assert_eq!(
                g.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                r.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
            );
        }
    }

    #[test]
    #[ignore = "CPU release microbenchmark for fixed-spec service accounting A/B"]
    fn bench_service_accounting_c64_c256_c512() {
        use std::hint::black_box;
        use std::time::Instant;

        for &scale in &[64usize, 256, 512] {
            let mut s = build_packed_spec_scheduler(scale);
            let mut handles = Vec::with_capacity(scale);
            for _ in 0..scale {
                let h = s.admit(super::super::tests::spec(64, 512)).unwrap();
                let r = s.request_mut(h).unwrap();
                r.phase = RequestPhase::Decode;
                r.consumed_tokens = 64;
                r.scheduled_consumed = 64;
                r.generated_tokens = 8;
                r.max_new_tokens = 512;
                handles.push(h);
            }

            // Warm initial participants so `deliveries` is initialized for steady-state bench.
            let mut pooled = vec![None; s.slots.len()];
            let init_mask = s.service_participants_into(&mut pooled);
            let rates: Vec<Option<f64>> = pooled
                .iter()
                .map(|p| p.and_then(|p| p.delivery_rate))
                .collect();
            for slot in policy::bits(init_mask) {
                pooled[slot] = None;
            }

            let iters = match scale {
                64 => 2_000usize,
                256 => 600,
                _ => 300,
            };

            // 1. Uniform steady-state `delivery_references_and_decode_batch`.
            let (check_u_refs, check_u_ms) = s.delivery_references_and_decode_batch(&rates);
            let (ref_u_refs, ref_u_ms) = legacy_delivery_references_and_decode_batch(&s, &rates);
            assert_eq!(check_u_ms.to_bits(), ref_u_ms.to_bits());
            assert_eq!(check_u_refs.len(), ref_u_refs.len());
            for (g, r) in check_u_refs.iter().zip(ref_u_refs.iter()) {
                assert_eq!(
                    g.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                    r.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                );
            }
            let t0 = Instant::now();
            let mut acc_u = 0u64;
            for _ in 0..iters {
                let (refs, ms) = s.delivery_references_and_decode_batch(black_box(&rates));
                let sample = ms.to_bits()
                    ^ refs[0]
                        .map(|r| r.excluded_wait_ms.to_bits() ^ r.served_share.to_bits())
                        .unwrap_or(0)
                    ^ refs[scale - 1]
                        .map(|r| r.excluded_wait_ms.to_bits() ^ r.served_share.to_bits())
                        .unwrap_or(0);
                acc_u = acc_u.rotate_left(5).wrapping_add(sample);
            }
            let uniform_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_ne!(acc_u, 0);

            // 2. Steady-state `service_participants_into` after per-wave slot invalidation.
            let t1 = Instant::now();
            let mut acc_p = 0u64;
            for _ in 0..iters {
                {
                    let mut rc = s.service_rate_cache.borrow_mut();
                    for slot in 0..scale {
                        rc.invalidate_slot(slot);
                    }
                }
                let mask = s.service_participants_into(&mut pooled);
                let sample = pooled[0]
                    .and_then(|p| p.token_rate)
                    .map(f64::to_bits)
                    .unwrap_or(0)
                    ^ pooled[scale - 1]
                        .and_then(|p| p.delivery_rate)
                        .map(f64::to_bits)
                        .unwrap_or(0);
                for slot in policy::bits(mask) {
                    pooled[slot] = None;
                }
                acc_p = acc_p.rotate_left(5).wrapping_add(sample);
            }
            let participants_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_ne!(acc_p, 0);

            // 3. Heterogeneous mixed remaining budgets + 25% grammar-constrained `delivery_references`.
            for (idx, &h) in handles.iter().enumerate() {
                let r = s.request_mut(h).unwrap();
                r.grammar_constrained = idx % 4 == 0;
                let rem = ((idx % 10) + 1) as u32;
                r.generated_tokens = 10;
                r.max_new_tokens = 10 + rem;
            }
            let (check_h_refs, check_h_ms) = s.delivery_references_and_decode_batch(&rates);
            let (ref_h_refs, ref_h_ms) = legacy_delivery_references_and_decode_batch(&s, &rates);
            assert_eq!(check_h_ms.to_bits(), ref_h_ms.to_bits());
            assert_eq!(check_h_refs.len(), ref_h_refs.len());
            for (g, r) in check_h_refs.iter().zip(ref_h_refs.iter()) {
                assert_eq!(
                    g.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                    r.map(|x| (x.excluded_wait_ms.to_bits(), x.served_share.to_bits())),
                );
            }
            let t2 = Instant::now();
            let mut acc_h = 0u64;
            for _ in 0..iters {
                let (refs, ms) = s.delivery_references_and_decode_batch(black_box(&rates));
                let sample = ms.to_bits()
                    ^ refs[0]
                        .map(|r| r.excluded_wait_ms.to_bits() ^ r.served_share.to_bits())
                        .unwrap_or(0)
                    ^ refs[scale - 1]
                        .map(|r| r.excluded_wait_ms.to_bits() ^ r.served_share.to_bits())
                        .unwrap_or(0);
                acc_h = acc_h.rotate_left(5).wrapping_add(sample);
            }
            let hetero_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;
            assert_ne!(acc_h, 0);

            eprintln!(
                "SERVICE_BENCH scale={scale} uniform_refs_us={uniform_us:.2} hetero_refs_us={hetero_us:.2} steady_participants_us={participants_us:.2} chk_u={acc_u:016x} chk_h={acc_h:016x} chk_p={acc_p:016x}"
            );
        }
    }
}
