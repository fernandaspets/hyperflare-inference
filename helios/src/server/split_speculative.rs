/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Two-phase split speculative execution (`SplitProposal` -> midpoint -> `SplitVerify`)
//! and per-position packed grammar mask construction.

use std::collections::BTreeMap;

use crate::{
    Result,
    execution::{
        ExecutionManifest, ExecutionTiming, PackedGrammarLayout, SpeculativeRole,
    },
    model::{Admission, PackedGrammarRow},
    scheduler::ScheduledStep,
};

/// Minimum cumulative prefix survival probability considered useful when cold-selecting
/// a phase-2 split verifier budget before all ladder timings have been measured.
const COLD_USEFUL_SURVIVAL_THRESHOLD: f32 = 0.25;

/// One phase-2 verification graph within a split speculative ladder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitVerifyEntry {
    pub graph_index: usize,
    pub packed_token_capacity: usize,
    pub binds_packed_grammar_mask: bool,
}

/// Paired phase-1 proposal graph and sorted phase-2 verification graphs for one
/// `(is_narrow, batch_capacity, token_capacity, draft_tokens)` speculative family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SplitLadder {
    pub is_narrow: bool,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub draft_tokens: usize,
    pub proposal_graph: usize,
    /// Sorted strictly ascending by `packed_token_capacity`.
    pub verifiers: Vec<SplitVerifyEntry>,
}

/// Manifest-derived catalog of split speculative ladders and optional packed grammar storage.
#[derive(Clone, Debug, Default)]
pub(crate) struct SplitCatalog {
    ladders: Vec<SplitLadder>,
    packed_grammar: Option<PackedGrammarLayout>,
}

impl SplitCatalog {
    /// Enumerates every paired `(SplitProposal, Vec<SplitVerify>)` ladder declared by `manifest`
    /// across both wide (`is_narrow = false`) and narrow (`is_narrow = true`) families.
    pub fn from_manifest(manifest: &ExecutionManifest) -> Self {
        Self::build(manifest, None)
    }

    /// Enumerates split speculative ladders strictly within one graph family (`narrow = false`
    /// for wide/standard graphs or `narrow = true` for `narrow-*` graphs).
    pub fn from_manifest_family(manifest: &ExecutionManifest, narrow: bool) -> Self {
        Self::build(manifest, Some(narrow))
    }

    fn build(manifest: &ExecutionManifest, family_filter: Option<bool>) -> Self {
        let mut proposals: BTreeMap<(bool, usize, usize, usize), usize> = BTreeMap::new();
        let mut verifiers: BTreeMap<(bool, usize, usize, usize), Vec<SplitVerifyEntry>> =
            BTreeMap::new();
        for (index, graph) in manifest.graphs.iter().enumerate() {
            let is_narrow = graph.is_narrow();
            if family_filter.is_some_and(|want| want != is_narrow) {
                continue;
            }
            let key = (
                is_narrow,
                graph.batch_capacity,
                graph.token_capacity,
                graph.draft_tokens,
            );
            match manifest.speculative_role(graph) {
                Some(SpeculativeRole::SplitProposal) => {
                    proposals.entry(key).or_insert(index);
                }
                Some(SpeculativeRole::SplitVerify) => {
                    let binds_packed_grammar_mask = graph
                        .input_bindings
                        .iter()
                        .any(|binding| binding.buffer_name == "packed_grammar_mask");
                    verifiers.entry(key).or_default().push(SplitVerifyEntry {
                        graph_index: index,
                        packed_token_capacity: graph.packed_token_capacity,
                        binds_packed_grammar_mask,
                    });
                }
                _ => {}
            }
        }
        let mut ladders = Vec::new();
        for (key, proposal_graph) in proposals {
            let Some(mut entries) = verifiers.remove(&key) else {
                continue;
            };
            entries.sort_by_key(|entry| entry.packed_token_capacity);
            entries.dedup_by_key(|entry| entry.packed_token_capacity);
            if !entries.is_empty() {
                ladders.push(SplitLadder {
                    is_narrow: key.0,
                    batch_capacity: key.1,
                    token_capacity: key.2,
                    draft_tokens: key.3,
                    proposal_graph,
                    verifiers: entries,
                });
            }
        }
        let has_bound_packed_grammar = ladders.iter().any(|ladder| {
            ladder
                .verifiers
                .iter()
                .any(|entry| entry.binds_packed_grammar_mask)
        });
        let packed_grammar = if has_bound_packed_grammar {
            manifest.packed_grammar_layout()
        } else {
            None
        };
        Self {
            ladders,
            packed_grammar,
        }
    }

    pub fn ladder(
        &self,
        is_narrow: bool,
        batch_capacity: usize,
        token_capacity: usize,
        draft_tokens: usize,
    ) -> Option<&SplitLadder> {
        self.ladders.iter().find(|ladder| {
            ladder.is_narrow == is_narrow
                && ladder.batch_capacity == batch_capacity
                && ladder.token_capacity == token_capacity
                && ladder.draft_tokens == draft_tokens
        })
    }

    pub fn packed_grammar_layout(&self) -> Option<PackedGrammarLayout> {
        self.packed_grammar
    }

    /// Returns `(batch, drafts, width, packed, grammar_width)` for every split verification graph
    /// in this catalog that explicitly binds `packed_grammar_mask`.
    pub fn packed_grammar_shapes(&self) -> Vec<(usize, usize, usize, usize, usize)> {
        let Some(layout) = self.packed_grammar else {
            return Vec::new();
        };
        let mut shapes = Vec::new();
        for ladder in &self.ladders {
            let grammar_width = layout.width.min(ladder.token_capacity);
            if grammar_width <= 1 {
                continue;
            }
            for entry in &ladder.verifiers {
                if entry.binds_packed_grammar_mask {
                    shapes.push((
                        ladder.batch_capacity,
                        ladder.draft_tokens,
                        ladder.token_capacity,
                        entry.packed_token_capacity,
                        grammar_width,
                    ));
                }
            }
        }
        shapes
    }

    #[cfg(test)]
    pub fn packed_grammar_width(&self) -> usize {
        self.packed_grammar.map_or(0, |layout| layout.width)
    }

    #[cfg(test)]
    pub fn packed_grammar_width_for_family(&self, is_narrow: bool) -> usize {
        let Some(layout) = self.packed_grammar else {
            return 0;
        };
        let bound = self.ladders.iter().any(|ladder| {
            ladder.is_narrow == is_narrow
                && ladder
                    .verifiers
                    .iter()
                    .any(|entry| entry.binds_packed_grammar_mask)
        });
        if bound { layout.width } else { 0 }
    }
}

/// Computes cumulative per-position prefix survival probabilities across all active lanes,
/// sorted descending so greedy causal prefix allocation for any budget `P` simply sums the
/// top `P - live_lanes` values.
fn sorted_prefix_survivals(
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    draft_tokens: usize,
) -> Vec<f32> {
    let mut survivals = Vec::with_capacity(lane_ceilings.len().saturating_mul(draft_tokens));
    for (row, &ceiling) in lane_ceilings.iter().enumerate() {
        let max_drafts = ceiling.saturating_sub(1).min(draft_tokens);
        let Some(conf_row) = confidence.get(row) else {
            continue;
        };
        let mut cumulative = 1.0_f32;
        for &raw in conf_row.iter().take(max_drafts) {
            let p = if raw.is_finite() {
                raw.clamp(0.0, 1.0)
            } else {
                0.0
            };
            cumulative *= p;
            survivals.push(cumulative);
        }
    }
    survivals.sort_by(|a, b| b.total_cmp(a));
    survivals
}

/// Number of packed verification rows demanded by a rank's active lanes under cold
/// round-`t` confidence (base rows plus useful speculative prefixes above threshold).
pub(crate) fn demanded_verify_tokens(
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    draft_tokens: usize,
) -> usize {
    let live = lane_ceilings.len();
    if live == 0 {
        return 0;
    }
    let useful_drafts = sorted_prefix_survivals(confidence, lane_ceilings, draft_tokens)
        .into_iter()
        .take_while(|&p| p >= COLD_USEFUL_SURVIVAL_THRESHOLD)
        .count();
    live.saturating_add(useful_drafts)
}

/// Chooses the phase-2 verification graph from `ladder` given round-`t` proposal confidence,
/// active lane token ceilings, an upper packed-token budget `max_budget`, and measured
/// verifier durations (in nanoseconds, `None` or `Some(0)` when unmeasured).
///
/// When every eligible verifier in the ladder has a positive measured duration, selects the
/// rate-optimal verifier maximizing expected committed tokens per nanosecond (tie-breaking
/// toward smaller packed capacity). Otherwise picks the tightest verifier covering the
/// useful confidence prefix demand.
pub(crate) fn select_verify_entry<'a>(
    ladder: &'a SplitLadder,
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    max_budget: usize,
    duration_for: impl Fn(usize) -> Option<u64>,
) -> &'a SplitVerifyEntry {
    debug_assert!(!ladder.verifiers.is_empty());
    let eligible: Vec<&SplitVerifyEntry> = ladder
        .verifiers
        .iter()
        .filter(|entry| entry.packed_token_capacity <= max_budget)
        .collect();
    let candidates = if eligible.is_empty() {
        vec![&ladder.verifiers[0]]
    } else {
        eligible
    };
    let live = lane_ceilings.len();
    if live == 0 || candidates.len() == 1 {
        return candidates[0];
    }

    let survivals = sorted_prefix_survivals(confidence, lane_ceilings, ladder.draft_tokens);
    let max_possible = live.saturating_add(survivals.len());
    let mut prefix_sums = Vec::with_capacity(survivals.len() + 1);
    prefix_sums.push(0.0_f64);
    for &p in &survivals {
        let last = *prefix_sums.last().unwrap();
        prefix_sums.push(last + f64::from(p));
    }

    let measured: Vec<(&SplitVerifyEntry, u64)> = candidates
        .iter()
        .copied()
        .filter_map(|entry| {
            duration_for(entry.packed_token_capacity)
                .filter(|&ns| ns > 0)
                .map(|ns| (entry, ns))
        })
        .collect();
    if measured.len() == candidates.len() {
        let mut best = candidates[0];
        let mut best_rate = -1.0_f64;
        for (entry, ns) in measured {
            let extra = entry
                .packed_token_capacity
                .min(max_possible)
                .saturating_sub(live);
            let expected_tokens = live as f64 + prefix_sums[extra];
            let rate = expected_tokens / (ns as f64);
            if rate > best_rate
                || ((rate - best_rate).abs() <= f64::EPSILON
                    && entry.packed_token_capacity < best.packed_token_capacity)
            {
                best_rate = rate;
                best = entry;
            }
        }
        return best;
    }

    let useful = live
        + survivals
            .iter()
            .take_while(|&&p| p >= COLD_USEFUL_SURVIVAL_THRESHOLD)
            .count();
    let target = useful.min(max_possible);
    candidates
        .iter()
        .copied()
        .find(|entry| entry.packed_token_capacity >= target)
        .unwrap_or_else(|| *candidates.last().unwrap())
}

/// Selects a Phase-2 verifier entry inside a `HeteroSplit` wave by maximizing expected emitted
/// tokens per total wave makespan `max(verify_wave_ns(v), prefill_wave_ns)` over measured
/// eligible verifiers (`live <= packed_token_capacity <= max_budget`).
///
/// - When `prefill_wave_ns` is `None` or `0` (sibling prefill duration unmeasured), falls back
///   directly to the cold useful-survival selector (`select_verify_entry(..., |_| None)`).
/// - If the cold useful-survival baseline (`cold_entry`) has not yet been measured, returns
///   `cold_entry` once so the fleet calibrates its duration.
/// - Otherwise evaluates every measured eligible verifier (`verify_wave_ns > 0`), choosing the
///   highest `expected_tokens / max(verify_wave_ns, prefill_wave_ns)` (ties favor smaller
///   `packed_token_capacity`).
/// - If the best measured verifier finishes strictly faster than `prefill_wave_ns`, probes the
///   smallest unmeasured eligible verifier above it that strictly increases `expected_tokens`
///   so free drafts hidden behind long sibling prefills are harvested once calibrated.
pub(crate) fn select_hetero_verify_entry<'a>(
    ladder: &'a SplitLadder,
    confidence: &[Vec<f32>],
    lane_ceilings: &[usize],
    max_budget: usize,
    prefill_wave_ns: Option<u64>,
    verify_wave_duration_for: impl Fn(&SplitVerifyEntry) -> Option<u64>,
) -> &'a SplitVerifyEntry {
    let cold_entry = select_verify_entry(ladder, confidence, lane_ceilings, max_budget, |_| None);
    let Some(prefill_ns) = prefill_wave_ns.filter(|&ns| ns > 0) else {
        return cold_entry;
    };
    let live = lane_ceilings.len();
    if live == 0 {
        return cold_entry;
    }
    let eligible: Vec<&SplitVerifyEntry> = ladder
        .verifiers
        .iter()
        .filter(|entry| {
            entry.packed_token_capacity >= live && entry.packed_token_capacity <= max_budget
        })
        .collect();
    if eligible.len() <= 1 {
        return eligible.first().copied().unwrap_or(cold_entry);
    }
    if cold_entry.packed_token_capacity >= live
        && verify_wave_duration_for(cold_entry)
            .filter(|&ns| ns > 0)
            .is_none()
    {
        return cold_entry;
    }

    let survivals = sorted_prefix_survivals(confidence, lane_ceilings, ladder.draft_tokens);
    let max_possible = live.saturating_add(survivals.len());
    let mut prefix_sums = Vec::with_capacity(survivals.len() + 1);
    prefix_sums.push(0.0_f64);
    for &p in &survivals {
        let last = *prefix_sums.last().unwrap();
        prefix_sums.push(last + f64::from(p));
    }
    let expected_for = |entry: &SplitVerifyEntry| -> f64 {
        let extra = entry
            .packed_token_capacity
            .min(max_possible)
            .saturating_sub(live);
        live as f64 + prefix_sums[extra]
    };

    let mut best: Option<(&SplitVerifyEntry, u64, f64, f64)> = None;
    for &entry in &eligible {
        let Some(verify_ns) = verify_wave_duration_for(entry).filter(|&ns| ns > 0) else {
            continue;
        };
        let expected = expected_for(entry);
        let makespan_ns = verify_ns.max(prefill_ns);
        let rate = expected / (makespan_ns as f64);
        let replace = match best {
            None => true,
            Some((best_entry, _, _, best_rate)) => {
                rate > best_rate
                    || ((rate - best_rate).abs() <= f64::EPSILON
                        && entry.packed_token_capacity < best_entry.packed_token_capacity)
            }
        };
        if replace {
            best = Some((entry, verify_ns, expected, rate));
        }
    }

    let Some((best_entry, best_verify_ns, best_expected, _)) = best else {
        return cold_entry;
    };
    if best_verify_ns < prefill_ns
        && let Some(&probe) = eligible.iter().find(|&&entry| {
            entry.packed_token_capacity > best_entry.packed_token_capacity
                && verify_wave_duration_for(entry)
                    .filter(|&ns| ns > 0)
                    .is_none()
                && expected_for(entry) > best_expected + f64::EPSILON
        })
    {
        return probe;
    }
    best_entry
}

/// Adds phase-1 split proposal execution time onto phase-2 verification timing so scheduler
/// cost models learn the combined round cost.
pub(crate) fn merge_phase_timing(verify: &mut ExecutionTiming, proposal: ExecutionTiming) {
    for (dst, src) in verify.gpu_ns.iter_mut().zip(proposal.gpu_ns) {
        match (*dst, src) {
            (Some(v), Some(p)) => *dst = Some(v.saturating_add(p)),
            (None, Some(p)) => *dst = Some(p),
            _ => {}
        }
    }
    verify.wall_ns = verify.wall_ns.saturating_add(proposal.wall_ns);
}

/// Computes per-position `packed_grammar_mask` buffers for every active lane in `step` that
/// enforces a grammar mask on device.
pub(crate) fn build_packed_grammar_buffers<F>(
    layout: PackedGrammarLayout,
    step: &ScheduledStep,
    drafts: &[Vec<i32>],
    admissions: &[Option<Admission>],
    mut fill_slot: F,
) -> Result<Vec<(usize, Vec<i32>)>>
where
    F: FnMut(usize, &[i32], usize, &mut [i32]) -> Result<()>,
{
    let row_words = layout
        .width
        .checked_mul(layout.mask_words)
        .ok_or("packed grammar mask row extent overflow")?;
    let mut rows = Vec::new();
    for (row, lane) in step.lanes.iter().enumerate() {
        let slot = lane.request.slot as usize;
        if !admissions
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|admission| admission.grammar.mask().is_some())
        {
            continue;
        }
        let draft_row = drafts
            .get(row)
            .ok_or("split proposal drafts do not cover active lane row")?;
        let mut mask = vec![0i32; row_words];
        fill_slot(slot, draft_row, lane.tokens, &mut mask)?;
        rows.push((row, mask));
    }
    Ok(rows)
}

/// Borrows owned `(row, mask)` pairs as [`PackedGrammarRow`] slices for input staging.
pub(crate) fn borrow_packed_grammar_rows(rows: &[(usize, Vec<i32>)]) -> Vec<PackedGrammarRow<'_>> {
    rows.iter()
        .map(|(row, mask)| PackedGrammarRow {
            row: *row,
            mask: mask.as_slice(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::{BufferDescriptor, Dtype, GraphDescriptor, GraphKind, InputBinding},
        model::{AdmissionGrammar, PromptData, SamplingParameters},
        scheduler::{RequestHandle, ScheduledLane},
    };

    fn verify_entry(
        graph_index: usize,
        packed_token_capacity: usize,
        binds_mask: bool,
    ) -> SplitVerifyEntry {
        SplitVerifyEntry {
            graph_index,
            packed_token_capacity,
            binds_packed_grammar_mask: binds_mask,
        }
    }

    #[test]
    fn select_verify_cold_picks_tightest_budget_covering_useful_prefixes() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 1,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 2, true),
                verify_entry(2, 4, true),
                verify_entry(3, 8, true),
            ],
        };
        // Low confidence: only draft 0 above 0.25 -> live(1) + 1 = 2 -> P=2.
        let low = vec![vec![0.8, 0.2, 0.1, 0.1, 0.1, 0.1, 0.1]];
        assert_eq!(
            select_verify_entry(&ladder, &low, &[8], usize::MAX, |_| None).packed_token_capacity,
            2
        );
        // Medium confidence: drafts 0,1,2 survive above 0.25 -> live(1) + 3 = 4 -> P=4.
        let mid = vec![vec![0.9, 0.9, 0.8, 0.1, 0.1, 0.1, 0.1]];
        assert_eq!(
            select_verify_entry(&ladder, &mid, &[8], usize::MAX, |_| None).packed_token_capacity,
            4
        );
        // High confidence: all 7 drafts survive above 0.25 -> live(1) + 7 = 8 -> P=8.
        let high = vec![vec![0.95; 7]];
        assert_eq!(
            select_verify_entry(&ladder, &high, &[8], usize::MAX, |_| None).packed_token_capacity,
            8
        );
        // Budget cap respected.
        assert_eq!(
            select_verify_entry(&ladder, &high, &[8], 4, |_| None).packed_token_capacity,
            4
        );
        // Zero live rows always chooses smallest verifier.
        assert_eq!(
            select_verify_entry(&ladder, &high, &[], usize::MAX, |_| None).packed_token_capacity,
            2
        );
    }

    #[test]
    fn select_verify_warm_picks_rate_optimal_verifier() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 1,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 2, true),
                verify_entry(2, 4, true),
                verify_entry(3, 8, true),
            ],
        };
        // Marginal cumulative survivals: [0.9, 0.81, 0.729, 0.0729, ...]
        // E(2) = 1.9, E(4) = 3.439, E(8) ~ 3.52
        let conf = vec![vec![0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1]];
        // Durations: P=2 -> 1000ns (rate 1.9e-3), P=4 -> 1100ns (rate 3.13e-3), P=8 -> 1500ns (rate 2.35e-3)
        let chosen = select_verify_entry(&ladder, &conf, &[8], usize::MAX, |p| match p {
            2 => Some(1000),
            4 => Some(1100),
            8 => Some(1500),
            _ => None,
        });
        assert_eq!(chosen.packed_token_capacity, 4);
    }

    #[test]
    fn select_hetero_verify_entry_prefers_short_makespan_and_harvests_free_long_prefill_drafts() {
        let ladder = SplitLadder {
            is_narrow: false,
            batch_capacity: 64,
            token_capacity: 8,
            draft_tokens: 7,
            proposal_graph: 0,
            verifiers: vec![
                verify_entry(1, 64, true),
                verify_entry(2, 109, true),
                verify_entry(3, 182, true),
                verify_entry(4, 395, true),
                verify_entry(5, 512, true),
            ],
        };
        // 64 lanes with 5 drafts surviving above 0.25 (cold useful count = 64 + 320 = 384 -> P=395),
        // plus 2 deeper low-probability drafts (depths 5..7) so P=512 adds positive expected tokens.
        // Marginal gain from P=182 -> P=395 is small compared to jumping from 90 ms to 145 ms.
        let confidence = vec![vec![0.92, 0.85, 0.55, 0.35, 0.28, 0.10, 0.05]; 64];
        let ceilings = vec![8; 64];

        // 1. Unmeasured sibling prefill (`None` or `Some(0)`) falls back to cold useful-survival (P=395).
        assert_eq!(
            select_hetero_verify_entry(&ladder, &confidence, &ceilings, 512, None, |_| Some(100))
                .packed_token_capacity,
            395
        );
        assert_eq!(
            select_hetero_verify_entry(&ladder, &confidence, &ceilings, 512, Some(0), |_| Some(100))
                .packed_token_capacity,
            395
        );

        // 2. Partial-measured ladder (P=64 and P=512 unmeasured, P=109/182/395 measured):
        //    Behind a SHORT sibling suffix prefill (62 ms wave), P=182 (90 ms) beats P=395 (145 ms)
        //    on expected_tokens / max(verify_ns, prefill_ns) and does NOT probe P=512.
        let partial_times = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            395 => Some(145_000_000),
            _ => None,
        };
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(62_000_000),
                partial_times,
            )
            .packed_token_capacity,
            182
        );

        // 3. Behind a LONG sibling prefill (185 ms wave), P=395 (145 ms < 185 ms) beats P=182,
        //    and because P=395 finishes strictly before 185 ms while P=512 is unmeasured and adds
        //    positive expected drafts, it probes P=512 once.
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(185_000_000),
                partial_times,
            )
            .packed_token_capacity,
            512
        );

        // 4. Once P=512 is measured at 170 ms (<= 185 ms), P=512 wins permanently behind the 185 ms
        //    long prefill, while P=182 still wins behind the 62 ms short prefill.
        let full_times = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            395 => Some(145_000_000),
            512 => Some(170_000_000),
            _ => None,
        };
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(185_000_000),
                full_times,
            )
            .packed_token_capacity,
            512
        );
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(62_000_000),
                full_times,
            )
            .packed_token_capacity,
            182
        );

        // 5. If cold_entry (P=395) itself is unmeasured, select_hetero_verify_entry returns
        //    cold_entry once to calibrate it instead of ignoring it.
        let missing_cold = |entry: &SplitVerifyEntry| match entry.packed_token_capacity {
            109 => Some(70_000_000),
            182 => Some(90_000_000),
            _ => None,
        };
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                512,
                Some(62_000_000),
                missing_cold,
            )
            .packed_token_capacity,
            395
        );

        // 6. If higher unmeasured rung adds zero marginal drafts (max_possible <= 395), do not probe it.
        let capped_ceilings = vec![6; 64]; // max_possible = 64 + 64*5 = 384 <= 395
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &capped_ceilings,
                512,
                Some(185_000_000),
                partial_times,
            )
            .packed_token_capacity,
            395
        );

        // 7. Budget cap is strictly respected.
        assert_eq!(
            select_hetero_verify_entry(
                &ladder,
                &confidence,
                &ceilings,
                182,
                Some(185_000_000),
                full_times,
            )
            .packed_token_capacity,
            182
        );
    }

    #[test]
    fn split_catalog_isolates_wide_and_narrow_ladders_and_packed_grammar() {
        let make_graph = |name: &str,
                          handle: usize,
                          packed: usize,
                          conf: usize,
                          bind_mask: bool| {
            GraphDescriptor {
                name: name.into(),
                kind: GraphKind::Speculative,
                handle,
                batch_capacity: 1,
                token_capacity: 8,
                prefill_capacity: 0,
                packed_token_capacity: packed,
                draft_tokens: 7,
                confidence_width: conf,
                sampling_mode: crate::execution::SamplingMode::General,
                estimated_duration_ns: 0,
                input_bindings: if bind_mask {
                    vec![InputBinding {
                        buffer_name: "packed_grammar_mask".into(),
                        host_offset: 0,
                        nbytes: 8 * 2 * 4,
                    }]
                } else {
                    vec![]
                },
                tuned_bindings: vec![],
            }
        };
        let mut manifest = ExecutionManifest {
            abi_version: crate::execution::ABI_VERSION,
            context: 1,
            device: 0,
            max_active: 4,
            input_frame_bytes: 16,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: 8,
            async_transfers: None,
            buffers: vec![
                BufferDescriptor {
                    name: "packed_grammar_drafts".into(),
                    address: 0x1000,
                    nbytes: 4 * 7 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![4, 7],
                    strides: vec![7, 1],
                },
                BufferDescriptor {
                    name: "packed_grammar_mask".into(),
                    address: 0x2000,
                    nbytes: 4 * 8 * 2 * 4,
                    dtype: Dtype::Int32,
                    shape: vec![4, 8, 2],
                    strides: vec![16, 2, 1],
                },
            ],
            graphs: vec![
                make_graph("packed-proposal1x8-drafts7", 1, 1, 7, false),
                make_graph("packed-verify1x8-drafts7-tokens8", 2, 8, 0, true),
                make_graph("packed-verify1x8-drafts7-tokens2", 3, 2, 0, true),
                make_graph("narrow-packed-proposal1x8-drafts7", 4, 1, 7, false),
                make_graph("narrow-packed-verify1x8-drafts7-tokens4", 5, 4, 0, false),
                make_graph("narrow-packed-verify1x8-drafts7-tokens8", 6, 8, 0, false),
            ],
            tuning_graphs: vec![],
            peer_copy_graphs: vec![],
            engram: None,
            offload: None,
            cache: None,
            collectives: None,
            persistent_workers: vec![],
        };
        let catalog = SplitCatalog::from_manifest(&manifest);
        assert_eq!(catalog.packed_grammar_width(), 8);
        assert_eq!(catalog.packed_grammar_width_for_family(false), 8);
        assert_eq!(catalog.packed_grammar_width_for_family(true), 0);

        let wide = catalog.ladder(false, 1, 8, 7).expect("wide ladder");
        assert!(!wide.is_narrow);
        assert_eq!(wide.proposal_graph, 0);
        assert_eq!(
            wide.verifiers
                .iter()
                .map(|v| (v.graph_index, v.packed_token_capacity, v.binds_packed_grammar_mask))
                .collect::<Vec<_>>(),
            vec![(2, 2, true), (1, 8, true)]
        );

        let narrow = catalog.ladder(true, 1, 8, 7).expect("narrow ladder");
        assert!(narrow.is_narrow);
        assert_eq!(narrow.proposal_graph, 3);
        assert_eq!(
            narrow
                .verifiers
                .iter()
                .map(|v| (v.graph_index, v.packed_token_capacity, v.binds_packed_grammar_mask))
                .collect::<Vec<_>>(),
            vec![(4, 4, false), (5, 8, false)]
        );

        // Family-scoped construction isolates packed_grammar_shapes per family.
        let wide_only = SplitCatalog::from_manifest_family(&manifest, false);
        assert_eq!(wide_only.packed_grammar_width(), 8);
        assert_eq!(
            wide_only.packed_grammar_shapes(),
            vec![(1, 7, 8, 2, 8), (1, 7, 8, 8, 8)]
        );
        assert!(wide_only.ladder(true, 1, 8, 7).is_none());

        let narrow_only = SplitCatalog::from_manifest_family(&manifest, true);
        assert_eq!(narrow_only.packed_grammar_width(), 0);
        assert!(narrow_only.packed_grammar_shapes().is_empty());
        assert!(narrow_only.ladder(false, 1, 8, 7).is_none());
        assert!(narrow_only.ladder(true, 1, 8, 7).is_some());

        // Without packed_grammar_mask bound on any verifier, packed_grammar_shapes is empty.
        for g in &mut manifest.graphs {
            g.input_bindings.clear();
        }
        let catalog_no_mask = SplitCatalog::from_manifest(&manifest);
        assert_eq!(catalog_no_mask.packed_grammar_width(), 0);
        assert!(catalog_no_mask.packed_grammar_shapes().is_empty());
        assert!(catalog_no_mask.ladder(false, 1, 8, 7).is_some());
        assert!(catalog_no_mask.ladder(true, 1, 8, 7).is_some());
    }

    #[test]
    fn build_packed_grammar_buffers_stages_only_constrained_lanes_and_merges_timing() {
        let layout = PackedGrammarLayout {
            batch_capacity: 2,
            draft_depth: 3,
            width: 4,
            mask_words: 2,
        };
        let step = ScheduledStep {
            draft_tokens: 3,
            kind: GraphKind::Speculative,
            batch_capacity: 2,
            token_capacity: 4,
            packed_token_capacity: 4,
            mixed: None,
            lanes: vec![
                ScheduledLane {
                    request: RequestHandle {
                        slot: 0,
                        generation: 1,
                    },
                    start_position: 4,
                    tokens: 4,
                },
                ScheduledLane {
                    request: RequestHandle {
                        slot: 1,
                        generation: 1,
                    },
                    start_position: 4,
                    tokens: 3,
                },
            ],
            requires_feedback: true,
        };
        let make_admission = |slot: u32, grammar: AdmissionGrammar| Admission {
            handle: RequestHandle {
                slot,
                generation: 1,
            },
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 8,
            prompt: vec![1, 2, 3, 4],
            data: PromptData::default(),
            grammar,
            ignore_eos: false,
            prompt_logprobs: false,
        };
        let admissions = vec![
            Some(make_admission(0, AdmissionGrammar::Disabled)),
            Some(make_admission(1, AdmissionGrammar::Masked(vec![0x55, 0x00]))),
        ];
        let drafts = vec![vec![10, 11, 12], vec![20, 21, 22]];
        let rows = build_packed_grammar_buffers(
            layout,
            &step,
            &drafts,
            &admissions,
            |slot, draft_row, limit, out| {
                assert_eq!(slot, 1);
                assert_eq!(draft_row, &[20, 21, 22]);
                assert_eq!(limit, 3);
                out.fill(0x0f);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 1);
        assert_eq!(rows[0].1, vec![0x0f; 8]);
        let borrowed = borrow_packed_grammar_rows(&rows);
        assert_eq!(borrowed.len(), 1);
        assert_eq!(borrowed[0].row, 1);
        assert_eq!(borrowed[0].mask, rows[0].1.as_slice());

        // Short draft rows fail closed for constrained lanes.
        let err = build_packed_grammar_buffers(
            layout,
            &step,
            &drafts[..1],
            &admissions,
            |_, _, _, _| Ok(()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("packed") || err.to_string().contains("drafts"));

        // Timing merge adds proposal GPU + wall nanoseconds into verification timing.
        let mut verify = ExecutionTiming::default();
        verify.gpu_ns[0] = Some(200);
        verify.wall_ns = 300;
        let mut proposal = ExecutionTiming::default();
        proposal.gpu_ns[0] = Some(50);
        proposal.gpu_ns[1] = Some(75);
        proposal.wall_ns = 100;
        merge_phase_timing(&mut verify, proposal);
        assert_eq!(verify.gpu_ns[0], Some(250));
        assert_eq!(verify.gpu_ns[1], Some(75));
        assert_eq!(verify.wall_ns, 400);
    }
}
