/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native data-parallel / expert-parallel (DP-EP) catalog, prefix-affinity router,
//! lockstep wave election, and cross-rank coordinator.

use std::{
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};

use crate::{
    Error, Result,
    execution::{CollectiveClass, ExecutionManifest, GraphKind, SamplingMode},
    model::ParallelismContract,
};

/// Maximum number of leading prompt tokens hashed for prefix-affinity rank routing.
const ROUTER_PREFIX_HASH_TOKENS: usize = 64;
/// Maximum allowed load skew (`preferred_load - min_load`) before affinity falls back
/// to the least-loaded rank.
const ROUTER_MAX_SKEW: usize = 2;
/// Maximum consecutive waves a ready prefill may be deferred behind decode.
const MAX_PREFILL_WAIT_WAVES: usize = 3;
/// Maximum consecutive waves ready decode may be deferred behind prefill.
const MAX_DECODE_WAIT_WAVES: usize = 2;

/// Per-graph collective metadata derived solely from [`ExecutionManifest`] and
/// [`ParallelismContract`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DpEpGraphInfo {
    pub index: usize,
    pub kind: GraphKind,
    pub collective_class: CollectiveClass,
    pub batch_capacity: usize,
    pub token_capacity: usize,
    pub packed_token_capacity: usize,
    pub prefill_capacity: usize,
    pub confidence_width: usize,
    pub draft_tokens: usize,
    pub effective_tokens: usize,
    pub single_strip: bool,
    pub packed_prefill: bool,
    pub is_narrow: bool,
}

/// Manifest-derived DP-EP graph catalog shared by every rank thread.
#[derive(Clone, Debug)]
pub(crate) struct DpEpCatalog {
    pub world_size: usize,
    pub ep_hetero_recv_tokens: usize,
    pub ep_max_local_tokens: usize,
    pub dp_ep_narrow_max_fleet_concurrency: usize,
    pub graphs: Vec<DpEpGraphInfo>,
    pub wide_indices: Vec<usize>,
    pub narrow_indices: Vec<usize>,
    pub zero_live_full_main: Option<usize>,
    pub zero_live_encoder: Option<usize>,
    /// True when the wide catalog contains at least one packed `Prefill` graph with no
    /// matching wide packed `TerminalPrefill` twin of the same `(B, W, P)` geometry.
    pub has_standalone_packed_prefill: bool,
    /// Pre-sorted wide single-lane `Prefill` graph indices ascending by `(token_capacity, index)`.
    pub single_prefill_indices: Vec<usize>,
    /// Pre-sorted wide single-lane `TerminalPrefill` graph indices ascending by `(token_capacity, index)`.
    pub single_terminal_prefill_indices: Vec<usize>,
    /// Wide packed `Prefill` graph indices (`batch_capacity >= 2`).
    pub packed_prefill_indices: Vec<usize>,
    /// Wide packed `TerminalPrefill` graph indices (`batch_capacity >= 2`).
    pub packed_terminal_prefill_indices: Vec<usize>,
    /// Wide `Decode` graph indices.
    pub decode_indices: Vec<usize>,
    /// Wide `Speculative` graph indices.
    pub speculative_indices: Vec<usize>,
    /// Wide width-one `Speculative` graph indices sorted ascending by `(batch_capacity, index)`.
    pub width_one_speculative_indices: Vec<usize>,
}

impl DpEpCatalog {
    pub fn from_manifest(
        manifest: &ExecutionManifest,
        parallelism: ParallelismContract,
    ) -> Result<Self> {
        let ParallelismContract::DpEp {
            world_size,
            ep_hetero_recv_tokens,
            ep_max_local_tokens,
            dp_ep_narrow_max_fleet_concurrency,
        } = parallelism
        else {
            return Err("DP-EP catalog requires a DP-EP parallelism contract".into());
        };
        parallelism.validate()?;
        let mut graphs = Vec::with_capacity(manifest.graphs.len());
        let mut wide_indices = Vec::new();
        let mut narrow_indices = Vec::new();
        for (index, graph) in manifest.graphs.iter().enumerate() {
            // Compile-time guard: DP-EP wave election assumes general sampling graphs.
            // Any future non-General variant must be explicitly handled or rejected here.
            match graph.sampling_mode {
                SamplingMode::General => {}
            }
            let collective_class = manifest.collective_class(graph);
            let packed_prefill =
                matches!(graph.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    && graph.batch_capacity >= 2
                    && graph.packed_token_capacity > 0;
            let effective_tokens = graph.packed_tokens();
            // Derive single-strip eligibility solely from prepared metadata; fail closed
            // when strip capacity is undeclared (`ep_max_local_tokens == 0`).
            let single_strip = ep_max_local_tokens > 0 && effective_tokens <= ep_max_local_tokens;
            let is_narrow = graph.is_narrow();
            if is_narrow {
                narrow_indices.push(index);
            } else {
                wide_indices.push(index);
            }
            graphs.push(DpEpGraphInfo {
                index,
                kind: graph.kind,
                collective_class,
                batch_capacity: graph.batch_capacity,
                token_capacity: graph.token_capacity,
                packed_token_capacity: graph.packed_token_capacity,
                prefill_capacity: graph.prefill_capacity,
                confidence_width: graph.confidence_width,
                draft_tokens: graph.draft_tokens,
                effective_tokens,
                single_strip,
                packed_prefill,
                is_narrow,
            });
        }
        if dp_ep_narrow_max_fleet_concurrency > 0 && narrow_indices.is_empty() {
            return Err("dual-catalog DP-EP deployment declares dp_ep_narrow_max_fleet_concurrency > 0 but has no narrow-* graphs".into());
        }
        if dp_ep_narrow_max_fleet_concurrency == 0 && !narrow_indices.is_empty() {
            return Err("pure DP-EP deployment contains narrow-* graphs without dp_ep_narrow_max_fleet_concurrency > 0".into());
        }
        let zero_live_full_main = graphs
            .iter()
            .filter(|g| {
                !g.is_narrow
                    && g.kind != GraphKind::ScoredPrefill
                    && g.collective_class == CollectiveClass::FullMainOnly
                    && g.single_strip
            })
            .min_by_key(|g| (g.effective_tokens, g.batch_capacity, g.index))
            .map(|g| g.index);
        let zero_live_encoder = graphs
            .iter()
            .filter(|g| {
                !g.is_narrow
                    && g.kind != GraphKind::ScoredPrefill
                    && g.collective_class == CollectiveClass::EncoderOnly
                    && g.single_strip
            })
            .min_by_key(|g| (g.effective_tokens, g.batch_capacity, g.index))
            .map(|g| g.index);

        let mut single_prefill_indices = Vec::new();
        let mut single_terminal_prefill_indices = Vec::new();
        let mut packed_prefill_indices = Vec::new();
        let mut packed_terminal_prefill_indices = Vec::new();
        let mut decode_indices = Vec::new();
        let mut speculative_indices = Vec::new();
        let mut width_one_speculative_indices = Vec::new();
        for g in &graphs {
            if g.is_narrow {
                continue;
            }
            match g.kind {
                GraphKind::Prefill if g.packed_prefill => packed_prefill_indices.push(g.index),
                GraphKind::Prefill if g.batch_capacity == 1 => single_prefill_indices.push(g.index),
                GraphKind::TerminalPrefill if g.packed_prefill => {
                    packed_terminal_prefill_indices.push(g.index);
                }
                GraphKind::TerminalPrefill if g.batch_capacity == 1 => {
                    single_terminal_prefill_indices.push(g.index);
                }
                GraphKind::Decode => decode_indices.push(g.index),
                GraphKind::Speculative => {
                    speculative_indices.push(g.index);
                    if g.token_capacity == 1 {
                        width_one_speculative_indices.push(g.index);
                    }
                }
                _ => {}
            }
        }
        single_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        single_terminal_prefill_indices.sort_by_key(|&idx| (graphs[idx].token_capacity, idx));
        width_one_speculative_indices.sort_by_key(|&idx| (graphs[idx].batch_capacity, idx));

        let has_standalone_packed_prefill = packed_prefill_indices.iter().any(|&idx| {
            let g = &graphs[idx];
            !packed_terminal_prefill_indices.iter().any(|&twin_idx| {
                let twin = &graphs[twin_idx];
                twin.batch_capacity == g.batch_capacity
                    && twin.token_capacity == g.token_capacity
                    && twin.packed_token_capacity == g.packed_token_capacity
            })
        });

        Ok(Self {
            world_size,
            ep_hetero_recv_tokens,
            ep_max_local_tokens,
            dp_ep_narrow_max_fleet_concurrency,
            graphs,
            wide_indices,
            narrow_indices,
            zero_live_full_main,
            zero_live_encoder,
            has_standalone_packed_prefill,
            single_prefill_indices,
            single_terminal_prefill_indices,
            packed_prefill_indices,
            packed_terminal_prefill_indices,
            decode_indices,
            speculative_indices,
            width_one_speculative_indices,
        })
    }

    pub fn is_dual_catalog(&self) -> bool {
        self.dp_ep_narrow_max_fleet_concurrency > 0
    }

    pub fn graph(&self, index: usize) -> &DpEpGraphInfo {
        &self.graphs[index]
    }

    pub fn single_prefill_indices_for(&self, kind: GraphKind) -> &[usize] {
        match kind {
            GraphKind::Prefill => &self.single_prefill_indices,
            GraphKind::TerminalPrefill => &self.single_terminal_prefill_indices,
            _ => &[],
        }
    }

    pub fn packed_prefill_indices_for(&self, kind: GraphKind) -> &[usize] {
        match kind {
            GraphKind::Prefill => &self.packed_prefill_indices,
            GraphKind::TerminalPrefill => &self.packed_terminal_prefill_indices,
            _ => &[],
        }
    }

    pub fn zero_live_for_class(&self, class: CollectiveClass) -> Option<usize> {
        match class {
            CollectiveClass::FullMainOnly => self.zero_live_full_main,
            CollectiveClass::EncoderOnly => self.zero_live_encoder,
            _ => None,
        }
    }

    pub fn smallest_width_one_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 {
            return None;
        }
        self.width_one_speculative_indices
            .iter()
            .copied()
            .find(|&idx| self.graphs[idx].batch_capacity >= lanes)
            .or_else(|| self.width_one_speculative_indices.last().copied())
    }

    #[allow(dead_code)]
    pub fn narrow_resume_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 || !self.is_dual_catalog() {
            return None;
        }
        self.narrow_indices
            .iter()
            .map(|&idx| &self.graphs[idx])
            .filter(|g| g.kind == GraphKind::Resume && g.batch_capacity >= lanes)
            .min_by_key(|g| (g.batch_capacity, g.index))
            .map(|g| g.index)
    }

    #[allow(dead_code)]
    pub fn narrow_speculative_width_one_for(&self, lanes: usize) -> Option<usize> {
        if lanes == 0 || !self.is_dual_catalog() {
            return None;
        }
        self.narrow_indices
            .iter()
            .map(|&idx| &self.graphs[idx])
            .filter(|g| {
                g.kind == GraphKind::Speculative
                    && g.token_capacity == 1
                    && g.batch_capacity >= lanes
            })
            .min_by_key(|g| (g.batch_capacity, g.index))
            .map(|g| g.index)
    }
}

/// Deterministic FNV-1a 64-bit hash over the leading prompt prefix tokens.
fn prefix_hash(tokens: &[u32]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &token in tokens.iter().take(ROUTER_PREFIX_HASH_TOKENS) {
        for byte in token.to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// Prefix-affinity request router with bounded load-skew override for DP-EP fleets.
pub(crate) struct DpRouter {
    world_size: usize,
    max_active_per_rank: usize,
    loads: Mutex<Vec<usize>>,
}

/// RAII token tracking one admitted/queued request's occupancy on a DP-EP rank.
pub(crate) struct RankLoadGuard {
    router: Arc<DpRouter>,
    rank: usize,
}

impl Drop for RankLoadGuard {
    fn drop(&mut self) {
        self.router.release(self.rank);
    }
}

impl DpRouter {
    pub fn new(world_size: usize, max_active_per_rank: usize) -> Self {
        assert!(world_size >= 2);
        Self {
            world_size,
            max_active_per_rank,
            loads: Mutex::new(vec![0; world_size]),
        }
    }

    fn reserve_rank(&self, prompt_tokens: &[u32], count: usize) -> usize {
        let preferred = (prefix_hash(prompt_tokens) as usize) % self.world_size;
        let mut loads = self.loads.lock().unwrap_or_else(|e| e.into_inner());
        let min_load = *loads.iter().min().unwrap();
        let chosen = if loads[preferred] <= min_load.saturating_add(ROUTER_MAX_SKEW)
            && loads[preferred].saturating_add(count) <= self.max_active_per_rank
        {
            preferred
        } else {
            let mut best = preferred;
            let mut best_load = loads[preferred];
            for offset in 1..self.world_size {
                let candidate = (preferred + offset) % self.world_size;
                if loads[candidate] < best_load {
                    best = candidate;
                    best_load = loads[candidate];
                }
            }
            best
        };
        loads[chosen] = loads[chosen].saturating_add(count);
        chosen
    }

    pub fn route(self: &Arc<Self>, prompt_tokens: &[u32]) -> (usize, RankLoadGuard) {
        let chosen = self.reserve_rank(prompt_tokens, 1);
        (
            chosen,
            RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
            },
        )
    }

    pub fn route_group(
        self: &Arc<Self>,
        prompt_tokens: &[u32],
        count: usize,
    ) -> (usize, Vec<RankLoadGuard>) {
        let chosen = self.reserve_rank(prompt_tokens, count);
        let guards = (0..count)
            .map(|_| RankLoadGuard {
                router: Arc::clone(self),
                rank: chosen,
            })
            .collect();
        (chosen, guards)
    }

    fn release(&self, rank: usize) {
        let mut loads = self.loads.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = loads.get_mut(rank) {
            *count = count.saturating_sub(1);
        }
    }

    #[cfg(test)]
    pub fn loads(&self) -> Vec<usize> {
        self.loads.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// A rank's candidate decode or fused speculative graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeProposal {
    pub graph_index: usize,
    pub lanes: usize,
}

/// A rank's candidate prefill (single-lane or packed multi-request) graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillProposal {
    pub graph_index: usize,
    pub lanes: usize,
    pub work_tokens: usize,
    pub packed: bool,
}

/// Collective work offered by one rank entering a DP-EP wave barrier.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DpEpRankProposal {
    pub decode: Option<DecodeProposal>,
    pub width_one_decode: Option<DecodeProposal>,
    pub prefill: Option<PrefillProposal>,
    pub prefill_wait_waves: usize,
    pub decode_wait_waves: usize,
}

/// Per-rank graph assignment within a heterogeneous same-class collective wave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DpEpRankAction {
    Prefill { graph_index: usize, packed: bool },
    SpecWidthOne { graph_index: usize },
    ZeroLive { graph_index: usize },
}

impl DpEpRankAction {
    pub fn graph_index(self) -> usize {
        match self {
            Self::Prefill { graph_index, .. }
            | Self::SpecWidthOne { graph_index }
            | Self::ZeroLive { graph_index } => graph_index,
        }
    }
}

/// World-agreed collective wave decision broadcast identically to all `W` ranks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DpEpWaveDecision {
    /// Clean fleet shutdown at a wave boundary with zero stranded collectives.
    Stop,
    /// No rank has collective work ready; wait cooperatively on the coordinator condvar.
    Idle,
    /// Deadlock-free heterogeneous wave where every rank launches a single-strip graph of
    /// identical `class` (`FullMainOnly` or `EncoderOnly`) and fleet tokens fit within
    /// `ep_hetero_recv_tokens`.
    Hetero {
        class: CollectiveClass,
        actions: Vec<DpEpRankAction>,
    },
    /// Homogeneous collective wave where every rank launches `graph_index` (active ranks
    /// pack live lanes, idle ranks pack zero-live).
    Homogeneous { graph_index: usize },
}

/// Pure, deterministic fleet wave election across all `W` rank proposals.
pub(crate) fn decide_dp_ep_wave(
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    stop: bool,
) -> DpEpWaveDecision {
    if stop {
        return DpEpWaveDecision::Stop;
    }
    let any_prefill = proposals.iter().any(|p| p.prefill.is_some());
    let any_decode = proposals.iter().any(|p| p.decode.is_some());
    if !any_prefill && !any_decode {
        return DpEpWaveDecision::Idle;
    }

    let max_prefill_wait = proposals
        .iter()
        .filter(|p| p.prefill.is_some())
        .map(|p| p.prefill_wait_waves)
        .max()
        .unwrap_or(0);
    let max_decode_wait = proposals
        .iter()
        .filter(|p| p.decode.is_some())
        .map(|p| p.decode_wait_waves)
        .max()
        .unwrap_or(0);

    let prefill_starved = max_prefill_wait >= MAX_PREFILL_WAIT_WAVES;
    let decode_starved = max_decode_wait >= MAX_DECODE_WAIT_WAVES;
    // Prefer prefill while decode is within its wait bound. Once decode reaches
    // MAX_DECODE_WAIT_WAVES, yield to decode unless a waiting prefill has strictly
    // more excess wait beyond its own bound, guaranteeing bounded alternation.
    let choose_prefill = any_prefill
        && (!any_decode
            || !decode_starved
            || (prefill_starved
                && max_prefill_wait - MAX_PREFILL_WAIT_WAVES
                    > max_decode_wait - MAX_DECODE_WAIT_WAVES));

    if choose_prefill {
        let (_win_rank, _win_wait, win_prefill) = proposals
            .iter()
            .enumerate()
            .filter_map(|(r, p)| p.prefill.map(|pf| (r, p.prefill_wait_waves, pf)))
            .max_by_key(|&(rank, wait, pf)| {
                let info = catalog.graph(pf.graph_index);
                let starved = wait >= MAX_PREFILL_WAIT_WAVES;
                (
                    starved,
                    if starved { wait } else { 0 },
                    pf.packed && pf.lanes > 1,
                    pf.work_tokens,
                    info.collective_class == CollectiveClass::FullMainOnly,
                    std::cmp::Reverse(rank),
                )
            })
            .unwrap();
        let win_info = catalog.graph(win_prefill.graph_index);
        let win_class = win_info.collective_class;

        if catalog.ep_hetero_recv_tokens > 0
            && catalog.ep_max_local_tokens > 0
            && win_info.single_strip
            && matches!(
                win_class,
                CollectiveClass::FullMainOnly | CollectiveClass::EncoderOnly
            )
            && let Some(zero_graph) = catalog.zero_live_for_class(win_class)
        {
            let mut actions = Vec::with_capacity(proposals.len());
            let mut total_tokens = 0usize;
            for prop in proposals {
                let action = if let Some(pf) = prop.prefill
                    && catalog.graph(pf.graph_index).collective_class == win_class
                    && catalog.graph(pf.graph_index).single_strip
                {
                    DpEpRankAction::Prefill {
                        graph_index: pf.graph_index,
                        packed: pf.packed,
                    }
                } else if win_class == CollectiveClass::FullMainOnly
                    && let Some(w1) = prop.width_one_decode
                    && catalog.graph(w1.graph_index).collective_class
                        == CollectiveClass::FullMainOnly
                    && catalog.graph(w1.graph_index).single_strip
                {
                    DpEpRankAction::SpecWidthOne {
                        graph_index: w1.graph_index,
                    }
                } else {
                    DpEpRankAction::ZeroLive {
                        graph_index: zero_graph,
                    }
                };
                total_tokens = total_tokens
                    .saturating_add(catalog.graph(action.graph_index()).effective_tokens);
                actions.push(action);
            }
            if total_tokens <= catalog.ep_hetero_recv_tokens {
                return DpEpWaveDecision::Hetero {
                    class: win_class,
                    actions,
                };
            }
        }
        return DpEpWaveDecision::Homogeneous {
            graph_index: win_prefill.graph_index,
        };
    }

    let win_decode = proposals
        .iter()
        .enumerate()
        .filter_map(|(r, p)| p.decode.map(|d| (r, p.decode_wait_waves, d)))
        .max_by_key(|&(rank, wait, d)| {
            let info = catalog.graph(d.graph_index);
            let starved = wait >= MAX_DECODE_WAIT_WAVES;
            (
                starved,
                if starved { wait } else { 0 },
                info.batch_capacity,
                info.token_capacity,
                info.packed_token_capacity,
                std::cmp::Reverse(rank),
            )
        })
        .map(|(_, _, d)| d.graph_index)
        .unwrap();
    DpEpWaveDecision::Homogeneous {
        graph_index: win_decode,
    }
}

struct CoordState {
    aborted: Option<Error>,
    wake_epoch: u64,
    startup_generation: u64,
    startup_arrived: usize,
    startup_arrived_ranks: Vec<bool>,
    wave_generation: u64,
    wave_arrived: usize,
    wave_proposals: Vec<Option<DpEpRankProposal>>,
    wave_decision: Option<(u64, DpEpWaveDecision)>,
}

/// Lockstep cross-rank barrier and cooperative wake coordinator for in-process DP-EP ranks.
pub(crate) struct DpEpCoordinator {
    catalog: DpEpCatalog,
    state: Mutex<CoordState>,
    condvar: Condvar,
    aborted: AtomicBool,
    wave_waiters: AtomicUsize,
}

impl DpEpCoordinator {
    pub fn new(catalog: DpEpCatalog) -> Self {
        let w = catalog.world_size;
        Self {
            catalog,
            state: Mutex::new(CoordState {
                aborted: None,
                wake_epoch: 0,
                startup_generation: 0,
                startup_arrived: 0,
                startup_arrived_ranks: vec![false; w],
                wave_generation: 0,
                wave_arrived: 0,
                wave_proposals: vec![None; w],
                wave_decision: None,
            }),
            condvar: Condvar::new(),
            aborted: AtomicBool::new(false),
            wave_waiters: AtomicUsize::new(0),
        }
    }

    pub fn catalog(&self) -> &DpEpCatalog {
        &self.catalog
    }

    pub fn any_waiting_at_wave(&self) -> bool {
        self.wave_waiters.load(Ordering::Relaxed) > 0
    }

    pub fn wake_all(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.wake_epoch = state.wake_epoch.wrapping_add(1);
        self.condvar.notify_all();
    }

    pub fn abort(&self, error: Error) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.aborted.is_none() {
            state.aborted = Some(error);
        }
        self.aborted.store(true, Ordering::Release);
        state.wake_epoch = state.wake_epoch.wrapping_add(1);
        self.condvar.notify_all();
    }

    pub fn is_aborted(&self) -> Option<Error> {
        if !self.aborted.load(Ordering::Acquire) {
            return None;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .aborted
            .clone()
    }

    pub fn startup_generation(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .startup_generation
    }

    /// Synchronizes all `W` ranks during startup tuning-graph execution.
    pub fn startup_barrier(&self, rank: usize) -> Result<()> {
        self.startup_barrier_with_release(rank, || {})
    }

    /// Synchronizes all `W` ranks at a startup barrier and invokes `on_release`
    /// exactly once on the last-arriving rank under the coordinator lock before
    /// any rank is released into the next phase.
    pub fn startup_barrier_with_release(
        &self,
        rank: usize,
        on_release: impl FnOnce(),
    ) -> Result<()> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.startup_arrived_ranks[rank] {
            return Err("DP-EP rank entered startup barrier twice in one generation".into());
        }
        let generation = state.startup_generation;
        state.startup_arrived_ranks[rank] = true;
        state.startup_arrived += 1;
        if state.startup_arrived == self.catalog.world_size {
            on_release();
            state.startup_arrived_ranks.fill(false);
            state.startup_arrived = 0;
            state.startup_generation = generation.wrapping_add(1);
            self.condvar.notify_all();
            return Ok(());
        }
        while state.startup_generation == generation {
            if let Some(err) = &state.aborted {
                return Err(err.clone());
            }
            state = self.condvar.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }

    /// Exchanges collective wave proposals across all `W` ranks and returns the identical
    /// `(wake_epoch, DpEpWaveDecision)` to every rank.
    pub fn agree_wave(
        &self,
        rank: usize,
        proposal: DpEpRankProposal,
        stop: &AtomicBool,
    ) -> Result<(u64, DpEpWaveDecision)> {
        if rank >= self.catalog.world_size {
            return Err("DP-EP rank index out of range".into());
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.wave_proposals[rank].is_some() {
            return Err("DP-EP rank submitted duplicate wave proposal in one generation".into());
        }
        let generation = state.wave_generation;
        state.wave_proposals[rank] = Some(proposal);
        state.wave_arrived += 1;
        if state.wave_arrived == self.catalog.world_size {
            let proposals: Vec<DpEpRankProposal> = state
                .wave_proposals
                .iter_mut()
                .map(|slot| slot.take().unwrap())
                .collect();
            let decision =
                decide_dp_ep_wave(&self.catalog, &proposals, stop.load(Ordering::Acquire));
            let epoch = state.wake_epoch;
            state.wave_decision = Some((epoch, decision.clone()));
            state.wave_arrived = 0;
            state.wave_generation = generation.wrapping_add(1);
            self.condvar.notify_all();
            return Ok((epoch, decision));
        }
        self.wave_waiters.fetch_add(1, Ordering::Relaxed);
        let result = loop {
            if let Some(err) = &state.aborted {
                break Err(err.clone());
            }
            if state.wave_generation != generation {
                break Ok(state.wave_decision.clone().unwrap());
            }
            state = self.condvar.wait(state).unwrap_or_else(|e| e.into_inner());
        };
        self.wave_waiters.fetch_sub(1, Ordering::Relaxed);
        result
    }

    /// Cooperatively waits after an `Idle` wave until either `wake_epoch` advances
    /// (new request arrival or shutdown), the coordinator aborts, or `timeout` elapses.
    pub fn wait_idle(&self, seen_epoch: u64, stop: &AtomicBool, timeout: Duration) -> Result<()> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        if state.wake_epoch != seen_epoch || stop.load(Ordering::Acquire) {
            return Ok(());
        }
        let (state, _) = self
            .condvar
            .wait_timeout(state, timeout)
            .unwrap_or_else(|e| e.into_inner());
        if let Some(err) = &state.aborted {
            return Err(err.clone());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{GraphDescriptor, SamplingMode};

    fn graph(
        name: &str,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        packed: usize,
        drafts: usize,
    ) -> GraphDescriptor {
        GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            handle: 1,
            batch_capacity: batch,
            token_capacity: tokens,
            prefill_capacity: 0,
            packed_token_capacity: packed,
            draft_tokens: drafts,
            confidence_width: 0,
            estimated_duration_ns: 1000,
            input_bindings: Vec::new(),
            tuned_bindings: Vec::new(),
        }
    }

    fn dp_ep_manifest() -> ExecutionManifest {
        ExecutionManifest {
            abi_version: 6,
            context: 1,
            device: 0,
            max_active: 4,
            graphs: vec![
                graph("init", GraphKind::Init, 1, 1, 0, 0),
                graph("prefill256", GraphKind::Prefill, 1, 256, 0, 0),
                graph("terminal_prefill256", GraphKind::TerminalPrefill, 1, 256, 0, 0),
                graph("prefill4096", GraphKind::Prefill, 1, 4096, 0, 0),
                graph("terminal_prefill4096", GraphKind::TerminalPrefill, 1, 4096, 0, 0),
                graph("prefill8192", GraphKind::Prefill, 1, 8192, 0, 0),
                graph("terminal_prefill8192", GraphKind::TerminalPrefill, 1, 8192, 0, 0),
                graph("speculative1x1", GraphKind::Speculative, 1, 1, 1, 0),
                graph("speculative4x1", GraphKind::Speculative, 4, 1, 4, 0),
                graph("speculative1x8", GraphKind::Speculative, 1, 8, 8, 7),
                graph("speculative4x8", GraphKind::Speculative, 4, 8, 32, 7),
                graph("packed_prefill4x256", GraphKind::TerminalPrefill, 4, 256, 256, 0),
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
        }
    }

    #[test]
    fn dp_ep_catalog_classifies_zero_live_anchors_and_single_strip() {
        let manifest = dp_ep_manifest();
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
        assert_eq!(catalog.zero_live_full_main, Some(7)); // speculative1x1
        assert_eq!(catalog.zero_live_encoder, Some(1)); // prefill256
        assert!(!catalog.has_standalone_packed_prefill);
        assert!(catalog.graph(4).single_strip); // 4096 <= 4096
        assert!(!catalog.graph(6).single_strip); // 8192 > 4096
        assert!(catalog.graph(11).packed_prefill);
        assert_eq!(catalog.smallest_width_one_for(1), Some(7));
        assert_eq!(catalog.smallest_width_one_for(3), Some(8));

        // Smaller declared strip capacity (2048) reclassifies 4096 as multi-strip.
        let narrow_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 2048,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert!(narrow_strip.graph(2).single_strip); // 256 <= 2048
        assert!(!narrow_strip.graph(4).single_strip); // 4096 > 2048
        assert_eq!(narrow_strip.zero_live_full_main, Some(7));
        assert_eq!(narrow_strip.zero_live_encoder, Some(1));

        // Undeclared strip capacity (0) fails closed: no single-strip graphs or hetero anchors.
        let undeclared = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert!(undeclared.graphs.iter().all(|g| !g.single_strip));
        assert_eq!(undeclared.zero_live_full_main, None);
        assert_eq!(undeclared.zero_live_encoder, None);
    }

    #[test]
    fn router_preserves_prefix_affinity_until_skew_threshold_and_releases_on_drop() {
        let router = Arc::new(DpRouter::new(4, 64));
        let prefix = vec![10u32, 20, 30, 40];
        let (r0, g0) = router.route(&prefix);
        let (r1, g1) = router.route(&prefix);
        let (r2, g2) = router.route(&prefix);
        assert_eq!((r0, r1, r2), (r0, r0, r0));
        // Fourth identical request exceeds ROUTER_MAX_SKEW (= 2) -> spills to least-loaded peer.
        let (r3, g3) = router.route(&prefix);
        assert_ne!(r3, r0);
        drop((g0, g1, g2, g3));
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Group routing reserves all items on one rank and releases each guard independently.
        let (rg, mut guards) = router.route_group(&prefix, 3);
        assert_eq!(router.loads()[rg], 3);
        guards.pop();
        assert_eq!(router.loads()[rg], 2);
        drop(guards);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn router_spill_path_respects_cap_with_headroom_and_balances_past_saturation() {
        let cap = 4usize;
        let router = Arc::new(DpRouter::new(4, cap));
        let prefix = vec![99u32, 88, 77, 66];
        let (preferred, probe) = router.route(&prefix);
        drop(probe);

        // Preload preferred rank up to the cap while peers retain headroom (0, 0, 0).
        // Spill path must stay within `cap` on every rank for both single and group routes.
        let mut held = Vec::new();
        let (r_fill, g_fill) = router.route_group(&prefix, cap);
        assert_eq!(r_fill, preferred);
        held.extend(g_fill);
        let (r_spill_single, g_spill_single) = router.route(&prefix);
        assert_ne!(r_spill_single, preferred);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.push(g_spill_single);
        let (r_spill_group, g_spill_group) = router.route_group(&prefix, 2);
        assert_ne!(r_spill_group, preferred);
        assert_ne!(r_spill_group, r_spill_single);
        assert!(router.loads().iter().all(|&load| load <= cap));
        held.extend(g_spill_group);
        drop(held);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);

        // Saturate all four ranks evenly at [4, 4, 4, 4]. ModelRuntime intentionally allows
        // queuing past fleet_slots up to ingress queue_capacity; verify the spill fallback
        // spreads follow-on multi-item groups and single requests across least-loaded ranks
        // instead of piling repeatedly onto `preferred`.
        let mut sat = Vec::new();
        for _ in 0..4 {
            let (_, g) = router.route_group(&prefix, cap);
            sat.extend(g);
        }
        assert_eq!(router.loads(), vec![cap, cap, cap, cap]);

        let mut overflow_ranks = Vec::new();
        for _ in 0..4 {
            let (r, g) = router.route_group(&prefix, 2);
            overflow_ranks.push(r);
            sat.extend(g);
        }
        overflow_ranks.sort_unstable();
        assert_eq!(overflow_ranks, vec![0, 1, 2, 3]);
        assert_eq!(router.loads(), vec![cap + 2; 4]);

        let (r_next_a, ga) = router.route(&prefix);
        let (r_next_b, gb) = router.route(&prefix);
        assert_ne!(r_next_a, r_next_b);
        sat.push(ga);
        sat.push(gb);
        drop(sat);
        assert_eq!(router.loads(), vec![0, 0, 0, 0]);
    }

    #[test]
    fn wave_election_mixes_same_class_within_hetero_budget_and_falls_back_above_budget() {
        let manifest = dp_ep_manifest();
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

        // Rank 0 offers terminal_prefill4096 (FullMainOnly, 4096), rank 1 offers width-one
        // speculative4x1 (FullMainOnly, 4), rank 2 offers EncoderOnly prefill256 (different class ->
        // ZeroLive FullMainOnly), rank 3 is idle (-> ZeroLive FullMainOnly). Total = 4102 <= 8192.
        let proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 4,
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 1,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 4,
                        packed: false,
                    },
                    DpEpRankAction::SpecWidthOne { graph_index: 8 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                ],
            }
        );

        // Multi-strip 8192-token prefill cannot mix heterogeneously -> Homogeneous.
        let multi_strip = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 6,
                    lanes: 1,
                    work_tokens: 8192,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &multi_strip, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 }
        );

        // Tight hetero budget (2048) forces fallback to Homogeneous for 4096-token prefill.
        let tight = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 2048,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(
            decide_dp_ep_wave(&tight, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 4 }
        );

        // Smaller declared strip capacity (2048) forces 4096-token prefill to Homogeneous even
        // when ep_hetero_recv_tokens (8192) would otherwise cover the fleet sum.
        let smaller_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 2048,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        assert_eq!(
            decide_dp_ep_wave(&smaller_strip, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 4 }
        );

        // Undeclared strip capacity (0) fails closed to Homogeneous even for 256-token prefill.
        let undeclared_strip = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 0,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let small_prefill = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&undeclared_strip, &small_prefill, false),
            DpEpWaveDecision::Homogeneous { graph_index: 2 }
        );
        // Same 256-token prefill mixes heterogeneously when strip capacity 2048 is declared.
        assert_eq!(
            decide_dp_ep_wave(&smaller_strip, &small_prefill, false),
            DpEpWaveDecision::Hetero {
                class: CollectiveClass::FullMainOnly,
                actions: vec![
                    DpEpRankAction::Prefill {
                        graph_index: 2,
                        packed: false,
                    },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                    DpEpRankAction::ZeroLive { graph_index: 7 },
                ],
            }
        );
    }

    #[test]
    fn wave_election_honors_decode_starvation_guard_and_stop() {
        let manifest = dp_ep_manifest();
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
        let proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 2,
                    lanes: 1,
                    work_tokens: 256,
                    packed: false,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                ..Default::default()
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 }
        );
        assert_eq!(
            decide_dp_ep_wave(&catalog, &proposals, true),
            DpEpWaveDecision::Stop
        );
    }

    #[test]
    fn coordinator_propagates_abort_across_waiting_ranks() {
        let manifest = dp_ep_manifest();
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
        let coord = Arc::new(DpEpCoordinator::new(catalog));
        let stop = Arc::new(AtomicBool::new(false));
        let mut handles = Vec::new();
        for rank in 0..3 {
            let c = coord.clone();
            let s = stop.clone();
            handles.push(std::thread::spawn(move || {
                c.agree_wave(rank, DpEpRankProposal::default(), &s)
            }));
        }
        while !coord.any_waiting_at_wave() {
            std::thread::yield_now();
        }
        coord.abort("injected peer fault".into());
        for handle in handles {
            assert!(handle.join().unwrap().is_err());
        }
        assert!(coord.is_aborted().is_some());
    }

    #[test]
    fn catalog_excludes_scored_prefill_from_zero_live_anchors() {
        let mut manifest = dp_ep_manifest();
        // Insert a 1-token ScoredPrefill ahead of speculative1x1 so it would win the
        // smallest effective_tokens tie-break unless ScoredPrefill is excluded.
        manifest
            .graphs
            .insert(1, graph("scored_prefill1", GraphKind::ScoredPrefill, 1, 1, 0, 0));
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
        let anchor = catalog
            .zero_live_for_class(CollectiveClass::FullMainOnly)
            .expect("FullMainOnly still has speculative1x1 anchor");
        assert_ne!(catalog.graph(anchor).kind, GraphKind::ScoredPrefill);
        assert_eq!(catalog.graph(anchor).kind, GraphKind::Speculative);
    }

    #[test]
    fn wave_election_prevents_prefill_and_decode_starvation() {
        let manifest = dp_ep_manifest();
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

        // Exact reproducer: Rank 0 holds a packed FullMainOnly 256-tok prefill (graph 11) +
        // starved decode (wait=100); Rank 1 holds a multi-strip 8192-tok prefill (graph 6,
        // wait=100) + starved decode (wait=100). Neither Rank 1's prefill nor fleet decode
        // may be bypassed in favor of Rank 0's non-starved packed prefill.
        let both_starved = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 11,
                    lanes: 2,
                    work_tokens: 256,
                    packed: true,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                prefill_wait_waves: 0,
                decode_wait_waves: 100,
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: 6,
                    lanes: 1,
                    work_tokens: 8192,
                    packed: false,
                }),
                decode: Some(DecodeProposal {
                    graph_index: 10,
                    lanes: 4,
                }),
                width_one_decode: Some(DecodeProposal {
                    graph_index: 8,
                    lanes: 4,
                }),
                prefill_wait_waves: 100,
                decode_wait_waves: 100,
            },
            DpEpRankProposal::default(),
            DpEpRankProposal::default(),
        ];
        assert_eq!(
            decide_dp_ep_wave(&catalog, &both_starved, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 },
            "decode excess wait (100 - 2) >= prefill excess wait (100 - 3) must elect decode"
        );

        // Once decode ran (decode_wait_waves = 0), Rank 1's starved multi-strip prefill
        // (wait=101) must beat Rank 0's non-starved packed prefill (graph 11).
        let mut prefill_turn = both_starved.clone();
        prefill_turn[0].prefill_wait_waves = 1;
        prefill_turn[0].decode_wait_waves = 0;
        prefill_turn[1].prefill_wait_waves = 101;
        prefill_turn[1].decode_wait_waves = 0;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &prefill_turn, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 },
            "starved multi-strip prefill must win over non-starved packed prefill"
        );

        // Multi-wave simulation with continuous incompatible prefills on Rank 0 (packed 256,
        // FullMainOnly), Rank 1 (multi-strip 8192, FullMainOnly), and Rank 2 (256, EncoderOnly)
        // plus continuous decode on all three ranks: every rank advances with bounded waits.
        let mut pf_wait = [0usize; 4];
        let mut dec_wait = [0usize; 4];
        let mut pf_runs = [0usize; 4];
        let mut dec_runs = [0usize; 4];
        let mut max_pf_wait = 0usize;
        let mut max_dec_wait = 0usize;
        for _ in 0..60 {
            let props = vec![
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 11,
                        lanes: 2,
                        work_tokens: 256,
                        packed: true,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[0],
                    decode_wait_waves: dec_wait[0],
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 6,
                        lanes: 1,
                        work_tokens: 8192,
                        packed: false,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[1],
                    decode_wait_waves: dec_wait[1],
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 1,
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 10,
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8,
                        lanes: 4,
                    }),
                    prefill_wait_waves: pf_wait[2],
                    decode_wait_waves: dec_wait[2],
                },
                DpEpRankProposal::default(),
            ];
            let decision = decide_dp_ep_wave(&catalog, &props, false);
            for r in 0..3 {
                let (did_pf, did_dec) = match &decision {
                    DpEpWaveDecision::Hetero { actions, .. } => match actions[r] {
                        DpEpRankAction::Prefill { .. } => (true, false),
                        DpEpRankAction::SpecWidthOne { .. } => (false, true),
                        DpEpRankAction::ZeroLive { .. } => (false, false),
                    },
                    DpEpWaveDecision::Homogeneous { graph_index } => match *graph_index {
                        10 => (false, true),
                        6 => (r == 1, false),
                        1 => (r == 2, false),
                        11 => (r == 0, false),
                        _ => (false, false),
                    },
                    other => panic!("unexpected wave decision: {other:?}"),
                };
                if did_pf {
                    pf_runs[r] += 1;
                    pf_wait[r] = 0;
                } else {
                    pf_wait[r] += 1;
                    max_pf_wait = max_pf_wait.max(pf_wait[r]);
                }
                if did_dec {
                    dec_runs[r] += 1;
                    dec_wait[r] = 0;
                } else {
                    dec_wait[r] += 1;
                    max_dec_wait = max_dec_wait.max(dec_wait[r]);
                }
            }
        }
        assert!(pf_runs[0] >= 10 && pf_runs[1] >= 10 && pf_runs[2] >= 10, "pf_runs={pf_runs:?}");
        assert!(dec_runs[0] >= 10 && dec_runs[1] >= 10 && dec_runs[2] >= 10, "dec_runs={dec_runs:?}");
        assert!(max_pf_wait <= 6, "max_pf_wait={max_pf_wait}");
        assert!(max_dec_wait <= 4, "max_dec_wait={max_dec_wait}");

        // Exact width_one_decode = None case from review reproducer: when Rank 1 lacks
        // width-one decode too, decode still wins when decode excess >= prefill excess,
        // and Rank 1's starved multi-strip prefill wins when decode is unstarved.
        let mut no_w1 = both_starved;
        no_w1[0].width_one_decode = None;
        no_w1[1].width_one_decode = None;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &no_w1, false),
            DpEpWaveDecision::Homogeneous { graph_index: 10 }
        );
        no_w1[0].decode_wait_waves = 0;
        no_w1[1].decode_wait_waves = 0;
        assert_eq!(
            decide_dp_ep_wave(&catalog, &no_w1, false),
            DpEpWaveDecision::Homogeneous { graph_index: 6 }
        );
    }

    #[test]
    fn dp_ep_coordinator_and_wave_bounded_model_invariants() {
        let mut manifest = dp_ep_manifest();
        manifest.graphs.insert(
            1,
            graph("scored_prefill1", GraphKind::ScoredPrefill, 1, 1, 0, 0),
        );
        for &(hetero_budget, max_local) in &[(0, 0), (8192, 0), (0, 4096), (512, 4096), (8192, 4096)]
        {
            let catalog = DpEpCatalog::from_manifest(
                &manifest,
                ParallelismContract::DpEp {
                    world_size: 3,
                    ep_hetero_recv_tokens: hetero_budget,
                    ep_max_local_tokens: max_local,
                dp_ep_narrow_max_fleet_concurrency: 0,
                },
            )
            .unwrap();
            // Sample domain of representative single-rank proposals across 3 ranks (exhaustive
            // Cartesian product = 6^3 = 216 states per catalog configuration x stop in {false, true}).
            let samples = [
                DpEpRankProposal::default(),
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 2, // prefill256 (EncoderOnly, single-strip at 4096)
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    prefill_wait_waves: 0,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 7, // terminal_prefill8192 (FullMainOnly, multi-strip)
                        lanes: 1,
                        work_tokens: 8192,
                        packed: false,
                    }),
                    prefill_wait_waves: MAX_PREFILL_WAIT_WAVES + 2,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 12, // packed_prefill4x256 (FullMainOnly, single-strip)
                        lanes: 2,
                        work_tokens: 256,
                        packed: true,
                    }),
                    decode: Some(DecodeProposal {
                        graph_index: 11, // speculative4x8
                        lanes: 4,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 9, // speculative4x1
                        lanes: 4,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                    ..Default::default()
                },
                DpEpRankProposal {
                    decode: Some(DecodeProposal {
                        graph_index: 10, // speculative1x8
                        lanes: 1,
                    }),
                    width_one_decode: Some(DecodeProposal {
                        graph_index: 8, // speculative1x1
                        lanes: 1,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES + 4,
                    ..Default::default()
                },
                DpEpRankProposal {
                    prefill: Some(PrefillProposal {
                        graph_index: 3, // terminal_prefill256 (FullMainOnly, single-strip)
                        lanes: 1,
                        work_tokens: 256,
                        packed: false,
                    }),
                    prefill_wait_waves: MAX_PREFILL_WAIT_WAVES,
                    decode: Some(DecodeProposal {
                        graph_index: 11,
                        lanes: 4,
                    }),
                    decode_wait_waves: MAX_DECODE_WAIT_WAVES,
                    ..Default::default()
                },
            ];
            for a in &samples {
                for b in &samples {
                    for c in &samples {
                        let props = [a.clone(), b.clone(), c.clone()];
                        assert_eq!(
                            decide_dp_ep_wave(&catalog, &props, true),
                            DpEpWaveDecision::Stop
                        );
                        let decision = decide_dp_ep_wave(&catalog, &props, false);
                        let any_work = props
                            .iter()
                            .any(|p| p.prefill.is_some() || p.decode.is_some());
                        if !any_work {
                            assert_eq!(decision, DpEpWaveDecision::Idle);
                            continue;
                        }
                        match decision {
                            DpEpWaveDecision::Hetero { class, actions } => {
                                assert!(hetero_budget > 0 && max_local > 0);
                                assert_eq!(actions.len(), 3);
                                assert!(matches!(
                                    class,
                                    CollectiveClass::FullMainOnly | CollectiveClass::EncoderOnly
                                ));
                                let mut total = 0usize;
                                for action in &actions {
                                    let info = catalog.graph(action.graph_index());
                                    assert_eq!(info.collective_class, class);
                                    assert!(info.single_strip);
                                    assert_ne!(info.kind, GraphKind::ScoredPrefill);
                                    total += info.effective_tokens;
                                }
                                assert!(total <= hetero_budget);
                            }
                            DpEpWaveDecision::Homogeneous { graph_index } => {
                                let _ = catalog.graph(graph_index);
                            }
                            other => panic!("unexpected decision with live work: {other:?}"),
                        }
                    }
                }
            }
        }

        // Coordinator invariants: out-of-range rank rejected, duplicate arrival rejected without
        // advancing generation, on_release runs exactly once before any peer exits, abort unwinds
        // every partial arrival count (1..world_size) and stays sticky.
        let catalog = DpEpCatalog::from_manifest(
            &manifest,
            ParallelismContract::DpEp {
                world_size: 3,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 0,
            },
        )
        .unwrap();
        let coord = Arc::new(DpEpCoordinator::new(catalog.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        assert!(coord.startup_barrier(3).is_err());
        assert!(coord.agree_wave(3, DpEpRankProposal::default(), &stop).is_err());

        let release_calls = Arc::new(AtomicUsize::new(0));
        let observed_before_exit = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for r in 0..3 {
                let c = Arc::clone(&coord);
                let rel = Arc::clone(&release_calls);
                let obs = Arc::clone(&observed_before_exit);
                scope.spawn(move || {
                    c.startup_barrier_with_release(r, || {
                        rel.fetch_add(1, Ordering::AcqRel);
                    })
                    .unwrap();
                    if rel.load(Ordering::Acquire) == 1 {
                        obs.fetch_add(1, Ordering::AcqRel);
                    }
                });
            }
        });
        assert_eq!(release_calls.load(Ordering::Acquire), 1);
        assert_eq!(observed_before_exit.load(Ordering::Acquire), 3);
        assert_eq!(coord.startup_generation(), 1);

        // Duplicate startup barrier arrival from rank 0 while rank 0 is already waiting fails
        // cleanly without releasing the generation.
        let c_dup = Arc::clone(&coord);
        let h0 = std::thread::spawn(move || c_dup.startup_barrier(0));
        loop {
            let arrived = coord.state.lock().unwrap().startup_arrived;
            if arrived == 1 {
                break;
            }
            std::thread::yield_now();
        }
        assert!(coord.startup_barrier(0).is_err());
        assert_eq!(coord.startup_generation(), 1);
        coord.abort("first fault".into());
        coord.abort("second fault".into());
        assert!(h0.join().unwrap().is_err());
        assert!(coord.is_aborted().unwrap().to_string().contains("first fault"));
        assert!(coord.startup_barrier(1).is_err());
        assert!(coord.agree_wave(1, DpEpRankProposal::default(), &stop).is_err());
        assert!(coord.wait_idle(0, &stop, Duration::from_millis(1)).is_err());

        // Duplicate wave proposal rejection and partial-arrival abort cleanup of wave_waiters.
        for partial in 1..3 {
            let c = Arc::new(DpEpCoordinator::new(catalog.clone()));
            let mut hs = Vec::new();
            for r in 0..partial {
                let cc = Arc::clone(&c);
                let ss = Arc::clone(&stop);
                hs.push(std::thread::spawn(move || {
                    cc.agree_wave(r, DpEpRankProposal::default(), &ss)
                }));
            }
            while c.wave_waiters.load(Ordering::Acquire) < partial {
                std::thread::yield_now();
            }
            assert!(c.agree_wave(0, DpEpRankProposal::default(), &stop).is_err());
            c.abort("wave abort".into());
            for h in hs {
                assert!(h.join().unwrap().is_err());
            }
            assert_eq!(c.wave_waiters.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn dual_catalog_partitions_narrow_and_wide_graphs_and_keeps_zero_live_anchors_wide() {
        let mut manifest = dp_ep_manifest();
        // Pure DP-EP rejects narrow-* graphs when dp_ep_narrow_max_fleet_concurrency == 0.
        let mut with_narrow = manifest.clone();
        with_narrow.graphs.push(graph("narrow-prefill256", GraphKind::Prefill, 1, 256, 0, 0));
        with_narrow.graphs.push(graph(
            "narrow-terminal_prefill256",
            GraphKind::TerminalPrefill,
            1,
            256,
            0,
            0,
        ));
        with_narrow
            .graphs
            .push(graph("narrow-resume1", GraphKind::Resume, 1, 1, 0, 0));
        with_narrow
            .graphs
            .push(graph("narrow-speculative1x1", GraphKind::Speculative, 1, 1, 1, 0));
        assert!(
            DpEpCatalog::from_manifest(
                &with_narrow,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                    dp_ep_narrow_max_fleet_concurrency: 0,
                }
            )
            .is_err()
        );
        // Dual-catalog contract without narrow-* graphs is rejected.
        assert!(
            DpEpCatalog::from_manifest(
                &manifest,
                ParallelismContract::DpEp {
                    world_size: 4,
                    ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                    dp_ep_narrow_max_fleet_concurrency: 4,
                }
            )
            .is_err()
        );

        let catalog = DpEpCatalog::from_manifest(
            &with_narrow,
            ParallelismContract::DpEp {
                world_size: 4,
                ep_hetero_recv_tokens: 8192,
                ep_max_local_tokens: 4096,
                dp_ep_narrow_max_fleet_concurrency: 4,
            },
        )
        .unwrap();
        assert!(catalog.is_dual_catalog());
        assert_eq!(catalog.wide_indices.len(), manifest.graphs.len());
        assert_eq!(catalog.narrow_indices.len(), 4);
        // Wide zero-live anchors and width-1 lookup remain strictly wide.
        assert_eq!(catalog.zero_live_full_main, Some(7));
        assert_eq!(catalog.zero_live_encoder, Some(1));
        assert!(!catalog.graph(catalog.zero_live_full_main.unwrap()).is_narrow);
        assert!(!catalog.graph(catalog.zero_live_encoder.unwrap()).is_narrow);
        assert_eq!(catalog.smallest_width_one_for(1), Some(7));
        for slice in [
            &catalog.single_prefill_indices,
            &catalog.single_terminal_prefill_indices,
            &catalog.packed_prefill_indices,
            &catalog.packed_terminal_prefill_indices,
            &catalog.decode_indices,
            &catalog.speculative_indices,
            &catalog.width_one_speculative_indices,
        ] {
            assert!(
                slice.iter().all(|&idx| !catalog.graph(idx).is_narrow),
                "precomputed wide index slice leaked narrow graph: {slice:?}"
            );
        }
        // Narrow lookups find the narrow family and classify narrow-resume as collective FullMainOnly.
        let narrow_resume = catalog.narrow_resume_for(1).unwrap();
        assert_eq!(catalog.graph(narrow_resume).collective_class, CollectiveClass::FullMainOnly);
        let narrow_prefill = catalog
            .narrow_indices
            .iter()
            .copied()
            .find(|&idx| catalog.graph(idx).kind == GraphKind::Prefill)
            .unwrap();
        assert_eq!(
            catalog.graph(narrow_prefill).collective_class,
            CollectiveClass::EncoderOnly
        );
        assert!(catalog.narrow_speculative_width_one_for(1).is_some());
        manifest.graphs.push(graph("narrow-prefill128", GraphKind::Prefill, 1, 128, 0, 0));
        // A narrow prefill without a narrow terminal twin is FullMainOnly even if a wide terminal twin existed.
        manifest
            .graphs
            .push(graph("terminal_prefill128", GraphKind::TerminalPrefill, 1, 128, 0, 0));
        let narrow_unpaired = manifest.graphs.iter().find(|g| g.name == "narrow-prefill128").unwrap();
        assert_eq!(
            manifest.collective_class(narrow_unpaired),
            CollectiveClass::FullMainOnly
        );
    }
}
