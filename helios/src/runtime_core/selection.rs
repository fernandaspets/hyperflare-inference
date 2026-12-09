/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Select serving graph variants without changing captured storage layouts.

use std::collections::{BTreeSet, HashSet};

use serde_json::Value;

use super::format::{Core, invalid};
use crate::{Result, execution::REQUEST_LANES};

#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    pub kv_cache_limit: super::KvCacheLimit,
    pub memory_limit: Option<super::MemoryLimit>,
    /// Optional per-device budget for runtime-sized `Capacity::DEVICE_POOL` allocations.
    pub pool_vram_limit: Option<super::PoolMemoryLimit>,
    /// Optional per-host budget for `AsyncTransfer` pinned host RAM pools (`0` disables host pool).
    pub pool_ram_limit: Option<super::PoolMemoryLimit>,
    /// Auxiliary embedding-table storage; defaults to disk when absent.
    pub embedding_table_storage: Option<crate::engram::Storage>,
    /// Per-host RAM bytes for disk-backed embedding rows; zero disables, absent selects by memory topology.
    pub embedding_table_cache_bytes: Option<u64>,
    /// Keep original scale-plane bytes in host RAM while embedding weights remain on disk.
    /// When absent, enabled for disk tables on discrete GPUs.
    pub embedding_table_resident_scales: Option<bool>,
    /// Disable advisory host row-cache warming from graph-published lookahead mailboxes.
    pub no_embedding_table_prefetch: bool,
    /// Disk workers per table: four on Windows, one elsewhere. Share 128 slots and 8 MiB staging.
    pub embedding_table_workers: Option<usize>,
    pub max_concurrency: Option<usize>,
    pub mtp_draft_tokens: Option<usize>,
    /// Select one exact packed verification capacity per batch before proposal sampling.
    pub mtp_verification_token_budget: Option<usize>,
    /// Retain every captured packed verification capacity at or below this total-row ceiling.
    pub mtp_max_verification_token_budget: Option<usize>,
    pub adaptive_verification: Option<bool>,
    /// User-visible ordinals when the launcher renumbers CUDA devices.
    pub device_labels: Option<Vec<i32>>,
    pub prefix_cache: crate::offload::PrefixCacheOffload,
    /// For a core whose ranks run on separate hosts: the one rank this host loads.
    pub cluster_rank: Option<usize>,
}

impl LoadOptions {
    /// Resolve the disk-reader default without treating it as an explicit storage override.
    pub fn embedding_workers(&self) -> usize {
        self.embedding_table_workers
            .unwrap_or(if cfg!(windows) { 4 } else { 1 })
    }

    pub(super) fn validate_embedding_resident_scales(
        &self,
        has_tables: bool,
        has_scale_planes: bool,
    ) -> Result<()> {
        if self.embedding_table_resident_scales == Some(true) {
            if !has_tables {
                return Err(invalid(
                    "resident embedding scales require an embedding table catalog",
                ));
            }
            if !has_scale_planes {
                return Err(invalid(
                    "resident embedding scales require an embedding table with a scale plane",
                ));
            }
        }
        Ok(())
    }

    pub(super) fn embedding_resident_scales(&self, has_scale_planes: bool, integrated: bool) -> bool {
        has_scale_planes
            && self.embedding_table_storage.unwrap_or_default() == crate::engram::Storage::Disk
            && self.embedding_table_resident_scales.unwrap_or(!integrated)
    }

    pub(super) fn embedding_prefetch(&self, cache_bytes: u64) -> bool {
        cache_bytes != 0
            && self.embedding_table_storage.unwrap_or_default() == crate::engram::Storage::Disk
            && !self.no_embedding_table_prefetch
    }

    pub(super) fn embedding_cache_bytes(&self, has_tables: bool, integrated: bool) -> u64 {
        self.embedding_table_cache_bytes.unwrap_or_else(|| {
            if has_tables
                && self.embedding_table_storage.unwrap_or_default() == crate::engram::Storage::Disk
            {
                if integrated { 1 << 30 } else { 4 << 30 }
            } else {
                0
            }
        })
    }

    pub(super) fn select(&self, cores: &mut [Core], config: &mut Value) -> Result<usize> {
        self.prefix_cache
            .validate_compression()
            .and_then(|()| self.prefix_cache.validate_topology(self.cluster_rank.is_some()))
            .map_err(|error| invalid(error.to_string()))?;
        if self.mtp_verification_token_budget.is_some()
            && self.mtp_max_verification_token_budget.is_some()
        {
            return Err(invalid(
                "exact and maximum verification token budgets are mutually exclusive",
            ));
        }
        if let super::KvCacheLimit::Tokens(tokens) = self.kv_cache_limit
            && let Some(chunk) = config["prefill_chunk_size"].as_u64()
            && tokens.get() < chunk
        {
            return Err(invalid(format!(
                "KV limit of {tokens} tokens cannot hold one prepared prefill chunk of {chunk} tokens"
            )));
        }
        if let Some(limit) = self.memory_limit {
            limit.validate()?;
        }
        if let Some(limit) = self.pool_vram_limit {
            limit.validate()?;
        }
        if let Some(limit) = self.pool_ram_limit {
            limit.validate()?;
        }
        if let Some(workers) = self.embedding_table_workers {
            if !matches!(workers, 1 | 2 | 4 | 8) {
                return Err(invalid("embedding table workers must be 1, 2, 4, or 8"));
            }
            if self.embedding_table_storage == Some(crate::engram::Storage::Ram) {
                return Err(invalid("embedding table workers require disk storage"));
            }
        }
        if self
            .embedding_table_cache_bytes
            .is_some_and(|bytes| bytes != 0)
            && self.embedding_table_storage == Some(crate::engram::Storage::Ram)
        {
            return Err(invalid("embedding row cache requires disk table storage"));
        }
        if self.embedding_table_resident_scales == Some(true)
            && self.embedding_table_storage == Some(crate::engram::Storage::Ram)
        {
            return Err(invalid(
                "resident embedding scales require disk table storage; RAM storage already retains all planes",
            ));
        }
        let execution = cores
            .first()
            .and_then(|p| p.execution.as_ref())
            .ok_or_else(|| invalid("model core has no serving contract"))?;
        let completion_token_capacity = crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity);
        let prepared = usize::try_from(execution.max_active)
            .map_err(|_| invalid("prepared concurrency exceeds usize"))?;
        let active = self.max_concurrency.unwrap_or(prepared);
        if !(1..=REQUEST_LANES).contains(&prepared) || active == 0 || active > prepared {
            return Err(invalid(format!(
                "runtime concurrency must be 1 through the captured maximum {prepared}"
            )));
        }
        let raw_widths = config
            .get("speculative_widths")
            .map(|value| {
                value
                    .as_array()
                    .ok_or_else(|| invalid("speculative_widths must be an array"))?
                    .iter()
                    .map(|value| {
                        value
                            .as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| invalid("invalid speculative width"))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        crate::scheduler::speculation::validate_widths(&raw_widths)?;
        let token_capacity = config
            .get("speculative_token_capacity")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if !raw_widths.is_empty() && token_capacity == 0 {
            return Err(invalid("speculative token capacity must be positive"));
        }
        let captured_fixed = config.get("speculative_fixed_width")
            .filter(|value| !value.is_null())
            .map(|value| value.as_u64().and_then(|width| usize::try_from(width).ok())
                .ok_or_else(|| invalid("speculative_fixed_width must be an integer or null")))
            .transpose()?;
        if captured_fixed.is_some_and(|width| !raw_widths.contains(&width)) {
            return Err(invalid("fixed verification width is outside the captured widths"));
        }
        if let Some(source) = config.get("speculative_proposal_source").and_then(Value::as_str)
            && !matches!(source, "" | "mtp" | "copy")
        {
            return Err(invalid("unknown speculative proposal source"));
        }
        let has_copy_graphs = execution.graphs.iter().any(|g| g.draft_source == 2);
        let widths = if has_copy_graphs {
            let mtp_widths: Vec<_> = raw_widths
                .iter()
                .copied()
                .filter(|width| {
                    execution.graphs.iter().any(|graph| {
                        graph.kind == "speculative"
                            && graph.draft_source == 1
                            && graph.token_capacity == *width as u64
                    })
                })
                .collect();
            if !mtp_widths.is_empty() {
                crate::scheduler::speculation::validate_widths(&mtp_widths)?;
            }
            mtp_widths
        } else {
            raw_widths
        };
        let captured_fixed = captured_fixed.filter(|width| widths.contains(width));
        let parallelism: crate::model::ParallelismContract = config
            .get("parallelism")
            .map(|value| serde_json::from_value(value.clone()))
            .transpose()
            .map_err(|error| invalid(format!("invalid parallelism contract: {error}")))?
            .unwrap_or_default();
        parallelism.validate()?;
        let dual_catalog = parallelism.is_dual_catalog();
        let narrow_lanes = parallelism.dp_ep_narrow_max_fleet_concurrency();
        if dual_catalog && narrow_lanes > prepared {
            return Err(invalid(
                "dp_ep_narrow_max_fleet_concurrency exceeds prepared per-rank max_active concurrency",
            ));
        }
        let selected_narrow_lanes = narrow_lanes.min(active);
        let maximum = execution.graphs.iter()
            .filter(|g| {
                !crate::execution::is_narrow_graph_name(&g.name)
                    && g.kind == "speculative"
                    && g.draft_source == 1
            })
            .filter_map(|g| g.draft_tokens).max().unwrap_or(0) as usize;
        let drafts = self.mtp_draft_tokens.unwrap_or(maximum);
        if drafts > maximum {
            return Err(invalid(format!("runtime MTP draft tokens must be 0 through the captured maximum {maximum}")));
        }
        if widths.is_empty() && self.adaptive_verification.is_some() {
            return Err(invalid("verification policy requires a core captured with speculation"));
        }
        let adaptive = self.adaptive_verification.unwrap_or(captured_fixed.is_none());
        let speculative_max_batch = execution
            .graphs
            .iter()
            .filter(|g| {
                !crate::execution::is_narrow_graph_name(&g.name)
                    && g.kind == "speculative"
                    && g.draft_source == 1
                    && g.batch_capacity >= active as u64
            })
            .map(|g| g.batch_capacity)
            .min()
            .unwrap_or(active as u64);
        let eligible_widths: BTreeSet<_> = execution.graphs.iter().filter(|graph|
            !crate::execution::is_narrow_graph_name(&graph.name)
                && graph.kind == "speculative" && graph.batch_capacity <= speculative_max_batch
                && graph.draft_source == 1 && graph.draft_tokens.is_some_and(|depth| depth <= drafts as u32)
                && widths.contains(&(graph.token_capacity as usize))
                && (graph.token_capacity == 1 || graph.packed_token_capacity <= token_capacity))
            .map(|graph| graph.token_capacity as usize).collect();
        let fixed = if adaptive || drafts == 0 || widths.is_empty() { None }
            else if let Some(width) = captured_fixed { Some(width) }
            else { Some(eligible_widths.iter().copied().filter(|width| *width > 1).max()
                .ok_or_else(|| invalid("no captured speculative width fits the requested draft depth"))?) };
        let enabled = drafts > 0 && fixed != Some(1) && !widths.is_empty();
        let fixed = enabled.then_some(fixed).flatten();
        if enabled && (eligible_widths.iter().all(|width| *width == 1)
            || fixed.is_some_and(|width| !eligible_widths.contains(&width))) {
            return Err(invalid("no captured speculative width fits the requested draft depth and fixed width"));
        }
        let verification_token_limit = self.mtp_verification_token_budget.or(self.mtp_max_verification_token_budget);
        if verification_token_limit.is_some_and(|budget| budget == 0 || !enabled || !adaptive) {
            return Err(invalid("verification token budget requires enabled adaptive speculation and a positive capacity"));
        }
        let selected_token_capacity = verification_token_limit.map_or(token_capacity, |budget| token_capacity.min(budget as u64));
        let widths: Vec<_> = widths.into_iter().filter(|_| enabled).collect();
        let multi_rank = cores.len() > 1;
        let mut rank_catalog = None;
        let mut rank_tuning_catalog = None;
        for (rank, core) in cores.iter_mut().enumerate() {
            let execution = core.execution.as_mut().ok_or_else(|| invalid("rank lacks serving contract"))?;
            if crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity) != completion_token_capacity {
                return Err(invalid("rank completion token capacities differ"));
            }
            if execution.max_active != prepared as u64 {
                return Err(invalid("rank concurrency capacities differ"));
            }
            let all_serving_names: HashSet<_> = execution.graphs.iter().map(|graph| graph.name.clone()).collect();
            let split_proposals: HashSet<(bool, String, u64, u64, u32)> = execution
                .graphs
                .iter()
                .filter_map(|graph| {
                    let kind = crate::execution::GraphKind::try_from(graph.kind.as_str()).ok()?;
                    let drafts = graph.draft_tokens?;
                    crate::execution::is_split_proposal_shape(
                        kind,
                        usize::try_from(graph.batch_capacity).ok()?,
                        usize::try_from(graph.token_capacity).ok()?,
                        usize::try_from(graph.packed_token_capacity).ok()?,
                        drafts as usize,
                        graph.confidence_width as usize,
                    )
                    .then_some((
                        crate::execution::is_narrow_graph_name(&graph.name),
                        graph.sampling_mode.clone(),
                        graph.batch_capacity,
                        graph.token_capacity,
                        drafts,
                    ))
                })
                .collect();
            let split_verifiers: HashSet<(bool, String, u64, u64, u32)> = execution
                .graphs
                .iter()
                .filter_map(|graph| {
                    let kind = crate::execution::GraphKind::try_from(graph.kind.as_str()).ok()?;
                    let drafts = graph.draft_tokens?;
                    (kind == crate::execution::GraphKind::Speculative
                        && graph.token_capacity > 1
                        && graph.confidence_width == 0
                        && drafts > 0
                        && graph.packed_token_capacity > graph.batch_capacity)
                        .then_some((
                            crate::execution::is_narrow_graph_name(&graph.name),
                            graph.sampling_mode.clone(),
                            graph.batch_capacity,
                            graph.token_capacity,
                            drafts,
                        ))
                })
                .collect();
            let split_pairs: HashSet<(bool, String, u64, u64, u32)> = split_proposals
                .intersection(&split_verifiers)
                .cloned()
                .collect();
            let wire_speculative_role = |graph: &super::wire::ExecutionGraph| -> Option<crate::execution::SpeculativeRole> {
                use crate::execution::{GraphKind, SpeculativeRole, is_narrow_graph_name};
                if GraphKind::try_from(graph.kind.as_str()).ok() != Some(GraphKind::Speculative) {
                    return None;
                }
                if graph.token_capacity == 1 {
                    return Some(SpeculativeRole::WidthOne);
                }
                if let Some(drafts) = graph.draft_tokens {
                    let key = (
                        is_narrow_graph_name(&graph.name),
                        graph.sampling_mode.clone(),
                        graph.batch_capacity,
                        graph.token_capacity,
                        drafts,
                    );
                    if split_pairs.contains(&key) {
                        if let (Ok(b), Ok(t), Ok(p)) = (
                            usize::try_from(graph.batch_capacity),
                            usize::try_from(graph.token_capacity),
                            usize::try_from(graph.packed_token_capacity),
                        ) && crate::execution::is_split_proposal_shape(
                            GraphKind::Speculative,
                            b,
                            t,
                            p,
                            drafts as usize,
                            graph.confidence_width as usize,
                        ) {
                            return Some(SpeculativeRole::SplitProposal);
                        }
                        if graph.confidence_width == 0
                            && drafts > 0
                            && graph.packed_token_capacity > graph.batch_capacity
                        {
                            return Some(SpeculativeRole::SplitVerify);
                        }
                    }
                }
                Some(SpeculativeRole::Fused)
            };
            let mut names = HashSet::new();
            let mut variants = HashSet::new();
            for graph in &execution.graphs {
                use crate::execution::{GraphKind, is_narrow_graph_name};
                let is_narrow = is_narrow_graph_name(&graph.name);
                let role = wire_speculative_role(graph);
                if is_narrow && !dual_catalog {
                    return Err(invalid(
                        "narrow serving graphs require a dual-catalog DP-EP deployment",
                    ));
                }
                let kind = GraphKind::try_from(graph.kind.as_str())?;
                if is_narrow
                    && matches!(
                        kind,
                        GraphKind::Init
                            | GraphKind::Restore
                            | GraphKind::Snapshot
                            | GraphKind::Vision
                            | GraphKind::ScoredPrefill
                            | GraphKind::Mixed
                    )
                {
                    return Err(invalid("unsupported narrow serving graph kind"));
                }
                crate::execution::SamplingMode::try_from(graph.sampling_mode.as_str())?;
                let speculative = kind == GraphKind::Speculative || (kind == GraphKind::Mixed && graph.speculation_enabled == Some(true));
                let prepared_capacity = prepared.next_power_of_two();
                let valid = match kind {
                    GraphKind::Mixed => (2..=prepared_capacity as u64).contains(&graph.batch_capacity)
                        && graph.prefill_capacity >= 64 && graph.prefill_capacity.is_multiple_of(64)
                        && graph.prefill_capacity <= config["prefill_chunk_size"].as_u64().unwrap_or(0)
                        && graph.speculation_enabled.is_some()
                        && if speculative { (1..=crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity) as u64).contains(&graph.token_capacity) } else { graph.token_capacity == 1 },
                    GraphKind::Prefill | GraphKind::TerminalPrefill => {
                        let max_chunk = config["prefill_chunk_size"].as_u64().unwrap_or(0);
                        if graph.batch_capacity == 1 {
                            graph.token_capacity > 0 && graph.packed_token_capacity == 0
                        } else {
                            usize::try_from(graph.batch_capacity)
                                .ok()
                                .zip(usize::try_from(graph.token_capacity).ok())
                                .zip(usize::try_from(graph.packed_token_capacity).ok())
                                .zip(usize::try_from(max_chunk).ok())
                                .is_some_and(|(((b, w), p), chunk)| {
                                    crate::execution::valid_packed_prefill_geometry(
                                        b,
                                        w,
                                        p,
                                        prepared_capacity,
                                        Some(chunk),
                                    )
                                })
                        }
                    }
                    GraphKind::ScoredPrefill | GraphKind::Vision => {
                        graph.batch_capacity == 1 && graph.token_capacity > 0
                    }
                    GraphKind::Speculative => (1..=prepared_capacity as u64).contains(&graph.batch_capacity) && (1..=crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity) as u64).contains(&graph.token_capacity),
                    _ => (1..=prepared_capacity as u64).contains(&graph.batch_capacity) && graph.token_capacity == 1,
                };
                if !valid || graph.batch_capacity > prepared.next_power_of_two() as u64
                    || (kind != GraphKind::Mixed && graph.prefill_capacity != 0)
                    || (kind == GraphKind::Speculative && (graph.packed_token_capacity < graph.batch_capacity
                        || graph.packed_token_capacity > graph.batch_capacity.saturating_mul(graph.token_capacity)))
                    || (!matches!(kind, GraphKind::Speculative | GraphKind::Prefill | GraphKind::TerminalPrefill)
                        && graph.packed_token_capacity != 0)
                    || (graph.confidence_width > 0 && (kind != GraphKind::Speculative
                        || graph.draft_tokens != Some(graph.confidence_width)))
                    || (kind == GraphKind::Speculative && graph.speculation_enabled == Some(false))
                    || (kind == GraphKind::Decode && graph.speculation_enabled == Some(true))
                    || if speculative {
                        graph.verify_tokens != Some(graph.token_capacity as u32)
                            || graph.draft_tokens.is_none_or(|n| n as usize >= crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity))
                            || (kind == GraphKind::Speculative && graph.token_capacity == 1 && graph.draft_tokens != Some(0))
                            || ![1, 2].contains(&graph.draft_source)
                    } else {
                        graph.draft_tokens.is_some() || graph.verify_tokens.is_some() || graph.draft_source != 0
                    }
                    || (kind == GraphKind::Speculative && graph.token_capacity > 1 && graph.packed_token_capacity > token_capacity)
                    || !names.insert(graph.name.clone())
                    || !variants.insert((is_narrow, graph.kind.clone(), graph.sampling_mode.clone(), graph.batch_capacity,
                        graph.token_capacity, graph.prefill_capacity, graph.packed_token_capacity, graph.draft_tokens, graph.draft_source, graph.speculation_enabled, role)) {
                    return Err(invalid("invalid or duplicate serving graph variant"));
                }
            }
            for graph in &execution.tuning_graphs {
                if graph.name.is_empty() || !names.insert(graph.name.clone()) {
                    return Err(invalid("duplicate or unnamed startup tuning graph"));
                }
            }
            if execution.persistent_workers.len() > 1 {
                return Err(invalid("at most one persistent worker is supported per rank"));
            }
            if !execution.persistent_workers.is_empty() && multi_rank {
                return Err(invalid(
                    "persistent workers are only supported on single-rank cores",
                ));
            }
            for worker in &execution.persistent_workers {
                if worker.graph.is_empty() || !names.insert(worker.graph.clone()) {
                    return Err(invalid("duplicate or unnamed persistent worker graph"));
                }
            }
            let resources: HashSet<_> = core.graphs.iter().map(|g| g.name.clone()).collect();
            if names != resources || resources.len() != core.graphs.len() {
                return Err(invalid("execution catalog must describe every captured graph exactly once"));
            }
            let generation_kind = if enabled { "speculative" } else { "decode" };
            let max_batch = generation_batch_for_family(&execution.graphs, enabled, active, false);
            let narrow_max_batch = if dual_catalog {
                generation_batch_for_family(&execution.graphs, enabled, selected_narrow_lanes, true)
            } else {
                0
            };
            execution.graphs.retain(|graph| {
                let is_split_proposal = wire_speculative_role(graph)
                    == Some(crate::execution::SpeculativeRole::SplitProposal);
                within_family_batch_limit(
                    graph,
                    active,
                    max_batch,
                    selected_narrow_lanes,
                    narrow_max_batch,
                )
                    && graph.speculation_enabled.is_none_or(|value| value == enabled)
                    && (graph.kind != "decode" || !enabled)
                    && (!(graph.kind == "speculative" || graph.kind == "mixed" && enabled)
                        || enabled && graph.draft_source == 1
                            && graph.draft_tokens.is_some_and(|depth| depth <= drafts as u32)
                            && widths.contains(&(graph.token_capacity as usize))
                            && (graph.token_capacity == 1 || fixed.is_none_or(|width| graph.token_capacity == width as u64)))
                    && (graph.kind != "speculative" || graph.token_capacity == 1
                        || is_split_proposal
                        || graph.packed_token_capacity <= selected_token_capacity
                            && self.mtp_verification_token_budget.is_none_or(|budget|
                                graph.packed_token_capacity == (budget as u64).min(graph.batch_capacity * graph.token_capacity)))
            });
            let prune_orphan_split_graphs = |graphs: &mut Vec<super::wire::ExecutionGraph>| {
                let split_key = |g: &super::wire::ExecutionGraph| {
                    (
                        crate::execution::is_narrow_graph_name(&g.name),
                        g.sampling_mode.clone(),
                        g.batch_capacity,
                        g.token_capacity,
                        g.draft_tokens,
                    )
                };
                let surviving_verifiers: HashSet<_> = graphs
                    .iter()
                    .filter(|g| {
                        wire_speculative_role(g)
                            == Some(crate::execution::SpeculativeRole::SplitVerify)
                    })
                    .map(split_key)
                    .collect();
                let surviving_proposals: HashSet<_> = graphs
                    .iter()
                    .filter(|g| {
                        wire_speculative_role(g)
                            == Some(crate::execution::SpeculativeRole::SplitProposal)
                    })
                    .map(split_key)
                    .collect();
                graphs.retain(|graph| match wire_speculative_role(graph) {
                    Some(crate::execution::SpeculativeRole::SplitProposal) => {
                        surviving_verifiers.contains(&split_key(graph))
                    }
                    Some(crate::execution::SpeculativeRole::SplitVerify) => {
                        surviving_proposals.contains(&split_key(graph))
                    }
                    _ => true,
                });
            };
            prune_orphan_split_graphs(&mut execution.graphs);
            let mut depths = std::collections::HashMap::new();
            for graph in &execution.graphs {
                if let Some(depth) = graph.draft_tokens {
                    let key = (crate::execution::is_narrow_graph_name(&graph.name),
                        graph.kind.clone(), graph.batch_capacity, graph.token_capacity,
                        graph.packed_token_capacity, graph.prefill_capacity, graph.sampling_mode.clone(),
                        wire_speculative_role(graph));
                    let selected = depths.entry(key).or_insert(depth);
                    *selected = (*selected).max(depth);
                }
            }
            execution.graphs.retain(|graph| graph.draft_tokens.is_none_or(|depth|
                depths[&(crate::execution::is_narrow_graph_name(&graph.name),
                    graph.kind.clone(), graph.batch_capacity, graph.token_capacity,
                    graph.packed_token_capacity, graph.prefill_capacity, graph.sampling_mode.clone(),
                    wire_speculative_role(graph))] == depth));
            prune_orphan_split_graphs(&mut execution.graphs);
            for kind in ["init", "restore", "snapshot", "resume", if enabled { "speculative" } else { "decode" }] {
                if !execution.graphs.iter().any(|g| !crate::execution::is_narrow_graph_name(&g.name)
                    && g.kind == kind && (kind != "speculative" || g.token_capacity == 1)) {
                    return Err(invalid(format!("rank {rank} lacks {kind} graph within selected generation geometry")));
                }
            }
            let lifecycle_batches: BTreeSet<u64> = execution
                .graphs
                .iter()
                .filter(|g| !crate::execution::is_narrow_graph_name(&g.name)
                    && matches!(g.kind.as_str(), "init" | "restore" | "snapshot" | "resume"))
                .map(|g| g.batch_capacity)
                .collect();
            for batch in &lifecycle_batches {
                for kind in ["init", "restore", "snapshot", "resume", if enabled { "speculative" } else { "decode" }] {
                    if !execution.graphs.iter().any(|g| !crate::execution::is_narrow_graph_name(&g.name)
                        && g.kind == kind && g.batch_capacity == *batch
                        && (kind != "speculative" || g.token_capacity == 1)) {
                        return Err(invalid(format!("rank {rank} lacks {kind} graph for batch {batch} within selected generation geometry")));
                    }
                }
            }
            if enabled {
                let speculative_batches: BTreeSet<u64> = lifecycle_batches
                    .iter()
                    .copied()
                    .chain(
                        execution
                            .graphs
                            .iter()
                            .filter(|g| !crate::execution::is_narrow_graph_name(&g.name)
                                && g.kind == "speculative" && g.token_capacity == 1)
                            .map(|g| g.batch_capacity),
                    )
                    .collect();
                for batch in speculative_batches {
                    if batch * 2 <= selected_token_capacity
                        && !execution.graphs.iter().any(|g| !crate::execution::is_narrow_graph_name(&g.name)
                            && g.kind == "speculative" && g.batch_capacity == batch && g.token_capacity > 1
                            && wire_speculative_role(g) != Some(crate::execution::SpeculativeRole::SplitProposal))
                    {
                        return Err(invalid(format!("rank {rank} lacks speculative graph for batch {batch} within selected generation geometry")));
                    }
                }
            }
            if dual_catalog {
                let prefill_chunk_size = config["prefill_chunk_size"].as_u64().unwrap_or(0);
                if !execution.graphs.iter().any(|g| {
                    crate::execution::is_narrow_graph_name(&g.name)
                        && g.kind == "prefill"
                        && g.batch_capacity == 1
                        && g.token_capacity == prefill_chunk_size
                        && g.packed_token_capacity == 0
                        && g.prefill_capacity == 0
                        && g.sampling_mode == "general"
                }) {
                    return Err(invalid(format!(
                        "rank {rank} lacks narrow prefill graph for prefill_chunk_size {prefill_chunk_size} within selected generation geometry"
                    )));
                }
                for kind in ["resume", generation_kind] {
                    if !execution.graphs.iter().any(|g| {
                        crate::execution::is_narrow_graph_name(&g.name)
                            && g.kind == kind
                            && (kind != "speculative" || g.token_capacity == 1)
                    }) {
                        return Err(invalid(format!(
                            "rank {rank} lacks narrow {kind} graph within selected generation geometry"
                        )));
                    }
                }
                let narrow_batches: BTreeSet<u64> = execution
                    .graphs
                    .iter()
                    .filter(|g| {
                        crate::execution::is_narrow_graph_name(&g.name)
                            && ((g.kind == "resume"
                                && g.token_capacity == 1
                                && g.prefill_capacity == 0
                                && g.sampling_mode == "general")
                                || if enabled {
                                    g.kind == "speculative"
                                } else {
                                    g.kind == "decode"
                                        && g.token_capacity == 1
                                        && g.prefill_capacity == 0
                                        && g.sampling_mode == "general"
                                })
                    })
                    .map(|g| g.batch_capacity)
                    .collect();
                if !narrow_batches.contains(&1)
                    || !narrow_batches
                        .iter()
                        .any(|&batch| batch >= selected_narrow_lanes as u64)
                {
                    return Err(invalid(format!(
                        "rank {rank} dual-catalog narrow catalog must cover batch 1 through at least {selected_narrow_lanes}"
                    )));
                }
                for batch in &narrow_batches {
                    for kind in ["resume", generation_kind] {
                        if !execution.graphs.iter().any(|g| {
                            crate::execution::is_narrow_graph_name(&g.name)
                                && g.kind == kind
                                && g.batch_capacity == *batch
                                && (kind == "speculative"
                                    || (g.token_capacity == 1
                                        && g.prefill_capacity == 0
                                        && g.sampling_mode == "general"))
                                && (kind != "speculative" || g.token_capacity == 1)
                        }) {
                            return Err(invalid(format!(
                                "rank {rank} lacks narrow {kind} graph for batch {batch} within selected generation geometry"
                            )));
                        }
                    }
                }
                if enabled
                    && widths.iter().any(|&width| width > 1)
                    && selected_token_capacity >= 2
                    && !execution.graphs.iter().any(|g| {
                        crate::execution::is_narrow_graph_name(&g.name)
                            && g.kind == "speculative"
                            && g.token_capacity > 1
                            && wire_speculative_role(g)
                                != Some(crate::execution::SpeculativeRole::SplitProposal)
                    })
                {
                    return Err(invalid(format!(
                        "rank {rank} lacks narrow speculative verification graph within selected generation geometry"
                    )));
                }
            }
            let mut tuning_names = HashSet::new();
            let mut outputs = HashSet::new();
            for tuner in &execution.tuning_graphs {
                if tuner.name.is_empty() || all_serving_names.contains(&tuner.name)
                    || !tuning_names.insert(tuner.name.as_str()) || tuner.outputs.is_empty()
                    || tuner.status_buffer.is_empty()
                    || !core.graphs.iter().any(|graph| graph.name == tuner.name) {
                    return Err(invalid("invalid startup tuning graph catalog"));
                }
                for output in tuner.outputs.iter().chain(std::iter::once(&tuner.status_buffer)) {
                    if !outputs.insert(output.as_str())
                        || !execution.buffers.iter().any(|buffer| buffer.name == *output) {
                        return Err(invalid("startup tuning storage requires one registered producer"));
                    }
                }
            }
            let mut referenced = HashSet::new();
            for graph in &execution.graphs {
                for binding in &graph.tuned_bindings {
                    if !execution.tuning_graphs.iter().any(|tuner|
                        tuner.name == binding.tuning_graph && tuner.outputs.contains(&binding.buffer)) {
                        return Err(invalid("tuned binding has no declared startup producer"));
                    }
                    referenced.insert(binding.tuning_graph.clone());
                }
            }
            execution.tuning_graphs.retain(|graph| referenced.contains(&graph.name));
            let tuning_catalog: Vec<_> = execution.tuning_graphs.iter().map(|graph| {
                let storage: Vec<_> = graph.outputs.iter().chain(std::iter::once(&graph.status_buffer))
                    .map(|name| {
                        let buffer = execution.buffers.iter().find(|buffer| buffer.name == *name).unwrap();
                        (name.clone(), buffer.dtype.clone(), buffer.nbytes, buffer.shape.clone(), buffer.strides.clone())
                    }).collect();
                (graph.name.clone(), graph.outputs.clone(), graph.status_buffer.clone(), storage)
            }).collect();
            if rank_tuning_catalog.as_ref().is_some_and(|expected| *expected != tuning_catalog) {
                return Err(invalid("selected startup tuning catalogs differ between ranks"));
            }
            rank_tuning_catalog = Some(tuning_catalog);
            let catalog: BTreeSet<_> = execution.graphs.iter().map(|g|
                (g.name.clone(), g.kind.clone(), g.sampling_mode.clone(), g.batch_capacity,
                    g.token_capacity, g.prefill_capacity, g.packed_token_capacity, g.draft_tokens,
                    g.verify_tokens, g.draft_source, g.confidence_width,
                    g.tuned_bindings.iter().map(|binding| (binding.buffer.clone(), binding.tuning_graph.clone())).collect::<Vec<_>>())).collect();
            if rank_catalog.as_ref().is_some_and(|expected| *expected != catalog) {
                return Err(invalid("selected graph catalogs differ between ranks"));
            }
            rank_catalog = Some(catalog);
            let selected: HashSet<_> = execution.graphs.iter().map(|g| g.name.as_str())
                .chain(execution.tuning_graphs.iter().map(|g| g.name.as_str()))
                .chain(execution.persistent_workers.iter().map(|w| w.graph.as_str()))
                .collect();
            core.graphs.retain(|g| selected.contains(g.name.as_str()));
            let keep_codec_module = (self.prefix_cache.compression
                == crate::offload::KvCompression::Gpu)
                .then(|| codec_gpu_module(config))
                .flatten();
            prune_kernels(core, keep_codec_module)?;
        }
        let object = config
            .as_object_mut()
            .ok_or_else(|| invalid("server configuration must be an object"))?;
        object.insert("max_active".into(), active.into());
        object.insert("speculative_widths".into(), serde_json::json!(widths));
        object.insert("speculative_fixed_width".into(), serde_json::json!(fixed));
        if dual_catalog
            && let crate::model::ParallelismContract::DpEp {
                world_size,
                ep_hetero_recv_tokens,
                ep_max_local_tokens,
                ..
            } = parallelism
        {
            let normalized = crate::model::ParallelismContract::DpEp {
                world_size,
                ep_hetero_recv_tokens,
                ep_max_local_tokens,
                dp_ep_narrow_max_fleet_concurrency: selected_narrow_lanes,
            };
            object.insert(
                "parallelism".into(),
                serde_json::to_value(normalized).map_err(|error| {
                    invalid(format!("cannot serialize parallelism contract: {error}"))
                })?,
            );
        }
        if verification_token_limit.is_some() {
            object.insert(
                "speculative_token_capacity".into(),
                selected_token_capacity.into(),
            );
        }
        object.remove("history_drafts");
        object.remove("speculative_proposal_source");
        Ok(active)
    }
}

pub(super) fn codec_gpu_module(config: &Value) -> Option<&str> {
    config
        .pointer("/model_contract/cache/codec_layout/gpu_module")
        .and_then(|v| v.as_str())
}

fn generation_batch(
    graphs: &[super::protobuf::wire::ExecutionGraph],
    speculative: bool,
    active: usize,
) -> u64 {
    generation_batch_for_family(graphs, speculative, active, false)
}

fn generation_batch_for_family(
    graphs: &[super::protobuf::wire::ExecutionGraph],
    speculative: bool,
    active: usize,
    narrow: bool,
) -> u64 {
    let kind = if speculative { "speculative" } else { "decode" };
    graphs
        .iter()
        .filter(|g| {
            crate::execution::is_narrow_graph_name(&g.name) == narrow
                && g.kind == kind
                && (!speculative || g.draft_source == 1)
                && g.batch_capacity >= active as u64
        })
        .map(|g| g.batch_capacity)
        .min()
        .unwrap_or(active as u64)
}

fn within_batch_limit(
    graph: &super::protobuf::wire::ExecutionGraph,
    active: usize,
    max_batch: u64,
) -> bool {
    let needs_multiple = graph.kind == "mixed"
        || graph.batch_capacity >= 2
            && matches!(graph.kind.as_str(), "prefill" | "terminal_prefill");
    graph.batch_capacity <= max_batch && (active >= 2 || !needs_multiple)
}

fn within_family_batch_limit(
    graph: &super::protobuf::wire::ExecutionGraph,
    active: usize,
    max_batch: u64,
    narrow_active: usize,
    narrow_max_batch: u64,
) -> bool {
    if crate::execution::is_narrow_graph_name(&graph.name) {
        within_batch_limit(graph, narrow_active, narrow_max_batch)
    } else {
        within_batch_limit(graph, active, max_batch)
    }
}

/// Keep the authenticated graph metadata while selecting a batch. Fixed allocations,
/// payload spans, and relocations stay on the rank throughout startup.
pub(super) struct BatchCatalog {
    modules: Vec<super::format::Module>,
    functions: Vec<super::format::Function>,
    graphs: Vec<super::format::Graph>,
    execution: super::protobuf::wire::Execution,
}

impl BatchCatalog {
    pub(super) fn take(core: &mut Core) -> Self {
        Self {
            modules: std::mem::take(&mut core.modules),
            functions: std::mem::take(&mut core.functions),
            graphs: std::mem::take(&mut core.graphs),
            execution: core.execution.take().unwrap(),
        }
    }

    pub(super) fn select(
        &self,
        core: &mut Core,
        slots: usize,
        codec_module: Option<&str>,
    ) -> Result<()> {
        core.modules.clone_from(&self.modules);
        core.functions.clone_from(&self.functions);
        core.graphs.clone_from(&self.graphs);
        core.execution = Some(self.execution.clone());
        reduce_batch_catalog(core, slots, codec_module)?;
        Ok(())
    }
}

/// Serialized cubins and graph records provide a relative size across nested catalogs.
/// CUDA's resident charge for these resources is measured on the serving device.
pub(super) fn batch_resource_bytes(core: &Core, skip_module: Option<&str>) -> Option<u64> {
    core.modules
        .iter()
        .filter(|m| skip_module != Some(m.name.as_str()))
        .map(|m| &m.file)
        .chain(core.graphs.iter().map(|g| &g.resource))
        .try_fold(0u64, |sum, key| {
            sum.checked_add(core.resources.get(key)?.nbytes)
        })
        .filter(|&bytes| bytes > 0)
}

/// Increasing the batch must keep auxiliary host staging constant: even on a discrete GPU,
/// a larger image window can shrink the pinned expert pool and its device page-table charge.
pub(super) fn fixed_batch_staging(
    execution: &super::protobuf::wire::Execution,
    contract: &crate::model::PreparedContract,
    embedding_tokens: Option<usize>,
) -> bool {
    if !execution.persistent_workers.is_empty() {
        return false;
    }
    let graphs = &execution.graphs;
    let speculative = graphs.iter().any(|g| g.kind == "speculative");
    let batch = generation_batch(graphs, speculative, 1);
    let base = |g: &super::protobuf::wire::ExecutionGraph| within_batch_limit(g, 1, batch);
    let same_embedding = embedding_tokens.is_none_or(|tokens| {
        graphs
            .iter()
            .filter(|g| {
                base(g)
                    && crate::execution::GraphKind::try_from(g.kind.as_str()).is_ok_and(|kind| {
                        crate::engram::consumes(kind)
                            && !crate::execution::is_split_proposal_shape(
                                kind,
                                g.batch_capacity as usize,
                                g.token_capacity as usize,
                                g.packed_token_capacity as usize,
                                g.draft_tokens.unwrap_or(0) as usize,
                                g.confidence_width as usize,
                            )
                    })
            })
            .map(|g| g.packed_tokens())
            .max()
            == Some(tokens as u64)
    });
    same_embedding
        && (execution.async_transfers.is_empty()
            || graphs.iter().filter(|g| !base(g)).all(|g| {
                contract.graph(&g.name).is_ok_and(|graph| {
                    graph.inputs.iter().all(|input| {
                        input.source != crate::model::contract::ValueSource::ImageTensor
                    })
                })
            }))
}

/// Consecutive request counts that select the same nested set of prepared graphs.
pub(super) fn batch_catalog_ranges(core: &Core, maximum: usize) -> Vec<(usize, usize)> {
    let graphs = &core.execution.as_ref().unwrap().graphs;
    let speculative = graphs.iter().any(|g| g.kind == "speculative");
    let mut ranges = Vec::new();
    let mut previous_count = 0;
    for slots in 1..=maximum {
        let batch = generation_batch(graphs, speculative, slots);
        let count = graphs
            .iter()
            .filter(|g| within_batch_limit(g, slots, batch))
            .count();
        if count != previous_count || slots == 1 {
            ranges.push((slots, slots));
            previous_count = count;
        } else {
            ranges.last_mut().unwrap().1 = slots;
        }
    }
    ranges
}

/// Narrow a validated catalog during startup. Preserve all selected speculation widths,
/// tuning producers and persistent workers still reachable at the smaller batch capacity.
pub(super) fn reduce_batch_catalog(
    core: &mut Core,
    active: usize,
    keep_module: Option<&str>,
) -> Result<bool> {
    reduce_batch_catalog_with_narrow(core, active, 0, keep_module)
}

pub(super) fn reduce_batch_catalog_with_narrow(
    core: &mut Core,
    active: usize,
    narrow_lanes: usize,
    keep_module: Option<&str>,
) -> Result<bool> {
    let execution = core
        .execution
        .as_mut()
        .ok_or_else(|| invalid("rank lacks serving contract"))?;
    let speculative = execution.graphs.iter().any(|g| g.kind == "speculative");
    let max_batch = generation_batch_for_family(&execution.graphs, speculative, active, false);
    let narrow_active = narrow_lanes.min(active);
    let narrow_max_batch = if narrow_active > 0 {
        generation_batch_for_family(&execution.graphs, speculative, narrow_active, true)
    } else {
        0
    };
    let before = execution.graphs.len();
    execution.graphs.retain(|g| {
        within_family_batch_limit(g, active, max_batch, narrow_active, narrow_max_batch)
    });
    if execution.graphs.len() == before {
        return Ok(false);
    }
    let producers: HashSet<_> = execution
        .graphs
        .iter()
        .flat_map(|g| &g.tuned_bindings)
        .map(|b| b.tuning_graph.as_str())
        .collect();
    execution
        .tuning_graphs
        .retain(|g| producers.contains(g.name.as_str()));
    let names: HashSet<_> = execution
        .graphs
        .iter()
        .map(|g| g.name.as_str())
        .chain(execution.tuning_graphs.iter().map(|g| g.name.as_str()))
        .chain(
            execution
                .persistent_workers
                .iter()
                .map(|w| w.graph.as_str()),
        )
        .collect();
    core.graphs.retain(|g| names.contains(g.name.as_str()));
    prune_kernels(core, keep_module)?;
    Ok(true)
}

fn prune_kernels(core: &mut Core, keep_module: Option<&str>) -> Result<()> {
    let used: HashSet<_> = core
        .graphs
        .iter()
        .flat_map(|g| g.functions.iter().copied())
        .collect();
    core.functions.retain(|f| used.contains(&f.id));
    let modules: HashSet<_> = core
        .functions
        .iter()
        .map(|f| f.module.as_str())
        .collect();
    // Module globals can own persistent data referenced through opaque kernel arguments;
    // keep_module preserves a standalone GPU codec cubin when GPU compression is active.
    core.modules.retain(|module| {
        modules.contains(module.name.as_str())
            || !module.globals.is_empty()
            || module.name == crate::queued_copy::MODULE_NAME
            || keep_module == Some(module.name.as_str())
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use super::*;
    use crate::runtime_core::{format::*, protobuf::wire};
    use prost::Message;

    fn core() -> Core {
        let mut execution = wire::Execution {
            abi_version: crate::execution::ABI_VERSION,
            max_active: 4,
            input_frame_bytes: 8192,
            ..Default::default()
        };
        for batch in [1, 2, 4] {
            for enabled in [false, true] {
                for kind in ["init", "restore", "snapshot", "resume", "decode"] {
                    if enabled && kind == "decode" {
                        continue;
                    }
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("{kind}{batch}-{}", if enabled { "mtp" } else { "no-mtp" }),
                        kind: kind.try_into().unwrap(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: batch,
                        token_capacity: 1,
                        speculation_enabled: Some(enabled),
                        ..Default::default()
                    });
                }
            }
            for width in 1..=6 {
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("speculative{batch}x{width}"),
                    kind: "speculative".into(),
                    sampling_mode: "general".into(),
                    estimated_duration_ns: 1000,
                    batch_capacity: batch,
                    token_capacity: width,
                    packed_token_capacity: batch * width,
                    draft_tokens: Some(width as u32 - 1),
                    verify_tokens: Some(width as u32),
                    draft_source: wire::DraftSource::Mtp as i32,
                    ..Default::default()
                });
            }
        }
        let graphs = execution
            .graphs
            .iter()
            .enumerate()
            .map(|(function, g)| Graph {
                name: g.name.clone(),
                flags: 0,
                resource: g.name.clone(),
                node_count: 1,
                edge_count: 0,
                functions: vec![function],
                min_compute_sms: 0,
                max_cluster_size: 0,
            })
            .collect();
        let functions = execution
            .graphs
            .iter()
            .enumerate()
            .map(|(id, g)| Function {
                id,
                module: g.name.clone(),
                symbol: "kernel".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            })
            .collect();
        let modules = execution
            .graphs
            .iter()
            .map(|g| Module {
                name: g.name.clone(),
                file: format!("{}.cubin", g.name),
                globals: vec![],
            })
            .collect();
        Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            graphs,
            functions,
            modules,
            execution: Some(execution),
            context: Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            reservations: vec![],
            allocations: ["weights", "mtp-weights", "scratch"]
                .map(|name| Allocation {
                    name: name.into(),
                    nbytes: 8192,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                })
                .into(),
        }
    }

    fn tuning_core() -> Core {
        let mut core = core();
        let function = core.graphs.last().unwrap().functions[0];
        for name in ["tune", "unused_tune"] {
            core.graphs.push(Graph {
                name: name.into(), flags: 0, resource: name.into(), node_count: 1, edge_count: 0,
                functions: vec![function], min_compute_sms: 0, max_cluster_size: 0,
            });
        }
        let execution = core.execution.as_mut().unwrap();
        for name in ["winner", "status", "unused_winner", "unused_status"] {
            execution.buffers.push(wire::Buffer {
                name: name.into(), nbytes: 4, dtype: "int32".into(), shape: vec![1], strides: vec![1],
                ..Default::default()
            });
        }
        execution.tuning_graphs = vec![
            wire::TuningGraph { name: "tune".into(), outputs: vec!["winner".into()], status_buffer: "status".into() },
            wire::TuningGraph { name: "unused_tune".into(), outputs: vec!["unused_winner".into()], status_buffer: "unused_status".into() },
        ];
        for graph in &mut execution.graphs {
            if graph.name == "decode1-no-mtp" {
                graph.tuned_bindings.push(wire::TunedBinding { buffer: "winner".into(), tuning_graph: "tune".into() });
            }
        }
        core
    }

    #[test]
    fn selected_graphs_retain_startup_producers_and_their_kernels() {
        let core = tuning_core();
        let function = core.graphs.iter().find(|graph| graph.name == "tune").unwrap().functions[0];
        let mut cores = [core];
        LoadOptions { max_concurrency: Some(1), mtp_draft_tokens: Some(0), ..Default::default() }
            .select(&mut cores, &mut config()).unwrap();
        let core = &cores[0];
        assert!(core.graphs.iter().any(|graph| graph.name == "tune"));
        assert!(!core.graphs.iter().any(|graph| graph.name == "unused_tune"));
        assert!(core.functions.iter().any(|item| item.id == function));
        assert_eq!(core.execution.as_ref().unwrap().tuning_graphs.len(), 1);
    }

    #[test]
    fn startup_producer_selection_rejects_dangling_and_rank_mismatched_schemas() {
        for invalid in 0..4 {
            let mut cores = [tuning_core(), tuning_core()];
            let execution = cores[1].execution.as_mut().unwrap();
            match invalid {
                0 => execution.tuning_graphs[0].outputs[0] = "missing".into(),
                1 => execution.buffers.iter_mut().find(|buffer| buffer.name == "winner").unwrap().dtype = "float32".into(),
                2 => execution.tuning_graphs[0].name = "decode1-no-mtp".into(),
                _ => execution.tuning_graphs[1].outputs[0] = "winner".into(),
            }
            assert!(LoadOptions { max_concurrency: Some(1), mtp_draft_tokens: Some(0), ..Default::default() }
                .select(&mut cores, &mut config()).is_err());
        }
    }

    #[test]
    fn selected_graphs_retain_persistent_worker_and_reject_multi_rank_or_multiple_workers() {
        let worker_core = || {
            let mut core = core();
            let function = core.graphs.last().unwrap().functions[0];
            core.graphs.push(Graph {
                name: "worker_loop".into(),
                flags: 0,
                resource: "worker_loop".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![function],
                min_compute_sms: 0,
                max_cluster_size: 0,
            });
            core.execution.as_mut().unwrap().persistent_workers = vec![wire::PersistentWorker {
                worker_sm_count: 8,
                graph: "worker_loop".into(),
                stop_flag: Some(wire::Reference {
                    allocation: "worker_ctrl".into(),
                    offset: 0,
                }),
                metrics: None,
                metrics_count: 0,
            }];
            core
        };
        let mut single = [worker_core()];
        LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut single, &mut config())
        .unwrap();
        assert!(single[0].graphs.iter().any(|g| g.name == "worker_loop"));
        assert_eq!(
            single[0]
                .execution
                .as_ref()
                .unwrap()
                .persistent_workers
                .len(),
            1
        );
        assert_eq!(
            single[0].execution.as_ref().unwrap().persistent_workers[0].worker_sm_count,
            8
        );

        // Multi-rank persistent-worker cores must fail selection explicitly.
        let mut multi = [worker_core(), worker_core()];
        let multi_err = LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut multi, &mut config())
        .unwrap_err()
        .to_string();
        assert!(multi_err.contains("single-rank"), "{multi_err}");

        // Multiple persistent workers on one rank must fail selection explicitly.
        let mut two_workers = [worker_core()];
        let function = two_workers[0].graphs.last().unwrap().functions[0];
        two_workers[0].graphs.push(Graph {
            name: "worker_loop_2".into(),
            flags: 0,
            resource: "worker_loop_2".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![function],
            min_compute_sms: 0,
            max_cluster_size: 0,
        });
        two_workers[0]
            .execution
            .as_mut()
            .unwrap()
            .persistent_workers
            .push(wire::PersistentWorker {
                worker_sm_count: 8,
                graph: "worker_loop_2".into(),
                stop_flag: Some(wire::Reference {
                    allocation: "worker_ctrl".into(),
                    offset: 4,
                }),
                metrics: None,
                metrics_count: 0,
            });
        let multi_worker_err = LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut two_workers, &mut config())
        .unwrap_err()
        .to_string();
        assert!(
            multi_worker_err.contains("at most one persistent worker"),
            "{multi_worker_err}"
        );
    }

    fn config() -> Value {
        serde_json::json!({"speculative_token_capacity": 24, "speculative_widths": [1,2,3,4,5,6], "speculative_fixed_width": null})
    }

    #[test]
    fn numeric_kv_limit_must_hold_one_prepared_prefill_chunk() {
        let opts = LoadOptions { kv_cache_limit: "4096".parse().unwrap(), ..Default::default() };
        let mut cfg = config();
        cfg["prefill_chunk_size"] = 8192.into();
        let message = opts.select(&mut [core()], &mut cfg).unwrap_err().to_string();
        assert!(message.contains("4096 tokens cannot hold one prepared prefill chunk of 8192"));
    }

    #[test]
    fn narrowing_automatic_slots_matches_explicit_batch_catalogs() {
        for drafts in [None, Some(0)] {
            let options = LoadOptions {
                mtp_draft_tokens: drafts,
                ..Default::default()
            };
            let mut automatic = core();
            options
                .select(std::slice::from_mut(&mut automatic), &mut config())
                .unwrap();
            for slots in (1..=4).rev() {
                let mut explicit = core();
                LoadOptions {
                    max_concurrency: Some(slots),
                    ..options.clone()
                }
                .select(std::slice::from_mut(&mut explicit), &mut config())
                .unwrap();
                let reinitialize = reduce_batch_catalog(&mut automatic, slots, None).unwrap();
                assert_eq!(reinitialize, matches!(slots, 1 | 2));
                assert_eq!(automatic.execution, explicit.execution);
                assert!(
                    automatic
                        .graphs
                        .iter()
                        .map(|g| &g.name)
                        .eq(explicit.graphs.iter().map(|g| &g.name))
                );
                assert!(
                    automatic
                        .functions
                        .iter()
                        .map(|f| f.id)
                        .eq(explicit.functions.iter().map(|f| f.id))
                );
                assert!(
                    automatic
                        .modules
                        .iter()
                        .map(|m| &m.name)
                        .eq(explicit.modules.iter().map(|m| &m.name))
                );
            }
        }
    }

    #[test]
    fn mtp_only_catalog_loads_with_drafts_and_rejects_ordinary_execution() {
        for ranks in [1, 2, 16] {
            let catalog = || (0..ranks).map(|_| {
                let mut core = core();
                let execution = core.execution.as_mut().unwrap();
                execution.graphs.retain(|graph| graph.speculation_enabled != Some(false));
                for graph in &mut execution.graphs {
                    graph.speculation_enabled = Some(true);
                }
                let names: HashSet<_> = execution.graphs.iter().map(|graph| graph.name.clone()).collect();
                core.graphs.retain(|graph| names.contains(&graph.name));
                core
            }).collect::<Vec<_>>();
            let mut cores = catalog();
            LoadOptions::default().select(&mut cores, &mut config()).unwrap();
            for core in &cores {
                let execution = core.execution.as_ref().unwrap();
                assert!(execution.graphs.iter().all(|graph| graph.speculation_enabled == Some(true)));
                for batch in [1, 2, 4] {
                    assert!(execution.graphs.iter().any(|graph|
                        graph.kind == "speculative" && graph.batch_capacity == batch && graph.token_capacity == 1));
                }
            }
            let error = LoadOptions { mtp_draft_tokens: Some(0), ..Default::default() }
                .select(&mut catalog(), &mut config()).unwrap_err();
            assert!(error.to_string().contains("rank 0 lacks init graph"), "{error}");
        }
    }

    #[test]
    #[allow(deprecated)]
    fn rebuild_speculation_preserves_mtp_only_and_defaults_its_absence_to_false() {
        for mtp_only in [false, true] {
            let metadata = wire::RebuildSpeculation { mtp_only, ..Default::default() };
            let decoded = wire::RebuildSpeculation::decode(metadata.encode_to_vec().as_slice()).unwrap();
            assert_eq!(decoded.mtp_only, mtp_only);
        }
        let mut metadata = serde_json::to_value(wire::RebuildSpeculation::default()).unwrap();
        metadata.as_object_mut().unwrap().remove("mtp_only");
        assert!(!serde_json::from_value::<wire::RebuildSpeculation>(metadata).unwrap().mtp_only);
    }

    #[test]
    fn legacy_history_drafts_setting_is_ignored_without_changing_selected_graphs() {
        let mut baseline = [core()];
        LoadOptions::default()
            .select(&mut baseline, &mut config())
            .unwrap();
        for stored in [None, Some(false), Some(true)] {
            let mut configuration = config();
            if let Some(stored) = stored {
                let bytes = [0x68, u8::from(stored)];
                let mut contract = wire::ServingContract::decode(bytes.as_slice()).unwrap();
                contract.model_contract = Some(wire::ModelContract { version: 3, ..Default::default() });
                let decoded = super::super::protobuf::serving_contract(contract, 4).unwrap();
                configuration["history_drafts"] = decoded["history_drafts"].clone();
            }
            let mut cores = [core()];
            LoadOptions::default()
                .select(&mut cores, &mut configuration)
                .unwrap();
            assert!(configuration.get("history_drafts").is_none());
            assert!(configuration.get("speculative_proposal_source").is_none());
            assert_eq!(
                cores[0].execution.as_ref().unwrap().encode_to_vec(),
                baseline[0].execution.as_ref().unwrap().encode_to_vec()
            );
        }
    }

    #[test]
    fn legacy_copy_draft_graphs_are_ignored_on_hybrid_and_copy_only_cores() {
        // Hybrid core with MTP graphs at widths 1..=4 and legacy COPY_DRAFT graphs at widths 1..=6.
        let mut hybrid = core();
        {
            let execution = hybrid.execution.as_mut().unwrap();
            execution.graphs.retain(|g| g.kind != "speculative" || g.token_capacity <= 4);
            for batch in [1, 2, 4] {
                for width in 1..=6 {
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("copy-spec{batch}x{width}"),
                        kind: "speculative".into(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: batch,
                        token_capacity: width,
                        packed_token_capacity: batch * width,
                        draft_tokens: Some(width as u32 - 1),
                        verify_tokens: Some(width as u32),
                        draft_source: wire::DraftSource::CopyDraft as i32,
                        ..Default::default()
                    });
                }
            }
            execution.graphs.push(wire::ExecutionGraph {
                name: "copy-mixed4x6".into(),
                kind: "mixed".into(),
                sampling_mode: "general".into(),
                estimated_duration_ns: 1000,
                batch_capacity: 4,
                token_capacity: 6,
                prefill_capacity: 64,
                speculation_enabled: Some(true),
                draft_tokens: Some(5),
                verify_tokens: Some(6),
                draft_source: wire::DraftSource::CopyDraft as i32,
                ..Default::default()
            });
            refresh_graph_resources(&mut hybrid);
        }
        let mut hybrid_config = config();
        hybrid_config["prefill_chunk_size"] = 512.into();
        hybrid_config["history_drafts"] = true.into();
        hybrid_config["speculative_proposal_source"] = "mtp".into();
        LoadOptions::default()
            .select(std::slice::from_mut(&mut hybrid), &mut hybrid_config)
            .unwrap();
        assert_eq!(hybrid_config["speculative_widths"], serde_json::json!([1, 2, 3, 4]));
        assert!(hybrid_config.get("history_drafts").is_none());
        assert!(hybrid_config.get("speculative_proposal_source").is_none());
        assert!(
            hybrid
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .all(|g| g.draft_source != wire::DraftSource::CopyDraft as i32)
        );
        assert!(
            hybrid
                .graphs
                .iter()
                .all(|g| !g.name.starts_with("copy-"))
        );

        // Legacy copy-only core falls back cleanly to ordinary decode.
        let mut copy_only = core();
        for graph in &mut copy_only.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" {
                graph.draft_source = wire::DraftSource::CopyDraft as i32;
            }
        }
        let mut copy_config = config();
        copy_config["speculative_proposal_source"] = "copy".into();
        copy_config["speculative_fixed_width"] = 6.into();
        copy_config["history_drafts"] = true.into();
        LoadOptions::default()
            .select(std::slice::from_mut(&mut copy_only), &mut copy_config)
            .unwrap();
        assert_eq!(copy_config["speculative_widths"], serde_json::json!([]));
        assert!(copy_config["speculative_fixed_width"].is_null());
        assert!(copy_config.get("history_drafts").is_none());
        assert!(copy_config.get("speculative_proposal_source").is_none());
        let selected_graphs = &copy_only.execution.as_ref().unwrap().graphs;
        assert!(selected_graphs.iter().all(|g| g.kind != "speculative"));
        assert!(selected_graphs.iter().all(|g| g.draft_source == 0));
        assert_eq!(
            selected_graphs.iter().filter(|g| g.kind == "decode").count(),
            3
        );
    }

    #[test]
    fn embedding_worker_options_reject_invalid_counts_and_resident_storage() {
        assert_eq!(
            LoadOptions::default().embedding_workers(),
            if cfg!(windows) { 4 } else { 1 }
        );
        let resident = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            ..Default::default()
        };
        resident.select(&mut [core()], &mut config()).unwrap();
        let single = LoadOptions {
            embedding_table_workers: Some(1),
            ..Default::default()
        };
        assert_eq!(single.embedding_workers(), 1);
        single.select(&mut [core()], &mut config()).unwrap();
        for workers in [2, 4, 8] {
            let options = LoadOptions {
                embedding_table_workers: Some(workers),
                ..Default::default()
            };
            options.select(&mut [core()], &mut config()).unwrap();
            assert_eq!(options.embedding_workers(), workers);
        }
        for workers in [0, 3, 5] {
            let options = LoadOptions {
                embedding_table_workers: Some(workers),
                ..Default::default()
            };
            assert!(
                options
                    .select(&mut [core()], &mut config())
                    .unwrap_err()
                    .to_string()
                    .contains("workers must be")
            );
        }
        let options = LoadOptions {
            embedding_table_workers: Some(2),
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            ..Default::default()
        };
        assert!(
            options
                .select(&mut [core()], &mut config())
                .unwrap_err()
                .to_string()
                .contains("require disk storage")
        );
    }

    #[test]
    fn indeterminate_graph_durations_are_loadable() {
        let mut core = core();
        core.execution.as_mut().unwrap().graphs[0].estimated_duration_ns = 0;
        LoadOptions::default()
            .select(&mut [core], &mut config())
            .unwrap();
    }

    #[test]
    fn embedding_cache_defaults_follow_storage_and_memory_topology() {
        use crate::engram::Storage;
        for storage in [None, Some(Storage::Disk)] {
            let mut options = LoadOptions {
                embedding_table_storage: storage,
                ..Default::default()
            };
            options.select(&mut [core()], &mut config()).unwrap();
            assert_eq!(options.embedding_cache_bytes(true, false), 4 << 30);
            assert_eq!(options.embedding_cache_bytes(true, true), 1 << 30);
            assert_eq!(options.embedding_cache_bytes(false, false), 0);
            assert_eq!(options.embedding_cache_bytes(false, true), 0);
            for bytes in [0, 2 << 30, 8 << 30] {
                options.embedding_table_cache_bytes = Some(bytes);
                options.select(&mut [core()], &mut config()).unwrap();
                assert_eq!(options.embedding_cache_bytes(true, false), bytes);
                assert_eq!(options.embedding_cache_bytes(true, true), bytes);
            }
        }
        for bytes in [None, Some(0)] {
            let options = LoadOptions {
                embedding_table_storage: Some(Storage::Ram),
                embedding_table_cache_bytes: bytes,
                ..Default::default()
            };
            options.select(&mut [core()], &mut config()).unwrap();
            assert_eq!(options.embedding_cache_bytes(true, false), 0);
            assert_eq!(options.embedding_cache_bytes(true, true), 0);
        }
    }

    #[test]
    fn resident_scale_defaults_follow_storage_and_memory_topology() {
        use crate::engram::Storage;
        for storage in [None, Some(Storage::Disk), Some(Storage::Ram)] {
            for override_value in [None, Some(false), Some(true)] {
                let options = LoadOptions {
                    embedding_table_storage: storage,
                    embedding_table_resident_scales: override_value,
                    ..Default::default()
                };
                for integrated in [false, true] {
                    assert!(!options.embedding_resident_scales(false, integrated));
                    assert_eq!(
                        options.embedding_resident_scales(true, integrated),
                        storage != Some(Storage::Ram) && override_value.unwrap_or(!integrated)
                    );
                }
                assert_eq!(
                    options.validate_embedding_resident_scales(false, false).is_ok(),
                    override_value != Some(true)
                );
                assert_eq!(
                    options.validate_embedding_resident_scales(true, false).is_ok(),
                    override_value != Some(true)
                );
                assert!(options.validate_embedding_resident_scales(true, true).is_ok());
            }
        }
    }

    #[test]
    fn cached_disk_rows_reject_resident_table_storage_before_cuda() {
        let options = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            embedding_table_cache_bytes: Some(1 << 30),
            ..Default::default()
        };
        assert!(
            options
                .select(&mut [core()], &mut config())
                .unwrap_err()
                .to_string()
                .contains("embedding row cache requires disk table storage")
        );
    }

    #[test]
    fn resident_scales_allow_cached_disk_rows_and_reject_whole_table_ram() {
        let mut options = LoadOptions {
            embedding_table_resident_scales: Some(true),
            embedding_table_cache_bytes: Some(1 << 30),
            ..Default::default()
        };
        options.select(&mut [core()], &mut config()).unwrap();
        options.embedding_table_cache_bytes = Some(0);
        options.embedding_table_storage = Some(crate::engram::Storage::Ram);
        assert!(
            options
                .select(&mut [core()], &mut config())
                .unwrap_err()
                .to_string()
                .contains("resident embedding scales require disk table storage")
        );
    }

    #[test]
    fn offload_identity_separates_selected_state_without_fragmenting_compatible_limits() {
        let mut identities = HashMap::new();
        for concurrency in 1..=4 {
            for drafts in 0..=5 {
                for adaptive in [false, true] {
                    let mut core = core();
                    let mut config = config();
                    config["identity"] = "01".repeat(32).into();
                    LoadOptions {
                        max_concurrency: Some(concurrency),
                        mtp_draft_tokens: Some(drafts),
                        adaptive_verification: Some(adaptive),
                        ..Default::default()
                    }
                    .select(std::slice::from_mut(&mut core), &mut config)
                    .unwrap();
                    let identity = super::super::model::offload_identity(&config).unwrap();
                    assert_ne!(identity, [1; 32]);
                    let state = if drafts == 0 { "ordinary" } else { "mtp" };
                    assert_eq!(*identities.entry(state).or_insert(identity), identity);
                }
            }
        }
        assert_eq!(identities.values().collect::<HashSet<_>>().len(), 2);

        // Legacy copy-only cores ignore copy graphs and map to the ordinary identity.
        let mut copy_core = core();
        for graph in &mut copy_core.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" {
                graph.draft_source = wire::DraftSource::CopyDraft as i32;
            }
        }
        let mut copy_config = config();
        copy_config["identity"] = "01".repeat(32).into();
        copy_config["speculative_proposal_source"] = "copy".into();
        LoadOptions::default()
            .select(std::slice::from_mut(&mut copy_core), &mut copy_config)
            .unwrap();
        assert_eq!(
            super::super::model::offload_identity(&copy_config).unwrap(),
            identities["ordinary"]
        );

        let mut config = config();
        config["identity"] = "01".repeat(32).into();
        config["speculative_fixed_width"] = 1.into();
        LoadOptions::default()
            .select(&mut [core()], &mut config)
            .unwrap();
        assert_eq!(
            super::super::model::offload_identity(&config).unwrap(),
            identities["ordinary"]
        );
        config["identity"] = "02".repeat(32).into();
        assert_ne!(
            super::super::model::offload_identity(&config).unwrap(),
            identities["ordinary"]
        );
    }

    #[test]
    fn offload_identity_respects_default_proposals_and_overridden_fixed_policy() {
        let mut adaptive_config = config();
        adaptive_config["identity"] = "ab".repeat(32).into();
        LoadOptions::default()
            .select(&mut [core()], &mut adaptive_config)
            .unwrap();
        let speculative = super::super::model::offload_identity(&adaptive_config).unwrap();
        adaptive_config["speculative_proposal_source"] = "mtp".into();
        adaptive_config["identity"] = "AB".repeat(32).into();
        assert_eq!(
            super::super::model::offload_identity(&adaptive_config).unwrap(),
            speculative
        );
        for adaptive in [None, Some(false), Some(true)] {
            let mut config = config();
            config["identity"] = "ab".repeat(32).into();
            config["speculative_fixed_width"] = 1.into();
            LoadOptions {
                adaptive_verification: adaptive,
                ..Default::default()
            }
            .select(&mut [core()], &mut config)
            .unwrap();
            assert_eq!(
                super::super::model::offload_identity(&config).unwrap() == speculative,
                adaptive == Some(true)
            );
        }
    }

    #[test]
    fn draft_count_and_verification_width_are_independent_selection_axes() {
        for limit in [3, 5] {
            let mut p = core();
            for drafts in [3, 5] {
                let name = format!("speculative2-mtp{drafts}-verify2");
                p.execution
                    .as_mut()
                    .unwrap()
                    .graphs
                    .push(wire::ExecutionGraph {
                        name: name.clone(),
                        kind: "speculative".into(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: 2,
                        token_capacity: 2,
                        packed_token_capacity: 4,
                        draft_tokens: Some(drafts),
                        verify_tokens: Some(2),
                        draft_source: 1,
                        ..Default::default()
                    });
                p.graphs.push(Graph {
                    name,
                    resource: "graph".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                });
            }
            LoadOptions {
                max_concurrency: Some(2),
                mtp_draft_tokens: Some(limit),
                adaptive_verification: Some(true),
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut config())
            .unwrap();
            let variants: Vec<_> = p
                .execution
                .unwrap()
                .graphs
                .into_iter()
                .filter(|g| {
                    g.kind == "speculative" && g.batch_capacity == 2 && g.verify_tokens == Some(2)
                })
                .collect();
            assert_eq!(variants.len(), 1);
            assert_eq!(variants[0].draft_tokens, Some(limit as u32));
        }
    }

    #[test]
    fn draft_limit_comes_from_draft_declarations_not_verification_capacity() {
        let mut p = core();
        p.execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| g.token_capacity <= 2);
        for graph in &mut p.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" && graph.token_capacity == 2 {
                graph.draft_tokens = Some(5);
            }
        }
        let names: HashSet<_> = p
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|g| g.name.clone())
            .collect();
        p.graphs.retain(|g| names.contains(&g.name));
        let mut config =
            serde_json::json!({"speculative_token_capacity": 24, "speculative_widths": [1,2]});
        LoadOptions {
            mtp_draft_tokens: Some(5),
            adaptive_verification: Some(false),
            ..Default::default()
        }
        .select(std::slice::from_mut(&mut p), &mut config)
        .unwrap();
        assert_eq!(config["speculative_fixed_width"], 2);
        assert!(
            p.execution
                .unwrap()
                .graphs
                .iter()
                .filter(|g| g.kind == "speculative")
                .all(
                    |g| (g.draft_tokens == Some(0) && g.verify_tokens == Some(1))
                        || (g.draft_tokens == Some(5) && g.verify_tokens == Some(2))
                )
        );
    }

    #[test]
    fn every_concurrency_and_width_reduction_selects_only_required_graphs() {
        for concurrency in 1usize..=4 {
            for drafts in 0..=5 {
                for adaptive in [false, true] {
                    let mut cores = vec![core(), core()];
                    let mut config = config();
                    let options = LoadOptions {
                        max_concurrency: Some(concurrency),
                        mtp_draft_tokens: Some(drafts),
                        adaptive_verification: Some(adaptive),
                        ..Default::default()
                    };
                    options.select(&mut cores, &mut config).unwrap();
                    let batches = concurrency.next_power_of_two().ilog2() as usize + 1;
                    let expected = batches
                        * (4 + if adaptive {
                            drafts + 1
                        } else if drafts == 0 {
                            1
                        } else {
                            2
                        });
                    for core in &cores {
                        let execution = core.execution.as_ref().unwrap();
                        assert_eq!(execution.max_active, 4);
                        assert_eq!(execution.input_frame_bytes, 8192);
                        assert_eq!(core.graphs.len(), expected);
                        assert_eq!(core.functions.len(), expected);
                        assert_eq!(core.modules.len(), expected);
                        assert_eq!(core.allocations.len(), 3);
                        assert_eq!(core.allocations[1].name, "mtp-weights");
                        for graph in &core.graphs {
                            assert_eq!(
                                core
                                    .functions
                                    .iter()
                                    .find(|f| f.id == graph.functions[0])
                                    .unwrap()
                                    .module,
                                graph.name
                            );
                        }
                    }
                    assert_eq!(config["max_active"], concurrency);
                    assert_eq!(
                        config["speculative_widths"].as_array().unwrap().len(),
                        if drafts == 0 { 0 } else { 6 }
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_limits_and_missing_graphs_fail_before_resource_loading() {
        for options in [
            LoadOptions {
                max_concurrency: Some(0),
                ..Default::default()
            },
            LoadOptions {
                max_concurrency: Some(5),
                ..Default::default()
            },
            LoadOptions {
                mtp_draft_tokens: Some(6),
                ..Default::default()
            },
        ] {
            assert!(options.select(&mut [core()], &mut config()).is_err());
        }
        let mut p = core();
        p.graphs.retain(|g| g.name != "speculative2x3");
        p.execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| g.name != "speculative2x3");
        let options = LoadOptions {
            mtp_draft_tokens: Some(2),
            adaptive_verification: Some(false),
            ..Default::default()
        };
        assert!(
            options
                .select(&mut [p], &mut config())
                .unwrap_err()
                .to_string()
                .contains("batch 2")
        );
    }

    #[test]
    fn tensor_parallel_catalogs_must_match() {
        let mut cores = vec![core(), core()];
        cores[1].graphs.retain(|g| g.name != "speculative2x3");
        cores[1]
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| g.name != "speculative2x3");
        assert!(
            LoadOptions::default()
                .select(&mut cores, &mut config())
                .unwrap_err()
                .to_string()
                .contains("catalogs differ")
        );
    }

    #[test]
    fn policy_defaults_and_overrides_select_the_recorded_catalog() {
        let mut fixed_config = config();
        fixed_config["speculative_fixed_width"] = 6.into();
        let mut cores = [core()];
        LoadOptions::default()
            .select(&mut cores, &mut fixed_config)
            .unwrap();
        assert_eq!(cores[0].graphs.len(), 18);
        let mut cores = [core()];
        LoadOptions {
            mtp_draft_tokens: Some(2),
            adaptive_verification: Some(true),
            ..Default::default()
        }
        .select(&mut cores, &mut fixed_config)
        .unwrap();
        assert!(fixed_config["speculative_fixed_width"].is_null());
        assert_eq!(cores[0].graphs.len(), 21);
    }

    #[test]
    fn queued_upload_module_survives_batch_selection() {
        let mut core = core();
        core.modules.push(Module {
            name: crate::queued_copy::MODULE_NAME.into(),
            file: "uploads.cubin".into(),
            globals: vec![],
        });
        let mut cores = [core];
        LoadOptions { max_concurrency: Some(1), ..Default::default() }
            .select(&mut cores, &mut config()).unwrap();
        assert!(cores[0].modules.iter().any(|m| m.name == crate::queued_copy::MODULE_NAME));
    }

    #[test]
    fn globals_remain_even_when_their_module_has_no_selected_kernel() {
        let mut core = core();
        core.modules.push(Module {
            name: "data".into(),
            file: "data.cubin".into(),
            globals: vec![Global {
                symbol: "weights".into(),
                file: "weights.bin".into(),
                nbytes: 8,
                relocations: vec![],
            }],
        });
        let mut cores = [core];
        LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores, &mut config())
        .unwrap();
        assert_eq!(cores[0].graphs.len(), 5);
        assert_eq!(cores[0].modules.len(), 6);
        assert_eq!(cores[0].modules.last().unwrap().name, "data");
    }

    #[test]
    fn pinned_zero_selects_ordinary_operations_and_disables_draft_scheduling() {
        for adaptive in [None, Some(false), Some(true)] {
            let mut p = core();
            let mut config = config();
            config["history_drafts"] = true.into();
            LoadOptions {
                mtp_draft_tokens: Some(0),
                adaptive_verification: adaptive,
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut config)
            .unwrap();
            assert_eq!(config["speculative_widths"], serde_json::json!([]));
            assert!(config["speculative_fixed_width"].is_null());
            assert!(config.get("history_drafts").is_none());
            assert!(
                p.execution
                    .as_ref()
                    .unwrap()
                    .graphs
                    .iter()
                    .all(|g| g.speculation_enabled == Some(false))
            );
            assert_eq!(
                p.execution
                    .as_ref()
                    .unwrap()
                    .graphs
                    .iter()
                    .filter(|g| g.kind == "decode")
                    .count(),
                3
            );
        }
        let mut config = config();
        config["speculative_fixed_width"] = 1.into();
        LoadOptions::default()
            .select(&mut [core()], &mut config)
            .unwrap();
        assert_eq!(config["speculative_widths"], serde_json::json!([]));
    }

    #[test]
    fn pinned_zero_requires_ordinary_decode_instead_of_using_speculative_width_one() {
        let mut p = core();
        let names: HashSet<_> = p
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .filter(|g| g.kind == "decode")
            .map(|g| g.name.clone())
            .collect();
        p.execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| !names.contains(&g.name));
        p.graphs.retain(|g| !names.contains(&g.name));
        let error = LoadOptions {
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut [p], &mut config())
        .unwrap_err();
        assert!(error.to_string().contains("lacks decode graph"));
    }

    #[test]
    fn prefill_selection_matches_the_decode_mode() {
        for drafts in [0, 5] {
            let mut p = core();
            for enabled in [false, true] {
                let name = format!("prefill64-{enabled}");
                p.execution
                    .as_mut()
                    .unwrap()
                    .graphs
                    .push(wire::ExecutionGraph {
                        name: name.clone(),
                        kind: "prefill".into(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: 1,
                        token_capacity: 64,
                        speculation_enabled: Some(enabled),
                        ..Default::default()
                    });
                p.graphs.push(Graph {
                    name,
                    resource: "prefill".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                });
            }
            LoadOptions {
                mtp_draft_tokens: Some(drafts),
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut config())
            .unwrap();
            let selected: Vec<_> = p
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .filter(|g| g.kind == "prefill")
                .collect();
            assert_eq!(selected.len(), 1);
            assert_eq!(selected[0].speculation_enabled, Some(drafts > 0));
        }
    }
    fn mixed_core() -> Core {
        let mut p = core();
        for enabled in [false, true] {
            for prefill in [64, 512] {
                for width in if enabled { vec![1, 3, 6] } else { vec![1] } {
                    let name = format!("mixed-4-{prefill}-{width}-{enabled}");
                    p.execution
                        .as_mut()
                        .unwrap()
                        .graphs
                        .push(wire::ExecutionGraph {
                            name: name.clone(),
                            kind: "mixed".into(),
                            sampling_mode: "general".into(),
                            batch_capacity: 4,
                            token_capacity: width,
                            prefill_capacity: prefill,
                            speculation_enabled: Some(enabled),
                            draft_tokens: enabled.then_some(width as u32 - 1),
                            verify_tokens: enabled.then_some(width as u32),
                            draft_source: if enabled { 1 } else { 0 },
                            ..Default::default()
                        });
                    p.graphs.push(Graph {
                        name,
                        resource: "mixed".into(),
                        node_count: 1,
                        edge_count: 0,
                        flags: 0,
                        functions: vec![0],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    });
                }
            }
        }
        p
    }

    #[test]
    fn mixed_selection_preserves_prompt_variants_and_applies_decode_limits() {
        for (drafts, adaptive, widths) in [
            (0, true, vec![1]),
            (2, true, vec![1, 3]),
            (2, false, vec![1, 3]),
        ] {
            let mut p = mixed_core();
            let mut c = config();
            c["prefill_chunk_size"] = 512.into();
            LoadOptions {
                mtp_draft_tokens: Some(drafts),
                adaptive_verification: Some(adaptive),
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut c)
            .unwrap();
            let mixed: Vec<_> = p
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .filter(|g| g.kind == "mixed")
                .collect();
            assert_eq!(mixed.len(), 2 * widths.len());
            for prefill in [64, 512] {
                for &width in &widths {
                    let graph = mixed
                        .iter()
                        .find(|g| g.prefill_capacity == prefill && g.token_capacity == width)
                        .unwrap();
                    assert_eq!(graph.speculation_enabled, Some(drafts > 0));
                    assert_eq!(graph.packed_tokens(), prefill + 3 * width);
                }
            }
        }
    }

    #[test]
    fn mixed_selection_rejects_rank_shape_mismatch_and_invalid_mode() {
        let mut ranks = [mixed_core(), mixed_core()];
        let mut c = config();
        c["prefill_chunk_size"] = 512.into();
        ranks[1]
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .iter_mut()
            .find(|g| g.kind == "mixed" && g.speculation_enabled == Some(true))
            .unwrap()
            .prefill_capacity = 128;
        assert!(
            LoadOptions::default()
                .select(&mut ranks, &mut c)
                .unwrap_err()
                .to_string()
                .contains("catalogs differ")
        );
        for mutation in 0..4 {
            let mut p = mixed_core();
            let g = p
                .execution
                .as_mut()
                .unwrap()
                .graphs
                .iter_mut()
                .find(|g| g.kind == "mixed")
                .unwrap();
            match mutation {
                0 => g.speculation_enabled = None,
                1 => g.token_capacity = 3,
                2 => g.prefill_capacity = 65,
                _ => g.prefill_capacity = 1024,
            }
            let mut c = config();
            c["prefill_chunk_size"] = 512.into();
            assert!(LoadOptions::default().select(&mut [p], &mut c).is_err());
        }
    }

    fn refresh_graph_resources(core: &mut Core) {
        core.graphs = core.execution.as_ref().unwrap().graphs.iter().map(|graph| Graph {
            name: graph.name.clone(), flags: 0, resource: graph.name.clone(),
            node_count: 1, edge_count: 0, functions: vec![0],
            min_compute_sms: 0, max_cluster_size: 0,
        }).collect();
    }

    fn round_core(active: usize, budget: usize, confidence: bool) -> Core {
        let mut core = core();
        let execution = core.execution.as_mut().unwrap();
        execution.max_active = active as u64;
        execution.graphs.retain(|graph| graph.kind != "speculative" && graph.batch_capacity <= active.next_power_of_two() as u64);
        let state_templates: Vec<_> = execution.graphs.iter().filter(|graph| graph.batch_capacity == 4).cloned().collect();
        for batch in [8u64, 16, 32, 64, 128, 256, 512].into_iter().filter(|batch| *batch <= active.next_power_of_two() as u64) {
            for template in &state_templates {
                let mut graph = template.clone();
                graph.name = format!("{}-b{batch}-{:?}", graph.kind, graph.speculation_enabled);
                graph.batch_capacity = batch;
                execution.graphs.push(graph);
            }
        }
        for batch in [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 64, 128, 256, 512].into_iter().filter(|batch| *batch <= active.next_power_of_two()) {
            execution.graphs.push(wire::ExecutionGraph {
                name: format!("round-b{batch}-d0-w1-p{batch}"), kind: "speculative".into(),
                sampling_mode: "general".into(), batch_capacity: batch as u64,
                token_capacity: 1, packed_token_capacity: batch as u64,
                draft_tokens: Some(0), verify_tokens: Some(1), draft_source: 1,
                ..Default::default()
            });
            for depth in [1u32, 3, 5] {
                for rows in batch..=(batch * 6).min(budget) {
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("round-b{batch}-d{depth}-w6-p{rows}"), kind: "speculative".into(),
                        sampling_mode: "general".into(), batch_capacity: batch as u64,
                        token_capacity: 6, packed_token_capacity: rows as u64,
                        draft_tokens: Some(depth), verify_tokens: Some(6), draft_source: 1,
                        confidence_width: if confidence { depth } else { 0 },
                        ..Default::default()
                    });
                }
            }
        }
        refresh_graph_resources(&mut core);
        core
    }

    fn round_config(budget: usize) -> Value {
        serde_json::json!({"speculative_token_capacity": budget, "speculative_widths": [1,6]})
    }

    #[test]
    fn every_count_in_a_batch_range_selects_the_same_resources_up_to_32_slots() {
        let maximum = 32;
        let mut core = round_core(maximum, 48, false);
        LoadOptions::default()
            .select(std::slice::from_mut(&mut core), &mut round_config(48))
            .unwrap();
        let ranges = batch_catalog_ranges(&core, maximum);
        assert_eq!(ranges.first().unwrap().0, 1);
        assert_eq!(ranges.last().unwrap().1, maximum);
        assert!(ranges.len() < maximum);
        let catalog = BatchCatalog::take(&mut core);
        let mut previous = HashSet::new();
        let mut expected = 1;
        for (first, last) in ranges {
            assert_eq!(first, expected);
            let mut at_first = None;
            for slots in first..=last {
                catalog.select(&mut core, slots, None).unwrap();
                let names: HashSet<_> = core.graphs.iter().map(|g| g.name.clone()).collect();
                if let Some(ref names_at_first) = at_first {
                    assert_eq!(&names, names_at_first);
                } else {
                    assert!(previous.is_subset(&names) && previous != names);
                    at_first = Some(names);
                }
                expected += 1;
            }
            previous = at_first.unwrap();
        }
        assert_eq!(expected, maximum + 1);
    }

    #[test]
    fn selection_accepts_128_256_and_512_prepared_lanes_and_rejects_513() {
        for prepared in [128usize, 256, 512] {
            let mut ranks = [round_core(prepared, prepared, true)];
            let mut cfg = round_config(prepared);
            LoadOptions::default().select(&mut ranks, &mut cfg).unwrap();

            let mut narrowed = [round_core(prepared, prepared, true)];
            let mut narrowed_cfg = round_config(prepared);
            LoadOptions {
                max_concurrency: Some(prepared - 16),
                ..Default::default()
            }
            .select(&mut narrowed, &mut narrowed_cfg)
            .unwrap();
            assert!(
                narrowed[0]
                    .execution
                    .as_ref()
                    .unwrap()
                    .graphs
                    .iter()
                    .any(|g| g.batch_capacity == prepared as u64)
            );
        }
        let mut oversized = [round_core(512, 512, true)];
        oversized[0].execution.as_mut().unwrap().max_active = 513;
        assert!(
            LoadOptions::default()
                .select(&mut oversized, &mut round_config(512))
                .is_err()
        );
    }

    #[test]
    fn select_and_plan_caches_accept_65_128_256_and_512_request_lanes() {
        let with_cache_allocs = |prepared: usize| {
            let mut rank = round_core(prepared, prepared.next_power_of_two(), true);
            for (name, capacity, unit_bytes, maximum) in [
                ("state", 0, 8u64 << 20, 8192u64),
                ("kv", 1, 1u64 << 20, 100_000u64),
            ] {
                rank.allocations.push(Allocation {
                    name: name.into(),
                    nbytes: 0,
                    alignment: 65536,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: Some(if capacity == 0 { 0x1_0000_0000 } else { 0x20_0000_0000 }),
                    memory: Memory::Device,
                    sizing: Some(wire::Sizing {
                        capacity,
                        unit_bytes,
                        minimum: 0,
                        maximum,
                    }),
                });
            }
            rank
        };
        for prepared in [65usize, 128, 256, 512] {
            let mut ranks = [with_cache_allocs(prepared)];
            let mut cfg = round_config(prepared.next_power_of_two());
            LoadOptions::default().select(&mut ranks, &mut cfg).unwrap();
            let active = cfg["max_active"].as_u64().unwrap();
            assert_eq!(active, prepared as u64);
            let (rows, pages, snapshots) = super::super::memory::capacities(
                &ranks,
                &[256 << 30],
                active,
                6,
                64,
                None,
                |_, _| Some(0),
            )
            .unwrap_or_else(|err| panic!("load planning failed for prepared={prepared}: {err}"));
            assert_eq!(rows - snapshots, 1 + active * 6);
            assert!(pages >= active * 128);
        }
        let mut narrowed = [with_cache_allocs(128)];
        let mut narrowed_cfg = round_config(128);
        LoadOptions {
            max_concurrency: Some(65),
            ..Default::default()
        }
        .select(&mut narrowed, &mut narrowed_cfg)
        .unwrap();
        let active = narrowed_cfg["max_active"].as_u64().unwrap();
        assert_eq!(active, 65);
        let (rows, pages, snapshots) = super::super::memory::capacities(
            &narrowed,
            &[256 << 30],
            active,
            6,
            64,
            None,
            |_, _| Some(0),
        )
        .unwrap();
        assert_eq!(rows - snapshots, 1 + 65 * 6);
        assert!(pages >= 65 * 128);
    }

    #[test]
    fn complete_round_selection_uses_true_captured_depth_and_retains_wide_targets() {
        for requested in [1usize, 2, 3, 4, 5] {
            let mut ranks = [round_core(8, 48, true), round_core(8, 48, true)];
            LoadOptions { mtp_draft_tokens: Some(requested), ..Default::default() }
                .select(&mut ranks, &mut round_config(48)).unwrap();
            let expected = [1, 3, 5].into_iter().filter(|depth| *depth <= requested).max().unwrap() as u32;
            for core in ranks {
                let graphs = &core.execution.unwrap().graphs;
                for batch in [1u64, 2, 4, 8] {
                    let rounds: Vec<_> = graphs.iter().filter(|graph| graph.kind == "speculative" && graph.batch_capacity == batch).collect();
                    assert!(rounds.iter().any(|graph| graph.token_capacity == 1 && graph.draft_tokens == Some(0) && graph.packed_token_capacity == batch));
                    assert!(rounds.iter().filter(|graph| graph.token_capacity > 1).all(|graph| graph.token_capacity == 6 && graph.draft_tokens == Some(expected) && graph.confidence_width == expected));
                    assert!(rounds.iter().any(|graph| graph.token_capacity == 6));
                }
            }
        }
    }

    #[test]
    fn exact_and_maximum_round_budgets_preserve_partial_and_pending_only_geometry() {
        for active in [1usize, 3, 8, 32] {
            for budget in [1usize, 3, 7, 8, 9, 24, 32, 128] {
                for exact in [false, true] {
                    let mut ranks = [round_core(active, 128, false), round_core(active, 128, false)];
                    let options = LoadOptions {
                        mtp_verification_token_budget: exact.then_some(budget),
                        mtp_max_verification_token_budget: (!exact).then_some(budget),
                        ..Default::default()
                    };
                    let mut config = round_config(128);
                    options.select(&mut ranks, &mut config).unwrap();
                    assert_eq!(config["speculative_token_capacity"], budget);
                    for core in ranks {
                        let graphs = &core.execution.unwrap().graphs;
                        for batch in [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 64].into_iter().filter(|batch| *batch <= active.next_power_of_two()) {
                            assert!(graphs.iter().any(|graph| graph.kind == "speculative" && graph.batch_capacity == batch as u64 && graph.token_capacity == 1 && graph.draft_tokens == Some(0)));
                            let rows: BTreeSet<_> = graphs.iter().filter(|graph| graph.kind == "speculative" && graph.batch_capacity == batch as u64 && graph.token_capacity == 6).map(|graph| graph.packed_token_capacity as usize).collect();
                            let upper = budget.min(batch * 6);
                            let expected: BTreeSet<_> = if upper < batch { BTreeSet::new() }
                                else if exact { [upper].into_iter().collect() }
                                else { (batch..=upper).collect() };
                            assert_eq!(rows, expected, "active={active} budget={budget} batch={batch} exact={exact}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn budget_selection_preserves_captured_limits_and_concurrency_reductions() {
        for concurrency in 1usize..=8 {
            for exact in [false, true] {
                let mut core = round_core(8, 9, true);
                LoadOptions {
                    max_concurrency: Some(concurrency),
                    mtp_verification_token_budget: exact.then_some(9),
                    mtp_max_verification_token_budget: (!exact).then_some(24),
                    ..Default::default()
                }.select(std::slice::from_mut(&mut core), &mut round_config(9)).unwrap();
                assert!(core.execution.unwrap().graphs.iter().all(|graph|
                    graph.batch_capacity <= concurrency.next_power_of_two() as u64
                    && (graph.kind != "speculative" || graph.token_capacity == 1 || graph.packed_token_capacity <= 9)));
            }
        }
    }

    #[test]
    fn round_budgets_reject_missing_required_shapes_on_either_rank() {
        for exact in [false, true] {
            for rank in [0usize, 1] {
                for width in [1, 6] {
                    let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
                    ranks[rank].execution.as_mut().unwrap().graphs.retain(|graph|
                        !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.token_capacity == width));
                    refresh_graph_resources(&mut ranks[rank]);
                    let error = LoadOptions {
                        mtp_verification_token_budget: exact.then_some(24),
                        mtp_max_verification_token_budget: (!exact).then_some(24),
                        ..Default::default()
                    }.select(&mut ranks, &mut round_config(48)).unwrap_err().to_string();
                    assert!(error.contains(&format!("rank {rank}")) && error.contains("batch 4"), "{error}");
                }
            }
        }
        let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
        ranks[1].execution.as_mut().unwrap().graphs.retain(|graph|
            !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.packed_token_capacity == 7));
        refresh_graph_resources(&mut ranks[1]);
        assert!(LoadOptions { mtp_max_verification_token_budget: Some(24), ..Default::default() }
            .select(&mut ranks, &mut round_config(48)).unwrap_err().to_string().contains("catalogs differ"));
    }

    #[test]
    fn exact_budget_requires_its_capacity_while_maximum_budget_keeps_other_captures() {
        for rank in [0usize, 1] {
            let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
            ranks[rank].execution.as_mut().unwrap().graphs.retain(|graph|
                !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.packed_token_capacity == 24));
            refresh_graph_resources(&mut ranks[rank]);
            let error = LoadOptions { mtp_verification_token_budget: Some(24), ..Default::default() }
                .select(&mut ranks, &mut round_config(48)).unwrap_err().to_string();
            assert!(error.contains(&format!("rank {rank}")) && error.contains("batch 4"), "{error}");
        }
        let mut core = round_core(8, 48, false);
        core.execution.as_mut().unwrap().graphs.retain(|graph|
            !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.packed_token_capacity == 24));
        refresh_graph_resources(&mut core);
        LoadOptions { mtp_max_verification_token_budget: Some(24), ..Default::default() }
            .select(std::slice::from_mut(&mut core), &mut round_config(48)).unwrap();
        let rows: BTreeSet<_> = core.execution.unwrap().graphs.into_iter().filter(|graph|
            graph.kind == "speculative" && graph.batch_capacity == 4 && graph.token_capacity == 6)
            .map(|graph| graph.packed_token_capacity).collect();
        assert_eq!(rows, (4..24).collect());
    }

    #[test]
    fn no_head_and_confidence_rounds_preserve_their_readback_contracts() {
        for confidence in [false, true] {
            let mut core = round_core(8, 48, confidence);
            LoadOptions::default().select(std::slice::from_mut(&mut core), &mut round_config(48)).unwrap();
            assert!(core.execution.unwrap().graphs.iter().filter(|graph| graph.kind == "speculative")
                .all(|graph| graph.confidence_width == if confidence { graph.draft_tokens.unwrap() } else { 0 }));
        }
        let mut ranks = [round_core(8, 48, false), round_core(8, 48, true)];
        assert!(LoadOptions::default().select(&mut ranks, &mut round_config(48)).unwrap_err().to_string().contains("catalogs differ"));
    }

    #[test]
    fn execution_abi_labels_do_not_reject_core_selection() {
        for rank in [0usize, 1] {
            for abi in [0, 1, 2, 3, 4, 5, 6, 7, u32::MAX] {
                let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
                ranks[rank].execution.as_mut().unwrap().abi_version = abi;
                LoadOptions::default().select(&mut ranks, &mut round_config(48)).unwrap();
            }
        }
    }

    #[test]
    fn malformed_rounds_reject_before_loading() {
        assert!(LoadOptions { mtp_verification_token_budget: Some(24), ..Default::default() }
            .select(&mut [round_core(8, 9, false)], &mut round_config(9)).is_err());
        for mutation in 0..10 {
            let mut core = round_core(8, 48, true);
            let graph = core.execution.as_mut().unwrap().graphs.iter_mut()
                .find(|graph| graph.kind == "speculative" && graph.batch_capacity == 4 && graph.token_capacity == 6).unwrap();
            match mutation {
                0 => graph.packed_token_capacity = 0,
                1 => graph.packed_token_capacity = graph.batch_capacity - 1,
                2 => graph.packed_token_capacity = graph.batch_capacity * graph.token_capacity + 1,
                3 => graph.draft_tokens = None,
                4 => graph.draft_tokens = Some(16),
                5 => graph.verify_tokens = Some(5),
                6 => graph.confidence_width = 7,
                7 => graph.draft_source = 0,
                8 => graph.kind = "proposal".into(),
                _ => graph.kind = "verification".into(),
            }
            assert!(LoadOptions::default().select(&mut [core], &mut round_config(48)).is_err());
        }
    }

    #[test]
    fn round_budget_options_require_positive_adaptive_speculation() {
        for options in [
            LoadOptions { mtp_verification_token_budget: Some(0), ..Default::default() },
            LoadOptions { mtp_max_verification_token_budget: Some(0), ..Default::default() },
            LoadOptions { mtp_verification_token_budget: Some(8), mtp_draft_tokens: Some(0), ..Default::default() },
            LoadOptions { mtp_max_verification_token_budget: Some(8), adaptive_verification: Some(false), ..Default::default() },
            LoadOptions { mtp_verification_token_budget: Some(8), mtp_max_verification_token_budget: Some(8), ..Default::default() },
        ] {
            assert!(options.select(&mut [round_core(8, 48, false)], &mut round_config(48)).is_err());
        }
    }
    #[test]
    fn captured_row_budget_below_verification_width_selects_without_relabeling() {
        for budget in [1usize, 3] {
            let mut core = round_core(8, budget, false);
            let mut config = round_config(budget);
            LoadOptions::default().select(std::slice::from_mut(&mut core), &mut config).unwrap();
            let rounds: Vec<_> = core.execution.unwrap().graphs.into_iter()
                .filter(|graph| graph.kind == "speculative" && graph.token_capacity > 1).collect();
            assert!(!rounds.is_empty());
            assert!(rounds.iter().all(|graph| graph.draft_tokens == Some(5)
                && graph.token_capacity == 6 && graph.packed_token_capacity <= budget as u64));
            assert_eq!(config["speculative_token_capacity"], budget);
            assert_eq!(config["speculative_widths"], serde_json::json!([1, 6]));
        }
    }

    #[test]
    fn width_one_rounds_require_zero_actual_proposal_work() {
        for depth in [1, 7] {
            let mut core = core();
            core.execution.as_mut().unwrap().graphs.iter_mut()
                .find(|graph| graph.kind == "speculative" && graph.token_capacity == 1).unwrap().draft_tokens = Some(depth);
            assert!(LoadOptions::default().select(&mut [core], &mut config()).is_err());
        }
    }

    #[test]
    fn malformed_explicit_fixed_width_rejects_even_with_an_adaptive_override() {
        for value in [serde_json::json!("6"), serde_json::json!(-1), serde_json::json!(2.5),
            serde_json::json!(true), serde_json::json!([]), serde_json::json!({})] {
            for adaptive in [None, Some(false), Some(true)] {
                let mut configuration = config();
                configuration["speculative_fixed_width"] = value.clone();
                let error = LoadOptions { adaptive_verification: adaptive, ..Default::default() }
                    .select(&mut [core()], &mut configuration).unwrap_err().to_string();
                assert!(error.contains("speculative_fixed_width must be an integer or null"), "{error}");
            }
        }
    }

    fn host_wide_round_core() -> Core {
        let mut core = round_core(4, 24, false);
        core.execution.as_mut().unwrap().graphs.retain(|graph|
            graph.kind != "speculative" || graph.token_capacity == 1 || graph.draft_tokens == Some(5));
        for graph in &mut core.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" && graph.token_capacity > 1 {
                graph.token_capacity = 8;
                graph.verify_tokens = Some(8);
                graph.name = graph.name.replace("-w6-", "-w8-");
            }
        }
        refresh_graph_resources(&mut core);
        core
    }

    #[test]
    fn fixed_host_rounds_keep_actual_width_independently_of_draft_depth() {
        for fixed in [None, Some(8)] {
            let mut configuration = serde_json::json!({"speculative_widths": [1,8], "speculative_token_capacity": 24,
                "speculative_fixed_width": fixed});
            let mut ranks = [host_wide_round_core(), host_wide_round_core()];
            LoadOptions { mtp_draft_tokens: Some(5), adaptive_verification: Some(false), ..Default::default() }
                .select(&mut ranks, &mut configuration).unwrap();
            assert_eq!(configuration["speculative_fixed_width"], 8);
            for core in ranks {
                let rounds: Vec<_> = core.execution.unwrap().graphs.into_iter()
                    .filter(|graph| graph.kind == "speculative" && graph.token_capacity > 1).collect();
                assert!(!rounds.is_empty());
                assert!(rounds.iter().all(|graph| graph.token_capacity == 8 && graph.verify_tokens == Some(8)
                    && graph.draft_tokens == Some(5) && graph.confidence_width == 0));
            }
        }
    }

    #[test]
    fn explicit_fixed_width_is_not_replaced_by_a_smaller_captured_width() {
        let mut configuration = config();
        configuration["speculative_fixed_width"] = 6.into();
        let error = LoadOptions { mtp_draft_tokens: Some(1), adaptive_verification: Some(false), ..Default::default() }
            .select(&mut [core()], &mut configuration).unwrap_err().to_string();
        assert!(error.contains("no captured speculative width fits"), "{error}");
        assert_eq!(configuration["speculative_fixed_width"], 6);
    }

    #[test]
    fn unsupported_positive_draft_limit_rejects_without_selecting_ordinary_decode() {
        for adaptive in [false, true] {
            for budget in [1, 24] {
                let make_core = || {
                    let mut core = host_wide_round_core();
                    core.execution.as_mut().unwrap().graphs.retain(|graph|
                        graph.kind != "speculative" || graph.token_capacity == 1 || graph.packed_token_capacity <= budget);
                    refresh_graph_resources(&mut core);
                    core
                };
                let mut configuration = serde_json::json!({"speculative_widths": [1,8], "speculative_token_capacity": budget});
                let error = LoadOptions { mtp_draft_tokens: Some(1), adaptive_verification: Some(adaptive), ..Default::default() }
                    .select(&mut [make_core()], &mut configuration).unwrap_err().to_string();
                assert!(error.contains("no captured speculative width fits"), "{error}");
                LoadOptions { mtp_draft_tokens: Some(0), adaptive_verification: Some(adaptive), ..Default::default() }
                    .select(&mut [make_core()], &mut configuration).unwrap();
                assert_eq!(configuration["speculative_widths"], serde_json::json!([]));
            }
        }
    }

    #[test]
    fn eligible_widths_follow_covering_max_batch_instead_of_next_power_of_two() {
        // Core declares intermediate bucket 6 alongside 8; selecting max_concurrency=5 retains
        // batches <= 6 and drops batch 8, so a width present only on batch 8 must not be eligible.
        let mut core = host_wide_round_core();
        core.execution.as_mut().unwrap().max_active = 8;
        let graphs = &mut core.execution.as_mut().unwrap().graphs;
        let template_spec_w1 = graphs.iter().find(|g| g.kind == "speculative" && g.batch_capacity == 1 && g.token_capacity == 1).unwrap().clone();
        let template_spec_w8 = graphs.iter().find(|g| g.kind == "speculative" && g.batch_capacity == 1 && g.token_capacity == 8).unwrap().clone();
        for batch in [6u64, 8] {
            for kind in ["init", "restore", "snapshot", "resume"] {
                let mut g = graphs.iter().find(|g| g.kind == kind && g.batch_capacity == 1).unwrap().clone();
                g.name = format!("{kind}-b{batch}");
                g.batch_capacity = batch;
                graphs.push(g);
            }
            let mut spec_w1 = template_spec_w1.clone();
            spec_w1.name = format!("spec-b{batch}-w1");
            spec_w1.batch_capacity = batch;
            spec_w1.packed_token_capacity = batch;
            graphs.push(spec_w1);
        }
        // Place wider speculative width 8 ONLY on batch 8 (above max_batch=6 for active=5).
        graphs.retain(|g| g.kind != "speculative" || g.token_capacity == 1);
        let mut spec_b8_w8 = template_spec_w8;
        spec_b8_w8.name = "spec-b8-w8".into();
        spec_b8_w8.batch_capacity = 8;
        spec_b8_w8.packed_token_capacity = 64;
        graphs.push(spec_b8_w8);
        refresh_graph_resources(&mut core);
        let mut configuration = serde_json::json!({
            "speculative_widths": [1, 8],
            "speculative_token_capacity": 64
        });
        let error = LoadOptions {
            max_concurrency: Some(5),
            mtp_draft_tokens: Some(5),
            adaptive_verification: Some(false),
            ..Default::default()
        }
        .select(&mut [core], &mut configuration)
        .unwrap_err()
        .to_string();
        assert!(error.contains("no captured speculative width fits"), "{error}");
    }

    #[test]
    fn packed_prefill_selection_validates_geometry_and_filters_by_max_concurrency() {
        let make_core = |packed_graphs: &[(u64, u64, u64, &str)]| {
            let mut core = host_wide_round_core();
            core.execution.as_mut().unwrap().max_active = 8;
            let graphs = &mut core.execution.as_mut().unwrap().graphs;
            for batch in [4u64, 8] {
                for kind in ["init", "restore", "snapshot", "resume", "decode"] {
                    if graphs.iter().any(|g| g.kind == kind && g.batch_capacity == batch) {
                        continue;
                    }
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == kind && g.batch_capacity == 1)
                        .unwrap()
                        .clone();
                    g.name = format!("{kind}-b{batch}");
                    g.batch_capacity = batch;
                    graphs.push(g);
                }
            }
            let base_prefill = graphs
                .iter()
                .find(|g| g.kind == "prefill" && g.batch_capacity == 1)
                .cloned()
                .unwrap_or_else(|| {
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == "decode" && g.batch_capacity == 1)
                        .unwrap()
                        .clone();
                    g.name = "prefill-b1-w1024".into();
                    g.kind = "prefill".into();
                    g.batch_capacity = 1;
                    g.token_capacity = 1024;
                    g.packed_token_capacity = 0;
                    g.speculation_enabled = None;
                    g.draft_tokens = None;
                    g.verify_tokens = None;
                    g.draft_source = 0;
                    graphs.push(g.clone());
                    g
                });
            for &(batch, width, packed, kind) in packed_graphs {
                let mut g = base_prefill.clone();
                g.name = format!("{kind}-b{batch}-w{width}-p{packed}");
                g.kind = kind.into();
                g.batch_capacity = batch;
                g.token_capacity = width;
                g.packed_token_capacity = packed;
                graphs.push(g);
            }
            refresh_graph_resources(&mut core);
            core
        };

        let valid_specs = [
            (4, 128, 512, "terminal_prefill"),
            (8, 128, 1024, "terminal_prefill"),
            (4, 128, 512, "prefill"),
        ];

        let make_cfg = || {
            serde_json::json!({
                "prefill_chunk_size": 1024,
                "speculative_widths": [1, 8],
                "speculative_token_capacity": 24
            })
        };

        // max_concurrency=8 retains all packed prefill graphs.
        let mut cores_c8 = [make_core(&valid_specs)];
        let mut cfg = make_cfg();
        LoadOptions {
            max_concurrency: Some(8),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores_c8, &mut cfg)
        .unwrap();

        // max_concurrency=4 retains B=4 packed prefill and drops B=8.
        let mut cores_c4 = [make_core(&valid_specs)];
        let mut cfg_c4 = make_cfg();
        LoadOptions {
            max_concurrency: Some(4),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores_c4, &mut cfg_c4)
        .unwrap();
        let kept_c4: Vec<_> = cores_c4[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .filter(|g| {
                matches!(g.kind.as_str(), "prefill" | "terminal_prefill") && g.batch_capacity >= 2
            })
            .map(|g| (g.kind.as_str(), g.batch_capacity, g.packed_token_capacity))
            .collect();
        assert_eq!(
            kept_c4,
            vec![("terminal_prefill", 4, 512), ("prefill", 4, 512)]
        );

        // max_concurrency=1 drops all B >= 2 packed prefill graphs while keeping B == 1 prefill.
        let mut cores_c1 = [make_core(&valid_specs)];
        let mut cfg_c1 = make_cfg();
        LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores_c1, &mut cfg_c1)
        .unwrap();
        assert!(cores_c1[0].execution.as_ref().unwrap().graphs.iter().all(|g| {
            !(matches!(g.kind.as_str(), "prefill" | "terminal_prefill") && g.batch_capacity >= 2)
        }));
        assert!(cores_c1[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .any(|g| g.kind == "prefill" && g.batch_capacity == 1));

        // Malformed packed prefill geometry (unaligned P, P > prefill_chunk_size, W > P) fails.
        for bad in [
            (4, 128, 96, "terminal_prefill"),
            (4, 512, 2048, "terminal_prefill"),
            (4, 256, 128, "prefill"),
        ] {
            let bad_core = make_core(&[bad]);
            let mut bad_cfg = make_cfg();
            assert!(
                LoadOptions {
                    max_concurrency: Some(8),
                    mtp_draft_tokens: Some(0),
                    ..Default::default()
                }
                .select(&mut [bad_core], &mut bad_cfg)
                .is_err(),
                "expected malformed packed prefill {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn dual_catalog_selection_retains_narrow_family_clamps_concurrency_and_rejects_tp_narrow() {
        let make_dual_core = || {
            let mut core = host_wide_round_core();
            core.execution.as_mut().unwrap().max_active = 8;
            let graphs = &mut core.execution.as_mut().unwrap().graphs;
            for batch in [4u64, 8] {
                for kind in ["init", "restore", "snapshot", "resume", "decode"] {
                    if graphs.iter().any(|g| g.kind == kind && g.batch_capacity == batch) {
                        continue;
                    }
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == kind && g.batch_capacity == 1)
                        .unwrap()
                        .clone();
                    g.name = format!("{kind}-b{batch}");
                    g.batch_capacity = batch;
                    graphs.push(g);
                }
            }
            if !graphs.iter().any(|g| g.kind == "prefill" && g.batch_capacity == 1) {
                let mut g = graphs
                    .iter()
                    .find(|g| g.kind == "decode" && g.batch_capacity == 1)
                    .unwrap()
                    .clone();
                g.name = "prefill-b1-w1024".into();
                g.kind = "prefill".into();
                g.batch_capacity = 1;
                g.token_capacity = 1024;
                g.packed_token_capacity = 0;
                g.speculation_enabled = None;
                g.draft_tokens = None;
                g.verify_tokens = None;
                g.draft_source = 0;
                graphs.push(g);
            }
            // Mirror narrow prefill + narrow resume + narrow decode for batches 1 and 4.
            let wide_prefill = graphs
                .iter()
                .find(|g| g.kind == "prefill" && g.batch_capacity == 1)
                .unwrap()
                .clone();
            let mut narrow_prefill = wide_prefill;
            narrow_prefill.name = "narrow-prefill-b1-w1024".into();
            graphs.push(narrow_prefill);
            for batch in [1u64, 4] {
                for kind in ["resume", "decode"] {
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == kind && g.batch_capacity == batch)
                        .unwrap()
                        .clone();
                    g.name = format!("narrow-{kind}-b{batch}");
                    graphs.push(g);
                }
            }
            refresh_graph_resources(&mut core);
            core
        };

        let dual_cfg = || {
            serde_json::json!({
                "prefill_chunk_size": 1024,
                "speculative_widths": [1, 8],
                "speculative_token_capacity": 24,
                "parallelism": {
                    "mode": "dp_ep",
                    "world_size": 4,
                    "ep_hetero_recv_tokens": 8192,
                    "dp_ep_narrow_max_fleet_concurrency": 4
                }
            })
        };

        // Non-dual-catalog core rejects narrow-* graphs cleanly.
        let mut tp_cfg = serde_json::json!({
            "prefill_chunk_size": 1024,
            "speculative_widths": [1, 8],
            "speculative_token_capacity": 24
        });
        assert!(
            LoadOptions {
                mtp_draft_tokens: Some(0),
                ..Default::default()
            }
            .select(&mut [make_dual_core()], &mut tp_cfg)
            .is_err()
        );

        // Dual-catalog core keeps both wide (<=8) and narrow (<=4) graphs without duplicate-variant failure.
        let mut cores = [make_dual_core(), make_dual_core()];
        let mut cfg = dual_cfg();
        LoadOptions {
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap();
        let names: Vec<_> = cores[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|g| g.name.as_str())
            .collect();
        assert!(names.contains(&"narrow-prefill-b1-w1024"));
        assert!(names.contains(&"narrow-resume-b4"));
        assert!(names.contains(&"narrow-decode-b4"));
        assert_eq!(cfg["parallelism"]["dp_ep_narrow_max_fleet_concurrency"], 4);

        // Legacy dp_ep_narrow_lanes input JSON selects the same graphs and normalizes the emitted key.
        let mut legacy_cores = [make_dual_core()];
        let mut legacy_cfg = dual_cfg();
        let legacy_obj = legacy_cfg["parallelism"].as_object_mut().unwrap();
        legacy_obj.remove("dp_ep_narrow_max_fleet_concurrency");
        legacy_obj.insert("dp_ep_narrow_lanes".into(), serde_json::json!(4));
        LoadOptions {
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut legacy_cores, &mut legacy_cfg)
        .unwrap();
        assert_eq!(
            legacy_cfg["parallelism"]["dp_ep_narrow_max_fleet_concurrency"],
            4
        );
        assert!(legacy_cfg["parallelism"].get("dp_ep_narrow_lanes").is_none());

        // Lowering --max-concurrency-per-rank below dp_ep_narrow_max_fleet_concurrency clamps it and prunes narrow b4.
        let mut clamped_cores = [make_dual_core()];
        let mut clamped_cfg = dual_cfg();
        LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut clamped_cores, &mut clamped_cfg)
        .unwrap();
        assert_eq!(clamped_cfg["parallelism"]["dp_ep_narrow_max_fleet_concurrency"], 1);
        let kept: Vec<_> = clamped_cores[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|g| g.name.as_str())
            .collect();
        assert!(kept.contains(&"narrow-resume-b1"));
        assert!(!kept.contains(&"narrow-resume-b4"));
    }

    #[test]
    fn dual_catalog_select_then_catalog_validate_handles_rung_gaps_and_non_power_of_two() {
        let make_dual_core = |narrow_rungs: &[u64]| {
            let mut core = host_wide_round_core();
            core.execution.as_mut().unwrap().max_active = 8;
            let graphs = &mut core.execution.as_mut().unwrap().graphs;
            for batch in [4u64, 8] {
                for kind in ["init", "restore", "snapshot", "resume", "decode"] {
                    if graphs.iter().any(|g| g.kind == kind && g.batch_capacity == batch) {
                        continue;
                    }
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == kind && g.batch_capacity == 1)
                        .unwrap()
                        .clone();
                    g.name = format!("{kind}-b{batch}");
                    g.batch_capacity = batch;
                    graphs.push(g);
                }
            }
            if !graphs.iter().any(|g| g.kind == "prefill" && g.batch_capacity == 1) {
                let mut g = graphs
                    .iter()
                    .find(|g| g.kind == "decode" && g.batch_capacity == 1)
                    .unwrap()
                    .clone();
                g.name = "prefill-b1-w1024".into();
                g.kind = "prefill".into();
                g.batch_capacity = 1;
                g.token_capacity = 1024;
                g.packed_token_capacity = 0;
                g.speculation_enabled = None;
                g.draft_tokens = None;
                g.verify_tokens = None;
                g.draft_source = 0;
                graphs.push(g);
            }
            let mut narrow_prefill = graphs
                .iter()
                .find(|g| g.kind == "prefill" && g.batch_capacity == 1)
                .unwrap()
                .clone();
            narrow_prefill.name = "narrow-prefill-b1-w1024".into();
            graphs.push(narrow_prefill);
            for &batch in narrow_rungs {
                for kind in ["resume", "decode"] {
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == kind && g.batch_capacity == 1)
                        .unwrap()
                        .clone();
                    g.name = format!("narrow-{kind}-b{batch}");
                    g.batch_capacity = batch;
                    graphs.push(g);
                }
            }
            refresh_graph_resources(&mut core);
            core
        };
        let validate_selected = |core: &Core, cfg: &Value| {
            let execution = core.execution.as_ref().unwrap();
            let prepared_active = execution.max_active as usize;
            let mut model_cfg = crate::model::ModelConfig {
                completion_token_capacity: 8,
                max_top_logprobs: 0,
                logprob_token_id_capacity: 0,
                prepared_sequence_tokens: 2048,
                contract: crate::model::testing::metadata(),
                identity: [7; 32],
                model_id: "dual-select-test".into(),
                limits: crate::scheduler::SchedulerLimits {
                    request_slots: prepared_active.next_power_of_two(),
                    max_active: cfg["max_active"].as_u64().unwrap() as usize,
                    max_sequence_tokens: 2048,
                    prefill_chunk_size: 1024,
                    pages: 64,
                    snapshots: 8,
                },
                eos_token_ids: vec![2],
                sampling_ranges: crate::model::SamplingRanges::default(),
                sampling_defaults: crate::model::SamplingParameters::default(),
                max_new_tokens: 64,
                speculative_widths: Vec::new(),
                speculative_fixed_width: None,
                speculative_token_capacity: 0,
                decode_weight_bytes: 0,
                parallelism: serde_json::from_value(cfg["parallelism"].clone()).unwrap(),
            };
            let mut base_cfg = model_cfg.clone();
            base_cfg.limits.max_active = prepared_active;
            let base_manifest = crate::model::testing::manifest(&base_cfg);
            let mut manifest = base_manifest.clone();
            manifest.max_active = prepared_active;
            manifest.graphs.clear();
            model_cfg.contract.graphs.clear();
            for (idx, g) in execution.graphs.iter().enumerate() {
                let kind = crate::execution::GraphKind::try_from(g.kind.as_str()).unwrap();
                let template_desc = base_manifest
                    .graphs
                    .iter()
                    .find(|cand| cand.kind == kind)
                    .unwrap()
                    .clone();
                let mut sem = base_cfg.contract.graph(&template_desc.name).unwrap().clone();
                sem.graph = g.name.clone();
                model_cfg.contract.graphs.push(sem);
                let mut desc = template_desc;
                desc.name = g.name.clone();
                desc.handle = idx + 1;
                desc.batch_capacity = g.batch_capacity as usize;
                desc.token_capacity = g.token_capacity as usize;
                desc.prefill_capacity = g.prefill_capacity as usize;
                desc.packed_token_capacity = g.packed_token_capacity as usize;
                desc.draft_tokens = g.draft_tokens.unwrap_or(0) as usize;
                manifest.graphs.push(desc);
            }
            crate::model::catalog::validate(&model_cfg, &manifest)
        };

        // Case A: narrow rungs [1, 4] with dp_ep_narrow_max_fleet_concurrency=4 loaded under --max-concurrency 2
        // keeps narrow-resume-b4/narrow-decode-b4 and must pass catalog::validate.
        let mut cores = [make_dual_core(&[1, 4])];
        let mut cfg = serde_json::json!({
            "prefill_chunk_size": 1024,
            "speculative_widths": [1, 8],
            "speculative_token_capacity": 24,
            "parallelism": {
                "mode": "dp_ep",
                "world_size": 4,
                "ep_hetero_recv_tokens": 8192,
                "ep_max_local_tokens": 4096,
                "dp_ep_narrow_max_fleet_concurrency": 4
            }
        });
        LoadOptions {
            max_concurrency: Some(2),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap();
        assert_eq!(cfg["parallelism"]["dp_ep_narrow_max_fleet_concurrency"], 2);
        assert_eq!(cfg["parallelism"]["ep_max_local_tokens"], 4096);
        assert!(
            cores[0]
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .any(|g| g.name == "narrow-resume-b4")
        );
        validate_selected(&cores[0], &cfg).expect("clamped dual-catalog core must validate");

        // Case B: non-power-of-two narrow rung [1, 6] with dp_ep_narrow_max_fleet_concurrency=4 (6 > 4.next_power_of_two())
        // must be accepted by both LoadOptions::select and catalog::validate.
        let mut npot_cores = [make_dual_core(&[1, 6])];
        let mut npot_cfg = serde_json::json!({
            "prefill_chunk_size": 1024,
            "speculative_widths": [1, 8],
            "speculative_token_capacity": 24,
            "parallelism": {
                "mode": "dp_ep",
                "world_size": 4,
                "ep_hetero_recv_tokens": 8192,
                "dp_ep_narrow_max_fleet_concurrency": 4
            }
        });
        LoadOptions {
            max_concurrency: Some(4),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut npot_cores, &mut npot_cfg)
        .expect("non-power-of-two narrow rung must pass select");
        validate_selected(&npot_cores[0], &npot_cfg)
            .expect("non-power-of-two narrow rung must pass catalog::validate");
    }

    #[test]
    fn dual_catalog_select_rejects_missing_narrow_verification_and_prefill_chunk() {
        let make_spec_dual_core = |narrow_prefill_tokens: u64, narrow_ver_packed: u64, narrow_rungs: &[u64]| {
            let mut core = host_wide_round_core();
            core.execution.as_mut().unwrap().max_active = 2;
            let graphs = &mut core.execution.as_mut().unwrap().graphs;
            graphs.retain(|g| g.batch_capacity <= 2);
            if !graphs.iter().any(|g| g.kind == "prefill" && g.batch_capacity == 1) {
                let mut g = graphs
                    .iter()
                    .find(|g| g.kind == "decode" && g.batch_capacity == 1)
                    .unwrap()
                    .clone();
                g.name = "prefill-b1-w1024".into();
                g.kind = "prefill".into();
                g.batch_capacity = 1;
                g.token_capacity = 1024;
                g.packed_token_capacity = 0;
                g.speculation_enabled = None;
                g.draft_tokens = None;
                g.verify_tokens = None;
                g.draft_source = 0;
                graphs.push(g);
            }
            let mut narrow_pf = graphs
                .iter()
                .find(|g| g.kind == "prefill" && g.batch_capacity == 1)
                .unwrap()
                .clone();
            narrow_pf.name = format!("narrow-prefill-b1-w{narrow_prefill_tokens}");
            narrow_pf.token_capacity = narrow_prefill_tokens;
            narrow_pf.speculation_enabled = None;
            graphs.push(narrow_pf);
            for &batch in narrow_rungs {
                let mut r = graphs
                    .iter()
                    .find(|g| {
                        g.kind == "resume"
                            && g.batch_capacity == batch
                            && g.speculation_enabled != Some(false)
                    })
                    .unwrap()
                    .clone();
                r.name = format!("narrow-resume-b{batch}");
                r.speculation_enabled = None;
                graphs.push(r);
                let mut w1 = graphs
                    .iter()
                    .find(|g| {
                        g.kind == "speculative"
                            && g.batch_capacity == batch
                            && g.token_capacity == 1
                    })
                    .unwrap()
                    .clone();
                w1.name = format!("narrow-spec-b{batch}-w1");
                graphs.push(w1);
            }
            let mut narrow_ver = graphs
                .iter()
                .find(|g| {
                    g.kind == "speculative"
                        && g.batch_capacity == 1
                        && g.token_capacity == 8
                })
                .unwrap()
                .clone();
            narrow_ver.name = format!("narrow-spec-b1-w8-p{narrow_ver_packed}");
            narrow_ver.packed_token_capacity = narrow_ver_packed;
            graphs.push(narrow_ver);
            refresh_graph_resources(&mut core);
            core
        };
        let cfg = || {
            serde_json::json!({
                "prefill_chunk_size": 1024,
                "speculative_widths": [1, 8],
                "speculative_token_capacity": 24,
                "parallelism": {
                    "mode": "dp_ep",
                    "world_size": 4,
                    "ep_hetero_recv_tokens": 8192,
                    "dp_ep_narrow_max_fleet_concurrency": 2
                }
            })
        };

        // Baseline unbudgeted core with narrow prefill=1024, verification p=8, rungs [1, 2] passes.
        let mut ok_cores = [make_spec_dual_core(1024, 8, &[1, 2])];
        LoadOptions::default()
            .select(&mut ok_cores, &mut cfg())
            .expect("complete speculative dual-catalog core must pass select");

        // Budget=4 prunes narrow-spec-b1-w8-p8 while wide keeps p<=4 verification graphs.
        let mut cores = [make_spec_dual_core(1024, 8, &[1, 2])];
        let err = LoadOptions {
            mtp_max_verification_token_budget: Some(4),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg())
        .expect_err("select must reject pruning all narrow speculative verification graphs");
        assert!(err.to_string().contains("narrow speculative verification"), "{err}");

        // Narrow prefill token_capacity=512 does not cover prefill_chunk_size=1024.
        let mut short_pf = [make_spec_dual_core(512, 4, &[1, 2])];
        let err = LoadOptions::default()
            .select(&mut short_pf, &mut cfg())
            .expect_err("select must reject narrow prefill smaller than prefill_chunk_size");
        assert!(err.to_string().contains("narrow prefill"), "{err}");

        // Narrow rungs [1] do not cover dp_ep_narrow_max_fleet_concurrency=2.
        let mut short_rungs = [make_spec_dual_core(1024, 4, &[1])];
        let err = LoadOptions::default()
            .select(&mut short_rungs, &mut cfg())
            .expect_err("select must reject narrow catalog missing covering rung");
        assert!(err.to_string().contains("narrow catalog must cover"), "{err}");
    }

    #[test]
    fn dual_catalog_split_speculative_prunes_orphans_and_filters_budgets() {
        let build = || {
            let mut rank = core();
            let execution = rank.execution.as_mut().unwrap();
            execution.completion_token_capacity = 8;
            execution.max_active = 4;
            execution.graphs.retain(|g| g.kind != "speculative" && g.kind != "decode");
            execution.graphs.push(wire::ExecutionGraph {
                name: "narrow-prefill512".into(),
                kind: "prefill".into(),
                sampling_mode: "general".into(),
                batch_capacity: 1,
                token_capacity: 512,
                ..Default::default()
            });
            for (prefix, batches) in [("", vec![1u64, 2, 4]), ("narrow-", vec![1u64, 2])] {
                for batch in batches {
                    if !prefix.is_empty() {
                        execution.graphs.push(wire::ExecutionGraph {
                            name: format!("{prefix}resume{batch}"),
                            kind: "resume".into(),
                            sampling_mode: "general".into(),
                            batch_capacity: batch,
                            token_capacity: 1,
                            ..Default::default()
                        });
                    }
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("{prefix}speculative{batch}x1"),
                        kind: "speculative".into(),
                        sampling_mode: "general".into(),
                        batch_capacity: batch,
                        token_capacity: 1,
                        packed_token_capacity: batch,
                        draft_tokens: Some(0),
                        verify_tokens: Some(1),
                        draft_source: 1,
                        speculation_enabled: Some(true),
                        ..Default::default()
                    });
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("{prefix}packed-proposal{batch}x8-drafts7"),
                        kind: "speculative".into(),
                        sampling_mode: "general".into(),
                        batch_capacity: batch,
                        token_capacity: 8,
                        packed_token_capacity: batch,
                        draft_tokens: Some(7),
                        verify_tokens: Some(8),
                        draft_source: 1,
                        confidence_width: 7,
                        speculation_enabled: Some(true),
                        ..Default::default()
                    });
                    for packed in [batch + 1, batch * 4, batch * 8] {
                        execution.graphs.push(wire::ExecutionGraph {
                            name: format!("{prefix}packed-verify{batch}x8-drafts7-tokens{packed}"),
                            kind: "speculative".into(),
                            sampling_mode: "general".into(),
                            batch_capacity: batch,
                            token_capacity: 8,
                            packed_token_capacity: packed,
                            draft_tokens: Some(7),
                            verify_tokens: Some(8),
                            draft_source: 1,
                            confidence_width: 0,
                            speculation_enabled: Some(true),
                            ..Default::default()
                        });
                    }
                }
            }
            // Coexisting fused speculative graph at wide B=2, P=8 must not collide with SplitVerify.
            execution.graphs.push(wire::ExecutionGraph {
                name: "packed-speculative2x8-drafts7-tokens8".into(),
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: 2,
                token_capacity: 8,
                packed_token_capacity: 8,
                draft_tokens: Some(7),
                verify_tokens: Some(8),
                draft_source: 1,
                confidence_width: 7,
                speculation_enabled: Some(true),
                ..Default::default()
            });
            refresh_graph_resources(&mut rank);
            rank
        };
        let cfg = || {
            serde_json::json!({
                "speculative_token_capacity": 32,
                "speculative_widths": [1, 2, 3, 4, 5, 6, 7, 8],
                "prefill_chunk_size": 512,
                "parallelism": {
                    "mode": "dp_ep",
                    "world_size": 4,
                    "ep_hetero_recv_tokens": 8192,
                    "dp_ep_narrow_max_fleet_concurrency": 2,
                },
            })
        };

        let mut ranks = [build(), build(), build(), build()];
        LoadOptions::default().select(&mut ranks, &mut cfg()).unwrap();
        let names: HashSet<_> = ranks[0].execution.as_ref().unwrap().graphs.iter().map(|g| g.name.as_str()).collect();
        assert!(names.contains("packed-proposal1x8-drafts7"));
        assert!(names.contains("packed-verify1x8-drafts7-tokens8"));
        assert!(names.contains("narrow-packed-proposal2x8-drafts7"));
        assert!(names.contains("narrow-packed-verify2x8-drafts7-tokens16"));
        assert!(names.contains("packed-speculative2x8-drafts7-tokens8"));
        assert!(names.contains("packed-verify2x8-drafts7-tokens8"));

        // Exact verification token budget retains paired SplitProposal across wide and narrow.
        let mut ranks = [build(), build(), build(), build()];
        LoadOptions { mtp_verification_token_budget: Some(16), ..Default::default() }
            .select(&mut ranks, &mut cfg())
            .unwrap();
        let names: HashSet<_> = ranks[0].execution.as_ref().unwrap().graphs.iter().map(|g| g.name.as_str()).collect();
        assert!(names.contains("packed-proposal4x8-drafts7"));
        assert!(names.contains("packed-verify4x8-drafts7-tokens16"));
        assert!(names.contains("narrow-packed-proposal2x8-drafts7"));
        assert!(names.contains("narrow-packed-verify2x8-drafts7-tokens16"));

        // Budget 1 drops all SplitVerify and must prune orphan SplitProposal graphs too.
        let mut ranks = [build(), build(), build(), build()];
        LoadOptions { mtp_max_verification_token_budget: Some(1), ..Default::default() }
            .select(&mut ranks, &mut cfg())
            .unwrap();
        let kept = &ranks[0].execution.as_ref().unwrap().graphs;
        assert!(!kept.iter().any(|g| g.name.contains("packed-proposal") || g.name.contains("packed-verify")));
    }

}


#[cfg(test)]
mod codec_configuration_tests {
    use super::*;
    use crate::offload::KvCompression;

    #[test]
    fn decode_requires_an_offload_tier() {
        for mode in [KvCompression::Cpu, KvCompression::Gpu] {
            let mut options = LoadOptions::default();
            options.prefix_cache.compression = mode;
            let error = options.select(&mut [], &mut Value::Null).unwrap_err();
            assert!(
                error.to_string().contains("requires an offload tier"),
                "{mode}: {error}"
            );
        }
    }
}
