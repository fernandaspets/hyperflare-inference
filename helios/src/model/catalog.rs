/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared validation and selection for every prepared model's graph catalog.

use crate::{
    Result,
    execution::{ExecutionManifest, GraphKind, SamplingMode},
    model::ModelConfig,
    scheduler::speculation,
};

pub fn validate(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    validate_inner(config, manifest).map_err(|error| match error {
        crate::Error::Execution(crate::ExecutionError::Manifest(_)) => error,
        _ => crate::ExecutionError::Manifest(crate::Failure::caused_by(error.to_string(), error))
            .into(),
    })
}

fn validate_inner(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<()> {
    manifest.validate()?;
    if config.max_top_logprobs != manifest.max_top_logprobs()?
        || config.logprob_token_id_capacity != manifest.logprob_token_id_capacity()
    {
        return Err("model logprob capacity differs from its declared output buffers".into());
    }
    config.contract.validate(manifest)?;
    config.sampling_ranges.validate(&config.sampling_defaults)?;
    if config
        .sampling_ranges
        .top_k
        .is_some_and(|range| range.max > config.contract.vocabulary as i32)
    {
        return Err("sampling top_k range exceeds the prepared vocabulary".into());
    }
    config.limits.validate_prefill()?;
    let page_tokens = crate::model::scheduler_capabilities(config).page_tokens;
    if config.model_id.is_empty()
        || config.limits.max_active == 0
        || config.limits.max_active > manifest.max_active
        || config.limits.request_slots != manifest.request_capacity()
        || config.limits.max_sequence_tokens == 0
        || config.limits.max_sequence_tokens > config.prepared_sequence_tokens
        || !config
            .prepared_sequence_tokens
            .is_multiple_of(page_tokens.max(1))
        || page_tokens == 0
        || !config
            .limits
            .max_sequence_tokens
            .is_multiple_of(page_tokens)
        || config.limits.pages == 0
        || config.limits.pages > i32::MAX as u32
        || config.limits.snapshots > i32::MAX as u32 - (config.limits.request_capacity() + 1) as u32
        || config.max_new_tokens == 0
        || config.max_new_tokens > i32::MAX as u32
        || config.sampling_defaults.top_k > config.contract.vocabulary as i32
        || config.eos_token_ids.len() > 8
        || config
            .eos_token_ids
            .iter()
            .any(|id| *id as usize >= config.contract.vocabulary)
    {
        return Err("invalid prepared model configuration".into());
    }
    speculation::validate_widths(&config.speculative_widths)?;
    if config.completion_token_capacity != manifest.completion_token_capacity
        || config.speculative_widths.iter().any(|&width| width > manifest.completion_token_capacity) {
        return Err("model widths exceed the declared completion capacity".into());
    }
    if !config.speculative_widths.is_empty() && config.speculative_token_capacity == 0 {
        return Err("speculative token capacity must be positive".into());
    }
    if config
        .speculative_fixed_width
        .is_some_and(|w| !config.speculative_widths.contains(&w))
    {
        return Err(
            "speculative_fixed_width must belong to the prepared speculative_widths".into(),
        );
    }
    config.parallelism.validate()?;
    let dual_catalog = config.parallelism.is_dual_catalog();
    let narrow_lanes = config.parallelism.dp_ep_narrow_max_fleet_concurrency();
    if dual_catalog && narrow_lanes > config.limits.request_slots {
        return Err("dp_ep_narrow_max_fleet_concurrency exceeds prepared request_slots".into());
    }
    for graph in &manifest.graphs {
        let is_narrow = graph.is_narrow();
        if is_narrow && !dual_catalog {
            return Err("narrow serving graphs require a dual-catalog DP-EP contract".into());
        }
        if is_narrow
            && matches!(
                graph.kind,
                GraphKind::Init
                    | GraphKind::Restore
                    | GraphKind::Snapshot
                    | GraphKind::Vision
                    | GraphKind::ScoredPrefill
                    | GraphKind::Mixed
            )
        {
            return Err(format!("unsupported narrow serving graph kind {:?}", graph.kind).into());
        }
        select_family_shape_with_role(
            config,
            manifest,
            graph.kind,
            graph.batch_capacity,
            graph.token_capacity,
            graph.prefill_capacity,
            graph.packed_token_capacity,
            graph.draft_tokens,
            manifest.speculative_role(graph),
            graph.sampling_mode,
            is_narrow,
        )?;
    }
    let lifecycle_batches: std::collections::BTreeSet<usize> = manifest
        .graphs
        .iter()
        .filter(|graph| {
            !graph.is_narrow()
                && matches!(
                    graph.kind,
                    GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Resume
                )
                && graph.token_capacity == 1
                && graph.prefill_capacity == 0
                && graph.sampling_mode == SamplingMode::General
        })
        .map(|graph| graph.batch_capacity)
        .collect();
    if lifecycle_batches.is_empty() {
        return Err("prepared model lacks lifecycle graphs".into());
    }
    let generation_batches: std::collections::BTreeSet<usize> = manifest
        .graphs
        .iter()
        .filter(|graph| {
            !graph.is_narrow()
                && if config.speculative_widths.is_empty() {
                    graph.kind == GraphKind::Decode
                        && graph.token_capacity == 1
                        && graph.prefill_capacity == 0
                        && graph.sampling_mode == SamplingMode::General
                } else {
                    graph.kind == GraphKind::Speculative
                }
        })
        .map(|graph| graph.batch_capacity)
        .collect();
    if generation_batches.is_empty() {
        let missing = if config.speculative_widths.is_empty() {
            "Decode"
        } else {
            "speculative"
        };
        return Err(format!("prepared model lacks {missing} graph").into());
    }
    let required_batches: std::collections::BTreeSet<usize> =
        lifecycle_batches.union(&generation_batches).copied().collect();
    for &batch in &required_batches {
        for kind in [
            GraphKind::Init,
            GraphKind::Restore,
            GraphKind::Snapshot,
            GraphKind::Resume,
        ] {
            select(config, manifest, kind, batch, 1, 0, SamplingMode::General)?;
        }
        if config.speculative_widths.is_empty() {
            select(
                config,
                manifest,
                GraphKind::Decode,
                batch,
                1,
                0,
                SamplingMode::General,
            )?;
        }
    }
    select(
        config,
        manifest,
        GraphKind::Prefill,
        1,
        config.limits.prefill_chunk_size,
        0,
        SamplingMode::General,
    )?;
    for &tokens in &config.contract.vision.patch_capacities {
        select(
            config,
            manifest,
            GraphKind::Vision,
            1,
            tokens,
            0,
            SamplingMode::General,
        )?;
    }
    if !config.speculative_widths.is_empty() {
        let has_wider_width = config.speculative_widths.iter().any(|&width| width > 1);
        for &batch in &required_batches {
            if !manifest.graphs.iter().any(|graph| {
                !graph.is_narrow()
                    && graph.kind == GraphKind::Speculative
                    && graph.batch_capacity == batch
                    && graph.token_capacity == 1
            }) {
                return Err(format!(
                    "prepared model lacks width-one speculative graph for batch {batch}"
                )
                .into());
            }
            if has_wider_width
                && batch * 2 <= config.speculative_token_capacity
                && !manifest.graphs.iter().any(|graph| {
                    !graph.is_narrow()
                        && graph.kind == GraphKind::Speculative
                        && graph.batch_capacity == batch
                        && graph.token_capacity > 1
                })
            {
                return Err(
                    format!("prepared model lacks speculative graph for batch {batch}").into(),
                );
            }
        }
    }
    if dual_catalog {
        select_family(
            config,
            manifest,
            GraphKind::Prefill,
            1,
            config.limits.prefill_chunk_size,
            0,
            SamplingMode::General,
            true,
        )?;
        let narrow_resume_batches: std::collections::BTreeSet<usize> = manifest
            .graphs
            .iter()
            .filter(|graph| {
                graph.is_narrow()
                    && graph.kind == GraphKind::Resume
                    && graph.token_capacity == 1
                    && graph.prefill_capacity == 0
                    && graph.sampling_mode == SamplingMode::General
            })
            .map(|graph| graph.batch_capacity)
            .collect();
        if narrow_resume_batches.is_empty() {
            return Err("dual-catalog DP-EP model lacks narrow resume graphs".into());
        }
        let narrow_generation_batches: std::collections::BTreeSet<usize> = manifest
            .graphs
            .iter()
            .filter(|graph| {
                graph.is_narrow()
                    && if config.speculative_widths.is_empty() {
                        graph.kind == GraphKind::Decode
                            && graph.token_capacity == 1
                            && graph.prefill_capacity == 0
                            && graph.sampling_mode == SamplingMode::General
                    } else {
                        graph.kind == GraphKind::Speculative
                    }
            })
            .map(|graph| graph.batch_capacity)
            .collect();
        if narrow_generation_batches.is_empty() {
            return Err("dual-catalog DP-EP model lacks narrow generation graphs".into());
        }
        let narrow_required: std::collections::BTreeSet<usize> = narrow_resume_batches
            .union(&narrow_generation_batches)
            .copied()
            .collect();
        let target_lanes = narrow_lanes.min(config.limits.max_active);
        if !narrow_required.contains(&1)
            || !narrow_required.iter().any(|&batch| batch >= target_lanes)
        {
            return Err(format!(
                "dual-catalog DP-EP narrow catalog must cover batch 1 through at least {target_lanes}"
            )
            .into());
        }
        for &batch in &narrow_required {
            select_family(
                config,
                manifest,
                GraphKind::Resume,
                batch,
                1,
                0,
                SamplingMode::General,
                true,
            )?;
            if config.speculative_widths.is_empty() {
                select_family(
                    config,
                    manifest,
                    GraphKind::Decode,
                    batch,
                    1,
                    0,
                    SamplingMode::General,
                    true,
                )?;
            } else if !manifest.graphs.iter().any(|graph| {
                graph.is_narrow()
                    && graph.kind == GraphKind::Speculative
                    && graph.batch_capacity == batch
                    && graph.token_capacity == 1
            }) {
                return Err(format!(
                    "dual-catalog DP-EP model lacks narrow width-one speculative graph for batch {batch}"
                )
                .into());
            }
        }
        if !config.speculative_widths.is_empty()
            && config.speculative_widths.iter().any(|&width| width > 1)
            && config.speculative_token_capacity >= 2
            && !manifest.graphs.iter().any(|graph| {
                graph.is_narrow()
                    && graph.kind == GraphKind::Speculative
                    && graph.token_capacity > 1
            })
        {
            return Err("dual-catalog DP-EP model lacks narrow speculative verification graphs".into());
        }
    }
    Ok(())
}

fn speculative_shape(config: &ModelConfig, batch: usize, tokens: usize) -> bool {
    (1..=config.limits.request_slots).contains(&batch)
        && config.speculative_widths.contains(&tokens)
        && (tokens == 1 || (batch * tokens <= config.speculative_token_capacity && config
            .speculative_fixed_width
            .is_none_or(|width| width == tokens)))
}

pub fn select(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    prefill: usize,
    mode: SamplingMode,
) -> Result<usize> {
    select_family(config, manifest, kind, batch, tokens, prefill, mode, false)
}

pub fn select_family(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    prefill: usize,
    mode: SamplingMode,
    narrow: bool,
) -> Result<usize> {
    if kind == GraphKind::Speculative {
        let mut matching = manifest.graphs.iter().enumerate().filter(|(_, graph)| {
            graph.is_narrow() == narrow
                && graph.kind == kind
                && graph.batch_capacity == batch
                && graph.token_capacity == tokens
                && graph.prefill_capacity == prefill
                && graph.sampling_mode == mode
        });
        let (index, _) = matching.next().ok_or_else(|| {
            format!("prepared model lacks speculative graph for batch {batch}, width {tokens}")
        })?;
        if matching.next().is_some() {
            return Err(
                "speculative graph selection requires explicit draft and target-row capacities"
                    .into(),
            );
        }
        return Ok(index);
    }

    select_family_shape_with_drafts(config, manifest, kind, batch, tokens, prefill, 0, 0, mode, narrow)
}

pub fn select_shape(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, mode: SamplingMode,
) -> Result<usize> {
    select_shape_with_drafts(config, manifest, kind, batch, tokens, prefill, packed, 0, mode)
}

pub fn select_shape_with_drafts(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, drafts: usize, mode: SamplingMode,
) -> Result<usize> {
    select_family_shape_with_drafts(
        config, manifest, kind, batch, tokens, prefill, packed, drafts, mode, false,
    )
}

pub fn select_family_shape_with_drafts(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, drafts: usize, mode: SamplingMode,
    narrow: bool,
) -> Result<usize> {
    let role = if kind == GraphKind::Speculative {
        if tokens == 1 {
            Some(crate::execution::SpeculativeRole::WidthOne)
        } else if manifest.graphs.iter().any(|graph| {
            graph.is_narrow() == narrow
                && graph.kind == kind
                && graph.batch_capacity == batch
                && graph.token_capacity == tokens
                && graph.prefill_capacity == prefill
                && graph.packed_token_capacity == packed
                && graph.draft_tokens == drafts
                && graph.sampling_mode == mode
                && manifest.speculative_role(graph) == Some(crate::execution::SpeculativeRole::Fused)
        }) {
            Some(crate::execution::SpeculativeRole::Fused)
        } else {
            Some(crate::execution::SpeculativeRole::SplitVerify)
        }
    } else {
        None
    };
    select_family_shape_with_role(
        config, manifest, kind, batch, tokens, prefill, packed, drafts, role, mode, narrow,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn select_family_shape_with_role(
    config: &ModelConfig, manifest: &ExecutionManifest, kind: GraphKind,
    batch: usize, tokens: usize, prefill: usize, packed: usize, drafts: usize,
    role: Option<crate::execution::SpeculativeRole>, mode: SamplingMode,
    narrow: bool,
) -> Result<usize> {
    let declared = (1..=config.limits.request_slots).contains(&batch)
        && (!narrow || config.parallelism.is_dual_catalog())
        && match kind {
            GraphKind::Mixed => {
                !narrow
                    && batch >= 2
                    && prefill > 0
                    && prefill.is_multiple_of(64)
                    && prefill <= config.limits.prefill_chunk_size
                    && if config.speculative_widths.is_empty() {
                        tokens == 1
                    } else {
                        speculative_shape(config, batch, tokens)
                    }
            }
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                if batch == 1 {
                    packed == 0
                        && tokens > 0
                        && tokens <= config.limits.prefill_chunk_size
                        && tokens.is_multiple_of(64)
                } else {
                    crate::execution::valid_packed_prefill_geometry(
                        batch,
                        tokens,
                        packed,
                        usize::MAX,
                        Some(config.limits.prefill_chunk_size),
                    )
                }
            }
            GraphKind::ScoredPrefill => {
                !narrow
                    && batch == 1
                    && packed == 0
                    && tokens > 0
                    && tokens <= config.limits.prefill_chunk_size
                    && tokens.is_multiple_of(64)
            }
            GraphKind::Vision => {
                !narrow && batch == 1 && config.contract.vision.patch_capacities.contains(&tokens)
            }
            GraphKind::Speculative => {
                config.speculative_widths.contains(&tokens)
                    && drafts < config.completion_token_capacity
                    && packed >= batch && packed <= batch.saturating_mul(tokens)
                    && (tokens == 1 || packed <= config.speculative_token_capacity)
            }
            _ => tokens == 1,
        };
    if !declared || (kind != GraphKind::Mixed && prefill != 0) {
        return Err(format!(
            "undeclared prepared graph kind or capacity: {kind:?}, batch {batch}, tokens {tokens}"
        )
        .into());
    }
    let mut matches = manifest.graphs.iter().enumerate().filter(|(_, graph)| {
        graph.is_narrow() == narrow
            && graph.kind == kind
            && graph.batch_capacity == batch
            && graph.token_capacity == tokens
            && graph.prefill_capacity == prefill
            && graph.packed_token_capacity == packed
            && graph.draft_tokens == drafts
            && graph.sampling_mode == mode
            && (role.is_none() || manifest.speculative_role(graph) == role)
    });
    let (index, _) = matches.next().ok_or_else(|| {
        format!("prepared model lacks {kind:?}/{mode:?} graph with batch {batch}, tokens {tokens}")
    })?;
    if matches.next().is_some() {
        return Err("ambiguous prepared model graph capacity".into());
    }
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ParallelismContract, testing, tests::config as test_config};

    #[test]
    fn dual_catalog_validate_disambiguates_wide_and_narrow_and_rejects_misconfigured_narrow() {
        let mut config = test_config();
        config.speculative_widths = (1..=8).collect();
        config.speculative_token_capacity = 32;
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 4096,
            dp_ep_narrow_max_fleet_concurrency: 2,
        };
        let mut manifest = testing::manifest(&config);
        // Mirror narrow prefill, narrow resume (b=1,2), and narrow speculative (b=1,2 width 1 + b=1 width 4).
        let mut extra_graphs = Vec::new();
        let mut extra_contracts = Vec::new();
        for graph in &manifest.graphs {
            let mirror = match graph.kind {
                GraphKind::Prefill if graph.batch_capacity == 1 => true,
                GraphKind::Resume if graph.batch_capacity <= 2 => true,
                GraphKind::Speculative if graph.batch_capacity <= 2 => true,
                _ => false,
            };
            if mirror {
                let mut narrow = graph.clone();
                narrow.name = format!("narrow-{}", graph.name);
                extra_graphs.push(narrow);
                let mut contract = config.contract.graph(&graph.name).unwrap().clone();
                contract.graph = format!("narrow-{}", graph.name);
                extra_contracts.push(contract);
            }
        }
        manifest.graphs.extend(extra_graphs);
        config.contract.graphs.extend(extra_contracts);
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }

        // Valid dual-catalog manifest validates and resolves wide vs narrow independently.
        validate(&config, &manifest).unwrap();
        let wide_resume =
            select(&config, &manifest, GraphKind::Resume, 1, 1, 0, SamplingMode::General).unwrap();
        let narrow_resume = select_family(
            &config,
            &manifest,
            GraphKind::Resume,
            1,
            1,
            0,
            SamplingMode::General,
            true,
        )
        .unwrap();
        assert!(!manifest.graphs[wide_resume].is_narrow());
        assert!(manifest.graphs[narrow_resume].is_narrow());

        // Non-dual-catalog TP config rejects narrow-* graphs.
        let mut tp_config = config.clone();
        tp_config.parallelism = ParallelismContract::Tp;
        assert!(validate(&tp_config, &manifest).is_err());

        // Missing narrow resume fails validation.
        let mut missing_resume = manifest.clone();
        missing_resume
            .graphs
            .retain(|g| !(g.is_narrow() && g.kind == GraphKind::Resume));
        assert!(validate(&config, &missing_resume).is_err());

        // Narrow Init graph is forbidden.
        let mut bad_init = manifest.clone();
        let mut init_graph = bad_init
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Init && g.batch_capacity == 1)
            .unwrap()
            .clone();
        let orig_init_name = init_graph.name.clone();
        init_graph.name = "narrow-init1".into();
        let mut init_config = config.clone();
        let mut init_contract = init_config.contract.graph(&orig_init_name).unwrap().clone();
        init_contract.graph = "narrow-init1".into();
        init_config.contract.graphs.push(init_contract);
        bad_init.graphs.push(init_graph);
        assert!(validate(&init_config, &bad_init).is_err());
    }

    #[test]
    fn split_verify_allows_zero_confidence_only_when_paired_and_checks_vocab_words() {
        use crate::execution::{BufferDescriptor, Dtype, InputBinding};
        use crate::model::contract::{InputIndexing, ValueSource};

        let mut config = test_config();
        config.speculative_widths = (1..=8).collect();
        config.speculative_token_capacity = 32;
        let mut manifest = testing::manifest(&config);
        let words = config.contract.vocabulary.div_ceil(32);
        let req_cap = manifest.request_capacity();
        let conf_offset = manifest.input_frame_bytes;
        let prefix_nbytes = req_cap * 4;
        let mask_nbytes = 2 * 8 * words * 4;
        manifest.buffers.push(BufferDescriptor {
            name: "proposal_confidence".into(),
            address: 0x3000_0000,
            nbytes: 2 * req_cap * 7 * 4,
            dtype: Dtype::Float32,
            shape: vec![2, req_cap, 7],
            strides: vec![req_cap * 7, 7, 1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "speculative_prefix_limits".into(),
            address: 0x3100_0000,
            nbytes: prefix_nbytes,
            dtype: Dtype::Int32,
            shape: vec![req_cap],
            strides: vec![1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "packed_grammar_drafts".into(),
            address: 0x3200_0000,
            nbytes: 2 * 7 * 4,
            dtype: Dtype::Int32,
            shape: vec![2, 7],
            strides: vec![7, 1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "packed_grammar_mask".into(),
            address: 0x3300_0000,
            nbytes: mask_nbytes,
            dtype: Dtype::Int32,
            shape: vec![2, 8, words],
            strides: vec![8 * words, words, 1],
        });
        manifest.input_frame_bytes = conf_offset + prefix_nbytes + mask_nbytes;
        let template_graph = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 1 && g.token_capacity == 1)
            .unwrap()
            .clone();
        let template_contract = config.contract.graph(&template_graph.name).unwrap().clone();
        let next_handle = manifest
            .graphs
            .iter()
            .map(|g| g.handle)
            .chain(manifest.tuning_graphs.iter().map(|g| g.handle))
            .max()
            .unwrap_or(0)
            + 1;
        let mut prop_graph = template_graph.clone();
        prop_graph.name = "packed-proposal1x8-drafts7".into();
        prop_graph.handle = next_handle;
        prop_graph.token_capacity = 8;
        prop_graph.packed_token_capacity = 1;
        prop_graph.draft_tokens = 7;
        prop_graph.confidence_width = 7;
        prop_graph.input_bindings.push(InputBinding {
            buffer_name: "speculative_prefix_limits".into(),
            host_offset: conf_offset,
            nbytes: prefix_nbytes,
        });
        let mut verify_graph = prop_graph.clone();
        verify_graph.name = "packed-verify1x8-drafts7-tokens8".into();
        verify_graph.handle = next_handle + 1;
        verify_graph.packed_token_capacity = 8;
        verify_graph.confidence_width = 0;
        verify_graph.input_bindings.push(InputBinding {
            buffer_name: "packed_grammar_mask".into(),
            host_offset: conf_offset + prefix_nbytes,
            nbytes: mask_nbytes,
        });
        let make_contract = |name: &str| {
            let mut c = template_contract.clone();
            c.graph = name.into();
            c.inputs.retain(|i| i.source != ValueSource::QueryLength);
            c.inputs.push(testing::binding(
                "speculative_prefix_limits",
                ValueSource::SpeculativePrefixLimit,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
            c
        };
        manifest.graphs.retain(|g| {
            !(g.kind == GraphKind::Speculative && g.batch_capacity == 1 && g.token_capacity == 8)
        });
        config.contract.graphs.retain(|c| manifest.graphs.iter().any(|g| g.name == c.graph));
        manifest.graphs.push(prop_graph);
        manifest.graphs.push(verify_graph);
        config.contract.graphs.push(make_contract("packed-proposal1x8-drafts7"));
        config.contract.graphs.push(make_contract("packed-verify1x8-drafts7-tokens8"));
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        validate(&config, &manifest).unwrap();

        // Removing the proposal orphans verify (classified Fused), so confidence_width=0 fails closed.
        let mut unpaired = manifest.clone();
        unpaired.graphs.retain(|g| g.name != "packed-proposal1x8-drafts7");
        unpaired.graphs.iter_mut().for_each(|g| g.input_bindings.retain(|b| b.buffer_name != "packed_grammar_mask"));
        let err = validate(&config, &unpaired).unwrap_err();
        assert!(
            err.to_string().contains("device prefix allocation requires declared proposal confidence output"),
            "{err}"
        );

        // Undersized packed_grammar_mask vocabulary words must fail PreparedContract::validate.
        let mut short_vocab = config.clone();
        short_vocab.contract.vocabulary = words * 32 + 1;
        short_vocab.contract.input_vocabulary = short_vocab.contract.vocabulary;
        let err = validate(&short_vocab, &manifest).unwrap_err();
        assert!(
            err.to_string().contains("packed_grammar_mask width does not cover the model vocabulary"),
            "{err}"
        );
    }

    #[test]
    fn export2_d5_w6_and_mixed_width_dual_catalog_validate_and_fail_closed() {
        use crate::execution::{BufferDescriptor, Dtype, InputBinding};
        use crate::model::contract::{InputIndexing, ValueSource};

        // 1. Pure Export 2+ D=5 / W=6 package (`completion_token_capacity = 6`,
        //    `speculative_widths = [1, 6]`, paired `packed-proposal*x6-drafts5` +
        //    `packed-verify*x6-drafts5-tokens*`).
        let mut config = test_config();
        config.completion_token_capacity = 6;
        config.speculative_widths = vec![1, 6];
        config.speculative_token_capacity = 24;
        config.parallelism = ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 4096,
            dp_ep_narrow_max_fleet_concurrency: 2,
        };
        let mut manifest = testing::manifest(&config);
        manifest.completion_token_capacity = 6;
        let words = config.contract.vocabulary.div_ceil(32);
        let req_cap = manifest.request_capacity();
        let conf_offset = manifest.input_frame_bytes;
        let prefix_nbytes = req_cap * 4;
        let mask_nbytes = 4 * 6 * words * 4;
        manifest.buffers.push(BufferDescriptor {
            name: "proposal_confidence".into(),
            address: 0x3000_0000,
            nbytes: 2 * req_cap * 5 * 4,
            dtype: Dtype::Float32,
            shape: vec![2, req_cap, 5],
            strides: vec![req_cap * 5, 5, 1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "speculative_prefix_limits".into(),
            address: 0x3100_0000,
            nbytes: prefix_nbytes,
            dtype: Dtype::Int32,
            shape: vec![req_cap],
            strides: vec![1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "packed_grammar_drafts".into(),
            address: 0x3200_0000,
            nbytes: 4 * 5 * 4,
            dtype: Dtype::Int32,
            shape: vec![4, 5],
            strides: vec![5, 1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "packed_grammar_mask".into(),
            address: 0x3300_0000,
            nbytes: mask_nbytes,
            dtype: Dtype::Int32,
            shape: vec![4, 6, words],
            strides: vec![6 * words, words, 1],
        });
        manifest.input_frame_bytes = conf_offset + prefix_nbytes + mask_nbytes;

        // Replace fused width-6 graphs with paired D=5 / W=6 SplitProposal + SplitVerify
        // across wide and narrow DP-EP catalogs.
        let template_graph = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 1 && g.token_capacity == 1)
            .unwrap()
            .clone();
        let template_contract = config.contract.graph(&template_graph.name).unwrap().clone();
        let make_contract = |name: &str| {
            let mut c = template_contract.clone();
            c.graph = name.into();
            c.inputs.retain(|i| i.source != ValueSource::QueryLength);
            c.inputs.push(testing::binding(
                "speculative_prefix_limits",
                ValueSource::SpeculativePrefixLimit,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
            c
        };
        let mut extra_graphs = Vec::new();
        let mut extra_contracts = Vec::new();
        for graph in &manifest.graphs {
            let mirror_base = match graph.kind {
                GraphKind::Prefill if graph.batch_capacity == 1 => true,
                GraphKind::Resume if graph.batch_capacity <= 2 => true,
                GraphKind::Speculative if graph.batch_capacity <= 2 && graph.token_capacity == 1 => {
                    true
                }
                _ => false,
            };
            if mirror_base {
                let mut narrow = graph.clone();
                narrow.name = format!("narrow-{}", graph.name);
                extra_graphs.push(narrow);
                let mut contract = config.contract.graph(&graph.name).unwrap().clone();
                contract.graph = format!("narrow-{}", graph.name);
                extra_contracts.push(contract);
            }
        }
        let wide_batches: Vec<usize> = manifest
            .graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Speculative && g.token_capacity == 1)
            .map(|g| g.batch_capacity)
            .collect();
        manifest.graphs.retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
        config.contract.graphs.retain(|c| manifest.graphs.iter().any(|g| g.name == c.graph));
        manifest.graphs.extend(extra_graphs);
        config.contract.graphs.extend(extra_contracts);

        let add_split_ladder = |graphs: &mut Vec<crate::execution::GraphDescriptor>,
                                contracts: &mut Vec<crate::model::contract::GraphContract>,
                                prefix: &str,
                                batch: usize,
                                width: usize,
                                drafts: usize,
                                packeds: &[usize]| {
            let mut prop = template_graph.clone();
            prop.name = format!("{prefix}packed-proposal{batch}x{width}-drafts{drafts}");
            prop.batch_capacity = batch;
            prop.token_capacity = width;
            prop.packed_token_capacity = batch;
            prop.draft_tokens = drafts;
            prop.confidence_width = drafts;
            prop.input_bindings.push(InputBinding {
                buffer_name: "speculative_prefix_limits".into(),
                host_offset: conf_offset,
                nbytes: prefix_nbytes,
            });
            contracts.push(make_contract(&prop.name));
            graphs.push(prop.clone());
            for &packed in packeds {
                let mut verify = prop.clone();
                verify.name =
                    format!("{prefix}packed-verify{batch}x{width}-drafts{drafts}-tokens{packed}");
                verify.packed_token_capacity = packed;
                verify.confidence_width = 0;
                verify.input_bindings.push(InputBinding {
                    buffer_name: "packed_grammar_mask".into(),
                    host_offset: conf_offset + prefix_nbytes,
                    nbytes: mask_nbytes,
                });
                contracts.push(make_contract(&verify.name));
                graphs.push(verify);
            }
        };

        for batch in wide_batches {
            if batch * 2 <= config.speculative_token_capacity {
                let top = (batch * 6).min(config.speculative_token_capacity);
                let mid = ((batch + top) / 2).max(batch + 1);
                let packeds: Vec<usize> = if mid < top { vec![mid, top] } else { vec![top] };
                add_split_ladder(&mut manifest.graphs, &mut config.contract.graphs, "", batch, 6, 5, &packeds);
            }
        }
        add_split_ladder(
            &mut manifest.graphs,
            &mut config.contract.graphs,
            "narrow-",
            1,
            6,
            5,
            &[3, 6],
        );
        for (index, graph) in manifest.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        validate(&config, &manifest).expect("pure Export 2+ D=5/W=6 dual catalog must validate");

        // Fail closed when completion_token_capacity < 6.
        let mut short_comp_cfg = config.clone();
        short_comp_cfg.completion_token_capacity = 5;
        let mut short_comp_man = manifest.clone();
        short_comp_man.completion_token_capacity = 5;
        assert!(validate(&short_comp_cfg, &short_comp_man).is_err());

        // Fail closed when speculative_widths omits 6.
        let mut omitted_width_cfg = config.clone();
        omitted_width_cfg.speculative_widths = vec![1, 8];
        omitted_width_cfg.completion_token_capacity = 8;
        let mut omitted_width_man = manifest.clone();
        omitted_width_man.completion_token_capacity = 8;
        assert!(validate(&omitted_width_cfg, &omitted_width_man).is_err());

        // Fail closed when speculative_token_capacity < max packed verifier capacity.
        let mut short_cap_cfg = config.clone();
        short_cap_cfg.speculative_token_capacity = 12;
        assert!(validate(&short_cap_cfg, &manifest).is_err());

        // 2. Mixed-width dual catalog (`[1, 6, 8]`): narrow W=8/D=7 + wide W=6/D=5
        //    sharing `proposal_confidence[2, R, 7]`, `packed_grammar_drafts[4, 7]`,
        //    and `packed_grammar_mask[4, 8, words]`.
        let mut mixed_cfg = config.clone();
        mixed_cfg.completion_token_capacity = 8;
        mixed_cfg.speculative_widths = vec![1, 6, 8];
        let mut mixed_man = manifest.clone();
        mixed_man.completion_token_capacity = 8;
        let mask_nbytes_w8 = 4 * 8 * words * 4;
        for buf in &mut mixed_man.buffers {
            match buf.name.as_str() {
                "completion_records" => {
                    let comp_words = 16 + 8;
                    buf.address = 0x3400_0000;
                    buf.shape = vec![2, req_cap, comp_words];
                    buf.strides = vec![req_cap * comp_words, comp_words, 1];
                    buf.nbytes = 2 * req_cap * comp_words * 8;
                }
                "proposal_confidence" => {
                    buf.shape = vec![2, req_cap, 7];
                    buf.strides = vec![req_cap * 7, 7, 1];
                    buf.nbytes = 2 * req_cap * 7 * 4;
                }
                "packed_grammar_drafts" => {
                    buf.shape = vec![4, 7];
                    buf.strides = vec![7, 1];
                    buf.nbytes = 4 * 7 * 4;
                }
                "packed_grammar_mask" => {
                    buf.shape = vec![4, 8, words];
                    buf.strides = vec![8 * words, words, 1];
                    buf.nbytes = mask_nbytes_w8;
                }
                _ => {}
            }
        }
        mixed_man.input_frame_bytes = conf_offset + prefix_nbytes + mask_nbytes_w8;
        for graph in &mut mixed_man.graphs {
            for binding in &mut graph.input_bindings {
                if binding.buffer_name == "packed_grammar_mask" {
                    binding.nbytes = mask_nbytes_w8;
                }
            }
        }
        // Add a narrow W=8/D=7 split ladder alongside wide W=6/D=5.
        let mut prop8 = template_graph.clone();
        prop8.name = "narrow-packed-proposal1x8-drafts7".into();
        prop8.batch_capacity = 1;
        prop8.token_capacity = 8;
        prop8.packed_token_capacity = 1;
        prop8.draft_tokens = 7;
        prop8.confidence_width = 7;
        prop8.input_bindings.push(InputBinding {
            buffer_name: "speculative_prefix_limits".into(),
            host_offset: conf_offset,
            nbytes: prefix_nbytes,
        });
        let mut ver8 = prop8.clone();
        ver8.name = "narrow-packed-verify1x8-drafts7-tokens8".into();
        ver8.packed_token_capacity = 8;
        ver8.confidence_width = 0;
        ver8.input_bindings.push(InputBinding {
            buffer_name: "packed_grammar_mask".into(),
            host_offset: conf_offset + prefix_nbytes,
            nbytes: mask_nbytes_w8,
        });
        mixed_cfg.contract.graphs.push(make_contract(&prop8.name));
        mixed_cfg.contract.graphs.push(make_contract(&ver8.name));
        mixed_man.graphs.push(prop8);
        mixed_man.graphs.push(ver8);
        for (index, graph) in mixed_man.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        validate(&mixed_cfg, &mixed_man)
            .expect("mixed-width [1, 6, 8] dual catalog (wide D=5/W=6 + narrow D=7/W=8) must validate");

        // Undersized packed_grammar_drafts (depth 5 < narrow D=7) must fail closed.
        let mut bad_drafts = mixed_man.clone();
        if let Some(buf) = bad_drafts.buffers.iter_mut().find(|b| b.name == "packed_grammar_drafts") {
            buf.shape = vec![4, 5];
            buf.strides = vec![5, 1];
            buf.nbytes = 4 * 5 * 4;
        }
        assert!(validate(&mixed_cfg, &bad_drafts).is_err());
    }
}
