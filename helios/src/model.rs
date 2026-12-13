/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Shared execution of prepared storage and graph-input contracts.

pub mod admission;
pub mod catalog;
pub mod contract;
pub(crate) mod inputs;
mod packing;
#[cfg(kani)]
mod kani_proofs;
#[cfg(feature = "server")]
mod prompt;

use crate::{
    Result,
    execution::{CompletionRecord, ExecutionManifest, GraphKind},
    scheduler::{SchedulerCapabilities, SchedulerLimits},
};
pub use admission::{Admission, AdmissionGrammar};
pub use contract::PreparedContract;
pub use inputs::{
    InputStep, pack_inputs, pack_inputs_for_graph, pack_inputs_for_graph_with_packed_grammar,
};
pub use packing::{Inputs, PackedGrammarRow};

pub type CoreParameters = std::collections::BTreeMap<String, f32>;
#[cfg(feature = "server")]
pub use prompt::{
    declared_control_tokens, prepare_image_inputs, prepare_input, prepare_output, reasoning_delimiter_tokens,
};
#[cfg(feature = "server")]
pub(crate) use prompt::{
    prepare_image_inputs_owned, prepare_output_taking_options, validate_conditioned_inputs,
};

#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionCapabilities {
    pub feature_slots: usize,
    pub features_per_request: usize,
    /// Serialized image-support declaration; image counts are bounded by prompt context.
    pub max_images: usize,
    pub patches_per_feature: usize,
    pub patch_capacities: Vec<usize>,
}

impl VisionCapabilities {
    pub fn disabled() -> Self {
        Self {
            feature_slots: 0,
            features_per_request: 0,
            max_images: 0,
            patches_per_feature: 0,
            patch_capacities: Vec::new(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.max_images > 0
    }

    pub fn validate(&self) -> Result<()> {
        if self == &Self::disabled() {
            return Ok(());
        }
        if self.feature_slots == 0
            || self.feature_slots > crate::execution::REQUEST_LANES
            || self.patches_per_feature == 0
            || self.max_images == 0
            || self.features_per_request == 0
            || self.patch_capacities.is_empty()
            || self
                .patch_capacities
                .iter()
                .any(|n| *n == 0 || !n.is_multiple_of(self.patches_per_feature))
            || self.patch_capacities.windows(2).any(|p| p[0] >= p[1])
        {
            return Err("invalid prepared vision capabilities".into());
        }
        Ok(())
    }
}

#[cfg(any(feature = "frontend", feature = "runtime-core", feature = "server"))]
fn is_zero(value: &usize) -> bool {
    *value == 0
}

/// Cross-rank execution topology declared by a prepared model core.
///
/// Tensor-parallel cores broadcast one shared batch across all ranks; data-parallel /
/// expert-parallel cores assign independent request cohorts and KV pools to each rank
/// while synchronizing cross-rank collective graphs. Dual-catalog DP-EP cores additionally
/// declare `dp_ep_narrow_max_fleet_concurrency > 0` (also decoded from the compatibility
/// `dp_ep_narrow_lanes` alias) and carry a `narrow-*` graph catalog for low-concurrency
/// replicated serving alongside the wide catalog.
#[cfg_attr(
    any(feature = "frontend", feature = "runtime-core", feature = "server"),
    derive(serde::Serialize, serde::Deserialize),
    serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ParallelismContract {
    #[default]
    Tp,
    DpEp {
        world_size: usize,
        #[cfg_attr(
            any(feature = "frontend", feature = "runtime-core", feature = "server"),
            serde(default)
        )]
        ep_hetero_recv_tokens: usize,
        #[cfg_attr(
            any(feature = "frontend", feature = "runtime-core", feature = "server"),
            serde(default, skip_serializing_if = "is_zero")
        )]
        ep_max_local_tokens: usize,
        #[cfg_attr(
            any(feature = "frontend", feature = "runtime-core", feature = "server"),
            serde(
                default,
                alias = "dp_ep_narrow_lanes",
                skip_serializing_if = "is_zero"
            )
        )]
        dp_ep_narrow_max_fleet_concurrency: usize,
    },
}

impl ParallelismContract {
    pub fn is_dp_ep(self) -> bool {
        matches!(self, Self::DpEp { .. })
    }

    pub fn world_size(self) -> usize {
        match self {
            Self::Tp => 1,
            Self::DpEp { world_size, .. } => world_size,
        }
    }

    pub fn dp_ep_narrow_max_fleet_concurrency(self) -> usize {
        match self {
            Self::Tp => 0,
            Self::DpEp {
                dp_ep_narrow_max_fleet_concurrency,
                ..
            } => dp_ep_narrow_max_fleet_concurrency,
        }
    }

    pub fn is_dual_catalog(self) -> bool {
        self.dp_ep_narrow_max_fleet_concurrency() > 0
    }

    pub fn validate(self) -> Result<()> {
        if let Self::DpEp {
            world_size,
            dp_ep_narrow_max_fleet_concurrency,
            ..
        } = self
        {
            if world_size < 2 {
                return Err(
                    "data-parallel expert-parallel topology requires at least two ranks".into(),
                );
            }
            if dp_ep_narrow_max_fleet_concurrency > crate::execution::REQUEST_LANES {
                return Err(format!(
                    "dp_ep_narrow_max_fleet_concurrency ({dp_ep_narrow_max_fleet_concurrency}) exceeds maximum request lanes ({})",
                    crate::execution::REQUEST_LANES
                )
                .into());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub completion_token_capacity: usize,
    pub max_top_logprobs: usize,
    pub logprob_token_id_capacity: usize,
    /// Context extent of captured page tables and workspaces; serving may use a smaller limit.
    pub prepared_sequence_tokens: usize,
    pub contract: PreparedContract,
    pub identity: [u8; 32],
    pub model_id: String,
    pub limits: SchedulerLimits,
    pub eos_token_ids: Vec<u32>,
    pub sampling_defaults: SamplingParameters,
    pub sampling_ranges: SamplingRanges,
    pub max_new_tokens: u32,
    pub speculative_widths: Vec<usize>,
    pub speculative_fixed_width: Option<usize>,
    /// Maximum target-token rows in wider speculative graphs.
    pub speculative_token_capacity: usize,
    /// Bytes of weights one decode step reads for one request, as the core declares; zero
    /// when it declares none.
    pub decode_weight_bytes: u64,
    pub parallelism: ParallelismContract,
}

#[cfg_attr(feature = "server", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "server", serde(deny_unknown_fields))]
#[derive(Clone, Debug)]
pub struct SamplingParameters {
    pub seed: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub top_k: i32,
}

impl Default for SamplingParameters {
    fn default() -> Self {
        Self {
            seed: 0,
            temperature: 1.,
            top_p: 0.95,
            min_p: 0.,
            repetition_penalty: 1.,
            presence_penalty: 0.,
            frequency_penalty: 0.,
            top_k: 20,
        }
    }
}

#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    serde(deny_unknown_fields)
)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingRange<T> {
    pub min: T,
    pub max: T,
}

impl<T: Copy> SamplingRange<T> {
    pub fn fixed(value: T) -> Self {
        Self {
            min: value,
            max: value,
        }
    }
}

#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    derive(serde::Serialize, serde::Deserialize)
)]
#[cfg_attr(
    any(feature = "server", feature = "runtime-core"),
    serde(default, deny_unknown_fields)
)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SamplingRanges {
    pub temperature: Option<SamplingRange<f32>>,
    pub top_k: Option<SamplingRange<i32>>,
    pub top_p: Option<SamplingRange<f32>>,
    pub min_p: Option<SamplingRange<f32>>,
    pub repetition_penalty: Option<SamplingRange<f32>>,
    pub presence_penalty: Option<SamplingRange<f32>>,
    pub frequency_penalty: Option<SamplingRange<f32>>,
}

impl SamplingRanges {
    pub fn validate(&self, defaults: &SamplingParameters) -> Result<()> {
        defaults.validate()?;
        let mut min = defaults.clone();
        let mut max = defaults.clone();
        macro_rules! bounds {
            ($($field:ident),*) => { $(
                if let Some(range) = self.$field {
                    if !(range.min <= defaults.$field && defaults.$field <= range.max) {
                        return Err(concat!("sampling range must contain the default: ", stringify!($field)).into());
                    }
                    min.$field = range.min;
                    max.$field = range.max;
                }
            )* };
        }
        bounds!(
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty
        );
        min.validate()?;
        max.validate()?;
        Ok(())
    }
}

impl SamplingParameters {
    pub(crate) fn values(&self) -> [f32; 6] {
        [
            self.temperature,
            self.top_p,
            self.min_p,
            self.repetition_penalty,
            self.presence_penalty,
            self.frequency_penalty,
        ]
    }
    pub fn validate(&self) -> Result<()> {
        if self.temperature == 0. {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "temperature=0 is unsupported because greedy decoding incorrectly collapses the model’s probability distribution, and is not appropriate for most use cases",
            ));
        }
        if !self.temperature.is_finite() || self.temperature < f32::MIN_POSITIVE {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "temperature must be a positive normal FP32 value",
            ));
        }
        if self.values().iter().any(|value| !value.is_finite())
            || !(0. < self.top_p && self.top_p <= 1.)
            || !(0. ..=1.).contains(&self.min_p)
            || self.repetition_penalty <= 0.
            || [self.temperature, self.top_p, self.repetition_penalty]
                .iter()
                .any(|value| *value > 0. && *value < f32::MIN_POSITIVE)
            || self.top_k < -1
        {
            return Err(crate::Error::admission(
                crate::AdmissionError::Invalid,
                "invalid sampling parameters",
            ));
        }
        Ok(())
    }
}

impl ModelConfig {
    pub fn fit_context(&mut self) {
        let capabilities = scheduler_capabilities(self);
        let draft_pages = if self.has_learned_drafts() {
            capabilities.draft_pages_per_request
        } else {
            0
        };
        self.limits.max_sequence_tokens = self.prepared_sequence_tokens.min(
            (self.limits.pages as usize)
                .saturating_sub(draft_pages)
                .saturating_mul(capabilities.page_tokens),
        );
    }

    pub fn has_learned_drafts(&self) -> bool {
        !self.speculative_widths.is_empty()
    }
}

#[derive(Clone, Debug, Default)]
pub struct PromptData {
    pub positions: Vec<[i64; 3]>,
    pub vision_token_indices: Vec<i32>,
    pub spans: Vec<std::ops::Range<usize>>,
}

impl PromptData {
    pub fn is_image_position(&self, position: usize) -> bool {
        self.vision_token_indices.get(position).is_some_and(|index| *index >= 0)
            || self.spans.iter().any(|span| span.contains(&position))
    }
}

#[cfg(feature = "server")]
pub struct PreparedInput {
    pub tokens: Vec<u32>,
    /// Original placeholder token index and the additional tokens in its prepared expansion.
    pub token_expansions: Vec<(usize, usize)>,
    pub data: PromptData,
    pub conditioning: Vec<crate::cache::ConditioningEvent>,
    pub conditioned_inputs: Vec<crate::frontend::images::PreparedImageInput>,
}

pub fn scheduler_capabilities(config: &ModelConfig) -> SchedulerCapabilities {
    SchedulerCapabilities {
        completion_token_capacity: config.completion_token_capacity,
        vocabulary: config.contract.vocabulary,
        page_tokens: config.contract.cache.page_tokens,
        vision: config.contract.vision.clone(),
        draft_pages_per_request: config
            .contract
            .cache
            .page_tables
            .iter()
            .filter(|view| {
                config
                    .contract
                    .graphs
                    .iter()
                    .any(|g| g.inputs.iter().any(|b| b.buffer == view.buffer))
            })
            .map(|view| view.page_offset)
            .max()
            .unwrap_or(0),
        completion_inputs: vec![],
        speculative_allocations: vec![],
        packed_prefill_query_limits: vec![],
        state_rows_per_request: Some(
            config
                .contract
                .graphs
                .iter()
                .map(|g| g.state_rows_per_request)
                .max()
                .unwrap_or(1),
        ),
        core_parameters: config.contract.core_parameters.clone(),
    }
}

pub fn scheduler_capabilities_with_manifest(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
) -> Result<SchedulerCapabilities> {
    scheduler_capabilities_for_graphs(
        config,
        manifest,
        manifest.graphs.iter().filter(|graph| !graph.is_narrow()),
    )
}

pub fn scheduler_capabilities_for_graphs<'a>(
    config: &ModelConfig,
    manifest: &ExecutionManifest,
    graphs: impl IntoIterator<Item = &'a crate::execution::GraphDescriptor>,
) -> Result<SchedulerCapabilities> {
    use contract::ValueSource;
    if config.completion_token_capacity != manifest.completion_token_capacity {
        return Err("model completion capacity differs from its execution manifest".into());
    }
    let mut capabilities = scheduler_capabilities(config);
    for graph in graphs {
        if manifest.is_split_proposal(graph) {
            continue;
        }
        let semantics = config.contract.graph(&graph.name)?;
        let inputs: Vec<_> = semantics.inputs.iter().filter(|binding|
            matches!(binding.source, ValueSource::PendingToken | ValueSource::PromptAndPendingToken)
                || matches!(graph.kind, GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::Decode | GraphKind::Speculative | GraphKind::Mixed)
                    && matches!(binding.source, ValueSource::ConsumedTokens | ValueSource::SnapshotConsumedTokens))
            .map(|binding| binding.buffer.clone()).collect();
        if !inputs.is_empty() {
            let key = (graph.kind, graph.batch_capacity,
                graph.draft_tokens, graph.token_capacity, graph.packed_token_capacity,
                graph.prefill_capacity);
            if !capabilities.completion_inputs.iter().any(|(existing, _)| *existing == key) {
                capabilities.completion_inputs.push((key, inputs));
            }
        }
        if graph.kind == GraphKind::Speculative {
            let allocation = if semantics.inputs.iter().any(|binding|
                binding.source == ValueSource::SpeculativePrefixLimit) {
                crate::execution::PrefixAllocation::Gpu
            } else {
                crate::execution::PrefixAllocation::Host
            };
            let entry = (graph.batch_capacity,
                graph.draft_tokens, graph.token_capacity, graph.packed_token_capacity, allocation);
            if !capabilities.speculative_allocations.contains(&entry) {
                capabilities.speculative_allocations.push(entry);
            }
        }
        if matches!(graph.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
            && graph.batch_capacity >= 2
        {
            let limit = packing::effective_packed_prefill_query_limit(
                graph.kind,
                graph.batch_capacity,
                graph.token_capacity,
                graph.packed_token_capacity,
                semantics,
            );
            if limit < graph.token_capacity {
                let key = (
                    graph.kind,
                    graph.batch_capacity,
                    graph.token_capacity,
                    graph.packed_token_capacity,
                );
                if let Some((_, existing)) = capabilities
                    .packed_prefill_query_limits
                    .iter_mut()
                    .find(|(shape, _)| *shape == key)
                {
                    *existing = (*existing).min(limit);
                } else {
                    capabilities.packed_prefill_query_limits.push((key, limit));
                }
            }
        }
    }
    Ok(capabilities)
}

pub fn validate_completion(
    config: &ModelConfig,
    contract: &contract::GraphContract,
    kind: GraphKind,
    record: &CompletionRecord,
) -> Result<()> {
    if ((record.status == 1 || record.status == 2)
        && record.token_id >= config.contract.vocabulary as i64)
        || record.vector.as_ref().is_some_and(|v| {
            v.model_reserved != -1
                || v.tokens
                    .iter()
                    .any(|id| *id >= config.contract.vocabulary as i64)
                || (matches!(kind, GraphKind::Speculative)
                    && record.status != 3
                    && v.draft_cache_consumed
                        != contract.draft_cursor.as_ref().map_or(-1, |cursor| {
                            record
                                .consumed_tokens
                                .saturating_sub(cursor.lag_tokens as i64)
                                .max(0)
                        }))
        })
    {
        return Err(crate::Error::execution(
            crate::ExecutionError::Completion,
            "completion violates its prepared token or history contract",
        ));
    }
    Ok(())
}

pub fn validate_prompt_data(config: &ModelConfig, tokens: &[u32], data: &PromptData) -> Result<()> {
    validate_continuation_prompt_data(config, tokens, data, tokens.len())
}

/// Validates prompt metadata when `tokens[initial_prompt_tokens..]` holds generated continuation
/// tokens appended after parking. Positions in `0..initial_prompt_tokens` retain strict
/// feature-token and atomic-span checks; continuation positions require `-1` feature indices and
/// in-vocabulary tokens so decoded image feature or span tokens remain ordinary text.
pub fn validate_continuation_prompt_data(
    config: &ModelConfig,
    tokens: &[u32],
    data: &PromptData,
    initial_prompt_tokens: usize,
) -> Result<()> {
    let positions = config.contract.frontend.position_dimensions;
    let has_vision_indices = !data.vision_token_indices.is_empty();
    let all_neg1_vision = has_vision_indices
        && data.vision_token_indices.len() == tokens.len()
        && data.vision_token_indices.iter().all(|&i| i == -1);
    if (initial_prompt_tokens == 0 && !tokens.is_empty())
        || initial_prompt_tokens > tokens.len()
        || (positions == 0 && !data.positions.is_empty())
        || (positions == 3
            && (data.positions.len() != tokens.len()
                || data.positions.iter().flatten().any(|p| *p < 0)))
        || (has_vision_indices
            && !all_neg1_vision
            && (data.vision_token_indices.len() != tokens.len()
                || data
                    .vision_token_indices
                    .iter()
                    .enumerate()
                    .any(|(position, i)| {
                        *i < -1
                            || (*i >= 0
                                && (!config.contract.vision.enabled()
                                    || position >= initial_prompt_tokens
                                    || *i as usize >= initial_prompt_tokens))
                    })))
        || data.spans.windows(2).any(|p| p[0].end > p[1].start)
        || data.spans.iter().any(|s| {
            s.start >= s.end
                || s.end > initial_prompt_tokens
                || s.len() > config.limits.prefill_chunk_size
        })
        || tokens[initial_prompt_tokens..]
            .iter()
            .any(|token| *token as usize >= config.contract.vocabulary)
    {
        return Err("prompt arrays violate prepared geometry".into());
    }
    if let Some(layout) = &config.contract.frontend.image_tokens {
        let feature_mismatch = if all_neg1_vision {
            tokens[..initial_prompt_tokens].contains(&layout.feature_token)
        } else {
            data.vision_token_indices.len() != tokens.len()
                || tokens
                    .iter()
                    .zip(&data.vision_token_indices)
                    .enumerate()
                    .any(|(position, (token, index))| {
                        if position < initial_prompt_tokens {
                            (*token == layout.feature_token) != (*index >= 0)
                        } else {
                            *index != -1
                        }
                    })
        };
        if feature_mismatch {
            return Err("image feature tokens do not match their feature indices".into());
        }
        if let Some(span) = &layout.span {
            let mut min_scoped = layout
                .feature_token
                .min(span.start_token)
                .min(span.end_token);
            let mut max_scoped = layout
                .feature_token
                .max(span.start_token)
                .max(span.end_token);
            for &t in &span.interior_tokens {
                min_scoped = min_scoped.min(t);
                max_scoped = max_scoped.max(t);
            }
            let scoped_width = max_scoped - min_scoped;
            let invalid_span_bounds = data.spans.iter().any(|s| {
                s.len() > span.max_tokens
                    || tokens[s.start] != span.start_token
                    || tokens[s.end - 1] != span.end_token
            });
            let invalid_unscoped_token = if invalid_span_bounds {
                true
            } else {
                let mut span_idx = 0usize;
                tokens[..initial_prompt_tokens]
                    .iter()
                    .enumerate()
                    .any(|(position, &token)| {
                        if token.wrapping_sub(min_scoped) > scoped_width {
                            return false;
                        }
                        let scoped = token == layout.feature_token
                            || token == span.start_token
                            || token == span.end_token
                            || span.interior_tokens.contains(&token);
                        if !scoped || span.unscoped_tokens.contains(&token) {
                            return false;
                        }
                        // `data.spans` was validated sorted & non-overlapping above.
                        while span_idx < data.spans.len() && data.spans[span_idx].end <= position {
                            span_idx += 1;
                        }
                        !data
                            .spans
                            .get(span_idx)
                            .is_some_and(|s| s.start <= position && position < s.end)
                    })
            };
            if invalid_unscoped_token {
                return Err("image token spans do not match their declared boundaries".into());
            }
        } else if !data.spans.is_empty() {
            return Err("image layout does not declare atomic spans".into());
        }
    }
    Ok(())
}

#[cfg(feature = "server")]
pub fn prompt_metadata(data: &mut PromptData) -> admission::PromptMetadataMut<'_> {
    admission::PromptMetadataMut {
        positions: (!data.positions.is_empty()).then_some(&mut data.positions),
        vision_token_indices: (!data.vision_token_indices.is_empty())
            .then_some(&mut data.vision_token_indices),
    }
}

#[cfg(test)]
pub(crate) mod testing;

#[cfg(test)]
mod tests;
