/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Resolve prepared value bindings once and pack bounded host uploads for each submission.

use crate::{
    Result,
    execution::{Dtype, ExecutionManifest, GraphKind, Upload},
    model::{
        InputStep, ModelConfig,
        contract::*,
        inputs::{UploadBatch, append_pages},
    },
};

/// Conservative per-request query-length ceiling for packed prefill cores exported before
/// separate per-request `token_capacity` declarations, which declare
/// `token_capacity == packed_token_capacity` alongside neutral vision metadata bindings while
/// compiling a device-side per-lane ceiling of at least `min(packed_token_capacity, 1024)`.
pub(crate) const LEGACY_PACKED_PREFILL_MAX_QUERY_TOKENS: usize = 1024;

pub(crate) fn is_vision_metadata_source(source: ValueSource) -> bool {
    matches!(
        source,
        ValueSource::ImageFeatureSlot
            | ValueSource::ImageFeatureIndex
            | ValueSource::ImageLeftContext
            | ValueSource::ImageRightContext
    )
}

pub(crate) fn has_neutral_vision_metadata_bindings(semantics: &GraphContract) -> bool {
    semantics
        .inputs
        .iter()
        .any(|binding| is_vision_metadata_source(binding.source))
}

pub(crate) fn effective_packed_prefill_query_limit(
    kind: GraphKind,
    batch_capacity: usize,
    token_capacity: usize,
    packed_token_capacity: usize,
    semantics: &GraphContract,
) -> usize {
    if matches!(kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
        && batch_capacity >= 2
        && packed_token_capacity != 0
        && token_capacity == packed_token_capacity
        && has_neutral_vision_metadata_bindings(semantics)
    {
        token_capacity.min(LEGACY_PACKED_PREFILL_MAX_QUERY_TOKENS)
    } else {
        token_capacity
    }
}

struct BoundInput {
    binding: ValueBinding,
    dtype: Dtype,
    width: usize,
    elements: usize,
    page_view: Option<usize>,
    cache_mask: bool,
}

struct BoundGraph {
    drafts: usize,
    semantics: GraphContract,
    inputs: Vec<BoundInput>,
    kind: GraphKind,
    batch: usize,
    tokens: usize,
    packed_tokens: usize,
    packed_prefill_query_limit: usize,
    prefill: usize,
}

impl BoundGraph {
    fn matches_step(&self, step: &crate::scheduler::ScheduledStep) -> bool {
        self.kind == step.kind
            && self.drafts == step.draft_tokens
            && self.batch == step.batch_capacity
            && self.tokens == step.token_capacity
            && self.packed_tokens == step.packed_token_capacity
            && self.prefill == step.prefill_capacity()
    }
}

pub struct BoundContract {
    graphs: Vec<BoundGraph>,
}

impl BoundContract {
    fn resolve_graph(
        &self,
        graph_index: Option<usize>,
        step: &crate::scheduler::ScheduledStep,
        missing: &str,
    ) -> Result<&BoundGraph> {
        if let Some(index) = graph_index {
            let graph = self.graphs.get(index).ok_or("graph index out of range")?;
            if !graph.matches_step(step) {
                return Err(format!(
                    "graph index {index} ({}) does not match submitted step geometry",
                    graph.semantics.graph
                )
                .into());
            }
            return Ok(graph);
        }
        let mut matches = self.graphs.iter().filter(|g| g.matches_step(step));
        let graph = matches.next().ok_or(missing)?;
        if matches.next().is_some() {
            return Err("ambiguous equal-shape graph contract requires explicit graph_index".into());
        }
        Ok(graph)
    }
}

pub struct Inputs {
    contract: BoundContract,
    staging: UploadBatch,
    pages: Vec<Vec<(u64, usize)>>,
    lookahead: Vec<(usize, usize)>,
    /// Grammar-mask byte ranges (buffer, offset, length) that already hold an unconstrained mask.
    unconstrained_masks: Vec<(String, usize, usize)>,
    integers: Vec<i64>,
    core_parameters: Vec<f32>,
    values: Vec<i64>,
}

impl Inputs {
    pub fn new(config: &ModelConfig, manifest: &ExecutionManifest) -> Result<Self> {
        config.contract.validate(manifest)?;
        let graphs = manifest
            .graphs
            .iter()
            .map(|graph| {
                let semantics = config.contract.graph(&graph.name)?;
                if semantics
                    .draft_cursor
                    .as_ref()
                    .is_some_and(|cursor| cursor.lag_tokens > config.prepared_sequence_tokens)
                {
                    return Err("history cursor lag exceeds the prepared context".into());
                }
                let inputs = semantics
                    .inputs
                    .iter()
                    .map(|binding| {
                        let buffer = manifest.buffer(&binding.buffer)?;
                        let elements = buffer.nbytes / buffer.dtype.size();
                        #[cfg(feature = "images")]
                        if binding.source == ValueSource::ImageTensor {
                            let layout = config
                                .contract
                                .frontend
                                .image_layout
                                .ok_or("image tensor has no prepared layout")?;
                            let (dtype, minimum) = crate::frontend::images::packing::tensor_layout(
                                layout,
                                &binding.tensor,
                                graph.token_capacity,
                            )?;
                            if buffer.dtype != dtype || elements < minimum {
                                return Err(
                                    "image tensor type or extent differs from its layout".into()
                                );
                            }
                        }
                        let width = match binding.indexing {
                            InputIndexing::Scalar => elements,
                            _ => buffer.shape.get(1..).unwrap_or(&[]).iter().product(),
                        };
                        let page_view = config
                            .contract
                            .cache
                            .page_tables
                            .iter()
                            .position(|v| v.buffer == binding.buffer);
                        if binding.source == ValueSource::PageTable && page_view.is_none() {
                            return Err("page-table input lacks a declared view".into());
                        }
                        use InputIndexing::*;
                        use ValueSource::*;
                        let valid_indexing = match binding.source {
                            ImageTensor => {
                                graph.kind == GraphKind::Vision && binding.indexing == Scalar
                            }
                            LiveRows | PrefillRow => binding.indexing == Scalar,
                            ImageFeatureSlot => binding.indexing == Scalar && elements == 1
                                && (matches!(graph.kind, GraphKind::Vision | GraphKind::Mixed)
                                    || graph.kind.is_prefill()),
                            PageTable | LiveStateRows => binding.indexing == RequestRow,
                            PromptToken | PromptTargetToken
                            | PromptLookaheadToken
                            | PromptAndPendingToken
                            | PromptPosition => binding.indexing == PackedToken,
                            ImageFeatureIndex
                            | ImageLeftContext
                            | ImageRightContext => {
                                binding.indexing == PackedToken
                                    && (graph.kind == GraphKind::Mixed || graph.kind.is_prefill())
                            }
                            PendingToken => matches!(binding.indexing, SubmissionRow | PackedToken),
                            Constant => binding.indexing != PackedToken,
                            RequestSlot | RequestGeneration if graph.kind == GraphKind::Vision => {
                                binding.indexing == Scalar
                            }
                            CoreParameter => {
                                graph.kind.is_text_forward()
                                    && matches!(
                                        binding.indexing,
                                        SubmissionRow | RequestRow | ActiveRow
                                    )
                            }
                            _ => matches!(binding.indexing, SubmissionRow | RequestRow | ActiveRow),
                        };
                        if !valid_indexing {
                            return Err(
                                "semantic value source has incompatible row indexing".into()
                            );
                        }
                        if matches!(binding.indexing, SubmissionRow | RequestRow | ActiveRow)
                            && config
                                .limits
                                .request_capacity()
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                        {
                            return Err("row input cannot cover the prepared request slots".into());
                        }
                        if matches!(
                            binding.source,
                            SamplingParameters | CoreParameter | ImageTensor | PageTable
                        ) && binding.value_offset != 0
                        {
                            return Err("value offset requires an integer value source".into());
                        }
                        if binding.source == PageTable
                            && width
                                < config.prepared_sequence_tokens
                                    / config.contract.cache.page_tokens
                        {
                            return Err("page-table view cannot cover the prepared context".into());
                        }
                        if binding.indexing == PackedToken && graph.kind != GraphKind::Vision {
                            let rows = if graph.kind == GraphKind::Mixed {
                                graph.prefill_capacity
                                    + (graph.batch_capacity - 1) * graph.token_capacity
                            } else if graph.packed_token_capacity != 0 {
                                graph.packed_token_capacity
                            } else if graph.kind.is_prefill() {
                                graph.token_capacity
                            } else {
                                graph.packed_tokens()
                            };
                            if rows
                                .checked_mul(width)
                                .is_none_or(|required| elements < required)
                            {
                                return Err(
                                    "packed input cannot cover the graph token capacity".into()
                                );
                            }
                        }
                        let expected_width = match binding.source {
                            ValueSource::SamplingParameters => 6,
                            ValueSource::EosTokenIds => 8,
                            ValueSource::LiveStateRows => {
                                if width < semantics.state_rows_per_request {
                                    return Err("state-row input does not cover the graph storage extent".into());
                                }
                                width
                            },
                            ValueSource::PromptHistogram => config.contract.vocabulary,
                            ValueSource::GrammarMask => config.contract.vocabulary.div_ceil(32),
                            ValueSource::CopyTokenIds => {
                                if width < graph.draft_tokens.max(1) {
                                    return Err("copied-token input does not cover the graph draft extent".into());
                                }
                                width
                            },
                            ValueSource::CopyGrammarMask => {
                                let words = config.contract.vocabulary.div_ceil(32);
                                let positions = width / words;
                                let required = if matches!(graph.kind, GraphKind::Speculative | GraphKind::Mixed) { graph.token_capacity } else { 1 };
                                if !width.is_multiple_of(words) || positions < required {
                                    return Err("copy grammar input does not cover the graph verification extent".into());
                                }
                                width
                            }
                            ValueSource::PromptPosition => {
                                config.contract.frontend.position_dimensions
                            }
                            ValueSource::PageTable | ValueSource::ImageTensor => width,
                            _ => 1,
                        };
                        if width == 0
                            || width != expected_width
                            || (binding.source == ValueSource::PageTable
                                && buffer.dtype != Dtype::Int32)
                            || (matches!(
                                binding.source,
                                ValueSource::SamplingSeed
                                    | ValueSource::RequestGeneration
                                    | ValueSource::CopyGeneration
                            ) && buffer.dtype != Dtype::Int64)
                            || (matches!(
                                binding.source,
                                ValueSource::SamplingParameters | ValueSource::CoreParameter
                            ) && buffer.dtype != Dtype::Float32)
                            || (!matches!(
                                binding.source,
                                ValueSource::SamplingParameters
                                    | ValueSource::CoreParameter
                                    | ValueSource::ImageTensor
                            ) && !matches!(buffer.dtype, Dtype::Int32 | Dtype::Int64))
                            || (binding.indexing != InputIndexing::Scalar
                                && graph
                                    .batch_capacity
                                    .checked_mul(width)
                                    .is_none_or(|required| elements < required))
                        {
                            return Err(format!(
                                "invalid shape or dtype for semantic input {}",
                                binding.buffer
                            )
                            .into());
                        }
                        Ok(BoundInput {
                            binding: binding.clone(),
                            dtype: buffer.dtype,
                            width,
                            elements,
                            page_view,
                            cache_mask: binding.source == GrammarMask
                                && buffer.dtype == Dtype::Int32
                                && binding.value_offset == 0
                                && matches!(binding.indexing, RequestRow | ActiveRow)
                                && !semantics.state.iter().any(|state|
                                    state.view.buffer == binding.buffer
                                        && state.access != StateAccessKind::Read),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let packed_prefill_query_limit = effective_packed_prefill_query_limit(
                    graph.kind,
                    graph.batch_capacity,
                    graph.token_capacity,
                    graph.packed_token_capacity,
                    semantics,
                );
                Ok(BoundGraph {
                    semantics: semantics.clone(),
                    inputs,
                    kind: graph.kind,
                    drafts: graph.draft_tokens,
                    batch: graph.batch_capacity,
                    tokens: graph.token_capacity,
                    packed_tokens: graph.packed_token_capacity,
                    packed_prefill_query_limit,
                    prefill: graph.prefill_capacity,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let core_parameter_capacity = if graphs.iter().flat_map(|graph| &graph.inputs).any(|input| {
            input.binding.source == ValueSource::CoreParameter
                && input.binding.indexing == InputIndexing::SubmissionRow
        }) {
            config.limits.request_capacity()
        } else {
            0
        };
        let maximum = graphs
            .iter()
            .flat_map(|g| &g.inputs)
            .filter(|b| b.binding.source != ValueSource::ImageTensor)
            .map(|b| b.elements)
            .max()
            .unwrap_or(0);
        Ok(Self {
            contract: BoundContract { graphs },
            staging: UploadBatch::default(),
            pages: vec![
                vec![(0, 0); config.limits.request_capacity().max(manifest.request_capacity())];
                config.contract.cache.page_tables.len()
            ],
            lookahead: vec![(0, 0); config.limits.request_capacity().max(manifest.request_capacity())],
            unconstrained_masks: Vec::new(),
            integers: Vec::with_capacity(maximum),
            core_parameters: Vec::with_capacity(core_parameter_capacity),
            values: Vec::with_capacity(maximum),
        })
    }

    pub fn uploads(&self) -> Vec<Upload<'_>> {
        self.staging.uploads()
    }

    pub fn completion_contract(
        &self,
        step: &crate::scheduler::ScheduledStep,
    ) -> Result<&GraphContract> {
        self.contract
            .resolve_graph(None, step, "completion has no prepared graph contract")
            .map(|g| &g.semantics)
    }

    pub fn completion_contract_for_graph(
        &self,
        graph_index: usize,
        step: &crate::scheduler::ScheduledStep,
    ) -> Result<&GraphContract> {
        self.contract
            .resolve_graph(
                Some(graph_index),
                step,
                "completion has no prepared graph contract",
            )
            .map(|g| &g.semantics)
    }

    #[cfg(test)]
    pub(crate) fn unique_graph_index(&self, step: &crate::scheduler::ScheduledStep) -> Option<usize> {
        let mut matches = self
            .contract
            .graphs
            .iter()
            .enumerate()
            .filter(|(_, g)| g.matches_step(step));
        let (idx, _) = matches.next()?;
        matches.next().is_none().then_some(idx)
    }

    #[cfg(feature = "images")]
    pub fn pack_vision(
        &mut self,
        step: &crate::scheduler::ScheduledStep,
        config: &ModelConfig,
        handle: crate::scheduler::RequestHandle,
        image_slot: usize,
        images: &crate::frontend::images::ProcessedImages,
        image: usize,
        destination_feature_offset: usize,
    ) -> Result<()> {
        let graph = self
            .contract
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Vision && g.tokens == step.token_capacity)
            .ok_or("vision submission lacks a prepared packing plan")?;
        let tensors = crate::frontend::images::packing::prepare(
            config,
            handle,
            images,
            image,
            destination_feature_offset,
        )?;
        let tensors = tensors.uploads();
        self.staging.clear();
        // Only retain cached bytes while this graph treats the same registered
        // buffer as a read-only mask input. Other bindings, graph state writes,
        // and graphs without that input may replace its contents.
        self.unconstrained_masks.retain(|(name, _, _)|
            graph.inputs.iter().any(|input| input.cache_mask && input.binding.buffer == *name));
        for input in &graph.inputs {
            match input.binding.source {
                ValueSource::RequestSlot => {
                    write_integers(&mut self.staging, input, 0, &[handle.slot as i64])?
                }
                ValueSource::RequestGeneration => {
                    write_integers(&mut self.staging, input, 0, &[handle.generation as i64])?
                }
                ValueSource::ImageFeatureSlot => {
                    if image_slot >= config.contract.vision.feature_slots {
                        return Err("image feature slot exceeds the prepared arena".into());
                    }
                    write_integers(&mut self.staging, input, 0, &[image_slot as i64])?
                }
                ValueSource::ImageTensor => {
                    let tensor = tensors
                        .iter()
                        .find(|t| t.buffer == input.binding.tensor)
                        .ok_or("image layout did not produce a required tensor")?;
                    if tensor
                        .offset
                        .checked_add(tensor.bytes.len())
                        .is_none_or(|end| end > input.elements * input.dtype.size())
                    {
                        return Err("image tensor exceeds prepared graph capacity".into());
                    }
                    self.staging.put(
                        &input.binding.buffer,
                        tensor.offset,
                        tensor.bytes.iter().copied(),
                    );
                }
                _ => return Err("invalid image graph value source".into()),
            }
        }
        Ok(())
    }

    pub fn pack(&mut self, frame: &InputStep<'_>) -> Result<()> {
        let result = self.pack_step(frame);
        if result.is_err() {
            // A failed pack has not uploaded any of the staged mask bytes.
            self.unconstrained_masks.clear();
        }
        result
    }

    /// Stage zero-live inputs (`live_rows = 0` and contract padding on submission-row
    /// buffers) so an idle DP-EP rank can participate safely in a cross-rank collective
    /// graph launch without mutating any active request state.
    pub fn pack_zero_live(&mut self, graph_index: usize, config: &ModelConfig) -> Result<()> {
        let result = self.pack_zero_live_inner(graph_index, config);
        if result.is_err() {
            self.unconstrained_masks.clear();
        }
        result
    }

    fn pack_zero_live_inner(&mut self, graph_index: usize, config: &ModelConfig) -> Result<()> {
        let graph = self
            .contract
            .graphs
            .get(graph_index)
            .ok_or("zero-live graph index out of range")?;
        if graph.kind == GraphKind::ScoredPrefill {
            return Err("zero-live staging does not support scored prefill graphs".into());
        }
        self.staging.clear();
        self.unconstrained_masks.retain(|(name, _, _)| {
            graph
                .inputs
                .iter()
                .any(|input| input.cache_mask && input.binding.buffer == *name)
        });
        for input in &graph.inputs {
            let binding = &input.binding;
            if matches!(
                binding.source,
                ValueSource::PageTable | ValueSource::ImageTensor
            ) {
                continue;
            }
            if binding.indexing == InputIndexing::Scalar {
                self.integers.clear();
                let value = match binding.source {
                    ValueSource::Constant => 0,
                    ValueSource::LiveRows => 0,
                    ValueSource::ImageFeatureSlot | ValueSource::PrefillRow => -1,
                    _ => return Err("zero-live input source does not have scalar indexing".into()),
                };
                self.integers.resize(input.width, value);
                write_integers(&mut self.staging, input, 0, &self.integers)?;
                continue;
            }
            if binding.indexing == InputIndexing::SubmissionRow {
                let elements = config
                    .limits
                    .request_capacity()
                    .checked_mul(input.width)
                    .ok_or("zero-live submission-row input extent overflow")?;
                if elements > input.elements {
                    return Err("zero-live packed values exceed prepared input storage".into());
                }
                if binding.source == ValueSource::CoreParameter {
                    self.core_parameters.clear();
                    self.core_parameters.resize(elements, 0.0);
                    write_floats(&mut self.staging, input, 0, &self.core_parameters)?;
                } else if binding.source != ValueSource::SamplingParameters {
                    self.integers.clear();
                    self.integers.resize(elements, binding.padding);
                    write_raw(
                        &mut self.staging,
                        input,
                        0,
                        self.integers.len(),
                        self.integers.iter().copied(),
                    )?;
                }
            }
        }
        Ok(())
    }

    fn pack_step(&mut self, frame: &InputStep<'_>) -> Result<()> {
        let graph = self.contract.resolve_graph(
            frame.graph_index,
            frame.step,
            "submission has no resolved packing plan",
        )?;
        if graph.kind.is_prefill() && graph.batch >= 2 {
            let mut total_tokens = 0usize;
            for lane in &frame.step.lanes {
                if lane.tokens > graph.packed_prefill_query_limit {
                    return Err("packed prefill lane exceeds per-request token capacity".into());
                }
                let live = frame.scheduler.request(lane.request)?;
                if live.image_slot.is_some() {
                    return Err("packed prefill graph does not support image-conditioned lanes".into());
                }
                let slot = lane.request.slot as usize;
                let admission = frame.admissions[slot]
                    .as_ref()
                    .ok_or("missing packing admission")?;
                let start = usize::try_from(lane.start_position)
                    .map_err(|_| "prompt offset overflow")?;
                let end = start
                    .checked_add(lane.tokens)
                    .ok_or("prompt extent overflow")?;
                if admission
                    .data
                    .spans
                    .iter()
                    .any(|span| span.start < end && span.end > start)
                    || admission
                        .data
                        .vision_token_indices
                        .get(start..end)
                        .is_some_and(|indices| indices.iter().any(|&index| index >= 0))
                {
                    return Err("packed prefill graph does not support image-conditioned lanes".into());
                }
                total_tokens = total_tokens
                    .checked_add(lane.tokens)
                    .ok_or("packed prefill token sum overflow")?;
            }
            if total_tokens > graph.packed_tokens {
                return Err("packed prefill lanes exceed packed token capacity".into());
            }
        }
        self.staging.clear();
        // Only retain cached bytes while this graph treats the same registered
        // buffer as a read-only mask input. Other bindings, graph state writes,
        // and graphs without that input may replace its contents.
        self.unconstrained_masks.retain(|(name, _, _)|
            graph.inputs.iter().any(|input| input.cache_mask && input.binding.buffer == *name));
        let lanes = frame.step.lanes.len();
        if self.lookahead.len() < lanes {
            self.lookahead.resize(lanes, (0, 0));
        }
        let lookahead = &mut self.lookahead[..lanes];
        lookahead.fill((0, 0));
        if let Some(la_input) = graph
            .inputs
            .iter()
            .find(|i| i.binding.source == ValueSource::PromptLookaheadToken)
        {
            let capacity = la_input.elements / la_input.width;
            let prefill_lanes = frame
                .step
                .lanes
                .iter()
                .enumerate()
                .filter(|(row, _)| frame.step.lane_kind(*row).is_prefill())
                .count();
            let mut budget = capacity;
            for (row, lane) in frame.step.lanes.iter().enumerate() {
                if !frame.step.lane_kind(row).is_prefill() || budget == 0 {
                    continue;
                }
                let slot = lane.request.slot as usize;
                let admission = frame.admissions[slot]
                    .as_ref()
                    .ok_or("missing packing admission")?;
                let end = usize::try_from(lane.start_position)
                    .map_err(|_| "prompt offset overflow")?
                    .checked_add(lane.tokens)
                    .ok_or("prompt extent overflow")?;
                let remaining = admission.prompt.len().saturating_sub(end);
                let take = if prefill_lanes == 1 {
                    remaining.min(budget)
                } else {
                    remaining.min(lane.tokens).min(budget)
                };
                lookahead[row] = (end, take);
                budget -= take;
            }
        }
        for input in &graph.inputs {
            let binding = &input.binding;
            if binding.source == ValueSource::PageTable {
                let view = input.page_view.unwrap();
                let offset = frame.config.contract.cache.page_tables[view].page_offset;
                for lane in &frame.step.lanes {
                    let live = frame.scheduler.request(lane.request)?;
                    let count = live.pages().count().saturating_sub(offset).min(input.width);
                    append_pages(
                        &mut self.staging,
                        &mut self.pages[view],
                        &binding.buffer,
                        live,
                        input.width,
                        offset..offset + count,
                    )?;
                }
                continue;
            }
            if binding.source == ValueSource::ImageTensor {
                return Err("vision tensors require an image submission".into());
            }
            if binding.indexing == InputIndexing::Scalar {
                self.integers.clear();
                self.integers.resize(
                    input.width,
                    match binding.source {
                        ValueSource::Constant => 0,
                        ValueSource::LiveRows => frame.step.lanes.len() as i64,
                        ValueSource::ImageFeatureSlot => {
                            if graph.kind.is_prefill() && graph.batch >= 2 {
                                -1
                            } else {
                                match frame.step.lanes.iter().enumerate().find(|(row, _)|
                                    frame.step.lane_kind(*row).is_prefill()) {
                                    Some((_, lane)) => frame.scheduler.request(lane.request)?.image_slot.map_or(-1, |slot| slot as i64),
                                    None => -1,
                                }
                            }
                        }
                        ValueSource::PrefillRow => frame
                            .step
                            .mixed
                            .as_ref()
                            .and_then(|m| m.prefill_row)
                            .map_or(-1, |r| r as i64),
                        _ => return Err("input source does not have scalar indexing".into()),
                    },
                );
                write_integers(&mut self.staging, input, 0, &self.integers)?;
                continue;
            }
            if binding.indexing == InputIndexing::SubmissionRow {
                let elements = frame
                    .config
                    .limits
                    .request_capacity()
                    .checked_mul(input.width)
                    .ok_or("submission-row input extent overflow")?;
                if elements > input.elements {
                    return Err("packed values exceed prepared input storage".into());
                }
                if binding.source == ValueSource::CoreParameter {
                    self.core_parameters.clear();
                    self.core_parameters.resize(elements, 0.);
                } else if binding.source != ValueSource::SamplingParameters {
                    self.integers.clear();
                    self.integers.resize(elements, binding.padding);
                }
            }
            let mut packed_offset: usize = 0;
            let is_lookahead_tokens = binding.source == ValueSource::PromptLookaheadToken;
            for (row, lane) in frame.step.lanes.iter().enumerate() {
                let slot = lane.request.slot as usize;
                let admission = frame.admissions[slot]
                    .as_ref()
                    .ok_or("missing packing admission")?;
                let live = frame.scheduler.request(lane.request)?;
                let lane_kind = frame.step.lane_kind(row);
                let destination = match binding.indexing {
                    InputIndexing::SubmissionRow | InputIndexing::ActiveRow => {
                        row.checked_mul(input.width)
                    }
                    InputIndexing::RequestRow => slot.checked_mul(input.width),
                    InputIndexing::PackedToken => packed_offset.checked_mul(input.width),
                    InputIndexing::Scalar => unreachable!(),
                }
                .ok_or("packed input offset overflow")?;
                let advance = if is_lookahead_tokens {
                    lookahead[row].1
                } else {
                    lane.tokens
                };
                packed_offset = packed_offset
                    .checked_add(advance)
                    .ok_or("packed token offset overflow")?;
                if binding.source == ValueSource::SamplingParameters {
                    let values = admission.sampling.values();
                    write_floats(&mut self.staging, input, destination, &values)?;
                    continue;
                }
                if binding.source == ValueSource::CoreParameter {
                    let value = admission
                        .core_parameters
                        .get(&binding.parameter)
                        .copied()
                        .ok_or("core-parameter admission is incomplete")?;
                    let planned = live
                        .core_parameters()
                        .get(&binding.parameter)
                        .copied()
                        .ok_or("core-parameter admission plan is incomplete")?;
                    if value.to_bits() != planned.to_bits() {
                        return Err(
                            "packed core parameter differs from its prefix-history value".into(),
                        );
                    }
                    if destination
                        .checked_add(1)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed values exceed prepared input storage".into());
                    }
                    if binding.indexing == InputIndexing::SubmissionRow {
                        *self
                            .core_parameters
                            .get_mut(destination)
                            .ok_or("packed values exceed core-parameter staging storage")? = value;
                    } else {
                        write_floats(
                            &mut self.staging,
                            input,
                            destination,
                            std::slice::from_ref(&value),
                        )?;
                    }
                    continue;
                }
                if binding.source == ValueSource::GrammarMask
                    && input.dtype == Dtype::Int32
                    && binding.value_offset == 0
                    && matches!(
                        binding.indexing,
                        InputIndexing::RequestRow | InputIndexing::ActiveRow
                    )
                {
                    // Grammar masks already contain packed i32 bit patterns.
                    // Preserve those bytes without widening and validating every word.
                    let count = admission
                        .grammar
                        .mask()
                        .map_or(input.width, <[i32]>::len);
                    if count == 0 {
                        continue;
                    }
                    if destination
                        .checked_add(count)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed values exceed prepared input storage".into());
                    }
                    if let Some(mask) = admission.grammar.mask() {
                        // A constrained mask may overlap any unconstrained range of this buffer.
                        self.unconstrained_masks.retain(|(name, _, _)| *name != binding.buffer);
                        self.staging.i32(
                            &binding.buffer,
                            destination * 4,
                            mask.iter().copied(),
                        );
                    } else if !input.cache_mask || !self.unconstrained_masks.iter().any(|(name, offset, bytes)| {
                        *name == binding.buffer && *offset == destination * 4 && *bytes == count * 4
                    }) {
                        // Cache only rows whose graph contract preserves the uploaded mask.
                        self.staging.put(
                            &binding.buffer,
                            destination * 4,
                            std::iter::repeat_n(0xff, count * 4),
                        );
                        if input.cache_mask {
                            self.unconstrained_masks.push((binding.buffer.clone(), destination * 4, count * 4));
                        }
                    }
                    continue;
                }
                self.values.clear();
                let values = &mut self.values;
                use ValueSource::*;
                match binding.source {
                    Constant => values.resize(input.width, 0),
                    RequestSlot => values.push(slot as i64),
                    RequestGeneration => values.push(lane.request.generation as i64),
                    QueryLength | SpeculativePrefixLimit => values.push(lane.tokens as i64),
                    PromptLookaheadLength => values.push(lookahead[row].1 as i64),
                    PromptLookaheadToken => {
                        let (end, take) = lookahead[row];
                        if take > 0 {
                            values.extend(
                                admission.prompt[end..end + take]
                                    .iter()
                                    .map(|t| *t as i64),
                            );
                        }
                    }
                    SampleEnabled => values.push(frame.samples[row] as i64),
                    PromptTargetToken => {
                        for position in lane.start_position as usize + 1..=lane.start_position as usize + lane.tokens {
                            let token = admission.prompt.get(position).copied();
                            let image = admission.data.is_image_position(position);
                            values.push(token.filter(|t| !image && (*t as usize) < frame.config.contract.vocabulary)
                                .map_or(-1, |t| t as i64));
                        }
                    }
                    PromptToken | PendingToken | PromptAndPendingToken => {
                        if lane_kind.is_prefill() && binding.source != PendingToken {
                            let start = usize::try_from(lane.start_position)
                                .map_err(|_| "prompt offset overflow")?;
                            let end = start
                                .checked_add(lane.tokens)
                                .ok_or("prompt extent overflow")?;
                            values.extend(
                                admission
                                    .prompt
                                    .get(start..end)
                                    .ok_or("prompt slice exceeds admission")?
                                    .iter()
                                    .map(|t| *t as i64),
                            );
                        } else if !lane_kind.is_prefill() && binding.source != PromptToken {
                            values.push(
                                *live
                                    .tokens()
                                    .get(live.consumed_tokens as usize)
                                    .ok_or("decode has no completed pending token")?
                                    as i64,
                            );
                        }
                    }
                    PromptPosition | ImageFeatureIndex | ImageLeftContext | ImageRightContext => {
                        if !lane_kind.is_prefill() {
                            continue;
                        }
                        let start = usize::try_from(lane.start_position)
                            .map_err(|_| "prompt offset overflow")?;
                        let end = start
                            .checked_add(lane.tokens)
                            .ok_or("prompt extent overflow")?;
                        match binding.source {
                            PromptPosition => values.extend(
                                admission
                                    .data
                                    .positions
                                    .get(start..end)
                                    .ok_or("prompt positions exceed admission")?
                                    .iter()
                                    .flatten(),
                            ),
                            ImageFeatureIndex if graph.kind.is_prefill() && graph.batch >= 2 => {
                                values.resize(lane.tokens, -1);
                            }
                            ImageFeatureIndex => values.extend(
                                admission
                                    .data
                                    .vision_token_indices
                                    .get(start..end)
                                    .ok_or("image indices exceed admission")?
                                    .iter()
                                    .map(|v| {
                                        let index = frame.scheduler.request(lane.request)?.feature_index(*v)?;
                                        if index >= frame.config.contract.vision.features_per_request as i64 {
                                            return Err("image feature index exceeds prepared execution arena".into());
                                        }
                                        Ok(index)
                                    })
                                    .collect::<Result<Vec<_>>>()?,
                            ),
                            ImageLeftContext | ImageRightContext
                                if graph.kind.is_prefill() && graph.batch >= 2 =>
                            {
                                values.resize(lane.tokens, 0);
                            }
                            _ => {
                                values.resize(lane.tokens, 0);
                                for span in admission
                                    .data
                                    .spans
                                    .iter()
                                    .filter(|s| s.start < end && s.end > start)
                                {
                                    if span.start < start || span.end > end {
                                        return Err("prefill splits an atomic image span".into());
                                    }
                                    for position in span.clone() {
                                        values[position - start] =
                                            if binding.source == ImageLeftContext {
                                                position - span.start
                                            } else {
                                                span.end - position - 1
                                            } as i64;
                                    }
                                }
                            }
                        }
                    }
                    LiveStateRows => values.extend((0..input.width).map(|column| {
                        if column < frame.scheduler.execution_rows() {
                            live.state_slot.0 as i64 + column as i64
                        } else {
                            0
                        }
                    })),
                    LiveStateRow => values.push(live.state_slot.0 as i64),
                    PrefixStateRow => values.push(
                        frame
                            .scheduler
                            .snapshot_slot(
                                live.prefix_snapshot()
                                    .ok_or("restore has no prefix state")?,
                            )
                            .0 as i64,
                    ),
                    SnapshotStateRow => values
                        .push(frame.scheduler.snapshot_slot(live.snapshot_destination()).0 as i64),
                    ConsumedTokens => values.push(live.consumed_tokens as i64),
                    SnapshotConsumedTokens => values.push(live.snapshot_consumed() as i64),
                    SamplingSeed => values.push(admission.sampling.seed as i64),
                    SamplingTopK => values.push(admission.sampling.top_k as i64),
                    MaxNewTokens => values.push(admission.max_new_tokens as i64),
                    EosTokenIds => values.extend(
                        frame
                            .config
                            .eos_token_ids
                            .iter()
                            .map(|t| *t as i64)
                            .chain(std::iter::repeat(-1))
                            .take(input.width),
                    ),
                    EosCount => values.push(if admission.ignore_eos {
                        0
                    } else {
                        frame.config.eos_token_ids.len() as i64
                    }),
                    PromptHistogram => {
                        values.resize(input.width, 0);
                        for token in &admission.prompt {
                            if let Some(count) = values.get_mut(*token as usize) {
                                *count += 1;
                            }
                        }
                    }
                    GrammarMask => {
                        if let Some(mask) = admission.grammar.mask() {
                            values.extend(mask.iter().map(|v| *v as i64));
                        } else {
                            values.resize(input.width, -1);
                        }
                    }
                    GrammarEnabled => values.push(i64::from(admission.grammar.is_enabled())),
                    // Legacy copy-draft inputs in existing cores receive inactive sentinels.
                    CopyTokenIds => values.resize(input.width, -1),
                    CopyTokenCount | CopyGeneration | CopyGrammarCount => values.push(0),
                    CopyConsumedTokens => values.push(-1),
                    CopyGrammarMask => {}
                    _ => return Err("input source has incompatible indexing".into()),
                }
                if values.is_empty() {
                    continue;
                }
                if destination
                    .checked_add(values.len())
                    .is_none_or(|end| end > input.elements)
                {
                    return Err("packed values exceed prepared input storage".into());
                }
                if binding.indexing == InputIndexing::SubmissionRow {
                    if values.len() != input.width {
                        return Err("submission row has an invalid value count".into());
                    }
                    let end = destination
                        .checked_add(input.width)
                        .ok_or("submission-row input extent overflow")?;
                    let target = self
                        .integers
                        .get_mut(destination..end)
                        .ok_or("packed values exceed integer staging storage")?;
                    for (to, value) in target.iter_mut().zip(values.iter()) {
                        *to = value
                            .checked_add(binding.value_offset)
                            .ok_or("input value overflow")?;
                    }
                } else {
                    write_integers(&mut self.staging, input, destination, &values)?;
                }
            }
            if binding.indexing == InputIndexing::SubmissionRow {
                if binding.source == ValueSource::CoreParameter {
                    write_floats(&mut self.staging, input, 0, &self.core_parameters)?;
                } else if binding.source != ValueSource::SamplingParameters {
                    write_raw(
                        &mut self.staging,
                        input,
                        0,
                        self.integers.len(),
                        self.integers.iter().copied(),
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn write_floats(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    values: &[f32],
) -> Result<()> {
    if input.dtype != Dtype::Float32 {
        return Err("floating-point source requires a float32 input buffer".into());
    }
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed input byte offset overflow")?;
    staging.put(
        &input.binding.buffer,
        byte_offset,
        values.iter().flat_map(|value| (*value).to_le_bytes()),
    );
    Ok(())
}

fn write_integers(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    values: &[i64],
) -> Result<()> {
    for value in values {
        let value = value
            .checked_add(input.binding.value_offset)
            .ok_or("input value overflow")?;
        if input.dtype == Dtype::Int32 && i32::try_from(value).is_err() {
            return Err("input value exceeds int32".into());
        }
    }
    write_raw(
        staging,
        input,
        offset,
        values.len(),
        values.iter().map(|v| v + input.binding.value_offset),
    )
}

fn write_raw(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    count: usize,
    values: impl Iterator<Item = i64> + Clone,
) -> Result<()> {
    if offset
        .checked_add(count)
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed input byte offset overflow")?;
    match input.dtype {
        Dtype::Int64 => staging.i64(&input.binding.buffer, byte_offset, values),
        Dtype::Int32 => {
            if values.clone().any(|value| i32::try_from(value).is_err()) {
                return Err("input value exceeds int32".into());
            }
            staging.i32(&input.binding.buffer, byte_offset, values.map(|v| v as i32));
        }
        _ => return Err("integer source requires an integer input buffer".into()),
    }
    Ok(())
}
