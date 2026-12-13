/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Resolve prepared value bindings once and pack bounded host uploads for each submission.

use std::collections::BTreeMap;

use crate::{
    Result,
    execution::{
        Dtype, ExecutionManifest, GraphKind, OwnedUpload, PackedGrammarLayout, SpeculativeRole,
        Upload,
    },
    model::{
        Admission, InputStep, ModelConfig,
        contract::*,
        inputs::{UploadBatch, append_pages, validate_step_samples},
    },
    scheduler::{RequestScheduler, ScheduledStep},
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
    cache_state_rows: bool,
}

struct BoundGraph {
    drafts: usize,
    semantics: GraphContract,
    inputs: Vec<BoundInput>,
    kind: GraphKind,
    role: Option<SpeculativeRole>,
    binds_packed_grammar_mask: bool,
    binds_logprob_requested: bool,
    binds_logprob_counts: bool,
    binds_logprob_token_ids: bool,
    neutralizes_slot_grammar: bool,
    batch: usize,
    tokens: usize,
    packed_tokens: usize,
    packed_prefill_query_limit: usize,
    prefill: usize,
}

impl BoundGraph {
    fn matches_step(&self, step: &crate::scheduler::ScheduledStep, explicit: bool) -> bool {
        if self.role == Some(SpeculativeRole::SplitProposal) {
            return explicit
                && self.kind == step.kind
                && self.drafts == step.draft_tokens
                && self.batch == step.batch_capacity
                && self.tokens == step.token_capacity
                && self.prefill == step.prefill_capacity()
                && step.packed_token_capacity >= self.batch;
        }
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
    packed_grammar: Option<PackedGrammarLayout>,
}

impl BoundContract {
    fn resolve_graph_with_index(
        &self,
        graph_index: Option<usize>,
        step: &crate::scheduler::ScheduledStep,
        missing: &str,
    ) -> Result<(usize, &BoundGraph)> {
        if let Some(index) = graph_index {
            let graph = self.graphs.get(index).ok_or("graph index out of range")?;
            if !graph.matches_step(step, true) {
                return Err(format!(
                    "graph index {index} ({}) does not match submitted step geometry",
                    graph.semantics.graph
                )
                .into());
            }
            return Ok((index, graph));
        }
        let mut matches = self
            .graphs
            .iter()
            .enumerate()
            .filter(|(_, g)| g.matches_step(step, false));
        let found = matches.next().ok_or(missing)?;
        if matches.next().is_some() {
            return Err("ambiguous equal-shape graph contract requires explicit graph_index".into());
        }
        Ok(found)
    }

    fn resolve_graph(
        &self,
        graph_index: Option<usize>,
        step: &crate::scheduler::ScheduledStep,
        missing: &str,
    ) -> Result<&BoundGraph> {
        self.resolve_graph_with_index(graph_index, step, missing)
            .map(|(_, graph)| graph)
    }
}

/// Per-position vocabulary bitmask words for one active submission row of a split
/// verification graph that binds `packed_grammar_mask`.
#[derive(Clone, Copy, Debug)]
pub struct PackedGrammarRow<'a> {
    pub row: usize,
    pub mask: &'a [i32],
}

/// Host shadow of one physical submission row in device `packed_grammar_mask`.
#[derive(Clone, Debug, Default)]
enum PackedGrammarResident {
    #[default]
    Unknown,
    AllOnes,
    /// `bits.len() == row_words`; words in `bits[tail_ones_from..row_words]` are guaranteed
    /// neutral all-ones (`-1i32`) both in `bits` and on device.
    Words {
        bits: Vec<i32>,
        tail_ones_from: usize,
    },
}

#[inline]
fn non_ones_word_span(words: &[i32]) -> Option<(usize, usize)> {
    let lo = words.iter().position(|&w| w != -1)?;
    let hi = words[lo..].iter().rposition(|&w| w != -1)? + lo + 1;
    Some((lo, hi))
}

#[inline]
fn recycle_packed_grammar_vec(
    free_vecs: &mut Vec<Vec<i32>>,
    mut bits: Vec<i32>,
    tail_ones_from: usize,
) {
    let clear_end = tail_ones_from.min(bits.len());
    bits[..clear_end].fill(-1);
    free_vecs.push(bits);
}

#[inline]
fn take_all_ones_packed_grammar_vec(free_vecs: &mut Vec<Vec<i32>>, row_words: usize) -> Vec<i32> {
    if let Some(mut bits) = free_vecs.pop() {
        if bits.len() == row_words {
            return bits;
        }
        bits.resize(row_words, -1);
        bits.fill(-1);
        return bits;
    }
    vec![-1i32; row_words]
}

/// Per-buffer index of disjoint cached unconstrained grammar-mask byte spans `[offset, offset+len)`,
/// providing O(log N) lookup and overlap eviction without O(N^2) per-lane string scans.
#[derive(Default)]
struct UnconstrainedMaskCache {
    buffers: Vec<(String, BTreeMap<usize, usize>)>,
}

impl UnconstrainedMaskCache {
    #[inline]
    fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.buffers.clear();
    }

    #[inline]
    fn retain_buffers(&mut self, mut keep: impl FnMut(&str) -> bool) {
        self.buffers.retain(|(name, _)| keep(name.as_str()));
    }

    #[inline]
    fn spans(&self, buffer: &str) -> Option<&BTreeMap<usize, usize>> {
        self.buffers
            .iter()
            .find(|(name, _)| name == buffer)
            .map(|(_, spans)| spans)
    }

    #[inline]
    fn spans_mut(&mut self, buffer: &str) -> Option<&mut BTreeMap<usize, usize>> {
        self.buffers
            .iter_mut()
            .find(|(name, _)| name == buffer)
            .map(|(_, spans)| spans)
    }

    #[inline]
    fn contains_exact(&self, buffer: &str, offset: usize, bytes: usize) -> bool {
        self.spans(buffer)
            .and_then(|spans| spans.get(&offset))
            .is_some_and(|&cached_bytes| cached_bytes == bytes)
    }

    /// Removes every cached span `[off, off + len)` in `buffer` overlapping `[write_offset, write_end)`.
    /// Because stored spans within each buffer are maintained pairwise disjoint, at most one span
    /// starting before `write_offset` can overlap it.
    fn evict_overlapping(&mut self, buffer: &str, write_offset: usize, write_end: usize) {
        let Some(spans) = self.spans_mut(buffer) else {
            return;
        };
        if let Some((&prev_off, &prev_len)) = spans.range(..write_offset).next_back()
            && prev_off.saturating_add(prev_len) > write_offset
        {
            spans.remove(&prev_off);
        }
        let mut small = [0usize; 8];
        let mut count = 0usize;
        let mut overflow = Vec::new();
        for (&off, _) in spans.range(write_offset..write_end) {
            if count < small.len() {
                small[count] = off;
                count += 1;
            } else {
                overflow.push(off);
            }
        }
        for &off in &small[..count] {
            spans.remove(&off);
        }
        for off in overflow {
            spans.remove(&off);
        }
    }

    /// Records an unconstrained span `[offset, offset + bytes)` after evicting any overlapping span
    /// so the disjointness invariant always holds.
    fn insert(&mut self, buffer: &str, offset: usize, bytes: usize) {
        let end = offset.saturating_add(bytes);
        if self.spans(buffer).is_some() {
            self.evict_overlapping(buffer, offset, end);
            self.spans_mut(buffer).unwrap().insert(offset, bytes);
        } else {
            let mut spans = BTreeMap::new();
            spans.insert(offset, bytes);
            self.buffers.push((buffer.to_owned(), spans));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedStateRow {
    state_slot: u32,
    execution_rows: usize,
    width: usize,
    value_offset: i64,
    dtype: Dtype,
}

struct StateRowBuffer {
    name: String,
    width: usize,
    dtype: Dtype,
    rows: Vec<Option<CachedStateRow>>,
}

/// Per-buffer resident device shadow for read-only `LiveStateRows` (`RequestRow`) bindings,
/// keyed by physical request slot so steady-state decode/speculative waves skip re-uploading
/// unchanged `request_state_rows` rows on every launch.
///
/// Each buffer entry records its `(width, dtype)` row stride so switching to a graph that binds
/// the same buffer name with a different row stride invalidates all cached rows for that buffer.
#[derive(Default)]
struct StateRowCache {
    buffers: Vec<StateRowBuffer>,
}

impl StateRowCache {
    #[inline]
    fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    #[inline]
    fn clear(&mut self) {
        self.buffers.clear();
    }

    #[inline]
    fn retain_buffers(&mut self, mut keep: impl FnMut(&str, usize, Dtype) -> bool) {
        self.buffers
            .retain(|entry| keep(entry.name.as_str(), entry.width, entry.dtype));
    }

    #[inline]
    fn matches(&self, buffer: &str, slot: usize, expected: CachedStateRow) -> bool {
        self.buffers
            .iter()
            .find(|entry| {
                entry.name == buffer
                    && entry.width == expected.width
                    && entry.dtype == expected.dtype
            })
            .and_then(|entry| entry.rows.get(slot))
            .is_some_and(|&cached| cached == Some(expected))
    }

    fn record(&mut self, buffer: &str, slot: usize, capacity: usize, entry: CachedStateRow) {
        let rows = if let Some(buf) = self.buffers.iter_mut().find(|buf| buf.name == buffer) {
            if buf.width != entry.width || buf.dtype != entry.dtype {
                buf.width = entry.width;
                buf.dtype = entry.dtype;
                buf.rows.fill(None);
            }
            &mut buf.rows
        } else {
            self.buffers.push(StateRowBuffer {
                name: buffer.to_owned(),
                width: entry.width,
                dtype: entry.dtype,
                rows: vec![None; capacity.max(slot + 1)],
            });
            &mut self.buffers.last_mut().unwrap().rows
        };
        if slot >= rows.len() {
            rows.resize(slot + 1, None);
        }
        rows[slot] = Some(entry);
    }
}

pub struct Inputs {
    contract: BoundContract,
    staging: UploadBatch,
    pages: Vec<Vec<(u64, usize)>>,
    lookahead: Vec<(usize, usize)>,
    samples: Vec<i32>,
    /// Grammar-mask byte ranges per buffer that already hold an unconstrained mask.
    unconstrained_masks: UnconstrainedMaskCache,
    /// Resident device shadow per buffer and physical slot for read-only `LiveStateRows`.
    resident_state_rows: StateRowCache,
    /// Last graph index whose cache-retention filter was already applied.
    last_retained_graph: Option<usize>,
    /// Resident device shadow per submission row of `packed_grammar_mask` for span diffing
    /// and neutral all-ones (`0xff`) elision.
    packed_grammar_resident: Vec<PackedGrammarResident>,
    /// Recycled all-ones (`-1i32`) row shadow buffers to avoid repeated per-round allocations.
    packed_grammar_free_vecs: Vec<Vec<i32>>,
    packed_grammar_written: Vec<bool>,
    /// Cached static zero-live uploads per graph index, keyed by request capacity.
    zero_live_templates: Vec<Option<(usize, Vec<OwnedUpload>)>>,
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
                        let read_only_in_graph = !semantics.state.iter().any(|state| {
                            state.view.buffer == binding.buffer
                                && state.access != StateAccessKind::Read
                        });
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
                                && read_only_in_graph,
                            cache_state_rows: binding.source == LiveStateRows
                                && binding.indexing == RequestRow
                                && read_only_in_graph,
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
                let role = manifest.speculative_role(graph);
                let binds_packed_grammar_mask = graph.binds_packed_grammar_mask();
                let mut binds_logprob_requested = false;
                let mut binds_logprob_counts = false;
                let mut binds_logprob_token_ids = false;
                for binding in &graph.input_bindings {
                    match binding.buffer_name.as_str() {
                        "logprob_requested" => binds_logprob_requested = true,
                        "logprob_token_id_counts" => binds_logprob_counts = true,
                        "logprob_token_ids" => binds_logprob_token_ids = true,
                        _ => {}
                    }
                }
                let neutralizes_slot_grammar = match role {
                    Some(SpeculativeRole::SplitVerify) => binds_packed_grammar_mask,
                    Some(SpeculativeRole::SplitProposal) => manifest.graphs.iter().any(|candidate| {
                        manifest.speculative_role(candidate) == Some(SpeculativeRole::SplitVerify)
                            && candidate.is_narrow() == graph.is_narrow()
                            && candidate.sampling_mode == graph.sampling_mode
                            && candidate.batch_capacity == graph.batch_capacity
                            && candidate.token_capacity == graph.token_capacity
                            && candidate.draft_tokens == graph.draft_tokens
                            && candidate.binds_packed_grammar_mask()
                    }),
                    _ => false,
                };
                Ok(BoundGraph {
                    semantics: semantics.clone(),
                    inputs,
                    kind: graph.kind,
                    role,
                    binds_packed_grammar_mask,
                    binds_logprob_requested,
                    binds_logprob_counts,
                    binds_logprob_token_ids,
                    neutralizes_slot_grammar,
                    drafts: graph.draft_tokens,
                    batch: graph.batch_capacity,
                    tokens: graph.token_capacity,
                    packed_tokens: graph.packed_token_capacity,
                    packed_prefill_query_limit,
                    prefill: graph.prefill_capacity,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let packed_grammar = manifest
            .packed_grammar_layout()
            .filter(|_| graphs.iter().any(|graph| graph.binds_packed_grammar_mask));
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
        let graph_count = graphs.len();
        let request_capacity = config.limits.request_capacity().max(manifest.request_capacity());
        let packed_grammar_capacity = packed_grammar.map_or(0, |layout| layout.batch_capacity);
        Ok(Self {
            contract: BoundContract {
                graphs,
                packed_grammar,
            },
            staging: UploadBatch::default(),
            pages: vec![
                vec![(0, 0); request_capacity];
                config.contract.cache.page_tables.len()
            ],
            lookahead: vec![(0, 0); request_capacity],
            samples: Vec::with_capacity(request_capacity),
            unconstrained_masks: UnconstrainedMaskCache::default(),
            resident_state_rows: StateRowCache::default(),
            last_retained_graph: None,
            packed_grammar_resident: vec![PackedGrammarResident::Unknown; packed_grammar_capacity],
            packed_grammar_free_vecs: Vec::new(),
            packed_grammar_written: vec![false; packed_grammar_capacity],
            zero_live_templates: (0..graph_count).map(|_| None).collect(),
            integers: Vec::with_capacity(maximum),
            core_parameters: Vec::with_capacity(core_parameter_capacity),
            values: Vec::with_capacity(maximum),
        })
    }

    pub fn uploads(&self) -> Vec<Upload<'_>> {
        self.staging.uploads()
    }

    #[cfg(any(feature = "server", test))]
    pub(crate) fn graph_logprob_bindings(&self, graph_index: usize) -> (bool, bool, bool) {
        self.contract.graphs.get(graph_index).map_or(
            (false, false, false),
            |graph| {
                (
                    graph.binds_logprob_requested,
                    graph.binds_logprob_counts,
                    graph.binds_logprob_token_ids,
                )
            },
        )
    }

    fn reset_packed_grammar_resident(&mut self) {
        for slot in &mut self.packed_grammar_resident {
            if let PackedGrammarResident::Words {
                bits,
                tail_ones_from,
            } = std::mem::take(slot)
            {
                recycle_packed_grammar_vec(&mut self.packed_grammar_free_vecs, bits, tail_ones_from);
            }
        }
    }

    /// Invalidates host-side cached device input rows (`sampling_grammar_mask`,
    /// `packed_grammar_mask`, and read-only `LiveStateRows`) so the next pack
    /// re-uploads every active and neutral row.
    pub fn invalidate_mask_caches(&mut self) {
        self.unconstrained_masks.clear();
        self.resident_state_rows.clear();
        self.last_retained_graph = None;
        self.reset_packed_grammar_resident();
    }

    #[inline]
    fn retain_caches_for_graph(&mut self, graph_index: usize) {
        let graph = &self.contract.graphs[graph_index];
        // Fast path: skipping retention when repeating the same `graph_index` relies on
        // the invariant that cache inserts only occur for buffers read by the currently
        // packed graph with `input.cache_mask` / `input.cache_state_rows` enabled.
        if self.last_retained_graph == Some(graph_index) {
            debug_assert!(
                self.unconstrained_masks.buffers.iter().all(|(name, _)| {
                    graph
                        .inputs
                        .iter()
                        .any(|input| input.cache_mask && input.binding.buffer == *name)
                }),
                "cached unconstrained mask buffer is not retained by repeated graph {graph_index}"
            );
            debug_assert!(
                self.resident_state_rows.buffers.iter().all(|entry| {
                    graph.inputs.iter().any(|input| {
                        input.cache_state_rows
                            && input.binding.buffer == entry.name
                            && input.width == entry.width
                            && input.dtype == entry.dtype
                    })
                }),
                "cached resident state-row buffer is not retained by repeated graph {graph_index}"
            );
            return;
        }
        // Only retain cached bytes while this graph treats the same registered
        // buffer as a read-only mask/state input. Other bindings, graph state writes,
        // and graphs without that input may replace its contents.
        if !self.unconstrained_masks.is_empty() {
            self.unconstrained_masks.retain_buffers(|name| {
                graph
                    .inputs
                    .iter()
                    .any(|input| input.cache_mask && input.binding.buffer == name)
            });
        }
        if !self.resident_state_rows.is_empty() {
            self.resident_state_rows
                .retain_buffers(|name, width, dtype| {
                    graph.inputs.iter().any(|input| {
                        input.cache_state_rows
                            && input.binding.buffer == name
                            && input.width == width
                            && input.dtype == dtype
                    })
                });
        }
        self.last_retained_graph = Some(graph_index);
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
            .filter(|(_, g)| g.matches_step(step, false));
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
        let (graph_index, _) = self
            .contract
            .graphs
            .iter()
            .enumerate()
            .find(|(_, g)| g.kind == GraphKind::Vision && g.tokens == step.token_capacity)
            .ok_or("vision submission lacks a prepared packing plan")?;
        let validated = crate::frontend::images::packing::validate(
            config,
            handle,
            images,
            image,
            destination_feature_offset,
        )?;
        self.staging.clear();
        self.retain_caches_for_graph(graph_index);
        let graph = &self.contract.graphs[graph_index];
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
                    validated.write_tensor(
                        &input.binding.tensor,
                        &input.binding.buffer,
                        input.elements * input.dtype.size(),
                        &mut self.staging,
                    )?;
                }
                _ => return Err("invalid image graph value source".into()),
            }
        }
        Ok(())
    }

    pub fn pack(&mut self, frame: &InputStep<'_>) -> Result<()> {
        let result = self.pack_step_inner(
            frame.config,
            frame.scheduler,
            frame.step,
            frame.admissions,
            Some(&frame.samples),
            frame.graph_index,
            &[],
            true,
        );
        if result.is_err() {
            // A failed pack has not uploaded any of the staged mask bytes.
            self.invalidate_mask_caches();
        }
        result
    }

    pub fn pack_for_graph_with_packed_grammar(
        &mut self,
        graph_index: usize,
        frame: &InputStep<'_>,
        packed_grammar_rows: &[PackedGrammarRow<'_>],
    ) -> Result<()> {
        let result = self.pack_step_inner(
            frame.config,
            frame.scheduler,
            frame.step,
            frame.admissions,
            Some(&frame.samples),
            Some(graph_index),
            packed_grammar_rows,
            true,
        );
        if result.is_err() {
            self.invalidate_mask_caches();
        }
        result
    }

    pub(crate) fn pack_validated_step(
        &mut self,
        config: &ModelConfig,
        scheduler: &RequestScheduler,
        step: &ScheduledStep,
        admissions: &[Option<Admission>],
        graph_index: Option<usize>,
        packed_grammar_rows: &[PackedGrammarRow<'_>],
    ) -> Result<()> {
        validate_step_samples(config, scheduler, step, admissions, &mut self.samples)?;
        let result = self.pack_step_inner(
            config,
            scheduler,
            step,
            admissions,
            None,
            graph_index,
            packed_grammar_rows,
            true,
        );
        if result.is_err() {
            self.invalidate_mask_caches();
        }
        result
    }

    /// Pack inputs for `graph_index` with active-prefix packed grammar rows whose omitted
    /// trailing positions `mask.len()..width*mask_words` are implicitly neutral (`-1i32`).
    #[cfg(any(feature = "server", test))]
    pub(crate) fn pack_validated_step_active_grammar(
        &mut self,
        config: &ModelConfig,
        scheduler: &RequestScheduler,
        step: &ScheduledStep,
        admissions: &[Option<Admission>],
        graph_index: usize,
        packed_grammar_rows: &[PackedGrammarRow<'_>],
    ) -> Result<()> {
        validate_step_samples(config, scheduler, step, admissions, &mut self.samples)?;
        let result = self.pack_step_inner(
            config,
            scheduler,
            step,
            admissions,
            None,
            Some(graph_index),
            packed_grammar_rows,
            false,
        );
        if result.is_err() {
            self.invalidate_mask_caches();
        }
        result
    }

    /// Stage zero-live inputs (`live_rows = 0`, contract padding on submission-row
    /// buffers, and neutral all-ones on any uncached `packed_grammar_mask` rows) so an
    /// idle DP-EP rank can participate safely in a cross-rank collective graph launch
    /// without mutating any active request state.
    pub fn pack_zero_live(&mut self, graph_index: usize, config: &ModelConfig) -> Result<()> {
        let result = self.pack_zero_live_inner(graph_index, config);
        if result.is_err() {
            self.invalidate_mask_caches();
        }
        result
    }

    fn pack_zero_live_inner(&mut self, graph_index: usize, config: &ModelConfig) -> Result<()> {
        {
            let graph = self
                .contract
                .graphs
                .get(graph_index)
                .ok_or("zero-live graph index out of range")?;
            if graph.kind == GraphKind::ScoredPrefill {
                return Err("zero-live staging does not support scored prefill graphs".into());
            }
        }
        self.staging.clear();
        self.retain_caches_for_graph(graph_index);
        let graph = &self.contract.graphs[graph_index];
        let request_capacity = config.limits.request_capacity();
        if let Some((cached_capacity, template)) = self.zero_live_templates[graph_index].as_ref()
            && *cached_capacity == request_capacity
        {
            self.staging.put_owned_slice(template);
        } else {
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
                        _ => {
                            return Err(
                                "zero-live input source does not have scalar indexing".into(),
                            );
                        }
                    };
                    self.integers.resize(input.width, value);
                    write_integers(&mut self.staging, input, 0, &self.integers)?;
                    continue;
                }
                if binding.indexing == InputIndexing::SubmissionRow {
                    let elements = request_capacity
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
                        write_integers_offset(&mut self.staging, input, 0, &self.integers, 0)?;
                    }
                }
            }
            self.zero_live_templates[graph_index] =
                Some((request_capacity, self.staging.snapshot_owned()));
        }
        if graph.binds_packed_grammar_mask {
            let layout = self
                .contract
                .packed_grammar
                .ok_or("packed_grammar_mask binding lacks a validated layout")?;
            let row_words = layout
                .width
                .checked_mul(layout.mask_words)
                .ok_or("packed grammar mask row extent overflow")?;
            let row_bytes = row_words
                .checked_mul(size_of::<i32>())
                .ok_or("packed grammar mask byte extent overflow")?;
            for row in 0..graph.batch.min(layout.batch_capacity) {
                neutralize_packed_grammar_row(
                    &mut self.staging,
                    &mut self.packed_grammar_resident[row],
                    &mut self.packed_grammar_free_vecs,
                    row * row_bytes,
                    row_bytes,
                );
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn pack_step_inner(
        &mut self,
        config: &ModelConfig,
        scheduler: &RequestScheduler,
        step: &ScheduledStep,
        admissions: &[Option<Admission>],
        external_samples: Option<&[i32]>,
        graph_index: Option<usize>,
        packed_grammar_rows: &[PackedGrammarRow<'_>],
        require_full_row: bool,
    ) -> Result<()> {
        let (resolved_graph_index, _) = self.contract.resolve_graph_with_index(
            graph_index,
            step,
            "submission has no resolved packing plan",
        )?;
        {
            let graph = &self.contract.graphs[resolved_graph_index];
            if graph.kind.is_prefill() && graph.batch >= 2 {
                let mut total_tokens = 0usize;
                for lane in &step.lanes {
                    if lane.tokens > graph.packed_prefill_query_limit {
                        return Err("packed prefill lane exceeds per-request token capacity".into());
                    }
                    let live = scheduler.request(lane.request)?;
                    if live.image_slot.is_some() {
                        return Err(
                            "packed prefill graph does not support image-conditioned lanes".into(),
                        );
                    }
                    let slot = lane.request.slot as usize;
                    let admission = admissions[slot]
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
                        return Err(
                            "packed prefill graph does not support image-conditioned lanes".into(),
                        );
                    }
                    total_tokens = total_tokens
                        .checked_add(lane.tokens)
                        .ok_or("packed prefill token sum overflow")?;
                }
                if total_tokens > graph.packed_tokens {
                    return Err("packed prefill lanes exceed packed token capacity".into());
                }
            }
        }
        self.staging.clear();
        self.retain_caches_for_graph(resolved_graph_index);
        let graph = &self.contract.graphs[resolved_graph_index];
        let neutralize_slot_grammar = graph.neutralizes_slot_grammar;
        let lanes = step.lanes.len();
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
            let prefill_lanes = step
                .lanes
                .iter()
                .enumerate()
                .filter(|(row, _)| step.lane_kind(*row).is_prefill())
                .count();
            let mut budget = capacity;
            for (row, lane) in step.lanes.iter().enumerate() {
                if !step.lane_kind(row).is_prefill() || budget == 0 {
                    continue;
                }
                let slot = lane.request.slot as usize;
                let admission = admissions[slot]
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
                let offset = config.contract.cache.page_tables[view].page_offset;
                for lane in &step.lanes {
                    let live = scheduler.request(lane.request)?;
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
                        ValueSource::LiveRows => step.lanes.len() as i64,
                        ValueSource::ImageFeatureSlot => {
                            if graph.kind.is_prefill() && graph.batch >= 2 {
                                -1
                            } else {
                                match step.lanes.iter().enumerate().find(|(row, _)|
                                    step.lane_kind(*row).is_prefill()) {
                                    Some((_, lane)) => scheduler.request(lane.request)?.image_slot.map_or(-1, |slot| slot as i64),
                                    None => -1,
                                }
                            }
                        }
                        ValueSource::PrefillRow => step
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
                let elements = config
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
            // Fast path for contiguous `ActiveRow` `SamplingParameters` (`input.width == 6`):
            // batch all lanes into `self.core_parameters` and emit one upload instead of `lanes` slot writes.
            if binding.indexing == InputIndexing::ActiveRow
                && binding.source == ValueSource::SamplingParameters
                && input.width == 6
                && lanes * input.width * size_of::<f32>() <= 256 * 1024
            {
                if lanes == 0 {
                    continue;
                }
                self.core_parameters.clear();
                self.core_parameters.reserve(lanes * input.width);
                for lane in &step.lanes {
                    let slot = lane.request.slot as usize;
                    let admission = admissions[slot]
                        .as_ref()
                        .ok_or("missing packing admission")?;
                    let _ = scheduler.request(lane.request)?;
                    let values = admission.sampling.values();
                    debug_assert_eq!(values.len(), input.width);
                    self.core_parameters.extend_from_slice(&values);
                }
                write_floats(&mut self.staging, input, 0, &self.core_parameters)?;
                continue;
            }
            // Fast path for dense scalar (`width == 1`) `ActiveRow` / `SubmissionRow` integer
            // bindings: evaluate all lanes directly into `self.integers` with zero `self.values`
            // bounce and a single `write_integers` staging call per binding.
            if input.width == 1
                && matches!(
                    binding.indexing,
                    InputIndexing::ActiveRow | InputIndexing::SubmissionRow
                )
                && (binding.indexing == InputIndexing::SubmissionRow
                    || lanes * input.dtype.size() <= 256 * 1024)
                && let Some(dense_source) =
                    DenseScalarSource::from_binding(binding.source, graph.kind)
            {
                let samples = external_samples.unwrap_or(&self.samples);
                if binding.indexing == InputIndexing::ActiveRow {
                    if lanes == 0 {
                        continue;
                    }
                    self.integers.clear();
                    self.integers.reserve(lanes);
                    for (row, lane) in step.lanes.iter().enumerate() {
                        let slot = lane.request.slot as usize;
                        let admission = admissions[slot]
                            .as_ref()
                            .ok_or("missing packing admission")?;
                        let live = scheduler.request(lane.request)?;
                        let value = dense_source.eval(
                            config,
                            scheduler,
                            lane,
                            row,
                            slot,
                            admission,
                            live,
                            lookahead,
                            samples,
                        )?;
                        self.integers.push(value);
                    }
                    write_integers(&mut self.staging, input, 0, &self.integers)?;
                } else {
                    for (row, lane) in step.lanes.iter().enumerate() {
                        let slot = lane.request.slot as usize;
                        let admission = admissions[slot]
                            .as_ref()
                            .ok_or("missing packing admission")?;
                        let live = scheduler.request(lane.request)?;
                        let value = dense_source.eval(
                            config,
                            scheduler,
                            lane,
                            row,
                            slot,
                            admission,
                            live,
                            lookahead,
                            samples,
                        )?;
                        let shifted = value
                            .checked_add(binding.value_offset)
                            .ok_or("input value overflow")?;
                        *self
                            .integers
                            .get_mut(row)
                            .ok_or("packed values exceed integer staging storage")? = shifted;
                    }
                    write_integers_offset(&mut self.staging, input, 0, &self.integers, 0)?;
                }
                continue;
            }
            let mut packed_offset: usize = 0;
            let is_lookahead_tokens = binding.source == ValueSource::PromptLookaheadToken;
            for (row, lane) in step.lanes.iter().enumerate() {
                let slot = lane.request.slot as usize;
                let admission = admissions[slot]
                    .as_ref()
                    .ok_or("missing packing admission")?;
                let live = scheduler.request(lane.request)?;
                let lane_kind = step.lane_kind(row);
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
                    // Split packed-grammar rounds neutralize the 2D slot mask so phase-1
                    // proposals remain unconstrained and phase-2 target scores apply the
                    // exact per-position `packed_grammar_mask` plane without intersecting
                    // position 0 onto positions 1..W.
                    let mask = if neutralize_slot_grammar {
                        None
                    } else {
                        admission.grammar.mask()
                    };
                    let count = mask.map_or(input.width, <[i32]>::len);
                    if count == 0 {
                        continue;
                    }
                    if destination
                        .checked_add(count)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed values exceed prepared input storage".into());
                    }
                    let write_offset = destination * size_of::<i32>();
                    let write_bytes = count * size_of::<i32>();
                    let write_end = write_offset + write_bytes;
                    if let Some(mask) = mask {
                        // Evict only cached unconstrained spans overlapping this written range.
                        self.unconstrained_masks.evict_overlapping(
                            &binding.buffer,
                            write_offset,
                            write_end,
                        );
                        self.staging
                            .put_i32_slice(&binding.buffer, write_offset, mask);
                    } else if !input.cache_mask
                        || !self.unconstrained_masks.contains_exact(
                            &binding.buffer,
                            write_offset,
                            write_bytes,
                        )
                    {
                        // Cache only rows whose graph contract preserves the uploaded mask.
                        self.staging
                            .put_fill(&binding.buffer, write_offset, 0xff, write_bytes);
                        if input.cache_mask {
                            self.unconstrained_masks.insert(
                                &binding.buffer,
                                write_offset,
                                write_bytes,
                            );
                        }
                    }
                    continue;
                }
                if binding.source == ValueSource::PromptHistogram
                    && input.dtype == Dtype::Int32
                    && binding.value_offset == 0
                    && binding.indexing != InputIndexing::SubmissionRow
                {
                    if input.width == 0 {
                        continue;
                    }
                    if destination
                        .checked_add(input.width)
                        .is_none_or(|end| end > input.elements)
                    {
                        return Err("packed values exceed prepared input storage".into());
                    }
                    let byte_offset = destination
                        .checked_mul(size_of::<i32>())
                        .ok_or("packed input byte offset overflow")?;
                    let byte_len = input
                        .width
                        .checked_mul(size_of::<i32>())
                        .ok_or("packed input byte extent overflow")?;
                    let out = self
                        .staging
                        .put_zeroed_mut(&binding.buffer, byte_offset, byte_len);
                    let (chunks, _) = out.as_chunks_mut::<4>();
                    for &token in &admission.prompt {
                        let idx = token as usize;
                        if let Some(slot_bytes) = chunks.get_mut(idx) {
                            let cur = i32::from_le_bytes(*slot_bytes);
                            let next = cur.checked_add(1).ok_or("input value exceeds int32")?;
                            *slot_bytes = next.to_le_bytes();
                        }
                    }
                    continue;
                }
                if binding.source == ValueSource::LiveStateRows
                    && binding.indexing == InputIndexing::RequestRow
                {
                    let execution_rows = scheduler.execution_rows();
                    let cache_entry = CachedStateRow {
                        state_slot: live.state_slot.0,
                        execution_rows,
                        width: input.width,
                        value_offset: binding.value_offset,
                        dtype: input.dtype,
                    };
                    if input.cache_state_rows
                        && self
                            .resident_state_rows
                            .matches(&binding.buffer, slot, cache_entry)
                    {
                        continue;
                    }
                    if input.width > 0 {
                        if destination
                            .checked_add(input.width)
                            .is_none_or(|end| end > input.elements)
                        {
                            return Err("packed values exceed prepared input storage".into());
                        }
                        self.values.clear();
                        self.values.extend((0..input.width).map(|column| {
                            if column < execution_rows {
                                live.state_slot.0 as i64 + column as i64
                            } else {
                                0
                            }
                        }));
                        write_integers(&mut self.staging, input, destination, &self.values)?;
                    }
                    if input.cache_state_rows {
                        self.resident_state_rows.record(
                            &binding.buffer,
                            slot,
                            config.limits.request_capacity(),
                            cache_entry,
                        );
                    }
                    continue;
                }
                if binding.source == ValueSource::PromptPosition
                    && binding.indexing != InputIndexing::SubmissionRow
                {
                    if lane_kind.is_prefill() {
                        let start = usize::try_from(lane.start_position)
                            .map_err(|_| "prompt offset overflow")?;
                        let end = start
                            .checked_add(lane.tokens)
                            .ok_or("prompt extent overflow")?;
                        let slice = admission
                            .data
                            .positions
                            .get(start..end)
                            .ok_or("prompt positions exceed admission")?;
                        let flat = slice.as_flattened();
                        if !flat.is_empty() {
                            write_integers(&mut self.staging, input, destination, flat)?;
                        }
                    }
                    continue;
                }
                if binding.indexing != InputIndexing::SubmissionRow
                    && binding.value_offset == 0
                    && matches!(input.dtype, Dtype::Int32 | Dtype::Int64)
                {
                    match binding.source {
                        ValueSource::PromptLookaheadToken => {
                            let (end, take) = lookahead[row];
                            if take > 0 {
                                if destination
                                    .checked_add(take)
                                    .is_none_or(|limit| limit > input.elements)
                                {
                                    return Err("packed values exceed prepared input storage".into());
                                }
                                let byte_offset = destination
                                    .checked_mul(input.dtype.size())
                                    .ok_or("packed input byte offset overflow")?;
                                let slice = &admission.prompt[end..end + take];
                                match input.dtype {
                                    Dtype::Int32 => self.staging.try_put_u32_as_i32(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    )?,
                                    Dtype::Int64 => self.staging.put_u32_as_i64(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                            continue;
                        }
                        ValueSource::PromptToken | ValueSource::PromptAndPendingToken
                            if lane_kind.is_prefill() =>
                        {
                            let start = usize::try_from(lane.start_position)
                                .map_err(|_| "prompt offset overflow")?;
                            let end = start
                                .checked_add(lane.tokens)
                                .ok_or("prompt extent overflow")?;
                            let slice = admission
                                .prompt
                                .get(start..end)
                                .ok_or("prompt slice exceeds admission")?;
                            if !slice.is_empty() {
                                if destination
                                    .checked_add(slice.len())
                                    .is_none_or(|limit| limit > input.elements)
                                {
                                    return Err("packed values exceed prepared input storage".into());
                                }
                                let byte_offset = destination
                                    .checked_mul(input.dtype.size())
                                    .ok_or("packed input byte offset overflow")?;
                                match input.dtype {
                                    Dtype::Int32 => self.staging.try_put_u32_as_i32(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    )?,
                                    Dtype::Int64 => self.staging.put_u32_as_i64(
                                        &binding.buffer,
                                        byte_offset,
                                        slice,
                                    ),
                                    _ => unreachable!(),
                                }
                            }
                            continue;
                        }
                        ValueSource::ImageFeatureIndex
                        | ValueSource::ImageLeftContext
                        | ValueSource::ImageRightContext
                            if graph.kind.is_prefill() && graph.batch >= 2 =>
                        {
                            if lane_kind.is_prefill() && lane.tokens > 0 {
                                let start = usize::try_from(lane.start_position)
                                    .map_err(|_| "prompt offset overflow")?;
                                let _ = start
                                    .checked_add(lane.tokens)
                                    .ok_or("prompt extent overflow")?;
                                if destination
                                    .checked_add(lane.tokens)
                                    .is_none_or(|limit| limit > input.elements)
                                {
                                    return Err("packed values exceed prepared input storage".into());
                                }
                                let byte_offset = destination
                                    .checked_mul(input.dtype.size())
                                    .ok_or("packed input byte offset overflow")?;
                                let byte_len = lane
                                    .tokens
                                    .checked_mul(input.dtype.size())
                                    .ok_or("packed input byte extent overflow")?;
                                let fill = if binding.source == ValueSource::ImageFeatureIndex {
                                    0xff
                                } else {
                                    0x00
                                };
                                self.staging
                                    .put_fill(&binding.buffer, byte_offset, fill, byte_len);
                            }
                            continue;
                        }
                        _ => {}
                    }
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
                    SampleEnabled => {
                        let sample = external_samples.unwrap_or(&self.samples)[row];
                        values.push(sample as i64);
                    }
                    PromptTargetToken => {
                        for position in lane.start_position as usize + 1..=lane.start_position as usize + lane.tokens {
                            let token = admission.prompt.get(position).copied();
                            let image = admission.data.is_image_position(position);
                            values.push(token.filter(|t| !image && (*t as usize) < config.contract.vocabulary)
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
                            ImageFeatureIndex => {
                                let indices = admission
                                    .data
                                    .vision_token_indices
                                    .get(start..end)
                                    .ok_or("image indices exceed admission")?;
                                values.reserve(indices.len());
                                for &v in indices {
                                    let index = live.feature_index(v)?;
                                    if index >= config.contract.vision.features_per_request as i64 {
                                        return Err(
                                            "image feature index exceeds prepared execution arena"
                                                .into(),
                                        );
                                    }
                                    values.push(index);
                                }
                            }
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
                        if column < scheduler.execution_rows() {
                            live.state_slot.0 as i64 + column as i64
                        } else {
                            0
                        }
                    })),
                    LiveStateRow => values.push(live.state_slot.0 as i64),
                    PrefixStateRow => values.push(
                        scheduler
                            .snapshot_slot(
                                live.prefix_snapshot()
                                    .ok_or("restore has no prefix state")?,
                            )
                            .0 as i64,
                    ),
                    SnapshotStateRow => values
                        .push(scheduler.snapshot_slot(live.snapshot_destination()).0 as i64),
                    ConsumedTokens => values.push(live.consumed_tokens as i64),
                    SnapshotConsumedTokens => values.push(live.snapshot_consumed() as i64),
                    SamplingSeed => values.push(admission.sampling.seed as i64),
                    SamplingTopK => values.push(admission.sampling.top_k as i64),
                    MaxNewTokens => values.push(admission.max_new_tokens as i64),
                    EosTokenIds => values.extend(
                        config
                            .eos_token_ids
                            .iter()
                            .map(|t| *t as i64)
                            .chain(std::iter::repeat(-1))
                            .take(input.width),
                    ),
                    EosCount => values.push(if admission.ignore_eos {
                        0
                    } else {
                        config.eos_token_ids.len() as i64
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
                        if !neutralize_slot_grammar
                            && let Some(mask) = admission.grammar.mask()
                        {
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
                    write_integers_offset(&mut self.staging, input, 0, &self.integers, 0)?;
                }
            }
        }
        if graph.binds_packed_grammar_mask {
            let layout = self
                .contract
                .packed_grammar
                .ok_or("packed_grammar_mask binding lacks a validated layout")?;
            let row_words = layout
                .width
                .checked_mul(layout.mask_words)
                .ok_or("packed grammar mask row extent overflow")?;
            let row_bytes = row_words
                .checked_mul(size_of::<i32>())
                .ok_or("packed grammar mask byte extent overflow")?;
            if self.packed_grammar_written.len() < graph.batch {
                self.packed_grammar_written.resize(graph.batch, false);
            }
            let written = &mut self.packed_grammar_written[..graph.batch];
            written.fill(false);
            for entry in packed_grammar_rows {
                if entry.row >= graph.batch || entry.row >= layout.batch_capacity {
                    return Err("packed grammar row exceeds graph batch capacity".into());
                }
                let active_len = entry.mask.len();
                let valid_len = if require_full_row {
                    active_len == row_words
                } else {
                    active_len > 0
                        && active_len <= row_words
                        && layout.mask_words > 0
                        && active_len.is_multiple_of(layout.mask_words)
                };
                if !valid_len {
                    return Err("packed grammar row length differs from manifest layout".into());
                }
                if std::mem::replace(&mut written[entry.row], true) {
                    return Err("duplicate packed grammar row in submission".into());
                }
                stage_packed_grammar_row(
                    &mut self.staging,
                    &mut self.packed_grammar_resident[entry.row],
                    &mut self.packed_grammar_free_vecs,
                    entry.row * row_bytes,
                    row_words,
                    row_bytes,
                    entry.mask,
                );
            }
            for (row, &was_written) in written.iter().enumerate() {
                if !was_written {
                    neutralize_packed_grammar_row(
                        &mut self.staging,
                        &mut self.packed_grammar_resident[row],
                        &mut self.packed_grammar_free_vecs,
                        row * row_bytes,
                        row_bytes,
                    );
                }
            }
        } else if !packed_grammar_rows.is_empty() {
            return Err("packed grammar rows require a graph binding packed_grammar_mask".into());
        }
        Ok(())
    }
}

fn neutralize_packed_grammar_row(
    staging: &mut UploadBatch,
    resident: &mut PackedGrammarResident,
    free_vecs: &mut Vec<Vec<i32>>,
    row_byte_off: usize,
    row_bytes: usize,
) {
    match resident {
        PackedGrammarResident::AllOnes => {}
        PackedGrammarResident::Unknown => {
            staging.put_fill("packed_grammar_mask", row_byte_off, 0xff, row_bytes);
            *resident = PackedGrammarResident::AllOnes;
        }
        PackedGrammarResident::Words { .. } => {
            let PackedGrammarResident::Words {
                mut bits,
                tail_ones_from,
            } = std::mem::take(resident)
            else {
                unreachable!()
            };
            let bound = tail_ones_from.min(bits.len());
            if let Some((lo, hi)) = non_ones_word_span(&bits[..bound]) {
                staging.put_fill(
                    "packed_grammar_mask",
                    row_byte_off + lo * size_of::<i32>(),
                    0xff,
                    (hi - lo) * size_of::<i32>(),
                );
                bits[lo..hi].fill(-1);
            }
            free_vecs.push(bits);
            *resident = PackedGrammarResident::AllOnes;
        }
    }
}

fn stage_packed_grammar_row(
    staging: &mut UploadBatch,
    resident: &mut PackedGrammarResident,
    free_vecs: &mut Vec<Vec<i32>>,
    row_byte_off: usize,
    row_words: usize,
    row_bytes: usize,
    active: &[i32],
) {
    debug_assert!(active.len() <= row_words);
    debug_assert_eq!(row_bytes, row_words * size_of::<i32>());
    let active_len = active.len().min(row_words);
    let active = &active[..active_len];
    if matches!(
        resident,
        PackedGrammarResident::Words { bits, .. } if bits.len() != row_words
    ) {
        if let PackedGrammarResident::Words { mut bits, .. } = std::mem::take(resident) {
            bits.fill(-1);
            free_vecs.push(bits);
        }
    }
    match resident {
        PackedGrammarResident::Unknown => {
            let Some((_, hi)) = non_ones_word_span(active) else {
                staging.put_fill("packed_grammar_mask", row_byte_off, 0xff, row_bytes);
                *resident = PackedGrammarResident::AllOnes;
                return;
            };
            let mut bits = take_all_ones_packed_grammar_vec(free_vecs, row_words);
            bits[..active_len].copy_from_slice(active);
            if active_len == row_words {
                staging.put_i32_slice("packed_grammar_mask", row_byte_off, &bits);
            } else {
                staging.put_i32_slice("packed_grammar_mask", row_byte_off, &bits[..active_len]);
                staging.put_fill(
                    "packed_grammar_mask",
                    row_byte_off + active_len * size_of::<i32>(),
                    0xff,
                    (row_words - active_len) * size_of::<i32>(),
                );
            }
            *resident = PackedGrammarResident::Words {
                bits,
                tail_ones_from: hi,
            };
        }
        PackedGrammarResident::AllOnes => {
            let Some((lo, hi)) = non_ones_word_span(active) else {
                return;
            };
            let mut bits = take_all_ones_packed_grammar_vec(free_vecs, row_words);
            bits[lo..hi].copy_from_slice(&active[lo..hi]);
            staging.put_i32_slice(
                "packed_grammar_mask",
                row_byte_off + lo * size_of::<i32>(),
                &bits[lo..hi],
            );
            *resident = PackedGrammarResident::Words {
                bits,
                tail_ones_from: hi,
            };
        }
        PackedGrammarResident::Words {
            bits,
            tail_ones_from,
        } => {
            let old_tail = (*tail_ones_from).min(row_words);
            let active_diff = bits[..active_len]
                .iter()
                .zip(active)
                .position(|(a, b)| a != b)
                .map(|lo| {
                    let hi = bits[lo..active_len]
                        .iter()
                        .zip(&active[lo..active_len])
                        .rposition(|(a, b)| a != b)
                        .unwrap()
                        + lo
                        + 1;
                    (lo, hi)
                });
            let tail_clear = if old_tail > active_len {
                non_ones_word_span(&bits[active_len..old_tail])
                    .map(|(lo, hi)| (active_len + lo, active_len + hi))
            } else {
                None
            };
            if active_diff.is_none() && tail_clear.is_none() {
                return;
            }
            if let Some((lo, hi)) = active_diff {
                bits[lo..hi].copy_from_slice(&active[lo..hi]);
            }
            if let Some((lo, hi)) = tail_clear {
                bits[lo..hi].fill(-1);
            }
            let new_tail = non_ones_word_span(&bits[..active_len]).map_or(0, |(_, hi)| hi);
            if new_tail == 0 {
                let clear_lo = match (active_diff, tail_clear) {
                    (Some((a, _)), Some((b, _))) => a.min(b),
                    (Some((a, _)), None) => a,
                    (None, Some((b, _))) => b,
                    (None, None) => unreachable!(),
                };
                let clear_hi = match (active_diff, tail_clear) {
                    (Some((_, a)), Some((_, b))) => a.max(b),
                    (Some((_, a)), None) => a,
                    (None, Some((_, b))) => b,
                    (None, None) => unreachable!(),
                };
                staging.put_fill(
                    "packed_grammar_mask",
                    row_byte_off + clear_lo * size_of::<i32>(),
                    0xff,
                    (clear_hi - clear_lo) * size_of::<i32>(),
                );
                let PackedGrammarResident::Words { bits, .. } = std::mem::take(resident) else {
                    unreachable!()
                };
                free_vecs.push(bits);
                *resident = PackedGrammarResident::AllOnes;
                return;
            }
            if let Some((lo, hi)) = active_diff {
                staging.put_i32_slice(
                    "packed_grammar_mask",
                    row_byte_off + lo * size_of::<i32>(),
                    &bits[lo..hi],
                );
            }
            if let Some((lo, hi)) = tail_clear {
                staging.put_fill(
                    "packed_grammar_mask",
                    row_byte_off + lo * size_of::<i32>(),
                    0xff,
                    (hi - lo) * size_of::<i32>(),
                );
            }
            *tail_ones_from = new_tail;
        }
    }
}

/// Subset of `ValueSource` variants eligible for the dense scalar (`width == 1`)
/// `ActiveRow` / `SubmissionRow` fast path. Keeping classification and evaluation
/// on one enum guarantees compile-time exhaustiveness with no `unreachable!()`.
#[derive(Clone, Copy)]
enum DenseScalarSource {
    Constant,
    RequestSlot,
    RequestGeneration,
    QueryLength,
    SpeculativePrefixLimit,
    PromptLookaheadLength,
    SampleEnabled,
    PendingToken,
    LiveStateRow,
    PrefixStateRow,
    SnapshotStateRow,
    ConsumedTokens,
    SnapshotConsumedTokens,
    SamplingSeed,
    SamplingTopK,
    MaxNewTokens,
    EosCount,
    GrammarEnabled,
    CopyTokenCount,
    CopyGeneration,
    CopyGrammarCount,
    CopyConsumedTokens,
}

impl DenseScalarSource {
    #[inline]
    fn from_binding(source: ValueSource, graph_kind: GraphKind) -> Option<Self> {
        Some(match source {
            ValueSource::Constant => Self::Constant,
            ValueSource::RequestSlot => Self::RequestSlot,
            ValueSource::RequestGeneration => Self::RequestGeneration,
            ValueSource::QueryLength => Self::QueryLength,
            ValueSource::SpeculativePrefixLimit => Self::SpeculativePrefixLimit,
            ValueSource::PromptLookaheadLength => Self::PromptLookaheadLength,
            ValueSource::SampleEnabled => Self::SampleEnabled,
            ValueSource::PendingToken
                if !graph_kind.is_prefill() && graph_kind != GraphKind::Mixed =>
            {
                Self::PendingToken
            }
            ValueSource::LiveStateRow => Self::LiveStateRow,
            ValueSource::PrefixStateRow => Self::PrefixStateRow,
            ValueSource::SnapshotStateRow => Self::SnapshotStateRow,
            ValueSource::ConsumedTokens => Self::ConsumedTokens,
            ValueSource::SnapshotConsumedTokens => Self::SnapshotConsumedTokens,
            ValueSource::SamplingSeed => Self::SamplingSeed,
            ValueSource::SamplingTopK => Self::SamplingTopK,
            ValueSource::MaxNewTokens => Self::MaxNewTokens,
            ValueSource::EosCount => Self::EosCount,
            ValueSource::GrammarEnabled => Self::GrammarEnabled,
            ValueSource::CopyTokenCount => Self::CopyTokenCount,
            ValueSource::CopyGeneration => Self::CopyGeneration,
            ValueSource::CopyGrammarCount => Self::CopyGrammarCount,
            ValueSource::CopyConsumedTokens => Self::CopyConsumedTokens,
            _ => return None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn eval(
        self,
        config: &ModelConfig,
        scheduler: &RequestScheduler,
        lane: &crate::scheduler::ScheduledLane,
        row: usize,
        slot: usize,
        admission: &Admission,
        live: &crate::scheduler::LiveRequest,
        lookahead: &[(usize, usize)],
        samples: &[i32],
    ) -> Result<i64> {
        Ok(match self {
            Self::Constant => 0,
            Self::RequestSlot => slot as i64,
            Self::RequestGeneration => lane.request.generation as i64,
            Self::QueryLength | Self::SpeculativePrefixLimit => lane.tokens as i64,
            Self::PromptLookaheadLength => lookahead[row].1 as i64,
            Self::SampleEnabled => samples[row] as i64,
            Self::PendingToken => *live
                .tokens()
                .get(live.consumed_tokens as usize)
                .ok_or("decode has no completed pending token")? as i64,
            Self::LiveStateRow => live.state_slot.0 as i64,
            Self::PrefixStateRow => scheduler
                .snapshot_slot(
                    live.prefix_snapshot()
                        .ok_or("restore has no prefix state")?,
                )
                .0 as i64,
            Self::SnapshotStateRow => scheduler.snapshot_slot(live.snapshot_destination()).0 as i64,
            Self::ConsumedTokens => live.consumed_tokens as i64,
            Self::SnapshotConsumedTokens => live.snapshot_consumed() as i64,
            Self::SamplingSeed => admission.sampling.seed as i64,
            Self::SamplingTopK => admission.sampling.top_k as i64,
            Self::MaxNewTokens => admission.max_new_tokens as i64,
            Self::EosCount => {
                if admission.ignore_eos {
                    0
                } else {
                    config.eos_token_ids.len() as i64
                }
            }
            Self::GrammarEnabled => i64::from(admission.grammar.is_enabled()),
            Self::CopyTokenCount | Self::CopyGeneration | Self::CopyGrammarCount => 0,
            Self::CopyConsumedTokens => -1,
        })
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
    staging.put_f32_slice(&input.binding.buffer, byte_offset, values);
    Ok(())
}

fn write_integers(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    values: &[i64],
) -> Result<()> {
    write_integers_offset(staging, input, offset, values, input.binding.value_offset)
}

fn write_integers_offset(
    staging: &mut UploadBatch,
    input: &BoundInput,
    offset: usize,
    values: &[i64],
    value_offset: i64,
) -> Result<()> {
    if offset
        .checked_add(values.len())
        .is_none_or(|end| end > input.elements)
    {
        return Err("packed values exceed prepared input storage".into());
    }
    let byte_offset = offset
        .checked_mul(input.dtype.size())
        .ok_or("packed input byte offset overflow")?;
    match input.dtype {
        Dtype::Int64 => staging.try_put_i64_offset(&input.binding.buffer, byte_offset, values, value_offset),
        Dtype::Int32 => staging.try_put_i32_from_i64(&input.binding.buffer, byte_offset, values, value_offset),
        _ => Err("integer source requires an integer input buffer".into()),
    }
}

#[cfg(test)]
mod unconstrained_mask_cache_tests {
    use super::UnconstrainedMaskCache;

    #[test]
    fn state_row_cache_invalidates_on_width_or_dtype_stride_change() {
        use super::{CachedStateRow, StateRowCache};
        use crate::execution::Dtype;

        let mut cache = StateRowCache::default();
        let row_w8 = CachedStateRow {
            state_slot: 3,
            execution_rows: 2,
            width: 8,
            value_offset: 0,
            dtype: Dtype::Int64,
        };
        cache.record("request_state_rows", 1, 8, row_w8);
        assert!(cache.matches("request_state_rows", 1, row_w8));

        // Retaining with a different width or dtype drops the cached buffer entry.
        cache.retain_buffers(|name, width, dtype| {
            name == "request_state_rows" && width == 16 && dtype == Dtype::Int64
        });
        assert!(!cache.matches("request_state_rows", 1, row_w8));

        // Recording a row with a different stride on the same buffer wipes other cached slots.
        cache.record("request_state_rows", 1, 8, row_w8);
        cache.record("request_state_rows", 2, 8, row_w8);
        let row_w4 = CachedStateRow {
            width: 4,
            ..row_w8
        };
        cache.record("request_state_rows", 2, 8, row_w4);
        assert!(!cache.matches("request_state_rows", 1, row_w8));
        assert!(cache.matches("request_state_rows", 2, row_w4));
    }

    #[test]
    fn unconstrained_mask_cache_tracks_exact_hits_overlap_eviction_and_buffer_retention() {
        let mut cache = UnconstrainedMaskCache::default();
        // Populate 256 disjoint C1024-width slots (16 KiB stride) on two buffers.
        let stride = 16_384;
        for slot in 0..256 {
            cache.insert("sampling_grammar_mask", slot * stride, stride);
        }
        cache.insert("aux_mask", 0, 4096);
        assert!(cache.contains_exact("sampling_grammar_mask", 0, stride));
        assert!(cache.contains_exact("sampling_grammar_mask", 255 * stride, stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 0, stride / 2));

        // Partial overlap across the boundary of slots 3 and 4 evicts both and leaves 2 and 5 intact.
        cache.evict_overlapping(
            "sampling_grammar_mask",
            3 * stride + 100,
            4 * stride + 100,
        );
        assert!(cache.contains_exact("sampling_grammar_mask", 2 * stride, stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 3 * stride, stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 4 * stride, stride));
        assert!(cache.contains_exact("sampling_grammar_mask", 5 * stride, stride));

        // Inserting a wider overlapping span preserves disjointness by evicting covered spans.
        cache.insert("sampling_grammar_mask", 10 * stride, 2 * stride);
        assert!(cache.contains_exact("sampling_grammar_mask", 10 * stride, 2 * stride));
        assert!(!cache.contains_exact("sampling_grammar_mask", 11 * stride, stride));
        cache.evict_overlapping(
            "sampling_grammar_mask",
            11 * stride + 8,
            11 * stride + 16,
        );
        assert!(!cache.contains_exact("sampling_grammar_mask", 10 * stride, 2 * stride));

        // Buffer retention drops only non-retained buffers.
        cache.retain_buffers(|name| name == "sampling_grammar_mask");
        assert!(cache.contains_exact("sampling_grammar_mask", 0, stride));
        assert!(!cache.contains_exact("aux_mask", 0, 4096));

        cache.clear();
        assert!(!cache.contains_exact("sampling_grammar_mask", 0, stride));
    }

    #[test]
    fn packed_grammar_resident_diff_elides_unchanged_rows_and_neutral_tails() {
        use super::{
            PackedGrammarResident, neutralize_packed_grammar_row, stage_packed_grammar_row,
        };
        use crate::model::inputs::UploadBatch;

        let width = 8usize;
        let mask_words = 4040usize; // DSV41 129,280-token vocabulary
        let row_words = width * mask_words;
        let row_bytes = row_words * size_of::<i32>();
        let mut staging = UploadBatch::default();
        let mut resident = PackedGrammarResident::Unknown;
        let mut free_vecs = Vec::new();

        // 1. Unknown -> AllOnes via neutralize uploads full row once, then 0 bytes on repeat.
        neutralize_packed_grammar_row(&mut staging, &mut resident, &mut free_vecs, 0, row_bytes);
        assert_eq!(staging.uploads().len(), 1);
        assert_eq!(staging.uploads()[0].bytes.len(), row_bytes);
        assert!(staging.uploads()[0].bytes.iter().all(|&b| b == 0xff));
        staging.clear();
        neutralize_packed_grammar_row(&mut staging, &mut resident, &mut free_vecs, 0, row_bytes);
        assert!(staging.uploads().is_empty());

        // 2. AllOnes -> active 1-position prefix uploads ONLY 1 position (16,160 B instead of 129,280 B).
        let mut pos1 = vec![0x5555_5555_i32; mask_words];
        stage_packed_grammar_row(
            &mut staging,
            &mut resident,
            &mut free_vecs,
            0,
            row_words,
            row_bytes,
            &pos1,
        );
        assert_eq!(staging.uploads().len(), 1);
        assert_eq!(staging.uploads()[0].offset, 0);
        assert_eq!(staging.uploads()[0].bytes.len(), mask_words * 4);
        staging.clear();

        // 3. Re-submitting the exact same active 1-position mask stages 0 bytes.
        stage_packed_grammar_row(
            &mut staging,
            &mut resident,
            &mut free_vecs,
            0,
            row_words,
            row_bytes,
            &pos1,
        );
        assert!(staging.uploads().is_empty());

        // 4. Changing only 2 words in position 0 uploads ONLY those 8 bytes.
        pos1[100] = 0x1234_5678;
        pos1[101] = 0x0fed_cba9;
        stage_packed_grammar_row(
            &mut staging,
            &mut resident,
            &mut free_vecs,
            0,
            row_words,
            row_bytes,
            &pos1,
        );
        assert_eq!(staging.uploads().len(), 1);
        assert_eq!(staging.uploads()[0].offset, 100 * 4);
        assert_eq!(staging.uploads()[0].bytes.len(), 8);
        staging.clear();

        // 5. Extending to 3 active positions uploads ONLY positions 1..3; shrinking back to 1
        //    position neutralizes ONLY positions 1..3 via fill(0xff).
        let mut pos3 = vec![0x3333_3333_i32; 3 * mask_words];
        pos3[..mask_words].copy_from_slice(&pos1);
        stage_packed_grammar_row(
            &mut staging,
            &mut resident,
            &mut free_vecs,
            0,
            row_words,
            row_bytes,
            &pos3,
        );
        assert_eq!(staging.uploads().len(), 1);
        assert_eq!(staging.uploads()[0].offset, mask_words * 4);
        assert_eq!(staging.uploads()[0].bytes.len(), 2 * mask_words * 4);
        staging.clear();

        stage_packed_grammar_row(
            &mut staging,
            &mut resident,
            &mut free_vecs,
            0,
            row_words,
            row_bytes,
            &pos1,
        );
        assert_eq!(staging.uploads().len(), 1);
        assert_eq!(staging.uploads()[0].offset, mask_words * 4);
        assert_eq!(staging.uploads()[0].bytes.len(), 2 * mask_words * 4);
        assert!(staging.uploads()[0].bytes.iter().all(|&b| b == 0xff));
        staging.clear();

        // 6. Neutralizing row clears ONLY the active 1-position prefix and recycles the Vec.
        neutralize_packed_grammar_row(&mut staging, &mut resident, &mut free_vecs, 0, row_bytes);
        assert_eq!(staging.uploads().len(), 1);
        assert_eq!(staging.uploads()[0].offset, 0);
        assert_eq!(staging.uploads()[0].bytes.len(), mask_words * 4);
        assert!(staging.uploads()[0].bytes.iter().all(|&b| b == 0xff));
        assert_eq!(free_vecs.len(), 1);
        assert!(free_vecs[0].iter().all(|&w| w == -1));
    }

    #[test]
    fn packed_grammar_staging_ab_c256_to_c2048_bytes_and_wall() {
        use super::{
            PackedGrammarResident, neutralize_packed_grammar_row, stage_packed_grammar_row,
        };
        use crate::model::inputs::UploadBatch;
        use std::time::Instant;

        let width = 8usize;
        let mask_words = 4040usize;
        let row_words = width * mask_words;
        let row_bytes = row_words * size_of::<i32>();

        // Model steady constrained rounds (e.g. tool-call bursts with 30% constrained lanes,
        // average valid_positions = 2.5, half of constrained lanes holding same mask or
        // single-position mask across rounds) across C256..C2048 per-rank batch widths.
        for &(label, batch, constrained_lanes) in &[
            ("C256-b64", 64usize, 20usize),
            ("C512-b128", 128, 40),
            ("C1024-b256", 256, 80),
            ("C2048-b512", 512, 160),
        ] {
            let rounds = 8usize;
            // Legacy path: fresh Vec<i32>(row_words) per constrained lane + full put_i32_slice.
            let mut legacy_staging = UploadBatch::default();
            let mut legacy_bytes = 0usize;
            let t_leg = Instant::now();
            for r in 0..rounds {
                legacy_staging.clear();
                for row in 0..constrained_lanes {
                    let valid_pos = if row % 3 == 0 { 1 } else if row % 3 == 1 { 2 } else { 4 };
                    let mut buf = vec![0i32; row_words];
                    for p in 0..valid_pos {
                        let base = p * mask_words;
                        buf[base..base + mask_words].fill(if row % 2 == 0 {
                            0x5555_5555
                        } else {
                            (0x1111_0000 + r as i32) | 1
                        });
                    }
                    buf[valid_pos * mask_words..].fill(-1);
                    legacy_staging.put_i32_slice("packed_grammar_mask", row * row_bytes, &buf);
                }
                legacy_bytes += legacy_staging.uploads().iter().map(|u| u.bytes.len()).sum::<usize>();
            }
            let leg_ms = t_leg.elapsed().as_secs_f64() * 1e3 / rounds as f64;

            // New path: reusable flat scratch + active-prefix fill + resident diffing.
            let mut resident = vec![PackedGrammarResident::AllOnes; batch];
            let mut free_vecs = Vec::new();
            let mut diff_staging = UploadBatch::default();
            let mut flat_scratch = vec![0i32; constrained_lanes * 4 * mask_words];
            let mut diff_bytes = 0usize;
            // Warm up round 0 into resident shadows before timing steady rounds 1..rounds.
            let t_new = Instant::now();
            for r in 0..rounds {
                diff_staging.clear();
                let mut off = 0usize;
                for row in 0..constrained_lanes {
                    let valid_pos = if row % 3 == 0 { 1 } else if row % 3 == 1 { 2 } else { 4 };
                    let len = valid_pos * mask_words;
                    let slice = &mut flat_scratch[off..off + len];
                    slice.fill(if row % 2 == 0 {
                        0x5555_5555
                    } else {
                        (0x1111_0000 + r as i32) | 1
                    });
                    stage_packed_grammar_row(
                        &mut diff_staging,
                        &mut resident[row],
                        &mut free_vecs,
                        row * row_bytes,
                        row_words,
                        row_bytes,
                        slice,
                    );
                    off += len;
                }
                for row in constrained_lanes..batch {
                    neutralize_packed_grammar_row(
                        &mut diff_staging,
                        &mut resident[row],
                        &mut free_vecs,
                        row * row_bytes,
                        row_bytes,
                    );
                }
                diff_bytes += diff_staging.uploads().iter().map(|u| u.bytes.len()).sum::<usize>();
            }
            let new_ms = t_new.elapsed().as_secs_f64() * 1e3 / rounds as f64;
            let leg_mib = legacy_bytes as f64 / (rounds as f64 * 1024.0 * 1024.0);
            let new_mib = diff_bytes as f64 / (rounds as f64 * 1024.0 * 1024.0);
            eprintln!(
                "PackedGrammarDiff A/B [{label} ({constrained_lanes}/{batch} constrained)]: legacy={leg_mib:.2} MiB/rd ({leg_ms:.2} ms/rd) -> resident_diff={new_mib:.2} MiB/rd ({new_ms:.2} ms/rd) | bytes_ratio={:.2}x, speedup={:.2}x",
                leg_mib / new_mib.max(1e-6),
                leg_ms / new_ms.max(1e-6),
            );
            // Verify the final round's staged resident-diff uploads produce the exact same
            // simulated device buffer as the full-row legacy upload.
            let mut sim_device_diff = vec![0xffu8; batch * row_bytes];
            let mut sim_device_legacy = vec![0xffu8; batch * row_bytes];
            // Replay all rounds' diff uploads from a fresh all-ones initial state on round 0..rounds.
            let mut replay_res = vec![PackedGrammarResident::AllOnes; batch];
            let mut replay_free = Vec::new();
            let mut replay_staging = UploadBatch::default();
            for r in 0..rounds {
                replay_staging.clear();
                for row in 0..constrained_lanes {
                    let valid_pos = if row % 3 == 0 { 1 } else if row % 3 == 1 { 2 } else { 4 };
                    let len = valid_pos * mask_words;
                    let fill_val = if row % 2 == 0 {
                        0x5555_5555
                    } else {
                        (0x1111_0000 + r as i32) | 1
                    };
                    let active_slice = vec![fill_val; len];
                    stage_packed_grammar_row(
                        &mut replay_staging,
                        &mut replay_res[row],
                        &mut replay_free,
                        row * row_bytes,
                        row_words,
                        row_bytes,
                        &active_slice,
                    );
                    if r + 1 == rounds {
                        let mut full = vec![-1i32; row_words];
                        full[..len].fill(fill_val);
                        for (w, &val) in full.iter().enumerate() {
                            let off = row * row_bytes + w * 4;
                            sim_device_legacy[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                }
                for up in replay_staging.uploads() {
                    sim_device_diff[up.offset..up.offset + up.bytes.len()]
                        .copy_from_slice(&up.bytes);
                }
            }
            assert_eq!(
                sim_device_diff, sim_device_legacy,
                "[{label}] simulated device packed_grammar_mask diverged from full-row reference"
            );
            assert!(
                diff_bytes * 8 < legacy_bytes,
                "[{label}] resident diffing must cut staged H2D bytes by >8x (legacy={legacy_bytes}, diff={diff_bytes})"
            );
        }
    }

    #[test]
    fn packed_grammar_resident_diff_randomized_device_replay_matches_reference() {
        use super::{
            PackedGrammarResident, neutralize_packed_grammar_row, stage_packed_grammar_row,
        };
        use crate::model::inputs::UploadBatch;

        let width = 8usize;
        let mask_words = 19usize; // non-power-of-two vocab words stressing tail & word boundaries
        let row_words = width * mask_words;
        let row_bytes = row_words * size_of::<i32>();
        let rows = 4usize;

        for seed in 1u64..=6 {
            let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03;
            let mut next_u64 = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };

            let mut resident = vec![PackedGrammarResident::Unknown; rows];
            let mut free_vecs = Vec::new();
            let mut staging = UploadBatch::default();
            let mut device = vec![0x00u8; rows * row_bytes];
            let mut reference = vec![0x00u8; rows * row_bytes];

            for round in 0..300usize {
                staging.clear();
                // Periodically simulate error-path cache invalidation (`Unknown`).
                if round % 53 == 27 {
                    for slot in &mut resident {
                        *slot = PackedGrammarResident::Unknown;
                    }
                }
                for row in 0..rows {
                    let mode = next_u64() % 6;
                    let base_off = row * row_bytes;
                    if mode == 0 {
                        // Neutralize unconstrained row.
                        neutralize_packed_grammar_row(
                            &mut staging,
                            &mut resident[row],
                            &mut free_vecs,
                            base_off,
                            row_bytes,
                        );
                        reference[base_off..base_off + row_bytes].fill(0xff);
                    } else {
                        let active_positions = ((next_u64() as usize) % width) + 1;
                        let active_len = active_positions * mask_words;
                        let mut active = vec![-1i32; active_len];
                        if mode != 1 {
                            // Mix full random words, sparse single-word edits, and partial all-ones tails.
                            let non_ones_positions = ((next_u64() as usize) % active_positions) + 1;
                            for p in 0..non_ones_positions {
                                if mode == 2 {
                                    let idx = p * mask_words + ((next_u64() as usize) % mask_words);
                                    active[idx] = (next_u64() as i32) & !1;
                                } else {
                                    for w in 0..mask_words {
                                        active[p * mask_words + w] = if (next_u64() & 3) == 0 {
                                            -1
                                        } else {
                                            next_u64() as i32
                                        };
                                    }
                                }
                            }
                        }
                        stage_packed_grammar_row(
                            &mut staging,
                            &mut resident[row],
                            &mut free_vecs,
                            base_off,
                            row_words,
                            row_bytes,
                            &active,
                        );
                        for w in 0..row_words {
                            let val = if w < active_len { active[w] } else { -1i32 };
                            let off = base_off + w * 4;
                            reference[off..off + 4].copy_from_slice(&val.to_le_bytes());
                        }
                    }
                }
                for up in staging.uploads() {
                    assert_eq!(up.buffer, "packed_grammar_mask");
                    device[up.offset..up.offset + up.bytes.len()].copy_from_slice(&up.bytes);
                }
                assert_eq!(
                    device, reference,
                    "seed={seed} round={round}: replayed packed_grammar_mask diverged from full-row reference"
                );
            }
        }
    }

    #[test]
    fn stage_packed_grammar_row_returns_inconsistent_resident_vec_to_free_pool() {
        use super::{PackedGrammarResident, stage_packed_grammar_row};
        use crate::model::inputs::UploadBatch;

        let mut staging = UploadBatch::default();
        let mut free_vecs: Vec<Vec<i32>> = Vec::new();
        // Resident has a mismatched word length (`6 != 8`) with non-neutral entries.
        let mut resident = PackedGrammarResident::Words {
            bits: vec![0x1234_5678i32; 6],
            tail_ones_from: 6,
        };
        let active = [0x00ff_00ff_i32, -1, -1, -1];
        let row_words = 8usize;
        let row_bytes = row_words * size_of::<i32>();

        stage_packed_grammar_row(
            &mut staging,
            &mut resident,
            &mut free_vecs,
            0,
            row_words,
            row_bytes,
            &active,
        );

        // The mismatched vec was normalized to `-1` and returned to `free_vecs`, then immediately
        // popped, resized to `row_words`, and reused for the new `Words` resident with 0 drops.
        assert!(free_vecs.is_empty());
        match resident {
            PackedGrammarResident::Words {
                ref bits,
                tail_ones_from,
            } => {
                assert_eq!(bits.len(), row_words);
                assert_eq!(bits[0], 0x00ff_00ff_i32);
                assert!(bits[1..].iter().all(|&w| w == -1));
                assert_eq!(tail_ones_from, 1);
            }
            other => panic!("expected Words resident, got {other:?}"),
        }

        // Also verify when `active` is all-ones so `free_vecs` retains the recycled vec.
        let mut resident2 = PackedGrammarResident::Words {
            bits: vec![0x5555_5555i32; 6],
            tail_ones_from: 6,
        };
        let all_ones = [-1i32; 4];
        stage_packed_grammar_row(
            &mut staging,
            &mut resident2,
            &mut free_vecs,
            0,
            row_words,
            row_bytes,
            &all_ones,
        );
        assert!(matches!(resident2, PackedGrammarResident::AllOnes));
        assert_eq!(free_vecs.len(), 1);
        assert!(free_vecs[0].iter().all(|&w| w == -1));
    }

    #[cfg(feature = "images")]
    #[test]
    fn direct_vision_packing_matches_two_stage_prepare_byte_for_byte() {
        use crate::frontend::images::{ImageGeometry, ProcessedImages, packing as img_packing};
        use crate::model::{
            contract::ImageLayoutKind,
            inputs::UploadBatch,
            testing,
        };
        use crate::scheduler::RequestHandle;

        let handle = RequestHandle {
            slot: 2,
            generation: 5,
        };
        let all_layouts = [
            ImageLayoutKind::Deepseek,
            ImageLayoutKind::DeepseekRowMajor,
            ImageLayoutKind::Qwen,
            ImageLayoutKind::Glm,
            ImageLayoutKind::Moonvit,
            ImageLayoutKind::Radio,
            ImageLayoutKind::Step,
            ImageLayoutKind::Mimo,
            ImageLayoutKind::Bracketed,
            ImageLayoutKind::ClassToken,
        ];

        for layout in all_layouts {
            let mut config = crate::frontend::test_support::model_config(testing::metadata());
            config.limits.max_active = 64;
            config.contract.frontend.image_layout = Some(layout);

            // Build representative fixture(s) for every ImageLayoutKind variant via an
            // exhaustive match so adding a new layout variant requires covering it here.
            let cases: Vec<(&str, usize, usize, ProcessedImages)> = match layout {
                ImageLayoutKind::Deepseek | ImageLayoutKind::DeepseekRowMajor => {
                    config.contract.vision.patch_capacities = vec![576, 2304, 9216];
                    config.contract.vision.patches_per_feature = 9;
                    config.contract.vision.features_per_request = 4096;
                    [(1usize, 1usize), (4, 5), (7, 8), (18, 24)]
                        .into_iter()
                        .map(|(h, w)| {
                            let patches = h.div_ceil(3) * w.div_ceil(3) * 9;
                            let processed = ProcessedImages {
                                geometry: vec![ImageGeometry {
                                    height: h * 14,
                                    width: w * 14,
                                    grid_thw: [1, h as i64, w as i64],
                                    patches,
                                    tokens: patches / 9,
                                }],
                                pixel_values: (0..patches * 588)
                                    .map(|i| ((i % 251) as f32) * 0.01 - 1.0)
                                    .collect(),
                                position_ids: (0..patches)
                                    .map(|i| [(i / w) as i64, (i % w) as i64])
                                    .collect(),
                                interpolation_indices: Vec::new(),
                                interpolation_weights: Vec::new(),
                                cu_seqlens: vec![0, (h * w) as i32],
                            };
                            ("deepseek", patches, 11, processed)
                        })
                        .collect()
                }
                ImageLayoutKind::Qwen => {
                    config.contract.vision.patch_capacities = vec![256, 1024];
                    config.contract.vision.patches_per_feature = 4;
                    config.contract.vision.features_per_request = 1024;
                    let patches = 16usize;
                    vec![(
                        "qwen",
                        patches,
                        7,
                        ProcessedImages {
                            geometry: vec![ImageGeometry {
                                height: 56,
                                width: 56,
                                grid_thw: [1, 4, 4],
                                patches,
                                tokens: 4,
                            }],
                            pixel_values: (0..patches * 1536)
                                .map(|i| ((i % 199) as f32) * 0.01)
                                .collect(),
                            position_ids: (0..patches).map(|i| [(i / 4) as i64, (i % 4) as i64]).collect(),
                            interpolation_indices: (0..patches).map(|i| [i as i64, 1, 2, 3]).collect(),
                            interpolation_weights: (0..patches).map(|_| [0.25, 0.25, 0.25, 0.25]).collect(),
                            cu_seqlens: vec![0, patches as i32],
                        },
                    )]
                }
                ImageLayoutKind::Glm => {
                    config.contract.vision.patch_capacities = vec![256, 1024];
                    config.contract.vision.patches_per_feature = 4;
                    config.contract.vision.features_per_request = 1024;
                    let patches = 16usize;
                    vec![(
                        "glm",
                        patches,
                        5,
                        ProcessedImages {
                            geometry: vec![ImageGeometry {
                                height: 56,
                                width: 56,
                                grid_thw: [1, 4, 4],
                                patches,
                                tokens: 4,
                            }],
                            pixel_values: (0..patches * 1176)
                                .map(|i| ((i % 173) as f32) * 0.02 - 0.5)
                                .collect(),
                            position_ids: (0..patches).map(|i| [(i / 4) as i64, (i % 4) as i64]).collect(),
                            interpolation_indices: Vec::new(),
                            interpolation_weights: Vec::new(),
                            cu_seqlens: vec![0, patches as i32],
                        },
                    )]
                }
                ImageLayoutKind::Moonvit | ImageLayoutKind::Radio => {
                    let pixel_width = if layout == ImageLayoutKind::Radio { 768 } else { 588 };
                    config.contract.vision.patch_capacities = vec![256, 1024];
                    config.contract.vision.patches_per_feature = 4;
                    config.contract.vision.features_per_request = 1024;
                    let (h, w) = (4usize, 6usize);
                    let patches = h * w;
                    vec![(
                        "spatial_merge",
                        patches,
                        9,
                        ProcessedImages {
                            geometry: vec![ImageGeometry {
                                height: h * 14,
                                width: w * 14,
                                grid_thw: [1, h as i64, w as i64],
                                patches,
                                tokens: patches / 4,
                            }],
                            pixel_values: (0..patches * pixel_width)
                                .map(|i| ((i % 131) as f32) * 0.01)
                                .collect(),
                            position_ids: (0..patches).map(|i| [(i / w) as i64, (i % w) as i64]).collect(),
                            interpolation_indices: (0..patches).map(|i| [i as i64, 0, 1, 2]).collect(),
                            interpolation_weights: (0..patches).map(|_| [0.4, 0.3, 0.2, 0.1]).collect(),
                            cu_seqlens: vec![0, patches as i32],
                        },
                    )]
                }
                ImageLayoutKind::Step => {
                    config.contract.vision.patch_capacities = vec![4096, 8192];
                    config.contract.vision.patches_per_feature = 16;
                    config.contract.vision.features_per_request = 1024;
                    // 1x2 local crops = 2 local views -> 2 * 1296 + 2704 = 5296 patches
                    let patches = 2 * 1296 + 2704;
                    vec![(
                        "step",
                        patches,
                        3,
                        ProcessedImages {
                            geometry: vec![ImageGeometry {
                                height: 728,
                                width: 1456,
                                grid_thw: [1, 1, 2],
                                patches,
                                tokens: patches / 16,
                            }],
                            pixel_values: (0..patches * 588)
                                .map(|i| ((i % 97) as f32) * 0.01)
                                .collect(),
                            position_ids: (0..patches).map(|i| [0, i as i64]).collect(),
                            interpolation_indices: (0..patches).map(|i| [i as i64, 1, 2, 3]).collect(),
                            interpolation_weights: (0..patches).map(|_| [0.25, 0.25, 0.25, 0.25]).collect(),
                            cu_seqlens: vec![0, 2704, 4000, 5296],
                        },
                    )]
                }
                ImageLayoutKind::Mimo => {
                    config.contract.vision.patch_capacities = vec![256, 1024];
                    config.contract.vision.patches_per_feature = 4;
                    config.contract.vision.features_per_request = 1024;
                    let (h, w) = (4usize, 6usize);
                    let patches = h * w;
                    vec![(
                        "mimo",
                        patches,
                        4,
                        ProcessedImages {
                            geometry: vec![ImageGeometry {
                                height: h * 16,
                                width: w * 16,
                                grid_thw: [1, h as i64, w as i64],
                                patches,
                                tokens: patches / 4,
                            }],
                            pixel_values: (0..patches * 1536)
                                .map(|i| ((i % 151) as f32) * 0.01)
                                .collect(),
                            position_ids: (0..patches).map(|i| [(i / w) as i64, (i % w) as i64]).collect(),
                            interpolation_indices: Vec::new(),
                            interpolation_weights: Vec::new(),
                            cu_seqlens: vec![0, patches as i32],
                        },
                    )]
                }
                ImageLayoutKind::Bracketed => {
                    config.contract.vision.patch_capacities = vec![256, 1024];
                    config.contract.vision.patches_per_feature = 4;
                    config.contract.vision.features_per_request = 1024;
                    let (h, w) = (4usize, 4usize);
                    let patches = h * w;
                    vec![(
                        "bracketed",
                        patches,
                        6,
                        ProcessedImages {
                            geometry: vec![ImageGeometry {
                                height: h * 14,
                                width: w * 14,
                                grid_thw: [1, h as i64, w as i64],
                                patches,
                                tokens: patches / 4,
                            }],
                            pixel_values: (0..patches * 1176)
                                .map(|i| ((i % 163) as f32) * 0.01)
                                .collect(),
                            position_ids: (0..patches).map(|i| [(i / w) as i64, (i % w) as i64]).collect(),
                            interpolation_indices: Vec::new(),
                            interpolation_weights: Vec::new(),
                            cu_seqlens: vec![0, patches as i32],
                        },
                    )]
                }
                ImageLayoutKind::ClassToken => {
                    config.contract.vision.patch_capacities = vec![256, 1024];
                    config.contract.vision.patches_per_feature = 4;
                    config.contract.vision.features_per_request = 1024;
                    let (h, w) = (4usize, 4usize);
                    let patches = h * w;
                    vec![(
                        "class_token",
                        patches,
                        8,
                        ProcessedImages {
                            geometry: vec![ImageGeometry {
                                height: h * 20,
                                width: w * 20,
                                grid_thw: [1, h as i64, w as i64],
                                patches,
                                tokens: patches / 4,
                            }],
                            pixel_values: (0..patches * 1200)
                                .map(|i| ((i % 137) as f32) * 0.01)
                                .collect(),
                            position_ids: (0..patches).map(|i| [(i / w) as i64, (i % w) as i64]).collect(),
                            interpolation_indices: (0..patches).map(|i| [i as i64, 1, 2, 3]).collect(),
                            interpolation_weights: (0..patches).map(|_| [0.1, 0.2, 0.3, 0.4]).collect(),
                            cu_seqlens: vec![0, patches as i32],
                        },
                    )]
                }
            };

            for (label, patches, feature_offset, processed) in cases {
                let legacy_tensors =
                    img_packing::prepare(&config, handle, &processed, 0, feature_offset).unwrap();
                let validated =
                    img_packing::validate(&config, handle, &processed, 0, feature_offset).unwrap();

                let mut expected = UploadBatch::default();
                let mut actual = UploadBatch::default();
                let mut checked_tensors = 0usize;
                for upload in legacy_tensors.uploads() {
                    let (dtype, min_elems) =
                        img_packing::tensor_layout(layout, upload.buffer, patches).unwrap();
                    let max_bytes = min_elems * dtype.size();
                    let target_buf = format!("buf_{}", upload.buffer);
                    assert!(
                        upload.offset + upload.bytes.len() <= max_bytes,
                        "{layout:?}/{label}/{} exceeds tensor_layout bytes",
                        upload.buffer
                    );
                    expected.put_bytes(&target_buf, upload.offset, upload.bytes);
                    validated
                        .write_tensor(upload.buffer, &target_buf, max_bytes, &mut actual)
                        .unwrap();
                    checked_tensors += 1;
                }
                assert!(checked_tensors >= 5, "expected multiple vision tensors for {layout:?}");

                let exp_vec: Vec<_> = expected
                    .uploads()
                    .into_iter()
                    .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
                    .collect();
                let act_vec: Vec<_> = actual
                    .uploads()
                    .into_iter()
                    .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
                    .collect();
                assert_eq!(act_vec, exp_vec, "mismatch for {layout:?}/{label}");
            }
        }
    }

    #[cfg(feature = "images")]
    #[test]
    #[ignore = "microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_pack_vision_direct_vs_two_stage() {
        use crate::frontend::images::{ImageGeometry, ProcessedImages, packing as img_packing};
        use crate::model::{contract::ImageLayoutKind, inputs::UploadBatch, testing};
        use crate::scheduler::RequestHandle;
        use std::hint::black_box;
        use std::time::Instant;

        let mut config = crate::frontend::test_support::model_config(testing::metadata());
        config.limits.max_active = 64;
        config.contract.frontend.image_layout = Some(ImageLayoutKind::Deepseek);
        config.contract.vision.patch_capacities = vec![576, 2304, 9216];
        config.contract.vision.patches_per_feature = 9;
        config.contract.vision.features_per_request = 4096;

        let handle = RequestHandle {
            slot: 0,
            generation: 1,
        };
        let tensor_names = [
            ("vision_pixel_values", "buf_pixels", 9216 * 588 * 4),
            ("vision_position_ids", "buf_pos", 9216 * 2 * 8),
            ("vision_merge_indices", "buf_merge", 9216 * 4),
            ("vision_cu_seqlens", "buf_cu", 2 * 4),
            ("vision_num_patches", "buf_np", 4),
            ("vision_num_features", "buf_nf", 4),
            ("vision_feature_offset", "buf_off", 4),
        ];

        for &(label, h, w) in &[("1080p_69x39", 69usize, 39usize), ("4k_96x96", 96, 96)] {
            let patches = h.div_ceil(3) * w.div_ceil(3) * 9;
            let processed = ProcessedImages {
                geometry: vec![ImageGeometry {
                    height: h * 14,
                    width: w * 14,
                    grid_thw: [1, h as i64, w as i64],
                    patches,
                    tokens: patches / 9,
                }],
                pixel_values: (0..patches * 588)
                    .map(|i| ((i % 251) as f32) * 0.01 - 1.0)
                    .collect(),
                position_ids: (0..patches)
                    .map(|i| [(i / w) as i64, (i % w) as i64])
                    .collect(),
                interpolation_indices: Vec::new(),
                interpolation_weights: Vec::new(),
                cu_seqlens: vec![0, (h * w) as i32],
            };

            let mut legacy_staging = UploadBatch::default();
            let mut direct_staging = UploadBatch::default();
            let run_legacy = |dst: &mut UploadBatch| {
                // Reproduces pre-PR `prepare()` (flat_map into fresh UploadBatch) + `pack_vision` copy.
                let mut temp = UploadBatch::default();
                temp.put(
                    "vision_pixel_values",
                    0,
                    processed
                        .pixel_values
                        .iter()
                        .copied()
                        .flat_map(f32::to_le_bytes),
                );
                temp.i64(
                    "vision_position_ids",
                    0,
                    processed.position_ids.iter().flatten().copied(),
                );
                let mut indices = Vec::with_capacity(patches);
                for row in 0..h.div_ceil(3) {
                    for col in 0..w.div_ceil(3) {
                        for dy in 0..3 {
                            for dx in 0..3 {
                                let (y, x) = (row * 3 + dy, col * 3 + dx);
                                indices.push(if y < h && x < w { (y * w + x) as i32 } else { -1 });
                            }
                        }
                    }
                }
                temp.i32("vision_merge_indices", 0, indices);
                temp.i32("vision_cu_seqlens", 0, [0, (h * w) as i32]);
                temp.i32("vision_num_patches", 0, [(h * w) as i32]);
                temp.i32("vision_num_features", 0, [(patches / 9) as i32]);
                temp.i32("vision_feature_offset", 0, [0]);
                dst.clear();
                let ups = temp.uploads();
                for &(tname, bname, _) in &tensor_names {
                    let t = ups.iter().find(|u| u.buffer == tname).unwrap();
                    dst.put_bytes(bname, t.offset, t.bytes);
                }
            };
            let run_direct = |dst: &mut UploadBatch| {
                let validated =
                    img_packing::validate(&config, handle, black_box(&processed), 0, 0).unwrap();
                dst.clear();
                for &(tname, bname, max_bytes) in &tensor_names {
                    validated.write_tensor(tname, bname, max_bytes, dst).unwrap();
                }
            };

            for _ in 0..2 {
                run_legacy(&mut legacy_staging);
                run_direct(&mut direct_staging);
            }
            let rounds = 8;
            let (mut b_ns, mut n_ns) = (0u128, 0u128);
            for r in 0..rounds {
                if r % 2 == 0 {
                    let t = Instant::now();
                    run_legacy(&mut legacy_staging);
                    black_box(legacy_staging.uploads());
                    b_ns += t.elapsed().as_nanos();
                    let t = Instant::now();
                    run_direct(&mut direct_staging);
                    black_box(direct_staging.uploads());
                    n_ns += t.elapsed().as_nanos();
                } else {
                    let t = Instant::now();
                    run_direct(&mut direct_staging);
                    black_box(direct_staging.uploads());
                    n_ns += t.elapsed().as_nanos();
                    let t = Instant::now();
                    run_legacy(&mut legacy_staging);
                    black_box(legacy_staging.uploads());
                    b_ns += t.elapsed().as_nanos();
                }
            }
            let b = b_ns as f64 / rounds as f64 / 1e6;
            let n = n_ns as f64 / rounds as f64 / 1e6;
            eprintln!(
                "BENCH pack_vision_warm_{label} (patches={patches}): base={b:.3} ms new={n:.3} ms speedup={:.2}x",
                b / n
            );
        }
    }

    #[test]
    fn evict_overlapping_handles_more_than_eight_spans() {
        let mut cache = UnconstrainedMaskCache::default();
        for i in 0..16usize {
            cache.insert("mask", i * 16, 8);
        }
        cache.evict_overlapping("mask", 16, 15 * 16);
        assert!(cache.contains_exact("mask", 0, 8));
        for i in 1..15 {
            assert!(!cache.contains_exact("mask", i * 16, 8));
        }
        assert!(cache.contains_exact("mask", 15 * 16, 8));
    }

    #[test]
    #[ignore = "microbenchmark; run with --release -- --ignored --nocapture"]
    fn bench_pack_step_active_rows_c64_to_c256() {
        use crate::model::inputs::UploadBatch;
        use std::hint::black_box;
        use std::time::Instant;

        // Models staging 12 scalar ActiveRow integer bindings + 1 ActiveRow SamplingParameters
        // (width 6) binding across B=64 (C256), B=128 (C512), and B=256 (C1024) lanes/rank.
        let int_names = [
            "request_slots",
            "request_generations",
            "query_lengths",
            "sample_enabled",
            "pending_tokens",
            "live_state_row",
            "consumed_tokens",
            "sampling_seed",
            "sampling_top_k",
            "max_new_tokens",
            "eos_count",
            "grammar_enabled",
        ];
        for &(label, lanes) in &[
            ("C256_b64", 64usize),
            ("C512_b128", 128usize),
            ("C1024_b256", 256usize),
        ] {
            let vals: Vec<i64> = (0..lanes).map(|i| (i as i64) * 3 + 1).collect();
            let params: Vec<[f32; 6]> = (0..lanes).map(|_| [0.7, 0.95, 0.0, 0.0, 1.0, 0.0]).collect();

            let mut legacy = UploadBatch::default();
            let mut batched = UploadBatch::default();
            let mut int_scratch = Vec::with_capacity(lanes);
            let mut f32_scratch = Vec::with_capacity(lanes * 6);

            let run_legacy = |staging: &mut UploadBatch| {
                staging.clear();
                let mut single = Vec::with_capacity(1);
                for (b, &name) in int_names.iter().enumerate() {
                    let is_i64 = b == 1 || b == 7;
                    for (row, &v) in vals.iter().enumerate() {
                        single.clear();
                        single.push(v);
                        if is_i64 {
                            staging.try_put_i64_offset(name, row * 8, &single, 0).unwrap();
                        } else {
                            staging.try_put_i32_from_i64(name, row * 4, &single, 0).unwrap();
                        }
                    }
                }
                for (row, p) in params.iter().enumerate() {
                    staging.put_f32_slice("sampling_params", row * 6 * 4, p);
                }
            };
            let run_batched = |staging: &mut UploadBatch, ints: &mut Vec<i64>, floats: &mut Vec<f32>| {
                staging.clear();
                for (b, &name) in int_names.iter().enumerate() {
                    let is_i64 = b == 1 || b == 7;
                    ints.clear();
                    ints.extend_from_slice(&vals);
                    if is_i64 {
                        staging.try_put_i64_offset(name, 0, ints, 0).unwrap();
                    } else {
                        staging.try_put_i32_from_i64(name, 0, ints, 0).unwrap();
                    }
                }
                floats.clear();
                for p in &params {
                    floats.extend_from_slice(p);
                }
                staging.put_f32_slice("sampling_params", 0, floats);
            };

            run_legacy(&mut legacy);
            run_batched(&mut batched, &mut int_scratch, &mut f32_scratch);
            assert_eq!(legacy.uploads().len(), batched.uploads().len());
            for (l, n) in legacy.uploads().iter().zip(batched.uploads().iter()) {
                assert_eq!(l.buffer, n.buffer);
                assert_eq!(l.offset, n.offset);
                assert_eq!(l.bytes, n.bytes);
            }

            let rounds = 8;
            let iters = 4_000;
            let (mut b_ns, mut n_ns) = (0u128, 0u128);
            for r in 0..rounds {
                if r % 2 == 0 {
                    let t = Instant::now();
                    for _ in 0..iters {
                        run_legacy(&mut legacy);
                        black_box(legacy.uploads());
                    }
                    b_ns += t.elapsed().as_nanos();
                    let t = Instant::now();
                    for _ in 0..iters {
                        run_batched(&mut batched, &mut int_scratch, &mut f32_scratch);
                        black_box(batched.uploads());
                    }
                    n_ns += t.elapsed().as_nanos();
                } else {
                    let t = Instant::now();
                    for _ in 0..iters {
                        run_batched(&mut batched, &mut int_scratch, &mut f32_scratch);
                        black_box(batched.uploads());
                    }
                    n_ns += t.elapsed().as_nanos();
                    let t = Instant::now();
                    for _ in 0..iters {
                        run_legacy(&mut legacy);
                        black_box(legacy.uploads());
                    }
                    b_ns += t.elapsed().as_nanos();
                }
            }
            let denom = (rounds * iters) as f64 * 1e3;
            eprintln!(
                "BENCH active_row_batching_{label}: base={:.2} us/wave new={:.2} us/wave speedup={:.2}x",
                b_ns as f64 / denom,
                n_ns as f64 / denom,
                b_ns as f64 / n_ns as f64
            );
        }
    }
}
