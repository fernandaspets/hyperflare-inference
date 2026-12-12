/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

fn packed_round_manifest(config: &mut ModelConfig) -> crate::execution::ExecutionManifest {
    use crate::execution::{BufferDescriptor, Dtype, InputBinding};
    config.speculative_widths = (1..=8).collect();
    let mut result = manifest(config);
    result.graphs.retain(|g| (g.kind != GraphKind::Prefill || g.batch_capacity == 1)
        && (g.kind != GraphKind::Speculative || [1, 8].contains(&g.token_capacity)));
    let names: std::collections::HashSet<_> = result.graphs.iter().map(|g| g.name.clone()).collect();
    config.contract.graphs.retain(|g| names.contains(&g.graph));
    let address = result.buffers.iter().map(|b| b.address + b.nbytes).max().unwrap().next_multiple_of(8);
    let bytes = config.limits.request_capacity() * 4;
    result.buffers.push(BufferDescriptor { name: "speculative_prefix_limits".into(), address,
        nbytes: bytes, dtype: Dtype::Int32, shape: vec![config.limits.request_capacity()], strides: vec![1] });
    result.buffers.push(BufferDescriptor { name: "proposal_confidence".into(), address: address + bytes,
        nbytes: 2 * config.limits.request_capacity() * (config.completion_token_capacity - 1) * 4, dtype: Dtype::Float32,
        shape: vec![2, config.limits.request_capacity(), config.completion_token_capacity - 1],
        strides: vec![config.limits.request_capacity() * (config.completion_token_capacity - 1), config.completion_token_capacity - 1, 1] });
    for graph in &mut result.graphs {
        if graph.kind != GraphKind::Speculative || graph.token_capacity == 1 { continue; }
        graph.kind = GraphKind::Speculative;
        graph.draft_tokens = 7;
        graph.confidence_width = 7;
        graph.packed_token_capacity = graph.batch_capacity * 3;
        graph.input_bindings.retain(|b| b.buffer_name != "query_lengths");
        graph.input_bindings.push(InputBinding { buffer_name: "speculative_prefix_limits".into(),
            host_offset: result.input_frame_bytes, nbytes: bytes });
        let semantics = config.contract.graphs.iter_mut().find(|g| g.graph == graph.name).unwrap();
        semantics.kind = GraphOperation::Speculative;
        let binding = semantics.inputs.iter_mut().find(|b| b.source == ValueSource::QueryLength).unwrap();
        binding.source = ValueSource::SpeculativePrefixLimit;
        binding.buffer = "speculative_prefix_limits".into();
    }
    result.input_frame_bytes += bytes;
    for (index, graph) in result.graphs.iter_mut().enumerate() { graph.handle = index + 1; }
    result
}

#[test]
fn packed_combined_contract_separates_immutable_ceilings_from_device_query_lengths() {
    let mut config = config();
    let value = packed_round_manifest(&mut config);
    catalog::validate(&config, &value).unwrap();
    Inputs::new(&config, &value).unwrap();
    for mutation in 0..5 {
        let mut invalid = config.clone();
        let graph = invalid.contract.graphs.iter_mut().find(|g| g.inputs.iter().any(|b| b.source == ValueSource::SpeculativePrefixLimit)).unwrap();
        let prefix = graph.inputs.iter_mut().find(|b| b.source == ValueSource::SpeculativePrefixLimit).unwrap();
        match mutation {
            0 => { let mut extra = prefix.clone(); extra.buffer = "query_lengths".into(); extra.source = ValueSource::QueryLength; graph.inputs.push(extra); },
            1 => prefix.indexing = InputIndexing::RequestRow,
            2 => prefix.padding = 1,
            3 => prefix.value_offset = 1,
            _ => { let extra = prefix.clone(); graph.inputs.push(extra); }
        }
        assert!(Inputs::new(&invalid, &value).is_err());
    }
    let mut invalid = value.clone();
    invalid.buffers.iter_mut().find(|b| b.name == "speculative_prefix_limits").unwrap().dtype = crate::execution::Dtype::Int64;
    assert!(Inputs::new(&config, &invalid).is_err());
}

#[test]
fn packed_combined_budget_keeps_width_one_batches_without_a_useful_packed_shape() {
    let mut config = config();
    let mut value = packed_round_manifest(&mut config);
    config.speculative_widths = (1..=6).collect();
    config.speculative_token_capacity = 6;
    for graph in &mut value.graphs {
        if graph.kind == GraphKind::Speculative && graph.token_capacity > 1 {
            graph.token_capacity = 6;
            graph.draft_tokens = 5;
            graph.confidence_width = 5;
        }
    }
    value.graphs.retain(|g| g.kind != GraphKind::Speculative || g.token_capacity == 1 || g.packed_token_capacity <= 6);
    let names: std::collections::HashSet<_> = value.graphs.iter().map(|g| g.name.clone()).collect();
    config.contract.graphs.retain(|g| names.contains(&g.graph));
    catalog::validate(&config, &value).unwrap();
    Inputs::new(&config, &value).unwrap();
    assert!(!value.graphs.iter().any(|g| g.kind == GraphKind::Speculative && g.token_capacity > 1 && g.batch_capacity == 4));
    let mut partial = value.clone();
    let mut partial_config = config.clone();
    let template = partial.graphs.iter().find(|g| g.kind == GraphKind::Speculative && g.token_capacity > 1 && g.batch_capacity == 2).unwrap().clone();
    let mut graph = template.clone();
    graph.name = "packed-partial-four".into();
    graph.batch_capacity = 4;
    graph.packed_token_capacity = 5;
    graph.handle = partial.graphs.len() + 1;
    let mut semantics = partial_config.contract.graph(&template.name).unwrap().clone();
    semantics.graph = graph.name.clone();
    partial_config.contract.graphs.push(semantics);
    partial.graphs.push(graph);
    catalog::validate(&partial_config, &partial).unwrap();
    Inputs::new(&partial_config, &partial).unwrap();
    for (kind, batch) in [(GraphKind::Speculative, 2), (GraphKind::Speculative, 4)] {
        let mut invalid = value.clone();
        let omitted = invalid.graphs.iter().find(|g| g.kind == kind && g.batch_capacity == batch).unwrap().name.clone();
        invalid.graphs.retain(|g| g.name != omitted);
        let mut invalid_config = config.clone();
        invalid_config.contract.graphs.retain(|g| g.graph != omitted);
        assert!(catalog::validate(&invalid_config, &invalid).is_err(), "missing {kind:?} batch {batch}");
    }
}

#[test]
fn packed_combined_packing_preserves_sparse_slot_keys_and_ceiling_padding() {
    let mut config = config();
    let manifest = packed_round_manifest(&mut config);
    let mut scheduler = RequestScheduler::new(config.identity, config.limits, scheduler_capabilities_with_manifest(&config, &manifest).unwrap()).unwrap();
    scheduler.enable_speculation(&config.speculative_widths).unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let prompt = vec![7; 64];
        let h = scheduler.admit(RequestSpec { prompt_logprobs: false, message_boundaries: vec![], prompt: prompt.clone(), conditioning: vec![],
            max_new_tokens: 64, grammar_constrained: false, growable_output: false, preserve_message_anchor: false }).unwrap();
        admissions[h.slot as usize] = Some(Admission { prompt_logprobs: false, handle: h,
            sampling: SamplingParameters::default(), core_parameters: Default::default(),
            max_new_tokens: 64, prompt, data: PromptData { positions: (0..64).map(|i| [i; 3]).collect(),
                vision_token_indices: vec![-1; 64], ..Default::default() }, grammar: AdmissionGrammar::Disabled, ignore_eos: true });
        handles.push(h);
    }
    scheduler.cancel(handles[1]).unwrap();admissions[handles[1].slot as usize] = None;
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    for sequence in 1..32 {
        let plan = scheduler.plan().unwrap();
        scheduler.commit(&plan, Fence(sequence)).unwrap();
        pack_inputs(&mut inputs, &config, &scheduler, &plan, &admissions).unwrap();
        if plan.kind == GraphKind::Speculative && plan.token_capacity > 1 {
            let uploads = inputs.uploads();
            assert!(!uploads.iter().any(|u| u.buffer == "query_lengths"));
            let words = |name: &str| uploads.iter().find(|u| u.buffer == name).unwrap().bytes
                .chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
            let slots = words("row_slot_ids");
            assert_eq!(&slots[..plan.lanes.len()], &[0, 2, 3]);
            assert_eq!(slots[3], -1);
            let ceilings = words("speculative_prefix_limits");
            assert_eq!(&ceilings[..plan.lanes.len()], &plan.lanes.iter().map(|l| l.tokens as i32).collect::<Vec<_>>());
            assert_eq!(ceilings[3], 0);
            assert!(plan.lanes.iter().map(|l| l.tokens).sum::<usize>() > plan.packed_token_capacity,
                "host reservations cover per-lane worst cases, not sampled allocation");
            return;
        }
        let mut records = vec![CompletionRecord::default(); 4];
        for lane in &plan.lanes {
            let live = scheduler.request(lane.request).unwrap();
            let samples = plan.kind == GraphKind::Prefill;
            records[lane.request.slot as usize] = CompletionRecord { generation: lane.request.generation as i64,
                submission_sequence: sequence as i64,
                consumed_tokens: if samples { 64 } else { live.consumed_tokens as i64 },
                generated_tokens: if samples { 1 } else { live.generated_tokens as i64 },
                token_id: if samples { 7 } else { -1 }, status: 1, ..Default::default() };
        }
        scheduler.complete(Fence(sequence), &records, Default::default()).unwrap();
    }
    panic!("lifecycle did not reach packed combined decoding");
}

#[test]
fn speculative_allocation_and_feedback_follow_each_program_inputs() {
    let mut config = config();
    let mut manifest = packed_round_manifest(&mut config);
    let graph = manifest.graphs.iter().find(|g| g.kind == GraphKind::Speculative && g.token_capacity > 1).unwrap().clone();
    let capabilities = scheduler_capabilities_with_manifest(&config, &manifest).unwrap();
    assert!(capabilities.speculative_allocations.contains(&(graph.batch_capacity, graph.draft_tokens,
        graph.token_capacity, graph.packed_token_capacity, crate::execution::PrefixAllocation::Gpu)));
    let semantics = config.contract.graphs.iter_mut().find(|g| g.graph == graph.name).unwrap();
    let binding = semantics.inputs.iter_mut().find(|b| b.source == ValueSource::SpeculativePrefixLimit).unwrap();
    binding.source = ValueSource::QueryLength;
    semantics.inputs.push(testing::binding("sampled_ids", ValueSource::PendingToken,
        InputIndexing::SubmissionRow, 0, 0));
    manifest.graphs.iter_mut().find(|g| g.name == graph.name).unwrap().input_bindings.push(
        crate::execution::InputBinding { buffer_name: "sampled_ids".into(), host_offset: 0,
            nbytes: config.limits.request_capacity() * 8 });
    let capabilities = scheduler_capabilities_with_manifest(&config, &manifest).unwrap();
    assert!(capabilities.speculative_allocations.contains(&(graph.batch_capacity, graph.draft_tokens,
        graph.token_capacity, graph.packed_token_capacity, crate::execution::PrefixAllocation::Host)));
    assert_eq!(capabilities.completion_inputs.len(), 1);
    assert_eq!(capabilities.completion_inputs[0].0,
        (graph.kind, graph.batch_capacity, graph.draft_tokens, graph.token_capacity, graph.packed_token_capacity, 0));
}

#[test]
fn pending_token_producers_declare_every_generation_state_write() {
    let config = config();
    for operation in [GraphOperation::Init, GraphOperation::Restore, GraphOperation::Prefill,
        GraphOperation::Resume, GraphOperation::Decode, GraphOperation::Speculative] {
        let mut invalid = config.clone();
        let graph = invalid.contract.graphs.iter_mut().find(|g| g.kind == operation).unwrap();
        graph.state.iter_mut().find(|s| s.view.buffer == "pending").unwrap().access = StateAccessKind::Read;
        assert!(Inputs::new(&invalid, &manifest(&invalid)).is_err(), "{operation:?}");
    }
}

#[test]
fn confidence_output_requires_two_frames_and_covers_declared_prefixes() {
    let mut config = config();
    let manifest = packed_round_manifest(&mut config);
    manifest.validate().unwrap();
    for mutation in 0..3 {
        let mut invalid = manifest.clone();
        let buffer = invalid.buffers.iter_mut().find(|buffer| buffer.name == "proposal_confidence").unwrap();
        match mutation {
            0 => { buffer.shape.remove(0); buffer.strides.remove(0); buffer.nbytes /= 2; },
            1 => { buffer.shape[2] = 6; buffer.strides = vec![config.limits.request_capacity() * 6, 6, 1]; buffer.nbytes = 2 * config.limits.request_capacity() * 6 * 4; },
            _ => { invalid.graphs.iter_mut().find(|graph| graph.confidence_width > 0).unwrap().confidence_width = 6; },
        }
        assert!(invalid.validate().is_err());
    }
}

#[test]
fn loaded_round_row_budget_can_be_smaller_than_verification_width() {
    for budget in [1usize, 3] {
        let mut config = config();
        let mut manifest = packed_round_manifest(&mut config);
        config.speculative_token_capacity = budget;
        for graph in &mut manifest.graphs {
            if graph.kind == GraphKind::Speculative && graph.token_capacity > 1 {
                graph.packed_token_capacity = graph.packed_token_capacity.min(budget);
            }
        }
        manifest.graphs.retain(|graph| graph.kind != GraphKind::Speculative
            || graph.token_capacity == 1 || graph.packed_token_capacity >= graph.batch_capacity);
        let names: std::collections::HashSet<_> = manifest.graphs.iter().map(|graph| graph.name.clone()).collect();
        config.contract.graphs.retain(|graph| names.contains(&graph.graph));
        catalog::validate(&config, &manifest).unwrap();
        Inputs::new(&config, &manifest).unwrap();
        assert!(manifest.graphs.iter().any(|graph| graph.kind == GraphKind::Speculative
            && graph.batch_capacity == 1 && graph.draft_tokens == 7
            && graph.token_capacity == 8 && graph.packed_token_capacity == budget));
        let capabilities = scheduler_capabilities_with_manifest(&config, &manifest).unwrap();
        assert!(capabilities.speculative_allocations.contains(&(1, 7, 8, budget, crate::execution::PrefixAllocation::Gpu)));
        let mut invalid = manifest.clone();
        invalid.graphs.iter_mut().find(|graph| graph.kind == GraphKind::Speculative
            && graph.batch_capacity == 1 && graph.token_capacity == 8).unwrap().packed_token_capacity = budget + 1;
        assert!(catalog::validate(&config, &invalid).is_err());
        config.speculative_token_capacity = 0;
        assert!(catalog::validate(&config, &manifest).is_err());
    }
}

#[test]
fn pack_zero_live_stages_zero_live_rows_and_contract_padding() {
    let config = config();
    let manifest = testing::manifest(&config);
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let decode_idx = manifest
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::Decode || g.kind == GraphKind::Speculative)
        .expect("manifest has a decode or speculative graph");
    inputs.pack_zero_live(decode_idx, &config).unwrap();
    let uploads = inputs.uploads();
    assert!(!uploads.is_empty());
    let live_upload = uploads
        .iter()
        .find(|u| u.buffer == "live_rows")
        .expect("zero-live graph stages live_rows");
    assert_eq!(live_upload.offset, 0);
    assert_eq!(
        i32::from_le_bytes(live_upload.bytes[..4].try_into().unwrap()),
        0
    );
    assert!(inputs.pack_zero_live(manifest.graphs.len(), &config).is_err());
}

#[test]
fn pack_zero_live_applies_constant_value_offset_once() {
    use crate::execution::{BufferDescriptor, Dtype, InputBinding};
    let mut config = config();
    let mut manifest = testing::manifest(&config);
    let decode_idx = manifest
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::Decode || g.kind == GraphKind::Speculative)
        .expect("manifest has a decode or speculative graph");
    let graph_name = manifest.graphs[decode_idx].name.clone();
    let address = manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(8);
    manifest.buffers.push(BufferDescriptor {
        name: "const_scalar".into(),
        address,
        nbytes: 4,
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
    });
    manifest.graphs[decode_idx]
        .input_bindings
        .push(InputBinding {
            buffer_name: "const_scalar".into(),
            host_offset: manifest.input_frame_bytes,
            nbytes: 4,
        });
    manifest.input_frame_bytes += 4;
    let semantics = config
        .contract
        .graphs
        .iter_mut()
        .find(|g| g.graph == graph_name)
        .unwrap();
    semantics.inputs.push(ValueBinding {
        buffer: "const_scalar".into(),
        source: ValueSource::Constant,
        indexing: InputIndexing::Scalar,
        value_offset: 7,
        padding: 0,
        tensor: "const_scalar".into(),
        parameter: String::new(),
    });
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    inputs.pack_zero_live(decode_idx, &config).unwrap();
    let upload = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "const_scalar")
        .expect("zero-live graph stages scalar constant");
    assert_eq!(
        i32::from_le_bytes(upload.bytes[..4].try_into().unwrap()),
        7,
        "scalar ValueSource::Constant must apply value_offset exactly once"
    );
}

#[test]
fn pack_zero_live_rejects_scored_prefill_graph() {
    use crate::execution::{BufferDescriptor, Dtype, InputBinding};
    let mut config = config();
    let mut manifest = testing::manifest(&config);
    let prefill_idx = manifest
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
        .expect("manifest has a single-lane prefill graph");
    let mut scored_desc = manifest.graphs[prefill_idx].clone();
    let base_name = scored_desc.name.clone();
    scored_desc.name = "scored_prefill_zero_live_test".into();
    scored_desc.kind = GraphKind::ScoredPrefill;
    scored_desc.handle = manifest.graphs.len() + 1;
    let token_cap = scored_desc.token_capacity;
    let target_bytes = token_cap * 4;
    let address = manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(8);
    manifest.buffers.push(BufferDescriptor {
        name: "prompt_target_tokens".into(),
        address,
        nbytes: target_bytes,
        dtype: Dtype::Int32,
        shape: vec![token_cap],
        strides: vec![1],
    });
    let output_fields = crate::execution::PROMPT_FIELDS;
    manifest.buffers.push(BufferDescriptor {
        name: "prompt_logprobs".into(),
        address: address + target_bytes,
        nbytes: 2 * token_cap * output_fields * 4,
        dtype: Dtype::Int32,
        shape: vec![2, token_cap, output_fields],
        strides: vec![token_cap * output_fields, output_fields, 1],
    });
    scored_desc.input_bindings.push(InputBinding {
        buffer_name: "prompt_target_tokens".into(),
        host_offset: manifest.input_frame_bytes,
        nbytes: target_bytes,
    });
    manifest.input_frame_bytes += target_bytes;
    let scored_idx = manifest.graphs.len();
    manifest.graphs.push(scored_desc);

    let mut scored_sem = config
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == base_name)
        .unwrap()
        .clone();
    scored_sem.graph = "scored_prefill_zero_live_test".into();
    scored_sem.kind = GraphOperation::ScoredPrefill;
    scored_sem.inputs.push(ValueBinding {
        buffer: "prompt_target_tokens".into(),
        source: ValueSource::PromptTargetToken,
        indexing: InputIndexing::PackedToken,
        value_offset: 0,
        padding: -1,
        tensor: "prompt_target_tokens".into(),
        parameter: String::new(),
    });
    config.contract.graphs.push(scored_sem);

    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let err = inputs
        .pack_zero_live(scored_idx, &config)
        .expect_err("zero-live staging must explicitly reject ScoredPrefill graphs");
    assert!(
        err.to_string().contains("scored prefill"),
        "unexpected error: {err}"
    );
}

#[test]
fn dual_catalog_completion_contract_does_not_depend_on_manifest_order() {
    use crate::execution::{BufferDescriptor, Dtype, InputBinding};
    for narrow_first in [false, true] {
        let mut config = config();
        config.parallelism = crate::model::ParallelismContract::DpEp {
            world_size: 4,
            ep_hetero_recv_tokens: 8192,
            ep_max_local_tokens: 4096,
            dp_ep_narrow_max_fleet_concurrency: 2,
        };
        let mut manifest = testing::manifest(&config);
        let base_addr = manifest
            .buffers
            .iter()
            .map(|b| b.address + b.nbytes)
            .max()
            .unwrap()
            .next_multiple_of(8);
        manifest.buffers.push(BufferDescriptor {
            name: "wide_only_const".into(),
            address: base_addr,
            nbytes: 4,
            dtype: Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
        });
        manifest.buffers.push(BufferDescriptor {
            name: "narrow_only_const".into(),
            address: base_addr + 8,
            nbytes: 4,
            dtype: Dtype::Int32,
            shape: vec![1],
            strides: vec![1],
        });
        let prefill_pos = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
            .unwrap();
        let wide_desc = manifest.graphs[prefill_pos].clone();
        let mut narrow_desc = wide_desc.clone();
        narrow_desc.name = format!("narrow-{}", wide_desc.name);
        let wide_host_off = manifest.input_frame_bytes;
        manifest.input_frame_bytes += 4;
        let narrow_host_off = manifest.input_frame_bytes;
        manifest.input_frame_bytes += 4;
        manifest.graphs[prefill_pos]
            .input_bindings
            .push(InputBinding {
                buffer_name: "wide_only_const".into(),
                host_offset: wide_host_off,
                nbytes: 4,
            });
        narrow_desc.input_bindings.push(InputBinding {
            buffer_name: "narrow_only_const".into(),
            host_offset: narrow_host_off,
            nbytes: 4,
        });
        let wide_sem = config
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == wide_desc.name)
            .unwrap();
        let mut narrow_sem = wide_sem.clone();
        wide_sem.inputs.push(ValueBinding {
            buffer: "wide_only_const".into(),
            source: ValueSource::Constant,
            indexing: InputIndexing::Scalar,
            value_offset: 11,
            padding: 0,
            tensor: String::new(),
            parameter: String::new(),
        });
        narrow_sem.graph = narrow_desc.name.clone();
        narrow_sem.inputs.push(ValueBinding {
            buffer: "narrow_only_const".into(),
            source: ValueSource::Constant,
            indexing: InputIndexing::Scalar,
            value_offset: 22,
            padding: 0,
            tensor: String::new(),
            parameter: String::new(),
        });
        config.contract.graphs.push(narrow_sem);
        if narrow_first {
            manifest.graphs.insert(0, narrow_desc.clone());
        } else {
            manifest.graphs.push(narrow_desc.clone());
        }
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        let wide_idx = manifest
            .graphs
            .iter()
            .position(|g| g.name == wide_desc.name)
            .unwrap();
        let narrow_idx = manifest
            .graphs
            .iter()
            .position(|g| g.name == narrow_desc.name)
            .unwrap();
        let other_idx = manifest
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Init && g.batch_capacity == 1)
            .unwrap();

        let caps = crate::model::scheduler_capabilities_with_manifest(&config, &manifest).unwrap();
        let mut scheduler =
            crate::scheduler::RequestScheduler::new(config.identity, config.limits, caps).unwrap();
        let tokens = vec![10u32; 8];
        let handle = scheduler
            .admit(RequestSpec {
                prompt_logprobs: false,
                message_boundaries: Vec::new(),
                prompt: tokens.clone(),
                conditioning: Vec::new(),
                max_new_tokens: 4,
                grammar_constrained: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let mut admissions: Vec<Option<Admission>> =
            (0..config.limits.max_active).map(|_| None).collect();
        admissions[handle.slot as usize] = Some(Admission {
            prompt_logprobs: false,
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 4,
            prompt: tokens,
            data: PromptData {
                positions: (0..8).map(|i| [i; 3]).collect(),
                vision_token_indices: vec![-1; 8],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: true,
        });
        let step = crate::scheduler::ScheduledStep {
            draft_tokens: wide_desc.draft_tokens,
            kind: wide_desc.kind,
            batch_capacity: wide_desc.batch_capacity,
            token_capacity: wide_desc.token_capacity,
            packed_token_capacity: wide_desc.packed_token_capacity,
            mixed: None,
            lanes: vec![crate::scheduler::ScheduledLane {
                request: handle,
                start_position: 0,
                tokens: 8,
            }],
            requires_feedback: true,
        };
        let mut inputs = Inputs::new(&config, &manifest).unwrap();
        // Unindexed lookup rejects ambiguous equal-shape wide/narrow contracts.
        assert!(inputs.completion_contract(&step).is_err());
        assert!(pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).is_err());
        // Indexed lookup resolves the exact target family regardless of manifest order.
        assert_eq!(
            inputs
                .completion_contract_for_graph(wide_idx, &step)
                .unwrap()
                .graph,
            wide_desc.name
        );
        assert_eq!(
            inputs
                .completion_contract_for_graph(narrow_idx, &step)
                .unwrap()
                .graph,
            narrow_desc.name
        );
        assert!(inputs.completion_contract_for_graph(other_idx, &step).is_err());

        crate::model::pack_inputs_for_graph(
            &mut inputs,
            &config,
            &scheduler,
            &step,
            &admissions,
            wide_idx,
        )
        .unwrap();
        let wide_val = inputs
            .uploads()
            .into_iter()
            .find(|u| u.buffer == "wide_only_const")
            .map(|u| i32::from_le_bytes(u.bytes[..4].try_into().unwrap()));
        assert_eq!(wide_val, Some(11));
        assert!(
            inputs
                .uploads()
                .into_iter()
                .all(|u| u.buffer != "narrow_only_const")
        );

        crate::model::pack_inputs_for_graph(
            &mut inputs,
            &config,
            &scheduler,
            &step,
            &admissions,
            narrow_idx,
        )
        .unwrap();
        let narrow_val = inputs
            .uploads()
            .into_iter()
            .find(|u| u.buffer == "narrow_only_const")
            .map(|u| i32::from_le_bytes(u.bytes[..4].try_into().unwrap()));
        assert_eq!(narrow_val, Some(22));
        assert!(
            inputs
                .uploads()
                .into_iter()
                .all(|u| u.buffer != "wide_only_const")
        );
        assert!(
            crate::model::pack_inputs_for_graph(
                &mut inputs,
                &config,
                &scheduler,
                &step,
                &admissions,
                other_idx,
            )
            .is_err()
        );
    }
}

#[test]
fn split_proposal_matching_neutralizes_2d_grammar_and_zero_live_neutralizes_packed_mask() {
    use crate::execution::{BufferDescriptor, Dtype, InputBinding};
    use crate::model::contract::{InputIndexing, ValueBinding, ValueSource};

    let mut config = config();
    config.speculative_widths = (1..=8).collect();
    config.speculative_token_capacity = 16;
    let mut manifest = manifest(&config);
    manifest
        .graphs
        .retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
    config
        .contract
        .graphs
        .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));

    let slots = manifest.request_capacity();
    let vocab_words = config.contract.vocabulary.div_ceil(32);
    let mut next_addr = manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(4096);
    let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
    let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>, host: bool| -> Option<InputBinding> {
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        let nbytes = shape.iter().product::<usize>() * dtype.size();
        manifest.buffers.push(BufferDescriptor {
            name: name.into(),
            address: next_addr,
            nbytes,
            dtype,
            shape,
            strides,
        });
        next_addr = (next_addr + nbytes).next_multiple_of(4096);
        if host {
            let offset = next_host.next_multiple_of(dtype.size());
            next_host = (offset + nbytes).next_multiple_of(8);
            manifest.input_frame_bytes = next_host;
            Some(InputBinding {
                buffer_name: name.into(),
                host_offset: offset,
                nbytes,
            })
        } else {
            None
        }
    };
    let prefix_binding = add_buf("speculative_prefix_limits", Dtype::Int32, vec![slots], true).unwrap();
    let _ = add_buf("proposal_confidence", Dtype::Float32, vec![2, slots, 7], false);
    let _ = add_buf("packed_grammar_drafts", Dtype::Int32, vec![slots, 7], false);
    let mask_binding = add_buf("packed_grammar_mask", Dtype::Int32, vec![slots, 8, vocab_words], true).unwrap();

    let template = manifest
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 1 && g.token_capacity == 1)
        .unwrap()
        .clone();
    let template_sem = config.contract.graph(&template.name).unwrap().clone();
    let make_bindings = |with_mask: bool| {
        let mut b: Vec<_> = template
            .input_bindings
            .iter()
            .filter(|b| b.buffer_name != "query_lengths")
            .cloned()
            .collect();
        b.push(prefix_binding.clone());
        if with_mask {
            b.push(mask_binding.clone());
        }
        b
    };
    let make_sem = |name: String| {
        let mut s = template_sem.clone();
        s.graph = name;
        s.inputs.retain(|i| i.source != ValueSource::QueryLength);
        s.inputs.push(ValueBinding {
            buffer: "speculative_prefix_limits".into(),
            source: ValueSource::SpeculativePrefixLimit,
            indexing: InputIndexing::SubmissionRow,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: String::new(),
        });
        s
    };

    for batch in [1usize, 2, 4] {
        let mut prop = template.clone();
        prop.name = format!("packed-proposal{batch}x8-drafts7");
        prop.batch_capacity = batch;
        prop.token_capacity = 8;
        prop.packed_token_capacity = batch;
        prop.draft_tokens = 7;
        prop.confidence_width = 7;
        prop.input_bindings = make_bindings(false);
        config.contract.graphs.push(make_sem(prop.name.clone()));
        manifest.graphs.push(prop);

        let mut verify = template.clone();
        verify.name = format!("packed-verify{batch}x8-drafts7-tokens{}", batch * 2);
        verify.batch_capacity = batch;
        verify.token_capacity = 8;
        verify.packed_token_capacity = batch * 2;
        verify.draft_tokens = 7;
        verify.confidence_width = 0;
        verify.input_bindings = make_bindings(true);
        config.contract.graphs.push(make_sem(verify.name.clone()));
        manifest.graphs.push(verify);
    }
    for (idx, g) in manifest.graphs.iter_mut().enumerate() {
        g.handle = idx + 1;
    }
    crate::model::catalog::validate(&config, &manifest).unwrap();

    let prop_idx = manifest
        .graphs
        .iter()
        .position(|g| g.name == "packed-proposal1x8-drafts7")
        .unwrap();
    let verify_idx = manifest
        .graphs
        .iter()
        .position(|g| g.name == "packed-verify1x8-drafts7-tokens2")
        .unwrap();
    let w1_idx = manifest
        .graphs
        .iter()
        .position(|g| g.name == template.name)
        .unwrap();

    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    // 1. Zero-live staging on SplitVerify MUST neutralize device zero-initialized packed_grammar_mask
    //    on first launch, then cache neutral state on repeat.
    inputs.pack_zero_live(verify_idx, &config).unwrap();
    let first_zero_mask: Vec<_> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "packed_grammar_mask")
        .collect();
    assert_eq!(first_zero_mask.len(), 1, "first zero-live SplitVerify must upload neutral packed_grammar_mask");
    assert!(first_zero_mask[0].bytes.iter().all(|&b| b == 0xff));
    inputs.pack_zero_live(verify_idx, &config).unwrap();
    assert!(
        inputs
            .uploads()
            .into_iter()
            .all(|u| u.buffer != "packed_grammar_mask"),
        "cached neutral packed_grammar_mask must not re-upload on repeat zero-live"
    );

    // 2. SplitProposal with a verifier-budget step (step.packed_token_capacity == 2 > B == 1)
    //    must match when addressed by explicit graph_index and neutralize 2D sampling_grammar_mask
    //    while WidthOne restores the slot mask.
    let caps = crate::model::scheduler_capabilities_with_manifest(&config, &manifest).unwrap();
    let mut scheduler =
        crate::scheduler::RequestScheduler::new(config.identity, config.limits, caps).unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            prompt_logprobs: false,
            message_boundaries: Vec::new(),
            prompt: vec![10u32; 8],
            conditioning: Vec::new(),
            max_new_tokens: 16,
            grammar_constrained: true,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut slot_mask = vec![0i32; vocab_words];
    slot_mask[0] = 0b1010;
    let mut admissions: Vec<Option<Admission>> =
        (0..config.limits.max_active).map(|_| None).collect();
    admissions[handle.slot as usize] = Some(Admission {
        prompt_logprobs: false,
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 16,
        prompt: vec![10u32; 8],
        data: PromptData {
            positions: (0..8).map(|i| [i; 3]).collect(),
            vision_token_indices: vec![-1; 8],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Masked(slot_mask.clone()),
        ignore_eos: true,
    });
    let verify_step = crate::scheduler::ScheduledStep {
        draft_tokens: 7,
        kind: GraphKind::Speculative,
        batch_capacity: 1,
        token_capacity: 8,
        packed_token_capacity: 2,
        mixed: None,
        lanes: vec![crate::scheduler::ScheduledLane {
            request: handle,
            start_position: 8,
            tokens: 8,
        }],
        requires_feedback: true,
    };
    crate::model::pack_inputs_for_graph(
        &mut inputs,
        &config,
        &scheduler,
        &verify_step,
        &admissions,
        prop_idx,
    )
    .expect("explicit SplitProposal pack must accept verifier-budget step");
    let grammar_upload = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "sampling_grammar_mask")
        .expect("SplitProposal must neutralize 2D sampling_grammar_mask");
    assert!(
        grammar_upload.bytes.iter().all(|&b| b == 0xff),
        "SplitProposal must upload all-ones neutral 2D mask"
    );

    // Subsequent WidthOne speculative step must restore the constrained slot mask.
    let w1_step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Speculative,
        batch_capacity: 1,
        token_capacity: 1,
        packed_token_capacity: 1,
        mixed: None,
        lanes: vec![crate::scheduler::ScheduledLane {
            request: handle,
            start_position: 8,
            tokens: 1,
        }],
        requires_feedback: true,
    };
    crate::model::pack_inputs_for_graph(
        &mut inputs,
        &config,
        &scheduler,
        &w1_step,
        &admissions,
        w1_idx,
    )
    .unwrap();
    let restored = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "sampling_grammar_mask")
        .expect("WidthOne must restore constrained 2D sampling_grammar_mask");
    let restored_word0 = i32::from_le_bytes(restored.bytes[..4].try_into().unwrap());
    assert_eq!(restored_word0, 0b1010);
}

#[test]
fn packed_grammar_rows_upload_neutralize_unconstrained_and_invalidate_cache_on_error() {
    use crate::execution::{BufferDescriptor, Dtype, InputBinding};
    use crate::model::contract::{InputIndexing, ValueBinding, ValueSource};

    let mut config = config();
    config.speculative_widths = (1..=8).collect();
    config.speculative_token_capacity = 16;
    let mut manifest = manifest(&config);
    manifest
        .graphs
        .retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
    config
        .contract
        .graphs
        .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));

    let slots = manifest.request_capacity();
    let vocab_words = config.contract.vocabulary.div_ceil(32);
    let mut next_addr = manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(4096);
    let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
    let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>, host: bool| -> Option<InputBinding> {
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        let nbytes = shape.iter().product::<usize>() * dtype.size();
        manifest.buffers.push(BufferDescriptor {
            name: name.into(),
            address: next_addr,
            nbytes,
            dtype,
            shape,
            strides,
        });
        next_addr = (next_addr + nbytes).next_multiple_of(4096);
        if host {
            let offset = next_host.next_multiple_of(dtype.size());
            next_host = (offset + nbytes).next_multiple_of(8);
            manifest.input_frame_bytes = next_host;
            Some(InputBinding {
                buffer_name: name.into(),
                host_offset: offset,
                nbytes,
            })
        } else {
            None
        }
    };
    let prefix_binding = add_buf("speculative_prefix_limits", Dtype::Int32, vec![slots], true).unwrap();
    let _ = add_buf("proposal_confidence", Dtype::Float32, vec![2, slots, 7], false);
    let _ = add_buf("packed_grammar_drafts", Dtype::Int32, vec![slots, 7], false);
    let mask_binding = add_buf("packed_grammar_mask", Dtype::Int32, vec![slots, 8, vocab_words], true).unwrap();

    let template = manifest
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Speculative && g.batch_capacity == 2 && g.token_capacity == 1)
        .unwrap()
        .clone();
    let template_sem = config.contract.graph(&template.name).unwrap().clone();
    let make_bindings = |with_mask: bool| {
        let mut b: Vec<_> = template
            .input_bindings
            .iter()
            .filter(|b| b.buffer_name != "query_lengths")
            .cloned()
            .collect();
        b.push(prefix_binding.clone());
        if with_mask {
            b.push(mask_binding.clone());
        }
        b
    };
    let make_sem = |name: String| {
        let mut s = template_sem.clone();
        s.graph = name;
        s.inputs.retain(|i| i.source != ValueSource::QueryLength);
        s.inputs.push(ValueBinding {
            buffer: "speculative_prefix_limits".into(),
            source: ValueSource::SpeculativePrefixLimit,
            indexing: InputIndexing::SubmissionRow,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: String::new(),
        });
        s
    };
    let prop_idx = manifest.graphs.len();
    let mut prop = template.clone();
    prop.name = "packed-proposal2x8-drafts7".into();
    prop.batch_capacity = 2;
    prop.token_capacity = 8;
    prop.draft_tokens = 7;
    prop.packed_token_capacity = 2;
    prop.confidence_width = 7;
    prop.input_bindings = make_bindings(false);
    manifest.graphs.push(prop);
    config.contract.graphs.push(make_sem("packed-proposal2x8-drafts7".into()));

    let verify_idx = manifest.graphs.len();
    let mut verify = template.clone();
    verify.name = "packed-verify2x8-drafts7-tokens8".into();
    verify.batch_capacity = 2;
    verify.token_capacity = 8;
    verify.draft_tokens = 7;
    verify.packed_token_capacity = 8;
    verify.confidence_width = 0;
    verify.input_bindings = make_bindings(true);
    manifest.graphs.push(verify);
    config.contract.graphs.push(make_sem("packed-verify2x8-drafts7-tokens8".into()));
    for (idx, g) in manifest.graphs.iter_mut().enumerate() {
        g.handle = idx + 1;
    }

    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        crate::model::scheduler_capabilities_with_manifest(&config, &manifest).unwrap(),
    )
    .unwrap();
    scheduler.graph_durations(&manifest.graphs).unwrap();
    scheduler.enable_speculation(&config.speculative_widths).unwrap();
    scheduler
        .set_packed_grammar_shapes(&[(2, 7, 8, 8, 8)])
        .unwrap();
    let h0 = scheduler
        .admit(RequestSpec {
            prompt_logprobs: false,
            message_boundaries: Vec::new(),
            prompt: vec![10u32; 8],
            conditioning: Vec::new(),
            max_new_tokens: 16,
            grammar_constrained: true,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let h1 = scheduler
        .admit(RequestSpec {
            prompt_logprobs: false,
            message_boundaries: Vec::new(),
            prompt: vec![11u32; 8],
            conditioning: Vec::new(),
            max_new_tokens: 16,
            grammar_constrained: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: Vec<Option<Admission>> = (0..config.limits.max_active).map(|_| None).collect();
    let mut slot_mask = vec![0i32; vocab_words];
    slot_mask[0] = 0b0101;
    admissions[h0.slot as usize] = Some(Admission {
        handle: h0,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 16,
        prompt: vec![10u32; 8],
        data: PromptData {
            positions: (0..8).map(|i| [i; 3]).collect(),
            vision_token_indices: vec![-1; 8],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Masked(slot_mask),
        ignore_eos: true,
        prompt_logprobs: false,
    });
    admissions[h1.slot as usize] = Some(Admission {
        handle: h1,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 16,
        prompt: vec![11u32; 8],
        data: PromptData {
            positions: (0..8).map(|i| [i; 3]).collect(),
            vision_token_indices: vec![-1; 8],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: true,
        prompt_logprobs: false,
    });
    let verify_step = crate::scheduler::ScheduledStep {
        draft_tokens: 7,
        kind: GraphKind::Speculative,
        batch_capacity: 2,
        token_capacity: 8,
        packed_token_capacity: 8,
        mixed: None,
        lanes: vec![
            crate::scheduler::ScheduledLane {
                request: h0,
                start_position: 8,
                tokens: 8,
            },
            crate::scheduler::ScheduledLane {
                request: h1,
                start_position: 8,
                tokens: 8,
            },
        ],
        requires_feedback: true,
    };
    let row_words = 8 * vocab_words;
    let row_bytes = row_words * size_of::<i32>();
    let custom_mask = vec![0x1234_5678_i32; row_words];

    // 1. Constrained row 0 uploads custom mask; unconstrained row 1 neutralizes to all-ones.
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &verify_step,
        &admissions,
        verify_idx,
        &[crate::model::PackedGrammarRow {
            row: 0,
            mask: &custom_mask,
        }],
    )
    .unwrap();
    let pg_uploads: Vec<_> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "packed_grammar_mask")
        .collect();
    assert_eq!(pg_uploads.len(), 2);
    assert_eq!(pg_uploads[0].offset, 0);
    assert_eq!(
        i32::from_le_bytes(pg_uploads[0].bytes[..4].try_into().unwrap()),
        0x1234_5678
    );
    assert_eq!(pg_uploads[1].offset, row_bytes);
    assert!(pg_uploads[1].bytes.iter().all(|&b| b == 0xff));

    // 2. Next round with no constrained rows re-neutralizes row 0 and skips cached row 1.
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &verify_step,
        &admissions,
        verify_idx,
        &[],
    )
    .unwrap();
    let pg_uploads_2: Vec<_> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "packed_grammar_mask")
        .collect();
    assert_eq!(pg_uploads_2.len(), 1);
    assert_eq!(pg_uploads_2[0].offset, 0);
    assert!(pg_uploads_2[0].bytes.iter().all(|&b| b == 0xff));

    // 3. Duplicate row, out-of-bounds row, wrong mask length, and non-binding graph fail closed
    //    AND invalidate the neutral cache so the next pack re-uploads both rows.
    assert!(
        crate::model::pack_inputs_for_graph_with_packed_grammar(
            &mut inputs,
            &config,
            &scheduler,
            &verify_step,
            &admissions,
            verify_idx,
            &[
                crate::model::PackedGrammarRow { row: 0, mask: &custom_mask },
                crate::model::PackedGrammarRow { row: 0, mask: &custom_mask },
            ],
        )
        .is_err()
    );
    assert!(
        crate::model::pack_inputs_for_graph_with_packed_grammar(
            &mut inputs,
            &config,
            &scheduler,
            &verify_step,
            &admissions,
            verify_idx,
            &[crate::model::PackedGrammarRow { row: 2, mask: &custom_mask }],
        )
        .is_err()
    );
    assert!(
        crate::model::pack_inputs_for_graph_with_packed_grammar(
            &mut inputs,
            &config,
            &scheduler,
            &verify_step,
            &admissions,
            verify_idx,
            &[crate::model::PackedGrammarRow { row: 0, mask: &custom_mask[..1] }],
        )
        .is_err()
    );
    assert!(
        crate::model::pack_inputs_for_graph_with_packed_grammar(
            &mut inputs,
            &config,
            &scheduler,
            &verify_step,
            &admissions,
            prop_idx,
            &[crate::model::PackedGrammarRow { row: 0, mask: &custom_mask }],
        )
        .is_err()
    );
    // Cache was invalidated by errors -> next neutral pack re-uploads BOTH rows.
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &verify_step,
        &admissions,
        verify_idx,
        &[],
    )
    .unwrap();
    let pg_after_err: Vec<_> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "packed_grammar_mask")
        .collect();
    assert_eq!(pg_after_err.len(), 2);

    // 4. Explicit `invalidate_mask_caches()` (called when executor submission fails after packing
    //    succeeded) clears cached neutral rows so the next neutral pack re-uploads both rows.
    inputs.invalidate_mask_caches();
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &verify_step,
        &admissions,
        verify_idx,
        &[],
    )
    .unwrap();
    let pg_after_invalidate: Vec<_> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "packed_grammar_mask")
        .collect();
    assert_eq!(pg_after_invalidate.len(), 2);
}

#[test]
fn unbound_split_verify_preserves_2d_grammar_mask_while_bound_split_verify_neutralizes_it() {
    use crate::execution::{BufferDescriptor, Dtype, InputBinding};
    use crate::model::contract::{InputIndexing, ValueBinding, ValueSource};

    let mut config = config();
    config.speculative_widths = (1..=8).collect();
    config.speculative_token_capacity = 16;
    let mut manifest = manifest(&config);
    manifest
        .graphs
        .retain(|g| !(g.kind == GraphKind::Speculative && g.token_capacity > 1));
    config
        .contract
        .graphs
        .retain(|gc| manifest.graphs.iter().any(|g| g.name == gc.graph));

    let slots = manifest.request_capacity();
    let vocab_words = config.contract.vocabulary.div_ceil(32);
    let mut next_addr = manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(4096);
    let mut next_host = manifest.input_frame_bytes.next_multiple_of(8);
    let mut add_buf = |name: &str, dtype: Dtype, shape: Vec<usize>, host: bool| -> Option<InputBinding> {
        let mut strides = vec![1usize; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        let nbytes = shape.iter().product::<usize>() * dtype.size();
        manifest.buffers.push(BufferDescriptor {
            name: name.into(),
            address: next_addr,
            nbytes,
            dtype,
            shape,
            strides,
        });
        next_addr = (next_addr + nbytes).next_multiple_of(4096);
        if host {
            let offset = next_host.next_multiple_of(dtype.size());
            next_host = (offset + nbytes).next_multiple_of(8);
            manifest.input_frame_bytes = next_host;
            Some(InputBinding {
                buffer_name: name.into(),
                host_offset: offset,
                nbytes,
            })
        } else {
            None
        }
    };
    let prefix_binding = add_buf("speculative_prefix_limits", Dtype::Int32, vec![slots], true).unwrap();
    let _ = add_buf("proposal_confidence", Dtype::Float32, vec![2, slots, 7], false);
    let _ = add_buf("packed_grammar_drafts", Dtype::Int32, vec![slots, 7], false);
    let mask_binding = add_buf("packed_grammar_mask", Dtype::Int32, vec![slots, 8, vocab_words], true).unwrap();

    let template_for = |batch: usize| {
        let g = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Speculative && g.batch_capacity == batch && g.token_capacity == 1)
            .unwrap()
            .clone();
        let sem = config.contract.graph(&g.name).unwrap().clone();
        (g, sem)
    };
    let (tpl1, sem1) = template_for(1);
    let (tpl2, sem2) = template_for(2);
    let make_bindings = |tpl: &crate::execution::GraphDescriptor, with_mask: bool| {
        let mut b: Vec<_> = tpl
            .input_bindings
            .iter()
            .filter(|b| b.buffer_name != "query_lengths")
            .cloned()
            .collect();
        b.push(prefix_binding.clone());
        if with_mask {
            b.push(mask_binding.clone());
        }
        b
    };
    let make_sem = |tpl_sem: &crate::model::contract::GraphContract, name: &str| {
        let mut s = tpl_sem.clone();
        s.graph = name.into();
        s.inputs.retain(|i| i.source != ValueSource::QueryLength);
        s.inputs.push(ValueBinding {
            buffer: "speculative_prefix_limits".into(),
            source: ValueSource::SpeculativePrefixLimit,
            indexing: InputIndexing::SubmissionRow,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: String::new(),
        });
        s
    };

    // B=1 ladder binds packed_grammar_mask on verify; B=2 ladder does NOT bind packed_grammar_mask.
    let prop1_idx = manifest.graphs.len();
    let mut prop1 = tpl1.clone();
    prop1.name = "packed-proposal1x8-drafts7".into();
    prop1.token_capacity = 8;
    prop1.draft_tokens = 7;
    prop1.packed_token_capacity = 1;
    prop1.confidence_width = 7;
    prop1.input_bindings = make_bindings(&tpl1, false);
    manifest.graphs.push(prop1);
    config.contract.graphs.push(make_sem(&sem1, "packed-proposal1x8-drafts7"));

    let verify1_bound_idx = manifest.graphs.len();
    let mut verify1 = tpl1.clone();
    verify1.name = "packed-verify1x8-drafts7-tokens8".into();
    verify1.token_capacity = 8;
    verify1.draft_tokens = 7;
    verify1.packed_token_capacity = 8;
    verify1.confidence_width = 0;
    verify1.input_bindings = make_bindings(&tpl1, true);
    manifest.graphs.push(verify1);
    config.contract.graphs.push(make_sem(&sem1, "packed-verify1x8-drafts7-tokens8"));

    let prop2_unbound_idx = manifest.graphs.len();
    let mut prop2 = tpl2.clone();
    prop2.name = "packed-proposal2x8-drafts7".into();
    prop2.token_capacity = 8;
    prop2.draft_tokens = 7;
    prop2.packed_token_capacity = 2;
    prop2.confidence_width = 7;
    prop2.input_bindings = make_bindings(&tpl2, false);
    manifest.graphs.push(prop2);
    config.contract.graphs.push(make_sem(&sem2, "packed-proposal2x8-drafts7"));

    let verify2_unbound_idx = manifest.graphs.len();
    let mut verify2 = tpl2.clone();
    verify2.name = "packed-verify2x8-drafts7-tokens8".into();
    verify2.token_capacity = 8;
    verify2.draft_tokens = 7;
    verify2.packed_token_capacity = 8;
    verify2.confidence_width = 0;
    verify2.input_bindings = make_bindings(&tpl2, false);
    manifest.graphs.push(verify2);
    config.contract.graphs.push(make_sem(&sem2, "packed-verify2x8-drafts7-tokens8"));

    for (idx, g) in manifest.graphs.iter_mut().enumerate() {
        g.handle = idx + 1;
    }

    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        crate::model::scheduler_capabilities_with_manifest(&config, &manifest).unwrap(),
    )
    .unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            prompt_logprobs: false,
            message_boundaries: Vec::new(),
            prompt: vec![10u32; 8],
            conditioning: Vec::new(),
            max_new_tokens: 16,
            grammar_constrained: true,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut slot_mask = vec![0i32; vocab_words];
    slot_mask[0] = 0b1010;
    let mut admissions: Vec<Option<Admission>> =
        (0..config.limits.max_active).map(|_| None).collect();
    admissions[handle.slot as usize] = Some(Admission {
        prompt_logprobs: false,
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 16,
        prompt: vec![10u32; 8],
        data: PromptData {
            positions: (0..8).map(|i| [i; 3]).collect(),
            vision_token_indices: vec![-1; 8],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Masked(slot_mask),
        ignore_eos: true,
    });

    // 1. Bound B=1 SplitProposal + SplitVerify neutralize 2-D sampling_grammar_mask.
    let step1 = crate::scheduler::ScheduledStep {
        draft_tokens: 7,
        kind: GraphKind::Speculative,
        batch_capacity: 1,
        token_capacity: 8,
        packed_token_capacity: 8,
        mixed: None,
        lanes: vec![crate::scheduler::ScheduledLane {
            request: handle,
            start_position: 8,
            tokens: 8,
        }],
        requires_feedback: true,
    };
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &step1,
        &admissions,
        prop1_idx,
        &[],
    )
    .unwrap();
    let prop1_2d = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "sampling_grammar_mask")
        .expect("bound ladder SplitProposal must neutralize 2-D sampling_grammar_mask");
    assert!(prop1_2d.bytes.iter().all(|&b| b == 0xff));

    let row_mask = vec![0x55i32; 8 * vocab_words];
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &step1,
        &admissions,
        verify1_bound_idx,
        &[crate::model::PackedGrammarRow {
            row: 0,
            mask: &row_mask,
        }],
    )
    .unwrap();
    assert!(
        inputs
            .uploads()
            .into_iter()
            .any(|u| u.buffer == "packed_grammar_mask")
    );

    // 2. Immediately packing unbound B=2 SplitVerify (while neutral 2-D cache is hot) MUST
    //    restore the constrained 2-D sampling_grammar_mask instead of leaving it at -1i32.
    let step2 = crate::scheduler::ScheduledStep {
        draft_tokens: 7,
        kind: GraphKind::Speculative,
        batch_capacity: 2,
        token_capacity: 8,
        packed_token_capacity: 8,
        mixed: None,
        lanes: vec![crate::scheduler::ScheduledLane {
            request: handle,
            start_position: 8,
            tokens: 1,
        }],
        requires_feedback: true,
    };
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &step2,
        &admissions,
        verify2_unbound_idx,
        &[],
    )
    .unwrap();
    let verify2_2d = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "sampling_grammar_mask")
        .expect("unbound SplitVerify must restore constrained 2-D sampling_grammar_mask");
    assert_eq!(
        i32::from_le_bytes(verify2_2d.bytes[..4].try_into().unwrap()),
        0b1010,
        "unbound SplitVerify must upload real constrained 2-D mask, not -1i32"
    );
    assert!(
        inputs
            .uploads()
            .into_iter()
            .all(|u| u.buffer != "packed_grammar_mask")
    );

    // 3. Unbound B=2 SplitProposal must also preserve constrained 2-D sampling_grammar_mask.
    crate::model::pack_inputs_for_graph_with_packed_grammar(
        &mut inputs,
        &config,
        &scheduler,
        &step2,
        &admissions,
        prop2_unbound_idx,
        &[],
    )
    .unwrap();
    let prop2_2d = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "sampling_grammar_mask")
        .expect("unbound SplitProposal must upload constrained 2-D sampling_grammar_mask");
    assert_eq!(
        i32::from_le_bytes(prop2_2d.bytes[..4].try_into().unwrap()),
        0b1010
    );
}
