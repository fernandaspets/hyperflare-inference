/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::contract::*;
use super::testing::manifest;
use super::*;
use crate::{
    cache::Fence,
    execution::{CompletionRecord, GraphKind},
    scheduler::{RequestScheduler, RequestSpec, SchedulerLimits},
};

#[test]
fn prompt_scoring_recognizes_features_without_protected_image_spans() {
    let data = PromptData { positions: vec![], vision_token_indices: vec![-1, 0, 1, -1, -1, -1],
        spans: vec![4..5] };
    assert!(!data.is_image_position(0));
    assert!(data.is_image_position(1));
    assert!(data.is_image_position(2));
    assert!(!data.is_image_position(3));
    assert!(data.is_image_position(4));
    assert!(!data.is_image_position(5));
    assert!(!data.is_image_position(6));
}

pub(super) fn config() -> ModelConfig {
    ModelConfig {
        completion_token_capacity: 16,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 2048,
        contract: super::testing::metadata(),
        identity: [1; 32],
        model_id: "qwen38".into(),
        limits: SchedulerLimits {
            request_slots: 4,
            max_active: 4,
            max_sequence_tokens: 2048,
            prefill_chunk_size: 512,
            pages: 64,
            snapshots: 40,
        },
        eos_token_ids: vec![248046, 248044],
        sampling_ranges: Default::default(),
        sampling_defaults: SamplingParameters::default(),
        max_new_tokens: 256,
        speculative_widths: Vec::new(),
        speculative_fixed_width: None,
        speculative_token_capacity: 512,
        decode_weight_bytes: 0,
        parallelism: Default::default(),
    }
}

fn bind_text_forward_core_parameters(
    contract: &mut PreparedContract,
    bindings: &[(&str, &str)],
    indexing: InputIndexing,
) {
    for graph in &mut contract.graphs {
        if !matches!(
            graph.kind,
            GraphOperation::Prefill
                | GraphOperation::TerminalPrefill
                | GraphOperation::ScoredPrefill
                | GraphOperation::Resume
                | GraphOperation::Decode
                | GraphOperation::Speculative
                | GraphOperation::Mixed
        ) {
            continue;
        }
        for &(buffer, parameter) in bindings {
            let mut binding =
                testing::binding(buffer, ValueSource::CoreParameter, indexing, 0, 0);
            binding.parameter = parameter.into();
            graph.inputs.push(binding);
        }
    }
}

#[test]
fn generic_core_parameters_resolve_pack_and_enforce_text_forward_contracts() {
    let mut config = config();
    config.contract.core_parameters = vec![
        CoreParameter {
            name: "gain".into(),
            default_value: 0.,
            range: Some(CoreParameterRange { min: 0., max: 1. }),
        },
        CoreParameter {
            name: "offset".into(),
            default_value: 0.25,
            range: None,
        },
    ];
    bind_text_forward_core_parameters(
        &mut config.contract,
        &[("request_gain", "gain"), ("request_offset", "offset")],
        InputIndexing::RequestRow,
    );
    let manifest = manifest(&config);
    assert_eq!(
        manifest.buffer("admission_parameters").unwrap().shape,
        [config.limits.request_capacity(), 6]
    );
    let requested = std::collections::BTreeMap::from([("gain".into(), 3.)]);
    let resolved = config.contract.resolve_core_parameters(&requested).unwrap();
    assert_eq!(
        resolved,
        std::collections::BTreeMap::from([("gain".into(), 1.), ("offset".into(), 0.25)])
    );
    let mut unknown = requested.clone();
    unknown.insert("unknown".into(), 1.);
    assert!(config.contract.resolve_core_parameters(&unknown).is_err());

    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    let spec = RequestSpec {
        message_boundaries: vec![],
        prompt: vec![7; 4],
        conditioning: vec![],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    };
    // Parameterless plan_admission/admit reject declaring cores at admission time
    // rather than building plans without core-parameter prefix identity.
    assert!(scheduler.plan_admission(&spec).is_err());
    assert!(scheduler.admit(spec.clone()).is_err());
    assert_eq!(scheduler.free_slot_count(), 4);

    // Unified validation rejects out-of-range and non-canonical -0.0 values in plan_admission_with_core_parameters.
    let out_of_range =
        std::collections::BTreeMap::from([("gain".into(), 2.), ("offset".into(), 0.25)]);
    assert!(
        scheduler
            .plan_admission_with_core_parameters(&spec, &out_of_range)
            .is_err()
    );
    let neg_zero =
        std::collections::BTreeMap::from([("gain".into(), -0.0f32), ("offset".into(), 0.25)]);
    assert!(
        scheduler
            .plan_admission_with_core_parameters(&spec, &neg_zero)
            .is_err()
    );

    let plan = scheduler
        .plan_admission_with_core_parameters(&spec, &resolved)
        .unwrap();
    let handle = scheduler.admit_planned(spec, plan, None).unwrap().handle;
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: resolved,
        max_new_tokens: 2,
        prompt: vec![7; 4],
        data: PromptData {
            positions: (0..4).map(|position| [position; 3]).collect(),
            vision_token_indices: vec![-1; 4],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let init = scheduler.plan().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    scheduler.commit(&init, Fence(1)).unwrap();
    pack_inputs(&mut inputs, &config, &scheduler, &init, &admissions).unwrap();
    assert!(
        !inputs
            .uploads()
            .iter()
            .any(|upload| upload.buffer == "request_gain")
    );
    let mut initialized = vec![CompletionRecord::default(); config.limits.request_capacity()];
    initialized[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &initialized, Default::default())
        .unwrap();

    let prefill = scheduler.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    scheduler.commit(&prefill, Fence(2)).unwrap();
    pack_inputs(&mut inputs, &config, &scheduler, &prefill, &admissions).unwrap();
    let uploads = inputs.uploads();
    for (buffer, expected) in [("request_gain", 1.0f32), ("request_offset", 0.25f32)] {
        let upload = uploads.iter().find(|upload| upload.buffer == buffer).unwrap();
        assert_eq!(upload.offset, 0);
        assert_eq!(upload.bytes, expected.to_le_bytes());
    }

    config.contract.validate(&manifest).unwrap();
    let mut wrong_type = manifest.clone();
    wrong_type
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .dtype = crate::execution::Dtype::Int32;
    assert!(config.contract.validate(&wrong_type).is_err());

    let mut wrong_width = manifest.clone();
    wrong_width
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .shape
        .push(2);
    assert!(config.contract.validate(&wrong_width).is_err());

    let mut no_row_dimension = manifest.clone();
    no_row_dimension
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .shape = vec![];
    assert!(config.contract.validate(&no_row_dimension).is_err());

    let mut short_buffer = manifest.clone();
    short_buffer
        .buffers
        .iter_mut()
        .find(|buffer| buffer.name == "request_gain")
        .unwrap()
        .shape[0] -= 1;
    assert!(config.contract.validate(&short_buffer).is_err());

    // Omitting a core-parameter binding from even one selected text forward graph is rejected.
    let mut missing_on_decode = config.contract.clone();
    missing_on_decode
        .graphs
        .iter_mut()
        .find(|graph| graph.kind == GraphOperation::Decode)
        .unwrap()
        .inputs
        .retain(|input| input.parameter != "gain");
    let error = missing_on_decode
        .validate(&manifest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("every selected text forward graph"), "{error}");

    // Binding a core parameter on a non-forward graph (Init, Restore, Snapshot, Vision) is rejected.
    for forbidden in [
        GraphOperation::Init,
        GraphOperation::Restore,
        GraphOperation::Snapshot,
    ] {
        let mut on_maintenance = config.clone();
        let target = on_maintenance
            .contract
            .graphs
            .iter_mut()
            .find(|graph| graph.kind == forbidden)
            .unwrap();
        let mut binding = testing::binding(
            "request_gain",
            ValueSource::CoreParameter,
            InputIndexing::RequestRow,
            0,
            0,
        );
        binding.parameter = "gain".into();
        target.inputs.push(binding);
        let maintenance_manifest = self::manifest(&on_maintenance);
        let error = on_maintenance
            .contract
            .validate(&maintenance_manifest)
            .unwrap_err()
            .to_string();
        assert!(error.contains("text forward graphs"), "{forbidden:?}: {error}");
    }

    // Binding a core parameter on a Vision graph is rejected at load time (never deferred to pack_vision).
    let mut on_vision = config.clone();
    let mut vision_binding = testing::binding(
        "request_gain",
        ValueSource::CoreParameter,
        InputIndexing::RequestRow,
        0,
        0,
    );
    vision_binding.parameter = "gain".into();
    on_vision.contract.graphs.push(GraphContract {
        graph: "vision-1-1".into(),
        kind: GraphOperation::Vision,
        inputs: vec![vision_binding],
        state: vec![],
        state_rows_per_request: 1,
        draft_cursor: None,
        embedding_tables: vec![],
        pending_token: None,
        tuned_bindings: vec![],
    });
    let mut vision_manifest = manifest.clone();
    vision_manifest.graphs.push(crate::execution::GraphDescriptor {
        name: "vision-1-1".into(),
        kind: GraphKind::Vision,
        batch_capacity: 1,
        token_capacity: 1,
        packed_token_capacity: 0,
        prefill_capacity: 0,
        draft_tokens: 0,
        confidence_width: 0,
        sampling_mode: crate::execution::SamplingMode::General,
        handle: 0,
        input_bindings: vec![crate::execution::InputBinding {
            buffer_name: "request_gain".into(),
            host_offset: 0,
            nbytes: config.limits.request_capacity() * 4,
        }],
        tuned_bindings: vec![],
        estimated_duration_ns: 1000,
    });
    let error = on_vision
        .contract
        .validate(&vision_manifest)
        .unwrap_err()
        .to_string();
    assert!(error.contains("text forward graphs"), "{error}");

    let mut duplicate = config.contract.clone();
    duplicate
        .core_parameters
        .push(duplicate.core_parameters[0].clone());
    assert!(duplicate.validate(&manifest).is_err());

    let mut non_core_parameter = config.contract.clone();
    non_core_parameter.graphs.iter_mut().for_each(|graph| {
        if let Some(binding) = graph.inputs.first_mut() {
            binding.parameter = "undeclared".into();
        }
    });
    assert!(non_core_parameter.validate(&manifest).is_err());
}

#[test]
fn core_parameters_pack_sparse_permuted_rows_and_preserve_prefix_values() {
    let mut config = config();
    config.contract.core_parameters = vec![CoreParameter {
        name: "gain".into(),
        default_value: 0.25,
        range: None,
    }];
    bind_text_forward_core_parameters(
        &mut config.contract,
        &[("request_gain", "gain")],
        InputIndexing::SubmissionRow,
    );
    let manifest = manifest(&config);
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    let spec = RequestSpec {
        message_boundaries: vec![],
        prompt: vec![7; 4],
        conditioning: vec![],
        max_new_tokens: 2,
        grammar_constrained: false,
        prompt_logprobs: false,
        growable_output: false,
        preserve_message_anchor: false,
    };
    let requests = [0.125f32, 0.25, 0.5, 0.75]
        .into_iter()
        .map(|gain| {
            let parameters = std::collections::BTreeMap::from([("gain".into(), gain)]);
            let plan = scheduler
                .plan_admission_with_core_parameters(&spec, &parameters)
                .unwrap();
            let handle = scheduler
                .admit_planned(spec.clone(), plan, None)
                .unwrap()
                .handle;
            assert_eq!(scheduler.request(handle).unwrap().core_parameters(), &parameters);
            (handle, parameters)
        })
        .collect::<Vec<_>>();
    for index in [0, 2] {
        scheduler.cancel(requests[index].0).unwrap();
    }

    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    for index in [1, 3] {
        let handle = requests[index].0;
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: requests[index].1.clone(),
            max_new_tokens: 2,
            prompt: vec![7; 4],
            data: PromptData {
                positions: (0..4).map(|position| [position; 3]).collect(),
                vision_token_indices: vec![-1; 4],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
    }
    let step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Decode,
        batch_capacity: 4,
        token_capacity: 1,
        packed_token_capacity: 0,
        mixed: None,
        requires_feedback: true,
        lanes: [3, 1]
            .map(|index| crate::scheduler::ScheduledLane {
                request: requests[index].0,
                start_position: 0,
                tokens: 1,
            })
            .into(),
    };

    for indexing in [
        InputIndexing::SubmissionRow,
        InputIndexing::ActiveRow,
        InputIndexing::RequestRow,
    ] {
        let mut indexed_config = config.clone();
        for graph in &mut indexed_config.contract.graphs {
            if let Some(binding) = graph
                .inputs
                .iter_mut()
                .find(|binding| binding.buffer == "request_gain")
            {
                binding.indexing = indexing;
            }
        }
        let mut inputs = Inputs::new(&indexed_config, &manifest).unwrap();
        admissions[3]
            .as_mut()
            .unwrap()
            .core_parameters
            .insert("gain".into(), 0.5);
        assert!(
            pack_inputs(&mut inputs, &indexed_config, &scheduler, &step, &admissions).is_err()
        );
        admissions[3]
            .as_mut()
            .unwrap()
            .core_parameters
            .insert("gain".into(), 0.75);
        pack_inputs(&mut inputs, &indexed_config, &scheduler, &step, &admissions).unwrap();

        let uploads = inputs
            .uploads()
            .into_iter()
            .filter(|upload| upload.buffer == "request_gain")
            .collect::<Vec<_>>();
        assert_eq!(
            uploads.len(),
            if matches!(indexing, InputIndexing::SubmissionRow | InputIndexing::ActiveRow) {
                1
            } else {
                2
            }
        );
        let mut actual = vec![0xa5; config.limits.request_capacity() * 4];
        for upload in uploads {
            let end = upload.offset + upload.bytes.len();
            actual[upload.offset..end].copy_from_slice(upload.bytes);
        }
        let mut expected = vec![0xa5; actual.len()];
        let destinations = match indexing {
            InputIndexing::SubmissionRow => {
                expected.fill(0);
                [0, 1]
            }
            InputIndexing::ActiveRow => [0, 1],
            InputIndexing::RequestRow => [3, 1],
            InputIndexing::Scalar | InputIndexing::PackedToken => unreachable!(),
        };
        for (destination, value) in destinations.into_iter().zip([0.75f32, 0.25]) {
            expected[destination * 4..(destination + 1) * 4]
                .copy_from_slice(&value.to_le_bytes());
        }
        assert_eq!(actual, expected, "{indexing:?}");
    }
}

#[test]
fn admission_histogram_seed_and_partial_page_uploads_preserve_native_semantics() {
    let config = config();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&self::manifest(&config).graphs)
        .unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7; 65],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters {
            seed: u64::MAX,
            temperature: 1.,
            ..Default::default()
        },
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: vec![7; 65],
        data: PromptData {
            positions: (0..65).map(|p| [p; 3]).collect(),
            vision_token_indices: vec![-1; 65],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    admissions[0].as_ref().unwrap().validate(&config).unwrap();
    let mut inputs = Inputs::new(&config, &manifest(&config)).unwrap();
    let mut device_state_rows = vec![0xa5; config.limits.request_capacity() * 64];
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert_state_bindings(&inputs, &scheduler, &step, &mut device_state_rows);
    let uploads = inputs.uploads();
    let seed = uploads
        .iter()
        .find(|u| u.buffer == "admission_seed_bits")
        .unwrap();
    assert_eq!(seed.bytes, &[255; 8]);
    let histogram = uploads
        .iter()
        .find(|u| u.buffer == "admission_histogram")
        .unwrap();
    assert_eq!(
        i32::from_le_bytes(histogram.bytes[28..32].try_into().unwrap()),
        65
    );
    for ignore_eos in [false, true, false] {
        admissions[0].as_mut().unwrap().ignore_eos = ignore_eos;
        crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
        assert!(
            !inputs.uploads().iter().any(|u| u.buffer == "request_state_rows"),
            "unchanged request_state_rows slot should be elided on repeat packs"
        );
        assert_state_bindings(&inputs, &scheduler, &step, &mut device_state_rows);
        let uploads = inputs.uploads();
        let count = uploads
            .iter()
            .find(|upload| upload.buffer == "admission_eos_count")
            .unwrap();
        assert_eq!(
            i32::from_le_bytes(count.bytes.try_into().unwrap()),
            if ignore_eos { 0 } else { 2 }
        );
        let ids = uploads
            .iter()
            .find(|upload| upload.buffer == "admission_eos_token_ids")
            .unwrap();
        assert_eq!(
            i64::from_le_bytes(ids.bytes[..8].try_into().unwrap()),
            248046
        );
        assert_eq!(config.eos_token_ids, [248046, 248044]);
    }
    let mut initialized = vec![CompletionRecord::default(); 4];
    initialized[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &initialized, Default::default())
        .unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert_state_bindings(&inputs, &scheduler, &step, &mut device_state_rows);
    assert_eq!(
        inputs
            .uploads()
            .iter()
            .find(|u| u.buffer == "page_tables")
            .unwrap()
            .bytes
            .len(),
        8
    );
    let mut records = vec![CompletionRecord::default(); 4];
    records[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 2,
        consumed_tokens: 65,
        generated_tokens: 1,
        token_id: 9,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(2), &records, Default::default())
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(4)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert_state_bindings(&inputs, &scheduler, &step, &mut device_state_rows);
    assert!(!inputs.uploads().iter().any(|u| u.buffer == "request_state_rows"));
    assert!(!inputs.uploads().iter().any(|u| u.buffer == "page_tables"));
    assert!(
        !inputs
            .uploads()
            .iter()
            .any(|u| u.buffer == "token_ids" || u.buffer == "admission_histogram")
    );
}

#[test]
#[cfg(any(feature = "runtime-core", feature = "frontend"))]
fn large_prefill_uploads_preserve_token_position_and_image_indices_without_tail_padding() {
    let mut config = config();
    let image_contract: PreparedContract =
        serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json")).unwrap();
    config.contract.vision = image_contract.vision;
    config.contract.frontend = image_contract.frontend;
    config.limits.max_sequence_tokens = 8192;
    config.prepared_sequence_tokens = 8192;
    config.limits.prefill_chunk_size = 4096;
    config.limits.pages = 128;
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&self::manifest(&config).graphs)
        .unwrap();
    let prompt: Vec<u32> = (0..4113).collect();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: prompt.clone(),
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 4,
        data: PromptData {
            positions: prompt.iter().map(|&token| [token as i64; 3]).collect(),
            vision_token_indices: prompt
                .iter()
                .map(|&token| if token % 2 == 0 { token as i32 } else { -1 })
                .collect(),
            ..Default::default()
        },
        prompt,
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &records, Default::default())
        .unwrap();
    let mut inputs = Inputs::new(&config, &manifest(&config)).unwrap();
    let mut device_state_rows = vec![0xa5; config.limits.request_capacity() * 64];
    for (sequence, start, count, capacity) in [(2, 0, 4096, 4096), (3, 4096, 17, 4096)] {
        let step = scheduler.plan().unwrap();
        assert_eq!(
            (step.lanes[0].tokens, step.token_capacity),
            (count, capacity)
        );
        scheduler.commit(&step, Fence(sequence)).unwrap();
        crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
        assert_state_bindings(&inputs, &scheduler, &step, &mut device_state_rows);
        let uploads = inputs.uploads();
        let bytes = |name| {
            uploads
                .iter()
                .find(|upload| upload.buffer == name)
                .unwrap()
                .bytes
        };
        let tokens: Vec<u8> = (start..start + count)
            .flat_map(|id| (id as i64).to_le_bytes())
            .collect();
        let positions: Vec<u8> = (start..start + count)
            .flat_map(|id| [id as i64; 3])
            .flat_map(i64::to_le_bytes)
            .collect();
        let image_indices: Vec<u8> = (start..start + count)
            .map(|id| if id % 2 == 0 { id as i32 } else { -1 })
            .flat_map(i32::to_le_bytes)
            .collect();
        assert_eq!(bytes("token_ids"), tokens);
        assert_eq!(bytes("prefill_positions"), positions);
        assert_eq!(bytes("vision_token_indices"), image_indices);
        assert_eq!(bytes("vision_feature_slot"), (-1i32).to_le_bytes());
        records[handle.slot as usize] = CompletionRecord {
            generation: handle.generation as i64,
            submission_sequence: sequence as i64,
            consumed_tokens: (start + count) as i64,
            generated_tokens: i64::from(sequence == 3),
            token_id: if sequence == 3 { 77 } else { -1 },
            status: 1,
            ..Default::default()
        };
        scheduler
            .complete(Fence(sequence), &records, Default::default())
            .unwrap();
    }
}

#[test]
fn admission_rejects_nonfinite_parameters_and_inconsistent_positions() {
    assert!(
        SamplingParameters {
            temperature: f32::NAN,
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        SamplingParameters {
            top_p: f32::from_bits(1),
            ..Default::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        SamplingParameters {
            temperature: 1.,
            top_k: -1,
            ..Default::default()
        }
        .validate()
        .is_ok()
    );
}

fn assert_state_bindings(
    inputs: &Inputs,
    scheduler: &RequestScheduler,
    step: &crate::scheduler::ScheduledStep,
    device_state_rows: &mut [u8],
) {
    for upload in inputs
        .uploads()
        .into_iter()
        .filter(|upload| upload.buffer == "request_state_rows")
    {
        device_state_rows[upload.offset..upload.offset + upload.bytes.len()]
            .copy_from_slice(upload.bytes);
    }
    for lane in &step.lanes {
        let request = scheduler.request(lane.request).unwrap();
        let start = lane.request.slot as usize * 64;
        let rows: Vec<_> = device_state_rows[start..start + 64]
            .chunks_exact(8)
            .map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        assert_eq!(rows.len(), 8);
        assert_eq!(rows[0], request.state_slot.0 as i64);
        for column in 0..scheduler.execution_rows() {
            assert_eq!(rows[column], request.state_slot.0 as i64 + column as i64);
        }
        assert!(
            rows[scheduler.execution_rows()..]
                .iter()
                .all(|row| *row == 0)
        );
    }
}

fn retain_prompt(s: &mut RequestScheduler, fence: u64) {
    let step = s.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Snapshot);
    s.commit(&step, Fence(fence)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    for lane in &step.lanes {
        let request = s.request(lane.request).unwrap();
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: request.consumed_tokens as i64,
            generated_tokens: request.generated_tokens as i64,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
    }
    s.complete(Fence(fence), &records, Default::default())
        .unwrap();
}

#[test]
fn completion_frontiers_follow_declared_history_cursor() {
    let config = config();
    let mut contract = config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Speculative)
        .unwrap()
        .clone();
    let mut record = CompletionRecord {
        consumed_tokens: 65,
        token_id: 7,
        status: 1,
        vector: Some(crate::execution::TokenVector {
            emitted_count: 1,
            tokens: vec![7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1].into(),
            draft_cache_consumed: 64,
            ..Default::default()
        }),
        ..Default::default()
    };
    validate_completion(&config, &contract, GraphKind::Speculative, &record).unwrap();
    record.vector.as_mut().unwrap().draft_cache_consumed = 65;
    assert!(validate_completion(&config, &contract, GraphKind::Speculative, &record).is_err());
    contract.draft_cursor.as_mut().unwrap().lag_tokens = 0;
    validate_completion(&config, &contract, GraphKind::Speculative, &record).unwrap();
    contract.draft_cursor = None;
    assert!(validate_completion(&config, &contract, GraphKind::Speculative, &record).is_err());
    record.vector.as_mut().unwrap().draft_cache_consumed = -1;
    validate_completion(&config, &contract, GraphKind::Speculative, &record).unwrap();
    record.vector.as_mut().unwrap().tokens[0] = config.contract.vocabulary as i64;
    assert!(validate_completion(&config, &contract, GraphKind::Speculative, &record).is_err());
}

#[test]
fn invalid_sources_and_storage_views_reject_before_packing() {
    let config = config();
    let manifest = manifest(&config);
    for mutate in [
        (|c: &mut PreparedContract| c.graphs[0].inputs[0].source = ValueSource::PendingToken)
            as fn(&mut PreparedContract),
        |c| c.graphs[0].inputs[0].indexing = InputIndexing::Scalar,
        |c| c.graphs[0].state[0].view.nbytes = 33,
        |c| c.graphs[0].state[0].view.stride = 64,
        |c| c.graphs[0].state_rows_per_request = 0,
        |c| c.graphs[0].kind = GraphOperation::Vision,
        |c| c.graphs[0].inputs[0].buffer = "absent".into(),
        |c| c.cache.page_tables.clear(),
        |c| c.graphs[0].state.clear(),
    ] {
        let mut bad = config.clone();
        mutate(&mut bad.contract);
        assert!(Inputs::new(&bad, &manifest).is_err());
    }
    let mut missing_producer = config.clone();
    for graph in &mut missing_producer.contract.graphs {
        if graph.kind == GraphOperation::Init {
            graph.state.retain(|s| s.view.buffer != "pending");
        }
    }
    assert!(Inputs::new(&missing_producer, &manifest).is_err());
    for strides in [vec![], vec![usize::MAX]] {
        let mut malformed = manifest.clone();
        malformed
            .buffers
            .iter_mut()
            .find(|buffer| buffer.name == "pending")
            .unwrap()
            .strides = strides;
        assert!(Inputs::new(&config, &malformed).is_err());
    }
}

#[cfg(feature = "server")]
#[test]
fn enum_values_and_unknown_contract_fields_fail_closed() {
    let contract = testing::metadata();
    let original = serde_json::to_value(&contract).unwrap();
    for value in [0, -1, 999] {
        let mut invalid = original.clone();
        invalid["graphs"][0]["inputs"][0]["source"] = value.into();
        assert!(serde_json::from_value::<PreparedContract>(invalid).is_err());
        let mut invalid = original.clone();
        invalid["graphs"][0]["kind"] = value.into();
        assert!(serde_json::from_value::<PreparedContract>(invalid).is_err());
    }
    let mut invalid = original;
    invalid["supports_page_growth"] = true.into();
    assert!(serde_json::from_value::<PreparedContract>(invalid).is_err());
}

#[test]
fn host_feedback_is_derived_from_inputs_without_model_identity() {
    let mut config = config();
    assert!(scheduler_capabilities_with_manifest(&config, &manifest(&config)).unwrap().completion_inputs.is_empty());
    for graph in &mut config.contract.graphs {
        if graph.kind == GraphOperation::Decode {
            graph.inputs.push(testing::binding(
                "sampled_ids",
                ValueSource::PendingToken,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
            graph.pending_token = None;
        }
    }
    assert_eq!(
        scheduler_capabilities_with_manifest(&config, &manifest(&config)).unwrap().completion_inputs,
        config.contract.graphs.iter().filter(|graph| graph.kind == GraphOperation::Decode).map(|graph| {
            let descriptor = manifest(&config).graphs.into_iter().find(|descriptor| descriptor.name == graph.graph).unwrap();
            ((GraphKind::Decode, descriptor.batch_capacity, 0, 1, 0, 0), vec!["sampled_ids".to_owned()])
        }).collect::<Vec<_>>()
    );
    config.model_id = "unregistered-family".into();
    assert_eq!(
        scheduler_capabilities_with_manifest(&config, &manifest(&config)).unwrap().completion_inputs,
        config.contract.graphs.iter().filter(|graph| graph.kind == GraphOperation::Decode).map(|graph| {
            let descriptor = manifest(&config).graphs.into_iter().find(|descriptor| descriptor.name == graph.graph).unwrap();
            ((GraphKind::Decode, descriptor.batch_capacity, 0, 1, 0, 0), vec!["sampled_ids".to_owned()])
        }).collect::<Vec<_>>()
    );
}

#[test]
fn packing_follows_value_bindings_after_buffers_and_model_are_renamed() {
    let config = config();
    let manifest = manifest(&config);
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&manifest.graphs)
        .unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7; 65],
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: true,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters {
            seed: u64::MAX,
            ..Default::default()
        },
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: vec![7; 65],
        data: PromptData {
            positions: (0..65).map(|p| [p; 3]).collect(),
            ..Default::default()
        },
        grammar: AdmissionGrammar::Masked(vec![i32::MIN; config.contract.vocabulary.div_ceil(32)]),
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    let mut original = Inputs::new(&config, &manifest).unwrap();
    pack_inputs(&mut original, &config, &scheduler, &step, &admissions).unwrap();
    let rename = |name: &str| format!("prepared_{name}");
    let mut changed = config.clone();
    changed.model_id = "independent-recipe".into();
    for graph in &mut changed.contract.graphs {
        for input in &mut graph.inputs {
            input.buffer = rename(&input.buffer);
        }
        for state in &mut graph.state {
            state.view.buffer = rename(&state.view.buffer);
        }
        if let Some(cursor) = &mut graph.draft_cursor {
            cursor.state.buffer = rename(&cursor.state.buffer);
        }
        if let Some(pending) = &mut graph.pending_token {
            pending.buffer = rename(&pending.buffer);
        }
    }
    for view in &mut changed.contract.cache.page_tables {
        view.buffer = rename(&view.buffer);
    }
    for region in &mut changed.contract.cache.regions {
        region.storage.buffer = rename(&region.storage.buffer);
    }
    let mut changed_manifest = manifest.clone();
    let reserved = |name: &str| {
        matches!(
            name,
            "frame_index" | "submission_sequence" | "completion_records"
        )
    };
    for buffer in &mut changed_manifest.buffers {
        if !reserved(&buffer.name) {
            buffer.name = rename(&buffer.name);
        }
    }
    for graph in &mut changed_manifest.graphs {
        for binding in &mut graph.input_bindings {
            if !reserved(&binding.buffer_name) {
                binding.buffer_name = rename(&binding.buffer_name);
            }
        }
    }
    let mut renamed = Inputs::new(&changed, &changed_manifest).unwrap();
    pack_inputs(&mut renamed, &changed, &scheduler, &step, &admissions).unwrap();
    let expected: Vec<_> = original
        .uploads()
        .iter()
        .map(|u| (rename(u.buffer), u.offset, u.bytes.to_vec()))
        .collect();
    let actual: Vec<_> = renamed
        .uploads()
        .iter()
        .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn legacy_copy_bindings_pack_neutral_sentinels_without_copy_proposals() {
    let mut config = config();
    config.speculative_widths = (1..=8).collect();
    config.speculative_fixed_width = Some(8);
    add_copy_inputs(&mut config);
    let mut manifest = manifest(&config);
    manifest
        .graphs
        .retain(|graph| graph.kind != GraphKind::Prefill || graph.batch_capacity == 1);
    for (index, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }
    catalog::validate(&config, &manifest).unwrap();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    scheduler
        .enable_speculation(&config.speculative_widths)
        .unwrap();
    scheduler.fixed_speculative_width(Some(8)).unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: vec![7; 65],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();
    let mut completed = vec![CompletionRecord::default(); 4];
    completed[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        token_id: -1,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &completed, Default::default())
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[0] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 16,
        prompt: vec![7; 65],
        data: PromptData {
            positions: (0..65).map(|p| [p; 3]).collect(),
            vision_token_indices: vec![-1; 65],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(2)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    completed[0] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 2,
        consumed_tokens: 65,
        generated_tokens: 1,
        token_id: 7,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(2), &completed, Default::default())
        .unwrap();
    retain_prompt(&mut scheduler, 3);
    let step = scheduler.plan().unwrap();
    assert_eq!(step.kind, GraphKind::Speculative);
    assert_eq!(step.token_capacity, 8);
    scheduler.commit(&step, Fence(4)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let uploads = inputs.uploads();
    let bytes = |name| uploads.iter().find(|u| u.buffer == name).unwrap().bytes;
    let i64s = |name| {
        bytes(name)
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    let i32s = |name| {
        bytes(name)
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>()
    };
    assert_eq!(i64s("copy_token_ids"), [-1; 7]);
    assert_eq!(i32s("copy_token_count"), [0]);
    assert_eq!(i64s("copy_expected_consumed"), [-1]);
    assert_eq!(i64s("copy_generation"), [0]);
    assert_eq!(i32s("copy_grammar_mask_count"), [0]);
    assert!(!uploads.iter().any(|u| u.buffer == "copy_grammar_mask"));
}

fn add_copy_inputs(config: &mut ModelConfig) {
    use InputIndexing::RequestRow;
    use ValueSource::*;
    for graph in &mut config.contract.graphs {
        if graph.kind != GraphOperation::Speculative {
            continue;
        }
        for (name, source) in [
            ("copy_token_ids", CopyTokenIds),
            ("copy_token_count", CopyTokenCount),
            ("copy_expected_consumed", CopyConsumedTokens),
            ("copy_generation", CopyGeneration),
            ("copy_grammar_mask", CopyGrammarMask),
            ("copy_grammar_mask_count", CopyGrammarCount),
        ] {
            graph
                .inputs
                .push(testing::binding(name, source, RequestRow, 0, 0));
        }
    }
}

#[test]
fn mixed_native_uploads_pack_prompt_after_the_decode_extent_and_sample_only_eligible_rows() {
    for width in [1, 3] {
        let mut config = config();
        if width > 1 {
            config.speculative_widths = vec![1, 3];
        }
        let m = mixed_manifest(&mut config, width);
        let mut scheduler = RequestScheduler::new(
            config.identity,
            config.limits,
            scheduler_capabilities(&config),
        )
        .unwrap();
        scheduler
            .enable_speculation(&config.speculative_widths)
            .unwrap();
        scheduler
            .mixed_graphs(&[(2, width, 64), (2, width, 128)])
            .unwrap();
        scheduler.measured_graph_durations(&m.graphs).unwrap();
        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
        let mut admit = |scheduler: &mut RequestScheduler, count: usize, token: u32| {
            let prompt = vec![token; count];
            let h = scheduler
                .admit(RequestSpec {
                    prompt: prompt.clone(),
                    message_boundaries: vec![],
                    conditioning: vec![],
                    max_new_tokens: 16,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap();
            admissions[h.slot as usize] = Some(Admission {
                handle: h,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 16,
                prompt,
                data: PromptData {
                    positions: (0..count).map(|p| [p as i64; 3]).collect(),
                    vision_token_indices: vec![-1; count],
                    ..Default::default()
                },
                grammar: AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
            h
        };
        let d = admit(&mut scheduler, 65, 7);
        for (fence, kind, consumed, generated, token) in [
            (1, GraphKind::Init, 0, 0, -1),
            (2, GraphKind::Prefill, 65, 1, 7),
        ] {
            let plan = scheduler.phase_plan(kind, Some(d));
            scheduler.commit(&plan, Fence(fence)).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            records[d.slot as usize] = CompletionRecord {
                generation: d.generation as i64,
                submission_sequence: fence as i64,
                consumed_tokens: consumed,
                generated_tokens: generated,
                token_id: token,
                status: 1,
                ..Default::default()
            };
            scheduler
                .complete(Fence(fence), &records, Default::default())
                .unwrap();
        }
        retain_prompt(&mut scheduler, 3);
        let p = admit(&mut scheduler, 129, 11);
        let init = scheduler.phase_plan(GraphKind::Init, Some(p));
        scheduler.commit(&init, Fence(4)).unwrap();
        let mut records = vec![CompletionRecord::default(); 4];
        records[p.slot as usize] = CompletionRecord {
            generation: p.generation as i64,
            submission_sequence: 4,
            token_id: -1,
            status: 1,
            ..Default::default()
        };
        scheduler
            .complete(Fence(4), &records, Default::default())
            .unwrap();
        let plan = scheduler.plan().unwrap();
        assert_eq!(plan.kind, GraphKind::Mixed);
        assert_eq!(plan.mixed.as_ref().unwrap().prefill_row, Some(1));
        scheduler.commit(&plan, Fence(5)).unwrap();
        let mut inputs = Inputs::new(&config, &m).unwrap();
        crate::model::pack_inputs(&mut inputs, &config, &scheduler, &plan, &admissions).unwrap();
        let uploads = inputs.uploads();
        let integers = |name: &str| {
            uploads
                .iter()
                .find(|u| u.buffer == name)
                .unwrap()
                .bytes
                .chunks_exact(4)
                .map(|v| i32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(integers("prefill_row"), [1]);
        assert_eq!(integers("vision_feature_slot"), [-1]);
        assert_eq!(integers("query_lengths"), [width as i32, 64, 0, 0]);
        assert_eq!(integers("sample_enabled"), [1, 0, 0, 0]);
        assert_eq!(
            uploads
                .iter()
                .filter(|u| u.buffer == "query_lengths")
                .count(),
            1
        );
        for (name, bytes_per_token) in [
            ("token_ids", 8),
            ("prefill_positions", 24),
            ("vision_token_indices", 4),
        ] {
            let upload = uploads.iter().find(|u| u.buffer == name).unwrap();
            assert_eq!(upload.offset, width * bytes_per_token);
            assert_eq!(upload.bytes.len(), 64 * bytes_per_token);
        }
        let tokens = uploads.iter().find(|u| u.buffer == "token_ids").unwrap();
        assert!(
            tokens
                .bytes
                .chunks_exact(8)
                .all(|v| i64::from_le_bytes(v.try_into().unwrap()) == 11)
        );
        let mut wrong = (*plan).clone();
        wrong.mixed.as_mut().unwrap().prefill_row = Some(0);
        assert!(
            crate::model::pack_inputs(&mut inputs, &config, &scheduler, &wrong, &admissions)
                .is_err()
        );
    }
}

fn mixed_manifest(config: &mut ModelConfig, width: usize) -> crate::execution::ExecutionManifest {
    use crate::execution::{BufferDescriptor, Dtype, GraphDescriptor, InputBinding, SamplingMode};
    let mut manifest = manifest(config);
    let address = manifest
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap()
        .next_multiple_of(8);
    manifest.buffers.push(BufferDescriptor {
        name: "prefill_row".into(),
        address,
        nbytes: 4,
        dtype: Dtype::Int32,
        shape: vec![1],
        strides: vec![1],
    });
    let mut bindings = manifest
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill)
        .unwrap()
        .input_bindings
        .clone();
    bindings.push(InputBinding {
        buffer_name: "prefill_row".into(),
        host_offset: manifest.input_frame_bytes,
        nbytes: 4,
    });
    manifest.input_frame_bytes += 8;
    let prefill = config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Prefill)
        .unwrap()
        .clone();
    let decode = config
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Decode)
        .unwrap()
        .clone();
    for capacity in [64, 128] {
        let name = format!("mixed-{capacity}");
        let mut semantics = prefill.clone();
        semantics.graph = name.clone();
        semantics.kind = GraphOperation::Mixed;
        semantics.pending_token = decode.pending_token.clone();
        semantics.inputs.push(testing::binding(
            "prefill_row",
            ValueSource::PrefillRow,
            InputIndexing::Scalar,
            0,
            -1,
        ));
        config.contract.graphs.push(semantics);
        manifest.graphs.push(GraphDescriptor { tuned_bindings: vec![], confidence_width: 0, draft_tokens: 0,
            packed_token_capacity: 0,
            name,
            kind: GraphKind::Mixed,
            sampling_mode: SamplingMode::General,
            handle: manifest.graphs.len() + 1,
            batch_capacity: 2,
            token_capacity: width,
            prefill_capacity: capacity,
            estimated_duration_ns: if capacity == 64 { 1 } else { 10_000_000 },
            input_bindings: bindings.clone(),
        });
    }
    manifest
}

#[test]
fn state_transfer_and_resume_upload_fixture() {
    let config = config();
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    let mut manifest = manifest(&config);
    // Keep transfer copies within the default checkpoint work allowance.
    for graph in &mut manifest.graphs {
        if graph.kind == GraphKind::Snapshot {
            graph.estimated_duration_ns = 1;
        }
    }
    scheduler.prefill_graphs(&[config.limits.prefill_chunk_size]).unwrap();
    scheduler.measured_graph_durations(&manifest.graphs).unwrap();
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    let mut device_state_rows = vec![0xa5; config.limits.request_capacity() * 64];
    for cycle in 0..2 {
        let prompt = vec![7; 64];
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: prompt.clone(),
                conditioning: vec![],
                max_new_tokens: 2,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let mut admissions: [_; 4] = std::array::from_fn(|_| None);
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 2,
            prompt,
            data: PromptData {
                positions: (0..64).map(|i| [i, i + 1, i + 2]).collect(),
                vision_token_indices: vec![-1; 64],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        for (offset, kind, consumed, generated, token, status) in if cycle == 0 {
            vec![
                (1, GraphKind::Init, 0, 0, -1, 1),
                (2, GraphKind::Prefill, 64, 1, 7, 1),
                (3, GraphKind::Snapshot, 64, 1, -1, 1),
                (4, GraphKind::Decode, 65, 2, 8, 2),
                (5, GraphKind::Snapshot, 65, 2, -1, 1),
            ]
        } else {
            vec![
                (1, GraphKind::Restore, 64, 0, -1, 1),
                (2, GraphKind::Resume, 64, 1, 7, 1),
                (3, GraphKind::Decode, 65, 2, 8, 2),
                (4, GraphKind::Snapshot, 65, 2, -1, 1),
            ]
        } {
            let fence = Fence(cycle * 5 + offset);
            let step = scheduler.plan().unwrap_or_else(|| {
                let request = scheduler.request(handle).unwrap();
                panic!("missing {kind:?} in cycle {cycle}: phase {:?}, accounting {:?}",
                    request.phase, request.checkpoint_accounting());
            });
            assert_eq!(step.kind, kind);
            scheduler.commit(&step, fence).unwrap();
            crate::model::pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions)
                .unwrap();
            assert_state_bindings(&inputs, &scheduler, &step, &mut device_state_rows);
            assert!(!inputs.uploads().is_empty());
            if matches!(
                kind,
                GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
            ) {
                let uploads = inputs.uploads();
                let values = |name| {
                    uploads
                        .iter()
                        .find(|u| u.buffer == name)
                        .unwrap()
                        .bytes
                        .chunks_exact(8)
                        .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(values("state_expected_consumed"), [consumed, -1, -1, -1]);
                if kind == GraphKind::Snapshot {
                    assert_eq!(values("state_source_slots"), [1, 0, 0, 0]);
                    assert_eq!(
                        values("state_destination_slots")[0],
                        scheduler
                            .snapshot_slot(
                                scheduler.request(handle).unwrap().snapshot_destination()
                            )
                            .0 as i64
                    );
                }
            }
            let mut records = vec![CompletionRecord::default(); 4];
            records[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: consumed,
                generated_tokens: generated,
                token_id: token,
                status,
                ..Default::default()
            };
            let mut timing = crate::execution::ExecutionTiming::default();
            timing.gpu_ns[0] = Some(step.estimated_duration_ns());
            scheduler.complete(fence, &records, timing).unwrap();
        }
        scheduler.finish(handle).unwrap();
    }
}

#[cfg(feature = "images")]
#[test]
fn vision_upload_selects_source_image_independently_of_destination_feature_offset() {
    use crate::frontend::images::{ImageGeometry, ProcessedImages};
    let mut config = config();
    config.contract =
        serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json")).unwrap();
    let images = ProcessedImages {
        pixel_values: (0..8 * 1536).map(|i| (i as f32 - 71.) / 32.).collect(),
        geometry: (0..2)
            .map(|_| ImageGeometry {
                height: 32,
                width: 32,
                grid_thw: [1, 2, 2],
                patches: 4,
                tokens: 1,
            })
            .collect(),
        position_ids: (0..8).map(|i| [i, i + 1]).collect(),
        interpolation_indices: (0..8).map(|i| [i, i + 1, i + 2, i + 3]).collect(),
        interpolation_weights: vec![[0.25; 4]; 8],
        cu_seqlens: vec![0, 4, 8],
    };
    for (image, destination) in [(0, 0), (1, 1), (1, 0)] {
        let staging = crate::frontend::images::packing::prepare(
            &config,
            crate::scheduler::RequestHandle {
                slot: 3,
                generation: 19,
            },
            &images,
            image,
            destination,
        )
        .unwrap();
        let uploads = staging.uploads();
        assert_eq!(
            uploads
                .iter()
                .find(|u| u.buffer == "vision_feature_offset")
                .unwrap()
                .bytes,
            (destination as i32).to_le_bytes()
        );
        let pixels = uploads
            .iter()
            .find(|u| u.buffer == "vision_pixel_values")
            .unwrap();
        assert_eq!(
            pixels.bytes,
            images.pixel_values[image * 4 * 1536..(image + 1) * 4 * 1536]
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
}

fn grammar_packing_fixture() -> (
    ModelConfig,
    crate::execution::ExecutionManifest,
    RequestScheduler,
    Vec<Option<Admission>>,
    crate::scheduler::ScheduledStep,
) {
    let mut config = config();
    config.limits.request_slots = 8;
    config.limits.max_active = 8;
    config.limits.pages = 256;
    config.contract.vocabulary = 129280;
    config.contract.input_vocabulary = 129280;
    let mut template = config
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == "Speculative-4-6")
        .unwrap()
        .clone();
    template.graph = "Speculative-8-6".into();
    template.inputs.push(super::testing::binding(
        "pending_input_ids",
        ValueSource::PendingToken,
        InputIndexing::SubmissionRow,
        0,
        0,
    ));
    config.contract.graphs.push(template.clone());
    let mut manifest = manifest(&config);
    let descriptor = manifest
        .graphs
        .iter()
        .find(|g| g.name == template.graph)
        .unwrap()
        .clone();
    for (kind, operation, name) in [
        (GraphKind::Decode, GraphOperation::Decode, "proposal8x6"),
    ] {
        let mut contract = template.clone();
        contract.graph = name.into();
        contract.kind = operation;
        config.contract.graphs.push(contract);
        let mut graph = descriptor.clone();
        graph.name = name.into();
        graph.kind = kind;
        graph.draft_tokens = 0;
        graph.token_capacity = 1;
        graph.packed_token_capacity = 0;
        manifest.graphs.push(graph);
    }
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    let mut admissions = Vec::new();
    let mut lanes = Vec::new();
    for _ in 0..8 {
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: vec![7; 66],
                conditioning: vec![],
                max_new_tokens: 512,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions.push(Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 512,
            prompt: vec![7; 66],
            data: PromptData::default(),
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        }));
        lanes.push(crate::scheduler::ScheduledLane {
            request: handle,
            start_position: 0,
            tokens: 3,
        });
    }
    let step = crate::scheduler::ScheduledStep { draft_tokens: 0,
        kind: GraphKind::Decode,
        batch_capacity: 8,
        token_capacity: 1,
        packed_token_capacity: 0,
        mixed: None,
        requires_feedback: true,
        lanes,
    };
    (config, manifest, scheduler, admissions, step)
}

#[test]
fn grammar_mask_packing_preserves_bits_row_layout_and_transitions() {
    use InputIndexing::*;
    let (config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
    step.lanes = [6, 1, 3].map(|slot| step.lanes[slot].clone()).into();
    let words = config.contract.vocabulary.div_ceil(32);
    for indexing in [RequestRow, ActiveRow, SubmissionRow] {
        let mut config = config.clone();
        for graph in &mut config.contract.graphs {
            for binding in &mut graph.inputs {
                if binding.buffer == "sampling_grammar_mask" {
                    binding.indexing = indexing;
                }
            }
        }
        for kind in [GraphKind::Decode, GraphKind::Speculative] {
            step.kind = kind;
            step.token_capacity = if kind == GraphKind::Speculative { 6 } else { 1 };
            step.draft_tokens = if kind == GraphKind::Speculative { 5 } else { 0 };
            step.packed_token_capacity = if kind == GraphKind::Speculative { 48 } else { 0 };
            let mut inputs = Inputs::new(&config, &manifest).unwrap();
            // Graph inputs persist between submissions; uploads only change what they cover.
            let mut actual = vec![0xa5; 8 * words * 4];
            let mut expected =
                vec![if indexing == SubmissionRow { 0 } else { 0xa5 }; actual.len()];
            for round in 0..6 {
                if indexing == SubmissionRow {
                    // Submission rows are repacked in full with every step.
                    actual.fill(0xa5);
                    expected.fill(0);
                }
                for (slot, admission) in admissions.iter_mut().enumerate() {
                    admission.as_mut().unwrap().grammar = match (round, slot) {
                        (0, 1) | (1, 6) => AdmissionGrammar::Masked(
                            (0..words)
                                .map(|i| [i32::MIN, i32::MAX, 0, -1][i % 4])
                                .collect(),
                        ),
                        (0, 6) => AdmissionGrammar::Masked(vec![0; words]),
                        (1, 3) => AdmissionGrammar::Masked(vec![1; words]),
                        (3, 1) => AdmissionGrammar::Masked(vec![]),
                        _ => AdmissionGrammar::Disabled,
                    };
                }
                pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
                let mut uploaded = 0;
                for upload in inputs
                    .uploads()
                    .into_iter()
                    .filter(|u| u.buffer == "sampling_grammar_mask")
                {
                    assert!(!upload.bytes.is_empty());
                    uploaded += upload.bytes.len();
                    actual[upload.offset..upload.offset + upload.bytes.len()]
                        .copy_from_slice(upload.bytes);
                }
                if round == 5 && indexing != SubmissionRow {
                    // A repeated unconstrained submission leaves the resident masks in place.
                    assert_eq!(uploaded, 0, "{indexing:?} {kind:?} round {round}");
                }
                for (row, lane) in step.lanes.iter().enumerate() {
                    let slot = lane.request.slot as usize;
                    let destination = if indexing == RequestRow { slot } else { row };
                    let mask = admissions[slot].as_ref().unwrap().grammar.mask();
                    // Empty masks leave the row untouched, including its padding.
                    if mask.is_some_and(<[i32]>::is_empty) {
                        continue;
                    }
                    for word in 0..words {
                        let value = mask.map_or(-1, |m| m[word]);
                        let offset = (destination * words + word) * 4;
                        expected[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                    }
                }
                assert_eq!(actual, expected, "{indexing:?} {kind:?} round {round}");
            }
        }
    }
}

#[test]
fn grammar_mask_cache_survives_alternating_graph_indexing() {
    for indexing in [InputIndexing::RequestRow, InputIndexing::ActiveRow] {
        let (mut config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
        for graph in &mut config.contract.graphs {
            for binding in &mut graph.inputs {
                if binding.buffer == "sampling_grammar_mask" {
                    binding.indexing = if graph.kind == GraphOperation::Speculative {
                        InputIndexing::SubmissionRow
                    } else { indexing };
                }
            }
        }
        step.lanes = [6, 1, 3].map(|slot| step.lanes[slot].clone()).into();
        let words = config.contract.vocabulary.div_ceil(32);
        let mut actual = vec![0xa5; 8 * words * 4];
        let mut inputs = Inputs::new(&config, &manifest).unwrap();
        for kind in [GraphKind::Decode, GraphKind::Speculative, GraphKind::Decode] {
            step.kind = kind;
            step.token_capacity = if kind == GraphKind::Speculative { 6 } else { 1 };
            step.draft_tokens = if kind == GraphKind::Speculative { 5 } else { 0 };
            step.packed_token_capacity = if kind == GraphKind::Speculative { 48 } else { 0 };
            for admission in admissions.iter_mut().flatten() {
                admission.grammar = if kind == GraphKind::Speculative {
                    AdmissionGrammar::Masked(vec![0; words])
                } else {
                    AdmissionGrammar::Disabled
                };
            }
            pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
            for upload in inputs.uploads().into_iter().filter(|u| u.buffer == "sampling_grammar_mask") {
                actual[upload.offset..upload.offset + upload.bytes.len()].copy_from_slice(upload.bytes);
            }
            if kind == GraphKind::Decode {
                for (row, lane) in step.lanes.iter().enumerate() {
                    let destination = if indexing == InputIndexing::RequestRow { lane.request.slot as usize } else { row };
                    assert!(actual[destination * words * 4..(destination + 1) * words * 4].iter().all(|&b| b == 0xff),
                        "{indexing:?}: graph alternation must restore unconstrained mask bytes");
                }
            }
        }
    }
}

#[test]
fn grammar_mask_cache_invalidates_other_bindings_and_graph_writes() {
    for mode in ["missing-input", "offset-input", "state-write"] {
        let (mut config, manifest, scheduler, admissions, mut step) = grammar_packing_fixture();
        let words = config.contract.vocabulary.div_ceil(32);
        let graph = config.contract.graphs.iter_mut().find(|g| g.graph == "Speculative-8-6").unwrap();
        if mode == "missing-input" {
            graph.inputs.retain(|b| b.buffer != "sampling_grammar_mask");
        } else if mode == "offset-input" {
            graph.inputs.iter_mut().find(|b| b.buffer == "sampling_grammar_mask").unwrap().value_offset = 1;
        } else {
            graph.state.push(StateAccess {
                view: StateView { buffer: "sampling_grammar_mask".into(), offset: 0, stride: words * 4, nbytes: words * 4 },
                access: StateAccessKind::Write,
            });
        }
        step.lanes = vec![step.lanes[1].clone()];
        let mut inputs = Inputs::new(&config, &manifest).unwrap();
        let mut actual = vec![0xa5; 8 * words * 4];
        for kind in [GraphKind::Decode, GraphKind::Speculative, GraphKind::Speculative, GraphKind::Decode] {
            step.kind = kind;
            step.token_capacity = if kind == GraphKind::Speculative { 6 } else { 1 };
            step.draft_tokens = if kind == GraphKind::Speculative { 5 } else { 0 };
            step.packed_token_capacity = if kind == GraphKind::Speculative { 48 } else { 0 };
            pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
            for upload in inputs.uploads().into_iter().filter(|u| u.buffer == "sampling_grammar_mask") {
                actual[upload.offset..upload.offset + upload.bytes.len()].copy_from_slice(upload.bytes);
            }
            if kind == GraphKind::Decode || mode == "state-write" {
                assert!(actual[words * 4..2 * words * 4].iter().all(|&b| b == 0xff), "{mode}: missing unconstrained upload");
            }
            if kind == GraphKind::Speculative {
                // Model execution may overwrite a destination not preserved by
                // its semantic input contract; reproduce that device write.
                actual.fill(0);
            }
        }
    }
}

#[test]
fn grammar_mask_cache_discards_unsubmitted_rows_after_pack_error() {
    let (config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
    let words = config.contract.vocabulary.div_ceil(32);
    step.lanes = [0, 7].map(|slot| step.lanes[slot].clone()).into();
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    admissions[7].as_mut().unwrap().grammar = AdmissionGrammar::Masked(vec![0; words + 1]);
    assert!(pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).is_err());
    admissions[7].as_mut().unwrap().grammar = AdmissionGrammar::Disabled;
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let uploaded: usize = inputs.uploads().iter().filter(|u| u.buffer == "sampling_grammar_mask").map(|u| u.bytes.len()).sum();
    assert_eq!(uploaded, 2 * words * 4, "the failed pack uploaded neither row");
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert!(!inputs.uploads().iter().any(|u| u.buffer == "sampling_grammar_mask"));
}

#[test]
fn grammar_enabled_unmasked_packs_enabled_with_cached_all_ones_mask_and_toggles_in_place() {
    use crate::scheduler::{ScheduledLane, ScheduledStep};

    let (config, manifest, scheduler, mut admissions, step) = grammar_packing_fixture();
    let words = config.contract.vocabulary.div_ceil(32);
    let mut inputs = Inputs::new(&config, &manifest).unwrap();

    // Non-speculative unmasked reasoning initializes `grammar_enabled = 1` with `grammar_mask = None`
    // (all-ones mask) so `Init` sets GPU `grammar_enabled[slot] = 1` while `Decode` caches the
    // all-ones mask and in-place mask toggling immediately enforces constraints.
    let h = step.lanes[0].request;
    let slot = h.slot as usize;
    admissions[slot].as_mut().unwrap().grammar = AdmissionGrammar::UnmaskedEnabled;
    let init = ScheduledStep {
        draft_tokens: 0,
        packed_token_capacity: 0,
        kind: GraphKind::Init,
        batch_capacity: 1,
        token_capacity: 1,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: h,
            start_position: 0,
            tokens: 0,
        }],
        requires_feedback: true,
    };
    pack_inputs(&mut inputs, &config, &scheduler, &init, &admissions).unwrap();
    let enabled_upload = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "admission_grammar_enabled")
        .expect("Init must upload admission_grammar_enabled");
    assert_eq!(i32::from_le_bytes(enabled_upload.bytes[..4].try_into().unwrap()), 1);
    let init_mask = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "admission_grammar_mask")
        .expect("Init must upload all-ones admission_grammar_mask");
    assert_eq!(init_mask.bytes.len(), words * 4);
    assert!(init_mask.bytes.iter().all(|&b| b == 0xff));

    // Decode step caches all-ones mask on first pack, omits upload on second pack, and uploads
    // exact constrained mask immediately when toggled in place.
    let mut decode = step;
    decode.lanes = vec![ScheduledLane {
        request: h,
        start_position: 1,
        tokens: 1,
    }];
    pack_inputs(&mut inputs, &config, &scheduler, &decode, &admissions).unwrap();
    assert!(inputs
        .uploads()
        .iter()
        .any(|u| u.buffer == "sampling_grammar_mask" && u.bytes.iter().all(|&b| b == 0xff)));
    pack_inputs(&mut inputs, &config, &scheduler, &decode, &admissions).unwrap();
    assert!(!inputs.uploads().iter().any(|u| u.buffer == "sampling_grammar_mask"));

    let mut constrained = vec![0i32; words];
    constrained[0] = 1 << 5;
    admissions[slot].as_mut().unwrap().grammar = AdmissionGrammar::Masked(constrained);
    pack_inputs(&mut inputs, &config, &scheduler, &decode, &admissions).unwrap();
    let mask_upload = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "sampling_grammar_mask")
        .expect("in-place mask toggle must upload constrained mask");
    assert_eq!(i32::from_le_bytes(mask_upload.bytes[..4].try_into().unwrap()), 1 << 5);

    // Toggling back to unmasked reasoning re-uploads all-ones once and caches it again.
    admissions[slot].as_mut().unwrap().grammar = AdmissionGrammar::UnmaskedEnabled;
    pack_inputs(&mut inputs, &config, &scheduler, &decode, &admissions).unwrap();
    assert!(inputs
        .uploads()
        .iter()
        .any(|u| u.buffer == "sampling_grammar_mask" && u.bytes.iter().all(|&b| b == 0xff)));
    pack_inputs(&mut inputs, &config, &scheduler, &decode, &admissions).unwrap();
    assert!(!inputs.uploads().iter().any(|u| u.buffer == "sampling_grammar_mask"));
}

#[test]
#[cfg(any(feature = "runtime-core", feature = "frontend"))]
fn prefill_compacts_execution_feature_indices_and_preserves_admission_metadata() {
    let mut config = config();
    let image_contract: PreparedContract =
        serde_json::from_str(include_str!("../../tests/support/contracts/qwen38.json")).unwrap();
    config.contract.vision = image_contract.vision;
    config.contract.frontend = image_contract.frontend;
    let mut scheduler = RequestScheduler::new(
        config.identity,
        config.limits,
        scheduler_capabilities(&config),
    )
    .unwrap();
    scheduler
        .measured_graph_durations(&manifest(&config).graphs)
        .unwrap();
    let handle = scheduler
        .admit(RequestSpec {
            prompt: vec![7; 4],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 1,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: true,
            preserve_message_anchor: false,
        })
        .unwrap();
    scheduler
        .set_conditioned_features(handle, &[128..192])
        .unwrap();
    let canonical = vec![-1, 128, 129, -1];
    let mut admissions = std::array::from_fn::<_, 4, _>(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 1,
        prompt: vec![7; 4],
        data: PromptData {
            positions: vec![[0; 3]; 4],
            vision_token_indices: canonical.clone(),
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let init = scheduler.plan().unwrap();
    scheduler.commit(&init, Fence(1)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    records[handle.slot as usize] = CompletionRecord {
        generation: handle.generation as i64,
        submission_sequence: 1,
        status: 1,
        token_id: -1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(1), &records, Default::default())
        .unwrap();
    let prefill = scheduler.plan().unwrap();
    assert_eq!(prefill.kind, GraphKind::Prefill);
    scheduler.commit(&prefill, Fence(2)).unwrap();
    let mut inputs = Inputs::new(&config, &manifest(&config)).unwrap();
    crate::model::pack_inputs(&mut inputs, &config, &scheduler, &prefill, &admissions).unwrap();
    let uploads = inputs.uploads();
    let indices = uploads
        .iter()
        .find(|upload| upload.buffer == "vision_token_indices")
        .unwrap();
    assert_eq!(
        indices.bytes,
        [-1i32, 0, 1, -1]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        admissions[handle.slot as usize]
            .as_ref()
            .unwrap()
            .data
            .vision_token_indices,
        canonical
    );
}
include!("packed_round_tests.rs");

#[test]
fn committed_generation_cursors_require_feedback_while_unused_prompt_positions_do_not() {
    use crate::execution::{ExecutionTiming, TokenVector};
    for speculative in [false, true] {
        for source in [Some(ValueSource::ConsumedTokens), Some(ValueSource::SnapshotConsumedTokens), None] {
            let mut config = config();
            config.limits.max_active = 1;
            if speculative {
                config.speculative_widths = vec![1, 8];
                config.speculative_fixed_width = Some(8);
            }
            let kind = if speculative { GraphKind::Speculative } else { GraphKind::Decode };
            let operation = if speculative { GraphOperation::Speculative } else { GraphOperation::Decode };
            let width = if speculative { 8 } else { 1 };
            let semantics = config.contract.graphs.iter_mut().find(|graph| graph.kind == operation
                && graph.graph.split('-').nth(1) == Some("1")
                && graph.graph.split('-').nth(2) == Some(if speculative { "8" } else { "1" })).unwrap();
            assert!(semantics.pending_token.is_some());
            if let Some(source) = source {
                semantics.inputs.push(testing::binding("generation_cursor", source, InputIndexing::SubmissionRow, 0, 0));
            }
            semantics.inputs.push(testing::binding("generation_positions", ValueSource::PromptPosition, InputIndexing::PackedToken, 0, 0));
            let mut manifest = manifest(&config);
            manifest.graphs.retain(|graph| graph.batch_capacity == 1
                && if speculative { graph.kind != GraphKind::Decode
                    && (graph.kind != GraphKind::Speculative || [1, 8].contains(&graph.token_capacity)) }
                else { graph.kind != GraphKind::Speculative });
            for (index, graph) in manifest.graphs.iter_mut().enumerate() { graph.handle = index + 1; }
            let names: std::collections::HashSet<_> = manifest.graphs.iter().map(|graph| graph.name.clone()).collect();
            config.contract.graphs.retain(|graph| names.contains(&graph.graph));
            catalog::validate(&config, &manifest).unwrap();
            let mut inputs = Inputs::new(&config, &manifest).unwrap();
            let capabilities = scheduler_capabilities_with_manifest(&config, &manifest).unwrap();
            if source.is_some() {
                assert_eq!(capabilities.completion_inputs,
                    vec![((kind, 1, if speculative { 7 } else { 0 }, width, if speculative { 8 } else { 0 }, 0),
                        vec!["generation_cursor".to_owned()])]);
            } else { assert!(capabilities.completion_inputs.is_empty()); }
            let mut scheduler = RequestScheduler::new(config.identity, config.limits, capabilities).unwrap();
            if speculative {
                scheduler.enable_speculation(&config.speculative_widths).unwrap();
                scheduler.fixed_speculative_width(Some(8)).unwrap();
            }
            scheduler.measured_graph_durations(&manifest.graphs).unwrap();
            let handle = scheduler.admit(RequestSpec { message_boundaries: vec![], prompt: vec![7; 64], conditioning: vec![],
                max_new_tokens: 64, grammar_constrained: false, prompt_logprobs: false, growable_output: false, preserve_message_anchor: false }).unwrap();
            let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
            admissions[handle.slot as usize] = Some(Admission { handle, sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 64, prompt: vec![7; 64], data: PromptData {
                    positions: (0..64).map(|position| [position; 3]).collect(),
                    vision_token_indices: vec![-1; 64], ..Default::default()
                }, grammar: AdmissionGrammar::Disabled, ignore_eos: true, prompt_logprobs: false });
            let mut timing = ExecutionTiming::default();
            timing.gpu_ns[0] = Some(1000);
            let mut sequence = 0;
            let generation = loop {
                let plan = scheduler.plan().unwrap();
                if plan.kind == kind { break plan; }
                sequence += 1;
                let fence = Fence(sequence);
                let live = scheduler.request(handle).unwrap();
                let consumed = if plan.kind.is_prefill() { 64 } else { live.consumed_tokens as i64 };
                let emits = plan.kind.is_prefill() || plan.kind == GraphKind::Resume;
                let mut vector = TokenVector { emitted_count: i64::from(emits), ..Default::default() };
                if emits { vector.tokens[0] = 7; }
                let record = CompletionRecord { generation: handle.generation as i64, submission_sequence: fence.0 as i64,
                    consumed_tokens: consumed, generated_tokens: live.generated_tokens as i64 + i64::from(emits),
                    token_id: if emits { 7 } else { -1 }, status: 1, vector: Some(vector), ..Default::default() };
                scheduler.commit(&plan, fence).unwrap();
                let mut records = vec![CompletionRecord::default(); 4]; records[handle.slot as usize] = record;
                scheduler.complete(fence, &records, timing).unwrap();
            };
            scheduler.observe_execution(&generation, timing);
            let generation = scheduler.plan().unwrap();
            assert_eq!((generation.kind, generation.token_capacity), (kind, width));
            assert_eq!(scheduler.plan_requires_feedback(&generation), source.is_some());
            let before = scheduler.request(handle).unwrap();
            let (consumed, generated) = (before.consumed_tokens, before.generated_tokens);
            let fence = Fence(sequence + 1);
            scheduler.commit(&generation, fence).unwrap();
            pack_inputs(&mut inputs, &config, &scheduler, &generation, &admissions).unwrap();
            let uploads = inputs.uploads();
            assert!(!uploads.iter().any(|upload| upload.buffer == "generation_positions"));
            if source.is_some() {
                let cursor = uploads.iter().find(|upload| upload.buffer == "generation_cursor").unwrap();
                assert_eq!(i64::from_le_bytes(cursor.bytes[..8].try_into().unwrap()), consumed as i64);
                assert!(scheduler.plan().is_none());
                let mut vector = TokenVector { emitted_count: 1, verification_width: width as i64,
                    offered_drafts: generation.lanes[0].tokens as i64 - 1, ..Default::default() };
                vector.tokens[0] = 7;
                let mut records = vec![CompletionRecord::default(); 4];
                records[handle.slot as usize] = CompletionRecord { generation: handle.generation as i64,
                    submission_sequence: fence.0 as i64, consumed_tokens: consumed as i64 + 1,
                    generated_tokens: generated as i64 + 1, token_id: 7, status: 1,
                    vector: Some(vector), ..Default::default() };
                scheduler.complete(fence, &records, timing).unwrap();
                let next = scheduler.plan().unwrap();
                scheduler.commit(&next, Fence(fence.0 + 1)).unwrap();
                pack_inputs(&mut inputs, &config, &scheduler, &next, &admissions).unwrap();
                let uploads = inputs.uploads();
                let cursor = uploads.iter().find(|upload| upload.buffer == "generation_cursor").unwrap();
                assert_eq!(i64::from_le_bytes(cursor.bytes[..8].try_into().unwrap()), consumed as i64 + 1);
            } else {
                let next = scheduler.plan().unwrap();
                assert_eq!(next.lanes[0].request, handle);
                scheduler.commit(&next, Fence(fence.0 + 1)).unwrap();
            }
        }
    }
}

#[test]
fn terminal_prefill_with_committed_cursor_populates_completion_inputs_and_requires_empty_queue() {
    use crate::execution::{ExecutionTiming, TokenVector};
    for source in [
        Some(ValueSource::ConsumedTokens),
        Some(ValueSource::SnapshotConsumedTokens),
        None,
    ] {
        let mut cfg = config();
        cfg.limits.max_active = 1;
        cfg.speculative_widths.clear();
        cfg.speculative_token_capacity = 0;

        let chunk_tokens = cfg.limits.prefill_chunk_size;
        let base_contract = cfg
            .contract
            .graphs
            .iter()
            .find(|g| g.kind == GraphOperation::Prefill && g.graph == "Prefill-1-1")
            .unwrap()
            .clone();
        let mut term_contract = base_contract.clone();
        term_contract.graph = format!("TerminalPrefill-1-{chunk_tokens}");
        term_contract.kind = GraphOperation::TerminalPrefill;
        if let Some(source) = source {
            term_contract.inputs.push(testing::binding(
                "terminal_cursor",
                source,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
        cfg.contract.graphs.push(term_contract);

        let mut m = manifest(&cfg);
        m.graphs.retain(|g| {
            !matches!(
                g.kind,
                GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision
            ) && (g.kind != GraphKind::Prefill
                || (g.batch_capacity == 1 && g.token_capacity == chunk_tokens))
        });
        for (index, graph) in m.graphs.iter_mut().enumerate() {
            graph.handle = index + 1;
        }
        let names: std::collections::HashSet<_> =
            m.graphs.iter().map(|graph| graph.name.clone()).collect();
        cfg.contract
            .graphs
            .retain(|graph| names.contains(&graph.graph));
        let term_graph = m
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::TerminalPrefill)
            .unwrap()
            .clone();

        catalog::validate(&cfg, &m).unwrap();
        let mut inputs = Inputs::new(&cfg, &m).unwrap();
        let capabilities = scheduler_capabilities_with_manifest(&cfg, &m).unwrap();
        if source.is_some() {
            assert_eq!(
                capabilities.completion_inputs,
                vec![(
                    (
                        GraphKind::TerminalPrefill,
                        term_graph.batch_capacity,
                        term_graph.draft_tokens,
                        term_graph.token_capacity,
                        term_graph.packed_token_capacity,
                        term_graph.prefill_capacity,
                    ),
                    vec!["terminal_cursor".to_owned()],
                )]
            );
        } else {
            assert!(capabilities.completion_inputs.is_empty());
        }

        let prompt_len = chunk_tokens * 2;
        let mut scheduler =
            RequestScheduler::new(cfg.identity, cfg.limits, capabilities).unwrap();
        scheduler.prefill_graphs(&[chunk_tokens]).unwrap();
        scheduler.terminal_prefill_graphs(&[chunk_tokens]).unwrap();
        scheduler.measured_graph_durations(&m.graphs).unwrap();
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: vec![7; prompt_len],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt: vec![7; prompt_len],
            data: PromptData {
                positions: (0..prompt_len as i64).map(|position| [position; 3]).collect(),
                vision_token_indices: vec![-1; prompt_len],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: true,
            prompt_logprobs: false,
        });

        let mut timing = ExecutionTiming::default();
        timing.gpu_ns[0] = Some(1000);
        let mut seq = 0u64;
        // Advance past init / state ops until the first non-terminal Prefill chunk.
        let chunk0 = loop {
            let plan = scheduler.plan().unwrap();
            if plan.kind == GraphKind::Prefill {
                break plan;
            }
            seq += 1;
            let fence = Fence(seq);
            scheduler.commit(&plan, fence).unwrap();
            let mut records = vec![CompletionRecord::default(); 4];
            records[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: 0,
                generated_tokens: 0,
                token_id: -1,
                status: 1,
                vector: Some(TokenVector::default()),
                ..Default::default()
            };
            scheduler.complete(fence, &records, timing).unwrap();
        };
        assert!(!scheduler.plan_requires_feedback(&chunk0));
        assert!(!scheduler.plan_requires_empty_queue(&chunk0));
        seq += 1;
        let chunk0_fence = Fence(seq);
        scheduler.commit(&chunk0, chunk0_fence).unwrap();

        if source.is_some() {
            // While chunk 0 is in flight, TerminalPrefill binding ConsumedTokens or
            // SnapshotConsumedTokens must require an empty queue and wait for chunk 0.
            assert!(
                scheduler.plan().is_none(),
                "TerminalPrefill with {source:?} must not chain behind an in-flight Prefill chunk"
            );
            let mut records = vec![CompletionRecord::default(); 4];
            records[handle.slot as usize] = CompletionRecord {
                generation: handle.generation as i64,
                submission_sequence: chunk0_fence.0 as i64,
                consumed_tokens: chunk_tokens as i64,
                generated_tokens: 0,
                token_id: -1,
                status: 1,
                vector: Some(TokenVector::default()),
                ..Default::default()
            };
            scheduler.complete(chunk0_fence, &records, timing).unwrap();
            let tail = scheduler.plan().unwrap();
            assert_eq!(tail.kind, GraphKind::TerminalPrefill);
            assert!(scheduler.plan_requires_feedback(&tail));
            assert!(scheduler.plan_requires_empty_queue(&tail));
            seq += 1;
            scheduler.commit(&tail, Fence(seq)).unwrap();
            pack_inputs(&mut inputs, &cfg, &scheduler, &tail, &admissions).unwrap();
            let uploads = inputs.uploads();
            let cursor = uploads
                .iter()
                .find(|upload| upload.buffer == "terminal_cursor")
                .unwrap();
            assert_eq!(
                i64::from_le_bytes(cursor.bytes[..8].try_into().unwrap()),
                chunk_tokens as i64
            );
        } else {
            // Control: without completion-dependent inputs, TerminalPrefill chains behind chunk 0.
            let tail = scheduler.plan().unwrap();
            assert_eq!(tail.kind, GraphKind::TerminalPrefill);
            assert!(scheduler.plan_requires_feedback(&tail));
            assert!(!scheduler.plan_requires_empty_queue(&tail));
        }
    }
}

#[test]
fn prompt_lookahead_contract_validation_rejects_malformed_bindings() {
    let base_with_lookahead = || {
        let mut cfg = config();
        for graph in &mut cfg.contract.graphs {
            if graph.kind == GraphOperation::Prefill {
                graph.inputs.push(testing::binding(
                    "lookahead_token_ids",
                    ValueSource::PromptLookaheadToken,
                    InputIndexing::PackedToken,
                    0,
                    0,
                ));
                graph.inputs.push(testing::binding(
                    "lookahead_query_lengths",
                    ValueSource::PromptLookaheadLength,
                    InputIndexing::SubmissionRow,
                    0,
                    0,
                ));
            }
        }
        let m = manifest(&cfg);
        (cfg, m)
    };
    let (ok_cfg, ok_manifest) = base_with_lookahead();
    assert!(Inputs::new(&ok_cfg, &ok_manifest).is_ok());

    // Unpaired lookahead token without length must reject.
    let (mut bad_cfg, bad_manifest) = base_with_lookahead();
    for graph in &mut bad_cfg.contract.graphs {
        if graph.kind == GraphOperation::Prefill {
            graph
                .inputs
                .retain(|b| b.source != ValueSource::PromptLookaheadLength);
        }
    }
    assert!(Inputs::new(&bad_cfg, &bad_manifest).is_err());

    // Lookahead on a decode graph must reject.
    let mut decode_cfg = config();
    for graph in &mut decode_cfg.contract.graphs {
        if graph.kind == GraphOperation::Decode {
            graph.inputs.push(testing::binding(
                "lookahead_token_ids",
                ValueSource::PromptLookaheadToken,
                InputIndexing::PackedToken,
                0,
                0,
            ));
            graph.inputs.push(testing::binding(
                "lookahead_query_lengths",
                ValueSource::PromptLookaheadLength,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
    }
    let decode_manifest = manifest(&decode_cfg);
    assert!(Inputs::new(&decode_cfg, &decode_manifest).is_err());

    // Wrong buffer name, non-zero padding, or non-Int32 length dtype must reject.
    let (mut bad_name_cfg, _) = base_with_lookahead();
    for graph in &mut bad_name_cfg.contract.graphs {
        if let Some(b) = graph
            .inputs
            .iter_mut()
            .find(|b| b.source == ValueSource::PromptLookaheadToken)
        {
            b.buffer = "wrong_lookahead_name".into();
        }
    }
    let bad_name_manifest = manifest(&bad_name_cfg);
    assert!(Inputs::new(&bad_name_cfg, &bad_name_manifest).is_err());

    let (mut bad_pad_cfg, bad_pad_manifest) = base_with_lookahead();
    for graph in &mut bad_pad_cfg.contract.graphs {
        if let Some(b) = graph
            .inputs
            .iter_mut()
            .find(|b| b.source == ValueSource::PromptLookaheadToken)
        {
            b.padding = -1;
        }
    }
    assert!(Inputs::new(&bad_pad_cfg, &bad_pad_manifest).is_err());

    let (bad_dtype_cfg, mut bad_dtype_manifest) = base_with_lookahead();
    bad_dtype_manifest
        .buffers
        .iter_mut()
        .find(|b| b.name == "lookahead_query_lengths")
        .unwrap()
        .dtype = crate::execution::Dtype::Int64;
    assert!(Inputs::new(&bad_dtype_cfg, &bad_dtype_manifest).is_err());
}

#[test]
fn prompt_lookahead_packing_distributes_budget_across_single_multi_and_mixed_lanes() {
    use crate::scheduler::{MixedStep, ScheduledLane, ScheduledStep};

    let mut cfg = config();
    for graph in &mut cfg.contract.graphs {
        if graph.kind == GraphOperation::Prefill {
            graph.inputs.push(testing::binding(
                "lookahead_token_ids",
                ValueSource::PromptLookaheadToken,
                InputIndexing::PackedToken,
                0,
                0,
            ));
            graph.inputs.push(testing::binding(
                "lookahead_query_lengths",
                ValueSource::PromptLookaheadLength,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
    }
    let mut m = mixed_manifest(&mut cfg, 1);
    for graph in &mut cfg.contract.graphs {
        if graph.kind == GraphOperation::Mixed
            && !graph
                .inputs
                .iter()
                .any(|b| b.source == ValueSource::PromptLookaheadToken)
        {
            graph.inputs.push(testing::binding(
                "lookahead_token_ids",
                ValueSource::PromptLookaheadToken,
                InputIndexing::PackedToken,
                0,
                0,
            ));
            graph.inputs.push(testing::binding(
                "lookahead_query_lengths",
                ValueSource::PromptLookaheadLength,
                InputIndexing::SubmissionRow,
                0,
                0,
            ));
        }
    }
    for g in &mut m.graphs {
        if g.kind == GraphKind::Mixed {
            for name in ["lookahead_token_ids", "lookahead_query_lengths"] {
                if !g.input_bindings.iter().any(|b| b.buffer_name == name) {
                    let b = m.buffers.iter().find(|b| b.name == name).unwrap();
                    g.input_bindings.push(crate::execution::InputBinding {
                        buffer_name: b.name.clone(),
                        host_offset: 0,
                        nbytes: b.nbytes,
                    });
                }
            }
        }
    }
    let prefill_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity >= 2)
        .unwrap()
        .clone();
    let mixed_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Mixed && g.batch_capacity == 2 && g.prefill_capacity == 64)
        .unwrap()
        .clone();
    let mut inputs = Inputs::new(&cfg, &m).unwrap();
    let mut scheduler = RequestScheduler::new(
        cfg.identity,
        cfg.limits,
        scheduler_capabilities(&cfg),
    )
    .unwrap();
    scheduler.mixed_graphs(&[(2, 1, 64), (2, 1, 128)]).unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();

    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    let mut admit = |scheduler: &mut RequestScheduler, start_tok: u32, count: usize| {
        let prompt: Vec<u32> = (start_tok..start_tok + count as u32).collect();
        let h = scheduler
            .admit(RequestSpec {
                prompt: prompt.clone(),
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[h.slot as usize] = Some(Admission {
            handle: h,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt,
            data: PromptData {
                positions: (0..count).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; count],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        h
    };
    let a = admit(&mut scheduler, 1000, 900);
    let b = admit(&mut scheduler, 2000, 356);
    let c = admit(&mut scheduler, 3000, 64);

    let read_i32 = |uploads: &[crate::execution::Upload<'_>], name: &str| -> Vec<i32> {
        let u = uploads.iter().find(|u| u.buffer == name).unwrap();
        u.bytes
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes(chunk.try_into().unwrap()))
            .collect()
    };
    let read_i64 = |uploads: &[crate::execution::Upload<'_>], name: &str| -> Vec<i64> {
        let mut out = Vec::new();
        for u in uploads.iter().filter(|u| u.buffer == name) {
            out.extend(
                u.bytes
                    .chunks_exact(8)
                    .map(|chunk| i64::from_le_bytes(chunk.try_into().unwrap())),
            );
        }
        out
    };

    // 1. Single prefill lane (tokens=300, remaining=600, lookahead capacity=512) -> full 512 tokens.
    let single = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Prefill,
        batch_capacity: prefill_graph.batch_capacity,
        token_capacity: prefill_graph.token_capacity,
        packed_token_capacity: prefill_graph.packed_token_capacity,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: a,
            start_position: 0,
            tokens: 300,
        }],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &single, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![512, 0, 0, 0]);
    let toks = read_i64(&ups, "lookahead_token_ids");
    assert_eq!(toks, (1300i64..1812).collect::<Vec<_>>());

    // 2. Single prefill lane at tail (zero remaining) -> 0 lookahead tokens.
    let tail = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Prefill,
        batch_capacity: prefill_graph.batch_capacity,
        token_capacity: prefill_graph.token_capacity,
        packed_token_capacity: prefill_graph.packed_token_capacity,
        mixed: None,
        lanes: vec![ScheduledLane {
            request: c,
            start_position: 0,
            tokens: 64,
        }],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &tail, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![0, 0, 0, 0]);
    assert!(read_i64(&ups, "lookahead_token_ids").is_empty());

    // 3. Multi-lane prefill (two 256-token lanes, capacity=512): lane 0 caps at lane.tokens=256
    //    (not remaining=644), lane 1 caps at remaining=100.
    let multi = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Prefill,
        batch_capacity: prefill_graph.batch_capacity,
        token_capacity: prefill_graph.token_capacity,
        packed_token_capacity: prefill_graph.packed_token_capacity,
        mixed: None,
        lanes: vec![
            ScheduledLane {
                request: a,
                start_position: 0,
                tokens: 256,
            },
            ScheduledLane {
                request: b,
                start_position: 0,
                tokens: 256,
            },
        ],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &multi, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![256, 100, 0, 0]);
    let mut expected: Vec<i64> = (1256..1512).collect();
    expected.extend(2256..2356);
    assert_eq!(read_i64(&ups, "lookahead_token_ids"), expected);

    // 4. Transition `c` into decode phase and `a` into prefill phase, then pack a mixed step.
    for (fence, kind, consumed, generated, token) in [
        (1, GraphKind::Init, 0, 0, -1),
        (2, GraphKind::Prefill, 64, 1, 3000),
        (3, GraphKind::Snapshot, 64, 1, -1),
    ] {
        let plan = scheduler.phase_plan(kind, Some(c));
        scheduler.commit(&plan, Fence(fence)).unwrap();
        let mut records = vec![CompletionRecord::default(); 4];
        records[c.slot as usize] = CompletionRecord {
            generation: c.generation as i64,
            submission_sequence: fence as i64,
            consumed_tokens: consumed,
            generated_tokens: generated,
            token_id: token,
            status: 1,
            ..Default::default()
        };
        scheduler
            .complete(Fence(fence), &records, Default::default())
            .unwrap();
    }
    let init_a = scheduler.phase_plan(GraphKind::Init, Some(a));
    scheduler.commit(&init_a, Fence(4)).unwrap();
    let mut records = vec![CompletionRecord::default(); 4];
    records[a.slot as usize] = CompletionRecord {
        generation: a.generation as i64,
        submission_sequence: 4,
        token_id: -1,
        status: 1,
        ..Default::default()
    };
    scheduler
        .complete(Fence(4), &records, Default::default())
        .unwrap();
    let mixed = ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::Mixed,
        batch_capacity: mixed_graph.batch_capacity,
        token_capacity: mixed_graph.token_capacity,
        packed_token_capacity: mixed_graph.packed_token_capacity,
        mixed: Some(MixedStep {
            prefill_capacity: 64,
            prefill_row: Some(1),
            speculative: false,
        }),
        lanes: vec![
            ScheduledLane {
                request: c,
                start_position: 64,
                tokens: 1,
            },
            ScheduledLane {
                request: a,
                start_position: 0,
                tokens: 64,
            },
        ],
        requires_feedback: false,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &mixed, &admissions).unwrap();
    let ups = inputs.uploads();
    assert_eq!(read_i32(&ups, "lookahead_query_lengths"), vec![0, 512, 0, 0]);
    assert_eq!(
        read_i64(&ups, "lookahead_token_ids"),
        (1064i64..1576).collect::<Vec<_>>()
    );
}

#[test]
fn continuation_prompt_validation_permits_decoded_in_vocab_image_and_span_tokens_only_after_initial_prompt() {
    let mut cfg = config();
    cfg.contract.vocabulary = 100;
    cfg.contract.input_vocabulary = 105;
    cfg.contract.vision = VisionCapabilities {
        feature_slots: 4,
        features_per_request: 64,
        max_images: 4,
        patches_per_feature: 4,
        patch_capacities: vec![256],
    };
    cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
        feature_token: 18,
        span: None,
    });

    let positions = |len: usize| (0..len).map(|p| [p as i64; 3]).collect();

    // Initial prompt with matched image features passes strict validation.
    let initial_tokens = vec![1, 18, 18, 2];
    let initial_data = PromptData {
        positions: positions(4),
        vision_token_indices: vec![-1, 0, 1, -1],
        spans: vec![],
    };
    validate_prompt_data(&cfg, &initial_tokens, &initial_data).unwrap();

    // Initial prompt with an unindexed feature token fails strict validation.
    let unindexed_initial = PromptData {
        positions: positions(4),
        vision_token_indices: vec![-1, -1, 1, -1],
        spans: vec![],
    };
    assert!(validate_prompt_data(&cfg, &initial_tokens, &unindexed_initial).is_err());

    // Continuation appending an in-vocab feature token with index -1 passes continuation validation.
    let cont_tokens = vec![1, 18, 18, 2, 7, 18];
    let cont_data = PromptData {
        positions: positions(6),
        vision_token_indices: vec![-1, 0, 1, -1, -1, -1],
        spans: vec![],
    };
    assert!(validate_prompt_data(&cfg, &cont_tokens, &cont_data).is_err());
    validate_continuation_prompt_data(&cfg, &cont_tokens, &cont_data, 4).unwrap();

    // An Admission constructed for the continuation validates against the original prompt boundary.
    let admission = Admission {
        handle: crate::scheduler::RequestHandle {
            slot: 0,
            generation: 1,
        },
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: cont_tokens.clone(),
        data: cont_data.clone(),
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    };
    assert!(admission.validate(&cfg).is_err());
    admission.validate_continuation(&cfg, 4).unwrap();

    // Rejects unindexed feature token inside the original prompt prefix.
    let bad_prefix = PromptData {
        positions: positions(6),
        vision_token_indices: vec![-1, -1, 1, -1, -1, -1],
        spans: vec![],
    };
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &bad_prefix, 4).is_err());

    // Rejects nonnegative feature indices in the generated continuation suffix.
    let bad_suffix_index = PromptData {
        positions: positions(6),
        vision_token_indices: vec![-1, 0, 1, -1, -1, 2],
        spans: vec![],
    };
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &bad_suffix_index, 4).is_err());

    // Rejects out-of-vocabulary sentinel tokens in the generated continuation suffix.
    let oov_suffix = vec![1, 18, 18, 2, 7, 102];
    assert!(validate_continuation_prompt_data(&cfg, &oov_suffix, &cont_data, 4).is_err());

    // Rejects invalid initial_prompt_tokens boundaries.
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &cont_data, 0).is_err());
    assert!(validate_continuation_prompt_data(&cfg, &cont_tokens, &cont_data, 7).is_err());

    // Atomic image spans remain enforced in 0..initial_prompt_tokens while decoded in-vocab span
    // tokens are allowed in the continuation suffix without synthetic spans.
    cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
        feature_token: 18,
        span: Some(ImageSpan {
            start_token: 16,
            end_token: 17,
            max_tokens: 8,
            interior_tokens: vec![19],
            unscoped_tokens: vec![],
        }),
    });
    let span_tokens = vec![1, 16, 18, 19, 17, 2, 16, 18, 19, 17];
    let span_data = PromptData {
        positions: positions(10),
        vision_token_indices: vec![-1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
        spans: vec![1..5],
    };
    assert!(validate_prompt_data(&cfg, &span_tokens, &span_data).is_err());
    validate_continuation_prompt_data(&cfg, &span_tokens, &span_data, 6).unwrap();

    // Unscoped span token inside the initial prompt prefix is rejected.
    let mut bad_span_prefix = span_tokens.clone();
    bad_span_prefix[0] = 16;
    assert!(validate_continuation_prompt_data(&cfg, &bad_span_prefix, &span_data, 6).is_err());

    // Span extending into the continuation suffix is rejected.
    let bad_span_end = PromptData {
        positions: positions(10),
        vision_token_indices: vec![-1, -1, 0, -1, -1, -1, -1, -1, -1, -1],
        spans: vec![1..5, 6..10],
    };
    assert!(validate_continuation_prompt_data(&cfg, &span_tokens, &bad_span_end, 6).is_err());
}

#[test]
fn packed_prefill_contract_validation_and_multi_lane_packing() {
    let mut cfg = config();
    cfg.limits.max_active = 4;
    cfg.limits.request_slots = 4;
    cfg.limits.prefill_chunk_size = 512;
    cfg.speculative_widths.clear();
    cfg.speculative_token_capacity = 0;

    // Build a valid base catalog (B == 1 prefill + decode + lifecycle), then add packed
    // TerminalPrefill (B=4, W=128, P=512).
    let mut m = testing::manifest(&cfg);
    m.graphs.retain(|g| {
        !matches!(g.kind, GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision)
            && (g.kind != GraphKind::Prefill || g.batch_capacity == 1)
    });
    cfg.contract
        .graphs
        .retain(|g| m.graphs.iter().any(|mg| mg.name == g.graph));

    let base_prefill_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
        .unwrap()
        .clone();
    let base_prefill_contract = cfg
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == base_prefill_graph.name)
        .unwrap()
        .clone();

    // Add packed TerminalPrefill (B=4, W=128, P=512) without vision bindings.
    let mut packed_graph = base_prefill_graph.clone();
    packed_graph.name = "terminal-prefill-b4-w128-p512".into();
    packed_graph.kind = GraphKind::TerminalPrefill;
    packed_graph.handle = m.graphs.iter().map(|g| g.handle).max().unwrap_or(0) + 1;
    packed_graph.batch_capacity = 4;
    packed_graph.token_capacity = 128;
    packed_graph.packed_token_capacity = 512;
    packed_graph.input_bindings.retain(|b| {
        !matches!(
            b.buffer_name.as_str(),
            "vision_token_indices" | "vision_feature_slot"
        )
    });
    m.graphs.push(packed_graph.clone());
    // Also register a tight packed shape (B=4, W=128, P=256 < B*W) to verify aggregate P caps.
    let mut tight_packed_graph = packed_graph.clone();
    tight_packed_graph.name = "terminal-prefill-b4-w128-p256".into();
    tight_packed_graph.packed_token_capacity = 256;
    m.graphs.push(tight_packed_graph.clone());
    for (index, graph) in m.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }

    let mut packed_contract = base_prefill_contract.clone();
    packed_contract.graph = packed_graph.name.clone();
    packed_contract.kind = GraphOperation::TerminalPrefill;
    packed_contract.inputs.retain(|i| {
        !matches!(
            i.source,
            ValueSource::ImageFeatureIndex
                | ValueSource::ImageFeatureSlot
                | ValueSource::ImageLeftContext
                | ValueSource::ImageRightContext
        )
    });
    cfg.contract.graphs.push(packed_contract.clone());
    let mut tight_packed_contract = packed_contract.clone();
    tight_packed_contract.graph = tight_packed_graph.name.clone();
    cfg.contract.graphs.push(tight_packed_contract);

    catalog::validate(&cfg, &m).unwrap();

    // Pre-Contract-3 backward compatibility: neutral vision metadata bindings are accepted on
    // B >= 2 packed prefill graphs (ImageTensor remains rejected), while runtime packing still
    // rejects image-conditioned lanes and stages neutral -1/0 padding.
    for neutral_binding in [
        testing::binding(
            "vision_feature_slot",
            ValueSource::ImageFeatureSlot,
            InputIndexing::Scalar,
            0,
            -1,
        ),
        testing::binding(
            "vision_token_indices",
            ValueSource::ImageFeatureIndex,
            InputIndexing::PackedToken,
            0,
            0,
        ),
    ] {
        let mut compat_cfg = cfg.clone();
        let mut compat_m = m.clone();
        let g = compat_cfg
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == packed_graph.name)
            .unwrap();
        g.inputs.push(neutral_binding.clone());
        let buf = compat_m
            .buffers
            .iter()
            .find(|b| b.name == neutral_binding.buffer)
            .unwrap()
            .clone();
        compat_m
            .graphs
            .iter_mut()
            .find(|g| g.name == packed_graph.name)
            .unwrap()
            .input_bindings
            .push(crate::execution::InputBinding {
                buffer_name: buf.name,
                host_offset: 0,
                nbytes: buf.nbytes,
            });
        Inputs::new(&compat_cfg, &compat_m).expect(
            "neutral vision metadata binding on B >= 2 packed prefill must be accepted for compatibility",
        );
    }
    {
        let mut bad_cfg = cfg.clone();
        let mut bad_m = m.clone();
        let mut image_tensor = testing::binding(
            "vision_feature_slot",
            ValueSource::ImageTensor,
            InputIndexing::Scalar,
            0,
            0,
        );
        image_tensor.tensor = "image_pixels".into();
        bad_cfg
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == packed_graph.name)
            .unwrap()
            .inputs
            .push(image_tensor);
        let buf = bad_m
            .buffers
            .iter()
            .find(|b| b.name == "vision_feature_slot")
            .unwrap()
            .clone();
        bad_m
            .graphs
            .iter_mut()
            .find(|g| g.name == packed_graph.name)
            .unwrap()
            .input_bindings
            .push(crate::execution::InputBinding {
                buffer_name: buf.name,
                host_offset: 0,
                nbytes: buf.nbytes,
            });
        assert!(
            Inputs::new(&bad_cfg, &bad_m).is_err(),
            "expected ImageTensor on B>=2 packed prefill to be rejected"
        );
    }

    // Reject P > prefill_chunk_size in catalog::validate.
    {
        let mut over_m = m.clone();
        over_m
            .graphs
            .iter_mut()
            .find(|g| g.name == packed_graph.name)
            .unwrap()
            .packed_token_capacity = 576;
        assert!(catalog::validate(&cfg, &over_m).is_err());
    }

    // Pack 3 active lanes (finishing 64, continuing 100/200, finishing 32) + 1 inactive row.
    let mut inputs = Inputs::new(&cfg, &m).unwrap();
    let mut caps = scheduler_capabilities(&cfg);
    caps.vision.feature_slots = 4;
    caps.vision.features_per_request = 16;
    caps.vision.max_images = 1;
    caps.vision.patches_per_feature = 4;
    caps.vision.patch_capacities = vec![4];
    let mut scheduler = RequestScheduler::new(cfg.identity, cfg.limits, caps).unwrap();
    scheduler
        .prefill_graphs(&[cfg.limits.prefill_chunk_size])
        .unwrap();
    scheduler
        .packed_prefill_graphs(&[
            (GraphKind::TerminalPrefill, 4, 128, 256),
            (GraphKind::TerminalPrefill, 4, 128, 512),
        ])
        .unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();

    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    let mut admit = |start_tok: u32, len: usize| {
        let prompt: Vec<u32> = (start_tok..start_tok + len as u32).collect();
        let h = scheduler
            .admit(RequestSpec {
                prompt: prompt.clone(),
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[h.slot as usize] = Some(Admission {
            handle: h,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt,
            data: PromptData {
                positions: (0..len).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        h
    };
    let h0 = admit(1000, 64);
    let h1 = admit(2000, 200);
    let h2 = admit(3000, 32);
    let h3 = admit(4000, 128);
    drop(admit);

    let step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::TerminalPrefill,
        batch_capacity: 4,
        token_capacity: 128,
        packed_token_capacity: 512,
        mixed: None,
        lanes: vec![
            crate::scheduler::ScheduledLane { request: h0, start_position: 0, tokens: 64 },
            crate::scheduler::ScheduledLane { request: h1, start_position: 0, tokens: 100 },
            crate::scheduler::ScheduledLane { request: h2, start_position: 0, tokens: 32 },
        ],
        requires_feedback: true,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions).unwrap();
    let ups = inputs.uploads();
    let read_i32 = |name: &str| -> Vec<i32> {
        ups.iter()
            .find(|u| u.buffer == name)
            .unwrap()
            .bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let read_i64 = |name: &str| -> Vec<i64> {
        let mut out = Vec::new();
        for u in ups.iter().filter(|u| u.buffer == name) {
            out.extend(
                u.bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes(c.try_into().unwrap())),
            );
        }
        out
    };
    assert_eq!(read_i32("live_rows"), vec![3]);
    assert_eq!(read_i32("query_lengths"), vec![64, 100, 32, 0]);
    assert_eq!(read_i32("sample_enabled"), vec![1, 0, 1, 0]);
    assert_eq!(
        read_i32("row_slot_ids"),
        vec![h0.slot as i32, h1.slot as i32, h2.slot as i32, -1]
    );
    let expected_tokens: Vec<i64> = (1000i64..1064)
        .chain(2000i64..2100)
        .chain(3000i64..3032)
        .collect();
    assert_eq!(read_i64("token_ids"), expected_tokens);

    // Reject a lane exceeding W_req (128).
    let mut bad_lane = step.clone();
    bad_lane.lanes[1].tokens = 129;
    assert!(pack_inputs(&mut inputs, &cfg, &scheduler, &bad_lane, &admissions).is_err());

    // Reject aggregate packed tokens exceeding P (256) even when every lane fits W_req (128).
    let over_p = crate::scheduler::ScheduledStep {
        packed_token_capacity: 256,
        lanes: vec![
            crate::scheduler::ScheduledLane { request: h0, start_position: 0, tokens: 64 },
            crate::scheduler::ScheduledLane { request: h1, start_position: 0, tokens: 128 },
            crate::scheduler::ScheduledLane { request: h3, start_position: 0, tokens: 128 },
        ],
        ..step.clone()
    };
    over_p
        .validate_mixed()
        .expect_err("packed prefill must enforce aggregate packed token capacity");
    let err = pack_inputs(&mut inputs, &cfg, &scheduler, &over_p, &admissions)
        .expect_err("packed prefill must enforce aggregate packed token capacity");
    assert!(
        err.to_string()
            .contains("packed prefill lanes exceed their captured geometry"),
        "unexpected error: {err}"
    );

    // Reject an image-conditioned lane submitted to a B >= 2 packed prefill graph.
    scheduler.set_vision_images(h2, &[4]).unwrap();
    let err = pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions)
        .expect_err("packed prefill must reject image-conditioned lanes");
    assert!(
        err.to_string()
            .contains("packed prefill graph does not support image-conditioned lanes"),
        "unexpected error: {err}"
    );
}

#[test]
fn legacy_packed_prefill_accepts_neutral_vision_bindings_and_stages_neutral_padding() {
    let mut cfg = config();
    cfg.limits.max_active = 4;
    cfg.limits.request_slots = 4;
    cfg.limits.prefill_chunk_size = 512;
    cfg.speculative_widths.clear();
    cfg.speculative_token_capacity = 0;

    let mut m = testing::manifest(&cfg);
    m.graphs.retain(|g| {
        !matches!(g.kind, GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision)
            && (g.kind != GraphKind::Prefill || g.batch_capacity == 1)
    });
    cfg.contract
        .graphs
        .retain(|g| m.graphs.iter().any(|mg| mg.name == g.graph));

    // Add optional vision_left and vision_right packed buffers to test all four neutral vision
    // metadata ValueSources.
    let next_addr = m
        .buffers
        .iter()
        .map(|b| b.address + b.nbytes)
        .max()
        .unwrap_or(0x20000)
        .next_multiple_of(8);
    let next_host = m
        .graphs
        .iter()
        .flat_map(|g| g.input_bindings.iter())
        .map(|b| b.host_offset + b.nbytes)
        .max()
        .unwrap_or(0)
        .next_multiple_of(8);
    let packed_nbytes = cfg.limits.prefill_chunk_size * crate::execution::Dtype::Int32.size();
    for (idx, name) in ["vision_left", "vision_right"].into_iter().enumerate() {
        m.buffers.push(crate::execution::BufferDescriptor {
            name: name.into(),
            address: next_addr + idx * packed_nbytes,
            nbytes: packed_nbytes,
            dtype: crate::execution::Dtype::Int32,
            shape: vec![cfg.limits.prefill_chunk_size],
            strides: vec![1],
        });
    }

    let base_prefill_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
        .unwrap()
        .clone();
    let base_prefill_contract = cfg
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == base_prefill_graph.name)
        .unwrap()
        .clone();

    let mut packed_graph = base_prefill_graph.clone();
    packed_graph.name = "terminal_packed_prefill4x512".into();
    packed_graph.kind = GraphKind::TerminalPrefill;
    packed_graph.batch_capacity = 4;
    packed_graph.token_capacity = 512;
    packed_graph.packed_token_capacity = 512;
    for (idx, name) in ["vision_left", "vision_right"].into_iter().enumerate() {
        packed_graph.input_bindings.push(crate::execution::InputBinding {
            buffer_name: name.into(),
            host_offset: next_host + idx * packed_nbytes,
            nbytes: packed_nbytes,
        });
    }
    m.graphs.push(packed_graph.clone());
    for (index, graph) in m.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }

    let mut packed_contract = base_prefill_contract.clone();
    packed_contract.graph = packed_graph.name.clone();
    packed_contract.kind = GraphOperation::TerminalPrefill;
    packed_contract.inputs.push(testing::binding(
        "vision_left",
        ValueSource::ImageLeftContext,
        InputIndexing::PackedToken,
        0,
        0,
    ));
    packed_contract.inputs.push(testing::binding(
        "vision_right",
        ValueSource::ImageRightContext,
        InputIndexing::PackedToken,
        0,
        0,
    ));
    cfg.contract.graphs.push(packed_contract);

    // G2: pre-Contract-3 B >= 2 packed prefill graphs carrying neutral vision metadata bindings
    // must be accepted by Inputs::new.
    let mut inputs = Inputs::new(&cfg, &m)
        .expect("legacy B >= 2 packed prefill with neutral vision metadata bindings must load");

    // ImageTensor must remain rejected on B >= 2 packed prefill graphs.
    {
        let mut bad_cfg = cfg.clone();
        let mut bad_m = m.clone();
        let g = bad_cfg
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == packed_graph.name)
            .unwrap();
        let mut image_tensor = testing::binding(
            "vision_feature_slot",
            ValueSource::ImageTensor,
            InputIndexing::Scalar,
            0,
            0,
        );
        image_tensor.tensor = "image_pixels".into();
        g.inputs.push(image_tensor);
        assert!(
            Inputs::new(&bad_cfg, &bad_m).is_err(),
            "ImageTensor must remain rejected on B >= 2 packed prefill graphs"
        );
        // Wrong indexing on ImageFeatureSlot must also remain rejected.
        let mut bad_slot_cfg = cfg.clone();
        let g2 = bad_slot_cfg
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == packed_graph.name)
            .unwrap();
        for inp in &mut g2.inputs {
            if inp.source == ValueSource::ImageFeatureSlot {
                inp.indexing = InputIndexing::PackedToken;
            }
        }
        assert!(
            Inputs::new(&bad_slot_cfg, &bad_m).is_err(),
            "non-scalar ImageFeatureSlot must remain rejected on B >= 2 packed prefill graphs"
        );
        bad_m.graphs.clear();
    }

    let mut caps = scheduler_capabilities_with_manifest(&cfg, &m).unwrap();
    caps.vision.feature_slots = 4;
    caps.vision.features_per_request = 16;
    caps.vision.max_images = 1;
    caps.vision.patches_per_feature = 4;
    caps.vision.patch_capacities = vec![4];
    let mut scheduler = RequestScheduler::new(cfg.identity, cfg.limits, caps).unwrap();
    scheduler
        .prefill_graphs(&[cfg.limits.prefill_chunk_size])
        .unwrap();
    scheduler
        .packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 4, 512, 512)])
        .unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();

    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    let mut admit = |start_tok: u32, len: usize, empty_vision_indices: bool| {
        let prompt: Vec<u32> = (start_tok..start_tok + len as u32).collect();
        let h = scheduler
            .admit(RequestSpec {
                prompt: prompt.clone(),
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[h.slot as usize] = Some(Admission {
            handle: h,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt,
            data: PromptData {
                positions: (0..len).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: if empty_vision_indices {
                    Vec::new()
                } else {
                    vec![-1; len]
                },
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        h
    };
    let h0 = admit(100, 64, true);
    let h1 = admit(200, 32, false);
    drop(admit);

    let step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::TerminalPrefill,
        batch_capacity: 4,
        token_capacity: 512,
        packed_token_capacity: 512,
        mixed: None,
        lanes: vec![
            crate::scheduler::ScheduledLane { request: h0, start_position: 0, tokens: 64 },
            crate::scheduler::ScheduledLane { request: h1, start_position: 0, tokens: 32 },
        ],
        requires_feedback: true,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions).unwrap();
    let ups = inputs.uploads();
    let read_i32 = |name: &str| -> Vec<i32> {
        let mut out = Vec::new();
        for u in ups.iter().filter(|u| u.buffer == name) {
            out.extend(
                u.bytes
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes(c.try_into().unwrap())),
            );
        }
        out
    };
    assert_eq!(read_i32("vision_feature_slot"), vec![-1]);
    assert_eq!(read_i32("vision_token_indices"), vec![-1; 96]);
    assert_eq!(read_i32("vision_left"), vec![0; 96]);
    assert_eq!(read_i32("vision_right"), vec![0; 96]);

    // Zero-live staging also writes -1 for scalar vision_feature_slot.
    let packed_idx = m
        .graphs
        .iter()
        .position(|g| g.name == packed_graph.name)
        .unwrap();
    inputs.pack_zero_live(packed_idx, &cfg).unwrap();
    let zero_slot: Vec<i32> = inputs
        .uploads()
        .iter()
        .find(|u| u.buffer == "vision_feature_slot")
        .unwrap()
        .bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(zero_slot, vec![-1]);

    // Image-conditioned lanes remain hard-rejected at packing time even when neutral vision
    // bindings are present on the graph: both when image_slot is set and when prompt metadata
    // carries image feature indices or atomic spans without an image_slot.
    {
        admissions[h1.slot as usize]
            .as_mut()
            .unwrap()
            .data
            .vision_token_indices[0] = 0;
        let err = pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions)
            .expect_err("non-negative vision_token_indices must be rejected on packed prefill");
        assert!(
            err.to_string()
                .contains("packed prefill graph does not support image-conditioned lanes"),
            "unexpected error: {err}"
        );
        admissions[h1.slot as usize]
            .as_mut()
            .unwrap()
            .data
            .vision_token_indices[0] = -1;
    }
    {
        admissions[h0.slot as usize]
            .as_mut()
            .unwrap()
            .data
            .spans
            .push(2..6);
        let err = pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions)
            .expect_err("image spans must be rejected on packed prefill");
        assert!(
            err.to_string()
                .contains("packed prefill graph does not support image-conditioned lanes"),
            "unexpected error: {err}"
        );
        admissions[h0.slot as usize]
            .as_mut()
            .unwrap()
            .data
            .spans
            .clear();
    }
    scheduler.set_vision_images(h1, &[4]).unwrap();
    let err = pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions)
        .expect_err("image_slot.is_some() lane must remain rejected on legacy packed prefill");
    assert!(
        err.to_string()
            .contains("packed prefill graph does not support image-conditioned lanes"),
        "unexpected error: {err}"
    );
}

#[test]
fn legacy_packed_prefill_clamps_per_lane_query_limit_across_planning_and_packing() {
    let mut cfg = config();
    cfg.limits.max_active = 16;
    cfg.limits.request_slots = 16;
    cfg.limits.prefill_chunk_size = 8192;
    cfg.limits.max_sequence_tokens = 16384;
    cfg.limits.pages = 2048;
    cfg.prepared_sequence_tokens = 16384;
    cfg.speculative_widths.clear();
    cfg.speculative_token_capacity = 0;

    let mut m = testing::manifest(&cfg);
    m.graphs.retain(|g| {
        !matches!(g.kind, GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision)
            && (g.kind != GraphKind::Prefill || g.batch_capacity == 1)
    });
    cfg.contract
        .graphs
        .retain(|g| m.graphs.iter().any(|mg| mg.name == g.graph));

    let base_prefill_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
        .unwrap()
        .clone();
    let base_prefill_contract = cfg
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == base_prefill_graph.name)
        .unwrap()
        .clone();
    m.graphs
        .retain(|g| !matches!(g.kind, GraphKind::Prefill | GraphKind::TerminalPrefill));
    cfg.contract
        .graphs
        .retain(|g| m.graphs.iter().any(|mg| mg.name == g.graph));

    let push_graph = |m: &mut crate::execution::ExecutionManifest,
                      cfg: &mut ModelConfig,
                      name: &str,
                      kind: GraphKind,
                      batch: usize,
                      tokens: usize,
                      packed: usize,
                      keep_vision: bool,
                      est_ns: u64| {
        let mut g = base_prefill_graph.clone();
        g.name = name.into();
        g.kind = kind;
        g.batch_capacity = batch;
        g.token_capacity = tokens;
        g.packed_token_capacity = packed;
        g.estimated_duration_ns = est_ns;
        if !keep_vision {
            g.input_bindings.retain(|b| {
                !matches!(
                    b.buffer_name.as_str(),
                    "vision_token_indices" | "vision_feature_slot"
                )
            });
        }
        m.graphs.push(g);

        let mut c = base_prefill_contract.clone();
        c.graph = name.into();
        c.kind = kind.try_into().unwrap();
        if !keep_vision {
            c.inputs.retain(|i| {
                !matches!(
                    i.source,
                    ValueSource::ImageFeatureIndex
                        | ValueSource::ImageFeatureSlot
                        | ValueSource::ImageLeftContext
                        | ValueSource::ImageRightContext
                )
            });
        }
        cfg.contract.graphs.push(c);
    };

    // Solo prefill (B=1) at 512/2048/4096/8192 with vision bindings.
    push_graph(&mut m, &mut cfg, "prefill512", GraphKind::Prefill, 1, 512, 0, true, 10_000_000);
    for cap in [2048usize, 4096, 8192] {
        push_graph(&mut m, &mut cfg, &format!("prefill{cap}"), GraphKind::Prefill, 1, cap, 0, true, 10_000_000);
        push_graph(&mut m, &mut cfg, &format!("terminal_prefill{cap}"), GraphKind::TerminalPrefill, 1, cap, 0, true, 10_000_000);
    }
    // Legacy pre-Contract-3 packed prefill (token_capacity == packed_token_capacity + vision bindings).
    push_graph(&mut m, &mut cfg, "packed_prefill16x4096", GraphKind::Prefill, 16, 4096, 4096, true, 1_000_000);
    push_graph(&mut m, &mut cfg, "terminal_packed_prefill16x4096", GraphKind::TerminalPrefill, 16, 4096, 4096, true, 1_000_000);
    push_graph(&mut m, &mut cfg, "terminal_packed_prefill8x8192", GraphKind::TerminalPrefill, 8, 8192, 8192, true, 2_000_000);
    push_graph(&mut m, &mut cfg, "terminal_packed_prefill4x512", GraphKind::TerminalPrefill, 4, 512, 512, true, 500_000);
    // Clean Contract-3 packed prefill (no vision bindings) with W == P == 2048 must remain uncapped.
    push_graph(&mut m, &mut cfg, "contract3_terminal_packed_prefill4x2048", GraphKind::TerminalPrefill, 4, 2048, 2048, false, 15_000_000);

    for (index, graph) in m.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }

    let mut inputs = Inputs::new(&cfg, &m).expect("mixed legacy + Contract-3 manifest must load");
    let caps = scheduler_capabilities_with_manifest(&cfg, &m).unwrap();
    let mut scheduler = RequestScheduler::new(cfg.identity, cfg.limits, caps).unwrap();
    scheduler.prefill_graphs(&[512, 2048, 4096, 8192]).unwrap();
    scheduler.terminal_prefill_graphs(&[2048, 4096, 8192]).unwrap();
    scheduler
        .packed_prefill_graphs(&[
            (GraphKind::Prefill, 16, 4096, 4096),
            (GraphKind::TerminalPrefill, 16, 4096, 4096),
            (GraphKind::TerminalPrefill, 8, 8192, 8192),
            (GraphKind::TerminalPrefill, 4, 512, 512),
            (GraphKind::TerminalPrefill, 4, 2048, 2048),
        ])
        .unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();

    let mut admissions: [Option<Admission>; 16] = std::array::from_fn(|_| None);
    let mut admit = |seed: u32, len: usize| {
        let prompt: Vec<u32> = (0..len as u32).map(|i| (seed * 17 + i) % 1000).collect();
        let h = scheduler
            .admit(RequestSpec {
                prompt: prompt.clone(),
                message_boundaries: vec![],
                conditioning: vec![],
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[h.slot as usize] = Some(Admission {
            handle: h,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 16,
            prompt,
            data: PromptData {
                positions: (0..len).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
        h
    };
    let h0 = admit(1, 2000);
    let h1 = admit(2, 2000);
    // Multi-chunk prompts (> prefill_chunk_size = 8192) exercise non-terminal GraphKind::Prefill.
    let h2 = admit(3, 9000);
    let h3 = admit(4, 9000);
    drop(admit);

    // Move both requests past Init into Prefill.
    let init = scheduler.plan_rank_local().unwrap();
    assert_eq!(init.kind, GraphKind::Init);
    let f1 = Fence(1);
    scheduler.commit(&init, f1).unwrap();
    let mut records = vec![CompletionRecord::default(); cfg.limits.request_capacity()];
    for l in &init.lanes {
        records[l.request.slot as usize] = CompletionRecord {
            status: 1,
            generation: l.request.generation as i64,
            submission_sequence: 1,
            token_id: -1,
            ..Default::default()
        };
    }
    scheduler.complete(f1, &records, Default::default()).unwrap();

    // 1. plan_packed_prefill on legacy 16x4096 (Prefill & TerminalPrefill) and 8x8192 must clamp
    //    every lane to 1024 while keeping declared token_capacity intact.
    for (kind, b, w, p, expected_lanes) in [
        (GraphKind::Prefill, 16, 4096, 4096, 2usize),
        (GraphKind::TerminalPrefill, 16, 4096, 4096, 4),
        (GraphKind::TerminalPrefill, 8, 8192, 8192, 4),
    ] {
        let plan = scheduler
            .plan_packed_prefill(kind, b, w, p)
            .expect("legacy packed prefill should plan");
        assert_eq!(plan.token_capacity, w);
        assert_eq!(plan.packed_token_capacity, p);
        assert_eq!(plan.lanes.len(), expected_lanes);
        assert!(
            plan.lanes.iter().all(|lane| lane.tokens == 1024),
            "legacy {kind:?} ({b}, {w}, {p}) must clamp each lane to 1024, got {:?}",
            plan.lanes.iter().map(|l| l.tokens).collect::<Vec<_>>()
        );
        pack_inputs(&mut inputs, &cfg, &scheduler, &plan, &admissions).unwrap();
    }
    let _ = (h2, h3);

    // 2. Legacy shape with P <= 1024 (4x512) keeps ceiling 512.
    let small_plan = scheduler
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 512, 512)
        .unwrap();
    assert!(small_plan.lanes.iter().all(|lane| lane.tokens == 512));

    // 3. Clean Contract-3 packed prefill (no vision bindings, B=4, W=2048, P=2048) is NOT clamped
    //    to 1024: lane 0 can take up to 2000 tokens (limited only by remaining P=2048).
    let c3_step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::TerminalPrefill,
        batch_capacity: 4,
        token_capacity: 2048,
        packed_token_capacity: 2048,
        mixed: None,
        lanes: vec![crate::scheduler::ScheduledLane {
            request: h0,
            start_position: 0,
            tokens: 2000,
        }],
        requires_feedback: true,
    };
    pack_inputs(&mut inputs, &cfg, &scheduler, &c3_step, &admissions)
        .expect("Contract-3 packed prefill without vision bindings must not be clamped to 1024");

    // 4. Solo B == 1 prefill (2048) with vision bindings is NOT clamped to 1024.
    let solo_plan = scheduler
        .plan_single_prefill(GraphKind::TerminalPrefill, 2048)
        .unwrap();
    assert_eq!(solo_plan.lanes[0].tokens, 2000);
    pack_inputs(&mut inputs, &cfg, &scheduler, &solo_plan, &admissions).unwrap();

    // 5. Inputs::pack enforces the legacy 1024 per-lane ceiling as defense-in-depth even when a
    //    ScheduledStep is supplied directly with 1025 tokens on a legacy packed prefill graph.
    let oversized_legacy_step = crate::scheduler::ScheduledStep {
        draft_tokens: 0,
        kind: GraphKind::TerminalPrefill,
        batch_capacity: 16,
        token_capacity: 4096,
        packed_token_capacity: 4096,
        mixed: None,
        lanes: vec![
            crate::scheduler::ScheduledLane { request: h0, start_position: 0, tokens: 1025 },
            crate::scheduler::ScheduledLane { request: h1, start_position: 0, tokens: 64 },
        ],
        requires_feedback: true,
    };
    let err = pack_inputs(&mut inputs, &cfg, &scheduler, &oversized_legacy_step, &admissions)
        .expect_err("Inputs::pack must reject >1024 tokens per lane on legacy packed prefill");
    assert!(
        err.to_string()
            .contains("packed prefill lane exceeds per-request token capacity"),
        "unexpected error: {err}"
    );

    // 6. Value-rate scheduler (`plan()`) also enforces the 1024 per-lane ceiling when selecting
    //    the fast legacy 16x4096 packed prefill graph.
    let scheduled = scheduler.plan().expect("value-rate scheduler should plan");
    assert_eq!(scheduled.batch_capacity, 16);
    assert_eq!(scheduled.token_capacity, 4096);
    assert_eq!(scheduled.packed_token_capacity, 4096);
    assert!(scheduled.lanes.len() >= 2);
    assert!(
        scheduled.lanes.iter().all(|lane| lane.tokens == 1024),
        "value-rate scheduler must clamp legacy packed prefill lanes to 1024, got {:?}",
        scheduled.lanes.iter().map(|l| l.tokens).collect::<Vec<_>>()
    );
    pack_inputs(&mut inputs, &cfg, &scheduler, &scheduled, &admissions).unwrap();
}

#[test]
fn legacy_packed_prefill_dual_catalog_wide_and_narrow_limits_isolated() {
    let mut cfg = config();
    cfg.limits.max_active = 16;
    cfg.limits.request_slots = 16;
    cfg.limits.prefill_chunk_size = 4096;
    cfg.limits.max_sequence_tokens = 16384;
    cfg.limits.pages = 2048;
    cfg.prepared_sequence_tokens = 16384;
    cfg.speculative_widths.clear();
    cfg.speculative_token_capacity = 0;
    cfg.parallelism = ParallelismContract::DpEp {
        world_size: 4,
        ep_hetero_recv_tokens: 8192,
        ep_max_local_tokens: 0,
        dp_ep_narrow_max_fleet_concurrency: 4,
    };

    let mut m = testing::manifest(&cfg);
    m.graphs.retain(|g| {
        !matches!(g.kind, GraphKind::Speculative | GraphKind::Mixed | GraphKind::Vision)
            && (g.kind != GraphKind::Prefill || g.batch_capacity == 1)
    });
    cfg.contract
        .graphs
        .retain(|g| m.graphs.iter().any(|mg| mg.name == g.graph));

    let base_prefill_graph = m
        .graphs
        .iter()
        .find(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
        .unwrap()
        .clone();
    let base_prefill_contract = cfg
        .contract
        .graphs
        .iter()
        .find(|g| g.graph == base_prefill_graph.name)
        .unwrap()
        .clone();

    let push = |m: &mut crate::execution::ExecutionManifest,
                cfg: &mut ModelConfig,
                name: &str,
                kind: GraphKind,
                batch: usize,
                tokens: usize,
                packed: usize,
                keep_vision: bool| {
        let mut g = base_prefill_graph.clone();
        g.name = name.into();
        g.kind = kind;
        g.batch_capacity = batch;
        g.token_capacity = tokens;
        g.packed_token_capacity = packed;
        g.estimated_duration_ns = 1_000_000;
        if !keep_vision {
            g.input_bindings.retain(|b| {
                !matches!(
                    b.buffer_name.as_str(),
                    "vision_token_indices" | "vision_feature_slot"
                )
            });
        }
        m.graphs.push(g);
        let mut c = base_prefill_contract.clone();
        c.graph = name.into();
        c.kind = kind.try_into().unwrap();
        if !keep_vision {
            c.inputs.retain(|i| {
                !matches!(
                    i.source,
                    ValueSource::ImageFeatureIndex
                        | ValueSource::ImageFeatureSlot
                        | ValueSource::ImageLeftContext
                        | ValueSource::ImageRightContext
                )
            });
        }
        cfg.contract.graphs.push(c);
    };

    // Wide legacy packed prefill (4, 2048, 2048) WITH vision bindings, while narrow (4, 2048, 2048)
    // is clean Contract-3 (NO vision bindings), and narrow (4, 4096, 4096) IS legacy (WITH vision).
    push(&mut m, &mut cfg, "terminal_packed_prefill4x2048", GraphKind::TerminalPrefill, 4, 2048, 2048, true);
    push(&mut m, &mut cfg, "narrow-terminal_packed_prefill4x2048", GraphKind::TerminalPrefill, 4, 2048, 2048, false);
    push(&mut m, &mut cfg, "narrow-terminal_packed_prefill4x4096", GraphKind::TerminalPrefill, 4, 4096, 4096, true);
    for (index, graph) in m.graphs.iter_mut().enumerate() {
        graph.handle = index + 1;
    }

    let wide_graphs: Vec<_> = m.graphs.iter().filter(|g| !g.is_narrow()).cloned().collect();
    let narrow_graphs: Vec<_> = m
        .graphs
        .iter()
        .filter(|g| {
            g.is_narrow()
                || matches!(
                    g.kind,
                    GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot
                )
        })
        .cloned()
        .collect();

    let wide_caps = scheduler_capabilities_for_graphs(&cfg, &m, &wide_graphs).unwrap();
    let narrow_caps = scheduler_capabilities_for_graphs(&cfg, &m, &narrow_graphs).unwrap();

    let mut wide_sched = RequestScheduler::new(cfg.identity, cfg.limits, wide_caps).unwrap();
    wide_sched
        .packed_prefill_graphs(&[(GraphKind::TerminalPrefill, 4, 2048, 2048)])
        .unwrap();
    wide_sched.measured_graph_durations(&wide_graphs).unwrap();

    let mut narrow_sched = RequestScheduler::new(cfg.identity, cfg.limits, narrow_caps).unwrap();
    narrow_sched
        .packed_prefill_graphs(&[
            (GraphKind::TerminalPrefill, 4, 2048, 2048),
            (GraphKind::TerminalPrefill, 4, 4096, 4096),
        ])
        .unwrap();
    narrow_sched
        .measured_graph_durations(&narrow_graphs)
        .unwrap();

    let mut wide_catalog = wide_sched.into_catalog();
    let mut scheduler = narrow_sched;

    let h0 = scheduler
        .admit(RequestSpec {
            prompt: vec![1; 1800],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let h1 = scheduler
        .admit(RequestSpec {
            prompt: vec![2; 200],
            message_boundaries: vec![],
            conditioning: vec![],
            max_new_tokens: 16,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let init = scheduler.plan_rank_local().unwrap();
    let f1 = Fence(1);
    scheduler.commit(&init, f1).unwrap();
    let mut records = vec![CompletionRecord::default(); cfg.limits.request_capacity()];
    for l in &init.lanes {
        records[l.request.slot as usize] = CompletionRecord {
            status: 1,
            generation: l.request.generation as i64,
            submission_sequence: 1,
            token_id: -1,
            ..Default::default()
        };
    }
    scheduler.complete(f1, &records, Default::default()).unwrap();
    let _ = (h0, h1);

    // Narrow mode: (4, 2048, 2048) is Contract-3 (1800 allowed), while (4, 4096, 4096) is legacy (1024).
    let narrow_c3 = scheduler
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 2048, 2048)
        .unwrap();
    assert_eq!(
        narrow_c3.lanes.iter().map(|l| l.tokens).collect::<Vec<_>>(),
        vec![200, 1800]
    );
    let narrow_legacy = scheduler
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 4096, 4096)
        .unwrap();
    assert_eq!(
        narrow_legacy
            .lanes
            .iter()
            .map(|l| l.tokens)
            .collect::<Vec<_>>(),
        vec![200, 1024]
    );

    // Swap to wide mode: wide (4, 2048, 2048) IS legacy, so lane 0 must be clamped to 1024!
    scheduler.swap_catalog(&mut wide_catalog).unwrap();
    let wide_legacy = scheduler
        .plan_packed_prefill(GraphKind::TerminalPrefill, 4, 2048, 2048)
        .unwrap();
    assert_eq!(
        wide_legacy
            .lanes
            .iter()
            .map(|l| l.tokens)
            .collect::<Vec<_>>(),
        vec![200, 1024]
    );
}

#[test]
fn scheduler_and_input_packing_run_128_and_256_request_lanes() {
    for lanes in [128usize, 256, 512] {
        let mut cfg = config();
        cfg.contract.vocabulary = 256;
        cfg.contract.input_vocabulary = 256;
        cfg.prepared_sequence_tokens = 256;
        cfg.limits = SchedulerLimits {
            request_slots: lanes,
            max_active: lanes,
            max_sequence_tokens: 256,
            prefill_chunk_size: 256,
            pages: (lanes as u32) * 4,
            snapshots: 8,
        };
        cfg.speculative_widths = vec![];
        cfg.speculative_token_capacity = 0;
        let extra: Vec<_> = cfg
            .contract
            .graphs
            .iter()
            .filter(|g| {
                g.graph.split('-').nth(1) == Some("4")
                    && g.graph.split('-').nth(2) == Some("1")
                    && matches!(
                        g.kind,
                        GraphOperation::Init
                            | GraphOperation::Restore
                            | GraphOperation::Snapshot
                            | GraphOperation::Resume
                            | GraphOperation::Decode
                    )
            })
            .cloned()
            .map(|mut g| {
                let parts: Vec<_> = g.graph.split('-').collect();
                g.graph = format!("{}-{lanes}-{}", parts[0], parts[2]);
                g
            })
            .collect();
        cfg.contract.graphs.extend(extra);
        let mut m = manifest(&cfg);
        for (idx, g) in m.graphs.iter_mut().enumerate() {
            g.handle = idx + 1;
            g.estimated_duration_ns = match g.kind {
                GraphKind::Decode => 1_000_000,
                _ => 10,
            };
        }
        m.validate()
            .unwrap_or_else(|err| panic!("manifest for {lanes} lanes rejected: {err}"));
        let mut inputs = Inputs::new(&cfg, &m)
            .unwrap_or_else(|err| panic!("Inputs::new for {lanes} lanes failed: {err}"));
        let caps = scheduler_capabilities(&cfg);
        let mut scheduler = RequestScheduler::new(cfg.identity, cfg.limits, caps)
            .unwrap_or_else(|err| panic!("RequestScheduler::new for {lanes} lanes failed: {err}"));
        scheduler.measured_graph_durations(&m.graphs).unwrap();
        let mut admissions: Vec<Option<Admission>> = (0..lanes).map(|_| None).collect();
        for i in 0..lanes {
            let handle = scheduler
                .admit(RequestSpec {
                    message_boundaries: vec![],
                    prompt: vec![7; 4],
                    conditioning: vec![],
                    max_new_tokens: 2,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap_or_else(|err| panic!("admit lane {i}/{lanes} failed: {err}"));
            admissions[handle.slot as usize] = Some(Admission {
                handle,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 2,
                prompt: vec![7; 4],
                data: PromptData {
                    positions: (0..4).map(|position| [position; 3]).collect(),
                    vision_token_indices: vec![-1; 4],
                    ..Default::default()
                },
                grammar: AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
        }
        assert!(admissions[lanes - 1].is_some());
        let mut next_fence = 1u64;
        let mut saw_wide_init = false;
        let mut saw_wide_decode = false;
        let mut steps = 0usize;
        while let Some(step) = scheduler.plan() {
            steps += 1;
            assert!(steps <= lanes * 4 + 16, "wide-lane lifecycle did not converge for {lanes}");
            if step.kind == GraphKind::Init && step.lanes.len() == lanes {
                assert_eq!(step.lanes.last().unwrap().request.slot as usize, lanes - 1);
                saw_wide_init = true;
            }
            if step.kind == GraphKind::Decode && step.lanes.len() == lanes {
                assert_eq!(step.lanes.last().unwrap().request.slot as usize, lanes - 1);
                saw_wide_decode = true;
            }
            scheduler.commit(&step, Fence(next_fence)).unwrap();
            pack_inputs(&mut inputs, &cfg, &scheduler, &step, &admissions).unwrap();
            let mut records = vec![CompletionRecord::default(); lanes];
            for lane in &step.lanes {
                let live = scheduler.request(lane.request).unwrap();
                records[lane.request.slot as usize] = match step.kind {
                    GraphKind::Init | GraphKind::Snapshot => CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: next_fence as i64,
                        consumed_tokens: live.consumed_tokens as i64,
                        generated_tokens: live.generated_tokens as i64,
                        status: 1,
                        token_id: -1,
                        ..Default::default()
                    },
                    GraphKind::Prefill => CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: next_fence as i64,
                        consumed_tokens: 4,
                        generated_tokens: 1,
                        status: 1,
                        token_id: 11,
                        ..Default::default()
                    },
                    GraphKind::Decode => CompletionRecord {
                        generation: lane.request.generation as i64,
                        submission_sequence: next_fence as i64,
                        consumed_tokens: 5,
                        generated_tokens: 2,
                        status: 2,
                        token_id: 12,
                        ..Default::default()
                    },
                    other => panic!("unexpected graph kind {other:?}"),
                };
            }
            scheduler
                .complete(Fence(next_fence), &records, Default::default())
                .unwrap();
            next_fence += 1;
        }
        for admission in admissions.iter().flatten() {
            scheduler.finish(admission.handle).unwrap();
        }
        assert_eq!(scheduler.free_slot_count(), lanes);
        assert!(saw_wide_init, "expected full {lanes}-lane Init step");
        assert!(saw_wide_decode, "expected full {lanes}-lane Decode step");
    }
}

#[test]
fn grammar_mask_cache_evicts_only_overlapping_lane_ranges() {
    let (config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
    step.lanes = [6, 1, 3].map(|slot| step.lanes[slot].clone()).into();
    let words = config.contract.vocabulary.div_ceil(32);
    let mut inputs = Inputs::new(&config, &manifest).unwrap();

    // Round 0: all three lanes unconstrained -> all three upload 0xff and become cached.
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let uploaded_r0: Vec<usize> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "sampling_grammar_mask")
        .map(|u| u.offset)
        .collect();
    assert_eq!(uploaded_r0, vec![6 * words * 4, 1 * words * 4, 3 * words * 4]);

    // Round 1: all three still unconstrained -> zero mask uploads.
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert!(
        !inputs
            .uploads()
            .iter()
            .any(|u| u.buffer == "sampling_grammar_mask"),
        "all unconstrained rows should remain cached"
    );

    // Round 2: constrain ONLY slot 1 -> ONLY slot 1 uploads; slots 6 and 3 stay cached.
    admissions[1].as_mut().unwrap().grammar = AdmissionGrammar::Masked(vec![0x55; words]);
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let uploaded_r2: Vec<usize> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "sampling_grammar_mask")
        .map(|u| u.offset)
        .collect();
    assert_eq!(uploaded_r2, vec![1 * words * 4]);

    // Round 3: return slot 1 to unconstrained -> ONLY slot 1 re-uploads 0xff;
    // disjoint slots 6 and 3 must NOT have been evicted by slot 1's constrained write.
    admissions[1].as_mut().unwrap().grammar = AdmissionGrammar::Disabled;
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let uploaded_r3: Vec<usize> = inputs
        .uploads()
        .into_iter()
        .filter(|u| u.buffer == "sampling_grammar_mask")
        .map(|u| u.offset)
        .collect();
    assert_eq!(
        uploaded_r3,
        vec![1 * words * 4],
        "only the previously constrained lane should re-upload neutral mask bytes"
    );
}

#[test]
fn prompt_histogram_direct_pack_matches_legacy_input_step_and_skips_oob_tokens() {
    let mut cfg = config();
    cfg.contract.vocabulary = 128;
    cfg.contract.input_vocabulary = 128;
    let m = manifest(&cfg);
    let mut scheduler = RequestScheduler::new(
        cfg.identity,
        cfg.limits,
        scheduler_capabilities(&cfg),
    )
    .unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();
    // Mix duplicate tokens, token 0, vocab-1, and an out-of-vocab token (999) which must be ignored.
    let prompt = vec![0, 7, 7, 7, 127, 127, 42, 999];
    let handle = scheduler
        .admit(RequestSpec {
            message_boundaries: vec![],
            prompt: prompt.clone(),
            conditioning: vec![],
            max_new_tokens: 4,
            grammar_constrained: false,
            prompt_logprobs: false,
            growable_output: false,
            preserve_message_anchor: false,
        })
        .unwrap();
    let mut admissions: [Option<Admission>; 4] = std::array::from_fn(|_| None);
    admissions[handle.slot as usize] = Some(Admission {
        handle,
        sampling: SamplingParameters::default(),
        core_parameters: Default::default(),
        max_new_tokens: 4,
        prompt: prompt.clone(),
        data: PromptData {
            positions: (0..prompt.len() as i64).map(|p| [p; 3]).collect(),
            vision_token_indices: vec![-1; prompt.len()],
            ..Default::default()
        },
        grammar: AdmissionGrammar::Disabled,
        ignore_eos: false,
        prompt_logprobs: false,
    });
    let step = scheduler.plan().unwrap();
    scheduler.commit(&step, Fence(1)).unwrap();

    let mut fast_inputs = Inputs::new(&cfg, &m).unwrap();
    pack_inputs(&mut fast_inputs, &cfg, &scheduler, &step, &admissions).unwrap();
    let fast_hist: Vec<i32> = fast_inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "admission_histogram")
        .expect("init must stage admission_histogram")
        .bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    assert_eq!(fast_hist.len(), 128);
    assert_eq!(fast_hist[0], 1);
    assert_eq!(fast_hist[7], 3);
    assert_eq!(fast_hist[42], 1);
    assert_eq!(fast_hist[127], 2);
    assert_eq!(fast_hist.iter().sum::<i32>(), 7);

    // Compare byte-for-byte with explicit InputStep + Inputs::pack path.
    let mut legacy_inputs = Inputs::new(&cfg, &m).unwrap();
    let frame = InputStep {
        config: &cfg,
        scheduler: &scheduler,
        step: &step,
        graph_index: None,
        admissions: &admissions,
        slots: vec![handle.slot as i32; cfg.limits.request_capacity()],
        generations: vec![handle.generation as i64; cfg.limits.request_capacity()],
        lengths: vec![0; cfg.limits.request_capacity()],
        samples: vec![0; cfg.limits.request_capacity()],
    };
    legacy_inputs.pack(&frame).unwrap();
    let fast_all: Vec<(String, usize, Vec<u8>)> = fast_inputs
        .uploads()
        .into_iter()
        .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
        .collect();
    let legacy_all: Vec<(String, usize, Vec<u8>)> = legacy_inputs
        .uploads()
        .into_iter()
        .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
        .collect();
    assert_eq!(fast_all, legacy_all);
}

#[test]
fn pack_zero_live_cached_template_matches_fresh_pack_across_repeated_calls() {
    let (config, manifest, _, _, _) = grammar_packing_fixture();
    let decode_idx = manifest
        .graphs
        .iter()
        .position(|g| g.kind == GraphKind::Decode)
        .unwrap();
    let mut cached = Inputs::new(&config, &manifest).unwrap();
    cached.pack_zero_live(decode_idx, &config).unwrap();
    let first: Vec<(String, usize, Vec<u8>)> = cached
        .uploads()
        .into_iter()
        .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
        .collect();
    // Second call hits the cached template for `decode_idx`.
    cached.pack_zero_live(decode_idx, &config).unwrap();
    let second: Vec<(String, usize, Vec<u8>)> = cached
        .uploads()
        .into_iter()
        .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
        .collect();
    let mut fresh = Inputs::new(&config, &manifest).unwrap();
    fresh.pack_zero_live(decode_idx, &config).unwrap();
    let expected: Vec<(String, usize, Vec<u8>)> = fresh
        .uploads()
        .into_iter()
        .map(|u| (u.buffer.to_owned(), u.offset, u.bytes.to_vec()))
        .collect();
    assert_eq!(first, expected);
    assert_eq!(second, expected);
}

#[test]
fn state_row_cache_invalidates_on_missing_input_state_write_offset_change_and_pack_error() {
    for mode in ["missing-input", "state-write", "offset-change"] {
        let (mut config, manifest, scheduler, admissions, mut step) = grammar_packing_fixture();
        let graph = config
            .contract
            .graphs
            .iter_mut()
            .find(|g| g.graph == "Speculative-8-6")
            .unwrap();
        if mode == "missing-input" {
            graph.inputs.retain(|b| b.buffer != "request_state_rows");
        } else if mode == "state-write" {
            graph.state.push(StateAccess {
                view: StateView {
                    buffer: "request_state_rows".into(),
                    offset: 0,
                    stride: 64,
                    nbytes: 64,
                },
                access: StateAccessKind::Write,
            });
        } else {
            graph
                .inputs
                .iter_mut()
                .find(|b| b.buffer == "request_state_rows")
                .unwrap()
                .value_offset = 100;
        }
        step.lanes = vec![step.lanes[1].clone()];
        let mut inputs = Inputs::new(&config, &manifest).unwrap();
        let mut actual = vec![0xa5; 8 * 64];
        let request = scheduler.request(step.lanes[0].request).unwrap();
        for (round, kind) in [
            GraphKind::Decode,
            GraphKind::Decode,
            GraphKind::Speculative,
            GraphKind::Decode,
        ]
        .into_iter()
        .enumerate()
        {
            step.kind = kind;
            step.token_capacity = if kind == GraphKind::Speculative { 6 } else { 1 };
            step.draft_tokens = if kind == GraphKind::Speculative { 5 } else { 0 };
            step.packed_token_capacity = if kind == GraphKind::Speculative { 48 } else { 0 };
            pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
            let state_uploads: Vec<_> = inputs
                .uploads()
                .into_iter()
                .filter(|u| u.buffer == "request_state_rows")
                .collect();
            if round == 1 {
                assert!(
                    state_uploads.is_empty(),
                    "{mode}: steady repeat Decode must elide unchanged request_state_rows"
                );
            } else if round == 3 {
                assert!(
                    !state_uploads.is_empty(),
                    "{mode}: Decode after {mode} must re-upload request_state_rows"
                );
            }
            for upload in state_uploads {
                actual[upload.offset..upload.offset + upload.bytes.len()]
                    .copy_from_slice(upload.bytes);
            }
            if kind == GraphKind::Decode {
                let start = step.lanes[0].request.slot as usize * 64;
                let rows: Vec<i64> = actual[start..start + 64]
                    .chunks_exact(8)
                    .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                assert_eq!(rows[0], request.state_slot.0 as i64, "{mode} round {round}");
            }
            if kind == GraphKind::Speculative && mode != "offset-change" {
                actual.fill(0);
            }
        }
    }

    // Failed pack + explicit invalidate_mask_caches() both clear cached request_state_rows.
    let (config, manifest, scheduler, mut admissions, mut step) = grammar_packing_fixture();
    let words = config.contract.vocabulary.div_ceil(32);
    step.lanes = [0, 7].map(|slot| step.lanes[slot].clone()).into();
    let mut inputs = Inputs::new(&config, &manifest).unwrap();
    admissions[7].as_mut().unwrap().grammar = AdmissionGrammar::Masked(vec![0; words + 1]);
    assert!(pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).is_err());
    admissions[7].as_mut().unwrap().grammar = AdmissionGrammar::Disabled;
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let first_bytes: usize = inputs
        .uploads()
        .iter()
        .filter(|u| u.buffer == "request_state_rows")
        .map(|u| u.bytes.len())
        .sum();
    assert_eq!(first_bytes, 2 * 64, "failed pack must not cache unsubmitted state rows");
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    assert!(
        !inputs.uploads().iter().any(|u| u.buffer == "request_state_rows"),
        "second pack should elide cached state rows"
    );
    inputs.invalidate_mask_caches();
    pack_inputs(&mut inputs, &config, &scheduler, &step, &admissions).unwrap();
    let after_inval: usize = inputs
        .uploads()
        .iter()
        .filter(|u| u.buffer == "request_state_rows")
        .map(|u| u.bytes.len())
        .sum();
    assert_eq!(after_inval, 2 * 64, "invalidate_mask_caches must force re-upload");
}

#[test]
fn upload_batch_coalesces_contiguous_rows_and_rolls_back_on_error() {
    use crate::model::inputs::UploadBatch;

    let mut batch = UploadBatch::default();
    batch.put_i32_slice("tokens", 0, &[10, 11]);
    batch.put_i32_slice("tokens", 8, &[12, 13]);
    batch.try_put_u32_as_i32("tokens", 16, &[14, 15]).unwrap();
    assert_eq!(batch.uploads().len(), 1);
    assert_eq!(batch.uploads()[0].offset, 0);
    assert_eq!(batch.uploads()[0].bytes.len(), 24);

    // Overflowing try_put_u32_as_i32 rolls back only the failed slice without touching prior coalesced bytes.
    assert!(batch.try_put_u32_as_i32("tokens", 24, &[16, u32::MAX]).is_err());
    assert_eq!(batch.uploads().len(), 1);
    assert_eq!(batch.uploads()[0].bytes.len(), 24);
    let words: Vec<i32> = batch.uploads()[0]
        .bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(words, [10, 11, 12, 13, 14, 15]);

    // Non-contiguous offset starts a new upload entry.
    batch.put_i32_slice("tokens", 64, &[99]);
    assert_eq!(batch.uploads().len(), 2);
    assert_eq!(batch.uploads()[1].offset, 64);

    // Oversized writes (> 256 KiB cap) stay separate instead of merging into a huge allocation.
    batch.clear();
    let big = 300 * 1024;
    let s0 = batch.put_zeroed_mut("admission_histogram", 0, big);
    s0[0] = 1;
    let s1 = batch.put_zeroed_mut("admission_histogram", big, big);
    s1[0] = 2;
    assert_eq!(batch.uploads().len(), 2);
    assert_eq!(batch.uploads()[0].bytes[0], 1);
    assert_eq!(batch.uploads()[1].bytes[0], 2);
}

#[test]
fn packed_prefill_and_batch_init_coalesce_contiguous_uploads_and_elide_steady_state_rows() {
    use crate::scheduler::{ScheduledLane, ScheduledStep};

    let mut cfg = config();
    let lanes = 64usize;
    cfg.prepared_sequence_tokens = 4096;
    cfg.limits.request_slots = lanes;
    cfg.limits.max_active = lanes;
    cfg.limits.max_sequence_tokens = 4096;
    cfg.limits.prefill_chunk_size = 4096;
    cfg.limits.pages = 1024;
    cfg.limits.snapshots = 128;
    cfg.speculative_widths = vec![];
    cfg.speculative_token_capacity = 0;
    cfg.contract.vocabulary = 128;
    cfg.contract.input_vocabulary = 128;
    let extra: Vec<_> = cfg
        .contract
        .graphs
        .iter()
        .filter(|g| {
            g.graph.split('-').nth(1) == Some("4")
                && g.graph.split('-').nth(2) == Some("1")
                && matches!(
                    g.kind,
                    GraphOperation::Init | GraphOperation::Decode | GraphOperation::Snapshot
                )
        })
        .cloned()
        .map(|mut g| {
            let parts: Vec<_> = g.graph.split('-').collect();
            g.graph = format!("{}-{lanes}-{}", parts[0], parts[2]);
            g
        })
        .collect();
    cfg.contract.graphs.extend(extra);
    // Add a 64-lane packed prefill graph (4096 packed tokens).
    let mut packed_prefill = cfg
        .contract
        .graphs
        .iter()
        .find(|g| g.kind == GraphOperation::Prefill)
        .unwrap()
        .clone();
    packed_prefill.graph = "Prefill-64-1024-4096".into();
    cfg.contract.graphs.push(packed_prefill);

    let mut m = manifest(&cfg);
    for (idx, g) in m.graphs.iter_mut().enumerate() {
        g.handle = idx + 1;
        if g.name == "Prefill-64-1024-4096" {
            g.batch_capacity = lanes;
            g.token_capacity = 1024;
            g.packed_token_capacity = 4096;
        }
    }
    m.validate().unwrap();
    let mut inputs = Inputs::new(&cfg, &m).unwrap();
    let mut scheduler = RequestScheduler::new(cfg.identity, cfg.limits, scheduler_capabilities(&cfg)).unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();
    let mut admissions: Vec<Option<Admission>> = (0..lanes).map(|_| None).collect();
    for i in 0..lanes {
        let prompt: Vec<u32> = (0..64).map(|k| ((i + k) % 120) as u32).collect();
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: prompt.clone(),
                conditioning: vec![],
                max_new_tokens: 4,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 4,
            prompt,
            data: PromptData {
                positions: (0..64).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; 64],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
    }

    // 1. Batch Init across all 64 slots: ActiveRow buffers coalesce into 1 upload each, and
    //    adjacent slots 0..64 request_state_rows coalesce into 1 upload!
    let init_step = scheduler.plan().unwrap();
    assert_eq!(init_step.kind, GraphKind::Init);
    assert_eq!(init_step.lanes.len(), lanes);
    scheduler.commit(&init_step, Fence(1)).unwrap();
    pack_inputs(&mut inputs, &cfg, &scheduler, &init_step, &admissions).unwrap();
    for buf in [
        "request_state_rows",
        "admission_seed_bits",
        "admission_parameters",
        "admission_top_k",
        "admission_max_new_tokens",
        "admission_eos_token_ids",
        "admission_eos_count",
        "admission_grammar_enabled",
    ] {
        let count = inputs.uploads().iter().filter(|u| u.buffer == buf).count();
        assert_eq!(count, 1, "64-lane Init must coalesce {buf} into 1 upload, got {count}");
    }

    // Complete Init, then test 64-lane Packed Prefill (64 × 64 = 4096 packed tokens).
    let mut records = vec![CompletionRecord::default(); lanes];
    for lane in &init_step.lanes {
        records[lane.request.slot as usize] = CompletionRecord {
            generation: lane.request.generation as i64,
            submission_sequence: 1,
            status: 1,
            token_id: -1,
            ..Default::default()
        };
    }
    scheduler.complete(Fence(1), &records, Default::default()).unwrap();

    let packed_lanes: Vec<ScheduledLane> = init_step
        .lanes
        .iter()
        .map(|l| ScheduledLane {
            request: l.request,
            start_position: 0,
            tokens: 64,
        })
        .collect();
    let prefill_step = ScheduledStep {
        kind: GraphKind::Prefill,
        batch_capacity: lanes,
        token_capacity: 1024,
        packed_token_capacity: 4096,
        draft_tokens: 0,
        lanes: packed_lanes,
        mixed: None,
        requires_feedback: false,
    };
    let packed_idx = m.graphs.iter().position(|g| g.name == "Prefill-64-1024-4096").unwrap();
    pack_inputs_for_graph(&mut inputs, &cfg, &scheduler, &prefill_step, &admissions, packed_idx)
        .unwrap();
    // request_state_rows already cached by Init -> 0 uploads!
    assert!(
        !inputs.uploads().iter().any(|u| u.buffer == "request_state_rows"),
        "packed prefill must elide already-cached request_state_rows"
    );
    // Every PackedToken buffer must coalesce all 64 lanes into 1 contiguous upload!
    for (buf, expected_bytes) in [
        ("token_ids", 4096 * 8),
        ("prefill_positions", 4096 * 3 * 8),
        ("vision_token_indices", 4096 * 4),
    ] {
        let buf_uploads: Vec<_> = inputs
            .uploads()
            .into_iter()
            .filter(|u| u.buffer == buf)
            .collect();
        assert_eq!(buf_uploads.len(), 1, "64-lane packed prefill must coalesce {buf} into 1 upload");
        assert_eq!(buf_uploads[0].offset, 0);
        assert_eq!(buf_uploads[0].bytes.len(), expected_bytes);
    }
    // Verify exact token values and neutral vision fill (-1).
    let token_bytes = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "token_ids")
        .unwrap()
        .bytes;
    let first_tok = i64::from_le_bytes(token_bytes[0..8].try_into().unwrap());
    let last_tok = i64::from_le_bytes(token_bytes[4095 * 8..4096 * 8].try_into().unwrap());
    assert_eq!(first_tok, 0);
    assert_eq!(last_tok, ((63 + 63) % 120) as i64);
    let vis_idx = inputs
        .uploads()
        .into_iter()
        .find(|u| u.buffer == "vision_token_indices")
        .unwrap()
        .bytes;
    assert!(vis_idx.iter().all(|&b| b == 0xff));
}

#[test]
fn upload_batch_splits_under_reporting_iterators_past_coalesce_cap() {
    use super::inputs::UploadBatch;
    struct UnderReporting<I>(I);
    impl<I: Iterator> Iterator for UnderReporting<I> {
        type Item = I::Item;
        fn next(&mut self) -> Option<Self::Item> {
            self.0.next()
        }
        fn size_hint(&self) -> (usize, Option<usize>) {
            // Deliberately under-report the upper bound to exercise post-write enforcement.
            (0, Some(1))
        }
    }

    const CAP: usize = 256 * 1024;
    const PREFIX: usize = 200 * 1024;
    const SUFFIX: usize = 100 * 1024;

    // 1. `put()` with an under-reporting byte iterator crossing the 256 KiB coalesce cap.
    let mut batch = UploadBatch::default();
    batch.put_fill("buf", 0, 0xaa, PREFIX);
    batch.put("buf", PREFIX, UnderReporting(std::iter::repeat_n(0xbbu8, SUFFIX)));
    let uploads = batch.uploads();
    assert_eq!(uploads.len(), 2, "must split coalesced upload past 256 KiB cap");
    assert_eq!(uploads[0].offset, 0);
    assert_eq!(uploads[0].bytes.len(), PREFIX);
    assert!(uploads[0].bytes.iter().all(|&b| b == 0xaa));
    assert_eq!(uploads[1].offset, PREFIX);
    assert_eq!(uploads[1].bytes.len(), SUFFIX);
    assert!(uploads[1].bytes.iter().all(|&b| b == 0xbb));
    assert!(uploads[0].bytes.len() <= CAP && uploads[1].bytes.len() <= CAP);

    // 2. `i32()` with an under-reporting iterator crossing the 256 KiB cap.
    batch.clear();
    batch.put_fill("i32_buf", 0, 0x11, PREFIX);
    let count_i32 = SUFFIX / size_of::<i32>();
    batch.i32(
        "i32_buf",
        PREFIX,
        UnderReporting((0..count_i32 as i32).map(|v| v + 7)),
    );
    let uploads = batch.uploads();
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0].offset, 0);
    assert_eq!(uploads[0].bytes.len(), PREFIX);
    assert_eq!(uploads[1].offset, PREFIX);
    assert_eq!(uploads[1].bytes.len(), SUFFIX);
    assert_eq!(
        i32::from_le_bytes(uploads[1].bytes[0..4].try_into().unwrap()),
        7
    );
    assert_eq!(
        i32::from_le_bytes(uploads[1].bytes[SUFFIX - 4..SUFFIX].try_into().unwrap()),
        count_i32 as i32 + 6
    );

    // 3. `i64()` with an under-reporting iterator crossing the 256 KiB cap.
    batch.clear();
    batch.put_fill("i64_buf", 0, 0x22, PREFIX);
    let count_i64 = SUFFIX / size_of::<i64>();
    batch.i64(
        "i64_buf",
        PREFIX,
        UnderReporting((0..count_i64 as i64).map(|v| v * 3 + 1)),
    );
    let uploads = batch.uploads();
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0].offset, 0);
    assert_eq!(uploads[0].bytes.len(), PREFIX);
    assert_eq!(uploads[1].offset, PREFIX);
    assert_eq!(uploads[1].bytes.len(), SUFFIX);
    assert_eq!(
        i64::from_le_bytes(uploads[1].bytes[0..8].try_into().unwrap()),
        1
    );
    assert_eq!(
        i64::from_le_bytes(uploads[1].bytes[SUFFIX - 8..SUFFIX].try_into().unwrap()),
        (count_i64 as i64 - 1) * 3 + 1
    );

    // 4. A single write > 256 KiB (starting on a fresh or zero-length prior slot) stays intact
    //    without leaving an empty 0-byte upload behind.
    batch.clear();
    batch.put_bytes("single", 0, &[]);
    batch.put(
        "single",
        0,
        UnderReporting(std::iter::repeat_n(0xccu8, CAP + 1024)),
    );
    let uploads = batch.uploads();
    assert_eq!(uploads.len(), 1);
    assert_eq!(uploads[0].offset, 0);
    assert_eq!(uploads[0].bytes.len(), CAP + 1024);

    // 5. Post-split `begin_slot` state: a subsequent contiguous write within the cap coalesces
    //    onto the newly split second upload, while a further contiguous write crossing the cap
    //    opens a third upload at the exact byte offset.
    batch.clear();
    batch.put_fill("cont", 0, 0x10, PREFIX);
    batch.put("cont", PREFIX, UnderReporting(std::iter::repeat_n(0x20u8, SUFFIX)));
    const TAIL_SMALL: usize = 64 * 1024;
    const TAIL_OVER: usize = 128 * 1024;
    batch.put_fill("cont", PREFIX + SUFFIX, 0x30, TAIL_SMALL);
    batch.put_fill("cont", PREFIX + SUFFIX + TAIL_SMALL, 0x40, TAIL_OVER);
    let uploads = batch.uploads();
    assert_eq!(uploads.len(), 3);
    assert_eq!(uploads[0].offset, 0);
    assert_eq!(uploads[0].bytes.len(), PREFIX);
    assert!(uploads[0].bytes.iter().all(|&b| b == 0x10));
    assert_eq!(uploads[1].offset, PREFIX);
    assert_eq!(uploads[1].bytes.len(), SUFFIX + TAIL_SMALL);
    assert!(uploads[1].bytes[..SUFFIX].iter().all(|&b| b == 0x20));
    assert!(uploads[1].bytes[SUFFIX..].iter().all(|&b| b == 0x30));
    assert_eq!(uploads[2].offset, PREFIX + SUFFIX + TAIL_SMALL);
    assert_eq!(uploads[2].bytes.len(), TAIL_OVER);
    assert!(uploads[2].bytes.iter().all(|&b| b == 0x40));

    // 6. Oversized overshot write (> 256 KiB suffix on a non-empty prefix) keeps the suffix
    //    intact as one upload and trims the oversized capacity retained on the first slot.
    let mut fresh = UploadBatch::default();
    const BIG_SUFFIX: usize = 512 * 1024;
    fresh.put_fill("big", 0, 0x55, PREFIX);
    fresh.put("big", PREFIX, UnderReporting(std::iter::repeat_n(0x66u8, BIG_SUFFIX)));
    let uploads = fresh.uploads();
    assert_eq!(uploads.len(), 2);
    assert_eq!(uploads[0].offset, 0);
    assert_eq!(uploads[0].bytes.len(), PREFIX);
    assert_eq!(uploads[1].offset, PREFIX);
    assert_eq!(uploads[1].bytes.len(), BIG_SUFFIX);
    assert!(
        fresh.slot_capacity(0) <= CAP,
        "split must trim retained over-capacity on prior slot (got {})",
        fresh.slot_capacity(0)
    );
    // `snapshot_owned` preserves the exact split uploads produced by `uploads()`.
    let snap = fresh.snapshot_owned();
    assert_eq!(snap.len(), uploads.len());
    for (owned, view) in snap.iter().zip(uploads.iter()) {
        assert_eq!(owned.buffer.as_str(), view.buffer);
        assert_eq!(owned.offset, view.offset);
        assert_eq!(owned.bytes.as_slice(), view.bytes);
    }
}

#[test]
fn packed_inputs_uploads_respect_coalesce_cap_and_preserve_contiguous_ranges() {
    // Exercise `PackedInputs::uploads()` directly on a 64-lane Init step, verifying that
    // worker-facing `Upload<'_>` slices stay within the 256 KiB coalesce cap and preserve
    // strictly non-overlapping offsets per target buffer.
    let lanes = 64usize;
    let mut cfg = config();
    cfg.limits.request_slots = lanes;
    cfg.limits.max_active = lanes;
    cfg.limits.pages = 512;
    cfg.limits.snapshots = 128;
    cfg.speculative_widths = vec![];
    cfg.speculative_token_capacity = 0;
    cfg.contract.vocabulary = 128;
    cfg.contract.input_vocabulary = 128;
    let extra: Vec<_> = cfg
        .contract
        .graphs
        .iter()
        .filter(|g| {
            g.graph.split('-').nth(1) == Some("4")
                && g.graph.split('-').nth(2) == Some("1")
                && matches!(
                    g.kind,
                    GraphOperation::Init | GraphOperation::Decode | GraphOperation::Snapshot
                )
        })
        .cloned()
        .map(|mut g| {
            let parts: Vec<_> = g.graph.split('-').collect();
            g.graph = format!("{}-{lanes}-{}", parts[0], parts[2]);
            g
        })
        .collect();
    cfg.contract.graphs.extend(extra);

    let mut m = manifest(&cfg);
    for (idx, g) in m.graphs.iter_mut().enumerate() {
        g.handle = idx + 1;
    }
    m.validate().unwrap();
    let mut inputs = Inputs::new(&cfg, &m).unwrap();
    let mut scheduler =
        RequestScheduler::new(cfg.identity, cfg.limits, scheduler_capabilities(&cfg)).unwrap();
    scheduler.measured_graph_durations(&m.graphs).unwrap();
    let mut admissions: Vec<Option<Admission>> = (0..lanes).map(|_| None).collect();
    for i in 0..lanes {
        let prompt: Vec<u32> = (0..16).map(|k| ((i + k) % 120) as u32).collect();
        let handle = scheduler
            .admit(RequestSpec {
                message_boundaries: vec![],
                prompt: prompt.clone(),
                conditioning: vec![],
                max_new_tokens: 4,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .unwrap();
        admissions[handle.slot as usize] = Some(Admission {
            handle,
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 4,
            prompt,
            data: PromptData {
                positions: (0..16).map(|p| [p as i64; 3]).collect(),
                vision_token_indices: vec![-1; 16],
                ..Default::default()
            },
            grammar: AdmissionGrammar::Disabled,
            ignore_eos: false,
            prompt_logprobs: false,
        });
    }

    let init_step = scheduler.plan().unwrap();
    assert_eq!(init_step.kind, GraphKind::Init);
    assert_eq!(init_step.lanes.len(), lanes);
    scheduler.commit(&init_step, Fence(1)).unwrap();
    pack_inputs(&mut inputs, &cfg, &scheduler, &init_step, &admissions).unwrap();

    let uploads = inputs.uploads();
    assert!(!uploads.is_empty());
    let mut last_end: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for upload in uploads {
        assert!(upload.bytes.len() <= 256 * 1024);
        if let Some(&prev_end) = last_end.get(upload.buffer) {
            assert!(
                upload.offset >= prev_end,
                "overlapping upload for {}: {} < {}",
                upload.buffer,
                upload.offset,
                prev_end
            );
        }
        last_end.insert(upload.buffer, upload.offset + upload.bytes.len());
    }
}

#[test]
#[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
fn bench_c512_c1024_c2048_decode_packed_prefill_and_init_packing() {
    use crate::scheduler::{ScheduledLane, ScheduledStep};
    use std::hint::black_box;
    use std::time::Instant;

    for lanes in [128usize, 256, 512] {
        let mut cfg = config();
        cfg.limits.request_slots = lanes;
        cfg.limits.max_active = lanes;
        cfg.limits.pages = (lanes as u32) * 8;
        cfg.limits.snapshots = (lanes as u32) * 2;
        cfg.speculative_widths = vec![];
        cfg.speculative_token_capacity = 0;
        cfg.contract.vocabulary = 128;
        cfg.contract.input_vocabulary = 128;
        let extra: Vec<_> = cfg
            .contract
            .graphs
            .iter()
            .filter(|g| {
                g.graph.split('-').nth(1) == Some("4")
                    && g.graph.split('-').nth(2) == Some("1")
                    && matches!(g.kind, GraphOperation::Init | GraphOperation::Decode)
            })
            .cloned()
            .map(|mut g| {
                let parts: Vec<_> = g.graph.split('-').collect();
                g.graph = format!("{}-{lanes}-{}", parts[0], parts[2]);
                g
            })
            .collect();
        cfg.contract.graphs.extend(extra);
        let mut m = manifest(&cfg);
        for (idx, g) in m.graphs.iter_mut().enumerate() {
            g.handle = idx + 1;
        }
        m.validate().unwrap();
        let mut inputs = Inputs::new(&cfg, &m).unwrap();
        let mut scheduler =
            RequestScheduler::new(cfg.identity, cfg.limits, scheduler_capabilities(&cfg)).unwrap();
        scheduler.measured_graph_durations(&m.graphs).unwrap();
        let mut admissions: Vec<Option<Admission>> = (0..lanes).map(|_| None).collect();
        for _ in 0..lanes {
            let handle = scheduler
                .admit(RequestSpec {
                    message_boundaries: vec![],
                    prompt: vec![7; 4],
                    conditioning: vec![],
                    max_new_tokens: 16,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap();
            admissions[handle.slot as usize] = Some(Admission {
                handle,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 16,
                prompt: vec![7; 4],
                data: PromptData {
                    positions: (0..4).map(|p| [p; 3]).collect(),
                    vision_token_indices: vec![-1; 4],
                    ..Default::default()
                },
                grammar: AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
        }
        let init_step = scheduler.plan().unwrap();
        scheduler.commit(&init_step, Fence(1)).unwrap();
        pack_inputs(&mut inputs, &cfg, &scheduler, &init_step, &admissions).unwrap();
        let init_uploads = inputs.uploads().len();
        let init_bytes: usize = inputs.uploads().iter().map(|u| u.bytes.len()).sum();
        const INIT_ITERS: usize = 2_000;
        let t_init = Instant::now();
        for _ in 0..INIT_ITERS {
            inputs.invalidate_mask_caches();
            pack_inputs(&mut inputs, &cfg, &scheduler, &init_step, &admissions).unwrap();
            black_box(inputs.uploads().len());
        }
        let init_us = t_init.elapsed().as_secs_f64() * 1e6 / INIT_ITERS as f64;

        let mut records = vec![CompletionRecord::default(); lanes];
        for lane in &init_step.lanes {
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: 1,
                status: 1,
                token_id: -1,
                ..Default::default()
            };
        }
        scheduler.complete(Fence(1), &records, Default::default()).unwrap();

        let decode_step = ScheduledStep {
            kind: GraphKind::Decode,
            batch_capacity: lanes,
            token_capacity: 1,
            packed_token_capacity: 0,
            draft_tokens: 0,
            lanes: init_step
                .lanes
                .iter()
                .map(|l| ScheduledLane {
                    request: l.request,
                    start_position: 4,
                    tokens: 1,
                })
                .collect(),
            mixed: None,
            requires_feedback: false,
        };
        let decode_idx = m
            .graphs
            .iter()
            .position(|g| g.kind == GraphKind::Decode && g.batch_capacity == lanes)
            .unwrap();
        // Warm cache once.
        pack_inputs_for_graph(&mut inputs, &cfg, &scheduler, &decode_step, &admissions, decode_idx)
            .unwrap();
        let steady_uploads = inputs.uploads().len();
        let steady_bytes: usize = inputs.uploads().iter().map(|u| u.bytes.len()).sum();

        const ITERS: usize = 5_000;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            pack_inputs_for_graph(
                &mut inputs,
                &cfg,
                &scheduler,
                &decode_step,
                &admissions,
                decode_idx,
            )
            .unwrap();
            black_box(inputs.uploads().len());
        }
        let steady_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let t1 = Instant::now();
        for _ in 0..ITERS {
            inputs.invalidate_mask_caches();
            pack_inputs_for_graph(
                &mut inputs,
                &cfg,
                &scheduler,
                &decode_step,
                &admissions,
                decode_idx,
            )
            .unwrap();
            black_box(inputs.uploads().len());
        }
        let uncached_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;
        let uncached_uploads = inputs.uploads().len();
        let uncached_bytes: usize = inputs.uploads().iter().map(|u| u.bytes.len()).sum();

        eprintln!(
            "BENCH lanes={lanes} (fleet C{}): init={init_uploads} uploads ({init_bytes} B, {init_us:.2} us/wave) | decode_steady={steady_uploads} uploads ({steady_bytes} B, {steady_us:.2} us/wave) | decode_uncached={uncached_uploads} uploads ({uncached_bytes} B, {uncached_us:.2} us/wave)",
            lanes * 4,
        );
    }

    // Also benchmark 64-lane packed prefill (4096 packed tokens).
    {
        let lanes = 64usize;
        let mut cfg = config();
        cfg.limits.request_slots = lanes;
        cfg.limits.max_active = lanes;
        cfg.limits.max_sequence_tokens = 4096;
        cfg.limits.prefill_chunk_size = 4096;
        cfg.limits.pages = 1024;
        cfg.limits.snapshots = 128;
        cfg.speculative_widths = vec![];
        cfg.speculative_token_capacity = 0;
        cfg.contract.vocabulary = 128;
        cfg.contract.input_vocabulary = 128;
        let extra: Vec<_> = cfg
            .contract
            .graphs
            .iter()
            .filter(|g| {
                g.graph.split('-').nth(1) == Some("4")
                    && g.graph.split('-').nth(2) == Some("1")
                    && matches!(g.kind, GraphOperation::Init | GraphOperation::Decode)
            })
            .cloned()
            .map(|mut g| {
                let parts: Vec<_> = g.graph.split('-').collect();
                g.graph = format!("{}-{lanes}-{}", parts[0], parts[2]);
                g
            })
            .collect();
        cfg.contract.graphs.extend(extra);
        let mut packed_prefill = cfg
            .contract
            .graphs
            .iter()
            .find(|g| g.kind == GraphOperation::Prefill)
            .unwrap()
            .clone();
        packed_prefill.graph = "Prefill-64-1024-4096".into();
        cfg.contract.graphs.push(packed_prefill);
        let mut m = manifest(&cfg);
        for (idx, g) in m.graphs.iter_mut().enumerate() {
            g.handle = idx + 1;
            if g.name == "Prefill-64-1024-4096" {
                g.batch_capacity = lanes;
                g.token_capacity = 1024;
                g.packed_token_capacity = 4096;
            }
        }
        m.validate().unwrap();
        let mut inputs = Inputs::new(&cfg, &m).unwrap();
        let mut scheduler =
            RequestScheduler::new(cfg.identity, cfg.limits, scheduler_capabilities(&cfg)).unwrap();
        scheduler.measured_graph_durations(&m.graphs).unwrap();
        let mut admissions: Vec<Option<Admission>> = (0..lanes).map(|_| None).collect();
        for i in 0..lanes {
            let prompt: Vec<u32> = (0..64).map(|k| ((i + k) % 120) as u32).collect();
            let handle = scheduler
                .admit(RequestSpec {
                    message_boundaries: vec![],
                    prompt: prompt.clone(),
                    conditioning: vec![],
                    max_new_tokens: 4,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: false,
                    preserve_message_anchor: false,
                })
                .unwrap();
            admissions[handle.slot as usize] = Some(Admission {
                handle,
                sampling: SamplingParameters::default(),
                core_parameters: Default::default(),
                max_new_tokens: 4,
                prompt,
                data: PromptData {
                    positions: (0..64).map(|p| [p as i64; 3]).collect(),
                    vision_token_indices: vec![-1; 64],
                    ..Default::default()
                },
                grammar: AdmissionGrammar::Disabled,
                ignore_eos: false,
                prompt_logprobs: false,
            });
        }
        let init_step = scheduler.plan().unwrap();
        scheduler.commit(&init_step, Fence(1)).unwrap();
        pack_inputs(&mut inputs, &cfg, &scheduler, &init_step, &admissions).unwrap();
        let mut records = vec![CompletionRecord::default(); lanes];
        for lane in &init_step.lanes {
            records[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: 1,
                status: 1,
                token_id: -1,
                ..Default::default()
            };
        }
        scheduler.complete(Fence(1), &records, Default::default()).unwrap();
        let prefill_step = ScheduledStep {
            kind: GraphKind::Prefill,
            batch_capacity: lanes,
            token_capacity: 1024,
            packed_token_capacity: 4096,
            draft_tokens: 0,
            lanes: init_step
                .lanes
                .iter()
                .map(|l| ScheduledLane {
                    request: l.request,
                    start_position: 0,
                    tokens: 64,
                })
                .collect(),
            mixed: None,
            requires_feedback: false,
        };
        let packed_idx = m.graphs.iter().position(|g| g.name == "Prefill-64-1024-4096").unwrap();
        pack_inputs_for_graph(&mut inputs, &cfg, &scheduler, &prefill_step, &admissions, packed_idx)
            .unwrap();
        let uploads = inputs.uploads().len();
        let bytes: usize = inputs.uploads().iter().map(|u| u.bytes.len()).sum();
        const PREFILL_ITERS: usize = 2_000;
        let t0 = Instant::now();
        for _ in 0..PREFILL_ITERS {
            pack_inputs_for_graph(
                &mut inputs,
                &cfg,
                &scheduler,
                &prefill_step,
                &admissions,
                packed_idx,
            )
            .unwrap();
            black_box(inputs.uploads().len());
        }
        let prefill_us = t0.elapsed().as_secs_f64() * 1e6 / PREFILL_ITERS as f64;
        eprintln!(
            "BENCH packed_prefill 64x64=4096 tokens: uploads={uploads} ({bytes} B, {prefill_us:.2} us/wave)"
        );
    }
}
