/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::cell::Cell;
use std::rc::Rc;

use super::*;
use crate::{
    cuda::test_driver,
    execution::{
        ABI_VERSION, BufferDescriptor, Dtype, GraphDescriptor, InputBinding, MAX_TOP_LOGPROBS,
        PROMPT_FIELDS, SamplingMode, TunedBinding, TuningGraphDescriptor,
        readback::{
            MappedSentinel, ReadbackSite, SENTINELS,
            fault::{self, FaultKind, FaultPlan},
            mapped_retries_total, recopies_total, unsettled_total,
        },
    },
};

fn arm(site: ReadbackSite, kind: FaultKind, count: u64) -> fault::Installed {
    fault::install(FaultPlan::new(site, kind, 1, count))
}

const CAPACITY: usize = 4;
const TOKEN_CAP: usize = DEFAULT_COMPLETION_TOKEN_CAPACITY; // 8
const RECORD_FIELDS: usize = COMPLETION_METADATA_FIELDS + TOKEN_CAP;
const FRAME_RECORD_BYTES: usize = CAPACITY * RECORD_FIELDS * size_of::<i64>();
const DRAFT_CAP: usize = 4;
const SURVIVAL_COLS: usize = TOKEN_CAP - 1; // 7
const LOGPROB_FIELDS: usize = 2 * (1 + MAX_TOP_LOGPROBS); // 42
const PROMPT_CAP: usize = 16;

const SPEC_GRAPH: usize = 0;
const SPLIT_PROPOSAL_GRAPH: usize = 1;
const SCORED_PREFILL_GRAPH: usize = 2;

const SPEC_HANDLE: usize = 0x5100;
const SPLIT_HANDLE: usize = 0x5200;
const SPLIT_VERIFY_HANDLE: usize = 0x5250;
const SCORED_HANDLE: usize = 0x5300;
const TUNING_HANDLE: usize = 0x5400;

const UNTOUCHED_MARKER: u32 = 0x1122_3344;

struct Backing {
    frame_index: Box<[u8]>,
    submission_sequence: Box<[u8]>,
    tokens: Box<[u8]>,
    logprob_requested: Box<[u8]>,
    prompt_target_tokens: Box<[u8]>,
    tuning_status: Box<[u8]>,
    tuning_choice: Box<[u8]>,
    completion_records: Box<[u8]>,
    completion_logprobs: Box<[u8]>,
    prompt_logprobs: Box<[u8]>,
    proposal_confidence: Box<[u8]>,
    completion_speculative_survival: Box<[u8]>,
    packed_grammar_drafts: Box<[u8]>,
    packed_grammar_mask: Box<[u8]>,
    readiness_timestamps: Box<[u8]>,
}

struct ReadbackHarness {
    scope: test_driver::Scope,
    executor: Option<GraphExecutor>,
    prefill_checked: Rc<Cell<usize>>,
    _backing: Backing,
}

fn fill_u32_pattern(buf: &mut [u8], value: u32) {
    let bytes = value.to_ne_bytes();
    for chunk in buf.chunks_exact_mut(4) {
        chunk.copy_from_slice(&bytes);
    }
}

fn build_valid_record(slot: usize, seq: i64, emitted: usize, base_tok: i64) -> CompletionRecord {
    let mut tokens = vec![-1i64; TOKEN_CAP];
    for (i, tok) in tokens.iter_mut().enumerate().take(emitted) {
        *tok = base_tok + i as i64;
    }
    let last_token = if emitted > 0 { tokens[emitted - 1] } else { -1 };
    CompletionRecord {
        generation: 100 + slot as i64,
        submission_sequence: seq,
        consumed_tokens: 64 + seq,
        generated_tokens: emitted as i64,
        token_id: last_token,
        status: 1,
        error_code: 0,
        reserved: 0,
        vector: Some(TokenVector {
            emitted_count: emitted as i64,
            offered_drafts: 3,
            accepted_drafts: emitted.saturating_sub(1) as i64,
            copy_offered_mask: 0,
            model_reserved: -1,
            draft_cache_consumed: 0,
            verification_width: 4,
            tokens: tokens.into(),
        }),
    }
}

fn write_record_into(dst: &mut [u8], record: &CompletionRecord) {
    let mut set = |idx: usize, val: i64| {
        dst[idx * 8..(idx + 1) * 8].copy_from_slice(&val.to_ne_bytes());
    };
    set(0, record.generation);
    set(1, record.submission_sequence);
    set(2, record.consumed_tokens);
    set(3, record.generated_tokens);
    set(4, record.token_id);
    set(5, record.status);
    set(6, record.error_code);
    set(7, record.reserved);
    let vec = record.vector.as_ref().unwrap();
    set(8, vec.emitted_count);
    set(9, vec.offered_drafts);
    set(10, vec.accepted_drafts);
    set(11, vec.copy_offered_mask);
    set(12, vec.model_reserved);
    set(13, vec.draft_cache_consumed);
    set(14, 0);
    set(15, vec.verification_width);
    for (t, &tok) in vec.tokens.iter().enumerate() {
        set(COMPLETION_METADATA_FIELDS + t, tok);
    }
}

fn write_logprob_row(dst: &mut [u8], chosen_token: i32, base_lp: f32) {
    let mut set_i32 = |idx: usize, val: i32| {
        dst[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_ne_bytes());
    };
    set_i32(0, chosen_token);
    set_i32(1, base_lp.to_bits() as i32);
    for k in 0..MAX_TOP_LOGPROBS {
        let alt_tok = chosen_token + k as i32;
        let alt_lp = base_lp - (k as f32) * 0.05;
        set_i32(2 + 2 * k, alt_tok);
        set_i32(2 + 2 * k + 1, alt_lp.to_bits() as i32);
    }
}

fn write_prompt_logprob_row(dst: &mut [u8], target: i32, row_idx: usize) {
    let mut set_i32 = |idx: usize, val: i32| {
        dst[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_ne_bytes());
    };
    if target < 0 {
        set_i32(0, -1);
        set_i32(1, f32::NAN.to_bits() as i32);
        set_i32(2, 0);
        for k in 0..MAX_TOP_LOGPROBS {
            set_i32(3 + 2 * k, -1);
            set_i32(4 + 2 * k, f32::NAN.to_bits() as i32);
        }
    } else {
        let chosen_lp = -0.25f32 - (row_idx as f32) * 0.01;
        set_i32(0, target);
        set_i32(1, chosen_lp.to_bits() as i32);
        set_i32(2, 1 + (row_idx as i32 % 3));
        for k in 0..MAX_TOP_LOGPROBS {
            set_i32(3 + 2 * k, target + k as i32);
            set_i32(4 + 2 * k, (chosen_lp - (k as f32) * 0.05).to_bits() as i32);
        }
    }
}

impl ReadbackHarness {
    fn new(mapped_outputs: bool, run_tuning: bool) -> Self {
        let scope = test_driver::Scope::new(false);
        let mut backing = Backing {
            frame_index: vec![0u8; 4].into_boxed_slice(),
            submission_sequence: vec![0u8; 8].into_boxed_slice(),
            tokens: vec![0u8; CAPACITY * 8].into_boxed_slice(),
            logprob_requested: vec![0u8; CAPACITY * 4].into_boxed_slice(),
            prompt_target_tokens: vec![0u8; PROMPT_CAP * 4].into_boxed_slice(),
            tuning_status: vec![0u8; 4].into_boxed_slice(),
            tuning_choice: vec![0u8; 4].into_boxed_slice(),
            completion_records: vec![0u8; 2 * FRAME_RECORD_BYTES].into_boxed_slice(),
            completion_logprobs: vec![0u8; 2 * CAPACITY * TOKEN_CAP * LOGPROB_FIELDS * 4]
                .into_boxed_slice(),
            prompt_logprobs: vec![0u8; 2 * PROMPT_CAP * PROMPT_FIELDS * 4].into_boxed_slice(),
            proposal_confidence: vec![0u8; 2 * CAPACITY * DRAFT_CAP * 4].into_boxed_slice(),
            completion_speculative_survival: vec![0u8; 2 * CAPACITY * SURVIVAL_COLS * 4]
                .into_boxed_slice(),
            packed_grammar_drafts: vec![0u8; CAPACITY * DRAFT_CAP * 4].into_boxed_slice(),
            packed_grammar_mask: vec![0u8; CAPACITY * (DRAFT_CAP + 1) * 2 * 4].into_boxed_slice(),
            readiness_timestamps: vec![0u8; 2 * 3 * 8].into_boxed_slice(),
        };
        // Pre-seed optional outputs with a distinct marker to verify untouched padding lanes
        // are never clobbered by mapped-host sentinel pre-fills.
        fill_u32_pattern(&mut backing.proposal_confidence, UNTOUCHED_MARKER);
        fill_u32_pattern(&mut backing.packed_grammar_drafts, UNTOUCHED_MARKER);
        fill_u32_pattern(&mut backing.completion_logprobs, UNTOUCHED_MARKER);

        let frame_index_addr = backing.frame_index.as_mut_ptr() as usize;
        let seq_addr = backing.submission_sequence.as_mut_ptr() as usize;
        let tokens_addr = backing.tokens.as_mut_ptr() as usize;
        let logprob_req_addr = backing.logprob_requested.as_mut_ptr() as usize;
        let prompt_targets_addr = backing.prompt_target_tokens.as_mut_ptr() as usize;
        let tuning_status_addr = backing.tuning_status.as_mut_ptr() as usize;
        let tuning_choice_addr = backing.tuning_choice.as_mut_ptr() as usize;
        let records_addr = backing.completion_records.as_mut_ptr() as usize;
        let logprobs_addr = backing.completion_logprobs.as_mut_ptr() as usize;
        let prompt_lp_addr = backing.prompt_logprobs.as_mut_ptr() as usize;
        let conf_addr = backing.proposal_confidence.as_mut_ptr() as usize;
        let survival_addr = backing.completion_speculative_survival.as_mut_ptr() as usize;
        let grammar_drafts_addr = backing.packed_grammar_drafts.as_mut_ptr() as usize;
        let grammar_mask_addr = backing.packed_grammar_mask.as_mut_ptr() as usize;
        let readiness_addr = backing.readiness_timestamps.as_mut_ptr() as usize;

        if mapped_outputs {
            scope.register_mapped_host(logprobs_addr, backing.completion_logprobs.len());
            scope.register_mapped_host(prompt_lp_addr, backing.prompt_logprobs.len());
            scope.register_mapped_host(conf_addr, backing.proposal_confidence.len());
            scope.register_mapped_host(survival_addr, backing.completion_speculative_survival.len());
            scope.register_mapped_host(grammar_drafts_addr, backing.packed_grammar_drafts.len());
            scope.register_mapped_host(readiness_addr, backing.readiness_timestamps.len());
        }

        let buffers = vec![
            BufferDescriptor {
                name: "frame_index".into(),
                address: frame_index_addr,
                nbytes: 4,
                dtype: Dtype::Int32,
                shape: vec![1],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "submission_sequence".into(),
                address: seq_addr,
                nbytes: 8,
                dtype: Dtype::Int64,
                shape: vec![1],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "tokens".into(),
                address: tokens_addr,
                nbytes: CAPACITY * 8,
                dtype: Dtype::Int64,
                shape: vec![CAPACITY],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "logprob_requested".into(),
                address: logprob_req_addr,
                nbytes: CAPACITY * 4,
                dtype: Dtype::Int32,
                shape: vec![CAPACITY],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "prompt_target_tokens".into(),
                address: prompt_targets_addr,
                nbytes: PROMPT_CAP * 4,
                dtype: Dtype::Int32,
                shape: vec![PROMPT_CAP],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "tuning_status".into(),
                address: tuning_status_addr,
                nbytes: 4,
                dtype: Dtype::Int32,
                shape: vec![1],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "tuning_choice".into(),
                address: tuning_choice_addr,
                nbytes: 4,
                dtype: Dtype::Int32,
                shape: vec![1],
                strides: vec![1],
            },
            BufferDescriptor {
                name: "completion_records".into(),
                address: records_addr,
                nbytes: 2 * FRAME_RECORD_BYTES,
                dtype: Dtype::Int64,
                shape: vec![2, CAPACITY, RECORD_FIELDS],
                strides: vec![CAPACITY * RECORD_FIELDS, RECORD_FIELDS, 1],
            },
            BufferDescriptor {
                name: "completion_logprobs".into(),
                address: logprobs_addr,
                nbytes: 2 * CAPACITY * TOKEN_CAP * LOGPROB_FIELDS * 4,
                dtype: Dtype::Int32,
                shape: vec![2, CAPACITY, TOKEN_CAP, LOGPROB_FIELDS],
                strides: vec![
                    CAPACITY * TOKEN_CAP * LOGPROB_FIELDS,
                    TOKEN_CAP * LOGPROB_FIELDS,
                    LOGPROB_FIELDS,
                    1,
                ],
            },
            BufferDescriptor {
                name: "prompt_logprobs".into(),
                address: prompt_lp_addr,
                nbytes: 2 * PROMPT_CAP * PROMPT_FIELDS * 4,
                dtype: Dtype::Int32,
                shape: vec![2, PROMPT_CAP, PROMPT_FIELDS],
                strides: vec![PROMPT_CAP * PROMPT_FIELDS, PROMPT_FIELDS, 1],
            },
            BufferDescriptor {
                name: "proposal_confidence".into(),
                address: conf_addr,
                nbytes: 2 * CAPACITY * DRAFT_CAP * 4,
                dtype: Dtype::Float32,
                shape: vec![2, CAPACITY, DRAFT_CAP],
                strides: vec![CAPACITY * DRAFT_CAP, DRAFT_CAP, 1],
            },
            BufferDescriptor {
                name: "completion_speculative_survival".into(),
                address: survival_addr,
                nbytes: 2 * CAPACITY * SURVIVAL_COLS * 4,
                dtype: Dtype::Float32,
                shape: vec![2, CAPACITY, SURVIVAL_COLS],
                strides: vec![CAPACITY * SURVIVAL_COLS, SURVIVAL_COLS, 1],
            },
            BufferDescriptor {
                name: "packed_grammar_drafts".into(),
                address: grammar_drafts_addr,
                nbytes: CAPACITY * DRAFT_CAP * 4,
                dtype: Dtype::Int32,
                shape: vec![CAPACITY, DRAFT_CAP],
                strides: vec![DRAFT_CAP, 1],
            },
            BufferDescriptor {
                name: "packed_grammar_mask".into(),
                address: grammar_mask_addr,
                nbytes: CAPACITY * (DRAFT_CAP + 1) * 2 * 4,
                dtype: Dtype::Int32,
                shape: vec![CAPACITY, DRAFT_CAP + 1, 2],
                strides: vec![(DRAFT_CAP + 1) * 2, 2, 1],
            },
            BufferDescriptor {
                name: "readiness_timestamps".into(),
                address: readiness_addr,
                nbytes: 2 * 3 * 8,
                dtype: Dtype::Int64,
                shape: vec![2, 3],
                strides: vec![3, 1],
            },
        ];

        // Consistent host offsets across all graphs:
        // frame_index: 0..4, submission_sequence: 8..16, tokens: 16..48,
        // logprob_requested: 48..64, prompt_target_tokens: 64..128.
        let common_bindings = vec![
            InputBinding {
                buffer_name: "frame_index".into(),
                host_offset: 0,
                nbytes: 4,
            },
            InputBinding {
                buffer_name: "submission_sequence".into(),
                host_offset: 8,
                nbytes: 8,
            },
            InputBinding {
                buffer_name: "tokens".into(),
                host_offset: 16,
                nbytes: CAPACITY * 8,
            },
        ];
        let mut spec_bindings = common_bindings.clone();
        spec_bindings.push(InputBinding {
            buffer_name: "logprob_requested".into(),
            host_offset: 48,
            nbytes: CAPACITY * 4,
        });
        let mut scored_bindings = spec_bindings.clone();
        scored_bindings.push(InputBinding {
            buffer_name: "prompt_target_tokens".into(),
            host_offset: 64,
            nbytes: PROMPT_CAP * 4,
        });

        let manifest = ExecutionManifest {
            abi_version: ABI_VERSION,
            context: 0x1000,
            device: 0,
            max_active: CAPACITY,
            graphs: vec![
                // Graph 0: Speculative with confidence_width=3 (< DRAFT_CAP=4), survival,
                // completion_logprobs, readiness_timestamps, and tuning dependency.
                GraphDescriptor {
                    name: "speculative4x4".into(),
                    kind: GraphKind::Speculative,
                    sampling_mode: SamplingMode::General,
                    handle: SPEC_HANDLE,
                    batch_capacity: CAPACITY,
                    token_capacity: 4,
                    prefill_capacity: 0,
                    packed_token_capacity: CAPACITY * 4,
                    draft_tokens: 3,
                    confidence_width: 3,
                    estimated_duration_ns: 1_000_000,
                    input_bindings: spec_bindings.clone(),
                    tuned_bindings: vec![TunedBinding {
                        buffer: "tuning_choice".into(),
                        tuning_graph: "select_kernel".into(),
                    }],
                },
                // Graph 1: SplitProposal with batch_capacity=2 (< CAPACITY=4) and
                // confidence_width=2 (< DRAFT_CAP=4) exercising partial-row/col mapped prefill.
                GraphDescriptor {
                    name: "split_proposal2x4".into(),
                    kind: GraphKind::Speculative,
                    sampling_mode: SamplingMode::General,
                    handle: SPLIT_HANDLE,
                    batch_capacity: 2,
                    token_capacity: 4,
                    prefill_capacity: 0,
                    packed_token_capacity: 2,
                    draft_tokens: 2,
                    confidence_width: 2,
                    estimated_duration_ns: 500_000,
                    input_bindings: spec_bindings.clone(),
                    tuned_bindings: Vec::new(),
                },
                // Graph 2: ScoredPrefill exercising prompt_logprobs + prompt_target_tokens.
                GraphDescriptor {
                    name: "scored_prefill16".into(),
                    kind: GraphKind::ScoredPrefill,
                    sampling_mode: SamplingMode::General,
                    handle: SCORED_HANDLE,
                    batch_capacity: 1,
                    token_capacity: PROMPT_CAP,
                    prefill_capacity: 0,
                    packed_token_capacity: 0,
                    draft_tokens: 0,
                    confidence_width: 0,
                    estimated_duration_ns: 1_000_000,
                    input_bindings: scored_bindings,
                    tuned_bindings: Vec::new(),
                },
                // Graph 3: Paired SplitVerify so Graph 1 classifies as SpeculativeRole::SplitProposal.
                GraphDescriptor {
                    name: "split_verify2x4".into(),
                    kind: GraphKind::Speculative,
                    sampling_mode: SamplingMode::General,
                    handle: SPLIT_VERIFY_HANDLE,
                    batch_capacity: 2,
                    token_capacity: 4,
                    prefill_capacity: 0,
                    packed_token_capacity: 8,
                    draft_tokens: 2,
                    confidence_width: 0,
                    estimated_duration_ns: 1_000_000,
                    input_bindings: spec_bindings,
                    tuned_bindings: Vec::new(),
                },
            ],
            peer_copy_graphs: Vec::new(),
            tuning_graphs: vec![TuningGraphDescriptor {
                name: "select_kernel".into(),
                handle: TUNING_HANDLE,
                outputs: vec!["tuning_choice".into()],
                status_buffer: "tuning_status".into(),
            }],
            buffers,
            input_frame_bytes: 128,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: TOKEN_CAP,
            cache: None,
            collectives: None,
            async_transfers: None,
            engram: None,
            offload: None,
            persistent_workers: Vec::new(),
        };

        let prefill_checked = Rc::new(Cell::new(0usize));
        let prefill_counter = prefill_checked.clone();
        let conf_frame_bytes = CAPACITY * DRAFT_CAP * 4;
        let survival_frame_bytes = CAPACITY * SURVIVAL_COLS * 4;
        let lp_frame_bytes = CAPACITY * TOKEN_CAP * LOGPROB_FIELDS * 4;
        let prompt_lp_frame_bytes = PROMPT_CAP * PROMPT_FIELDS * 4;

        scope.set_launch_hook(move |graph| {
            if graph == TUNING_HANDLE {
                // SAFETY: `backing.tuning_status` stays pinned in `ReadbackHarness`.
                unsafe {
                    let prev = i32::from_ne_bytes(*(tuning_status_addr as *const [u8; 4]));
                    assert_eq!(prev, -1, "tuning_status must be reset to -1 before launch");
                    *(tuning_status_addr as *mut [u8; 4]) = 0i32.to_ne_bytes();
                }
                return;
            }
            // SAFETY: All backing buffers stay pinned in `ReadbackHarness` until after `close()`.
            let index =
                unsafe { i32::from_ne_bytes(*(frame_index_addr as *const [u8; 4])) as usize };
            let seq = unsafe { i64::from_ne_bytes(*(seq_addr as *const [u8; 8])) };
            assert!(index < 2);

            let sentinel_bytes = SENTINELS[0].to_le_bytes();
            let marker_bytes = UNTOUCHED_MARKER.to_ne_bytes();

            if graph == SPEC_HANDLE {
                let lp_req = unsafe {
                    std::slice::from_raw_parts(logprob_req_addr as *const i32, CAPACITY)
                };
                if mapped_outputs {
                    // Verify active regions were pre-filled with SENTINELS[0] and padding was untouched.
                    let conf_base = conf_addr + index * conf_frame_bytes;
                    for row in 0..CAPACITY {
                        for col in 0..3 {
                            let off = (row * DRAFT_CAP + col) * 4;
                            let actual = unsafe { *((conf_base + off) as *const [u8; 4]) };
                            assert_eq!(
                                actual, sentinel_bytes,
                                "mapped proposal_confidence ({row},{col}) must be sentinel-prefilled"
                            );
                        }
                        // Column 3 is beyond confidence_width=3: must stay untouched.
                        let pad_off = (row * DRAFT_CAP + 3) * 4;
                        let pad = unsafe { *((conf_base + pad_off) as *const [u8; 4]) };
                        assert_eq!(
                            pad, marker_bytes,
                            "mapped proposal_confidence padding col must not be clobbered"
                        );
                    }
                    let surv_base = survival_addr + index * survival_frame_bytes;
                    let surv_word0 = unsafe { *(surv_base as *const [u8; 4]) };
                    assert_eq!(surv_word0, sentinel_bytes);
                    let ready_base = readiness_addr + index * 24;
                    let ready_word0 = unsafe { *(ready_base as *const [u8; 4]) };
                    assert_eq!(ready_word0, sentinel_bytes);
                    let lp_base = logprobs_addr + index * lp_frame_bytes;
                    for (slot, &flag) in lp_req.iter().enumerate() {
                        let off = slot * TOKEN_CAP * LOGPROB_FIELDS * 4;
                        let word = unsafe { *((lp_base + off) as *const [u8; 4]) };
                        if flag != 0 {
                            assert_eq!(word, sentinel_bytes);
                        } else {
                            assert_eq!(word, marker_bytes);
                        }
                    }
                    prefill_counter.set(prefill_counter.get() + 1);
                }

                // Write valid completion_records, proposal_confidence, survival, logprobs, readiness.
                let rec_base = records_addr + index * FRAME_RECORD_BYTES;
                let conf_base = conf_addr + index * conf_frame_bytes;
                let surv_base = survival_addr + index * survival_frame_bytes;
                let lp_base = logprobs_addr + index * lp_frame_bytes;
                let ready_base = readiness_addr + index * 24;

                for (slot, &req_flag) in lp_req.iter().enumerate() {
                    let emitted = 1 + ((seq as usize + slot) % 3); // 1..=3
                    let base_tok = 1000 + seq * 16 + slot as i64 * 4;
                    let rec = build_valid_record(slot, seq, emitted, base_tok);
                    let row_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            (rec_base + slot * RECORD_FIELDS * 8) as *mut u8,
                            RECORD_FIELDS * 8,
                        )
                    };
                    write_record_into(row_slice, &rec);

                    for col in 0..3 {
                        let conf_val = 0.25f32 + 0.1 * col as f32 + 0.01 * (seq as f32 % 5.0);
                        let off = (slot * DRAFT_CAP + col) * 4;
                        unsafe { *((conf_base + off) as *mut [u8; 4]) = conf_val.to_ne_bytes() };
                    }
                    for col in 0..SURVIVAL_COLS {
                        let surv_val = if col < 3 {
                            0.9f32 - 0.15 * col as f32
                        } else {
                            -1.0f32
                        };
                        let off = (slot * SURVIVAL_COLS + col) * 4;
                        unsafe { *((surv_base + off) as *mut [u8; 4]) = surv_val.to_ne_bytes() };
                    }
                    if req_flag != 0 {
                        for pos in 0..emitted {
                            let tok = (base_tok + pos as i64) as i32;
                            let off = (slot * TOKEN_CAP + pos) * LOGPROB_FIELDS * 4;
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (lp_base + off) as *mut u8,
                                    LOGPROB_FIELDS * 4,
                                )
                            };
                            write_logprob_row(dst, tok, -0.3 - 0.02 * pos as f32);
                        }
                    }
                }
                let triplet = [1000u64 + seq as u64 * 10, 1200 + seq as u64 * 10, 1500 + seq as u64 * 10];
                for (i, val) in triplet.into_iter().enumerate() {
                    unsafe { *((ready_base + i * 8) as *mut [u8; 8]) = val.to_ne_bytes() };
                }
            } else if graph == SPLIT_HANDLE {
                if mapped_outputs {
                    // batch_capacity=2 (< 4), confidence_width=2 (< 4)
                    let conf_base = conf_addr + index * conf_frame_bytes;
                    for row in 0..2 {
                        for col in 0..2 {
                            let off = (row * DRAFT_CAP + col) * 4;
                            let actual = unsafe { *((conf_base + off) as *const [u8; 4]) };
                            assert_eq!(actual, sentinel_bytes);
                        }
                        for col in 2..DRAFT_CAP {
                            let off = (row * DRAFT_CAP + col) * 4;
                            let actual = unsafe { *((conf_base + off) as *const [u8; 4]) };
                            assert_ne!(
                                actual, sentinel_bytes,
                                "mapped proposal_confidence col {col} beyond confidence_width must not be pre-filled"
                            );
                            if col == DRAFT_CAP - 1 {
                                assert_eq!(actual, marker_bytes);
                            }
                        }
                    }
                    // packed_grammar_drafts active rows 0..2 pre-filled; rows 2..4 untouched.
                    for row in 0..2 {
                        for col in 0..DRAFT_CAP {
                            let off = (row * DRAFT_CAP + col) * 4;
                            let actual = unsafe { *((grammar_drafts_addr + off) as *const [u8; 4]) };
                            assert_eq!(actual, sentinel_bytes);
                        }
                    }
                    for row in 2..CAPACITY {
                        let off = row * DRAFT_CAP * 4;
                        let actual = unsafe { *((grammar_drafts_addr + off) as *const [u8; 4]) };
                        assert_eq!(actual, marker_bytes);
                    }
                    prefill_counter.set(prefill_counter.get() + 1);
                }

                let conf_base = conf_addr + index * conf_frame_bytes;
                for row in 0..2 {
                    for col in 0..2 {
                        let conf_val = 0.4f32 + 0.1 * row as f32 + 0.05 * col as f32;
                        let off = (row * DRAFT_CAP + col) * 4;
                        unsafe { *((conf_base + off) as *mut [u8; 4]) = conf_val.to_ne_bytes() };
                    }
                    for col in 0..DRAFT_CAP {
                        let draft_tok = 500 + (seq as i32) * 10 + (row * DRAFT_CAP + col) as i32;
                        let off = (row * DRAFT_CAP + col) * 4;
                        unsafe {
                            *((grammar_drafts_addr + off) as *mut [u8; 4]) =
                                draft_tok.to_ne_bytes();
                        }
                    }
                }
            } else if graph == SCORED_HANDLE {
                let prompt_targets = unsafe {
                    std::slice::from_raw_parts(prompt_targets_addr as *const i32, PROMPT_CAP)
                };
                if mapped_outputs {
                    let plp_base = prompt_lp_addr + index * prompt_lp_frame_bytes;
                    let word0 = unsafe { *(plp_base as *const [u8; 4]) };
                    assert_eq!(word0, sentinel_bytes);
                    prefill_counter.set(prefill_counter.get() + 1);
                }

                // Write valid completion_records and readiness_timestamps + prompt_logprobs.
                let rec_base = records_addr + index * FRAME_RECORD_BYTES;
                for slot in 0..CAPACITY {
                    let rec = if slot == 0 {
                        build_valid_record(slot, seq, 1, 2000 + seq)
                    } else {
                        let mut idle = CompletionRecord::idle(TOKEN_CAP);
                        idle.submission_sequence = seq;
                        idle
                    };
                    let row_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            (rec_base + slot * RECORD_FIELDS * 8) as *mut u8,
                            RECORD_FIELDS * 8,
                        )
                    };
                    write_record_into(row_slice, &rec);
                }
                let ready_base = readiness_addr + index * 24;
                let triplet = [2000u64 + seq as u64, 2100 + seq as u64, 2300 + seq as u64];
                for (i, val) in triplet.into_iter().enumerate() {
                    unsafe { *((ready_base + i * 8) as *mut [u8; 8]) = val.to_ne_bytes() };
                }
                let plp_base = prompt_lp_addr + index * prompt_lp_frame_bytes;
                for (row_idx, &target) in prompt_targets.iter().enumerate() {
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (plp_base + row_idx * PROMPT_FIELDS * 4) as *mut u8,
                            PROMPT_FIELDS * 4,
                        )
                    };
                    write_prompt_logprob_row(dst, target, row_idx);
                }
            }
        });

        let model = scope.stream(manifest.context);
        let copy = scope.stream(manifest.context);
        let mut executor =
            unsafe { GraphExecutor::new_unstarted_with_streams(manifest, model, copy) }.unwrap();
        if run_tuning {
            executor.run_tuning_graph(0).unwrap();
            executor.finish_startup().unwrap();
        }
        Self {
            scope,
            executor: Some(executor),
            prefill_checked,
            _backing: backing,
        }
    }

    fn executor_mut(&mut self) -> &mut GraphExecutor {
        self.executor.as_mut().unwrap()
    }

    fn submit_spec(&mut self, request_logprobs: bool) -> Result<Option<Fence>> {
        let tokens = [1i64, 2, 3, 4];
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        let req = if request_logprobs {
            [1i32, 0, 1, 0]
        } else {
            [0i32; 4]
        };
        let req_bytes: Vec<u8> = req.iter().flat_map(|r| r.to_ne_bytes()).collect();
        self.executor_mut().submit_step(
            SPEC_GRAPH,
            &[
                Upload {
                    buffer: "tokens",
                    offset: 0,
                    bytes: &token_bytes,
                },
                Upload {
                    buffer: "logprob_requested",
                    offset: 0,
                    bytes: &req_bytes,
                },
            ],
            false,
            false,
        )
    }

    fn submit_split_proposal(&mut self) -> Result<Option<Fence>> {
        let tokens = [1i64, 2, 0, 0];
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        let req_bytes = [0u8; CAPACITY * 4];
        self.executor_mut().submit_step_with_options(
            SPLIT_PROPOSAL_GRAPH,
            &[
                Upload {
                    buffer: "tokens",
                    offset: 0,
                    bytes: &token_bytes,
                },
                Upload {
                    buffer: "logprob_requested",
                    offset: 0,
                    bytes: &req_bytes,
                },
            ],
            true,
            true,
            true,
        )
    }

    fn submit_scored_prefill(&mut self, targets: &[i32]) -> Result<Option<Fence>> {
        let tokens = [1i64, 0, 0, 0];
        let token_bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        let req_bytes = [0u8; CAPACITY * 4];
        let target_bytes: Vec<u8> = targets.iter().flat_map(|t| t.to_ne_bytes()).collect();
        self.executor_mut().submit_step(
            SCORED_PREFILL_GRAPH,
            &[
                Upload {
                    buffer: "tokens",
                    offset: 0,
                    bytes: &token_bytes,
                },
                Upload {
                    buffer: "logprob_requested",
                    offset: 0,
                    bytes: &req_bytes,
                },
                Upload {
                    buffer: "prompt_target_tokens",
                    offset: 0,
                    bytes: &target_bytes,
                },
            ],
            false,
            false,
        )
    }
}

impl Drop for ReadbackHarness {
    fn drop(&mut self) {
        if let Some(mut executor) = self.executor.take() {
            let _ = executor.close();
        }
    }
}

#[test]
fn all_seven_wave_readbacks_and_tuning_recover_under_device_copy_faults() {
    // 1. Startup tuning status recovers from unlanded, torn, and corrupt copies.
    for kind in [
        FaultKind::Unlanded,
        FaultKind::TornTail(2),
        FaultKind::CorruptWord {
            offset: 0,
            value: 0x0000_0007,
        },
    ] {
        let mut h = ReadbackHarness::new(false, false);
        let before = recopies_total();
        let _guard = arm(ReadbackSite::TuningStatus, kind, 1);
        h.executor_mut().run_tuning_graph(0).unwrap();
        assert!(recopies_total() > before, "expected recopy for tuning {kind:?}");
    }

    let mut harness = ReadbackHarness::new(false, true);

    // 2. Speculative wave: completion_records, proposal_confidence, survival,
    //    completion_logprobs, readiness_timestamps.
    let spec_cases: &[(ReadbackSite, FaultKind)] = &[
        (ReadbackSite::CompletionRecords, FaultKind::Unlanded),
        (ReadbackSite::CompletionRecords, FaultKind::TornTail(24)),
        (ReadbackSite::CompletionRecords, FaultKind::Previous),
        (ReadbackSite::CompletionRecords, FaultKind::Zeros),
        // Stale submission_sequence (offset 8 in row 0) forces recopy and recovers.
        (
            ReadbackSite::CompletionRecords,
            FaultKind::CorruptWord {
                offset: 8,
                value: 0x0000_0000,
            },
        ),
        (ReadbackSite::ProposalConfidence, FaultKind::Unlanded),
        (ReadbackSite::ProposalConfidence, FaultKind::TornPrefix(8)),
        // Out-of-domain probability 1.5f32 forces recopy and recovers.
        (
            ReadbackSite::ProposalConfidence,
            FaultKind::CorruptWord {
                offset: 0,
                value: 1.5f32.to_bits(),
            },
        ),
        (ReadbackSite::SpeculativeSurvival, FaultKind::Unlanded),
        (ReadbackSite::SpeculativeSurvival, FaultKind::TornTail(12)),
        // Violated monotonicity (col 1 = 0.99 > col 0 = 0.90) forces recopy.
        (
            ReadbackSite::SpeculativeSurvival,
            FaultKind::CorruptWord {
                offset: 4,
                value: 0.99f32.to_bits(),
            },
        ),
        (ReadbackSite::CompletionLogprobs, FaultKind::Unlanded),
        (ReadbackSite::CompletionLogprobs, FaultKind::TornTail(32)),
        // Wrong chosen token ID at word 0 forces recopy and recovers.
        (
            ReadbackSite::CompletionLogprobs,
            FaultKind::CorruptWord {
                offset: 0,
                value: 999_999,
            },
        ),
        (ReadbackSite::ReadinessTimestamps, FaultKind::Unlanded),
        (ReadbackSite::ReadinessTimestamps, FaultKind::Zeros),
    ];

    for &(site, kind) in spec_cases {
        let before = recopies_total();
        let fence = harness.submit_spec(true).unwrap().unwrap();
        let _guard = arm(site, kind, 1);
        let completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.fence, fence);
        assert_eq!(harness.executor_mut().completed_fence(), fence);
        assert!(
            recopies_total() > before,
            "expected recopy telemetry increment for {site:?} {kind:?}"
        );
        assert_eq!(completion.records.len(), CAPACITY);
        assert!(completion.proposal_confidence.as_ref().unwrap()[0][0] > 0.0);
        assert!(completion.speculative_survival.as_ref().unwrap()[0][0] > 0.0);
        assert!(completion.logprobs.as_ref().unwrap()[0][0].is_some());
        assert!(completion.logprobs.as_ref().unwrap()[2][0].is_some());
        assert!(completion.timing.readiness.is_some());
    }

    // 2b. Stale prior-wave completion records (`FaultKind::Previous` across both halves of Wave 2)
    //     agree byte-for-byte on Wave 1's valid payload, fail `submission_sequence` validation,
    //     recopy, and recover Wave 2's records.
    {
        let _guard = fault::install(FaultPlan::new(
            ReadbackSite::CompletionRecords,
            FaultKind::Previous,
            3,
            2,
        ));
        let f1 = harness.submit_spec(false).unwrap().unwrap();
        let c1 = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(c1.fence, f1);
        let before = recopies_total();
        let f2 = harness.submit_spec(false).unwrap().unwrap();
        let c2 = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(c2.fence, f2);
        assert_eq!(c2.records[0].submission_sequence, f2.0 as i64);
        assert!(recopies_total() > before);
        assert_eq!(_guard.injected(), 2);
    }

    // 3. SplitProposal wave: proposal_confidence + packed_grammar_drafts.
    let split_cases: &[(ReadbackSite, FaultKind)] = &[
        (ReadbackSite::PackedGrammarDrafts, FaultKind::Unlanded),
        (ReadbackSite::PackedGrammarDrafts, FaultKind::TornTail(8)),
        (
            ReadbackSite::PackedGrammarDrafts,
            FaultKind::CorruptWord {
                offset: 4,
                value: (-7i32) as u32,
            },
        ),
        (ReadbackSite::ProposalConfidence, FaultKind::Unlanded),
    ];
    for &(site, kind) in split_cases {
        let before = recopies_total();
        let fence = harness.submit_split_proposal().unwrap().unwrap();
        let _guard = arm(site, kind, 1);
        let completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.fence, fence);
        assert!(recopies_total() > before, "expected recopy for {site:?} {kind:?}");
        let drafts = completion.packed_grammar_drafts.as_ref().unwrap();
        assert_eq!(drafts.len(), 2);
        assert_eq!(drafts[0].len(), DRAFT_CAP);
        assert!(drafts[0][0] >= 500);
        let conf = completion.proposal_confidence.as_ref().unwrap();
        assert!(conf[0][0] >= 0.4);
        assert_eq!(conf[0][2], 0.0);
    }

    // 4. ScoredPrefill wave: prompt_logprobs (with masked -1 target and live targets).
    let targets = [-1i32, 42, 77, -1, 108, 255];
    for kind in [
        FaultKind::Unlanded,
        FaultKind::TornTail(16),
        // Corrupt row 1 token ID (42 -> 999) fails prompt_target_tokens cross-check and recovers.
        FaultKind::CorruptWord {
            offset: PROMPT_FIELDS * 4,
            value: 999,
        },
    ] {
        let before = recopies_total();
        let fence = harness.submit_scored_prefill(&targets).unwrap().unwrap();
        let _guard = arm(ReadbackSite::PromptLogprobs, kind, 1);
        let completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.fence, fence);
        assert!(recopies_total() > before, "expected recopy for prompt_logprobs {kind:?}");
        let plp = completion.prompt_logprobs.as_ref().unwrap();
        assert_eq!(plp.len(), targets.len());
        assert!(plp[0].is_none());
        assert_eq!(plp[1].as_ref().unwrap().value.token, 42);
        assert_eq!(plp[2].as_ref().unwrap().value.token, 77);
        assert!(plp[3].is_none());
        assert_eq!(plp[4].as_ref().unwrap().value.token, 108);
        assert_eq!(plp[5].as_ref().unwrap().value.token, 255);
    }
}

#[test]
fn all_wave_readbacks_recover_under_mapped_host_faults() {
    let mut harness = ReadbackHarness::new(true, true);

    // Speculative wave with MappedHost outputs: confidence, survival, logprobs, readiness.
    let spec_cases: &[(ReadbackSite, FaultKind)] = &[
        (ReadbackSite::ProposalConfidence, FaultKind::Unlanded),
        (ReadbackSite::ProposalConfidence, FaultKind::TornTail(8)),
        (
            ReadbackSite::ProposalConfidence,
            FaultKind::CorruptWord {
                offset: 0,
                value: (-0.5f32).to_bits(),
            },
        ),
        (ReadbackSite::SpeculativeSurvival, FaultKind::Unlanded),
        (ReadbackSite::SpeculativeSurvival, FaultKind::TornTail(8)),
        (ReadbackSite::CompletionLogprobs, FaultKind::Unlanded),
        (ReadbackSite::CompletionLogprobs, FaultKind::TornTail(16)),
        (ReadbackSite::ReadinessTimestamps, FaultKind::Unlanded),
        (ReadbackSite::ReadinessTimestamps, FaultKind::Zeros),
    ];
    for &(site, kind) in spec_cases {
        let before = mapped_retries_total();
        let fence = harness.submit_spec(true).unwrap().unwrap();
        // Arm count=2 so both snapshots of attempt 0 see the fault, forcing retry attempt 1.
        let _guard = arm(site, kind, 2);
        let completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.fence, fence);
        assert!(
            mapped_retries_total() > before,
            "expected mapped retry for {site:?} {kind:?}"
        );
    }

    // SplitProposal wave with MappedHost confidence + packed_grammar_drafts.
    for &(site, kind) in &[
        (ReadbackSite::PackedGrammarDrafts, FaultKind::Unlanded),
        (ReadbackSite::PackedGrammarDrafts, FaultKind::TornTail(4)),
        (
            ReadbackSite::PackedGrammarDrafts,
            FaultKind::CorruptWord {
                offset: 0,
                value: (-2i32) as u32,
            },
        ),
        (ReadbackSite::ProposalConfidence, FaultKind::Unlanded),
    ] {
        let before = mapped_retries_total();
        let fence = harness.submit_split_proposal().unwrap().unwrap();
        let _guard = arm(site, kind, 2);
        let completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.fence, fence);
        assert!(mapped_retries_total() > before);
        assert_eq!(completion.packed_grammar_drafts.as_ref().unwrap().len(), 2);
    }

    // ScoredPrefill wave with MappedHost prompt_logprobs.
    let targets = [-1i32, 11, 22, 33];
    for kind in [
        FaultKind::Unlanded,
        FaultKind::TornTail(12),
        FaultKind::CorruptWord {
            offset: PROMPT_FIELDS * 4,
            value: 777,
        },
    ] {
        let before = mapped_retries_total();
        let fence = harness.submit_scored_prefill(&targets).unwrap().unwrap();
        let _guard = arm(ReadbackSite::PromptLogprobs, kind, 2);
        let completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.fence, fence);
        assert!(mapped_retries_total() > before);
        let plp = completion.prompt_logprobs.as_ref().unwrap();
        assert_eq!(plp[1].as_ref().unwrap().value.token, 11);
    }

    // Launch hook verified sentinel pre-fill and padding preservation on every single wave.
    assert!(harness.prefill_checked.get() >= spec_cases.len() + 4 + 3);
}

#[test]
fn pipelined_recopy_uses_dedicated_recopy_stream_without_touching_copy_stream() {
    let mut harness = ReadbackHarness::new(false, true);
    let (_model_id, copy_id, recopy_id) = harness.executor_mut().stream_ids().unwrap();
    assert_ne!(copy_id, recopy_id);

    // Enqueue both frames back-to-back so Frame 1 is already pending on `copy` when Frame 0 polls.
    let f0 = harness.submit_spec(true).unwrap().unwrap();
    let f1 = harness.submit_spec(true).unwrap().unwrap();
    assert_eq!(harness.executor_mut().outstanding(), 2);

    // Clear initial submission download counts so we isolate recopy stream traffic during poll(f0).
    harness.scope.reset_download_counts();

    let recopy_before = recopies_total();
    let _g0 = arm(ReadbackSite::CompletionRecords, FaultKind::Unlanded, 1);
    let c0 = harness.executor_mut().poll().unwrap().unwrap();
    drop(_g0);
    assert_eq!(c0.fence, f0);
    assert!(recopies_total() > recopy_before);
    assert!(
        harness.scope.downloads_on_stream(recopy_id) >= 1,
        "recopy must run on dedicated recopy stream"
    );
    assert_eq!(
        harness.scope.downloads_on_stream(copy_id),
        0,
        "recopy must never enqueue onto copy stream while Frame 1 is pending"
    );

    // Frame 1 also recovers cleanly on `recopy` (including 2D pitched logprobs recopy).
    harness.scope.reset_download_counts();
    let _g1 = arm(ReadbackSite::CompletionLogprobs, FaultKind::Unlanded, 1);
    let c1 = harness.executor_mut().poll().unwrap().unwrap();
    assert_eq!(c1.fence, f1);
    assert!(harness.scope.downloads_on_stream(recopy_id) >= 1);
    assert_eq!(harness.scope.downloads_on_stream(copy_id), 0);
}

#[test]
fn exhausted_unlanded_and_invalid_readbacks_fail_closed_and_poison_executor() {
    // 1. Exhausted unlanded tuning status fails closed (never interpreted as status == 0).
    {
        let mut h = ReadbackHarness::new(false, false);
        let before = unsettled_total();
        let _guard = arm(ReadbackSite::TuningStatus, FaultKind::Unlanded, 100);
        let err = h.executor_mut().run_tuning_graph(0).unwrap_err();
        assert!(
            matches!(err, Error::Execution(ExecutionError::Completion(_))),
            "expected Completion error for unsettled tuning status, got {err}"
        );
        assert!(unsettled_total() > before);
    }

    // 2. Exhausted unlanded and persistent semantic failure across every wave site
    //    (both DeviceCopy and MappedHost) fail closed, poison, and never advance completed_fence.
    #[derive(Clone, Copy)]
    enum WaveKind {
        Spec,
        Split,
        Scored,
    }
    let cases: &[(ReadbackSite, WaveKind, FaultKind)] = &[
        (
            ReadbackSite::CompletionRecords,
            WaveKind::Spec,
            FaultKind::CorruptWord {
                offset: 8,
                value: 0,
            },
        ),
        (
            ReadbackSite::ProposalConfidence,
            WaveKind::Spec,
            FaultKind::CorruptWord {
                offset: 0,
                value: 2.0f32.to_bits(),
            },
        ),
        (
            ReadbackSite::SpeculativeSurvival,
            WaveKind::Spec,
            FaultKind::CorruptWord {
                offset: 0,
                value: 2.0f32.to_bits(),
            },
        ),
        (
            ReadbackSite::CompletionLogprobs,
            WaveKind::Spec,
            FaultKind::CorruptWord {
                offset: 0,
                value: 999_999,
            },
        ),
        (
            ReadbackSite::ReadinessTimestamps,
            WaveKind::Spec,
            FaultKind::Zeros,
        ),
        (
            ReadbackSite::PackedGrammarDrafts,
            WaveKind::Split,
            FaultKind::CorruptWord {
                offset: 0,
                value: (-5i32) as u32,
            },
        ),
        (
            ReadbackSite::PromptLogprobs,
            WaveKind::Scored,
            FaultKind::CorruptWord {
                offset: PROMPT_FIELDS * 4,
                value: 123_456,
            },
        ),
    ];

    for mapped in [false, true] {
        for &(site, wave, semantic_fault) in cases {
            if mapped && site == ReadbackSite::CompletionRecords {
                // On non-WDDM platforms completion_records always uses DeviceCopy.
                continue;
            }
            for (is_unlanded, fault_kind) in [(true, FaultKind::Unlanded), (false, semantic_fault)]
            {
                let mut h = ReadbackHarness::new(mapped, true);
                let prev_fence = h.executor_mut().completed_fence();
                let before_unsettled = unsettled_total();
                let targets = [-1i32, 42, 77];
                match wave {
                    WaveKind::Spec => {
                        let _ = h.submit_spec(true).unwrap().unwrap();
                    }
                    WaveKind::Split => {
                        let _ = h.submit_split_proposal().unwrap().unwrap();
                    }
                    WaveKind::Scored => {
                        let _ = h.submit_scored_prefill(&targets).unwrap().unwrap();
                    }
                }
                let _guard = arm(site, fault_kind, 200);
                let err = h.executor_mut().poll().unwrap_err();
                assert!(
                    h.executor_mut().is_poisoned(),
                    "executor must poison on {site:?} mapped={mapped} fault={fault_kind:?}"
                );
                assert_eq!(
                    h.executor_mut().completed_fence(),
                    prev_fence,
                    "completed_fence must not advance on readback failure"
                );
                assert!(
                    unsettled_total() > before_unsettled,
                    "unsettled_total must increment"
                );
                if is_unlanded {
                    assert!(
                        matches!(err, Error::Execution(ExecutionError::Completion(_))),
                        "expected Completion error for unlanded {site:?}, got {err}"
                    );
                }
                assert!(matches!(
                    h.executor_mut().poll().unwrap_err(),
                    Error::Execution(ExecutionError::Poisoned(_))
                ));
            }
        }
    }
}

#[test]
#[ignore = "off-card CPU release A/B microbenchmark; run with --release -- --ignored --nocapture --test-threads=1"]
fn bench_readback_hardening_c2048_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    use crate::execution::readback::{
        align_half, copy_from_mapped_volatile, fill_mapped_u32_volatile, fill_sentinel_u32,
        settle_device_and_decode, settle_mapped_and_decode,
    };

    for (label, lanes, iters) in [("C32", 32usize, 10_000usize), ("C2048_per_rank", 512, 3_000)] {
        let token_cap = DEFAULT_COMPLETION_TOKEN_CAPACITY; // 8
        let fields = COMPLETION_METADATA_FIELDS + token_cap; // 24
        let rec_bytes = lanes * fields * size_of::<i64>();
        let conf_cols = 3usize;
        let conf_bytes = lanes * conf_cols * size_of::<f32>();
        let surv_cols = token_cap - 1;
        let surv_bytes = lanes * surv_cols * size_of::<f32>();
        let draft_bytes = lanes * conf_cols * size_of::<i32>();
        let ready_bytes = 3 * size_of::<u64>();

        let fence = Fence(77);
        let mut rec_src = vec![0u8; rec_bytes];
        let mut conf_src = vec![0u8; conf_bytes];
        let mut surv_src = vec![0u8; surv_bytes];
        let mut draft_src = vec![0u8; draft_bytes];
        let mut ready_src = vec![0u8; ready_bytes];

        for slot in 0..lanes {
            let rec = build_valid_record(slot, fence.0 as i64, 4, 2000 + slot as i64 * 4);
            write_record_into(&mut rec_src[slot * fields * 8..(slot + 1) * fields * 8], &rec);
            for c in 0..conf_cols {
                let v = 0.85f32 - 0.1 * c as f32;
                let off = (slot * conf_cols + c) * 4;
                conf_src[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                let tok = 500 + (slot * conf_cols + c) as i32;
                draft_src[off..off + 4].copy_from_slice(&tok.to_ne_bytes());
            }
            for c in 0..surv_cols {
                let v = if c < 3 { 0.9f32 - 0.1 * c as f32 } else { -1.0f32 };
                let off = (slot * surv_cols + c) * 4;
                surv_src[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
        for (i, val) in [1_000u64, 1_500, 2_000].into_iter().enumerate() {
            ready_src[i * 8..(i + 1) * 8].copy_from_slice(&val.to_ne_bytes());
        }

        // Baseline: raw decode without sentinel pre-fill or witness checks.
        let mut base_checksum = 0u64;
        let t0 = Instant::now();
        for _ in 0..iters {
            let r = black_box(decode_records(black_box(&rec_src), fence, lanes, fields).unwrap());
            let c = black_box(
                decode_proposal_confidence(
                    black_box(&conf_src),
                    lanes,
                    token_cap,
                    lanes,
                    conf_cols,
                    conf_cols,
                )
                .unwrap(),
            );
            let s = black_box(
                decode_speculative_survival(black_box(&surv_src), &r, lanes, token_cap).unwrap(),
            );
            let d = black_box(
                decode_packed_grammar_drafts(black_box(&draft_src), lanes, conf_cols).unwrap(),
            );
            let rd = black_box(decode_readiness(black_box(&ready_src), Some(10_000)).unwrap());
            base_checksum = base_checksum.wrapping_add(
                r[lanes - 1].token_id as u64
                    + c[0][0].to_bits() as u64
                    + s[0][0].to_bits() as u64
                    + d[0][0] as u64
                    + rd.wait_ns(),
            );
        }
        let base_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Hardened DeviceCopy steady path: sentinel pre-fill + AVX2 settle + per-row decode.
        // Pre-fill cost runs during submit_step_inner; settlement runs during poll.
        // Measure total CPU overhead of sentinel pre-fill + settlement + decode combined.
        let rec_half = align_half(rec_bytes).unwrap();
        let mut rec_stage = vec![0u8; 2 * rec_half];
        let conf_half = align_half(conf_bytes).unwrap();
        let mut conf_stage = vec![0u8; 2 * conf_half];
        let surv_half = align_half(surv_bytes).unwrap();
        let mut surv_stage = vec![0u8; 2 * surv_half];
        let draft_half = align_half(draft_bytes).unwrap();
        let mut draft_stage = vec![0u8; 2 * draft_half];
        let ready_half = align_half(ready_bytes).unwrap();
        let mut ready_stage = vec![0u8; 2 * ready_half];

        let mut prefill_scratch =
            vec![0u8; 2 * (rec_bytes + conf_bytes + surv_bytes + draft_bytes + ready_bytes)];
        rec_stage[..rec_bytes].copy_from_slice(&rec_src);
        rec_stage[rec_half..rec_half + rec_bytes].copy_from_slice(&rec_src);
        conf_stage[..conf_bytes].copy_from_slice(&conf_src);
        conf_stage[conf_half..conf_half + conf_bytes].copy_from_slice(&conf_src);
        surv_stage[..surv_bytes].copy_from_slice(&surv_src);
        surv_stage[surv_half..surv_half + surv_bytes].copy_from_slice(&surv_src);
        draft_stage[..draft_bytes].copy_from_slice(&draft_src);
        draft_stage[draft_half..draft_half + draft_bytes].copy_from_slice(&draft_src);
        ready_stage[..ready_bytes].copy_from_slice(&ready_src);
        ready_stage[ready_half..ready_half + ready_bytes].copy_from_slice(&ready_src);

        let mut dev_checksum = 0u64;
        let t1 = Instant::now();
        for _ in 0..iters {
            // Submit-side pre-fill cost (into separate buffer so pre-landed stage stays valid).
            fill_sentinel_u32(black_box(&mut prefill_scratch), SENTINELS[0]);

            let (r_lo, r_hi) = rec_stage.split_at_mut(rec_half);
            let r = black_box(
                settle_device_and_decode(
                    ReadbackSite::CompletionRecords,
                    Witness::Agree,
                    &mut r_lo[..rec_bytes],
                    &mut r_hi[..rec_bytes],
                    2,
                    |_| unreachable!(),
                    |b| decode_records(b, fence, lanes, fields),
                )
                .unwrap(),
            );
            let (c_lo, c_hi) = conf_stage.split_at_mut(conf_half);
            let c = black_box(
                settle_device_and_decode(
                    ReadbackSite::ProposalConfidence,
                    Witness::Agree,
                    &mut c_lo[..conf_bytes],
                    &mut c_hi[..conf_bytes],
                    2,
                    |_| unreachable!(),
                    |b| {
                        decode_proposal_confidence(b, lanes, token_cap, lanes, conf_cols, conf_cols)
                    },
                )
                .unwrap(),
            );
            let (s_lo, s_hi) = surv_stage.split_at_mut(surv_half);
            let s = black_box(
                settle_device_and_decode(
                    ReadbackSite::SpeculativeSurvival,
                    Witness::Agree,
                    &mut s_lo[..surv_bytes],
                    &mut s_hi[..surv_bytes],
                    2,
                    |_| unreachable!(),
                    |b| decode_speculative_survival(b, &r, lanes, token_cap),
                )
                .unwrap(),
            );
            let (d_lo, d_hi) = draft_stage.split_at_mut(draft_half);
            let d = black_box(
                settle_device_and_decode(
                    ReadbackSite::PackedGrammarDrafts,
                    Witness::Agree,
                    &mut d_lo[..draft_bytes],
                    &mut d_hi[..draft_bytes],
                    2,
                    |_| unreachable!(),
                    |b| decode_packed_grammar_drafts(b, lanes, conf_cols),
                )
                .unwrap(),
            );
            let (rd_lo, rd_hi) = ready_stage.split_at_mut(ready_half);
            let rd = black_box(
                settle_device_and_decode(
                    ReadbackSite::ReadinessTimestamps,
                    Witness::Agree,
                    &mut rd_lo[..ready_bytes],
                    &mut rd_hi[..ready_bytes],
                    2,
                    |_| unreachable!(),
                    |b| decode_readiness(b, Some(10_000)),
                )
                .unwrap(),
            );
            dev_checksum = dev_checksum.wrapping_add(
                r[lanes - 1].token_id as u64
                    + c[0][0].to_bits() as u64
                    + s[0][0].to_bits() as u64
                    + d[0][0] as u64
                    + rd.wait_ns(),
            );
        }
        let device_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        // Hardened MappedHost steady path for proposal_confidence + packed_grammar_drafts.
        let mut mapped_prefill_buf = vec![0u8; conf_bytes + draft_bytes];
        let mut scratch = Vec::new();
        let mut mapped_checksum = 0u64;
        let t2 = Instant::now();
        for _ in 0..iters {
            unsafe {
                fill_mapped_u32_volatile(
                    mapped_prefill_buf.as_mut_ptr(),
                    mapped_prefill_buf.len(),
                    SENTINELS[0],
                );
            }
            let c = black_box(
                settle_mapped_and_decode(
                    ReadbackSite::ProposalConfidence,
                    MappedSentinel::U32,
                    conf_bytes,
                    &mut scratch,
                    |dst| unsafe { copy_from_mapped_volatile(conf_src.as_ptr(), dst) },
                    |b| {
                        decode_proposal_confidence(b, lanes, token_cap, lanes, conf_cols, conf_cols)
                    },
                )
                .unwrap(),
            );
            let d = black_box(
                settle_mapped_and_decode(
                    ReadbackSite::PackedGrammarDrafts,
                    MappedSentinel::U32,
                    draft_bytes,
                    &mut scratch,
                    |dst| unsafe { copy_from_mapped_volatile(draft_src.as_ptr(), dst) },
                    |b| decode_packed_grammar_drafts(b, lanes, conf_cols),
                )
                .unwrap(),
            );
            mapped_checksum =
                mapped_checksum.wrapping_add(c[0][0].to_bits() as u64 + d[0][0] as u64);
        }
        let mapped_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        assert_eq!(base_checksum, dev_checksum);
        assert!(mapped_checksum != 0);
        eprintln!(
            "BENCH_READBACK_HARDENING {label} (lanes={lanes}, iters={iters}): \
             baseline_decode={base_us:.2}us/wave hardened_device_total={device_us:.2}us/wave \
             delta=+{:.2}us/wave hardened_mapped_conf_draft={mapped_us:.2}us/wave",
            device_us - base_us
        );
    }
}

#[cfg(feature = "runtime-core")]
#[test]
#[ignore = "requires CUDA devices selected through CUDA_VISIBLE_DEVICES"]
fn readback_hardening_survives_relaxed_ordering_stress() {
    use std::sync::{Arc, Barrier};
    use std::time::Instant;

    use crate::execution::readback::{
        MappedSentinel, ReadbackSite, SENTINELS, Witness, fill_mapped_u32_volatile,
        mapped_retries_total, recopies_total, settle_device_and_decode, unsettled_total,
    };
    use crate::runtime_core::driver::{CopyEndpoint, CopyParams, Driver};

    const LANES: usize = REQUEST_LANES; // 512 (C2048 per-rank width)
    const TOK_CAP: usize = DEFAULT_COMPLETION_TOKEN_CAPACITY; // 8
    const FIELDS: usize = COMPLETION_METADATA_FIELDS + TOK_CAP; // 24
    const CONF_COLS: usize = 3;
    const SURV_COLS: usize = TOK_CAP - 1; // 7
    const LP_FIELDS: usize = 2 * (1 + MAX_TOP_LOGPROBS); // 42
    const WAVES: usize = 2_000;

    let rec_bytes = LANES * FIELDS * size_of::<i64>();
    let conf_bytes = LANES * CONF_COLS * size_of::<f32>();
    let surv_bytes = LANES * SURV_COLS * size_of::<f32>();
    let draft_bytes = LANES * CONF_COLS * size_of::<i32>();
    let lp_row_bytes = LP_FIELDS * size_of::<i32>();
    let lp_bytes = LANES * lp_row_bytes;
    let ready_bytes = 3 * size_of::<u64>();

    let driver = Arc::new(Driver::load().unwrap());
    let mut device_count = 0;
    unsafe {
        driver.check("cuInit", (driver.init)(0)).unwrap();
        driver
            .check("cuDeviceGetCount", (driver.device_count)(&mut device_count))
            .unwrap();
    }
    assert!(device_count >= 1, "at least one CUDA device is required");

    let recopies_start = recopies_total();
    let retries_start = mapped_retries_total();
    let unsettled_start = unsettled_total();
    let barrier = Arc::new(Barrier::new(device_count as usize));

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for ordinal in 0..device_count {
            let driver = driver.clone();
            let barrier = barrier.clone();
            handles.push(scope.spawn(move || {
                let mut device = 0;
                let mut context = std::ptr::null_mut();
                let mut src_rec = 0u64;
                let mut dst_rec = 0u64;
                let mut src_conf = 0u64;
                let mut dst_conf_dev = 0u64;
                let mut src_surv = 0u64;
                let mut dst_surv = 0u64;
                let mut src_draft = 0u64;
                let mut dst_draft_dev = 0u64;
                let mut src_lp = 0u64;
                let mut dst_lp = 0u64;
                let mut src_ready = 0u64;
                let mut dst_ready = 0u64;

                unsafe {
                    driver
                        .check("cuDeviceGet", (driver.device)(&mut device, ordinal))
                        .unwrap();
                    driver
                        .check(
                            "cuCtxCreate_v2",
                            (driver.context_create)(&mut context, 0, device),
                        )
                        .unwrap();
                    for (ptr, len) in [
                        (&mut src_rec, rec_bytes),
                        (&mut dst_rec, rec_bytes),
                        (&mut src_conf, conf_bytes),
                        (&mut dst_conf_dev, conf_bytes),
                        (&mut src_surv, surv_bytes),
                        (&mut dst_surv, surv_bytes),
                        (&mut src_draft, draft_bytes),
                        (&mut dst_draft_dev, draft_bytes),
                        (&mut src_lp, lp_bytes),
                        (&mut dst_lp, lp_bytes),
                        (&mut src_ready, ready_bytes),
                        (&mut dst_ready, ready_bytes),
                    ] {
                        driver
                            .check("cuMemAlloc_v2", (driver.allocate)(ptr, len))
                            .unwrap();
                    }
                }

                let elapsed = {
                    let model = Stream::open(context as usize, ordinal).unwrap();
                    let copy = Stream::open(context as usize, ordinal).unwrap();
                    let recopy = copy.open_sibling().unwrap();
                    let recopy_event = recopy.event().unwrap();
                    let produced = model.event().unwrap();
                    let transferred = copy.event().unwrap();
                    let mut mapped_scratch = Vec::new();

                    let mapped_conf = model.mapped_host_buffer(conf_bytes).unwrap();
                    let mapped_conf_dev = model.mapped_address(&mapped_conf).unwrap();
                    let mapped_draft = model.mapped_host_buffer(draft_bytes).unwrap();
                    let mapped_draft_dev = model.mapped_address(&mapped_draft).unwrap();

                    let mut rb_rec = Readback::device_copy(&model, rec_bytes).unwrap();
                    let mut rb_conf_dev = Readback::new(&model, dst_conf_dev as usize, conf_bytes).unwrap();
                    let mut rb_conf_map = Readback::new(&model, mapped_conf_dev, conf_bytes).unwrap();
                    let mut rb_surv = Readback::new(&model, dst_surv as usize, surv_bytes).unwrap();
                    let mut rb_draft_dev = Readback::new(&model, dst_draft_dev as usize, draft_bytes).unwrap();
                    let mut rb_draft_map = Readback::new(&model, mapped_draft_dev, draft_bytes).unwrap();
                    let mut rb_lp = Readback::new(&model, dst_lp as usize, lp_bytes).unwrap();
                    let mut rb_ready = Readback::new(&model, dst_ready as usize, ready_bytes).unwrap();
                    assert!(rb_conf_map.mapped_host().is_some());
                    assert!(rb_draft_map.mapped_host().is_some());

                    let mut in_rec = model.host_buffer(rec_bytes).unwrap();
                    let mut in_conf = model.host_buffer(conf_bytes).unwrap();
                    let mut in_surv = model.host_buffer(surv_bytes).unwrap();
                    let mut in_draft = model.host_buffer(draft_bytes).unwrap();
                    let mut in_lp = model.host_buffer(lp_bytes).unwrap();
                    let mut in_ready = model.host_buffer(ready_bytes).unwrap();

                    // Build one CUDA graph copying all GPU source buffers into Device + MappedHost outputs.
                    let mut graph = std::ptr::null_mut();
                    let mut exec = std::ptr::null_mut();
                    unsafe {
                        driver
                            .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                            .unwrap();
                        let add_copy = |src: u64, dst: u64, len: usize| {
                            let endpoint = |address| CopyEndpoint {
                                memory_type: 2,
                                device: address,
                                pitch: len,
                                height: 1,
                                ..CopyEndpoint::default()
                            };
                            let params = CopyParams {
                                source: endpoint(src),
                                destination: endpoint(dst),
                                width: len,
                                height: 1,
                                depth: 1,
                            };
                            let mut node = std::ptr::null_mut();
                            driver
                                .check(
                                    "cuGraphAddMemcpyNode",
                                    (driver.graph_copy)(
                                        &mut node,
                                        graph,
                                        std::ptr::null(),
                                        0,
                                        &params,
                                        context,
                                    ),
                                )
                                .unwrap();
                        };
                        add_copy(src_rec, dst_rec, rec_bytes);
                        add_copy(src_conf, dst_conf_dev, conf_bytes);
                        add_copy(src_conf, mapped_conf_dev as u64, conf_bytes);
                        add_copy(src_surv, dst_surv, surv_bytes);
                        add_copy(src_draft, dst_draft_dev, draft_bytes);
                        add_copy(src_draft, mapped_draft_dev as u64, draft_bytes);
                        add_copy(src_lp, dst_lp, lp_bytes);
                        add_copy(src_ready, dst_ready, ready_bytes);
                        driver
                            .check(
                                "cuGraphInstantiateWithFlags",
                                (driver.graph_instantiate)(&mut exec, graph, 0),
                            )
                            .unwrap();
                    }

                    barrier.wait();
                    let started = Instant::now();

                    for wave in 1..=WAVES {
                        let seq = wave as i64;
                        let fence = Fence(wave as u64);

                        for slot in 0..LANES {
                            let base_tok = 10_000 + seq * 8 + slot as i64;
                            let rec = build_valid_record(slot, seq, 1, base_tok);
                            write_record_into(
                                &mut in_rec.bytes_mut()[slot * FIELDS * 8..(slot + 1) * FIELDS * 8],
                                &rec,
                            );
                            for c in 0..CONF_COLS {
                                let v = 0.1f32 + 0.001 * ((wave + slot + c) % 800) as f32;
                                let off = (slot * CONF_COLS + c) * 4;
                                in_conf.bytes_mut()[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                                let dtok = (wave * 17 + slot * 3 + c) as i32;
                                in_draft.bytes_mut()[off..off + 4]
                                    .copy_from_slice(&dtok.to_ne_bytes());
                            }
                            for c in 0..SURV_COLS {
                                let v = if c < 3 {
                                    0.95f32 - 0.1 * c as f32 - 0.0001 * (wave % 100) as f32
                                } else {
                                    -1.0f32
                                };
                                let off = (slot * SURV_COLS + c) * 4;
                                in_surv.bytes_mut()[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                            }
                            write_logprob_row(
                                &mut in_lp.bytes_mut()[slot * lp_row_bytes..(slot + 1) * lp_row_bytes],
                                base_tok as i32,
                                -0.25 - 0.0001 * (wave % 50) as f32,
                            );
                        }
                        let triplet = [
                            1_000u64 + wave as u64 * 10,
                            1_100 + wave as u64 * 10,
                            1_300 + wave as u64 * 10,
                        ];
                        for (i, val) in triplet.into_iter().enumerate() {
                            in_ready.bytes_mut()[i * 8..(i + 1) * 8]
                                .copy_from_slice(&val.to_ne_bytes());
                        }

                        unsafe {
                            model.upload(src_rec as usize, &in_rec, 0, rec_bytes).unwrap();
                            model.upload(src_conf as usize, &in_conf, 0, conf_bytes).unwrap();
                            model.upload(src_surv as usize, &in_surv, 0, surv_bytes).unwrap();
                            model.upload(src_draft as usize, &in_draft, 0, draft_bytes).unwrap();
                            model.upload(src_lp as usize, &in_lp, 0, lp_bytes).unwrap();
                            model.upload(src_ready as usize, &in_ready, 0, ready_bytes).unwrap();

                            // Pre-fill MappedHost buffers before launch.
                            if let Some((addr, _)) = rb_conf_map.mapped_host() {
                                fill_mapped_u32_volatile(addr as *mut u8, conf_bytes, SENTINELS[0]);
                            }
                            if let Some((addr, _)) = rb_draft_map.mapped_host() {
                                fill_mapped_u32_volatile(addr as *mut u8, draft_bytes, SENTINELS[0]);
                            }
                        }
                        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

                        model.launch(exec as usize).unwrap();
                        model.record(&produced).unwrap();
                        copy.wait(&produced).unwrap();

                        // Exact two-pass ReadbackCopyBatch + 2D pitched logprobs copies.
                        unsafe {
                            let mut downloads = ReadbackCopyBatch::new();
                            let mut submit = |dst: &[u64], src: &[u64], sizes: &[usize]| {
                                copy.copy_batch(dst, src, sizes)
                            };
                            downloads
                                .push_device_half(&mut rb_rec, 0, dst_rec as usize, rec_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_conf_dev, 0, dst_conf_dev as usize, conf_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_surv, 0, dst_surv as usize, surv_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_draft_dev, 0, dst_draft_dev as usize, draft_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_ready, 0, dst_ready as usize, ready_bytes, &mut submit)
                                .unwrap();
                            downloads.flush(&mut submit).unwrap();

                            downloads
                                .push_device_half(&mut rb_rec, 1, dst_rec as usize, rec_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_conf_dev, 1, dst_conf_dev as usize, conf_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_surv, 1, dst_surv as usize, surv_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_draft_dev, 1, dst_draft_dev as usize, draft_bytes, &mut submit)
                                .unwrap();
                            downloads
                                .push_device_half(&mut rb_ready, 1, dst_ready as usize, ready_bytes, &mut submit)
                                .unwrap();
                            downloads.flush(&mut submit).unwrap();

                            rb_lp
                                .prepare_and_enqueue_pitched_copies(
                                    &copy,
                                    dst_lp as usize,
                                    lp_row_bytes,
                                    lp_row_bytes,
                                    LANES,
                                )
                                .unwrap();
                        }
                        copy.record(&transferred).unwrap();
                        while !transferred.completed().unwrap() {
                            std::hint::spin_loop();
                        }

                        // Settle and verify every single buffer against exact expected wave contents.
                        let records = settle_contiguous_readback(
                            &mut rb_rec,
                            ReadbackSite::CompletionRecords,
                            MappedSentinel::U64,
                            dst_rec as usize,
                            rec_bytes,
                            &produced,
                            &recopy,
                            &recopy_event,
                            &mut mapped_scratch,
                            |b| decode_records(b, fence, LANES, FIELDS),
                        )
                        .unwrap();
                        assert_eq!(records[0].token_id, 10_000 + seq * 8);
                        assert_eq!(records[LANES - 1].token_id, 10_000 + seq * 8 + (LANES - 1) as i64);

                        for rb_conf in [&mut rb_conf_dev, &mut rb_conf_map] {
                            let conf = settle_contiguous_readback(
                                rb_conf,
                                ReadbackSite::ProposalConfidence,
                                MappedSentinel::U32,
                                dst_conf_dev as usize,
                                conf_bytes,
                                &produced,
                                &recopy,
                                &recopy_event,
                                &mut mapped_scratch,
                                |b| {
                                    decode_proposal_confidence(
                                        b, LANES, TOK_CAP, LANES, CONF_COLS, CONF_COLS,
                                    )
                                },
                            )
                            .unwrap();
                            let expected = 0.1f32 + 0.001 * (wave % 800) as f32;
                            assert!((conf[0][0] - expected).abs() < 1e-6);
                        }

                        let surv = settle_contiguous_readback(
                            &mut rb_surv,
                            ReadbackSite::SpeculativeSurvival,
                            MappedSentinel::U32,
                            dst_surv as usize,
                            surv_bytes,
                            &produced,
                            &recopy,
                            &recopy_event,
                            &mut mapped_scratch,
                            |b| decode_speculative_survival(b, &records, LANES, TOK_CAP),
                        )
                        .unwrap();
                        assert!(surv[0][0] > 0.9);

                        for rb_draft in [&mut rb_draft_dev, &mut rb_draft_map] {
                            let drafts = settle_contiguous_readback(
                                rb_draft,
                                ReadbackSite::PackedGrammarDrafts,
                                MappedSentinel::U32,
                                dst_draft_dev as usize,
                                draft_bytes,
                                &produced,
                                &recopy,
                                &recopy_event,
                                &mut mapped_scratch,
                                |b| decode_packed_grammar_drafts(b, LANES, CONF_COLS),
                            )
                            .unwrap();
                            assert_eq!(drafts[0][0], (wave * 17) as i32);
                            assert_eq!(
                                drafts[LANES - 1][CONF_COLS - 1],
                                (wave * 17 + (LANES - 1) * 3 + CONF_COLS - 1) as i32
                            );
                        }

                        let ready = settle_contiguous_readback(
                            &mut rb_ready,
                            ReadbackSite::ReadinessTimestamps,
                            MappedSentinel::U64,
                            dst_ready as usize,
                            ready_bytes,
                            &produced,
                            &recopy,
                            &recopy_event,
                            &mut mapped_scratch,
                            |b| decode_readiness(b, Some(10_000)),
                        )
                        .unwrap();
                        assert_eq!(ready.wait_ns(), 100);

                        let (lp_lo, lp_hi) = rb_lp.device_halves_mut(lp_bytes).unwrap();
                        let lp_first = settle_device_and_decode(
                            ReadbackSite::CompletionLogprobs,
                            Witness::Agree,
                            lp_lo,
                            lp_hi,
                            2,
                            |slot| {
                                recopy.wait(&produced)?;
                                unsafe {
                                    recopy.download_2d_raw(
                                        slot.as_mut_ptr().cast(),
                                        dst_lp as usize,
                                        lp_row_bytes,
                                        lp_row_bytes,
                                        LANES,
                                    )?;
                                }
                                recopy.record(&recopy_event)?;
                                recopy_event.synchronize()
                            },
                            |b| {
                                for slot in 0..LANES {
                                    let expected = 10_000 + seq * 8 + slot as i64;
                                    let row = &b[slot * lp_row_bytes..(slot + 1) * lp_row_bytes];
                                    let decoded = decode_logprob_position(
                                        row,
                                        expected,
                                        MAX_TOP_LOGPROBS,
                                        &[],
                                        LP_FIELDS,
                                    )?;
                                    if slot == LANES - 1 {
                                        return Ok(decoded.token);
                                    }
                                }
                                unreachable!()
                            },
                        )
                        .unwrap();
                        assert_eq!(lp_first as i64, 10_000 + seq * 8 + (LANES - 1) as i64);
                    }

                    let elapsed = started.elapsed();
                    recopy.synchronize().unwrap();
                    copy.synchronize().unwrap();
                    model.synchronize().unwrap();
                    unsafe {
                        driver
                            .check("cuGraphExecDestroy", (driver.executable_destroy)(exec))
                            .unwrap();
                        driver
                            .check("cuGraphDestroy", (driver.graph_destroy)(graph))
                            .unwrap();
                    }
                    elapsed
                };

                unsafe {
                    for ptr in [
                        src_rec,
                        dst_rec,
                        src_conf,
                        dst_conf_dev,
                        src_surv,
                        dst_surv,
                        src_draft,
                        dst_draft_dev,
                        src_lp,
                        dst_lp,
                        src_ready,
                        dst_ready,
                    ] {
                        driver.check("cuMemFree_v2", (driver.free)(ptr)).unwrap();
                    }
                    driver
                        .check("cuCtxDestroy_v2", (driver.context_destroy)(context))
                        .unwrap();
                }
                (ordinal, elapsed)
            }));
        }

        for handle in handles {
            let (ordinal, elapsed) = handle.join().unwrap();
            let us_per_wave = elapsed.as_secs_f64() * 1e6 / WAVES as f64;
            eprintln!(
                "RELAXED_ORDERING_STRESS gpu={ordinal} waves={WAVES} lanes={LANES} avg={us_per_wave:.2}us/wave"
            );
        }
    });

    let recopies = recopies_total() - recopies_start;
    let retries = mapped_retries_total() - retries_start;
    let unsettled = unsettled_total() - unsettled_start;
    assert_eq!(unsettled, 0, "no readback may remain unsettled");
    eprintln!(
        "RELAXED_ORDERING_STRESS_SUMMARY gpus={device_count} waves_per_gpu={WAVES} \
         recopies={recopies} mapped_retries={retries} unsettled={unsettled}"
    );
}
