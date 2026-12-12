/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Workload schema and deterministic token-sequence materialization for `dp_ep_trace_sim`.
//!
//! Because multi-turn agent sessions grow as strict prefix chains, each trace materializes
//! a single `Arc<Vec<u32>>` of length `max(turn.prompt_tokens)`. Every turn slices
//! `&full_tokens[..turn.prompt_tokens]`, so Helios's live `RequestScheduler`,
//! `PrefixCheckpointCache`, `DpRouter`, and prefix coalescing operate on exact token-level
//! prefix chains with minimal memory overhead.

use std::collections::HashMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

/// Input workload JSON consumed by `dp_ep_trace_sim`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimWorkload {
    #[serde(default = "default_page_tokens")]
    pub page_tokens: usize,
    /// Aligned shared system+tools preamble length in tokens (17,792 on DSV4.1 traces).
    #[serde(default = "default_shared_head_tokens")]
    pub shared_head_tokens: usize,
    /// Ordered multi-turn traces in playback order.
    pub traces: Vec<SimTrace>,
}

fn default_page_tokens() -> usize {
    128
}

fn default_shared_head_tokens() -> usize {
    17_792
}

/// One multi-turn session trace (base or salted replica).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimTrace {
    pub id: String,
    #[serde(default)]
    pub source_session: String,
    #[serde(default)]
    pub replica_index: usize,
    #[serde(default = "default_true")]
    pub shared_head: bool,
    #[serde(default)]
    pub session_boundary: usize,
    #[serde(default = "default_true")]
    pub has_tools: bool,
    #[serde(default)]
    pub shared_prefix_key: Option<String>,
    #[serde(default)]
    pub shared_prefix_tokens: usize,
    pub turns: Vec<SimTurn>,
}

fn default_true() -> bool {
    true
}

/// One turn within a multi-turn trace.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SimTurn {
    pub turn_index: usize,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default)]
    pub think_ms: f64,
}

fn default_max_tokens() -> usize {
    8_192
}

/// Materialized trace with a single shared token buffer across all turns.
#[derive(Debug, Clone)]
pub struct PreparedTrace {
    pub trace_idx: usize,
    pub id: String,
    pub source_session: String,
    pub shared_head: bool,
    pub session_boundary: usize,
    pub has_tools: bool,
    pub turns: Vec<PreparedTurn>,
    pub full_tokens: Arc<Vec<u32>>,
}

/// One turn with scaled completion target and message-boundary positions.
#[derive(Debug, Clone)]
pub struct PreparedTurn {
    pub turn_index: usize,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub max_tokens: usize,
    pub think_ns: u64,
    pub message_boundaries: Vec<usize>,
}

fn hash64(seed: u64, s: &str) -> u64 {
    let mut h = seed ^ 0x9e37_79b9_7f4a_7c15;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
    }
    h ^ (h >> 31)
}

fn synth_token(stream_seed: u64, pos: usize) -> u32 {
    let mut x = stream_seed
        .wrapping_add((pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    // Keep synthetic token IDs inside standard non-special vocabulary range [256, 128_000).
    256 + ((x as u32) % 127_744)
}

/// Materializes token sequences for all traces in `workload`, preserving exact
/// shared-head and intra-session sibling prefix equality.
pub fn prepare_workload(
    workload: &SimWorkload,
    output_scale: f64,
    max_sequence_tokens: usize,
) -> Vec<PreparedTrace> {
    let head0_len = workload.shared_head_tokens;
    let head0_seed = hash64(0x1111_2222_3333_4444, "shared-system-tools-preamble-v1");
    let shared_head0: Vec<u32> = (0..head0_len).map(|p| synth_token(head0_seed, p)).collect();

    let mut sibling_prefix_cache: HashMap<(String, usize), Vec<u32>> = HashMap::new();
    let mut prepared = Vec::with_capacity(workload.traces.len());

    for (trace_idx, trace) in workload.traces.iter().enumerate() {
        if trace.turns.is_empty() {
            continue;
        }
        let max_prompt = trace
            .turns
            .iter()
            .map(|t| t.prompt_tokens.min(max_sequence_tokens.saturating_sub(16)))
            .max()
            .unwrap_or(0)
            .max(1);

        let mut tokens = Vec::with_capacity(max_prompt);
        let trace_seed = hash64(0x5555_6666_7777_8888, &trace.id);

        // 1. Shared system+tools preamble (exact identical token prefix across all Head #0 traces).
        let head_copy = if trace.shared_head {
            let boundary = if trace.session_boundary > 0 {
                trace.session_boundary
            } else {
                head0_len
            };
            boundary.min(head0_len).min(max_prompt)
        } else {
            0
        };
        tokens.extend_from_slice(&shared_head0[..head_copy]);

        // 2. Optional intra-session sibling shared prefix (e.g., forked sub-sessions of one replica).
        if let Some(ref key) = trace.shared_prefix_key {
            let target = trace.shared_prefix_tokens.min(max_prompt);
            if target > tokens.len() {
                let start = tokens.len();
                let entry = sibling_prefix_cache
                    .entry((key.clone(), trace.replica_index))
                    .or_insert_with(|| {
                        let s = hash64(
                            0xabcd_ef01_2345_6789 ^ (trace.replica_index as u64),
                            key,
                        );
                        (0..target).map(|p| synth_token(s, p)).collect()
                    });
                if entry.len() < target {
                    let s = hash64(
                        0xabcd_ef01_2345_6789 ^ (trace.replica_index as u64),
                        key,
                    );
                    for p in entry.len()..target {
                        entry.push(synth_token(s, p));
                    }
                }
                tokens.extend_from_slice(&entry[start..target]);
            }
        }

        // 3. Unique per-trace suffix tokens (including replica salt divergence after the shared head).
        let salt_seed = trace_seed ^ ((trace.replica_index as u64).wrapping_mul(0x7f4a_7c15));
        for pos in tokens.len()..max_prompt {
            tokens.push(synth_token(salt_seed, pos));
        }

        // Build cumulative message boundaries from prior turn prompts + shared head boundary.
        let mut turns = Vec::with_capacity(trace.turns.len());
        let mut prior_prompts: Vec<usize> = Vec::new();
        for t in &trace.turns {
            let prompt_tokens = t
                .prompt_tokens
                .clamp(1, max_sequence_tokens.saturating_sub(16));
            let max_tokens = t.max_tokens.max(1);
            let scaled_out = ((t.output_tokens.max(1) as f64) * output_scale).round() as usize;
            let max_fit = max_sequence_tokens.saturating_sub(prompt_tokens).max(1);
            let output_tokens = scaled_out.clamp(1, max_tokens.min(max_fit));
            let think_ns = if t.think_ms.is_finite() && t.think_ms > 0.0 {
                (t.think_ms * 1_000_000.0) as u64
            } else {
                0
            };

            let mut boundaries = Vec::new();
            if head_copy > 0 && head_copy < prompt_tokens {
                boundaries.push(head_copy);
            }
            for &prev in &prior_prompts {
                if prev > head_copy && prev < prompt_tokens {
                    boundaries.push(prev);
                }
            }
            boundaries.sort_unstable();
            boundaries.dedup();
            prior_prompts.push(prompt_tokens);

            turns.push(PreparedTurn {
                turn_index: t.turn_index,
                prompt_tokens,
                output_tokens,
                max_tokens,
                think_ns,
                message_boundaries: boundaries,
            });
        }

        let source_session = if trace.source_session.is_empty() {
            trace.id.clone()
        } else {
            trace.source_session.clone()
        };

        prepared.push(PreparedTrace {
            trace_idx,
            id: trace.id.clone(),
            source_session,
            shared_head: trace.shared_head,
            session_boundary: head_copy,
            has_tools: trace.has_tools,
            turns,
            full_tokens: Arc::new(tokens),
        });
    }

    prepared
}
