/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Warm-pass and measured-window metric aggregation for `dp_ep_trace_sim`.

use std::collections::BTreeMap;

use serde::Serialize;

/// Per-turn timing and token accounting record.
#[derive(Debug, Clone, Serialize)]
pub struct TurnRecord {
    pub lane: usize,
    pub trace_id: String,
    pub turn_index: usize,
    pub rank: usize,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub uncached_tokens: usize,
    pub output_tokens: usize,
    pub started_s: f64,
    pub first_output_s: f64,
    pub finished_s: f64,
    pub ttft_ms: f64,
    pub end_to_end_ms: f64,
    pub lane_decode_tok_s: f64,
    pub is_opening_turn: bool,
    pub is_cold_churn: bool,
    pub over_window: bool,
}

/// Summary TTFT percentiles for one uncached-prompt or arrival-class bucket.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TtftBucket {
    pub count: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
}

/// Per-uncached-length and cold-churn usability TTFT breakdown matching live ladder buckets.
#[derive(Debug, Clone, Default, Serialize)]
pub struct UsabilityBuckets {
    pub le_128: TtftBucket,
    pub b_129_512: TtftBucket,
    pub b_513_2048: TtftBucket,
    pub b_2049_4096: TtftBucket,
    pub b_4097_32768: TtftBucket,
    pub gt_32768: TtftBucket,
    pub fully_cold: TtftBucket,
    pub cold_churn_turn0: TtftBucket,
    pub cold_churn_all: TtftBucket,
    pub warm_all: TtftBucket,
}

fn summarize_bucket(mut values: Vec<f64>) -> TtftBucket {
    let count = values.len();
    TtftBucket {
        count,
        p50_ms: percentile(&mut values, 0.50),
        p95_ms: percentile(&mut values, 0.95),
        p99_ms: percentile(&mut values, 0.99),
    }
}

pub fn summarize_usability_buckets<'a>(turns: impl IntoIterator<Item = &'a TurnRecord>) -> UsabilityBuckets {
    let mut le_128 = Vec::new();
    let mut b_129_512 = Vec::new();
    let mut b_513_2048 = Vec::new();
    let mut b_2049_4096 = Vec::new();
    let mut b_4097_32768 = Vec::new();
    let mut gt_32768 = Vec::new();
    let mut fully_cold = Vec::new();
    let mut cold_churn_turn0 = Vec::new();
    let mut cold_churn_all = Vec::new();
    let mut warm_all = Vec::new();

    for t in turns {
        match t.uncached_tokens {
            0..=128 => le_128.push(t.ttft_ms),
            129..=512 => b_129_512.push(t.ttft_ms),
            513..=2048 => b_513_2048.push(t.ttft_ms),
            2049..=4096 => b_2049_4096.push(t.ttft_ms),
            4097..=32768 => b_4097_32768.push(t.ttft_ms),
            _ => gt_32768.push(t.ttft_ms),
        }
        if t.cached_tokens == 0 {
            fully_cold.push(t.ttft_ms);
        }
        if t.is_cold_churn {
            cold_churn_all.push(t.ttft_ms);
            if t.is_opening_turn {
                cold_churn_turn0.push(t.ttft_ms);
            }
        } else {
            warm_all.push(t.ttft_ms);
        }
    }

    UsabilityBuckets {
        le_128: summarize_bucket(le_128),
        b_129_512: summarize_bucket(b_129_512),
        b_513_2048: summarize_bucket(b_513_2048),
        b_2049_4096: summarize_bucket(b_2049_4096),
        b_4097_32768: summarize_bucket(b_4097_32768),
        gt_32768: summarize_bucket(gt_32768),
        fully_cold: summarize_bucket(fully_cold),
        cold_churn_turn0: summarize_bucket(cold_churn_turn0),
        cold_churn_all: summarize_bucket(cold_churn_all),
        warm_all: summarize_bucket(warm_all),
    }
}

/// Fleet-wide scheduler cache and page-pool counters at a phase boundary.
#[derive(Debug, Clone, Default, Serialize)]
pub struct FleetCacheSnapshot {
    pub kv_capacity_pages: usize,
    pub kv_free_pages: usize,
    pub kv_used_pages: usize,
    pub kv_free_pct: f64,
    pub cached_kv_pages: usize,
    pub snapshot_backing_pages: usize,
    pub snapshot_capacity: usize,
    pub free_snapshots: usize,
    pub cached_checkpoints: usize,
    pub snapshot_publications: u64,
    pub snapshot_evictions: u64,
    pub cache_lookups: u64,
    pub cache_hits: u64,
    pub reused_tokens: u64,
    pub host_kv_capacity_pages: u64,
    pub host_kv_used_pages: u64,
    pub host_kv_records: usize,
    pub host_kv_stored: u64,
    pub host_kv_evictions: u64,
    pub host_kv_restores: u64,
    pub host_kv_reused_tokens: u64,
    pub host_kv_bytes_in: u64,
    pub host_kv_bytes_out: u64,
}

/// Wave-level execution accumulators for one phase (warm or measured window).
#[derive(Debug, Clone, Default, Serialize)]
pub struct PhaseWaveStats {
    pub prefill_waves: u64,
    pub prefill_gpu_ns: u64,
    pub spec_waves: u64,
    pub spec_gpu_ns: u64,
    pub hetero_split_waves: u64,
    pub hetero_dense_waves: u64,
    pub narrow_waves: u64,
    pub narrow_gpu_ns: u64,
    pub maintenance_steps: u64,
    pub maintenance_gpu_ns: u64,
    pub resume_steps: u64,
    pub resume_gpu_ns: u64,
    pub host_overhead_ns: u64,
    pub fleet_emitted_tokens: u64,
    pub fleet_decode_lane_rounds: u64,
    pub cancelled_turns: u64,
    pub mode_transitions_to_wide: u64,
    pub mode_transitions_to_narrow: u64,
    pub shape_counts: BTreeMap<String, u64>,
    pub shape_gpu_ns: BTreeMap<String, u64>,
}

/// One 60-second time-series bucket captured during the warm-up pass so cold-storm
/// prefill drain, decode ramp, and KV saturation / eviction onset are directly observable.
#[derive(Debug, Clone, Serialize)]
pub struct WarmMinuteSample {
    pub minute: usize,
    pub elapsed_s: f64,
    pub prefill_tok_s: f64,
    pub gen_tok_s: f64,
    pub turns_completed: usize,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub active_lanes: usize,
    pub pending_lanes: usize,
    pub kv_free_pct: f64,
    pub snapshot_backing_pct: f64,
    pub evictions_delta: u64,
}

/// Summary of the warm-pass phase.
#[derive(Debug, Clone, Serialize)]
pub struct WarmSummary {
    pub wall_s: f64,
    pub turns: usize,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub uncached_tokens: u64,
    pub cached_pct: f64,
    pub output_tokens: u64,
    pub cold_first_turns: usize,
    pub total_first_turns: usize,
    pub first_turn_ttft_p50_ms: f64,
    pub first_turn_ttft_p95_ms: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub prefill_gpu_s: f64,
    pub spec_gpu_s: f64,
    pub spec_waves: u64,
    pub hetero_split_waves: u64,
    pub narrow_waves: u64,
    pub gpu_busy_pct: f64,
    pub cache_at_open: FleetCacheSnapshot,
    pub shape_counts: BTreeMap<String, u64>,
    pub usability_buckets: UsabilityBuckets,
    pub minutes: Vec<WarmMinuteSample>,
}

/// Summary of the fixed-duration measured window.
#[derive(Debug, Clone, Serialize)]
pub struct WindowSummary {
    pub duration_s: f64,
    pub output_tok_s: f64,
    pub output_tokens: u64,
    pub turns_completed: usize,
    pub cancelled_turns: u64,
    pub mode_transitions_to_wide: u64,
    pub mode_transitions_to_narrow: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub uncached_tokens: u64,
    pub cached_pct: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub e2e_p50_ms: f64,
    pub e2e_p95_ms: f64,
    pub lane_decode_p50_tok_s: f64,
    pub avg_emitted_per_lane_round: f64,
    pub prefill_waves: u64,
    pub spec_waves: u64,
    pub hetero_split_waves: u64,
    pub narrow_waves: u64,
    pub prefill_gpu_s: f64,
    pub spec_gpu_s: f64,
    pub gpu_busy_pct: f64,
    pub snapshot_publications_delta: u64,
    pub snapshot_evictions_delta: u64,
    pub host_kv_restores_delta: u64,
    pub host_kv_reused_tokens_delta: u64,
    pub cache_at_close: FleetCacheSnapshot,
    pub shape_counts: BTreeMap<String, u64>,
    pub usability_buckets: UsabilityBuckets,
    pub minutes: Vec<WarmMinuteSample>,
}

/// Complete JSON report emitted by `dp_ep_trace_sim`.
#[derive(Debug, Clone, Serialize)]
pub struct SimReport {
    pub hardware_profile: String,
    pub world_size: usize,
    pub concurrency: usize,
    pub max_concurrency_per_rank: usize,
    pub warm_turns_target: usize,
    pub window_seconds: f64,
    pub seed: u64,
    pub output_scale: f64,
    pub split_spec_enabled: bool,
    pub narrow_enabled: bool,
    pub coalesce_enabled: bool,
    pub host_kv_gib_per_rank: f64,
    pub host_kv_shared: bool,
    pub wall_compute_ms: f64,
    pub boot_cache: FleetCacheSnapshot,
    pub warm: WarmSummary,
    pub window: WindowSummary,
}

pub fn percentile(values: &mut [f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let idx = ((values.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    values[idx.min(values.len() - 1)]
}

pub fn summarize_warm(
    wall_s: f64,
    turns: &[TurnRecord],
    waves: &PhaseWaveStats,
    cache_at_open: FleetCacheSnapshot,
    minutes: Vec<WarmMinuteSample>,
) -> WarmSummary {
    let prompt_tokens: u64 = turns.iter().map(|t| t.prompt_tokens as u64).sum();
    let cached_tokens: u64 = turns.iter().map(|t| t.cached_tokens as u64).sum();
    let uncached_tokens: u64 = turns.iter().map(|t| t.uncached_tokens as u64).sum();
    let output_tokens: u64 = turns.iter().map(|t| t.output_tokens as u64).sum();
    let cached_pct = if prompt_tokens > 0 {
        (cached_tokens as f64) * 100.0 / (prompt_tokens as f64)
    } else {
        0.0
    };
    let mut first_ttft: Vec<f64> = turns
        .iter()
        .filter(|t| t.is_opening_turn)
        .map(|t| t.ttft_ms)
        .collect();
    let cold_first_turns = turns
        .iter()
        .filter(|t| t.is_opening_turn && t.cached_tokens < 128)
        .count();
    let total_first_turns = first_ttft.len();
    let mut all_ttft: Vec<f64> = turns.iter().map(|t| t.ttft_ms).collect();

    let prefill_gpu_s = (waves.prefill_gpu_ns as f64) / 1e9;
    let spec_gpu_s = (waves.spec_gpu_ns as f64) / 1e9;
    let busy_s = prefill_gpu_s
        + spec_gpu_s
        + (waves.narrow_gpu_ns as f64) / 1e9
        + (waves.resume_gpu_ns as f64) / 1e9
        + (waves.maintenance_gpu_ns as f64) / 1e9;
    let gpu_busy_pct = if wall_s > 0.0 {
        (busy_s * 100.0 / wall_s).min(100.0)
    } else {
        0.0
    };

    WarmSummary {
        wall_s,
        turns: turns.len(),
        prompt_tokens,
        cached_tokens,
        uncached_tokens,
        cached_pct,
        output_tokens,
        cold_first_turns,
        total_first_turns,
        first_turn_ttft_p50_ms: percentile(&mut first_ttft, 0.50),
        first_turn_ttft_p95_ms: percentile(&mut first_ttft, 0.95),
        ttft_p50_ms: percentile(&mut all_ttft, 0.50),
        ttft_p95_ms: percentile(&mut all_ttft, 0.95),
        prefill_gpu_s,
        spec_gpu_s,
        spec_waves: waves.spec_waves,
        hetero_split_waves: waves.hetero_split_waves,
        narrow_waves: waves.narrow_waves,
        gpu_busy_pct,
        cache_at_open,
        shape_counts: waves.shape_counts.clone(),
        usability_buckets: summarize_usability_buckets(turns.iter()),
        minutes,
    }
}

pub fn summarize_window(
    duration_s: f64,
    turns: &[TurnRecord],
    waves: &PhaseWaveStats,
    cache_at_open: &FleetCacheSnapshot,
    cache_at_close: FleetCacheSnapshot,
    minutes: Vec<WarmMinuteSample>,
) -> WindowSummary {
    let completed: Vec<&TurnRecord> = turns.iter().filter(|t| !t.over_window).collect();
    let prompt_tokens: u64 = completed.iter().map(|t| t.prompt_tokens as u64).sum();
    let cached_tokens: u64 = completed.iter().map(|t| t.cached_tokens as u64).sum();
    let uncached_tokens: u64 = completed.iter().map(|t| t.uncached_tokens as u64).sum();
    let cached_pct = if prompt_tokens > 0 {
        (cached_tokens as f64) * 100.0 / (prompt_tokens as f64)
    } else {
        0.0
    };
    let output_tokens = waves.fleet_emitted_tokens;
    let output_tok_s = if duration_s > 0.0 {
        (output_tokens as f64) / duration_s
    } else {
        0.0
    };

    let mut ttfts: Vec<f64> = completed.iter().map(|t| t.ttft_ms).collect();
    let mut e2es: Vec<f64> = completed.iter().map(|t| t.end_to_end_ms).collect();
    let mut lane_decs: Vec<f64> = completed
        .iter()
        .filter(|t| t.lane_decode_tok_s > 0.0)
        .map(|t| t.lane_decode_tok_s)
        .collect();

    let prefill_gpu_s = (waves.prefill_gpu_ns as f64) / 1e9;
    let spec_gpu_s = (waves.spec_gpu_ns as f64) / 1e9;
    let busy_s = prefill_gpu_s
        + spec_gpu_s
        + (waves.narrow_gpu_ns as f64) / 1e9
        + (waves.resume_gpu_ns as f64) / 1e9
        + (waves.maintenance_gpu_ns as f64) / 1e9;
    let gpu_busy_pct = if duration_s > 0.0 {
        (busy_s * 100.0 / duration_s).min(100.0)
    } else {
        0.0
    };
    let avg_emitted_per_lane_round = if waves.fleet_decode_lane_rounds > 0 {
        (waves.fleet_emitted_tokens as f64) / (waves.fleet_decode_lane_rounds as f64)
    } else {
        0.0
    };

    WindowSummary {
        duration_s,
        output_tok_s,
        output_tokens,
        turns_completed: completed.len(),
        cancelled_turns: waves.cancelled_turns,
        mode_transitions_to_wide: waves.mode_transitions_to_wide,
        mode_transitions_to_narrow: waves.mode_transitions_to_narrow,
        prompt_tokens,
        cached_tokens,
        uncached_tokens,
        cached_pct,
        ttft_p50_ms: percentile(&mut ttfts, 0.50),
        ttft_p95_ms: percentile(&mut ttfts, 0.95),
        ttft_p99_ms: percentile(&mut ttfts, 0.99),
        e2e_p50_ms: percentile(&mut e2es, 0.50),
        e2e_p95_ms: percentile(&mut e2es, 0.95),
        lane_decode_p50_tok_s: percentile(&mut lane_decs, 0.50),
        avg_emitted_per_lane_round,
        prefill_waves: waves.prefill_waves,
        spec_waves: waves.spec_waves,
        hetero_split_waves: waves.hetero_split_waves,
        narrow_waves: waves.narrow_waves,
        prefill_gpu_s,
        spec_gpu_s,
        gpu_busy_pct,
        snapshot_publications_delta: cache_at_close
            .snapshot_publications
            .saturating_sub(cache_at_open.snapshot_publications),
        snapshot_evictions_delta: cache_at_close
            .snapshot_evictions
            .saturating_sub(cache_at_open.snapshot_evictions),
        host_kv_restores_delta: cache_at_close
            .host_kv_restores
            .saturating_sub(cache_at_open.host_kv_restores),
        host_kv_reused_tokens_delta: cache_at_close
            .host_kv_reused_tokens
            .saturating_sub(cache_at_open.host_kv_reused_tokens),
        cache_at_close,
        shape_counts: waves.shape_counts.clone(),
        usability_buckets: summarize_usability_buckets(completed.iter().copied()),
        minutes,
    }
}
