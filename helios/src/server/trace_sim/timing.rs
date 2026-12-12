/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Calibrated hardware timing and KV/graph geometry profiles for `dp_ep_trace_sim`.
//!
//! Built-in profiles reflect measured 4x RTX PRO 6000 Blackwell (SM120 PCIe) DP4-EP4
//! graph durations and cache capacities from Prometheus `/metrics` captures.

use crate::execution::dp_ep::DpEpCatalog;
use crate::execution::{ExecutionManifest, GraphDescriptor, GraphKind, SamplingMode};
use crate::model::ParallelismContract;
use crate::Result;

pub const DEFAULT_HARDWARE_PROFILE: &str = "dsv41-export1f-240w";

pub const KNOWN_HARDWARE_PROFILES: &[&str] = &[
    "dsv41-export1f-240w",
    "dsv41-export1f-450w",
    "dsv41-c1024-240w",
    "dsv41-c1024-450w",
    "dsv41-c2048-240w",
    "dsv41-c2048-450w",
];

/// Calibrated hardware timing, VRAM/KV geometry, and catalog parameters.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub name: &'static str,
    pub world_size: usize,
    pub max_active_per_rank: usize,
    pub max_sequence_tokens: usize,
    pub prefill_chunk_size: usize,
    pub page_tokens: usize,
    pub kv_pages_per_rank: Vec<u32>,
    pub snapshots_per_rank: u32,
    /// KV pages aliased per shared snapshot slot (`33` on Export 1f VMM pool; `0` = un-aliased).
    pub snapshot_alias_pages: u32,
    pub ep_hetero_recv_tokens: usize,
    pub ep_max_local_tokens: usize,
    pub narrow_max_fleet_concurrency: usize,
    /// Default speculative draft depth (`7` for C512/C1024, `3` for C2048 no-narrow).
    pub draft_tokens: usize,
    /// Relative compute/clock scaling vs 240 W baseline (e.g. 1.0 at 240 W, ~0.58 at 450 W).
    pub compute_time_scale: f64,
    /// Per-rank prefill throughput (tokens/s) at 240 W baseline.
    pub prefill_tok_per_s_per_rank: f64,
    /// Fixed prefill launch base overhead in microseconds (240 W baseline).
    pub prefill_launch_base_us: f64,
    /// Additional KV-scan cost per lane per 1k cached tokens in prefill (microseconds).
    pub prefill_kv_scan_us_per_kctx_lane: f64,
    /// Rank-local `resume` duration in microseconds.
    pub resume_us: u64,
    /// Rank-local `restore` duration in microseconds.
    pub restore_us: u64,
    /// Rank-local `snapshot` / `init` duration in microseconds.
    pub maintenance_us: u64,
    /// Per-wave host coordination + staging overhead per active lane in microseconds.
    pub host_overhead_us_per_lane: f64,
    /// Fixed per-wave fleet coordination overhead in microseconds.
    pub host_overhead_base_us: f64,
    /// Mean speculative acceptance survival probabilities for drafts d = 1..=7
    /// (conditional p_d calibrated to ~2.2-2.6 mean accepted drafts on real agent traces).
    pub draft_accept_probs: [f32; 7],
}

impl HardwareProfile {
    pub fn from_name(name: &str) -> Result<Self> {
        match name {
            "dsv41-export1f-240w" => Ok(Self::dsv41_export1f_240w()),
            "dsv41-export1f-450w" => Ok(Self::dsv41_export1f_450w()),
            "dsv41-c1024-240w" => Ok(Self::dsv41_c1024_240w()),
            "dsv41-c1024-450w" => Ok(Self::dsv41_c1024_450w()),
            "dsv41-c2048-240w" => Ok(Self::dsv41_c2048_240w()),
            "dsv41-c2048-450w" => Ok(Self::dsv41_c2048_450w()),
            other => Err(format!(
                "unknown --hardware-profile {other:?} (known profiles: {})",
                KNOWN_HARDWARE_PROFILES.join(", ")
            )
            .into()),
        }
    }

    /// 4x RTX PRO 6000 (SM120, 240 W) DP4-EP4 dual-catalog C512 (128/rank) profile.
    ///
    /// Calibrated to measured Export 1f C1..C512 Prometheus `/metrics`:
    /// - 113,436 KV pages/rank (453,744 fleet pages @ 128 tok/page = 14.52M KV tokens)
    /// - 3,435 shared snapshot slots/rank (13,740 fleet slots)
    /// - C512 speculative split wave avg: ~201 ms, prefill avg: ~129 ms, resume: ~0.89 ms
    pub fn dsv41_export1f_240w() -> Self {
        Self {
            name: "dsv41-export1f-240w",
            world_size: 4,
            max_active_per_rank: 128,
            max_sequence_tokens: 131_072,
            prefill_chunk_size: 4_096,
            page_tokens: 128,
            kv_pages_per_rank: vec![113_436; 4],
            snapshots_per_rank: 3_435,
            snapshot_alias_pages: 33,
            ep_hetero_recv_tokens: 8_192,
            ep_max_local_tokens: 4_096,
            narrow_max_fleet_concurrency: 32,
            draft_tokens: 7,
            compute_time_scale: 1.0,
            prefill_tok_per_s_per_rank: 16_500.0,
            prefill_launch_base_us: 12_000.0,
            prefill_kv_scan_us_per_kctx_lane: 180.0,
            resume_us: 890,
            restore_us: 71,
            maintenance_us: 73,
            host_overhead_us_per_lane: 22.0,
            host_overhead_base_us: 350.0,
            // Cumulative expected tokens/round ~= 3.3-3.5 (matches ~2.3-2.5 accepted drafts
            // observed on multi-turn agent traces).
            draft_accept_probs: [0.85, 0.78, 0.72, 0.66, 0.60, 0.54, 0.48],
        }
    }

    /// 4x RTX PRO 6000 (SM120, 450 W) DP4-EP4 dual-catalog C512 (128/rank) profile.
    ///
    /// Calibrated to measured Export 1f 450 W C512 Prometheus `/metrics`:
    /// - C512 speculative split wave avg: ~116.0 ms (1.733x faster than 240 W)
    /// - Prefill avg: ~87.1 ms, resume: ~0.77 ms
    pub fn dsv41_export1f_450w() -> Self {
        Self {
            name: "dsv41-export1f-450w",
            compute_time_scale: 0.577,
            prefill_tok_per_s_per_rank: 24_500.0,
            prefill_launch_base_us: 8_500.0,
            prefill_kv_scan_us_per_kctx_lane: 110.0,
            resume_us: 766,
            restore_us: 70,
            maintenance_us: 73,
            host_overhead_us_per_lane: 20.0,
            host_overhead_base_us: 300.0,
            ..Self::dsv41_export1f_240w()
        }
    }

    /// 4x RTX PRO 6000 (SM120, 240 W) DP4-EP4 dual-catalog C1024 (256/rank) profile.
    ///
    /// Calibrated to the measured C1024 GPU boot geometry:
    /// `max_active_per_rank = 256`, `ep_hetero_recv_tokens = 12,288`, `92,387` KV pages/rank
    /// (`369,548` fleet pages, `42.1 GiB`), and `2,797` shared snapshot slots/rank (`33` KV
    /// pages/slot VMM aliasing).
    pub fn dsv41_c1024_240w() -> Self {
        Self {
            name: "dsv41-c1024-240w",
            max_active_per_rank: 256,
            kv_pages_per_rank: vec![92_387; 4],
            snapshots_per_rank: 2_797,
            ep_hetero_recv_tokens: 12_288,
            ..Self::dsv41_export1f_240w()
        }
    }

    /// 4x RTX PRO 6000 (SM120, 450 W) DP4-EP4 dual-catalog C1024 (256/rank) profile.
    ///
    /// Uses the measured C1024 pool geometry (`92,387` KV pages/rank, `2,797` snapshots/rank)
    /// and scales compute/graph durations from 240 W using the Export 1f 450 W factor (`0.577`).
    pub fn dsv41_c1024_450w() -> Self {
        Self {
            name: "dsv41-c1024-450w",
            max_active_per_rank: 256,
            kv_pages_per_rank: vec![92_387; 4],
            snapshots_per_rank: 2_797,
            ep_hetero_recv_tokens: 12_288,
            ..Self::dsv41_export1f_450w()
        }
    }

    /// 4x RTX PRO 6000 (SM120, 240 W) DP4-EP4 wide-only C2048 (512/rank, `narrow=0`, `d=3`) profile.
    ///
    /// Models the no-narrow-catalog C2048 shape (`512/rank`, `narrow = 0`, `draft_tokens = 3`,
    /// `cap = 2048`, `ep_hetero_recv_tokens = 12,288`, `~111,250` gross KV pages/rank = `~445k`
    /// fleet pages, `3,371` VMM snapshot slots/rank at 33 pages/slot; override
    /// `--draft-tokens 7 --kv-pages-per-rank 101750` for `n0, d=7`).
    pub fn dsv41_c2048_240w() -> Self {
        Self {
            name: "dsv41-c2048-240w",
            max_active_per_rank: 512,
            kv_pages_per_rank: vec![111_250; 4],
            snapshots_per_rank: 3_371,
            ep_hetero_recv_tokens: 12_288,
            narrow_max_fleet_concurrency: 0,
            draft_tokens: 3,
            ..Self::dsv41_export1f_240w()
        }
    }

    /// 4x RTX PRO 6000 (SM120, 450 W) DP4-EP4 wide-only C2048 (512/rank, `narrow=0`, `d=3`) profile.
    pub fn dsv41_c2048_450w() -> Self {
        Self {
            name: "dsv41-c2048-450w",
            max_active_per_rank: 512,
            kv_pages_per_rank: vec![111_250; 4],
            snapshots_per_rank: 3_371,
            ep_hetero_recv_tokens: 12_288,
            narrow_max_fleet_concurrency: 0,
            draft_tokens: 3,
            ..Self::dsv41_export1f_450w()
        }
    }

    /// Estimates GPU nanoseconds for a split-speculative proposal graph at `(batch_capacity, draft_tokens)`.
    pub fn split_proposal_gpu_ns(
        &self,
        batch_capacity: usize,
        draft_tokens: usize,
        narrow: bool,
    ) -> u64 {
        // Proposal runs `draft_tokens` sequential draft steps (~12-18% of full speculative wave at d=7).
        let depth_scale = (draft_tokens.max(1) as f64) / 7.0;
        let base_us = if narrow {
            (1_400.0 + (batch_capacity as f64) * 140.0) * depth_scale
        } else {
            (3_200.0 + (batch_capacity as f64) * 210.0) * depth_scale
        };
        ((base_us * self.compute_time_scale).max(500.0) * 1_000.0) as u64
    }

    /// Estimates GPU nanoseconds for a split-speculative verify graph of `(batch_capacity, packed_tokens)`.
    ///
    /// Calibrated to measured Export 1f 240 W total speculative wave durations (proposal + verify):
    /// - Narrow: C1 ~8.3 ms, C4 ~15.2 ms, C8 ~21.9 ms, C16 ~50.1 ms, C32 ~61.5 ms
    /// - Wide: B=16 (C64) ~76 ms, B=32 (C128) ~100 ms, B=64 (C256) ~128 ms, B=128 (C512) ~201 ms
    /// - Extrapolated Wide B=256 (C1024): ~320-360 ms at P=1024..2048 (240 W)
    pub fn split_verify_gpu_ns(
        &self,
        batch_capacity: usize,
        packed_tokens: usize,
        avg_context_tokens: usize,
        narrow: bool,
    ) -> u64 {
        let ctx_k = (avg_context_tokens as f64) / 1_000.0;
        let base_us = if narrow {
            // Narrow TP4-Attention + EP-local MoE (zero EP All-to-All).
            let fixed = 6_200.0;
            let per_tok = 220.0;
            let kv_read = (batch_capacity as f64) * ctx_k * 12.0;
            fixed + (packed_tokens as f64) * per_tok + kv_read
        } else {
            // Wide DP4-Attention + EP4 PCIe All-to-All + MoE GEMM.
            // Fitted to Export 1f 240 W /metrics: C128 ~100 ms, C256 ~128 ms, C512 ~201 ms
            // (and 450 W C512 ~116 ms via compute_time_scale = 0.577).
            let fixed = 44_000.0;
            let per_tok = 112.0;
            let per_lane = 140.0;
            let kv_read = (batch_capacity as f64) * ctx_k * 9.0;
            fixed
                + (packed_tokens as f64) * per_tok
                + (batch_capacity as f64) * per_lane
                + kv_read
        };
        ((base_us * self.compute_time_scale).max(1_000.0) * 1_000.0) as u64
    }

    /// Estimates GPU nanoseconds for a width-1 speculative/decode graph at `batch_capacity`.
    pub fn width_one_decode_gpu_ns(
        &self,
        batch_capacity: usize,
        avg_context_tokens: usize,
        narrow: bool,
    ) -> u64 {
        self.split_verify_gpu_ns(batch_capacity, batch_capacity, avg_context_tokens, narrow)
    }

    /// Estimates GPU nanoseconds for a prefill or packed-prefill graph.
    pub fn prefill_gpu_ns(
        &self,
        active_tokens: usize,
        active_lanes: usize,
        avg_cached_context_tokens: usize,
        narrow: bool,
    ) -> u64 {
        let tok_s = if narrow {
            self.prefill_tok_per_s_per_rank * 1.45
        } else {
            self.prefill_tok_per_s_per_rank
        };
        let compute_us = (active_tokens.max(1) as f64) / tok_s * 1_000_000.0;
        let kv_us = (active_lanes.max(1) as f64)
            * ((avg_cached_context_tokens as f64) / 1_000.0)
            * self.prefill_kv_scan_us_per_kctx_lane
            * if narrow { 0.65 } else { 1.0 };
        let total_us = (self.prefill_launch_base_us + compute_us + kv_us) * self.compute_time_scale;
        (total_us.max(2_000.0) * 1_000.0) as u64
    }

    /// Estimates host overhead (barrier + staging + completion readback) in nanoseconds.
    pub fn host_overhead_ns(&self, active_lanes: usize) -> u64 {
        let us = self.host_overhead_base_us + (active_lanes as f64) * self.host_overhead_us_per_lane;
        (us.max(100.0) * 1_000.0) as u64
    }

    /// Builds an [`ExecutionManifest`] + [`DpEpCatalog`] matching this profile's graph ladders.
    #[cfg(test)]
    pub(crate) fn build_manifest_and_catalog(
        &self,
        enable_split_spec: bool,
        enable_narrow: bool,
    ) -> Result<(ExecutionManifest, DpEpCatalog)> {
        self.build_manifest_and_catalog_with_options(enable_split_spec, enable_narrow, false)
    }

    /// Builds an [`ExecutionManifest`] + [`DpEpCatalog`] with optional candidate mid-width
    /// packed terminal prefill shapes (`--wide-packed-prefill`).
    pub(crate) fn build_manifest_and_catalog_with_options(
        &self,
        enable_split_spec: bool,
        enable_narrow: bool,
        enable_wide_packed_prefill: bool,
    ) -> Result<(ExecutionManifest, DpEpCatalog)> {
        let mut graphs = Vec::new();
        let mut next_handle = 1usize;
        let mut push = |name: String,
                        kind: GraphKind,
                        batch: usize,
                        tokens: usize,
                        packed: usize,
                        drafts: usize,
                        conf_width: usize,
                        est_ns: u64| {
            let h = next_handle;
            next_handle += 1;
            graphs.push(GraphDescriptor {
                name,
                kind,
                sampling_mode: SamplingMode::General,
                handle: h,
                batch_capacity: batch,
                token_capacity: tokens,
                prefill_capacity: 0,
                packed_token_capacity: packed,
                draft_tokens: drafts,
                confidence_width: conf_width,
                estimated_duration_ns: est_ns.max(1_000),
                input_bindings: Vec::new(),
                tuned_bindings: Vec::new(),
            });
        };

        // Wide batch ladder covering up to `self.max_active_per_rank`.
        let mut wide_batches: Vec<usize> = vec![1, 2, 4, 6, 8, 16, 32, 64, 128, 256, 512];
        wide_batches.retain(|&b| b <= self.max_active_per_rank);
        if !wide_batches.contains(&self.max_active_per_rank) {
            wide_batches.push(self.max_active_per_rank);
        }

        // Maintenance & resume graphs.
        for &b in &wide_batches {
            push(
                format!("init{b}"),
                GraphKind::Init,
                b,
                1,
                0,
                0,
                0,
                self.maintenance_us * 1_000,
            );
            push(
                format!("restore{b}"),
                GraphKind::Restore,
                b,
                1,
                0,
                0,
                0,
                self.restore_us * 1_000,
            );
            push(
                format!("snapshot{b}"),
                GraphKind::Snapshot,
                b,
                1,
                0,
                0,
                0,
                self.maintenance_us * 1_000,
            );
            push(
                format!("resume{b}"),
                GraphKind::Resume,
                b,
                1,
                0,
                0,
                0,
                self.resume_us * 1_000,
            );
        }

        // Single-lane wide prefill + terminal prefill graphs (matches Export 1f).
        for &cap in &[256usize, 512, 1024, 2048, 3072, 4096] {
            if cap <= self.prefill_chunk_size {
                let est = self.prefill_gpu_ns(cap, 1, 16_384, false);
                push(format!("prefill{cap}"), GraphKind::Prefill, 1, cap, 0, 0, 0, est);
                if cap >= 512 {
                    push(
                        format!("terminal_prefill{cap}"),
                        GraphKind::TerminalPrefill,
                        1,
                        cap,
                        0,
                        0,
                        0,
                        est,
                    );
                }
            }
        }

        // Compact packed terminal prefill graphs (matches Export 1f), plus optional
        // mid-width candidate shapes when `--wide-packed-prefill` is enabled.
        let mut packed_terminal_shapes: Vec<(usize, usize, usize)> = vec![
            (4, 128, 512),
            (8, 128, 1024),
            (16, 128, 1024),
            (16, 128, 2048),
        ];
        if enable_wide_packed_prefill {
            packed_terminal_shapes.extend_from_slice(&[
                (8, 256, 2048),
                (4, 512, 2048),
                (8, 512, 4096),
                (4, 1024, 4096),
            ]);
        }
        for &(b, w, p) in &packed_terminal_shapes {
            if b <= self.max_active_per_rank && p <= self.prefill_chunk_size {
                let est = self.prefill_gpu_ns(p, b, 16_384, false);
                push(
                    format!("packed-terminal-prefill-b{b}-w{w}-p{p}"),
                    GraphKind::TerminalPrefill,
                    b,
                    w,
                    p,
                    0,
                    0,
                    est,
                );
            }
        }

        // Wide width-1 speculative graphs (always present as zero-live / fallback anchor).
        for &b in &wide_batches {
            let est = self.width_one_decode_gpu_ns(b, 16_384, false);
            push(
                format!("speculative{b}x1"),
                GraphKind::Speculative,
                b,
                1,
                b,
                0,
                0,
                est,
            );
        }

        // Wide split-speculative ladders (or fused fallback when split disabled).
        let drafts = self.draft_tokens.clamp(1, 7);
        let spec_width = drafts + 1;
        if enable_split_spec {
            for &b in &wide_batches {
                let prop_est = self.split_proposal_gpu_ns(b, drafts, false);
                push(
                    format!("packed-proposal-b{b}-w{spec_width}-d{drafts}"),
                    GraphKind::Speculative,
                    b,
                    spec_width,
                    b,
                    drafts,
                    drafts,
                    prop_est,
                );
                for &p in wide_verify_rungs(b) {
                    if p > b * spec_width {
                        continue;
                    }
                    let ver_est = self.split_verify_gpu_ns(b, p, 16_384, false);
                    push(
                        format!("packed-verify-b{b}-w{spec_width}-d{drafts}-p{p}"),
                        GraphKind::Speculative,
                        b,
                        spec_width,
                        p,
                        drafts,
                        0,
                        ver_est,
                    );
                }
            }
        } else {
            for &b in &wide_batches {
                let p = (b * (spec_width.min(4))).min(2048).max(b * 2);
                let est = self.split_proposal_gpu_ns(b, drafts, false)
                    + self.split_verify_gpu_ns(b, p, 16_384, false);
                push(
                    format!("speculative{b}x{spec_width}"),
                    GraphKind::Speculative,
                    b,
                    spec_width,
                    p,
                    drafts,
                    drafts,
                    est,
                );
            }
        }

        // Narrow dual-catalog graphs (optional).
        let narrow_cap = if enable_narrow {
            self.narrow_max_fleet_concurrency.min(self.max_active_per_rank)
        } else {
            0
        };
        if narrow_cap > 0 {
            let narrow_batches: Vec<usize> = [1, 2, 4, 6, 8, 16, 32]
                .into_iter()
                .filter(|&b| b <= narrow_cap)
                .collect();
            for &b in &narrow_batches {
                push(
                    format!("narrow-resume{b}"),
                    GraphKind::Resume,
                    b,
                    1,
                    0,
                    0,
                    0,
                    (self.resume_us / 2).max(200) * 1_000,
                );
                let w1_est = self.width_one_decode_gpu_ns(b, 16_384, true);
                push(
                    format!("narrow-speculative{b}x1"),
                    GraphKind::Speculative,
                    b,
                    1,
                    b,
                    0,
                    0,
                    w1_est,
                );
                if enable_split_spec {
                    let prop_est = self.split_proposal_gpu_ns(b, drafts, true);
                    push(
                        format!("narrow-packed-proposal-b{b}-w{spec_width}-d{drafts}"),
                        GraphKind::Speculative,
                        b,
                        spec_width,
                        b,
                        drafts,
                        drafts,
                        prop_est,
                    );
                    for &p in narrow_verify_rungs(b) {
                        if p > b * spec_width {
                            continue;
                        }
                        let ver_est = self.split_verify_gpu_ns(b, p, 16_384, true);
                        push(
                            format!("narrow-packed-verify-b{b}-w{spec_width}-d{drafts}-p{p}"),
                            GraphKind::Speculative,
                            b,
                            spec_width,
                            p,
                            drafts,
                            0,
                            ver_est,
                        );
                    }
                }
            }
            for &cap in &[256usize, 512, 1024, 2048, 4096] {
                if cap <= self.prefill_chunk_size {
                    let est = self.prefill_gpu_ns(cap, 1, 16_384, true);
                    push(
                        format!("narrow-prefill{cap}"),
                        GraphKind::Prefill,
                        1,
                        cap,
                        0,
                        0,
                        0,
                        est,
                    );
                    if cap >= 512 {
                        push(
                            format!("narrow-terminal_prefill{cap}"),
                            GraphKind::TerminalPrefill,
                            1,
                            cap,
                            0,
                            0,
                            0,
                            est,
                        );
                    }
                }
            }
        }

        let manifest = ExecutionManifest {
            abi_version: 6,
            context: self.max_sequence_tokens,
            device: 0,
            max_active: self.max_active_per_rank,
            graphs,
            peer_copy_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            buffers: Vec::new(),
            input_frame_bytes: 0,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: self.draft_tokens.clamp(1, 7) + 1,
            cache: None,
            collectives: None,
            async_transfers: None,
            engram: None,
            offload: None,
            persistent_workers: Vec::new(),
        };

        let parallelism = ParallelismContract::DpEp {
            world_size: self.world_size,
            ep_hetero_recv_tokens: self.ep_hetero_recv_tokens,
            ep_max_local_tokens: self.ep_max_local_tokens,
            dp_ep_narrow_max_fleet_concurrency: narrow_cap,
        };
        let catalog = DpEpCatalog::from_manifest(&manifest, parallelism)?;
        Ok((manifest, catalog))
    }
}

fn wide_verify_rungs(batch: usize) -> &'static [usize] {
    match batch {
        1 => &[2, 3, 4, 5, 6, 8],
        2 => &[4, 5, 6, 8, 10, 12, 16],
        4 => &[6, 8, 10, 12, 16, 20, 24, 32],
        6 => &[12, 16, 20, 24, 32, 39, 48],
        8 => &[12, 16, 20, 24, 32, 39, 48, 64],
        16 => &[24, 32, 39, 48, 64, 78, 96, 128],
        32 => &[48, 64, 78, 96, 128, 157, 192, 256],
        64 => &[96, 128, 192, 256, 384, 512],
        128 => &[192, 256, 384, 512, 768, 1024],
        256 => &[384, 512, 768, 1024, 1536, 2048],
        512 => &[768, 1024, 1536, 2048],
        _ => &[768, 1024, 1536, 2048],
    }
}

fn narrow_verify_rungs(batch: usize) -> &'static [usize] {
    match batch {
        1 => &[2, 4, 8],
        2 => &[4, 8, 16],
        4 => &[12, 16, 24, 32],
        6 => &[16, 32, 48],
        8 => &[16, 24, 32, 48, 64],
        16 => &[32, 48, 64, 96, 128],
        32 => &[64, 96, 128, 176, 256],
        _ => &[64, 128, 256],
    }
}
