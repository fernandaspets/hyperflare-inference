/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic CPU real-trace warm-rung predictor (`dp_ep_trace_sim`).
//!
//! Drives Helios's live `RequestScheduler`, `DpRouter`, `decide_dp_ep_wave`,
//! `SplitDepthController`, and `DpEpSplitWorldController` on CPU against multi-turn
//! agent trace workloads and calibrated hardware timing profiles.

pub mod engine;
pub mod input;
pub mod metrics;
pub mod timing;

use std::io::Read;
use std::path::PathBuf;

use crate::Result;

use engine::{run_simulation, ColdChurnScope, ConcurrencyPhase, SimConfig};
use input::{prepare_workload, SimWorkload};
use timing::{HardwareProfile, DEFAULT_HARDWARE_PROFILE, KNOWN_HARDWARE_PROFILES};

fn usage() -> String {
    format!(
        "Usage: dp_ep_trace_sim --input <PATH|-> [OPTIONS]\n\
         \n\
         Options:\n\
           --input <PATH|->                  Prepared SimWorkload JSON path (or '-' for stdin)\n\
           --hardware-profile <NAME>         Profile ({profiles}) [default: {default}]\n\
           --concurrency <N>                 Concurrent fleet client lanes [default: 512]\n\
           --concurrency-schedule <C:S,...>  Timed window concurrency phases (e.g. 4:15,256:25,8:15)\n\
           --cancel-rate <F>                 Fraction of window turns cancelled mid-generation [default: 0.0]\n\
           --seconds <F>                     Measured window duration in simulated seconds [default: 90]\n\
           --warm-turns <N>                  Warm turns per trace before measured window [default: 2]\n\
           --warm-full-pool                  Replay every trace in the pool once to completion during warm pass\n\
           --no-warm                         Skip warm pass (start measured window cold)\n\
           --output-scale <F>                Scale factor for recorded turn output tokens [default: 1.0]\n\
           --seed <U64>                      Deterministic RNG seed [default: 0]\n\
           --max-concurrency-per-rank <N>    Override per-rank max_active capacity\n\
           --draft-tokens <D>                Override speculative draft depth (1..=7)\n\
           --kv-pages-per-rank <CSV>         Override per-rank KV page capacity (1 or W values)\n\
           --snapshots-per-rank <N>          Override per-rank prefix snapshot slot capacity\n\
           --snapshot-alias-pages <N>        Override KV pages aliased per snapshot slot (0 = un-aliased)\n\
           --host-snapshot-rows <N>          Model DP-EP host-DRAM state-snapshot overflow with N host rows/rank\n\
           --host-snapshot-dedicated         Model boot-allocated dedicated unaliased transfer rows (0 excluded KV pages)\n\
           --host-kv-gib <F>                 Model host-DRAM KV-page offload with F GiB/rank (0 = disabled)\n\
           --host-kv-shared                  Pool all ranks' --host-kv-gib into one cross-rank shared host KV cache\n\
           --simulate-restart                Clear GPU KV and DpRouter SLRU at window open while keeping host/disk KV\n\
           --cold-churn-rate <F>             Fraction of lanes rotated to cold salted sessions per period [default: 0.0]\n\
           --cold-churn-period-s <F>         Cold-churn rotation refill period in seconds [default: 60]\n\
           --cold-churn-scope <full|user>    Cold-churn salting scope (full = token 0, user = after system head) [default: full]\n\
           --no-split-spec                   Disable split W8/D7 speculative ladders\n\
           --no-narrow                       Disable dual-catalog Narrow regime\n\
           --no-coalesce                     Disable cold shared-head pioneer coalescing\n\
           --wide-packed-prefill             Add candidate mid-width packed TerminalPrefill shapes ((8,256,2048),(4,512,2048),(8,512,4096),(4,1024,4096))\n\
           --json <PATH>                     Write JSON report to PATH instead of stdout\n\
           -h, --help                        Print this help message",
        profiles = KNOWN_HARDWARE_PROFILES.join(", "),
        default = DEFAULT_HARDWARE_PROFILE,
    )
}

struct ParsedCliArgs {
    input_path: PathBuf,
    hardware_profile: String,
    json_out: Option<PathBuf>,
    cfg: SimConfig,
}

enum CliAction {
    Help,
    Run(Box<ParsedCliArgs>),
}

fn parse_concurrency_schedule(spec: &str) -> Result<Vec<ConcurrencyPhase>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("--concurrency-schedule must not be empty".into());
    }
    let mut phases = Vec::new();
    for raw_phase in trimmed.split(',') {
        let part = raw_phase.trim();
        let (c_str, d_str) = part
            .split_once(':')
            .ok_or_else(|| format!("invalid --concurrency-schedule phase {part:?} (expected C:SECONDS)"))?;
        let concurrency = c_str
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("invalid concurrency in --concurrency-schedule phase {part:?}"))?;
        let duration_s = d_str
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("invalid duration in --concurrency-schedule phase {part:?}"))?;
        if concurrency == 0 {
            return Err(format!("--concurrency-schedule phase {part:?} concurrency must be >= 1").into());
        }
        if !duration_s.is_finite() || duration_s <= 0.0 {
            return Err(format!("--concurrency-schedule phase {part:?} duration must be > 0").into());
        }
        phases.push(ConcurrencyPhase {
            concurrency,
            duration_s,
        });
    }
    Ok(phases)
}

fn parse_cli_args(args: &[String]) -> Result<CliAction> {
    let mut input_path: Option<PathBuf> = None;
    let mut hardware_profile = DEFAULT_HARDWARE_PROFILE.to_string();
    let mut concurrency: usize = 512;
    let mut concurrency_schedule: Vec<ConcurrencyPhase> = Vec::new();
    let mut cancel_rate: f64 = 0.0;
    let mut window_seconds: f64 = 90.0;
    let mut warm_turns_per_trace: usize = 2;
    let mut warm_full_pool = false;
    let mut skip_warm = false;
    let mut output_scale: f64 = 1.0;
    let mut seed: u64 = 0;
    let mut max_active_per_rank_override: Option<usize> = None;
    let mut draft_tokens_override: Option<usize> = None;
    let mut kv_pages_override: Option<Vec<u32>> = None;
    let mut snapshots_override: Option<u32> = None;
    let mut snapshot_alias_pages_override: Option<u32> = None;
    let mut host_snapshot_rows_override: Option<u32> = None;
    let mut host_snapshot_dedicated_rows = false;
    let mut host_kv_gib: f64 = 0.0;
    let mut host_kv_shared = false;
    let mut simulate_restart = false;
    let mut cold_churn_rate: f64 = 0.0;
    let mut cold_churn_period_s: f64 = 60.0;
    let mut cold_churn_scope = ColdChurnScope::Full;
    let mut enable_split_spec = true;
    let mut enable_narrow = true;
    let mut enable_coalesce = true;
    let mut enable_wide_packed_prefill = false;
    let mut json_out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                return Ok(CliAction::Help);
            }
            "--input" => {
                i += 1;
                let v = args.get(i).ok_or("--input requires a value")?;
                input_path = Some(PathBuf::from(v));
            }
            "--hardware-profile" => {
                i += 1;
                hardware_profile = args
                    .get(i)
                    .ok_or("--hardware-profile requires a value")?
                    .clone();
            }
            "--concurrency" => {
                i += 1;
                let v = args.get(i).ok_or("--concurrency requires a value")?;
                concurrency = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --concurrency {v:?}"))?;
            }
            "--concurrency-schedule" => {
                i += 1;
                let v = args.get(i).ok_or("--concurrency-schedule requires a value")?;
                concurrency_schedule = parse_concurrency_schedule(v)?;
            }
            "--cancel-rate" => {
                i += 1;
                let v = args.get(i).ok_or("--cancel-rate requires a value")?;
                cancel_rate = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --cancel-rate {v:?}"))?;
                if !cancel_rate.is_finite() || !(0.0..=1.0).contains(&cancel_rate) {
                    return Err(format!("--cancel-rate must be in 0.0..=1.0 (got {cancel_rate})").into());
                }
            }
            "--seconds" => {
                i += 1;
                let v = args.get(i).ok_or("--seconds requires a value")?;
                window_seconds = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --seconds {v:?}"))?;
            }
            "--warm-turns" => {
                i += 1;
                let v = args.get(i).ok_or("--warm-turns requires a value")?;
                warm_turns_per_trace = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --warm-turns {v:?}"))?;
            }
            "--warm-full-pool" => {
                warm_full_pool = true;
            }
            "--no-warm" => {
                skip_warm = true;
            }
            "--output-scale" => {
                i += 1;
                let v = args.get(i).ok_or("--output-scale requires a value")?;
                output_scale = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --output-scale {v:?}"))?;
            }
            "--seed" => {
                i += 1;
                let v = args.get(i).ok_or("--seed requires a value")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed {v:?}"))?;
            }
            "--max-concurrency-per-rank" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--max-concurrency-per-rank requires a value")?;
                max_active_per_rank_override = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --max-concurrency-per-rank {v:?}"))?,
                );
            }
            "--draft-tokens" => {
                i += 1;
                let v = args.get(i).ok_or("--draft-tokens requires a value")?;
                draft_tokens_override = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --draft-tokens {v:?}"))?,
                );
            }
            "--kv-pages-per-rank" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--kv-pages-per-rank requires a value")?;
                let mut pages = Vec::new();
                for part in v.split(',') {
                    let p = part
                        .trim()
                        .parse::<u32>()
                        .map_err(|_| format!("invalid KV page count {part:?}"))?;
                    pages.push(p);
                }
                kv_pages_override = Some(pages);
            }
            "--snapshots-per-rank" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--snapshots-per-rank requires a value")?;
                snapshots_override = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid --snapshots-per-rank {v:?}"))?,
                );
            }
            "--snapshot-alias-pages" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--snapshot-alias-pages requires a value")?;
                snapshot_alias_pages_override = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid --snapshot-alias-pages {v:?}"))?,
                );
            }
            "--host-snapshot-rows" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--host-snapshot-rows requires a value")?;
                host_snapshot_rows_override = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid --host-snapshot-rows {v:?}"))?,
                );
            }
            "--host-snapshot-dedicated" => {
                host_snapshot_dedicated_rows = true;
            }
            "--host-kv-gib" => {
                i += 1;
                let v = args.get(i).ok_or("--host-kv-gib requires a value")?;
                host_kv_gib = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --host-kv-gib {v:?}"))?;
                if !host_kv_gib.is_finite() || host_kv_gib < 0.0 {
                    return Err(format!("--host-kv-gib must be finite and >= 0 (got {host_kv_gib})").into());
                }
            }
            "--host-kv-shared" => {
                host_kv_shared = true;
            }
            "--simulate-restart" => {
                simulate_restart = true;
            }
            "--cold-churn-rate" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--cold-churn-rate requires a value")?;
                cold_churn_rate = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --cold-churn-rate {v:?}"))?;
                if !cold_churn_rate.is_finite() || !(0.0..=1.0).contains(&cold_churn_rate) {
                    return Err(format!("--cold-churn-rate must be in 0.0..=1.0 (got {cold_churn_rate})").into());
                }
            }
            "--cold-churn-period-s" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--cold-churn-period-s requires a value")?;
                cold_churn_period_s = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --cold-churn-period-s {v:?}"))?;
                if !cold_churn_period_s.is_finite() || cold_churn_period_s <= 0.0 {
                    return Err(format!("--cold-churn-period-s must be > 0 (got {cold_churn_period_s})").into());
                }
            }
            "--cold-churn-scope" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--cold-churn-scope requires a value")?;
                cold_churn_scope = match v.as_str() {
                    "full" => ColdChurnScope::Full,
                    "user" => ColdChurnScope::User,
                    other => {
                        return Err(
                            format!("invalid --cold-churn-scope {other:?} (expected 'full' or 'user')").into(),
                        );
                    }
                };
            }
            "--no-split-spec" => {
                enable_split_spec = false;
            }
            "--no-narrow" => {
                enable_narrow = false;
            }
            "--no-coalesce" => {
                enable_coalesce = false;
            }
            "--wide-packed-prefill" => {
                enable_wide_packed_prefill = true;
            }
            "--json" => {
                i += 1;
                let v = args.get(i).ok_or("--json requires a value")?;
                json_out = Some(PathBuf::from(v));
            }
            other => {
                return Err(format!("unknown argument {other:?}\n{}", usage()).into());
            }
        }
        i += 1;
    }

    let input_path = input_path.ok_or_else(|| format!("missing --input\n{}", usage()))?;
    if !output_scale.is_finite() || output_scale <= 0.0 {
        return Err(format!("--output-scale must be finite and > 0 (got {output_scale})").into());
    }
    if host_snapshot_dedicated_rows && host_snapshot_rows_override.unwrap_or(0) == 0 {
        return Err(
            "--host-snapshot-dedicated requires --host-snapshot-rows <N> with N > 0".into(),
        );
    }

    let cfg = SimConfig {
        concurrency,
        concurrency_schedule,
        cancel_rate,
        window_seconds,
        warm_turns_per_trace,
        warm_full_pool,
        skip_warm,
        output_scale,
        seed,
        enable_split_spec,
        enable_narrow,
        enable_coalesce,
        enable_wide_packed_prefill,
        kv_pages_override,
        snapshots_override,
        snapshot_alias_pages_override,
        host_snapshot_rows_override,
        host_snapshot_dedicated_rows,
        max_active_per_rank_override,
        draft_tokens_override,
        cold_churn_rate,
        cold_churn_period_s,
        cold_churn_scope,
        host_kv_gib,
        host_kv_shared,
        simulate_restart,
    };
    Ok(CliAction::Run(Box::new(ParsedCliArgs {
        input_path,
        hardware_profile,
        json_out,
        cfg,
    })))
}

/// CLI entry point for `dp_ep_trace_sim`.
pub fn run_cli() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let parsed = match parse_cli_args(&args)? {
        CliAction::Help => {
            println!("{}", usage());
            return Ok(());
        }
        CliAction::Run(parsed) => parsed,
    };

    let profile = HardwareProfile::from_name(&parsed.hardware_profile)?;
    let raw = if parsed.input_path.as_os_str() == "-" {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("reading workload from stdin: {e}"))?;
        buf
    } else {
        std::fs::read_to_string(&parsed.input_path)
            .map_err(|e| format!("reading {}: {e}", parsed.input_path.display()))?
    };
    let workload: SimWorkload =
        serde_json::from_str(&raw).map_err(|e| format!("parsing workload JSON: {e}"))?;
    let traces = prepare_workload(&workload, parsed.cfg.output_scale, profile.max_sequence_tokens);

    let report = run_simulation(&traces, &profile, &parsed.cfg)?;
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("serializing report JSON: {e}"))?;
    if let Some(path) = parsed.json_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("creating {}: {e}", parent.display()))?;
        }
        std::fs::write(&path, format!("{json}\n"))
            .map_err(|e| format!("writing {}: {e}", path.display()))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::engine::{run_simulation, ColdChurnScope, SimConfig};
    use super::input::{prepare_workload, SimTrace, SimTurn, SimWorkload};
    use super::timing::HardwareProfile;

    fn synthetic_workload(num_traces: usize) -> SimWorkload {
        let traces = (0..num_traces)
            .map(|i| SimTrace {
                id: format!("trace-{i:03}"),
                source_session: format!("sess-{i:03}"),
                replica_index: i / 16,
                shared_head: true,
                session_boundary: 2_048,
                has_tools: true,
                shared_prefix_key: None,
                shared_prefix_tokens: 0,
                turns: vec![
                    SimTurn {
                        turn_index: 0,
                        prompt_tokens: 2_560 + (i % 4) * 128,
                        output_tokens: 96,
                        max_tokens: 1_024,
                        think_ms: 0.0,
                    },
                    SimTurn {
                        turn_index: 1,
                        prompt_tokens: 3_072 + (i % 4) * 128,
                        output_tokens: 112,
                        max_tokens: 1_024,
                        think_ms: 15.0,
                    },
                    SimTurn {
                        turn_index: 2,
                        prompt_tokens: 3_584 + (i % 4) * 128,
                        output_tokens: 128,
                        max_tokens: 1_024,
                        think_ms: 15.0,
                    },
                ],
            })
            .collect();
        SimWorkload {
            page_tokens: 128,
            shared_head_tokens: 2_048,
            traces,
        }
    }

    #[test]
    fn dp_ep_trace_sim_runs_warm_and_window_deterministically_and_reuses_prefix_cache() {
        let wl = synthetic_workload(32);
        let profile = HardwareProfile::dsv41_export1f_240w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let cfg = SimConfig {
            concurrency: 32,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.0,
            window_seconds: 5.0,
            warm_turns_per_trace: 2,
            warm_full_pool: false,
            skip_warm: false,
            output_scale: 1.0,
            seed: 42,
            enable_split_spec: true,
            enable_narrow: true,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![4_096; 4]),
            snapshots_override: Some(512),
            snapshot_alias_pages_override: Some(0),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(32),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };

        let r1 = run_simulation(&traces, &profile, &cfg).expect("sim run 1");
        let r2 = run_simulation(&traces, &profile, &cfg).expect("sim run 2");

        assert!(r1.warm.turns > 0, "warm pass must execute turns");
        assert!(r1.warm.cached_pct > 50.0, "expected shared-head prefix reuse in warm pass, got {:.1}%", r1.warm.cached_pct);
        assert!(r1.window.output_tok_s > 0.0, "window throughput must be positive");
        assert!(r1.window.turns_completed > 0, "window must complete turns");
        assert_eq!(r1.window.output_tokens, r2.window.output_tokens, "must be bit-deterministic");
        assert_eq!(r1.window.turns_completed, r2.window.turns_completed);
        assert_eq!(
            r1.window.output_tok_s.to_bits(),
            r2.window.output_tok_s.to_bits(),
            "output_tok_s must be identical across runs with same seed"
        );
    }

    #[test]
    fn dp_ep_trace_sim_450w_profile_beats_240w_profile_and_c1024_profile_builds_cleanly() {
        let wl = synthetic_workload(64);
        let p240 = HardwareProfile::dsv41_export1f_240w();
        let p450 = HardwareProfile::dsv41_export1f_450w();
        let traces = prepare_workload(&wl, 1.0, p240.max_sequence_tokens);
        let cfg = SimConfig {
            concurrency: 64,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.0,
            window_seconds: 5.0,
            warm_turns_per_trace: 1,
            warm_full_pool: false,
            skip_warm: false,
            output_scale: 1.0,
            seed: 7,
            enable_split_spec: true,
            enable_narrow: true,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![8_192; 4]),
            snapshots_override: Some(512),
            snapshot_alias_pages_override: Some(8),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(64),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };
        let r240 = run_simulation(&traces, &p240, &cfg).expect("240w run");
        let r450 = run_simulation(&traces, &p450, &cfg).expect("450w run");
        assert!(
            r450.window.output_tok_s > r240.window.output_tok_s * 1.4,
            "450W ({:.1} tok/s) should significantly outperform 240W ({:.1} tok/s)",
            r450.window.output_tok_s,
            r240.window.output_tok_s
        );

        let p1024 = HardwareProfile::dsv41_c1024_450w();
        assert_eq!(p1024.kv_pages_per_rank, vec![92_387; 4]);
        assert_eq!(p1024.snapshots_per_rank, 2_797);
        let (_, cat1024) = p1024
            .build_manifest_and_catalog(true, true)
            .expect("C1024 450W catalog must validate");
        assert!(cat1024.split_ladder(false, 256, 8, 7).is_some());
        assert_eq!(cat1024.ep_hetero_recv_tokens, 12_288);

        let p2048 = HardwareProfile::dsv41_c2048_450w();
        assert_eq!(p2048.snapshots_per_rank, 3_371);
        let (_, cat2048) = p2048
            .build_manifest_and_catalog(true, false)
            .expect("C2048 450W no-narrow d=3 catalog must validate");
        assert!(cat2048.split_ladder(false, 512, 4, 3).is_some());
        assert_eq!(cat2048.dp_ep_narrow_max_fleet_concurrency, 0);
        assert_eq!(cat2048.ep_hetero_recv_tokens, 12_288);
    }

    #[test]
    fn dp_ep_trace_sim_narrow_lockstep_and_warm_minutes_telemetry() {
        let wl = synthetic_workload(8);
        let profile = HardwareProfile::dsv41_export1f_240w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let cfg = SimConfig {
            concurrency: 8,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.0,
            window_seconds: 5.0,
            warm_turns_per_trace: 2,
            warm_full_pool: false,
            skip_warm: false,
            output_scale: 1.0,
            seed: 3,
            enable_split_spec: true,
            enable_narrow: true,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![8_192; 4]),
            snapshots_override: Some(256),
            snapshot_alias_pages_override: Some(8),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(32),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };
        let report = run_simulation(&traces, &profile, &cfg).expect("C8 Narrow run");
        assert!(
            report.window.narrow_waves > 0,
            "C8 <= narrow_max_fleet (32) must execute lockstep Narrow waves"
        );
        assert!(
            report
                .window
                .shape_counts
                .keys()
                .any(|k| k.starts_with("narrow-split-b")),
            "Narrow split shapes must be recorded: {:?}",
            report.window.shape_counts
        );
        assert!(
            !report.warm.minutes.is_empty(),
            "warm-up minute-by-minute telemetry must emit at least one sample"
        );
        assert!(report.window.output_tok_s > 0.0);
    }

    #[test]
    fn dp_ep_trace_sim_host_snapshot_overflow_eliminates_vmm_backing_pages() {
        let wl = synthetic_workload(32);
        let profile = HardwareProfile::dsv41_export1f_240w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let base_cfg = SimConfig {
            concurrency: 32,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.0,
            window_seconds: 5.0,
            warm_turns_per_trace: 2,
            warm_full_pool: false,
            skip_warm: false,
            output_scale: 1.0,
            seed: 11,
            enable_split_spec: true,
            enable_narrow: false,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![4_096; 4]),
            snapshots_override: Some(128),
            snapshot_alias_pages_override: Some(33),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(32),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };
        let host_cfg = SimConfig {
            host_snapshot_rows_override: Some(512),
            ..base_cfg.clone()
        };
        let dedicated_cfg = SimConfig {
            host_snapshot_rows_override: Some(512),
            host_snapshot_dedicated_rows: true,
            ..base_cfg.clone()
        };
        let base = run_simulation(&traces, &profile, &base_cfg).expect("baseline run");
        let host = run_simulation(&traces, &profile, &host_cfg).expect("host-overflow run");
        let dedicated =
            run_simulation(&traces, &profile, &dedicated_cfg).expect("dedicated-row run");
        assert!(base.window.cache_at_close.snapshot_backing_pages > 0);
        assert_eq!(host.window.cache_at_close.snapshot_backing_pages, 0);
        assert_eq!(host.window.cache_at_close.snapshot_capacity, 4 * 512);
        assert!(host.window.output_tok_s > 0.0);

        // VMM-aliased carved mode excludes `transfer_rows * 33` KV pages per rank
        // (here 4096 / 8 = 512 max excluded -> 15 carved rows * 33 = 495 excluded/rank),
        // whereas dedicated unaliased transfer rows exclude zero KV pages (`4 * 4096`).
        assert_eq!(
            host.boot_cache.kv_free_pages,
            4 * (4_096 - 15 * 33),
            "VMM-aliased carved mode must exclude carved alias pages from usable KV pool"
        );
        assert_eq!(host.boot_cache.kv_used_pages, 4 * 15 * 33);
        assert_eq!(
            dedicated.boot_cache.kv_free_pages,
            4 * 4_096,
            "dedicated unaliased mode must exclude zero KV pages"
        );
        assert_eq!(dedicated.boot_cache.kv_used_pages, 0);
        assert_eq!(dedicated.window.cache_at_close.snapshot_backing_pages, 0);
        assert_eq!(dedicated.window.cache_at_close.snapshot_capacity, 4 * 512);
        assert!(dedicated.window.output_tok_s > 0.0);

        // Enforce 1/8 KV-exclusion validation matching `HostSnapshotPlan::plan` for carved mode:
        // 200 KV pages with 33 alias pages/slot cannot exclude even 1 row (33 > 200/8 = 25).
        let invalid_cfg = SimConfig {
            kv_pages_override: Some(vec![200; 4]),
            host_snapshot_rows_override: Some(512),
            ..base_cfg.clone()
        };
        assert!(run_simulation(&traces, &profile, &invalid_cfg).is_err());

        // Dedicated mode succeeds on 200 KV pages (`200 >= max_active=32`, 0 excluded),
        // fails closed when `kv_pages < max_active`, and fails closed without `--host-snapshot-rows`.
        let small_dedicated = SimConfig {
            kv_pages_override: Some(vec![200; 4]),
            host_snapshot_rows_override: Some(512),
            host_snapshot_dedicated_rows: true,
            ..base_cfg.clone()
        };
        let small_ded_report = run_simulation(&traces, &profile, &small_dedicated)
            .expect("dedicated mode with 0 alias exclusion must accept 200 KV pages >= max_active");
        assert_eq!(small_ded_report.boot_cache.kv_free_pages, 4 * 200);
        assert_eq!(small_ded_report.boot_cache.kv_used_pages, 0);

        let too_small_dedicated = SimConfig {
            kv_pages_override: Some(vec![16; 4]),
            host_snapshot_rows_override: Some(512),
            host_snapshot_dedicated_rows: true,
            ..base_cfg.clone()
        };
        assert!(run_simulation(&traces, &profile, &too_small_dedicated).is_err());

        let missing_rows_dedicated = SimConfig {
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: true,
            ..base_cfg
        };
        assert!(run_simulation(&traces, &profile, &missing_rows_dedicated).is_err());
    }

    #[test]
    fn dp_ep_trace_sim_cold_churn_emits_salted_turn0_and_usability_buckets() {
        let wl = synthetic_workload(32);
        let profile = HardwareProfile::dsv41_export1f_240w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let cfg = SimConfig {
            concurrency: 32,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.0,
            window_seconds: 15.0,
            warm_turns_per_trace: 2,
            warm_full_pool: false,
            skip_warm: false,
            output_scale: 1.0,
            seed: 5,
            enable_split_spec: true,
            enable_narrow: false,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![8_192; 4]),
            snapshots_override: Some(256),
            snapshot_alias_pages_override: Some(0),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(32),
            draft_tokens_override: None,
            cold_churn_rate: 0.25,
            cold_churn_period_s: 10.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };
        let report = run_simulation(&traces, &profile, &cfg).expect("cold-churn run");
        let buckets = &report.window.usability_buckets;
        assert!(
            buckets.cold_churn_turn0.count > 0,
            "expected salted Turn-0 cold-churn completions"
        );
        assert!(
            buckets.fully_cold.count >= buckets.cold_churn_turn0.count,
            "Full-scope cold-churn Turn-0 sessions must arrive completely uncached"
        );
        assert!(
            buckets.warm_all.count > 0,
            "warm sessions must continue completing alongside cold churn"
        );
        assert!(
            !report.window.minutes.is_empty(),
            "measured window must emit rolling minute usability slices"
        );
    }

    #[test]
    fn dp_ep_trace_sim_wide_packed_prefill_toggle_adds_mid_width_terminal_shapes() {
        let profile = HardwareProfile::dsv41_c1024_240w();
        let (default_manifest, _) = profile
            .build_manifest_and_catalog_with_options(true, true, false)
            .expect("default catalog must validate");
        let (wide_manifest, _) = profile
            .build_manifest_and_catalog_with_options(true, true, true)
            .expect("wide packed prefill catalog must validate");

        let expected = [
            "packed-terminal-prefill-b8-w256-p2048",
            "packed-terminal-prefill-b4-w512-p2048",
            "packed-terminal-prefill-b8-w512-p4096",
            "packed-terminal-prefill-b4-w1024-p4096",
        ];
        for name in expected {
            assert!(
                !default_manifest.graphs.iter().any(|g| g.name == name),
                "default catalog must not include opt-in wide packed shape {name}"
            );
            assert!(
                wide_manifest.graphs.iter().any(|g| g.name == name),
                "opt-in wide packed prefill catalog must include {name}"
            );
        }
        assert_eq!(wide_manifest.graphs.len(), default_manifest.graphs.len() + expected.len());
    }

    #[test]
    fn dp_ep_trace_sim_host_kv_offload_restores_evicted_sessions_and_supports_shared_pool() {
        // 64 distinct sessions over a tiny GPU KV budget (1,024 pages/rank) forces GPU
        // evictions during churn/rotation so returning sessions must restore from host DRAM.
        let wl = synthetic_workload(64);
        let profile = HardwareProfile::dsv41_export1f_240w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let base_cfg = SimConfig {
            concurrency: 32,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.0,
            window_seconds: 15.0,
            warm_turns_per_trace: 2,
            warm_full_pool: true,
            skip_warm: false,
            output_scale: 1.0,
            seed: 19,
            enable_split_spec: true,
            enable_narrow: false,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![256; 4]),
            snapshots_override: Some(8),
            snapshot_alias_pages_override: Some(0),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(32),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };
        let per_rank_cfg = SimConfig {
            host_kv_gib: 1.0,
            host_kv_shared: false,
            simulate_restart: false,
            ..base_cfg.clone()
        };
        let shared_cfg = SimConfig {
            host_kv_gib: 1.0,
            host_kv_shared: true,
            simulate_restart: false,
            ..base_cfg.clone()
        };

        let base = run_simulation(&traces, &profile, &base_cfg).expect("gpu-only run");
        let per_rank = run_simulation(&traces, &profile, &per_rank_cfg).expect("per-rank host-kv run");
        let shared = run_simulation(&traces, &profile, &shared_cfg).expect("shared host-kv run");

        assert_eq!(base.window.cache_at_close.host_kv_restores, 0);
        assert!(
            per_rank.window.cache_at_close.host_kv_stored > 0,
            "per-rank host KV pool must retain published checkpoints"
        );
        assert!(
            per_rank.window.cache_at_close.host_kv_restores > 0,
            "returning sessions evicted from tiny GPU KV pool must restore from per-rank host DRAM"
        );
        assert!(
            per_rank.window.cache_at_close.host_kv_reused_tokens > 0,
            "host KV restores must report positive reused tokens"
        );
        assert!(
            per_rank.window.cached_pct > base.window.cached_pct,
            "host DRAM KV offload ({:.1}%) must increase prompt cache hit rate over GPU-only ({:.1}%)",
            per_rank.window.cached_pct,
            base.window.cached_pct,
        );
        assert!(shared.host_kv_shared);
        assert!(
            shared.window.cache_at_close.host_kv_restores > 0,
            "shared host KV pool must also serve cross-rank returning restores"
        );
        assert!(
            shared.window.cache_at_close.host_kv_records
                < per_rank.window.cache_at_close.host_kv_records,
            "shared host KV pool ({} records) must deduplicate shared-head checkpoints across ranks vs per-rank ({} records)",
            shared.window.cache_at_close.host_kv_records,
            per_rank.window.cache_at_close.host_kv_records,
        );
        assert_eq!(
            shared.window.cache_at_close.host_kv_capacity_pages,
            per_rank.window.cache_at_close.host_kv_capacity_pages,
            "shared pool total capacity must equal sum of per-rank budgets"
        );
    }

    #[test]
    fn dp_ep_trace_sim_simulate_restart_shared_host_kv_beats_per_rank() {
        let mut wl = synthetic_workload(64);
        wl.shared_head_tokens = 0;
        for tr in &mut wl.traces {
            tr.shared_head = false;
            tr.session_boundary = 0;
        }
        let profile = HardwareProfile::dsv41_export1f_240w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let stage_a_cfg = SimConfig {
            concurrency: 32,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.0,
            window_seconds: 15.0,
            warm_turns_per_trace: 2,
            warm_full_pool: true,
            skip_warm: false,
            output_scale: 1.0,
            seed: 23,
            enable_split_spec: true,
            enable_narrow: false,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![2048; 4]),
            snapshots_override: Some(128),
            snapshot_alias_pages_override: Some(0),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(32),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 1.0,
            host_kv_shared: false,
            simulate_restart: true,
        };
        let stage_b_cfg = SimConfig {
            host_kv_shared: true,
            ..stage_a_cfg.clone()
        };
        let stage_a = run_simulation(&traces, &profile, &stage_a_cfg).expect("stage A restart");
        let stage_b = run_simulation(&traces, &profile, &stage_b_cfg).expect("stage B restart");
        assert!(
            stage_b.window.host_kv_restores_delta > stage_a.window.host_kv_restores_delta,
            "shared host KV ({} restores) must outperform per-rank ({} restores) after restart",
            stage_b.window.host_kv_restores_delta,
            stage_a.window.host_kv_restores_delta,
        );
        assert!(
            stage_b.window.cached_pct > stage_a.window.cached_pct,
            "shared host KV ({:.1}% cached) must outperform per-rank ({:.1}% cached) after restart",
            stage_b.window.cached_pct,
            stage_a.window.cached_pct,
        );
    }

    #[test]
    fn parse_cli_args_handles_host_snapshot_dedicated_flag_and_rejects_missing_rows() {
        let ok_args: Vec<String> = [
            "--input",
            "-",
            "--host-snapshot-rows",
            "4096",
            "--host-snapshot-dedicated",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parsed = match super::parse_cli_args(&ok_args).expect("valid dedicated CLI args") {
            super::CliAction::Run(p) => p,
            super::CliAction::Help => panic!("unexpected Help action"),
        };
        assert_eq!(parsed.cfg.host_snapshot_rows_override, Some(4096));
        assert!(parsed.cfg.host_snapshot_dedicated_rows);

        let missing_rows: Vec<String> = ["--input", "-", "--host-snapshot-dedicated"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(
            super::parse_cli_args(&missing_rows).is_err(),
            "--host-snapshot-dedicated without --host-snapshot-rows must fail closed at CLI parse"
        );

        let zero_rows: Vec<String> = [
            "--input",
            "-",
            "--host-snapshot-rows",
            "0",
            "--host-snapshot-dedicated",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert!(
            super::parse_cli_args(&zero_rows).is_err(),
            "--host-snapshot-dedicated with --host-snapshot-rows 0 must fail closed at CLI parse"
        );
    }

    #[test]
    fn parse_cli_args_handles_concurrency_schedule_and_cancel_rate() {
        let ok_args: Vec<String> = [
            "--input",
            "-",
            "--concurrency-schedule",
            "4:10,64:15,8:12",
            "--cancel-rate",
            "0.25",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parsed = match super::parse_cli_args(&ok_args).expect("valid schedule + cancel args") {
            super::CliAction::Run(p) => p,
            super::CliAction::Help => panic!("unexpected Help action"),
        };
        assert_eq!(
            parsed.cfg.concurrency_schedule,
            vec![
                super::ConcurrencyPhase {
                    concurrency: 4,
                    duration_s: 10.0,
                },
                super::ConcurrencyPhase {
                    concurrency: 64,
                    duration_s: 15.0,
                },
                super::ConcurrencyPhase {
                    concurrency: 8,
                    duration_s: 12.0,
                },
            ]
        );
        assert!((parsed.cfg.cancel_rate - 0.25).abs() < 1e-12);

        for bad in ["", "0:5", "4:0", "4:-1", "4", "abc:5", "4:nan"] {
            let args: Vec<String> = ["--input", "-", "--concurrency-schedule", bad]
                .into_iter()
                .map(String::from)
                .collect();
            assert!(
                super::parse_cli_args(&args).is_err(),
                "invalid --concurrency-schedule {bad:?} must fail closed"
            );
        }
        for bad in ["-0.1", "1.1", "NaN", "inf"] {
            let args: Vec<String> = ["--input", "-", "--cancel-rate", bad]
                .into_iter()
                .map(String::from)
                .collect();
            assert!(
                super::parse_cli_args(&args).is_err(),
                "invalid --cancel-rate {bad:?} must fail closed"
            );
        }
    }

    #[test]
    fn dp_ep_trace_sim_sawtooth_schedule_exercises_narrow_wide_transitions_deterministically() {
        let wl = synthetic_workload(64);
        let profile = HardwareProfile::dsv41_export1f_450w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let cfg = SimConfig {
            concurrency: 4,
            concurrency_schedule: vec![
                super::ConcurrencyPhase {
                    concurrency: 4,
                    duration_s: 2.0,
                },
                super::ConcurrencyPhase {
                    concurrency: 48,
                    duration_s: 3.0,
                },
                super::ConcurrencyPhase {
                    concurrency: 4,
                    duration_s: 4.0,
                },
            ],
            cancel_rate: 0.0,
            window_seconds: 1.0,
            warm_turns_per_trace: 1,
            warm_full_pool: false,
            skip_warm: false,
            output_scale: 1.0,
            seed: 99,
            enable_split_spec: true,
            enable_narrow: true,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![8_192; 4]),
            snapshots_override: Some(512),
            snapshot_alias_pages_override: Some(0),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(64),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };
        let r1 = run_simulation(&traces, &profile, &cfg).expect("sawtooth run 1");
        let r2 = run_simulation(&traces, &profile, &cfg).expect("sawtooth run 2");
        assert_eq!(r1.concurrency, 48);
        assert!((r1.window_seconds - 9.0).abs() < 1e-9);
        assert!(
            r1.window.mode_transitions_to_wide >= 1,
            "sawtooth burst C4 -> C48 must escalate to Wide (got {})",
            r1.window.mode_transitions_to_wide
        );
        assert!(
            r1.window.mode_transitions_to_narrow >= 1,
            "sawtooth drop C48 -> C4 must return to Narrow (got {})",
            r1.window.mode_transitions_to_narrow
        );
        assert!(r1.window.narrow_waves > 0);
        assert!(r1.window.spec_waves > 0);
        assert_eq!(r1.window.output_tokens, r2.window.output_tokens);
        assert_eq!(r1.window.turns_completed, r2.window.turns_completed);
    }

    #[test]
    fn dp_ep_trace_sim_cancel_rate_reclaims_slots_deterministically() {
        let wl = synthetic_workload(32);
        let profile = HardwareProfile::dsv41_export1f_450w();
        let traces = prepare_workload(&wl, 1.0, profile.max_sequence_tokens);
        let cfg = SimConfig {
            concurrency: 32,
            concurrency_schedule: Vec::new(),
            cancel_rate: 0.4,
            window_seconds: 6.0,
            warm_turns_per_trace: 1,
            warm_full_pool: false,
            skip_warm: false,
            output_scale: 1.0,
            seed: 123,
            enable_split_spec: true,
            enable_narrow: false,
            enable_coalesce: true,
            enable_wide_packed_prefill: false,
            kv_pages_override: Some(vec![8_192; 4]),
            snapshots_override: Some(512),
            snapshot_alias_pages_override: Some(0),
            host_snapshot_rows_override: None,
            host_snapshot_dedicated_rows: false,
            max_active_per_rank_override: Some(32),
            draft_tokens_override: None,
            cold_churn_rate: 0.0,
            cold_churn_period_s: 60.0,
            cold_churn_scope: ColdChurnScope::Full,
            host_kv_gib: 0.0,
            host_kv_shared: false,
            simulate_restart: false,
        };
        let r1 = run_simulation(&traces, &profile, &cfg).expect("cancel chaos run 1");
        let r2 = run_simulation(&traces, &profile, &cfg).expect("cancel chaos run 2");
        assert!(
            r1.window.cancelled_turns > 0,
            "cancel_rate=0.4 must cancel mid-generation turns"
        );
        assert!(
            r1.window.turns_completed > 0,
            "non-cancelled turns must still complete cleanly"
        );
        assert_eq!(r1.window.cancelled_turns, r2.window.cancelled_turns);
        assert_eq!(r1.window.output_tokens, r2.window.output_tokens);
    }
}
