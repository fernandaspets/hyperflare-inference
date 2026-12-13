/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Persisted hardware step-curve cache storage for [`ActionCosts`] and
//! [`PrefillCostModel`].
//!
//! Provides atomic text persistence (`HELIOS_COST_CACHE_V1`) keyed by
//! `(package_digest, world_size, device_arch, power_cap_bucket_w, catalog_tag)`
//! with a `blake2b-256` payload checksum, wall-clock TTL, and fail-open loading
//! (zero state mutation when absent, mismatched, expired, or corrupted).
//!
//! Startup restoration, clean-shutdown atomic persistence (single-worker and
//! dual-catalog DP-EP Wide/Narrow), and `--cost-cache-path` CLI wiring live in
//! `helios/src/server/runtime.rs`, `helios/src/server/runtime/dp_ep_runtime.rs`,
//! and `flare-cli/src/{cli,main}.rs`.

#![cfg_attr(not(feature = "server"), allow(dead_code))]

use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use blake2::{Blake2b, Digest, digest::consts::U32};

use super::{
    ActionCosts, Key, PREFILL_STRATA, PrefillBucket, PrefillCostModel, PrefillPredictor,
    PrefillSample, ReplayTimes,
};
use crate::{Result, execution::GraphKind};

/// Wire-format header identifying schema v1.
pub(crate) const COST_CACHE_MAGIC_V1: &str = "HELIOS_COST_CACHE_V1";
/// Default wall-clock TTL for persisted hardware step curves (7 days).
pub(crate) const DEFAULT_COST_CACHE_TTL_S: u64 = 7 * 24 * 60 * 60;
/// Maximum tolerated forward clock skew between file `saved_at_unix_s` and load wall clock.
pub(crate) const MAX_FUTURE_CLOCK_SKEW_S: u64 = 300;
/// Hard ceiling on cache file size enforced on both save and fail-open read.
const MAX_CACHE_FILE_BYTES: usize = 4 * 1024 * 1024;
/// Power-cap quantization granularity (watts): smooths minor NVML +/-2 W jitter
/// while strictly separating distinct operating envelopes (e.g. 240 W vs 450 W).
const POWER_CAP_BUCKET_STEP_W: u32 = 10;

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Round a positive GPU power cap in watts to the nearest `10 W` bucket (`0` stays `0`).
pub(crate) fn quantize_power_cap_w(watts: u32) -> u32 {
    if watts == 0 {
        return 0;
    }
    ((watts + POWER_CAP_BUCKET_STEP_W / 2) / POWER_CAP_BUCKET_STEP_W) * POWER_CAP_BUCKET_STEP_W
}

/// Hardware & package identity that must match exactly before persisted step
/// curves are applied on startup.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CostCurveFingerprint {
    /// Compiled engine package / graph-catalog digest.
    pub package_digest: String,
    /// Tensor / DP-EP world size (`1`, `4`, `8`, ...).
    pub world_size: u32,
    /// Device architecture / GPU model identifier (e.g. `"sm_120"` or GPU name).
    pub device_arch: String,
    /// Quantized GPU power-cap bucket in watts (`240`, `450`, or `0` when unknown).
    pub power_cap_bucket_w: u32,
    /// Catalog tag isolating dual-catalog modes (`"default"`, `"wide"`, `"narrow"`).
    pub catalog_tag: String,
}

impl CostCurveFingerprint {
    pub(crate) fn new(
        package_digest: impl Into<String>,
        world_size: u32,
        device_arch: impl Into<String>,
        power_cap_watts: u32,
        catalog_tag: impl Into<String>,
    ) -> Self {
        Self {
            package_digest: package_digest.into(),
            world_size,
            device_arch: device_arch.into(),
            power_cap_bucket_w: quantize_power_cap_w(power_cap_watts),
            catalog_tag: catalog_tag.into(),
        }
    }

    /// Deterministic filesystem-safe filename derived from the fingerprint.
    pub(crate) fn cache_file_name(&self) -> String {
        let mut hasher = Blake2b::<U32>::new();
        hasher.update(COST_CACHE_MAGIC_V1.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.package_digest.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.world_size.to_le_bytes());
        hasher.update(b"\0");
        hasher.update(self.device_arch.as_bytes());
        hasher.update(b"\0");
        hasher.update(self.power_cap_bucket_w.to_le_bytes());
        hasher.update(b"\0");
        hasher.update(self.catalog_tag.as_bytes());
        let digest = hasher.finalize();
        let mut hex = String::with_capacity(16);
        for &b in &digest[..8] {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        format!("cost-curves-{hex}.helios-cache")
    }

    pub(crate) fn default_cache_path(&self, cache_dir: &Path) -> PathBuf {
        cache_dir.join(self.cache_file_name())
    }

    /// Round a positive GPU power cap in watts to the nearest `10 W` bucket (`0` stays `0`).
    pub(crate) fn quantize_power_cap_w(watts: u32) -> u32 {
        quantize_power_cap_w(watts)
    }

    /// Return `true` when `configured_path` resolves as a fingerprint-isolated
    /// cache directory (an existing directory, a path ending with a separator,
    /// or a path without a file extension) rather than an explicit single-file
    /// target.
    pub(crate) fn is_directory_cache_path(configured_path: &Path) -> bool {
        let raw = configured_path.to_string_lossy();
        let ends_with_sep = raw.ends_with('/') || raw.ends_with('\\');
        configured_path.is_dir() || ends_with_sep || configured_path.extension().is_none()
    }

    /// Resolve a user-configured `--cost-cache-path` (either a directory or a file path)
    /// into a catalog-isolated cache file path.
    ///
    /// - Directories (existing directories, paths ending with a separator, or paths without a
    ///   file extension) use `default_cache_path(configured_path)`, isolating every
    ///   `(package_digest, world_size, device_arch, power_cap_bucket_w, catalog_tag)` cleanly.
    /// - Explicit file paths (with an extension) are used directly for `"default"` and suffixed
    ///   with `.{catalog_tag}` before the extension for dual-catalog families (`"wide"`,
    ///   `"narrow"`) so Wide and Narrow curves never overwrite each other. Because explicit file
    ///   paths map one slot per catalog tag, pointing two different packages, world sizes, or
    ///   hardware envelopes at the same explicit file path overwrites the earlier occupant on
    ///   save (loads remain fail-open via fingerprint validation); pass a directory path for
    ///   multi-configuration isolation.
    pub(crate) fn resolve_cache_path(&self, configured_path: &Path) -> PathBuf {
        if Self::is_directory_cache_path(configured_path) {
            return self.default_cache_path(configured_path);
        }
        if self.catalog_tag == "default" {
            return configured_path.to_path_buf();
        }
        let stem = configured_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cost-curves");
        let ext = configured_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("helios-cache");
        let safe_tag: String = self
            .catalog_tag
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        configured_path.with_file_name(format!("{stem}.{safe_tag}.{ext}"))
    }
}

/// How restored entries' freshness state is initialized relative to the
/// scheduler's current monotonic clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CostCurveRestoreFreshness {
    /// Mark restored entries fresh at `now_ns`, enabling borrowed deep-context
    /// slopes immediately on Wave 1 and blending new live GPU samples smoothly
    /// into the restored 9-sample median window.
    Fresh,
    /// Mark restored entries stale (including at `now_ns == 0`) so Wave-1
    /// `Snapshot` / `Prefill` / `Decode` durations are immediately available
    /// while `stale_keys()` queues background verification probes whose first
    /// live sample replaces the seeded window and restores freshness.
    StaleRefresh,
}

/// Fail-open restore policy controlling TTL, freshness, and overwrite behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CostCurveCachePolicy {
    pub ttl_s: u64,
    pub max_future_skew_s: u64,
    pub freshness: CostCurveRestoreFreshness,
    /// When `false` (default), entries already measured live in the current
    /// process (`nanos > 0`) are never overwritten by persisted curves.
    pub overwrite_existing: bool,
}

impl Default for CostCurveCachePolicy {
    fn default() -> Self {
        Self {
            ttl_s: DEFAULT_COST_CACHE_TTL_S,
            max_future_skew_s: MAX_FUTURE_CLOCK_SKEW_S,
            freshness: CostCurveRestoreFreshness::Fresh,
            overwrite_existing: false,
        }
    }
}

impl CostCurveCachePolicy {
    /// Policy for production server boot: restores persisted durations for immediate Wave-1
    /// use while marking entries stale so `stale_keys()` queues background verification and
    /// clean shutdown never re-stamps un-reverified curves with a fresh TTL.
    pub(crate) fn boot_stale_refresh() -> Self {
        Self {
            freshness: CostCurveRestoreFreshness::StaleRefresh,
            ..Self::default()
        }
    }
}

/// Serialized sample for one [`PrefillBucket`] ring entry (exact bit-for-bit
/// representation of `u` and `h` so `PrefillCostModel::fit` reproduces the exact
/// `PrefillPredictor` after restart).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CachedPrefillSample {
    pub nanos: u64,
    pub u: f64,
    pub h: f64,
}

/// Serialized [`PrefillCostModel`] buckets for one solo-prefill or mixed graph.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CachedPrefillModel {
    pub zero_fill: Vec<CachedPrefillSample>,
    pub strata: [Vec<CachedPrefillSample>; PREFILL_STRATA],
}

/// One measured graph curve captured from [`ActionCosts`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CachedCostEntry {
    pub key: Key,
    pub nanos: u64,
    pub replay_samples: Vec<u64>,
    pub prefill: Option<CachedPrefillModel>,
}

/// Complete serializable snapshot of measured step curves for one catalog.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CostCurveSnapshot {
    pub fingerprint: CostCurveFingerprint,
    pub saved_at_unix_s: u64,
    pub entries: Vec<CachedCostEntry>,
}

/// Outcome of an atomic disk save.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CostCurveSaveSummary {
    pub entries_written: usize,
    pub bytes_written: usize,
}

/// Reason a fail-open disk load ignored a cache file without modifying `ActionCosts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CostCurveSkipReason {
    Missing,
    IoError,
    TooLarge,
    UnsupportedVersion,
    ChecksumMismatch,
    Corrupt,
    FingerprintMismatch,
    Expired,
    FutureTimestamp,
    NoMatchingEntries,
}

/// Result of applying a [`CostCurveSnapshot`] or loading from disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CostCurveLoadOutcome {
    Applied {
        applied_entries: usize,
        skipped_existing_entries: usize,
        skipped_unmatched_entries: usize,
    },
    Skipped(CostCurveSkipReason),
}

impl CostCurveLoadOutcome {
    pub(crate) fn applied_entries(self) -> usize {
        match self {
            Self::Applied {
                applied_entries, ..
            } => applied_entries,
            Self::Skipped(_) => 0,
        }
    }
}

fn kind_to_str(kind: GraphKind) -> &'static str {
    match kind {
        GraphKind::Init => "init",
        GraphKind::Restore => "restore",
        GraphKind::Snapshot => "snapshot",
        GraphKind::Prefill => "prefill",
        GraphKind::TerminalPrefill => "terminal_prefill",
        GraphKind::ScoredPrefill => "scored_prefill",
        GraphKind::Decode => "decode",
        GraphKind::Speculative => "speculative",
        GraphKind::Mixed => "mixed",
        GraphKind::Resume => "resume",
        GraphKind::Vision => "vision",
    }
}

fn str_to_kind(s: &str) -> Option<GraphKind> {
    match s {
        "init" => Some(GraphKind::Init),
        "restore" => Some(GraphKind::Restore),
        "snapshot" => Some(GraphKind::Snapshot),
        "prefill" => Some(GraphKind::Prefill),
        "terminal_prefill" => Some(GraphKind::TerminalPrefill),
        "scored_prefill" => Some(GraphKind::ScoredPrefill),
        "decode" => Some(GraphKind::Decode),
        "speculative" => Some(GraphKind::Speculative),
        "mixed" => Some(GraphKind::Mixed),
        "resume" => Some(GraphKind::Resume),
        "vision" => Some(GraphKind::Vision),
        _ => None,
    }
}

fn escape_field(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.bytes() {
        if b < 0x20 || b >= 0x7f || matches!(b, b'%' | b'=') {
            use std::fmt::Write as _;
            let _ = write!(&mut out, "%{b:02X}");
        } else {
            out.push(b as char);
        }
    }
    out
}

fn unescape_field(encoded: &str) -> Option<String> {
    let bytes = encoded.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_nibble(bytes[i + 1])?;
            let lo = hex_nibble(bytes[i + 2])?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn blake2b256_hex(bytes: &[u8]) -> String {
    let digest = Blake2b::<U32>::digest(bytes);
    let mut hex = String::with_capacity(64);
    for &b in &digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn encode_sample(s: CachedPrefillSample) -> String {
    format!("{}:{:016x}:{:016x}", s.nanos, s.u.to_bits(), s.h.to_bits())
}

fn decode_sample(tok: &str) -> Option<CachedPrefillSample> {
    let mut parts = tok.split(':');
    let nanos = parts.next()?.parse::<u64>().ok()?;
    let u_bits = u64::from_str_radix(parts.next()?, 16).ok()?;
    let h_bits = u64::from_str_radix(parts.next()?, 16).ok()?;
    if parts.next().is_some() {
        return None;
    }
    let u = f64::from_bits(u_bits);
    let h = f64::from_bits(h_bits);
    if nanos == 0 || !u.is_finite() || !h.is_finite() || !(0.0..=1.0).contains(&u) || h < 0.0 {
        return None;
    }
    Some(CachedPrefillSample { nanos, u, h })
}

impl CostCurveSnapshot {
    /// Encode the snapshot into the versioned, checksummed `HELIOS_COST_CACHE_V1` wire format.
    pub(super) fn encode_text(&self) -> String {
        use std::fmt::Write as _;

        let mut payload = String::new();
        let _ = writeln!(
            &mut payload,
            "package_digest={}",
            escape_field(&self.fingerprint.package_digest)
        );
        let _ = writeln!(&mut payload, "world_size={}", self.fingerprint.world_size);
        let _ = writeln!(
            &mut payload,
            "device_arch={}",
            escape_field(&self.fingerprint.device_arch)
        );
        let _ = writeln!(
            &mut payload,
            "power_cap_bucket_w={}",
            self.fingerprint.power_cap_bucket_w
        );
        let _ = writeln!(
            &mut payload,
            "catalog_tag={}",
            escape_field(&self.fingerprint.catalog_tag)
        );
        let _ = writeln!(&mut payload, "saved_at_unix_s={}", self.saved_at_unix_s);
        let _ = writeln!(&mut payload, "entry_count={}", self.entries.len());

        for entry in &self.entries {
            let k = entry.key;
            let _ = write!(
                &mut payload,
                "E {} {} {} {} {} {} {} {}",
                kind_to_str(k.kind),
                k.drafts,
                k.batch,
                k.tokens,
                k.prefill,
                k.packed,
                entry.nanos,
                entry.replay_samples.len()
            );
            for &ns in &entry.replay_samples {
                let _ = write!(&mut payload, " {ns}");
            }
            payload.push('\n');

            if let Some(ref prefill) = entry.prefill {
                if !prefill.zero_fill.is_empty() {
                    let _ = write!(&mut payload, "P0 {}", prefill.zero_fill.len());
                    for &s in &prefill.zero_fill {
                        let _ = write!(&mut payload, " {}", encode_sample(s));
                    }
                    payload.push('\n');
                }
                for (stratum_idx, bucket) in prefill.strata.iter().enumerate() {
                    if bucket.is_empty() {
                        continue;
                    }
                    let _ = write!(&mut payload, "PS {} {}", stratum_idx, bucket.len());
                    for &s in bucket {
                        let _ = write!(&mut payload, " {}", encode_sample(s));
                    }
                    payload.push('\n');
                }
            }
        }

        let checksum = blake2b256_hex(payload.as_bytes());
        format!("{COST_CACHE_MAGIC_V1}\nblake2b256={checksum}\n---\n{payload}")
    }

    /// Decode and verify checksum + schema invariants from wire text.
    pub(super) fn decode_text(raw: &str) -> std::result::Result<Self, CostCurveSkipReason> {
        let mut lines = raw.split('\n');
        let magic = lines.next().ok_or(CostCurveSkipReason::Corrupt)?;
        if magic != COST_CACHE_MAGIC_V1 {
            return if magic.starts_with("HELIOS_COST_CACHE_") {
                Err(CostCurveSkipReason::UnsupportedVersion)
            } else {
                Err(CostCurveSkipReason::Corrupt)
            };
        }
        let hash_line = lines.next().ok_or(CostCurveSkipReason::Corrupt)?;
        let expected_hash = hash_line
            .strip_prefix("blake2b256=")
            .ok_or(CostCurveSkipReason::Corrupt)?;
        if expected_hash.len() != 64 || !expected_hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(CostCurveSkipReason::Corrupt);
        }
        let sep = lines.next().ok_or(CostCurveSkipReason::Corrupt)?;
        if sep != "---" {
            return Err(CostCurveSkipReason::Corrupt);
        }
        let header_len = magic.len() + 1 + hash_line.len() + 1 + sep.len() + 1;
        if header_len > raw.len() {
            return Err(CostCurveSkipReason::Corrupt);
        }
        let payload = &raw[header_len..];
        let actual_hash = blake2b256_hex(payload.as_bytes());
        if !expected_hash.eq_ignore_ascii_case(&actual_hash) {
            return Err(CostCurveSkipReason::ChecksumMismatch);
        }

        let mut package_digest: Option<String> = None;
        let mut world_size: Option<u32> = None;
        let mut device_arch: Option<String> = None;
        let mut power_cap_bucket_w: Option<u32> = None;
        let mut catalog_tag: Option<String> = None;
        let mut saved_at_unix_s: Option<u64> = None;
        let mut declared_count: Option<usize> = None;
        let mut entries: Vec<CachedCostEntry> = Vec::new();

        for line in payload.lines() {
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("E ") {
                let mut toks = rest.split_ascii_whitespace();
                let kind = str_to_kind(toks.next().ok_or(CostCurveSkipReason::Corrupt)?)
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let drafts = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let batch = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let tokens = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let prefill = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let packed = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let nanos = toks
                    .next()
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let replay_len = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                if nanos == 0 || replay_len > 9 {
                    return Err(CostCurveSkipReason::Corrupt);
                }
                let mut replay_samples = Vec::with_capacity(replay_len);
                for _ in 0..replay_len {
                    let sample = toks
                        .next()
                        .and_then(|s| s.parse::<u64>().ok())
                        .ok_or(CostCurveSkipReason::Corrupt)?;
                    if sample == 0 {
                        return Err(CostCurveSkipReason::Corrupt);
                    }
                    replay_samples.push(sample);
                }
                if toks.next().is_some() {
                    return Err(CostCurveSkipReason::Corrupt);
                }
                entries.push(CachedCostEntry {
                    key: Key {
                        drafts,
                        kind,
                        batch,
                        tokens,
                        prefill,
                        packed,
                    },
                    nanos,
                    replay_samples,
                    prefill: None,
                });
            } else if let Some(rest) = line.strip_prefix("P0 ") {
                let last = entries.last_mut().ok_or(CostCurveSkipReason::Corrupt)?;
                let mut toks = rest.split_ascii_whitespace();
                let count = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                if count > 9 {
                    return Err(CostCurveSkipReason::Corrupt);
                }
                let mut zero_fill = Vec::with_capacity(count);
                for _ in 0..count {
                    let s = decode_sample(toks.next().ok_or(CostCurveSkipReason::Corrupt)?)
                        .ok_or(CostCurveSkipReason::Corrupt)?;
                    if s.u != 0.0 || s.h != 0.0 {
                        return Err(CostCurveSkipReason::Corrupt);
                    }
                    zero_fill.push(s);
                }
                if toks.next().is_some() {
                    return Err(CostCurveSkipReason::Corrupt);
                }
                let model = last.prefill.get_or_insert_with(|| CachedPrefillModel {
                    zero_fill: Vec::new(),
                    strata: std::array::from_fn(|_| Vec::new()),
                });
                model.zero_fill = zero_fill;
            } else if let Some(rest) = line.strip_prefix("PS ") {
                let last = entries.last_mut().ok_or(CostCurveSkipReason::Corrupt)?;
                let mut toks = rest.split_ascii_whitespace();
                let stratum_idx = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                let count = toks
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or(CostCurveSkipReason::Corrupt)?;
                if stratum_idx >= PREFILL_STRATA || count > 9 {
                    return Err(CostCurveSkipReason::Corrupt);
                }
                let mut samples = Vec::with_capacity(count);
                for _ in 0..count {
                    let s = decode_sample(toks.next().ok_or(CostCurveSkipReason::Corrupt)?)
                        .ok_or(CostCurveSkipReason::Corrupt)?;
                    if s.u <= 0.0 {
                        return Err(CostCurveSkipReason::Corrupt);
                    }
                    samples.push(s);
                }
                if toks.next().is_some() {
                    return Err(CostCurveSkipReason::Corrupt);
                }
                let model = last.prefill.get_or_insert_with(|| CachedPrefillModel {
                    zero_fill: Vec::new(),
                    strata: std::array::from_fn(|_| Vec::new()),
                });
                model.strata[stratum_idx] = samples;
            } else if let Some((k, v)) = line.split_once('=') {
                match k {
                    "package_digest" => {
                        package_digest =
                            Some(unescape_field(v).ok_or(CostCurveSkipReason::Corrupt)?)
                    }
                    "world_size" => {
                        world_size =
                            Some(v.parse::<u32>().ok().ok_or(CostCurveSkipReason::Corrupt)?)
                    }
                    "device_arch" => {
                        device_arch = Some(unescape_field(v).ok_or(CostCurveSkipReason::Corrupt)?)
                    }
                    "power_cap_bucket_w" => {
                        power_cap_bucket_w =
                            Some(v.parse::<u32>().ok().ok_or(CostCurveSkipReason::Corrupt)?)
                    }
                    "catalog_tag" => {
                        catalog_tag = Some(unescape_field(v).ok_or(CostCurveSkipReason::Corrupt)?)
                    }
                    "saved_at_unix_s" => {
                        saved_at_unix_s =
                            Some(v.parse::<u64>().ok().ok_or(CostCurveSkipReason::Corrupt)?)
                    }
                    "entry_count" => {
                        declared_count = Some(
                            v.parse::<usize>()
                                .ok()
                                .ok_or(CostCurveSkipReason::Corrupt)?,
                        )
                    }
                    _ => return Err(CostCurveSkipReason::Corrupt),
                }
            } else {
                return Err(CostCurveSkipReason::Corrupt);
            }
        }

        let declared = declared_count.ok_or(CostCurveSkipReason::Corrupt)?;
        if declared != entries.len() {
            return Err(CostCurveSkipReason::Corrupt);
        }
        Ok(Self {
            fingerprint: CostCurveFingerprint {
                package_digest: package_digest.ok_or(CostCurveSkipReason::Corrupt)?,
                world_size: world_size.ok_or(CostCurveSkipReason::Corrupt)?,
                device_arch: device_arch.ok_or(CostCurveSkipReason::Corrupt)?,
                power_cap_bucket_w: power_cap_bucket_w.ok_or(CostCurveSkipReason::Corrupt)?,
                catalog_tag: catalog_tag.ok_or(CostCurveSkipReason::Corrupt)?,
            },
            saved_at_unix_s: saved_at_unix_s.ok_or(CostCurveSkipReason::Corrupt)?,
            entries,
        })
    }

    /// Atomically persist the encoded snapshot (`tmp` + `sync_all` + replace).
    pub(crate) fn write_atomic(&self, path: &Path) -> Result<CostCurveSaveSummary> {
        let encoded = self.encode_text();
        let bytes = encoded.as_bytes();
        if bytes.len() > MAX_CACHE_FILE_BYTES {
            return Err(format!(
                "encoded cost-cache size {} exceeds limit {}",
                bytes.len(),
                MAX_CACHE_FILE_BYTES
            )
            .into());
        }
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)
            .map_err(|e| format!("creating cost-cache dir {}: {e}", parent.display()))?;
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(".cost-curve.{}.{seq}.tmp", std::process::id());
        let tmp_path = parent.join(tmp_name);
        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp_path)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            Ok(())
        })();
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("writing cost-cache temp {}: {err}", tmp_path.display()).into());
        }
        if let Err(err) = replace_file_atomic(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("renaming cost-cache into {}: {err}", path.display()).into());
        }
        Ok(CostCurveSaveSummary {
            entries_written: self.entries.len(),
            bytes_written: bytes.len(),
        })
    }

    /// Fail-open read and verification of a persisted snapshot on disk.
    pub(crate) fn read_fail_open(path: &Path) -> std::result::Result<Self, CostCurveSkipReason> {
        let meta = match fs::metadata(path) {
            Ok(m) => m,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(CostCurveSkipReason::Missing);
            }
            Err(_) => return Err(CostCurveSkipReason::IoError),
        };
        if !meta.is_file() {
            return Err(CostCurveSkipReason::IoError);
        }
        if meta.len() as usize > MAX_CACHE_FILE_BYTES {
            return Err(CostCurveSkipReason::TooLarge);
        }
        let raw = fs::read_to_string(path).map_err(|_| CostCurveSkipReason::Corrupt)?;
        Self::decode_text(&raw)
    }
}

fn replace_file_atomic(tmp_path: &Path, dst_path: &Path) -> std::io::Result<()> {
    #[cfg(not(windows))]
    {
        fs::rename(tmp_path, dst_path)
    }
    #[cfg(windows)]
    {
        match fs::rename(tmp_path, dst_path) {
            Ok(()) => Ok(()),
            Err(_) if dst_path.exists() => {
                fs::remove_file(dst_path)?;
                fs::rename(tmp_path, dst_path)
            }
            Err(err) => Err(err),
        }
    }
}

fn export_bucket(bucket: &PrefillBucket) -> Vec<CachedPrefillSample> {
    let (ordered, len) = bucket.ring.chronological();
    ordered[..len]
        .iter()
        .filter(|s| s.nanos > 0 && s.u.is_finite() && s.h.is_finite())
        .map(|s| CachedPrefillSample {
            nanos: s.nanos,
            u: s.u,
            h: s.h,
        })
        .collect()
}

fn restore_prefill_model(
    capacity: usize,
    cached: &CachedPrefillModel,
    fallback_nanos: u64,
) -> (PrefillCostModel, u64) {
    let mut model = PrefillCostModel::new(capacity);
    let mut any_sample = false;
    for &s in &cached.zero_fill {
        model.zero_fill.observe(PrefillSample {
            nanos: s.nanos,
            u: s.u,
            h: s.h,
        });
        any_sample = true;
    }
    for (stratum_idx, samples) in cached.strata.iter().enumerate() {
        for &s in samples {
            model.strata[stratum_idx].observe(PrefillSample {
                nanos: s.nanos,
                u: s.u,
                h: s.h,
            });
            any_sample = true;
        }
    }
    if any_sample {
        let predictor = model.fit();
        model.predictor = Some(predictor);
        let retained_ns = if predictor.has_positive_fill() {
            predictor.predict(model.capacity, 0)
        } else {
            predictor.predict(0, 0)
        };
        (model, retained_ns.max(1))
    } else {
        // Fallback constant full-chunk anchor when a snapshot carried scalar nanos only.
        model.strata[3].observe(PrefillSample {
            nanos: fallback_nanos,
            u: 1.0,
            h: 0.0,
        });
        model.predictor = Some(PrefillPredictor::constant(model.capacity, fallback_nanos));
        (model, fallback_nanos)
    }
}

impl ActionCosts {
    /// Export every live-verified (`nanos > 0 && !needs_refresh`) graph curve in
    /// deterministic order. Entries restored under `StaleRefresh` that were never
    /// re-observed live are excluded so clean shutdown cannot re-stamp unverified
    /// curves with a fresh timestamp.
    pub(crate) fn export_cost_profile(
        &self,
        fingerprint: CostCurveFingerprint,
        saved_at_unix_s: u64,
    ) -> CostCurveSnapshot {
        let mut entries = Vec::new();
        for (idx, &(key, ref est)) in self.entries.iter().enumerate() {
            if est.nanos == 0 || est.needs_refresh {
                continue;
            }
            let (replays_arr, replays_len) = self.replays[idx].ring.chronological();
            let replay_samples: Vec<u64> = replays_arr[..replays_len]
                .iter()
                .copied()
                .filter(|&ns| ns > 0)
                .collect();
            let prefill = self.prefill_model(est).map(|m| CachedPrefillModel {
                zero_fill: export_bucket(&m.zero_fill),
                strata: std::array::from_fn(|i| export_bucket(&m.strata[i])),
            });
            entries.push(CachedCostEntry {
                key,
                nanos: est.nanos,
                replay_samples,
                prefill,
            });
        }
        CostCurveSnapshot {
            fingerprint,
            saved_at_unix_s,
            entries,
        }
    }

    /// Validate fingerprint & wall-clock TTL and restore matching curves into
    /// `self`, rebuilding all derived tables (`measured_*_count`,
    /// `packed_round_durations`, `prefill_context_slopes`, `mixed_context_slopes`,
    /// `min_decode_floor_ns`, and generation counters).
    pub(crate) fn import_cost_profile(
        &mut self,
        snapshot: &CostCurveSnapshot,
        expected: &CostCurveFingerprint,
        policy: &CostCurveCachePolicy,
        now_unix_s: u64,
    ) -> CostCurveLoadOutcome {
        if snapshot.fingerprint != *expected {
            return CostCurveLoadOutcome::Skipped(CostCurveSkipReason::FingerprintMismatch);
        }
        if snapshot.saved_at_unix_s > now_unix_s.saturating_add(policy.max_future_skew_s) {
            return CostCurveLoadOutcome::Skipped(CostCurveSkipReason::FutureTimestamp);
        }
        if now_unix_s.saturating_sub(snapshot.saved_at_unix_s) > policy.ttl_s {
            return CostCurveLoadOutcome::Skipped(CostCurveSkipReason::Expired);
        }

        let (observed_at_ns, needs_refresh) = match policy.freshness {
            CostCurveRestoreFreshness::Fresh => (self.now_ns, false),
            CostCurveRestoreFreshness::StaleRefresh => {
                (self.now_ns.saturating_sub(self.ttl_ns), true)
            }
        };

        let mut applied_entries = 0usize;
        let mut skipped_existing_entries = 0usize;
        let mut skipped_unmatched_entries = 0usize;
        let mut touched_packed_spec = false;
        let mut touched_prefill_or_mixed = false;

        for cached in &snapshot.entries {
            if cached.nanos == 0 {
                continue;
            }
            let Some(idx) = self.index.get(&cached.key, &self.entries) else {
                skipped_unmatched_entries += 1;
                continue;
            };
            let (old_nanos, new_nanos, model_changed) = {
                let est = &mut self.entries[idx].1;
                if est.nanos > 0 && !policy.overwrite_existing {
                    skipped_existing_entries += 1;
                    continue;
                }
                let prefill_slot = est.prefill_slot;
                let old = est.nanos;
                let old_pred = (prefill_slot != super::NO_PREFILL_MODEL)
                    .then(|| self.prefill_models[prefill_slot as usize].predictor)
                    .flatten();
                let mut replays = ReplayTimes::default();
                if cached.replay_samples.is_empty() {
                    replays.observe(cached.nanos, false);
                } else {
                    for (i, &sample) in cached.replay_samples.iter().enumerate() {
                        replays.observe(sample, i > 0);
                    }
                }
                self.replays[idx] = replays;
                let restored_ns = if prefill_slot != super::NO_PREFILL_MODEL {
                    let cap = self.prefill_models[prefill_slot as usize].capacity;
                    let (restored_model, fitted_ns) = match cached.prefill.as_ref() {
                        Some(cm) => restore_prefill_model(cap, cm, cached.nanos),
                        None => {
                            let mut m = PrefillCostModel::new(cap);
                            m.strata[3].observe(PrefillSample {
                                nanos: cached.nanos,
                                u: 1.0,
                                h: 0.0,
                            });
                            m.predictor = Some(PrefillPredictor::constant(cap, cached.nanos));
                            (m, cached.nanos)
                        }
                    };
                    self.prefill_models[prefill_slot as usize] = restored_model;
                    fitted_ns
                } else {
                    cached.nanos
                };
                est.nanos = restored_ns;
                est.observed_at_ns = observed_at_ns;
                est.last_attempt_ns = 0;
                est.needs_refresh = needs_refresh;
                let new_pred = (prefill_slot != super::NO_PREFILL_MODEL)
                    .then(|| self.prefill_models[prefill_slot as usize].predictor)
                    .flatten();
                let pred_changed = match (old_pred, new_pred) {
                    (Some(a), Some(b)) => !a.bit_eq(b),
                    (None, None) => false,
                    _ => true,
                };
                (old, restored_ns, pred_changed || old != restored_ns)
            };

            self.update_measured_counts(cached.key, old_nanos > 0, new_nanos > 0);
            if new_nanos > 0 {
                self.reset_cold_seed_for(cached.key);
            }
            if cached.key.kind == GraphKind::Speculative && cached.key.packed != 0 {
                touched_packed_spec = true;
            }
            if (cached.key.kind.is_prefill() && cached.key.batch == 1)
                || cached.key.kind == GraphKind::Mixed
            {
                touched_prefill_or_mixed = true;
            }
            self.note_cost_update(cached.key, old_nanos, new_nanos, model_changed);
            applied_entries += 1;
        }

        if applied_entries == 0 && skipped_existing_entries == 0 {
            return CostCurveLoadOutcome::Skipped(CostCurveSkipReason::NoMatchingEntries);
        }
        if touched_packed_spec {
            self.refresh_packed_durations();
        }
        if touched_prefill_or_mixed {
            self.refresh_prefill_context_slopes();
        }
        let prev_decode_floor = self.min_decode_floor_ns;
        self.min_decode_floor_ns = self.recompute_min_decode_floor();
        if self.min_decode_floor_ns != prev_decode_floor {
            self.prefill_cost_gen = self.prefill_cost_gen.wrapping_add(1);
        }

        CostCurveLoadOutcome::Applied {
            applied_entries,
            skipped_existing_entries,
            skipped_unmatched_entries,
        }
    }

    #[cfg(test)]
    pub(crate) fn save_cost_profile_atomic(
        &self,
        path: &Path,
        fingerprint: CostCurveFingerprint,
        now_unix_s: u64,
    ) -> Result<CostCurveSaveSummary> {
        let snapshot = self.export_cost_profile(fingerprint, now_unix_s);
        snapshot.write_atomic(path)
    }

    #[cfg(test)]
    pub(crate) fn load_cost_profile_fail_open(
        &mut self,
        path: &Path,
        expected: &CostCurveFingerprint,
        policy: &CostCurveCachePolicy,
        now_unix_s: u64,
    ) -> CostCurveLoadOutcome {
        let snapshot = match CostCurveSnapshot::read_fail_open(path) {
            Ok(s) => s,
            Err(reason) => return CostCurveLoadOutcome::Skipped(reason),
        };
        self.import_cost_profile(&snapshot, expected, policy, now_unix_s)
    }
}

impl super::super::RequestScheduler {
    /// Export learned hardware step curves from the scheduler's active catalog.
    pub(crate) fn export_cost_profile(
        &self,
        fingerprint: CostCurveFingerprint,
        now_unix_s: u64,
    ) -> CostCurveSnapshot {
        self.costs.export_cost_profile(fingerprint, now_unix_s)
    }

    /// Restore persisted hardware step curves into the scheduler's active catalog.
    pub(crate) fn import_cost_profile(
        &mut self,
        snapshot: &CostCurveSnapshot,
        expected: &CostCurveFingerprint,
        policy: &CostCurveCachePolicy,
        now_unix_s: u64,
    ) -> CostCurveLoadOutcome {
        let outcome = self
            .costs
            .import_cost_profile(snapshot, expected, policy, now_unix_s);
        if outcome.applied_entries() > 0 {
            self.checkpoint_selections.borrow_mut().take();
        }
        outcome
    }

    /// Atomically persist the scheduler's learned step curves to `path`.
    #[cfg(test)]
    pub(crate) fn save_cost_profile_atomic(
        &self,
        path: &Path,
        fingerprint: CostCurveFingerprint,
        now_unix_s: u64,
    ) -> Result<CostCurveSaveSummary> {
        self.costs
            .save_cost_profile_atomic(path, fingerprint, now_unix_s)
    }

    /// Fail-open load of persisted step curves from `path` into the active catalog.
    pub(crate) fn load_cost_profile_fail_open(
        &mut self,
        path: &Path,
        expected: &CostCurveFingerprint,
        policy: &CostCurveCachePolicy,
        now_unix_s: u64,
    ) -> CostCurveLoadOutcome {
        let snapshot = match CostCurveSnapshot::read_fail_open(path) {
            Ok(s) => s,
            Err(reason) => return CostCurveLoadOutcome::Skipped(reason),
        };
        self.import_cost_profile(&snapshot, expected, policy, now_unix_s)
    }

    #[cfg(test)]
    pub(crate) fn has_cost_curve(&self, kind: GraphKind, nanos: u64) -> bool {
        self.costs
            .entries
            .iter()
            .any(|(key, est)| key.kind == kind && est.nanos == nanos)
    }

    #[cfg(test)]
    pub(crate) fn measured_and_stale_cost_counts(&self) -> (usize, usize) {
        let measured = self
            .costs
            .entries
            .iter()
            .filter(|(_, est)| est.nanos > 0)
            .count();
        let stale = self.costs.stale_keys().count();
        (measured, stale)
    }
}

#[cfg(feature = "server")]
impl super::super::SchedulerCatalog {
    /// Export learned hardware step curves from a standby dual-catalog family
    /// (Wide or Narrow DP-EP).
    pub(crate) fn export_cost_profile(
        &self,
        fingerprint: CostCurveFingerprint,
        now_unix_s: u64,
    ) -> CostCurveSnapshot {
        self.costs.export_cost_profile(fingerprint, now_unix_s)
    }

    #[cfg(test)]
    pub(crate) fn has_cost_curve(&self, kind: GraphKind, nanos: u64) -> bool {
        self.costs
            .entries
            .iter()
            .any(|(key, est)| key.kind == kind && est.nanos == nanos)
    }

    #[cfg(test)]
    pub(crate) fn measured_and_stale_cost_counts(&self) -> (usize, usize) {
        let measured = self
            .costs
            .entries
            .iter()
            .filter(|(_, est)| est.nanos > 0)
            .count();
        let stale = self.costs.stale_keys().count();
        (measured, stale)
    }

    /// Atomically persist a standby dual-catalog family's learned step curves.
    #[cfg(test)]
    pub(crate) fn save_cost_profile_atomic(
        &self,
        path: &Path,
        fingerprint: CostCurveFingerprint,
        now_unix_s: u64,
    ) -> Result<CostCurveSaveSummary> {
        self.costs
            .save_cost_profile_atomic(path, fingerprint, now_unix_s)
    }

    /// Fail-open load into a standby dual-catalog family (`"wide"` / `"narrow"`).
    #[cfg(test)]
    pub(crate) fn load_cost_profile_fail_open(
        &mut self,
        path: &Path,
        expected: &CostCurveFingerprint,
        policy: &CostCurveCachePolicy,
        now_unix_s: u64,
    ) -> CostCurveLoadOutcome {
        self.costs
            .load_cost_profile_fail_open(path, expected, policy, now_unix_s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{ExecutionTiming, GraphDescriptor, SamplingMode};
    use crate::scheduler::{RequestHandle, ScheduledLane, ScheduledStep};

    fn make_graph(
        name: &str,
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        drafts: usize,
        packed: usize,
        prefill: usize,
    ) -> GraphDescriptor {
        GraphDescriptor {
            name: name.into(),
            kind,
            sampling_mode: SamplingMode::General,
            confidence_width: drafts,
            draft_tokens: drafts,
            handle: 1,
            batch_capacity: batch,
            token_capacity: tokens,
            packed_token_capacity: packed,
            prefill_capacity: prefill,
            estimated_duration_ns: 0,
            input_bindings: vec![],
            tuned_bindings: vec![],
        }
    }

    fn make_step(
        kind: GraphKind,
        batch: usize,
        tokens: usize,
        drafts: usize,
        packed: usize,
        work: usize,
        start_position: u64,
    ) -> ScheduledStep {
        ScheduledStep {
            draft_tokens: drafts,
            kind,
            batch_capacity: batch,
            token_capacity: tokens,
            packed_token_capacity: packed,
            mixed: None,
            lanes: if work > 0 {
                vec![ScheduledLane {
                    request: RequestHandle {
                        slot: 0,
                        generation: 1,
                    },
                    start_position,
                    tokens: work,
                }]
            } else {
                vec![]
            },
            requires_feedback: false,
        }
    }

    fn timing(ns: u64) -> ExecutionTiming {
        let mut gpu_ns = [None; 16];
        gpu_ns[0] = Some(ns);
        ExecutionTiming {
            gpu_ns,
            wall_ns: ns,
            queued: false,
            readiness: None,
        }
    }

    fn temp_cache_dir(tag: &str) -> PathBuf {
        let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "helios-cost-cache-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn full_catalog_graphs() -> Vec<GraphDescriptor> {
        vec![
            make_graph("init_b1", GraphKind::Init, 1, 1, 0, 0, 0),
            make_graph("restore_b1", GraphKind::Restore, 1, 1, 0, 0, 0),
            make_graph("snap_b1", GraphKind::Snapshot, 1, 1, 0, 0, 0),
            make_graph("decode_b1", GraphKind::Decode, 1, 1, 0, 0, 0),
            make_graph("decode_b64", GraphKind::Decode, 64, 1, 0, 0, 0),
            make_graph("spec_b64w8p256", GraphKind::Speculative, 64, 8, 7, 256, 0),
            make_graph("spec_b64w8p512", GraphKind::Speculative, 64, 8, 7, 512, 0),
            make_graph("prefill_512", GraphKind::Prefill, 1, 512, 0, 0, 0),
            make_graph("prefill_2048", GraphKind::Prefill, 1, 2048, 0, 0, 0),
            make_graph("prefill_4096", GraphKind::Prefill, 1, 4096, 0, 0, 0),
            make_graph("term_2048", GraphKind::TerminalPrefill, 1, 2048, 0, 0, 0),
            make_graph(
                "packed_tpref_b8p2048",
                GraphKind::TerminalPrefill,
                8,
                256,
                0,
                2048,
                0,
            ),
            make_graph("mixed_b4p512", GraphKind::Mixed, 4, 1, 0, 0, 512),
        ]
    }

    #[test]
    fn round_trip_preserves_bit_exact_prefill_slopes_packed_rounds_and_outlier_window() {
        let dir = temp_cache_dir("roundtrip");
        let fp = CostCurveFingerprint::new(
            "0fea3589deadbeef",
            4,
            "NVIDIA RTX PRO 6000 Blackwell",
            242, // quantizes to 240 W
            "wide",
        );
        assert_eq!(fp.power_cap_bucket_w, 240);
        assert_eq!(
            CostCurveFingerprint::new(
                "0fea3589deadbeef",
                4,
                "NVIDIA RTX PRO 6000 Blackwell",
                238,
                "wide",
            ),
            fp
        );

        let graphs = full_catalog_graphs();
        let mut src = ActionCosts::prepared(&graphs, 16).unwrap();
        let ttl = 30_000_000_000u64;
        src.advance_to(1_000_000_000, ttl);

        // Populate Snapshot (5 steady samples for outlier rejection), Decode, Speculative,
        // Packed TerminalPrefill, and multi-stratum Prefill (shallow + deep context + partial fill).
        let snap = make_step(GraphKind::Snapshot, 1, 1, 0, 0, 0, 0);
        for _ in 0..5 {
            src.observe(&snap, timing(620_000));
        }
        src.observe(
            &make_step(GraphKind::Decode, 1, 1, 0, 0, 0, 0),
            timing(14_000_000),
        );
        src.observe(
            &make_step(GraphKind::Decode, 64, 1, 0, 0, 0, 0),
            timing(78_000_000),
        );
        src.observe(
            &make_step(GraphKind::Speculative, 64, 8, 7, 256, 0, 0),
            timing(114_000_000),
        );
        src.observe(
            &make_step(GraphKind::Speculative, 64, 8, 7, 512, 0, 0),
            timing(184_000_000),
        );
        src.observe(
            &make_step(GraphKind::TerminalPrefill, 8, 256, 0, 2048, 0, 0),
            timing(138_000_000),
        );
        // 4096 prefill curve across partial fill + shallow + deep context (learns theta_2 slope).
        src.observe(
            &make_step(GraphKind::Prefill, 1, 4096, 0, 0, 512, 0),
            timing(35_000_000),
        );
        src.observe(
            &make_step(GraphKind::Prefill, 1, 4096, 0, 0, 4096, 0),
            timing(215_000_000),
        );
        src.observe(
            &make_step(GraphKind::Prefill, 1, 4096, 0, 0, 4096, 32_768),
            timing(340_000_000),
        );
        // 512 prefill observed only at shallow context -> borrows theta_2 slope from 4096!
        src.observe(
            &make_step(GraphKind::Prefill, 1, 512, 0, 0, 512, 0),
            timing(34_000_000),
        );
        src.observe(
            &make_step(GraphKind::TerminalPrefill, 1, 2048, 0, 0, 2048, 0),
            timing(122_000_000),
        );
        // Mixed graph (decode batch=4 + prefill=512) with zero-fill and deep-context samples.
        let mut mixed_zero = make_step(GraphKind::Mixed, 4, 1, 0, 0, 0, 0);
        mixed_zero.mixed = Some(crate::scheduler::MixedStep {
            prefill_capacity: 512,
            prefill_row: None,
            speculative: false,
        });
        src.observe(&mixed_zero, timing(18_000_000));
        let mut mixed_shallow = make_step(GraphKind::Mixed, 4, 1, 0, 0, 512, 0);
        mixed_shallow.mixed = Some(crate::scheduler::MixedStep {
            prefill_capacity: 512,
            prefill_row: Some(0),
            speculative: false,
        });
        src.observe(&mixed_shallow, timing(56_000_000));
        let mut mixed_deep = make_step(GraphKind::Mixed, 4, 1, 0, 0, 512, 32_768);
        mixed_deep.mixed = Some(crate::scheduler::MixedStep {
            prefill_capacity: 512,
            prefill_row: Some(0),
            speculative: false,
        });
        src.observe(&mixed_deep, timing(74_000_000));

        let cache_path = fp.default_cache_path(&dir);
        let save = src
            .save_cost_profile_atomic(&cache_path, fp.clone(), 1_797_000_000)
            .expect("atomic save succeeds");
        assert_eq!(save.entries_written, 10);
        assert!(save.bytes_written > 0);
        // Verify atomic save left no `.tmp` sibling files behind.
        let entries_in_dir: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries_in_dir.len(), 1);
        assert!(!entries_in_dir[0].ends_with(".tmp"));

        // Boot a brand-new cold ActionCosts and restore from disk.
        let mut dst = ActionCosts::prepared(&graphs, 16).unwrap();
        dst.advance_to(2_000_000_000, ttl);
        assert_eq!(dst.measured_duration(GraphKind::Snapshot, 1), None);
        assert!(!dst.has_measured_decode());

        let outcome = dst.load_cost_profile_fail_open(
            &cache_path,
            &fp,
            &CostCurveCachePolicy::default(),
            1_797_000_600,
        );
        assert_eq!(
            outcome,
            CostCurveLoadOutcome::Applied {
                applied_entries: 10,
                skipped_existing_entries: 0,
                skipped_unmatched_entries: 0,
            }
        );

        // Exact parity across scalar graphs, packed rounds, decode floor, and PrefillPredictor!
        assert_eq!(
            dst.measured_duration(GraphKind::Snapshot, 1),
            src.measured_duration(GraphKind::Snapshot, 1)
        );
        assert_eq!(dst.duration(GraphKind::Decode, 1, 1), Some(14_000_000));
        assert_eq!(dst.duration(GraphKind::Decode, 64, 1), Some(78_000_000));
        assert_eq!(
            dst.packed_round_duration(64, 8),
            src.packed_round_duration(64, 8)
        );
        assert_eq!(dst.min_decode_floor_ns, src.min_decode_floor_ns);
        assert!(dst.has_measured_decode());
        assert!(dst.has_measured_prefill_peer(GraphKind::Prefill));
        assert_eq!(
            dst.packed_prefill_duration(GraphKind::TerminalPrefill, 8, 256, 2048),
            Some(138_000_000)
        );

        // Bit-identical PrefillPredictor on both directly measured 4096 and slope-borrowing 512!
        let src_p4k = src.prefill_predictor(GraphKind::Prefill, 4096).unwrap();
        let dst_p4k = dst.prefill_predictor(GraphKind::Prefill, 4096).unwrap();
        assert!(src_p4k.bit_eq(dst_p4k));
        assert_eq!(
            dst.mixed_duration(4, 1, 512, 0, 0),
            src.mixed_duration(4, 1, 512, 0, 0)
        );
        for ctx in [0u64, 16_384, 32_768, 65_536] {
            assert_eq!(
                dst.prefill_duration(GraphKind::Prefill, 4096, 4096, ctx),
                src.prefill_duration(GraphKind::Prefill, 4096, 4096, ctx)
            );
            assert_eq!(
                dst.prefill_duration(GraphKind::Prefill, 512, 512, ctx),
                src.prefill_duration(GraphKind::Prefill, 512, 512, ctx)
            );
            assert_eq!(
                dst.mixed_duration(4, 1, 512, 512, ctx),
                src.mixed_duration(4, 1, 512, 512, ctx)
            );
        }
        // Restored 5-sample Snapshot ReplayTimes window must reject a single post-restart outlier!
        dst.observe(&snap, timing(25_000_000));
        assert_eq!(dst.measured_duration(GraphKind::Snapshot, 1), Some(620_000));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fail_open_rejects_corruption_version_fingerprint_mismatch_and_ttl_expiry() {
        let dir = temp_cache_dir("safety");
        let fp = CostCurveFingerprint::new("pkg-abc", 4, "sm_120", 240, "wide");
        let graphs = full_catalog_graphs();
        let mut src = ActionCosts::prepared(&graphs, 16).unwrap();
        src.observe(
            &make_step(GraphKind::Snapshot, 1, 1, 0, 0, 0, 0),
            timing(500_000),
        );
        src.observe(
            &make_step(GraphKind::Decode, 1, 1, 0, 0, 0, 0),
            timing(12_000_000),
        );

        let cache_path = fp.default_cache_path(&dir);
        src.save_cost_profile_atomic(&cache_path, fp.clone(), 1_000_000)
            .unwrap();

        let policy = CostCurveCachePolicy {
            ttl_s: 3_600,
            max_future_skew_s: 60,
            ..Default::default()
        };

        // 1. Missing file -> fail-open Missing, zero mutations.
        let mut dst = ActionCosts::prepared(&graphs, 16).unwrap();
        assert_eq!(
            dst.load_cost_profile_fail_open(&dir.join("absent.cache"), &fp, &policy, 1_000_100),
            CostCurveLoadOutcome::Skipped(CostCurveSkipReason::Missing)
        );
        assert_eq!(dst.measured_duration(GraphKind::Snapshot, 1), None);

        // 2. Expired TTL -> Skipped(Expired).
        assert_eq!(
            dst.load_cost_profile_fail_open(&cache_path, &fp, &policy, 1_000_000 + 3_601),
            CostCurveLoadOutcome::Skipped(CostCurveSkipReason::Expired)
        );
        assert_eq!(dst.measured_duration(GraphKind::Snapshot, 1), None);

        // 3. Future timestamp beyond clock-skew tolerance -> Skipped(FutureTimestamp).
        assert_eq!(
            dst.load_cost_profile_fail_open(&cache_path, &fp, &policy, 1_000_000 - 120),
            CostCurveLoadOutcome::Skipped(CostCurveSkipReason::FutureTimestamp)
        );

        // 4. Every fingerprint dimension mismatch (package, world_size, arch, power_cap, catalog_tag).
        for bad_fp in [
            CostCurveFingerprint::new("pkg-other", 4, "sm_120", 240, "wide"),
            CostCurveFingerprint::new("pkg-abc", 8, "sm_120", 240, "wide"),
            CostCurveFingerprint::new("pkg-abc", 4, "sm_90", 240, "wide"),
            CostCurveFingerprint::new("pkg-abc", 4, "sm_120", 450, "wide"),
            CostCurveFingerprint::new("pkg-abc", 4, "sm_120", 240, "narrow"),
        ] {
            assert_eq!(
                dst.load_cost_profile_fail_open(&cache_path, &bad_fp, &policy, 1_000_100),
                CostCurveLoadOutcome::Skipped(CostCurveSkipReason::FingerprintMismatch)
            );
        }
        assert_eq!(dst.measured_duration(GraphKind::Snapshot, 1), None);

        // 5. Single-byte payload bitflip -> Skipped(ChecksumMismatch).
        let raw = fs::read_to_string(&cache_path).unwrap();
        let tampered_path = dir.join("tampered.cache");
        let tampered = raw.replacen("500000", "500001", 1);
        assert_ne!(tampered, raw);
        fs::write(&tampered_path, &tampered).unwrap();
        assert_eq!(
            dst.load_cost_profile_fail_open(&tampered_path, &fp, &policy, 1_000_100),
            CostCurveLoadOutcome::Skipped(CostCurveSkipReason::ChecksumMismatch)
        );

        // 6. Truncated file -> Skipped(ChecksumMismatch | Corrupt).
        let trunc_path = dir.join("truncated.cache");
        fs::write(&trunc_path, &raw[..raw.len() / 2]).unwrap();
        assert!(matches!(
            dst.load_cost_profile_fail_open(&trunc_path, &fp, &policy, 1_000_100),
            CostCurveLoadOutcome::Skipped(
                CostCurveSkipReason::ChecksumMismatch | CostCurveSkipReason::Corrupt
            )
        ));

        // 7. Unsupported future schema version -> Skipped(UnsupportedVersion).
        let ver_path = dir.join("future-ver.cache");
        fs::write(
            &ver_path,
            raw.replacen(COST_CACHE_MAGIC_V1, "HELIOS_COST_CACHE_V99", 1),
        )
        .unwrap();
        assert_eq!(
            dst.load_cost_profile_fail_open(&ver_path, &fp, &policy, 1_000_100),
            CostCurveLoadOutcome::Skipped(CostCurveSkipReason::UnsupportedVersion)
        );

        // 8. Partial catalog evolution + non-clobbering live measurement + StaleRefresh mode.
        let smaller_graphs = vec![
            make_graph("snap_b1", GraphKind::Snapshot, 1, 1, 0, 0, 0),
            make_graph("decode_b1", GraphKind::Decode, 1, 1, 0, 0, 0),
            make_graph("prefill_8192", GraphKind::Prefill, 1, 8192, 0, 0, 0),
        ];
        let mut partial = ActionCosts::prepared(&smaller_graphs, 16).unwrap();
        let ttl_ns = 30_000_000_000u64;
        partial.advance_to(ttl_ns * 2, ttl_ns);
        // Live boot already measured Decode at 9ms -> must NOT be clobbered by cached 12ms.
        partial.observe(
            &make_step(GraphKind::Decode, 1, 1, 0, 0, 0, 0),
            timing(9_000_000),
        );
        let stale_policy = CostCurveCachePolicy {
            freshness: CostCurveRestoreFreshness::StaleRefresh,
            overwrite_existing: false,
            ..policy
        };
        let outcome =
            partial.load_cost_profile_fail_open(&cache_path, &fp, &stale_policy, 1_000_100);
        assert_eq!(
            outcome,
            CostCurveLoadOutcome::Applied {
                applied_entries: 1,          // Snapshot loaded
                skipped_existing_entries: 1, // Decode preserved
                skipped_unmatched_entries: 0,
            }
        );
        assert_eq!(partial.duration(GraphKind::Decode, 1, 1), Some(9_000_000));
        assert_eq!(
            partial.measured_duration(GraphKind::Snapshot, 1),
            Some(500_000)
        );
        assert_eq!(
            partial.prefill_duration(GraphKind::Prefill, 8192, 8192, 0),
            Some(0)
        );
        // Under StaleRefresh, restored Snapshot is immediately usable AND queued in stale_keys().
        let snap_key = Key {
            drafts: 0,
            kind: GraphKind::Snapshot,
            batch: 1,
            tokens: 1,
            prefill: 0,
            packed: 0,
        };
        assert!(!partial.is_fresh(snap_key));
        assert!(partial.stale_keys().any(|k| k == snap_key));
        // First live GPU sample cleanly replaces the StaleRefresh seed.
        partial.observe(
            &make_step(GraphKind::Snapshot, 1, 1, 0, 0, 0, 0),
            timing(710_000),
        );
        assert_eq!(
            partial.measured_duration(GraphKind::Snapshot, 1),
            Some(710_000)
        );
        assert!(partial.is_fresh(snap_key));

        let _ = fs::remove_dir_all(&dir);
    }

    fn drive_prefill_to_decode(
        scheduler: &mut super::super::super::RequestScheduler,
        handle: RequestHandle,
        fence: &mut u64,
        dur_ns: u64,
    ) -> usize {
        let mut steps = 0usize;
        while scheduler.request(handle).unwrap().phase != crate::scheduler::RequestPhase::Decode {
            let step = scheduler.plan().unwrap();
            let f = crate::scheduler::Fence(*fence);
            scheduler.commit(&step, f).unwrap();
            let mut records = vec![
                crate::execution::CompletionRecord::default();
                scheduler.limits.request_capacity()
            ];
            let mut produced_output = false;
            for (row, lane) in step.lanes.iter().enumerate() {
                let r = scheduler.request(lane.request).unwrap();
                let lane_kind = step.lane_kind(row);
                let end = lane.start_position + lane.tokens as u64;
                let emitted = match lane_kind {
                    GraphKind::Prefill | GraphKind::TerminalPrefill => {
                        usize::from(end == r.prompt_tokens as u64)
                    }
                    GraphKind::Decode | GraphKind::Resume => 1,
                    _ => 0,
                };
                if emitted > 0 {
                    produced_output = true;
                }
                let consumed = if matches!(
                    lane_kind,
                    GraphKind::Init | GraphKind::Restore | GraphKind::Snapshot | GraphKind::Vision
                ) {
                    r.consumed_tokens
                } else {
                    end
                };
                let generated = r.generated_tokens + emitted as u32;
                records[lane.request.slot as usize] = crate::execution::CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: f.0 as i64,
                    consumed_tokens: consumed as i64,
                    generated_tokens: generated as i64,
                    token_id: if emitted > 0 { 42 } else { -1 },
                    status: if emitted > 0 && generated == r.max_new_tokens {
                        2
                    } else {
                        1
                    },
                    ..Default::default()
                };
            }
            let mut exec_timing = ExecutionTiming::default();
            exec_timing.gpu_ns[0] = Some(dur_ns);
            scheduler.complete(f, &records, exec_timing).unwrap();
            if produced_output {
                for lane in &step.lanes {
                    let _ = scheduler.published_output(lane.request, f);
                }
            }
            *fence += 1;
            steps += 1;
            assert!(steps < 128, "prefill loop exceeded 128 steps");
        }
        steps
    }

    #[test]
    fn request_scheduler_warm_restart_eliminates_wave1_unmeasured_snapshot_and_prefill_skip() {
        let dir = temp_cache_dir("wave1-restart");
        let fp = CostCurveFingerprint::new("c1024-0fea3589", 4, "sm_120", 240, "wide");
        let cache_path = fp.default_cache_path(&dir);

        let setup_scheduler = || {
            let mut s = super::super::super::RequestScheduler::new(
                [9; 32],
                crate::scheduler::SchedulerLimits {
                    request_slots: 8,
                    max_active: 8,
                    max_sequence_tokens: 65_536,
                    prefill_chunk_size: 4096,
                    pages: 4096,
                    snapshots: 64,
                },
                crate::scheduler::SchedulerCapabilities {
                    completion_token_capacity: 16,
                    vocabulary: 248_320,
                    page_tokens: 128,
                    vision: crate::model::VisionCapabilities {
                        feature_slots: 4,
                        features_per_request: 16_384,
                        max_images: 4,
                        patches_per_feature: 4,
                        patch_capacities: vec![256, 1024, 4096, 16_384],
                    },
                    draft_pages_per_request: 1,
                    completion_inputs: vec![],
                    speculative_allocations: vec![],
                    packed_prefill_query_limits: vec![],
                    state_rows_per_request: None,
                    core_parameters: vec![],
                },
            )
            .unwrap();
            s.prefill_graphs(&[128, 256, 512, 1024, 2048, 4096])
                .unwrap();
            let mut graphs = super::super::super::tests::duration_graphs(8);
            for g in &mut graphs {
                g.estimated_duration_ns = 0;
            }
            s.measured_graph_durations(&graphs).unwrap();
            s
        };

        // Session 1: observe real GPU step curves (including deep-context slope) and persist.
        let mut session1 = setup_scheduler();
        session1.advance_to(1_000_000_000).unwrap();
        let observe_step = |s: &mut super::super::super::RequestScheduler,
                            kind: GraphKind,
                            tokens: usize,
                            work: usize,
                            start_pos: u64,
                            ns: u64| {
            let step = make_step(kind, 1, tokens, 0, 0, work, start_pos);
            s.costs.observe(&step, timing(ns));
        };
        observe_step(&mut session1, GraphKind::Snapshot, 1, 0, 0, 650_000);
        observe_step(&mut session1, GraphKind::Decode, 1, 0, 0, 14_000_000);
        observe_step(&mut session1, GraphKind::Prefill, 512, 512, 0, 32_000_000);
        observe_step(&mut session1, GraphKind::Prefill, 1024, 1024, 0, 60_000_000);
        observe_step(
            &mut session1,
            GraphKind::Prefill,
            2048,
            2048,
            0,
            118_000_000,
        );
        observe_step(
            &mut session1,
            GraphKind::Prefill,
            4096,
            4096,
            0,
            215_000_000,
        );
        observe_step(
            &mut session1,
            GraphKind::Prefill,
            4096,
            4096,
            32_768,
            340_000_000,
        );
        let saved = session1
            .save_cost_profile_atomic(&cache_path, fp.clone(), 1_797_000_000)
            .expect("session1 save");
        assert_eq!(saved.entries_written, 6);

        // Realistic agent prompt: 17,792-token shared system+tools head + per-user tail
        // (`c118153` / `c119054`).
        let shared_head: Vec<u32> = (100..100 + 17_792u32).collect();
        let make_agent_spec = |user_salt: u32| {
            let mut prompt = shared_head.clone();
            prompt.extend((0..640u32).map(|i| 500_000 + user_salt * 10_000 + i));
            let mut sp = super::super::super::tests::spec(prompt.len(), 3);
            sp.prompt = prompt;
            sp.message_boundaries = vec![17_792, 18_304];
            sp
        };

        // Control (cold restart WITHOUT cost-curve cache): Wave 1 has unmeasured Snapshot/Prefill,
        // so `checkpoint_cut` skips the 17,792 shared-prefix Message checkpoint (`Some(18_304)`).
        // As a result, when 4 Wave-1 siblings arrive right after the pioneer finishes prefill,
        // none of them reuse the 17,792-token shared prefix!
        let mut cold_restart = setup_scheduler();
        let cold_h = cold_restart.admit(make_agent_spec(0)).unwrap();
        let cold_first_cut = cold_restart.checkpoint_cut(cold_restart.request(cold_h).unwrap());
        assert_eq!(
            cold_first_cut,
            Some(18_304),
            "cold boot without cache skips Wave-1 shared 17,792 Message cut"
        );
        let mut cold_fence = 1u64;
        drive_prefill_to_decode(&mut cold_restart, cold_h, &mut cold_fence, 200_000_000);
        let mut cold_sibling_reused = 0u64;
        for u in 1..=4u32 {
            let sh = cold_restart.admit(make_agent_spec(u)).unwrap();
            cold_sibling_reused += cold_restart.request(sh).unwrap().admission_reused_tokens;
            cold_restart.cancel(sh).unwrap();
        }
        assert_eq!(
            cold_sibling_reused, 0,
            "cold boot without Wave-1 shared-prefix cut yields 0 reused tokens for Wave-1 siblings"
        );

        // Treatment (warm restart WITH persisted cost-curve cache): Wave 1 immediately prices
        // Snapshot + Prefill curves, retains the 17,792 shared-prefix Message cut, captures the
        // checkpoint during pioneer prefill, and gives 100% shared-prefix hit (4 * 17,792 = 71,168
        // tokens reused) to all 4 Wave-1 siblings!
        let mut warm_restart = setup_scheduler();
        let load = warm_restart.load_cost_profile_fail_open(
            &cache_path,
            &fp,
            &CostCurveCachePolicy::default(),
            1_797_000_120,
        );
        assert_eq!(load.applied_entries(), 6);
        let warm_h = warm_restart.admit(make_agent_spec(0)).unwrap();
        let warm_first_cut = warm_restart.checkpoint_cut(warm_restart.request(warm_h).unwrap());
        assert_eq!(
            warm_first_cut,
            Some(17_792),
            "warm restart must immediately retain Wave-1 shared 17,792 Message checkpoint"
        );
        let mut warm_fence = 1u64;
        drive_prefill_to_decode(&mut warm_restart, warm_h, &mut warm_fence, 200_000_000);
        let mut warm_sibling_reused = 0u64;
        for u in 1..=4u32 {
            let sh = warm_restart.admit(make_agent_spec(u)).unwrap();
            let reused = warm_restart.request(sh).unwrap().admission_reused_tokens;
            assert_eq!(
                reused, 17_792,
                "warm restart sibling {u} must reuse full 17,792 shared-prefix checkpoint"
            );
            warm_sibling_reused += reused;
            warm_restart.cancel(sh).unwrap();
        }
        assert_eq!(warm_sibling_reused, 4 * 17_792);

        // Deep-context scaling is also immediately live on Wave 1 (no flat-slope blind spot).
        let shallow_4k = warm_restart
            .costs
            .prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
            .unwrap();
        let deep_4k = warm_restart
            .costs
            .prefill_duration(GraphKind::Prefill, 4096, 4096, 32_768)
            .unwrap();
        assert!(deep_4k > shallow_4k + 100_000_000);

        // StaleRefresh (production boot policy) preserves the same Wave-1 17,792 checkpoint cut,
        // 100% sibling reuse, and deep-context scaling while queuing restored curves for live
        // re-verification and refusing to re-export unverified curves with a fresh timestamp.
        let mut stale_restart = setup_scheduler();
        let stale_policy = CostCurveCachePolicy {
            freshness: CostCurveRestoreFreshness::StaleRefresh,
            ..Default::default()
        };
        let stale_load = stale_restart.load_cost_profile_fail_open(
            &cache_path,
            &fp,
            &stale_policy,
            1_797_000_180,
        );
        assert_eq!(stale_load.applied_entries(), 6);
        assert!(
            stale_restart
                .export_cost_profile(fp.clone(), 1_797_000_200)
                .entries
                .is_empty(),
            "un-reverified StaleRefresh entries must not be exported before live observation"
        );
        let stale_h = stale_restart.admit(make_agent_spec(10)).unwrap();
        assert_eq!(
            stale_restart.checkpoint_cut(stale_restart.request(stale_h).unwrap()),
            Some(17_792),
            "StaleRefresh boot must still retain Wave-1 shared 17,792 Message checkpoint"
        );
        let stale_shallow_4k = stale_restart
            .costs
            .prefill_duration(GraphKind::Prefill, 4096, 4096, 0)
            .unwrap();
        let stale_deep_4k = stale_restart
            .costs
            .prefill_duration(GraphKind::Prefill, 4096, 4096, 32_768)
            .unwrap();
        assert!(stale_deep_4k > stale_shallow_4k + 100_000_000);
        let mut stale_fence = 1u64;
        drive_prefill_to_decode(&mut stale_restart, stale_h, &mut stale_fence, 200_000_000);
        for u in 11..=14u32 {
            let sh = stale_restart.admit(make_agent_spec(u)).unwrap();
            assert_eq!(
                stale_restart.request(sh).unwrap().admission_reused_tokens,
                17_792
            );
            stale_restart.cancel(sh).unwrap();
        }
        assert!(
            !stale_restart
                .export_cost_profile(fp.clone(), 1_797_000_240)
                .entries
                .is_empty(),
            "live Wave-1 observations must clear StaleRefresh so verified curves export cleanly"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "server")]
    #[test]
    fn scheduler_catalog_isolates_wide_and_narrow_persisted_cost_profiles() {
        let dir = temp_cache_dir("dual-catalog");
        let wide_fp = CostCurveFingerprint::new("c1024-0fea3589", 4, "sm_120", 240, "wide");
        let narrow_fp = CostCurveFingerprint::new("c1024-0fea3589", 4, "sm_120", 240, "narrow");
        let wide_path = wide_fp.default_cache_path(&dir);
        let narrow_path = narrow_fp.default_cache_path(&dir);
        assert_ne!(
            wide_path, narrow_path,
            "wide and narrow dual-catalog files must never collide"
        );

        let make_unmeasured_sched = || {
            let mut s = super::super::super::tests::scheduler(4, 128, 16);
            let mut graphs = super::super::super::tests::duration_graphs(4);
            for g in &mut graphs {
                g.estimated_duration_ns = 0;
            }
            s.measured_graph_durations(&graphs).unwrap();
            s
        };

        let mut wide_sched = make_unmeasured_sched();
        wide_sched.advance_to(1_000_000_000).unwrap();
        wide_sched.costs.observe(
            &make_step(GraphKind::Decode, 4, 1, 0, 0, 0, 0),
            timing(22_000_000),
        );
        let mut narrow_sched = make_unmeasured_sched();
        narrow_sched.advance_to(1_000_000_000).unwrap();
        narrow_sched.costs.observe(
            &make_step(GraphKind::Decode, 4, 1, 0, 0, 0, 0),
            timing(11_000_000),
        );

        let wide_cat = wide_sched.into_catalog();
        let narrow_cat = narrow_sched.into_catalog();
        let wide_saved = wide_cat
            .save_cost_profile_atomic(&wide_path, wide_fp.clone(), 1_797_000_000)
            .unwrap();
        let narrow_saved = narrow_cat
            .save_cost_profile_atomic(&narrow_path, narrow_fp.clone(), 1_797_000_000)
            .unwrap();
        assert_eq!(wide_saved.entries_written, 1);
        assert_eq!(narrow_saved.entries_written, 1);

        // Reload on a fresh restart with Wide active and Narrow as standby SchedulerCatalog.
        let mut active = make_unmeasured_sched();
        let mut standby = make_unmeasured_sched().into_catalog();
        let policy = CostCurveCachePolicy::default();

        // Cross-family load must reject cleanly without polluting standby.
        let wrong =
            standby.load_cost_profile_fail_open(&wide_path, &narrow_fp, &policy, 1_797_000_060);
        assert!(matches!(
            wrong,
            CostCurveLoadOutcome::Skipped(CostCurveSkipReason::FingerprintMismatch { .. })
        ));

        assert_eq!(
            active
                .load_cost_profile_fail_open(&wide_path, &wide_fp, &policy, 1_797_000_060)
                .applied_entries(),
            1
        );
        assert_eq!(
            standby
                .load_cost_profile_fail_open(&narrow_path, &narrow_fp, &policy, 1_797_000_060)
                .applied_entries(),
            1
        );

        assert_eq!(
            active.costs.duration(GraphKind::Decode, 4, 1),
            Some(22_000_000)
        );
        active.swap_catalog(&mut standby).unwrap();
        assert_eq!(
            active.costs.duration(GraphKind::Decode, 4, 1),
            Some(11_000_000)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn utf8_fingerprint_overwrite_oversize_unmatched_and_stale_refresh_at_zero_clock() {
        let dir = temp_cache_dir("hardening");
        // 1. Non-ASCII UTF-8 fingerprint fields plus delimiter characters round-trip losslessly.
        let utf8_fp = CostCurveFingerprint::new(
            "digest=αβγ%100",
            4,
            "NVIDIA RTX™ 6000 — résumé 日本語",
            240,
            "wide/λ=1",
        );
        let graphs = full_catalog_graphs();
        let mut src = ActionCosts::prepared(&graphs, 16).unwrap();
        src.observe(
            &make_step(GraphKind::Snapshot, 1, 1, 0, 0, 0, 0),
            timing(610_000),
        );
        src.observe(
            &make_step(GraphKind::Decode, 64, 1, 0, 0, 0, 0),
            timing(78_000_000),
        );
        let cache_path = utf8_fp.default_cache_path(&dir);
        let first_save = src
            .save_cost_profile_atomic(&cache_path, utf8_fp.clone(), 1_797_000_000)
            .expect("initial UTF-8 save succeeds");
        assert_eq!(first_save.entries_written, 2);

        // 2. Repeated save onto an existing destination replaces cleanly.
        src.observe(
            &make_step(GraphKind::Decode, 1, 1, 0, 0, 0, 0),
            timing(14_000_000),
        );
        let second_save = src
            .save_cost_profile_atomic(&cache_path, utf8_fp.clone(), 1_797_000_010)
            .expect("overwrite save onto existing destination succeeds");
        assert_eq!(second_save.entries_written, 3);

        // 3. StaleRefresh loaded at now_ns == 0 (before first advance_to) marks entries stale
        //    and queues them in stale_keys(), while still providing immediate durations and
        //    clearing staleness on the first live observation.
        let mut zero_clock = ActionCosts::prepared(&graphs, 16).unwrap();
        let stale_policy = CostCurveCachePolicy {
            freshness: CostCurveRestoreFreshness::StaleRefresh,
            ..Default::default()
        };
        let loaded = zero_clock.load_cost_profile_fail_open(
            &cache_path,
            &utf8_fp,
            &stale_policy,
            1_797_000_020,
        );
        assert_eq!(
            loaded,
            CostCurveLoadOutcome::Applied {
                applied_entries: 3,
                skipped_existing_entries: 0,
                skipped_unmatched_entries: 0,
            }
        );
        let snap_key = Key {
            drafts: 0,
            kind: GraphKind::Snapshot,
            batch: 1,
            tokens: 1,
            prefill: 0,
            packed: 0,
        };
        assert_eq!(
            zero_clock.measured_duration(GraphKind::Snapshot, 1),
            Some(610_000)
        );
        assert!(
            !zero_clock.is_fresh(snap_key),
            "StaleRefresh at now_ns == 0 must report is_fresh == false"
        );
        assert!(
            zero_clock.stale_keys().any(|k| k == snap_key),
            "StaleRefresh at now_ns == 0 must enqueue restored key in stale_keys()"
        );
        zero_clock.observe(
            &make_step(GraphKind::Snapshot, 1, 1, 0, 0, 0, 0),
            timing(690_000),
        );
        assert!(
            zero_clock.is_fresh(snap_key),
            "first live observation must clear StaleRefresh flag"
        );
        assert_eq!(
            zero_clock.measured_duration(GraphKind::Snapshot, 1),
            Some(690_000)
        );

        // 4. Partial catalog with unmatched cached keys records skipped_unmatched_entries > 0,
        //    and a fully disjoint catalog returns Skipped(NoMatchingEntries).
        let partial_graphs = vec![make_graph("snap_b1", GraphKind::Snapshot, 1, 1, 0, 0, 0)];
        let mut partial = ActionCosts::prepared(&partial_graphs, 16).unwrap();
        assert_eq!(
            partial.load_cost_profile_fail_open(
                &cache_path,
                &utf8_fp,
                &CostCurveCachePolicy::default(),
                1_797_000_020,
            ),
            CostCurveLoadOutcome::Applied {
                applied_entries: 1,
                skipped_existing_entries: 0,
                skipped_unmatched_entries: 2,
            }
        );
        let disjoint_graphs = vec![make_graph(
            "decode_b128",
            GraphKind::Decode,
            128,
            1,
            0,
            0,
            0,
        )];
        let mut disjoint = ActionCosts::prepared(&disjoint_graphs, 16).unwrap();
        assert_eq!(
            disjoint.load_cost_profile_fail_open(
                &cache_path,
                &utf8_fp,
                &CostCurveCachePolicy::default(),
                1_797_000_020,
            ),
            CostCurveLoadOutcome::Skipped(CostCurveSkipReason::NoMatchingEntries)
        );

        // 5. Save-time MAX_CACHE_FILE_BYTES guard refuses oversized snapshots without writing.
        let huge_fp = CostCurveFingerprint::new(
            "x".repeat(MAX_CACHE_FILE_BYTES + 16),
            4,
            "sm_120",
            240,
            "wide",
        );
        let oversize_path = dir.join("oversize.helios-cache");
        let oversize_snap = CostCurveSnapshot {
            fingerprint: huge_fp,
            saved_at_unix_s: 1_797_000_000,
            entries: Vec::new(),
        };
        assert!(oversize_snap.write_atomic(&oversize_path).is_err());
        assert!(!oversize_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stale_refresh_unverified_entries_excluded_from_export_and_resolve_cache_path_isolates_catalogs() {
        let graphs = vec![
            make_graph("snap_b1", GraphKind::Snapshot, 1, 1, 0, 0, 0),
            make_graph("dec_b1", GraphKind::Decode, 1, 1, 0, 0, 0),
        ];
        let mut learned = ActionCosts::prepared(&graphs, 16).unwrap();
        let snap_step = make_step(GraphKind::Snapshot, 1, 1, 0, 0, 0, 0);
        let dec_step = make_step(GraphKind::Decode, 1, 1, 0, 0, 0, 0);
        let dec_k = Key {
            drafts: 0,
            kind: GraphKind::Decode,
            batch: 1,
            tokens: 1,
            prefill: 0,
            packed: 0,
        };
        learned.observe(&snap_step, timing(400_000));
        learned.observe(&dec_step, timing(1_200_000));

        let fp = CostCurveFingerprint::new("pkg_stale_export", 4, "sm_120", 240, "wide");
        let snapshot = learned.export_cost_profile(fp.clone(), 1_797_000_000);
        assert_eq!(snapshot.entries.len(), 2);

        // Restore under StaleRefresh at now_ns == 0: neither curve is live-verified yet,
        // so exporting immediately must omit both entries instead of re-stamping them fresh.
        let mut restored = ActionCosts::prepared(&graphs, 16).unwrap();
        let policy = CostCurveCachePolicy {
            freshness: CostCurveRestoreFreshness::StaleRefresh,
            ..CostCurveCachePolicy::default()
        };
        let outcome = restored.import_cost_profile(&snapshot, &fp, &policy, 1_797_000_010);
        assert_eq!(outcome.applied_entries(), 2);
        let before_live = restored.export_cost_profile(fp.clone(), 1_797_000_020);
        assert!(
            before_live.entries.is_empty(),
            "un-reverified StaleRefresh entries must not be exported as fresh"
        );

        // Once dec_k is observed live, only dec_k becomes exportable while snap_k stays excluded.
        restored.observe(&dec_step, timing(1_150_000));
        let after_one = restored.export_cost_profile(fp.clone(), 1_797_000_030);
        assert_eq!(after_one.entries.len(), 1);
        assert_eq!(after_one.entries[0].key, dec_k);
        assert_eq!(after_one.entries[0].nanos, 1_150_000);

        // resolve_cache_path isolates Wide vs Narrow on both directories and explicit file paths.
        let fp_default = CostCurveFingerprint::new("pkg", 1, "sm_120", 240, "default");
        let fp_wide = CostCurveFingerprint::new("pkg", 4, "sm_120", 240, "wide");
        let fp_narrow = CostCurveFingerprint::new("pkg", 4, "sm_120", 240, "narrow");
        let dir_path = Path::new("/tmp/flare-cost-cache-dir");
        assert_eq!(
            fp_wide.resolve_cache_path(dir_path),
            fp_wide.default_cache_path(dir_path)
        );
        assert_ne!(
            fp_wide.resolve_cache_path(dir_path),
            fp_narrow.resolve_cache_path(dir_path)
        );
        let file_path = Path::new("/tmp/custom-curves.helios-cache");
        assert_eq!(fp_default.resolve_cache_path(file_path), file_path);
        assert_eq!(
            fp_wide.resolve_cache_path(file_path),
            Path::new("/tmp/custom-curves.wide.helios-cache")
        );
        assert_eq!(
            fp_narrow.resolve_cache_path(file_path),
            Path::new("/tmp/custom-curves.narrow.helios-cache")
        );
    }

    #[test]
    fn import_cost_profile_bumps_prefill_cost_gen_when_decode_floor_changes() {
        let graphs = vec![
            make_graph("snap_b1", GraphKind::Snapshot, 1, 1, 0, 0, 0),
            make_graph("dec_b1", GraphKind::Decode, 1, 1, 0, 0, 0),
            make_graph("pf_2048", GraphKind::Prefill, 1, 2048, 0, 0, 0),
        ];
        let mut src = ActionCosts::prepared(&graphs, 16).unwrap();
        let dec_step = make_step(GraphKind::Decode, 1, 1, 0, 0, 0, 0);
        src.observe(&dec_step, timing(1_200_000));

        let fp = CostCurveFingerprint::new("pkg_decode_floor_gen", 4, "sm_120", 240, "wide");
        let snapshot = src.export_cost_profile(fp.clone(), 1_797_000_000);

        // 1. Importing a Decode curve that establishes `min_decode_floor_ns` must advance
        //    `prefill_cost_gen` so cached `PrefillCatalogPlan` / `PlanningScope` entries refresh.
        let mut dst = ActionCosts::prepared(&graphs, 16).unwrap();
        let gen_before = dst.prefill_cost_gen();
        let outcome = dst.import_cost_profile(
            &snapshot,
            &fp,
            &CostCurveCachePolicy::default(),
            1_797_000_010,
        );
        assert_eq!(outcome.applied_entries(), 1);
        assert_eq!(dst.min_decode_floor_ns, Some(1_200_000));
        assert!(dst.prefill_cost_gen() > gen_before);

        // 2. If `min_decode_floor_ns` drifted prior to import (without touching a Decode entry
        //    in the incoming snapshot), the post-loop `recompute_min_decode_floor` pass must
        //    still bump `prefill_cost_gen` when the recomputed floor differs.
        let mut snap_only_src = ActionCosts::prepared(&graphs, 16).unwrap();
        let snap_step = make_step(GraphKind::Snapshot, 1, 1, 0, 0, 0, 0);
        snap_only_src.observe(&snap_step, timing(400_000));
        let snap_only = snap_only_src.export_cost_profile(fp.clone(), 1_797_000_020);

        // Simulate a stale cached floor while `dec_b1` is already measured at 1_200_000 ns.
        dst.min_decode_floor_ns = Some(9_999_999);
        let gen_before_reconcile = dst.prefill_cost_gen();
        let outcome2 = dst.import_cost_profile(
            &snap_only,
            &fp,
            &CostCurveCachePolicy::default(),
            1_797_000_030,
        );
        assert_eq!(outcome2.applied_entries(), 1);
        assert_eq!(dst.min_decode_floor_ns, Some(1_200_000));
        // Snapshot entry itself bumps once (+1), and floor reconciliation bumps again (+1).
        assert_eq!(dst.prefill_cost_gen(), gen_before_reconcile.wrapping_add(2));
    }
}
