/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Deterministic single-threaded discrete-event DP-EP engine driving Helios's live
//! `RequestScheduler`, `DpRouter`, `decide_dp_ep_wave`, `SplitDepthController`, and
//! `DpEpSplitWorldController` on CPU.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::cache::{Fence, PrefixKey};
use crate::execution::dp_ep::{
    decide_dp_ep_wave, DecodeProposal, DpEpCatalog, DpEpRankAction, DpEpRankProposal,
    DpEpSplitMidpointBid, DpEpSplitRankOutcome, DpEpSplitWorldController, DpEpWaveDecision,
    DpRouter, PrefillProposal, RankLoadGuard, SplitDecodeProposal, MAX_DP_EP_SPLIT_RUNGS,
    WIDE_DOWNSHIFT_COOLDOWN_WAVES, WIDE_DOWNSHIFT_HYSTERESIS_WAVES,
};
use crate::execution::{
    CollectiveClass, CompletionRecord, ExecutionTiming, GraphKind, TokenVector,
};
use crate::scheduler::{
    InboundRequest, PolicyConfig, RequestHandle, RequestPhase, RequestScheduler, RequestSpec,
    ScheduledPlan, SchedulerCapabilities, SchedulerLimits,
};
use crate::server::split_speculative::{
    SplitDepthController, SplitLaneInput, SplitLaneOutcome,
};
use crate::Result;
use flare_selene::PublishedCheckpoint;

use super::input::PreparedTrace;
use super::metrics::{
    percentile, summarize_warm, summarize_window, FleetCacheSnapshot, PhaseWaveStats, SimReport,
    TurnRecord, WarmMinuteSample,
};
use super::timing::HardwareProfile;

/// Scope of cold-session salting during continuous churn in the measured window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColdChurnScope {
    /// Salt from token 0 so Turn 0 of every rotated session misses all prefix cache (`cached = 0`).
    #[default]
    Full,
    /// Salt after `session_boundary` so Turn 0 reuses any shared system prompt but misses user history.
    User,
}

/// One timed concurrency phase inside `--concurrency-schedule` (e.g., sawtooth bursts).
#[derive(Debug, Clone, PartialEq)]
pub struct ConcurrencyPhase {
    pub concurrency: usize,
    pub duration_s: f64,
}

/// Simulation configuration passed to [`run_simulation`].
#[derive(Debug, Clone)]
pub struct SimConfig {
    pub concurrency: usize,
    /// Optional timed concurrency schedule for the measured window (e.g. sawtooth bursts
    /// `4:15,256:25,8:15,512:25,4:15`). When non-empty, overrides fixed `--concurrency` and
    /// `--seconds` during the measured window.
    pub concurrency_schedule: Vec<ConcurrencyPhase>,
    /// Fraction of measured-window turns cancelled mid-generation (`0.0..=1.0`, default `0.0`).
    pub cancel_rate: f64,
    pub window_seconds: f64,
    pub warm_turns_per_trace: usize,
    /// When true, the warm pass replays every trace in the pool once to completion
    /// (matching replicated warm-rung protocol) before resetting lanes for the window.
    pub warm_full_pool: bool,
    pub skip_warm: bool,
    pub output_scale: f64,
    pub seed: u64,
    pub enable_split_spec: bool,
    pub enable_narrow: bool,
    pub enable_coalesce: bool,
    /// When true, adds candidate mid-width packed `TerminalPrefill` shapes
    /// (`(8,256,2048)`, `(4,512,2048)`, `(8,512,4096)`, `(4,1024,4096)`) to the simulated catalog.
    pub enable_wide_packed_prefill: bool,
    pub kv_pages_override: Option<Vec<u32>>,
    pub snapshots_override: Option<u32>,
    pub snapshot_alias_pages_override: Option<u32>,
    /// When `Some(n)` with `n > 0`, models the DP-EP host-DRAM state-snapshot overflow tier:
    /// exposes `n` un-aliased host snapshot rows per rank, caps `Snapshot`/`Restore` batch
    /// shapes to the transfer row count (`<= MAX_TRANSFER_ROWS`), and adds `60 µs/lane` PCIe Gen5
    /// DMA overhead. When `host_snapshot_dedicated_rows` is `false`, models VMM-aliased carved
    /// transfer rows (excluding `transfer_rows * snapshot_alias_pages` KV pages within
    /// `kv_pages / 8`). When `true`, models boot-allocated dedicated unaliased transfer rows
    /// (`0` excluded KV pages).
    pub host_snapshot_rows_override: Option<u32>,
    /// When true (with `host_snapshot_rows_override = Some(n > 0)`), models boot-allocated
    /// dedicated unaliased GPU transfer rows (`snapshot_pages = [0..0; <= 32]`) with zero excluded
    /// KV pages instead of carving `profile.snapshot_alias_pages` out of `kv_pages`.
    pub host_snapshot_dedicated_rows: bool,
    pub max_active_per_rank_override: Option<usize>,
    pub draft_tokens_override: Option<usize>,
    /// Fraction of concurrent lanes rotated into brand-new salted cold sessions each
    /// `cold_churn_period_s` during the measured window (`0.0` = disabled).
    pub cold_churn_rate: f64,
    /// Rotation refill period in simulated seconds for continuous cold churn (default `60.0`).
    pub cold_churn_period_s: f64,
    /// Whether cold-churn salting invalidates the full prompt (`Full`) or only user turns (`User`).
    pub cold_churn_scope: ColdChurnScope,
    /// Per-rank host-DRAM KV-page offload capacity in GiB (`0.0` = disabled).
    pub host_kv_gib: f64,
    /// When true and `host_kv_gib > 0.0`, pool all ranks' host-DRAM KV budgets into one
    /// cross-rank shared host KV store (Stage B model) instead of independent per-rank pools.
    pub host_kv_shared: bool,
    /// When true, reset GPU KV pools and `DpRouter`'s in-memory SLRU at `window_open` while
    /// preserving the host/disk KV tier (modeling a server restart with `--prefix-cache-disk`).
    pub simulate_restart: bool,
}

/// Calibrated per-rank KV page byte size for DeepSeek-V4.1-Flash (111.25 KiB / 128-token page).
const SIM_HOST_KV_PAGE_BYTES: u64 = 113_920;
/// Calibrated per-rank continuation state-snapshot row byte size (~3.04 MiB).
const SIM_HOST_KV_ROW_BYTES: u64 = 3_187_712;
/// Fixed CUDA stream/event setup latency per host-DRAM KV restore (150 us).
const SIM_HOST_KV_SETUP_NS: u64 = 150_000;
/// Conservative effective pinned PCIe Gen5 x16 H2D throughput under concurrent compute (40 GB/s).
const SIM_HOST_KV_PCIE_BPS: f64 = 40.0e9;

/// Sentinel `heap_pos` value for non-leaf entries absent from `leaf_heap`.
const NO_HEAP: u32 = u32::MAX;

static HOST_KV_HASH_SEED: OnceLock<u64> = OnceLock::new();

#[inline]
fn host_kv_hash_seed() -> u64 {
    *HOST_KV_HASH_SEED.get_or_init(|| {
        std::collections::hash_map::RandomState::new().hash_one(0x9e37_79b9_7f4a_7c15u64)
    })
}

/// Per-process `RandomState`-seeded Mix64 hasher for fixed-width cryptographic
/// `PrefixKey` and 16-byte bucket digests in `SimHostKvPool`.
#[derive(Clone, Copy, Debug)]
struct SeededMixBuildHasher(u64);

impl Default for SeededMixBuildHasher {
    #[inline]
    fn default() -> Self {
        Self(host_kv_hash_seed())
    }
}

struct SeededMixHasher(u64);

impl BuildHasher for SeededMixBuildHasher {
    type Hasher = SeededMixHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        SeededMixHasher(self.0)
    }
}

impl Hasher for SeededMixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
            h = (h.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h = (h.rotate_left(5) ^ tail).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

#[derive(Clone, Debug)]
struct HostKvEntry {
    key: PrefixKey,
    bucket: [u8; 16],
    bucket_pos: u32,
    consumed_tokens: u64,
    parent_idx: Option<u32>,
    delta_pages: u64,
    children: u32,
    last_touch: u64,
    heap_pos: u32,
}

/// Parent-linked delta host-DRAM KV-page retention pool modeled on `flare-selene::MemoryStore`.
///
/// Entries live in a contiguous slot arena (`slots` + `free_slots`) indexed by
/// per-process seeded Mix64 tables (`index` and `buckets`). Parent chains link
/// directly by arena slot index (never dangling because parents carry
/// `children >= 1` and cannot be evicted while any child is live), buckets store
/// arena slot indices with `O(1)` `swap_remove` via `bucket_pos`, and leaves sit
/// in an indexed contiguous binary min-heap ordered by `(last_touch, key)`.
struct SimHostKvPool {
    capacity_pages: u64,
    used_pages: u64,
    touch_seq: u64,
    slots: Vec<Option<HostKvEntry>>,
    free_slots: Vec<u32>,
    index: HashMap<PrefixKey, u32, SeededMixBuildHasher>,
    buckets: HashMap<[u8; 16], Vec<u32>, SeededMixBuildHasher>,
    leaf_heap: Vec<u32>,
    stored: u64,
    evictions: u64,
    restores: u64,
    reused_tokens: u64,
    bytes_in: u64,
    bytes_out: u64,
}

impl SimHostKvPool {
    fn new(capacity_pages: u64) -> Self {
        let hasher = SeededMixBuildHasher::default();
        Self {
            capacity_pages,
            used_pages: 0,
            touch_seq: 0,
            slots: Vec::new(),
            free_slots: Vec::new(),
            index: HashMap::with_hasher(hasher),
            buckets: HashMap::with_hasher(hasher),
            leaf_heap: Vec::new(),
            stored: 0,
            evictions: 0,
            restores: 0,
            reused_tokens: 0,
            bytes_in: 0,
            bytes_out: 0,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.index.len()
    }

    #[inline]
    fn leaf_less(slots: &[Option<HostKvEntry>], a: u32, b: u32) -> bool {
        let ea = slots[a as usize]
            .as_ref()
            .expect("leaf heap index must refer to an occupied slot");
        let eb = slots[b as usize]
            .as_ref()
            .expect("leaf heap index must refer to an occupied slot");
        ea.last_touch < eb.last_touch || (ea.last_touch == eb.last_touch && ea.key < eb.key)
    }

    #[inline]
    fn sift_up(&mut self, mut pos: usize) {
        let idx = self.leaf_heap[pos];
        while pos > 0 {
            let parent = (pos - 1) >> 1;
            let parent_idx = self.leaf_heap[parent];
            if Self::leaf_less(&self.slots, idx, parent_idx) {
                self.leaf_heap[pos] = parent_idx;
                self.slots[parent_idx as usize]
                    .as_mut()
                    .expect("heap parent slot occupied")
                    .heap_pos = pos as u32;
                pos = parent;
            } else {
                break;
            }
        }
        self.leaf_heap[pos] = idx;
        self.slots[idx as usize]
            .as_mut()
            .expect("heap slot occupied")
            .heap_pos = pos as u32;
    }

    #[inline]
    fn sift_down(&mut self, mut pos: usize) {
        let len = self.leaf_heap.len();
        let idx = self.leaf_heap[pos];
        loop {
            let left = (pos << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut smallest = left;
            if right < len
                && Self::leaf_less(&self.slots, self.leaf_heap[right], self.leaf_heap[left])
            {
                smallest = right;
            }
            let child_idx = self.leaf_heap[smallest];
            if Self::leaf_less(&self.slots, child_idx, idx) {
                self.leaf_heap[pos] = child_idx;
                self.slots[child_idx as usize]
                    .as_mut()
                    .expect("heap child slot occupied")
                    .heap_pos = pos as u32;
                pos = smallest;
            } else {
                break;
            }
        }
        self.leaf_heap[pos] = idx;
        self.slots[idx as usize]
            .as_mut()
            .expect("heap slot occupied")
            .heap_pos = pos as u32;
    }

    #[inline]
    fn heap_push(&mut self, idx: u32) {
        let pos = self.leaf_heap.len();
        self.leaf_heap.push(idx);
        self.slots[idx as usize]
            .as_mut()
            .expect("pushed leaf slot occupied")
            .heap_pos = pos as u32;
        self.sift_up(pos);
    }

    #[inline]
    fn heap_remove(&mut self, pos: usize) {
        let last_pos = self.leaf_heap.len() - 1;
        let removed = self.leaf_heap.swap_remove(pos);
        if let Some(entry) = self.slots[removed as usize].as_mut() {
            entry.heap_pos = NO_HEAP;
        }
        if pos < last_pos {
            let moved = self.leaf_heap[pos];
            self.slots[moved as usize]
                .as_mut()
                .expect("moved leaf slot occupied")
                .heap_pos = pos as u32;
            if pos > 0 && Self::leaf_less(&self.slots, moved, self.leaf_heap[(pos - 1) >> 1]) {
                self.sift_up(pos);
            } else {
                self.sift_down(pos);
            }
        }
    }

    #[inline]
    fn heap_pop_min(&mut self) -> Option<u32> {
        if self.leaf_heap.is_empty() {
            return None;
        }
        let min_idx = self.leaf_heap.swap_remove(0);
        if let Some(entry) = self.slots[min_idx as usize].as_mut() {
            entry.heap_pos = NO_HEAP;
        }
        if !self.leaf_heap.is_empty() {
            let moved = self.leaf_heap[0];
            self.slots[moved as usize]
                .as_mut()
                .expect("moved root slot occupied")
                .heap_pos = 0;
            self.sift_down(0);
        }
        Some(min_idx)
    }

    fn touch(&mut self, key: PrefixKey) {
        self.touch_seq = self.touch_seq.saturating_add(1);
        let seq = self.touch_seq;
        let Some(&start_idx) = self.index.get(&key) else {
            return;
        };
        self.touch_chain(start_idx, seq);
    }

    #[inline]
    fn touch_idx(&mut self, start_idx: u32) {
        self.touch_seq = self.touch_seq.saturating_add(1);
        let seq = self.touch_seq;
        self.touch_chain(start_idx, seq);
    }

    #[inline]
    fn touch_chain(&mut self, start_idx: u32, seq: u64) {
        let mut cursor = Some(start_idx);
        while let Some(idx) = cursor {
            let (is_leaf, old_touch, heap_pos, parent_idx) = {
                let Some(entry) = self.slots[idx as usize].as_mut() else {
                    break;
                };
                let old = entry.last_touch;
                entry.last_touch = seq;
                (entry.children == 0, old, entry.heap_pos, entry.parent_idx)
            };
            if is_leaf && heap_pos != NO_HEAP {
                if seq > old_touch {
                    self.sift_down(heap_pos as usize);
                } else if seq < old_touch {
                    self.sift_up(heap_pos as usize);
                }
            }
            cursor = parent_idx;
        }
    }

    fn evict_one_leaf(&mut self) -> bool {
        let Some(idx) = self.heap_pop_min() else {
            return false;
        };
        let Some(entry) = self.slots[idx as usize].take() else {
            return false;
        };
        self.free_slots.push(idx);
        self.index.remove(&entry.key);
        self.used_pages = self.used_pages.saturating_sub(entry.delta_pages);
        self.evictions = self.evictions.saturating_add(1);
        if let Some(bucket_slots) = self.buckets.get_mut(&entry.bucket) {
            let bpos = entry.bucket_pos as usize;
            debug_assert_eq!(bucket_slots[bpos], idx);
            bucket_slots.swap_remove(bpos);
            if bpos < bucket_slots.len() {
                let moved = bucket_slots[bpos];
                self.slots[moved as usize]
                    .as_mut()
                    .expect("moved bucket slot occupied")
                    .bucket_pos = bpos as u32;
            }
            if bucket_slots.is_empty() {
                self.buckets.remove(&entry.bucket);
            }
        }
        if let Some(parent_idx) = entry.parent_idx {
            let became_leaf = if let Some(parent) = self.slots[parent_idx as usize].as_mut() {
                parent.children = parent.children.saturating_sub(1);
                parent.children == 0
            } else {
                false
            };
            if became_leaf {
                self.heap_push(parent_idx);
            }
        }
        true
    }

    fn publish(&mut self, ckpt: &PublishedCheckpoint, page_tokens: u64) {
        if self.capacity_pages == 0 || page_tokens == 0 {
            return;
        }
        if let Some(&existing_idx) = self.index.get(&ckpt.key) {
            self.touch_idx(existing_idx);
            return;
        }
        let parent_info = ckpt
            .ancestors
            .iter()
            .find_map(|anc| self.index.get(anc).map(|&idx| (idx, anc.consumed_tokens)));
        let total_pages = ckpt.key.consumed_tokens / page_tokens;
        let parent_pages = parent_info.map_or(0, |(_, c)| c / page_tokens);
        let delta_pages = total_pages.saturating_sub(parent_pages);
        if delta_pages > self.capacity_pages {
            return;
        }
        // Protect chosen parent chain from self-eviction while making room.
        if let Some((p_idx, _)) = parent_info {
            self.touch_idx(p_idx);
        }
        let parent_idx = parent_info.map(|(p_idx, _)| p_idx);
        while self.used_pages.saturating_add(delta_pages) > self.capacity_pages {
            // Avoid evicting the chosen parent itself.
            if let Some(&candidate_idx) = self.leaf_heap.first()
                && parent_idx == Some(candidate_idx)
            {
                break;
            }
            if !self.evict_one_leaf() {
                break;
            }
        }
        if self.used_pages.saturating_add(delta_pages) > self.capacity_pages {
            return;
        }
        if let Some(p_idx) = parent_idx {
            let remove_pos = if let Some(p_entry) = self.slots[p_idx as usize].as_mut() {
                let was_leaf = p_entry.children == 0;
                p_entry.children += 1;
                if was_leaf && p_entry.heap_pos != NO_HEAP {
                    Some(p_entry.heap_pos as usize)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(pos) = remove_pos {
                self.heap_remove(pos);
            }
        }
        self.touch_seq = self.touch_seq.saturating_add(1);
        let seq = self.touch_seq;
        let idx = self.free_slots.pop().unwrap_or_else(|| {
            let next = u32::try_from(self.slots.len()).expect("host KV pool slot count fits u32");
            self.slots.push(None);
            next
        });
        let bucket_vec = self.buckets.entry(ckpt.bucket).or_default();
        let bucket_pos = u32::try_from(bucket_vec.len()).expect("host KV bucket length fits u32");
        bucket_vec.push(idx);
        self.slots[idx as usize] = Some(HostKvEntry {
            key: ckpt.key,
            bucket: ckpt.bucket,
            bucket_pos,
            consumed_tokens: ckpt.key.consumed_tokens,
            parent_idx,
            delta_pages,
            children: 0,
            last_touch: seq,
            heap_pos: NO_HEAP,
        });
        self.index.insert(ckpt.key, idx);
        self.heap_push(idx);
        self.used_pages = self.used_pages.saturating_add(delta_pages);
        self.stored = self.stored.saturating_add(1);
        self.bytes_out = self.bytes_out.saturating_add(
            delta_pages.saturating_mul(SIM_HOST_KV_PAGE_BYTES) + SIM_HOST_KV_ROW_BYTES,
        );
    }

    fn lookup(
        &mut self,
        history: &dyn flare_selene::History,
        resident_tokens: u64,
        page_tokens: u64,
    ) -> Option<(PrefixKey, u64, usize)> {
        if self.index.is_empty() || page_tokens == 0 {
            return None;
        }
        let block = flare_selene::HASH_BLOCK_TOKENS as u64;
        let prompt_tokens = history.token_count();
        let root = history.key_at(0)?;
        let mut best: Option<(u32, PrefixKey, u64)> = None;
        let probes = history
            .aligned_boundaries()
            .iter()
            .rev()
            .filter(|b| b.consumed_tokens <= prompt_tokens)
            .chain(std::iter::once(&root))
            .take_while(|b| b.consumed_tokens.saturating_add(block) > resident_tokens);
        for boundary in probes {
            if let Some(slot_indices) = self.buckets.get(&boundary.digest) {
                for &idx in slot_indices {
                    if let Some(entry) = self.slots[idx as usize].as_ref()
                        && entry.consumed_tokens > resident_tokens
                        && entry.consumed_tokens <= prompt_tokens
                        && best.is_none_or(|(_, _, best_c)| entry.consumed_tokens > best_c)
                        && history.key_at(entry.consumed_tokens) == Some(entry.key)
                    {
                        best = Some((idx, entry.key, entry.consumed_tokens));
                    }
                }
            }
            if best.is_some() {
                break;
            }
        }
        let (idx, key, consumed_tokens) = best?;
        self.touch_idx(idx);
        let delta_pages =
            (consumed_tokens / page_tokens).saturating_sub(resident_tokens / page_tokens) as usize;
        Some((key, consumed_tokens, delta_pages))
    }

    fn record_restore(&mut self, delta_pages: usize, reused_tokens: u64) {
        self.restores = self.restores.saturating_add(1);
        self.reused_tokens = self.reused_tokens.saturating_add(reused_tokens);
        self.bytes_in = self.bytes_in.saturating_add(
            (delta_pages as u64).saturating_mul(SIM_HOST_KV_PAGE_BYTES) + SIM_HOST_KV_ROW_BYTES,
        );
    }
}

fn estimate_host_restore_ns(delta_pages: usize) -> u64 {
    let bytes =
        (delta_pages as u64).saturating_mul(SIM_HOST_KV_PAGE_BYTES) + SIM_HOST_KV_ROW_BYTES;
    SIM_HOST_KV_SETUP_NS.saturating_add(((bytes as f64) / SIM_HOST_KV_PCIE_BPS * 1e9) as u64)
}

/// Fast deterministic xorshift64* PRNG for speculative draft confidences & acceptance.
#[derive(Clone, Debug)]
struct SimRng {
    state: u64,
}

impl SimRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15 | 1,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

struct PendingTurn {
    lane: usize,
    trace_idx: usize,
    turn_pos: usize,
    is_opening_turn: bool,
    is_cold_churn: bool,
    session_salt: u64,
    in_window: bool,
    started_ns: u64,
    _load_guard: Option<RankLoadGuard>,
}

struct LiveTurnMeta {
    lane: usize,
    trace_idx: usize,
    turn_pos: usize,
    is_opening_turn: bool,
    is_cold_churn: bool,
    session_salt: u64,
    in_window: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    target_output_tokens: usize,
    cancel_after_tokens: Option<usize>,
    started_ns: u64,
    first_output_ns: Option<u64>,
    _load_guard: Option<RankLoadGuard>,
}

/// Computes the simulated PCIe Gen5 host-snapshot DMA duration for a single
/// rank-local maintenance step (~3.04 MiB/row at ~50 GB/s ~= 60 us/row).
/// Returns 0 when host-DRAM snapshot overflow is inactive (including GPU VMM
/// fallbacks) or for non-Snapshot/Restore maintenance kinds.
#[inline]
fn host_snapshot_dma_ns(host_snapshot_active: bool, kind: GraphKind, lanes: usize) -> u64 {
    if host_snapshot_active && matches!(kind, GraphKind::Restore | GraphKind::Snapshot) {
        60_000u64.saturating_mul(lanes as u64)
    } else {
        0
    }
}

struct RankState {
    rank: usize,
    max_active_per_rank: usize,
    prefill_chunk_size: usize,
    kv_pages: u32,
    usable_kv_pages: u32,
    /// True only when this rank actually activated host-DRAM snapshot overflow
    /// (dedicated unaliased or carved); false on GPU VMM-aliased fallback so
    /// maintenance steps do not charge phantom PCIe host-DMA latency.
    host_snapshot_active: bool,
    scheduler: RequestScheduler,
    split_depth: SplitDepthController,
    pending: VecDeque<PendingTurn>,
    live: HashMap<RequestHandle, LiveTurnMeta>,
    next_fence: u64,
    prefill_wait_waves: usize,
    prefill_bypass_waves: usize,
    full_main_bypass_waves: usize,
    encoder_bypass_waves: usize,
    decode_wait_waves: usize,
    /// Tracks whether this rank already has an in-flight cold shared-head pioneer.
    cold_head_pioneer_handle: Option<RequestHandle>,
    shared_head_cached: bool,
    /// Optional host-DRAM KV-page offload pool (per-rank in Stage A, shared across ranks in Stage B).
    host_kv: Option<Rc<RefCell<SimHostKvPool>>>,
    /// Pending async PCIe H2D host-KV restores (`(key, ready_at_ns)`).
    inflight_restores: Vec<(PrefixKey, u64)>,
}

impl RankState {
    #[allow(clippy::too_many_arguments)]
    fn new(
        rank: usize,
        profile: &HardwareProfile,
        manifest: &crate::execution::ExecutionManifest,
        max_active_per_rank: usize,
        kv_pages: u32,
        snapshots: u32,
        host_snapshot_rows: Option<u32>,
        host_snapshot_dedicated_rows: bool,
        host_kv: Option<Rc<RefCell<SimHostKvPool>>>,
    ) -> Result<Self> {
        let host_overflow_rows = host_snapshot_rows.filter(|&n| n > 0);
        if host_snapshot_dedicated_rows && host_overflow_rows.is_none() {
            return Err(
                "--host-snapshot-dedicated requires --host-snapshot-rows <N> with N > 0".into(),
            );
        }
        // Mirror `HostSnapshotPlan::plan` (`host_snapshot_overflow.rs:641-715`) and
        // `plan_dedicated_host_snapshot_transfer_rows` (`runtime_core/memory.rs:1604-1645`):
        // - Collect Snapshot/Restore batch bounds across ALL `manifest.graphs` entries (not only
        //   Wide graphs) via `compute_transfer_row_bounds`.
        // - Dedicated unaliased mode (`host_snapshot_dedicated_rows == true`, mirroring
        //   `plan_dedicated_host_snapshot_transfer_rows` + `plan_required`): allocates dedicated
        //   transfer rows up to `MAX_TRANSFER_ROWS` and fails closed if batch bounds exceed that
        //   cap or if `kv_pages < max_active_per_rank`.
        // - VMM-aliased carved mode (`host_snapshot_dedicated_rows == false`, mirroring
        //   `HostSnapshotPlan::plan`): passes physical GPU snapshot slots (`snapshots as usize`)
        //   as `max_rows` (clamped inside `compute_transfer_row_bounds` to `MAX_TRANSFER_ROWS`).
        //   If the manifest's minimum Snapshot/Restore batch exceeds `max_rows.min(MAX_TRANSFER_ROWS)`
        //   (`bounds == None`), fall back to GPU VMM-aliased snapshots without error and mark
        //   `host_snapshot_active = false`; otherwise shrink carved transfer rows from
        //   `desired_transfer` down to `min_required_batch` until excluded aliased KV pages fit
        //   within `kv_pages / 8` and leave at least `max_active_per_rank` usable pages.
        let gpu_vmm_fallback = || {
            if profile.snapshot_alias_pages > 0 {
                (
                    kv_pages,
                    snapshots.min(kv_pages / profile.snapshot_alias_pages),
                    true,
                    None,
                    false,
                )
            } else {
                (kv_pages, snapshots, false, None, false)
            }
        };
        let (
            usable_kv_pages,
            effective_snapshots,
            use_aliases,
            max_snap_restore_batch,
            host_snapshot_active,
        ) = if let Some(host_rows) = host_overflow_rows {
            let max_cap = if host_snapshot_dedicated_rows {
                crate::execution::host_snapshot_overflow::MAX_TRANSFER_ROWS
            } else {
                snapshots as usize
            };
            let mut snapshot_batches = Vec::new();
            let mut restore_batches = Vec::new();
            for g in &manifest.graphs {
                match g.kind {
                    GraphKind::Snapshot => snapshot_batches.push(g.batch_capacity),
                    GraphKind::Restore => restore_batches.push(g.batch_capacity),
                    _ => {}
                }
            }
            let bounds = crate::execution::host_snapshot_overflow::compute_transfer_row_bounds(
                &snapshot_batches,
                &restore_batches,
                max_cap,
            );
            if host_snapshot_dedicated_rows {
                let Some((_min_required_batch, desired_transfer)) = bounds else {
                    return Err(format!(
                        "--host-snapshot-rows {host_rows} cannot schedule Snapshot/Restore graphs within MAX_TRANSFER_ROWS={max_cap} (snapshot_batches={snapshot_batches:?}, restore_batches={restore_batches:?})"
                    )
                    .into());
                };
                if (kv_pages as usize) < max_active_per_rank {
                    return Err(format!(
                        "--host-snapshot-dedicated requires kv_pages ({kv_pages}) >= max_active_per_rank ({max_active_per_rank})"
                    )
                    .into());
                }
                (kv_pages, host_rows, false, Some(desired_transfer), true)
            } else if let Some((min_required_batch, desired_transfer)) = bounds {
                let max_excluded = kv_pages / 8;
                let carved = (min_required_batch..=desired_transfer).rev().find(|&count| {
                    let excluded = (count as u32).saturating_mul(profile.snapshot_alias_pages);
                    excluded <= max_excluded
                        && (kv_pages.saturating_sub(excluded) as usize) >= max_active_per_rank
                });
                let Some(transfer_rows) = carved else {
                    return Err(format!(
                        "--host-snapshot-rows {host_rows} cannot carve {min_required_batch}..={desired_transfer} transfer rows within 1/8 KV exclusion bound (kv_pages={kv_pages}, alias_pages={})",
                        profile.snapshot_alias_pages
                    )
                    .into());
                };
                let excluded = (transfer_rows as u32).saturating_mul(profile.snapshot_alias_pages);
                (
                    kv_pages.saturating_sub(excluded),
                    host_rows,
                    false,
                    Some(transfer_rows),
                    true,
                )
            } else {
                gpu_vmm_fallback()
            }
        } else {
            gpu_vmm_fallback()
        };
        let wide_graphs: Vec<_> = manifest
            .graphs
            .iter()
            .filter(|g| !g.is_narrow())
            .filter(|g| {
                max_snap_restore_batch.is_none_or(|cap| {
                    !matches!(g.kind, GraphKind::Snapshot | GraphKind::Restore)
                        || g.batch_capacity <= cap
                })
            })
            .cloned()
            .collect();
        // Register Wide graphs plus any Narrow-only verifier rungs (e.g. `narrow_verify_rungs`)
        // so rank 0's scheduler can plan every Narrow split-speculative rung in lockstep mode.
        let mut duration_graphs = wide_graphs.clone();
        let mut seen_shapes: std::collections::HashSet<(GraphKind, usize, usize, usize, usize)> =
            wide_graphs
                .iter()
                .map(|g| {
                    (
                        g.kind,
                        g.batch_capacity,
                        g.token_capacity,
                        g.draft_tokens,
                        g.packed_token_capacity,
                    )
                })
                .collect();
        for g in manifest.graphs.iter().filter(|g| g.is_narrow()) {
            let key = (
                g.kind,
                g.batch_capacity,
                g.token_capacity,
                g.draft_tokens,
                g.packed_token_capacity,
            );
            if seen_shapes.insert(key) {
                duration_graphs.push(g.clone());
            }
        }

        let limits = SchedulerLimits {
            max_active: max_active_per_rank,
            request_slots: max_active_per_rank,
            max_sequence_tokens: profile.max_sequence_tokens,
            prefill_chunk_size: profile.prefill_chunk_size,
            pages: usable_kv_pages,
            snapshots: effective_snapshots,
        };
        let spec_width = profile.draft_tokens.clamp(1, 7) + 1;
        let capabilities = SchedulerCapabilities {
            completion_token_capacity: spec_width,
            vocabulary: 129_280,
            page_tokens: profile.page_tokens,
            vision: crate::model::VisionCapabilities::disabled(),
            draft_pages_per_request: 0,
            completion_inputs: Vec::new(),
            speculative_allocations: Vec::new(),
            packed_prefill_query_limits: Vec::new(),
            state_rows_per_request: None,
            core_parameters: Vec::new(),
        };

        // All DP-EP ranks serve the same model core and share one model identity, so
        // prefix keys and bucket digests match across ranks in shared host KV pools.
        let mut scheduler = RequestScheduler::new([0x42u8; 32], limits, capabilities)?;
        scheduler.graph_durations(&duration_graphs)?;
        scheduler.configure_policy(PolicyConfig::default())?;
        if use_aliases && profile.snapshot_alias_pages > 0 && effective_snapshots > 0 {
            let stride = profile.snapshot_alias_pages;
            let ranges: Vec<std::ops::Range<u32>> = (0..effective_snapshots)
                .map(|s| (s * stride)..((s + 1) * stride))
                .collect();
            scheduler.share_snapshot_pages(&ranges)?;
        }
        scheduler.enable_speculation(&[1, spec_width])?;

        let mut prefill_caps: Vec<usize> = wide_graphs
            .iter()
            .filter(|g| g.kind == GraphKind::Prefill && g.batch_capacity == 1)
            .map(|g| g.token_capacity)
            .collect();
        prefill_caps.sort_unstable();
        prefill_caps.dedup();
        if !prefill_caps.is_empty() {
            scheduler.prefill_graphs(&prefill_caps)?;
        }

        let mut term_caps: Vec<usize> = wide_graphs
            .iter()
            .filter(|g| g.kind == GraphKind::TerminalPrefill && g.batch_capacity == 1)
            .map(|g| g.token_capacity)
            .collect();
        term_caps.sort_unstable();
        term_caps.dedup();
        if !term_caps.is_empty() {
            scheduler.terminal_prefill_graphs(&term_caps)?;
        }

        let mut packed_prefills: Vec<(GraphKind, usize, usize, usize)> = wide_graphs
            .iter()
            .filter(|g| {
                matches!(g.kind, GraphKind::Prefill | GraphKind::TerminalPrefill)
                    && g.batch_capacity >= 2
                    && g.packed_token_capacity > 0
            })
            .map(|g| {
                (
                    g.kind,
                    g.batch_capacity,
                    g.token_capacity,
                    g.packed_token_capacity,
                )
            })
            .collect();
        packed_prefills.sort_unstable_by_key(|&(k, b, w, p)| (k as u8, b, w, p));
        packed_prefills.dedup();
        if !packed_prefills.is_empty() {
            scheduler.packed_prefill_graphs(&packed_prefills)?;
        }
        if host_kv.is_some() {
            scheduler.enable_publications();
            scheduler.enable_evictions();
        }

        Ok(Self {
            rank,
            max_active_per_rank,
            prefill_chunk_size: profile.prefill_chunk_size,
            kv_pages,
            usable_kv_pages,
            host_snapshot_active,
            scheduler,
            split_depth: SplitDepthController::default(),
            pending: VecDeque::new(),
            live: HashMap::new(),
            next_fence: 1,
            prefill_wait_waves: 0,
            prefill_bypass_waves: 0,
            full_main_bypass_waves: 0,
            encoder_bypass_waves: 0,
            decode_wait_waves: 0,
            cold_head_pioneer_handle: None,
            shared_head_cached: false,
            host_kv,
            inflight_restores: Vec::new(),
        })
    }

    fn next_fence(&mut self) -> Fence {
        let f = Fence(self.next_fence);
        self.next_fence += 1;
        f
    }

    fn avg_context_tokens(&self) -> usize {
        if self.live.is_empty() {
            return 16_384;
        }
        let sum: usize = self
            .live
            .values()
            .map(|m| m.prompt_tokens)
            .sum();
        sum / self.live.len()
    }
}

struct ClientLane {
    lane: usize,
    trace_idx: usize,
    next_turn: usize,
    ready_at_ns: u64,
    in_flight: bool,
    done_warm: bool,
    is_cold_churn: bool,
    session_salt: u64,
}

fn build_turn_prompt(
    trace: &PreparedTrace,
    prompt_tokens: usize,
    session_salt: u64,
    scope: ColdChurnScope,
) -> Vec<u32> {
    let mut prompt = trace.full_tokens[..prompt_tokens].to_vec();
    if session_salt == 0 || prompt.is_empty() {
        return prompt;
    }
    let start = match scope {
        ColdChurnScope::Full => 0,
        ColdChurnScope::User => {
            if trace.session_boundary > 0 && trace.session_boundary < prompt.len() {
                trace.session_boundary
            } else {
                0
            }
        }
    };
    let s0 = 100_000u32 + ((session_salt as u32) % 20_000);
    let s1 = 80_000u32 + (((session_salt >> 14) as u32) % 20_000);
    prompt[start] = s0;
    if start + 1 < prompt.len() {
        prompt[start + 1] = s1;
    }
    prompt
}

fn drain_rank_host_kv(r: &mut RankState, page_tokens: u64) {
    let Some(pool) = r.host_kv.as_ref() else {
        return;
    };
    let mut pool = pool.borrow_mut();
    let _ = r.scheduler.take_evictions();
    let _ = r.scheduler.take_evictions_lost();
    for key in r.scheduler.take_reused() {
        pool.touch(key);
    }
    for pub_ckpt in r.scheduler.take_publications() {
        pool.publish(&pub_ckpt, page_tokens);
    }
}

fn snapshot_fleet_cache(ranks: &[RankState]) -> FleetCacheSnapshot {
    let mut snap = FleetCacheSnapshot::default();
    let mut seen_pools: Vec<*const RefCell<SimHostKvPool>> = Vec::new();
    for r in ranks {
        let s = r.scheduler.stats();
        let cap = r.kv_pages as usize;
        snap.kv_capacity_pages += cap;
        snap.kv_free_pages += s.free_pages;
        snap.kv_used_pages += cap.saturating_sub(s.free_pages);
        snap.cached_kv_pages += s.cached_pages;
        snap.snapshot_backing_pages += s.snapshot_backing_pages;
        snap.snapshot_capacity += s.snapshot_capacity;
        snap.free_snapshots += s.free_snapshots;
        snap.cached_checkpoints += s.cached_checkpoints;
        snap.snapshot_publications += s.snapshot_publications;
        snap.snapshot_evictions += s.snapshot_evictions;
        snap.cache_lookups += s.cache_lookups;
        snap.cache_hits += s.cache_hits;
        snap.reused_tokens += s.reused_tokens;
        if let Some(pool) = r.host_kv.as_ref() {
            let ptr = Rc::as_ptr(pool);
            if !seen_pools.contains(&ptr) {
                seen_pools.push(ptr);
                let p = pool.borrow();
                snap.host_kv_capacity_pages = snap
                    .host_kv_capacity_pages
                    .saturating_add(p.capacity_pages);
                snap.host_kv_used_pages = snap.host_kv_used_pages.saturating_add(p.used_pages);
                snap.host_kv_records = snap.host_kv_records.saturating_add(p.len());
                snap.host_kv_stored = snap.host_kv_stored.saturating_add(p.stored);
                snap.host_kv_evictions = snap.host_kv_evictions.saturating_add(p.evictions);
                snap.host_kv_restores = snap.host_kv_restores.saturating_add(p.restores);
                snap.host_kv_reused_tokens =
                    snap.host_kv_reused_tokens.saturating_add(p.reused_tokens);
                snap.host_kv_bytes_in = snap.host_kv_bytes_in.saturating_add(p.bytes_in);
                snap.host_kv_bytes_out = snap.host_kv_bytes_out.saturating_add(p.bytes_out);
            }
        }
    }
    snap.kv_free_pct = if snap.kv_capacity_pages > 0 {
        (snap.kv_free_pages as f64) * 100.0 / (snap.kv_capacity_pages as f64)
    } else {
        0.0
    };
    snap
}

fn make_timing(rank: usize, gpu_ns: u64, wall_ns: u64) -> ExecutionTiming {
    let mut gpu = [None; 16];
    if rank < 16 {
        gpu[rank] = Some(gpu_ns);
    }
    ExecutionTiming {
        gpu_ns: gpu,
        readiness: None,
        wall_ns,
        queued: false,
    }
}

fn state_completion_records(
    scheduler: &RequestScheduler,
    slots: usize,
    plan: &ScheduledPlan,
    fence: Fence,
) -> Vec<CompletionRecord> {
    let mut out = vec![CompletionRecord::default(); slots];
    for lane in &plan.lanes {
        if let Ok(req) = scheduler.request(lane.request) {
            let slot = lane.request.slot as usize;
            out[slot] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: req.consumed_tokens as i64,
                generated_tokens: req.generated_tokens as i64,
                token_id: -1,
                status: 1,
                error_code: 0,
                reserved: 0,
                vector: None,
            };
        }
    }
    out
}

fn build_speculative_record(
    generation: u64,
    fence: Fence,
    prev_consumed: usize,
    prev_generated: usize,
    step_emit: usize,
    offered_drafts: usize,
    token_capacity: usize,
    finished: bool,
) -> CompletionRecord {
    let accepted = step_emit.saturating_sub(1).min(offered_drafts);
    let mut tokens = vec![-1i64; token_capacity.max(1)];
    for dst in tokens.iter_mut().take(step_emit.min(token_capacity.max(1))) {
        *dst = 1000;
    }
    CompletionRecord {
        generation: generation as i64,
        submission_sequence: fence.0 as i64,
        consumed_tokens: (prev_consumed + step_emit) as i64,
        generated_tokens: (prev_generated + step_emit) as i64,
        token_id: if step_emit > 0 { 1000 } else { -1 },
        status: if finished { 2 } else { 1 },
        error_code: 0,
        reserved: 0,
        vector: Some(TokenVector {
            emitted_count: step_emit as i64,
            offered_drafts: offered_drafts as i64,
            accepted_drafts: accepted as i64,
            copy_offered_mask: 0,
            model_reserved: -1,
            draft_cache_consumed: -1,
            verification_width: token_capacity.max(1) as i64,
            tokens: tokens.into(),
        }),
    }
}

/// Allocates `packed_token_capacity - lanes_n` draft slots greedily across lanes by
/// descending cumulative survival probability (matching Helios's packed speculative
/// frontier allocation), strictly honoring `offered[i] < lane_ceilings[i]` and
/// `sum(offered + 1) <= packed_token_capacity`.
fn allocate_frontier_drafts(
    confs: &[[f32; 7]],
    lane_ceilings: &[usize],
    draft_tokens: usize,
    packed_token_capacity: usize,
) -> Vec<usize> {
    let lanes_n = lane_ceilings.len();
    let mut offered = vec![0usize; lanes_n];
    let mut budget = packed_token_capacity.saturating_sub(lanes_n);
    if budget == 0 || draft_tokens == 0 || lanes_n == 0 {
        return offered;
    }
    let mut candidates: Vec<(f32, usize, usize)> = Vec::with_capacity(lanes_n * draft_tokens);
    for (i, &ceil) in lane_ceilings.iter().enumerate() {
        let max_d = ceil.saturating_sub(1).min(draft_tokens);
        let mut surv = 1.0f32;
        for d in 0..max_d {
            surv *= confs[i][d];
            candidates.push((surv, i, d + 1));
        }
    }
    candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, i, need) in candidates {
        if budget == 0 {
            break;
        }
        if offered[i] < need {
            let add = (need - offered[i]).min(budget);
            offered[i] += add;
            budget -= add;
        }
    }
    offered
}

/// Samples a realistic bimodal draft confidence vector for one lane (deterministic from `rng`).
fn sample_lane_confidence(
    base_probs: &[f32; 7],
    lane_id: usize,
    rng: &mut SimRng,
) -> [f32; 7] {
    // Give ~35% of lanes higher acceptance (structured tool JSON / code) and ~65% moderate.
    let regime_shift: f32 = if lane_id % 3 == 0 { 0.08 } else { -0.04 };
    let mut out = [0.0f32; 7];
    let mut prev = 1.0f32;
    for d in 0..7 {
        let jitter = (rng.next_f64() as f32 - 0.5) * 0.14;
        let p = (base_probs[d] + regime_shift + jitter).clamp(0.05, 0.99);
        prev *= p;
        out[d] = p.min(prev + 0.35).clamp(0.05, 0.99);
    }
    out
}

/// Builds a rank's wide [`DpEpRankProposal`] from live `RequestScheduler` state.
#[cfg(test)]
fn build_wide_proposal(
    rank: &RankState,
    catalog: &DpEpCatalog,
    spec_width: usize,
    enable_split_spec: bool,
) -> DpEpRankProposal {
    build_wide_proposal_with_plans(rank, catalog, spec_width, enable_split_spec).0
}

/// Builds a rank's wide [`DpEpRankProposal`] together with cached prefill plans matching
/// `dp_ep_runtime::select_wide_prefill_proposals_with_plans_for_scheduler`.
fn build_wide_proposal_with_plans(
    rank: &RankState,
    catalog: &DpEpCatalog,
    spec_width: usize,
    enable_split_spec: bool,
) -> (
    DpEpRankProposal,
    crate::server::runtime::dp_ep_runtime::CachedPrefillPlans,
) {
    let summary = rank.scheduler.dp_ep_ready_summary();
    let mut proposal = DpEpRankProposal {
        prefill_wait_waves: rank.prefill_wait_waves,
        prefill_bypass_waves: rank.prefill_bypass_waves,
        decode_wait_waves: rank.decode_wait_waves,
        ready_prefill_lanes: summary.ready_prefill_lanes,
        has_prefill_spans: rank.scheduler.has_any_prefill_spans(),
        kv_free_pages: rank.scheduler.free_page_count(),
        kv_capacity_pages: rank.usable_kv_pages as usize,
        ..Default::default()
    };

    if summary.ready_decode_lanes > 0 {
        let lanes = summary.ready_decode_lanes;
        if enable_split_spec
            && let Some(ladder) = catalog.split_ladder_covering(false, lanes, spec_width)
        {
            proposal.split_decode = Some(SplitDecodeProposal {
                lanes,
                width: ladder.token_capacity,
                drafts: ladder.draft_tokens,
            });
        } else if let Some(idx) = catalog
            .speculative_indices
            .iter()
            .copied()
            .filter(|&i| {
                let g = catalog.graph(i);
                g.batch_capacity >= lanes && g.token_capacity > 1
            })
            .min_by_key(|&i| (catalog.graph(i).batch_capacity, i))
            .or_else(|| catalog.smallest_width_one_for(lanes))
        {
            proposal.decode = Some(DecodeProposal {
                graph_index: idx,
                lanes,
            });
        }
        if let Some(w1) = catalog.smallest_width_one_for(lanes) {
            proposal.width_one_decode = Some(DecodeProposal {
                graph_index: w1,
                lanes,
            });
        }
    }

    let mut cached_plans = crate::server::runtime::dp_ep_runtime::CachedPrefillPlans::default();
    if summary.ready_prefill_lanes > 0 {
        // Call the live production wide prefill selector directly with the exact
        // `rank.prefill_chunk_size` configured on `rank.scheduler` so `dp_ep_trace_sim`
        // shares `EncoderOnly` backlog uncapping, collective-class proposal ordering,
        // strict `joiner_cap`, `TerminalPrefill` completion tiers, and zero-completion
        // rejection without maintaining a separate mirror or re-deriving chunk limits.
        let (primary, alt, plans) =
            crate::server::runtime::dp_ep_runtime::select_wide_prefill_proposals_with_plans_for_scheduler(
                &rank.scheduler,
                rank.prefill_chunk_size,
                catalog,
                summary,
            );
        cached_plans = plans;
        let bypass_for = |pf: Option<PrefillProposal>| -> usize {
            let class_bypass = pf.map_or(0, |p| match catalog.graph(p.graph_index).collective_class {
                CollectiveClass::FullMainOnly => rank.full_main_bypass_waves,
                CollectiveClass::EncoderOnly => rank.encoder_bypass_waves,
                _ => 0,
            });
            rank.prefill_bypass_waves.max(class_bypass)
        };
        proposal.prefill = primary;
        proposal.alt_prefill = alt;
        proposal.prefill_bypass_waves = bypass_for(primary);
        proposal.alt_prefill_bypass_waves = bypass_for(alt);
    }

    (proposal, cached_plans)
}

/// Updates per-rank fairness wait and class-bypass counters after one collective wave,
/// matching `dp_ep_runtime::run_dp_ep_worker_loop` (`dp_ep_runtime.rs:3626-3659`).
#[allow(clippy::too_many_arguments)]
fn update_rank_fairness_counters(
    ranks: &mut [RankState],
    catalog: &DpEpCatalog,
    proposals: &[DpEpRankProposal],
    did_prefill: &[bool],
    did_decode: &[bool],
    used_width_one_fallback: &[bool],
    wave_had_prefill: bool,
    wave_prefill_class: Option<CollectiveClass>,
) {
    for (idx, r) in ranks.iter_mut().enumerate() {
        let p = &proposals[idx];
        let offered_prefill = p.has_prefill();
        let offered_full_main_prefill = p
            .prefills()
            .any(|pf| catalog.graph(pf.graph_index).collective_class == CollectiveClass::FullMainOnly);
        let offered_encoder_prefill = p
            .prefills()
            .any(|pf| catalog.graph(pf.graph_index).collective_class == CollectiveClass::EncoderOnly);
        let offered_decode = p.split_decode.is_some() || p.decode.is_some();

        if offered_prefill && !did_prefill[idx] {
            r.prefill_wait_waves = r.prefill_wait_waves.saturating_add(1);
            if wave_had_prefill {
                r.prefill_bypass_waves = r.prefill_bypass_waves.saturating_add(1);
            }
        } else {
            r.prefill_wait_waves = 0;
            r.prefill_bypass_waves = 0;
        }
        if offered_full_main_prefill
            && !(did_prefill[idx] && wave_prefill_class == Some(CollectiveClass::FullMainOnly))
        {
            if wave_had_prefill {
                r.full_main_bypass_waves = r.full_main_bypass_waves.saturating_add(1);
            }
        } else {
            r.full_main_bypass_waves = 0;
        }
        if offered_encoder_prefill
            && !(did_prefill[idx] && wave_prefill_class == Some(CollectiveClass::EncoderOnly))
        {
            if wave_had_prefill {
                r.encoder_bypass_waves = r.encoder_bypass_waves.saturating_add(1);
            }
        } else {
            r.encoder_bypass_waves = 0;
        }
        if offered_decode && (!did_decode[idx] || used_width_one_fallback[idx]) {
            r.decode_wait_waves = r.decode_wait_waves.saturating_add(1);
        } else {
            r.decode_wait_waves = 0;
        }
    }
}

/// Runs a complete warm-pass + measured-window DP-EP simulation on CPU.
pub fn run_simulation(
    traces: &[PreparedTrace],
    base_profile: &HardwareProfile,
    cfg: &SimConfig,
) -> Result<SimReport> {
    if traces.is_empty() {
        return Err("workload contains no traces".into());
    }
    if cfg.concurrency == 0 {
        return Err("--concurrency must be >= 1".into());
    }
    if !cfg.cancel_rate.is_finite() || !(0.0..=1.0).contains(&cfg.cancel_rate) {
        return Err(format!("--cancel-rate must be in 0.0..=1.0 (got {})", cfg.cancel_rate).into());
    }
    let mut schedule_phases_ns: Vec<(u64, usize)> = Vec::with_capacity(cfg.concurrency_schedule.len());
    let mut schedule_total_s = 0.0f64;
    let mut schedule_peak_concurrency = 0usize;
    for (idx, phase) in cfg.concurrency_schedule.iter().enumerate() {
        if phase.concurrency == 0 {
            return Err(format!("--concurrency-schedule phase {idx} concurrency must be >= 1").into());
        }
        if !phase.duration_s.is_finite() || phase.duration_s <= 0.0 {
            return Err(format!(
                "--concurrency-schedule phase {idx} duration must be finite and > 0 (got {})",
                phase.duration_s
            )
            .into());
        }
        schedule_total_s += phase.duration_s;
        schedule_peak_concurrency = schedule_peak_concurrency.max(phase.concurrency);
        schedule_phases_ns.push(((schedule_total_s * 1e9) as u64, phase.concurrency));
    }
    let effective_window_seconds = if schedule_phases_ns.is_empty() {
        if !cfg.window_seconds.is_finite() || cfg.window_seconds <= 0.0 {
            return Err("--seconds must be finite and > 0".into());
        }
        cfg.window_seconds
    } else {
        schedule_total_s
    };
    let peak_concurrency = cfg.concurrency.max(schedule_peak_concurrency);
    let initial_window_concurrency = cfg
        .concurrency_schedule
        .first()
        .map_or(cfg.concurrency, |p| p.concurrency);

    let wall_t0 = Instant::now();
    let mut profile = base_profile.clone();
    if let Some(ref kv) = cfg.kv_pages_override {
        if kv.len() == 1 {
            profile.kv_pages_per_rank = vec![kv[0]; profile.world_size];
        } else if kv.len() == profile.world_size {
            profile.kv_pages_per_rank = kv.clone();
        } else {
            return Err(format!(
                "--kv-pages-per-rank must supply 1 or {} values (got {})",
                profile.world_size,
                kv.len()
            )
            .into());
        }
    }
    if let Some(snaps) = cfg.snapshots_override {
        profile.snapshots_per_rank = snaps;
    }
    if let Some(alias) = cfg.snapshot_alias_pages_override {
        profile.snapshot_alias_pages = alias;
    }
    if let Some(max_act) = cfg.max_active_per_rank_override {
        profile.max_active_per_rank = max_act;
    }
    if let Some(d) = cfg.draft_tokens_override {
        if !(1..=7).contains(&d) {
            return Err(format!("--draft-tokens must be in 1..=7 (got {d})").into());
        }
        profile.draft_tokens = d;
    }
    let spec_width = profile.draft_tokens.clamp(1, 7) + 1;

    let (manifest, catalog) = profile.build_manifest_and_catalog_with_options(
        cfg.enable_split_spec,
        cfg.enable_narrow,
        cfg.enable_wide_packed_prefill,
    )?;
    let world_size = profile.world_size;
    let max_active_per_rank = profile.max_active_per_rank;
    let per_rank_host_kv_pages = if cfg.host_kv_gib > 0.0 {
        ((cfg.host_kv_gib * ((1u64 << 30) as f64)) / (SIM_HOST_KV_PAGE_BYTES as f64)).floor() as u64
    } else {
        0
    };
    let shared_host_kv = (per_rank_host_kv_pages > 0 && cfg.host_kv_shared).then(|| {
        Rc::new(RefCell::new(SimHostKvPool::new(
            per_rank_host_kv_pages.saturating_mul(world_size as u64),
        )))
    });

    let mut ranks: Vec<RankState> = (0..world_size)
        .map(|r| {
            let host_kv = if let Some(shared) = shared_host_kv.as_ref() {
                Some(Rc::clone(shared))
            } else if per_rank_host_kv_pages > 0 {
                Some(Rc::new(RefCell::new(SimHostKvPool::new(
                    per_rank_host_kv_pages,
                ))))
            } else {
                None
            };
            RankState::new(
                r,
                &profile,
                &manifest,
                max_active_per_rank,
                profile.kv_pages_per_rank[r],
                profile.snapshots_per_rank,
                cfg.host_snapshot_rows_override,
                cfg.host_snapshot_dedicated_rows,
                host_kv,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let batch_caps = catalog.wide_decode_batch_capacities();
    let mut router = Arc::new(DpRouter::with_batch_capacities(
        world_size,
        max_active_per_rank,
        batch_caps.clone(),
    ));
    let mut world_split_ctrl = DpEpSplitWorldController::new(world_size);
    let mut rng = SimRng::new(cfg.seed);

    let boot_cache = snapshot_fleet_cache(&ranks);

    // Initialize client lanes mapped deterministically over the trace pool.
    let skip_warm_default =
        cfg.skip_warm || (!cfg.warm_full_pool && cfg.warm_turns_per_trace == 0);
    let mut client_lanes: Vec<ClientLane> = (0..peak_concurrency)
        .map(|lane| ClientLane {
            lane,
            trace_idx: lane % traces.len(),
            next_turn: 0,
            ready_at_ns: 0,
            in_flight: false,
            done_warm: skip_warm_default || lane >= cfg.concurrency,
            is_cold_churn: false,
            session_salt: 0,
        })
        .collect();
    let mut warm_next_trace = cfg.concurrency.min(traces.len());
    let mut next_trace_cursor = peak_concurrency % traces.len();
    let churn_enabled = cfg.cold_churn_rate > 0.0 && cfg.cold_churn_period_s > 0.0;
    let churn_period_ns = (cfg.cold_churn_period_s.max(1.0) * 1e9) as u64;
    let churn_rotations_per_period = if churn_enabled {
        ((peak_concurrency as f64) * cfg.cold_churn_rate.clamp(0.0, 1.0)).round() as usize
    } else {
        0
    };
    let mut churn_budget_remaining: usize = 0;
    let mut next_churn_refill_ns: u64 = u64::MAX;
    let mut next_churn_salt: u64 = 0;

    let mut now_ns: u64 = 0;
    let mut wave_step: u64 = 0;
    let mut in_window = skip_warm_default;
    let mut window_open_ns: u64 = 0;
    let window_duration_ns: u64 = (effective_window_seconds * 1e9) as u64;
    let mut window_deadline_ns: u64 = if in_window { window_duration_ns } else { u64::MAX };
    let mut prev_active_target: usize = if in_window {
        initial_window_concurrency
    } else {
        cfg.concurrency
    };
    if in_window && churn_rotations_per_period > 0 {
        churn_budget_remaining = churn_rotations_per_period;
        next_churn_refill_ns = churn_period_ns;
    }

    let mut warm_waves = PhaseWaveStats::default();
    let mut window_waves = PhaseWaveStats::default();
    let mut warm_turns: Vec<TurnRecord> = Vec::new();
    let mut window_turns: Vec<TurnRecord> = Vec::new();
    let mut warm_minutes: Vec<WarmMinuteSample> = Vec::new();
    let mut window_minutes: Vec<WarmMinuteSample> = Vec::new();
    let mut next_warm_sample_ns: u64 = 60_000_000_000;
    let mut last_warm_sample_ns: u64 = 0;
    let mut last_warm_turn_idx: usize = 0;
    let mut last_warm_evictions: u64 = 0;
    let mut next_window_sample_ns: u64 = if in_window { 60_000_000_000 } else { u64::MAX };
    let mut last_window_sample_ns: u64 = 0;
    let mut last_window_turn_idx: usize = 0;
    let mut last_window_evictions: u64 = 0;
    let mut cache_at_open = boot_cache.clone();

    let narrow_max_fleet = if cfg.enable_narrow {
        catalog.dp_ep_narrow_max_fleet_concurrency
    } else {
        0
    };
    let initial_concurrency = if in_window {
        initial_window_concurrency
    } else {
        cfg.concurrency
    };
    let mut in_narrow_mode = narrow_max_fleet > 0 && initial_concurrency <= narrow_max_fleet;
    let mut wide_waves_since_escalate: usize = 0;
    let mut wide_low_occ_streak: usize = 0;

    // Safety cap to prevent infinite loops on malformed workloads.
    let max_iterations: u64 = 2_000_000;
    let mut iterations: u64 = 0;

    while iterations < max_iterations {
        iterations += 1;

        // 1. Check phase transition: warm pass -> measured window.
        if !in_window {
            let warm_complete = client_lanes.iter().all(|c| c.done_warm && !c.in_flight)
                && ranks
                    .iter()
                    .all(|r| r.live.is_empty() && r.pending.is_empty());
            if warm_complete {
                if now_ns > last_warm_sample_ns || warm_turns.len() > last_warm_turn_idx {
                    let snap = snapshot_fleet_cache(&ranks);
                    let dt_s = ((now_ns.saturating_sub(last_warm_sample_ns)) as f64 / 1e9).max(1e-6);
                    let slice = &warm_turns[last_warm_turn_idx..];
                    let pf_toks: u64 = slice.iter().map(|t| t.uncached_tokens as u64).sum();
                    let gen_toks: u64 = slice.iter().map(|t| t.output_tokens as u64).sum();
                    let mut ttfts: Vec<f64> = slice.iter().map(|t| t.ttft_ms).collect();
                    let backing_pct = if snap.kv_capacity_pages > 0 {
                        (snap.snapshot_backing_pages as f64) * 100.0
                            / (snap.kv_capacity_pages as f64)
                    } else {
                        0.0
                    };
                    warm_minutes.push(WarmMinuteSample {
                        minute: warm_minutes.len() + 1,
                        elapsed_s: (now_ns as f64) / 1e9,
                        prefill_tok_s: (pf_toks as f64) / dt_s,
                        gen_tok_s: (gen_toks as f64) / dt_s,
                        turns_completed: slice.len(),
                        ttft_p50_ms: percentile(&mut ttfts, 0.50),
                        ttft_p95_ms: percentile(&mut ttfts, 0.95),
                        active_lanes: ranks.iter().map(|r| r.live.len()).sum(),
                        pending_lanes: ranks.iter().map(|r| r.pending.len()).sum(),
                        kv_free_pct: snap.kv_free_pct,
                        snapshot_backing_pct: backing_pct,
                        evictions_delta: snap
                            .snapshot_evictions
                            .saturating_sub(last_warm_evictions),
                    });
                }
                if cfg.simulate_restart {
                    // Simulate a server restart with persistent host/disk KV: clear GPU KV
                    // pools and the in-memory `DpRouter` SLRU while keeping each rank's
                    // (or the cross-rank shared) host KV pool intact.
                    let preserved_host: Vec<Option<Rc<RefCell<SimHostKvPool>>>> =
                        ranks.iter().map(|r| r.host_kv.clone()).collect();
                    ranks = (0..world_size)
                        .map(|r| {
                            let mut state = RankState::new(
                                r,
                                &profile,
                                &manifest,
                                max_active_per_rank,
                                profile.kv_pages_per_rank[r],
                                profile.snapshots_per_rank,
                                cfg.host_snapshot_rows_override,
                                cfg.host_snapshot_dedicated_rows,
                                preserved_host[r].clone(),
                            )?;
                            state.scheduler.advance_to(now_ns)?;
                            Ok(state)
                        })
                        .collect::<Result<Vec<_>>>()?;
                    router = Arc::new(DpRouter::with_batch_capacities(
                        world_size,
                        max_active_per_rank,
                        batch_caps.clone(),
                    ));
                }
                in_window = true;
                window_open_ns = now_ns;
                window_deadline_ns = now_ns.saturating_add(window_duration_ns);
                cache_at_open = snapshot_fleet_cache(&ranks);
                last_window_sample_ns = now_ns;
                last_window_turn_idx = 0;
                last_window_evictions = cache_at_open.snapshot_evictions;
                next_window_sample_ns = now_ns.saturating_add(60_000_000_000);
                if churn_rotations_per_period > 0 {
                    churn_budget_remaining = churn_rotations_per_period;
                    next_churn_refill_ns = now_ns.saturating_add(churn_period_ns);
                }
                // Reset lanes cleanly for the measured window. Under `--simulate-restart`,
                // apply a deterministic Fisher-Yates permutation of the returning trace pool
                // so post-restart arrival order does not trivially match warmup modulo world_size.
                let mut restart_order: Vec<usize> = (0..traces.len()).collect();
                if cfg.simulate_restart {
                    for i in (1..restart_order.len()).rev() {
                        let j = (rng.next_u64() as usize) % (i + 1);
                        restart_order.swap(i, j);
                    }
                }
                for (lane_idx, c) in client_lanes.iter_mut().enumerate() {
                    c.trace_idx = restart_order[lane_idx % restart_order.len()];
                    c.next_turn = 0;
                    c.ready_at_ns = now_ns;
                    c.in_flight = false;
                    c.is_cold_churn = false;
                    c.session_salt = 0;
                }
                next_trace_cursor = peak_concurrency % traces.len();
                prev_active_target = initial_window_concurrency;
                if narrow_max_fleet > 0 {
                    let target_narrow = initial_window_concurrency <= narrow_max_fleet;
                    if in_narrow_mode && !target_narrow {
                        in_narrow_mode = false;
                        window_waves.mode_transitions_to_wide += 1;
                        wide_waves_since_escalate = 0;
                        wide_low_occ_streak = 0;
                    } else if !in_narrow_mode && target_narrow {
                        in_narrow_mode = true;
                        window_waves.mode_transitions_to_narrow += 1;
                        wide_waves_since_escalate = 0;
                        wide_low_occ_streak = 0;
                    }
                }
            }
        } else if now_ns >= window_deadline_ns {
            break;
        } else if churn_rotations_per_period > 0 && now_ns >= next_churn_refill_ns {
            while next_churn_refill_ns <= now_ns {
                churn_budget_remaining = churn_budget_remaining
                    .saturating_add(churn_rotations_per_period)
                    .min(peak_concurrency);
                next_churn_refill_ns = next_churn_refill_ns.saturating_add(churn_period_ns);
            }
        }

        let active_target_concurrency = if in_window && !schedule_phases_ns.is_empty() {
            let elapsed_ns = now_ns.saturating_sub(window_open_ns);
            schedule_phases_ns
                .iter()
                .find(|&&(end_ns, _)| elapsed_ns < end_ns)
                .map_or_else(|| schedule_phases_ns.last().unwrap().1, |&(_, c)| c)
        } else {
            cfg.concurrency
        };
        if in_window && active_target_concurrency > prev_active_target {
            for lane in &mut client_lanes[prev_active_target..active_target_concurrency] {
                if !lane.in_flight {
                    lane.ready_at_ns = now_ns;
                }
            }
        }
        prev_active_target = active_target_concurrency;

        // 2. Dispatch ready client lanes into rank pending queues.
        //    Publish lock-free per-rank KV headroom and active KV token volume before routing
        //    so `DpRouter` steers fresh cold arrivals away from KV-tight ranks and balances
        //    active KV volume across ranks.
        for r in &ranks {
            let s = r.scheduler.stats();
            let active_kv_tokens: u64 = r.live.values().map(|m| m.prompt_tokens as u64).sum();
            router.update_rank_kv_state(
                r.rank,
                s.free_pages,
                r.kv_pages as usize,
                active_kv_tokens,
            );
        }
        //    In Narrow mode (`<= narrow_max_fleet` total active+pending lanes), all ranks execute
        //    the same Narrow catalog in lockstep (modeled on rank 0); crossing `narrow_max_fleet`
        //    escalates zero-copy into Wide DP-EP routing via live `DpRouter`.
        if in_narrow_mode && narrow_max_fleet > 0 {
            let ready_to_dispatch = client_lanes
                .iter()
                .filter(|c| {
                    !c.in_flight
                        && c.ready_at_ns <= now_ns
                        && if in_window {
                            c.lane < active_target_concurrency
                        } else {
                            !c.done_warm
                        }
                })
                .count();
            let current_active: usize = ranks.iter().map(|r| r.live.len() + r.pending.len()).sum();
            if current_active + ready_to_dispatch > narrow_max_fleet {
                in_narrow_mode = false;
                if in_window {
                    window_waves.mode_transitions_to_wide += 1;
                } else {
                    warm_waves.mode_transitions_to_wide += 1;
                }
                wide_waves_since_escalate = 0;
                wide_low_occ_streak = 0;
            }
        }
        for lane in &mut client_lanes {
            if lane.in_flight || lane.ready_at_ns > now_ns {
                continue;
            }
            if in_window && lane.lane >= active_target_concurrency {
                continue;
            }
            if !in_window && lane.done_warm {
                continue;
            }
            let trace = &traces[lane.trace_idx];
            if lane.next_turn >= trace.turns.len() {
                if !in_window {
                    if cfg.warm_full_pool && warm_next_trace < traces.len() {
                        lane.trace_idx = warm_next_trace;
                        warm_next_trace += 1;
                        lane.next_turn = 0;
                    } else {
                        lane.done_warm = true;
                        continue;
                    }
                } else {
                    // Rotate to next trace in pool during measured window.
                    lane.trace_idx = next_trace_cursor;
                    next_trace_cursor = (next_trace_cursor + 1) % traces.len();
                    lane.next_turn = 0;
                    lane.is_cold_churn = false;
                    lane.session_salt = 0;
                }
            }
            if in_window && churn_budget_remaining > 0 && !lane.is_cold_churn {
                // Rotate this lane into a brand-new salted cold session at Turn 0.
                churn_budget_remaining -= 1;
                next_churn_salt += 1;
                lane.trace_idx = next_trace_cursor;
                next_trace_cursor = (next_trace_cursor + 1) % traces.len();
                lane.next_turn = 0;
                lane.is_cold_churn = true;
                lane.session_salt = next_churn_salt;
            }
            if !in_window && !cfg.warm_full_pool && lane.next_turn >= cfg.warm_turns_per_trace {
                lane.done_warm = true;
                continue;
            }

            let trace = &traces[lane.trace_idx];
            let turn = &trace.turns[lane.next_turn];
            let salted_prompt;
            let prompt_slice: &[u32] = if lane.session_salt != 0 {
                salted_prompt =
                    build_turn_prompt(trace, turn.prompt_tokens, lane.session_salt, cfg.cold_churn_scope);
                &salted_prompt
            } else {
                &trace.full_tokens[..turn.prompt_tokens]
            };
            let (rank_idx, load_guard) = if in_narrow_mode && narrow_max_fleet > 0 {
                (0usize, None)
            } else {
                let (r, g) = router.route(prompt_slice);
                (r, Some(g))
            };
            let is_opening = lane.next_turn == 0;
            lane.in_flight = true;

            ranks[rank_idx].pending.push_back(PendingTurn {
                lane: lane.lane,
                trace_idx: lane.trace_idx,
                turn_pos: lane.next_turn,
                is_opening_turn: is_opening,
                is_cold_churn: lane.is_cold_churn,
                session_salt: lane.session_salt,
                in_window,
                started_ns: lane.ready_at_ns.min(now_ns),
                _load_guard: load_guard,
            });
        }

        // 3. Complete ready async host-KV restores, then admit pending turns into each
        //    rank's live RequestScheduler (respecting cold shared-head coalescing and
        //    host-DRAM KV-page offload when enabled).
        let page_tokens = profile.page_tokens as u64;
        for r in &mut ranks {
            r.scheduler.advance_to(now_ns)?;
            if !r.inflight_restores.is_empty() {
                let mut still_running = Vec::with_capacity(r.inflight_restores.len());
                let mut completed_keys = Vec::new();
                for (key, ready_at) in r.inflight_restores.drain(..) {
                    if ready_at <= now_ns {
                        completed_keys.push(key);
                    } else {
                        still_running.push((key, ready_at));
                    }
                }
                r.inflight_restores = still_running;
                for key in completed_keys {
                    let requeued = r.scheduler.finish_inbound(key, true)?;
                    for handle in requeued.into_iter().rev() {
                        if let Some(meta) = r.live.remove(&handle) {
                            r.pending.push_front(PendingTurn {
                                lane: meta.lane,
                                trace_idx: meta.trace_idx,
                                turn_pos: meta.turn_pos,
                                is_opening_turn: meta.is_opening_turn,
                                is_cold_churn: meta.is_cold_churn,
                                session_salt: meta.session_salt,
                                in_window: meta.in_window,
                                started_ns: meta.started_ns,
                                _load_guard: meta._load_guard,
                            });
                        }
                    }
                }
            }
            let mut deferred = VecDeque::new();
            while let Some(pt) = r.pending.pop_front() {
                let trace = &traces[pt.trace_idx];
                let turn = &trace.turns[pt.turn_pos];

                if cfg.enable_coalesce
                    && trace.shared_head
                    && trace.session_boundary > 0
                    && !r.shared_head_cached
                    && !(pt.session_salt != 0 && cfg.cold_churn_scope == ColdChurnScope::Full)
                {
                    if let Some(pioneer) = r.cold_head_pioneer_handle {
                        if r.live.contains_key(&pioneer) {
                            deferred.push_back(pt);
                            continue;
                        }
                        r.cold_head_pioneer_handle = None;
                    }
                }

                let prompt =
                    build_turn_prompt(trace, turn.prompt_tokens, pt.session_salt, cfg.cold_churn_scope);
                let spec = RequestSpec {
                    prompt,
                    message_boundaries: turn.message_boundaries.clone(),
                    conditioning: Vec::new(),
                    max_new_tokens: turn.output_tokens as u32,
                    grammar_constrained: false,
                    prompt_logprobs: false,
                    growable_output: true,
                    preserve_message_anchor: true,
                };

                let reused_before = r.scheduler.stats().reused_tokens;
                let admit_result: Result<(RequestHandle, Option<u64>)> = if let Some(pool) = r.host_kv.as_ref() {
                    match r.scheduler.plan_admission(&spec) {
                        Err(err) => Err(err),
                        Ok(plan) => {
                            let resident = plan.resident_tokens();
                            let host_hit = if resident < plan.history().token_count() {
                                pool.borrow_mut().lookup(plan.history(), resident, page_tokens)
                            } else {
                                None
                            };
                            let profitable_hit = host_hit.and_then(|(key, consumed, delta_pages)| {
                                let restore_ns = estimate_host_restore_ns(delta_pages);
                                let restore_s = (restore_ns as f64) / 1e9;
                                let missing_tokens = consumed.saturating_sub(resident);
                                let saved_ns = profile.prefill_gpu_ns(
                                    missing_tokens as usize,
                                    1,
                                    resident as usize,
                                    false,
                                );
                                let saved_s = (saved_ns as f64) / 1e9;
                                flare_selene::worth_restore(restore_s, saved_s)
                                    .then_some((key, consumed, delta_pages, restore_ns))
                            });
                            if let Some((key, consumed, delta_pages, restore_ns)) = profitable_hit {
                                let inbound = InboundRequest {
                                    key,
                                    consumed_tokens: consumed,
                                    pages: delta_pages,
                                };
                                match r.scheduler.admit_planned(spec.clone(), plan, Some(inbound)) {
                                    Ok(admitted) => {
                                        if admitted.ticket.is_some() {
                                            r.inflight_restores
                                                .push((key, now_ns.saturating_add(restore_ns)));
                                            pool.borrow_mut().record_restore(
                                                delta_pages,
                                                consumed.saturating_sub(resident),
                                            );
                                        }
                                        Ok((admitted.handle, Some(consumed)))
                                    }
                                    Err(_) => r.scheduler.admit(spec).map(|h| (h, None)),
                                }
                            } else {
                                r.scheduler
                                    .admit_planned(spec, plan, None)
                                    .map(|a| (a.handle, None))
                            }
                        }
                    }
                } else {
                    r.scheduler.admit(spec).map(|h| (h, None))
                };
                match admit_result {
                    Ok((handle, inbound_consumed)) => {
                        let reused_after = r.scheduler.stats().reused_tokens;
                        let resident_reused = reused_after.saturating_sub(reused_before);
                        let cached_tokens = (inbound_consumed.unwrap_or(resident_reused) as usize)
                            .min(turn.prompt_tokens);
                        if cfg.enable_coalesce
                            && trace.shared_head
                            && trace.session_boundary > 0
                            && !(pt.session_salt != 0 && cfg.cold_churn_scope == ColdChurnScope::Full)
                            && cached_tokens < trace.session_boundary
                            && r.cold_head_pioneer_handle.is_none()
                        {
                            r.cold_head_pioneer_handle = Some(handle);
                        }
                        if trace.shared_head
                            && trace.session_boundary > 0
                            && !(pt.session_salt != 0 && cfg.cold_churn_scope == ColdChurnScope::Full)
                            && cached_tokens >= trace.session_boundary
                        {
                            r.shared_head_cached = true;
                        }
                        let cancel_after_tokens = if pt.in_window
                            && cfg.cancel_rate > 0.0
                            && turn.output_tokens >= 4
                            && rng.next_f64() < cfg.cancel_rate
                        {
                            let max_before = (turn.output_tokens / 2).max(1);
                            Some(1 + (rng.next_u64() as usize) % max_before)
                        } else {
                            None
                        };
                        r.live.insert(
                            handle,
                            LiveTurnMeta {
                                lane: pt.lane,
                                trace_idx: pt.trace_idx,
                                turn_pos: pt.turn_pos,
                                is_opening_turn: pt.is_opening_turn,
                                is_cold_churn: pt.is_cold_churn,
                                session_salt: pt.session_salt,
                                in_window: pt.in_window,
                                prompt_tokens: turn.prompt_tokens,
                                cached_tokens,
                                target_output_tokens: turn.output_tokens,
                                cancel_after_tokens,
                                started_ns: pt.started_ns,
                                first_output_ns: None,
                                _load_guard: pt._load_guard,
                            },
                        );
                    }
                    Err(_) => {
                        deferred.push_back(pt);
                        // Stop trying further admissions on this rank for this wave once
                        // slots or KV pages are saturated.
                        while let Some(rest) = r.pending.pop_front() {
                            deferred.push_back(rest);
                        }
                        break;
                    }
                }
            }
            r.pending = deferred;
        }

        // 4. Drain rank-local maintenance (Init / Restore / Snapshot) and rank-local Resume
        //    on every rank, plus retire completed requests.
        let mut max_local_ns: u64 = 0;
        let active_stats = if in_window {
            &mut window_waves
        } else {
            &mut warm_waves
        };
        for r in &mut ranks {
            let mut rank_local_ns: u64 = 0;
            // Drain up to 64 maintenance/resume micro-steps per wave boundary.
            for _ in 0..64 {
                if let Some(mut plan) = r.scheduler.plan_rank_local_maintenance() {
                    let kind = plan.kind;
                    let host_dma_ns = host_snapshot_dma_ns(
                        r.host_snapshot_active,
                        kind,
                        plan.lanes.len(),
                    );
                    let dur_ns = match kind {
                        GraphKind::Restore => profile.restore_us * 1_000 + host_dma_ns,
                        GraphKind::Snapshot => profile.maintenance_us * 1_000 + host_dma_ns,
                        _ => profile.maintenance_us * 1_000,
                    };
                    r.scheduler.prepare_step_pages(&mut plan)?;
                    let fence = r.next_fence();
                    r.scheduler.commit(&plan, fence)?;
                    let recs = state_completion_records(&r.scheduler, r.max_active_per_rank, &plan, fence);
                    let timing = make_timing(r.rank, dur_ns, dur_ns);
                    r.scheduler.complete(fence, &recs, timing)?;
                    if kind == GraphKind::Snapshot {
                        drain_rank_host_kv(r, page_tokens);
                        for lane in &plan.lanes {
                            if let Some(meta) = r.live.get(&lane.request) {
                                let tr = &traces[meta.trace_idx];
                                if tr.shared_head && tr.session_boundary > 0 {
                                    r.shared_head_cached = true;
                                }
                            }
                        }
                    }
                    rank_local_ns += dur_ns;
                    active_stats.maintenance_steps += 1;
                    active_stats.maintenance_gpu_ns += dur_ns;
                    continue;
                }

                // Rank-local Resume for exact-hit cached prompts.
                let resume_cap = r.max_active_per_rank.min(64);
                if let Some(mut plan) = r.scheduler.plan_resume_shape(resume_cap) {
                    let dur_ns = profile.resume_us * 1_000;
                    r.scheduler.prepare_step_pages(&mut plan)?;
                    let fence = r.next_fence();
                    r.scheduler.commit(&plan, fence)?;
                    let slots = r.max_active_per_rank;
                    let mut recs = vec![CompletionRecord::default(); slots];
                    let mut newly_emitted = 0u64;
                    for lane in &plan.lanes {
                        if let Ok(req) = r.scheduler.request(lane.request) {
                            let target = r
                                .live
                                .get(&lane.request)
                                .map_or(1, |m| m.target_output_tokens);
                            let next_gen = (req.generated_tokens as usize) + 1;
                            let finished = next_gen >= target;
                            recs[lane.request.slot as usize] = CompletionRecord {
                                generation: lane.request.generation as i64,
                                submission_sequence: fence.0 as i64,
                                consumed_tokens: req.consumed_tokens as i64,
                                generated_tokens: next_gen as i64,
                                token_id: 1000,
                                status: if finished { 2 } else { 1 },
                                error_code: 0,
                                reserved: 0,
                                vector: None,
                            };
                            newly_emitted += 1;
                            if let Some(meta) = r.live.get_mut(&lane.request)
                                && meta.first_output_ns.is_none()
                            {
                                meta.first_output_ns = Some(now_ns + rank_local_ns + dur_ns);
                            }
                        }
                    }
                    let timing = make_timing(r.rank, dur_ns, dur_ns);
                    r.scheduler.complete(fence, &recs, timing)?;
                    rank_local_ns += dur_ns;
                    active_stats.resume_steps += 1;
                    active_stats.resume_gpu_ns += dur_ns;
                    active_stats.fleet_emitted_tokens += newly_emitted;
                    continue;
                }
                break;
            }
            max_local_ns = max_local_ns.max(rank_local_ns);

            // Cancel turns selected for mid-generation chaos abort (`--cancel-rate`).
            if cfg.cancel_rate > 0.0 {
                let cancel_handles: Vec<RequestHandle> = r
                    .live
                    .iter()
                    .filter_map(|(&h, meta)| {
                        let lim = meta.cancel_after_tokens?;
                        let req = r.scheduler.request(h).ok()?;
                        if req.phase != RequestPhase::Finishing
                            && (req.generated_tokens as usize) >= lim
                        {
                            Some(h)
                        } else {
                            None
                        }
                    })
                    .collect();
                for handle in cancel_handles {
                    r.scheduler.cancel(handle)?;
                    if r.cold_head_pioneer_handle == Some(handle) {
                        r.cold_head_pioneer_handle = None;
                    }
                    if let Some(meta) = r.live.remove(&handle) {
                        active_stats.cancelled_turns += 1;
                        let trace = &traces[meta.trace_idx];
                        let cl = &mut client_lanes[meta.lane];
                        cl.in_flight = false;
                        cl.next_turn = meta.turn_pos + 1;
                        let next_think = trace
                            .turns
                            .get(cl.next_turn)
                            .map_or(0, |t| t.think_ns);
                        cl.ready_at_ns = (now_ns + rank_local_ns).saturating_add(next_think);
                    }
                }
            }

            // Retire finished requests (after any terminal snapshot completes).
            let finished_handles: Vec<RequestHandle> = r
                .live
                .keys()
                .copied()
                .filter(|&h| {
                    r.scheduler
                        .request(h)
                        .is_ok_and(|req| req.phase == RequestPhase::Finishing)
                })
                .collect();
            for handle in finished_handles {
                let _ckpt = r.scheduler.finish(handle)?;
                drain_rank_host_kv(r, page_tokens);
                if r.cold_head_pioneer_handle == Some(handle) {
                    r.cold_head_pioneer_handle = None;
                }
                if let Some(meta) = r.live.remove(&handle) {
                    let trace = &traces[meta.trace_idx];
                    if meta.session_salt != 0 {
                        let salted = build_turn_prompt(
                            trace,
                            meta.prompt_tokens,
                            meta.session_salt,
                            cfg.cold_churn_scope,
                        );
                        router.record_rank_prefix(r.rank, &salted);
                    } else {
                        let prompt = &trace.full_tokens[..meta.prompt_tokens];
                        router.record_rank_prefix(r.rank, prompt);
                        if trace.shared_head && trace.session_boundary > 0 {
                            r.shared_head_cached = true;
                        }
                    }
                    let finish_ns = now_ns + rank_local_ns;
                    let first_ns = meta.first_output_ns.unwrap_or(finish_ns);
                    let ttft_ms = (first_ns.saturating_sub(meta.started_ns) as f64) / 1e6;
                    let e2e_ms = (finish_ns.saturating_sub(meta.started_ns) as f64) / 1e6;
                    let decode_s = (finish_ns.saturating_sub(first_ns) as f64) / 1e9;
                    let lane_decode_tok_s = if decode_s > 1e-6 && meta.target_output_tokens > 1 {
                        ((meta.target_output_tokens - 1) as f64) / decode_s
                    } else {
                        0.0
                    };
                    let rec = TurnRecord {
                        lane: meta.lane,
                        trace_id: trace.id.clone(),
                        turn_index: trace.turns[meta.turn_pos].turn_index,
                        rank: r.rank,
                        prompt_tokens: meta.prompt_tokens,
                        cached_tokens: meta.cached_tokens,
                        uncached_tokens: meta.prompt_tokens.saturating_sub(meta.cached_tokens),
                        output_tokens: meta.target_output_tokens,
                        started_s: (meta.started_ns as f64) / 1e9,
                        first_output_s: (first_ns as f64) / 1e9,
                        finished_s: (finish_ns as f64) / 1e9,
                        ttft_ms,
                        end_to_end_ms: e2e_ms,
                        lane_decode_tok_s,
                        is_opening_turn: meta.is_opening_turn,
                        is_cold_churn: meta.is_cold_churn,
                        over_window: in_window && finish_ns > window_deadline_ns,
                    };
                    if meta.in_window {
                        window_turns.push(rec);
                    } else {
                        warm_turns.push(rec);
                    }

                    // Advance client lane to next turn with recorded think time.
                    let cl = &mut client_lanes[meta.lane];
                    cl.in_flight = false;
                    cl.next_turn = meta.turn_pos + 1;
                    let next_think = trace
                        .turns
                        .get(cl.next_turn)
                        .map_or(0, |t| t.think_ns);
                    cl.ready_at_ns = finish_ns.saturating_add(next_think);
                }
            }
        }
        if max_local_ns > 0 {
            now_ns = now_ns.saturating_add(max_local_ns);
            for r in &mut ranks {
                r.scheduler.advance_to(now_ns)?;
            }
        }

        // 5. Dual-mode tracking (Narrow <= narrow_max_fleet vs Wide > narrow_max_fleet).
        let fleet_live: usize = ranks.iter().map(|r| r.live.len()).sum();
        let fleet_pending: usize = ranks.iter().map(|r| r.pending.len()).sum();
        if narrow_max_fleet > 0 {
            if in_narrow_mode && (fleet_live + fleet_pending) > narrow_max_fleet {
                in_narrow_mode = false;
                if in_window {
                    window_waves.mode_transitions_to_wide += 1;
                } else {
                    warm_waves.mode_transitions_to_wide += 1;
                }
                wide_waves_since_escalate = 0;
                wide_low_occ_streak = 0;
            } else if !in_narrow_mode && fleet_live == 0 && fleet_pending == 0 {
                in_narrow_mode = true;
                if in_window {
                    window_waves.mode_transitions_to_narrow += 1;
                } else {
                    warm_waves.mode_transitions_to_narrow += 1;
                }
                wide_waves_since_escalate = 0;
                wide_low_occ_streak = 0;
            }
        }

        // 6. Build per-rank proposals & elect fleet collective wave via live `decide_dp_ep_wave`.
        let mut proposals = Vec::with_capacity(ranks.len());
        let mut cached_plans = Vec::with_capacity(ranks.len());
        for r in &ranks {
            let (prop, plans) = r.scheduler.with_checkpoint_planning_scope(|| {
                build_wide_proposal_with_plans(r, &catalog, spec_width, cfg.enable_split_spec)
            });
            proposals.push(prop);
            cached_plans.push(plans);
        }
        let decision = decide_dp_ep_wave(&catalog, &proposals, false);

        if matches!(decision, DpEpWaveDecision::Idle | DpEpWaveDecision::Stop) {
            // Advance simulated clock to next ready client lane arrival, completing host restore,
            // or scheduled concurrency phase transition.
            let next_lane_arrival = client_lanes
                .iter()
                .filter(|c| {
                    !c.in_flight
                        && if in_window {
                            c.lane < active_target_concurrency
                        } else {
                            !c.done_warm
                        }
                })
                .map(|c| c.ready_at_ns)
                .min();
            let next_restore_ready = ranks
                .iter()
                .flat_map(|r| r.inflight_restores.iter().map(|&(_, ready)| ready))
                .min();
            let next_phase_ns = if in_window && !schedule_phases_ns.is_empty() {
                let elapsed = now_ns.saturating_sub(window_open_ns);
                schedule_phases_ns
                    .iter()
                    .find(|&&(end_ns, _)| end_ns > elapsed)
                    .map(|&(end_ns, _)| window_open_ns.saturating_add(end_ns))
            } else {
                None
            };
            let next_arrival = [next_lane_arrival, next_restore_ready, next_phase_ns]
                .into_iter()
                .flatten()
                .min();
            match next_arrival {
                Some(t) if t > now_ns => {
                    now_ns = if in_window {
                        t.min(window_deadline_ns)
                    } else {
                        t
                    };
                    continue;
                }
                Some(_) => continue,
                None => {
                    if in_window {
                        break;
                    }
                    // Warm pass drained — loop once more to trigger transition.
                    if fleet_live == 0 && fleet_pending == 0 {
                        continue;
                    }
                    break;
                }
            }
        }

        wave_step += 1;
        let use_narrow_timing = in_narrow_mode && narrow_max_fleet > 0;
        let stats = if in_window {
            &mut window_waves
        } else {
            &mut warm_waves
        };

        let mut wave_gpu_ns: u64 = 0;
        let mut wave_active_lanes: usize = 0;
        let mut did_prefill = vec![false; world_size];
        let mut did_decode = vec![false; world_size];
        let mut used_width_one_fallback = vec![false; world_size];
        let mut wave_had_prefill = false;
        let mut wave_prefill_class: Option<CollectiveClass> = None;

        match decision {
            DpEpWaveDecision::SplitSpeculative {
                batch_capacity,
                token_capacity,
                draft_tokens,
                active_ranks,
                ..
            } => {
                let ladder = catalog
                    .split_ladder(use_narrow_timing, batch_capacity, token_capacity, draft_tokens)
                    .or_else(|| {
                        catalog.split_ladder(false, batch_capacity, token_capacity, draft_tokens)
                    })
                    .ok_or("elected split ladder missing from catalog")?;
                let mut ladder_packeds_buf = [0usize; MAX_DP_EP_SPLIT_RUNGS + 1];
                let ladder_packeds_len = ladder.verifiers.len().min(ladder_packeds_buf.len());
                for (dst, entry) in ladder_packeds_buf[..ladder_packeds_len]
                    .iter_mut()
                    .zip(&ladder.verifiers)
                {
                    *dst = entry.packed_token_capacity;
                }
                let ladder_packeds = &ladder_packeds_buf[..ladder_packeds_len];
                let max_packed = ladder.max_packed_token_capacity();

                // Phase 1: proposal + live SplitDepthController midpoint bids.
                let prop_gpu_ns =
                    profile.split_proposal_gpu_ns(batch_capacity, draft_tokens, use_narrow_timing);
                let mut bids = Vec::with_capacity(world_size);
                let mut rank_confs: Vec<Vec<[f32; 7]>> = vec![Vec::new(); world_size];
                let mut rank_plans: Vec<Option<ScheduledPlan>> = vec![None; world_size];

                for r_idx in 0..world_size {
                    if !active_ranks[r_idx] {
                        bids.push(DpEpSplitMidpointBid::idle(
                            batch_capacity,
                            token_capacity,
                            draft_tokens,
                            max_packed,
                        ));
                        continue;
                    }
                    // Plan at max_packed to discover eligible decode lanes, then re-plan at elected packed.
                    if let Some(probe_plan) = ranks[r_idx].scheduler.plan_speculative_shape(
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        max_packed,
                    ) {
                        let lanes_n = probe_plan.lanes.len();
                        let mut confs = Vec::with_capacity(lanes_n);
                        for l in &probe_plan.lanes {
                            let lane_id = ranks[r_idx]
                                .live
                                .get(&l.request)
                                .map_or(l.request.slot as usize, |m| m.lane);
                            confs.push(sample_lane_confidence(
                                &profile.draft_accept_probs,
                                lane_id,
                                &mut rng,
                            ));
                        }
                        let inputs: Vec<SplitLaneInput<'_>> = probe_plan
                            .lanes
                            .iter()
                            .enumerate()
                            .map(|(i, l)| SplitLaneInput {
                                slot: l.request.slot as usize,
                                generation: l.request.generation as i64,
                                ceiling: l.tokens.max(1),
                                confidence: &confs[i][..draft_tokens],
                            })
                            .collect();
                        let bid = ranks[r_idx].split_depth.build_dp_ep_bid(
                            batch_capacity,
                            token_capacity,
                            draft_tokens,
                            max_packed,
                            &inputs,
                            ladder_packeds,
                        );
                        bids.push(bid);
                        rank_confs[r_idx] = confs;
                        rank_plans[r_idx] = Some(probe_plan);
                    } else {
                        bids.push(DpEpSplitMidpointBid::idle(
                            batch_capacity,
                            token_capacity,
                            draft_tokens,
                            max_packed,
                        ));
                    }
                }

                // Midpoint: live fleet-joint DpEpSplitWorldController election.
                let elected_packed = world_split_ctrl.elect(&bids, wave_step);
                let verifier = ladder.verifier_for_demand(elected_packed);
                let chosen_packed = verifier.packed_token_capacity;

                // Phase 2: execute verify step on all active ranks at `chosen_packed`.
                let mut max_ver_ns: u64 = 0;
                for r_idx in 0..world_size {
                    if rank_plans[r_idx].is_none() {
                        continue;
                    }
                    let Some(mut plan) = ranks[r_idx].scheduler.plan_speculative_shape(
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        chosen_packed,
                    ) else {
                        continue;
                    };
                    let lanes_n = plan.lanes.len();
                    wave_active_lanes += lanes_n;
                    let avg_ctx = ranks[r_idx].avg_context_tokens();
                    let ver_ns = profile.split_verify_gpu_ns(
                        batch_capacity,
                        chosen_packed,
                        avg_ctx,
                        use_narrow_timing,
                    );
                    max_ver_ns = max_ver_ns.max(ver_ns);

                    ranks[r_idx].scheduler.prepare_step_pages(&mut plan)?;
                    let fence = ranks[r_idx].next_fence();
                    ranks[r_idx].scheduler.commit(&plan, fence)?;

                    let slots = ranks[r_idx].max_active_per_rank;
                    let mut recs = vec![CompletionRecord::default(); slots];
                    let sidecar_cols = profile.draft_tokens.clamp(1, 7);
                    let mut conf_rows: Vec<Vec<f32>> = vec![vec![0.0; sidecar_cols]; batch_capacity];
                    let mut outcomes: Vec<SplitLaneOutcome<'_>> = Vec::with_capacity(lanes_n);
                    let mut emitted_rank: usize = 0;

                    // Ensure we have confidence rows for every lane in `plan`.
                    while rank_confs[r_idx].len() < lanes_n {
                        let next_idx = rank_confs[r_idx].len();
                        let sample = sample_lane_confidence(
                            &profile.draft_accept_probs,
                            next_idx,
                            &mut rng,
                        );
                        rank_confs[r_idx].push(sample);
                    }

                    // Distribute `chosen_packed` budget across lanes via greedy survival-probability
                    // frontier (strictly honoring `sum(offered + 1) <= chosen_packed` and
                    // `offered < lane.tokens`).
                    let lane_ceilings: Vec<usize> = plan
                        .lanes
                        .iter()
                        .map(|l| l.tokens.min(token_capacity))
                        .collect();
                    let offered_per_lane = allocate_frontier_drafts(
                        &rank_confs[r_idx][..lanes_n],
                        &lane_ceilings,
                        draft_tokens,
                        chosen_packed,
                    );
                    for (i, lane) in plan.lanes.iter().enumerate() {
                        let c = &rank_confs[r_idx][i];
                        if i < conf_rows.len() {
                            conf_rows[i].copy_from_slice(&c[..draft_tokens]);
                        }
                        let offered_drafts = offered_per_lane[i];
                        let mut acc = 0usize;
                        while acc < offered_drafts {
                            if rng.next_f64() < f64::from(c[acc]) {
                                acc += 1;
                            } else {
                                break;
                            }
                        }
                        let req = ranks[r_idx].scheduler.request(lane.request).unwrap();
                        let prev_gen = req.generated_tokens as usize;
                        let prev_consumed = req.consumed_tokens as usize;
                        let target = ranks[r_idx]
                            .live
                            .get(&lane.request)
                            .map_or(1, |m| m.target_output_tokens);
                        let rem = target.saturating_sub(prev_gen).max(1);
                        let step_emit = (1 + acc)
                            .min(1 + offered_drafts)
                            .min(rem)
                            .min(lane.tokens.max(1));
                        let next_gen = prev_gen + step_emit;
                        let finished = next_gen >= target;
                        emitted_rank += step_emit;

                        recs[lane.request.slot as usize] = build_speculative_record(
                            lane.request.generation,
                            fence,
                            prev_consumed,
                            prev_gen,
                            step_emit,
                            offered_drafts,
                            token_capacity,
                            finished,
                        );
                        if let Some(meta) = ranks[r_idx].live.get_mut(&lane.request)
                            && meta.first_output_ns.is_none()
                        {
                            meta.first_output_ns = Some(now_ns + prop_gpu_ns + ver_ns);
                        }
                        outcomes.push(SplitLaneOutcome {
                            slot: lane.request.slot as usize,
                            generation: lane.request.generation as i64,
                            offered: offered_drafts,
                            accepted: step_emit.saturating_sub(1),
                            confidence: &rank_confs[r_idx][i][..draft_tokens],
                            survival: None,
                        });
                    }

                    let total_gpu = prop_gpu_ns + ver_ns;
                    let timing = make_timing(r_idx, total_gpu, total_gpu);
                    ranks[r_idx]
                        .scheduler
                        .complete_packed_round(fence, &recs, timing, &conf_rows)?;
                    let wall_us = (total_gpu / 1_000).max(1);
                    ranks[r_idx].split_depth.observe_round(
                        use_narrow_timing,
                        batch_capacity,
                        token_capacity,
                        draft_tokens,
                        chosen_packed,
                        wall_us,
                        true,
                        emitted_rank,
                        &outcomes,
                    );
                    world_split_ctrl.record_outcome(
                        r_idx,
                        DpEpSplitRankOutcome {
                            wave_step,
                            batch: batch_capacity,
                            token_capacity,
                            draft_tokens,
                            packed: chosen_packed,
                            submitted_lanes: lanes_n,
                            emitted_tokens: emitted_rank,
                            wall_us,
                            steady: true,
                        },
                    );
                    stats.fleet_emitted_tokens += emitted_rank as u64;
                    stats.fleet_decode_lane_rounds += lanes_n as u64;
                    did_decode[r_idx] = true;
                }

                wave_gpu_ns = prop_gpu_ns + max_ver_ns;
                let shape_key = if use_narrow_timing {
                    stats.narrow_waves += 1;
                    stats.narrow_gpu_ns += wave_gpu_ns;
                    format!("narrow-split-b{batch_capacity}-p{chosen_packed}")
                } else {
                    stats.spec_waves += 1;
                    stats.spec_gpu_ns += wave_gpu_ns;
                    format!("wide-split-b{batch_capacity}-p{chosen_packed}")
                };
                *stats.shape_counts.entry(shape_key.clone()).or_insert(0) += 1;
                *stats.shape_gpu_ns.entry(shape_key).or_insert(0) += wave_gpu_ns;
            }

            DpEpWaveDecision::HeteroSplit {
                batch_capacity,
                token_capacity,
                draft_tokens,
                actions,
                ..
            } => {
                wave_had_prefill = actions
                    .iter()
                    .any(|a| matches!(a, DpEpRankAction::Prefill { .. }));
                wave_prefill_class = wave_had_prefill.then_some(CollectiveClass::FullMainOnly);
                let prop_gpu_ns =
                    profile.split_proposal_gpu_ns(batch_capacity, draft_tokens, false);
                let mut phase2_max_ns: u64 = 0;
                for (r_idx, action) in actions.iter().enumerate() {
                    let offered_multi_token_decode = proposals[r_idx].split_decode.is_some()
                        || proposals[r_idx]
                            .decode
                            .is_some_and(|d| catalog.graph(d.graph_index).token_capacity > 1);
                    match *action {
                        DpEpRankAction::Prefill { graph_index, packed } => {
                            let (dur, ran) = execute_prefill_on_rank(
                                &mut ranks[r_idx],
                                &catalog,
                                graph_index,
                                packed,
                                &mut cached_plans[r_idx],
                                &profile,
                                false,
                                now_ns + prop_gpu_ns,
                                &mut wave_active_lanes,
                                &mut stats.fleet_emitted_tokens,
                            )?;
                            did_prefill[r_idx] = ran;
                            phase2_max_ns = phase2_max_ns.max(dur);
                        }
                        DpEpRankAction::SplitVerify { verify_budget } => {
                            let ladder = catalog
                                .split_ladder(false, batch_capacity, token_capacity, draft_tokens)
                                .ok_or("hetero split ladder missing")?;
                            let entry = ladder.verifier_for_demand_capped(
                                verify_budget,
                                verify_budget,
                            );
                            let packed_cap = entry
                                .map_or(verify_budget, |e| e.packed_token_capacity);
                            let (dur, ran) = execute_spec_verify_on_rank(
                                &mut ranks[r_idx],
                                batch_capacity,
                                token_capacity,
                                draft_tokens,
                                packed_cap,
                                &profile,
                                false,
                                now_ns + prop_gpu_ns,
                                &mut rng,
                                &mut wave_active_lanes,
                                &mut stats.fleet_emitted_tokens,
                                &mut stats.fleet_decode_lane_rounds,
                            )?;
                            did_decode[r_idx] = ran;
                            phase2_max_ns = phase2_max_ns.max(dur);
                        }
                        DpEpRankAction::SpecWidthOne { graph_index }
                        | DpEpRankAction::Decode { graph_index } => {
                            let g = catalog.graph(graph_index);
                            let (dur, ran) = execute_spec_verify_on_rank(
                                &mut ranks[r_idx],
                                g.batch_capacity,
                                g.token_capacity,
                                g.draft_tokens,
                                g.packed_token_capacity.max(g.batch_capacity),
                                &profile,
                                false,
                                now_ns + prop_gpu_ns,
                                &mut rng,
                                &mut wave_active_lanes,
                                &mut stats.fleet_emitted_tokens,
                                &mut stats.fleet_decode_lane_rounds,
                            )?;
                            did_decode[r_idx] = ran;
                            used_width_one_fallback[r_idx] =
                                matches!(*action, DpEpRankAction::SpecWidthOne { .. })
                                    && offered_multi_token_decode;
                            phase2_max_ns = phase2_max_ns.max(dur);
                        }
                        DpEpRankAction::ZeroLive { .. } => {}
                    }
                }
                wave_gpu_ns = prop_gpu_ns + phase2_max_ns;
                stats.hetero_split_waves += 1;
                stats.spec_waves += 1;
                stats.spec_gpu_ns += wave_gpu_ns;
                *stats
                    .shape_counts
                    .entry(format!("hetero-split-b{batch_capacity}"))
                    .or_insert(0) += 1;
                *stats
                    .shape_gpu_ns
                    .entry(format!("hetero-split-b{batch_capacity}"))
                    .or_insert(0) += wave_gpu_ns;
            }

            DpEpWaveDecision::Hetero { class, actions } => {
                let mut max_ns: u64 = 0;
                wave_had_prefill = actions
                    .iter()
                    .any(|a| matches!(a, DpEpRankAction::Prefill { .. }));
                wave_prefill_class = wave_had_prefill.then_some(class);
                for (r_idx, action) in actions.iter().enumerate() {
                    let offered_multi_token_decode = proposals[r_idx].split_decode.is_some()
                        || proposals[r_idx]
                            .decode
                            .is_some_and(|d| catalog.graph(d.graph_index).token_capacity > 1);
                    match *action {
                        DpEpRankAction::Prefill { graph_index, packed } => {
                            let (dur, ran) = execute_prefill_on_rank(
                                &mut ranks[r_idx],
                                &catalog,
                                graph_index,
                                packed,
                                &mut cached_plans[r_idx],
                                &profile,
                                use_narrow_timing,
                                now_ns,
                                &mut wave_active_lanes,
                                &mut stats.fleet_emitted_tokens,
                            )?;
                            did_prefill[r_idx] = ran;
                            max_ns = max_ns.max(dur);
                        }
                        DpEpRankAction::SpecWidthOne { graph_index }
                        | DpEpRankAction::Decode { graph_index } => {
                            let g = catalog.graph(graph_index);
                            let (dur, ran) = execute_spec_verify_on_rank(
                                &mut ranks[r_idx],
                                g.batch_capacity,
                                g.token_capacity,
                                g.draft_tokens,
                                g.packed_token_capacity.max(g.batch_capacity),
                                &profile,
                                use_narrow_timing,
                                now_ns,
                                &mut rng,
                                &mut wave_active_lanes,
                                &mut stats.fleet_emitted_tokens,
                                &mut stats.fleet_decode_lane_rounds,
                            )?;
                            did_decode[r_idx] = ran;
                            used_width_one_fallback[r_idx] =
                                matches!(*action, DpEpRankAction::SpecWidthOne { .. })
                                    && offered_multi_token_decode;
                            max_ns = max_ns.max(dur);
                        }
                        DpEpRankAction::SplitVerify { .. } | DpEpRankAction::ZeroLive { .. } => {}
                    }
                }
                wave_gpu_ns = max_ns;
                stats.hetero_dense_waves += 1;
                if wave_had_prefill {
                    stats.prefill_waves += 1;
                    stats.prefill_gpu_ns += wave_gpu_ns;
                } else {
                    stats.spec_waves += 1;
                    stats.spec_gpu_ns += wave_gpu_ns;
                }
                *stats
                    .shape_counts
                    .entry("hetero-wave".to_string())
                    .or_insert(0) += 1;
                *stats
                    .shape_gpu_ns
                    .entry("hetero-wave".to_string())
                    .or_insert(0) += wave_gpu_ns;
            }

            DpEpWaveDecision::Homogeneous { graph_index } => {
                let g = catalog.graph(graph_index);
                let mut max_ns: u64 = 0;
                if g.kind.is_prefill() {
                    wave_had_prefill = true;
                    wave_prefill_class = Some(g.collective_class);
                    let packed = g.packed_prefill;
                    for (r_idx, r) in ranks.iter_mut().enumerate() {
                        let (dur, ran) = execute_prefill_on_rank(
                            r,
                            &catalog,
                            graph_index,
                            packed,
                            &mut cached_plans[r_idx],
                            &profile,
                            use_narrow_timing,
                            now_ns,
                            &mut wave_active_lanes,
                            &mut stats.fleet_emitted_tokens,
                        )?;
                        did_prefill[r_idx] = ran;
                        max_ns = max_ns.max(dur);
                    }
                    wave_gpu_ns = max_ns;
                    if use_narrow_timing {
                        stats.narrow_waves += 1;
                        stats.narrow_gpu_ns += wave_gpu_ns;
                    } else {
                        stats.prefill_waves += 1;
                        stats.prefill_gpu_ns += wave_gpu_ns;
                    }
                    let prefix = if use_narrow_timing { "narrow-" } else { "" };
                    let key = if packed {
                        format!("{prefix}packed-prefill-b{}-p{}", g.batch_capacity, g.packed_token_capacity)
                    } else {
                        format!("{prefix}prefill-{}", g.token_capacity)
                    };
                    *stats.shape_counts.entry(key.clone()).or_insert(0) += 1;
                    *stats.shape_gpu_ns.entry(key).or_insert(0) += wave_gpu_ns;
                } else {
                    for (r_idx, r) in ranks.iter_mut().enumerate() {
                        let (dur, ran) = execute_spec_verify_on_rank(
                            r,
                            g.batch_capacity,
                            g.token_capacity,
                            g.draft_tokens,
                            g.packed_token_capacity.max(g.batch_capacity),
                            &profile,
                            use_narrow_timing,
                            now_ns,
                            &mut rng,
                            &mut wave_active_lanes,
                            &mut stats.fleet_emitted_tokens,
                            &mut stats.fleet_decode_lane_rounds,
                        )?;
                        did_decode[r_idx] = ran;
                        max_ns = max_ns.max(dur);
                    }
                    wave_gpu_ns = max_ns;
                    let prefix = if use_narrow_timing {
                        stats.narrow_waves += 1;
                        stats.narrow_gpu_ns += wave_gpu_ns;
                        "narrow-"
                    } else {
                        stats.spec_waves += 1;
                        stats.spec_gpu_ns += wave_gpu_ns;
                        ""
                    };
                    let key = format!("{prefix}spec-b{}x{}", g.batch_capacity, g.token_capacity);
                    *stats.shape_counts.entry(key.clone()).or_insert(0) += 1;
                    *stats.shape_gpu_ns.entry(key).or_insert(0) += wave_gpu_ns;
                }
            }

            DpEpWaveDecision::ReturnToNarrow | DpEpWaveDecision::Idle | DpEpWaveDecision::Stop => {}
        }

        update_rank_fairness_counters(
            &mut ranks,
            &catalog,
            &proposals,
            &did_prefill,
            &did_decode,
            &used_width_one_fallback,
            wave_had_prefill,
            wave_prefill_class,
        );

        // Model mid-wave `Wide -> Narrow` downshift hysteresis matching `dp_ep.rs`:
        // after `WIDE_DOWNSHIFT_COOLDOWN_WAVES` Wide waves, `WIDE_DOWNSHIFT_HYSTERESIS_WAVES`
        // consecutive decode-only low-occupancy waves (`<= narrow_max_fleet`) return to Narrow.
        if narrow_max_fleet > 0 && !in_narrow_mode {
            wide_waves_since_escalate = wide_waves_since_escalate.saturating_add(1);
            let post_fleet_live: usize = ranks.iter().map(|r| r.live.len() + r.pending.len()).sum();
            let eligible_low_occ = !wave_had_prefill
                && post_fleet_live > 0
                && post_fleet_live <= narrow_max_fleet
                && wide_waves_since_escalate >= WIDE_DOWNSHIFT_COOLDOWN_WAVES;
            if eligible_low_occ {
                wide_low_occ_streak = wide_low_occ_streak.saturating_add(1);
                if wide_low_occ_streak >= WIDE_DOWNSHIFT_HYSTERESIS_WAVES {
                    in_narrow_mode = true;
                    stats.mode_transitions_to_narrow += 1;
                    wide_waves_since_escalate = 0;
                    wide_low_occ_streak = 0;
                }
            } else {
                wide_low_occ_streak = 0;
            }
        }

        let host_ns = profile.host_overhead_ns(wave_active_lanes);
        stats.host_overhead_ns += host_ns;
        now_ns = now_ns.saturating_add(wave_gpu_ns).saturating_add(host_ns);
        for r in &mut ranks {
            r.scheduler.advance_to(now_ns)?;
        }
        if !in_window && now_ns >= next_warm_sample_ns {
            let snap = snapshot_fleet_cache(&ranks);
            let dt_s = ((now_ns.saturating_sub(last_warm_sample_ns)) as f64 / 1e9).max(1e-6);
            let slice = &warm_turns[last_warm_turn_idx..];
            let pf_toks: u64 = slice.iter().map(|t| t.uncached_tokens as u64).sum();
            let gen_toks: u64 = slice.iter().map(|t| t.output_tokens as u64).sum();
            let mut ttfts: Vec<f64> = slice.iter().map(|t| t.ttft_ms).collect();
            let backing_pct = if snap.kv_capacity_pages > 0 {
                (snap.snapshot_backing_pages as f64) * 100.0 / (snap.kv_capacity_pages as f64)
            } else {
                0.0
            };
            warm_minutes.push(WarmMinuteSample {
                minute: warm_minutes.len() + 1,
                elapsed_s: (now_ns as f64) / 1e9,
                prefill_tok_s: (pf_toks as f64) / dt_s,
                gen_tok_s: (gen_toks as f64) / dt_s,
                turns_completed: slice.len(),
                ttft_p50_ms: percentile(&mut ttfts, 0.50),
                ttft_p95_ms: percentile(&mut ttfts, 0.95),
                active_lanes: ranks.iter().map(|r| r.live.len()).sum(),
                pending_lanes: ranks.iter().map(|r| r.pending.len()).sum(),
                kv_free_pct: snap.kv_free_pct,
                snapshot_backing_pct: backing_pct,
                evictions_delta: snap
                    .snapshot_evictions
                    .saturating_sub(last_warm_evictions),
            });
            last_warm_sample_ns = now_ns;
            last_warm_turn_idx = warm_turns.len();
            last_warm_evictions = snap.snapshot_evictions;
            while next_warm_sample_ns <= now_ns {
                next_warm_sample_ns = next_warm_sample_ns.saturating_add(60_000_000_000);
            }
        } else if in_window && now_ns >= next_window_sample_ns {
            let snap = snapshot_fleet_cache(&ranks);
            let dt_s = ((now_ns.saturating_sub(last_window_sample_ns)) as f64 / 1e9).max(1e-6);
            let slice: Vec<&TurnRecord> = window_turns[last_window_turn_idx..]
                .iter()
                .filter(|t| !t.over_window)
                .collect();
            let pf_toks: u64 = slice.iter().map(|t| t.uncached_tokens as u64).sum();
            let gen_toks: u64 = slice.iter().map(|t| t.output_tokens as u64).sum();
            let mut ttfts: Vec<f64> = slice.iter().map(|t| t.ttft_ms).collect();
            let backing_pct = if snap.kv_capacity_pages > 0 {
                (snap.snapshot_backing_pages as f64) * 100.0 / (snap.kv_capacity_pages as f64)
            } else {
                0.0
            };
            window_minutes.push(WarmMinuteSample {
                minute: window_minutes.len() + 1,
                elapsed_s: (now_ns.saturating_sub(window_open_ns) as f64) / 1e9,
                prefill_tok_s: (pf_toks as f64) / dt_s,
                gen_tok_s: (gen_toks as f64) / dt_s,
                turns_completed: slice.len(),
                ttft_p50_ms: percentile(&mut ttfts, 0.50),
                ttft_p95_ms: percentile(&mut ttfts, 0.95),
                active_lanes: ranks.iter().map(|r| r.live.len()).sum(),
                pending_lanes: ranks.iter().map(|r| r.pending.len()).sum(),
                kv_free_pct: snap.kv_free_pct,
                snapshot_backing_pct: backing_pct,
                evictions_delta: snap
                    .snapshot_evictions
                    .saturating_sub(last_window_evictions),
            });
            last_window_sample_ns = now_ns;
            last_window_turn_idx = window_turns.len();
            last_window_evictions = snap.snapshot_evictions;
            while next_window_sample_ns <= now_ns {
                next_window_sample_ns = next_window_sample_ns.saturating_add(60_000_000_000);
            }
        }
    }
    if iterations >= max_iterations {
        return Err(format!(
            "simulation hit safety iteration cap ({max_iterations}) before completing window"
        )
        .into());
    }

    let cache_at_close = snapshot_fleet_cache(&ranks);
    if in_window && (now_ns > last_window_sample_ns || window_turns.len() > last_window_turn_idx) {
        let slice: Vec<&TurnRecord> = window_turns[last_window_turn_idx..]
            .iter()
            .filter(|t| !t.over_window)
            .collect();
        if !slice.is_empty() {
            let dt_s = ((now_ns.saturating_sub(last_window_sample_ns)) as f64 / 1e9).max(1e-6);
            let pf_toks: u64 = slice.iter().map(|t| t.uncached_tokens as u64).sum();
            let gen_toks: u64 = slice.iter().map(|t| t.output_tokens as u64).sum();
            let mut ttfts: Vec<f64> = slice.iter().map(|t| t.ttft_ms).collect();
            let backing_pct = if cache_at_close.kv_capacity_pages > 0 {
                (cache_at_close.snapshot_backing_pages as f64) * 100.0
                    / (cache_at_close.kv_capacity_pages as f64)
            } else {
                0.0
            };
            window_minutes.push(WarmMinuteSample {
                minute: window_minutes.len() + 1,
                elapsed_s: (now_ns.saturating_sub(window_open_ns) as f64) / 1e9,
                prefill_tok_s: (pf_toks as f64) / dt_s,
                gen_tok_s: (gen_toks as f64) / dt_s,
                turns_completed: slice.len(),
                ttft_p50_ms: percentile(&mut ttfts, 0.50),
                ttft_p95_ms: percentile(&mut ttfts, 0.95),
                active_lanes: ranks.iter().map(|r| r.live.len()).sum(),
                pending_lanes: ranks.iter().map(|r| r.pending.len()).sum(),
                kv_free_pct: cache_at_close.kv_free_pct,
                snapshot_backing_pct: backing_pct,
                evictions_delta: cache_at_close
                    .snapshot_evictions
                    .saturating_sub(last_window_evictions),
            });
        }
    }
    let warm_wall_s = (window_open_ns as f64) / 1e9;
    let actual_window_s = if in_window {
        (now_ns.saturating_sub(window_open_ns) as f64) / 1e9
    } else {
        0.0
    };

    let warm_summary = summarize_warm(
        warm_wall_s,
        &warm_turns,
        &warm_waves,
        cache_at_open.clone(),
        warm_minutes,
    );
    let window_summary = summarize_window(
        actual_window_s.max(1e-6),
        &window_turns,
        &window_waves,
        &cache_at_open,
        cache_at_close,
        window_minutes,
    );

    Ok(SimReport {
        hardware_profile: profile.name.to_string(),
        world_size,
        concurrency: peak_concurrency,
        max_concurrency_per_rank: max_active_per_rank,
        warm_turns_target: cfg.warm_turns_per_trace,
        window_seconds: effective_window_seconds,
        seed: cfg.seed,
        output_scale: cfg.output_scale,
        split_spec_enabled: cfg.enable_split_spec,
        narrow_enabled: cfg.enable_narrow,
        coalesce_enabled: cfg.enable_coalesce,
        host_kv_gib_per_rank: cfg.host_kv_gib,
        host_kv_shared: cfg.host_kv_shared,
        wall_compute_ms: wall_t0.elapsed().as_secs_f64() * 1_000.0,
        boot_cache,
        warm: warm_summary,
        window: window_summary,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_prefill_on_rank(
    rank: &mut RankState,
    catalog: &DpEpCatalog,
    graph_index: usize,
    packed: bool,
    cached_plans: &mut crate::server::runtime::dp_ep_runtime::CachedPrefillPlans,
    profile: &HardwareProfile,
    narrow: bool,
    step_start_ns: u64,
    wave_active_lanes: &mut usize,
    fleet_emitted_tokens: &mut u64,
) -> Result<(u64, bool)> {
    let g = catalog.graph(graph_index);
    let maybe_plan = cached_plans
        .take_for_graph(graph_index, &rank.scheduler)
        .or_else(|| {
            if packed {
                rank.scheduler
                    .plan_packed_prefill_for_proposal(
                        g.kind,
                        g.batch_capacity,
                        g.token_capacity,
                        g.packed_token_capacity,
                    )
                    .map(|p| p.into_scheduled_plan(&rank.scheduler))
            } else {
                rank.scheduler
                    .plan_single_prefill_for_proposal(g.kind, g.token_capacity)
                    .map(|p| p.into_scheduled_plan(&rank.scheduler))
            }
        });

    let Some(mut plan) = maybe_plan else {
        return Ok((0, false));
    };
    let active_lanes = plan.lanes.len();
    let active_tokens: usize = plan.lanes.iter().map(|l| l.tokens).sum();
    *wave_active_lanes += active_lanes;
    let avg_ctx = rank.avg_context_tokens();
    let dur_ns = profile.prefill_gpu_ns(active_tokens, active_lanes, avg_ctx, narrow);

    rank.scheduler.prepare_step_pages(&mut plan)?;
    let fence = rank.next_fence();
    rank.scheduler.commit(&plan, fence)?;

    let slots = rank.max_active_per_rank;
    let mut recs = vec![CompletionRecord::default(); slots];
    for lane in &plan.lanes {
        if let Ok(req) = rank.scheduler.request(lane.request) {
            let next_consumed = (lane.start_position as usize) + lane.tokens;
            let prompt_len = rank
                .live
                .get(&lane.request)
                .map_or(next_consumed, |m| m.prompt_tokens);
            let reached_prompt_end = next_consumed >= prompt_len;
            let target = rank
                .live
                .get(&lane.request)
                .map_or(1, |m| m.target_output_tokens);
            let emitted = if reached_prompt_end && g.kind == GraphKind::TerminalPrefill {
                1usize
            } else {
                0usize
            };
            let next_gen = (req.generated_tokens as usize) + emitted;
            let finished = reached_prompt_end && next_gen >= target;
            if emitted > 0 {
                *fleet_emitted_tokens += emitted as u64;
                if let Some(meta) = rank.live.get_mut(&lane.request)
                    && meta.first_output_ns.is_none()
                {
                    meta.first_output_ns = Some(step_start_ns + dur_ns);
                }
            }
            recs[lane.request.slot as usize] = CompletionRecord {
                generation: lane.request.generation as i64,
                submission_sequence: fence.0 as i64,
                consumed_tokens: next_consumed as i64,
                generated_tokens: next_gen as i64,
                token_id: if emitted > 0 { 1000 } else { -1 },
                status: if finished { 2 } else { 1 },
                error_code: 0,
                reserved: 0,
                vector: None,
            };
        }
    }
    let timing = make_timing(rank.rank, dur_ns, dur_ns);
    rank.scheduler.complete(fence, &recs, timing)?;
    Ok((dur_ns, true))
}

#[allow(clippy::too_many_arguments)]
fn execute_spec_verify_on_rank(
    rank: &mut RankState,
    batch_capacity: usize,
    token_capacity: usize,
    draft_tokens: usize,
    packed_token_capacity: usize,
    profile: &HardwareProfile,
    narrow: bool,
    step_start_ns: u64,
    rng: &mut SimRng,
    wave_active_lanes: &mut usize,
    fleet_emitted_tokens: &mut u64,
    fleet_decode_lane_rounds: &mut u64,
) -> Result<(u64, bool)> {
    let Some(mut plan) = rank.scheduler.plan_speculative_shape(
        batch_capacity,
        token_capacity,
        draft_tokens,
        packed_token_capacity,
    ) else {
        return Ok((0, false));
    };
    let lanes_n = plan.lanes.len();
    *wave_active_lanes += lanes_n;
    let avg_ctx = rank.avg_context_tokens();
    let dur_ns = if token_capacity <= 1 {
        profile.width_one_decode_gpu_ns(batch_capacity, avg_ctx, narrow)
    } else {
        profile.split_verify_gpu_ns(batch_capacity, packed_token_capacity, avg_ctx, narrow)
    };

    rank.scheduler.prepare_step_pages(&mut plan)?;
    let fence = rank.next_fence();
    rank.scheduler.commit(&plan, fence)?;

    let slots = rank.max_active_per_rank;
    let mut recs = vec![CompletionRecord::default(); slots];
    let mut rem_draft_budget = packed_token_capacity.saturating_sub(lanes_n);
    let avg_draft_share = (packed_token_capacity / lanes_n.max(1))
        .saturating_sub(1)
        .min(draft_tokens);
    let sidecar_cols = profile.draft_tokens.clamp(1, 7);
    let mut conf_rows: Vec<Vec<f32>> = vec![vec![0.0; sidecar_cols]; batch_capacity];

    for (i, lane) in plan.lanes.iter().enumerate() {
        let req = rank.scheduler.request(lane.request).unwrap();
        let prev_gen = req.generated_tokens as usize;
        let prev_consumed = req.consumed_tokens as usize;
        let target = rank
            .live
            .get(&lane.request)
            .map_or(1, |m| m.target_output_tokens);
        let lane_id = rank
            .live
            .get(&lane.request)
            .map_or(lane.request.slot as usize, |m| m.lane);
        let max_lane_drafts = lane
            .tokens
            .saturating_sub(1)
            .min(token_capacity.saturating_sub(1))
            .min(draft_tokens);
        let offered = avg_draft_share.min(max_lane_drafts).min(rem_draft_budget);
        rem_draft_budget = rem_draft_budget.saturating_sub(offered);
        let c = sample_lane_confidence(&profile.draft_accept_probs, lane_id, rng);
        if draft_tokens > 0 && i < conf_rows.len() {
            conf_rows[i].copy_from_slice(&c[..draft_tokens]);
        }
        let mut acc = 0usize;
        while acc < offered {
            if rng.next_f64() < f64::from(c[acc]) {
                acc += 1;
            } else {
                break;
            }
        }
        let rem = target.saturating_sub(prev_gen).max(1);
        let step_emit = (1 + acc)
            .min(1 + offered)
            .min(rem)
            .min(lane.tokens.max(1));
        let next_gen = prev_gen + step_emit;
        let finished = next_gen >= target;
        *fleet_emitted_tokens += step_emit as u64;
        if let Some(meta) = rank.live.get_mut(&lane.request)
            && meta.first_output_ns.is_none()
        {
            meta.first_output_ns = Some(step_start_ns + dur_ns);
        }
        recs[lane.request.slot as usize] = build_speculative_record(
            lane.request.generation,
            fence,
            prev_consumed,
            prev_gen,
            step_emit,
            offered,
            token_capacity,
            finished,
        );
    }

    *fleet_decode_lane_rounds += lanes_n as u64;
    let timing = make_timing(rank.rank, dur_ns, dur_ns);
    if draft_tokens > 0 && packed_token_capacity > 0 {
        rank.scheduler
            .complete_packed_round(fence, &recs, timing, &conf_rows)?;
    } else {
        rank.scheduler.complete(fence, &recs, timing)?;
    }
    Ok((dur_ns, true))
}

#[cfg(test)]
mod wide_selector_parity_tests {
    use super::*;

    fn admit_and_init_prompt(rank: &mut RankState, tokens: Vec<u32>) -> RequestHandle {
        let h = rank
            .scheduler
            .admit(RequestSpec {
                prompt: tokens,
                message_boundaries: Vec::new(),
                conditioning: Vec::new(),
                max_new_tokens: 16,
                grammar_constrained: false,
                prompt_logprobs: false,
                growable_output: true,
                preserve_message_anchor: false,
            })
            .expect("admit prompt");
        while let Some(mut plan) = rank.scheduler.plan_rank_local() {
            rank.scheduler.prepare_step_pages(&mut plan).unwrap();
            let fence = rank.next_fence();
            rank.scheduler.commit(&plan, fence).unwrap();
            let recs = state_completion_records(&rank.scheduler, rank.max_active_per_rank, &plan, fence);
            rank.scheduler
                .complete(fence, &recs, make_timing(rank.rank, 100_000, 100_000))
                .unwrap();
        }
        h
    }

    #[test]
    fn build_wide_proposal_matches_live_dp_ep_runtime_selector_under_wide_packed_churn() {
        let profile = HardwareProfile::dsv41_export1f_240w();
        let (manifest, catalog) = profile
            .build_manifest_and_catalog_with_options(true, false, true)
            .expect("wide packed catalog");
        let mut rank = RankState::new(0, &profile, &manifest, 32, 8_192, 64, None, false, None)
            .expect("rank state");
        assert_eq!(rank.prefill_chunk_size, profile.prefill_chunk_size);

        // Advance 6 short prompts into active decode so joiner_cap=2048 is active.
        for s in 0..6u32 {
            let prompt: Vec<u32> = (0..128).map(|k| 10 + ((s * 31 + k) % 240)).collect();
            admit_and_init_prompt(&mut rank, prompt);
            let plan = rank
                .scheduler
                .plan_single_prefill_for_proposal(GraphKind::TerminalPrefill, 512)
                .unwrap()
                .into_scheduled_plan(&rank.scheduler);
            let mut plan = plan;
            rank.scheduler.prepare_step_pages(&mut plan).unwrap();
            let fence = rank.next_fence();
            rank.scheduler.commit(&plan, fence).unwrap();
            let mut recs = vec![CompletionRecord::default(); rank.max_active_per_rank];
            for lane in &plan.lanes {
                recs[lane.request.slot as usize] = CompletionRecord {
                    generation: lane.request.generation as i64,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: (lane.start_position as usize + lane.tokens) as i64,
                    generated_tokens: 1,
                    token_id: 7,
                    status: 1,
                    ..Default::default()
                };
            }
            rank.scheduler
                .complete(fence, &recs, make_timing(0, 10_000_000, 10_000_000))
                .unwrap();
        }

        // 1. Admit 4 pure cold 8,192-token prompts:
        //    - `EncoderOnly` uncaps to 4,096 when >= 2 encoder lanes queue,
        //    - `FullMainOnly` stays capped to <= 2,048 single-lane (rejecting 0-completion packed).
        for s in 10..14u32 {
            let prompt: Vec<u32> = (0..8_192).map(|k| 10 + ((s * 37 + k) % 240)).collect();
            admit_and_init_prompt(&mut rank, prompt);
        }
        let cold_summary = rank.scheduler.dp_ep_ready_summary();
        let (live_primary, live_alt) =
            crate::server::runtime::dp_ep_runtime::select_wide_prefill_proposals_for_scheduler(
                &rank.scheduler,
                profile.prefill_chunk_size,
                &catalog,
                cold_summary,
            );
        let sim_cold = build_wide_proposal(&rank, &catalog, 8, true);
        assert_eq!(sim_cold.prefill, live_primary);
        assert_eq!(sim_cold.alt_prefill, live_alt);
        let primary = sim_cold.prefill.expect("cold primary proposal");
        assert!(!primary.packed, "pure cold backlog must not pick 0-completion packed TerminalPrefill");
        assert_eq!(
            catalog.graph(primary.graph_index).collective_class,
            crate::execution::CollectiveClass::EncoderOnly,
            "pure cold encoder-only queue must propose EncoderOnly primary"
        );
        assert_eq!(primary.work_tokens, 4_096, "encoder backlog >= 2 must uncap to 4096");

        // 2. Admit 2 warm 300-token prompts alongside the 4 cold prompts (6 decoders >= 6 prefills):
        //    `build_wide_proposal` must match live `select_wide_prefill_proposals_for_scheduler`
        //    bit-for-bit, choosing `packed-terminal-prefill-b4-w512-p2048` (2 completions, <=2048)
        //    as `FullMainOnly` primary and 4,096 `EncoderOnly` as `alt_prefill`.
        for s in 20..22u32 {
            let prompt: Vec<u32> = (0..300).map(|k| 10 + ((s * 43 + k) % 240)).collect();
            admit_and_init_prompt(&mut rank, prompt);
        }
        let mixed_summary = rank.scheduler.dp_ep_ready_summary();
        let (live_mixed_p, live_mixed_a) =
            crate::server::runtime::dp_ep_runtime::select_wide_prefill_proposals_for_scheduler(
                &rank.scheduler,
                profile.prefill_chunk_size,
                &catalog,
                mixed_summary,
            );
        let sim_mixed = build_wide_proposal(&rank, &catalog, 8, true);
        assert_eq!(sim_mixed.prefill, live_mixed_p);
        assert_eq!(sim_mixed.alt_prefill, live_mixed_a);
        let fm = sim_mixed.prefill.expect("mixed FullMainOnly primary");
        assert!(fm.packed);
        assert_eq!(
            manifest.graphs[fm.graph_index].name,
            "packed-terminal-prefill-b4-w512-p2048",
            "trace_sim must match live completion-tier and joiner_cap selection"
        );
        assert!(fm.work_tokens <= 2_048);
        let enc = sim_mixed.alt_prefill.expect("mixed EncoderOnly alt");
        assert_eq!(enc.work_tokens, 4_096);

        // 3. Configured `profile.prefill_chunk_size` must flow into `build_wide_proposal`
        //    directly rather than being re-derived from catalog max graph capacity (4,096):
        //    configure a 2,048-token chunk profile and pass BOTH its matching 2k catalog and
        //    the wider 4k-capable `catalog` to confirm `rank_2k.prefill_chunk_size` (2,048)
        //    drives `select_wide_prefill_proposals_for_scheduler`.
        let mut profile_2k = profile.clone();
        profile_2k.prefill_chunk_size = 2_048;
        let (manifest_2k, catalog_2k) = profile_2k
            .build_manifest_and_catalog_with_options(true, false, true)
            .expect("2k wide packed catalog");
        let mut rank_2k = RankState::new(0, &profile_2k, &manifest_2k, 32, 8_192, 64, None, false, None)
            .expect("2k chunk rank state");
        assert_eq!(rank_2k.prefill_chunk_size, 2_048);
        for s in 30..34u32 {
            let prompt: Vec<u32> = (0..8_192).map(|k| 10 + ((s * 47 + k) % 240)).collect();
            admit_and_init_prompt(&mut rank_2k, prompt);
        }
        let summary_2k = rank_2k.scheduler.dp_ep_ready_summary();
        let sim_2k = build_wide_proposal(&rank_2k, &catalog_2k, 8, true);
        let (live_2k_p, live_2k_a) =
            crate::server::runtime::dp_ep_runtime::select_wide_prefill_proposals_for_scheduler(
                &rank_2k.scheduler,
                2_048,
                &catalog_2k,
                summary_2k,
            );
        assert_eq!(sim_2k.prefill, live_2k_p);
        assert_eq!(sim_2k.alt_prefill, live_2k_a);
        let enc_2k = sim_2k.prefill.expect("2k configured chunk primary");
        assert_eq!(
            catalog_2k.graph(enc_2k.graph_index).collective_class,
            crate::execution::CollectiveClass::EncoderOnly
        );
        assert_eq!(
            enc_2k.work_tokens, 2_048,
            "build_wide_proposal must honor configured profile.prefill_chunk_size (2,048)"
        );
        assert_eq!(
            manifest_2k.graphs[enc_2k.graph_index].token_capacity, 2_048,
            "configured prefill_chunk_size = 2,048 must select the 2,048-token graph rather than 4,096"
        );
        // Even when evaluated against the 4,096-capable `catalog`, `build_wide_proposal` uses
        // `rank_2k.prefill_chunk_size` (2,048) instead of deriving 4,096 from `catalog`.
        let sim_2k_on_4k_cat = build_wide_proposal(&rank_2k, &catalog, 8, true);
        let (live_2k_on_4k_p, live_2k_on_4k_a) =
            crate::server::runtime::dp_ep_runtime::select_wide_prefill_proposals_for_scheduler(
                &rank_2k.scheduler,
                2_048,
                &catalog,
                summary_2k,
            );
        assert_eq!(sim_2k_on_4k_cat.prefill, live_2k_on_4k_p);
        assert_eq!(sim_2k_on_4k_cat.alt_prefill, live_2k_on_4k_a);
        let enc_2k_on_4k = sim_2k_on_4k_cat
            .prefill
            .expect("2k chunk rank evaluated on 4k catalog");
        assert_eq!(enc_2k_on_4k.work_tokens, 2_048);
        assert_eq!(manifest.graphs[enc_2k_on_4k.graph_index].token_capacity, 2_048);
    }

    #[test]
    fn build_wide_proposal_surfaces_live_kv_pages_and_prefill_spans() {
        let profile = HardwareProfile::dsv41_export1f_240w();
        let (manifest, catalog) = profile
            .build_manifest_and_catalog_with_options(true, false, false)
            .expect("manifest and catalog");
        let mut rank = RankState::new(
            0,
            &profile,
            &manifest,
            32,
            2_048,
            64,
            Some(256),
            false,
            None,
        )
        .expect("rank state");

        let usable_cap = rank.usable_kv_pages as usize;
        assert!(
            usable_cap < 2_048,
            "host-snapshot transfer rows must carve usable_kv_pages below raw 2048 (got {usable_cap})"
        );
        let ded_rank = RankState::new(
            0,
            &profile,
            &manifest,
            32,
            2_048,
            64,
            Some(256),
            true,
            None,
        )
        .expect("dedicated rank state");
        assert_eq!(
            ded_rank.usable_kv_pages, 2_048,
            "dedicated unaliased transfer rows must keep all 2048 KV pages usable"
        );
        assert_eq!(
            build_wide_proposal(&ded_rank, &catalog, 8, true).kv_capacity_pages,
            2_048
        );
        let initial_free = rank.scheduler.free_page_count();
        let empty = build_wide_proposal(&rank, &catalog, 8, true);
        assert_eq!(empty.kv_free_pages, initial_free);
        assert_eq!(empty.kv_capacity_pages, usable_cap);
        assert!(!empty.has_prefill_spans);

        let handle = rank
            .scheduler
            .admit(RequestSpec {
                prompt_logprobs: false,
                message_boundaries: Vec::new(),
                prompt: (0..256u32).collect(),
                conditioning: Vec::new(),
                max_new_tokens: 4,
                grammar_constrained: false,
                growable_output: false,
                preserve_message_anchor: false,
            })
            .expect("admit prompt");
        rank.scheduler
            .set_prefill_spans(handle, &[0..32])
            .expect("set prefill spans");

        let post_free = rank.scheduler.free_page_count();
        assert!(
            post_free < initial_free,
            "admitting a prompt must consume KV pages (before={initial_free}, after={post_free})"
        );
        let after = build_wide_proposal(&rank, &catalog, 8, true);
        assert_eq!(after.kv_free_pages, post_free);
        assert_eq!(after.kv_capacity_pages, usable_cap);
        assert!(after.has_prefill_spans);
    }

    #[test]
    fn rank_state_host_snapshot_dedicated_fails_closed_while_carved_falls_back_to_vmm() {
        let profile = HardwareProfile::dsv41_export1f_240w();
        let (mut manifest, _) = profile
            .build_manifest_and_catalog_with_options(true, false, false)
            .expect("manifest");
        // Replace all Snapshot/Restore graphs with a single batch-64 Snapshot and single
        // batch-64 Restore (> MAX_TRANSFER_ROWS = 32), keeping unique shapes so GPU VMM
        // fallback prepares cleanly when `HostSnapshotPlan::plan` returns `None`.
        let mut snap64 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Snapshot)
            .cloned()
            .expect("snapshot template");
        snap64.name = "snapshot64".into();
        snap64.batch_capacity = 64;
        let mut restore64 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Restore)
            .cloned()
            .expect("restore template");
        restore64.name = "restore64".into();
        restore64.batch_capacity = 64;
        manifest
            .graphs
            .retain(|g| !matches!(g.kind, GraphKind::Snapshot | GraphKind::Restore));
        manifest.graphs.push(snap64);
        manifest.graphs.push(restore64);

        // Dedicated mode mirrors `plan_required` and fails closed.
        assert!(
            RankState::new(0, &profile, &manifest, 32, 8_192, 64, Some(512), true, None).is_err(),
            "dedicated host snapshot mode must reject manifests whose min Snapshot/Restore batch > MAX_TRANSFER_ROWS"
        );
        // Carved (VMM-aliased) mode mirrors `HostSnapshotPlan::plan` returning `None` and
        // falls back cleanly to GPU VMM-aliased snapshots without aborting the sim, and must
        // not charge host-snapshot PCIe DMA latency on the fallback path.
        let carved_fallback =
            RankState::new(0, &profile, &manifest, 32, 8_192, 64, Some(512), false, None)
                .expect("carved mode must fall back to GPU VMM snapshots when bounds exceed cap");
        assert!(!carved_fallback.host_snapshot_active);
        assert_eq!(
            host_snapshot_dma_ns(carved_fallback.host_snapshot_active, GraphKind::Snapshot, 4),
            0
        );
        assert_eq!(
            host_snapshot_dma_ns(carved_fallback.host_snapshot_active, GraphKind::Restore, 4),
            0
        );
        assert_eq!(carved_fallback.usable_kv_pages, 8_192);
        assert_eq!(
            carved_fallback.scheduler.free_snapshot_count(),
            64u32.min(8_192 / profile.snapshot_alias_pages) as usize
        );
    }

    #[test]
    fn rank_state_carved_host_snapshot_caps_transfer_rows_by_physical_snapshot_slots() {
        let profile = HardwareProfile::dsv41_export1f_240w();
        let (mut manifest, _) = profile
            .build_manifest_and_catalog_with_options(true, false, false)
            .expect("manifest");
        // Keep only a batch-32 Snapshot and batch-32 Restore graph (<= MAX_TRANSFER_ROWS = 32),
        // then construct a rank with only 16 physical GPU snapshot slots. Matching
        // `HostSnapshotPlan::plan(..., physical_snapshots = 16)`, carved mode cannot satisfy
        // `min_required_batch = 32` inside 16 physical slots and must fall back to GPU VMM
        // with `host_snapshot_active == false` and zero host-DMA charge.
        let mut snap32 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Snapshot)
            .cloned()
            .expect("snapshot template");
        snap32.name = "snapshot32".into();
        snap32.batch_capacity = 32;
        let mut restore32 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Restore)
            .cloned()
            .expect("restore template");
        restore32.name = "restore32".into();
        restore32.batch_capacity = 32;
        manifest
            .graphs
            .retain(|g| !matches!(g.kind, GraphKind::Snapshot | GraphKind::Restore));
        manifest.graphs.push(snap32);
        manifest.graphs.push(restore32);

        let carved_16 =
            RankState::new(0, &profile, &manifest, 16, 8_192, 16, Some(512), false, None)
                .expect("carved mode falls back to GPU VMM when physical slots < min batch");
        assert!(!carved_16.host_snapshot_active);
        assert_eq!(
            host_snapshot_dma_ns(carved_16.host_snapshot_active, GraphKind::Snapshot, 4),
            0
        );
        assert_eq!(carved_16.usable_kv_pages, 8_192);
        assert_eq!(carved_16.scheduler.free_snapshot_count(), 16);

        // With 32 physical slots (and a sufficiently large KV pool so 32 carved rows fit
        // inside the 1/8 exclusion budget), carved mode activates and charges host DMA.
        let kv_for_32 = 32 * profile.snapshot_alias_pages * 8 + 64;
        let carved_32 =
            RankState::new(0, &profile, &manifest, 16, kv_for_32, 32, Some(512), false, None)
                .expect("carved mode activates when physical slots cover min batch");
        assert!(carved_32.host_snapshot_active);
        assert_eq!(
            host_snapshot_dma_ns(carved_32.host_snapshot_active, GraphKind::Snapshot, 4),
            240_000
        );
        assert_eq!(
            host_snapshot_dma_ns(carved_32.host_snapshot_active, GraphKind::Init, 4),
            0
        );
        assert_eq!(carved_32.scheduler.free_snapshot_count(), 512);
    }

    #[test]
    fn rank_state_host_snapshot_collects_all_manifest_snapshot_restore_batches() {
        let profile = HardwareProfile::dsv41_export1f_240w();
        let (mut manifest, _) = profile
            .build_manifest_and_catalog_with_options(true, false, false)
            .expect("manifest");
        // Keep only batch-64 Wide Snapshot/Restore graphs (> MAX_TRANSFER_ROWS) plus
        // narrow-named batch-1 Snapshot and Restore graphs: matching `HostSnapshotPlan::plan`,
        // batch collection inspects all `manifest.graphs` entries so `min_required_batch = 1,
        // desired_transfer = 1` succeeds in dedicated mode.
        let mut snap64 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Snapshot)
            .cloned()
            .expect("snapshot template");
        snap64.name = "snapshot64".into();
        snap64.batch_capacity = 64;
        let mut restore64 = manifest
            .graphs
            .iter()
            .find(|g| g.kind == GraphKind::Restore)
            .cloned()
            .expect("restore template");
        restore64.name = "restore64".into();
        restore64.batch_capacity = 64;
        let mut narrow_snap = snap64.clone();
        narrow_snap.name = "narrow-snapshot1".into();
        narrow_snap.batch_capacity = 1;
        let mut narrow_restore = restore64.clone();
        narrow_restore.name = "narrow-restore1".into();
        narrow_restore.batch_capacity = 1;
        manifest
            .graphs
            .retain(|g| !matches!(g.kind, GraphKind::Snapshot | GraphKind::Restore));
        manifest.graphs.push(snap64);
        manifest.graphs.push(restore64);
        manifest.graphs.push(narrow_snap);
        manifest.graphs.push(narrow_restore);

        let rank = RankState::new(0, &profile, &manifest, 32, 8_192, 64, Some(512), true, None)
            .expect("narrow-named batch-1 Snapshot/Restore graphs must be included in bounds");
        assert!(rank.host_snapshot_active);
        assert_eq!(
            host_snapshot_dma_ns(rank.host_snapshot_active, GraphKind::Restore, 2),
            120_000
        );
        assert_eq!(rank.usable_kv_pages, 8_192);
        assert_eq!(rank.scheduler.free_snapshot_count(), 512);
    }
}

#[cfg(test)]
mod sim_host_kv_pool_tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Verbatim pre-change `HashMap + BTreeSet + bucket.retain` reference implementation
    /// used as a differential parity oracle for the arena-indexed `SimHostKvPool`.
    #[derive(Clone, Debug)]
    struct RefEntry {
        bucket: [u8; 16],
        consumed_tokens: u64,
        parent: Option<PrefixKey>,
        delta_pages: u64,
        children: usize,
        last_touch: u64,
    }

    struct RefSimHostKvPool {
        capacity_pages: u64,
        used_pages: u64,
        touch_seq: u64,
        entries: HashMap<PrefixKey, RefEntry>,
        buckets: HashMap<[u8; 16], Vec<PrefixKey>>,
        leaves: BTreeSet<(u64, PrefixKey)>,
        stored: u64,
        evictions: u64,
        bytes_out: u64,
    }

    impl RefSimHostKvPool {
        fn new(capacity_pages: u64) -> Self {
            Self {
                capacity_pages,
                used_pages: 0,
                touch_seq: 0,
                entries: HashMap::new(),
                buckets: HashMap::new(),
                leaves: BTreeSet::new(),
                stored: 0,
                evictions: 0,
                bytes_out: 0,
            }
        }

        fn touch(&mut self, key: PrefixKey) {
            self.touch_seq = self.touch_seq.saturating_add(1);
            let seq = self.touch_seq;
            let mut cursor = Some(key);
            while let Some(k) = cursor {
                let Some(entry) = self.entries.get_mut(&k) else {
                    break;
                };
                let old_touch = entry.last_touch;
                if entry.children == 0 {
                    self.leaves.remove(&(old_touch, k));
                    self.leaves.insert((seq, k));
                }
                entry.last_touch = seq;
                cursor = entry.parent;
            }
        }

        fn evict_one_leaf(&mut self) -> bool {
            let Some((_touch, key)) = self.leaves.pop_first() else {
                return false;
            };
            let Some(entry) = self.entries.remove(&key) else {
                return false;
            };
            self.used_pages = self.used_pages.saturating_sub(entry.delta_pages);
            self.evictions = self.evictions.saturating_add(1);
            if let Some(bucket_keys) = self.buckets.get_mut(&entry.bucket) {
                bucket_keys.retain(|&k| k != key);
                if bucket_keys.is_empty() {
                    self.buckets.remove(&entry.bucket);
                }
            }
            if let Some(parent_key) = entry.parent
                && let Some(parent) = self.entries.get_mut(&parent_key)
            {
                parent.children = parent.children.saturating_sub(1);
                if parent.children == 0 {
                    self.leaves.insert((parent.last_touch, parent_key));
                }
            }
            true
        }

        fn publish(&mut self, ckpt: &PublishedCheckpoint, page_tokens: u64) {
            if self.capacity_pages == 0 || page_tokens == 0 {
                return;
            }
            if self.entries.contains_key(&ckpt.key) {
                self.touch(ckpt.key);
                return;
            }
            let parent = ckpt
                .ancestors
                .iter()
                .copied()
                .find(|anc| self.entries.contains_key(anc));
            let total_pages = ckpt.key.consumed_tokens / page_tokens;
            let parent_pages = parent.map_or(0, |p| p.consumed_tokens / page_tokens);
            let delta_pages = total_pages.saturating_sub(parent_pages);
            if delta_pages > self.capacity_pages {
                return;
            }
            if let Some(p) = parent {
                self.touch(p);
            }
            while self.used_pages.saturating_add(delta_pages) > self.capacity_pages {
                if let Some(&(_, candidate)) = self.leaves.first()
                    && parent == Some(candidate)
                {
                    break;
                }
                if !self.evict_one_leaf() {
                    break;
                }
            }
            if self.used_pages.saturating_add(delta_pages) > self.capacity_pages {
                return;
            }
            if let Some(parent_key) = parent
                && let Some(p_entry) = self.entries.get_mut(&parent_key)
            {
                if p_entry.children == 0 {
                    self.leaves.remove(&(p_entry.last_touch, parent_key));
                }
                p_entry.children += 1;
            }
            self.touch_seq = self.touch_seq.saturating_add(1);
            let seq = self.touch_seq;
            self.entries.insert(
                ckpt.key,
                RefEntry {
                    bucket: ckpt.bucket,
                    consumed_tokens: ckpt.key.consumed_tokens,
                    parent,
                    delta_pages,
                    children: 0,
                    last_touch: seq,
                },
            );
            self.buckets.entry(ckpt.bucket).or_default().push(ckpt.key);
            self.leaves.insert((seq, ckpt.key));
            self.used_pages = self.used_pages.saturating_add(delta_pages);
            self.stored = self.stored.saturating_add(1);
            self.bytes_out = self.bytes_out.saturating_add(
                delta_pages.saturating_mul(SIM_HOST_KV_PAGE_BYTES) + SIM_HOST_KV_ROW_BYTES,
            );
        }

        fn lookup(
            &mut self,
            history: &dyn flare_selene::History,
            resident_tokens: u64,
            page_tokens: u64,
        ) -> Option<(PrefixKey, u64, usize)> {
            if self.entries.is_empty() || page_tokens == 0 {
                return None;
            }
            let block = flare_selene::HASH_BLOCK_TOKENS as u64;
            let prompt_tokens = history.token_count();
            let root = history.key_at(0)?;
            let mut best: Option<(PrefixKey, u64)> = None;
            let probes = history
                .aligned_boundaries()
                .iter()
                .rev()
                .filter(|b| b.consumed_tokens <= prompt_tokens)
                .chain(std::iter::once(&root))
                .take_while(|b| b.consumed_tokens.saturating_add(block) > resident_tokens);
            for boundary in probes {
                if let Some(keys) = self.buckets.get(&boundary.digest) {
                    for &key in keys {
                        if let Some(entry) = self.entries.get(&key)
                            && entry.consumed_tokens > resident_tokens
                            && entry.consumed_tokens <= prompt_tokens
                            && best.is_none_or(|(_, best_c)| entry.consumed_tokens > best_c)
                            && history.key_at(entry.consumed_tokens) == Some(key)
                        {
                            best = Some((key, entry.consumed_tokens));
                        }
                    }
                }
                if best.is_some() {
                    break;
                }
            }
            let (key, consumed_tokens) = best?;
            self.touch(key);
            let delta_pages = (consumed_tokens / page_tokens)
                .saturating_sub(resident_tokens / page_tokens)
                as usize;
            Some((key, consumed_tokens, delta_pages))
        }
    }

    struct SynthHistory {
        tokens: u64,
        root: PrefixKey,
        boundaries: Vec<PrefixKey>,
        by_consumed: HashMap<u64, PrefixKey>,
    }

    impl flare_selene::History for SynthHistory {
        fn token_count(&self) -> u64 {
            self.tokens
        }
        fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
            if consumed_tokens == 0 {
                Some(self.root)
            } else {
                self.by_consumed.get(&consumed_tokens).copied()
            }
        }
        fn aligned_boundaries(&self) -> &[PrefixKey] {
            &self.boundaries
        }
    }

    fn make_digest(a: u64, b: u64) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&a.to_le_bytes());
        out[8..].copy_from_slice(&b.to_le_bytes());
        out
    }

    fn make_ckpt(
        id: u64,
        key: PrefixKey,
        bucket: [u8; 16],
        ancestors: Vec<PrefixKey>,
    ) -> PublishedCheckpoint {
        PublishedCheckpoint {
            capture_role: flare_selene::CaptureRole::Endpoint,
            id: flare_selene::CheckpointId::new(id),
            key,
            ancestors,
            bucket,
            chain_pages: Vec::new(),
            tail_pages: 0,
            slot: flare_selene::StateSlotId(0),
            prefill_saved_ns: 0,
        }
    }

    fn assert_pool_invariants(pool: &SimHostKvPool) {
        let mut occupied = 0usize;
        let mut child_counts = vec![0u32; pool.slots.len()];
        let mut heap_expected = 0usize;
        for (slot_idx, slot) in pool.slots.iter().enumerate() {
            if let Some(entry) = slot {
                occupied += 1;
                assert_eq!(pool.index.get(&entry.key), Some(&(slot_idx as u32)));
                let bvec = pool
                    .buckets
                    .get(&entry.bucket)
                    .expect("occupied entry must be present in bucket");
                assert_eq!(bvec[entry.bucket_pos as usize], slot_idx as u32);
                if let Some(p) = entry.parent_idx {
                    assert!(pool.slots[p as usize].is_some(), "dangling parent_idx");
                    child_counts[p as usize] += 1;
                }
                if entry.children == 0 {
                    heap_expected += 1;
                    assert_ne!(entry.heap_pos, NO_HEAP);
                    assert_eq!(pool.leaf_heap[entry.heap_pos as usize], slot_idx as u32);
                } else {
                    assert_eq!(entry.heap_pos, NO_HEAP);
                }
            }
        }
        assert_eq!(occupied, pool.len());
        assert_eq!(occupied + pool.free_slots.len(), pool.slots.len());
        assert_eq!(pool.leaf_heap.len(), heap_expected);
        for (slot_idx, slot) in pool.slots.iter().enumerate() {
            if let Some(entry) = slot {
                assert_eq!(entry.children, child_counts[slot_idx]);
            }
        }
        for pos in 1..pool.leaf_heap.len() {
            let parent = (pos - 1) >> 1;
            assert!(
                !SimHostKvPool::leaf_less(&pool.slots, pool.leaf_heap[pos], pool.leaf_heap[parent]),
                "min-heap violated at pos={pos}"
            );
        }
    }

    #[test]
    fn sim_host_kv_pool_matches_reference_oracle_across_10k_randomized_churn_ops() {
        let block = flare_selene::HASH_BLOCK_TOKENS as u64;
        let page_tokens = 128u64;
        let mut opt = SimHostKvPool::new(512);
        let mut reference = RefSimHostKvPool::new(512);
        let mut rng = SimRng::new(0x51a7_c0de_2026_1213);

        // Pre-build 64 branching conversation chains sharing 8 root buckets to stress
        // multi-entry buckets, deep ancestor walks, parent-protected evictions, and
        // historical-touch leaf re-insertion.
        let mut chains: Vec<(Vec<PublishedCheckpoint>, SynthHistory)> = Vec::new();
        let mut ckpt_id = 1u64;
        for chain_i in 0..64u64 {
            let root_group = chain_i % 8;
            let root_digest = make_digest(0xaa00 + root_group, 0xbb00);
            let root_key = PrefixKey {
                consumed_tokens: 0,
                digest: root_digest,
            };
            let mut boundaries = Vec::new();
            let mut by_consumed = HashMap::new();
            let mut ancestors_so_far: Vec<PrefixKey> = Vec::new();
            let mut ckpts = Vec::new();
            let depth = 3 + (chain_i % 6);
            for step in 1..=depth {
                let b_idx = step / 2;
                let b_consumed = b_idx * block;
                let bucket_digest = if b_idx == 0 {
                    root_digest
                } else {
                    make_digest(0x1000 + root_group * 32 + b_idx, chain_i / 4)
                };
                if b_idx > 0
                    && boundaries
                        .last()
                        .is_none_or(|last: &PrefixKey| last.consumed_tokens < b_consumed)
                {
                    let bkey = PrefixKey {
                        consumed_tokens: b_consumed,
                        digest: bucket_digest,
                    };
                    boundaries.push(bkey);
                    by_consumed.insert(b_consumed, bkey);
                }
                let consumed =
                    b_consumed + ((step % 2) * 1 + 1) * page_tokens + (chain_i % 3) * page_tokens;
                let key = PrefixKey {
                    consumed_tokens: consumed,
                    digest: make_digest(0x5000 + chain_i * 64 + step, consumed),
                };
                by_consumed.insert(consumed, key);
                let mut ancs = ancestors_so_far.clone();
                ancs.reverse();
                ckpts.push(make_ckpt(ckpt_id, key, bucket_digest, ancs));
                ckpt_id += 1;
                ancestors_so_far.push(key);
            }
            let max_tok = ancestors_so_far.last().unwrap().consumed_tokens + page_tokens;
            chains.push((
                ckpts,
                SynthHistory {
                    tokens: max_tok,
                    root: root_key,
                    boundaries,
                    by_consumed,
                },
            ));
        }

        for op in 0..10_000usize {
            let pick = (rng.next_u64() as usize) % chains.len();
            let mode = rng.next_u64() % 10;
            if mode < 5 {
                let (ref ckpts, _) = chains[pick];
                let step = (rng.next_u64() as usize) % ckpts.len();
                opt.publish(&ckpts[step], page_tokens);
                reference.publish(&ckpts[step], page_tokens);
            } else if mode < 8 {
                let (_, ref hist) = chains[pick];
                let resident = ((rng.next_u64() % 4) * page_tokens).min(hist.tokens);
                let got = opt.lookup(hist, resident, page_tokens);
                let exp = reference.lookup(hist, resident, page_tokens);
                assert_eq!(
                    got, exp,
                    "lookup mismatch at op={op} chain={pick} resident={resident}"
                );
            } else {
                let (ref ckpts, _) = chains[pick];
                let step = (rng.next_u64() as usize) % ckpts.len();
                opt.touch(ckpts[step].key);
                reference.touch(ckpts[step].key);
            }
            assert_eq!(opt.used_pages, reference.used_pages, "used_pages op={op}");
            assert_eq!(opt.len(), reference.entries.len(), "len op={op}");
            assert_eq!(opt.stored, reference.stored, "stored op={op}");
            assert_eq!(opt.evictions, reference.evictions, "evictions op={op}");
            assert_eq!(opt.bytes_out, reference.bytes_out, "bytes_out op={op}");
            if op % 250 == 0 {
                assert_pool_invariants(&opt);
            }
        }
        assert_pool_invariants(&opt);

        // Edge case: tie-breaking when `touch_seq` saturates at `u64::MAX` must match
        // `BTreeSet<(u64, PrefixKey)>` lexicographical `PrefixKey` ordering identically.
        let mut sat_opt = SimHostKvPool::new(4);
        let mut sat_ref = RefSimHostKvPool::new(4);
        sat_opt.touch_seq = u64::MAX;
        sat_ref.touch_seq = u64::MAX;
        for i in (0..8u64).rev() {
            let key = PrefixKey {
                consumed_tokens: 256,
                digest: make_digest(i ^ 3, i),
            };
            let ckpt = make_ckpt(1000 + i, key, make_digest(0x77, 0x88), Vec::new());
            sat_opt.publish(&ckpt, page_tokens);
            sat_ref.publish(&ckpt, page_tokens);
            assert_eq!(sat_opt.used_pages, sat_ref.used_pages);
            assert_eq!(sat_opt.evictions, sat_ref.evictions);
        }
        let mut opt_keys: Vec<PrefixKey> = sat_opt.index.keys().copied().collect();
        let mut ref_keys: Vec<PrefixKey> = sat_ref.entries.keys().copied().collect();
        opt_keys.sort();
        ref_keys.sort();
        assert_eq!(opt_keys, ref_keys);
        assert_pool_invariants(&sat_opt);
    }

    #[test]
    #[ignore = "CPU A/B microbenchmark for SimHostKvPool publish/evict/touch/lookup under C256-C2048 churn"]
    fn bench_sim_host_kv_pool_churn_ab() {
        use std::hint::black_box;

        let block = flare_selene::HASH_BLOCK_TOKENS as u64;
        let page_tokens = 128u64;

        for &(label, capacity_pages, num_chains, bucket_groups, ops) in &[
            ("c256_cap2048_b16", 2_048u64, 512usize, 32usize, 60_000usize),
            ("c1024_cap4096_b64", 4_096, 1_024, 16, 60_000),
            ("c2048_cap8192_b128", 8_192, 2_048, 16, 60_000),
        ] {
            let mut chains: Vec<(Vec<PublishedCheckpoint>, SynthHistory)> =
                Vec::with_capacity(num_chains);
            let mut ckpt_id = 1u64;
            for chain_i in 0..num_chains as u64 {
                let root_group = chain_i % (bucket_groups as u64);
                let root_digest = make_digest(0xaa00 + root_group, 0xbb00);
                let root_key = PrefixKey {
                    consumed_tokens: 0,
                    digest: root_digest,
                };
                let mut boundaries = Vec::new();
                let mut by_consumed = HashMap::new();
                let mut ancestors: Vec<PrefixKey> = Vec::new();
                let mut ckpts = Vec::new();
                for step in 1..=6u64 {
                    let b_idx = step / 2;
                    let b_consumed = b_idx * block;
                    let bucket_digest = if b_idx == 0 {
                        root_digest
                    } else {
                        make_digest(0x1000 + root_group * 16 + b_idx, 0)
                    };
                    if b_idx > 0
                        && boundaries
                            .last()
                            .is_none_or(|last: &PrefixKey| last.consumed_tokens < b_consumed)
                    {
                        let bkey = PrefixKey {
                            consumed_tokens: b_consumed,
                            digest: bucket_digest,
                        };
                        boundaries.push(bkey);
                        by_consumed.insert(b_consumed, bkey);
                    }
                    let consumed =
                        b_consumed + ((step % 2) + 1) * page_tokens + (chain_i % 4) * page_tokens;
                    let key = PrefixKey {
                        consumed_tokens: consumed,
                        digest: make_digest(0x5000 + chain_i * 16 + step, consumed),
                    };
                    by_consumed.insert(consumed, key);
                    let mut ancs = ancestors.clone();
                    ancs.reverse();
                    ckpts.push(make_ckpt(ckpt_id, key, bucket_digest, ancs));
                    ckpt_id += 1;
                    ancestors.push(key);
                }
                let max_tok = ancestors.last().unwrap().consumed_tokens + page_tokens;
                chains.push((
                    ckpts,
                    SynthHistory {
                        tokens: max_tok,
                        root: root_key,
                        boundaries,
                        by_consumed,
                    },
                ));
            }

            let mut pool = SimHostKvPool::new(capacity_pages);
            let mut rng = SimRng::new(0x1234_5678_9abc_def0);
            let mut fnv = 0xcbf2_9ce4_8422_2325u64;
            let mix = |h: &mut u64, v: u64| {
                *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3);
            };
            let t0 = Instant::now();
            for _ in 0..ops {
                let pick = (rng.next_u64() as usize) % chains.len();
                let mode = rng.next_u64() % 10;
                if mode < 5 {
                    let step = (rng.next_u64() as usize) % chains[pick].0.len();
                    pool.publish(&chains[pick].0[step], page_tokens);
                } else if mode < 8 {
                    let resident = (rng.next_u64() % 3) * page_tokens;
                    if let Some((k, c, d)) = pool.lookup(&chains[pick].1, resident, page_tokens) {
                        mix(
                            &mut fnv,
                            c ^ (d as u64) ^ u64::from_le_bytes(k.digest[..8].try_into().unwrap()),
                        );
                    }
                } else {
                    let step = (rng.next_u64() as usize) % chains[pick].0.len();
                    pool.touch(chains[pick].0[step].key);
                }
            }
            let elapsed_ns = t0.elapsed().as_nanos() as f64 / ops as f64;
            mix(&mut fnv, pool.used_pages);
            mix(&mut fnv, pool.evictions);
            mix(&mut fnv, pool.stored);
            black_box(&pool);
            println!(
                "SIM_HOST_KV_BENCH {label}: {elapsed_ns:.1} ns/op (ops={ops} evictions={} stored={} hash={fnv:016x})",
                pool.evictions, pool.stored
            );
        }
    }

    #[test]
    fn update_rank_fairness_counters_tracks_class_bypass_and_hetero_decode_parity() {
        let profile = HardwareProfile::dsv41_export1f_450w();
        let (manifest, catalog) = profile
            .build_manifest_and_catalog_with_options(true, false, false)
            .expect("catalog");
        let mut ranks: Vec<RankState> = (0..2)
            .map(|r| RankState::new(r, &profile, &manifest, 32, 2048, 128, None, false, None).unwrap())
            .collect();

        let fm_idx = *catalog
            .single_prefill_indices_for_class(CollectiveClass::FullMainOnly)
            .first()
            .expect("FullMainOnly single prefill");
        let enc_idx = *catalog
            .single_prefill_indices_for_class(CollectiveClass::EncoderOnly)
            .first()
            .expect("EncoderOnly single prefill");

        // Rank 0 offers both FullMainOnly (primary) and EncoderOnly (alt) + decode.
        // Rank 1 offers EncoderOnly (primary) + decode.
        let proposals = vec![
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: fm_idx,
                    lanes: 1,
                    work_tokens: 512,
                    packed: false,
                }),
                alt_prefill: Some(PrefillProposal {
                    graph_index: enc_idx,
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 4,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
            DpEpRankProposal {
                prefill: Some(PrefillProposal {
                    graph_index: enc_idx,
                    lanes: 1,
                    work_tokens: 4096,
                    packed: false,
                }),
                split_decode: Some(SplitDecodeProposal {
                    lanes: 4,
                    width: 8,
                    drafts: 7,
                }),
                ..Default::default()
            },
        ];

        // Wave 1: HeteroSplit executes FullMainOnly prefill on rank 0 and SplitVerify decode on rank 1.
        update_rank_fairness_counters(
            &mut ranks,
            &catalog,
            &proposals,
            &[true, false],
            &[false, true],
            &[false, false],
            true,
            Some(CollectiveClass::FullMainOnly),
        );
        // Rank 0 ran FullMainOnly prefill (not decode) -> prefill_wait/full_main_bypass reset,
        // encoder_bypass increments (its EncoderOnly alt was bypassed!), decode_wait increments.
        assert_eq!(ranks[0].prefill_wait_waves, 0);
        assert_eq!(ranks[0].prefill_bypass_waves, 0);
        assert_eq!(ranks[0].full_main_bypass_waves, 0);
        assert_eq!(ranks[0].encoder_bypass_waves, 1);
        assert_eq!(ranks[0].decode_wait_waves, 1);
        // Rank 1 ran SplitVerify decode (not prefill) -> decode_wait resets to 0 (matching live
        // dp_ep_runtime!), while prefill_wait, prefill_bypass, and encoder_bypass increment.
        assert_eq!(ranks[1].decode_wait_waves, 0);
        assert_eq!(ranks[1].prefill_wait_waves, 1);
        assert_eq!(ranks[1].prefill_bypass_waves, 1);
        assert_eq!(ranks[1].encoder_bypass_waves, 1);

        // Wave 2: EncoderOnly homogeneous prefill executes on both ranks -> resets encoder_bypass
        // on both ranks while incrementing full_main_bypass on rank 0.
        update_rank_fairness_counters(
            &mut ranks,
            &catalog,
            &proposals,
            &[true, true],
            &[false, false],
            &[false, false],
            true,
            Some(CollectiveClass::EncoderOnly),
        );
        assert_eq!(ranks[0].encoder_bypass_waves, 0);
        assert_eq!(ranks[1].encoder_bypass_waves, 0);
        assert_eq!(ranks[0].full_main_bypass_waves, 1);
        assert_eq!(ranks[0].decode_wait_waves, 2);
        assert_eq!(ranks[1].decode_wait_waves, 1);
    }
}
