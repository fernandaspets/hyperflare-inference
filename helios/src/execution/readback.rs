/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Guarded device-to-host and mapped-host readback settlement under PCIe relaxed ordering.
//!
//! When PCIe relaxed ordering is enabled on the host driver, outbound GPU memory writes
//! may be reordered ahead of earlier posted writes across the root port. Consequently,
//! an event completion or stream-write fence can become visible to the CPU before every
//! byte of the preceding device-to-host DMA or mapped-host kernel store has landed in
//! host RAM.
//!
//! This module hardens every serving readback with two complementary layers:
//!
//! 1. **Sentinel pre-fill and witness settlement.** Each pinned copy destination holds
//!    two 64-byte-aligned staging halves pre-filled with alternating 32-bit sentinels
//!    ([`SENTINELS`]) before DMA submission. Any unlanded word still holds that copy's
//!    sentinel rather than stale bytes from an earlier wave. Every device-to-host site
//!    (`completion_records`, `proposal_confidence`, `completion_speculative_survival`,
//!    `packed_grammar_drafts`, `completion_logprobs`, `prompt_logprobs`,
//!    `readiness_timestamps`, startup tuning status) uses [`Witness::Agree`]: two
//!    consecutive stream-ordered copies into alternating-sentinel halves that must land
//!    and agree byte-for-byte before decoding. Mapped-host outputs are pre-filled with
//!    the sentinel before graph launch and verified via two `Acquire`-fenced volatile
//!    snapshots that agree byte-for-byte with zero sentinel words.
//! 2. **Per-row semantic validation and bounded recovery.** Settled bytes pass directly
//!    into the caller's per-row validator/decoder. If either layer rejects (unlanded
//!    sentinel, half disagreement, stale sequence, torn row, or out-of-domain value),
//!    the readback re-copies on a dedicated stream (up to [`RECOPY_LIMIT`] recopies) or
//!    re-reads mapped memory (up to [`MAPPED_RETRY_LIMIT`] retries) until consistent,
//!    failing closed if the bound is exhausted.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::{Error, ExecutionError, Result};

/// Alternating 32-bit sentinels pre-filled into pinned readback staging halves.
///
/// Both bit patterns are negative quiet-NaN `f32` values (`f32::is_nan() == true`),
/// negative `i32` values (`< -1`), and (when tiled to 64 bits) negative `i64` values
/// (`< -1`), so an unlanded word cannot pass as a valid probability in `[0, 1]`,
/// survival probability, token ID (`>= -1`), completion field, or GPU timestamp.
/// Alternating sentinels across recopies distinguish genuine device payload words
/// whose bit pattern happens to match one sentinel from an unlanded DMA word.
pub(crate) const SENTINELS: [u32; 2] = [0xFFC3_5A3C, 0xFFE5_A5C3];

/// 64-bit tiled form of `SENTINELS[0]` for 64-bit mapped-host readbacks
/// (`completion_records`, `readiness_timestamps`).
pub(crate) const SENTINEL_U64: u64 = (SENTINELS[0] as u64) | ((SENTINELS[0] as u64) << 32);

/// Maximum number of bounded recopies after an initial device-to-host readback fails
/// sentinel, agreement, or per-row semantic validation.
pub(crate) const RECOPY_LIMIT: u32 = 8;

/// Maximum number of bounded retries for mapped-host readbacks after observing an
/// unlanded sentinel, snapshot disagreement, or semantic validation failure.
pub(crate) const MAPPED_RETRY_LIMIT: u32 = 32;

/// Alignment in bytes between the two staging halves inside one pinned allocation.
pub(crate) const HALF_ALIGN: usize = 64;

static RECOPIES_TOTAL: AtomicU64 = AtomicU64::new(0);
static MAPPED_RETRIES_TOTAL: AtomicU64 = AtomicU64::new(0);
static UNSETTLED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Total device-to-host recopies performed across all executors in this process.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn recopies_total() -> u64 {
    RECOPIES_TOTAL.load(Ordering::Relaxed)
}

/// Total mapped-host settle retries performed across all executors in this process.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn mapped_retries_total() -> u64 {
    MAPPED_RETRIES_TOTAL.load(Ordering::Relaxed)
}

/// Total readbacks that failed to settle within their retry bound.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn unsettled_total() -> u64 {
    UNSETTLED_TOTAL.load(Ordering::Relaxed)
}

/// Round `nbytes` up to a multiple of [`HALF_ALIGN`] so both staging halves inside a
/// single pinned host allocation begin on distinct cache lines.
#[inline]
pub(crate) fn align_half(nbytes: usize) -> Result<usize> {
    if nbytes == 0 {
        return Ok(0);
    }
    nbytes
        .checked_add(HALF_ALIGN - 1)
        .map(|v| v & !(HALF_ALIGN - 1))
        .ok_or_else(|| Error::execution(ExecutionError::State, "readback staging size overflow"))
}

/// Whether a device-to-host site accepts a single landed copy or requires two
/// consecutive landed copies to agree byte-for-byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Witness {
    /// One sentinel-checked copy on the steady path.
    #[cfg_attr(not(test), allow(dead_code))]
    Landed,
    /// Two consecutive stream-ordered copies into alternating-sentinel halves that must
    /// land and agree byte-for-byte before semantic validation.
    Agree,
}

impl Witness {
    #[inline]
    pub(crate) const fn initial_copies(self) -> u32 {
        match self {
            Self::Landed => 1,
            Self::Agree => 2,
        }
    }
}

/// Sentinel word width used when checking mapped-host buffers for unlanded writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MappedSentinel {
    /// Check every 32-bit word against `SENTINELS[0]` (`f32`/`i32` buffers).
    U32,
    /// Check every 64-bit word against `SENTINEL_U64` (`i64`/`u64` buffers).
    U64,
}

/// Named host readback sites in [`super::transport::GraphExecutor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ReadbackSite {
    CompletionRecords,
    ProposalConfidence,
    SpeculativeSurvival,
    PackedGrammarDrafts,
    CompletionLogprobs,
    PromptLogprobs,
    ReadinessTimestamps,
    TuningStatus,
}

impl ReadbackSite {
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::CompletionRecords => "completion_records",
            Self::ProposalConfidence => "proposal_confidence",
            Self::SpeculativeSurvival => "completion_speculative_survival",
            Self::PackedGrammarDrafts => "packed_grammar_drafts",
            Self::CompletionLogprobs => "completion_logprobs",
            Self::PromptLogprobs => "prompt_logprobs",
            Self::ReadinessTimestamps => "readiness_timestamps",
            Self::TuningStatus => "tuning_status",
        }
    }

    pub(crate) const fn witness(self) -> Witness {
        match self {
            Self::CompletionRecords
            | Self::ProposalConfidence
            | Self::SpeculativeSurvival
            | Self::PackedGrammarDrafts
            | Self::CompletionLogprobs
            | Self::PromptLogprobs
            | Self::ReadinessTimestamps
            | Self::TuningStatus => Witness::Agree,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill_u32_avx2(slot: &mut [u8], p4: [u8; 4]) {
    use std::arch::x86_64::*;
    let word = u32::from_ne_bytes(p4) as i32;
    let vec = _mm256_set1_epi32(word);
    let mut ptr = slot.as_mut_ptr();
    let mut left = slot.len();
    while left >= 128 {
        unsafe {
            _mm256_storeu_si256(ptr.cast::<__m256i>(), vec);
            _mm256_storeu_si256(ptr.add(32).cast::<__m256i>(), vec);
            _mm256_storeu_si256(ptr.add(64).cast::<__m256i>(), vec);
            _mm256_storeu_si256(ptr.add(96).cast::<__m256i>(), vec);
            ptr = ptr.add(128);
        }
        left -= 128;
    }
    while left >= 32 {
        unsafe {
            _mm256_storeu_si256(ptr.cast::<__m256i>(), vec);
            ptr = ptr.add(32);
        }
        left -= 32;
    }
    if left > 0 {
        let tail = unsafe { std::slice::from_raw_parts_mut(ptr, left) };
        let (chunks, rem) = tail.as_chunks_mut::<4>();
        for chunk in chunks {
            *chunk = p4;
        }
        for (byte, &value) in rem.iter_mut().zip(p4.iter()) {
            *byte = value;
        }
    }
}

/// Pre-fill `slot` with the repeating 4-byte little-endian pattern `sentinel`.
pub(crate) fn fill_sentinel_u32(slot: &mut [u8], sentinel: u32) {
    let p4 = sentinel.to_le_bytes();
    #[cfg(target_arch = "x86_64")]
    if slot.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        unsafe { fill_u32_avx2(slot, p4) };
        return;
    }
    let p8 = [p4[0], p4[1], p4[2], p4[3], p4[0], p4[1], p4[2], p4[3]];
    let mut p64 = [0u8; 64];
    for lane in p64.chunks_exact_mut(8) {
        lane.copy_from_slice(&p8);
    }
    let (blocks, rem64) = slot.as_chunks_mut::<64>();
    for block in blocks {
        *block = p64;
    }
    let (chunks, rem) = rem64.as_chunks_mut::<8>();
    for chunk in chunks {
        *chunk = p8;
    }
    for (byte, &value) in rem.iter_mut().zip(p4.iter().cycle()) {
        *byte = value;
    }
}

/// Pre-fill a 64-bit mapped-host buffer with [`SENTINEL_U64`].
#[inline]
pub(crate) fn fill_sentinel_u64(slot: &mut [u8], sentinel: u64) {
    debug_assert_eq!(sentinel, SENTINEL_U64);
    fill_sentinel_u32(slot, sentinel as u32);
}

/// Write repeating 32-bit `sentinel` into a mapped-host byte range using volatile stores
/// so the compiler cannot elide or reorder pre-fill writes across the subsequent launch
/// release fence.
///
/// # Safety
/// `dst..dst + len` must point to live, writable mapped-host memory owned exclusively by
/// the caller until the producing GPU launch begins.
pub(crate) unsafe fn fill_mapped_u32_volatile(dst: *mut u8, len: usize, sentinel: u32) {
    let p4 = sentinel.to_le_bytes();
    let w32 = u32::from_ne_bytes(p4);
    let w64 = (w32 as u64) | ((w32 as u64) << 32);
    let mut off = 0usize;
    if (dst as usize) & 7 == 0 {
        while off + 8 <= len {
            // SAFETY: Caller guarantees `dst..dst + len` is live writable memory and aligned.
            unsafe { std::ptr::write_volatile(dst.add(off).cast::<u64>(), w64) };
            off += 8;
        }
    }
    if ((dst as usize) + off) & 3 == 0 {
        while off + 4 <= len {
            // SAFETY: Caller guarantees `dst..dst + len` is live writable memory and aligned.
            unsafe { std::ptr::write_volatile(dst.add(off).cast::<u32>(), w32) };
            off += 4;
        }
    }
    while off < len {
        // SAFETY: Caller guarantees `dst..dst + len` is live writable memory.
        unsafe { std::ptr::write_volatile(dst.add(off), p4[off & 3]) };
        off += 1;
    }
}

/// Copy `dst.len()` bytes out of a mapped-host pointer using volatile loads so the
/// compiler cannot coalesce two consecutive `Acquire`-fenced snapshots into one load.
///
/// # Safety
/// `src..src + dst.len()` must point to live, readable mapped-host memory.
pub(crate) unsafe fn copy_from_mapped_volatile(src: *const u8, dst: &mut [u8]) {
    let len = dst.len();
    let mut off = 0usize;
    let dst_ptr = dst.as_mut_ptr();
    if (src as usize) & 7 == 0 {
        while off + 8 <= len {
            // SAFETY: Caller guarantees `src..src + len` is live readable memory and 8-byte aligned.
            let word = unsafe { std::ptr::read_volatile(src.add(off).cast::<u64>()) };
            unsafe { std::ptr::write_unaligned(dst_ptr.add(off).cast::<u64>(), word) };
            off += 8;
        }
    }
    if ((src as usize) + off) & 3 == 0 {
        while off + 4 <= len {
            // SAFETY: Caller guarantees `src..src + len` is live readable memory and 4-byte aligned.
            let word = unsafe { std::ptr::read_volatile(src.add(off).cast::<u32>()) };
            unsafe { std::ptr::write_unaligned(dst_ptr.add(off).cast::<u32>(), word) };
            off += 4;
        }
    }
    while off < len {
        // SAFETY: Caller guarantees `src..src + len` is live readable memory.
        let byte = unsafe { std::ptr::read_volatile(src.add(off)) };
        unsafe { *dst_ptr.add(off) = byte };
        off += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn has_sentinel_u32_avx2(current: &[u8], sentinel: [u8; 4]) -> bool {
    use std::arch::x86_64::*;
    let target = u32::from_ne_bytes(sentinel);
    let vec = _mm256_set1_epi32(target as i32);
    let mut ptr = current.as_ptr();
    let mut left = current.len();
    while left >= 128 {
        let any = unsafe {
            let c0 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.cast::<__m256i>()), vec);
            let c1 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(32).cast::<__m256i>()), vec);
            let c2 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(64).cast::<__m256i>()), vec);
            let c3 = _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.add(96).cast::<__m256i>()), vec);
            _mm256_or_si256(_mm256_or_si256(c0, c1), _mm256_or_si256(c2, c3))
        };
        if _mm256_testz_si256(any, any) == 0 {
            return true;
        }
        ptr = unsafe { ptr.add(128) };
        left -= 128;
    }
    while left >= 32 {
        let c = unsafe { _mm256_cmpeq_epi32(_mm256_loadu_si256(ptr.cast::<__m256i>()), vec) };
        if _mm256_testz_si256(c, c) == 0 {
            return true;
        }
        ptr = unsafe { ptr.add(32) };
        left -= 32;
    }
    if left == 0 {
        return false;
    }
    let tail = unsafe { std::slice::from_raw_parts(ptr, left) };
    let (chunks, rem) = tail.as_chunks::<4>();
    for chunk in chunks {
        if u32::from_ne_bytes(*chunk) == target {
            return true;
        }
    }
    !rem.is_empty() && rem == &sentinel[..rem.len()]
}

/// Fast early-exit check equivalent to `unlanded_words(current, sentinel, None) > 0`.
pub(crate) fn has_sentinel_u32(current: &[u8], sentinel: u32) -> bool {
    let s4 = sentinel.to_le_bytes();
    #[cfg(target_arch = "x86_64")]
    if current.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        return unsafe { has_sentinel_u32_avx2(current, s4) };
    }
    unlanded_words(current, sentinel, None) > 0
}

/// Check whether any aligned 64-bit word (or trailing sub-word) holds `sentinel`.
pub(crate) fn has_sentinel_u64(current: &[u8], sentinel: u64) -> bool {
    let s8 = sentinel.to_le_bytes();
    let target = u64::from_ne_bytes(s8);
    let (chunks, rem) = current.as_chunks::<8>();
    let (blocks, rest) = chunks.as_chunks::<32>();
    for block in blocks {
        let mut hits = 0u32;
        for chunk in block {
            hits |= u32::from(u64::from_ne_bytes(*chunk) == target);
        }
        if hits != 0 {
            return true;
        }
    }
    for chunk in rest {
        if u64::from_ne_bytes(*chunk) == target {
            return true;
        }
    }
    !rem.is_empty() && rem == &s8[..rem.len()]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn slices_agree_and_landed_avx2(low: &[u8], high: &[u8], sentinel: [u8; 4]) -> bool {
    use std::arch::x86_64::*;
    let target = u32::from_ne_bytes(sentinel);
    let vec = _mm256_set1_epi32(target as i32);
    let mut lp = low.as_ptr();
    let mut hp = high.as_ptr();
    let mut left = low.len();
    while left >= 128 {
        let bad = unsafe {
            let l0 = _mm256_loadu_si256(lp.cast::<__m256i>());
            let h0 = _mm256_loadu_si256(hp.cast::<__m256i>());
            let l1 = _mm256_loadu_si256(lp.add(32).cast::<__m256i>());
            let h1 = _mm256_loadu_si256(hp.add(32).cast::<__m256i>());
            let l2 = _mm256_loadu_si256(lp.add(64).cast::<__m256i>());
            let h2 = _mm256_loadu_si256(hp.add(64).cast::<__m256i>());
            let l3 = _mm256_loadu_si256(lp.add(96).cast::<__m256i>());
            let h3 = _mm256_loadu_si256(hp.add(96).cast::<__m256i>());
            let diff = _mm256_or_si256(
                _mm256_or_si256(_mm256_xor_si256(l0, h0), _mm256_xor_si256(l1, h1)),
                _mm256_or_si256(_mm256_xor_si256(l2, h2), _mm256_xor_si256(l3, h3)),
            );
            let hits = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi32(l0, vec), _mm256_cmpeq_epi32(l1, vec)),
                _mm256_or_si256(_mm256_cmpeq_epi32(l2, vec), _mm256_cmpeq_epi32(l3, vec)),
            );
            _mm256_or_si256(diff, hits)
        };
        if _mm256_testz_si256(bad, bad) == 0 {
            return false;
        }
        unsafe {
            lp = lp.add(128);
            hp = hp.add(128);
        }
        left -= 128;
    }
    while left >= 32 {
        let bad = unsafe {
            let l = _mm256_loadu_si256(lp.cast::<__m256i>());
            let h = _mm256_loadu_si256(hp.cast::<__m256i>());
            _mm256_or_si256(_mm256_xor_si256(l, h), _mm256_cmpeq_epi32(l, vec))
        };
        if _mm256_testz_si256(bad, bad) == 0 {
            return false;
        }
        unsafe {
            lp = lp.add(32);
            hp = hp.add(32);
        }
        left -= 32;
    }
    if left == 0 {
        return true;
    }
    let lrem = unsafe { std::slice::from_raw_parts(lp, left) };
    let hrem = unsafe { std::slice::from_raw_parts(hp, left) };
    let (lc, lt) = lrem.as_chunks::<4>();
    let (hc, ht) = hrem.as_chunks::<4>();
    for (l, h) in lc.iter().zip(hc.iter()) {
        let lw = u32::from_ne_bytes(*l);
        let hw = u32::from_ne_bytes(*h);
        if lw != hw || lw == target {
            return false;
        }
    }
    if lt != ht {
        return false;
    }
    if !lt.is_empty() && lt == &sentinel[..lt.len()] {
        return false;
    }
    true
}

/// Fused single-pass check that `low == high` and no 4-byte word (or trailing
/// sub-word) of `low` equals `sentinel0`.
///
/// When `low` was pre-filled with `SENTINELS[0]` and `high` with `SENTINELS[1]`,
/// passing this check proves both halves landed and agree byte-for-byte — even when
/// genuine payload words happen to equal `SENTINELS[1]`. Returning `false` is
/// conservative and falls back to the full alternating-sentinel recopy loop.
pub(crate) fn slices_agree_and_landed(low: &[u8], high: &[u8], sentinel0: u32) -> bool {
    debug_assert_eq!(low.len(), high.len());
    let s4 = sentinel0.to_le_bytes();
    #[cfg(target_arch = "x86_64")]
    if low.len() >= 128 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: `is_x86_feature_detected!("avx2")` verified AVX2 support.
        return unsafe { slices_agree_and_landed_avx2(low, high, s4) };
    }
    let target = u32::from_ne_bytes(s4);
    let (low_chunks, low_tail) = low.as_chunks::<4>();
    let (high_chunks, high_tail) = high.as_chunks::<4>();
    let (low_blocks, low_rest) = low_chunks.as_chunks::<64>();
    let (high_blocks, high_rest) = high_chunks.as_chunks::<64>();
    for (lb, hb) in low_blocks.iter().zip(high_blocks.iter()) {
        let mut diff = 0u32;
        let mut hits = 0u32;
        for (l, h) in lb.iter().zip(hb.iter()) {
            let lw = u32::from_ne_bytes(*l);
            let hw = u32::from_ne_bytes(*h);
            diff |= lw ^ hw;
            hits += u32::from(lw == target);
        }
        if (diff | hits) != 0 {
            return false;
        }
    }
    for (l, h) in low_rest.iter().zip(high_rest.iter()) {
        let lw = u32::from_ne_bytes(*l);
        let hw = u32::from_ne_bytes(*h);
        if lw != hw || lw == target {
            return false;
        }
    }
    if low_tail != high_tail {
        return false;
    }
    if !low_tail.is_empty() && low_tail == &s4[..low_tail.len()] {
        return false;
    }
    true
}

/// Count 32-bit words (plus any trailing sub-word) of `current` that still hold
/// `sentinel`. A word whose bytes match the preceding half `previous` (which was
/// pre-filled with the alternate sentinel) is genuine payload data rather than an
/// unlanded word.
pub(crate) fn unlanded_words(current: &[u8], sentinel: u32, previous: Option<&[u8]>) -> usize {
    let s4 = sentinel.to_le_bytes();
    let target = u32::from_ne_bytes(s4);
    let (chunks, tail) = current.as_chunks::<4>();
    let mut missing = 0usize;
    match previous {
        None => {
            let (blocks, rest) = chunks.as_chunks::<64>();
            for block in blocks {
                let mut block_hits = 0u32;
                for chunk in block {
                    block_hits += u32::from(u32::from_ne_bytes(*chunk) == target);
                }
                missing += block_hits as usize;
            }
            for chunk in rest {
                missing += usize::from(u32::from_ne_bytes(*chunk) == target);
            }
            if !tail.is_empty() && tail == &s4[..tail.len()] {
                missing += 1;
            }
        }
        Some(prev) => {
            debug_assert_eq!(prev.len(), current.len());
            let (prev_chunks, prev_tail) = prev.as_chunks::<4>();
            let (blocks, rest) = chunks.as_chunks::<64>();
            let (prev_blocks, prev_rest) = prev_chunks.as_chunks::<64>();
            for (block, prev_block) in blocks.iter().zip(prev_blocks.iter()) {
                let mut block_hits = 0u32;
                for (chunk, prev_chunk) in block.iter().zip(prev_block.iter()) {
                    block_hits += u32::from(
                        u32::from_ne_bytes(*chunk) == target
                            && u32::from_ne_bytes(*prev_chunk) != target,
                    );
                }
                missing += block_hits as usize;
            }
            for (chunk, prev_chunk) in rest.iter().zip(prev_rest.iter()) {
                missing += usize::from(
                    u32::from_ne_bytes(*chunk) == target
                        && u32::from_ne_bytes(*prev_chunk) != target,
                );
            }
            if !tail.is_empty() && tail == &s4[..tail.len()] && prev_tail != tail {
                missing += 1;
            }
        }
    }
    missing
}

/// Settle a device-to-host readback staged in two equal-length mutable halves (`low`
/// for even copies pre-filled with `SENTINELS[0]`, `high` for odd copies pre-filled
/// with `SENTINELS[1]`), then validate and decode with `decode`.
///
/// The first `ready` copies (`1` for [`Witness::Landed`], `2` for [`Witness::Agree`])
/// were already submitted and fenced on the copy stream. If either the sentinel/witness
/// check or `decode` fails, `recopy` issues a fresh stream-ordered copy into the
/// alternate half (up to [`RECOPY_LIMIT`] recopies).
///
/// If all copies land and agree consistently yet fail semantic validation (`decode`),
/// the last semantic error is returned directly; if copies never land or agree, an
/// [`ExecutionError::Completion`] unsettled error is returned.
pub(crate) fn settle_device_and_decode<T>(
    site: ReadbackSite,
    witness: Witness,
    low: &mut [u8],
    high: &mut [u8],
    ready: u32,
    mut recopy: impl FnMut(&mut [u8]) -> Result<()>,
    mut decode: impl FnMut(&[u8]) -> Result<T>,
) -> Result<T> {
    debug_assert_eq!(low.len(), high.len());
    if low.is_empty() {
        return decode(&[]);
    }
    let initial = witness.initial_copies();

    // Fast path: healthy pre-enqueued copies with zero fault injection active.
    if !fault::is_active() {
        match witness {
            Witness::Landed if ready >= 1 && !has_sentinel_u32(low, SENTINELS[0]) => {
                if let Ok(value) = decode(low) {
                    return Ok(value);
                }
            }
            Witness::Agree
                if ready >= 2 && slices_agree_and_landed(low, high, SENTINELS[0]) =>
            {
                if let Ok(value) = decode(high) {
                    return Ok(value);
                }
            }
            _ => {}
        }
    }

    let max_copies = initial.saturating_add(RECOPY_LIMIT);
    let mut previous_landed = false;
    let mut unlanded = 0usize;
    let mut disagreements = 0u32;
    let mut semantic_retries = 0u32;
    let mut last_semantic_error: Option<Error> = None;
    let mut copies = 0u32;

    while copies < max_copies {
        let half = (copies % 2) as usize;
        let sentinel = SENTINELS[half];
        let (current, other) = if half == 0 {
            (&mut *low, &*high)
        } else {
            (&mut *high, &*low)
        };
        if copies >= ready {
            fill_sentinel_u32(current, sentinel);
            recopy(current)?;
        }
        fault::inject(site, current, |slot| fill_sentinel_u32(slot, sentinel));
        let previous = (copies > 0).then_some(other);
        copies += 1;
        let missing = unlanded_words(current, sentinel, previous);
        if missing > 0 {
            unlanded = unlanded.saturating_add(missing);
            previous_landed = false;
            continue;
        }
        let witness_ok = match witness {
            Witness::Landed => true,
            Witness::Agree if previous_landed => {
                let agree = previous.is_some_and(|prev| prev == &*current);
                if !agree {
                    disagreements += 1;
                }
                agree
            }
            Witness::Agree => false,
        };
        if !witness_ok {
            previous_landed = true;
            continue;
        }
        match decode(current) {
            Ok(value) => {
                let extra = copies.saturating_sub(initial);
                if extra > 0 || unlanded > 0 || disagreements > 0 || semantic_retries > 0 {
                    RECOPIES_TOTAL.fetch_add(u64::from(extra.max(1)), Ordering::Relaxed);
                    eprintln!(
                        "[readback] site={} mode=device unlanded_words={unlanded} \
                         disagreements={disagreements} semantic_retries={semantic_retries} \
                         recopies={extra} settled=yes",
                        site.name()
                    );
                }
                return Ok(value);
            }
            Err(error) => {
                semantic_retries += 1;
                last_semantic_error = Some(error);
                previous_landed = false;
            }
        }
    }

    let extra = copies.saturating_sub(initial);
    RECOPIES_TOTAL.fetch_add(u64::from(extra), Ordering::Relaxed);
    UNSETTLED_TOTAL.fetch_add(1, Ordering::Relaxed);
    eprintln!(
        "[readback] site={} mode=device unlanded_words={unlanded} \
         disagreements={disagreements} semantic_retries={semantic_retries} \
         recopies={extra} settled=no",
        site.name()
    );
    if let Some(error) = last_semantic_error {
        return Err(error);
    }
    Err(Error::execution(
        ExecutionError::Completion,
        format!(
            "host readback at {} never settled after {copies} copies \
             ({unlanded} unlanded words, {disagreements} disagreements)",
            site.name()
        ),
    ))
}

#[inline]
fn mapped_retry_backoff(attempt: u32) {
    #[cfg(test)]
    {
        let _ = attempt;
        std::hint::spin_loop();
    }
    #[cfg(not(test))]
    {
        if attempt < 8 {
            std::hint::spin_loop();
        } else if attempt < 16 {
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_micros(20));
        }
    }
}

/// Settle a mapped-host readback whose active region was pre-filled with the sentinel
/// before graph launch. Takes two `Acquire`-fenced snapshots via `snapshot`, verifies
/// byte equality and zero unlanded sentinel words, and validates with `decode`,
/// retrying up to [`MAPPED_RETRY_LIMIT`] times before failing closed.
pub(crate) fn settle_mapped_and_decode<T>(
    site: ReadbackSite,
    sentinel_kind: MappedSentinel,
    len: usize,
    scratch: &mut Vec<u8>,
    snapshot: impl FnMut(&mut [u8]),
    decode: impl FnMut(&[u8]) -> Result<T>,
) -> Result<T> {
    if len == 0 {
        let mut decode = decode;
        return decode(&[]);
    }
    let need = len
        .checked_mul(2)
        .ok_or_else(|| Error::execution(ExecutionError::State, "mapped readback size overflow"))?;
    if scratch.len() < need {
        scratch.resize(need, 0);
    }
    let (low, high) = scratch[..need].split_at_mut(len);
    settle_mapped_slices(site, sentinel_kind, low, high, snapshot, decode)
}

fn settle_mapped_slices<T>(
    site: ReadbackSite,
    sentinel_kind: MappedSentinel,
    low: &mut [u8],
    high: &mut [u8],
    mut snapshot: impl FnMut(&mut [u8]),
    mut decode: impl FnMut(&[u8]) -> Result<T>,
) -> Result<T> {
    let mut unlanded_attempts = 0u32;
    let mut disagreements = 0u32;
    let mut semantic_retries = 0u32;
    let mut last_semantic_error: Option<Error> = None;

    for attempt in 0..=MAPPED_RETRY_LIMIT {
        std::sync::atomic::fence(Ordering::Acquire);
        snapshot(low);
        fault::inject(site, low, |slot| match sentinel_kind {
            MappedSentinel::U32 => fill_sentinel_u32(slot, SENTINELS[0]),
            MappedSentinel::U64 => fill_sentinel_u64(slot, SENTINEL_U64),
        });
        std::sync::atomic::fence(Ordering::Acquire);
        snapshot(high);
        fault::inject(site, high, |slot| match sentinel_kind {
            MappedSentinel::U32 => fill_sentinel_u32(slot, SENTINELS[0]),
            MappedSentinel::U64 => fill_sentinel_u64(slot, SENTINEL_U64),
        });

        let clean = match sentinel_kind {
            MappedSentinel::U32 => slices_agree_and_landed(low, high, SENTINELS[0]),
            MappedSentinel::U64 => low == high && !has_sentinel_u64(low, SENTINEL_U64),
        };
        if !clean {
            let unlanded = match sentinel_kind {
                MappedSentinel::U32 => {
                    has_sentinel_u32(low, SENTINELS[0]) || has_sentinel_u32(high, SENTINELS[0])
                }
                MappedSentinel::U64 => {
                    has_sentinel_u64(low, SENTINEL_U64) || has_sentinel_u64(high, SENTINEL_U64)
                }
            };
            if unlanded {
                unlanded_attempts += 1;
            } else {
                disagreements += 1;
            }
            if attempt < MAPPED_RETRY_LIMIT {
                mapped_retry_backoff(attempt);
                continue;
            }
            break;
        }

        match decode(high) {
            Ok(value) => {
                if attempt > 0 {
                    MAPPED_RETRIES_TOTAL.fetch_add(u64::from(attempt), Ordering::Relaxed);
                    eprintln!(
                        "[readback] site={} mode=mapped unlanded_attempts={unlanded_attempts} \
                         disagreements={disagreements} semantic_retries={semantic_retries} \
                         retries={attempt} settled=yes",
                        site.name()
                    );
                }
                return Ok(value);
            }
            Err(error) => {
                semantic_retries += 1;
                last_semantic_error = Some(error);
                if attempt < MAPPED_RETRY_LIMIT {
                    mapped_retry_backoff(attempt);
                }
            }
        }
    }

    MAPPED_RETRIES_TOTAL.fetch_add(u64::from(MAPPED_RETRY_LIMIT), Ordering::Relaxed);
    UNSETTLED_TOTAL.fetch_add(1, Ordering::Relaxed);
    eprintln!(
        "[readback] site={} mode=mapped unlanded_attempts={unlanded_attempts} \
         disagreements={disagreements} semantic_retries={semantic_retries} \
         retries={MAPPED_RETRY_LIMIT} settled=no",
        site.name()
    );
    if let Some(error) = last_semantic_error {
        return Err(error);
    }
    Err(Error::execution(
        ExecutionError::Completion,
        format!(
            "mapped-host readback at {} never settled after {} attempts \
             ({unlanded_attempts} unlanded, {disagreements} disagreements)",
            site.name(),
            MAPPED_RETRY_LIMIT + 1
        ),
    ))
}

/// Thread-scoped CPU fault-injection test double for readback settlement tests.
/// Compiles to zero-cost no-ops outside `#[cfg(test)]`.
pub(crate) mod fault {
    use super::ReadbackSite;

    #[cfg(test)]
    use std::cell::RefCell;
    #[cfg(test)]
    use std::collections::HashMap;

    #[cfg(test)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum FaultKind {
        /// Entire copy failed to land (keeps sentinel pre-fill).
        Unlanded,
        /// Trailing `n` bytes failed to land while leading bytes landed.
        TornTail(usize),
        /// Leading `n` bytes failed to land while trailing bytes landed.
        TornPrefix(usize),
        /// Copy wrote all zeros instead of real data.
        Zeros,
        /// Copy returned bytes observed on the previous copy at the same site.
        Previous,
        /// Overwrite one 32-bit word at byte offset `offset` with `value`.
        CorruptWord { offset: usize, value: u32 },
    }

    #[cfg(test)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct FaultPlan {
        pub(crate) site: Option<ReadbackSite>,
        pub(crate) kind: FaultKind,
        /// 1-based copy index of the first faulted copy at this site.
        pub(crate) first: u64,
        /// Number of consecutive faulted copies starting at `first`.
        pub(crate) count: u64,
    }

    #[cfg(test)]
    impl FaultPlan {
        pub(crate) const fn new(
            site: ReadbackSite,
            kind: FaultKind,
            first: u64,
            count: u64,
        ) -> Self {
            Self {
                site: Some(site),
                kind,
                first,
                count,
            }
        }

        fn matches(&self, site: ReadbackSite, copy: u64) -> bool {
            self.site.is_none_or(|target| target == site)
                && copy >= self.first
                && copy < self.first.saturating_add(self.count)
        }
    }

    #[cfg(test)]
    struct State {
        plan: FaultPlan,
        copies: HashMap<ReadbackSite, u64>,
        last: HashMap<ReadbackSite, Vec<u8>>,
        injected: u64,
    }

    #[cfg(test)]
    impl State {
        fn new(plan: FaultPlan) -> Self {
            Self {
                plan,
                copies: HashMap::new(),
                last: HashMap::new(),
                injected: 0,
            }
        }

        fn apply(&mut self, site: ReadbackSite, bytes: &mut [u8], unland: &dyn Fn(&mut [u8])) {
            let entry = self.copies.entry(site).or_insert(0);
            *entry += 1;
            let copy = *entry;
            let original = bytes.to_vec();
            if self.plan.matches(site, copy) {
                match self.plan.kind {
                    FaultKind::Unlanded => unland(bytes),
                    FaultKind::TornTail(tail_len) => {
                        let keep = bytes.len().saturating_sub(tail_len);
                        let mut full = vec![0u8; bytes.len()];
                        unland(&mut full);
                        bytes[keep..].copy_from_slice(&full[keep..]);
                    }
                    FaultKind::TornPrefix(prefix_len) => {
                        let end = prefix_len.min(bytes.len());
                        let mut full = vec![0u8; bytes.len()];
                        unland(&mut full);
                        bytes[..end].copy_from_slice(&full[..end]);
                    }
                    FaultKind::Zeros => bytes.fill(0),
                    FaultKind::Previous => {
                        let prev = self.last.get(&site).map(Vec::as_slice).unwrap_or(&[]);
                        bytes.fill(0);
                        let n = prev.len().min(bytes.len());
                        bytes[..n].copy_from_slice(&prev[..n]);
                    }
                    FaultKind::CorruptWord { offset, value } => {
                        if let Some(dst) = bytes.get_mut(offset..offset + 4) {
                            dst.copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
                self.injected += 1;
            }
            self.last.insert(site, original);
        }
    }

    #[cfg(test)]
    thread_local! {
        static LOCAL: RefCell<Option<State>> = const { RefCell::new(None) };
    }

    #[inline]
    pub(super) fn is_active() -> bool {
        #[cfg(test)]
        {
            LOCAL.with(|local| local.borrow().is_some())
        }
        #[cfg(not(test))]
        {
            false
        }
    }

    pub(super) fn inject(site: ReadbackSite, bytes: &mut [u8], unland: impl Fn(&mut [u8])) {
        #[cfg(test)]
        LOCAL.with(|local| {
            if let Some(state) = local.borrow_mut().as_mut() {
                state.apply(site, bytes, &unland);
            }
        });
        #[cfg(not(test))]
        let _ = (site, bytes, unland);
    }

    #[cfg(test)]
    pub(crate) struct Installed(());

    #[cfg(test)]
    impl Installed {
        pub(crate) fn injected(&self) -> u64 {
            LOCAL.with(|local| local.borrow().as_ref().map_or(0, |s| s.injected))
        }
    }

    #[cfg(test)]
    impl Drop for Installed {
        fn drop(&mut self) {
            LOCAL.with(|local| local.borrow_mut().take());
        }
    }

    #[cfg(test)]
    pub(crate) fn install(plan: FaultPlan) -> Installed {
        LOCAL.with(|local| *local.borrow_mut() = Some(State::new(plan)));
        Installed(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentinel_bit_patterns_are_invalid_in_every_readback_domain() {
        for sentinel in SENTINELS {
            let as_f32 = f32::from_bits(sentinel);
            assert!(as_f32.is_nan(), "sentinel {sentinel:#x} must be f32 NaN");
            assert!(!(0.0..=1.0).contains(&as_f32));
            assert_ne!(as_f32, -1.0);
            let as_i32 = sentinel as i32;
            assert!(as_i32 < -1, "sentinel {sentinel:#x} must be < -1 as i32");
            let tiled = (sentinel as u64) | ((sentinel as u64) << 32);
            assert!((tiled as i64) < -1, "tiled sentinel must be < -1 as i64");
        }
        assert_ne!(SENTINELS[0], SENTINELS[1]);
        let b0 = SENTINELS[0].to_le_bytes();
        let b1 = SENTINELS[1].to_le_bytes();
        assert_ne!(b0[0], b1[0]);
        assert_ne!(b0[1], b1[1]);
        assert_ne!(b0[2], b1[2]);
    }

    #[test]
    fn avx2_and_scalar_sentinel_helpers_match_across_lengths_and_boundaries() {
        let s0 = SENTINELS[0];
        let s0_bytes = s0.to_le_bytes();
        let lengths = [
            0usize, 1, 2, 3, 4, 5, 7, 15, 31, 32, 33, 63, 64, 65, 127, 128, 129, 159, 160, 255,
            256, 257, 512, 4097,
        ];
        for len in lengths {
            let mut buf = vec![0u8; len];
            fill_sentinel_u32(&mut buf, s0);
            for (i, &b) in buf.iter().enumerate() {
                assert_eq!(b, s0_bytes[i % 4], "fill mismatch len={len} i={i}");
            }
            assert_eq!(has_sentinel_u32(&buf, s0), len > 0);

            // Clean buffer guaranteed free of sentinel words and partial tails.
            let mut clean: Vec<u8> = (0..len).map(|i| ((i * 29 + 7) & 0x7F) as u8).collect();
            let high = clean.clone();
            assert!(!has_sentinel_u32(&clean, s0));
            assert_eq!(unlanded_words(&clean, s0, None), 0);
            assert!(slices_agree_and_landed(&clean, &high, s0));

            if len > 0 {
                for pos in [0, len / 2, len - 1] {
                    let mut diff = high.clone();
                    diff[pos] ^= 0x40;
                    assert!(!slices_agree_and_landed(&clean, &diff, s0));
                }
            }
            if len >= 4 {
                let last_word = (len / 4 - 1) * 4;
                for off in [0, 32.min(last_word), 124.min(last_word), last_word] {
                    let mut poisoned = clean.clone();
                    poisoned[off..off + 4].copy_from_slice(&s0_bytes);
                    assert!(has_sentinel_u32(&poisoned, s0));
                    assert_eq!(unlanded_words(&poisoned, s0, None), 1);
                    assert!(!slices_agree_and_landed(&poisoned, &poisoned, s0));
                    // Same word in `previous` proves real payload data, not unlanded.
                    assert_eq!(unlanded_words(&poisoned, s0, Some(&poisoned)), 0);
                }
            }
            let rem = len % 4;
            if rem > 0 {
                clean[len - rem..].copy_from_slice(&s0_bytes[..rem]);
                assert!(has_sentinel_u32(&clean, s0));
                assert!(!slices_agree_and_landed(&clean, &clean, s0));
            }
        }
    }

    #[test]
    fn settle_device_recovers_from_unlanded_torn_and_disagreeing_copies() {
        let payload: Vec<u8> = (0..512).map(|i| ((i * 19 + 3) & 0x7F) as u8).collect();
        for (site, witness, kind, count) in [
            (
                ReadbackSite::CompletionRecords,
                Witness::Landed,
                fault::FaultKind::Unlanded,
                2,
            ),
            (
                ReadbackSite::CompletionRecords,
                Witness::Landed,
                fault::FaultKind::TornTail(64),
                2,
            ),
            (
                ReadbackSite::ProposalConfidence,
                Witness::Agree,
                fault::FaultKind::Unlanded,
                2,
            ),
            (
                ReadbackSite::SpeculativeSurvival,
                Witness::Agree,
                fault::FaultKind::TornPrefix(32),
                2,
            ),
            (
                ReadbackSite::PackedGrammarDrafts,
                Witness::Agree,
                fault::FaultKind::Zeros,
                1,
            ),
        ] {
            let guard = fault::install(fault::FaultPlan::new(site, kind, 1, count));
            let mut low = payload.clone();
            let mut high = payload.clone();
            let mut recopies = 0u32;
            let got = settle_device_and_decode(
                site,
                witness,
                &mut low,
                &mut high,
                witness.initial_copies(),
                |slot| {
                    recopies += 1;
                    slot.copy_from_slice(&payload);
                    Ok(())
                },
                |bytes| Ok(bytes.to_vec()),
            )
            .unwrap();
            assert_eq!(got, payload);
            assert_eq!(guard.injected(), count);
            assert!(recopies >= 1);
            drop(guard);
        }

        // Even two consecutive zeroed copies on an Agree site recover when the per-row
        // semantic validator rejects the zeroed data (e.g. readiness timestamps).
        let guard = fault::install(fault::FaultPlan::new(
            ReadbackSite::ReadinessTimestamps,
            fault::FaultKind::Zeros,
            1,
            2,
        ));
        let mut low = payload.clone();
        let mut high = payload.clone();
        let mut recopies = 0u32;
        let got = settle_device_and_decode(
            ReadbackSite::ReadinessTimestamps,
            Witness::Agree,
            &mut low,
            &mut high,
            2,
            |slot| {
                recopies += 1;
                slot.copy_from_slice(&payload);
                Ok(())
            },
            |bytes| {
                if bytes.iter().all(|&b| b == 0) {
                    Err(Error::execution(
                        ExecutionError::Completion,
                        "zeroed payload rejected",
                    ))
                } else {
                    Ok(bytes.to_vec())
                }
            },
        )
        .unwrap();
        assert_eq!(got, payload);
        assert_eq!(guard.injected(), 2);
        assert!(recopies >= 2);
        drop(guard);
    }

    #[test]
    fn settle_device_accepts_genuine_payload_matching_either_sentinel() {
        for sentinel in SENTINELS {
            let mut payload = vec![0x2Au8; 256];
            payload[0..4].copy_from_slice(&sentinel.to_le_bytes());
            payload[252..256].copy_from_slice(&sentinel.to_le_bytes());
            for (site, witness) in [
                (ReadbackSite::CompletionRecords, Witness::Landed),
                (ReadbackSite::ProposalConfidence, Witness::Agree),
            ] {
                let mut low = payload.clone();
                let mut high = payload.clone();
                let got = settle_device_and_decode(
                    site,
                    witness,
                    &mut low,
                    &mut high,
                    witness.initial_copies(),
                    |slot| {
                        slot.copy_from_slice(&payload);
                        Ok(())
                    },
                    |bytes| Ok(bytes.to_vec()),
                )
                .unwrap();
                assert_eq!(got, payload);
            }
        }
    }

    #[test]
    fn settle_device_fails_closed_when_copies_never_land_or_never_validate() {
        // Persistent unlanded copies -> unsettled Completion error.
        let guard = fault::install(fault::FaultPlan::new(
            ReadbackSite::ProposalConfidence,
            fault::FaultKind::Unlanded,
            1,
            32,
        ));
        let mut low = vec![0x11u8; 128];
        let mut high = vec![0x11u8; 128];
        let err = settle_device_and_decode(
            ReadbackSite::ProposalConfidence,
            Witness::Agree,
            &mut low,
            &mut high,
            2,
            |slot| {
                slot.fill(0x11);
                Ok(())
            },
            |bytes| Ok(bytes.to_vec()),
        )
        .unwrap_err();
        assert!(err.to_string().contains("never settled"), "{err}");
        assert!(guard.injected() >= u64::from(RECOPY_LIMIT));
        drop(guard);

        // Persistent semantic failure -> preserves exact semantic error.
        let mut low = vec![0x22u8; 128];
        let mut high = vec![0x22u8; 128];
        let err = settle_device_and_decode::<()>(
            ReadbackSite::ReadinessTimestamps,
            Witness::Agree,
            &mut low,
            &mut high,
            2,
            |slot| {
                slot.fill(0x22);
                Ok(())
            },
            |_| {
                Err(Error::execution(
                    ExecutionError::Completion,
                    "readiness timestamps must be positive and ordered",
                ))
            },
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("readiness timestamps must be positive and ordered"),
            "{err}"
        );
    }

    #[test]
    fn settle_mapped_recovers_from_unlanded_and_torn_reads_for_small_and_large_buffers() {
        for (len, sentinel_kind) in [
            (64usize, MappedSentinel::U32),
            (6144usize, MappedSentinel::U32),
            (48usize, MappedSentinel::U64),
        ] {
            let payload: Vec<u8> = (0..len).map(|i| ((i * 13 + 5) & 0x7F) as u8).collect();
            let guard = fault::install(fault::FaultPlan::new(
                ReadbackSite::ProposalConfidence,
                fault::FaultKind::TornTail(16),
                1,
                3,
            ));
            let mut scratch = Vec::new();
            let got = settle_mapped_and_decode(
                ReadbackSite::ProposalConfidence,
                sentinel_kind,
                len,
                &mut scratch,
                |dst| dst.copy_from_slice(&payload),
                |bytes| Ok(bytes.to_vec()),
            )
            .unwrap();
            assert_eq!(got, payload);
            assert_eq!(guard.injected(), 3);
            drop(guard);
        }
    }
}
