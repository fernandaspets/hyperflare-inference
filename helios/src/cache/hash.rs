/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use blake2::digest::consts::U16;
use blake2::{Blake2b, Digest};

use crate::Result;

pub use flare_selene::{HASH_BLOCK_TOKENS, PrefixKey};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConditioningEvent {
    pub position: u64,
    pub identity: [u8; 32],
}

/// Incremental token and conditioning identity for a single model/recipe.
/// Hash blocks contain 64 tokens independently of physical cache page geometry.
///
/// Events belong to token positions in the appended segment. Events at the same
/// position retain caller order. A boundary at N contains positions less than N;
/// appending conditioning at N cannot change that boundary's digest.
#[derive(Clone, Debug)]
pub struct PrefixHistory {
    identity: [u8; 32],
    boundaries: Vec<PrefixKey>,
    tail: Vec<u32>,
    tail_events: Vec<ConditioningEvent>,
    tokens: Vec<u32>,
    events: Vec<ConditioningEvent>,
}

const PREFIX_BLOCK_DOMAIN: &[u8; 22] = b"flare-prefix-block-v1\0";
/// Serialized byte length of one event-free 64-token block hash input:
/// 22-byte domain tag + 32-byte model identity + 16-byte parent digest +
/// 8-byte consumed count + 64×4-byte little-endian tokens + 8-byte zero event count.
const PREFIX_EVENT_FREE_FRAME_LEN: usize = 22 + 32 + 16 + 8 + HASH_BLOCK_TOKENS * 4 + 8;

#[inline]
fn init_event_free_block_frame(identity: [u8; 32]) -> [u8; PREFIX_EVENT_FREE_FRAME_LEN] {
    let mut frame = [0u8; PREFIX_EVENT_FREE_FRAME_LEN];
    frame[..22].copy_from_slice(PREFIX_BLOCK_DOMAIN);
    frame[22..54].copy_from_slice(&identity);
    // Trailing bytes 334..342 remain 0u64.to_le_bytes() (zero conditioning events).
    frame
}

#[inline]
fn push_event_free_block_boundary(
    frame: &mut [u8; PREFIX_EVENT_FREE_FRAME_LEN],
    boundaries: &mut Vec<PrefixKey>,
    block_tokens: &[u32],
) {
    debug_assert_eq!(block_tokens.len(), HASH_BLOCK_TOKENS);
    let parent = *boundaries.last().unwrap();
    let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
    frame[54..70].copy_from_slice(&parent.digest);
    frame[70..78].copy_from_slice(&consumed_tokens.to_le_bytes());
    for (dst, &token) in frame[78..334].chunks_exact_mut(4).zip(block_tokens.iter()) {
        dst.copy_from_slice(&token.to_le_bytes());
    }
    let mut hash = Blake2b::<U16>::new();
    hash.update(&*frame);
    boundaries.push(PrefixKey {
        consumed_tokens,
        digest: hash.finalize().into(),
    });
}

#[inline]
fn validate_conditioning_events(start: u64, end: u64, events: &[ConditioningEvent]) -> Result<()> {
    let mut last_position = start;
    for event in events {
        if event.position < last_position || event.position >= end {
            return Err(
                "conditioning events must be ordered within the appended token segment".into(),
            );
        }
        last_position = event.position;
    }
    Ok(())
}

#[inline]
fn update_tokens_le(hash: &mut Blake2b<U16>, tokens: &[u32]) {
    let mut buf = [0u8; HASH_BLOCK_TOKENS * 4];
    for chunk in tokens.chunks(HASH_BLOCK_TOKENS) {
        for (dst, token) in buf.chunks_exact_mut(4).zip(chunk.iter()) {
            dst.copy_from_slice(&token.to_le_bytes());
        }
        hash.update(&buf[..chunk.len() * 4]);
    }
}

impl PrefixHistory {
    fn push_block_boundary(
        identity: [u8; 32],
        boundaries: &mut Vec<PrefixKey>,
        block_tokens: &[u32],
        block_events: &[ConditioningEvent],
    ) {
        debug_assert_eq!(block_tokens.len(), HASH_BLOCK_TOKENS);
        let parent = *boundaries.last().unwrap();
        let consumed_tokens = parent.consumed_tokens + HASH_BLOCK_TOKENS as u64;
        let mut hash = Blake2b::<U16>::new();
        hash.update(PREFIX_BLOCK_DOMAIN);
        hash.update(identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        update_tokens_le(&mut hash, block_tokens);
        hash.update((block_events.len() as u64).to_le_bytes());
        for event in block_events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        boundaries.push(PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        });
    }

    pub(crate) fn root_key_for<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> PrefixKey {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-root-v1\0");
        hash.update(identity);
        for (name, value) in parameters {
            let value = crate::model::contract::canonical_core_parameter(value);
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(value.to_bits().to_le_bytes());
        }
        PrefixKey {
            consumed_tokens: 0,
            digest: hash.finalize().into(),
        }
    }

    pub(crate) fn from_root_key(identity: [u8; 32], root_key: PrefixKey) -> Self {
        debug_assert_eq!(root_key.consumed_tokens, 0);
        Self {
            identity,
            boundaries: vec![root_key],
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: Vec::new(),
            events: Vec::new(),
        }
    }

    pub fn new(identity: [u8; 32]) -> Self {
        Self::with_core_parameters(identity, std::iter::empty::<(&str, f32)>())
    }

    pub fn with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        Self::from_root_key(identity, Self::root_key_for(identity, parameters))
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
    }

    pub(crate) fn tokens_slice(&self) -> &[u32] {
        &self.tokens
    }

    pub(crate) fn boundaries_with_root(&self) -> &[PrefixKey] {
        &self.boundaries
    }

    /// Number of aligned 64-token hash blocks strictly preceding the earliest
    /// conditioning event in this history (or all aligned blocks when event-free).
    pub(crate) fn event_free_aligned_blocks(&self) -> usize {
        let event_free_tokens = self.events.first().map_or(self.tokens.len(), |event| {
            (event.position as usize).min(self.tokens.len())
        });
        (event_free_tokens / HASH_BLOCK_TOKENS).min(self.boundaries.len().saturating_sub(1))
    }

    /// Consumes this history and returns its event-free aligned prefix
    /// `(root_key, tokens, boundaries_with_root)` without cloning `tokens` or `boundaries`.
    pub(crate) fn into_event_free_aligned_parts(mut self) -> (PrefixKey, Vec<u32>, Vec<PrefixKey>) {
        let root_key = self.boundaries[0];
        let aligned_blocks = self.event_free_aligned_blocks();
        let aligned_tokens = aligned_blocks * HASH_BLOCK_TOKENS;
        self.tokens.truncate(aligned_tokens);
        self.boundaries.truncate(aligned_blocks + 1);
        (root_key, self.tokens, self.boundaries)
    }

    /// Approximate heap bytes currently reserved by this history.
    #[cfg(test)]
    pub(crate) fn heap_bytes(&self) -> usize {
        self.tokens.capacity() * std::mem::size_of::<u32>()
            + self.boundaries.capacity() * std::mem::size_of::<PrefixKey>()
            + self.tail.capacity() * std::mem::size_of::<u32>()
            + self.events.capacity() * std::mem::size_of::<ConditioningEvent>()
            + self.tail_events.capacity() * std::mem::size_of::<ConditioningEvent>()
    }

    /// Constructs a `PrefixHistory` from a caller-verified event-free aligned prefix
    /// (`seeded_boundaries`, length `matched_blocks + 1`, where every token in
    /// `0..matched_blocks * HASH_BLOCK_TOKENS` matches the seed and precedes all `events`),
    /// hashing only the remaining suffix tokens and conditioning events.
    ///
    /// Returns an error if `seeded_boundaries` does not start with `root_key`
    /// (`consumed_tokens == 0`), exceeds `tokens.len()`, has any boundary whose
    /// `consumed_tokens` does not match its aligned block offset, or covers a
    /// conditioning event.
    pub(crate) fn from_seeded_prefix(
        identity: [u8; 32],
        root_key: PrefixKey,
        seeded_boundaries: &[PrefixKey],
        tokens: &[u32],
        events: &[ConditioningEvent],
    ) -> Result<Self> {
        let end = u64::try_from(tokens.len()).map_err(|_| "token length overflow")?;
        validate_conditioning_events(0, end, events)?;
        if root_key.consumed_tokens != 0 || seeded_boundaries.first() != Some(&root_key) {
            return Err("seeded prefix root key mismatch".into());
        }
        let matched_blocks = seeded_boundaries.len() - 1;
        let matched_tokens = matched_blocks
            .checked_mul(HASH_BLOCK_TOKENS)
            .ok_or("seeded prefix length overflow")?;
        if matched_tokens > tokens.len() {
            return Err("seeded prefix exceeds prompt token length".into());
        }
        for (block_idx, boundary) in seeded_boundaries.iter().enumerate() {
            let expected = block_idx
                .checked_mul(HASH_BLOCK_TOKENS)
                .and_then(|n| u64::try_from(n).ok())
                .ok_or("seeded prefix length overflow")?;
            if boundary.consumed_tokens != expected {
                return Err("seeded prefix boundary token count mismatch".into());
            }
        }
        if events
            .first()
            .is_some_and(|event| event.position < matched_tokens as u64)
        {
            return Err("conditioning event precedes seeded prefix boundary".into());
        }
        let total_blocks = tokens.len() / HASH_BLOCK_TOKENS;
        let mut boundaries = Vec::with_capacity(total_blocks + 1);
        boundaries.extend_from_slice(seeded_boundaries);
        let mut history = Self {
            identity,
            boundaries,
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: tokens.to_vec(),
            events: events.to_vec(),
        };
        history.hash_suffix_from_aligned(matched_tokens, &tokens[matched_tokens..], events);
        Ok(history)
    }

    fn hash_suffix_from_aligned(
        &mut self,
        aligned_start_tokens: usize,
        suffix_tokens: &[u32],
        events: &[ConditioningEvent],
    ) {
        debug_assert!(self.tail.is_empty() && self.tail_events.is_empty());
        debug_assert_eq!(aligned_start_tokens % HASH_BLOCK_TOKENS, 0);
        if suffix_tokens.is_empty() {
            return;
        }
        // Hash all full event-free blocks strictly preceding the earliest event via
        // the single-frame Blake2b fast path before entering the per-token event loop.
        let event_free_suffix_tokens = events.first().map_or(suffix_tokens.len(), |event| {
            (event.position as usize)
                .saturating_sub(aligned_start_tokens)
                .min(suffix_tokens.len())
        });
        let event_free_blocks = event_free_suffix_tokens / HASH_BLOCK_TOKENS;
        let event_free_aligned = event_free_blocks * HASH_BLOCK_TOKENS;
        if event_free_blocks > 0 {
            let mut frame = init_event_free_block_frame(self.identity);
            for block in suffix_tokens[..event_free_aligned].chunks_exact(HASH_BLOCK_TOKENS) {
                push_event_free_block_boundary(&mut frame, &mut self.boundaries, block);
            }
        }
        let rest_tokens = &suffix_tokens[event_free_aligned..];
        if events.is_empty() {
            self.tail.extend_from_slice(rest_tokens);
            return;
        }
        let rest_start = (aligned_start_tokens + event_free_aligned) as u64;
        let mut event_index = 0usize;
        for (index, token) in rest_tokens.iter().enumerate() {
            let position = rest_start + index as u64;
            while event_index < events.len() && events[event_index].position == position {
                self.tail_events.push(events[event_index]);
                event_index += 1;
            }
            self.tail.push(*token);
            if self.tail.len() == HASH_BLOCK_TOKENS {
                Self::push_block_boundary(
                    self.identity,
                    &mut self.boundaries,
                    &self.tail,
                    &self.tail_events,
                );
                self.tail.clear();
                self.tail_events.clear();
            }
        }
    }

    pub fn token_count(&self) -> u64 {
        self.boundaries.last().unwrap().consumed_tokens + self.tail.len() as u64
    }

    pub fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        let end = usize::try_from(consumed_tokens).ok()?;
        if end > self.tokens.len() {
            return None;
        }
        let index = end / HASH_BLOCK_TOKENS;
        let parent = *self.boundaries.get(index)?;
        if end.is_multiple_of(HASH_BLOCK_TOKENS) {
            return Some(parent);
        }
        let start = index * HASH_BLOCK_TOKENS;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-tail-v1\0");
        hash.update(self.identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        update_tokens_le(&mut hash, &self.tokens[start..end]);
        let first = self.events.partition_point(|e| e.position < start as u64);
        let last = self
            .events
            .partition_point(|e| e.position < consumed_tokens);
        hash.update(((last - first) as u64).to_le_bytes());
        for event in &self.events[first..last] {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        Some(PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        })
    }

    pub fn aligned_boundaries(&self) -> &[PrefixKey] {
        &self.boundaries[1..]
    }

    /// All aligned hash-block boundaries starting from the root boundary at token 0.
    pub(super) fn bucket_boundaries(&self) -> &[PrefixKey] {
        &self.boundaries
    }

    /// Digest of the aligned boundary at or below `consumed_tokens`, which keys
    /// every endpoint inside that hash block in host-store buckets.
    pub fn bucket_at(&self, consumed_tokens: u64) -> Option<[u8; 16]> {
        let aligned = consumed_tokens - consumed_tokens % HASH_BLOCK_TOKENS as u64;
        self.key_at(aligned).map(|key| key.digest)
    }

    pub fn append(&mut self, tokens: &[u32], events: &[ConditioningEvent]) -> Result<()> {
        let start = self.token_count();
        let end = start
            .checked_add(tokens.len() as u64)
            .ok_or("token length overflow")?;
        validate_conditioning_events(start, end, events)?;
        self.tokens.extend_from_slice(tokens);
        self.events.extend_from_slice(events);
        self.boundaries
            .reserve((self.tail.len() + tokens.len()) / HASH_BLOCK_TOKENS);
        if events.is_empty() && self.tail_events.is_empty() {
            if self.tail.len() + tokens.len() < HASH_BLOCK_TOKENS {
                self.tail.extend_from_slice(tokens);
                return Ok(());
            }
            let mut frame = init_event_free_block_frame(self.identity);
            let mut rest = tokens;
            if !self.tail.is_empty() {
                let need = HASH_BLOCK_TOKENS - self.tail.len();
                let (head, tail_rest) = rest.split_at(need);
                self.tail.extend_from_slice(head);
                push_event_free_block_boundary(&mut frame, &mut self.boundaries, &self.tail);
                self.tail.clear();
                rest = tail_rest;
            }
            let mut chunks = rest.chunks_exact(HASH_BLOCK_TOKENS);
            for block in &mut chunks {
                push_event_free_block_boundary(&mut frame, &mut self.boundaries, block);
            }
            self.tail.extend_from_slice(chunks.remainder());
            return Ok(());
        }
        if self.tail.is_empty() && self.tail_events.is_empty() {
            self.hash_suffix_from_aligned(start as usize, tokens, events);
            return Ok(());
        }
        let mut event_index = 0;
        for (index, token) in tokens.iter().enumerate() {
            let position = start + index as u64;
            while event_index < events.len() && events[event_index].position == position {
                self.tail_events.push(events[event_index]);
                event_index += 1;
            }
            self.tail.push(*token);
            if self.tail.len() == HASH_BLOCK_TOKENS {
                Self::push_block_boundary(
                    self.identity,
                    &mut self.boundaries,
                    &self.tail,
                    &self.tail_events,
                );
                self.tail.clear();
                self.tail_events.clear();
            }
        }
        Ok(())
    }
}

impl flare_selene::History for PrefixHistory {
    fn token_count(&self) -> u64 {
        PrefixHistory::token_count(self)
    }

    fn key_at(&self, consumed_tokens: u64) -> Option<PrefixKey> {
        PrefixHistory::key_at(self, consumed_tokens)
    }

    fn aligned_boundaries(&self) -> &[PrefixKey] {
        PrefixHistory::aligned_boundaries(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_key_at(
        identity: [u8; 32],
        tokens: &[u32],
        events: &[ConditioningEvent],
        consumed_tokens: u64,
    ) -> PrefixKey {
        let mut root = Blake2b::<U16>::new();
        root.update(b"flare-prefix-root-v1\0");
        root.update(identity);
        let mut boundaries = vec![PrefixKey {
            consumed_tokens: 0,
            digest: root.finalize().into(),
        }];
        let end = consumed_tokens as usize;
        let full_blocks = end / HASH_BLOCK_TOKENS;
        for block_idx in 0..full_blocks {
            let start = block_idx * HASH_BLOCK_TOKENS;
            let block_end = start + HASH_BLOCK_TOKENS;
            let parent = *boundaries.last().unwrap();
            let mut hash = Blake2b::<U16>::new();
            hash.update(b"flare-prefix-block-v1\0");
            hash.update(identity);
            hash.update(parent.digest);
            hash.update((block_end as u64).to_le_bytes());
            for token in &tokens[start..block_end] {
                hash.update(token.to_le_bytes());
            }
            let block_events: Vec<_> = events
                .iter()
                .filter(|e| e.position >= start as u64 && e.position < block_end as u64)
                .collect();
            hash.update((block_events.len() as u64).to_le_bytes());
            for event in block_events {
                hash.update(event.position.to_le_bytes());
                hash.update(event.identity);
            }
            boundaries.push(PrefixKey {
                consumed_tokens: block_end as u64,
                digest: hash.finalize().into(),
            });
        }
        let parent = *boundaries.last().unwrap();
        if end.is_multiple_of(HASH_BLOCK_TOKENS) {
            return parent;
        }
        let tail_start = full_blocks * HASH_BLOCK_TOKENS;
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-tail-v1\0");
        hash.update(identity);
        hash.update(parent.digest);
        hash.update(consumed_tokens.to_le_bytes());
        for token in &tokens[tail_start..end] {
            hash.update(token.to_le_bytes());
        }
        let tail_events: Vec<_> = events
            .iter()
            .filter(|e| e.position >= tail_start as u64 && e.position < consumed_tokens)
            .collect();
        hash.update((tail_events.len() as u64).to_le_bytes());
        for event in tail_events {
            hash.update(event.position.to_le_bytes());
            hash.update(event.identity);
        }
        PrefixKey {
            consumed_tokens,
            digest: hash.finalize().into(),
        }
    }

    #[test]
    fn chunked_append_matches_reference_across_split_boundaries_and_events() {
        let identity = [0x5Au8; 32];
        let tokens: Vec<u32> = (0..(HASH_BLOCK_TOKENS * 8 + 19))
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ 0x1357_9BDF)
            .collect();

        // 1. Single bulk append (fast path from empty tail).
        let mut bulk = PrefixHistory::new(identity);
        bulk.append(&tokens, &[]).unwrap();

        // 2. Multi-chunk append crossing partial tails and exact block boundaries.
        let mut chunked = PrefixHistory::new(identity);
        for split in [0usize, 13, 64, 65, 191, 256, 333, tokens.len()].windows(2) {
            chunked.append(&tokens[split[0]..split[1]], &[]).unwrap();
        }

        // 3. One-token-at-a-time append.
        let mut single = PrefixHistory::new(identity);
        for &tok in &tokens {
            single.append(&[tok], &[]).unwrap();
        }

        assert_eq!(bulk.token_count(), tokens.len() as u64);
        assert_eq!(bulk.aligned_boundaries(), chunked.aligned_boundaries());
        assert_eq!(bulk.aligned_boundaries(), single.aligned_boundaries());
        for pos in [
            0u64,
            1,
            13,
            63,
            64,
            65,
            128,
            191,
            256,
            (tokens.len() - 1) as u64,
            tokens.len() as u64,
        ] {
            let expected = reference_key_at(identity, &tokens, &[], pos);
            assert_eq!(bulk.key_at(pos), Some(expected), "bulk mismatch at {pos}");
            assert_eq!(
                chunked.key_at(pos),
                Some(expected),
                "chunked mismatch at {pos}"
            );
            assert_eq!(
                single.key_at(pos),
                Some(expected),
                "single mismatch at {pos}"
            );
        }

        // 4. Conditioning event in a partial tail followed by an event-free bulk append
        //    must not drop `tail_events` via the event-free fast path.
        let events = vec![
            ConditioningEvent {
                position: 5,
                identity: [0xA1; 32],
            },
            ConditioningEvent {
                position: 5,
                identity: [0xB2; 32],
            },
            ConditioningEvent {
                position: 64,
                identity: [0xC3; 32],
            },
        ];
        let mut with_events = PrefixHistory::new(identity);
        with_events.append(&tokens[..20], &events[..2]).unwrap();
        with_events.append(&tokens[20..64], &[]).unwrap();
        with_events.append(&tokens[64..200], &events[2..]).unwrap();
        with_events.append(&tokens[200..], &[]).unwrap();

        for pos in [0u64, 5, 20, 64, 65, 128, 200, tokens.len() as u64] {
            let expected = reference_key_at(identity, &tokens, &events, pos);
            assert_eq!(
                with_events.key_at(pos),
                Some(expected),
                "event mismatch at {pos}"
            );
        }
    }

    #[test]
    fn seeded_prefix_and_late_conditioning_match_reference_bit_for_bit() {
        let identity = [0x3Cu8; 32];
        let base_tokens: Vec<u32> = (0..(HASH_BLOCK_TOKENS * 12 + 37))
            .map(|i| {
                (i as u32)
                    .wrapping_mul(1_664_525)
                    .wrapping_add(1_013_904_223)
            })
            .collect();
        let mut full_seed = PrefixHistory::new(identity);
        full_seed.append(&base_tokens, &[]).unwrap();
        let (root_key, seed_tokens, seed_boundaries) = full_seed.into_event_free_aligned_parts();
        assert_eq!(seed_tokens.len(), HASH_BLOCK_TOKENS * 12);
        assert_eq!(seed_boundaries.len(), 13);

        // Extend with both event-free and late-conditioning suffixes across every seed split.
        let mut extended = base_tokens[..HASH_BLOCK_TOKENS * 12].to_vec();
        extended.extend((0..(HASH_BLOCK_TOKENS * 5 + 23)).map(|i| 0xDEAD_0000u32 + i as u32));
        let late_events = vec![
            ConditioningEvent {
                position: (HASH_BLOCK_TOKENS * 13 + 7) as u64,
                identity: [0x11; 32],
            },
            ConditioningEvent {
                position: (HASH_BLOCK_TOKENS * 13 + 7) as u64,
                identity: [0x22; 32],
            },
            ConditioningEvent {
                position: (HASH_BLOCK_TOKENS * 16 + 63) as u64,
                identity: [0x33; 32],
            },
        ];

        for matched_blocks in [0usize, 1, 5, 11, 12] {
            let seeded = PrefixHistory::from_seeded_prefix(
                identity,
                root_key,
                &seed_boundaries[..=matched_blocks],
                &extended,
                &late_events,
            )
            .unwrap();
            let mut fresh = PrefixHistory::new(identity);
            fresh.append(&extended, &late_events).unwrap();

            assert_eq!(seeded.token_count(), fresh.token_count());
            assert_eq!(seeded.aligned_boundaries(), fresh.aligned_boundaries());
            for pos in [
                0u64,
                63,
                64,
                128,
                (HASH_BLOCK_TOKENS * 12) as u64,
                (HASH_BLOCK_TOKENS * 13 + 7) as u64,
                (HASH_BLOCK_TOKENS * 14) as u64,
                (HASH_BLOCK_TOKENS * 16 + 63) as u64,
                extended.len() as u64,
            ] {
                let expected = reference_key_at(identity, &extended, &late_events, pos);
                assert_eq!(seeded.key_at(pos), Some(expected));
                assert_eq!(fresh.key_at(pos), Some(expected));
            }
        }

        // Invalid conditioning events must still fail identically via `from_seeded_prefix`.
        let bad_events = vec![ConditioningEvent {
            position: extended.len() as u64,
            identity: [0x99; 32],
        }];
        assert!(
            PrefixHistory::from_seeded_prefix(
                identity,
                root_key,
                &seed_boundaries[..=4],
                &extended,
                &bad_events,
            )
            .is_err()
        );
    }

    #[test]
    fn from_seeded_prefix_rejects_invalid_seed_boundaries() {
        let identity = [0x4Du8; 32];
        let tokens: Vec<u32> = (0..(HASH_BLOCK_TOKENS * 4 + 11))
            .map(|i| i as u32 + 17)
            .collect();
        let mut fresh = PrefixHistory::new(identity);
        fresh.append(&tokens, &[]).unwrap();
        let (root_key, _seed_tokens, seed_boundaries) = fresh.into_event_free_aligned_parts();
        assert_eq!(seed_boundaries.len(), 5);

        // 1. Empty seeded_boundaries slice.
        assert!(PrefixHistory::from_seeded_prefix(identity, root_key, &[], &tokens, &[]).is_err());

        // 2. Root key mismatch on seeded_boundaries[0].
        let mut wrong_root = root_key;
        wrong_root.digest[0] ^= 0xFF;
        assert!(
            PrefixHistory::from_seeded_prefix(
                identity,
                wrong_root,
                &seed_boundaries[..=2],
                &tokens,
                &[],
            )
            .is_err()
        );

        // 3. Non-zero root_key.consumed_tokens even when seeded_boundaries[0] matches it.
        let mut nonzero_root = seed_boundaries[..=2].to_vec();
        nonzero_root[0].consumed_tokens = HASH_BLOCK_TOKENS as u64;
        assert!(
            PrefixHistory::from_seeded_prefix(
                identity,
                nonzero_root[0],
                &nonzero_root,
                &tokens,
                &[],
            )
            .is_err()
        );

        // 4. Seeded boundaries exceed prompt token length.
        assert!(
            PrefixHistory::from_seeded_prefix(
                identity,
                root_key,
                &seed_boundaries,
                &tokens[..HASH_BLOCK_TOKENS * 3],
                &[],
            )
            .is_err()
        );

        // 5. Corrupted terminal or interior boundary consumed_tokens count.
        let mut bad_terminal = seed_boundaries[..=2].to_vec();
        bad_terminal[2].consumed_tokens = (HASH_BLOCK_TOKENS * 3) as u64;
        assert!(
            PrefixHistory::from_seeded_prefix(identity, root_key, &bad_terminal, &tokens, &[])
                .is_err()
        );
        let mut bad_interior = seed_boundaries[..=3].to_vec();
        bad_interior[1].consumed_tokens = (HASH_BLOCK_TOKENS + 1) as u64;
        assert!(
            PrefixHistory::from_seeded_prefix(identity, root_key, &bad_interior, &tokens, &[])
                .is_err()
        );

        // 6. Conditioning event strictly preceding the seeded boundary is rejected,
        //    whereas an event exactly at the seeded boundary succeeds and matches fresh hashing.
        let covered_event = [ConditioningEvent {
            position: (HASH_BLOCK_TOKENS * 2 - 1) as u64,
            identity: [0xA5; 32],
        }];
        assert!(
            PrefixHistory::from_seeded_prefix(
                identity,
                root_key,
                &seed_boundaries[..=2],
                &tokens,
                &covered_event,
            )
            .is_err()
        );

        let boundary_event = [ConditioningEvent {
            position: (HASH_BLOCK_TOKENS * 2) as u64,
            identity: [0xA5; 32],
        }];
        let seeded = PrefixHistory::from_seeded_prefix(
            identity,
            root_key,
            &seed_boundaries[..=2],
            &tokens,
            &boundary_event,
        )
        .unwrap();
        let mut expected = PrefixHistory::new(identity);
        expected.append(&tokens, &boundary_event).unwrap();
        assert_eq!(seeded.aligned_boundaries(), expected.aligned_boundaries());
        assert_eq!(
            seeded.key_at(tokens.len() as u64),
            expected.key_at(tokens.len() as u64)
        );
    }
}
