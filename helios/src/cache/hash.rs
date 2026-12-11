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
        hash.update(b"flare-prefix-block-v1\0");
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

    pub fn new(identity: [u8; 32]) -> Self {
        Self::with_core_parameters(identity, std::iter::empty::<(&str, f32)>())
    }

    pub fn with_core_parameters<'a>(
        identity: [u8; 32],
        parameters: impl IntoIterator<Item = (&'a str, f32)>,
    ) -> Self {
        let mut hash = Blake2b::<U16>::new();
        hash.update(b"flare-prefix-root-v1\0");
        hash.update(identity);
        for (name, value) in parameters {
            let value = crate::model::contract::canonical_core_parameter(value);
            hash.update((name.len() as u64).to_le_bytes());
            hash.update(name.as_bytes());
            hash.update(value.to_bits().to_le_bytes());
        }
        Self {
            identity,
            boundaries: vec![PrefixKey {
                consumed_tokens: 0,
                digest: hash.finalize().into(),
            }],
            tail: Vec::with_capacity(HASH_BLOCK_TOKENS),
            tail_events: Vec::new(),
            tokens: Vec::new(),
            events: Vec::new(),
        }
    }

    pub fn identity(&self) -> [u8; 32] {
        self.identity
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
        let mut last_position = start;
        for event in events {
            if event.position < last_position || event.position >= end {
                return Err(
                    "conditioning events must be ordered within the appended token segment".into(),
                );
            }
            last_position = event.position;
        }
        self.tokens.extend_from_slice(tokens);
        self.events.extend_from_slice(events);
        self.boundaries
            .reserve((self.tail.len() + tokens.len()) / HASH_BLOCK_TOKENS);
        if events.is_empty() && self.tail_events.is_empty() {
            let mut rest = tokens;
            if !self.tail.is_empty() {
                let need = HASH_BLOCK_TOKENS - self.tail.len();
                if rest.len() < need {
                    self.tail.extend_from_slice(rest);
                    return Ok(());
                }
                let (head, tail_rest) = rest.split_at(need);
                self.tail.extend_from_slice(head);
                Self::push_block_boundary(self.identity, &mut self.boundaries, &self.tail, &[]);
                self.tail.clear();
                rest = tail_rest;
            }
            let mut chunks = rest.chunks_exact(HASH_BLOCK_TOKENS);
            for block in &mut chunks {
                Self::push_block_boundary(self.identity, &mut self.boundaries, block, &[]);
            }
            self.tail.extend_from_slice(chunks.remainder());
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
        for split in [0usize, 13, 64, 65, 191, 256, 333, tokens.len()]
            .windows(2)
        {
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
}
