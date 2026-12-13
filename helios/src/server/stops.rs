/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::{Arc, Mutex, OnceLock};

use crate::{AdmissionError, Error, Result};

/// Maximum distinct compiled `StringAc` / `TokenAc` automata kept resident in the
/// shared process-wide LRU cache. Sized so high-concurrency C256–C2048 workloads
/// sharing stop lists reuse a single `Arc` instead of rebuilding and retaining
/// `O(C)` copies (~56 KiB each at the 4,096-byte stop budget).
const STOP_AC_CACHE_CAP: usize = 64;
/// Hard retained-byte ceiling for the shared `StringAc` cache (~4 MiB, defense-in-depth
/// upper bound above `STOP_AC_CACHE_CAP` × worst-case 4 KiB `validate_strings` automaton).
const STRING_AC_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;
/// Hard retained-byte ceiling for the shared `TokenAc` cache (~2 MiB, defense-in-depth
/// upper bound above `STOP_AC_CACHE_CAP` typical token stop automata).
const TOKEN_AC_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024;
const AC_NONE_SLOT: u32 = u32::MAX;

#[inline]
const fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn stop_cache_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(0x9E37_79B9_7F4A_7C15u64))
}

#[inline]
fn hash_bytes_seeded(mut state: u64, bytes: &[u8]) -> u64 {
    state = mix64(state ^ (bytes.len() as u64));
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"));
        state = mix64(state ^ word);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        state = mix64(state ^ u64::from_ne_bytes(tail));
    }
    state
}

#[inline]
fn hash_string_stops(strings: &[String]) -> u64 {
    let mut h = mix64(stop_cache_seed() ^ (strings.len() as u64));
    for s in strings {
        h = hash_bytes_seeded(h, s.as_bytes());
    }
    h
}

#[inline]
fn hash_token_stops(sequences: &[Vec<u32>]) -> u64 {
    let mut h = mix64(stop_cache_seed() ^ 0x517C_C1B7_2722_0A95u64 ^ (sequences.len() as u64));
    for seq in sequences {
        h = mix64(h ^ (seq.len() as u64));
        let mut chunks = seq.chunks_exact(2);
        for pair in &mut chunks {
            let word = (u64::from(pair[0])) | (u64::from(pair[1]) << 32);
            h = mix64(h ^ word);
        }
        if let Some(&last) = chunks.remainder().first() {
            h = mix64(h ^ (u64::from(last) | (1u64 << 63)));
        }
    }
    h
}

/// Identity hasher restricted exclusively to `HashMap<u64, _, PreHashedU64BuildHasher>`
/// inside `SharedAcCache`, where every key is a pre-mixed, per-process randomly seeded
/// `u64` digest hashed via `write_u64`. Non-`u64` keys are disallowed in debug builds
/// and fall back to byte mixing in release so they cannot silently collide at `0`.
#[derive(Default)]
struct PreHashedU64Hasher(u64);

impl Hasher for PreHashedU64Hasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        debug_assert!(
            false,
            "PreHashedU64Hasher is restricted to pre-hashed u64 keys via write_u64"
        );
        for &b in bytes {
            self.0 = mix64(self.0 ^ u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// `BuildHasher` paired strictly with `HashMap<u64, _>` pre-hashed bucket keys.
#[derive(Clone, Copy, Default)]
struct PreHashedU64BuildHasher;

impl BuildHasher for PreHashedU64BuildHasher {
    type Hasher = PreHashedU64Hasher;

    #[inline]
    fn build_hasher(&self) -> PreHashedU64Hasher {
        PreHashedU64Hasher(0)
    }
}

enum AcBucket {
    One(u32),
    Many(Vec<u32>),
}

impl AcBucket {
    #[inline]
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::One(s) => std::slice::from_ref(s),
            Self::Many(v) => v.as_slice(),
        }
    }

    fn push(&mut self, slot: u32) {
        match self {
            Self::One(first) => *self = Self::Many(vec![*first, slot]),
            Self::Many(v) => v.push(slot),
        }
    }

    /// Removes `slot`; returns `true` if the bucket is now empty.
    fn remove(&mut self, slot: u32) -> bool {
        match self {
            Self::One(first) => *first == slot,
            Self::Many(v) => {
                if let Some(pos) = v.iter().position(|&s| s == slot) {
                    v.swap_remove(pos);
                }
                if v.len() == 1 {
                    *self = Self::One(v[0]);
                    false
                } else {
                    v.is_empty()
                }
            }
        }
    }
}

struct AcCacheSlot<K, V> {
    hash: u64,
    key: K,
    val: Arc<V>,
    bytes: usize,
    prev: u32,
    next: u32,
}

/// Bounded O(1) slot-arena + intrusive doubly-linked LRU cache for immutable
/// stop automata. Keys are indexed by a per-process seeded 64-bit hash and
/// verified by exact slice equality so lookups perform zero heap allocations.
struct SharedAcCache<K, V> {
    slots: Vec<Option<AcCacheSlot<K, V>>>,
    free: Vec<u32>,
    buckets: HashMap<u64, AcBucket, PreHashedU64BuildHasher>,
    head: u32,
    tail: u32,
    len: usize,
    total_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl<K, V> SharedAcCache<K, V> {
    fn new(max_entries: usize, max_bytes: usize) -> Self {
        assert!(max_entries > 0, "SharedAcCache capacity must be non-zero");
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            buckets: HashMap::with_hasher(PreHashedU64BuildHasher),
            head: AC_NONE_SLOT,
            tail: AC_NONE_SLOT,
            len: 0,
            total_bytes: 0,
            max_entries,
            max_bytes,
        }
    }

    #[inline]
    fn unlink(&mut self, slot: u32) {
        let (prev, next) = {
            let s = self.slots[slot as usize].as_ref().expect("live ac slot");
            (s.prev, s.next)
        };
        if prev != AC_NONE_SLOT {
            self.slots[prev as usize]
                .as_mut()
                .expect("prev ac slot")
                .next = next;
        } else {
            self.head = next;
        }
        if next != AC_NONE_SLOT {
            self.slots[next as usize]
                .as_mut()
                .expect("next ac slot")
                .prev = prev;
        } else {
            self.tail = prev;
        }
        let s = self.slots[slot as usize].as_mut().expect("live ac slot");
        s.prev = AC_NONE_SLOT;
        s.next = AC_NONE_SLOT;
    }

    #[inline]
    fn push_front(&mut self, slot: u32) {
        let old_head = self.head;
        {
            let s = self.slots[slot as usize].as_mut().expect("live ac slot");
            s.prev = AC_NONE_SLOT;
            s.next = old_head;
        }
        if old_head != AC_NONE_SLOT {
            self.slots[old_head as usize]
                .as_mut()
                .expect("head ac slot")
                .prev = slot;
        } else {
            self.tail = slot;
        }
        self.head = slot;
    }

    fn find_slot(&self, hash: u64, eq: impl Fn(&K) -> bool) -> Option<u32> {
        let bucket = self.buckets.get(&hash)?;
        for &slot in bucket.as_slice() {
            if let Some(entry) = self.slots[slot as usize].as_ref()
                && eq(&entry.key)
            {
                return Some(slot);
            }
        }
        None
    }

    fn get(&mut self, hash: u64, eq: impl Fn(&K) -> bool) -> Option<Arc<V>> {
        let slot = self.find_slot(hash, eq)?;
        if self.head != slot {
            self.unlink(slot);
            self.push_front(slot);
        }
        Some(Arc::clone(
            &self.slots[slot as usize]
                .as_ref()
                .expect("live ac slot")
                .val,
        ))
    }

    fn evict_tail(&mut self) -> Option<Arc<V>> {
        let slot = self.tail;
        if slot == AC_NONE_SLOT {
            return None;
        }
        self.unlink(slot);
        let removed = self.slots[slot as usize].take().expect("tail ac slot");
        if let std::collections::hash_map::Entry::Occupied(mut occ) =
            self.buckets.entry(removed.hash)
        {
            if occ.get_mut().remove(slot) {
                occ.remove();
            }
        }
        self.len -= 1;
        self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
        self.free.push(slot);
        Some(removed.val)
    }

    /// Inserts `(hash, key, val, bytes)` or returns an existing deduplicated `Arc<V>`
    /// if a concurrent builder already populated the same key. Returns `(canonical_val, evicted)`
    /// so the caller can drop evicted automata outside the mutex.
    fn insert_or_dedup(
        &mut self,
        hash: u64,
        key: K,
        val: Arc<V>,
        bytes: usize,
        eq: impl Fn(&K) -> bool,
    ) -> (Arc<V>, Vec<Arc<V>>) {
        if let Some(existing) = self.get(hash, eq) {
            return (existing, Vec::new());
        }
        if bytes > self.max_bytes {
            return (val, Vec::new());
        }
        let mut evicted = Vec::new();
        while self.len > 0
            && (self.len >= self.max_entries
                || self.total_bytes.saturating_add(bytes) > self.max_bytes)
        {
            if let Some(v) = self.evict_tail() {
                evicted.push(v);
            } else {
                break;
            }
        }
        let slot = if let Some(reuse) = self.free.pop() {
            reuse
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(None);
            idx
        };
        let canonical = Arc::clone(&val);
        self.slots[slot as usize] = Some(AcCacheSlot {
            hash,
            key,
            val,
            bytes,
            prev: AC_NONE_SLOT,
            next: AC_NONE_SLOT,
        });
        self.push_front(slot);
        match self.buckets.entry(hash) {
            std::collections::hash_map::Entry::Occupied(mut occ) => occ.get_mut().push(slot),
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert(AcBucket::One(slot));
            }
        }
        self.len += 1;
        self.total_bytes += bytes;
        (canonical, evicted)
    }
}

type StringAcKey = Box<[Box<str>]>;
type TokenAcKey = Box<[Box<[u32]>]>;

fn string_ac_cache() -> &'static Mutex<SharedAcCache<StringAcKey, StringAc>> {
    static CACHE: OnceLock<Mutex<SharedAcCache<StringAcKey, StringAc>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(SharedAcCache::new(
            STOP_AC_CACHE_CAP,
            STRING_AC_CACHE_MAX_BYTES,
        ))
    })
}

fn token_ac_cache() -> &'static Mutex<SharedAcCache<TokenAcKey, TokenAc>> {
    static CACHE: OnceLock<Mutex<SharedAcCache<TokenAcKey, TokenAc>>> = OnceLock::new();
    CACHE.get_or_init(|| {
        Mutex::new(SharedAcCache::new(
            STOP_AC_CACHE_CAP,
            TOKEN_AC_CACHE_MAX_BYTES,
        ))
    })
}

#[inline]
fn string_key_matches(key: &StringAcKey, query: &[String]) -> bool {
    key.len() == query.len()
        && key
            .iter()
            .zip(query.iter())
            .all(|(cached, req)| cached.as_ref() == req.as_str())
}

#[inline]
fn token_key_matches(key: &TokenAcKey, query: &[Vec<u32>]) -> bool {
    key.len() == query.len()
        && key
            .iter()
            .zip(query.iter())
            .all(|(cached, req)| cached.as_ref() == req.as_slice())
}

fn get_or_build_string_ac_in(
    cache_lock: &Mutex<SharedAcCache<StringAcKey, StringAc>>,
    strings: &[String],
) -> Arc<StringAc> {
    let hash = hash_string_stops(strings);
    {
        let mut cache = cache_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(hit) = cache.get(hash, |k| string_key_matches(k, strings)) {
            return hit;
        }
    }
    // Build outside the mutex so concurrent cold misses never serialize.
    let built = Arc::new(StringAc::build(strings));
    let key: StringAcKey = strings.iter().map(|s| s.as_str().into()).collect();
    let key_bytes: usize = key
        .iter()
        .map(|s| s.len() + std::mem::size_of::<Box<str>>())
        .sum();
    let bytes = built.approx_bytes() + key_bytes;
    let (canonical, evicted) = {
        let mut cache = cache_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        cache.insert_or_dedup(hash, key, built, bytes, |k| string_key_matches(k, strings))
    };
    drop(evicted);
    canonical
}

fn get_or_build_string_ac(strings: &[String]) -> Arc<StringAc> {
    get_or_build_string_ac_in(string_ac_cache(), strings)
}

fn get_or_build_token_ac_in(
    cache_lock: &Mutex<SharedAcCache<TokenAcKey, TokenAc>>,
    sequences: &[Vec<u32>],
) -> Arc<TokenAc> {
    let hash = hash_token_stops(sequences);
    {
        let mut cache = cache_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        if let Some(hit) = cache.get(hash, |k| token_key_matches(k, sequences)) {
            return hit;
        }
    }
    let built = Arc::new(TokenAc::build(sequences));
    let key: TokenAcKey = sequences.iter().map(|s| s.as_slice().into()).collect();
    let key_bytes: usize = key
        .iter()
        .map(|s| s.len() * std::mem::size_of::<u32>() + std::mem::size_of::<Box<[u32]>>())
        .sum();
    let bytes = built.approx_bytes() + key_bytes;
    let (canonical, evicted) = {
        let mut cache = cache_lock
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        cache.insert_or_dedup(hash, key, built, bytes, |k| token_key_matches(k, sequences))
    };
    drop(evicted);
    canonical
}

fn get_or_build_token_ac(sequences: &[Vec<u32>]) -> Arc<TokenAc> {
    get_or_build_token_ac_in(token_ac_cache(), sequences)
}

/// Compact Aho-Corasick automaton over `u32` token sequences (`<= 16` sequences,
/// `<= 64` tokens each -> `<= 1,025` states).
struct TokenAcNode {
    edge_start: u16,
    edge_len: u8,
    fail: u16,
    /// Longest stop-sequence length ending at this state (`0` if none).
    match_len: u16,
    /// Longest proper non-empty prefix length of any multi-token stop sequence
    /// reachable along the failure chain from this state (`0` if none).
    retain_len: u16,
}

struct TokenAc {
    nodes: Vec<TokenAcNode>,
    edges: Vec<(u32, u16)>,
}

impl TokenAc {
    fn build(sequences: &[Vec<u32>]) -> Self {
        const EDGE_NONE: u16 = u16::MAX;
        let max_nodes = sequences.iter().map(Vec::len).sum::<usize>() + 1;
        // Flat singly-linked adjacency lists: zero per-node heap allocations.
        let mut head_edge = Vec::with_capacity(max_nodes);
        head_edge.push(EDGE_NONE);
        let mut edge_count = Vec::with_capacity(max_nodes);
        edge_count.push(0u8);
        let mut pool_tok: Vec<u32> = Vec::with_capacity(max_nodes);
        let mut pool_dst: Vec<u16> = Vec::with_capacity(max_nodes);
        let mut pool_next: Vec<u16> = Vec::with_capacity(max_nodes);

        let mut match_len = Vec::with_capacity(max_nodes);
        match_len.push(0u16);
        let mut is_proper_prefix = Vec::with_capacity(max_nodes);
        is_proper_prefix.push(false);
        let mut depth = Vec::with_capacity(max_nodes);
        depth.push(0u16);

        let find_raw = |state: usize,
                        tok: u32,
                        head_edge: &[u16],
                        pool_tok: &[u32],
                        pool_dst: &[u16],
                        pool_next: &[u16]|
         -> Option<u16> {
            let mut e = head_edge[state];
            while e != EDGE_NONE {
                let ei = e as usize;
                if pool_tok[ei] == tok {
                    return Some(pool_dst[ei]);
                }
                e = pool_next[ei];
            }
            None
        };

        for seq in sequences {
            let mut state = 0usize;
            for (i, &tok) in seq.iter().enumerate() {
                let next = if let Some(dst) =
                    find_raw(state, tok, &head_edge, &pool_tok, &pool_dst, &pool_next)
                {
                    dst as usize
                } else {
                    let dst = head_edge.len();
                    head_edge.push(EDGE_NONE);
                    edge_count.push(0);
                    match_len.push(0);
                    is_proper_prefix.push(false);
                    depth.push((i + 1) as u16);
                    let edge_idx = pool_tok.len() as u16;
                    pool_tok.push(tok);
                    pool_dst.push(dst as u16);
                    pool_next.push(head_edge[state]);
                    head_edge[state] = edge_idx;
                    edge_count[state] += 1;
                    dst
                };
                state = next;
                if i + 1 < seq.len() {
                    is_proper_prefix[state] = true;
                }
            }
            let len = seq.len() as u16;
            if len > match_len[state] {
                match_len[state] = len;
            }
        }

        let n = head_edge.len();
        let mut fail = vec![0u16; n];
        let mut retain_len = vec![0u16; n];
        let mut queue = VecDeque::with_capacity(n);

        let mut e = head_edge[0];
        while e != EDGE_NONE {
            let ei = e as usize;
            let c = pool_dst[ei] as usize;
            fail[c] = 0;
            retain_len[c] = if is_proper_prefix[c] { depth[c] } else { 0 };
            queue.push_back(c);
            e = pool_next[ei];
        }

        while let Some(u) = queue.pop_front() {
            let mut e = head_edge[u];
            while e != EDGE_NONE {
                let ei = e as usize;
                let tok = pool_tok[ei];
                let v = pool_dst[ei] as usize;
                let mut f = fail[u] as usize;
                let next_f = loop {
                    if let Some(dst) =
                        find_raw(f, tok, &head_edge, &pool_tok, &pool_dst, &pool_next)
                    {
                        break dst as usize;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = fail[f] as usize;
                };
                fail[v] = next_f as u16;
                if match_len[next_f] > match_len[v] {
                    match_len[v] = match_len[next_f];
                }
                retain_len[v] = if is_proper_prefix[v] {
                    depth[v]
                } else {
                    retain_len[next_f]
                };
                queue.push_back(v);
                e = pool_next[ei];
            }
        }

        let mut edges = Vec::with_capacity(pool_tok.len());
        let mut nodes = Vec::with_capacity(n);
        for u in 0..n {
            let start = edges.len() as u16;
            let mut e = head_edge[u];
            while e != EDGE_NONE {
                let ei = e as usize;
                edges.push((pool_tok[ei], pool_dst[ei]));
                e = pool_next[ei];
            }
            nodes.push(TokenAcNode {
                edge_start: start,
                edge_len: edge_count[u],
                fail: fail[u],
                match_len: match_len[u],
                retain_len: retain_len[u],
            });
        }
        Self { nodes, edges }
    }

    #[inline]
    fn approx_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.nodes.capacity() * std::mem::size_of::<TokenAcNode>()
            + self.edges.capacity() * std::mem::size_of::<(u32, u16)>()
    }

    #[inline]
    fn find_edge(&self, state: usize, token: u32) -> Option<u16> {
        let node = &self.nodes[state];
        let start = node.edge_start as usize;
        let end = start + node.edge_len as usize;
        for &(edge_tok, dst) in &self.edges[start..end] {
            if edge_tok == token {
                return Some(dst);
            }
        }
        None
    }

    #[inline]
    fn step(&self, mut state: u16, token: u32) -> u16 {
        loop {
            if let Some(next) = self.find_edge(state as usize, token) {
                return next;
            }
            if state == 0 {
                return 0;
            }
            state = self.nodes[state as usize].fail;
        }
    }
}

pub(super) struct TokenStops {
    /// Single-token stop IDs (`seq.len() == 1`) checked via a bounded linear scan
    /// (<= 16 sequences) without touching `held`.
    single_tokens: Vec<u32>,
    /// First token ID of every multi-token stop sequence (`seq.len() >= 2`) so unbuffered
    /// non-prefix tokens bypass `held` push/drain and automaton transitions.
    multi_starts: Vec<u32>,
    /// Compact Aho-Corasick automaton built only when multi-token stop sequences exist,
    /// shared via a bounded process-wide LRU cache across concurrent requests.
    ac: Option<Arc<TokenAc>>,
    state: u16,
    held: Vec<u32>,
}
impl TokenStops {
    pub fn validate(sequences: &[Vec<u32>], vocabulary: usize) -> Result<()> {
        if sequences.len() > 16
            || sequences.iter().any(|sequence| {
                sequence.is_empty()
                    || sequence.len() > 64
                    || sequence.iter().any(|token| *token as usize >= vocabulary)
            })
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "token stops allow at most sixteen nonempty sequences of at most 64 vocabulary IDs",
            ));
        }
        Ok(())
    }
    pub fn new(sequences: Vec<Vec<u32>>, vocabulary: usize) -> Result<Self> {
        Self::validate(&sequences, vocabulary)?;
        let mut single_tokens = Vec::new();
        let mut multi_starts = Vec::new();
        for sequence in &sequences {
            if sequence.len() == 1 {
                if !single_tokens.contains(&sequence[0]) {
                    single_tokens.push(sequence[0]);
                }
            } else if !multi_starts.contains(&sequence[0]) {
                multi_starts.push(sequence[0]);
            }
        }
        let ac = if multi_starts.is_empty() {
            None
        } else {
            Some(get_or_build_token_ac(&sequences))
        };
        let held_cap = if multi_starts.is_empty() { 0 } else { 64 };
        Ok(Self {
            single_tokens,
            multi_starts,
            ac,
            state: 0,
            held: Vec::with_capacity(held_cap),
        })
    }
    pub fn push(&mut self, token: u32) -> (Vec<u32>, bool) {
        if self.single_tokens.is_empty() && self.multi_starts.is_empty() {
            return (vec![token], false);
        }
        if self.held.is_empty() {
            if self.single_tokens.contains(&token) {
                return (Vec::new(), true);
            }
            if !self.multi_starts.contains(&token) {
                return (vec![token], false);
            }
        }
        let ac = self
            .ac
            .as_ref()
            .expect("multi_starts non-empty implies TokenAc built");
        self.held.push(token);
        let next = ac.step(self.state, token);
        let node = &ac.nodes[next as usize];
        if node.match_len != 0 {
            let length = node.match_len as usize;
            let visible = self.held.drain(..self.held.len() - length).collect();
            self.held.clear();
            self.state = 0;
            return (visible, true);
        }
        let retain = node.retain_len as usize;
        self.state = next;
        if retain == 0 {
            self.state = 0;
            return (self.held.drain(..).collect(), false);
        }
        (self.held.drain(..self.held.len() - retain).collect(), false)
    }
    pub fn finish(&mut self) -> Vec<u32> {
        self.state = 0;
        std::mem::take(&mut self.held)
    }
}

pub(super) fn validate_strings(strings: &[String], token_stops: bool) -> Result<()> {
    if strings.len() > 4
        || strings.iter().any(String::is_empty)
        || strings.iter().map(String::len).sum::<usize>() > 4096
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop allows at most four nonempty strings totaling at most 4096 UTF-8 bytes",
        ));
    }
    if !strings.is_empty() && token_stops {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stop cannot be combined with stop_token_ids or stop_token_sequences",
        ));
    }
    Ok(())
}

#[inline]
const fn swar_has_zero_byte(x: u64) -> u64 {
    x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080
}

#[inline]
const fn swar_splat(b: u8) -> u64 {
    (b as u64).wrapping_mul(0x0101_0101_0101_0101)
}

/// Returns the byte offset of the first byte in `haystack` matching any byte in
/// `needles[..count]` (`1 <= count <= 4`), using safe 8-byte SWAR on `chunks_exact(8)`
/// with a branch-light scalar path for short chunks and tails.
#[inline]
fn find_first_start_byte(haystack: &[u8], needles: [u8; 4], count: u8) -> Option<usize> {
    let n0 = needles[0];
    match count {
        0 => None,
        1 => {
            if haystack.len() >= 8 {
                let s0 = swar_splat(n0);
                let mut offset = 0usize;
                for chunk in haystack.chunks_exact(8) {
                    let word = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let m = swar_has_zero_byte(word ^ s0);
                    if m != 0 {
                        return Some(offset + (m.trailing_zeros() >> 3) as usize);
                    }
                    offset += 8;
                }
                for (i, &b) in haystack[offset..].iter().enumerate() {
                    if b == n0 {
                        return Some(offset + i);
                    }
                }
                None
            } else {
                for (i, &b) in haystack.iter().enumerate() {
                    if b == n0 {
                        return Some(i);
                    }
                }
                None
            }
        }
        2 => {
            let n1 = needles[1];
            if haystack.len() >= 8 {
                let s0 = swar_splat(n0);
                let s1 = swar_splat(n1);
                let mut offset = 0usize;
                for chunk in haystack.chunks_exact(8) {
                    let word = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let m = swar_has_zero_byte(word ^ s0) | swar_has_zero_byte(word ^ s1);
                    if m != 0 {
                        return Some(offset + (m.trailing_zeros() >> 3) as usize);
                    }
                    offset += 8;
                }
                for (i, &b) in haystack[offset..].iter().enumerate() {
                    if b == n0 || b == n1 {
                        return Some(offset + i);
                    }
                }
                None
            } else {
                for (i, &b) in haystack.iter().enumerate() {
                    if b == n0 || b == n1 {
                        return Some(i);
                    }
                }
                None
            }
        }
        3 => {
            let n1 = needles[1];
            let n2 = needles[2];
            if haystack.len() >= 8 {
                let s0 = swar_splat(n0);
                let s1 = swar_splat(n1);
                let s2 = swar_splat(n2);
                let mut offset = 0usize;
                for chunk in haystack.chunks_exact(8) {
                    let word = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let m = swar_has_zero_byte(word ^ s0)
                        | swar_has_zero_byte(word ^ s1)
                        | swar_has_zero_byte(word ^ s2);
                    if m != 0 {
                        return Some(offset + (m.trailing_zeros() >> 3) as usize);
                    }
                    offset += 8;
                }
                for (i, &b) in haystack[offset..].iter().enumerate() {
                    if b == n0 || b == n1 || b == n2 {
                        return Some(offset + i);
                    }
                }
                None
            } else {
                for (i, &b) in haystack.iter().enumerate() {
                    if b == n0 || b == n1 || b == n2 {
                        return Some(i);
                    }
                }
                None
            }
        }
        _ => {
            let n1 = needles[1];
            let n2 = needles[2];
            let n3 = needles[3];
            if haystack.len() >= 8 {
                let s0 = swar_splat(n0);
                let s1 = swar_splat(n1);
                let s2 = swar_splat(n2);
                let s3 = swar_splat(n3);
                let mut offset = 0usize;
                for chunk in haystack.chunks_exact(8) {
                    let word = u64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    let m = swar_has_zero_byte(word ^ s0)
                        | swar_has_zero_byte(word ^ s1)
                        | swar_has_zero_byte(word ^ s2)
                        | swar_has_zero_byte(word ^ s3);
                    if m != 0 {
                        return Some(offset + (m.trailing_zeros() >> 3) as usize);
                    }
                    offset += 8;
                }
                for (i, &b) in haystack[offset..].iter().enumerate() {
                    if b == n0 || b == n1 || b == n2 || b == n3 {
                        return Some(offset + i);
                    }
                }
                None
            } else {
                for (i, &b) in haystack.iter().enumerate() {
                    if b == n0 || b == n1 || b == n2 || b == n3 {
                        return Some(i);
                    }
                }
                None
            }
        }
    }
}

/// Compact byte-level Aho-Corasick state for `<= 4` stop strings (`<= 4,096` total bytes ->
/// `<= 4,097` states, all fitting in `u16`).
///
/// Every state has degree `<= 4` (at most 4 stop strings), and almost all non-root states
/// have degree `<= 1`, stored inline in `(first_byte, first_next)` with zero indirection.
#[derive(Clone, Copy)]
struct StringAcNode {
    /// Target state for `first_byte`, or `0` when this node has no outgoing trie edges.
    first_next: u16,
    /// Aho-Corasick failure link (strictly shallower state; `0` for root and depth-1 states).
    fail: u16,
    /// Longest stop-string byte length matching at this state (`0` when no match ends here).
    match_len: u16,
    /// Longest proper non-empty UTF-8 char-boundary prefix length of any stop string
    /// reachable along the failure chain from this state (`0` if none).
    retain_len: u16,
    /// Start index into `extra_edges` when `extra_len > 0`.
    extra_start: u16,
    /// Primary outgoing trie edge byte (valid iff `first_next != 0`).
    first_byte: u8,
    /// Additional outgoing trie edges beyond `first_byte` (`0..=3`).
    extra_len: u8,
    /// Lowest stop-string index (`0..4`) achieving `match_len` at this state.
    match_idx: u8,
}

struct StringAc {
    nodes: Vec<StringAcNode>,
    extra_edges: Vec<(u8, u16)>,
    /// Distinct first bytes of all stop strings (`0..=4`) for O(1) root lookup and SWAR skipping.
    start_bytes: [u8; 4],
    /// Root target states aligned with `start_bytes[..start_count]`.
    start_next: [u16; 4],
    start_count: u8,
}

impl StringAc {
    fn build(strings: &[String]) -> Self {
        const EDGE_NONE: u16 = u16::MAX;
        let max_nodes = strings.iter().map(String::len).sum::<usize>() + 1;
        // Flat singly-linked adjacency lists: zero per-node heap allocations even for 4 KiB stops.
        let mut head_edge = Vec::with_capacity(max_nodes);
        head_edge.push(EDGE_NONE);
        let mut pool_byte: Vec<u8> = Vec::with_capacity(max_nodes);
        let mut pool_dst: Vec<u16> = Vec::with_capacity(max_nodes);
        let mut pool_next: Vec<u16> = Vec::with_capacity(max_nodes);

        let mut match_len = Vec::with_capacity(max_nodes);
        match_len.push(0u16);
        let mut match_idx = Vec::with_capacity(max_nodes);
        match_idx.push(0u8);
        let mut is_proper_char_prefix = Vec::with_capacity(max_nodes);
        is_proper_char_prefix.push(false);
        let mut depth = Vec::with_capacity(max_nodes);
        depth.push(0u16);

        let find_raw = |state: usize,
                        b: u8,
                        head_edge: &[u16],
                        pool_byte: &[u8],
                        pool_dst: &[u16],
                        pool_next: &[u16]|
         -> Option<u16> {
            let mut e = head_edge[state];
            while e != EDGE_NONE {
                let ei = e as usize;
                if pool_byte[ei] == b {
                    return Some(pool_dst[ei]);
                }
                e = pool_next[ei];
            }
            None
        };

        for (pat_idx, stop) in strings.iter().enumerate() {
            let bytes = stop.as_bytes();
            let mut state = 0usize;
            for (i, &b) in bytes.iter().enumerate() {
                let next = if let Some(dst) =
                    find_raw(state, b, &head_edge, &pool_byte, &pool_dst, &pool_next)
                {
                    dst as usize
                } else {
                    let dst = head_edge.len();
                    head_edge.push(EDGE_NONE);
                    match_len.push(0);
                    match_idx.push(0);
                    is_proper_char_prefix.push(false);
                    depth.push((i + 1) as u16);
                    let edge_idx = pool_byte.len() as u16;
                    pool_byte.push(b);
                    pool_dst.push(dst as u16);
                    pool_next.push(head_edge[state]);
                    head_edge[state] = edge_idx;
                    dst
                };
                state = next;
                let prefix_len = i + 1;
                if prefix_len < bytes.len() && stop.is_char_boundary(prefix_len) {
                    is_proper_char_prefix[state] = true;
                }
            }
            let len = bytes.len() as u16;
            let idx = pat_idx as u8;
            if len > match_len[state] || (len == match_len[state] && idx < match_idx[state]) {
                match_len[state] = len;
                match_idx[state] = idx;
            }
        }

        let n = head_edge.len();
        let mut fail = vec![0u16; n];
        let mut retain_len = vec![0u16; n];
        let mut queue = VecDeque::with_capacity(n);

        let mut start_bytes = [0u8; 4];
        let mut start_next = [0u16; 4];
        let mut start_count = 0usize;
        let mut e = head_edge[0];
        while e != EDGE_NONE {
            let ei = e as usize;
            let b = pool_byte[ei];
            let child = pool_dst[ei];
            debug_assert!(start_count < 4);
            start_bytes[start_count] = b;
            start_next[start_count] = child;
            start_count += 1;
            let c = child as usize;
            fail[c] = 0;
            retain_len[c] = if is_proper_char_prefix[c] {
                depth[c]
            } else {
                0
            };
            queue.push_back(c);
            e = pool_next[ei];
        }

        while let Some(u) = queue.pop_front() {
            let mut e = head_edge[u];
            while e != EDGE_NONE {
                let ei = e as usize;
                let b = pool_byte[ei];
                let v = pool_dst[ei] as usize;
                let mut f = fail[u] as usize;
                let next_f = loop {
                    if let Some(dst) = find_raw(f, b, &head_edge, &pool_byte, &pool_dst, &pool_next)
                    {
                        break dst as usize;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = fail[f] as usize;
                };
                fail[v] = next_f as u16;
                if match_len[next_f] > match_len[v]
                    || (match_len[next_f] != 0
                        && match_len[next_f] == match_len[v]
                        && match_idx[next_f] < match_idx[v])
                {
                    match_len[v] = match_len[next_f];
                    match_idx[v] = match_idx[next_f];
                }
                retain_len[v] = if is_proper_char_prefix[v] {
                    depth[v]
                } else {
                    retain_len[next_f]
                };
                queue.push_back(v);
                e = pool_next[ei];
            }
        }

        let mut extra_edges = Vec::new();
        let mut nodes = Vec::with_capacity(n);
        for u in 0..n {
            let first_e = head_edge[u];
            let (first_byte, first_next, extra_start, extra_len) = if first_e == EDGE_NONE {
                (0u8, 0u16, 0u16, 0u8)
            } else {
                let fi = first_e as usize;
                let fb = pool_byte[fi];
                let fnx = pool_dst[fi];
                let mut next_e = pool_next[fi];
                if next_e == EDGE_NONE {
                    (fb, fnx, 0u16, 0u8)
                } else {
                    let estart = extra_edges.len() as u16;
                    let mut elen = 0u8;
                    while next_e != EDGE_NONE {
                        let ni = next_e as usize;
                        extra_edges.push((pool_byte[ni], pool_dst[ni]));
                        elen += 1;
                        next_e = pool_next[ni];
                    }
                    (fb, fnx, estart, elen)
                }
            };
            nodes.push(StringAcNode {
                first_next,
                fail: fail[u],
                match_len: match_len[u],
                retain_len: retain_len[u],
                extra_start,
                first_byte,
                extra_len,
                match_idx: match_idx[u],
            });
        }

        Self {
            nodes,
            extra_edges,
            start_bytes,
            start_next,
            start_count: start_count as u8,
        }
    }

    #[inline]
    fn approx_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.nodes.capacity() * std::mem::size_of::<StringAcNode>()
            + self.extra_edges.capacity() * std::mem::size_of::<(u8, u16)>()
    }

    #[inline]
    fn root_step(&self, byte: u8) -> u16 {
        let count = self.start_count as usize;
        for i in 0..count {
            if self.start_bytes[i] == byte {
                return self.start_next[i];
            }
        }
        0
    }

    #[inline]
    fn step_non_root(&self, mut state: u16, byte: u8) -> u16 {
        loop {
            let node = &self.nodes[state as usize];
            if node.first_next != 0 {
                if node.first_byte == byte {
                    return node.first_next;
                }
                let elen = node.extra_len as usize;
                if elen != 0 {
                    let estart = node.extra_start as usize;
                    for &(eb, dst) in &self.extra_edges[estart..estart + elen] {
                        if eb == byte {
                            return dst;
                        }
                    }
                }
            }
            state = node.fail;
            if state == 0 {
                return self.root_step(byte);
            }
        }
    }
}

struct StringStops {
    strings: Vec<String>,
    ac: Option<Arc<StringAc>>,
    state: u16,
    /// Exact number of trailing bytes currently withheld across `push_len` / `push` calls.
    held_len: usize,
    /// Text buffer populated only when `out.is_some()` (unit tests calling `push`/`finish`).
    /// Production `TextStops` calls `push_len` (`out = None`) and performs zero `held` copies.
    held: String,
    matched: Option<String>,
}
impl StringStops {
    fn new(strings: Vec<String>) -> Result<Self> {
        validate_strings(&strings, false)?;
        let ac = if strings.is_empty() {
            None
        } else {
            Some(get_or_build_string_ac(&strings))
        };
        Ok(Self {
            strings,
            ac,
            state: 0,
            held_len: 0,
            held: String::new(),
            matched: None,
        })
    }

    fn push_impl(&mut self, text: &str, out: Option<&mut String>) -> (usize, bool) {
        if self.matched.is_some() {
            return (0, true);
        }
        let Some(ac) = self.ac.as_ref() else {
            if let Some(buf) = out {
                buf.push_str(text);
            }
            return (text.len(), false);
        };
        if text.is_empty() {
            return (0, false);
        }

        let bytes = text.as_bytes();
        let old_held_len = self.held_len;
        assert!(
            out.is_none() || self.held.len() == old_held_len,
            "StringStops::push cannot be mixed with push_len while trailing bytes are withheld"
        );
        let mut state = self.state;
        let mut pos = 0usize;

        while pos < bytes.len() {
            if state == 0 {
                let Some(rel) =
                    find_first_start_byte(&bytes[pos..], ac.start_bytes, ac.start_count)
                else {
                    break;
                };
                pos += rel;
                state = ac.root_step(bytes[pos]);
            } else {
                state = ac.step_non_root(state, bytes[pos]);
            }
            let node = &ac.nodes[state as usize];
            if node.match_len != 0 {
                let end = old_held_len + pos + 1;
                let at = end - node.match_len as usize;
                if let Some(buf) = out {
                    if at <= old_held_len {
                        buf.push_str(&self.held[..at]);
                    } else {
                        buf.push_str(&self.held);
                        buf.push_str(&text[..at - old_held_len]);
                    }
                    self.held.clear();
                }
                self.state = 0;
                self.held_len = 0;
                self.matched = Some(self.strings[node.match_idx as usize].clone());
                return (at, true);
            }
            pos += 1;
        }

        let retain = ac.nodes[state as usize].retain_len as usize;
        let total_len = old_held_len + bytes.len();
        let visible_len = total_len - retain;
        self.state = if retain == 0 { 0 } else { state };
        self.held_len = retain;

        if let Some(buf) = out {
            if visible_len <= old_held_len {
                buf.push_str(&self.held[..visible_len]);
                self.held.drain(..visible_len);
                self.held.push_str(text);
            } else {
                let from_text = visible_len - old_held_len;
                buf.push_str(&self.held);
                buf.push_str(&text[..from_text]);
                self.held.clear();
                if retain != 0 {
                    self.held.push_str(&text[from_text..]);
                }
            }
        }
        (visible_len, false)
    }

    #[inline]
    fn push_len(&mut self, text: &str) -> (usize, bool) {
        self.push_impl(text, None)
    }

    #[inline]
    fn finish_len(&mut self) -> usize {
        let len = self.held_len;
        self.held_len = 0;
        self.state = 0;
        self.held.clear();
        len
    }

    #[cfg(test)]
    fn push(&mut self, text: &str) -> (String, bool) {
        let mut visible = String::new();
        let (_, matched) = self.push_impl(text, Some(&mut visible));
        (visible, matched)
    }

    #[cfg(test)]
    fn finish(&mut self) -> String {
        self.held_len = 0;
        self.state = 0;
        std::mem::take(&mut self.held)
    }
}

struct Span {
    tokens: Vec<u32>,
    text: String,
    entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
}

pub(super) struct TextStops<'a> {
    decoder: crate::frontend::IncrementalDecoder<'a>,
    tracked: Option<super::token_spans::TokenSpans<'a>>,
    pending_entries: Vec<(usize, super::token_spans::ReturnedLogprob)>,
    stops: StringStops,
    pending_tokens: Vec<u32>,
    spans: std::collections::VecDeque<Span>,
    visible_bytes: usize,
}
impl<'a> TextStops<'a> {
    pub fn matched(&self) -> Option<&str> {
        self.stops.matched.as_deref()
    }
    pub fn new(frontend: &'a crate::frontend::Frontend, strings: Vec<String>) -> Result<Self> {
        Ok(Self {
            decoder: frontend.incremental_decoder(false),
            tracked: None,
            pending_entries: vec![],
            stops: StringStops::new(strings)?,
            pending_tokens: Vec::new(),
            spans: std::collections::VecDeque::new(),
            visible_bytes: 0,
        })
    }
    pub fn track(&mut self, frontend: &'a crate::frontend::Frontend) {
        self.tracked = Some(super::token_spans::TokenSpans::new(frontend));
    }
    pub fn push_logprob(
        &mut self,
        token: u32,
        value: crate::execution::TokenLogprobs,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        self.push_tracked(token, Some(value), silent)
    }
    fn push_tracked(
        &mut self,
        token: u32,
        value: Option<crate::execution::TokenLogprobs>,
        silent: bool,
    ) -> Result<(Vec<crate::output::Piece>, bool)> {
        let tracked = self
            .tracked
            .as_mut()
            .ok_or("logprob stop decoder was not initialized")?;
        let span = if silent {
            tracked.silent(token, value)
        } else {
            tracked.push(token, value)?
        };
        Ok(span.map_or((vec![], false), |span| self.accept_span(span, false)))
    }
    fn accept_span(&mut self, span: super::token_spans::Span, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        let silent = !span.tokens.is_empty()
            && span.tokens.iter().all(|token| token.logprob.as_ref().is_some_and(|e| e.silent));
        for token in span.tokens {
            self.pending_tokens.push(token.token);
            if let Some(entry) = token.logprob {
                self.pending_entries.push((token.start, entry));
            }
        }
        if silent && span.text.is_empty() {
            self.spans.push_back(Span {
                text: String::new(), tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
            });
        }
        self.accept_text(span.text, finish)
    }
    pub fn push(&mut self, token: u32) -> Result<(Vec<crate::output::Piece>, bool)> {
        if self.tracked.is_some() {
            return self.push_tracked(token, None, false);
        }
        self.pending_tokens.push(token);
        let text = self.decoder.push(&[token])?;
        Ok(self.accept_text(text.unwrap_or_default(), false))
    }
    pub fn finish(&mut self, eos: Option<u32>) -> Result<(Vec<crate::output::Piece>, bool)> {
        let (mut pieces, matched) = if let Some(tracked) = &mut self.tracked {
            let span = tracked.finish()?;
            self.accept_span(span, true)
        } else {
            let text = self.decoder.finish()?;
            self.accept_text(text, true)
        };
        if !matched {
            pieces.extend(self.pending_entries.drain(..).map(|(_, entry)| crate::output::Piece::Logprob(entry)));
            pieces.extend(
                self.pending_tokens
                    .drain(..)
                    .map(crate::output::Piece::Token),
            );
            pieces.extend(eos.map(crate::output::Piece::Token));
        }
        Ok((pieces, matched))
    }
    fn accept_text(&mut self, text: String, finish: bool) -> (Vec<crate::output::Piece>, bool) {
        use crate::output::Piece;
        let (visible_len, matched) = self.stops.push_len(&text);
        // Fast path: no buffered spans/prefixes and this entire chunk is immediately visible.
        // Emit directly without pushing/popping `self.spans` or stealing `pending_tokens`'s buffer.
        if !matched
            && self.spans.is_empty()
            && self.visible_bytes == 0
            && self.stops.held_len == 0
            && visible_len == text.len()
        {
            if text.is_empty() {
                return (Vec::new(), false);
            }
            let mut pieces =
                Vec::with_capacity(self.pending_entries.len() + self.pending_tokens.len() + 1);
            pieces.extend(
                self.pending_entries
                    .drain(..)
                    .map(|(_, entry)| Piece::Logprob(entry)),
            );
            pieces.extend(self.pending_tokens.drain(..).map(Piece::Token));
            pieces.push(Piece::Text(text));
            return (pieces, false);
        }
        self.visible_bytes += visible_len;
        if !text.is_empty() {
            self.spans.push_back(Span {
                tokens: std::mem::take(&mut self.pending_tokens),
                entries: std::mem::take(&mut self.pending_entries),
                text,
            });
        }
        if finish && !matched {
            self.visible_bytes += self.stops.finish_len();
        }
        let mut pieces = Vec::new();
        while self
            .spans
            .front()
            .is_some_and(|span| span.text.len() <= self.visible_bytes)
        {
            let span = self.spans.pop_front().unwrap();
            self.visible_bytes -= span.text.len();
            pieces.extend(span.entries.into_iter().map(|(_, entry)| Piece::Logprob(entry)));
            pieces.extend(span.tokens.into_iter().map(Piece::Token));
            pieces.push(Piece::Text(span.text));
        }
        if matched {
            // A clipped token cannot act as a whole-token protocol control.
            if let Some(span) = self.spans.front() {
                let mut discarded = false;
                for (start, entry) in &span.entries {
                    if *start < self.visible_bytes || (entry.silent && !discarded) {
                        pieces.push(Piece::Logprob(entry.clone()));
                    } else {
                        discarded = true;
                    }
                }
                if self.visible_bytes != 0 {
                    pieces.push(Piece::Text(span.text[..self.visible_bytes].to_owned()));
                }
            }
            self.visible_bytes = 0;
            self.pending_tokens.clear();
            self.pending_entries.clear();
            self.spans.clear();
        }
        (pieces, matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_stop_admission_has_typed_errors() {
        assert!(matches!(
            TokenStops::new(vec![vec![]], 10).err().unwrap(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&[String::new()], false).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
        assert!(matches!(
            validate_strings(&["end".into()], true).unwrap_err(),
            Error::Admission(AdmissionError::Invalid(_))
        ));
    }

    #[test]
    fn overlapping_stop_prefixes_are_held_without_losing_ordinary_tokens() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3], vec![2, 4]], 248320).unwrap();
        assert_eq!(stops.push(9), (vec![9], false));
        assert_eq!(stops.push(1), (vec![], false));
        assert_eq!(stops.push(2), (vec![], false));
        assert_eq!(stops.push(4), (vec![1], true));
        assert!(stops.finish().is_empty());
    }
    #[test]
    fn terminal_flush_preserves_an_unfinished_stop_prefix() {
        let mut stops = TokenStops::new(vec![vec![1, 2, 3]], 248320).unwrap();
        assert_eq!(stops.push(1), (vec![], false));
        assert_eq!(stops.finish(), vec![1]);
    }
}

#[cfg(test)]
pub(super) mod string_tests {
    use super::*;
    use crate::frontend::{Asset, Frontend, FrontendAssets};
    use sha2::{Digest, Sha256};

    pub(crate) fn frontend() -> Frontend {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-stop-tokenizer-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = [
            "before", "ENDafter", "<0xE4>", "<0xB8>", "<0x96>", "<0xE7>", "<0x95>", "<0x8C>", "x",
            "ST", "OP", "<0xEF>", "<0xBF>", "<0xBD>",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, t)| (t.to_owned(), i as u32))
        .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer.with_decoder(Some(tokenizers::decoders::sequence::Sequence::new(vec![
            tokenizers::decoders::byte_fallback::ByteFallback::default().into(),
            tokenizers::decoders::fuse::Fuse::default().into(),
        ])));
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let result = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}")),
            },
            Default::default(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        result
    }

    #[test]
    fn first_stop_wins_inside_a_token_and_overlapping_prefixes_are_held() {
        for splits in [vec!["abcSTOPtailEND"], vec!["a", "bcST", "OPtailEND"]] {
            let mut stops =
                StringStops::new(vec!["END".into(), "STOP".into(), "STORK".into()]).unwrap();
            let mut visible = String::new();
            let mut matched = false;
            for piece in splits {
                let (text, hit) = stops.push(piece);
                visible.push_str(&text);
                matched |= hit;
            }
            assert_eq!(visible, "abc");
            assert!(matched);
            assert_eq!(stops.matched.as_deref(), Some("STOP"));
            assert_eq!(stops.push("more"), (String::new(), true));
            assert_eq!(stops.finish(), "");
        }
        let mut stops = StringStops::new(vec!["abc".into(), "bX".into()]).unwrap();
        assert_eq!(stops.push("ab"), (String::new(), false));
        assert_eq!(stops.push("Xafter"), ("a".into(), true));
    }

    #[test]
    fn every_utf8_chunk_boundary_preserves_visible_prefix_and_unmatched_suffix() {
        let full = "café 世界ENDdiscard";
        for split in full.char_indices().map(|(at, _)| at) {
            let mut stops = StringStops::new(vec!["世界END".into(), "é!".into()]).unwrap();
            let (a, _) = stops.push(&full[..split]);
            let (b, hit) = stops.push(&full[split..]);
            assert!(hit);
            assert_eq!(a + &b, "café ");
            assert_eq!(stops.matched.as_deref(), Some("世界END"));
        }
        let mut stops = StringStops::new(vec!["世界END".into()]).unwrap();
        assert_eq!(stops.push("ok世界EN"), ("ok".into(), false));
        assert_eq!(stops.finish(), "世界EN");
    }

    fn text(pieces: Vec<crate::output::Piece>) -> String {
        pieces
            .into_iter()
            .filter_map(|piece| match piece {
                crate::output::Piece::Text(text) => Some(text),
                _ => None,
            })
            .collect()
    }
    fn push_text(stops: &mut TextStops<'_>, token: u32) -> (String, bool) {
        let (pieces, matched) = stops.push(token).unwrap();
        (text(pieces), matched)
    }
    fn finish_text(stops: &mut TextStops<'_>) -> (String, bool) {
        let (pieces, matched) = stops.finish(None).unwrap();
        (text(pieces), matched)
    }

    #[test]
    fn incremental_decoder_handles_split_utf8_and_subtoken_stops() {
        let frontend = frontend();
        let mut stops = TextStops::new(&frontend, vec!["世界".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        for token in [2, 3, 4, 5, 6] {
            assert_eq!(push_text(&mut stops, token), (String::new(), false));
        }
        assert_eq!(push_text(&mut stops, 7), (String::new(), true));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 0), ("before".into(), false));
        assert_eq!(push_text(&mut stops, 1), (String::new(), true));
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 9), (String::new(), false));
        assert_eq!(finish_text(&mut stops), ("ST".into(), false));
        let mut stops = TextStops::new(&frontend, vec!["\u{fffd}".into()]).unwrap();
        assert_eq!(push_text(&mut stops, 2), (String::new(), false));
        assert_eq!(finish_text(&mut stops), (String::new(), true));
    }

    #[test]
    fn invalid_or_incompatible_stop_contracts_are_rejected() {
        for values in [
            vec![String::new()],
            vec!["a".into(); 5],
            vec!["x".repeat(4097)],
        ] {
            assert!(validate_strings(&values, false).is_err());
        }
        assert!(validate_strings(&["STOP".into()], true).is_err());
        assert!(validate_strings(&["STOP".into()], false).is_ok());
        assert!(validate_strings(&[], true).is_ok());
    }
    #[test]
    fn held_spans_release_before_later_token_controls_and_clipped_tokens_have_no_control() {
        use crate::output::Piece::{Text, Token};
        let frontend =
            crate::server::output::tests::frontend(&["beforeST", "<control>", "visibleENDhidden"]);
        let mut stops = TextStops::new(&frontend, vec!["STOP".into()]).unwrap();
        assert_eq!(stops.push(0).unwrap(), (vec![], false));
        assert_eq!(
            stops.push(1).unwrap(),
            (
                vec![
                    Token(0),
                    Text("beforeST".into()),
                    Token(1),
                    Text("<control>".into())
                ],
                false
            )
        );
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![Token(99)], false));
        let mut stops = TextStops::new(&frontend, vec!["END".into()]).unwrap();
        assert_eq!(stops.push(2).unwrap(), (vec![Text("visible".into())], true));
        assert_eq!(stops.finish(Some(99)).unwrap(), (vec![], true));
    }
    #[test]
    fn first_completed_overlap_is_independent_of_every_chunk_partition() {
        let input = "abcdef";
        for split_bits in 0..(1 << (input.len() - 1)) {
            let mut stops = StringStops::new(vec!["abcdef".into(), "bc".into()]).unwrap();
            let mut start = 0;
            let mut output = String::new();
            let mut matched = false;
            for end in 1..=input.len() {
                if end == input.len() || split_bits & (1 << (end - 1)) != 0 {
                    let (text, hit) = stops.push(&input[start..end]);
                    output.push_str(&text);
                    matched |= hit;
                    start = end;
                }
            }
            assert!(matched);
            assert_eq!(output, "a", "partition {split_bits}");
        }
        let mut stops = StringStops::new(vec!["bc".into(), "abc".into()]).unwrap();
        assert_eq!(stops.push("abc"), (String::new(), true));
    }

    #[test]
    fn token_stops_fast_paths_match_reference_across_empty_single_and_multi_sequences() {
        let reference = |seqs: &[Vec<u32>], input: &[u32]| -> (Vec<u32>, bool) {
            let mut held = Vec::new();
            let mut out = Vec::new();
            for &tok in input {
                held.push(tok);
                if let Some(len) = seqs
                    .iter()
                    .filter(|s| held.ends_with(s))
                    .map(Vec::len)
                    .max()
                {
                    out.extend(held.drain(..held.len() - len));
                    held.clear();
                    return (out, true);
                }
                let retain = seqs
                    .iter()
                    .flat_map(|s| {
                        (1..s.len())
                            .rev()
                            .filter(|l| held.ends_with(&s[..*l]))
                            .take(1)
                    })
                    .max()
                    .unwrap_or(0);
                out.extend(held.drain(..held.len() - retain));
            }
            out.extend(held);
            (out, false)
        };

        let cases: &[(&[Vec<u32>], &[u32])] = &[
            (&[], &[1, 2, 3, 4, 5]),
            (&[vec![7], vec![9]], &[1, 2, 7, 3]),
            (&[vec![7], vec![7, 8]], &[1, 7, 8]),
            (&[vec![1, 2, 3], vec![2, 4], vec![5]], &[9, 1, 2, 9, 1, 2, 4, 5]),
            (&[vec![1, 2, 3], vec![1, 2, 4]], &[1, 2, 5, 1, 2]),
        ];
        for &(seqs, input) in cases {
            let mut stops = TokenStops::new(seqs.to_vec(), 100).unwrap();
            let mut out = Vec::new();
            let mut hit = false;
            for &tok in input {
                let (vis, m) = stops.push(tok);
                out.extend(vis);
                if m {
                    hit = true;
                    break;
                }
            }
            if !hit {
                out.extend(stops.finish());
            }
            assert_eq!((out, hit), reference(seqs, input), "mismatch for seqs={seqs:?}");
        }
    }

    #[test]
    fn string_stops_fast_paths_match_reference_on_long_unicode_and_overlapping_stops() {
        let long_stop = "x".repeat(512) + "END";
        let stop_sets = [
            vec![],
            vec!["a".into()],
            vec!["\nObservation:".into(), "\nUser:".into(), "```".into(), "<|eot|>".into()],
            vec!["世界END".into(), "世界".into(), "é!".into()],
            vec![long_stop, "xx!".into()],
        ];
        let chunks = [
            "plain ", "text ", "with ", "no ", "matches\n", "Us", "er", " nope ",
            "``", "x", "世界", "E", "N", "D", " tail", "\nUser:", "after",
        ];
        for set in stop_sets {
            // Reference implementation (unoptimized linear scan).
            let mut ref_held = String::new();
            let mut ref_matched: Option<String> = None;
            let mut ref_out = String::new();
            let mut ref_hit = false;

            let mut fast = StringStops::new(set.clone()).unwrap();
            let mut fast_out = String::new();
            let mut fast_hit = false;

            for chunk in chunks {
                let (fv, fh) = fast.push(chunk);
                fast_out.push_str(&fv);
                fast_hit |= fh;

                if ref_matched.is_some() {
                    ref_hit = true;
                    continue;
                }
                ref_held.push_str(chunk);
                if let Some((_, at, idx)) = set
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| ref_held.find(s).map(|at| (at + s.len(), at, i)))
                    .min()
                {
                    ref_out.push_str(&ref_held[..at]);
                    ref_held.clear();
                    ref_matched = Some(set[idx].clone());
                    ref_hit = true;
                } else {
                    let retain = set
                        .iter()
                        .flat_map(|s| {
                            s.char_indices()
                                .skip(1)
                                .map(|(l, _)| l)
                                .filter(|l| ref_held.ends_with(&s[..*l]))
                        })
                        .max()
                        .unwrap_or(0);
                    let drained: String = ref_held.drain(..ref_held.len() - retain).collect();
                    ref_out.push_str(&drained);
                }
            }
            fast_out.push_str(&fast.finish());
            ref_out.push_str(&ref_held);
            assert_eq!(fast_out, ref_out, "visible mismatch for set={set:?}");
            assert_eq!(fast_hit, ref_hit, "hit mismatch for set={set:?}");
            assert_eq!(fast.matched, ref_matched, "matched mismatch for set={set:?}");
        }
    }

    #[test]
    fn text_stops_accept_text_fast_path_matches_span_path_with_pending_entries() {
        use crate::execution::TokenLogprobs;
        use crate::output::Piece;
        use crate::server::token_spans::ReturnedLogprob;

        fn accept_text_span_path(
            ts: &mut TextStops<'_>,
            text: String,
            finish: bool,
        ) -> (Vec<Piece>, bool) {
            let (visible_len, matched) = ts.stops.push_len(&text);
            ts.visible_bytes += visible_len;
            if !text.is_empty() {
                ts.spans.push_back(Span {
                    tokens: std::mem::take(&mut ts.pending_tokens),
                    entries: std::mem::take(&mut ts.pending_entries),
                    text,
                });
            }
            if finish && !matched {
                ts.visible_bytes += ts.stops.finish_len();
            }
            let mut pieces = Vec::new();
            while ts
                .spans
                .front()
                .is_some_and(|span| span.text.len() <= ts.visible_bytes)
            {
                let span = ts.spans.pop_front().unwrap();
                ts.visible_bytes -= span.text.len();
                pieces.extend(span.entries.into_iter().map(|(_, entry)| Piece::Logprob(entry)));
                pieces.extend(span.tokens.into_iter().map(Piece::Token));
                pieces.push(Piece::Text(span.text));
            }
            if matched {
                if let Some(span) = ts.spans.front() {
                    let mut discarded = false;
                    for (start, entry) in &span.entries {
                        if *start < ts.visible_bytes || (entry.silent && !discarded) {
                            pieces.push(Piece::Logprob(entry.clone()));
                        } else {
                            discarded = true;
                        }
                    }
                    if ts.visible_bytes != 0 {
                        pieces.push(Piece::Text(span.text[..ts.visible_bytes].to_owned()));
                    }
                }
                ts.visible_bytes = 0;
                ts.pending_tokens.clear();
                ts.pending_entries.clear();
                ts.spans.clear();
            }
            (pieces, matched)
        }

        let frontend = frontend();
        let mk_entry = |tok: u32, start: usize, silent: bool| ReturnedLogprob {
            value: TokenLogprobs {
                token: tok,
                logprob: -0.5,
                top: vec![(tok, -0.5)],
            },
            start,
            text_offset: start,
            silent,
        };

        let scripts: &[(&[&str], &[(&[u32], &[(usize, u32, bool)], &str, bool)])] = &[
            // Exercises fast path with queued pending_entries + pending_tokens, empty chunks,
            // partial prefix hold, flush, and finish.
            (
                &["END", "café", "\nUser:"],
                &[
                    (&[10], &[(0, 10, false)], "hello ", false),
                    (&[11], &[(0, 11, true)], "", false),
                    (&[12], &[(0, 12, false)], "world", false),
                    (&[13], &[(0, 13, false)], "E", false),
                    (&[14], &[(0, 14, false)], "x", false),
                    (&[15], &[(0, 15, false)], "caf", false),
                    (&[], &[], "", true),
                ],
            ),
            // Exercises fast path -> partial hold -> match with logprob clipping.
            (
                &["END", "STOP"],
                &[
                    (&[1, 2], &[(0, 1, true), (0, 2, false)], "alpha ", false),
                    (&[3], &[(0, 3, false)], "EN", false),
                    (&[4], &[(0, 4, false)], "D!", false),
                    (&[5], &[(0, 5, false)], "after", false),
                ],
            ),
            // Exercises clean fast path terminating directly on finish=true.
            (
                &["ZZZ"],
                &[
                    (&[7], &[(0, 7, false)], "clean", false),
                    (&[8], &[(0, 8, false)], " tail", true),
                ],
            ),
        ];

        for (case_idx, &(stops, steps)) in scripts.iter().enumerate() {
            let stop_vec: Vec<String> = stops.iter().map(|s| (*s).to_owned()).collect();
            let mut fast = TextStops::new(&frontend, stop_vec.clone()).unwrap();
            let mut slow = TextStops::new(&frontend, stop_vec).unwrap();
            for (step_idx, &(toks, entries, text, finish)) in steps.iter().enumerate() {
                fast.pending_tokens.extend_from_slice(toks);
                slow.pending_tokens.extend_from_slice(toks);
                for &(start, tok, silent) in entries {
                    fast.pending_entries.push((start, mk_entry(tok, start, silent)));
                    slow.pending_entries.push((start, mk_entry(tok, start, silent)));
                }
                let fast_out = fast.accept_text(text.to_owned(), finish);
                let slow_out = accept_text_span_path(&mut slow, text.to_owned(), finish);
                assert_eq!(
                    fast_out, slow_out,
                    "accept_text output mismatch case={case_idx} step={step_idx}"
                );
                assert_eq!(fast.visible_bytes, slow.visible_bytes);
                assert_eq!(fast.stops.held_len, slow.stops.held_len);
                assert_eq!(fast.stops.state, slow.stops.state);
                assert_eq!(fast.stops.held, slow.stops.held);
                assert_eq!(fast.stops.matched, slow.stops.matched);
                assert_eq!(fast.spans.len(), slow.spans.len());
                assert_eq!(fast.pending_tokens, slow.pending_tokens);
                assert_eq!(fast.pending_entries, slow.pending_entries);
            }
        }
    }

    #[test]
    #[ignore = "manual release benchmark (--release -- --ignored --nocapture)"]
    fn bench_stops_100k_tokens() {
        use std::hint::black_box;
        use std::time::Instant;

        const N: usize = 100_000;

        // 1. TokenStops: empty (99% of requests), single-token stops, and multi-token stops.
        let mut ts_empty = TokenStops::new(vec![], 129_280).unwrap();
        let t0 = Instant::now();
        for i in 0..N {
            let (v, m) = ts_empty.push((i % 1000) as u32 + 100);
            black_box((v.len(), m));
        }
        let ts_empty_ns = t0.elapsed().as_nanos() as f64 / N as f64;

        let mut ts_single = TokenStops::new(vec![vec![1], vec![2], vec![3], vec![4]], 129_280).unwrap();
        let t1 = Instant::now();
        for i in 0..N {
            let (v, m) = ts_single.push((i % 1000) as u32 + 100);
            black_box((v.len(), m));
        }
        let ts_single_ns = t1.elapsed().as_nanos() as f64 / N as f64;

        let mut ts_multi = TokenStops::new(
            vec![vec![10, 20, 30], vec![11, 21, 31], vec![12, 22], vec![13, 23, 33, 43]],
            129_280,
        )
        .unwrap();
        let t2 = Instant::now();
        for i in 0..N {
            let (v, m) = ts_multi.push((i % 1000) as u32 + 100);
            black_box((v.len(), m));
        }
        let ts_multi_ns = t2.elapsed().as_nanos() as f64 / N as f64;

        // 2. TextStops with 4 realistic agentic stop strings across 100k tokens.
        let pieces = [
            "fn ", "solve", "(input: ", "&str", ") -> ", "String", " {\n",
            "    let ", "out = ", "input", ".trim()", ".to_owned();\n",
            "    out\n", "}\n", "The ", "patch ", "passes ", "every ", "check. ",
            "``", "x ", "<div", "> ", "\nNote: ", "done ",
        ];
        let frontend = crate::server::output::tests::frontend(&pieces);
        let agent_stops = vec![
            "\nObservation:".to_owned(),
            "\nUser:".to_owned(),
            "```".to_owned(),
            "<|endoftext|>".to_owned(),
        ];
        let mut text_stops = TextStops::new(&frontend, agent_stops).unwrap();
        let mut total_pieces = 0usize;
        let t3 = Instant::now();
        for i in 0..N {
            let (pcs, matched) = text_stops.push((i % pieces.len()) as u32).unwrap();
            assert!(!matched);
            total_pieces += pcs.len();
        }
        let text_stops_ns = t3.elapsed().as_nanos() as f64 / N as f64;
        black_box(total_pieces);

        // 3. TextStops with 4 long (1000-byte) stop strings (valid up to 4096 bytes total).
        let long_stops = vec![
            format!("\n{}", "a".repeat(999)),
            format!("`{}", "b".repeat(999)),
            format!("<{}", "c".repeat(999)),
            format!("|{}", "d".repeat(999)),
        ];
        let mut long_text_stops = TextStops::new(&frontend, long_stops).unwrap();
        let t4 = Instant::now();
        for i in 0..20_000usize {
            let (pcs, matched) = long_text_stops.push((i % pieces.len()) as u32).unwrap();
            assert!(!matched);
            black_box(pcs.len());
        }
        let long_stops_ns = t4.elapsed().as_nanos() as f64 / 20_000.0;

        eprintln!(
            "BENCH stops: token_empty={ts_empty_ns:.1} ns/tok | token_single4={ts_single_ns:.1} ns/tok | token_multi4={ts_multi_ns:.1} ns/tok | text_agent4={text_stops_ns:.1} ns/tok (pieces={total_pieces}) | text_long4x1k={long_stops_ns:.1} ns/tok"
        );
    }

    #[test]
    fn swar_find_first_start_byte_matches_scalar_across_lengths_and_needle_counts() {
        let mut seed = 0x5A17_BEEF_1234_9876u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };
        for count in 0..=4u8 {
            for len in 0..=64usize {
                for trial in 0..8 {
                    let mut needles = [0u8; 4];
                    for slot in 0..count as usize {
                        needles[slot] = (next_u64() & 0xFF) as u8;
                    }
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        let mut v = (next_u64() & 0xFF) as u8;
                        if trial < 4 {
                            // Bias toward no-hit or single-hit at specific positions.
                            while needles[..count as usize].contains(&v) {
                                v = v.wrapping_add(1);
                            }
                        }
                        *b = v;
                    }
                    if count > 0 && len > 0 && trial < 4 {
                        let pos = match trial {
                            0 => 0,
                            1 => len - 1,
                            2 => len / 2,
                            _ => (next_u64() as usize) % len,
                        };
                        let which = (next_u64() as usize) % (count as usize);
                        buf[pos] = needles[which];
                    }
                    let expected = buf
                        .iter()
                        .position(|b| needles[..count as usize].contains(b));
                    let got = find_first_start_byte(&buf, needles, count);
                    assert_eq!(
                        got, expected,
                        "SWAR mismatch count={count} len={len} trial={trial}"
                    );
                }
            }
        }
    }

    #[test]
    fn string_stops_and_token_stops_randomized_differential_parity_matches_legacy_oracle() {
        struct LegacyStringStops {
            strings: Vec<String>,
            held: String,
            matched: Option<String>,
        }
        impl LegacyStringStops {
            fn new(strings: Vec<String>) -> Self {
                Self {
                    strings,
                    held: String::new(),
                    matched: None,
                }
            }
            fn push(&mut self, text: &str) -> (String, bool) {
                if self.matched.is_some() {
                    return (String::new(), true);
                }
                if self.strings.is_empty() {
                    return (text.to_owned(), false);
                }
                self.held.push_str(text);
                if let Some((_, at, idx)) = self
                    .strings
                    .iter()
                    .enumerate()
                    .filter_map(|(i, s)| self.held.find(s).map(|at| (at + s.len(), at, i)))
                    .min()
                {
                    let vis = self.held[..at].to_owned();
                    self.held.clear();
                    self.matched = Some(self.strings[idx].clone());
                    return (vis, true);
                }
                let retain = self
                    .strings
                    .iter()
                    .flat_map(|s| {
                        s.char_indices()
                            .skip(1)
                            .map(|(l, _)| l)
                            .filter(|l| self.held.ends_with(&s[..*l]))
                    })
                    .max()
                    .unwrap_or(0);
                let visible_len = self.held.len() - retain;
                let vis = self.held.drain(..visible_len).collect();
                (vis, false)
            }
            fn finish(&mut self) -> String {
                std::mem::take(&mut self.held)
            }
        }

        let mut seed = 0xCAFE_BABE_DEAD_1234u64;
        let mut next_u64 = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            seed
        };

        // 1. StringStops randomized parity across tight overlapping ASCII, UTF-8 (including
        // shared leading bytes é/è/ê and 3/4-byte chars), duplicates, and empty chunks.
        let alphabets: &[&[char]] = &[
            &['a', 'b', 'c'],
            &['a', 'b', '\n', '`', '<'],
            &['a', 'é', 'è', 'ê', '世', '界', '🦀', '\n'],
        ];
        for trial in 0..600usize {
            let alpha = alphabets[trial % alphabets.len()];
            let n_stops = (next_u64() as usize) % 5; // 0..=4
            let mut stops: Vec<String> = Vec::with_capacity(n_stops);
            for s_idx in 0..n_stops {
                if s_idx > 0 && (next_u64() & 7) == 0 {
                    // Duplicate or prefix/extension of an existing stop.
                    let base = stops[0].clone();
                    if (next_u64() & 1) == 0 {
                        stops.push(base);
                    } else {
                        let extra = alpha[(next_u64() as usize) % alpha.len()];
                        stops.push(format!("{base}{extra}"));
                    }
                    continue;
                }
                let stop_chars = 1 + ((next_u64() as usize) % 7);
                let mut s = String::new();
                for _ in 0..stop_chars {
                    s.push(alpha[(next_u64() as usize) % alpha.len()]);
                }
                stops.push(s);
            }

            let mut legacy = LegacyStringStops::new(stops.clone());
            let mut fast_push = StringStops::new(stops.clone()).unwrap();
            let mut fast_len = StringStops::new(stops.clone()).unwrap();

            let chunks = 1 + ((next_u64() as usize) % 24);
            let mut stream = String::new();
            let mut len_visible_total = 0usize;
            for _ in 0..chunks {
                let c_len = (next_u64() as usize) % 12; // includes empty "" chunks
                let mut chunk = String::new();
                for _ in 0..c_len {
                    chunk.push(alpha[(next_u64() as usize) % alpha.len()]);
                }
                let (ref_vis, ref_hit) = legacy.push(&chunk);
                let (got_vis, got_hit) = fast_push.push(&chunk);
                let (got_len, got_len_hit) = fast_len.push_len(&chunk);
                if !ref_hit || !stream.is_empty() || !chunk.is_empty() {
                    stream.push_str(&chunk);
                }
                assert_eq!(
                    got_vis, ref_vis,
                    "push visible mismatch trial={trial} stops={stops:?}"
                );
                assert_eq!(
                    got_hit, ref_hit,
                    "push hit mismatch trial={trial} stops={stops:?}"
                );
                assert_eq!(
                    fast_push.matched, legacy.matched,
                    "push matched mismatch trial={trial} stops={stops:?}"
                );
                assert_eq!(
                    (got_len, got_len_hit),
                    (ref_vis.len(), ref_hit),
                    "push_len mismatch trial={trial} stops={stops:?}"
                );
                assert_eq!(
                    fast_len.matched, legacy.matched,
                    "push_len matched mismatch trial={trial} stops={stops:?}"
                );
                assert_eq!(
                    fast_len.held_len,
                    legacy.held.len(),
                    "held_len mismatch trial={trial}"
                );
                assert!(
                    fast_len.held.is_empty(),
                    "push_len must never allocate/populate StringStops.held"
                );
                len_visible_total += got_len;
            }
            let ref_fin = legacy.finish();
            let got_fin = fast_push.finish();
            let got_fin_len = fast_len.finish_len();
            assert_eq!(
                got_fin, ref_fin,
                "finish mismatch trial={trial} stops={stops:?}"
            );
            assert_eq!(
                got_fin_len,
                ref_fin.len(),
                "finish_len mismatch trial={trial}"
            );
            let _ = len_visible_total;
        }

        // Max-size 4096-byte stop boundary check.
        let max_stops = vec![
            format!("{}A", "x".repeat(1023)),
            format!("{}B", "x".repeat(1023)),
            format!("{}C", "y".repeat(1023)),
            format!("{}D", "z".repeat(1023)),
        ];
        let mut s_max = StringStops::new(max_stops.clone()).unwrap();
        let mut leg_max = LegacyStringStops::new(max_stops);
        let chunk_x = "x".repeat(512);
        for piece in [&chunk_x[..], &chunk_x[..], "Btail", "after"] {
            assert_eq!(s_max.push(piece), leg_max.push(piece));
            assert_eq!(s_max.matched, leg_max.matched);
        }

        // 2. TokenStops randomized differential parity across 400 cases.
        for trial in 0..400usize {
            let n_seqs = (next_u64() as usize) % 10;
            let mut seqs = Vec::with_capacity(n_seqs);
            for _ in 0..n_seqs {
                let slen = 1 + ((next_u64() as usize) % 6);
                let mut seq = Vec::with_capacity(slen);
                for _ in 0..slen {
                    seq.push((next_u64() % 5) as u32);
                }
                seqs.push(seq);
            }
            let mut fast = TokenStops::new(seqs.clone(), 100).unwrap();
            let mut ref_held = Vec::new();
            let steps = 20 + ((next_u64() as usize) % 40);
            for step in 0..steps {
                let tok = (next_u64() % 6) as u32;
                let (got_vis, got_hit) = fast.push(tok);

                let (ref_vis, ref_hit) = if seqs.is_empty() {
                    (vec![tok], false)
                } else {
                    ref_held.push(tok);
                    if let Some(len) = seqs
                        .iter()
                        .filter(|s| ref_held.ends_with(s))
                        .map(Vec::len)
                        .max()
                    {
                        let vis: Vec<u32> = ref_held.drain(..ref_held.len() - len).collect();
                        ref_held.clear();
                        (vis, true)
                    } else {
                        let retain = seqs
                            .iter()
                            .filter(|s| s.len() > 1)
                            .flat_map(|s| {
                                (1..s.len().min(ref_held.len() + 1))
                                    .rev()
                                    .filter(|l| ref_held.ends_with(&s[..*l]))
                                    .take(1)
                            })
                            .max()
                            .unwrap_or(0);
                        let vis: Vec<u32> = if retain == 0 {
                            ref_held.drain(..).collect()
                        } else {
                            ref_held.drain(..ref_held.len() - retain).collect()
                        };
                        (vis, false)
                    }
                };
                assert_eq!(
                    (got_vis, got_hit),
                    (ref_vis, ref_hit),
                    "TokenStops mismatch trial={trial} step={step} seqs={seqs:?}"
                );
            }
            assert_eq!(
                fast.finish(),
                ref_held,
                "TokenStops finish mismatch trial={trial}"
            );
        }
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
    fn bench_string_stops_and_token_stops_direct_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        // Verbatim pre-PR StringStops (bitmap + held.push_str + find + char_indices().rev())
        // and pre-PR TokenStops (linear ends_with suffix scan) for isolated matcher A/B.
        #[inline]
        fn set_bit(mask: &mut [u64; 4], b: u8) {
            mask[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
        #[inline]
        fn has_bit(mask: &[u64; 4], b: u8) -> bool {
            (mask[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
        }
        struct LegacyStringStops {
            strings: Vec<String>,
            first_bytes: [u64; 4],
            prefix_last_bytes: [u64; 4],
            has_prefixes: bool,
            held: String,
            matched: Option<String>,
        }
        impl LegacyStringStops {
            fn new(strings: Vec<String>) -> Self {
                let mut first_bytes = [0u64; 4];
                let mut prefix_last_bytes = [0u64; 4];
                let mut has_prefixes = false;
                for stop in &strings {
                    if let Some(&first) = stop.as_bytes().first() {
                        set_bit(&mut first_bytes, first);
                    }
                    let bytes = stop.as_bytes();
                    for (len, _) in stop.char_indices().skip(1) {
                        set_bit(&mut prefix_last_bytes, bytes[len - 1]);
                        has_prefixes = true;
                    }
                }
                Self {
                    strings,
                    first_bytes,
                    prefix_last_bytes,
                    has_prefixes,
                    held: String::new(),
                    matched: None,
                }
            }
            fn push_len(&mut self, text: &str) -> (usize, bool) {
                if self.matched.is_some() {
                    return (0, true);
                }
                if self.strings.is_empty() {
                    return (text.len(), false);
                }
                if self.held.is_empty()
                    && !text
                        .as_bytes()
                        .iter()
                        .any(|&b| has_bit(&self.first_bytes, b))
                {
                    return (text.len(), false);
                }
                self.held.push_str(text);
                if let Some((_, at, matched)) = self
                    .strings
                    .iter()
                    .enumerate()
                    .filter_map(|(i, stop)| self.held.find(stop).map(|at| (at + stop.len(), at, i)))
                    .min()
                {
                    self.held.clear();
                    self.matched = Some(self.strings[matched].clone());
                    return (at, true);
                }
                let retain = if !self.has_prefixes
                    || !self
                        .held
                        .as_bytes()
                        .last()
                        .is_some_and(|&b| has_bit(&self.prefix_last_bytes, b))
                {
                    0
                } else {
                    let held_len = self.held.len();
                    let last_byte = self.held.as_bytes()[held_len - 1];
                    let mut best = 0usize;
                    for stop in &self.strings {
                        let limit = held_len.min(stop.len().saturating_sub(1));
                        if limit <= best {
                            continue;
                        }
                        let mut boundary = limit;
                        while boundary > best && !stop.is_char_boundary(boundary) {
                            boundary -= 1;
                        }
                        if boundary <= best {
                            continue;
                        }
                        let stop_bytes = stop.as_bytes();
                        if stop_bytes[boundary - 1] == last_byte
                            && self.held.ends_with(&stop[..boundary])
                        {
                            best = boundary;
                            continue;
                        }
                        for (length, _) in stop[..boundary].char_indices().rev() {
                            if length <= best {
                                break;
                            }
                            if stop_bytes[length - 1] == last_byte
                                && self.held.ends_with(&stop[..length])
                            {
                                best = length;
                                break;
                            }
                        }
                    }
                    best
                };
                let visible_len = self.held.len() - retain;
                if retain == 0 {
                    self.held.clear();
                } else {
                    self.held.drain(..visible_len);
                }
                (visible_len, false)
            }
        }

        struct LegacyTokenStops {
            sequences: Vec<Vec<u32>>,
            single_tokens: Vec<u32>,
            multi_starts: Vec<u32>,
            held: Vec<u32>,
        }
        impl LegacyTokenStops {
            fn new(sequences: Vec<Vec<u32>>) -> Self {
                let mut single_tokens = Vec::new();
                let mut multi_starts = Vec::new();
                for s in &sequences {
                    if s.len() == 1 {
                        if !single_tokens.contains(&s[0]) {
                            single_tokens.push(s[0]);
                        }
                    } else if !multi_starts.contains(&s[0]) {
                        multi_starts.push(s[0]);
                    }
                }
                Self {
                    sequences,
                    single_tokens,
                    multi_starts,
                    held: Vec::with_capacity(64),
                }
            }
            fn push(&mut self, token: u32) -> (Vec<u32>, bool) {
                if self.held.is_empty() {
                    if self.single_tokens.contains(&token) {
                        return (Vec::new(), true);
                    }
                    if !self.multi_starts.contains(&token) {
                        return (vec![token], false);
                    }
                }
                self.held.push(token);
                if let Some(length) = self
                    .sequences
                    .iter()
                    .filter(|sequence| self.held.ends_with(sequence))
                    .map(Vec::len)
                    .max()
                {
                    let visible = self.held.drain(..self.held.len() - length).collect();
                    self.held.clear();
                    return (visible, true);
                }
                let retain = self
                    .sequences
                    .iter()
                    .filter(|sequence| sequence.len() > 1)
                    .flat_map(|sequence| {
                        (1..sequence.len().min(self.held.len() + 1))
                            .rev()
                            .filter(|length| self.held.ends_with(&sequence[..*length]))
                            .take(1)
                    })
                    .max()
                    .unwrap_or(0);
                if retain == 0 {
                    return (self.held.drain(..).collect(), false);
                }
                (self.held.drain(..self.held.len() - retain).collect(), false)
            }
        }

        let agent_stops = vec![
            "\nObservation:".to_owned(),
            "\nUser:".to_owned(),
            "```".to_owned(),
            "<|endoftext|>".to_owned(),
        ];
        let pieces = [
            "fn ",
            "solve",
            "(input: ",
            "&str",
            ") -> ",
            "String",
            " {\n",
            "    let ",
            "out = ",
            "input",
            ".trim()",
            ".to_owned();\n",
            "    out\n",
            "}\n",
            "The ",
            "patch ",
            "passes ",
            "every ",
            "check. ",
            "``",
            "x ",
            "<div",
            "> ",
            "\nNote: ",
            "done ",
        ];
        let n = 200_000usize;
        let mut leg = LegacyStringStops::new(agent_stops.clone());
        let mut opt = StringStops::new(agent_stops).unwrap();
        let mut leg_sum = 0usize;
        let t0 = Instant::now();
        for i in 0..n {
            let (vis, m) = leg.push_len(pieces[i % pieces.len()]);
            assert!(!m);
            leg_sum += vis;
        }
        let leg_agent_ns = t0.elapsed().as_nanos() as f64 / n as f64;
        let mut opt_sum = 0usize;
        let t1 = Instant::now();
        for i in 0..n {
            let (vis, m) = opt.push_len(pieces[i % pieces.len()]);
            assert!(!m);
            opt_sum += vis;
        }
        let opt_agent_ns = t1.elapsed().as_nanos() as f64 / n as f64;
        assert_eq!(leg_sum, opt_sum);

        // 64-byte clean prose chunks (pure SWAR vs byte-by-byte bitset).
        let clean64 = "The scheduler prioritizes completing terminal prefill chunks cleanly. ";
        let clean_stops = vec![
            "\nObservation:".to_owned(),
            "\nUser:".to_owned(),
            "```".to_owned(),
            "<|endoftext|>".to_owned(),
        ];
        let mut leg_c = LegacyStringStops::new(clean_stops.clone());
        let mut opt_c = StringStops::new(clean_stops).unwrap();
        let mut leg_csum = 0usize;
        let t2 = Instant::now();
        for _ in 0..n {
            leg_csum += leg_c.push_len(clean64).0;
        }
        let leg_clean_ns = t2.elapsed().as_nanos() as f64 / n as f64;
        let mut opt_csum = 0usize;
        let t3 = Instant::now();
        for _ in 0..n {
            opt_csum += opt_c.push_len(clean64).0;
        }
        let opt_clean_ns = t3.elapsed().as_nanos() as f64 / n as f64;
        assert_eq!(leg_csum, opt_csum);

        // 4 x 1,000-byte stops with frequent start-byte triggers.
        let long_stops = vec![
            format!("\n{}", "a".repeat(999)),
            format!("`{}", "b".repeat(999)),
            format!("<{}", "c".repeat(999)),
            format!("|{}", "d".repeat(999)),
        ];
        let mut leg_l = LegacyStringStops::new(long_stops.clone());
        let mut opt_l = StringStops::new(long_stops).unwrap();
        let n_long = 50_000usize;
        let mut leg_lsum = 0usize;
        let t4 = Instant::now();
        for i in 0..n_long {
            leg_lsum += leg_l.push_len(pieces[i % pieces.len()]).0;
        }
        let leg_long_ns = t4.elapsed().as_nanos() as f64 / n_long as f64;
        let mut opt_lsum = 0usize;
        let t5 = Instant::now();
        for i in 0..n_long {
            opt_lsum += opt_l.push_len(pieces[i % pieces.len()]).0;
        }
        let opt_long_ns = t5.elapsed().as_nanos() as f64 / n_long as f64;
        assert_eq!(leg_lsum, opt_lsum);

        // TokenStops: 16 overlapping 16-token sequences with frequent partial prefix matches.
        let seqs: Vec<Vec<u32>> = (0..16u32)
            .map(|s| {
                let mut v = vec![
                    10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150,
                ];
                v.push(200 + s);
                v
            })
            .collect();
        let tok_stream = [10u32, 20, 30, 40, 50, 60, 70, 80, 999];
        let mut leg_t = LegacyTokenStops::new(seqs.clone());
        let mut opt_t = TokenStops::new(seqs, 129_280).unwrap();
        let n_tok = 90_000usize;
        let mut leg_tsum = 0usize;
        let t6 = Instant::now();
        for i in 0..n_tok {
            let (vis, m) = leg_t.push(tok_stream[i % tok_stream.len()]);
            assert!(!m);
            leg_tsum += vis.len();
        }
        let leg_tok_ns = t6.elapsed().as_nanos() as f64 / n_tok as f64;
        let mut opt_tsum = 0usize;
        let t7 = Instant::now();
        for i in 0..n_tok {
            let (vis, m) = opt_t.push(tok_stream[i % tok_stream.len()]);
            assert!(!m);
            opt_tsum += vis.len();
        }
        let opt_tok_ns = t7.elapsed().as_nanos() as f64 / n_tok as f64;
        assert_eq!(leg_tsum, opt_tsum);

        black_box((
            leg_sum, opt_sum, leg_csum, opt_csum, leg_lsum, opt_lsum, leg_tsum, opt_tsum,
        ));
        eprintln!(
            "BENCH stops_direct: agent4_push_len={leg_agent_ns:.1}->{opt_agent_ns:.1} ns ({:.2}x) | clean64_swar={leg_clean_ns:.1}->{opt_clean_ns:.1} ns ({:.2}x) | long4x1k_push_len={leg_long_ns:.1}->{opt_long_ns:.1} ns ({:.2}x) | token_multi16_prefix={leg_tok_ns:.1}->{opt_tok_ns:.1} ns ({:.2}x)",
            leg_agent_ns / opt_agent_ns,
            leg_clean_ns / opt_clean_ns,
            leg_long_ns / opt_long_ns,
            leg_tok_ns / opt_tok_ns,
        );
    }

    #[test]
    #[should_panic(expected = "cannot be mixed with push_len")]
    fn string_stops_mixing_push_len_and_push_while_withheld_asserts_invariant() {
        let mut s = StringStops::new(vec!["ABXY".to_owned(), "BC".to_owned()]).unwrap();
        assert_eq!(s.push_len("AB"), (0, false));
        let _ = s.push("C");
    }

    #[test]
    fn shared_ac_cache_deduplicates_c1024_stops_and_enforces_lru_and_byte_bounds() {
        // 1,024 concurrent-style requests sharing max-budget 4,096-byte stop strings
        // must all share a single Arc<StringAc> allocation (~56 KiB total, not ~57 MiB).
        // Tested against an isolated cache so sibling parallel tests cannot evict entries.
        let shared_long = vec![
            format!("\n{}", "a".repeat(1023)),
            format!("`{}", "b".repeat(1023)),
            format!("<{}", "c".repeat(1023)),
            format!("|{}", "d".repeat(1023)),
        ];
        let local_str_cache = Mutex::new(SharedAcCache::new(
            STOP_AC_CACHE_CAP,
            STRING_AC_CACHE_MAX_BYTES,
        ));
        let first_ac = get_or_build_string_ac_in(&local_str_cache, &shared_long);
        let per_ac_bytes = first_ac.approx_bytes();
        assert!(
            per_ac_bytes < 96 * 1024,
            "single 4 KiB StringAc should stay compact (~56 KiB), got {per_ac_bytes}"
        );
        for _ in 0..1024usize {
            let ac = get_or_build_string_ac_in(&local_str_cache, &shared_long);
            assert!(
                Arc::ptr_eq(&first_ac, &ac),
                "shared stop lists must reuse the same Arc<StringAc>"
            );
        }
        assert_eq!(local_str_cache.lock().unwrap().len, 1);

        // Distinct partitions of the same concatenated bytes must never alias.
        let split_a =
            get_or_build_string_ac_in(&local_str_cache, &["ab".to_owned(), "c".to_owned()]);
        let split_b =
            get_or_build_string_ac_in(&local_str_cache, &["a".to_owned(), "bc".to_owned()]);
        assert!(!Arc::ptr_eq(&split_a, &split_b));

        // Production StringStops::new smoke check (does not assume global cache residency
        // across concurrent tests, only validates construction and partition distinctness).
        let prod_a = StringStops::new(vec!["ab".to_owned(), "c".to_owned()]).unwrap();
        let prod_b = StringStops::new(vec!["a".to_owned(), "bc".to_owned()]).unwrap();
        assert!(!Arc::ptr_eq(
            prod_a.ac.as_ref().unwrap(),
            prod_b.ac.as_ref().unwrap()
        ));

        // TokenStops multi-token sequences share a single Arc<TokenAc> too.
        let local_tok_cache = Mutex::new(SharedAcCache::new(
            STOP_AC_CACHE_CAP,
            TOKEN_AC_CACHE_MAX_BYTES,
        ));
        let seqs = vec![vec![10u32, 20, 30], vec![40, 50, 60]];
        let t0 = get_or_build_token_ac_in(&local_tok_cache, &seqs);
        let t1 = get_or_build_token_ac_in(&local_tok_cache, &seqs);
        assert!(Arc::ptr_eq(&t0, &t1));
        assert!(TokenStops::new(seqs, 128).unwrap().ac.is_some());

        // Isolated SharedAcCache LRU eviction + hash-collision verification.
        let mut cache: SharedAcCache<StringAcKey, StringAc> = SharedAcCache::new(4, 1024 * 1024);
        let mk = |tag: &str| {
            let v = vec![format!("stop_{tag}")];
            let ac = Arc::new(StringAc::build(&v));
            let key: StringAcKey = v.iter().map(|s| s.as_str().into()).collect();
            (v, key, ac)
        };
        let (v0, k0, ac0) = mk("0");
        let (v1, k1, ac1) = mk("1");
        let (v2, k2, ac2) = mk("2");
        let (v3, k3, ac3) = mk("3");
        let (v4, k4, ac4) = mk("4");

        // Force hash collision between v0 and v1 in the same bucket.
        let (c0, ev) = cache.insert_or_dedup(77, k0, Arc::clone(&ac0), 100, |k| {
            string_key_matches(k, &v0)
        });
        assert!(ev.is_empty() && Arc::ptr_eq(&c0, &ac0));
        let (c1, ev) = cache.insert_or_dedup(77, k1, Arc::clone(&ac1), 100, |k| {
            string_key_matches(k, &v1)
        });
        assert!(ev.is_empty() && Arc::ptr_eq(&c1, &ac1));
        assert!(Arc::ptr_eq(
            &cache.get(77, |k| string_key_matches(k, &v0)).unwrap(),
            &ac0
        ));
        assert!(Arc::ptr_eq(
            &cache.get(77, |k| string_key_matches(k, &v1)).unwrap(),
            &ac1
        ));

        // Concurrent-insert dedup returns existing Arc and promotes v0 to MRU.
        let dup_k0: StringAcKey = v0.iter().map(|s| s.as_str().into()).collect();
        let dup_ac0 = Arc::new(StringAc::build(&v0));
        let (dedup, ev) =
            cache.insert_or_dedup(77, dup_k0, dup_ac0, 100, |k| string_key_matches(k, &v0));
        assert!(ev.is_empty() && Arc::ptr_eq(&dedup, &ac0));

        // After dedup promoted v0, LRU order is [v0, v1]; inserting v2 and v3 gives
        // [v3, v2, v0, v1], so inserting v4 must evict LRU tail v1.
        let _ = cache.insert_or_dedup(2, k2, Arc::clone(&ac2), 100, |k| string_key_matches(k, &v2));
        let _ = cache.insert_or_dedup(3, k3, Arc::clone(&ac3), 100, |k| string_key_matches(k, &v3));
        let (_, ev) =
            cache.insert_or_dedup(4, k4, Arc::clone(&ac4), 100, |k| string_key_matches(k, &v4));
        assert_eq!(ev.len(), 1);
        assert!(Arc::ptr_eq(&ev[0], &ac1));
        assert!(cache.get(77, |k| string_key_matches(k, &v1)).is_none());
        assert!(cache.get(77, |k| string_key_matches(k, &v0)).is_some());
        assert_eq!(cache.len, 4);
        assert_eq!(cache.total_bytes, 400);

        // Byte-budget eviction and oversized-entry short-circuit (max_entries=16, max_bytes=250).
        let mut byte_cache: SharedAcCache<StringAcKey, StringAc> = SharedAcCache::new(16, 250);
        let (bv0, bk0, bac0) = mk("b0");
        let (bv1, bk1, bac1) = mk("b1");
        let (bv2, bk2, bac2) = mk("b2");
        let (bv_big, bk_big, bac_big) = mk("big");

        let (r, ev) = byte_cache.insert_or_dedup(10, bk0, Arc::clone(&bac0), 100, |k| {
            string_key_matches(k, &bv0)
        });
        assert!(ev.is_empty() && Arc::ptr_eq(&r, &bac0));
        let (r, ev) = byte_cache.insert_or_dedup(11, bk1, Arc::clone(&bac1), 100, |k| {
            string_key_matches(k, &bv1)
        });
        assert!(ev.is_empty() && Arc::ptr_eq(&r, &bac1));
        assert_eq!(byte_cache.total_bytes, 200);

        // Inserting 100 B more exceeds max_bytes=250 (while len=2 << max_entries=16),
        // evicting LRU tail bv0 to stay within budget.
        let (r, ev) = byte_cache.insert_or_dedup(12, bk2, Arc::clone(&bac2), 100, |k| {
            string_key_matches(k, &bv2)
        });
        assert!(Arc::ptr_eq(&r, &bac2));
        assert_eq!(ev.len(), 1);
        assert!(Arc::ptr_eq(&ev[0], &bac0));
        assert_eq!(byte_cache.len, 2);
        assert_eq!(byte_cache.total_bytes, 200);

        // Entry larger than max_bytes=250 short-circuits without caching or evicting residents.
        let (r, ev) = byte_cache.insert_or_dedup(13, bk_big, Arc::clone(&bac_big), 300, |k| {
            string_key_matches(k, &bv_big)
        });
        assert!(ev.is_empty() && Arc::ptr_eq(&r, &bac_big));
        assert_eq!(byte_cache.len, 2);
        assert_eq!(byte_cache.total_bytes, 200);
        assert!(
            byte_cache
                .get(13, |k| string_key_matches(k, &bv_big))
                .is_none()
        );
    }

    #[test]
    fn shared_ac_cache_concurrent_cold_storm_deduplicates_onto_single_arc() {
        use std::sync::Barrier;
        let local_cache = Arc::new(Mutex::new(SharedAcCache::new(
            STOP_AC_CACHE_CAP,
            STRING_AC_CACHE_MAX_BYTES,
        )));
        let unique_stops = vec![
            format!("storm_stop_a_{}", std::process::id()),
            format!("storm_stop_b_{}", std::process::id()),
        ];
        let n_threads = 16usize;
        let barrier = Arc::new(Barrier::new(n_threads));
        let handles: Vec<_> = (0..n_threads)
            .map(|_| {
                let stops = unique_stops.clone();
                let b = Arc::clone(&barrier);
                let cache = Arc::clone(&local_cache);
                std::thread::spawn(move || {
                    b.wait();
                    get_or_build_string_ac_in(&cache, &stops)
                })
            })
            .collect();
        let arcs: Vec<Arc<StringAc>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for a in &arcs[1..] {
            assert!(Arc::ptr_eq(&arcs[0], a));
        }
        assert_eq!(local_cache.lock().unwrap().len, 1);
    }

    #[test]
    #[ignore = "manual release A/B benchmark (--release -- --ignored --nocapture --test-threads=1)"]
    fn bench_stops_setup_c1024_shared_cache_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let agent_stops = vec![
            "<|EOT|>".to_owned(),
            "\nUser:".to_owned(),
            "```".to_owned(),
            "<|endoftext|>".to_owned(),
        ];
        let long_stops = vec![
            format!("\n{}", "a".repeat(1023)),
            format!("`{}", "b".repeat(1023)),
            format!("<{}", "c".repeat(1023)),
            format!("|{}", "d".repeat(1023)),
        ];
        let token_seqs: Vec<Vec<u32>> = (0..16u32)
            .map(|s| {
                let mut v = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150];
                v.push(200 + s);
                v
            })
            .collect();

        // Warm once for shared steady-state C1024 request creation.
        let _ = StringStops::new(agent_stops.clone()).unwrap();
        let _ = StringStops::new(long_stops.clone()).unwrap();
        let _ = TokenStops::new(token_seqs.clone(), 129_280).unwrap();

        let mut checksum: u64 = 0;

        let n_agent = 100_000usize;
        let t0 = Instant::now();
        for _ in 0..n_agent {
            let s = StringStops::new(agent_stops.clone()).unwrap();
            checksum = checksum.wrapping_add(s.strings.len() as u64);
        }
        let agent_setup_ns = t0.elapsed().as_nanos() as f64 / n_agent as f64;

        let n_long = 10_000usize;
        let t1 = Instant::now();
        for _ in 0..n_long {
            let s = StringStops::new(long_stops.clone()).unwrap();
            checksum = checksum.wrapping_add(s.strings.len() as u64);
        }
        let long_setup_ns = t1.elapsed().as_nanos() as f64 / n_long as f64;

        let n_tok = 20_000usize;
        let t2 = Instant::now();
        for _ in 0..n_tok {
            let t = TokenStops::new(token_seqs.clone(), 129_280).unwrap();
            checksum = checksum.wrapping_add(t.multi_starts.len() as u64);
        }
        let tok_setup_ns = t2.elapsed().as_nanos() as f64 / n_tok as f64;

        println!(
            "BENCH_STOPS_SETUP checksum={checksum} agent4_new_ns={agent_setup_ns:.2} \
             long4x1k_new_ns={long_setup_ns:.2} token16x16_new_ns={tok_setup_ns:.2}"
        );
        black_box(checksum);
    }
}
