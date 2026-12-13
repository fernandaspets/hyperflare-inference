/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lookup (PROTOCOL.md section 4): candidates from the index, never from a source.

use flare_selene::shared::Tier;

use super::{
    Checked, Violation,
    core::Core,
    index::{
        Bucket, Entry, PoolBuildHasher, PoolSet, SourceEntries, SourceId, walk_chain_borrowed,
    },
    key_from, key_to, tier_to,
};
use crate::{
    Key,
    proto::v2::{self, server_message::M},
};
use std::collections::VecDeque;

/// Entries scanned per lookup at most, so one lookup cannot hold the actor.
const SCAN_BUDGET: usize = 65_536;
/// Lookups answered per pass of the clock.
const PER_PASS: usize = 64;

pub(super) struct Queued {
    pub sid: u64,
    pub request: v2::LookupRequest,
}

fn rank(order: &[v2::Level], level: v2::Level) -> i32 {
    if level == v2::Level::ThisGpu {
        return -1;
    }
    order
        .iter()
        .position(|candidate| *candidate == level)
        .map_or(i32::MAX, |position| position as i32)
}

impl Core {
    pub(super) fn lookup(&mut self, sid: u64, request: v2::LookupRequest) -> Checked<()> {
        let limits = self.cfg.limits.clone();
        let Some(session) = self.sessions.get(&sid) else {
            return Ok(());
        };
        if !self.ready() {
            self.lookup_reply(
                sid,
                request.lookup_id,
                v2::LookupStatus::LookupNotReady,
                vec![],
                50,
            );
            return Ok(());
        }
        if session.lookups.contains(&request.lookup_id) {
            return Err(Violation::new("lookup_id reused while live"));
        }
        if session.lookups.len() >= limits.max_concurrent_lookups as usize {
            self.lookup_reply(
                sid,
                request.lookup_id,
                v2::LookupStatus::LookupOverloaded,
                vec![],
                50,
            );
            return Ok(());
        }
        let session = self.sessions.get_mut(&sid).expect("checked above");
        session.lookups.insert(request.lookup_id);
        self.lookup_queue.push_back(Queued { sid, request });
        Ok(())
    }

    pub(super) fn lookup_cancel(&mut self, sid: u64, lookup_id: u64) {
        let before = self.lookup_queue.len();
        self.lookup_queue
            .retain(|queued| !(queued.sid == sid && queued.request.lookup_id == lookup_id));
        if self.lookup_queue.len() != before {
            if let Some(session) = self.sessions.get_mut(&sid) {
                session.lookups.remove(&lookup_id);
            }
        }
    }

    /// Answers queued lookups. Called from the clock, so a burst arriving within one
    /// pass sees the concurrency bound.
    pub(super) fn lookup_pass(&mut self) {
        for _ in 0..PER_PASS {
            let Some(Queued { sid, request }) = self.lookup_queue.pop_front() else {
                break;
            };
            let Some(session) = self.sessions.get_mut(&sid) else {
                continue;
            };
            session.lookups.remove(&request.lookup_id);
            let lookup_id = request.lookup_id;
            let (status, candidates) = self.answer_lookup(sid, request);
            self.lookup_reply(sid, lookup_id, status, candidates, 0);
        }
    }

    fn lookup_reply(
        &mut self,
        sid: u64,
        lookup_id: u64,
        status: v2::LookupStatus,
        candidates: Vec<v2::Candidate>,
        retry_after_ms: u32,
    ) {
        let label = match status {
            v2::LookupStatus::Unspecified => "status=\"Unspecified\"",
            v2::LookupStatus::LookupOk => "status=\"LookupOk\"",
            v2::LookupStatus::LookupNotReady => "status=\"LookupNotReady\"",
            v2::LookupStatus::LookupOverloaded => "status=\"LookupOverloaded\"",
            v2::LookupStatus::LookupInvalid => "status=\"LookupInvalid\"",
        };
        self.count("lookups_total", label);
        self.send(
            sid,
            M::LookupReply(v2::LookupReply {
                lookup_id,
                status: status as i32,
                candidates,
                retry_after_ms,
            }),
        );
    }

    fn answer_lookup(
        &mut self,
        sid: u64,
        request: v2::LookupRequest,
    ) -> (v2::LookupStatus, Vec<v2::Candidate>) {
        use v2::LookupStatus as S;
        let limits = &self.cfg.limits;
        let Some(session) = self.sessions.get(&sid) else {
            return (S::LookupInvalid, vec![]);
        };
        let requester_shm = session.shm;
        let requester_instance = session.instance;
        let scope = session.scope;
        let Some(state) = self.scopes.get(&scope) else {
            return (S::LookupInvalid, vec![]);
        };
        let geometry = &state.valid.descriptor;

        // Validation.
        if request.boundaries.len() > limits.max_boundaries as usize {
            return (S::LookupInvalid, vec![]);
        }
        let mut boundaries: Vec<Key> = Vec::with_capacity(request.boundaries.len());
        for boundary in &request.boundaries {
            let Ok(key) = key_from(Some(boundary)) else {
                return (S::LookupInvalid, vec![]);
            };
            if boundaries
                .last()
                .is_some_and(|previous| previous.consumed_tokens >= key.consumed_tokens)
            {
                return (S::LookupInvalid, vec![]);
            }
            boundaries.push(key);
        }
        let order = [
            v2::Level::NeighbourGpu,
            v2::Level::HostDram,
            v2::Level::HostNvme,
            v2::Level::RemoteNvme,
        ];
        let max = limits.max_candidates as usize;
        let max_chain_nodes = limits.max_chain_nodes as usize;

        // Records shorter than one page all live in the root bucket, whatever they are
        // records of, so for a history that has a block of its own they would fill the
        // candidate list with records that cannot be told from a match. Such a record
        // restores no page, so it is not offered then.
        let short = if boundaries.len() > 1 {
            geometry.page_tokens
        } else {
            0
        };

        // Each `(source, key, tier)` lives in at most one bucket in `ScopeIndex`, so
        // cross-boundary duplicates can only occur when `request.boundaries` repeats a
        // bucket digest. Skip the `seen` hash set entirely on the common distinct-digest
        // path.
        let has_dup_digests = if boundaries.len() <= 8 {
            (0..boundaries.len()).any(|i| {
                boundaries[i + 1..]
                    .iter()
                    .any(|b| b.digest == boundaries[i].digest)
            })
        } else {
            let mut uniq: PoolSet<Bucket> =
                PoolSet::with_capacity_and_hasher(boundaries.len(), PoolBuildHasher::default());
            boundaries.iter().any(|b| !uniq.insert(b.digest))
        };

        let caps_single_proc = super::core::packed_caps(&self.sessions, sid, false);
        let caps_multi_proc = super::core::packed_caps(&self.sessions, sid, true);
        let begin = request.resident_tokens;
        let start_page = begin / geometry.page_tokens;

        // Candidates.
        let mut scanned = 0usize;
        let mut found: Vec<PendingCandidate> = Vec::new();
        let mut node_arena: Vec<(Key, u32, bool)> = Vec::new();
        let mut walk_scratch: Vec<&Entry> = Vec::with_capacity(8);
        let mut seen: Option<PoolSet<(SourceId, Key, Tier)>> =
            has_dup_digests.then(PoolSet::default);
        #[cfg(debug_assertions)]
        let mut debug_distinct_seen: Option<PoolSet<(SourceId, Key, Tier)>> =
            (!has_dup_digests).then(PoolSet::default);
        let mut codec_incompatible: u64 = 0;

        for boundary in &boundaries {
            let mut cached_source: Option<(SourceId, Option<&SourceEntries>)> = None;
            for (source, key, tier) in state.index.in_bucket(&boundary.digest) {
                if scanned >= SCAN_BUDGET {
                    break;
                }
                scanned += 1;
                if let Some(seen_set) = seen.as_mut() {
                    if !seen_set.insert((source, key, tier)) {
                        continue;
                    }
                } else {
                    #[cfg(debug_assertions)]
                    debug_assert!(
                        debug_distinct_seen
                            .as_mut()
                            .expect("distinct-digest debug tracker")
                            .insert((source, key, tier)),
                        "ScopeIndex single-bucket invariant violated for ({source:?}, {key:?}, {tier:?}) across distinct boundary digests"
                    );
                }
                // Range-prune before touching `ScopeIndex::sources` or `reach_meta`.
                if key.consumed_tokens >= request.before_tokens
                    || key.consumed_tokens < short
                    || begin >= key.consumed_tokens
                {
                    continue;
                }
                let source_map = match cached_source {
                    Some((prev_source, map)) if prev_source == source => map,
                    _ => {
                        let map = state.index.source_entries(source);
                        cached_source = Some((source, map));
                        map
                    }
                };
                let Some(entry) = source_map.and_then(|map| map.get(&(key, tier))) else {
                    continue;
                };
                if !entry.row {
                    continue;
                }
                let Some((mut level, session_incarnation, source_mp)) =
                    self.reach_meta(requester_shm, requester_instance, source, tier)
                else {
                    continue;
                };
                let Some(summary) = walk_chain_borrowed(
                    source_map,
                    source,
                    entry,
                    geometry.page_tokens,
                    start_page,
                    max_chain_nodes,
                    &mut walk_scratch,
                ) else {
                    continue;
                };
                let packed_caps = if source_mp {
                    caps_multi_proc
                } else {
                    caps_single_proc
                };
                if walk_scratch.iter().any(|n| {
                    !flare_selene::shared::packed::permits_holding(
                        packed_caps,
                        n.packed,
                        &n.required_profiles,
                    )
                }) {
                    codec_incompatible += 1;
                    continue;
                }
                if source == SourceId::Manager && level == v2::Level::HostDram && !summary.all_dram
                {
                    level = v2::Level::HostNvme;
                }
                let nodes_start = node_arena.len();
                node_arena.extend(
                    walk_scratch
                        .iter()
                        .map(|node| (node.key, node.tail_pages, node.row)),
                );
                let nodes_end = node_arena.len();
                found.push(PendingCandidate {
                    rank: rank(&order, level),
                    consumed_rev: std::cmp::Reverse(entry.key.consumed_tokens),
                    source,
                    tier,
                    level,
                    session_incarnation,
                    key: entry.key,
                    row: entry.row,
                    skip_pages: summary.skip_pages,
                    pages: summary.pages,
                    nodes_start,
                    nodes_end,
                });
            }
        }

        found.sort_by(|a, b| {
            (a.consumed_rev, a.rank, a.source, a.tier).cmp(&(
                b.consumed_rev,
                b.rank,
                b.source,
                b.tier,
            ))
        });
        found.truncate(max);

        let page_bytes = geometry.page_bytes();
        let row_bytes = geometry.row_bytes();
        let candidates = found
            .into_iter()
            .map(|item| {
                let source_ref = match item.source {
                    SourceId::Instance(id) => v2::SourceRef {
                        instance_id: id.to_vec(),
                        session_incarnation: item.session_incarnation,
                    },
                    SourceId::Manager => v2::SourceRef {
                        instance_id: Vec::new(),
                        session_incarnation: 0,
                    },
                };
                v2::Candidate {
                    level: item.level as i32,
                    tier: tier_to(item.tier) as i32,
                    source: Some(source_ref),
                    key: Some(key_to(item.key)),
                    begin_tokens: begin,
                    pages: item.pages,
                    bytes: item.pages * page_bytes + if item.row { row_bytes } else { 0 },
                    row: item.row,
                    nodes: node_arena[item.nodes_start..item.nodes_end]
                        .iter()
                        .map(|&(node_key, tail_pages, row)| v2::ChainNode {
                            key: Some(key_to(node_key)),
                            tail_pages,
                            row,
                        })
                        .collect(),
                    skip_pages: item.skip_pages,
                }
            })
            .collect();

        if codec_incompatible > 0 {
            *self
                .counters
                .entry(("codec_incompatible_total", "action=\"lookup\"".into()))
                .or_default() += codec_incompatible;
        }
        (S::LookupOk, candidates)
    }

    /// Zero-allocation reachability check for lookup evaluation: returns
    /// `(level, session_incarnation, source_is_multiprocess)` in one pass over
    /// `instances` and `sessions`.
    fn reach_meta(
        &self,
        requester_shm: bool,
        requester: super::index::InstanceId,
        source: SourceId,
        tier: Tier,
    ) -> Option<(v2::Level, u64, bool)> {
        match source {
            SourceId::Instance(id) => {
                if id == requester {
                    return None;
                }
                let sid = self.instances.get(&id)?.current?;
                let source_session = self.sessions.get(&sid)?;
                if source_session.export_slots == 0 {
                    return None;
                }
                if (!requester_shm || !source_session.shm) && self.cfg.channel.is_none() {
                    return None;
                }
                let level = match tier {
                    Tier::Gpu => v2::Level::NeighbourGpu,
                    Tier::Dram => v2::Level::HostDram,
                    Tier::Nvme => v2::Level::HostNvme,
                };
                Some((level, sid, source_session.ranks.is_some()))
            }
            SourceId::Manager => {
                let level = match (requester_shm, tier) {
                    (_, Tier::Gpu) => return None,
                    (true, Tier::Dram) => v2::Level::HostDram,
                    (true, Tier::Nvme) => v2::Level::HostNvme,
                    (false, _) => v2::Level::RemoteNvme,
                };
                Some((level, 0, false))
            }
        }
    }
}

/// Lightweight candidate record kept until sorting and truncation select the
/// final `max_candidates` winners to materialize as protobuf `v2::Candidate`s.
#[derive(Clone, Copy)]
struct PendingCandidate {
    rank: i32,
    consumed_rev: std::cmp::Reverse<u64>,
    source: SourceId,
    tier: Tier,
    level: v2::Level,
    session_incarnation: u64,
    key: Key,
    row: bool,
    skip_pages: u32,
    pages: u64,
    nodes_start: usize,
    nodes_end: usize,
}

pub(super) type LookupQueue = VecDeque<Queued>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        arena::Arena,
        pool::core::{OpenPeer, PoolConfig},
    };
    use tokio::sync::mpsc;

    #[test]
    fn a_manager_chain_with_disk_pages_is_priced_as_nvme() {
        let (mut core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let (tx, _rx) = mpsc::channel(64);
        let sid = core
            .open(
                OpenPeer {
                    unix: true,
                    pid: std::process::id(),
                    uid: core.euid,
                    gid: core.egid,
                    pidfd: None,
                },
                v2::OpenSession {
                    manager_incarnation: core.incarnation,
                    instance_id: vec![1; 16],
                    process_nonce: vec![2; 16],
                    scope: Some(v2::Scope {
                        model_identity: vec![1; 32],
                        layout_fingerprint: vec![2; 16],
                        geometry: Some(v2::Geometry {
                            page_tokens: 64,
                            ranks: vec![v2::RankPlanes {
                                plane_bytes: vec![4096],
                                row_bytes: 4096,
                            }],
                            page_record_bytes: 4096,
                            row_record_bytes: 4096,
                        }),
                    }),
                    ..Default::default()
                },
                tx,
            )
            .unwrap();
        let parent = Key {
            consumed_tokens: 128,
            digest: [3; 16],
        };
        let child = Key {
            consumed_tokens: 256,
            digest: [4; 16],
        };
        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;
        for (key, parent, tier) in [
            (parent, None, Tier::Nvme),
            (child, Some(parent), Tier::Dram),
        ] {
            index.upsert(
                SourceId::Manager,
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key,
                    parent,
                    bucket: [9; 16],
                    tail_pages: 2,
                    row: true,
                    tier,
                    bytes: 3 * 4096,
                },
            );
        }
        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![v2::PrefixKey {
                    consumed_tokens: 0,
                    digest: vec![9; 16],
                }],
                before_tokens: 257,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        let candidate = &candidates[0];
        assert_eq!(candidate.key, Some(key_to(child)));
        assert_eq!(candidate.nodes.len(), 2);
        assert_eq!(candidate.level, v2::Level::HostNvme as i32);
        assert_eq!(candidate.tier, v2::Tier::Dram as i32);
    }

    #[test]
    fn answer_lookup_handles_duplicate_boundary_digests_range_pruning_and_codec_counter() {
        let (mut core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let scope_msg = || {
            Some(v2::Scope {
                model_identity: vec![1; 32],
                layout_fingerprint: vec![2; 16],
                geometry: Some(v2::Geometry {
                    page_tokens: 64,
                    ranks: vec![v2::RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    }],
                    page_record_bytes: 4096,
                    row_record_bytes: 4096,
                }),
            })
        };
        let inc = core.incarnation;
        let open_peer = |id_byte: u8, export_slots: u32| {
            let (tx, _rx) = mpsc::channel(64);
            let req = v2::OpenSession {
                manager_incarnation: inc,
                instance_id: vec![id_byte; 16],
                process_nonce: vec![id_byte.wrapping_add(10); 16],
                scope: scope_msg(),
                export_slots,
                ..Default::default()
            };
            (req, tx)
        };
        let (req1, tx1) = open_peer(1, 4);
        let sid = core
            .open(
                OpenPeer {
                    unix: true,
                    pid: std::process::id(),
                    uid: core.euid,
                    gid: core.egid,
                    pidfd: None,
                },
                req1,
                tx1,
            )
            .unwrap();
        let (req2, tx2) = open_peer(2, 4);
        let _peer_sid = core
            .open(
                OpenPeer {
                    unix: true,
                    pid: std::process::id(),
                    uid: core.euid,
                    gid: core.egid,
                    pidfd: None,
                },
                req2,
                tx2,
            )
            .unwrap();

        let scope = core.sessions[&sid].scope;
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;
        let peer_src = SourceId::Instance([2; 16]);
        let shared_bucket = [7u8; 16];

        // 1. Valid 2-hop peer DRAM chain + Manager DRAM chain.
        let p_root = Key {
            consumed_tokens: 128,
            digest: [10; 16],
        };
        let p_tip = Key {
            consumed_tokens: 256,
            digest: [11; 16],
        };
        index.upsert(
            peer_src,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: p_root,
                parent: None,
                bucket: shared_bucket,
                tail_pages: 2,
                row: true,
                tier: Tier::Dram,
                bytes: 3 * 4096,
            },
        );
        index.upsert(
            peer_src,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: p_tip,
                parent: Some(p_root),
                bucket: shared_bucket,
                tail_pages: 2,
                row: true,
                tier: Tier::Dram,
                bytes: 3 * 4096,
            },
        );
        // 2. Codec-incompatible packed entry (peer has no packed support -> increments counter).
        let bad_key = Key {
            consumed_tokens: 384,
            digest: [12; 16],
        };
        index.upsert(
            peer_src,
            Entry {
                packed: true,
                required_profiles: vec![vec![0xAA; 32]],
                key: bad_key,
                parent: Some(p_tip),
                bucket: shared_bucket,
                tail_pages: 2,
                row: true,
                tier: Tier::Dram,
                bytes: 3 * 4096,
            },
        );
        // 3. Out-of-range entry (>= before_tokens) should be pruned before chain walk.
        let too_long = Key {
            consumed_tokens: 1024,
            digest: [13; 16],
        };
        index.upsert(
            peer_src,
            Entry {
                packed: true,
                required_profiles: vec![vec![0xBB; 32]],
                key: too_long,
                parent: None,
                bucket: shared_bucket,
                tail_pages: 16,
                row: true,
                tier: Tier::Dram,
                bytes: 17 * 4096,
            },
        );

        // Two boundaries with the SAME bucket digest exercise the duplicate-digest `seen` path.
        let (status, candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![
                    v2::PrefixKey {
                        consumed_tokens: 64,
                        digest: shared_bucket.to_vec(),
                    },
                    v2::PrefixKey {
                        consumed_tokens: 128,
                        digest: shared_bucket.to_vec(),
                    },
                ],
                resident_tokens: 64,
                before_tokens: 512,
                ..Default::default()
            },
        );
        assert_eq!(status, v2::LookupStatus::LookupOk);
        // Deduplicated: p_tip (256) then p_root (128); bad_key counted once as incompatible; too_long pruned.
        assert_eq!(candidates.len(), 2);
        assert_eq!(candidates[0].key, Some(key_to(p_tip)));
        assert_eq!(candidates[1].key, Some(key_to(p_root)));
        assert_eq!(
            core.counters
                .get(&("codec_incompatible_total", "action=\"lookup\"".into()))
                .copied(),
            Some(1),
            "duplicate-digest boundaries must not double-count codec_incompatible_total"
        );

        // 2. Move `p_tip` to a fresh bucket digest and verify distinct-digest lookup
        // hits the fast path without duplicating `(source, key, tier)`.
        let moved_bucket = [9u8; 16];
        let index = &mut core.scopes.get_mut(&scope).unwrap().index;
        index.upsert(
            peer_src,
            Entry {
                packed: false,
                required_profiles: Default::default(),
                key: p_tip,
                parent: Some(p_root),
                tier: Tier::Dram,
                bucket: moved_bucket,
                tail_pages: 2,
                row: true,
                bytes: 3 * 4096,
            },
        );
        let (status_moved, moved_candidates) = core.answer_lookup(
            sid,
            v2::LookupRequest {
                boundaries: vec![
                    v2::PrefixKey {
                        consumed_tokens: 128,
                        digest: shared_bucket.to_vec(),
                    },
                    v2::PrefixKey {
                        consumed_tokens: 256,
                        digest: moved_bucket.to_vec(),
                    },
                ],
                resident_tokens: 64,
                before_tokens: 512,
                ..Default::default()
            },
        );
        assert_eq!(status_moved, v2::LookupStatus::LookupOk);
        assert_eq!(
            moved_candidates.len(),
            2,
            "moved entry must appear once under its new bucket and be absent from its old bucket"
        );
        assert_eq!(moved_candidates[0].key, Some(key_to(p_tip)));
        assert_eq!(moved_candidates[1].key, Some(key_to(p_root)));
    }

    #[test]
    #[ignore = "A/B microbenchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_scope_index_and_lookup_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        let (mut core, _handle, _events) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(1 << 20).unwrap(),
            None,
        );
        let scope_msg = || {
            Some(v2::Scope {
                model_identity: vec![1; 32],
                layout_fingerprint: vec![2; 16],
                geometry: Some(v2::Geometry {
                    page_tokens: 64,
                    ranks: vec![v2::RankPlanes {
                        plane_bytes: vec![4096],
                        row_bytes: 4096,
                    }],
                    page_record_bytes: 4096,
                    row_record_bytes: 4096,
                }),
            })
        };
        let mut sids = Vec::new();
        for peer_i in 1..=5u8 {
            let (tx, _rx) = mpsc::channel(64);
            let sid = core
                .open(
                    OpenPeer {
                        unix: true,
                        pid: std::process::id(),
                        uid: core.euid,
                        gid: core.egid,
                        pidfd: None,
                    },
                    v2::OpenSession {
                        manager_incarnation: core.incarnation,
                        instance_id: vec![peer_i; 16],
                        process_nonce: vec![peer_i + 20; 16],
                        scope: scope_msg(),
                        export_slots: 64,
                        ..Default::default()
                    },
                    tx,
                )
                .unwrap();
            sids.push(sid);
        }
        let req_sid = sids[0];
        let scope = core.sessions[&req_sid].scope;

        // 1. Measure ScopeIndex upsert/update/remove churn (16k entries across 5 sources).
        let sources = [
            SourceId::Manager,
            SourceId::Instance([2; 16]),
            SourceId::Instance([3; 16]),
            SourceId::Instance([4; 16]),
            SourceId::Instance([5; 16]),
        ];
        let mut churn_entries = Vec::with_capacity(4096);
        for i in 0..4096u32 {
            let chain = i / 8;
            let hop = i % 8;
            let tokens = u64::from(hop + 1) * 128;
            let mut digest = [0u8; 16];
            digest[0..4].copy_from_slice(&chain.to_le_bytes());
            digest[4..8].copy_from_slice(&hop.to_le_bytes());
            let parent = (hop > 0).then(|| {
                let mut pd = [0u8; 16];
                pd[0..4].copy_from_slice(&chain.to_le_bytes());
                pd[4..8].copy_from_slice(&(hop - 1).to_le_bytes());
                Key {
                    consumed_tokens: u64::from(hop) * 128,
                    digest: pd,
                }
            });
            // First 64 chains share 8 hot buckets (high fanout); remainder live in unique buckets.
            let mut bucket = [0u8; 16];
            if chain < 64 {
                bucket[0] = (hop as u8) + 1;
            } else {
                bucket[0..4].copy_from_slice(&chain.to_le_bytes());
                bucket[4] = hop as u8;
            }
            churn_entries.push((
                sources[(chain as usize) % sources.len()],
                Entry {
                    packed: false,
                    required_profiles: Default::default(),
                    key: Key {
                        consumed_tokens: tokens,
                        digest,
                    },
                    parent,
                    bucket,
                    tail_pages: 2,
                    row: true,
                    tier: Tier::Dram,
                    bytes: 3 * 4096,
                },
            ));
        }

        let t_up = Instant::now();
        let mut idx_chk = 0u64;
        for _ in 0..8 {
            let index = &mut core.scopes.get_mut(&scope).unwrap().index;
            for (src, e) in &churn_entries {
                index.upsert(*src, e.clone());
            }
            // Same-bucket metadata refresh pass.
            for (src, e) in &churn_entries {
                index.upsert(*src, e.clone());
            }
            idx_chk = idx_chk.wrapping_add(index.len() as u64);
        }
        let upsert_us = t_up.elapsed().as_secs_f64() * 1e6 / 8.0;

        // 2. Measure walk_chain (depth 8) across populated index.
        let tip_samples: Vec<(SourceId, Entry)> = churn_entries
            .iter()
            .filter(|(_, e)| e.key.consumed_tokens == 1024)
            .cloned()
            .collect();
        let t_walk = Instant::now();
        let mut walk_chk = 0u64;
        {
            let index = &core.scopes[&scope].index;
            for _ in 0..40 {
                for (src, tip) in &tip_samples {
                    if let Some(w) = super::super::index::walk_chain(
                        black_box(index),
                        *src,
                        black_box(tip),
                        64,
                        0,
                        32,
                    ) {
                        walk_chk = walk_chk.wrapping_add(w.pages + w.nodes.len() as u64);
                    }
                }
            }
        }
        let walk_ns = t_walk.elapsed().as_nanos() as f64 / (40 * tip_samples.len()) as f64;

        // 3. Measure answer_lookup over 8 hot shared buckets (64 candidates/bucket -> truncated to 8).
        let lookup_reqs: Vec<v2::LookupRequest> = (0..16u64)
            .map(|r| v2::LookupRequest {
                lookup_id: r + 1,
                boundaries: (1..=8u8)
                    .map(|b| {
                        let mut d = [0u8; 16];
                        d[0] = b;
                        v2::PrefixKey {
                            consumed_tokens: u64::from(b) * 128,
                            digest: d.to_vec(),
                        }
                    })
                    .collect(),
                resident_tokens: (r % 4) * 128,
                before_tokens: 1025,
                ..Default::default()
            })
            .collect();

        let t_lk = Instant::now();
        let mut lk_chk = 0u64;
        for _ in 0..50 {
            for req in &lookup_reqs {
                let (status, cands) = core.answer_lookup(req_sid, black_box(req.clone()));
                lk_chk = lk_chk.wrapping_add(status as u64);
                for c in &cands {
                    lk_chk = lk_chk
                        .wrapping_add(c.pages)
                        .wrapping_add(c.nodes.len() as u64)
                        .wrapping_add(c.level as u64);
                }
            }
        }
        let lookup_us = t_lk.elapsed().as_secs_f64() * 1e6 / (50 * lookup_reqs.len()) as f64;
        let checksum = idx_chk ^ walk_chk.rotate_left(17) ^ lk_chk.rotate_left(33);
        println!(
            "BENCH_SELENE_MANAGER checksum={checksum} upsert_churn_4k={upsert_us:.2}us walk_depth8={walk_ns:.2}ns answer_lookup_hot8={lookup_us:.2}us"
        );
    }
}
