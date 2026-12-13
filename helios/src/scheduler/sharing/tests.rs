/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::super::tests::{scheduler, spec};
use super::*;
use crate::cache::{Publication, StateSnapshot};

fn history(blocks: u32) -> PrefixHistory {
    let mut history = PrefixHistory::new([9; 32]);
    history
        .append(&(0..blocks * 64).collect::<Vec<_>>(), &[])
        .unwrap();
    history
}

fn tail(publication: &PublishedCheckpoint) -> &[PageId] {
    &publication.chain_pages[publication.chain_pages.len() - publication.tail_pages..]
}

/// Publishes a checkpoint ending at `end` tokens with the given tail pages.
fn publish(
    s: &mut RequestScheduler,
    history: &PrefixHistory,
    parent: Option<CheckpointId>,
    end: u64,
    pages: &[u32],
    ready_after: u64,
) -> CheckpointId {
    let snapshot = s.reserve_snapshot(0).unwrap();
    for page in pages {
        assert!(s.free_pages.remove(&PageId(*page)));
    }
    s.cache
        .publish(
            history,
            &Publication {
                parent,
                consumed_tokens: end,
                tail_pages: pages.iter().copied().map(PageId).collect(),
                snapshot: StateSnapshot {
                    id: snapshot,
                    consumed_tokens: end,
                },
                ready_after: Fence(ready_after),
            },
        )
        .unwrap()
        .id()
}

#[test]
fn publication_keeps_the_nearest_256_offered_ancestors() {
    let mut scheduler = scheduler(1, 8, 260);
    scheduler.enable_publications();
    let history = history(5);
    let mut parent = None;
    for end in 1..=260 {
        let tail: Vec<_> = ((end - 1) as u32 / 64..end as u32 / 64).collect();
        let id = publish(&mut scheduler, &history, parent, end, &tail, 0);
        scheduler.record_publication(id);
        parent = Some(id);
    }
    let publication = scheduler.publication(parent.unwrap()).unwrap();
    let nearest: Vec<_> = (4..260).rev().map(|n| history.key_at(n).unwrap()).collect();
    assert_eq!(publication.ancestors, nearest);
    assert_eq!(publication.parent(), nearest.first().copied());
}

#[test]
fn offered_ancestors_skip_keys_at_or_above_the_child() {
    let mut scheduler = scheduler(1, 8, 4);
    scheduler.enable_publications();
    let history = history(1);
    let root = publish(&mut scheduler, &history, None, 10, &[], 0);
    let middle = publish(&mut scheduler, &history, Some(root), 20, &[], 0);
    let tip = publish(&mut scheduler, &history, Some(middle), 30, &[], 0);
    for id in [root, middle, tip] {
        scheduler.record_publication(id);
    }
    assert_eq!(
        scheduler.offered_ancestors(Some(tip), 20).unwrap(),
        [history.key_at(10).unwrap()]
    );
}

#[test]
fn cached_rows_beyond_eight_per_request_yield_backing_to_admission() {
    let mut s = scheduler(1, 64, 64);
    let aliases: Vec<_> = (0..64).map(|i| 63 - i..64 - i).collect();
    s.share_snapshot_pages(&aliases).unwrap();
    let h = history(1);
    for end in 1..=48 {
        publish(&mut s, &h, None, end, &[], 0);
    }
    assert_eq!(s.stats().snapshot_backing_pages, 48);
    assert_eq!(s.free_page_count(), 16);
    let mut request = spec(1984, 1);
    request.prompt.fill(999);
    let handle = s.admit(request).unwrap();
    assert_eq!(s.request(handle).unwrap().reused_prompt_tokens(), 0);
    assert_eq!(s.request(handle).unwrap().reserved_pages.len(), 32);
    assert_eq!(s.stats().snapshot_backing_pages, 32);
    assert_eq!(s.stats().snapshot_evictions, 16);
    s.cancel(handle).unwrap();
    assert_eq!(s.free_page_count(), 32);
}

#[test]
fn compaction_and_leaf_eviction_are_reported_with_the_heir() {
    let mut s = scheduler(2, 16, 4);
    s.enable_publications();
    s.enable_evictions();
    let h = history(3);
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    let b = publish(&mut s, &h, Some(a), 128, &[1], 0);
    let c = publish(&mut s, &h, Some(b), 192, &[2], 0);
    for id in [a, b, c] {
        s.record_publication(id);
    }
    let keys: Vec<_> = [a, b, c]
        .into_iter()
        .map(|id| s.cache.checkpoint(id).unwrap().prefix())
        .collect();
    s.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    let heir = s.publication(b).unwrap();
    assert_eq!(heir.chain_pages, [PageId(0), PageId(1)]);
    assert_eq!(heir.parent(), None);
    assert_eq!(heir.tail_pages, 2);
    assert_eq!(
        s.take_evictions(),
        [EvictedCheckpoint {
            key: keys[0],
            heir: Some(heir),
        }]
    );
    assert!(s.take_evictions().is_empty());
    for _ in 0..2 {
        s.evict(EvictionTarget {
            pages: 0,
            snapshots: 1,
        });
    }
    let notices = s.take_evictions();
    assert_eq!(notices.len(), 2);
    assert_eq!(notices[0].key, keys[1]);
    assert_eq!(notices[0].heir.as_ref().unwrap().key, keys[2]);
    assert_eq!(notices[1].key, keys[2]);
    assert_eq!(notices[1].heir, None);
}

#[test]
fn deferred_heirs_are_not_announced_and_offered_descendants_skip_them() {
    let mut s = scheduler(2, 16, 4);
    s.enable_publications();
    s.enable_evictions();
    let h = history(4);
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    let b = publish(&mut s, &h, Some(a), 128, &[1], 0);
    let c = publish(&mut s, &h, Some(b), 192, &[2], 0);
    let d = publish(&mut s, &h, Some(c), 256, &[3], 0);
    s.record_publication(a);
    s.record_publication(d);
    let offered = s.take_publications();
    assert_eq!(offered[1].parent(), Some(h.key_at(64).unwrap()));
    assert_eq!(tail(&offered[1]), &[PageId(1), PageId(2), PageId(3)]);
    s.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    assert!(s.cache.checkpoint(a).is_err());
    let heir = s.publication(d).unwrap();
    assert_eq!(heir.parent(), None);
    assert_eq!(tail(&heir), &[PageId(0), PageId(1), PageId(2), PageId(3)]);
    assert_eq!(
        s.take_evictions(),
        [EvictedCheckpoint {
            key: offered[0].key,
            heir: Some(heir),
        }]
    );
    s.evict(EvictionTarget {
        pages: 16,
        snapshots: 4,
    });
    assert!(s.offered_publications.is_empty());
}

#[test]
fn a_deferred_branch_point_is_offered_as_the_heir() {
    let mut s = scheduler(2, 16, 4);
    s.enable_publications();
    s.enable_evictions();
    let h = history(3);
    let mut other = PrefixHistory::new([9; 32]);
    other
        .append(&(0..128).chain(500..564).collect::<Vec<_>>(), &[])
        .unwrap();
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    let b = publish(&mut s, &h, Some(a), 128, &[1], 0);
    let c = publish(&mut s, &h, Some(b), 192, &[2], 0);
    let d = publish(&mut s, &other, Some(b), 192, &[3], 0);
    for id in [a, c, d] {
        s.record_publication(id);
    }
    let offered = s.take_publications();
    assert!(
        offered[1..]
            .iter()
            .all(|node| node.parent() == Some(offered[0].key))
    );
    s.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    let heir = s.publication(b).unwrap();
    assert_eq!(heir.parent(), None);
    assert_eq!(tail(&heir), &[PageId(0), PageId(1)]);
    let refreshed = s.take_publications();
    assert_eq!(refreshed[0], heir);
    assert_eq!(
        refreshed[1..]
            .iter()
            .map(|node| node.id)
            .collect::<Vec<_>>(),
        [c, d]
    );
    assert_eq!(
        s.take_evictions(),
        [EvictedCheckpoint {
            key: offered[0].key,
            heir: Some(heir.clone()),
        }]
    );
    for child in &refreshed[1..] {
        assert_eq!(child.parent(), Some(heir.key));
        assert_eq!(child.tail_pages, 1);
    }
}

#[test]
fn an_heir_evicted_by_the_same_call_is_not_named() {
    let mut s = scheduler(2, 16, 4);
    s.enable_evictions();
    let h = history(2);
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    publish(&mut s, &h, Some(a), 128, &[1], 0);
    s.evict(EvictionTarget {
        pages: 0,
        snapshots: 2,
    });
    let notices = s.take_evictions();
    assert_eq!(
        notices
            .iter()
            .map(|n| n.key.consumed_tokens)
            .collect::<Vec<_>>(),
        [64, 128]
    );
    assert!(notices.iter().all(|n| n.heir.is_none()));
}

#[test]
fn an_unready_heir_is_not_announced_and_untracked_evictions_are_silent() {
    let h = history(2);
    let mut s = scheduler(2, 16, 4);
    s.enable_evictions();
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    let b = publish(&mut s, &h, Some(a), 128, &[1], 9);
    s.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    let notices = s.take_evictions();
    assert_eq!(notices[0].key, h.key_at(64).unwrap());
    assert_eq!(notices[0].heir, None);
    assert!(s.cache.checkpoint(b).is_ok());

    let mut quiet = scheduler(2, 16, 4);
    let a = publish(&mut quiet, &h, None, 64, &[0], 0);
    assert!(quiet.cache.checkpoint(a).is_ok());
    quiet.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert!(quiet.take_evictions().is_empty());
}

#[test]
fn queued_evictions_are_bounded_and_drop_the_oldest() {
    let mut s = scheduler(2, 16, 2);
    s.enable_evictions();
    let mut keys = Vec::new();
    for n in 0..6 {
        let mut h = PrefixHistory::new([9; 32]);
        h.append(&vec![n; 64], &[]).unwrap();
        let a = publish(&mut s, &h, None, 64, &[0], 0);
        keys.push(s.cache.checkpoint(a).unwrap().prefix());
        s.evict(EvictionTarget {
            pages: 0,
            snapshots: 1,
        });
        let update = s.cache.advance_completed(Fence(0)).unwrap();
        s.apply_completion(update);
    }
    let kept: Vec<_> = s.take_evictions().iter().map(|e| e.key).collect();
    assert_eq!(kept, keys[2..]);
    assert!(s.take_evictions_lost());
    assert!(!s.take_evictions_lost());
}

#[test]
fn lookups_by_key_only_return_ready_content() {
    let mut s = scheduler(2, 16, 4);
    let h = history(2);
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    let pending = publish(&mut s, &h, Some(a), 128, &[1], 9);
    let key = s.cache.checkpoint(a).unwrap().prefix();
    let pending_key = s.cache.checkpoint(pending).unwrap().prefix();
    assert_eq!(s.checkpoint_by_key(&key), Ok(a));
    assert_eq!(
        s.checkpoint_by_key(&pending_key),
        Err(ExportRefusal::NotFound)
    );
}

#[test]
fn the_export_chain_is_trimmed_to_the_physical_start() {
    let mut s = scheduler(2, 16, 4);
    let h = history(4);
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    let b = publish(&mut s, &h, Some(a), 192, &[1, 2], 0);
    let c = publish(&mut s, &h, Some(b), 256, &[3], 0);
    let keys: Vec<_> = [a, b, c]
        .into_iter()
        .map(|id| s.cache.checkpoint(id).unwrap().prefix())
        .collect();
    let shape = |chain: &ExportChain| {
        (
            chain.nodes.iter().map(|n| n.key).collect::<Vec<_>>(),
            chain.skip_pages,
        )
    };
    let all = s.export_chain(c, 0, true).unwrap();
    assert_eq!(shape(&all), (keys.clone(), 0));
    assert_eq!(all.nodes[1].key, keys[1]);
    assert_eq!(all.nodes[1].pages, [PageId(1), PageId(2)]);
    let slot = s.snapshot_slot(s.cache.checkpoint(c).unwrap().snapshot());
    assert_eq!(all.row, Some(slot));
    // Page 2 starts in the middle of b's record, and the row is optional.
    let middle = s.export_chain(c, 130, false).unwrap();
    assert_eq!(shape(&middle), (keys[1..].to_vec(), 1));
    assert_eq!(middle.row, None);
    assert_eq!(
        shape(&s.export_chain(c, 192, true).unwrap()),
        (keys[2..].to_vec(), 0)
    );
    // Starting at the endpoint leaves only its row, which must then be wanted.
    let row_only = s.export_chain(c, 256, true).unwrap();
    assert_eq!((row_only.nodes.len(), row_only.skip_pages), (1, 1));
    assert!(s.export_chain(c, 256, false).is_none());
    assert!(s.export_chain(c, 320, true).is_none());
}

#[test]
fn a_checkpoint_that_holds_no_page_is_left_out_of_the_export_chain() {
    let mut s = scheduler(2, 16, 4);
    let h = history(4);
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    // Ends in the page `a` ended in, so it holds none.
    let mut inside = PrefixHistory::new([9; 32]);
    inside.append(&(0..70).collect::<Vec<_>>(), &[]).unwrap();
    let hollow = publish(&mut s, &inside, Some(a), 70, &[], 0);
    let c = publish(&mut s, &h, Some(hollow), 192, &[1, 2], 0);
    let chain = s.export_chain(c, 0, true).unwrap();
    assert_eq!(
        chain.nodes.iter().map(|n| n.key).collect::<Vec<_>>(),
        [h.key_at(64).unwrap(), h.key_at(192).unwrap()]
    );
    // The endpoint is kept even with no page of its own: its row is the claim.
    let row_only = s.export_chain(hollow, 64, true).unwrap();
    assert_eq!(row_only.nodes.len(), 1);
    assert_eq!(row_only.nodes[0].key, inside.key_at(70).unwrap());
}

/// Builds the scarce-page tree used by the headroom tests: a chain `a` -> `b`
/// and a sibling `c` of `b`, on a 6-page server with the rest of the pages free.
fn branched() -> (RequestScheduler, [CheckpointId; 3]) {
    let mut s = scheduler(2, 6, 4);
    let mut long = PrefixHistory::new([9; 32]);
    long.append(&(0..192).collect::<Vec<_>>(), &[]).unwrap();
    let mut other = PrefixHistory::new([9; 32]);
    other
        .append(&(0..64).chain(500..628).collect::<Vec<_>>(), &[])
        .unwrap();
    let a = publish(&mut s, &long, None, 64, &[0], 0);
    let b = publish(&mut s, &long, Some(a), 128, &[1], 0);
    let c = publish(&mut s, &other, Some(a), 128, &[2], 0);
    (s, [a, b, c])
}

fn next(pages: usize) -> NextAdmission {
    // A non-growable request reserves ceil((prompt + new) / 64) pages.
    NextAdmission {
        prompt_tokens: pages * 64 - 1,
        max_new_tokens: 1,
        growable: false,
    }
}

/// The oracle: really pin, then ask admission's own `ensure_resources`.
fn admission_agrees(build: impl Fn() -> (RequestScheduler, CheckpointId), pages: usize) {
    let (s, id) = build();
    let predicted = s.export_fits(id, Some(next(pages)));
    let (mut s, id) = build();
    s.cache.pin(id).unwrap();
    let actual = s.ensure_resources(pages, 1).is_ok();
    assert_eq!(predicted, actual, "{pages} pages");
}

#[test]
fn headroom_counts_siblings_that_stay_reclaimable_and_agrees_with_admission() {
    // Three pages are free; the sibling's page is reclaimable, the chain's are not.
    let build = || {
        let (s, [_, b, _]) = branched();
        (s, b)
    };
    let (s, b) = build();
    assert!(s.export_fits(b, Some(next(4))));
    assert!(!s.export_fits(b, Some(next(5))));
    assert!(s.export_fits(b, None));
    for pages in 1..=6 {
        admission_agrees(build, pages);
    }
}

#[test]
fn headroom_gives_back_compactable_snapshots_but_not_pinned_ones() {
    // The fourth snapshot id is taken too, so a restore ticket needs a reclaimed one.
    let build = |pin_sibling: bool| {
        move || {
            let (mut s, [_, b, c]) = branched();
            s.reserve_snapshot(0).unwrap();
            if pin_sibling {
                s.cache.pin(c).unwrap();
            }
            (s, b)
        }
    };
    let (s, b) = build(false)();
    assert_eq!(s.free_snapshot_count(), 0);
    // The sibling leaf is reclaimed, which lets the root compact.
    assert!(s.export_fits(b, Some(next(1))));
    admission_agrees(build(false), 1);
    // A running request on the sibling protects it and the root: no snapshot is left.
    let (s, b) = build(true)();
    assert!(!s.export_fits(b, Some(next(1))));
    assert!(s.export_fits(b, None));
    admission_agrees(build(true), 1);
}

#[test]
fn headroom_honours_snapshot_aliases_and_agrees_with_admission() {
    // Snapshot 0 and 1 overlap on pages 10..12, so releasing 0 frees only 8..10.
    let build = || {
        let mut s = scheduler(2, 16, 2);
        s.share_snapshot_pages(&[8..12, 10..14]).unwrap();
        let h = history(2);
        let a = publish(&mut s, &h, None, 64, &[0], 0);
        let b = publish(&mut s, &h, Some(a), 128, &[1], 0);
        (s, b)
    };
    let (s, b) = build();
    assert_eq!(s.free_page_count(), 8);
    for pages in 6..=10 {
        admission_agrees(build, pages);
    }
    assert!(s.export_fits(b, Some(next(8))));
    assert!(!s.export_fits(b, Some(next(9))));
}

#[test]
fn headroom_reserves_the_next_decode_step_of_running_requests() {
    let build = |free: usize| {
        let mut s = scheduler(2, 8, 4);
        let mut spec = spec(60, 400);
        spec.growable_output = true;
        let handle = s.admit(spec).unwrap();
        let request = s.request_mut(handle).unwrap();
        request.phase = RequestPhase::Decode;
        request.scheduled_consumed = 127;
        let h = history(1);
        let a = publish(&mut s, &h, None, 64, &[7], 0);
        // The request reserved two pages; one more is needed for its next rounds.
        let spare: Vec<_> = s.free_pages.iter().collect();
        for page in spare.into_iter().skip(free) {
            s.free_pages.remove(&page);
        }
        (s, a)
    };
    let (s, a) = build(1);
    assert!(s.export_fits(a, None));
    let (s, a) = build(0);
    assert!(!s.export_fits(a, None));
}

#[test]
fn a_key_republished_under_a_new_checkpoint_id_can_be_pinned() {
    let mut s = scheduler(2, 16, 4);
    let h = history(1);
    let old = publish(&mut s, &h, None, 64, &[0], 0);
    let key = s.cache.checkpoint(old).unwrap().prefix();
    s.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    let update = s.cache.advance_completed(Fence(0)).unwrap();
    s.apply_completion(update);
    let current = publish(&mut s, &h, None, 64, &[0], 0);
    assert_ne!(old, current);
    assert_eq!(s.checkpoint_by_key(&key), Ok(current));
    s.pin_checkpoint(current).unwrap();
    assert!(s.export_chain(current, 0, true).is_some());
    s.unpin_checkpoint(current).unwrap();
}

#[test]
fn export_headroom_protects_anchor_guard_rows_and_their_alias_pages() {
    let mut s = scheduler(2, 16, 3);
    s.share_snapshot_pages(&[8..12, 10..14, 0..0]).unwrap();
    let h = history(1);
    let checkpoint = publish(&mut s, &h, None, 64, &[0], 0);
    let mut request = spec(64, 1);
    request.prompt.fill(999);
    let handle = s.admit(request).unwrap();
    assert!(s.export_fits(checkpoint, Some(next(8))));
    let guard = s.reserve_snapshot(0).unwrap();
    s.request_mut(handle).unwrap().anchor_guard = Some(guard);
    assert!(!s.export_fits(checkpoint, Some(next(8))));
    assert!(s.export_fits(checkpoint, Some(next(7))));
    assert_eq!(s.request(handle).unwrap().anchor_guard, Some(guard));
    assert!(!s.free_snapshots.contains(&guard));
}

#[test]
fn compaction_into_unready_or_deferred_heir_preserves_lineage_for_later_publications() {
    // (a) Unready child C absorbs offered B while keeping `heir: None` on the
    // eviction notice; once C becomes ready, `compacted_ancestors(c)` reports B.
    let h = history(4);
    let mut s = scheduler(2, 16, 4);
    s.enable_publications();
    s.enable_evictions();
    let a = publish(&mut s, &h, None, 64, &[0], 0);
    let b = publish(&mut s, &h, Some(a), 128, &[1], 0);
    s.record_publication(a);
    s.record_publication(b);
    let _ = s.take_publications();
    let c = publish(&mut s, &h, Some(b), 192, &[2], 9);
    s.cache.pin(a).unwrap();
    s.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    let notices = s.take_evictions();
    assert_eq!(notices.len(), 1);
    assert_eq!(notices[0].key, h.key_at(128).unwrap());
    assert_eq!(notices[0].heir, None);
    assert_eq!(s.compacted_ancestors(c), [h.key_at(128).unwrap()]);
    let update = s.cache.advance_completed(Fence(9)).unwrap();
    s.apply_completion(update);
    let pub_c = s.publication(c).unwrap();
    assert_eq!(pub_c.ancestors, [h.key_at(64).unwrap()]);
    assert_eq!(s.compacted_ancestors(c), [h.key_at(128).unwrap()]);

    // (b) Deferred ready child C absorbs offered B (no offered descendant yet),
    // and later offered grandchild D inherits B's compaction lineage through C.
    let mut s2 = scheduler(2, 16, 4);
    s2.enable_publications();
    s2.enable_evictions();
    let a2 = publish(&mut s2, &h, None, 64, &[0], 0);
    let b2 = publish(&mut s2, &h, Some(a2), 128, &[1], 0);
    let c2 = publish(&mut s2, &h, Some(b2), 192, &[2], 0);
    s2.record_publication(a2);
    s2.record_publication(b2);
    let _ = s2.take_publications();
    s2.cache.pin(a2).unwrap();
    s2.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    let notices2 = s2.take_evictions();
    assert_eq!(notices2.len(), 1);
    assert_eq!(notices2[0].key, h.key_at(128).unwrap());
    assert_eq!(notices2[0].heir, None);

    let d2 = publish(&mut s2, &h, Some(c2), 256, &[3], 0);
    s2.record_publication(d2);
    let pub_d2 = s2.publication(d2).unwrap();
    assert_eq!(pub_d2.ancestors, [h.key_at(64).unwrap()]);
    assert_eq!(s2.compacted_ancestors(d2), [h.key_at(128).unwrap()]);
}

#[test]
fn export_fits_fast_paths_cover_some_next_on_dedicated_and_aliased_pools() {
    let h = history(2);

    // 1. Dedicated pool: `export_fits(cp, Some(next))` takes the O(1) fast path without
    //    allocating `ProjectionScratch` when free pages and free snapshots already suffice.
    let mut dedicated = scheduler(2, 16, 4);
    let cp = publish(&mut dedicated, &h, None, 128, &[0, 1], 0);
    EXPORT_FITS_FAST_PATH_HITS.set(0);
    assert!(dedicated.export_fits(cp, Some(next(4))));
    assert!(!dedicated.export_fits(CheckpointId::new(999), Some(next(4))));
    assert_eq!(EXPORT_FITS_FAST_PATH_HITS.get(), 2);
    assert_eq!(dedicated.projection_scratch_available_capacity(), 0);

    // Under tight dedicated KV (`free_pages = 11`, asking for `14` pages -> requires
    // reclaiming another unpinned checkpoint, or failing if pinned):
    let mut h2 = PrefixHistory::new([9; 32]);
    h2.append(&(500..692).collect::<Vec<_>>(), &[]).unwrap();
    let other = publish(&mut dedicated, &h2, None, 192, &[2, 3, 4], 0);
    assert_eq!(dedicated.free_page_count(), 11);
    // Asking for 14 pages fits because `other` (3 pages) is reclaimable.
    assert!(dedicated.export_fits(cp, Some(next(14))));
    // Asking for 15 pages fails because pinning `cp` protects its 2 pages (`11 + 3 = 14 < 15`).
    assert!(!dedicated.export_fits(cp, Some(next(15))));
    // Pinning `other` leaves only 11 free pages -> 12 no longer fits.
    dedicated.cache.pin(other).unwrap();
    assert!(!dedicated.export_fits(cp, Some(next(12))));
    assert!(dedicated.export_fits(cp, Some(next(11))));
    dedicated.cache.unpin(other).unwrap();

    // 2. VMM-aliased pool: `export_fits(cp, Some(next))` takes the zero-scratch fast path
    //    when an existing free snapshot fits with current `free_pages`.
    let mut aliased = scheduler(2, 16, 3);
    aliased.share_snapshot_pages(&[0..4, 4..8, 8..12]).unwrap();
    let aliased_cp = publish(&mut aliased, &h, None, 64, &[12], 0);
    // Snapshot 0 owns 0..4, page 12 is tail -> 11 free pages; snap 1 (4..8) costs 4 free pages.
    EXPORT_FITS_FAST_PATH_HITS.set(0);
    assert!(aliased.export_fits(aliased_cp, Some(next(7))));
    assert_eq!(EXPORT_FITS_FAST_PATH_HITS.get(), 1);
    assert_eq!(aliased.projection_scratch_available_capacity(), 0);
    // Asking for 8 pages exceeds `11 - 4 = 7` immediately free budget; since `aliased_cp` is
    // being pinned, its 0..4 backing is not reclaimable either -> false.
    assert!(!aliased.export_fits(aliased_cp, Some(next(8))));
}

#[test]
fn export_fits_dedicated_dedups_retirements_and_reuses_projection_scratch() {
    // 1. Release-safe retirement deduplication on dedicated pools: duplicate retiring
    //    pages, retiring pages overlapping `free_pages`, and duplicate retiring snapshot
    //    ids must never inflate `export_fits` supply (in debug OR release builds).
    let h = history(2);
    let mut dedicated = scheduler(2, 16, 2);
    let cp = publish(&mut dedicated, &h, None, 128, &[0, 1], 0);
    // Reserve the only remaining free snapshot (`SnapshotId(1)`) so `free_snapshots` is empty,
    // and drain `free_pages` down to 4 pages (`PageId(2..6)`).
    let snap1 = dedicated.reserve_snapshot(0).unwrap();
    while dedicated.free_page_count() > 4 {
        dedicated.free_pages.pop_last().unwrap();
    }
    let free_sample = PageId(2);
    assert!(dedicated.free_pages.contains_raw(free_sample.0 as usize));
    // Pick a page not in `free_pages` and not owned by `cp` (`0, 1`).
    let unique_retiring_page = PageId(15);
    assert!(
        !dedicated
            .free_pages
            .contains_raw(unique_retiring_page.0 as usize)
    );
    dedicated.retired.push(RetiredRequest {
        image_slot: None,
        // Raw length is 3, but `free_sample` is already free and `unique_retiring_page`
        // appears twice -> only +1 net new page (4 + 1 = 5 total).
        pages: vec![unique_retiring_page, unique_retiring_page, free_sample],
        // Raw Some count is 2, but both slots name `snap1` -> only 1 unique snapshot.
        snapshots: [Some(snap1), Some(snap1), None, None, None],
        slot: 0,
        through: Fence(10),
    });
    assert!(dedicated.export_fits(cp, Some(next(5))));
    assert!(
        !dedicated.export_fits(cp, Some(next(6))),
        "duplicate/overlapping retired pages must not over-admit in dedicated export_fits"
    );
    assert!(dedicated.export_fits(cp, None));
    for demand in 1..=10 {
        let adm = Some(next(demand));
        let pages = dedicated.admission_pages(
            adm.unwrap().prompt_tokens,
            adm.unwrap().max_new_tokens,
            adm.unwrap().growable,
            0,
        );
        let expected = dedicated.cache.reclaimable_if_pinned(cp).is_ok_and(|r| {
            dedicated.projected_fits_after_without_immediate_fast_path(&r, pages, 1)
        });
        assert_eq!(
            dedicated.export_fits(cp, adm),
            expected,
            "dedicated export_fits diverged from deduping projection at demand={demand}"
        );
    }

    // 2. ProjectionScratch reuse on repeated tight-KV calls (dedicated empty-retirement
    //    count path reuses `surviving_children` without touching `available`; VMM-aliased
    //    tight-KV path reuses `surviving_children`, `reclaimable.pages`, and `reclaimable.snapshots`).
    let mut ded_reuse = scheduler(2, 16, 4);
    let cp0 = publish(&mut ded_reuse, &h, None, 128, &[0, 1], 0);
    let mut h2 = PrefixHistory::new([9; 32]);
    h2.append(&(500..692).collect::<Vec<_>>(), &[]).unwrap();
    let _other = publish(&mut ded_reuse, &h2, None, 192, &[2, 3, 4], 0);
    assert!(ded_reuse.export_fits(cp0, Some(next(14))));
    let surviving_cap = ded_reuse
        .projection_scratch
        .borrow()
        .surviving_children
        .capacity();
    assert!(surviving_cap > 0);
    // In debug builds the `debug_assert_eq!` parity cross-check intentionally runs the
    // full projection once; in release builds `available` is never allocated on this path.
    #[cfg(not(debug_assertions))]
    assert_eq!(ded_reuse.projection_scratch_available_capacity(), 0);
    for _ in 0..8 {
        assert!(ded_reuse.export_fits(cp0, Some(next(14))));
        assert!(!ded_reuse.export_fits(cp0, Some(next(15))));
    }
    assert_eq!(
        ded_reuse
            .projection_scratch
            .borrow()
            .surviving_children
            .capacity(),
        surviving_cap
    );
    #[cfg(not(debug_assertions))]
    assert_eq!(ded_reuse.projection_scratch_available_capacity(), 0);

    let mut aliased = scheduler(2, 24, 4);
    aliased
        .share_snapshot_pages(&[0..4, 4..8, 8..12, 12..16])
        .unwrap();
    let a_cp0 = publish(&mut aliased, &h, None, 64, &[16], 0);
    let _a_other = publish(&mut aliased, &h2, None, 128, &[17, 18], 0);
    // Drain free pages so `export_fits` must enter `projected_fits_after_reclaimable_if_pinned`.
    while aliased.free_page_count() > 2 {
        aliased.free_pages.pop_last().unwrap();
    }
    let _ = aliased.export_fits(a_cp0, Some(next(4)));
    let (surv_cap, pages_ptr, pages_cap, snaps_ptr, snaps_cap) = {
        let sc = aliased.projection_scratch.borrow();
        (
            sc.surviving_children.capacity(),
            sc.reclaimable.pages.as_ptr(),
            sc.reclaimable.pages.capacity(),
            sc.reclaimable.snapshots.as_ptr(),
            sc.reclaimable.snapshots.capacity(),
        )
    };
    assert!(surv_cap > 0 && pages_cap > 0 && snaps_cap > 0);
    for _ in 0..8 {
        let _ = aliased.export_fits(a_cp0, Some(next(4)));
    }
    let sc = aliased.projection_scratch.borrow();
    assert_eq!(sc.surviving_children.capacity(), surv_cap);
    assert_eq!(sc.reclaimable.pages.as_ptr(), pages_ptr);
    assert_eq!(sc.reclaimable.pages.capacity(), pages_cap);
    assert_eq!(sc.reclaimable.snapshots.as_ptr(), snaps_ptr);
    assert_eq!(sc.reclaimable.snapshots.capacity(), snaps_cap);
}

#[test]
#[ignore]
fn bench_export_fits_c1024_dedicated_and_vmm_aliased() {
    use std::hint::black_box;
    use std::time::Instant;

    let total_pages = 92_387u32;
    let total_snaps = 2_797u32;
    let cached_chains = 1_200usize; // 2,400 cached checkpoints
    let pinned_chains = 64usize;

    let build_pool = |aliased: bool| -> (RequestScheduler, CheckpointId) {
        let mut s = scheduler(256, total_pages, total_snaps);
        if aliased {
            let aliases: Vec<std::ops::Range<u32>> = (0..total_snaps)
                .map(|i| {
                    let start = i * 33;
                    start..(start + 33).min(total_pages)
                })
                .collect();
            s.share_snapshot_pages(&aliases).unwrap();
        }
        let mut leaves = Vec::with_capacity(cached_chains);
        let mut next_page = if aliased { total_pages - 1 } else { 0 };
        for chain in 0..cached_chains {
            let mut h = PrefixHistory::new([9; 32]);
            let base = (chain as u32) * 256;
            let tokens: Vec<u32> = (0..128).map(|i| base + i).collect();
            h.append(&tokens, &[]).unwrap();
            let p0 = if aliased {
                let p = next_page;
                next_page -= 1;
                p
            } else {
                let p = next_page;
                next_page += 1;
                p
            };
            let anc = publish(&mut s, &h, None, 64, &[p0], 0);
            let p1 = if aliased {
                let p = next_page;
                next_page -= 1;
                p
            } else {
                let p = next_page;
                next_page += 1;
                p
            };
            let leaf = publish(&mut s, &h, Some(anc), 128, &[p1], 0);
            leaves.push(leaf);
        }
        for &leaf in &leaves[..pinned_chains] {
            s.cache.pin(leaf).unwrap();
        }
        let target = *leaves.last().unwrap();
        (s, target)
    };

    println!("| mode | scenario | legacy_ns | export_fits_ns | speedup |");
    println!("|---|---|---:|---:|---:|");

    let run_arm = |mode: &str,
                   label: &str,
                   s: &RequestScheduler,
                   target: CheckpointId,
                   adm: Option<NextAdmission>,
                   expect_fast: bool| {
        let (pages, snaps) = adm.map_or((0, 0), |n| {
            (
                s.admission_pages(n.prompt_tokens, n.max_new_tokens, n.growable, 0),
                1,
            )
        });
        assert_eq!(pages, 32, "{mode}/{label} expected 32 admission pages");
        assert_eq!(
            s.free_fits_immediately(pages, snaps),
            expect_fast,
            "{mode}/{label}"
        );
        let expected = {
            let r = crate::cache::tests::reference_reclaimable_fixpoint(&s.cache, target).unwrap();
            s.projected_fits_after_without_immediate_fast_path(&r, pages, snaps)
        };
        assert_eq!(
            s.export_fits(target, adm),
            expected,
            "{mode}/{label} parity"
        );

        let legacy_iters = 200;
        let t0 = Instant::now();
        for _ in 0..legacy_iters {
            let r = crate::cache::tests::reference_reclaimable_fixpoint(&s.cache, target).unwrap();
            black_box(s.projected_fits_after_without_immediate_fast_path(&r, pages, snaps));
        }
        let legacy_ns = t0.elapsed().as_nanos() as f64 / legacy_iters as f64;

        let new_iters = if expect_fast {
            50_000
        } else if s.snapshot_pages.is_empty() {
            5_000
        } else {
            500
        };
        let t1 = Instant::now();
        for _ in 0..new_iters {
            black_box(s.export_fits(target, adm));
        }
        let fast_ns = t1.elapsed().as_nanos() as f64 / new_iters as f64;
        println!(
            "| {mode} | {label} | {legacy_ns:.1} | {fast_ns:.1} | {:.1}x |",
            legacy_ns / fast_ns.max(0.1),
        );
    };

    // 1. Dedicated comfortable & tight KV (drain free pages to 16 < 32 required by `next(32)`)
    let (mut ded, ded_target) = build_pool(false);
    let adm = Some(next(32));
    run_arm(
        "dedicated (92k pages, 2.4k ckpts)",
        "comfortable",
        &ded,
        ded_target,
        adm,
        true,
    );
    while ded.free_page_count() > 16 {
        ded.free_pages.pop_last().unwrap();
    }
    run_arm(
        "dedicated (92k pages, 2.4k ckpts)",
        "tight_kv (16 free < 32)",
        &ded,
        ded_target,
        adm,
        false,
    );

    // 2. VMM-aliased C1024 (33 pages/snapshot) comfortable & tight KV
    let (mut vmm, vmm_target) = build_pool(true);
    run_arm(
        "VMM-aliased C1024 (33p/snap, 2.4k ckpts)",
        "comfortable",
        &vmm,
        vmm_target,
        adm,
        true,
    );
    while vmm.free_page_count() > 16 {
        vmm.free_pages.pop_last().unwrap();
    }
    run_arm(
        "VMM-aliased C1024 (33p/snap, 2.4k ckpts)",
        "tight_kv (16 free < 32)",
        &vmm,
        vmm_target,
        adm,
        false,
    );
}

#[test]
fn record_evictions_fork_heir_reoffer_matches_verbatim_publication_oracle() {
    fn build_scenario() -> (
        RequestScheduler,
        Vec<(CheckpointId, CheckpointId, CheckpointId)>,
        Vec<CheckpointId>,
        crate::cache::EvictionReport,
    ) {
        let mut s = scheduler(2, 4_096, 128);
        s.enable_publications();
        s.enable_evictions();

        // Build 4 roots, each with an un-offered fork node below it, two branches under each
        // fork (one with an un-offered interior node between the fork and an offered descendant,
        // and one with a deeper offered grandchild), plus one already-queued publication and one
        // retired stale ID in `publications` to exercise `record_publication`'s `retain` path.
        let mut roots = Vec::new();
        let mut forks = Vec::new();
        let mut next_page = 0u32;
        let mut take_pages = |n: u32| -> Vec<u32> {
            let out: Vec<u32> = (next_page..next_page + n).collect();
            next_page += n;
            out
        };
        for session in 0..4u32 {
            let mut h_a = PrefixHistory::new([9; 32]);
            h_a.append(
                &(0..320u32).map(|t| session * 1000 + t).collect::<Vec<_>>(),
                &[],
            )
            .unwrap();
            let mut h_b = PrefixHistory::new([9; 32]);
            let mut b_toks: Vec<u32> = (0..128u32).map(|t| session * 1000 + t).collect();
            b_toks.extend((0..192u32).map(|t| 50_000 + session * 1000 + t));
            h_b.append(&b_toks, &[]).unwrap();

            let p_root = take_pages(1);
            let root = publish(&mut s, &h_a, None, 64, &p_root, 0);
            s.record_publication(root);

            // Fork node is NOT offered yet; retiring `root` promotes `fork` as a fork heir.
            let p_fork = take_pages(1);
            let fork = publish(&mut s, &h_a, Some(root), 128, &p_fork, 0);

            // Branch A: fork -> un-offered mid -> offered leaf -> offered grandchild.
            let p_mid = take_pages(1);
            let mid = publish(&mut s, &h_a, Some(fork), 192, &p_mid, 0);
            let p_a1 = take_pages(1);
            let a1 = publish(&mut s, &h_a, Some(mid), 256, &p_a1, 0);
            s.record_publication(a1);
            let p_a2 = take_pages(1);
            let a2 = publish(&mut s, &h_a, Some(a1), 320, &p_a2, 0);
            s.record_publication(a2);

            // Branch B: fork -> offered leaf -> offered grandchild.
            let p_b1 = take_pages(1);
            let b1 = publish(&mut s, &h_b, Some(fork), 192, &p_b1, 0);
            s.record_publication(b1);
            let p_b2 = take_pages(1);
            let b2 = publish(&mut s, &h_b, Some(b1), 256, &p_b2, 0);
            s.record_publication(b2);

            roots.push((root, a1, b1));
            forks.push(fork);
        }

        // Drain initial publications, then pre-fill `2 * limits.snapshots` non-live stale IDs
        // (including `999_999`) plus one live branch leaf so `record_publication`'s `retain`
        // threshold (`publications.len() >= 2 * limits.snapshots`) actually triggers during
        // `record_evictions` and exercises the `queued_publications` / `retain` invariant.
        let _ = s.take_publications();
        let retain_threshold = 2 * s.limits.snapshots as usize;
        for raw in 0..retain_threshold.saturating_sub(1) {
            s.publications.push(CheckpointId::new(900_000 + raw as u64));
        }
        s.publications.push(CheckpointId::new(999_999));
        s.publications.push(roots[0].1);
        assert!(s.publications.len() >= retain_threshold);

        let mut retired = Vec::new();
        for (idx, &(root, _, _)) in roots.iter().enumerate() {
            let key = s.cache.checkpoint(root).unwrap().prefix();
            retired.push(crate::cache::RetiredResources {
                checkpoint: root,
                key,
                heir: Some(forks[idx]),
                pages: Vec::new(),
                snapshot: SnapshotId(0),
                retire_after: Fence(0),
            });
        }
        let report = crate::cache::EvictionReport {
            retired,
            pages_scheduled: 0,
            snapshots_scheduled: 0,
        };
        (s, roots, forks, report)
    }

    // Independent verbatim pre-#349 oracle using full `publication(child)` calls on a twin
    // scheduler, verified unconditionally in both debug and `--release` builds (not just
    // `debug_assert_eq!`).
    let (mut fast_s, roots, forks, report) = build_scenario();
    let (mut oracle_s, _, _, oracle_report) = build_scenario();

    fast_s.record_evictions(&report);
    {
        let mut retired_heir = std::collections::HashMap::new();
        let mut offered = Vec::with_capacity(oracle_report.retired.len());
        for retired in &oracle_report.retired {
            oracle_s.pending_reoffers.remove(&retired.checkpoint);
            offered.push(oracle_s.offered_publications.remove(&retired.checkpoint));
            if let Some(heir) = retired.heir {
                retired_heir.insert(retired.checkpoint, heir);
            }
        }
        for (retired, was_offered) in oracle_report.retired.iter().zip(offered) {
            let mut inherited = oracle_s
                .compacted_ancestors
                .remove(&retired.checkpoint)
                .unwrap_or_default();
            if was_offered {
                inherited.push(retired.key);
            }
            if !inherited.is_empty()
                && let Some(mut survivor) = retired.heir
            {
                while let Some(&next) = retired_heir.get(&survivor) {
                    survivor = next;
                }
                if oracle_s.cache.checkpoint(survivor).is_ok() {
                    let entry = oracle_s.compacted_ancestors.entry(survivor).or_default();
                    entry.extend(inherited);
                    entry.sort_unstable_by(|a, b| b.consumed_tokens.cmp(&a.consumed_tokens));
                    entry.dedup();
                    if entry.len() > MAX_COMPACTED_ANCESTORS_PER_NODE {
                        entry.truncate(MAX_COMPACTED_ANCESTORS_PER_NODE);
                        if oracle_s.track_evictions {
                            oracle_s.evictions_lost = true;
                        }
                    }
                }
            }
        }
        for retired in &oracle_report.retired {
            let mut heir = retired.heir;
            while let Some(id) = heir {
                if oracle_s.offered_publications.contains(&id) {
                    break;
                }
                if oracle_s
                    .cache
                    .checkpoint(id)
                    .is_ok_and(|node| node.ready() && node.child_count() > 1)
                {
                    oracle_s.record_publication(id);
                    let key = oracle_s.cache.checkpoint(id).unwrap().prefix();
                    let mut reoffer = Vec::new();
                    for &child in &oracle_s.offered_publications {
                        if !oracle_s.publications.contains(&child)
                            && oracle_s
                                .publication(child)
                                .is_some_and(|node| node.parent() == Some(key))
                        {
                            reoffer.push(child);
                        }
                    }
                    oracle_s.publications.extend(reoffer);
                    break;
                }
                heir = oracle_s.cache.single_child(id);
            }
            let heir = heir
                .filter(|heir| {
                    oracle_s
                        .cache
                        .checkpoint(*heir)
                        .is_ok_and(|node| node.ready())
                })
                .and_then(|heir| oracle_s.publication(heir));
            if oracle_s.evictions.len() >= 2 * oracle_s.limits.snapshots as usize {
                oracle_s.evictions.remove(0);
                oracle_s.evictions_lost = true;
            }
            oracle_s.evictions.push(EvictedCheckpoint {
                key: retired.key,
                heir,
            });
        }
    }

    assert!(
        !fast_s.publications.contains(&CheckpointId::new(999_999)),
        "record_publication retain must drop stale IDs once publications >= 2 * limits.snapshots"
    );
    assert!(
        fast_s.publications.contains(&roots[0].1),
        "live pre-queued leaf must survive record_publication retain"
    );
    assert_eq!(
        fast_s.publications, oracle_s.publications,
        "fast fork-heir reoffer queue must match verbatim publication() oracle in exact order"
    );
    let fast_pubs = fast_s.take_publications();
    let oracle_pubs = oracle_s.take_publications();
    assert_eq!(
        fast_pubs, oracle_pubs,
        "materialized publications must match verbatim publication() oracle bit-for-bit"
    );
    assert_eq!(
        fast_s.take_evictions(),
        oracle_s.take_evictions(),
        "eviction notices must match verbatim oracle bit-for-bit"
    );
    for (idx, &(_, a1, b1)) in roots.iter().enumerate() {
        let fork = forks[idx];
        assert!(
            fast_pubs.iter().any(|p| p.id == fork),
            "fork heir {fork:?} missing"
        );
        assert_eq!(
            fast_pubs.iter().filter(|p| p.id == a1).count(),
            1,
            "a1 {a1:?} must be queued exactly once"
        );
        assert_eq!(
            fast_pubs.iter().filter(|p| p.id == b1).count(),
            1,
            "b1 {b1:?} must be queued exactly once"
        );
    }
}

#[test]
fn fast_checkpoint_hasher_is_process_seeded_and_consistent() {
    use std::hash::{BuildHasher, Hash};

    let b1 = FastCheckpointBuildHasher::default();
    let b2 = FastCheckpointBuildHasher::default();
    assert_eq!(b1.seed, b2.seed, "process seed must be stable across maps");
    // Unconditional non-zero check against a hardcoded-0 seed (`RandomState` produces 0 with P=2^-64).
    assert_ne!(b1.seed, 0, "process seed must come from RandomState, not 0");

    let mut set = FastCheckpointSet::default();
    for raw in 1u64..=128 {
        assert!(set.insert(CheckpointId::new(raw)));
    }
    for raw in 1u64..=128 {
        assert!(set.contains(&CheckpointId::new(raw)));
    }

    let hash_with_seed = |seed: u64, key: u64| {
        let mut h = FastCheckpointHasher::new(seed);
        CheckpointId::new(key).hash(&mut h);
        h.finish()
    };

    // Stability across BuildHasher instances and unconditional divergence from fixed seeds.
    let keys = [0u64, 1, 42, 1_024, u64::MAX];
    for &k in &keys {
        assert_eq!(
            b1.hash_one(CheckpointId::new(k)),
            b2.hash_one(CheckpointId::new(k))
        );
    }
    let process_digests: Vec<u64> = keys
        .iter()
        .map(|&k| b1.hash_one(CheckpointId::new(k)))
        .collect();
    let zero_digests: Vec<u64> = keys.iter().map(|&k| hash_with_seed(0, k)).collect();
    let one_digests: Vec<u64> = keys.iter().map(|&k| hash_with_seed(1, k)).collect();
    let golden_digests: Vec<u64> = keys
        .iter()
        .map(|&k| hash_with_seed(0x9e37_79b9_7f4a_7c15, k))
        .collect();
    assert_ne!(
        process_digests, zero_digests,
        "process-seeded hasher must not equal unseeded (seed=0) digests"
    );
    assert_ne!(
        zero_digests, one_digests,
        "distinct seeds must produce distinct digest vectors"
    );
    assert_ne!(
        one_digests, golden_digests,
        "distinct seeds must produce distinct digest vectors"
    );
}

#[test]
#[ignore = "CPU release microbenchmark for sharing::record_evictions fork-heir re-offering at 2,048 checkpoints"]
fn bench_sharing_record_evictions_fork_heir_c2048() {
    use std::time::Instant;

    const SESSIONS: usize = 64;
    const TURNS_PER_BRANCH: usize = 15; // 64 * (2 + 2*15) = 2,048 checkpoints
    const TOTAL_SNAPS: u32 = (SESSIONS * (2 + 2 * TURNS_PER_BRANCH) + 64) as u32;
    const TOTAL_PAGES: u32 = TOTAL_SNAPS + 64;

    let mut s = scheduler(2, TOTAL_PAGES, TOTAL_SNAPS);
    s.enable_publications();
    s.enable_evictions();

    let mut next_page = 0u32;
    let mut roots = Vec::with_capacity(SESSIONS);
    let mut forks = Vec::with_capacity(SESSIONS);
    for sess in 0..SESSIONS {
        let mut h_a = PrefixHistory::new([9; 32]);
        let mut h_b = PrefixHistory::new([9; 32]);
        let shared: Vec<u32> = (0..128u32).map(|t| (sess as u32) * 100_000 + t).collect();
        h_a.append(&shared, &[]).unwrap();
        h_b.append(&shared, &[]).unwrap();
        let a_tail: Vec<u32> = (0..(TURNS_PER_BRANCH as u32 * 64))
            .map(|t| 10_000_000 + (sess as u32) * 100_000 + t)
            .collect();
        let b_tail: Vec<u32> = (0..(TURNS_PER_BRANCH as u32 * 64))
            .map(|t| 20_000_000 + (sess as u32) * 100_000 + t)
            .collect();
        h_a.append(&a_tail, &[]).unwrap();
        h_b.append(&b_tail, &[]).unwrap();

        let root = publish(&mut s, &h_a, None, 64, &[next_page], 0);
        next_page += 1;
        s.record_publication(root);

        // Un-offered fork node whose parent `root` will be retired.
        let fork = publish(&mut s, &h_a, Some(root), 128, &[next_page], 0);
        next_page += 1;

        let mut prev_a = fork;
        let mut prev_b = fork;
        for turn in 1..=TURNS_PER_BRANCH {
            let end = 128 + (turn as u64) * 64;
            let ca = publish(&mut s, &h_a, Some(prev_a), end, &[next_page], 0);
            next_page += 1;
            s.record_publication(ca);
            prev_a = ca;

            let cb = publish(&mut s, &h_b, Some(prev_b), end, &[next_page], 0);
            next_page += 1;
            s.record_publication(cb);
            prev_b = cb;
        }
        roots.push((root, s.cache.checkpoint(root).unwrap().prefix()));
        forks.push(fork);
    }

    // Drain initial publications, keep 64 publications already queued to model an active
    // host-store backlog, then trigger fork-heir promotions across 32 roots.
    let _ = s.take_publications();
    let retired: Vec<crate::cache::RetiredResources> = (0..32)
        .map(|i| crate::cache::RetiredResources {
            checkpoint: roots[i].0,
            key: roots[i].1,
            heir: Some(forks[i]),
            pages: Vec::new(),
            snapshot: SnapshotId(0),
            retire_after: Fence(0),
        })
        .collect();
    let report = crate::cache::EvictionReport {
        retired,
        pages_scheduled: 0,
        snapshots_scheduled: 0,
    };

    let t0 = Instant::now();
    s.record_evictions(&report);
    let reoffer_ms = t0.elapsed().as_secs_f64() * 1e3;
    let queued = s.publications.len();
    let chk: u64 = s
        .publications
        .iter()
        .enumerate()
        .fold(0u64, |acc, (idx, id)| {
            acc.wrapping_add(id.value().wrapping_mul((idx as u64) + 1))
        });
    println!("SHARING_BENCH reoffer_ms={reoffer_ms:.3} queued={queued} chk={chk}");
}
