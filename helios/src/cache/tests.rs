/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

fn history(blocks: u32, offset: u32) -> PrefixHistory {
    let mut history = PrefixHistory::new([7; 32]);
    history
        .append(
            &(0..blocks * 64)
                .map(|token| token + offset)
                .collect::<Vec<_>>(),
            &[],
        )
        .unwrap();
    history
}

fn cache() -> PrefixCheckpointCache {
    PrefixCheckpointCache::new([7; 32], 32, 32, 64).unwrap()
}

fn proposal(
    parent: Option<CheckpointId>,
    consumed_tokens: u64,
    pages: &[u32],
    snapshot: u32,
    fence: u64,
) -> Publication {
    Publication {
        parent,
        consumed_tokens,
        tail_pages: pages.iter().copied().map(PageId).collect(),
        snapshot: StateSnapshot {
            id: SnapshotId(snapshot),
            consumed_tokens,
        },
        ready_after: Fence(fence),
    }
}

fn created(
    cache: &mut PrefixCheckpointCache,
    history: &PrefixHistory,
    proposal: &Publication,
) -> CheckpointId {
    match cache.publish(history, proposal).unwrap() {
        PublishResult::Created { id, .. } => id,
        result => panic!("expected a created checkpoint, received {result:?}"),
    }
}

fn hexadecimal(digest: [u8; 16]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn physical_page_ownership_is_independent_of_prefix_hash_blocks() {
    let history = history(9, 0);
    let mut cache = PrefixCheckpointCache::new([7; 32], 8, 8, 256).unwrap();
    assert!(PrefixCheckpointCache::new([7; 32], 8, 8, 0).is_err());
    assert!(
        cache
            .publish(&history, &proposal(None, 65, &[0], 0, 0))
            .is_err()
    );
    let system = created(&mut cache, &history, &proposal(None, 65, &[], 0, 0));
    let aligned = created(
        &mut cache,
        &history,
        &proposal(Some(system), 256, &[0], 1, 0),
    );
    let prompt = created(
        &mut cache,
        &history,
        &proposal(Some(aligned), 300, &[], 2, 0),
    );
    let end = created(
        &mut cache,
        &history,
        &proposal(Some(prompt), 513, &[1], 3, 0),
    );
    assert_eq!(cache.page_chain(system).unwrap(), vec![]);
    assert_eq!(cache.page_chain(prompt).unwrap(), vec![PageId(0)]);
    assert_eq!(cache.page_chain(end).unwrap(), vec![PageId(0), PageId(1)]);
    let hit = cache.lookup(&history).unwrap();
    assert_eq!(hit.consumed_tokens, 513);
    assert_eq!(hit.pages, vec![PageId(0), PageId(1)]);
    assert_eq!(history.aligned_boundaries().len(), 9);
}

#[test]
fn hash_matches_independent_blake2b128_vectors() {
    let mut history = PrefixHistory::new([7; 32]);
    assert_eq!(
        hexadecimal(history.key_at(0).unwrap().digest),
        "6f0178338c96c0355272862173689b48"
    );
    history
        .append(
            &(0..128).collect::<Vec<_>>(),
            &[
                ConditioningEvent {
                    position: 3,
                    identity: [1; 32],
                },
                ConditioningEvent {
                    position: 64,
                    identity: [2; 32],
                },
            ],
        )
        .unwrap();
    assert_eq!(
        hexadecimal(history.key_at(64).unwrap().digest),
        "2b20a8f1daa365699d9a90bb10600d30"
    );
    assert_eq!(
        hexadecimal(history.key_at(128).unwrap().digest),
        "df75df435a8efc99d5e398479fdf2519"
    );
}

#[test]
fn core_parameter_names_fp32_bits_and_declaration_order_isolate_prefixes() {
    let tokens = (0..130).collect::<Vec<_>>();
    let build = |parameters: &[(&str, f32)]| {
        let mut history =
            PrefixHistory::with_core_parameters([7; 32], parameters.iter().copied());
        history.append(&tokens, &[]).unwrap();
        history
    };
    let baseline = build(&[]);
    let zero = build(&[("alpha", 0.), ("beta", -0.)]);
    let zero_pos = build(&[("alpha", 0.), ("beta", 0.)]);
    for endpoint in [0, 5, 64, 128, 130] {
        assert_ne!(baseline.key_at(endpoint), zero.key_at(endpoint));
        assert_eq!(zero.key_at(endpoint), zero_pos.key_at(endpoint));
    }
    let first = build(&[("alpha", 0.5), ("beta", 1.)]);
    let same = build(&[("alpha", 0.5), ("beta", 1.)]);
    let other_value = build(&[("alpha", 0.25), ("beta", 1.)]);
    let other_name = build(&[("gamma", 0.5), ("beta", 1.)]);
    let other_order = build(&[("beta", 1.), ("alpha", 0.5)]);
    for endpoint in [0, 5, 64, 128, 130] {
        assert_eq!(first.key_at(endpoint), same.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), baseline.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_value.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_name.key_at(endpoint));
        assert_ne!(first.key_at(endpoint), other_order.key_at(endpoint));
    }
}

#[test]
fn chunking_retains_partial_tokens_and_conditioning_until_complete() {
    let mut whole = PrefixHistory::new([7; 32]);
    let events = [
        ConditioningEvent {
            position: 3,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 64,
            identity: [2; 32],
        },
    ];
    whole
        .append(&(0..128).collect::<Vec<_>>(), &events)
        .unwrap();
    let mut chunks = PrefixHistory::new([7; 32]);
    chunks
        .append(&(0..13).collect::<Vec<_>>(), &events[..1])
        .unwrap();
    assert_eq!(chunks.token_count(), 13);
    assert!(chunks.aligned_boundaries().is_empty());
    chunks
        .append(&(13..83).collect::<Vec<_>>(), &events[1..])
        .unwrap();
    assert_eq!(chunks.aligned_boundaries().len(), 1);
    assert_eq!(chunks.key_at(64), whole.key_at(64));
    assert_eq!(chunks.key_at(83), whole.key_at(83));
    chunks.append(&(83..128).collect::<Vec<_>>(), &[]).unwrap();
    assert_eq!(chunks.aligned_boundaries(), whole.aligned_boundaries());
}

#[test]
fn conditioning_and_model_identity_separate_keys_without_changing_earlier_prefixes() {
    let original = history(1, 0);
    let mut left = original.clone();
    let mut right = original.clone();
    left.append(
        &[11; 64],
        &[ConditioningEvent {
            position: 64,
            identity: [1; 32],
        }],
    )
    .unwrap();
    right
        .append(
            &[11; 64],
            &[ConditioningEvent {
                position: 64,
                identity: [2; 32],
            }],
        )
        .unwrap();
    assert_eq!(left.key_at(64), original.key_at(64));
    assert_eq!(right.key_at(64), original.key_at(64));
    assert_ne!(left.key_at(128), right.key_at(128));
    let mut cache = cache();
    let parent = created(&mut cache, &original, &proposal(None, 64, &[0], 0, 0));
    let image_checkpoint = created(&mut cache, &left, &proposal(Some(parent), 128, &[1], 1, 0));
    assert_eq!(
        cache.lookup(&left).unwrap().checkpoint,
        Some(image_checkpoint)
    );
    assert_eq!(cache.lookup(&right).unwrap().checkpoint, Some(parent));
    let mut other_model = PrefixHistory::new([8; 32]);
    other_model
        .append(&(0..64).collect::<Vec<_>>(), &[])
        .unwrap();
    assert_ne!(other_model.key_at(64), original.key_at(64));
    assert!(cache.lookup(&other_model).is_err());
}

#[test]
fn conditioning_order_is_significant_and_invalid_append_is_atomic() {
    let events = [
        ConditioningEvent {
            position: 5,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 5,
            identity: [2; 32],
        },
    ];
    let mut first = PrefixHistory::new([7; 32]);
    let mut second = first.clone();
    first.append(&[1; 64], &events).unwrap();
    second.append(&[1; 64], &[events[1], events[0]]).unwrap();
    assert_ne!(first.key_at(64), second.key_at(64));
    let before = first.aligned_boundaries().to_vec();
    assert!(first.append(&[2; 64], &events).is_err());
    assert_eq!(first.token_count(), 64);
    assert_eq!(first.aligned_boundaries(), before);
    assert!(
        first
            .append(
                &[],
                &[ConditioningEvent {
                    position: 64,
                    identity: [0; 32]
                }]
            )
            .is_err()
    );
}

#[test]
fn lookup_probes_absent_boundaries_and_returns_full_prompt_hit() {
    let mut cache = cache();
    let history = history(3, 0);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    let id = created(&mut cache, &history, &proposal(None, 192, &[0, 1, 2], 0, 0));
    let hit = cache.lookup(&history).unwrap();
    assert_eq!(hit.checkpoint, Some(id));
    assert_eq!(hit.consumed_tokens, history.token_count());
    assert_eq!(hit.pages, [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(hit.snapshot, Some(SnapshotId(0)));
}

#[test]
fn unaligned_suffix_is_not_part_of_checkpoint() {
    let mut cache = cache();
    let mut history = history(1, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    history.append(&[100; 17], &[]).unwrap();
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(id));
    assert_eq!(cache.lookup(&history).unwrap().consumed_tokens, 64);
    let mut invalid = proposal(None, 64, &[1], 1, 0);
    invalid.snapshot.consumed_tokens = 81;
    let error = cache.publish(&history, &invalid).unwrap_err();
    assert!(matches!(
        error,
        crate::Error::Execution(crate::ExecutionError::State(_))
    ));
    assert_eq!(
        error.to_string(),
        "snapshot consumed-token length must exactly equal the checkpoint endpoint"
    );
}

#[test]
fn snapshots_stay_invisible_until_their_completion_fence() {
    let mut cache = cache();
    let history = history(2, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 5));
    assert_eq!(cache.stats().pending_checkpoints, 1);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert!(cache.pin(id).is_err());
    assert!(cache.mark_used(id, Fence(6)).is_err());
    assert!(
        cache
            .publish(&history, &proposal(Some(id), 128, &[1], 1, 6))
            .is_err()
    );
    assert!(
        cache
            .advance_completed(Fence(4))
            .unwrap()
            .published
            .is_empty()
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert_eq!(cache.advance_completed(Fence(5)).unwrap().published, [id]);
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(id));
    let before = cache.stats();
    assert!(cache.advance_completed(Fence(4)).is_err());
    assert_eq!(cache.completed(), Fence(5));
    assert_eq!(cache.stats(), before);
}

#[test]
fn duplicate_publication_retains_unused_resources_with_caller() {
    let mut cache = cache();
    let history = history(1, 0);
    let id = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 4));
    let duplicate = proposal(None, 64, &[1], 1, 8);
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing { id, ready: false }
    );
    assert_eq!(cache.stats().owned_pages, 1);
    assert_eq!(cache.stats().owned_snapshots, 1);
    cache.advance_completed(Fence(4)).unwrap();
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing { id, ready: true }
    );
    let alternate = super::tests::history(1, 900);
    created(&mut cache, &alternate, &duplicate);
    assert_eq!(cache.stats().owned_pages, 2);
}

#[test]
fn branching_pins_ancestors_and_prevents_direct_ancestor_unpin() {
    let mut cache = cache();
    let left = history(2, 0);
    let mut right = history(1, 0);
    right.append(&[999; 64], &[]).unwrap();
    let parent = created(&mut cache, &left, &proposal(None, 64, &[0], 0, 0));
    let left_id = created(&mut cache, &left, &proposal(Some(parent), 128, &[1], 1, 0));
    let right_id = created(&mut cache, &right, &proposal(Some(parent), 128, &[2], 2, 0));
    assert_eq!(cache.page_chain(left_id).unwrap(), [PageId(0), PageId(1)]);
    assert_eq!(cache.page_chain(right_id).unwrap(), [PageId(0), PageId(2)]);
    cache.pin(left_id).unwrap();
    cache.pin(right_id).unwrap();
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 2);
    assert!(cache.unpin(parent).is_err());
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 2);
    cache.unpin(left_id).unwrap();
    assert_eq!(cache.checkpoint(parent).unwrap().pin_count(), 1);
    let evicted = cache.evict(EvictionTarget {
        pages: 99,
        snapshots: 99,
    });
    assert_eq!(evicted.retired.len(), 2);
    assert_eq!(evicted.retired[0].checkpoint, left_id);
    assert_eq!(evicted.retired[1].checkpoint, parent);
    assert!(evicted.retired[1].pages.is_empty());
    assert_eq!(cache.checkpoint(right_id).unwrap().parent(), None);
    assert_eq!(cache.page_chain(right_id).unwrap(), [PageId(0), PageId(2)]);
    assert_eq!(cache.lookup(&right).unwrap().checkpoint, Some(right_id));
    cache.unpin(right_id).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 2,
        snapshots: 2,
    });
    assert_eq!(
        evicted
            .retired
            .iter()
            .map(|record| record.checkpoint)
            .collect::<Vec<_>>(),
        [right_id]
    );
}

#[test]
fn ancestor_compaction_preserves_pins_page_order_and_pending_gpu_reads() {
    let mut cache = cache();
    let history = history(3, 0);
    let root = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let middle = created(&mut cache, &history, &proposal(Some(root), 128, &[1], 1, 0));
    let leaf = created(
        &mut cache,
        &history,
        &proposal(Some(middle), 192, &[2], 2, 0),
    );
    cache.pin(root).unwrap();
    cache.pin(middle).unwrap();
    cache.pin(leaf).unwrap();
    cache.mark_used(middle, Fence(20)).unwrap();
    assert!(
        cache
            .evict(EvictionTarget {
                pages: 0,
                snapshots: 1
            })
            .retired
            .is_empty()
    );
    cache.unpin(middle).unwrap();
    let retired = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(retired.retired[0].checkpoint, middle);
    assert_eq!(retired.pages_scheduled, 0);
    assert_eq!(retired.snapshots_scheduled, 1);
    assert_eq!(cache.checkpoint(root).unwrap().child_count(), 1);
    assert_eq!(cache.checkpoint(root).unwrap().pin_count(), 2);
    assert_eq!(cache.checkpoint(leaf).unwrap().parent(), Some(root));
    assert_eq!(cache.checkpoint(leaf).unwrap().pin_count(), 1);
    assert_eq!(
        cache.page_chain(leaf).unwrap(),
        [PageId(0), PageId(1), PageId(2)]
    );
    assert_eq!(
        cache.lookup(&history).unwrap().snapshot,
        Some(SnapshotId(2))
    );
    assert!(
        cache
            .lookup(&super::tests::history(2, 0))
            .unwrap()
            .consumed_tokens
            == 64
    );
    assert_eq!(cache.stats().owned_pages, 3);
    let duplicate = proposal(Some(root), 192, &[3, 4], 3, 0);
    assert_eq!(
        cache.publish(&history, &duplicate).unwrap(),
        PublishResult::Existing {
            id: leaf,
            ready: true
        }
    );
    assert_eq!(cache.stats().owned_pages, 3);
    assert_eq!(cache.stats().owned_snapshots, 3);
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    cache.unpin(leaf).unwrap();
    cache.unpin(root).unwrap();
    let retired = cache.evict(EvictionTarget {
        pages: 3,
        snapshots: 2,
    });
    assert!(
        retired
            .retired
            .iter()
            .all(|record| record.retire_after == Fence(20))
    );
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    let reclaimed = cache.advance_completed(Fence(20)).unwrap().reusable;
    assert_eq!(reclaimed.pages, [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(
        reclaimed.snapshots,
        [SnapshotId(1), SnapshotId(0), SnapshotId(2)]
    );
    assert_eq!(cache.stats().owned_pages, 0);
    assert_eq!(cache.stats().owned_snapshots, 0);
}

#[test]
fn compacted_pending_child_retains_parent_pages_until_cancellation_completes() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 9),
    );
    let retired = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(retired.retired[0].checkpoint, parent);
    assert!(retired.retired[0].pages.is_empty());
    assert_eq!(retired.retired[0].retire_after, Fence(9));
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    assert_eq!(
        cache.cancel_publication(child).unwrap().pages,
        [PageId(0), PageId(1)]
    );
    assert_eq!(
        cache.advance_completed(Fence(8)).unwrap().reusable,
        ReclaimedResources::default()
    );
    let reclaimed = cache.advance_completed(Fence(9)).unwrap().reusable;
    assert_eq!(reclaimed.pages, [PageId(0), PageId(1)]);
    assert_eq!(reclaimed.snapshots, [SnapshotId(0), SnapshotId(1)]);
}

#[test]
fn snapshot_pressure_compacts_equal_rank_ancestors_in_endpoint_order() {
    let mut cache = cache();
    let history = history(8, 0);
    let mut parent = None;
    let mut checkpoints = Vec::new();
    for index in 0..8 {
        let id = created(
            &mut cache,
            &history,
            &proposal(parent, u64::from(index + 1) * 64, &[index], index, 0),
        );
        checkpoints.push(id);
        parent = Some(id);
    }
    let report = cache.evict(EvictionTarget { pages: 0, snapshots: 4 });
    assert_eq!(report.pages_scheduled, 0);
    assert_eq!(report.snapshots_scheduled, 4);
    assert_eq!(
        report.retired.iter().map(|r| r.checkpoint).collect::<Vec<_>>(),
        [checkpoints[0], checkpoints[1], checkpoints[2], checkpoints[3]]
    );
    for index in [4, 5, 6, 7] {
        assert!(cache.checkpoint(checkpoints[index]).is_ok());
    }
    assert_eq!(cache.lookup(&history).unwrap().consumed_tokens, 512);
    assert_eq!(cache.page_chain(checkpoints[7]).unwrap(), (0..8).map(PageId).collect::<Vec<_>>());
    let reclaimed = cache.advance_completed(Fence(0)).unwrap().reusable;
    assert!(reclaimed.pages.is_empty());
    assert_eq!(reclaimed.snapshots.len(), 4);
}

#[test]
fn snapshot_pressure_prefers_demand_recency_over_checkpoint_spacing() {
    let mut cache = cache();
    let history = history(5, 0);
    let root = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let sparse = created(&mut cache, &history, &proposal(Some(root), 256, &[1, 2, 3], 1, 0));
    let dense = cache.publish_with_retention(&history, &proposal(Some(sparse), 272, &[], 2, 0), RetentionRole::Endpoint, 2).unwrap().id();
    let end = created(&mut cache, &history, &proposal(Some(dense), 288, &[], 3, 0));
    cache.promote(root, RetentionRole::Anchor, 1).unwrap();
    let report = cache.evict(EvictionTarget { pages: 0, snapshots: 1 });
    assert_eq!(report.retired[0].checkpoint, sparse);
    assert_eq!(cache.checkpoint(dense).unwrap().parent(), Some(root));
    assert_eq!(cache.checkpoint(end).unwrap().parent(), Some(dense));
}

#[test]
fn eviction_uses_admission_recency_and_honors_separate_snapshot_pressure() {
    let mut cache = cache();
    let first_history = history(1, 0);
    let first = created(&mut cache, &first_history, &proposal(None, 64, &[0], 0, 0));
    let second = created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[1], 1, 0),
    );
    let third = created(
        &mut cache,
        &history(1, 2000),
        &proposal(None, 64, &[2], 2, 0),
    );
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(first, epoch).unwrap();
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, second);
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].checkpoint, third);
    assert_eq!(
        cache.lookup(&first_history).unwrap().checkpoint,
        Some(first)
    );
    assert_eq!(cache.stats().retired_pages, 2);
    assert_eq!(cache.stats().owned_pages, 3);
}

#[test]
fn both_eviction_targets_must_be_met() {
    let mut cache = cache();
    created(
        &mut cache,
        &history(3, 0),
        &proposal(None, 192, &[0, 1, 2], 0, 0),
    );
    created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[3], 1, 0),
    );
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 2,
    });
    assert_eq!(report.pages_scheduled, 4);
    assert_eq!(report.snapshots_scheduled, 2);
    assert_eq!(cache.stats().cached_pages, 0);
}

#[test]
fn cancelled_request_unpins_but_shared_pages_wait_for_gpu_retirement() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 0),
    );
    cache.pin(child).unwrap();
    cache.mark_used(child, Fence(20)).unwrap();
    cache.unpin(child).unwrap();
    let retired = cache
        .evict(EvictionTarget {
            pages: 2,
            snapshots: 2,
        })
        .retired;
    assert!(
        retired
            .iter()
            .all(|record| record.retire_after == Fence(20))
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, None);
    assert!(
        cache
            .advance_completed(Fence(19))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert!(
        cache
            .publish(&history, &proposal(None, 64, &[0], 0, 0))
            .is_err()
    );
    assert!(
        cache
            .publish(&history, &proposal(None, 64, &[2], 0, 0))
            .is_err()
    );
    assert_eq!(cache.stats().owned_snapshots, 2);
    let reusable = cache.advance_completed(Fence(20)).unwrap().reusable;
    assert_eq!(reusable.pages, [PageId(0), PageId(1)]);
    assert_eq!(reusable.snapshots, [SnapshotId(0), SnapshotId(1)]);
    assert_eq!(cache.stats().owned_pages, 0);
    assert!(
        cache
            .advance_completed(Fence(20))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
}

#[test]
fn cancelling_pending_child_protects_parent_until_snapshot_work_finishes() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 128, &[1], 1, 9),
    );
    assert_eq!(cache.checkpoint(parent).unwrap().child_count(), 1);
    assert_eq!(
        cache.cancel_publication(child).unwrap().retire_after,
        Fence(9)
    );
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].retire_after, Fence(9));
    assert!(
        cache
            .advance_completed(Fence(8))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert_eq!(
        cache
            .advance_completed(Fence(9))
            .unwrap()
            .reusable
            .pages
            .len(),
        2
    );
    assert!(cache.checkpoint(parent).is_err());
    assert!(cache.checkpoint(child).is_err());
}

#[test]
fn stale_ids_cannot_alias_reused_pages_or_snapshot_slots() {
    let mut cache = cache();
    let history = history(1, 0);
    let pending = proposal(None, 64, &[0], 0, 5);
    let stale = created(&mut cache, &history, &pending);
    cache.cancel_publication(stale).unwrap();
    assert!(cache.publish(&history, &pending).is_err());
    cache.advance_completed(Fence(5)).unwrap();
    let replacement = created(&mut cache, &history, &pending);
    assert!(replacement.value() > stale.value());
    assert!(cache.pin(stale).is_err());
    assert!(cache.unpin(stale).is_err());
    assert!(cache.mark_used(stale, Fence(10)).is_err());
    assert_eq!(
        cache.lookup(&history).unwrap().checkpoint,
        Some(replacement)
    );
}

#[test]
fn invalid_publications_leave_resources_and_ids_unchanged() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = created(&mut cache, &history, &proposal(None, 64, &[0], 0, 0));
    let baseline = cache.stats();
    let mut candidates = vec![
        proposal(None, 65, &[], 1, 0),
        proposal(None, 128, &[1], 1, 0),
        proposal(None, 128, &[1, 1], 1, 0),
        proposal(None, 64, &[0], 1, 0),
        proposal(None, 64, &[1], 0, 0),
        proposal(None, 64, &[32], 1, 0),
        proposal(None, 64, &[1], 32, 0),
        proposal(Some(parent), 64, &[], 1, 0),
    ];
    let mut wrong_snapshot = proposal(None, 128, &[1, 2], 1, 0);
    wrong_snapshot.snapshot.consumed_tokens = 129;
    candidates.push(wrong_snapshot);
    for invalid in candidates {
        assert!(cache.publish(&history, &invalid).is_err(), "{invalid:?}");
        assert_eq!(cache.stats(), baseline);
    }
    let valid_child = proposal(Some(parent), 128, &[1], 1, 0);
    let other_history = super::tests::history(2, 3000);
    assert!(cache.publish(&other_history, &valid_child).is_err());
    assert_eq!(cache.stats(), baseline);
    let child = created(&mut cache, &history, &valid_child);
    assert_eq!(child.value(), parent.value() + 1);
}

#[test]
fn exact_tail_keys_preserve_conditioning_order_and_append_boundaries() {
    let tokens: Vec<_> = (0..130).collect();
    let events = [
        ConditioningEvent {
            position: 2,
            identity: [1; 32],
        },
        ConditioningEvent {
            position: 63,
            identity: [2; 32],
        },
        ConditioningEvent {
            position: 64,
            identity: [3; 32],
        },
    ];
    let mut whole = PrefixHistory::new([7; 32]);
    whole.append(&tokens, &events).unwrap();
    for end in [1, 2, 3, 10, 15, 63, 64, 65, 66, 67, 127, 128, 129, 130] {
        let mut chunks = PrefixHistory::new([7; 32]);
        for start in 0..end {
            let local: Vec<_> = events
                .iter()
                .filter(|e| e.position == start as u64)
                .copied()
                .collect();
            chunks.append(&tokens[start..start + 1], &local).unwrap();
        }
        let key = chunks.key_at(end as u64).unwrap();
        assert_eq!(Some(key), whole.key_at(end as u64));
        chunks
            .append(
                &[999],
                &[ConditioningEvent {
                    position: end as u64,
                    identity: [9; 32],
                }],
            )
            .unwrap();
        assert_eq!(chunks.key_at(end as u64), Some(key));
    }
    let mut changed = events;
    changed[0].identity = [5; 32];
    let mut other = PrefixHistory::new([7; 32]);
    other.append(&tokens, &changed).unwrap();
    assert_eq!(whole.key_at(2), other.key_at(2));
    assert_ne!(whole.key_at(3), other.key_at(3));
    assert_ne!(whole.key_at(65), other.key_at(65));
}

#[test]
fn exact_zero_page_children_compact_without_losing_pages_or_read_fences() {
    let history = history(3, 0);
    let mut cache = cache();
    let first = created(&mut cache, &history, &proposal(None, 3, &[], 0, 0));
    let second = created(&mut cache, &history, &proposal(Some(first), 63, &[], 1, 0));
    let third = created(
        &mut cache,
        &history,
        &proposal(Some(second), 65, &[4], 2, 0),
    );
    cache.pin(third).unwrap();
    cache.mark_used(third, Fence(7)).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 2,
    });
    assert_eq!(evicted.snapshots_scheduled, 2);
    assert_eq!(evicted.pages_scheduled, 0);
    assert_eq!(cache.page_chain(third).unwrap(), vec![PageId(4)]);
    assert!(cache.checkpoint(first).is_err());
    assert!(cache.checkpoint(second).is_err());
    assert!(
        cache
            .advance_completed(Fence(6))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    let retired = cache.advance_completed(Fence(7)).unwrap().reusable;
    assert_eq!(retired.snapshots.len(), 2);
    assert!(retired.pages.is_empty());
    cache.unpin(third).unwrap();
    let evicted = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 1,
    });
    assert_eq!(evicted.pages_scheduled, 1);
    assert_eq!(
        cache.advance_completed(Fence(7)).unwrap().reusable.pages,
        vec![PageId(4)]
    );
}

#[test]
fn exact_pending_and_duplicate_checkpoints_keep_external_tail_ownership() {
    let history = history(2, 0);
    let mut cache = cache();
    let parent = created(&mut cache, &history, &proposal(None, 63, &[], 0, 0));
    let child = created(
        &mut cache,
        &history,
        &proposal(Some(parent), 65, &[4], 1, 7),
    );
    assert_eq!(cache.lookup(&history).unwrap().checkpoint, Some(parent));
    let duplicate = cache
        .publish(&history, &proposal(Some(parent), 65, &[5], 2, 9))
        .unwrap();
    assert_eq!(
        duplicate,
        PublishResult::Existing {
            id: child,
            ready: false
        }
    );
    assert!(!cache.owned_pages.contains(&PageId(5)));
    assert!(!cache.owned_snapshots.contains(&SnapshotId(2)));
    cache.cancel_publication(child).unwrap();
    assert!(
        cache
            .advance_completed(Fence(6))
            .unwrap()
            .reusable
            .pages
            .is_empty()
    );
    assert_eq!(
        cache.advance_completed(Fence(7)).unwrap().reusable.pages,
        vec![PageId(4)]
    );
    let retired = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(retired.retired[0].retire_after, Fence(9));
    assert!(
        cache
            .advance_completed(Fence(8))
            .unwrap()
            .reusable
            .snapshots
            .is_empty()
    );
    assert_eq!(
        cache
            .advance_completed(Fence(9))
            .unwrap()
            .reusable
            .snapshots,
        vec![SnapshotId(0)]
    );
}

#[test]
fn bucket_digest_names_the_aligned_boundary_at_or_below_the_endpoint() {
    let mut cache = cache();
    let history = history(3, 0);
    let short = created(&mut cache, &history, &proposal(None, 3, &[], 0, 0));
    let aligned = created(
        &mut cache,
        &history,
        &proposal(Some(short), 128, &[0, 1], 1, 0),
    );
    let unaligned = created(
        &mut cache,
        &history,
        &proposal(Some(aligned), 150, &[], 2, 0),
    );
    let root = history.key_at(0).unwrap().digest;
    let block = history.key_at(128).unwrap().digest;
    assert_eq!(cache.checkpoint(short).unwrap().bucket(), root);
    assert_eq!(cache.checkpoint(aligned).unwrap().bucket(), block);
    assert_eq!(cache.checkpoint(unaligned).unwrap().bucket(), block);
    assert_eq!(history.bucket_at(150), Some(block));
    assert_ne!(root, block);
    assert_ne!(cache.checkpoint(unaligned).unwrap().prefix().digest, block);
}

#[test]
fn oldest_ancestor_compacts_before_a_newer_unpinned_leaf() {
    for target in [
        EvictionTarget {
            pages: 0,
            snapshots: 1,
        },
        EvictionTarget {
            pages: 1,
            snapshots: 0,
        },
    ] {
        let full = history(4, 0);
        let mut cache = cache();
        let root = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
        let child = created(&mut cache, &full, &proposal(Some(root), 128, &[1], 1, 0));
        let other = history(4, 9);
        let leaf = created(&mut cache, &other, &proposal(None, 64, &[2], 2, 0));
        let report = cache.evict(target);
        assert_eq!(report.retired[0].checkpoint, root);
        assert!(cache.checkpoint(leaf).is_ok());
        assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    }
}

#[test]
fn retirement_names_the_key_and_the_compaction_heir() {
    let full = history(3, 0);
    let mut cache = cache();
    let root = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache, &full, &proposal(Some(root), 128, &[1], 1, 0));
    let root_key = cache.checkpoint(root).unwrap().prefix();
    let child_key = cache.checkpoint(child).unwrap().prefix();
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].checkpoint, root);
    assert_eq!(report.retired[0].key, root_key);
    assert_eq!(report.retired[0].heir, Some(child));
    let report = cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1,
    });
    assert_eq!(report.retired[0].key, child_key);
    assert_eq!(report.retired[0].heir, None);
    assert_eq!(cache.ready_by_prefix(&child_key), None);
}

#[test]
fn ready_by_prefix_skips_unready_checkpoints() {
    let full = history(2, 0);
    let mut cache = cache();
    let pending = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 5));
    let key = cache.checkpoint(pending).unwrap().prefix();
    assert_eq!(cache.ready_by_prefix(&key), None);
    cache.advance_completed(Fence(5)).unwrap();
    assert_eq!(cache.ready_by_prefix(&key), Some(pending));
}

fn sorted<T: Ord>(mut values: Vec<T>) -> Vec<T> {
    values.sort();
    values
}

/// Pins `id`, evicts everything, and returns what retired: the oracle for the projection.
fn evicted_after_pin(cache: &mut PrefixCheckpointCache, id: CheckpointId) -> Reclaimable {
    cache.pin(id).unwrap();
    let mut out = Reclaimable::default();
    let report = cache.evict(EvictionTarget {
        pages: usize::MAX,
        snapshots: usize::MAX,
    });
    for retired in report.retired {
        out.snapshots.push(retired.snapshot);
        out.pages.extend(retired.pages);
    }
    out
}

#[test]
fn projection_matches_eviction_for_chains_branches_and_compaction() {
    // A chain of four with a branch off the second, a second tree, and an unready leaf.
    let build = || {
        let full = history(5, 0);
        let mut branch = PrefixHistory::new([7; 32]);
        let tokens: Vec<u32> = (0..64).chain(1000..1000 + 256).collect();
        branch.append(&tokens, &[]).unwrap();
        let other = history(3, 100);
        let mut cache = cache();
        let a = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
        let b = created(&mut cache, &full, &proposal(Some(a), 128, &[1], 1, 0));
        let c = created(&mut cache, &full, &proposal(Some(b), 192, &[3], 2, 0));
        let d = created(&mut cache, &full, &proposal(Some(c), 256, &[4], 3, 0));
        // Diverges after the first block, so it branches off `a`.
        let e = created(&mut cache, &branch, &proposal(Some(a), 128, &[5], 4, 0));
        let f = created(&mut cache, &other, &proposal(None, 64, &[7], 5, 0));
        let g = created(&mut cache, &other, &proposal(Some(f), 128, &[8], 6, 9));
        (cache, [a, b, c, d, e, f, g])
    };
    let (probe, ids) = build();
    for (n, id) in ids.into_iter().enumerate() {
        if !probe.checkpoint(id).unwrap().ready() {
            assert!(probe.reclaimable_if_pinned(id).is_ok());
            continue;
        }
        let (mut cache, ids) = build();
        let projected = cache.reclaimable_if_pinned(ids[n]).unwrap();
        let actual = evicted_after_pin(&mut cache, ids[n]);
        assert_eq!(
            sorted(projected.pages),
            sorted(actual.pages),
            "pages, pin {n}"
        );
        assert_eq!(
            sorted(projected.snapshots),
            sorted(actual.snapshots),
            "snapshots, pin {n}"
        );
    }
}

#[test]
fn projection_counts_running_pins_and_leaves_the_cache_untouched() {
    let full = history(3, 0);
    let mut cache = cache();
    let a = created(&mut cache, &full, &proposal(None, 64, &[0], 0, 0));
    let b = created(&mut cache, &full, &proposal(Some(a), 128, &[1], 1, 0));
    let c = created(&mut cache, &full, &proposal(Some(b), 192, &[2], 2, 0));
    cache.pin(b).unwrap();
    // Pinning the endpoint protects its whole chain; `b` is already protected.
    let projected = cache.reclaimable_if_pinned(c).unwrap();
    assert!(projected.pages.is_empty());
    // Nothing branches and only `b` is directly pinned, so the root compacts.
    assert_eq!(sorted(projected.snapshots), [SnapshotId(0)]);
    assert_eq!(cache.checkpoint(c).unwrap().pin_count(), 0);
    assert_eq!(cache.stats().owned_pages, 3);
    assert!(cache.reclaimable_if_pinned(CheckpointId::new(99)).is_err());
}

#[test]
fn eviction_preserves_direct_pins_and_compaction_rules() {
    let mut cache = cache();
    let h = history(3, 0);
    let parent = created(&mut cache, &h, &proposal(None, 64, &[0], 0, 0));
    let child = created(&mut cache, &h, &proposal(Some(parent), 128, &[1], 1, 0));
    let leaf = created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[2], 2, 0),
    );
    cache.pin(child).unwrap();
    let target = EvictionTarget {
        pages: 0,
        snapshots: 1,
    };
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(parent, epoch).unwrap();
    assert_eq!(
        cache
            .evict(EvictionTarget {
                pages: 1,
                snapshots: 0
            })
            .retired[0]
            .checkpoint,
        leaf
    );
    cache.pin(parent).unwrap();
    assert!(cache.evict(target).retired.is_empty());
    cache.unpin(parent).unwrap();
    let compacted = cache.evict(target).retired;
    assert_eq!(compacted[0].checkpoint, parent);
    assert_eq!(compacted[0].heir, Some(child));
    assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
    cache.unpin(child).unwrap();
    assert_eq!(cache.reclaimable(&[]).pages, [PageId(0), PageId(1)]);
}

#[test]
fn reclamation_excludes_pins_branches_and_unready_checkpoints() {
    let mut cache = cache();
    let h = history(3, 0);
    let a = created(&mut cache, &h, &proposal(None, 64, &[0], 0, 0));
    let b = created(&mut cache, &h, &proposal(Some(a), 128, &[1], 1, 0));
    let mut fork = history(1, 0);
    fork.append(&[99; 64], &[]).unwrap();
    created(&mut cache, &fork, &proposal(Some(a), 128, &[2], 2, 0));
    created(
        &mut cache,
        &history(1, 1000),
        &proposal(None, 64, &[3], 3, 1),
    );
    cache.pin(b).unwrap();
    let reclaimed = cache.reclaimable(&[]);
    assert_eq!(reclaimed.pages, [PageId(2)]);
    assert!(reclaimed.snapshots.contains(&SnapshotId(0))); // Compacting a retains its pages in b.
    cache.unpin(b).unwrap();
    let mut reclaimed = cache.reclaimable(&[]).pages;
    reclaimed.sort();
    assert_eq!(reclaimed, [PageId(0), PageId(1), PageId(2)]);
}

#[test]
fn retention_prioritizes_demand_epoch_before_role_and_promotes_duplicates() {
    let mut cache = cache();
    let a_history = history(1, 0);
    let b_history = history(1, 1000);
    let a = cache.publish_with_retention(&a_history, &proposal(None, 64, &[0], 0, 0), RetentionRole::Anchor, 1).unwrap().id();
    let b = cache.publish_with_retention(&b_history, &proposal(None, 64, &[1], 1, 0), RetentionRole::Endpoint, 2).unwrap().id();
    let result = cache.publish_with_retention(&b_history, &proposal(None, 64, &[2], 2, 0), RetentionRole::Message, 1).unwrap();
    assert_eq!(result.id(), b);
    assert_eq!(cache.checkpoint(b).unwrap().retention_rank(), RetentionRank { use_epoch: 2, role: RetentionRole::Message, consumed_tokens: 64 });
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, a);
}

#[test]
fn lookup_is_read_only_and_touch_refreshes_only_the_selected_snapshot() {
    let mut cache = cache();
    let history = history(2, 0);
    let parent = cache
        .publish_with_retention(
            &history,
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    let child = cache
        .publish_with_retention(
            &history,
            &proposal(Some(parent), 128, &[1], 1, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.lookup(&history).unwrap();
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        1
    );
    cache.new_use_epoch().unwrap();
    let epoch = cache.new_use_epoch().unwrap();
    cache.touch(child, epoch).unwrap();
    assert_eq!(
        cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
        1
    );
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        epoch
    );
    cache.touch(child, 1).unwrap();
    assert_eq!(
        cache.checkpoint(child).unwrap().retention_rank().use_epoch,
        epoch
    );
    assert!(cache.touch(CheckpointId::new(999), epoch).is_err());
}

#[test]
fn duplicate_publication_and_promotion_do_not_refresh_ancestor_snapshots() {
    for page_tokens in [64, 128, 256, 2048] {
        let mut cache = PrefixCheckpointCache::new([7; 32], 32, 32, page_tokens).unwrap();
        let history = history((2 * page_tokens / 64) as u32, 0);
        let endpoint = page_tokens as u64;
        let parent = cache
            .publish_with_retention(
                &history,
                &proposal(None, endpoint, &[0], 0, 0),
                RetentionRole::Anchor,
                1,
            )
            .unwrap()
            .id();
        let child = cache
            .publish_with_retention(
                &history,
                &proposal(Some(parent), 2 * endpoint, &[1], 1, 0),
                RetentionRole::Endpoint,
                2,
            )
            .unwrap()
            .id();
        let duplicate = cache
            .publish_with_retention(
                &history,
                &proposal(Some(parent), 2 * endpoint, &[2], 2, 5),
                RetentionRole::Message,
                3,
            )
            .unwrap();
        assert_eq!(duplicate.id(), child);
        assert_eq!(
            cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
            1
        );
        cache.promote(child, RetentionRole::Anchor, 4).unwrap();
        cache.promote(child, RetentionRole::Endpoint, 2).unwrap();
        assert_eq!(
            cache.checkpoint(parent).unwrap().retention_rank().use_epoch,
            1
        );
        assert_eq!(
            cache.checkpoint(child).unwrap().retention_rank(),
            RetentionRank {
                use_epoch: 4,
                role: RetentionRole::Anchor,
                consumed_tokens: 2 * endpoint,
            }
        );
        // Recency is local to the snapshot; outstanding GPU reads still protect shared pages.
        let retired = cache.evict(EvictionTarget {
            pages: 0,
            snapshots: 1,
        });
        assert_eq!(retired.retired[0].checkpoint, parent);
        assert_eq!(retired.retired[0].retire_after, Fence(5));
        assert_eq!(cache.page_chain(child).unwrap(), [PageId(0), PageId(1)]);
        assert!(
            cache
                .advance_completed(Fence(4))
                .unwrap()
                .reusable
                .snapshots
                .is_empty()
        );
        assert_eq!(
            cache
                .advance_completed(Fence(5))
                .unwrap()
                .reusable
                .snapshots,
            [SnapshotId(0)]
        );
    }
}

#[test]
fn equal_epoch_victims_use_role_and_preserve_direct_pins() {
    let mut cache = cache();
    let history = history(3, 0);
    let anchor = cache.publish_with_retention(&history, &proposal(None, 64, &[0], 0, 0), RetentionRole::Anchor, 7).unwrap().id();
    let message = cache.publish_with_retention(&history, &proposal(Some(anchor), 128, &[1], 1, 0), RetentionRole::Message, 7).unwrap().id();
    let endpoint = cache.publish_with_retention(&history, &proposal(Some(message), 192, &[2], 2, 0), RetentionRole::Endpoint, 7).unwrap().id();
    cache.pin(endpoint).unwrap();
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, message);
    assert_eq!(cache.page_chain(endpoint).unwrap(), [PageId(0), PageId(1), PageId(2)]);
    assert_eq!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired[0].checkpoint, anchor);
    assert!(cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired.is_empty());
}

#[test]
fn scan_resistant_eviction_prefers_unreused_scan_over_older_reused_checkpoint() {
    let mut cache = cache();
    let hot = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(hot, 2).unwrap();
    let scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[1, 2, 3, 4], 1, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    // Creator completion recency refresh must not mark an un-reused scan as protected.
    cache.touch(scan, 6).unwrap();
    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, scan);
    assert!(cache.checkpoint(hot).is_ok());
}

#[test]
fn continuation_inherits_protection_while_low_reuse_boilerplate_scan_stays_probationary() {
    let mut cache = cache();
    let agent_hist = history(4, 0);
    let mut scan_hist = history(2, 0);
    scan_hist.append(&[999; 512], &[]).unwrap();

    let shared = cache
        .publish_with_retention(
            &agent_hist,
            &proposal(None, 128, &[0, 1], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(shared, 2).unwrap();

    // Agent turn reuses 128 tokens and appends 128 tokens (128 * 2 >= 128) -> protected.
    let agent = cache
        .publish_with_retention(
            &agent_hist,
            &proposal(Some(shared), 256, &[2, 3], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    // Boilerplate scan reuses 128 tokens and appends 512 tokens (128 * 2 < 512) -> probationary.
    let scan = cache
        .publish_with_retention(
            &scan_hist,
            &proposal(Some(shared), 640, &[4, 5, 6, 7, 8, 9, 10, 11], 2, 0),
            RetentionRole::Endpoint,
            4,
        )
        .unwrap()
        .id();
    cache.touch(scan, 5).unwrap();

    let report = cache.evict(EvictionTarget {
        pages: 1,
        snapshots: 0,
    });
    assert_eq!(report.retired[0].checkpoint, scan);
    assert!(cache.checkpoint(agent).is_ok());
    assert!(cache.checkpoint(shared).is_ok());
}

#[test]
fn dual_turnover_aging_demotes_stale_reused_entry_after_page_and_node_turnover() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();
    let kept = cache
        .publish_with_retention(
            &history(1, 500),
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 4).unwrap();

    // One large scan eviction turns over pages (4 >= 3) but only 1 node (< 3 ready_checkpoints).
    let big_scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[2, 3, 4, 5], 2, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    assert_eq!(
        cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
        big_scan
    );
    cache.advance_completed(Fence(0)).unwrap();

    // Still protected against newer probationary scans until node turnover reaches ready_checkpoints.
    for (offset, epoch) in [(2000, 6), (2500, 7)] {
        let scan = cache
            .publish_with_retention(
                &history(1, offset),
                &proposal(None, 64, &[2], 2, 0),
                RetentionRole::Endpoint,
                epoch,
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
            scan
        );
        cache.advance_completed(Fence(0)).unwrap();
    }

    // After 3 leaf evictions (6 pages >= 3 cached pages, and 3 nodes >= 3 cached nodes),
    // `stale` demotes to probationary and yields to newer demand while refreshed `kept` survives.
    let fresh = cache
        .publish_with_retention(
            &history(1, 3000),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 11).unwrap();
    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh).is_ok());
    assert!(cache.checkpoint(kept).is_ok());
}

#[test]
fn sticky_demotion_does_not_reprotect_after_fresh_publications() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();
    let kept = cache
        .publish_with_retention(
            &history(1, 500),
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 4).unwrap();

    // Three leaf evictions turn over both pages (6 >= 3) and ready checkpoints (3 >= 3),
    // permanently demoting `stale`.
    let big_scan = cache
        .publish_with_retention(
            &history(4, 1000),
            &proposal(None, 256, &[2, 3, 4, 5], 2, 0),
            RetentionRole::Endpoint,
            5,
        )
        .unwrap()
        .id();
    assert_eq!(
        cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
        big_scan
    );
    cache.advance_completed(Fence(0)).unwrap();
    for (offset, epoch) in [(2000, 6), (2500, 7)] {
        let scan = cache
            .publish_with_retention(
                &history(1, offset),
                &proposal(None, 64, &[2], 2, 0),
                RetentionRole::Endpoint,
                epoch,
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
            scan
        );
        cache.advance_completed(Fence(0)).unwrap();
    }
    assert!(!cache.is_protected(cache.checkpoint(stale).unwrap()));

    // Publishing multiple fresh checkpoints grows both ready_checkpoints and ready_tail_pages
    // beyond `stale`'s elapsed turnover; `stale` must remain probationary and evict first.
    let fresh1 = cache
        .publish_with_retention(
            &history(1, 3000),
            &proposal(None, 64, &[2], 2, 0),
            RetentionRole::Endpoint,
            10,
        )
        .unwrap()
        .id();
    let fresh2 = cache
        .publish_with_retention(
            &history(1, 3500),
            &proposal(None, 64, &[3], 3, 0),
            RetentionRole::Endpoint,
            11,
        )
        .unwrap()
        .id();
    let fresh3 = cache
        .publish_with_retention(
            &history(1, 4000),
            &proposal(None, 64, &[4], 4, 0),
            RetentionRole::Endpoint,
            12,
        )
        .unwrap()
        .id();
    cache.touch_hit(kept, 13).unwrap();
    assert!(!cache.is_protected(cache.checkpoint(stale).unwrap()));

    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh1).is_ok());
    assert!(cache.checkpoint(fresh2).is_ok());
    assert!(cache.checkpoint(fresh3).is_ok());
    assert!(cache.checkpoint(kept).is_ok());
}

#[test]
fn compaction_pressure_ages_out_stale_protected_entry_without_page_evictions() {
    let mut cache = cache();
    let stale = cache
        .publish_with_retention(
            &history(1, 0),
            &proposal(None, 64, &[0], 0, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(stale, 2).unwrap();

    let mut chain_hist = history(1, 1000);
    let mut chain_head = cache
        .publish_with_retention(
            &chain_hist,
            &proposal(None, 64, &[1], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();

    // Repeated snapshot-only ancestor compactions free 0 pages while turning over 2x the
    // 3-checkpoint cache (6 compactions), aging out `stale` without any page evictions.
    for step in 1..=6u32 {
        chain_hist.append(&[2000 + step; 64], &[]).unwrap();
        let next = cache
            .publish_with_retention(
                &chain_hist,
                &proposal(Some(chain_head), (step as u64 + 1) * 64, &[1 + step], 1 + step, 0),
                RetentionRole::Endpoint,
                3 + step as u64,
            )
            .unwrap()
            .id();
        let retired = cache.evict(EvictionTarget { pages: 0, snapshots: 1 }).retired;
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].checkpoint, chain_head);
        assert_eq!(retired[0].heir, Some(next));
        assert!(retired[0].pages.is_empty());
        cache.advance_completed(Fence(0)).unwrap();
        chain_head = next;
    }

    assert_eq!(cache.evicted_pages, 0);
    assert!(!cache.is_protected(cache.checkpoint(stale).unwrap()));
    let fresh = cache
        .publish_with_retention(
            &history(1, 9000),
            &proposal(None, 64, &[20], 20, 0),
            RetentionRole::Endpoint,
            50,
        )
        .unwrap()
        .id();
    let victim = cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint;
    assert_eq!(victim, stale);
    assert!(cache.checkpoint(fresh).is_ok());
    assert!(cache.checkpoint(chain_head).is_ok());
}

#[test]
fn matching_prefix_lengths_and_lookup_at_resolve_exact_ready_ancestors() {
    let mut cache = cache();
    let hist = history(3, 100);
    let p64 = created(&mut cache, &hist, &proposal(None, 64, &[0], 0, 0));
    let p120 = created(&mut cache, &hist, &proposal(Some(p64), 120, &[], 1, 0));
    let _pending_p140 = created(&mut cache, &hist, &proposal(Some(p120), 140, &[1], 2, 5));
    // Unrelated prefix in another bucket must not appear in matching lengths or lookup.
    let other = history(2, 5000);
    let _other_p64 = created(&mut cache, &other, &proposal(None, 64, &[2], 3, 0));

    assert_eq!(cache.matching_prefix_lengths(&hist).unwrap(), vec![64, 120]);
    assert_eq!(cache.lookup(&hist).unwrap().checkpoint, Some(p120));

    let at_64 = cache.lookup_at(&hist, 64).unwrap();
    assert_eq!(at_64.checkpoint, Some(p64));
    assert_eq!(at_64.consumed_tokens, 64);
    assert_eq!(at_64.pages, vec![PageId(0)]);

    let at_120 = cache.lookup_at(&hist, 120).unwrap();
    assert_eq!(at_120.checkpoint, Some(p120));
    assert_eq!(at_120.consumed_tokens, 120);

    // Pending (unready) checkpoint and absent/zero lengths resolve to default empty Lookup.
    assert_eq!(cache.lookup_at(&hist, 140).unwrap(), Lookup::default());
    assert_eq!(cache.lookup_at(&hist, 96).unwrap(), Lookup::default());
    assert_eq!(cache.lookup_at(&hist, 0).unwrap(), Lookup::default());
}

fn linear_lookup(cache: &PrefixCheckpointCache, history: &PrefixHistory) -> Result<Lookup> {
    cache.history_matches(history)?;
    let max_tokens = history.token_count();
    let selected = cache
        .nodes
        .values()
        .filter(|node| {
            node.ready
                && node.prefix.consumed_tokens <= max_tokens
                && history.bucket_at(node.prefix.consumed_tokens) == Some(node.bucket)
                && history.key_at(node.prefix.consumed_tokens) == Some(node.prefix)
        })
        .max_by_key(|node| node.prefix.consumed_tokens)
        .map(|node| node.id);
    match selected {
        None => Ok(Lookup::default()),
        Some(id) => {
            let node = &cache.nodes[&id];
            Ok(Lookup {
                checkpoint: Some(id),
                consumed_tokens: node.prefix.consumed_tokens,
                pages: cache.page_chain(id)?,
                snapshot: Some(node.snapshot),
            })
        }
    }
}

fn linear_matching_prefix_lengths(
    cache: &PrefixCheckpointCache,
    history: &PrefixHistory,
) -> Result<Vec<u64>> {
    cache.history_matches(history)?;
    let max_tokens = history.token_count();
    let mut lengths: Vec<u64> = cache
        .nodes
        .values()
        .filter(|node| {
            node.ready
                && node.prefix.consumed_tokens > 0
                && node.prefix.consumed_tokens <= max_tokens
                && history.bucket_at(node.prefix.consumed_tokens) == Some(node.bucket)
                && history.key_at(node.prefix.consumed_tokens) == Some(node.prefix)
        })
        .map(|node| node.prefix.consumed_tokens)
        .collect();
    lengths.sort_unstable();
    lengths.dedup();
    Ok(lengths)
}

#[test]
fn indexed_lookup_and_matching_lengths_match_linear_scan_across_lifecycle() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 512, 256, 64).unwrap();
    let mut next_page = 0u32;
    let mut next_snap = 0u32;
    let mut alloc_pages = |n: usize| -> Vec<u32> {
        let out = (next_page..next_page + n as u32).collect();
        next_page += n as u32;
        out
    };
    let mut alloc_snap = || -> u32 {
        let id = next_snap;
        next_snap += 1;
        id
    };

    let mut probes: Vec<PrefixHistory> = vec![PrefixHistory::new([7; 32])];

    // 1. Populate shared root bucket (boundaries[0], tokens 1..=63) with many distinct prefixes
    //    colliding on identical offsets (1, 17, 63) and distinct offsets.
    let mut root_ids = Vec::new();
    for i in 0..12u32 {
        let mut h = PrefixHistory::new([7; 32]);
        let tokens: Vec<u32> = (0..63).map(|t| 10_000 + i * 100 + t).collect();
        h.append(&tokens, &[]).unwrap();
        let len = match i % 3 {
            0 => 1,
            1 => 17,
            _ => 63,
        };
        let id = created(
            &mut cache,
            &h,
            &proposal(None, len, &[], alloc_snap(), if i % 4 == 0 { 5 } else { 0 }),
        );
        root_ids.push(id);
        probes.push(h);
    }

    // 2. Shared 192-token preamble with branching children inside the same 64-token bucket (192..255)
    //    plus aligned (256) and deeper unaligned (300) descendants, including conditioning events.
    let mut base = PrefixHistory::new([7; 32]);
    base.append(&(0..192).collect::<Vec<_>>(), &[]).unwrap();
    let p64 = created(&mut cache, &base, &proposal(None, 64, &alloc_pages(1), alloc_snap(), 0));
    let p128 = created(
        &mut cache,
        &base,
        &proposal(Some(p64), 128, &alloc_pages(1), alloc_snap(), 0),
    );
    let p192 = created(
        &mut cache,
        &base,
        &proposal(Some(p128), 192, &alloc_pages(1), alloc_snap(), 0),
    );
    cache.touch_hit(p192, 1).unwrap();
    probes.push(base.clone());

    let mut branch_ids = Vec::new();
    for b in 0..5u32 {
        let mut h = base.clone();
        let tail: Vec<u32> = (0..120).map(|t| 50_000 + b * 200 + t).collect();
        let events = if b == 4 {
            vec![ConditioningEvent {
                position: 195,
                identity: [b as u8; 32],
            }]
        } else {
            vec![]
        };
        h.append(&tail, &events).unwrap();
        // Same bucket [192..255], overlapping offsets 197 and 204 plus unique offsets.
        let ep1 = 192 + if b < 2 { 5 } else { 5 + (b as u64 - 1) * 7 };
        let c1 = created(
            &mut cache,
            &h,
            &proposal(Some(p192), ep1, &[], alloc_snap(), if b == 3 { 7 } else { 0 }),
        );
        branch_ids.push(c1);
        if b != 3 {
            let c2 = created(
                &mut cache,
                &h,
                &proposal(Some(c1), 256, &alloc_pages(1), alloc_snap(), 0),
            );
            let c3 = created(
                &mut cache,
                &h,
                &proposal(Some(c2), 300, &[], alloc_snap(), if b == 2 { 9 } else { 0 }),
            );
            branch_ids.push(c2);
            branch_ids.push(c3);
        }
        probes.push(h);
    }

    // Add a cold miss probe and a truncated probe ending mid-bucket.
    let mut cold = PrefixHistory::new([7; 32]);
    cold.append(&(900_000..900_320).collect::<Vec<_>>(), &[])
        .unwrap();
    probes.push(cold);
    let mut short_base = PrefixHistory::new([7; 32]);
    short_base.append(&(0..195).collect::<Vec<_>>(), &[]).unwrap();
    probes.push(short_base);

    let assert_all_match = |cache: &PrefixCheckpointCache, probes: &[PrefixHistory]| {
        let _ = cache.stats();
        for h in probes {
            assert_eq!(cache.lookup(h).unwrap(), linear_lookup(cache, h).unwrap());
            assert_eq!(
                cache.matching_prefix_lengths(h).unwrap(),
                linear_matching_prefix_lengths(cache, h).unwrap()
            );
        }
    };

    assert_all_match(&cache, &probes);

    // 3. Cancel one pending publication before fence advance, then advance fences in steps.
    let cancel_target = root_ids[0];
    cache.cancel_publication(cancel_target).unwrap();
    assert_all_match(&cache, &probes);

    let u5 = cache.advance_completed(Fence(5)).unwrap();
    assert!(u5.published.windows(2).all(|w| w[0] < w[1]));
    assert_all_match(&cache, &probes);

    let u9 = cache.advance_completed(Fence(9)).unwrap();
    assert!(u9.published.windows(2).all(|w| w[0] < w[1]));
    assert_all_match(&cache, &probes);

    // 4. Compact an interior single-child ancestor (p128 between p64 and p192) and verify
    //    parent child tracking, lookup, and evict_checkpoint guard.
    assert!(cache.evict_checkpoint(p192).is_err());
    let compacted = cache.evict_checkpoint(p128).unwrap();
    assert_eq!(compacted.heir, Some(p192));
    assert_eq!(cache.single_child(p64), Some(p192));
    assert_all_match(&cache, &probes);

    // 5. Retire leaves until the entire cache drains, checking every transition.
    while let Some(victim) = cache.eviction_candidate(None, false) {
        cache.evict_checkpoint(victim).unwrap();
        let _ = cache.advance_completed(Fence(10)).unwrap();
        assert_all_match(&cache, &probes);
    }
    assert_eq!(cache.stats().published_checkpoints, 0);
    assert!(cache.ready_by_bucket.is_empty());
    assert!(cache.ready_blocks.is_empty());
    assert!(cache.pending_ready.is_empty());
    assert!(cache.children.is_empty());
    assert!(cache.reused_by_node_epoch.is_empty());
}

#[test]
#[ignore]
fn bench_prefix_cache_bucket_index_vs_linear_scan_ab() {
    use std::hint::black_box;
    use std::time::Instant;

    const SYSTEM_TOKENS: usize = 17_797;
    const SESSIONS: usize = 1_500;
    const TURNS_PER_SESSION: usize = 2; // 3,000+ resident checkpoints per rank (matches 3,062-slot C512 pool)

    let mut cache = PrefixCheckpointCache::new([7; 32], 500_000, 16_384, 32).unwrap();
    let mut next_page = 0u32;
    let mut next_snap = 0u32;
    let mut alloc_pages = |n: u64| -> Vec<PageId> {
        let out = (next_page..next_page + n as u32).map(PageId).collect();
        next_page += n as u32;
        out
    };
    let mut alloc_snap = || -> SnapshotId {
        let id = SnapshotId(next_snap);
        next_snap += 1;
        id
    };

    let sys_tokens: Vec<u32> = (1..=SYSTEM_TOKENS as u32).collect();
    let mut sys_hist = PrefixHistory::new([7; 32]);
    sys_hist.append(&sys_tokens, &[]).unwrap();
    let bos_id = cache
        .publish(
            &sys_hist,
            &Publication {
                parent: None,
                consumed_tokens: 1,
                tail_pages: vec![],
                snapshot: StateSnapshot {
                    id: alloc_snap(),
                    consumed_tokens: 1,
                },
                ready_after: Fence(0),
            },
        )
        .unwrap()
        .id();
    let sys_pages = (SYSTEM_TOKENS as u64) / 32;
    let sys_id = cache
        .publish(
            &sys_hist,
            &Publication {
                parent: Some(bos_id),
                consumed_tokens: SYSTEM_TOKENS as u64,
                tail_pages: alloc_pages(sys_pages),
                snapshot: StateSnapshot {
                    id: alloc_snap(),
                    consumed_tokens: SYSTEM_TOKENS as u64,
                },
                ready_after: Fence(0),
            },
        )
        .unwrap()
        .id();

    let mut sample_exact = None;
    for s in 0..SESSIONS {
        let mut h = sys_hist.clone();
        let mut parent = sys_id;
        let mut prev_len = SYSTEM_TOKENS as u64;
        for turn in 0..TURNS_PER_SESSION {
            let delta = 256 + ((s * 17 + turn * 31) % 384);
            let seg: Vec<u32> = (0..delta)
                .map(|j| 1_000_000 + (s as u32) * 10_000 + (turn as u32) * 1_000 + j as u32)
                .collect();
            h.append(&seg, &[]).unwrap();
            let cur_len = h.token_count();
            let pages_needed = cur_len / 32 - prev_len / 32;
            parent = cache
                .publish(
                    &h,
                    &Publication {
                        parent: Some(parent),
                        consumed_tokens: cur_len,
                        tail_pages: alloc_pages(pages_needed),
                        snapshot: StateSnapshot {
                            id: alloc_snap(),
                            consumed_tokens: cur_len,
                        },
                        ready_after: Fence(0),
                    },
                )
                .unwrap()
                .id();
            prev_len = cur_len;
        }
        if s == SESSIONS / 2 {
            sample_exact = Some(h);
        }
    }

    let exact_hist = sample_exact.unwrap();
    let mut shared_sys_hist = sys_hist.clone();
    shared_sys_hist
        .append(&(9_000_000..9_002_000).collect::<Vec<_>>(), &[])
        .unwrap();
    let mut cold_hist = PrefixHistory::new([7; 32]);
    cold_hist
        .append(&(8_000_000..8_020_000).collect::<Vec<_>>(), &[])
        .unwrap();

    // Verify exact equivalence before timing.
    for h in [&exact_hist, &shared_sys_hist, &cold_hist] {
        assert_eq!(cache.lookup(h).unwrap(), linear_lookup(&cache, h).unwrap());
        assert_eq!(
            cache.matching_prefix_lengths(h).unwrap(),
            linear_matching_prefix_lengths(&cache, h).unwrap()
        );
    }

    let checkpoints = cache.nodes.len();
    let iters = 1_000usize;
    let measure = |label: &str, h: &PrefixHistory| {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(linear_lookup(black_box(&cache), black_box(h)).unwrap());
        }
        let lin_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(cache.lookup(black_box(h)).unwrap());
        }
        let idx_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(linear_matching_prefix_lengths(black_box(&cache), black_box(h)).unwrap());
        }
        let lin_m_us = t2.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t3 = Instant::now();
        for _ in 0..iters {
            black_box(cache.matching_prefix_lengths(black_box(h)).unwrap());
        }
        let idx_m_us = t3.elapsed().as_secs_f64() * 1e6 / iters as f64;

        eprintln!(
            "[{label} @ {checkpoints} checkpoints] lookup: linear={lin_us:.2} us, indexed={idx_us:.2} us ({:.1}x) | matching_prefix_lengths: linear={lin_m_us:.2} us, indexed={idx_m_us:.2} us ({:.1}x)",
            lin_us / idx_us.max(1e-6),
            lin_m_us / idx_m_us.max(1e-6)
        );
    };

    measure("exact_turn2_hit", &exact_hist);
    measure("shared_sys_hit", &shared_sys_hist);
    measure("cold_20k_miss", &cold_hist);
}

#[test]
fn evict_all_unpinned_clears_idle_entries_and_preserves_pinned_branches() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 16, 16, 64).unwrap();
    let pinned = cache
        .publish_with_retention(
            &history(2, 100),
            &proposal(None, 128, &[1, 2], 1, 0),
            RetentionRole::Endpoint,
            1,
        )
        .unwrap()
        .id();
    let unpinned_parent = cache
        .publish_with_retention(
            &history(1, 200),
            &proposal(None, 64, &[3], 2, 0),
            RetentionRole::Endpoint,
            2,
        )
        .unwrap()
        .id();
    let mut child_hist = history(1, 200);
    child_hist.append(&[300; 64], &[]).unwrap();
    let unpinned_child = cache
        .publish_with_retention(
            &child_hist,
            &proposal(Some(unpinned_parent), 128, &[4], 3, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    cache.pin(pinned).unwrap();

    let report = cache.evict_all_unpinned();
    assert_eq!(report.retired.len(), 2);
    assert_eq!(report.pages_scheduled, 2);
    assert!(cache.checkpoint(pinned).is_ok());
    assert!(cache.checkpoint(unpinned_parent).is_err());
    assert!(cache.checkpoint(unpinned_child).is_err());
    assert_eq!(cache.stats().published_checkpoints, 1);
    assert_eq!(cache.stats().cached_pages, 2);

    cache.unpin(pinned).unwrap();
    let second = cache.evict_all_unpinned();
    assert_eq!(second.retired.len(), 1);
    assert_eq!(second.pages_scheduled, 2);
    assert_eq!(cache.stats().published_checkpoints, 0);
    assert_eq!(cache.stats().cached_pages, 0);
}

#[test]
fn shared_branch_tier_protects_branched_anchors_over_newer_speculative_leaves() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 64, 64, 64).unwrap();
    let shared_hist = history(8, 0);
    let shared = cache
        .publish_with_retention(
            &shared_hist,
            &proposal(None, 512, &[0, 1, 2, 3, 4, 5, 6, 7], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(shared, 2).unwrap();

    // Turn 0 publishes an anchor and its prompt/completion branch under the shared preamble.
    let mut turn0_anchor_hist = shared_hist.clone();
    turn0_anchor_hist.append(&[100; 64], &[]).unwrap();
    let anchor0 = cache
        .publish_with_retention(
            &turn0_anchor_hist,
            &proposal(Some(shared), 576, &[8], 1, 0),
            RetentionRole::Anchor,
            3,
        )
        .unwrap()
        .id();
    let mut turn0_eos_hist = turn0_anchor_hist.clone();
    turn0_eos_hist.append(&[101; 64], &[]).unwrap();
    let eos0 = cache
        .publish_with_retention(
            &turn0_eos_hist,
            &proposal(Some(anchor0), 640, &[9], 2, 0),
            RetentionRole::Endpoint,
            4,
        )
        .unwrap()
        .id();

    // Turn 1 reuses anchor0 and publishes a second distinct branch (anchor1), promoting
    // anchor0 to Tier 2 (`published_children == 2`).
    cache.touch_hit(anchor0, 5).unwrap();
    let mut turn1_anchor_hist = turn0_anchor_hist.clone();
    turn1_anchor_hist.append(&[200; 64], &[]).unwrap();
    let anchor1 = cache
        .publish_with_retention(
            &turn1_anchor_hist,
            &proposal(Some(anchor0), 640, &[10], 3, 0),
            RetentionRole::Anchor,
            6,
        )
        .unwrap()
        .id();
    let mut turn1_eos_hist = turn1_anchor_hist.clone();
    turn1_eos_hist.append(&[201; 64], &[]).unwrap();
    let eos1 = cache
        .publish_with_retention(
            &turn1_eos_hist,
            &proposal(Some(anchor1), 704, &[11], 4, 0),
            RetentionRole::Endpoint,
            20,
        )
        .unwrap()
        .id();

    // Also add a low-reuse boilerplate scan (parent_len * 2 < tail_tokens) at an even newer epoch.
    let mut scan_hist = shared_hist.clone();
    scan_hist.append(&[999; 1088], &[]).unwrap();
    let scan_pages: Vec<u32> = (12..29).collect();
    let scan = cache
        .publish_with_retention(
            &scan_hist,
            &proposal(Some(shared), 1600, &scan_pages, 5, 0),
            RetentionRole::Endpoint,
            30,
        )
        .unwrap()
        .id();

    assert_eq!(cache.checkpoint(scan).unwrap().protection_tier(), 0);
    assert_eq!(cache.checkpoint(eos0).unwrap().protection_tier(), 1);
    assert_eq!(cache.checkpoint(eos1).unwrap().protection_tier(), 1);
    assert_eq!(cache.checkpoint(anchor0).unwrap().protection_tier(), 2);

    // 1. Probationary scan (Tier 0, epoch 30) evicts first.
    let first = cache.evict(EvictionTarget { pages: 1, snapshots: 0 });
    assert_eq!(first.retired[0].checkpoint, scan);

    // 2. Older speculative leaf eos0 (Tier 1, epoch 4) evicts next, leaving anchor0 with
    //    `child_count == 1` (`only_child == anchor1`) and older epoch 5.
    let second = cache.evict(EvictionTarget { pages: 1, snapshots: 0 });
    assert_eq!(second.retired[0].checkpoint, eos0);
    assert_eq!(cache.checkpoint(anchor0).unwrap().child_count(), 1);
    assert_eq!(cache.checkpoint(anchor0).unwrap().protection_tier(), 2);

    // 3. Even though anchor0 (epoch 5) is older than both linear anchor1 (epoch 6, Tier 1) and
    //    speculative leaf eos1 (epoch 20, Tier 1) and is now a single-child compaction candidate,
    //    both Tier 1 entries must evict before Tier 2 shared branch anchor0.
    let third = cache.evict(EvictionTarget { pages: 0, snapshots: 1 });
    assert_eq!(third.retired[0].checkpoint, anchor1);
    assert_eq!(third.retired[0].heir, Some(eos1));
    assert!(cache.checkpoint(anchor0).is_ok());

    let fourth = cache.evict(EvictionTarget { pages: 0, snapshots: 1 });
    assert_eq!(fourth.retired[0].checkpoint, eos1);
    assert!(cache.checkpoint(anchor0).is_ok());
    let _ = cache.stats();
}

#[test]
fn cancelled_unready_child_does_not_promote_parent_to_shared_branch_tier() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 32, 32, 64).unwrap();
    let root_hist = history(2, 0);
    let root = cache
        .publish_with_retention(
            &root_hist,
            &proposal(None, 128, &[0, 1], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(root, 2).unwrap();

    let mut c1_hist = root_hist.clone();
    c1_hist.append(&[10; 64], &[]).unwrap();
    let c1 = cache
        .publish_with_retention(
            &c1_hist,
            &proposal(Some(root), 192, &[2], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    assert_eq!(cache.checkpoint(root).unwrap().protection_tier(), 1);

    let mut c2_hist = root_hist.clone();
    c2_hist.append(&[20; 64], &[]).unwrap();
    let c2 = cache
        .publish_with_retention(
            &c2_hist,
            &proposal(Some(root), 192, &[3], 2, 5),
            RetentionRole::Endpoint,
            4,
        )
        .unwrap()
        .id();
    assert_eq!(cache.checkpoint(root).unwrap().protection_tier(), 2);

    // Cancelling the unready second child before GPU readiness reverts the phantom branch.
    cache.cancel_publication(c2).unwrap();
    assert_eq!(cache.checkpoint(root).unwrap().protection_tier(), 1);
    assert_eq!(cache.checkpoint(root).unwrap().child_count(), 1);
    assert!(cache.checkpoint(c1).is_ok());
    let _ = cache.stats();
}

#[test]
fn turnover_demotion_resets_shared_branch_tier_to_probationary() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 32, 32, 64).unwrap();
    let root_hist = history(2, 0);
    let root = cache
        .publish_with_retention(
            &root_hist,
            &proposal(None, 128, &[0, 1], 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(root, 2).unwrap();

    let mut c1_hist = root_hist.clone();
    c1_hist.append(&[10; 64], &[]).unwrap();
    let c1 = cache
        .publish_with_retention(
            &c1_hist,
            &proposal(Some(root), 192, &[2], 1, 0),
            RetentionRole::Anchor,
            3,
        )
        .unwrap()
        .id();
    let mut c2_hist = root_hist.clone();
    c2_hist.append(&[20; 64], &[]).unwrap();
    let c2 = cache
        .publish_with_retention(
            &c2_hist,
            &proposal(Some(root), 192, &[3], 2, 0),
            RetentionRole::Endpoint,
            4,
        )
        .unwrap()
        .id();
    cache.pin(c1).unwrap();
    assert_eq!(cache.checkpoint(root).unwrap().protection_tier(), 2);

    // Evict c2 first so root has child_count == 1 (evictable single-child ancestor),
    // then drive dual page+node turnover via probationary scans to demote root.
    assert_eq!(
        cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
        c2
    );
    cache.advance_completed(Fence(0)).unwrap();
    for step in 0..4u32 {
        let scan = cache
            .publish_with_retention(
                &history(3, 500 + step * 500),
                &proposal(None, 192, &[4, 5, 6], 3, 0),
                RetentionRole::Endpoint,
                10 + u64::from(step),
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.evict(EvictionTarget { pages: 1, snapshots: 0 }).retired[0].checkpoint,
            scan
        );
        cache.advance_completed(Fence(0)).unwrap();
        if !cache.checkpoint(root).unwrap().is_protected() {
            break;
        }
    }
    assert!(!cache.checkpoint(root).unwrap().is_protected());
    assert_eq!(cache.checkpoint(root).unwrap().protection_tier(), 0);
    // Re-hitting once while single-child restores Tier 1 (not permanently stuck at Tier 2).
    cache.touch_hit(root, 50).unwrap();
    assert_eq!(cache.checkpoint(root).unwrap().protection_tier(), 1);
    cache.unpin(c1).unwrap();
    let _ = cache.stats();
}

#[test]
fn cold_arrivals_under_shared_system_prompt_stay_probationary_and_protect_warm_sessions() {
    let mut cache = PrefixCheckpointCache::new([7; 32], 128, 64, 64).unwrap();
    let shared_hist = history(16, 0); // 1,024-token shared system prompt
    let shared_pages: Vec<u32> = (0..16).collect();
    let shared = cache
        .publish_with_retention(
            &shared_hist,
            &proposal(None, 1024, &shared_pages, 0, 0),
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    cache.touch_hit(shared, 2).unwrap();

    // Two initial sessions attach beneath `shared`, promoting `shared` to Tier 2 (SharedBranch).
    let mut s1_t0 = shared_hist.clone();
    s1_t0.append(&[1001; 128], &[]).unwrap();
    let s1_c0 = cache
        .publish_with_retention(
            &s1_t0,
            &proposal(Some(shared), 1152, &[16, 17], 1, 0),
            RetentionRole::Endpoint,
            3,
        )
        .unwrap()
        .id();
    let mut s2_t0 = shared_hist.clone();
    s2_t0.append(&[2001; 128], &[]).unwrap();
    let s2_c0 = cache
        .publish_with_retention(
            &s2_t0,
            &proposal(Some(shared), 1152, &[18, 19], 2, 0),
            RetentionRole::Endpoint,
            4,
        )
        .unwrap()
        .id();
    assert_eq!(cache.checkpoint(shared).unwrap().protection_tier(), 2);

    // Session 2 returns for Turn 1 and Turn 2: private continuations inherit Tier 1 protection.
    cache.touch_hit(s2_c0, 5).unwrap();
    let mut s2_t1 = s2_t0.clone();
    s2_t1.append(&[2002; 128], &[]).unwrap();
    let s2_c1 = cache
        .publish_with_retention(
            &s2_t1,
            &proposal(Some(s2_c0), 1280, &[20, 21], 3, 0),
            RetentionRole::Endpoint,
            6,
        )
        .unwrap()
        .id();
    assert_eq!(cache.checkpoint(s2_c1).unwrap().protection_tier(), 1);
    cache.touch_hit(s2_c1, 7).unwrap();
    let mut s2_t2 = s2_t1.clone();
    s2_t2.append(&[2003; 128], &[]).unwrap();
    let s2_c2 = cache
        .publish_with_retention(
            &s2_t2,
            &proposal(Some(s2_c1), 1408, &[22, 23], 4, 0),
            RetentionRole::Endpoint,
            8,
        )
        .unwrap()
        .id();
    assert_eq!(cache.checkpoint(s2_c2).unwrap().protection_tier(), 1);

    // Brand-new one-shot cold arrivals attaching under `shared` with short tails
    // (`tail_tokens = 128 << 2 * 1024`) must stay probationary (Tier 0) and evict before
    // warm multi-turn sessions (`s2_c2`, `s1_c0`) despite newer epochs.
    for i in 0..4u32 {
        let mut cold_hist = shared_hist.clone();
        cold_hist.append(&[5000 + i; 128], &[]).unwrap();
        let cold = cache
            .publish_with_retention(
                &cold_hist,
                &proposal(Some(shared), 1152, &[40 + i * 2, 41 + i * 2], 10 + i, 0),
                RetentionRole::Endpoint,
                20 + u64::from(i),
            )
            .unwrap()
            .id();
        assert_eq!(
            cache.checkpoint(cold).unwrap().protection_tier(),
            0,
            "cold Turn-0 arrival beneath a shared branch root must stay probationary"
        );
        let reclaimable = cache.reclaimable_if_pinned(shared).unwrap();
        let report = cache.evict(EvictionTarget {
            pages: 1,
            snapshots: 0,
        });
        assert_eq!(report.retired[0].checkpoint, cold);
        assert!(reclaimable.pages.len() >= 2);
        cache.advance_completed(Fence(0)).unwrap();
    }

    assert!(cache.checkpoint(shared).is_ok());
    assert!(cache.checkpoint(s2_c2).is_ok());
    assert!(cache.checkpoint(s1_c0).is_ok());

    // Once a probationary cold arrival under `shared` receives a real second turn (hit + child),
    // its continuation inherits Tier 1 protection cleanly.
    let mut promote_t0 = shared_hist.clone();
    promote_t0.append(&[9001; 128], &[]).unwrap();
    let p0 = cache
        .publish_with_retention(
            &promote_t0,
            &proposal(Some(shared), 1152, &[60, 61], 20, 0),
            RetentionRole::Endpoint,
            30,
        )
        .unwrap()
        .id();
    assert_eq!(cache.checkpoint(p0).unwrap().protection_tier(), 0);
    cache.touch_hit(p0, 31).unwrap();
    assert_eq!(cache.checkpoint(p0).unwrap().protection_tier(), 1);
    let mut promote_t1 = promote_t0.clone();
    promote_t1.append(&[9002; 128], &[]).unwrap();
    let p1 = cache
        .publish_with_retention(
            &promote_t1,
            &proposal(Some(p0), 1280, &[62, 63], 21, 0),
            RetentionRole::Endpoint,
            32,
        )
        .unwrap()
        .id();
    assert_eq!(cache.checkpoint(p1).unwrap().protection_tier(), 1);
}

/// Deterministic continuous cold-churn simulation modeling multi-turn agent sessions sharing a
/// large system prompt under 20% continuous one-shot cold arrivals (`after-system` scope) on a
/// tight KV pool. Verifies warm multi-turn sessions retain >95% cache hit rate while one-shot
/// cold arrivals stay confined to the probationary tier.
#[test]
fn continuous_after_system_cold_churn_preserves_warm_multi_turn_sessions() {
    let page_tokens = 64u32;
    let shared_pages = 32u32; // 2,048-token shared system prompt
    let warm_sessions = 32usize;
    let warm_turn_pages = 2u32; // 128 tokens appended per turn
    let cold_turn_pages = 4u32; // 256-token one-shot task under shared system prompt
    let turns_per_session = 6usize;
    // Tight pool: fits shared root (32) + 32 warm sessions at max depth (~32 * 12 = 384)
    // + small probationary buffer (32), so continuous cold churn constantly triggers eviction.
    let pool_pages = 460u32;
    let pool_snapshots = 256u32;
    let mut cache = PrefixCheckpointCache::new(
        [7; 32],
        pool_pages,
        pool_snapshots,
        page_tokens as usize,
    )
    .unwrap();

    let mut free_pages: Vec<u32> = (0..pool_pages).rev().collect();
    let mut free_snaps: Vec<u32> = (0..pool_snapshots).rev().collect();
    let mut epoch = 1u64;
    let mut fence = 1u64;

    let alloc_pages = |free_pages: &mut Vec<u32>,
                       free_snaps: &mut Vec<u32>,
                       cache: &mut PrefixCheckpointCache,
                       need_pages: usize,
                       need_snaps: usize,
                       fence: &mut u64| {
        while free_pages.len() < need_pages || free_snaps.len() < need_snaps {
            let target = EvictionTarget {
                pages: need_pages.saturating_sub(free_pages.len()),
                snapshots: need_snaps.saturating_sub(free_snaps.len()),
            };
            let report = cache.evict(target);
            assert!(
                !report.retired.is_empty(),
                "eviction stalled: free_pages={} need={} free_snaps={} need={}",
                free_pages.len(),
                need_pages,
                free_snaps.len(),
                need_snaps
            );
            *fence += 1;
            cache.advance_completed(Fence(*fence)).unwrap();
            for ret in report.retired {
                free_snaps.push(ret.snapshot.0);
                for p in ret.pages {
                    free_pages.push(p.0);
                }
            }
        }
        assert!(
            free_pages.len() >= need_pages && free_snaps.len() >= need_snaps,
            "pool exhausted: free_pages={} need={} free_snaps={} need={}",
            free_pages.len(),
            need_pages,
            free_snaps.len(),
            need_snaps
        );
        let pages: Vec<u32> = (0..need_pages).map(|_| free_pages.pop().unwrap()).collect();
        let snap = free_snaps.pop().unwrap();
        (pages, snap)
    };

    // Publish shared system prompt root.
    let shared_hist = history(shared_pages, 0);
    let (s_pages, s_snap) = alloc_pages(
        &mut free_pages,
        &mut free_snaps,
        &mut cache,
        shared_pages as usize,
        1,
        &mut fence,
    );
    let shared_id = cache
        .publish_with_retention(
            &shared_hist,
            &proposal(
                None,
                u64::from(shared_pages * page_tokens),
                &s_pages,
                s_snap,
                0,
            ),
            RetentionRole::Anchor,
            epoch,
        )
        .unwrap()
        .id();
    epoch += 1;

    struct SessionState {
        hist: PrefixHistory,
        turn: usize,
        prev_tokens: u64,
    }
    let mut sessions: Vec<SessionState> = (0..warm_sessions)
        .map(|i| {
            let mut h = shared_hist.clone();
            h.append(&[10_000 + i as u32; 128], &[]).unwrap();
            SessionState {
                hist: h,
                turn: 0,
                prev_tokens: 0,
            }
        })
        .collect();

    // Warm-up: run Turns 0 and 1 for all 32 sessions so every session is an active warm session.
    for _warm_round in 0..2 {
        for (i, s) in sessions.iter_mut().enumerate() {
            let hit = cache.lookup(&s.hist).unwrap();
            if let Some(id) = hit.checkpoint {
                cache.touch_hit(id, epoch).unwrap();
                epoch += 1;
            }
            let total_tokens = s.hist.token_count();
            let delta_pages = ((total_tokens - hit.consumed_tokens) / u64::from(page_tokens)) as usize;
            let (pages, snap) = alloc_pages(
                &mut free_pages,
                &mut free_snaps,
                &mut cache,
                delta_pages,
                1,
                &mut fence,
            );
            let _ = cache
                .publish_with_retention(
                    &s.hist,
                    &proposal(hit.checkpoint, total_tokens, &pages, snap, 0),
                    RetentionRole::Endpoint,
                    epoch,
                )
                .unwrap();
            epoch += 1;
            s.prev_tokens = total_tokens;
            s.turn += 1;
            s.hist
                .append(&[20_000 + (s.turn as u32) * 100 + i as u32; 128], &[])
                .unwrap();
        }
    }
    assert_eq!(cache.checkpoint(shared_id).unwrap().protection_tier(), 2);

    // Steady-state measurement: 4 rounds of warm multi-turn continuations mixed with 20%
    // continuous one-shot cold arrivals under `shared` (every 4 warm turns, 1 cold arrival).
    let mut warm_returning = 0usize;
    let mut warm_full_hits = 0usize;
    let mut warm_expected_tokens = 0u64;
    let mut warm_reused_tokens = 0u64;
    let mut cold_seq = 0u32;

    for round in 0..4 {
        for (i, s) in sessions.iter_mut().enumerate() {
            let hit = cache.lookup(&s.hist).unwrap();
            warm_returning += 1;
            warm_expected_tokens += s.prev_tokens;
            warm_reused_tokens += hit.consumed_tokens;
            if hit.consumed_tokens >= s.prev_tokens {
                warm_full_hits += 1;
            }
            if let Some(id) = hit.checkpoint {
                cache.touch_hit(id, epoch).unwrap();
                epoch += 1;
            }
            let total_tokens = s.hist.token_count();
            let delta_pages = ((total_tokens - hit.consumed_tokens) / u64::from(page_tokens)) as usize;
            let (pages, snap) = alloc_pages(
                &mut free_pages,
                &mut free_snaps,
                &mut cache,
                delta_pages,
                1,
                &mut fence,
            );
            let _ = cache
                .publish_with_retention(
                    &s.hist,
                    &proposal(hit.checkpoint, total_tokens, &pages, snap, 0),
                    RetentionRole::Endpoint,
                    epoch,
                )
                .unwrap();
            epoch += 1;

            s.turn += 1;
            if s.turn >= turns_per_session {
                // Replace completed session with a fresh multi-turn session.
                let mut h = shared_hist.clone();
                h.append(&[100_000 + (round as u32) * 100 + i as u32; 128], &[])
                    .unwrap();
                s.hist = h;
                s.turn = 0;
                s.prev_tokens = u64::from(shared_pages * page_tokens);
            } else {
                s.prev_tokens = total_tokens;
                s.hist
                    .append(&[30_000 + (round as u32) * 1000 + i as u32; 128], &[])
                    .unwrap();
            }

            // Inject 20% continuous cold-arrival churn (1 one-shot every 4 warm turns).
            if (round * warm_sessions + i) % 4 == 0 {
                cold_seq += 1;
                let mut cold_hist = shared_hist.clone();
                let cold_tokens = vec![500_000 + cold_seq; (cold_turn_pages * page_tokens) as usize];
                cold_hist.append(&cold_tokens, &[]).unwrap();
                let c_hit = cache.lookup(&cold_hist).unwrap();
                assert_eq!(c_hit.checkpoint, Some(shared_id));
                cache.touch_hit(shared_id, epoch).unwrap();
                epoch += 1;
                let (c_pages, c_snap) = alloc_pages(
                    &mut free_pages,
                    &mut free_snaps,
                    &mut cache,
                    cold_turn_pages as usize,
                    1,
                    &mut fence,
                );
                let cold_id = cache
                    .publish_with_retention(
                        &cold_hist,
                        &proposal(
                            Some(shared_id),
                            cold_hist.token_count(),
                            &c_pages,
                            c_snap,
                            0,
                        ),
                        RetentionRole::Endpoint,
                        epoch,
                    )
                    .unwrap()
                    .id();
                epoch += 1;
                assert_eq!(
                    cache.checkpoint(cold_id).unwrap().protection_tier(),
                    0,
                    "one-shot cold arrival under shared root must remain probationary"
                );
            }
        }
    }

    let token_retention = warm_reused_tokens as f64 / warm_expected_tokens as f64;
    assert!(
        token_retention >= 0.99,
        "warm multi-turn sessions must retain >=99% of expected prefix tokens under 20% after-system cold churn: got {:.2}% ({warm_full_hits}/{warm_returning} full hits, {warm_reused_tokens}/{warm_expected_tokens} tokens)",
        token_retention * 100.0
    );
    assert!(
        warm_full_hits == warm_returning,
        "expected every returning warm session to preserve its exact previous-turn checkpoint ({warm_full_hits}/{warm_returning})"
    );
    let _ = (warm_turn_pages, cold_seq);
}

#[test]
#[ignore = "report: multi-rung continuous cold-arrival churn A/B benchmark across C128-C1024 DP4 per-rank geometries"]
fn bench_continuous_cold_churn_rungs() {
    const PAGE_TOKENS: u32 = 128;
    const SHARED_PAGES: u32 = 139; // 17,792-token shared system prompt (matches real agent traces)
    const WARM_TURN_PAGES: u32 = 4; // 512 tokens appended per turn
    const TURNS_PER_SESSION: usize = 6;
    const ROUNDS: usize = 5;

    println!(
        "| sessions/rank | dp4_rung | scope | churn_pct | pool_pages | returning | full_hits | full_hit_pct | expected_tok | reused_tok | retained_pct | lost_tok |"
    );
    println!("|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for &(warm_sessions, cold_pages, scope, churn_every) in &[
        (32usize, 8u32, "after-system", 5usize),  // ~17% churn
        (32, 8, "after-system", 4),               // 20% churn
        (32, 64, "full", 5),                      // ~17% full cold churn
        (64, 8, "after-system", 5),               // C256 DP4, ~17%
        (64, 8, "after-system", 4),               // C256 DP4, 20%
        (64, 64, "full", 5),                      // C256 DP4, ~17% full
        (128, 8, "after-system", 5),              // C512 DP4, ~17%
        (128, 8, "after-system", 4),              // C512 DP4, 20%
        (128, 64, "full", 5),                     // C512 DP4, ~17% full
        (256, 8, "after-system", 5),              // C1024 DP4, ~17%
        (256, 8, "after-system", 4),              // C1024 DP4, 20%
        (256, 64, "full", 5),                     // C1024 DP4, ~17% full
    ] {
        // Tight pool: fits shared root + all warm sessions across their turns + small probationary headroom.
        let warm_peak_pages =
            SHARED_PAGES + (warm_sessions as u32) * WARM_TURN_PAGES * (TURNS_PER_SESSION as u32);
        let pool_pages = warm_peak_pages + cold_pages * 4;
        let pool_snapshots = (warm_sessions as u32) * (TURNS_PER_SESSION as u32 + 2) + 64;
        let mut cache = PrefixCheckpointCache::new(
            [7; 32],
            pool_pages,
            pool_snapshots,
            PAGE_TOKENS as usize,
        )
        .unwrap();

        let mut free_pages: Vec<u32> = (0..pool_pages).rev().collect();
        let mut free_snaps: Vec<u32> = (0..pool_snapshots).rev().collect();
        let mut epoch = 1u64;
        let mut fence = 1u64;

        let alloc = |free_pages: &mut Vec<u32>,
                     free_snaps: &mut Vec<u32>,
                     cache: &mut PrefixCheckpointCache,
                     need_pages: usize,
                     need_snaps: usize,
                     fence: &mut u64| {
            while free_pages.len() < need_pages || free_snaps.len() < need_snaps {
                let target = EvictionTarget {
                    pages: need_pages.saturating_sub(free_pages.len()),
                    snapshots: need_snaps.saturating_sub(free_snaps.len()),
                };
                let report = cache.evict(target);
                assert!(
                    !report.retired.is_empty(),
                    "eviction stalled: free_pages={} need={} free_snaps={} need={}",
                    free_pages.len(),
                    need_pages,
                    free_snaps.len(),
                    need_snaps
                );
                *fence += 1;
                cache.advance_completed(Fence(*fence)).unwrap();
                for ret in report.retired {
                    free_snaps.push(ret.snapshot.0);
                    for p in ret.pages {
                        free_pages.push(p.0);
                    }
                }
            }
            let pages: Vec<u32> = (0..need_pages).map(|_| free_pages.pop().unwrap()).collect();
            let snap = free_snaps.pop().unwrap();
            (pages, snap)
        };

        let shared_hist = history(SHARED_PAGES * 2, 0); // 139 * 128 = 17,792 tokens (64-tok blocks -> 278 blocks)
        let (s_pages, s_snap) = alloc(
            &mut free_pages,
            &mut free_snaps,
            &mut cache,
            SHARED_PAGES as usize,
            1,
            &mut fence,
        );
        let shared_id = cache
            .publish_with_retention(
                &shared_hist,
                &proposal(None, shared_hist.token_count(), &s_pages, s_snap, 0),
                RetentionRole::Anchor,
                epoch,
            )
            .unwrap()
            .id();
        epoch += 1;

        struct Sess {
            hist: PrefixHistory,
            turn: usize,
            prev_tokens: u64,
        }
        let mut sessions: Vec<Sess> = (0..warm_sessions)
            .map(|i| {
                let mut h = shared_hist.clone();
                h.append(
                    &vec![10_000 + i as u32; (WARM_TURN_PAGES * PAGE_TOKENS) as usize],
                    &[],
                )
                .unwrap();
                Sess {
                    hist: h,
                    turn: 0,
                    prev_tokens: 0,
                }
            })
            .collect();

        // Warm 2 turns per session so every session is an established multi-turn warm session.
        for warm_round in 0..2u32 {
            for (i, s) in sessions.iter_mut().enumerate() {
                let hit = cache.lookup(&s.hist).unwrap();
                if let Some(id) = hit.checkpoint {
                    cache.touch_hit(id, epoch).unwrap();
                    cache.pin(id).unwrap();
                    epoch += 1;
                }
                let total_tokens = s.hist.token_count();
                let delta_pages =
                    ((total_tokens - hit.consumed_tokens) / u64::from(PAGE_TOKENS)) as usize;
                let (pages, snap) = alloc(
                    &mut free_pages,
                    &mut free_snaps,
                    &mut cache,
                    delta_pages,
                    1,
                    &mut fence,
                );
                let _ = cache
                    .publish_with_retention(
                        &s.hist,
                        &proposal(hit.checkpoint, total_tokens, &pages, snap, 0),
                        RetentionRole::Endpoint,
                        epoch,
                    )
                    .unwrap();
                if let Some(id) = hit.checkpoint {
                    cache.unpin(id).unwrap();
                }
                epoch += 1;
                s.prev_tokens = total_tokens;
                s.turn += 1;
                s.hist
                    .append(
                        &vec![
                            20_000 + warm_round * 1000 + i as u32;
                            (WARM_TURN_PAGES * PAGE_TOKENS) as usize
                        ],
                        &[],
                    )
                    .unwrap();
            }
        }

        let mut returning = 0usize;
        let mut full_hits = 0usize;
        let mut expected_tok = 0u64;
        let mut reused_tok = 0u64;
        let mut cold_seq = 0u32;

        for round in 0..ROUNDS {
            for (i, s) in sessions.iter_mut().enumerate() {
                let hit = cache.lookup(&s.hist).unwrap();
                if s.turn > 0 {
                    returning += 1;
                    expected_tok += s.prev_tokens;
                    reused_tok += hit.consumed_tokens.min(s.prev_tokens);
                    if hit.consumed_tokens >= s.prev_tokens {
                        full_hits += 1;
                    }
                }
                if let Some(id) = hit.checkpoint {
                    cache.touch_hit(id, epoch).unwrap();
                    cache.pin(id).unwrap();
                    epoch += 1;
                }
                let total_tokens = s.hist.token_count();
                let delta_pages =
                    ((total_tokens - hit.consumed_tokens) / u64::from(PAGE_TOKENS)) as usize;
                let (pages, snap) = alloc(
                    &mut free_pages,
                    &mut free_snaps,
                    &mut cache,
                    delta_pages,
                    1,
                    &mut fence,
                );
                let _ = cache
                    .publish_with_retention(
                        &s.hist,
                        &proposal(hit.checkpoint, total_tokens, &pages, snap, 0),
                        RetentionRole::Endpoint,
                        epoch,
                    )
                    .unwrap();
                if let Some(id) = hit.checkpoint {
                    cache.unpin(id).unwrap();
                }
                epoch += 1;

                s.turn += 1;
                if s.turn >= TURNS_PER_SESSION {
                    let mut h = shared_hist.clone();
                    h.append(
                        &vec![
                            100_000 + (round as u32) * 1000 + i as u32;
                            (WARM_TURN_PAGES * PAGE_TOKENS) as usize
                        ],
                        &[],
                    )
                    .unwrap();
                    s.hist = h;
                    s.turn = 0;
                    s.prev_tokens = shared_hist.token_count();
                } else {
                    s.prev_tokens = total_tokens;
                    s.hist
                        .append(
                            &vec![
                                30_000 + (round as u32) * 1000 + i as u32;
                                (WARM_TURN_PAGES * PAGE_TOKENS) as usize
                            ],
                            &[],
                        )
                        .unwrap();
                }

                if (round * warm_sessions + i) % churn_every == 0 {
                    cold_seq += 1;
                    let (cold_hist, parent_id) = if scope == "after-system" {
                        let mut h = shared_hist.clone();
                        h.append(
                            &vec![500_000 + cold_seq; (cold_pages * PAGE_TOKENS) as usize],
                            &[],
                        )
                        .unwrap();
                        let c_hit = cache.lookup(&h).unwrap();
                        if let Some(id) = c_hit.checkpoint {
                            cache.touch_hit(id, epoch).unwrap();
                            cache.pin(id).unwrap();
                            epoch += 1;
                        }
                        (h, c_hit.checkpoint)
                    } else {
                        let mut h = PrefixHistory::new([7; 32]);
                        h.append(
                            &vec![900_000 + cold_seq; (cold_pages * PAGE_TOKENS) as usize],
                            &[],
                        )
                        .unwrap();
                        (h, None)
                    };
                    let delta = if parent_id.is_some() {
                        cold_pages as usize
                    } else {
                        (cold_hist.token_count() / u64::from(PAGE_TOKENS)) as usize
                    };
                    let (c_pages, c_snap) = alloc(
                        &mut free_pages,
                        &mut free_snaps,
                        &mut cache,
                        delta,
                        1,
                        &mut fence,
                    );
                    let _ = cache
                        .publish_with_retention(
                            &cold_hist,
                            &proposal(parent_id, cold_hist.token_count(), &c_pages, c_snap, 0),
                            RetentionRole::Endpoint,
                            epoch,
                        )
                        .unwrap();
                    if let Some(id) = parent_id {
                        cache.unpin(id).unwrap();
                    }
                    epoch += 1;
                }
            }
        }

        let churn_pct = 100.0 / (churn_every as f64 + 1.0);
        let full_hit_pct = 100.0 * full_hits as f64 / returning.max(1) as f64;
        let retained_pct = 100.0 * reused_tok as f64 / expected_tok.max(1) as f64;
        println!(
            "| {warm_sessions} | C{} | {scope} | {churn_pct:.1}% | {pool_pages} | {returning} | {full_hits} | {full_hit_pct:.1}% | {expected_tok} | {reused_tok} | {retained_pct:.2}% | {} |",
            warm_sessions * 4,
            expected_tok.saturating_sub(reused_tok),
        );
        let _ = shared_id;
    }
}

#[test]
fn evictable_and_page_leaf_indexes_match_linear_scan_under_random_churn() {
    const PAGE_TOKENS: usize = 64;
    let mut cache = PrefixCheckpointCache::new([7; 32], 256, 64, PAGE_TOKENS).unwrap();
    let mut free_pages: BTreeSet<PageId> = (0..256).map(PageId).collect();
    let mut free_snaps: BTreeSet<SnapshotId> = (0..64).map(SnapshotId).collect();
    let mut live: Vec<(CheckpointId, PrefixHistory, u64)> = Vec::new();
    let mut pinned: Vec<CheckpointId> = Vec::new();
    let mut seed = 0x51a7_cace_9e37_79b9u64;
    let mut next_u64 = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut epoch = 1u64;
    let mut fence = 1u64;
    let mut tok_salt = 10_000u32;

    for step in 0..800usize {
        let op = next_u64() % 11;
        match op {
            0..=3 => {
                // Publish a new root or child checkpoint (mix of 0-page and multi-page,
                // ready immediately and ready behind a future fence, Anchor and Endpoint).
                let parent_idx = if !live.is_empty() && (next_u64() % 3 != 0) {
                    Some((next_u64() as usize) % live.len())
                } else {
                    None
                };
                let want_pages = match next_u64() % 4 {
                    0 => 0,
                    1 => 1,
                    2 => 2,
                    _ => 3,
                };
                if free_snaps.is_empty() || free_pages.len() < want_pages {
                    continue;
                }
                let (parent_id, mut hist, base_tokens) = match parent_idx {
                    Some(idx) => {
                        let (pid, ref ph, pt) = live[idx];
                        if cache.checkpoint(pid).is_err() {
                            live.swap_remove(idx);
                            continue;
                        }
                        if want_pages == 0 && ((pt as usize) % PAGE_TOKENS as usize) + 1 >= PAGE_TOKENS as usize {
                            continue;
                        }
                        (Some(pid), ph.clone(), pt)
                    }
                    None => (None, PrefixHistory::new([7; 32]), 0),
                };
                let add_tokens = if want_pages == 0 {
                    1
                } else {
                    want_pages * PAGE_TOKENS as usize
                };
                tok_salt = tok_salt.wrapping_add(1);
                let new_tokens = vec![tok_salt; add_tokens];
                hist.append(&new_tokens, &[]).unwrap();
                let consumed = base_tokens + add_tokens as u64;
                let pages: Vec<u32> = (0..want_pages)
                    .map(|_| free_pages.pop_first().unwrap().0)
                    .collect();
                let snap = free_snaps.pop_first().unwrap().0;
                let ready_after = if next_u64() % 5 == 0 { fence + 1 } else { fence };
                let role = if next_u64() % 2 == 0 {
                    RetentionRole::Anchor
                } else {
                    RetentionRole::Endpoint
                };
                let prop = proposal(parent_id, consumed, &pages, snap, ready_after);
                match cache.publish_with_retention(&hist, &prop, role, epoch) {
                    Ok(PublishResult::Created { id, .. }) => {
                        live.push((id, hist, consumed));
                        epoch += 1;
                    }
                    _ => {
                        for p in pages {
                            free_pages.insert(PageId(p));
                        }
                        free_snaps.insert(SnapshotId(snap));
                    }
                }
            }
            4 => {
                // Touch hit on a random live ready checkpoint (exercises protection tier / epoch updates).
                if !live.is_empty() {
                    let idx = (next_u64() as usize) % live.len();
                    let id = live[idx].0;
                    if cache.checkpoint(id).is_ok_and(|c| c.ready()) {
                        let _ = cache.touch_hit(id, epoch);
                        epoch += 1;
                    }
                }
            }
            5 => {
                // Pin a random live ready checkpoint.
                if !live.is_empty() {
                    let idx = (next_u64() as usize) % live.len();
                    let id = live[idx].0;
                    if cache.checkpoint(id).is_ok_and(|c| c.ready()) && cache.pin(id).is_ok() {
                        pinned.push(id);
                    }
                }
            }
            6 => {
                // Unpin a random pinned checkpoint.
                if !pinned.is_empty() {
                    let idx = (next_u64() as usize) % pinned.len();
                    let id = pinned.swap_remove(idx);
                    cache.unpin(id).unwrap();
                }
            }
            7 => {
                // Advance fence and reclaim retired resources.
                fence += 1;
                let upd = cache.advance_completed(Fence(fence)).unwrap();
                free_pages.extend(upd.reusable.pages);
                free_snaps.extend(upd.reusable.snapshots);
            }
            8 => {
                // Cancel a pending publication if any exist.
                if let Some(pos) = live
                    .iter()
                    .position(|(id, _, _)| cache.checkpoint(*id).is_ok_and(|c| !c.ready()))
                {
                    let (id, _, _) = live.swap_remove(pos);
                    cache.cancel_publication(id).unwrap();
                }
            }
            9 => {
                // Mark a random ready checkpoint used through a future fence (exercises
                // `bump_last_use`, `pending_immediate`, and `immediate_*` index transitions).
                if !live.is_empty() {
                    let idx = (next_u64() as usize) % live.len();
                    let id = live[idx].0;
                    if cache.checkpoint(id).is_ok_and(|c| c.ready()) {
                        let through = Fence(fence + 1 + (next_u64() % 3));
                        cache.mark_used(id, through).unwrap();
                    }
                }
            }
            _ => {
                // Evict one victim via dedicated page-pressure or regular candidate.
                let victim = if next_u64() % 2 == 0 {
                    cache
                        .eviction_candidate_dedicated_page_pressure(None, false, None, false)
                        .map(|(id, _)| id)
                } else {
                    cache.eviction_candidate(None, false)
                };
                if let Some(id) = victim {
                    cache.evict_checkpoint(id).unwrap();
                    live.retain(|(lid, _, _)| *lid != id);
                }
            }
        }

        if step % 10 == 0 {
            // `stats()` asserts full-scan equality of both `evictable` and `evictable_page_leaves`.
            let _ = cache.stats();

            // Check `eviction_candidate_within_budget` and `eviction_candidate_dedicated_page_pressure`
            // against direct priority scans under multiple `(below, immediate, budget)` settings.
            let mid_rank = RetentionRank {
                use_epoch: epoch / 2 + 1,
                role: RetentionRole::Anchor,
                consumed_tokens: 128,
            };
            for (below, immediate, budget) in [
                (None, false, None),
                (Some(mid_rank), true, None),
                (Some(mid_rank), true, Some(64)),
                (Some(mid_rank), false, Some(256)),
            ] {
                let fast_plain = cache.eviction_candidate_within_budget(below, immediate, budget);
                let slow_plain = cache.eviction_candidate_with_priority(
                    below,
                    immediate,
                    budget,
                    |_, _| (),
                );
                assert_eq!(
                    fast_plain, slow_plain,
                    "eviction_candidate_within_budget diverged at step {step}"
                );

                for skip_pinned_ancestors in [false, true] {
                    let fast_pressure = cache.eviction_candidate_dedicated_page_pressure(
                        below,
                        immediate,
                        budget,
                        skip_pinned_ancestors,
                    );
                    let slow_pressure = cache
                        .eviction_candidate_with_priority(
                            below,
                            immediate,
                            budget,
                            |node, role_preserving| {
                                let can_free_page =
                                    node.child_count() == 0 && !node.tail_pages().is_empty();
                                (
                                    skip_pinned_ancestors && node.pin_count() > 0,
                                    !can_free_page,
                                    node.protection_tier(),
                                    node.retention_rank().use_epoch,
                                    !role_preserving,
                                )
                            },
                        )
                        .filter(|&(id, _)| {
                            !skip_pinned_ancestors
                                || cache.checkpoint(id).unwrap().pin_count() == 0
                        });
                    assert_eq!(
                        fast_pressure, slow_pressure,
                        "eviction_candidate_dedicated_page_pressure(skip_pinned_ancestors={skip_pinned_ancestors}) diverged at step {step}"
                    );
                }
            }
        }
    }

    for id in pinned {
        cache.unpin(id).unwrap();
    }
    let _ = cache.stats();
}

#[test]
fn immediate_eviction_indexes_track_pending_fences_and_advance_completed() {
    const PAGE_TOKENS: usize = 64;
    let mut cache = PrefixCheckpointCache::new([7; 32], 64, 16, PAGE_TOKENS).unwrap();
    let mut ids = Vec::new();
    for i in 0..6u32 {
        let mut hist = PrefixHistory::new([7; 32]);
        hist.append(&vec![50_000 + i; PAGE_TOKENS], &[]).unwrap();
        let id = match cache
            .publish_with_retention(
                &hist,
                &proposal(None, PAGE_TOKENS as u64, &[i], i, 0),
                RetentionRole::Endpoint,
                (i as u64) + 1,
            )
            .unwrap()
        {
            PublishResult::Created { id, .. } => id,
            other => panic!("unexpected {other:?}"),
        };
        ids.push(id);
    }
    let _ = cache.stats();

    // Mark the oldest 5 checkpoints as actively read through future fences 2..=6 while
    // `completed` stays at Fence(0); only `ids[5]` remains immediately evictable.
    for (idx, &id) in ids[..5].iter().enumerate() {
        cache.mark_used(id, Fence((idx as u64) + 2)).unwrap();
    }
    let _ = cache.stats();

    assert_eq!(cache.eviction_candidate(None, false), Some(ids[0]));
    assert_eq!(cache.eviction_candidate(None, true), Some(ids[5]));
    assert_eq!(
        cache.eviction_candidate_dedicated_page_pressure(None, true, None, true),
        Some((ids[5], 0))
    );

    // Mark `ids[5]` pending too -> immediate selection returns None without scanning pending nodes.
    cache.mark_used(ids[5], Fence(10)).unwrap();
    let _ = cache.stats();
    assert_eq!(cache.eviction_candidate(None, true), None);
    assert_eq!(
        cache.eviction_candidate_dedicated_page_pressure(None, true, None, false),
        None
    );

    // Advance fence to 3 -> `ids[0]` (fence 2) and `ids[1]` (fence 3) promote to immediate indexes.
    cache.advance_completed(Fence(3)).unwrap();
    let _ = cache.stats();
    assert_eq!(cache.eviction_candidate(None, true), Some(ids[0]));
    assert_eq!(
        cache.eviction_candidate_dedicated_page_pressure(None, true, None, true),
        Some((ids[0], 0))
    );

    // Bumping `ids[0]` again back to a future fence removes it from immediate indexes cleanly.
    cache.mark_used(ids[0], Fence(8)).unwrap();
    let _ = cache.stats();
    assert_eq!(cache.eviction_candidate(None, true), Some(ids[1]));
}

#[test]
#[ignore = "CPU release microbenchmark comparing indexed vs linear-scan eviction selection"]
fn bench_eviction_index_vs_linear_scan() {
    use std::hint::black_box;
    use std::time::Instant;

    const PAGE_TOKENS: usize = 64;
    println!(
        "| checkpoints | plain_linear_ns | plain_indexed_ns | plain_speedup | pressure_linear_ns | pressure_indexed_ns | pressure_speedup |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for n in [512usize, 1_024, 4_096, 8_192] {
        let mut cache = PrefixCheckpointCache::new(
            [7; 32],
            (n as u32) * 2 + 16,
            (n as u32) + 16,
            PAGE_TOKENS,
        )
        .unwrap();
        let mut next_page = 0u32;
        let mut next_snap = 0u32;
        // Build 2-node chains (single-child interior anchor -> page-bearing leaf) so half the
        // cache consists of compactable interior ancestors and half of page-bearing leaves.
        for chain in 0..(n / 2) {
            let mut hist = PrefixHistory::new([7; 32]);
            let tok = 100_000 + chain as u32;
            hist.append(&vec![tok; PAGE_TOKENS], &[]).unwrap();
            let p0 = next_page;
            next_page += 1;
            let s0 = next_snap;
            next_snap += 1;
            let anc = match cache
                .publish_with_retention(
                    &hist,
                    &proposal(None, PAGE_TOKENS as u64, &[p0], s0, 0),
                    RetentionRole::Anchor,
                    (chain as u64) * 2 + 1,
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected {other:?}"),
            };
            hist.append(&vec![tok + 1_000_000; PAGE_TOKENS], &[])
                .unwrap();
            let p1 = next_page;
            next_page += 1;
            let s1 = next_snap;
            next_snap += 1;
            let _ = cache
                .publish_with_retention(
                    &hist,
                    &proposal(Some(anc), (PAGE_TOKENS * 2) as u64, &[p1], s1, 0),
                    RetentionRole::Endpoint,
                    (chain as u64) * 2 + 2,
                )
                .unwrap();
        }
        let rank = RetentionRank {
            use_epoch: (n as u64) * 4,
            role: RetentionRole::Anchor,
            consumed_tokens: 256,
        };
        let iters = if n >= 4_096 { 2_000 } else { 8_000 };

        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(cache.eviction_candidate_with_priority(
                Some(rank),
                true,
                None,
                |_, _| (),
            ));
        }
        let plain_linear_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(cache.eviction_candidate_within_budget(Some(rank), true, None));
        }
        let plain_indexed_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

        let t2 = Instant::now();
        for _ in 0..iters {
            black_box(cache.eviction_candidate_with_priority(
                Some(rank),
                true,
                None,
                |node, role_preserving| {
                    let can_free_page =
                        node.child_count() == 0 && !node.tail_pages().is_empty();
                    (
                        !can_free_page,
                        node.protection_tier(),
                        node.retention_rank().use_epoch,
                        !role_preserving,
                    )
                },
            ));
        }
        let pressure_linear_ns = t2.elapsed().as_nanos() as f64 / iters as f64;

        let t3 = Instant::now();
        for _ in 0..iters {
            black_box(cache.eviction_candidate_dedicated_page_pressure(
                Some(rank),
                true,
                None,
                false,
            ));
        }
        let pressure_indexed_ns = t3.elapsed().as_nanos() as f64 / iters as f64;

        println!(
            "| {n} | {plain_linear_ns:.1} | {plain_indexed_ns:.1} | {:.1}x | {pressure_linear_ns:.1} | {pressure_indexed_ns:.1} | {:.1}x |",
            plain_linear_ns / plain_indexed_ns.max(0.1),
            pressure_linear_ns / pressure_indexed_ns.max(0.1),
        );
    }

    // Pending-fence backlog benchmark (`immediate = true` when 99% of evictable checkpoints
    // have `last_use > completed`, comparing a scan over `evictable` skipping pending entries
    // against the `immediate_evictable` / `immediate_page_leaves` indexed lookup).
    println!();
    println!(
        "| checkpoints (99% pending) | plain_skip_scan_ns | plain_immediate_idx_ns | plain_speedup | pressure_skip_scan_ns | pressure_immediate_idx_ns | pressure_speedup |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for n in [512usize, 1_024, 4_096, 8_192] {
        let mut cache = PrefixCheckpointCache::new(
            [7; 32],
            (n as u32) * 2 + 16,
            (n as u32) + 16,
            PAGE_TOKENS,
        )
        .unwrap();
        let mut next_page = 0u32;
        let mut next_snap = 0u32;
        let mut all_ids = Vec::with_capacity(n);
        for chain in 0..(n / 2) {
            let mut hist = PrefixHistory::new([7; 32]);
            let tok = 200_000 + chain as u32;
            hist.append(&vec![tok; PAGE_TOKENS], &[]).unwrap();
            let p0 = next_page;
            next_page += 1;
            let s0 = next_snap;
            next_snap += 1;
            let anc = match cache
                .publish_with_retention(
                    &hist,
                    &proposal(None, PAGE_TOKENS as u64, &[p0], s0, 0),
                    RetentionRole::Anchor,
                    (chain as u64) * 2 + 1,
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected {other:?}"),
            };
            hist.append(&vec![tok + 1_000_000; PAGE_TOKENS], &[])
                .unwrap();
            let p1 = next_page;
            next_page += 1;
            let s1 = next_snap;
            next_snap += 1;
            let leaf = match cache
                .publish_with_retention(
                    &hist,
                    &proposal(Some(anc), (PAGE_TOKENS * 2) as u64, &[p1], s1, 0),
                    RetentionRole::Endpoint,
                    (chain as u64) * 2 + 2,
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected {other:?}"),
            };
            all_ids.push((anc, leaf));
        }
        // Mark the oldest 99% of chains pending at Fence(5) while `completed == Fence(0)`.
        let pending_chains = (all_ids.len() * 99) / 100;
        for &(_, leaf) in &all_ids[..pending_chains] {
            cache.mark_used(leaf, Fence(5)).unwrap();
        }
        let rank = RetentionRank {
            use_epoch: (n as u64) * 4,
            role: RetentionRole::Anchor,
            consumed_tokens: 256,
        };
        let iters = if n >= 4_096 { 2_000 } else { 8_000 };

        let t0 = Instant::now();
        for _ in 0..iters {
            // Simulates the pre-index walk over `evictable` skipping `last_use > completed`.
            let found = cache
                .evictable
                .iter()
                .find_map(|&(_, _, id)| {
                    let node = &cache.nodes[&id];
                    (node.last_use.max(node.ready_after) <= cache.completed
                        && (node.retention_rank(), id.value()) < (rank, cache.next_id))
                    .then_some((id, 0u64))
                });
            black_box(found);
        }
        let plain_skip_ns = t0.elapsed().as_nanos() as f64 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(cache.eviction_candidate_within_budget(Some(rank), true, None));
        }
        let plain_imm_ns = t1.elapsed().as_nanos() as f64 / iters as f64;

        let t2 = Instant::now();
        for _ in 0..iters {
            let found = cache
                .evictable_page_leaves
                .iter()
                .find_map(|&(_, _, id)| {
                    let node = &cache.nodes[&id];
                    (node.last_use.max(node.ready_after) <= cache.completed
                        && (node.retention_rank(), id.value()) < (rank, cache.next_id))
                    .then_some((id, 0u64))
                });
            black_box(found);
        }
        let pressure_skip_ns = t2.elapsed().as_nanos() as f64 / iters as f64;

        let t3 = Instant::now();
        for _ in 0..iters {
            black_box(cache.eviction_candidate_dedicated_page_pressure(
                Some(rank),
                true,
                None,
                false,
            ));
        }
        let pressure_imm_ns = t3.elapsed().as_nanos() as f64 / iters as f64;

        println!(
            "| {n} | {plain_skip_ns:.1} | {plain_imm_ns:.1} | {:.1}x | {pressure_skip_ns:.1} | {pressure_imm_ns:.1} | {:.1}x |",
            plain_skip_ns / plain_imm_ns.max(0.1),
            pressure_skip_ns / pressure_imm_ns.max(0.1),
        );
    }
}

/// Independent reference implementation of the legacy 5-HashMap fixpoint for
/// `PrefixCheckpointCache::reclaimable_if_pinned` used as an oracle in randomized tests
/// and apples-to-apples CPU microbenchmarks.
pub(crate) fn reference_reclaimable_fixpoint(
    cache: &PrefixCheckpointCache,
    id: CheckpointId,
) -> Result<Reclaimable> {
    let chain = cache.chain(id)?;
    let pinned = |node: &Checkpoint| node.pins + u64::from(chain.contains(&node.id));
    let direct = |node: &Checkpoint| node.direct_pins + u64::from(chain.first() == Some(&node.id));
    let mut live: HashMap<CheckpointId, usize> = HashMap::new();
    let mut kids: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
    let mut parent: HashMap<CheckpointId, Option<CheckpointId>> = HashMap::new();
    for node in cache.nodes.values() {
        live.insert(node.id, node.child_count);
        parent.insert(node.id, node.parent);
        if let Some(up) = node.parent {
            kids.entry(up).or_default().push(node.id);
        }
    }
    let mut absorbed: HashMap<CheckpointId, Vec<CheckpointId>> = HashMap::new();
    let mut removed = HashSet::new();
    let mut out = Reclaimable::default();
    let mut work: Vec<_> = cache.nodes.keys().copied().collect();
    while let Some(next) = work.pop() {
        if removed.contains(&next) {
            continue;
        }
        let node = &cache.nodes[&next];
        if !node.ready {
            continue;
        }
        let children = live[&next];
        if pinned(node) == 0 && children == 0 {
            removed.insert(next);
            out.snapshots.push(node.snapshot);
            out.pages.extend_from_slice(&node.tail_pages);
            for from in absorbed.remove(&next).unwrap_or_default() {
                out.pages.extend_from_slice(&cache.nodes[&from].tail_pages);
            }
            if let Some(up) = parent[&next] {
                *live.get_mut(&up).unwrap() -= 1;
                work.push(up);
            }
        } else if direct(node) == 0 && children == 1 {
            let heir = kids[&next]
                .iter()
                .copied()
                .find(|child| !removed.contains(child) && parent[child] == Some(next))
                .unwrap();
            removed.insert(next);
            out.snapshots.push(node.snapshot);
            let mut moved = absorbed.remove(&next).unwrap_or_default();
            moved.push(next);
            absorbed.entry(heir).or_default().extend(moved);
            let up = parent[&next];
            parent.insert(heir, up);
            if let Some(up) = up {
                kids.entry(up).or_default().push(heir);
            }
        }
    }
    Ok(out)
}

#[test]
fn reclaimable_if_pinned_and_counts_match_reference_fixpoint_under_random_trees() {
    let mut rng = 0x5EED_FACE_CAFE_BABEu64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for trial in 0..120u32 {
        let mut cache = PrefixCheckpointCache::new([7; 32], 512, 128, 64).unwrap();
        let mut ids: Vec<(CheckpointId, Vec<u32>, u64)> = Vec::new();
        let mut next_page = 0u32;
        let mut next_snap = 0u32;
        let target_nodes = 8 + (next_u64() % 24) as usize;

        for step in 0..target_nodes {
            let ready_parents: Vec<usize> = ids
                .iter()
                .enumerate()
                .filter(|(_, (cid, _, _))| cache.checkpoint(*cid).is_ok_and(Checkpoint::ready))
                .map(|(idx, _)| idx)
                .collect();
            let parent_choice = if !ready_parents.is_empty() && (next_u64() % 100) < 75 {
                Some(ready_parents[(next_u64() as usize) % ready_parents.len()])
            } else {
                None
            };
            let (parent_id, mut tokens, parent_len) = match parent_choice {
                Some(idx) => {
                    let (pid, ref ptoks, plen) = ids[idx];
                    (Some(pid), ptoks.clone(), plen)
                }
                None => (None, Vec::new(), 0),
            };
            let add_pages = (next_u64() % 3) as usize; // 0, 1, or 2 new full pages
            let add_tokens = if add_pages == 0 {
                let rem = 64 - (parent_len % 64);
                if rem <= 1 {
                    64
                } else {
                    1 + (next_u64() % (rem - 1))
                }
            } else {
                (add_pages as u64) * 64
            };
            let salt = (trial as u32)
                .wrapping_mul(10_000)
                .wrapping_add(step as u32 * 100);
            for k in 0..add_tokens {
                tokens.push(salt.wrapping_add(k as u32));
            }
            let consumed = tokens.len() as u64;
            let needed_pages = (consumed / 64 - parent_len / 64) as usize;
            let tail_pages: Vec<PageId> = (0..needed_pages)
                .map(|_| {
                    let p = PageId(next_page);
                    next_page += 1;
                    p
                })
                .collect();
            let snap = SnapshotId(next_snap);
            next_snap += 1;
            let mut h = PrefixHistory::new([7; 32]);
            h.append(&tokens, &[]).unwrap();
            let ready_after = if (next_u64() % 5) == 0 {
                Fence(5)
            } else {
                Fence(0)
            };
            let id = match cache
                .publish_with_retention(
                    &h,
                    &Publication {
                        parent: parent_id,
                        consumed_tokens: consumed,
                        tail_pages,
                        snapshot: StateSnapshot {
                            id: snap,
                            consumed_tokens: consumed,
                        },
                        ready_after,
                    },
                    RetentionRole::Endpoint,
                    step as u64 + 1,
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected publish result {other:?}"),
            };
            ids.push((id, tokens, consumed));
        }

        // Apply random direct pins (including nested ancestor+descendant pins and double pins).
        for &(cid, _, _) in &ids {
            if cache.checkpoint(cid).unwrap().ready() && (next_u64() % 4) == 0 {
                cache.pin(cid).unwrap();
                if (next_u64() % 3) == 0 {
                    cache.pin(cid).unwrap();
                }
            }
        }
        // Perform a few random unpins/evictions to test mixed tree shapes and `direct_pinned` sync.
        for &(cid, _, _) in &ids {
            if cache.checkpoint(cid).is_ok_and(|n| n.direct_pin_count() > 0)
                && (next_u64() % 3) == 0
            {
                cache.unpin(cid).unwrap();
            }
        }
        let _ = cache.stats();

        for &(cid, _, _) in &ids {
            let expected = reference_reclaimable_fixpoint(&cache, cid).unwrap();
            let actual = cache.reclaimable_if_pinned(cid).unwrap();
            let (cnt_pages, cnt_snaps) = cache.reclaimable_counts_if_pinned(cid).unwrap();
            assert_eq!(
                sorted(actual.pages),
                sorted(expected.pages.clone()),
                "trial={trial} cid={cid:?} pages mismatch"
            );
            assert_eq!(
                sorted(actual.snapshots),
                sorted(expected.snapshots.clone()),
                "trial={trial} cid={cid:?} snapshots mismatch"
            );
            assert_eq!(
                (cnt_pages, cnt_snaps),
                (expected.pages.len(), expected.snapshots.len()),
                "trial={trial} cid={cid:?} counts mismatch"
            );
        }
        assert!(cache.reclaimable_if_pinned(CheckpointId::new(999_999)).is_err());
        assert!(
            cache
                .reclaimable_counts_if_pinned(CheckpointId::new(999_999))
                .is_err()
        );
    }
}

#[test]
fn reclaimable_if_pinned_and_counts_match_reference_fixpoint_under_moderate_random_trees() {
    let mut rng = 0xC0DE_CAFE_1234_5678u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    let mut scratch_surviving = HashMap::new();
    let mut scratch_reclaimable = Reclaimable::default();

    for (trial, &target_nodes) in [256usize, 320, 384, 448, 480, 512].iter().enumerate() {
        let mut cache = PrefixCheckpointCache::new(
            [11; 32],
            (target_nodes * 4) as u32,
            target_nodes as u32 + 16,
            64,
        )
        .unwrap();
        let mut ids: Vec<(CheckpointId, Vec<u32>, u64)> = Vec::with_capacity(target_nodes);
        let mut next_page = 0u32;
        let mut next_snap = 0u32;

        for step in 0..target_nodes {
            let ready_parents: Vec<usize> = ids
                .iter()
                .enumerate()
                .filter(|(_, (cid, _, _))| cache.checkpoint(*cid).is_ok_and(Checkpoint::ready))
                .map(|(idx, _)| idx)
                .collect();
            let parent_choice = if !ready_parents.is_empty() && (next_u64() % 100) < 82 {
                // Mix shallow wide branching and deep chains.
                let idx = if (next_u64() % 3) == 0 {
                    ready_parents[ready_parents.len().saturating_sub(1 + (next_u64() as usize % 8).min(ready_parents.len() - 1))]
                } else {
                    ready_parents[(next_u64() as usize) % ready_parents.len()]
                };
                Some(idx)
            } else {
                None
            };
            let (parent_id, mut tokens, parent_len) = match parent_choice {
                Some(idx) => {
                    let (pid, ref ptoks, plen) = ids[idx];
                    (Some(pid), ptoks.clone(), plen)
                }
                None => (None, Vec::new(), 0),
            };
            let add_pages = (next_u64() % 3) as usize;
            let add_tokens = if add_pages == 0 {
                let rem = 64 - (parent_len % 64);
                if rem <= 1 {
                    64
                } else {
                    1 + (next_u64() % (rem - 1))
                }
            } else {
                (add_pages as u64) * 64
            };
            let salt = ((trial as u32) + 1)
                .wrapping_mul(1_000_000)
                .wrapping_add((step as u32) * 512);
            for k in 0..add_tokens {
                tokens.push(salt.wrapping_add(k as u32));
            }
            let consumed = tokens.len() as u64;
            let needed_pages = (consumed / 64 - parent_len / 64) as usize;
            let tail_pages: Vec<PageId> = (0..needed_pages)
                .map(|_| {
                    let p = PageId(next_page);
                    next_page += 1;
                    p
                })
                .collect();
            let snap = SnapshotId(next_snap);
            next_snap += 1;
            let mut h = PrefixHistory::new([11; 32]);
            h.append(&tokens, &[]).unwrap();
            let ready_after = if (next_u64() % 12) == 0 {
                Fence(5)
            } else {
                Fence(0)
            };
            let id = match cache
                .publish_with_retention(
                    &h,
                    &Publication {
                        parent: parent_id,
                        consumed_tokens: consumed,
                        tail_pages,
                        snapshot: StateSnapshot {
                            id: snap,
                            consumed_tokens: consumed,
                        },
                        ready_after,
                    },
                    RetentionRole::Endpoint,
                    step as u64 + 1,
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected publish result {other:?}"),
            };
            ids.push((id, tokens, consumed));
        }

        // Apply random direct pins (including nested ancestor+descendant and double pins) + unpins.
        for &(cid, _, _) in &ids {
            if cache.checkpoint(cid).unwrap().ready() && (next_u64() % 8) == 0 {
                cache.pin(cid).unwrap();
                if (next_u64() % 3) == 0 {
                    cache.pin(cid).unwrap();
                }
            }
        }
        for &(cid, _, _) in &ids {
            if cache.checkpoint(cid).is_ok_and(|n| n.direct_pin_count() > 0)
                && (next_u64() % 3) == 0
            {
                cache.unpin(cid).unwrap();
            }
        }
        let _ = cache.stats();

        // Sample 24 evenly spaced + randomized nodes across each 256..=512-node tree and verify
        // full sorted set equality (not just counts) across both allocating and scratch-reusing APIs.
        let stride = (ids.len() / 16).max(1);
        let mut probe_indices: Vec<usize> = (0..ids.len()).step_by(stride).collect();
        for _ in 0..8 {
            probe_indices.push((next_u64() as usize) % ids.len());
        }
        for idx in probe_indices {
            let cid = ids[idx].0;
            let expected = reference_reclaimable_fixpoint(&cache, cid).unwrap();
            let expected_pages = sorted(expected.pages.clone());
            let expected_snaps = sorted(expected.snapshots.clone());

            let actual = cache.reclaimable_if_pinned(cid).unwrap();
            assert_eq!(
                sorted(actual.pages),
                expected_pages,
                "trial={trial} n={target_nodes} cid={cid:?} reclaimable pages mismatch"
            );
            assert_eq!(
                sorted(actual.snapshots),
                expected_snaps,
                "trial={trial} n={target_nodes} cid={cid:?} reclaimable snapshots mismatch"
            );

            cache
                .fill_reclaimable_if_pinned_with_scratch(
                    cid,
                    &mut scratch_surviving,
                    &mut scratch_reclaimable,
                )
                .unwrap();
            assert_eq!(
                sorted(scratch_reclaimable.pages.clone()),
                expected_pages,
                "trial={trial} n={target_nodes} cid={cid:?} scratch reclaimable pages mismatch"
            );
            assert_eq!(
                sorted(scratch_reclaimable.snapshots.clone()),
                expected_snaps,
                "trial={trial} n={target_nodes} cid={cid:?} scratch reclaimable snapshots mismatch"
            );

            let cnt_alloc = cache.reclaimable_counts_if_pinned(cid).unwrap();
            let cnt_scratch = cache
                .reclaimable_counts_if_pinned_with_scratch(cid, &mut scratch_surviving)
                .unwrap();
            assert_eq!(
                cnt_alloc,
                (expected_pages.len(), expected_snaps.len()),
                "trial={trial} n={target_nodes} cid={cid:?} counts mismatch"
            );
            assert_eq!(
                cnt_scratch,
                (expected_pages.len(), expected_snaps.len()),
                "trial={trial} n={target_nodes} cid={cid:?} scratch counts mismatch"
            );
        }
    }
}

#[test]
#[ignore]
fn bench_reclaimable_if_pinned_vs_reference_fixpoint() {
    use std::hint::black_box;
    use std::time::Instant;

    println!(
        "| checkpoints | pinned | unready | ref_fixpoint_ns | reclaim_alloc_ns | reclaim_scratch_ns | counts_alloc_ns | counts_scratch_ns | scratch_vs_alloc_counts |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|---:|---:|");

    for &n in &[512usize, 2_048, 4_096, 8_192] {
        let chains = n / 2;
        let mut cache = PrefixCheckpointCache::new([7; 32], (n * 4) as u32, n as u32 + 16, 64)
            .unwrap();
        let mut next_page = 0u32;
        let mut next_snap = 0u32;
        let mut leaves = Vec::with_capacity(chains);
        for chain in 0..chains {
            let mut h = PrefixHistory::new([7; 32]);
            let base = (chain as u32) * 256;
            let tokens: Vec<u32> = (0..128).map(|i| base + i).collect();
            h.append(&tokens, &[]).unwrap();
            let anc_p = PageId(next_page);
            next_page += 1;
            let anc_s = SnapshotId(next_snap);
            next_snap += 1;
            let anc = match cache
                .publish_with_retention(
                    &h,
                    &Publication {
                        parent: None,
                        consumed_tokens: 64,
                        tail_pages: vec![anc_p],
                        snapshot: StateSnapshot {
                            id: anc_s,
                            consumed_tokens: 64,
                        },
                        ready_after: Fence(0),
                    },
                    RetentionRole::Message,
                    (chain as u64) * 2 + 1,
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected {other:?}"),
            };
            let leaf_p = PageId(next_page);
            next_page += 1;
            let leaf_s = SnapshotId(next_snap);
            next_snap += 1;
            let ready_after = if chain < 8 { Fence(5) } else { Fence(0) };
            let leaf = match cache
                .publish_with_retention(
                    &h,
                    &Publication {
                        parent: Some(anc),
                        consumed_tokens: 128,
                        tail_pages: vec![leaf_p],
                        snapshot: StateSnapshot {
                            id: leaf_s,
                            consumed_tokens: 128,
                        },
                        ready_after,
                    },
                    RetentionRole::Endpoint,
                    (chain as u64) * 2 + 2,
                )
                .unwrap()
            {
                PublishResult::Created { id, .. } => id,
                other => panic!("unexpected {other:?}"),
            };
            leaves.push(leaf);
        }
        let pinned_count = 64usize.min(leaves.len().saturating_sub(16));
        for &leaf in &leaves[8..8 + pinned_count] {
            cache.pin(leaf).unwrap();
        }
        let target = *leaves.last().unwrap();
        let ref_res = reference_reclaimable_fixpoint(&cache, target).unwrap();
        let new_res = cache.reclaimable_if_pinned(target).unwrap();
        let new_counts = cache.reclaimable_counts_if_pinned(target).unwrap();
        assert_eq!(new_res.pages.len(), ref_res.pages.len());
        assert_eq!(new_res.snapshots.len(), ref_res.snapshots.len());
        assert_eq!(new_counts, (ref_res.pages.len(), ref_res.snapshots.len()));

        let ref_iters = if n >= 4_096 { 200 } else { 800 };
        let t0 = Instant::now();
        for _ in 0..ref_iters {
            black_box(reference_reclaimable_fixpoint(&cache, target).unwrap());
        }
        let ref_ns = t0.elapsed().as_nanos() as f64 / ref_iters as f64;

        let new_iters = if n >= 4_096 { 1_000 } else { 4_000 };
        let t1 = Instant::now();
        for _ in 0..new_iters {
            black_box(cache.reclaimable_if_pinned(target).unwrap());
        }
        let new_ns = t1.elapsed().as_nanos() as f64 / new_iters as f64;

        let mut surviving_scratch = HashMap::new();
        let mut reclaim_scratch = Reclaimable::default();
        // Prime scratch buffers once so steady-state measures zero-alloc reuse.
        cache
            .fill_reclaimable_if_pinned_with_scratch(
                target,
                &mut surviving_scratch,
                &mut reclaim_scratch,
            )
            .unwrap();
        assert_eq!(reclaim_scratch.pages.len(), ref_res.pages.len());
        assert_eq!(reclaim_scratch.snapshots.len(), ref_res.snapshots.len());
        let t1s = Instant::now();
        for _ in 0..new_iters {
            cache
                .fill_reclaimable_if_pinned_with_scratch(
                    target,
                    &mut surviving_scratch,
                    &mut reclaim_scratch,
                )
                .unwrap();
            black_box((reclaim_scratch.pages.len(), reclaim_scratch.snapshots.len()));
        }
        let new_scratch_ns = t1s.elapsed().as_nanos() as f64 / new_iters as f64;

        let cnt_iters = 5_000;
        let t2 = Instant::now();
        for _ in 0..cnt_iters {
            black_box(cache.reclaimable_counts_if_pinned(target).unwrap());
        }
        let cnt_ns = t2.elapsed().as_nanos() as f64 / cnt_iters as f64;

        let t2s = Instant::now();
        for _ in 0..cnt_iters {
            black_box(
                cache
                    .reclaimable_counts_if_pinned_with_scratch(target, &mut surviving_scratch)
                    .unwrap(),
            );
        }
        let cnt_scratch_ns = t2s.elapsed().as_nanos() as f64 / cnt_iters as f64;

        println!(
            "| {n} | {pinned_count} | 8 | {ref_ns:.1} | {new_ns:.1} | {new_scratch_ns:.1} | {cnt_ns:.1} | {cnt_scratch_ns:.1} | {:.2}x |",
            cnt_ns / cnt_scratch_ns.max(0.1),
        );
    }
}

#[test]
fn owned_id_set_dense_sparse_fallback_and_publish_rollback_are_atomic() {
    // Verify sparse fallback on synthetic capacities above `DENSE_OWNED_BITSET_LIMIT`
    // without allocating giant bitsets, and exact bitset behavior on dense pools.
    for &(page_cap, snap_cap, expect_sparse_pages) in &[
        (16u32, 8u32, false),
        (DENSE_OWNED_BITSET_LIMIT, 64, false),
        (DENSE_OWNED_BITSET_LIMIT + 1, DENSE_OWNED_BITSET_LIMIT + 1, true),
        (u32::MAX, u32::MAX, true),
    ] {
        let mut cache = PrefixCheckpointCache::new([7; 32], page_cap, snap_cap, 64).unwrap();
        assert_eq!(
            matches!(cache.owned_pages, OwnedIdSet::Sparse(_)),
            expect_sparse_pages,
            "page_cap={page_cap}"
        );
        let h = history(3, 0);
        // 1. Intra-proposal duplicate page must roll back earlier marked page 0.
        assert!(cache.publish(&h, &proposal(None, 128, &[0, 0], 0, 0)).is_err());
        assert_eq!(cache.stats().owned_pages, 0);
        assert!(!cache.owned_pages.contains(&PageId(0)));

        // 2. Out-of-capacity second page must roll back page 0.
        if page_cap < u32::MAX {
            assert!(
                cache
                    .publish(&h, &proposal(None, 128, &[0, page_cap], 0, 0))
                    .is_err()
            );
            assert_eq!(cache.stats().owned_pages, 0);
            assert!(!cache.owned_pages.contains(&PageId(0)));
        }

        // 3. Out-of-capacity snapshot after valid tail pages must roll back all tail pages.
        if snap_cap < u32::MAX {
            assert!(
                cache
                    .publish(&h, &proposal(None, 128, &[0, 1], snap_cap, 0))
                    .is_err()
            );
            assert_eq!(cache.stats().owned_pages, 0);
            assert!(!cache.owned_pages.contains(&PageId(0)));
            assert!(!cache.owned_pages.contains(&PageId(1)));
        }

        // 4. Valid publication succeeds and owns [0, 1] + snapshot 0.
        let id = created(&mut cache, &h, &proposal(None, 128, &[0, 1], 0, 0));
        assert_eq!(cache.stats().owned_pages, 2);
        assert_eq!(cache.stats().owned_snapshots, 1);

        // 5. Already-owned snapshot with fresh pages must roll back [2, 3].
        let h2 = history(2, 10_000);
        assert!(cache.publish(&h2, &proposal(None, 128, &[2, 3], 0, 0)).is_err());
        assert_eq!(cache.stats().owned_pages, 2);
        assert!(!cache.owned_pages.contains(&PageId(2)));
        assert!(!cache.owned_pages.contains(&PageId(3)));

        // 6. Existing prefix hit with fresh pages [4, 5] & fresh snap 1 rolls back [4, 5].
        let res = cache
            .publish(&h, &proposal(None, 128, &[4, 5], 1, 0))
            .unwrap();
        assert_eq!(res, PublishResult::Existing { id, ready: true });
        assert_eq!(cache.stats().owned_pages, 2);
        assert_eq!(cache.stats().owned_snapshots, 1);
        assert!(!cache.owned_pages.contains(&PageId(4)));
        assert!(!cache.owned_pages.contains(&PageId(5)));

        // 7. Exhausted `next_id` rolls back speculative page marks.
        cache.next_id = u64::MAX;
        assert!(cache.publish(&h2, &proposal(None, 128, &[6, 7], 2, 0)).is_err());
        assert_eq!(cache.stats().owned_pages, 2);
        assert!(!cache.owned_pages.contains(&PageId(6)));
        assert!(!cache.owned_pages.contains(&PageId(7)));
    }

    // 8. `OwnedIdSet::Bitset::insert` returns `false` without panicking on out-of-range word IDs.
    let mut dense = OwnedIdSet::<PageId>::with_capacity(16);
    assert!(dense.insert(PageId(0)));
    assert!(!dense.insert(PageId(0)));
    assert!(!dense.insert(PageId(64)));
    assert!(!dense.insert(PageId(u32::MAX)));
    assert_eq!(dense.len(), 1);
    assert!(dense.contains(&PageId(0)));
    assert!(!dense.contains(&PageId(64)));
}

#[test]
fn inline_single_child_deep_chain_and_overlay_branch_transitions_match_invariants() {
    // 1. Deep linear chain (depth 24 > 16-entry inline page_chain buffer): `children` map
    //    must stay completely empty while every `only_child`, `page_chain`, `pin`, `unpin`,
    //    and `mark_used` call succeeds with zero drift.
    let mut cache = PrefixCheckpointCache::new([7; 32], 256, 128, 64).unwrap();
    let mut h = PrefixHistory::new([7; 32]);
    let mut parent = None;
    let mut chain_ids = Vec::new();
    for step in 0..24u32 {
        let seg: Vec<u32> = (0..64).map(|k| step * 1_000 + k).collect();
        h.append(&seg, &[]).unwrap();
        let consumed = (step as u64 + 1) * 64;
        let id = created(
            &mut cache,
            &h,
            &proposal(parent, consumed, &[step], step, 0),
        );
        chain_ids.push(id);
        parent = Some(id);
    }
    assert!(
        cache.children.is_empty(),
        "pure linear chain must keep branched children map empty"
    );
    let deep_leaf = *chain_ids.last().unwrap();
    let expected_pages: Vec<PageId> = (0..24u32).map(PageId).collect();
    assert_eq!(cache.page_chain(deep_leaf).unwrap(), expected_pages);
    cache.pin(deep_leaf).unwrap();
    cache.touch_hit(deep_leaf, 10).unwrap();
    cache.touch_hit(deep_leaf, 10).unwrap(); // idempotent hit at same evicted_checkpoints
    cache.mark_used(deep_leaf, Fence(3)).unwrap();
    cache.unpin(deep_leaf).unwrap();
    let _ = cache.stats();

    // 2. Branch transitions 1 -> 2 -> 3 -> 2 -> 1 -> 0 on root + compaction + EvictionOverlay parity.
    let root = chain_ids[0];
    let mut b2 = history(1, 0);
    b2.append(&[500_000; 64], &[]).unwrap();
    let c2 = created(&mut cache, &b2, &proposal(Some(root), 128, &[100], 100, 0));
    assert_eq!(cache.children.get(&root).map(Vec::len), Some(2));
    assert_eq!(cache.nodes[&root].only_child, None);

    let mut b3 = history(1, 0);
    b3.append(&[600_000; 64], &[]).unwrap();
    let c3 = created(&mut cache, &b3, &proposal(Some(root), 128, &[101], 101, 0));
    assert_eq!(cache.children.get(&root).map(Vec::len), Some(3));
    let _ = cache.stats();

    // Compact an interior node on chain 1 (`chain_ids[1]` -> `chain_ids[2]` under branched `root`).
    cache.advance_completed(Fence(10)).unwrap();
    let compacted_under_branch = cache.evict_checkpoint(chain_ids[1]).unwrap();
    assert_eq!(compacted_under_branch.heir, Some(chain_ids[2]));
    assert!(cache.children[&root].contains(&chain_ids[2]));
    assert!(!cache.children[&root].contains(&chain_ids[1]));
    let _ = cache.stats();

    // Exercise EvictionOverlay across both branched (root) and inline single-child chains.
    let mut sim_cache = cache.clone();
    sim_cache.advance_completed(Fence(10)).unwrap();
    let mut overlay = EvictionOverlay::new(&sim_cache);
    let catalog = EvictableCatalog::build(&sim_cache);
    let mut ref_cache = sim_cache.clone();
    for _ in 0..8 {
        let ov_victim = overlay.select_victim(
            Some(&catalog),
            None,
            None,
            PageReleaseMode::None,
            |_| false,
        );
        let ref_victim = ref_cache.eviction_candidate(None, true).map(|id| (id, 0));
        assert_eq!(ov_victim, ref_victim);
        let Some((vid, _)) = ov_victim else { break };
        let ov_ev = overlay.evict_immediate(vid).unwrap();
        let ref_ev = ref_cache.evict_checkpoint(vid).unwrap();
        let ov_pages: Vec<PageId> = ov_ev
            .freed_page_slices
            .iter()
            .flat_map(|s| s.iter().copied())
            .collect();
        assert_eq!(ov_ev.snapshot, ref_ev.snapshot);
        assert_eq!(sorted(ov_pages), sorted(ref_ev.pages));
    }

    // Retire c3 then c2 -> `root` drops 3 -> 2 -> 1 (back to inline `only_child`, removed from `children`).
    cache.evict_checkpoint(c3).unwrap();
    assert_eq!(cache.children.get(&root).map(Vec::len), Some(2));
    cache.evict_checkpoint(c2).unwrap();
    assert!(!cache.children.contains_key(&root));
    assert_eq!(cache.nodes[&root].only_child, Some(chain_ids[2]));
    let _ = cache.stats();

    // `evict_all_unpinned` drains the entire unpinned cache while preserving a pinned sub-branch.
    cache.pin(chain_ids[10]).unwrap();
    let report = cache.evict_all_unpinned();
    assert!(report.snapshots_scheduled > 0);
    assert!(cache.checkpoint(chain_ids[10]).is_ok());
    let _ = cache.stats();
    cache.unpin(chain_ids[10]).unwrap();
    let final_report = cache.evict_all_unpinned();
    assert!(final_report.snapshots_scheduled > 0);
    assert_eq!(cache.stats().published_checkpoints, 0);
    assert!(cache.children.is_empty());
}

#[test]
#[ignore]
fn bench_prefix_cache_c1024_lifecycle_and_overlay() {
    use std::hint::black_box;
    use std::time::Instant;

    // C1024/C2048 per-rank geometry: 369,548 KV pages, 8,192 snapshots, 128 tok/page,
    // 1 shared 17,792-tok system anchor + 2,048 2-turn multi-turn conversations (~4,097 checkpoints).
    const PAGE_CAP: u32 = 369_548;
    const SNAP_CAP: u32 = 8_192;
    const PAGE_TOKENS: usize = 128;
    const SYS_TOKENS: usize = 17_792; // 139 pages
    const SESSIONS: usize = 2_048;

    let mut sys_hist = PrefixHistory::new([7; 32]);
    let sys_tokens: Vec<u32> = (1..=SYS_TOKENS as u32).collect();
    sys_hist.append(&sys_tokens, &[]).unwrap();

    // Pre-build session histories outside timing so benchmark measures PrefixCheckpointCache only.
    let mut session_turn1: Vec<PrefixHistory> = Vec::with_capacity(SESSIONS);
    let mut session_turn2: Vec<PrefixHistory> = Vec::with_capacity(SESSIONS);
    for s in 0..SESSIONS {
        let mut h = sys_hist.clone();
        let t1: Vec<u32> = (0..256u32)
            .map(|j| 1_000_000 + (s as u32) * 4_096 + j)
            .collect();
        h.append(&t1, &[]).unwrap();
        session_turn1.push(h.clone());
        let t2: Vec<u32> = (0..256u32)
            .map(|j| 1_000_000 + (s as u32) * 4_096 + 1_024 + j)
            .collect();
        h.append(&t2, &[]).unwrap();
        session_turn2.push(h);
    }
    let mut cold_miss = PrefixHistory::new([7; 32]);
    cold_miss
        .append(&(9_000_000..9_017_792u32).collect::<Vec<_>>(), &[])
        .unwrap();

    // 1. Populate 4,097-checkpoint cache and measure publish throughput.
    let t_pub = Instant::now();
    let mut cache = PrefixCheckpointCache::new([7; 32], PAGE_CAP, SNAP_CAP, PAGE_TOKENS).unwrap();
    let mut next_page = 0u32;
    let mut next_snap = 0u32;
    let sys_pages: Vec<PageId> = (0..139u32)
        .map(|_| {
            let p = PageId(next_page);
            next_page += 1;
            p
        })
        .collect();
    let sys_id = cache
        .publish_with_retention(
            &sys_hist,
            &Publication {
                parent: None,
                consumed_tokens: SYS_TOKENS as u64,
                tail_pages: sys_pages,
                snapshot: StateSnapshot {
                    id: SnapshotId(next_snap),
                    consumed_tokens: SYS_TOKENS as u64,
                },
                ready_after: Fence(0),
            },
            RetentionRole::Anchor,
            1,
        )
        .unwrap()
        .id();
    next_snap += 1;

    let mut leaf_ids = Vec::with_capacity(SESSIONS);
    for s in 0..SESSIONS {
        let p1_pages = vec![PageId(next_page), PageId(next_page + 1)];
        next_page += 2;
        let t1_id = cache
            .publish_with_retention(
                &session_turn1[s],
                &Publication {
                    parent: Some(sys_id),
                    consumed_tokens: (SYS_TOKENS + 256) as u64,
                    tail_pages: p1_pages,
                    snapshot: StateSnapshot {
                        id: SnapshotId(next_snap),
                        consumed_tokens: (SYS_TOKENS + 256) as u64,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Message,
                (s as u64) * 2 + 2,
            )
            .unwrap()
            .id();
        next_snap += 1;

        let p2_pages = vec![PageId(next_page), PageId(next_page + 1)];
        next_page += 2;
        let t2_id = cache
            .publish_with_retention(
                &session_turn2[s],
                &Publication {
                    parent: Some(t1_id),
                    consumed_tokens: (SYS_TOKENS + 512) as u64,
                    tail_pages: p2_pages,
                    snapshot: StateSnapshot {
                        id: SnapshotId(next_snap),
                        consumed_tokens: (SYS_TOKENS + 512) as u64,
                    },
                    ready_after: Fence(0),
                },
                RetentionRole::Endpoint,
                (s as u64) * 2 + 3,
            )
            .unwrap()
            .id();
        next_snap += 1;
        leaf_ids.push(t2_id);
    }
    let publish_ms = t_pub.elapsed().as_secs_f64() * 1e3;

    // 2. Mixed warm-hit + cold-miss lookup throughput (4,096 lookups).
    let t_lkp = Instant::now();
    for i in 0..4_096usize {
        let h = if i % 6 == 0 {
            &cold_miss
        } else {
            &session_turn2[i % SESSIONS]
        };
        black_box(cache.lookup(black_box(h)).unwrap().consumed_tokens);
    }
    let lookup_us = t_lkp.elapsed().as_secs_f64() * 1e6 / 4_096.0;

    // 3. Pin + touch_hit + mark_used + unpin wave cycles (4,096 cycles).
    let t_wave = Instant::now();
    for i in 0..4_096usize {
        let id = leaf_ids[i % SESSIONS];
        let epoch = cache.new_use_epoch().unwrap();
        cache.pin(id).unwrap();
        cache.touch_hit(id, epoch).unwrap();
        cache.mark_used(id, Fence((i as u64) / 64 + 1)).unwrap();
        cache.unpin(id).unwrap();
    }
    let wave_us = t_wave.elapsed().as_secs_f64() * 1e6 / 4_096.0;
    cache.advance_completed(Fence(10_000)).unwrap();

    // 4. EvictableCatalog::build + 200 multi-victim EvictionOverlay quotes (8 victims each).
    let t_ov = Instant::now();
    let catalog = EvictableCatalog::build(&cache);
    for _ in 0..200 {
        let mut ov = EvictionOverlay::new(&cache);
        for _ in 0..8 {
            let (vid, _) = ov
                .select_victim(Some(&catalog), None, None, PageReleaseMode::None, |_| false)
                .unwrap();
            black_box(ov.evict_immediate(vid).unwrap().snapshot);
        }
    }
    let overlay_us = t_ov.elapsed().as_secs_f64() * 1e6 / 200.0;

    // 5. Evict 1,024 checkpoints + advance_completed page release.
    let mut evict_cache = cache.clone();
    let t_ev = Instant::now();
    let rep = evict_cache.evict(EvictionTarget {
        pages: 0,
        snapshots: 1_024,
    });
    let upd = evict_cache.advance_completed(Fence(10_000)).unwrap();
    black_box((rep.snapshots_scheduled, upd.reusable.pages.len()));
    let evict_ms = t_ev.elapsed().as_secs_f64() * 1e3;

    // 6. evict_all_unpinned on 4,097 checkpoints with 64 pinned branches.
    let mut drain_cache = cache.clone();
    for &id in &leaf_ids[..64] {
        drain_cache.pin(id).unwrap();
    }
    let t_drain = Instant::now();
    let drain_rep = drain_cache.evict_all_unpinned();
    black_box(drain_rep.snapshots_scheduled);
    let drain_ms = t_drain.elapsed().as_secs_f64() * 1e3;

    println!(
        "BENCH_PREFIX_CACHE_C1024 publish_4097_ms={publish_ms:.3} lookup_us={lookup_us:.3} wave_pin_touch_mark_unpin_us={wave_us:.3} overlay_8v_us={overlay_us:.3} evict_1024_ms={evict_ms:.3} evict_all_unpinned_ms={drain_ms:.3}"
    );
}
