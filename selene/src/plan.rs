/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! One source per restore: longest match, then closest copy level.

use std::cmp::Reverse;

use crate::levels::Level;
use crate::{Error, History, PrefixKey, Result};

/// Whose cache a prefix belongs to. It is checked by the sources; the plan carries
/// it so every part is validated against the same identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Identity {
    pub model: [u8; 32],
    pub layout: [u8; 16],
}

/// Names a place that holds records: a local tier, a neighbour or a manager.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SourceId(pub u64);

/// One record of a candidate's chain: its key and the pages of its own tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainNode {
    pub key: PrefixKey,
    pub tail_pages: usize,
}

/// A source that can supply the pages from `begin_tokens` to the endpoint `key`
/// and the endpoint's row, from a local tier or from a pool lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub level: Level,
    pub source: SourceId,
    pub key: PrefixKey,
    /// The first token this candidate supplies, exact, not necessarily page aligned.
    pub begin_tokens: u64,
    /// Pages of `nodes[0]`'s tail before the page that holds `begin_tokens`.
    pub skip_pages: usize,
    /// Records from the one holding `begin_tokens` up to the endpoint, ascending.
    pub nodes: Vec<ChainNode>,
}

/// What the plan is built for.
pub struct Request<'a> {
    pub history: &'a dyn History,
    pub identity: &'a Identity,
    pub page_tokens: u64,
    /// Tokens already in GPU memory.
    pub resident: u64,
    /// The endpoint must be strictly below this.
    pub before: u64,
}

/// One source's share of the restore.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub level: Level,
    pub source: SourceId,
    /// The first token this part supplies.
    pub begin_tokens: u64,
    /// The last record's key; the part supplies the tokens before it.
    pub end: PrefixKey,
    /// Pages of the first record in `chain` to skip.
    pub first_page: usize,
    /// Offset into the ticket's pages where this part's pages go.
    pub dest_page: usize,
    pub pages: usize,
    /// Whether this part fetches the endpoint's continuation row.
    pub row: bool,
    /// Keys of the records read, ascending, each verified against the history.
    pub chain: Vec<PrefixKey>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub identity: Identity,
    pub resident: u64,
    pub part: Part,
}
impl Plan {
    pub fn endpoint(&self) -> PrefixKey {
        self.part.end
    }
    pub fn pages(&self) -> usize {
        self.part.pages
    }
    pub fn validate(&self, history: &dyn History, page_tokens: u64) -> Result<()> {
        let part = &self.part;
        let expected =
            (part.end.consumed_tokens / page_tokens).checked_sub(self.resident / page_tokens);
        if part.begin_tokens != self.resident
            || part.dest_page != 0
            || !part.row
            || expected != Some(part.pages as u64)
            || part.end.consumed_tokens <= self.resident
        {
            return Err(Error::new("restore source is inconsistent"));
        }
        let Some((last, prefix)) = part.chain.split_last() else {
            return Err(Error::new("restore source is inconsistent"));
        };
        if *last != part.end
            || history.key_at(part.end.consumed_tokens) != Some(part.end)
            || prefix
                .iter()
                .any(|key| history.key_at(key.consumed_tokens) != Some(*key))
        {
            return Err(Error::new("restore source is inconsistent"));
        }
        Ok(())
    }
}

#[inline]
fn candidate_eligible(request: &Request, candidate: &Candidate) -> bool {
    candidate.level != Level::ThisGpu
        && candidate.begin_tokens <= request.resident
        && candidate.key.consumed_tokens > request.resident
        && candidate.key.consumed_tokens < request.before
}

#[inline]
fn candidate_rank(candidate: &Candidate) -> (Reverse<u64>, usize, u64) {
    (
        Reverse(candidate.key.consumed_tokens),
        candidate.level as usize,
        candidate.source.0,
    )
}

pub fn plan(request: &Request, candidates: &[Candidate]) -> Option<Plan> {
    // Fast path: locate the highest-ranked eligible candidate in one O(N) header
    // pass without validating dominated candidates or allocating. Preserves exact
    // `Iterator::min_by_key` tie-breaking (earliest index wins on equal rank).
    let mut best: Option<((Reverse<u64>, usize, u64), usize)> = None;
    let mut eligible_count = 0usize;
    for (idx, candidate) in candidates.iter().enumerate() {
        if !candidate_eligible(request, candidate) {
            continue;
        }
        eligible_count += 1;
        let rank = candidate_rank(candidate);
        if best.is_none_or(|(best_rank, _)| rank < best_rank) {
            best = Some((rank, idx));
        }
    }
    let (_, best_idx) = best?;
    let source = if valid(request, &candidates[best_idx]) {
        &candidates[best_idx]
    } else if eligible_count <= 1 {
        return None;
    } else {
        // Fallback when the top-ranked hint is stale or structurally invalid:
        // rank remaining eligible candidates in strict best-first order and
        // return the first one that validates. Keep small fanout (<= 16
        // remaining eligible hints) stack-allocated so stale top hints do not
        // allocate on typical candidate sets.
        const SMALL_FALLBACK_CAP: usize = 16;
        let rem = eligible_count - 1;
        let winner = if rem <= SMALL_FALLBACK_CAP {
            let mut order = [((Reverse(0_u64), 0_usize, 0_u64), 0_usize); SMALL_FALLBACK_CAP];
            let mut len = 0_usize;
            for (idx, candidate) in candidates.iter().enumerate() {
                if idx != best_idx && candidate_eligible(request, candidate) {
                    order[len] = (candidate_rank(candidate), idx);
                    len += 1;
                }
            }
            debug_assert_eq!(len, rem);
            order[..len].sort_unstable();
            order[..len]
                .iter()
                .find(|&&(_, idx)| valid(request, &candidates[idx]))?
                .1
        } else {
            let mut order: Vec<((Reverse<u64>, usize, u64), usize)> = Vec::with_capacity(rem);
            for (idx, candidate) in candidates.iter().enumerate() {
                if idx != best_idx && candidate_eligible(request, candidate) {
                    order.push((candidate_rank(candidate), idx));
                }
            }
            order.sort_unstable();
            order
                .into_iter()
                .find(|&(_, idx)| valid(request, &candidates[idx]))?
                .1
        };
        &candidates[winner]
    };
    Some(Plan {
        identity: request.identity.clone(),
        resident: request.resident,
        part: part(request, source, request.resident, 0, true),
    })
}

/// Validates page-chaining and strict token ascent across `c.nodes` in a single
/// zero-allocation pass, returning the starting page of `c.nodes[0]`'s tail.
#[inline]
fn chain_first_start(page_tokens: u64, c: &Candidate) -> Option<usize> {
    let first = c.nodes.first()?;
    let mut prev_tokens = first.key.consumed_tokens;
    let mut prev_end = (prev_tokens / page_tokens) as usize;
    let first_start = prev_end.checked_sub(first.tail_pages)?;
    for node in &c.nodes[1..] {
        let tokens = node.key.consumed_tokens;
        if prev_tokens >= tokens {
            return None;
        }
        let end = (tokens / page_tokens) as usize;
        let start = end.checked_sub(node.tail_pages)?;
        if prev_end != start {
            return None;
        }
        prev_tokens = tokens;
        prev_end = end;
    }
    Some(first_start)
}

/// A candidate is a hint: its keys must be the history's and its records must
/// chain page by page from the page holding `begin_tokens` to the endpoint.
fn valid(request: &Request, c: &Candidate) -> bool {
    let pt = request.page_tokens;
    let end = c.key.consumed_tokens;
    if c.level == Level::ThisGpu
        || c.begin_tokens > end
        || end > request.history.token_count()
        || c.nodes.last().is_none_or(|node| node.key != c.key)
    {
        return false;
    }
    let Some(first_start) = chain_first_start(pt, c) else {
        return false;
    };
    // Intentionally uses `checked_add` rather than wrapping addition so a
    // malformed candidate with `skip_pages` near `usize::MAX` fails closed
    // even if `first_start.wrapping_add(skip_pages)` would wrap to `begin_tokens / pt`.
    if first_start.checked_add(c.skip_pages) != Some((c.begin_tokens / pt) as usize) {
        return false;
    }
    // Check the endpoint key first to reject stale/foreign hints in one lookup,
    // then verify preceding chain nodes without re-querying the endpoint.
    let last_idx = c.nodes.len() - 1;
    if request.history.key_at(end) != Some(c.key) {
        return false;
    }
    c.nodes[..last_idx]
        .iter()
        .all(|n| request.history.key_at(n.key.consumed_tokens) == Some(n.key))
}

/// The part reading `c` from token `begin`, which `c` must cover.
///
/// Precondition: `c` was accepted by `valid(request, c)` (so `c.nodes` is
/// non-empty, strictly ascending in `consumed_tokens`, page-chained with valid
/// `tail_pages <= end_page`, and starts at `first_start <= c.begin_tokens / pt`)
/// and `c.begin_tokens <= begin <= c.key.consumed_tokens`.
fn part(request: &Request, c: &Candidate, begin: u64, dest_page: usize, row: bool) -> Part {
    let pt = request.page_tokens;
    let start = (begin / pt) as usize;
    let end_page = (c.key.consumed_tokens / pt) as usize;
    // `c.nodes` is strictly ascending by `consumed_tokens` (and thus non-decreasing
    // by `consumed_tokens / pt`): binary search for the first record holding `start`,
    // falling back to the endpoint record for row-only tails.
    let first = c
        .nodes
        .partition_point(|n| (n.key.consumed_tokens / pt) as usize <= start)
        .min(c.nodes.len() - 1);
    let first_node = &c.nodes[first];
    let first_page_end = (first_node.key.consumed_tokens / pt) as usize;
    debug_assert!(
        first_node.tail_pages <= first_page_end,
        "validated candidate tail_pages ({}) exceeds node end page ({first_page_end})",
        first_node.tail_pages
    );
    let first_start = first_page_end - first_node.tail_pages;
    debug_assert!(
        first_start <= start,
        "validated candidate first_start ({first_start}) exceeds start page ({start})"
    );
    debug_assert!(
        start <= end_page,
        "validated candidate start page ({start}) exceeds end page ({end_page})"
    );
    Part {
        level: c.level,
        source: c.source,
        begin_tokens: begin,
        end: c.key,
        first_page: start - first_start,
        dest_page,
        pages: end_page - start,
        row,
        chain: c.nodes[first..].iter().map(|n| n.key).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TestHistory;
    struct Fixture {
        history: TestHistory,
        identity: Identity,
    }
    impl Fixture {
        fn new() -> Self {
            let mut history = TestHistory::new([7; 32]);
            history
                .append(&(0..2000).collect::<Vec<u32>>(), &[])
                .unwrap();
            Self {
                history,
                identity: Identity {
                    model: [7; 32],
                    layout: [1; 16],
                },
            }
        }
        fn candidate(&self, level: Level, source: u64, ends: &[u64]) -> Candidate {
            let mut previous = 0;
            let nodes = ends
                .iter()
                .map(|end| {
                    let tail_pages = (*end / 16 - previous) as usize;
                    previous = *end / 16;
                    ChainNode {
                        key: self.history.key_at(*end).unwrap(),
                        tail_pages,
                    }
                })
                .collect();
            Candidate {
                level,
                source: SourceId(source),
                key: self.history.key_at(*ends.last().unwrap()).unwrap(),
                begin_tokens: 0,
                skip_pages: 0,
                nodes,
            }
        }
        fn request(&self, resident: u64) -> Request<'_> {
            Request {
                history: &self.history,
                identity: &self.identity,
                page_tokens: 16,
                resident,
                before: 2001,
            }
        }
    }
    #[test]
    fn longest_match_wins_then_closest_level_and_stable_source() {
        let f = Fixture::new();
        let candidates = [
            f.candidate(Level::HostDram, 1, &[800]),
            f.candidate(Level::RemoteNvme, 2, &[1600]),
        ];
        assert_eq!(
            plan(&f.request(0), &candidates).unwrap().part.source,
            SourceId(2)
        );
        let candidates = [
            f.candidate(Level::HostNvme, 3, &[1600]),
            f.candidate(Level::HostDram, 2, &[1600]),
            f.candidate(Level::HostDram, 1, &[1600]),
        ];
        assert_eq!(
            plan(&f.request(0), &candidates).unwrap().part.source,
            SourceId(1)
        );
    }
    #[test]
    fn a_resident_prefix_can_start_inside_a_record() {
        let f = Fixture::new();
        let c = f.candidate(Level::HostDram, 1, &[640, 1600]);
        let p = plan(&f.request(800), &[c]).unwrap();
        p.validate(&f.history, 16).unwrap();
        assert_eq!(
            (p.part.first_page, p.pages(), p.part.dest_page),
            (10, 50, 0)
        );
        assert_eq!(p.part.chain, [f.history.key_at(1600).unwrap()]);
        assert!(p.part.row);
    }
    #[test]
    fn row_only_restore_keeps_the_endpoint_and_no_pages() {
        let f = Fixture::new();
        let c = f.candidate(Level::HostDram, 1, &[808, 815]);
        let p = plan(&f.request(808), &[c]).unwrap();
        p.validate(&f.history, 16).unwrap();
        assert_eq!(p.pages(), 0);
        assert!(p.part.row);
    }
    #[test]
    fn holes_foreign_keys_and_inconsistent_tails_are_misses() {
        let f = Fixture::new();
        let good = f.candidate(Level::HostDram, 1, &[800]);
        let mut hole = good.clone();
        hole.begin_tokens = 16;
        hole.skip_pages = 1;
        let mut foreign = good.clone();
        foreign.key.digest[0] ^= 1;
        let mut gap = f.candidate(Level::HostDram, 2, &[400, 800]);
        gap.nodes[1].tail_pages += 1;
        let mut no_nodes = good.clone();
        no_nodes.nodes.clear();
        for bad in [hole, foreign, gap, no_nodes] {
            assert!(plan(&f.request(0), &[bad]).is_none());
        }
        assert!(plan(&f.request(0), &[]).is_none());
    }
    #[test]
    fn endpoints_stay_below_the_bound_and_above_the_resident_prefix() {
        let f = Fixture::new();
        let c = f.candidate(Level::HostDram, 1, &[800]);
        let mut request = f.request(0);
        request.before = 800;
        assert!(plan(&request, std::slice::from_ref(&c)).is_none());
        assert!(plan(&f.request(800), &[c]).is_none());
    }
    #[test]
    fn validate_rejects_bad_destination_row_and_page_count() {
        let f = Fixture::new();
        let c = f.candidate(Level::HostDram, 1, &[800]);
        let p = plan(&f.request(0), &[c]).unwrap();
        let mut bad = p.clone();
        bad.part.dest_page = 1;
        assert!(bad.validate(&f.history, 16).is_err());
        let mut bad = p.clone();
        bad.part.row = false;
        assert!(bad.validate(&f.history, 16).is_err());
        let mut bad = p;
        bad.part.pages += 1;
        assert!(bad.validate(&f.history, 16).is_err());
    }

    // ---- Verbatim pre-change reference oracle for differential parity ----

    fn legacy_tail_starts(page_tokens: u64, c: &Candidate) -> Option<Vec<usize>> {
        let mut starts = Vec::with_capacity(c.nodes.len());
        let mut previous: Option<usize> = None;
        for node in &c.nodes {
            let end = (node.key.consumed_tokens / page_tokens) as usize;
            let start = end.checked_sub(node.tail_pages)?;
            if previous.is_some_and(|p| p != start) {
                return None;
            }
            starts.push(start);
            previous = Some(end);
        }
        Some(starts)
    }

    fn legacy_valid(request: &Request, c: &Candidate) -> bool {
        let pt = request.page_tokens;
        let end = c.key.consumed_tokens;
        let Some(starts) = legacy_tail_starts(pt, c).filter(|starts| !starts.is_empty()) else {
            return false;
        };
        c.level != Level::ThisGpu
            && c.begin_tokens <= end
            && end <= request.history.token_count()
            && request.history.key_at(end) == Some(c.key)
            && c.nodes.last().is_some_and(|node| node.key == c.key)
            && c.nodes
                .windows(2)
                .all(|w| w[0].key.consumed_tokens < w[1].key.consumed_tokens)
            && c.nodes
                .iter()
                .all(|n| request.history.key_at(n.key.consumed_tokens) == Some(n.key))
            && starts[0] + c.skip_pages == (c.begin_tokens / pt) as usize
    }

    fn legacy_part(
        request: &Request,
        c: &Candidate,
        begin: u64,
        dest_page: usize,
        row: bool,
    ) -> Part {
        let pt = request.page_tokens;
        let start = (begin / pt) as usize;
        let end_page = (c.key.consumed_tokens / pt) as usize;
        let starts = legacy_tail_starts(pt, c).expect("validated candidate");
        let first = c
            .nodes
            .iter()
            .position(|n| (n.key.consumed_tokens / pt) as usize > start)
            .unwrap_or(c.nodes.len() - 1);
        Part {
            level: c.level,
            source: c.source,
            begin_tokens: begin,
            end: c.key,
            first_page: start - starts[first],
            dest_page,
            pages: end_page - start,
            row,
            chain: c.nodes[first..].iter().map(|n| n.key).collect(),
        }
    }

    fn legacy_plan(request: &Request, candidates: &[Candidate]) -> Option<Plan> {
        let source = candidates
            .iter()
            .filter(|candidate| {
                candidate.begin_tokens <= request.resident
                    && candidate.key.consumed_tokens > request.resident
                    && candidate.key.consumed_tokens < request.before
                    && legacy_valid(request, candidate)
            })
            .min_by_key(|candidate| {
                (
                    Reverse(candidate.key.consumed_tokens),
                    candidate.level as usize,
                    candidate.source.0,
                )
            })?;
        Some(Plan {
            identity: request.identity.clone(),
            resident: request.resident,
            part: legacy_part(request, source, request.resident, 0, true),
        })
    }

    fn legacy_validate(plan: &Plan, history: &dyn History, page_tokens: u64) -> bool {
        let part = &plan.part;
        let expected =
            (part.end.consumed_tokens / page_tokens).checked_sub(plan.resident / page_tokens);
        !(part.begin_tokens != plan.resident
            || part.dest_page != 0
            || !part.row
            || expected != Some(part.pages as u64)
            || part.end.consumed_tokens <= plan.resident
            || history.key_at(part.end.consumed_tokens) != Some(part.end)
            || part.chain.last() != Some(&part.end)
            || part
                .chain
                .iter()
                .any(|key| history.key_at(key.consumed_tokens) != Some(*key)))
    }

    #[test]
    fn randomized_differential_parity_against_legacy_plan_and_validate() {
        let mut history = TestHistory::new([0x33; 32]);
        let tokens: Vec<u32> = (0..4096_u32).map(|i| (i * 97 + 13) % 50_000).collect();
        history.append(&tokens, &[]).unwrap();
        let identity = Identity {
            model: [0x33; 32],
            layout: [0x55; 16],
        };
        let page_tokens = 16_u64;
        let all_levels = [
            Level::ThisGpu,
            Level::NeighbourGpu,
            Level::HostDram,
            Level::HostNvme,
            Level::RemoteNvme,
        ];

        let mut seed = 0xfeed_face_cafe_beef_u64;
        let mut next_u64 = || -> u64 {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_f491_4f6c_dd1d)
        };

        // Explicit equal-rank tie-breaking check: earliest valid candidate wins
        // even when two candidates share identical (consumed_tokens, level, source).
        let base_c = {
            let k1 = history.key_at(160).unwrap();
            let k2 = history.key_at(320).unwrap();
            Candidate {
                level: Level::HostDram,
                source: SourceId(7),
                key: k2,
                begin_tokens: 0,
                skip_pages: 0,
                nodes: vec![
                    ChainNode {
                        key: k1,
                        tail_pages: 10,
                    },
                    ChainNode {
                        key: k2,
                        tail_pages: 10,
                    },
                ],
            }
        };
        let mut alt_same_rank = base_c.clone();
        alt_same_rank.nodes = vec![ChainNode {
            key: history.key_at(320).unwrap(),
            tail_pages: 20,
        }];
        let mut bad_same_rank = base_c.clone();
        bad_same_rank.key.digest[0] ^= 1;
        let tie_req = Request {
            history: &history,
            identity: &identity,
            page_tokens,
            resident: 0,
            before: 4000,
        };
        for pair in [
            vec![base_c.clone(), alt_same_rank.clone()],
            vec![alt_same_rank.clone(), base_c.clone()],
            vec![bad_same_rank.clone(), alt_same_rank.clone(), base_c.clone()],
        ] {
            assert_eq!(plan(&tie_req, &pair), legacy_plan(&tie_req, &pair));
        }

        // Also test skip_pages overflow guard safely returns None, including the
        // wrapping-equality case where `first_start > 0` and
        // `first_start.wrapping_add(skip_pages) == begin_tokens / pt` (which
        // pre-#395 release builds would have wrapped into a false accept).
        let mut overflow_cand = base_c.clone();
        overflow_cand.skip_pages = usize::MAX;
        assert!(plan(&tie_req, &[overflow_cand]).is_none());

        {
            let k_start = history.key_at(160).unwrap();
            let k_end = history.key_at(320).unwrap();
            // `first_start = 160 / 16 - 5 = 5`; pick `skip_pages` so
            // `5usize.wrapping_add(skip_pages) == 2 == begin_tokens / 16`,
            // while `checked_add` must reject fail-closed.
            let wrapping_skip = usize::MAX - 5 + 1 + 2;
            debug_assert_eq!(5_usize.wrapping_add(wrapping_skip), 2);
            let wrapping_cand = Candidate {
                level: Level::HostDram,
                source: SourceId(3),
                key: k_end,
                begin_tokens: 32,
                skip_pages: wrapping_skip,
                nodes: vec![
                    ChainNode {
                        key: k_start,
                        tail_pages: 5,
                    },
                    ChainNode {
                        key: k_end,
                        tail_pages: 10,
                    },
                ],
            };
            let wrap_req = Request {
                history: &history,
                identity: &identity,
                page_tokens,
                resident: 32,
                before: 4000,
            };
            assert!(
                plan(&wrap_req, &[wrapping_cand]).is_none(),
                "wrapping skip_pages near usize::MAX must be rejected fail-closed"
            );
        }

        // Explicit coverage of BOTH fallback branches in `plan()`:
        //   - stack small-buffer fallback (rem <= 16 remaining eligible hints)
        //   - heap-spill fallback (rem > 16 remaining eligible hints)
        // with equal-rank tie-breaking across stale top hints and valid lower hints.
        for stale_count in [5_usize, 24_usize] {
            let mut cands = Vec::with_capacity(stale_count + 2);
            for i in 0..stale_count {
                let end_tok = 400 + (i as u64) * 16;
                let mut stale = Candidate {
                    level: Level::HostDram,
                    source: SourceId(i as u64),
                    key: history.key_at(end_tok).unwrap(),
                    begin_tokens: 0,
                    skip_pages: 0,
                    nodes: vec![ChainNode {
                        key: history.key_at(end_tok).unwrap(),
                        tail_pages: (end_tok / page_tokens) as usize,
                    }],
                };
                stale.key.digest[0] ^= 0xFF;
                cands.push(stale);
            }
            cands.push(alt_same_rank.clone());
            cands.push(base_c.clone());
            let got = plan(&tie_req, &cands);
            let want = legacy_plan(&tie_req, &cands);
            assert_eq!(
                got, want,
                "fallback parity mismatch for stale_count={stale_count}"
            );
            assert!(
                got.is_some(),
                "expected fallback hit for stale_count={stale_count}"
            );
        }

        // Randomized trials across seven page sizes (`[1, 2, 3, 7, 16, 64, 128]`),
        // covering 0..=40 candidates, ascending/descending/shuffled/row-only chains,
        // non-zero begin_tokens/skip_pages, duplicate ranks, stale digests, broken
        // chains, stack vs heap fallback paths, and bad Plan::validate cases.
        let page_sizes = [1_u64, 2, 3, 7, 16, 64, 128];
        for &pt in &page_sizes {
            let max_pages = (4095 / pt).max(1);
            for trial in 0..400 {
                let resident = next_u64() % 2048;
                let before = resident + 1 + (next_u64() % 2048);
                let req = Request {
                    history: &history,
                    identity: &identity,
                    page_tokens: pt,
                    resident,
                    before,
                };
                let count = (next_u64() % 41) as usize;
                let mut candidates = Vec::with_capacity(count);
                for _ in 0..count {
                    let level = all_levels[(next_u64() as usize) % all_levels.len()];
                    let source = SourceId(next_u64() % 8);
                    let start_page = (next_u64() % max_pages.min(40).max(1)) as usize;
                    let node_count = 1 + (next_u64() as usize % 8);
                    let mut cur_tok = (start_page as u64) * pt;
                    let mut prev_page = start_page;
                    let mut nodes = Vec::with_capacity(node_count);
                    for n_idx in 0..node_count {
                        let delta_tok =
                            if pt > 1 && n_idx + 1 == node_count && (next_u64() & 3) == 0 {
                                // Row-only tail ending within the same page.
                                1 + (next_u64() % (pt - 1))
                            } else {
                                pt + (next_u64() % (pt * 8).max(1))
                            };
                        cur_tok = (cur_tok + delta_tok).min(4095);
                        if let Some(last) = nodes.last() {
                            let last: &ChainNode = last;
                            if cur_tok <= last.key.consumed_tokens {
                                break;
                            }
                        }
                        let end_page = (cur_tok / pt) as usize;
                        let tail_pages = end_page - prev_page;
                        prev_page = end_page;
                        nodes.push(ChainNode {
                            key: history.key_at(cur_tok).unwrap(),
                            tail_pages,
                        });
                    }
                    if nodes.is_empty() {
                        continue;
                    }
                    let end_key = nodes.last().unwrap().key;
                    let max_skip_tok = end_key
                        .consumed_tokens
                        .saturating_sub((start_page as u64) * pt);
                    let skip_pages = if max_skip_tok >= pt && (next_u64() & 3) == 0 {
                        ((next_u64() % (max_skip_tok / pt).max(1)) as usize).min(4)
                    } else {
                        0
                    };
                    let begin_tokens =
                        (start_page as u64 + skip_pages as u64) * pt + (next_u64() % pt);
                    let mut cand = Candidate {
                        level,
                        source,
                        key: end_key,
                        begin_tokens: begin_tokens.min(end_key.consumed_tokens),
                        skip_pages,
                        nodes,
                    };
                    // Inject controlled faults on ~40% of candidates.
                    match next_u64() % 20 {
                        0 => cand.key.digest[0] ^= 0x80,
                        1 => {
                            let mid = cand.nodes.len() / 2;
                            cand.nodes[mid].key.digest[1] ^= 0x40;
                        }
                        2 => {
                            let mid = cand.nodes.len() / 2;
                            cand.nodes[mid].tail_pages += 1;
                        }
                        3 => cand.skip_pages += 1,
                        4 => cand.nodes.clear(),
                        5 if cand.nodes.len() >= 2 => {
                            cand.nodes.swap(0, 1);
                        }
                        6 => cand.key.consumed_tokens = 4097,
                        7 => cand.begin_tokens = cand.key.consumed_tokens.saturating_add(1),
                        _ => {}
                    }
                    candidates.push(cand);
                }

                let got = plan(&req, &candidates);
                let want = legacy_plan(&req, &candidates);
                assert_eq!(got, want, "plan mismatch on pt={pt} trial={trial}");

                if let Some(mut p) = got {
                    assert_eq!(
                        p.validate(&history, pt).is_ok(),
                        legacy_validate(&p, &history, pt)
                    );
                    assert!(p.validate(&history, pt).is_ok());
                    // Mutate one field and confirm validate parity on rejection too.
                    match trial % 5 {
                        0 => p.part.dest_page = 1,
                        1 => p.part.row = false,
                        2 => p.part.pages += 1,
                        3 => p.part.end.digest[0] ^= 1,
                        _ => {
                            if let Some(first) = p.part.chain.first_mut() {
                                first.digest[2] ^= 1;
                            }
                        }
                    }
                    assert_eq!(
                        p.validate(&history, pt).is_ok(),
                        legacy_validate(&p, &history, pt),
                        "validate mismatch on pt={pt} trial={trial}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "CPU A/B benchmark; run with --release --ignored --nocapture --test-threads=1"]
    fn bench_selene_plan_ab() {
        use std::time::Instant;

        fn plan_hash(p: Option<&Plan>) -> u64 {
            let Some(p) = p else {
                return 0x9e37_79b9_7f4a_7c15;
            };
            let mut h = 0xcbf2_9ce4_8422_2325_u64;
            for v in [
                p.resident,
                p.part.level as u64,
                p.part.source.0,
                p.part.begin_tokens,
                p.part.end.consumed_tokens,
                p.part.first_page as u64,
                p.part.dest_page as u64,
                p.part.pages as u64,
                u64::from(p.part.row),
                p.part.chain.len() as u64,
            ] {
                h ^= v;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            for key in &p.part.chain {
                h ^= key.consumed_tokens ^ u64::from_le_bytes(key.digest[..8].try_into().unwrap());
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            h
        }

        // Build a realistic 16,384-token conversation history (page_tokens = 128, 128 pages).
        let mut history = TestHistory::new([0x42; 32]);
        let tokens: Vec<u32> = (0..16_384_u32).map(|i| (i * 131 + 17) % 100_000).collect();
        history.append(&tokens, &[]).unwrap();
        let identity = Identity {
            model: [0x42; 32],
            layout: [0x11; 16],
        };
        let page_tokens = 128_u64;

        let make_cand = |level: Level, source: u64, chain_pages: &[u64]| -> Candidate {
            let mut prev = 0_u64;
            let nodes: Vec<ChainNode> = chain_pages
                .iter()
                .map(|&p| {
                    let tail_pages = (p - prev) as usize;
                    prev = p;
                    ChainNode {
                        key: history.key_at(p * page_tokens).unwrap(),
                        tail_pages,
                    }
                })
                .collect();
            let end_tok = *chain_pages.last().unwrap() * page_tokens;
            Candidate {
                level,
                source: SourceId(source),
                key: history.key_at(end_tok).unwrap(),
                begin_tokens: 0,
                skip_pages: 0,
                nodes,
            }
        };

        // Scenario 1: 64 multi-tier candidates (deep 32-node chains), best early (sorted-like lookup).
        let levels = [
            Level::NeighbourGpu,
            Level::HostDram,
            Level::HostNvme,
            Level::RemoteNvme,
        ];
        let mut cands_64_deep = Vec::with_capacity(64);
        for i in 0..64_u64 {
            let max_p = 120 - (i / 2); // 120 down to 89 pages
            let step = (max_p / 32).max(1);
            let mut pages = Vec::with_capacity(32);
            let mut p = step;
            while p < max_p {
                pages.push(p);
                p += step;
            }
            pages.push(max_p);
            cands_64_deep.push(make_cand(levels[(i as usize) & 3], i + 1, &pages));
        }

        // Scenario 2: 64 candidates in ascending length order (worst-case best-last ordering).
        let mut cands_64_asc = cands_64_deep.clone();
        cands_64_asc.reverse();

        // Scenario 3: 32 candidates with stale/foreign top candidates + deep 64-node chains.
        let mut cands_32_mixed = Vec::with_capacity(32);
        for i in 0..32_u64 {
            let max_p = 124 - i;
            let pages: Vec<u64> = (1..=max_p)
                .step_by(2)
                .chain(std::iter::once(max_p))
                .collect();
            let mut c = make_cand(levels[(i as usize) & 3], 100 + i, &pages);
            if i < 6 {
                // First 6 longest candidates have a stale/foreign digest.
                c.key.digest[0] ^= 0xff;
            } else if i < 10 {
                // Next 4 have a broken tail chain.
                let mid = c.nodes.len() / 2;
                c.nodes[mid].tail_pages += 1;
            }
            cands_32_mixed.push(c);
        }

        let req = Request {
            history: &history,
            identity: &identity,
            page_tokens,
            resident: 40 * page_tokens,
            before: 16_384,
        };

        let iters = 20_000_u32;

        let t0 = Instant::now();
        let mut crc_desc = 0_u64;
        for _ in 0..iters {
            let p = plan(&req, &cands_64_deep);
            crc_desc = crc_desc.wrapping_add(plan_hash(p.as_ref()));
        }
        let desc_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut crc_asc = 0_u64;
        for _ in 0..iters {
            let p = plan(&req, &cands_64_asc);
            crc_asc = crc_asc.wrapping_add(plan_hash(p.as_ref()));
        }
        let asc_ms = t1.elapsed().as_secs_f64() * 1000.0;

        let t2 = Instant::now();
        let mut crc_mixed = 0_u64;
        for _ in 0..iters {
            let p = plan(&req, &cands_32_mixed);
            crc_mixed = crc_mixed.wrapping_add(plan_hash(p.as_ref()));
        }
        let mixed_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let valid_plan = plan(&req, &cands_64_deep).unwrap();
        let t3 = Instant::now();
        let mut crc_val = 0_u64;
        for _ in 0..(iters * 5) {
            let ok = valid_plan.validate(&history, page_tokens).is_ok();
            crc_val = crc_val.wrapping_add(u64::from(ok));
        }
        let val_ms = t3.elapsed().as_secs_f64() * 1000.0;

        println!(
            "BENCH c64_deep_desc={desc_ms:.3}ms crc={crc_desc:#018x} \
             c64_deep_asc={asc_ms:.3}ms crc={crc_asc:#018x} \
             c32_mixed_invalid={mixed_ms:.3}ms crc={crc_mixed:#018x} \
             validate_deep_chain={val_ms:.3}ms crc={crc_val:#018x}"
        );
    }
}
