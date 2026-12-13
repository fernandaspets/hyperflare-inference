/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A host store attached to a pool.
//!
//! [`PooledStore`] wraps the local host store and a [`PoolClient`]. Local
//! behaviour is the wrapped store's. On top of it: GPU holdings are announced
//! and their evictions reported, pool lookups run while a request queues, a
//! restore may take its pages from the pool, and exports reach the model
//! worker through `poll`.
//!
//! A restore uses one source. A failed pool copy may use this host's own copy
//! of the same endpoint, after the pool's writes have drained.

use crate::shared::Tier;
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use crate::{
    Error, ExportChain, ExportId, ExportRefusal, History, HostHit, HostStore, InboundTicket,
    PrefixKey, PublishedCheckpoint, Result, StoreEvent, StoreOutcome, StoreReason, StoreStats,
    index::Match,
    levels::{Level, Ranking},
    plan::{self, Identity, Plan, Request, SourceId},
};

use super::{
    announce::{Announcer, IndexEntry},
    cascade::Cascade,
    client::PoolClient,
    exporter::HostPin,
    lookup::{LookupState, LookupTicket},
    shared::{FetchPart, PoolEvent, PoolFetch, PutOutcome, PutRequest},
    types::{PoolCandidate, SourceRef},
};

/// What the store uses of the pool client. [`PoolClient`] is the implementation;
/// tests of the store's planning and sequencing substitute a recording one.
pub trait PoolPort {
    fn begin_lookup(&self, history: &dyn History, resident: u64) -> LookupTicket;
    fn fetch(&mut self, fetch: PoolFetch) -> Result<u64>;
    fn poll(&mut self, events: &mut Vec<PoolEvent>) -> Result<()>;
    fn saved(&self, entry: IndexEntry);
    fn evicted(&self, key: PrefixKey, tier: Tier, heir: Option<IndexEntry>);
    fn evictions_lost(&self);
    fn put(&mut self, request: PutRequest) -> Result<u64>;
    fn cancel_put(&mut self, id: u64);
    fn announcer(&self) -> Announcer;
    fn host_pinned(&mut self, export: ExportId, pin: Box<dyn HostPin>);
    fn export_pinned(&mut self, export: ExportId, chain: ExportChain);
    fn export_refused(&mut self, export: ExportId, reason: ExportRefusal);
    /// Whether a put can be accepted now: the session is open and the manager ready.
    fn ready(&self) -> bool;
    /// Block up to `timeout` until at least one pool event is ready.
    /// Default fallback sleeps up to 1ms for test doubles without a condvar.
    fn wait_events(&self, timeout: Duration) -> bool {
        if !timeout.is_zero() {
            std::thread::sleep(timeout.min(Duration::from_millis(1)));
        }
        false
    }
    /// True when the manager is on another host (`CopyMode::DataChannel`), so
    /// pool NVMe spills are priced at `Level::RemoteNvme` rather than `Level::HostNvme`.
    fn remote_manager(&self) -> bool {
        false
    }
    fn close(&mut self) -> Result<()>;
}

impl PoolPort for PoolClient {
    fn begin_lookup(&self, history: &dyn History, resident: u64) -> LookupTicket {
        PoolClient::begin_lookup(self, history, resident)
    }
    fn fetch(&mut self, fetch: PoolFetch) -> Result<u64> {
        PoolClient::fetch(self, fetch)
    }
    fn poll(&mut self, events: &mut Vec<PoolEvent>) -> Result<()> {
        PoolClient::poll(self, events)
    }
    fn saved(&self, entry: IndexEntry) {
        PoolClient::saved(self, entry)
    }
    fn evicted(&self, key: PrefixKey, tier: Tier, heir: Option<IndexEntry>) {
        PoolClient::evicted(self, key, tier, heir)
    }
    fn evictions_lost(&self) {
        PoolClient::evictions_lost(self)
    }
    fn put(&mut self, request: PutRequest) -> Result<u64> {
        PoolClient::put(self, request)
    }
    fn cancel_put(&mut self, id: u64) {
        PoolClient::cancel_put(self, id)
    }
    fn announcer(&self) -> Announcer {
        PoolClient::announcer(self)
    }
    fn host_pinned(&mut self, export: ExportId, pin: Box<dyn HostPin>) {
        PoolClient::host_pinned(self, export, pin)
    }
    fn export_pinned(&mut self, export: ExportId, chain: ExportChain) {
        PoolClient::export_pinned(self, export, chain)
    }
    fn export_refused(&mut self, export: ExportId, reason: ExportRefusal) {
        PoolClient::export_refused(self, export, reason)
    }
    fn ready(&self) -> bool {
        PoolClient::status(self) == super::shared::PoolStatus::Ready
    }
    fn wait_events(&self, timeout: Duration) -> bool {
        PoolClient::wait_events(self, timeout)
    }
    fn remote_manager(&self) -> bool {
        self.registered_regions()
            .iter()
            .any(|region| region.name == "data-staging")
    }
    fn close(&mut self) -> Result<()> {
        PoolClient::close(self)
    }
}

/// The planner's name for this instance's own tiers.
const LOCAL: SourceId = SourceId(0);
/// A source that lacked headroom is not tried again for this long.
const SKIP: Duration = Duration::from_secs(1);
/// Plans remembered between a lookup and its fetch.
const PLANS: usize = 256;
/// Copies out of the GPU in flight beyond which a publication is declined.
const COPY_QUEUE: usize = 16;
struct Planned {
    plan: Plan,
    local: Option<HostHit>,
    candidate: PoolCandidate,
}

#[derive(Clone, Debug, Eq)]
struct SkipKey {
    source: SourceRef,
    tier: Tier,
}

trait SkipKeyRef {
    fn key_parts(&self) -> (&[u8], u64, Tier);
}

impl SkipKeyRef for SkipKey {
    fn key_parts(&self) -> (&[u8], u64, Tier) {
        let SourceRef {
            instance,
            session_incarnation,
        } = &self.source;
        (instance.as_slice(), *session_incarnation, self.tier)
    }
}

impl SkipKeyRef for (&[u8], u64, Tier) {
    fn key_parts(&self) -> (&[u8], u64, Tier) {
        *self
    }
}

impl PartialEq for SkipKey {
    fn eq(&self, other: &Self) -> bool {
        self.key_parts() == other.key_parts()
    }
}

impl std::hash::Hash for SkipKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key_parts().hash(state);
    }
}

impl PartialEq for dyn SkipKeyRef + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.key_parts() == other.key_parts()
    }
}

impl Eq for dyn SkipKeyRef + '_ {}

impl std::hash::Hash for dyn SkipKeyRef + '_ {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key_parts().hash(state);
    }
}

impl<'a> std::borrow::Borrow<dyn SkipKeyRef + 'a> for SkipKey {
    fn borrow(&self) -> &(dyn SkipKeyRef + 'a) {
        self
    }
}

/// Temporarily excluded `(SourceRef, Tier)` entries supporting zero-allocation
/// borrowed lookup from `&SourceRef` without cloning `SourceRef::instance`.
#[derive(Default)]
struct SkipMap(HashMap<SkipKey, Instant>);

impl SkipMap {
    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.len()
    }

    fn insert(&mut self, (source, tier): (SourceRef, Tier), until: Instant) -> Option<Instant> {
        self.0.insert(SkipKey { source, tier }, until)
    }

    fn get_borrowed(&self, source: &SourceRef, tier: Tier) -> Option<&Instant> {
        let SourceRef {
            instance,
            session_incarnation,
        } = source;
        let lookup: (&[u8], u64, Tier) = (instance.as_slice(), *session_incarnation, tier);
        self.0.get(&lookup as &dyn SkipKeyRef)
    }

    fn retain<F: FnMut(&SkipKey, &mut Instant) -> bool>(&mut self, f: F) {
        self.0.retain(f);
    }

    #[cfg(test)]
    fn contains_key(&self, (source, tier): &(SourceRef, Tier)) -> bool {
        self.get_borrowed(source, *tier).is_some()
    }
}

enum PlanBucket {
    /// Common case: a single remembered `(resident_tokens, Planned)` for a `PrefixKey`,
    /// stored inline without a per-key heap `Vec`.
    One(u64, Planned),
    /// Multiple distinct `resident_tokens` remembered for the same endpoint `PrefixKey`.
    Many(Vec<(u64, Planned)>),
}

impl PlanBucket {
    #[cfg(test)]
    fn len(&self) -> usize {
        match self {
            Self::One(_, _) => 1,
            Self::Many(entries) => entries.len(),
        }
    }

    fn contains(&self, resident: u64) -> bool {
        match self {
            Self::One(r, _) => *r == resident,
            Self::Many(entries) => entries.iter().any(|(r, _)| *r == resident),
        }
    }

    /// Insert or replace the plan for `resident`, returning `true` if a new entry was added.
    fn upsert(&mut self, resident: u64, planned: Planned) -> bool {
        match self {
            Self::One(r, existing) if *r == resident => {
                *existing = planned;
                false
            }
            Self::One(_, _) => {
                let prev = std::mem::replace(self, Self::Many(Vec::new()));
                let Self::One(prev_r, prev_planned) = prev else {
                    unreachable!("matched PlanBucket::One");
                };
                *self = Self::Many(vec![(prev_r, prev_planned), (resident, planned)]);
                true
            }
            Self::Many(entries) => {
                if let Some((_, existing)) = entries.iter_mut().find(|(r, _)| *r == resident) {
                    *existing = planned;
                    false
                } else {
                    entries.push((resident, planned));
                    true
                }
            }
        }
    }

    /// Extract the entry matching `resident` when known to be present, returning `(planned, removed_count)`.
    fn take_matching(self, resident: u64) -> (Planned, usize) {
        match self {
            Self::One(r, planned) => {
                debug_assert_eq!(r, resident);
                (planned, 1)
            }
            Self::Many(mut entries) => {
                let removed = entries.len();
                let idx = entries
                    .iter()
                    .position(|(r, _)| *r == resident)
                    .expect("checked present");
                (entries.swap_remove(idx).1, removed)
            }
        }
    }
}

struct Restore {
    tier: Tier,
    ticket: InboundTicket,
    local: Option<HostHit>,
    id: Option<u64>,
    level: Level,
    bytes: u64,
    started: Instant,
}

pub struct PooledStore<S: crate::store::TierStore, P: PoolPort = PoolClient> {
    inner: S,
    pool: P,
    identity: Identity,
    page_tokens: u64,
    page_record_bytes: u64,
    row_record_bytes: u64,
    /// Plans remembered between `lookup_for` and `fetch`, grouped by endpoint `PrefixKey`
    /// so `fetch` removes all resident-token variants for `hit.key` in O(1) without scanning
    /// the entire table.
    plans: HashMap<PrefixKey, PlanBucket>,
    plan_count: usize,
    /// Reusable scratch buffer for `plan::plan` inputs in `lookup_for`; cleared immediately
    /// after planning so no candidate vectors are retained across calls.
    candidate_scratch: Vec<plan::Candidate>,
    restores: HashMap<PrefixKey, Restore>,
    /// Reverse index `pool_fetch_id -> PrefixKey` so `pool_finished` resolves in O(1).
    restore_by_id: HashMap<u64, PrefixKey>,
    rates: Ranking,
    active_rates: Ranking,
    skip: SkipMap,
    inner_events: Vec<StoreEvent>,
    pool_events: Vec<PoolEvent>,
    /// How the puts started through this store ended, until collected.
    puts: Vec<(u64, PutOutcome)>,
    /// Moves of the last local tier's records to the manager.
    cascade: Cascade,
    pub(crate) drain_on_shutdown: Duration,
    collect_cascade_puts: bool,
    /// Restores that were wholly from the pool, which the local tiers did not count.
    pool_fetched: [u64; 3],
    /// Restores that failed in the pool part.
    pool_fetch_failed: u64,
    pub(super) decode: Option<crate::codec_copy::DecodeCounters>,
    /// Bytes the pool parts copied into the device.
    pool_bytes_in: u64,
    /// Last pool spill policy pushed to `self.inner`.
    last_pool_spill_policy: crate::store::PoolSpillPolicy,
}

#[cfg(any(test, feature = "test-support"))]
impl<S: crate::store::TierStore> PooledStore<S, PoolClient> {
    /// Attach `inner` to the pool named by `config`. Starts the pool client's
    /// thread; the store is usable at once and shares nothing until the
    /// session is ready. `copier` is a page copier dedicated to the pool.
    pub fn connect(
        inner: S,
        config: super::client::PoolConfig,
        copier: crate::SharedCopier,
        registrar: std::sync::Arc<dyn crate::HostRegistrar + Send + Sync>,
    ) -> Result<Self> {
        let layout = copier.lock().unwrap().layout().clone();
        let identity = Identity {
            model: config.scope.model_identity,
            layout: config.scope.layout_fingerprint,
        };
        let pool = PoolClient::start(
            config,
            None,
            copier,
            registrar,
            super::Roots::System,
            super::STARTUP_WAIT,
        )?;
        let store = Self::new(inner, pool, identity, &layout);
        Ok(store)
    }
}

fn pool_spill_policy_for(remote_manager: bool, rates: &Ranking) -> crate::store::PoolSpillPolicy {
    let level = if remote_manager {
        Level::RemoteNvme
    } else {
        Level::HostNvme
    };
    let levels = rates.rates();
    let rate_bytes_per_sec = match level {
        Level::HostNvme => levels[2],
        Level::RemoteNvme => levels[3],
        _ => levels[2],
    };
    crate::store::PoolSpillPolicy {
        level,
        rate_bytes_per_sec,
    }
}

impl<S: crate::store::TierStore, P: PoolPort> PooledStore<S, P> {
    pub fn new(mut inner: S, pool: P, identity: Identity, layout: &crate::Layout) -> Self {
        inner.announce_to(pool.announcer());
        let rates = Ranking::default();
        let active_rates = Ranking::default();
        let initial_policy = pool_spill_policy_for(pool.remote_manager(), &active_rates);
        let mut store = Self {
            inner,
            pool,
            identity,
            page_tokens: layout.page_tokens,
            page_record_bytes: layout.page_record_bytes,
            row_record_bytes: layout.row_record_bytes,
            plans: HashMap::new(),
            plan_count: 0,
            candidate_scratch: Vec::new(),
            restores: HashMap::new(),
            restore_by_id: HashMap::new(),
            rates,
            active_rates,
            skip: SkipMap::default(),
            inner_events: Vec::new(),
            pool_events: Vec::new(),
            puts: Vec::new(),
            cascade: Cascade::new(layout),
            drain_on_shutdown: Duration::ZERO,
            collect_cascade_puts: false,
            pool_fetched: [0; 3],
            pool_fetch_failed: 0,
            decode: None,
            pool_bytes_in: 0,
            last_pool_spill_policy: initial_policy,
        };
        store.inner.set_pool_spill_policy(Some(initial_policy));
        store
    }

    fn pool_spill_policy(&self) -> crate::store::PoolSpillPolicy {
        pool_spill_policy_for(self.pool.remote_manager(), &self.active_rates)
    }

    fn sync_pool_spill_policy(&mut self) {
        let policy = self.pool_spill_policy();
        if policy.materially_differs_from(&self.last_pool_spill_policy) {
            self.last_pool_spill_policy = policy;
            self.inner.set_pool_spill_policy(Some(policy));
        }
    }

    /// The puts that ended since the last call.
    #[cfg(any(test, feature = "test-support"))]
    pub fn take_puts(&mut self) -> Vec<(u64, PutOutcome)> {
        std::mem::take(&mut self.puts)
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn pool(&self) -> &P {
        &self.pool
    }

    // ---- publication -----------------------------------------------------------

    /// Queue a copy into the first host tier, bounded by the copy queue.
    fn copy_out(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        if self.inner.stats().outbound_in_flight >= COPY_QUEUE {
            return Ok(StoreOutcome::Retry(StoreReason::Queue));
        }
        self.inner.store(checkpoint)
    }

    // ---- lookup ---------------------------------------------------------------

    /// The local hit as a planner candidate.
    fn local_candidate(&self, hit: &HostHit) -> Option<plan::Candidate> {
        let pt = self.page_tokens;
        let mut nodes = Vec::with_capacity(hit.chain.nodes.len());
        let mut previous: Option<u64> = None;
        for (index, key) in hit.chain.nodes.iter().enumerate() {
            let end = key.consumed_tokens / pt;
            let tail = match previous {
                None => hit.chain.skip_pages as u64 + end.checked_sub(hit.resident_tokens / pt)?,
                Some(before) => end.checked_sub(before)?,
            };
            nodes.push(plan::ChainNode {
                key: *key,
                tail_pages: tail as usize,
            });
            previous = Some(end);
            let _ = index;
        }
        Some(plan::Candidate {
            level: match hit.tier {
                Tier::Gpu => return None,
                Tier::Dram => Level::HostDram,
                Tier::Nvme => Level::HostNvme,
            },
            source: LOCAL,
            key: hit.key,
            begin_tokens: hit.resident_tokens,
            skip_pages: hit.chain.skip_pages,
            nodes,
        })
    }

    fn usable(&self, now: Instant, candidate: &PoolCandidate) -> bool {
        self.skip
            .get_borrowed(&candidate.source, candidate.tier)
            .is_none_or(|until| now >= *until)
    }

    // ---- restores ---------------------------------------------------------------

    fn fetch_local(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        self.inner.fetch(hit, ticket)
    }

    fn fail(&mut self, key: PrefixKey, error: Error, events: &mut Vec<StoreEvent>) {
        events.push(StoreEvent::Fetched {
            key,
            result: Err(error),
        });
    }
}

impl<S: crate::store::TierStore, P: PoolPort> PooledStore<S, P> {
    fn drain_memory(&mut self) {
        let timeout = std::mem::take(&mut self.drain_on_shutdown);
        if timeout.is_zero() {
            return;
        }
        let Some((records, bytes)) = self.inner.begin_pool_drain() else {
            return;
        };
        eprintln!("prefix cache shutdown drain: records={records} bytes={bytes}");
        let started = Instant::now();
        self.collect_cascade_puts = true;
        let before = self.inner.stats();
        let mut moved = 0;
        let mut events = Vec::new();
        let mut skipped = 0;
        let mut failed = 0;
        let mut stats = before;
        let mut stopped = "done";
        let mut next_progress = started + crate::store::DRAIN_PROGRESS_INTERVAL;
        // Drain only records that still require pool handover; already-persisted
        // clean L1 copies stay resident without stalling shutdown drain.
        while self.inner.pending_pool_drain() != 0
            || stats.outbound_in_flight != 0
            || self.cascade.in_progress() != 0
        {
            if started.elapsed() >= timeout {
                stopped = "deadline";
                break;
            }
            // A pool that cannot accept puts retires nothing, so waiting would last the whole drain time.
            if !self.pool.ready() {
                stopped = "pool_unavailable";
                break;
            }
            let progress = stats.progress;
            let result = self.poll(&mut events);
            for event in events.drain(..) {
                match event {
                    StoreEvent::Deferred { .. } => skipped += 1,
                    StoreEvent::ExportRequested { export, .. } => {
                        self.pool.export_refused(export, ExportRefusal::Busy);
                    }
                    _ => {}
                }
            }
            let mut completed_puts = 0usize;
            for (_, outcome) in self.puts.drain(..) {
                completed_puts += 1;
                match outcome {
                    PutOutcome::Stored { .. } => moved += 1,
                    PutOutcome::Present => skipped += 1,
                    _ => failed += 1,
                }
            }
            stats = self.inner.stats();
            let made_progress = completed_puts > 0 || stats.progress != progress;
            if result.is_err() {
                failed += 1;
                stopped = "poll_failed";
                break;
            }
            let now = Instant::now();
            if now >= next_progress {
                let left = self.inner.pending_pool_drain();
                eprintln!(
                    "prefix cache shutdown drain: progress moved={moved}/{records} skipped={skipped} failed={failed} left={left} elapsed={:?}",
                    now.saturating_duration_since(started),
                );
                next_progress = now + crate::store::DRAIN_PROGRESS_INTERVAL;
            }
            if !made_progress
                && (self.inner.pending_pool_drain() != 0
                    || stats.outbound_in_flight != 0
                    || self.cascade.in_progress() != 0)
            {
                let Some(wait) = timeout.checked_sub(started.elapsed()) else {
                    stopped = "deadline";
                    break;
                };
                let wait = wait.min(crate::store::DRAIN_WAIT_CAP);
                if stats.outbound_in_flight == 0
                    && stats.inbound_in_flight == 0
                    && self.cascade.has_active_puts()
                {
                    self.pool.wait_events(wait);
                } else {
                    std::thread::sleep(wait.min(Duration::from_millis(1)));
                }
            }
        }
        self.collect_cascade_puts = false;
        let left = self.inner.pending_pool_drain();
        skipped += stats.expired[0] - before.expired[0] + stats.dropped[0] - before.dropped[0];
        failed += stats.store_failed - before.store_failed;
        eprintln!(
            "prefix cache shutdown drain: moved={moved} skipped={skipped} failed={failed} left={left} stopped={stopped}"
        );
    }

    fn pool_finished(
        &mut self,
        id: u64,
        result: std::result::Result<u64, super::shared::FetchFailure>,
        excluded_wait: Duration,
        events: &mut Vec<StoreEvent>,
    ) {
        let Some(key) = self.restore_by_id.remove(&id) else {
            return;
        };
        let Some(mut restore) = self.restores.remove(&key) else {
            return;
        };
        match result {
            Ok(bytes) => {
                if !restore.ticket.pages.is_empty() {
                    let elapsed = restore.started.elapsed();
                    self.rates.observe(restore.level, restore.bytes, elapsed);
                    self.active_rates.observe(
                        restore.level,
                        restore.bytes,
                        elapsed.saturating_sub(excluded_wait),
                    );
                }
                self.pool_fetched[restore.tier as usize] += 1;
                self.pool_bytes_in += bytes;
                events.push(StoreEvent::Fetched {
                    key,
                    result: Ok(bytes),
                });
            }
            Err(failure) => {
                self.pool_fetch_failed += 1;
                if failure.no_headroom
                    && let Some(source) = failure.source
                {
                    self.skip.insert(source, Instant::now() + SKIP);
                }
                if let Some(hit) = restore.local.take().filter(|hit| hit.key == key)
                    && self.fetch_local(hit, restore.ticket.clone()).is_ok()
                {
                    restore.id = None;
                    self.restores.insert(key, restore);
                    return;
                }
                self.fail(key, failure.error, events);
            }
        }
    }
}

impl<S: crate::store::TierStore, P: PoolPort> HostStore for PooledStore<S, P> {
    fn reused(&mut self, key: PrefixKey) {
        self.inner.reused(key);
    }

    fn pooled(&self) -> bool {
        true
    }
    fn lookup(&mut self, history: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
        self.lookup_for(None, history, resident, before)
    }

    fn lookup_for(
        &mut self,
        ticket: Option<&LookupTicket>,
        history: &dyn History,
        resident: u64,
        before: u64,
    ) -> Option<HostHit> {
        let local = self.inner.lookup(history, resident, before);
        let Some(ticket) = ticket else {
            return local;
        };
        if ticket.resident() > resident {
            return local;
        }
        let LookupState::Ready(answer) = ticket.state() else {
            return local;
        };
        let now = (!self.skip.is_empty()).then(Instant::now);
        let mut candidates = std::mem::take(&mut self.candidate_scratch);
        candidates.clear();
        let needed = answer.candidates.len() + usize::from(local.is_some());
        if candidates.capacity() < needed {
            candidates.reserve(needed - candidates.len());
        }
        for c in &answer.candidates {
            if now.is_none_or(|t| self.usable(t, c)) {
                candidates.push(c.plan.clone());
            }
        }
        if let Some(local_cand) = local.as_ref().and_then(|hit| self.local_candidate(hit)) {
            candidates.push(local_cand);
        }
        let plan = plan::plan(
            &Request {
                history,
                identity: &self.identity,
                page_tokens: self.page_tokens,
                resident,
                before,
            },
            &candidates,
        );
        candidates.clear();
        self.candidate_scratch = candidates;
        let Some(plan) = plan else {
            return None;
        };
        if plan.part.source == LOCAL {
            return local;
        }
        plan.validate(history, self.page_tokens).ok()?;
        let endpoint = plan.endpoint();
        let candidate = answer
            .candidates
            .iter()
            .find(|c| {
                c.plan.source == plan.part.source
                    && c.plan.key == endpoint
                    && now.is_none_or(|t| self.usable(t, c))
            })?
            .clone();
        let bytes = plan.pages() as u64 * self.page_record_bytes + self.row_record_bytes;
        let estimated_seconds = self.rates.part_seconds(plan.part.level, bytes);
        if self.rates.is_degraded(plan.part.level)
            && let Some(local_hit) = local.as_ref()
            && local_hit.consumed_tokens == plan.endpoint().consumed_tokens
            && local_hit.estimated_seconds < estimated_seconds
        {
            return local;
        }
        let hit = HostHit {
            key: plan.endpoint(),
            consumed_tokens: plan.endpoint().consumed_tokens,
            resident_tokens: resident,
            pages: plan.pages(),
            bytes,
            tier: candidate.tier,
            pooled: true,
            estimated_seconds,
            chain: Match {
                key: plan.endpoint(),
                consumed_tokens: plan.endpoint().consumed_tokens,
                resident_tokens: resident,
                nodes: plan.part.chain.clone(),
                skip_pages: plan.part.first_page,
                pages: plan.pages(),
            },
        };
        if self.plan_count >= PLANS {
            self.plans.clear();
            self.plan_count = 0;
        }
        let planned = Planned {
            plan,
            local,
            candidate,
        };
        match self.plans.entry(hit.key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(PlanBucket::One(resident, planned));
                self.plan_count += 1;
            }
            std::collections::hash_map::Entry::Occupied(mut slot) => {
                if slot.get_mut().upsert(resident, planned) {
                    self.plan_count += 1;
                }
            }
        }
        Some(hit)
    }

    fn begin_lookup(&mut self, history: &dyn History, resident: u64) -> Option<LookupTicket> {
        Some(self.pool.begin_lookup(history, resident))
    }

    fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
        if self.restores.contains_key(&hit.key) {
            return Err(Error::new(
                "a restore for this prefix key is already in flight",
            ));
        }
        let planned = if hit.pooled {
            match self.plans.entry(hit.key) {
                std::collections::hash_map::Entry::Occupied(entry)
                    if entry.get().contains(hit.resident_tokens) =>
                {
                    let (planned, removed) = entry.remove().take_matching(hit.resident_tokens);
                    self.plan_count -= removed;
                    Some(planned)
                }
                _ => None,
            }
        } else {
            None
        };
        let Some(planned) = planned else {
            return self.fetch_local(hit, ticket);
        };
        if ticket.key != hit.key || ticket.pages.len() != planned.plan.pages() {
            return Err(Error::new("the ticket does not match the planned restore"));
        }
        let level = planned.plan.part.level;
        let bytes = hit.bytes;
        let started = Instant::now();
        let tier = planned.candidate.tier;
        let id = self.pool.fetch(PoolFetch {
            id: 0,
            page_tokens: self.page_tokens,
            part: FetchPart {
                candidate: planned.candidate,
                part: planned.plan.part,
                pages: ticket.pages.clone(),
                slot: Some(ticket.slot),
            },
        })?;
        if !ticket.pages.is_empty() {
            self.rates.started(level);
            self.active_rates.started(level);
        }
        self.restore_by_id.insert(id, hit.key);
        self.restores.insert(
            hit.key,
            Restore {
                tier,
                ticket,
                local: planned.local,
                id: Some(id),
                level,
                bytes,
                started,
            },
        );
        Ok(())
    }

    fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
        if !self.skip.is_empty() {
            let now = Instant::now();
            self.skip.retain(|_, until| *until > now);
        }
        self.sync_pool_spill_policy();
        let mut inner_events = std::mem::take(&mut self.inner_events);
        let inner = self.inner.poll(&mut inner_events);
        for event in inner_events.drain(..) {
            if let StoreEvent::Fetched { key, .. } = &event {
                if self.restores.get(key).is_some_and(|r| r.id.is_none()) {
                    self.restores.remove(key);
                }
            }
            events.push(event);
        }
        self.inner_events = inner_events;
        let mut pool_events = std::mem::take(&mut self.pool_events);
        let pool = self.pool.poll(&mut pool_events);
        if !pool_events.is_empty() {
            self.cascade.progress();
        }
        for event in pool_events.drain(..) {
            match event {
                PoolEvent::Export(request) if request.tier == Tier::Gpu => {
                    events.push(StoreEvent::ExportRequested {
                        export: request.export,
                        key: request.key,
                        begin_tokens: request.begin_tokens,
                        want_row: request.want_row,
                        reserved_bytes: request.reserved_bytes,
                    })
                }
                PoolEvent::Export(request) => match self.inner.pin_export(
                    request.tier,
                    request.key,
                    request.begin_tokens,
                    request.want_row,
                ) {
                    Ok(pin) => self.pool.host_pinned(request.export, pin),
                    Err(reason) => self.pool.export_refused(request.export, reason),
                },
                PoolEvent::ExportEnded { export } => {
                    events.push(StoreEvent::ExportEnded { export })
                }
                PoolEvent::Fetched {
                    id,
                    result,
                    excluded_wait,
                } => self.pool_finished(id, result, excluded_wait, events),
                PoolEvent::Put { id, outcome } => {
                    if !self.cascade.ended(&mut self.inner, id, &outcome)
                        || self.collect_cascade_puts
                    {
                        self.puts.push((id, outcome));
                    }
                }
                PoolEvent::Status(_) => {}
            }
        }
        self.pool_events = pool_events;
        self.sync_pool_spill_policy();
        self.cascade.pump(&mut self.inner, &mut self.pool);
        inner.and(pool)
    }

    fn store(&mut self, checkpoint: &PublishedCheckpoint) -> Result<StoreOutcome> {
        // Announce the GPU holding before starting its host copy.
        PoolPort::saved(
            &self.pool,
            IndexEntry {
                key: checkpoint.key,
                parent: checkpoint.parent(),
                bucket: checkpoint.bucket,
                tail_pages: checkpoint.tail_pages as u32,
                row: true,
                tier: Tier::Gpu,
                bytes: checkpoint.tail_pages as u64 * self.page_record_bytes
                    + self.row_record_bytes,
                packed: false,
                required_profiles: Vec::new(),
            },
        );
        self.copy_out(checkpoint)
    }

    fn can_retry_slabs(&self, checkpoint: &PublishedCheckpoint) -> bool {
        self.inner.can_retry_slabs(checkpoint)
    }

    fn can_fetch(&self, hit: &HostHit) -> bool {
        if hit.pooled
            && self
                .plans
                .get(&hit.key)
                .is_some_and(|bucket| bucket.contains(hit.resident_tokens))
        {
            true
        } else {
            self.inner.can_fetch(hit)
        }
    }

    fn inbound_in_flight(&self) -> usize {
        self.inner.inbound_in_flight() + self.restores.len()
    }

    fn stats(&self) -> StoreStats {
        let mut stats = self.inner.stats();
        if let Some(counters) = &self.decode {
            let pool = *counters.lock().unwrap();
            stats.decode.original_bytes += pool.original_bytes;
            stats.decode.stored_bytes += pool.stored_bytes;
            stats.decode.transform_ns += pool.transform_ns;
            stats.decode.failed_windows += pool.failed_windows;
            stats.decode.stored_failures += pool.stored_failures;
            stats.decode.original_failures += pool.original_failures;
        }
        stats.fetched += self.pool_fetched.iter().sum::<u64>();
        for (count, pool) in stats.restores_by_tier.iter_mut().zip(self.pool_fetched) {
            *count += pool;
        }
        stats.refusal_drops = self.cascade.refusal_drops;
        stats.retirement_paths = self.cascade.paths;
        stats.retirement_latency_buckets = self.cascade.latency_buckets;
        stats.retirement_max_depth = self.cascade.max_depth;
        stats.retirement_ns = self.cascade.latency_ns;
        stats.retirement_max_ns = self.cascade.max_latency_ns;
        stats.deeper_link_records[1] += self.cascade.deeper_link_records;
        stats.deeper_link_pages[1] += self.cascade.deeper_link_pages;
        for reason in 0..crate::RootReason::COUNT {
            stats.root_records[1][reason] += self.cascade.root_records[reason];
            stats.root_pages[1][reason] += self.cascade.root_pages[reason];
        }
        stats.fetch_failed += self.pool_fetch_failed;
        stats.bytes_in += self.pool_bytes_in;
        for (index, count) in self.cascade.dropped.iter().enumerate() {
            stats.dropped[6 + index] += count;
        }
        stats.pool_inbound_rates = Some(self.rates.rates());
        stats
    }

    fn close(&mut self) -> Result<()> {
        self.inner.drain_on_shutdown();
        self.drain_memory();
        let pool = PoolPort::close(&mut self.pool);
        let inner = self.inner.close();
        pool.and(inner)
    }

    fn export_pinned(&mut self, export: ExportId, chain: ExportChain) -> Result<()> {
        PoolPort::export_pinned(&mut self.pool, export, chain);
        Ok(())
    }

    fn export_refused(&mut self, export: ExportId, reason: ExportRefusal) {
        PoolPort::export_refused(&mut self.pool, export, reason);
    }

    fn evictions_lost(&mut self) {
        self.inner.evictions_lost();
        PoolPort::evictions_lost(&self.pool);
    }

    fn compacted(&mut self, evicted: PrefixKey, heir: PrefixKey) {
        self.inner.compacted(evicted, heir);
    }

    fn evicted(&mut self, key: PrefixKey, heir: Option<&PublishedCheckpoint>) {
        self.inner.evicted(key, heir);
        PoolPort::evicted(
            &self.pool,
            key,
            Tier::Gpu,
            heir.map(|heir| IndexEntry {
                key: heir.key,
                parent: heir.parent(),
                bucket: heir.bucket,
                tail_pages: heir.tail_pages as u32,
                row: true,
                tier: Tier::Gpu,
                bytes: heir.tail_pages as u64 * self.page_record_bytes + self.row_record_bytes,
                packed: false,
                required_profiles: Vec::new(),
            }),
        );
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod perf_tests {
    use super::*;
    use crate::{
        Layout, PageId, Retirement, Retiring, StateSlotId,
        pool::Answer,
        testing::{TestHistory, geometry},
    };
    use std::sync::Arc;

    #[derive(Default)]
    struct BenchLocal;

    impl HostStore for BenchLocal {
        fn lookup(&mut self, _: &dyn History, _: u64, _: u64) -> Option<HostHit> {
            None
        }
        fn store(&mut self, _: &PublishedCheckpoint) -> Result<StoreOutcome> {
            Ok(StoreOutcome::Queued)
        }
        fn can_fetch(&self, _: &HostHit) -> bool {
            true
        }
        fn fetch(&mut self, _: HostHit, _: InboundTicket) -> Result<()> {
            Ok(())
        }
        fn poll(&mut self, _: &mut Vec<StoreEvent>) -> Result<()> {
            Ok(())
        }
        fn stats(&self) -> StoreStats {
            StoreStats::default()
        }
        fn evicted(&mut self, _: PrefixKey, _: Option<&PublishedCheckpoint>) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    impl crate::store::TierStore for BenchLocal {
        fn begin_pool_drain(&mut self) -> Option<(usize, u64)> {
            None
        }
        fn pending_pool_drain(&self) -> usize {
            0
        }
        fn announce_to(&mut self, _: Announcer) {}
        fn pin_export(
            &mut self,
            _: Tier,
            _: PrefixKey,
            _: u64,
            _: bool,
        ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
            Err(ExportRefusal::Busy)
        }
        fn set_spill(&mut self, _: bool) {}
        fn retirement_predecessor(&self, _: PrefixKey, _: bool) -> Option<Retiring> {
            None
        }
        fn take_retiring(&mut self) -> Vec<Retiring> {
            Vec::new()
        }
        fn retired(&mut self, _: PrefixKey, _: Tier, _: Retirement, _: &[Retiring]) {}
    }

    struct BenchPool {
        announcer: Announcer,
        next_id: u64,
        pending_events: Vec<PoolEvent>,
    }

    impl BenchPool {
        fn new() -> Self {
            let announcer = Announcer::new(Arc::new(tokio::sync::Notify::new()));
            Self {
                announcer,
                next_id: 1,
                pending_events: Vec::new(),
            }
        }
    }

    impl PoolPort for BenchPool {
        fn begin_lookup(&self, _: &dyn History, resident: u64) -> LookupTicket {
            LookupTicket::watched_at(LookupState::Pending, resident, || {})
        }
        fn fetch(&mut self, _: PoolFetch) -> Result<u64> {
            let id = self.next_id;
            self.next_id += 1;
            Ok(id)
        }
        fn poll(&mut self, events: &mut Vec<PoolEvent>) -> Result<()> {
            events.append(&mut self.pending_events);
            Ok(())
        }
        fn saved(&self, _: IndexEntry) {}
        fn evicted(&self, _: PrefixKey, _: Tier, _: Option<IndexEntry>) {}
        fn evictions_lost(&self) {}
        fn put(&mut self, _: PutRequest) -> Result<u64> {
            Ok(1)
        }
        fn cancel_put(&mut self, _: u64) {}
        fn announcer(&self) -> Announcer {
            self.announcer.clone()
        }
        fn host_pinned(&mut self, _: ExportId, _: Box<dyn HostPin>) {}
        fn export_pinned(&mut self, _: ExportId, _: ExportChain) {}
        fn export_refused(&mut self, _: ExportId, _: ExportRefusal) {}
        fn ready(&self) -> bool {
            true
        }
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct RecordingLocal {
        hit: Option<HostHit>,
        fetches: Vec<(HostHit, InboundTicket)>,
        events: Vec<StoreEvent>,
    }

    impl RecordingLocal {
        fn new(hit: Option<HostHit>) -> Self {
            Self {
                hit,
                fetches: Vec::new(),
                events: Vec::new(),
            }
        }
    }

    impl HostStore for RecordingLocal {
        fn lookup(&mut self, _: &dyn History, resident: u64, before: u64) -> Option<HostHit> {
            self.hit
                .clone()
                .filter(|h| h.resident_tokens == resident && h.consumed_tokens < before)
        }
        fn store(&mut self, _: &PublishedCheckpoint) -> Result<StoreOutcome> {
            Ok(StoreOutcome::Queued)
        }
        fn can_fetch(&self, _: &HostHit) -> bool {
            self.hit.is_some()
        }
        fn fetch(&mut self, hit: HostHit, ticket: InboundTicket) -> Result<()> {
            self.fetches.push((hit, ticket));
            Ok(())
        }
        fn poll(&mut self, events: &mut Vec<StoreEvent>) -> Result<()> {
            events.append(&mut self.events);
            Ok(())
        }
        fn stats(&self) -> StoreStats {
            StoreStats::default()
        }
        fn evicted(&mut self, _: PrefixKey, _: Option<&PublishedCheckpoint>) {}
        fn close(&mut self) -> Result<()> {
            Ok(())
        }
    }

    impl crate::store::TierStore for RecordingLocal {
        fn begin_pool_drain(&mut self) -> Option<(usize, u64)> {
            None
        }
        fn pending_pool_drain(&self) -> usize {
            0
        }
        fn announce_to(&mut self, _: Announcer) {}
        fn pin_export(
            &mut self,
            _: Tier,
            _: PrefixKey,
            _: u64,
            _: bool,
        ) -> std::result::Result<Box<dyn HostPin>, ExportRefusal> {
            Err(ExportRefusal::Busy)
        }
        fn set_spill(&mut self, _: bool) {}
        fn retirement_predecessor(&self, _: PrefixKey, _: bool) -> Option<Retiring> {
            None
        }
        fn take_retiring(&mut self) -> Vec<Retiring> {
            Vec::new()
        }
        fn retired(&mut self, _: PrefixKey, _: Tier, _: Retirement, _: &[Retiring]) {}
    }

    #[test]
    fn skip_key_borrowed_lookup_and_expiry_parity() {
        use std::hash::{Hash, Hasher};

        let src_a = SourceRef {
            instance: b"inst-a".to_vec(),
            session_incarnation: 10,
        };
        let src_b = SourceRef {
            instance: b"inst-a".to_vec(),
            session_incarnation: 11,
        };
        let owned = SkipKey {
            source: src_a.clone(),
            tier: Tier::Dram,
        };
        let borrowed: (&[u8], u64, Tier) = (&src_a.instance, src_a.session_incarnation, Tier::Dram);

        let mut h1 = std::collections::hash_map::DefaultHasher::new();
        owned.hash(&mut h1);
        let mut h2 = std::collections::hash_map::DefaultHasher::new();
        (&borrowed as &dyn SkipKeyRef).hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());

        let layout = Layout::new(&[geometry(16, &[("k", 4096)], 4096)]).unwrap();
        let identity = Identity {
            model: [7; 32],
            layout: [1; 16],
        };
        let mut store = PooledStore::new(BenchLocal, BenchPool::new(), identity, &layout);
        let now = Instant::now();
        store
            .skip
            .insert((src_a.clone(), Tier::Dram), now + Duration::from_secs(10));
        store
            .skip
            .insert((src_b.clone(), Tier::Nvme), now - Duration::from_millis(1));

        let mk_cand = |source: SourceRef, tier: Tier| PoolCandidate {
            plan: plan::Candidate {
                level: Level::HostDram,
                source: SourceId(1),
                key: PrefixKey {
                    digest: [1; 16],
                    consumed_tokens: 16,
                },
                begin_tokens: 0,
                skip_pages: 0,
                nodes: Vec::new(),
            },
            source,
            tier,
        };

        assert!(!store.usable(now, &mk_cand(src_a.clone(), Tier::Dram)));
        assert!(store.usable(now, &mk_cand(src_a.clone(), Tier::Nvme)));
        assert!(store.usable(now, &mk_cand(src_b.clone(), Tier::Dram)));
        // Expired entry is immediately usable even before poll() prunes it.
        assert!(store.usable(now, &mk_cand(src_b.clone(), Tier::Nvme)));

        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert_eq!(store.skip.len(), 1);
        assert!(store.skip.contains_key(&(src_a, Tier::Dram)));
    }

    #[test]
    fn lookup_for_skips_suppressed_duplicate_source_key_candidate() {
        const PT: u64 = 16;
        let layout = Layout::new(&[geometry(PT, &[("k", 4096)], 4096)]).unwrap();
        let identity = Identity {
            model: [7; 32],
            layout: [1; 16],
        };
        let mut h = TestHistory::new([7; 32]);
        h.append(&(0..64u32).collect::<Vec<_>>(), &[]).unwrap();
        let k1 = h.key_at(64).unwrap();
        let nodes = vec![plan::ChainNode {
            key: k1,
            tail_pages: 4,
        }];
        let suppressed_source = SourceRef {
            instance: b"busy-peer".to_vec(),
            session_incarnation: 1,
        };
        let usable_source = SourceRef {
            instance: b"healthy-peer".to_vec(),
            session_incarnation: 2,
        };
        let plan_cand = plan::Candidate {
            level: Level::HostDram,
            source: SourceId(42),
            key: k1,
            begin_tokens: 0,
            skip_pages: 0,
            nodes,
        };
        let answer = Arc::new(Answer {
            candidates: vec![
                PoolCandidate {
                    plan: plan_cand.clone(),
                    source: suppressed_source.clone(),
                    tier: Tier::Dram,
                },
                PoolCandidate {
                    plan: plan_cand,
                    source: usable_source.clone(),
                    tier: Tier::Nvme,
                },
            ],
        });

        let mut store = PooledStore::new(BenchLocal, BenchPool::new(), identity, &layout);
        store.skip.insert(
            (suppressed_source, Tier::Dram),
            Instant::now() + Duration::from_secs(30),
        );
        let ticket = LookupTicket::watched_at(LookupState::Ready(answer), 0, || {});
        let hit = store.lookup_for(Some(&ticket), &h, 0, 128).expect("hit");
        // Must select the second (usable) candidate, not the skipped first one.
        assert_eq!(hit.tier, Tier::Nvme);
        assert!(store.candidate_scratch.is_empty());
    }

    #[test]
    fn plan_bucket_randomized_differential_parity_vs_flat_map() {
        // Frozen pre-change flat-map oracle semantics from commit 29073c14:
        // `plans: HashMap<(PrefixKey, u64), u64>` with `if plans.len() >= PLANS { plans.clear(); }`,
        // insert `(key, resident) -> tag`, and on fetch:
        // `let hit = plans.remove(&(key, resident)); if hit.is_some() { plans.retain(|(k, _), _| *k != key); }`.
        const CAP: usize = 32;
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            }
        }

        let mk_key = |k: u64| {
            let mut digest = [0u8; 16];
            digest[..8].copy_from_slice(&k.to_le_bytes());
            PrefixKey {
                digest,
                consumed_tokens: (k + 1) * 16,
            }
        };
        let mk_planned = |tag: u64, key: PrefixKey| Planned {
            plan: Plan {
                identity: Identity {
                    model: [7; 32],
                    layout: [1; 16],
                },
                resident: 0,
                part: plan::Part {
                    level: Level::HostDram,
                    source: SourceId(tag),
                    begin_tokens: 0,
                    end: key,
                    first_page: 0,
                    dest_page: 0,
                    pages: 1,
                    row: true,
                    chain: vec![key],
                },
            },
            local: None,
            candidate: PoolCandidate {
                plan: plan::Candidate {
                    level: Level::HostDram,
                    source: SourceId(tag),
                    key,
                    begin_tokens: 0,
                    skip_pages: 0,
                    nodes: Vec::new(),
                },
                source: SourceRef {
                    instance: Vec::new(),
                    session_incarnation: tag,
                },
                tier: Tier::Dram,
            },
        };

        let mut rng = SplitMix64(0x5eed_cafe_1234_5678);
        let mut oracle: HashMap<(PrefixKey, u64), u64> = HashMap::new();
        let mut buckets: HashMap<PrefixKey, PlanBucket> = HashMap::new();
        let mut count = 0usize;

        for step in 0..2500u64 {
            let key = mk_key(rng.next() % 18);
            let resident = (rng.next() % 4) * 16;
            let op = rng.next() % 10;
            if op < 5 {
                // Insert / overwrite (mirrors lookup_for).
                if oracle.len() >= CAP {
                    oracle.clear();
                }
                oracle.insert((key, resident), step);

                if count >= CAP {
                    buckets.clear();
                    count = 0;
                }
                let planned = mk_planned(step, key);
                match buckets.entry(key) {
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        slot.insert(PlanBucket::One(resident, planned));
                        count += 1;
                    }
                    std::collections::hash_map::Entry::Occupied(mut slot) => {
                        if slot.get_mut().upsert(resident, planned) {
                            count += 1;
                        }
                    }
                }
            } else if op < 8 {
                // Fetch (mirrors PooledStore::fetch).
                let oracle_hit = oracle.remove(&(key, resident));
                if oracle_hit.is_some() {
                    oracle.retain(|(k, _), _| *k != key);
                }

                let bucket_hit = match buckets.entry(key) {
                    std::collections::hash_map::Entry::Occupied(entry)
                        if entry.get().contains(resident) =>
                    {
                        let (planned, removed) = entry.remove().take_matching(resident);
                        count -= removed;
                        Some(planned.plan.part.source.0)
                    }
                    _ => None,
                };
                assert_eq!(bucket_hit, oracle_hit, "fetch mismatch at step {step}");
            } else {
                // can_fetch query.
                let expected = oracle.contains_key(&(key, resident));
                let actual = buckets
                    .get(&key)
                    .is_some_and(|bucket| bucket.contains(resident));
                assert_eq!(actual, expected, "can_fetch mismatch at step {step}");
            }
            assert_eq!(count, oracle.len(), "plan_count mismatch at step {step}");
            let sum: usize = buckets.values().map(PlanBucket::len).sum();
            assert_eq!(sum, count, "bucket sum invariant violated at step {step}");
        }
    }

    #[test]
    fn restore_by_id_index_out_of_order_unknown_and_local_fallback() {
        const PT: u64 = 16;
        let layout = Layout::new(&[geometry(PT, &[("k", 4096)], 4096)]).unwrap();
        let identity = Identity {
            model: [7; 32],
            layout: [1; 16],
        };

        // Build 8 distinct histories/answers + 1 fallback history with a local hit.
        let mut histories = Vec::new();
        let mut answers = Vec::new();
        for i in 0..8usize {
            let mut h = TestHistory::new([7; 32]);
            let base = (i as u32) * 256;
            h.append(&(0..64u32).map(|t| base + t).collect::<Vec<_>>(), &[])
                .unwrap();
            let k = h.key_at(64).unwrap();
            let ans = Arc::new(Answer {
                candidates: vec![PoolCandidate {
                    plan: plan::Candidate {
                        level: Level::HostDram,
                        source: SourceId(1),
                        key: k,
                        begin_tokens: 0,
                        skip_pages: 0,
                        nodes: vec![plan::ChainNode {
                            key: k,
                            tail_pages: 4,
                        }],
                    },
                    source: SourceRef {
                        instance: b"peer-1".to_vec(),
                        session_incarnation: 1,
                    },
                    tier: Tier::Dram,
                }],
            });
            histories.push((h, k));
            answers.push(ans);
        }

        // Local hit for index 0 so index 0 can fall back locally when its pool fetch fails.
        let fallback_key = histories[0].1;
        let local_hit = HostHit {
            key: fallback_key,
            consumed_tokens: 64,
            resident_tokens: 0,
            pages: 4,
            bytes: 4 * layout.page_record_bytes + layout.row_record_bytes,
            tier: Tier::Nvme,
            pooled: false,
            estimated_seconds: 10.0,
            chain: Match {
                key: fallback_key,
                consumed_tokens: 64,
                resident_tokens: 0,
                nodes: vec![fallback_key],
                skip_pages: 0,
                pages: 4,
            },
        };
        let mut store = PooledStore::new(
            RecordingLocal::new(Some(local_hit)),
            BenchPool::new(),
            identity,
            &layout,
        );

        let mut fetch_ids = Vec::new();
        for i in 0..8usize {
            let ticket =
                LookupTicket::watched_at(LookupState::Ready(Arc::clone(&answers[i])), 0, || {});
            let hit = store
                .lookup_for(Some(&ticket), &histories[i].0, 0, 128)
                .expect("pool hit");
            assert!(hit.pooled);
            let id = store.pool.next_id;
            let inbound = InboundTicket {
                key: hit.key,
                pages: (0..hit.pages).map(|p| PageId(p as u32)).collect(),
                slot: StateSlotId(i as u32),
            };
            store.fetch(hit, inbound).unwrap();
            fetch_ids.push(id);
        }
        assert_eq!(store.restores.len(), 8);
        assert_eq!(store.restore_by_id.len(), 8);
        assert_eq!(store.inbound_in_flight(), 8);

        // Stray unknown ID is ignored safely.
        store.pool.pending_events.push(PoolEvent::Fetched {
            id: 999_999,
            result: Ok(1234),
            excluded_wait: Duration::ZERO,
        });
        // Index 0 fails in pool with no_headroom -> falls back to local fetch.
        store.pool.pending_events.push(PoolEvent::Fetched {
            id: fetch_ids[0],
            result: Err(super::super::shared::FetchFailure {
                error: Error::new("no headroom"),
                source: Some((
                    SourceRef {
                        instance: b"peer-1".to_vec(),
                        session_incarnation: 1,
                    },
                    Tier::Dram,
                )),
                no_headroom: true,
            }),
            excluded_wait: Duration::ZERO,
        });
        // Complete remaining 7 out of order.
        for &idx in &[7, 2, 5, 1, 6, 3, 4] {
            store.pool.pending_events.push(PoolEvent::Fetched {
                id: fetch_ids[idx],
                result: Ok(16384),
                excluded_wait: Duration::ZERO,
            });
        }
        let mut events = Vec::new();
        store.poll(&mut events).unwrap();
        assert_eq!(events.len(), 7);
        assert_eq!(store.inner.fetches.len(), 1);
        assert_eq!(store.inner.fetches[0].0.key, fallback_key);
        assert!(store.restore_by_id.is_empty());
        assert_eq!(store.restores.len(), 1);
        assert_eq!(store.inbound_in_flight(), 1);
        assert_eq!(store.skip.len(), 1);

        // A duplicate stale pool completion for fetch_ids[0] does not disturb local fallback.
        store.pool.pending_events.push(PoolEvent::Fetched {
            id: fetch_ids[0],
            result: Ok(16384),
            excluded_wait: Duration::ZERO,
        });
        events.clear();
        store.poll(&mut events).unwrap();
        assert!(events.is_empty());
        assert_eq!(store.restores.len(), 1);

        // Local store finishes fallback -> clears `restores`.
        store.inner.events.push(StoreEvent::Fetched {
            key: fallback_key,
            result: Ok(16384),
        });
        store.poll(&mut events).unwrap();
        assert_eq!(events.len(), 1);
        assert!(store.restores.is_empty());
        assert!(store.restore_by_id.is_empty());
        assert_eq!(store.inbound_in_flight(), 0);
    }

    /// Host-specific, non-gating CPU microbenchmark for `PooledStore` lookup, fetch, poll, and
    /// completion accounting at `C256` concurrent plans/restores.
    #[test]
    #[ignore]
    fn bench_pooled_store_high_concurrency_ab() {
        const PT: u64 = 16;
        const BATCH: usize = 240;
        const ROUNDS: usize = 60;

        let layout = Layout::new(&[geometry(PT, &[("k", 4096)], 4096)]).unwrap();
        let identity = Identity {
            model: [7; 32],
            layout: [1; 16],
        };
        let mut histories = Vec::with_capacity(BATCH);
        let mut answers = Vec::with_capacity(BATCH);
        for i in 0..BATCH {
            let mut h = TestHistory::new([7; 32]);
            let base = (i as u32) * 512;
            let toks: Vec<u32> = (0..128).map(|t| base + t).collect();
            h.append(&toks, &[]).unwrap();
            let k1 = h.key_at(64).unwrap();
            let k2 = h.key_at(128).unwrap();
            let nodes = vec![
                plan::ChainNode {
                    key: k1,
                    tail_pages: 4,
                },
                plan::ChainNode {
                    key: k2,
                    tail_pages: 4,
                },
            ];
            let mut cands = Vec::with_capacity(8);
            for s in 0..8usize {
                let level = if s == 7 {
                    Level::HostDram
                } else {
                    Level::RemoteNvme
                };
                let tier = if s == 7 { Tier::Dram } else { Tier::Nvme };
                cands.push(PoolCandidate {
                    plan: plan::Candidate {
                        level,
                        source: SourceId((s + 1) as u64),
                        key: k2,
                        begin_tokens: 0,
                        skip_pages: 0,
                        nodes: nodes.clone(),
                    },
                    source: SourceRef {
                        instance: format!("peer-instance-{s:02}-host-cluster").into_bytes(),
                        session_incarnation: (s + 1) as u64,
                    },
                    tier,
                });
            }
            answers.push(Arc::new(Answer { candidates: cands }));
            histories.push(h);
        }

        let mut store = PooledStore::new(BenchLocal, BenchPool::new(), identity, &layout);
        let mut events = Vec::new();
        let start = Instant::now();
        let mut crc = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..ROUNDS {
            let mut hits = Vec::with_capacity(BATCH);
            for i in 0..BATCH {
                let ticket =
                    LookupTicket::watched_at(LookupState::Ready(Arc::clone(&answers[i])), 0, || {});
                let hit = store
                    .lookup_for(Some(&ticket), &histories[i], 0, 256)
                    .expect("pool hit");
                assert!(store.can_fetch(&hit));
                crc = crc.wrapping_mul(0x1000_0000_01b3) ^ hit.bytes;
                crc = crc.wrapping_mul(0x1000_0000_01b3) ^ hit.pages as u64;
                hits.push(hit);
            }
            let first_id = store.pool.next_id;
            for (i, hit) in hits.into_iter().enumerate() {
                let pages = (0..hit.pages).map(|p| PageId(p as u32)).collect();
                let ticket = InboundTicket {
                    key: hit.key,
                    pages,
                    slot: StateSlotId((i % 64) as u32),
                };
                store.fetch(hit, ticket).unwrap();
            }
            // Idle polls before completions arrive.
            for _ in 0..8 {
                events.clear();
                store.poll(&mut events).unwrap();
            }
            // Complete all restores in reverse order (worst case for linear scan).
            for i in (0..BATCH).rev() {
                store.pool.pending_events.push(PoolEvent::Fetched {
                    id: first_id + i as u64,
                    result: Ok(32768),
                    excluded_wait: Duration::ZERO,
                });
            }
            events.clear();
            store.poll(&mut events).unwrap();
            crc = crc.wrapping_mul(0x1000_0000_01b3) ^ events.len() as u64;
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1e3;
        println!("BENCH pooled_store_c240: {elapsed_ms:.3} ms ({ROUNDS} rounds, crc=0x{crc:016x})");
    }
}
