/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::protocol::{Encoder, Frame, PromptUsage, Protocol};
use super::websocket::CachedResponse;
use super::*;
use futures_util::{Stream, StreamExt};
use std::{io::Read, pin::Pin, task::Poll};

pub(super) fn error(
    protocol: Protocol,
    status: StatusCode,
    message: impl std::fmt::Display,
) -> Response {
    (status, Json(protocol.error(status, message))).into_response()
}
pub(super) fn previous_response_not_found_body(id: &str) -> Value {
    json!({
        "error": {
            "type": "invalid_request_error",
            "message": format!("Previous response with id '{id}' not found."),
            "param": "previous_response_id",
            "code": "previous_response_not_found",
        }
    })
}
pub(super) fn failure_body(state: &HttpState, protocol: Protocol, failure: Error) -> (StatusCode, Value) {
    let mut body = protocol.failure(&failure);
    let (status, message) = rejection_details(state, failure);
    body["error"]["message"] = message.into();
    (status, body)
}
fn failure_response(state: &HttpState, protocol: Protocol, failure: Error) -> Response {
    let (status, body) = failure_body(state, protocol, failure);
    (status, Json(body)).into_response()
}
fn rejection(
    state: &HttpState,
    protocol: Protocol,
    id: &str,
    stage: &str,
    failure: Error,
) -> Response {
    if state.log_to_stderr { log_failure(id, stage, &failure); }
    with_request_id(failure_response(state, protocol, failure), id)
}
fn with_request_id(mut response: Response, id: &str) -> Response {
    response
        .headers_mut()
        .insert("x-request-id", id.parse().unwrap());
    response
}
pub(super) fn log_failure(id: &str, stage: &str, failure: &Error) {
    eprintln!("{}", failure_log(SystemTime::now(), id, stage, failure));
}
fn failure_log(at: SystemTime, id: &str, stage: &str, failure: &Error) -> String {
    format!(
        "[{}] request_id={id} stage={stage} code={} message={:?}",
        httpdate::fmt_http_date(at),
        error_code(failure),
        failure.to_string(),
    )
}

fn rejection_details(state: &HttpState, failure: Error) -> (StatusCode, String) {
    let hint = match &failure {
        Error::Admission(AdmissionError::Context(_)) => &state.context_hint,
        Error::Admission(AdmissionError::Capacity(_)) => &state.capacity_hint,
        _ => "",
    };
    let message = if hint.is_empty() {
        failure.to_string()
    } else {
        format!("{failure}; {hint}")
    };
    (status(&failure), message)
}
fn decode_json_body(
    bytes: &[u8],
    encoding: &str,
    limit: usize,
) -> std::result::Result<(Value, Vec<u8>), (StatusCode, String)> {
    let invalid = |e: std::io::Error| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid compressed request: {e}"),
        )
    };
    let reader: Box<dyn Read + '_> = match encoding {
        "" | "identity" => Box::new(bytes),
        "gzip" => Box::new(flate2::read::MultiGzDecoder::new(bytes)),
        "deflate" => Box::new(flate2::read::ZlibDecoder::new(bytes)),
        "br" => Box::new(brotli::Decompressor::new(bytes, 4096)),
        "zstd" => {
            let mut reader = zstd::stream::read::Decoder::new(bytes).map_err(invalid)?;
            reader.window_log_max(25).map_err(invalid)?;
            Box::new(reader)
        }
        _ => {
            return Err((
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                "unsupported Content-Encoding".into(),
            ));
        }
    };
    let mut decoded = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_to_end(&mut decoded)
        .map_err(invalid)?;
    if decoded.len() > limit {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            "decoded request exceeds body limit".into(),
        ));
    }
    let body = serde_json::from_slice(&decoded).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            format!("invalid JSON request: {e}"),
        )
    })?;
    Ok((body, decoded))
}

pub(super) fn decode_body(
    bytes: &[u8],
    encoding: &str,
    limit: usize,
) -> std::result::Result<Value, (StatusCode, String)> {
    decode_json_body(bytes, encoding, limit).map(|(body, _)| body)
}

fn decode_request(
    protocol: Protocol,
    bytes: &[u8],
    encoding: &str,
    limit: usize,
    count: bool,
) -> std::result::Result<protocol::Decoded, PreparationError> {
    let (body, decoded_bytes) = decode_json_body(bytes, encoding, limit)
        .map_err(|(status, message)| PreparationError::Http(status, message))?;
    let mut decoded = protocol::decode(protocol, body, count).map_err(preparation_error)?;
    if decoded.request.tools.iter().any(|tool| tool.strict) {
        protocol::attach_raw_strict_tool_parameters(
            protocol,
            &decoded_bytes,
            &mut decoded.request.tools,
        )
        .map_err(preparation_error)?;
    }
    Ok(decoded)
}
pub(super) enum PreparationError {
    Http(StatusCode, String),
    Failure(Error),
    PreviousResponseNotFound(String),
}

impl PreparationError {
    pub(super) fn into_http_parts(self, state: &HttpState, protocol: Protocol) -> (StatusCode, Value) {
        match self {
            Self::Http(status, message) => (status, protocol.error(status, message)),
            Self::Failure(failure) => failure_body(state, protocol, failure),
            Self::PreviousResponseNotFound(id) => {
                (StatusCode::BAD_REQUEST, previous_response_not_found_body(&id))
            }
        }
    }
}

fn preparation_error(error: Error) -> PreparationError {
    match error {
        Error::Admission(AdmissionError::Invalid(_)) => {
            PreparationError::Http(StatusCode::BAD_REQUEST, error.to_string())
        }
        Error::Admission(_) => PreparationError::Failure(error),
        other => PreparationError::Http(StatusCode::BAD_REQUEST, other.to_string()),
    }
}

pub(super) enum Delivery {
    Frame(Frame),
    Cached(Arc<CachedResponse>),
    Complete(Value),
    Failed(Error, Frame),
}

pub(super) enum StartGenerationResult {
    Count(usize),
    Started(StartedGeneration),
    Error {
        status: StatusCode,
        body: Value,
        request_id: Option<String>,
    },
}

pub(super) struct StartedGeneration {
    pub id: String,
    pub streaming: bool,
    pub delivery: Pin<Box<dyn Stream<Item = Delivery> + Send>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StartMode {
    Http,
    CountTokens,
    WebSocket,
}

impl StartMode {
    fn is_count(self) -> bool {
        self == Self::CountTokens
    }

    fn is_websocket(self) -> bool {
        self == Self::WebSocket
    }
}

fn push_or_merge_message(messages: &mut Vec<inference::Message>, message: inference::Message) {
    if message.role == inference::Role::Assistant
        && messages
            .last()
            .is_some_and(|m| m.role == inference::Role::Assistant)
    {
        messages.last_mut().unwrap().parts.extend(message.parts);
    } else {
        messages.push(message);
    }
}

fn splice_responses_conversation(
    instructions: Option<&str>,
    previous: &[inference::Message],
    delta: Vec<inference::Message>,
) -> (Vec<inference::Message>, Vec<inference::Message>) {
    let mut canonical = previous.to_vec();
    for message in delta {
        push_or_merge_message(&mut canonical, message);
    }
    let mut with_instructions =
        Vec::with_capacity(canonical.len() + usize::from(instructions.is_some()));
    if let Some(text) = instructions {
        with_instructions.push(inference::Message {
            role: inference::Role::System,
            parts: vec![inference::Part::Text(text.to_owned())],
            phase: None,
        });
    }
    with_instructions.extend(canonical.iter().cloned());
    (canonical, with_instructions)
}

const MAX_HTTP_PREFIX_CACHE_ENTRIES: usize = 1_024;
const MAX_HTTP_PREFIX_CACHE_ENTRIES_SCALED: usize = 8_192;
const MAX_HTTP_PREFIX_CACHE_BYTES: usize = 192 * 1024 * 1024;
const MAX_HTTP_PREFIX_CACHE_BYTES_SCALED: usize = 1_024 * 1024 * 1024;
const HTTP_PREFIX_CACHE_ENTRIES_PER_SLOT: usize = 4;
const HTTP_PREFIX_CACHE_BYTES_PER_SLOT: usize = 512 * 1024;

const TIER_PROBATIONARY: u8 = 0;
const TIER_PROTECTED: u8 = 1;
/// Cap the protected SLRU tier at 75% of cache capacity (entries and bytes) so
/// stale warm sessions demote cleanly back to probationary instead of pinning
/// capacity forever under turnover.
const PROTECTED_CAP_NUM: usize = 3;
const PROTECTED_CAP_DEN: usize = 4;
/// Upper bound a sibling worker waits on an in-flight `sys_key` pioneer before
/// falling back to independent rendering.
const SINGLE_FLIGHT_WAIT_TIMEOUT: Duration = Duration::from_secs(5);

enum SingleFlightState<V> {
    Pending,
    Ready(Arc<V>),
    Failed,
}

struct SingleFlightCell<V> {
    state: Mutex<SingleFlightState<V>>,
    cv: std::sync::Condvar,
}

impl<V> SingleFlightCell<V> {
    fn new() -> Self {
        Self {
            state: Mutex::new(SingleFlightState::Pending),
            cv: std::sync::Condvar::new(),
        }
    }

    fn wait(&self, timeout: Duration) -> Option<Arc<V>> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = Instant::now() + timeout;
        while matches!(*guard, SingleFlightState::Pending) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return None;
            }
            let (next, res) = self
                .cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next;
            if res.timed_out() {
                break;
            }
        }
        match &*guard {
            SingleFlightState::Ready(v) => Some(v.clone()),
            SingleFlightState::Pending | SingleFlightState::Failed => None,
        }
    }

    fn complete(&self, value: Option<Arc<V>>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, SingleFlightState::Pending) {
            *guard = match value {
                Some(v) => SingleFlightState::Ready(v),
                None => SingleFlightState::Failed,
            };
            self.cv.notify_all();
        }
    }
}

/// RAII pioneer lease for a cold `sys_key` render. Publishes the rendered
/// prefix into the cache and wakes all coalesced sibling waiters; if dropped
/// without publishing (error or panic), removes the inflight entry and wakes
/// waiters so no sibling stalls.
struct PrefixFlightGuard<'a, V> {
    cache: &'a Mutex<RenderedPrefixCache<V>>,
    sys_key: u64,
    cell: Arc<SingleFlightCell<V>>,
    finished: bool,
}

impl<V> PrefixFlightGuard<'_, V> {
    fn publish_sized(
        mut self,
        keys: &[u64],
        prefix: Arc<V>,
        bytes: usize,
        matched_key: Option<u64>,
    ) {
        {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.publish_keys_sized(keys, prefix.clone(), bytes, matched_key);
            cache.clear_inflight_if_same(self.sys_key, &self.cell);
        }
        self.cell.complete(Some(prefix));
        self.finished = true;
    }
}

impl PrefixFlightGuard<'_, crate::frontend::RenderedPrefix> {
    fn publish(
        self,
        keys: &[u64],
        prefix: Arc<crate::frontend::RenderedPrefix>,
        matched_key: Option<u64>,
    ) {
        let bytes = prefix.estimated_bytes();
        self.publish_sized(keys, prefix, bytes, matched_key);
    }
}

impl<V> Drop for PrefixFlightGuard<'_, V> {
    fn drop(&mut self) {
        if !self.finished {
            {
                let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
                cache.clear_inflight_if_same(self.sys_key, &self.cell);
            }
            self.cell.complete(None);
        }
    }
}

struct CachedPrefixEntry<V> {
    prefix: Arc<V>,
    last_used: u64,
    tier: u8,
    estimated_bytes: usize,
}

/// Bounded O(log N) 2-tier scan-resistant SLRU cache of [`crate::frontend::RenderedPrefix`]
/// handles keyed by incremental conversation-prefix fingerprints, with single-flight
/// coalescing on shared `sys_key` (`keys[0]`) cold-arrival bursts so concurrent requests
/// skip redundant prefix tokenization and 1-hit cold-churn sessions never evict hot
/// multi-turn warm sessions or shared system prompts.
pub(super) struct RenderedPrefixCache<V = crate::frontend::RenderedPrefix> {
    entries: std::collections::HashMap<u64, CachedPrefixEntry<V>>,
    /// Exact 2-tier SLRU order (`(tier, last_used) -> key`): probationary (`0`) entries
    /// always sort ahead of protected (`1`) entries for O(log N) scan-resistant eviction.
    lru_order: std::collections::BTreeMap<(u8, u64), u64>,
    /// Tracks `(ref_count_in_cache, bytes)` per unique `Arc<V>` allocation so
    /// storing the same prefix under both `full_key` and `sys_key` counts its bytes once.
    arc_counts: std::collections::HashMap<usize, (usize, usize)>,
    /// Active cold-arrival `sys_key` renders being coalesced across frontend workers.
    inflight: std::collections::HashMap<u64, Arc<SingleFlightCell<V>>>,
    total_bytes: usize,
    protected_entries: usize,
    protected_bytes: usize,
    tick: u64,
    max_entries: usize,
    max_bytes: usize,
}

impl<V> Default for RenderedPrefixCache<V> {
    fn default() -> Self {
        Self::with_limits(MAX_HTTP_PREFIX_CACHE_ENTRIES, MAX_HTTP_PREFIX_CACHE_BYTES)
    }
}

impl<V> RenderedPrefixCache<V> {
    pub(super) fn for_fleet_slots(active_fleet_slots: usize) -> Self {
        let max_entries = active_fleet_slots
            .saturating_mul(HTTP_PREFIX_CACHE_ENTRIES_PER_SLOT)
            .clamp(
                MAX_HTTP_PREFIX_CACHE_ENTRIES,
                MAX_HTTP_PREFIX_CACHE_ENTRIES_SCALED,
            );
        let max_bytes = active_fleet_slots
            .saturating_mul(HTTP_PREFIX_CACHE_BYTES_PER_SLOT)
            .clamp(MAX_HTTP_PREFIX_CACHE_BYTES, MAX_HTTP_PREFIX_CACHE_BYTES_SCALED);
        Self::with_limits(max_entries, max_bytes)
    }

    fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            lru_order: std::collections::BTreeMap::new(),
            arc_counts: std::collections::HashMap::new(),
            inflight: std::collections::HashMap::new(),
            total_bytes: 0,
            protected_entries: 0,
            protected_bytes: 0,
            tick: 0,
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(2),
        }
    }

    fn next_stamp(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn clear_inflight_if_same(&mut self, sys_key: u64, cell: &Arc<SingleFlightCell<V>>) {
        if self
            .inflight
            .get(&sys_key)
            .is_some_and(|existing| Arc::ptr_eq(existing, cell))
        {
            self.inflight.remove(&sys_key);
        }
    }

    /// Sets `key`'s tier and refreshes its recency stamp, returning a clone of its prefix.
    fn set_tier_and_touch(&mut self, key: u64, new_tier: u8) -> Option<Arc<V>> {
        let new_stamp = self.next_stamp();
        let entry = self.entries.get_mut(&key)?;
        let old_tier = entry.tier;
        let old_stamp = entry.last_used;
        self.lru_order.remove(&(old_tier, old_stamp));
        if old_tier != new_tier {
            if new_tier == TIER_PROTECTED {
                self.protected_entries = self.protected_entries.saturating_add(1);
                self.protected_bytes = self.protected_bytes.saturating_add(entry.estimated_bytes);
            } else {
                self.protected_entries = self.protected_entries.saturating_sub(1);
                self.protected_bytes = self.protected_bytes.saturating_sub(entry.estimated_bytes);
            }
            entry.tier = new_tier;
        }
        entry.last_used = new_stamp;
        self.lru_order.insert((new_tier, new_stamp), key);
        Some(entry.prefix.clone())
    }

    /// Refreshes `key`'s recency stamp within its existing tier without promoting
    /// a soon-to-be-superseded parent turn key into the protected tier.
    fn touch_keep_tier(&mut self, key: u64) -> Option<Arc<V>> {
        let new_stamp = self.next_stamp();
        let entry = self.entries.get_mut(&key)?;
        let tier = entry.tier;
        let old_stamp = entry.last_used;
        self.lru_order.remove(&(tier, old_stamp));
        entry.last_used = new_stamp;
        self.lru_order.insert((tier, new_stamp), key);
        Some(entry.prefix.clone())
    }

    /// Demotes the stalest protected entries back to the probationary tier when
    /// the protected tier exceeds 75% of cache capacity, preserving room for
    /// newly arriving multi-turn sessions while keeping dead sessions reclaimable.
    fn demote_protected_if_needed(&mut self) {
        let max_prot_entries = (self.max_entries.saturating_mul(PROTECTED_CAP_NUM)
            / PROTECTED_CAP_DEN)
            .min(self.max_entries.saturating_sub(1));
        let max_prot_bytes =
            self.max_bytes.saturating_mul(PROTECTED_CAP_NUM) / PROTECTED_CAP_DEN;
        while self.protected_entries > max_prot_entries
            || (self.protected_entries > 1 && self.protected_bytes > max_prot_bytes)
        {
            let Some((&(tier, old_stamp), &victim)) =
                self.lru_order.range((TIER_PROTECTED, 0)..).next()
            else {
                break;
            };
            debug_assert_eq!(tier, TIER_PROTECTED);
            self.lru_order.remove(&(tier, old_stamp));
            let new_stamp = self.next_stamp();
            if let Some(entry) = self.entries.get_mut(&victim) {
                entry.tier = TIER_PROBATIONARY;
                entry.last_used = new_stamp;
                self.protected_entries = self.protected_entries.saturating_sub(1);
                self.protected_bytes = self.protected_bytes.saturating_sub(entry.estimated_bytes);
                self.lru_order.insert((TIER_PROBATIONARY, new_stamp), victim);
            }
        }
    }

    fn lookup_deepest_with_key(&mut self, keys: &[u64]) -> Option<(u64, Arc<V>)> {
        for (idx, &key) in keys.iter().enumerate().rev() {
            if !self.entries.contains_key(&key) {
                continue;
            }
            let prefix = if idx == 0 {
                // Direct reuse of `keys[0]` (shared `sys_key` across sessions, or
                // single-key lookup): promote and keep protected.
                self.set_tier_and_touch(key, TIER_PROTECTED)?
            } else {
                // Deeper multi-turn hit: keep the matched parent in its current tier
                // (it will be superseded and demoted once the new turn publishes) while
                // keeping the shared root `sys_key` (`keys[0]`) warm and protected.
                let prefix = self.touch_keep_tier(key)?;
                let _ = self.set_tier_and_touch(keys[0], TIER_PROTECTED);
                prefix
            };
            self.demote_protected_if_needed();
            return Some((key, prefix));
        }
        None
    }

    #[cfg(test)]
    fn lookup_deepest(&mut self, keys: &[u64]) -> Option<Arc<V>> {
        self.lookup_deepest_with_key(keys).map(|(_, p)| p)
    }

    /// Look up the deepest cached prefix or coalesce concurrent cold arrivals
    /// sharing `keys[0]` behind one pioneer render (`PrefixFlightGuard`).
    /// Returns `(matched_key_and_prefix, optional_pioneer_guard)`.
    fn begin_lookup<'a>(
        cache_mutex: &'a Mutex<Self>,
        keys: &[u64],
    ) -> (Option<(u64, Arc<V>)>, Option<PrefixFlightGuard<'a, V>>) {
        let waiter = {
            let mut cache = cache_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(hit) = cache.lookup_deepest_with_key(keys) {
                return (Some(hit), None);
            }
            if keys.len() <= 1 {
                return (None, None);
            }
            let sys_key = keys[0];
            if let Some(existing) = cache.inflight.get(&sys_key) {
                (sys_key, existing.clone())
            } else {
                let cell = Arc::new(SingleFlightCell::new());
                cache.inflight.insert(sys_key, cell.clone());
                return (
                    None,
                    Some(PrefixFlightGuard {
                        cache: cache_mutex,
                        sys_key,
                        cell,
                        finished: false,
                    }),
                );
            }
        };
        let (sys_key, cell) = waiter;
        let waited = cell.wait(SINGLE_FLIGHT_WAIT_TIMEOUT);
        if let Some(prefix) = waited {
            let mut cache = cache_mutex.lock().unwrap_or_else(|e| e.into_inner());
            if cache.set_tier_and_touch(sys_key, TIER_PROTECTED).is_some() {
                cache.demote_protected_if_needed();
            }
            (Some((sys_key, prefix)), None)
        } else {
            (None, None)
        }
    }

    /// Continuation-aware SLRU publish:
    /// - A proven multi-turn continuation (`matched_key` is a deeper prior turn
    ///   key, not just `sys_key`) inserts its new live head directly into
    ///   `TIER_PROTECTED` and demotes the superseded parent key back to
    ///   `TIER_PROBATIONARY` so dead prior turns never evict live sessions.
    /// - A cold first turn (`matched_key` is `None` or only `sys_key`) inserts
    ///   into `TIER_PROBATIONARY` so continuous one-shot cold-arrival churn
    ///   evicts itself before touching warm multi-turn sessions.
    fn publish_keys_sized(
        &mut self,
        keys: &[u64],
        prefix: Arc<V>,
        bytes: usize,
        matched_key: Option<u64>,
    ) {
        let sys_key = (keys.len() > 1).then(|| keys[0]);
        let is_continuation = matched_key.is_some() && matched_key != sys_key;
        if let Some(&full_key) = keys.last() {
            if is_continuation
                && let Some(parent) = matched_key
                && parent != full_key
            {
                let _ = self.set_tier_and_touch(parent, TIER_PROBATIONARY);
            }
            let tier = if is_continuation {
                TIER_PROTECTED
            } else {
                TIER_PROBATIONARY
            };
            self.insert_sized_with_tier(full_key, prefix.clone(), bytes, tier);
        }
        if let Some(sk) = sys_key
            && !self.entries.contains_key(&sk)
        {
            self.insert_sized_with_tier(sk, prefix, bytes, TIER_PROBATIONARY);
        }
    }

    fn release_arc_bytes(&mut self, prefix: &Arc<V>) {
        let ptr = Arc::as_ptr(prefix) as usize;
        if let std::collections::hash_map::Entry::Occupied(mut occ) = self.arc_counts.entry(ptr) {
            let (count, bytes) = occ.get_mut();
            *count = count.saturating_sub(1);
            if *count == 0 {
                let b = *bytes;
                occ.remove();
                self.total_bytes = self.total_bytes.saturating_sub(b);
            }
        }
    }

    fn track_arc_bytes(&mut self, prefix: &Arc<V>, bytes: usize) {
        let ptr = Arc::as_ptr(prefix) as usize;
        match self.arc_counts.entry(ptr) {
            std::collections::hash_map::Entry::Occupied(mut occ) => {
                occ.get_mut().0 = occ.get().0.saturating_add(1);
            }
            std::collections::hash_map::Entry::Vacant(vac) => {
                vac.insert((1, bytes));
                self.total_bytes = self.total_bytes.saturating_add(bytes);
            }
        }
    }

    #[cfg(test)]
    fn insert_sized(&mut self, key: u64, prefix: Arc<V>, estimated_bytes: usize) {
        self.insert_sized_with_tier(key, prefix, estimated_bytes, TIER_PROBATIONARY);
    }

    fn insert_sized_with_tier(
        &mut self,
        key: u64,
        prefix: Arc<V>,
        estimated_bytes: usize,
        tier: u8,
    ) {
        let bytes = estimated_bytes.max(1);
        if bytes > self.max_bytes / 2 {
            return;
        }
        let stamp = self.next_stamp();
        let ptr = Arc::as_ptr(&prefix) as usize;
        if let Some(existing) = self.entries.get_mut(&key) {
            let old_tier = existing.tier;
            let old_stamp = existing.last_used;
            let old_bytes = existing.estimated_bytes;
            let eff_tier = old_tier.max(tier);
            let old = std::mem::replace(&mut existing.prefix, prefix);
            existing.last_used = stamp;
            existing.tier = eff_tier;
            existing.estimated_bytes = bytes;
            self.lru_order.remove(&(old_tier, old_stamp));
            self.lru_order.insert((eff_tier, stamp), key);
            if old_tier == TIER_PROTECTED {
                self.protected_bytes = self.protected_bytes.saturating_sub(old_bytes);
            }
            if eff_tier == TIER_PROTECTED {
                if old_tier != TIER_PROTECTED {
                    self.protected_entries = self.protected_entries.saturating_add(1);
                }
                self.protected_bytes = self.protected_bytes.saturating_add(bytes);
            }
            if Arc::as_ptr(&old) as usize != ptr {
                let new_arc = existing.prefix.clone();
                self.release_arc_bytes(&old);
                self.track_arc_bytes(&new_arc, bytes);
            }
            self.demote_protected_if_needed();
            return;
        }
        let added_bytes = if self.arc_counts.contains_key(&ptr) {
            0
        } else {
            bytes
        };
        while (self.entries.len() >= self.max_entries
            || self.total_bytes.saturating_add(added_bytes) > self.max_bytes)
            && !self.entries.is_empty()
        {
            let Some((_, victim)) = self.lru_order.pop_first() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim) {
                if removed.tier == TIER_PROTECTED {
                    self.protected_entries = self.protected_entries.saturating_sub(1);
                    self.protected_bytes =
                        self.protected_bytes.saturating_sub(removed.estimated_bytes);
                }
                self.release_arc_bytes(&removed.prefix);
            }
        }
        self.track_arc_bytes(&prefix, bytes);
        self.entries.insert(
            key,
            CachedPrefixEntry {
                prefix,
                last_used: stamp,
                tier,
                estimated_bytes: bytes,
            },
        );
        self.lru_order.insert((tier, stamp), key);
        if tier == TIER_PROTECTED {
            self.protected_entries = self.protected_entries.saturating_add(1);
            self.protected_bytes = self.protected_bytes.saturating_add(bytes);
            self.demote_protected_if_needed();
        }
    }
}

impl RenderedPrefixCache<crate::frontend::RenderedPrefix> {
    fn publish_keys(
        &mut self,
        keys: &[u64],
        prefix: Arc<crate::frontend::RenderedPrefix>,
        matched_key: Option<u64>,
    ) {
        let bytes = prefix.estimated_bytes();
        self.publish_keys_sized(keys, prefix, bytes, matched_key);
    }
}

fn hash_opt_str(hasher: &mut twox_hash::XxHash3_64, value: Option<&str>) {
    use std::hash::Hasher;
    match value {
        Some(s) => {
            hasher.write_u8(1);
            hasher.write_usize(s.len());
            hasher.write(s.as_bytes());
        }
        None => hasher.write_u8(0),
    }
}

fn hash_part(hasher: &mut twox_hash::XxHash3_64, part: &inference::Part) {
    use std::hash::Hasher;
    match part {
        inference::Part::Text(s) => {
            hasher.write_u8(1);
            hasher.write_usize(s.len());
            hasher.write(s.as_bytes());
        }
        inference::Part::Image(url) => {
            hasher.write_u8(2);
            hasher.write_usize(url.len());
            hasher.write(url.as_bytes());
        }
        inference::Part::Reasoning(s) => {
            hasher.write_u8(3);
            hasher.write_usize(s.len());
            hasher.write(s.as_bytes());
        }
        inference::Part::ToolCall {
            id,
            name,
            arguments,
            arguments_source,
        } => {
            hasher.write_u8(4);
            hash_opt_str(hasher, id.as_deref());
            hasher.write_usize(name.len());
            hasher.write(name.as_bytes());
            if let Some(src) = arguments_source {
                hasher.write_u8(1);
                hasher.write_usize(src.len());
                hasher.write(src.as_bytes());
            } else {
                hasher.write_u8(0);
                let s = arguments.to_string();
                hasher.write_usize(s.len());
                hasher.write(s.as_bytes());
            }
        }
        inference::Part::ToolResult {
            id,
            name,
            content,
            is_error,
        } => {
            hasher.write_u8(5);
            hasher.write_u8(u8::from(*is_error));
            hash_opt_str(hasher, id.as_deref());
            hash_opt_str(hasher, name.as_deref());
            hasher.write_usize(content.len());
            for child in content {
                hash_part(hasher, child);
            }
        }
    }
}

fn conversation_prefix_keys(request: &inference::Request) -> Option<Vec<u64>> {
    use std::hash::Hasher;
    let inference::Input::Conversation(messages) = &request.input else {
        return None;
    };
    if messages.is_empty() || !request.checkpoint_hints.is_empty() {
        return None;
    }
    let mut hasher = twox_hash::XxHash3_64::with_seed(0x9e37_79b9_7f4a_7c15);
    hasher.write_usize(request.tools.len());
    for tool in &request.tools {
        hasher.write_usize(tool.name.len());
        hasher.write(tool.name.as_bytes());
        hash_opt_str(&mut hasher, tool.namespace.as_deref());
        hash_opt_str(&mut hasher, tool.namespace_description.as_deref());
        hasher.write_usize(tool.description.len());
        hasher.write(tool.description.as_bytes());
        hasher.write_u8(u8::from(tool.strict));
        hasher.write_u8(u8::from(tool.declared_parameters));
        hasher.write_u8(u8::from(tool.custom));
        if let Some(raw) = &tool.raw_parameters {
            hasher.write_u8(1);
            hasher.write_usize(raw.len());
            hasher.write(raw.as_bytes());
        } else {
            hasher.write_u8(0);
            let params = tool.parameters.to_string();
            hasher.write_usize(params.len());
            hasher.write(params.as_bytes());
        }
        if let Some(grammar) = &tool.grammar {
            hasher.write_u8(1);
            hasher.write_usize(grammar.syntax.len());
            hasher.write(grammar.syntax.as_bytes());
            hasher.write_usize(grammar.source.len());
            hasher.write(grammar.source.as_bytes());
        } else {
            hasher.write_u8(0);
        }
    }
    match &request.tool_choice {
        inference::ToolChoice::Auto => hasher.write_u8(0),
        inference::ToolChoice::None => hasher.write_u8(1),
        inference::ToolChoice::Required => hasher.write_u8(2),
        inference::ToolChoice::Named(name) => {
            hasher.write_u8(3);
            hasher.write_usize(name.len());
            hasher.write(name.as_bytes());
        }
    }
    hasher.write_u8(u8::from(request.parallel_tool_calls));
    match request.options.effort {
        None => hasher.write_u8(0),
        Some(inference::Effort::Minimal) => hasher.write_u8(1),
        Some(inference::Effort::Low) => hasher.write_u8(2),
        Some(inference::Effort::Medium) => hasher.write_u8(3),
        Some(inference::Effort::High) => hasher.write_u8(4),
        Some(inference::Effort::Max) => hasher.write_u8(5),
    }
    match request.options.thinking_budget {
        None => hasher.write_u8(0),
        Some(inference::ThinkingBudget::Required(t)) => {
            hasher.write_u8(1);
            hasher.write_u64(t);
        }
        Some(inference::ThinkingBudget::Advisory(t)) => {
            hasher.write_u8(2);
            hasher.write_u64(t);
        }
    }
    match &request.options.constraint {
        None => hasher.write_u8(0),
        Some(inference::Constraint::JsonObject) => hasher.write_u8(1),
        Some(inference::Constraint::Json(v)) => {
            hasher.write_u8(2);
            let s = v.to_string();
            hasher.write_usize(s.len());
            hasher.write(s.as_bytes());
        }
        Some(inference::Constraint::Lark(s)) => {
            hasher.write_u8(3);
            hasher.write_usize(s.len());
            hasher.write(s.as_bytes());
        }
    }
    hasher.write_usize(request.options.template.len());
    for (k, v) in &request.options.template {
        hasher.write_usize(k.len());
        hasher.write(k.as_bytes());
        let vs = v.to_string();
        hasher.write_usize(vs.len());
        hasher.write(vs.as_bytes());
    }
    let n = messages.len();
    let tail_start = n.saturating_sub(4);
    let mut keys = Vec::with_capacity(5);
    for (idx, msg) in messages.iter().enumerate() {
        hasher.write_u8(msg.role as u8);
        hash_opt_str(&mut hasher, msg.phase.as_deref());
        hasher.write_usize(msg.parts.len());
        for part in &msg.parts {
            hash_part(&mut hasher, part);
        }
        if idx == 0 || idx >= tail_start {
            keys.push(hasher.finish());
        }
    }
    Some(keys)
}

fn finalize_cached_response(
    id: &str,
    capture_state: bool,
    encoder: &Encoder,
    canonical_conversation: &mut Vec<inference::Message>,
    prefix: Option<Arc<crate::frontend::RenderedPrefix>>,
) -> Option<Arc<CachedResponse>> {
    if !capture_state {
        return None;
    }
    if let Some(assistant) = encoder.assistant_message() {
        push_or_merge_message(canonical_conversation, assistant);
    }
    Some(Arc::new(CachedResponse::new(
        id.to_owned(),
        std::mem::take(canonical_conversation),
        prefix,
    )))
}

pub(super) async fn start_generation(
    state: Arc<HttpState>,
    protocol: Protocol,
    mode: StartMode,
    bytes: Vec<u8>,
    encoding: String,
    ingress: Arc<OwnedSemaphorePermit>,
    ws_local_cache: Option<Arc<CachedResponse>>,
    ingress_ns: u64,
) -> StartGenerationResult {
    let count = mode.is_count();
    let is_websocket = mode.is_websocket();
    let permit = match state.frontend_slots.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            return StartGenerationResult::Error {
                status: StatusCode::SERVICE_UNAVAILABLE,
                body: protocol.error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "native frontend is shutting down",
                ),
                request_id: None,
            };
        }
    };
    let prepare_state = state.clone();
    let preparation_ingress = ingress.clone();
    let preparation = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _ingress = preparation_ingress;
        let mut decoded =
            decode_request(protocol, &bytes, &encoding, prepare_state.max_body_bytes, count)?;
        if is_websocket {
            decoded.stream = true;
        }
        let mut canonical_conversation = Vec::new();
        let mut previous_prefix = None;
        if protocol == Protocol::Responses {
            if let Some(prev_id) = decoded.previous_response_id.as_deref() {
                if !is_websocket {
                    return Err(PreparationError::Failure(inference::unsupported(
                        "previous_response_id is only supported over WebSocket GET /v1/responses",
                    )));
                }
                let found = ws_local_cache
                    .as_ref()
                    .filter(|entry| entry.id == prev_id)
                    .cloned()
                    .ok_or_else(|| PreparationError::PreviousResponseNotFound(prev_id.to_owned()))?;
                let delta = match std::mem::replace(
                    &mut decoded.request.input,
                    inference::Input::Conversation(Vec::new()),
                ) {
                    inference::Input::Conversation(messages) => messages,
                    inference::Input::Raw(_) => unreachable!(),
                };
                let (canonical, full) = splice_responses_conversation(
                    decoded.instructions.as_deref(),
                    &found.conversation,
                    delta,
                );
                canonical_conversation = canonical;
                decoded.request.input = inference::Input::Conversation(full);
                previous_prefix = found.prefix.clone();
            } else if is_websocket {
                if let inference::Input::Conversation(messages) = &decoded.request.input {
                    let skip = usize::from(decoded.instructions.is_some());
                    canonical_conversation = messages.get(skip..).unwrap_or(&[]).to_vec();
                }
            }
        }
        if protocol != Protocol::Completions {
            decoded.request.options.thinking_budget =
                decoded.request.options.thinking_budget.or(prepare_state
                    .thinking_token_budget
                    .map(|tokens| super::inference::ThinkingBudget::Required(u64::from(tokens))));
        }
        let tool_grammars = decoded
            .request
            .tools
            .iter()
            .filter_map(|tool| {
                tool.grammar.as_ref().map(|grammar| {
                    prepare_state
                        .grammar
                        .compile_text(&grammar.syntax, &grammar.source)
                        .map(|compiled| (tool.native_name(), compiled))
                        .map_err(preparation_error)
                })
            })
            .collect::<std::result::Result<std::collections::HashMap<_, _>, _>>()?;
        let size = decoded
            .request
            .generation_count()
            .map_err(preparation_error)?;
        if size > prepare_state.ingress_capacity {
            return Err(PreparationError::Http(
                StatusCode::BAD_REQUEST,
                format!(
                    "generation group of {size} exceeds capacity {}",
                    prepare_state.ingress_capacity
                ),
            ));
        }
        let extra = if size > 1 {
            Some(
                prepare_state
                    .ingress_slots
                    .clone()
                    .try_acquire_many_owned((size - 1) as u32)
                    .map_err(|_| {
                        PreparationError::Http(
                            StatusCode::TOO_MANY_REQUESTS,
                            "native generation admission is full".into(),
                        )
                    })?,
            )
        } else {
            None
        };
        let strict_validators = request::compile_strict_validators_requiring_raw(
            &prepare_state.grammar,
            &decoded.request,
        )
        .map_err(preparation_error)?;
        let capture_state = protocol == Protocol::Responses && is_websocket;
        let warmup_only = protocol == Protocol::Responses && !decoded.generate;
        let http_prefix_keys = if !count && !warmup_only {
            conversation_prefix_keys(&decoded.request)
        } else {
            None
        };
        let mut flight_guard = None;
        let mut matched_prefix_key = None;
        if previous_prefix.is_none()
            && let Some(keys) = http_prefix_keys.as_deref()
        {
            let (hit, guard) =
                RenderedPrefixCache::begin_lookup(&prepare_state.prefix_cache, keys);
            if let Some((key, prefix)) = hit {
                matched_prefix_key = Some(key);
                previous_prefix = Some(prefix);
            }
            flight_guard = guard;
        }
        let capture_prefix = capture_state || http_prefix_keys.is_some();
        let mut prepared = Vec::with_capacity(size);
        for index in 0..size {
            prepared.push(
                request::prepare_validated_inference_with_prefix(
                    &prepare_state.frontend,
                    prepare_state.images.as_deref(),
                    &prepare_state.grammar,
                    prepare_state.model.config(),
                    &decoded.request,
                    index,
                    count || warmup_only,
                    prepare_state.model.input_store(),
                    if index == 0 {
                        previous_prefix.as_deref()
                    } else {
                        None
                    },
                    capture_prefix && index == 0,
                )
                .map_err(preparation_error)?,
            );
        }
        let captured_prefix = prepared
            .first_mut()
            .and_then(|p| p.prefix.take())
            .map(Arc::new);
        if let (Some(keys), Some(prefix)) = (http_prefix_keys.as_deref(), captured_prefix.as_ref())
        {
            if let Some(guard) = flight_guard.take() {
                guard.publish(keys, prefix.clone(), matched_prefix_key);
            } else {
                prepare_state
                    .prefix_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .publish_keys(keys, prefix.clone(), matched_prefix_key);
            }
        }
        // Any remaining `flight_guard` (when `captured_prefix` is `None`) drops
        // here, clearing `inflight` and waking coalesced siblings cleanly.
        drop(flight_guard);
        Ok((
            decoded,
            prepared,
            extra,
            tool_grammars,
            strict_validators,
            canonical_conversation,
            capture_state,
            captured_prefix,
        ))
    })
    .await;
    let (
        decoded,
        prepared,
        extra,
        tool_grammars,
        strict_validators,
        mut canonical_conversation,
        capture_state,
        captured_prefix,
    ) = match preparation {
        Ok(Ok(v)) => v,
        Ok(Err(err)) => {
            let (status, body) = err.into_http_parts(&state, protocol);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: None,
            };
        }
        Err(e) => {
            return StartGenerationResult::Error {
                status: StatusCode::INTERNAL_SERVER_ERROR,
                body: protocol.error(StatusCode::INTERNAL_SERVER_ERROR, e),
                request_id: None,
            };
        }
    };
    if count {
        return StartGenerationResult::Count(prepared[0].prompt.tokens.len());
    }
    let prompt_usage = prepared
        .iter()
        .step_by(decoded.request.choices)
        .map(|p| PromptUsage {
            tokens: p.prompt.tokens.len(),
            image_tokens: p
                .prompt
                .conditioned_inputs
                .iter()
                .map(|input| input.geometry.tokens)
                .sum(),
        })
        .collect();
    let observation = decoded.observation;
    let continuous_usage = decoded.stream
        && observation.continuous_usage
        && matches!(protocol, Protocol::Chat | Protocol::Completions);
    let ingress_ns = observation.timestamps.then_some(ingress_ns);
    let prompt_ids = observation
        .token_ids
        .then(|| prepared[0].prompt.tokens.clone());
    let size = prepared.len();
    let mut configs = vec![];
    let mut echoes = vec![];
    let mut prompts = vec![];
    let mut zero = vec![];
    let mut echo_chars = vec![];
    let warmup_only = protocol == Protocol::Responses && !decoded.generate;
    for (i, p) in prepared.into_iter().enumerate() {
        configs.push(p.output);
        if decoded.request.options.prompt_logprobs.is_some() {
            echo_chars.push(if decoded.echo {
                p.echo.chars().count()
            } else {
                0
            });
        }
        echoes.push(p.echo);
        if warmup_only || (p.prompt.max_new_tokens == 0 && !p.prompt.prompt_logprobs) {
            zero.push(i);
        } else {
            prompts.push(p.prompt);
        }
    }
    let prefix = match protocol {
        Protocol::Chat => "chatcmpl",
        Protocol::Completions => "cmpl",
        Protocol::Messages => "msg",
        Protocol::Responses => "resp",
    };
    let id = format!(
        "{prefix}-{:016x}-{}",
        state.run,
        state.ids.fetch_add(1, Ordering::Relaxed)
    );
    let submitted = if prompts.is_empty() {
        Ok(vec![])
    } else {
        let observation = (continuous_usage || (observation.token_ids && size == 1))
            .then_some(observation.timestamps);
        state.model.generate_for_output(prompts, observation)
    };
    let mut generation = match submitted {
        Ok(g) => g,
        Err(e) => {
            if state.log_to_stderr {
                log_failure(&id, "admission", &e);
            }
            let (status, body) = failure_body(&state, protocol, e);
            return StartGenerationResult::Error {
                status,
                body,
                request_id: Some(id),
            };
        }
    };
    if !decoded.stream
        && let Err(e) = runtime::await_admission(&mut generation).await
    {
        if state.log_to_stderr {
            log_failure(&id, "admission", &e);
        }
        let (status, body) = failure_body(&state, protocol, e);
        return StartGenerationResult::Error {
            status,
            body,
            request_id: Some(id),
        };
    }
    let enqueue_ns = generation.first().and_then(|g| g.enqueue_ns);
    let mut iter = generation.into_iter();
    let mut generations: Vec<Option<Generation>> = (0..size)
        .map(|i| if zero.contains(&i) { None } else { iter.next() })
        .collect();
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut encoder = Encoder::new(
        protocol,
        id.clone(),
        state.response_model.clone(),
        created,
        decoded.request.choices,
        prompt_usage,
        decoded.request.tools,
        decoded.request.tool_choice,
        decoded.request.parallel_tool_calls,
        observation.include_usage,
        decoded.metadata,
    );
    encoder.set_previous_response_id(decoded.previous_response_id);
    encoder.set_text_format(decoded.text_format);
    encoder.set_logprobs(
        decoded.request.options.logprobs.clone(),
        state.frontend.clone(),
        decoded.stream,
    );
    if decoded.request.options.prompt_logprobs.is_some() {
        encoder.set_prompt_logprobs(
            decoded.request.options.prompt_logprobs,
            state.frontend.clone(),
            decoded.echo && decoded.request.options.logprobs.is_some(),
            echo_chars,
        );
    }
    encoder.set_tool_grammars(tool_grammars);
    encoder.set_strict_validators(strict_validators);
    encoder.set_continuous_usage(continuous_usage);
    encoder.set_stream_mode(decoded.stream);
    let streaming = decoded.stream;
    let stream_state = state.clone();
    let stream_id = id.clone();
    let delivery = async_stream::stream! {
        let id = stream_id;
        let state = stream_state;
        let _ingress = ingress;
        let _extra = extra;
        let mut captured_prefix = captured_prefix;
        let mut decoders: Vec<_> = configs
            .into_iter()
            .map(|config| {
                let mut decoder = output::Decoder::<crate::output::OutputPipeline>::new(
                    &state.frontend, &state.model.config().eos_token_ids, config);
                if decoded.request.options.logprobs.is_some() { decoder.track_logprobs(&state.frontend, protocol == Protocol::Responses); }
                decoder
            })
            .collect();
        let mut raw_tokens = Vec::new();
        let mut timestamps = Vec::new();
        let mut reused_total = 0;
        // Prompt cached usage reads each prompt's first choice (`step_by(choices)`).
        // Track only representative first choices whose `first_token` is still pending.
        let mut pending_cached: Vec<usize> = if continuous_usage {
            (0..size)
                .step_by(decoded.request.choices)
                .filter(|&i| generations[i].is_some())
                .collect()
        } else {
            Vec::new()
        };
        if streaming && protocol == Protocol::Chat {
            // Chat has one choice and rejects streamed prompt logprobs, so no
            // output queue needs draining before the first raw token is ready.
            if let Some(generation) = generations[0].as_mut() {
                match generation.wait_for_first_token().await {
                    Ok(reused_prompt_tokens) => {
                        encoder.report_cached_tokens(0, reused_prompt_tokens);
                        pending_cached.clear();
                    }
                    Err(error) => {
                        decoders[0].abort(crate::output::Termination::ExecutionError);
                        generation.fail_output();
                        let frame = encoder.failure(&error);
                        yield Delivery::Failed(error, frame);
                        return;
                    }
                }
            }
        }
        for mut frame in encoder.start() {
            if let Some(ids) = &prompt_ids {
                frame.data["prompt_token_ids"] = json!(ids);
            }
            yield Delivery::Frame(frame);
        }
        for (i, echo) in echoes.into_iter().enumerate() {
            if decoded.echo && !echo.is_empty() {
                match encoder.apply(i, vec![crate::output::Event::Content(echo)]) {
                    Ok(frames) => {
                        for frame in frames {
                            yield Delivery::Frame(frame)
                        }
                    }
                    Err(e) => {
                        decoders[i].abort(crate::output::Termination::ExecutionError);
                        if let Some(generation) = &generations[i] {
                            generation.fail_output();
                        }
                        let frame = encoder.failure(&e);
                        yield Delivery::Failed(e, frame);
                        return;
                    }
                }
            }
        }
        for i in zero {
            let frames = if warmup_only {
                Ok(encoder.finish_warmup())
            } else {
                encoder.finish(i, crate::output::Termination::OutputLimit, 0, 0, None)
            };
            match frames {
                Ok(frames) => {
                    if protocol == Protocol::Responses
                        && let Some(cached) = finalize_cached_response(
                            &id,
                            capture_state,
                            &encoder,
                            &mut canonical_conversation,
                            captured_prefix.take(),
                        )
                    {
                        yield Delivery::Cached(cached);
                    }
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    decoders[i].abort(crate::output::Termination::ExecutionError);
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        let mut cursor = 0;
        while generations.iter().any(Option::is_some) {
            let (index, event) = std::future::poll_fn(|cx| {
                for offset in 0..size {
                    let i = (cursor + offset) % size;
                    if let Some(generation) = &mut generations[i] {
                        match generation.events.poll_recv(cx) {
                            Poll::Ready(Some(event)) => {
                                cursor = (i + 1) % size;
                                return Poll::Ready((i, event));
                            }
                            Poll::Ready(None) => {
                                return Poll::Ready((i, GenerationEvent::Error(generation.failure())));
                            }
                            Poll::Pending => {}
                        }
                    }
                }
                Poll::Pending
            })
            .await;
            if encoder.tool_limit_reached
                && !matches!(&event, GenerationEvent::Finished { .. }
                    | GenerationEvent::AdmissionRejected(_) | GenerationEvent::Error(_))
            {
                continue;
            }
            let mut cached_ready = None;
            let result = match event {
                GenerationEvent::PromptLogprobs { start, tokens, values } => encoder.prompt_logprobs(index, start, &tokens, &values),
                GenerationEvent::LogprobToken(value) => decoders[index]
                    .push_logprob(value)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::Token(token) => decoders[index]
                    .push(token)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::Protocol(pieces) => decoders[index]
                    .push_protocol(pieces)
                    .and_then(|events| encoder.apply(index, events)),
                GenerationEvent::ObservedToken {
                    token,
                    timestamp_ns,
                } => {
                    if continuous_usage {
                        if !pending_cached.is_empty() {
                            pending_cached.retain(|&i| {
                                let Some(generation) = generations[i].as_mut() else {
                                    return false;
                                };
                                match generation.take_reused_prompt_tokens() {
                                    Some(reused) => {
                                        encoder.report_cached_tokens(i, reused);
                                        false
                                    }
                                    None => generation.has_pending_first_token(),
                                }
                            });
                        }
                        encoder.observe_generated_token(index);
                        encoder.report_reasoning_tokens(index, decoders[index].reasoning_tokens());
                    }
                    if observation.token_ids {
                        raw_tokens.push(token);
                        if let Some(timestamp) = timestamp_ns {
                            timestamps.push(timestamp);
                        }
                    }
                    if protocol == Protocol::Chat && observation.token_ids {
                        let mut data = super::observed_chunk(
                            &id, created, &state.response_model,
                            token, timestamp_ns, observation.include_usage);
                        if continuous_usage {
                            data["usage"] = encoder.usage_value();
                        }
                        yield Delivery::Frame(Frame::json(data));
                    }
                    Ok(vec![])
                }
                GenerationEvent::Finished {
                    generated_tokens,
                    reused_prompt_tokens,
                    termination,
                    stop_sequence,
                    ..
                } => {
                    reused_total += reused_prompt_tokens;
                    let result = decoders[index]
                        .finish(if encoder.tool_limit_reached { crate::output::Termination::Cancelled } else { termination })
                        .and_then(|events| encoder.apply(index, events))
                        .and_then(|mut frames| {
                            encoder.report_reasoning_tokens(
                                index,
                                decoders[index].reasoning_tokens(),
                            );
                            let mut final_frames = encoder.finish(
                                index,
                                termination,
                                generated_tokens,
                                reused_prompt_tokens,
                                stop_sequence,
                            )?;
                            if protocol == Protocol::Chat {
                                for frame in &mut final_frames {
                                    if !frame.done
                                        && frame.data["choices"][0]["finish_reason"].is_string()
                                    {
                                        observation.finish(
                                            &mut frame.data,
                                            &encoder.usage_value(),
                                            reused_prompt_tokens,
                                            (ingress_ns, enqueue_ns),
                                            true,
                                        );
                                    }
                                }
                            }
                            frames.extend(final_frames);
                            Ok(frames)
                        });
                    if let Some(generation) = generations[index].take() {
                        match &result {
                            Ok(_) => generation.complete_output(),
                            Err(_) => generation.fail_output(),
                        }
                    }
                    if result.is_ok() && protocol == Protocol::Responses {
                        cached_ready = finalize_cached_response(
                            &id,
                            capture_state,
                            &encoder,
                            &mut canonical_conversation,
                            captured_prefix.take(),
                        );
                    }
                    result
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => Err(e),
            };
            if encoder.tool_limit_reached {
                if let Some(generation) = &generations[index] {
                    generation.cancel();
                }
            }
            match result {
                Ok(frames) => {
                    if let Some(cached) = cached_ready {
                        yield Delivery::Cached(cached);
                    }
                    for frame in frames {
                        yield Delivery::Frame(frame)
                    }
                }
                Err(e) => {
                    decoders[index].abort(crate::output::Termination::ExecutionError);
                    if let Some(generation) = &generations[index] {
                        generation.fail_output();
                    }
                    let frame = encoder.failure(&e);
                    yield Delivery::Failed(e, frame);
                    return;
                }
            }
        }
        if !streaming {
            let mut response = encoder.response();
            if protocol == Protocol::Chat {
                if let Some(ids) = prompt_ids {
                    response["prompt_token_ids"] = json!(ids);
                    response["choices"][0]["token_ids"] = json!(raw_tokens);
                }
                if observation.timestamps {
                    response["choices"][0]["token_timestamps_ns"] = json!(timestamps);
                }
                observation.finish(
                    &mut response,
                    &encoder.usage_value(),
                    reused_total,
                    (ingress_ns, enqueue_ns),
                    false,
                );
            }
            yield Delivery::Complete(response);
        }
    };
    StartGenerationResult::Started(StartedGeneration {
        id,
        streaming,
        delivery: Box::pin(delivery),
    })
}

pub(super) async fn generate(
    State(state): State<Arc<HttpState>>,
    Extension(ingress): Extension<Arc<OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    let admitted_at = request.extensions().get::<super::AdmittedAt>().map(|at| at.0).unwrap_or_else(Instant::now);
    let mut first_response = state.first_response.observe(admitted_at);
    let ingress_ns = observation::monotonic_ns();
    let protocol = Protocol::from_path(request.uri().path());
    let count = request.uri().path() == "/v1/messages/count_tokens";
    state.model.metrics().http_requests[protocol.request_metric(count)]
        .fetch_add(1, Ordering::Relaxed);

    if protocol == Protocol::Messages
        && request
            .headers()
            .get("anthropic-version")
            .and_then(|v| v.to_str().ok())
            != Some("2023-06-01")
    {
        return error(
            protocol,
            StatusCode::BAD_REQUEST,
            "anthropic-version must be 2023-06-01",
        );
    }
    let encoding = request
        .headers()
        .get("content-encoding")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let bytes = match tokio::time::timeout(
        std::time::Duration::from_secs(60),
        axum::body::to_bytes(request.into_body(), state.max_body_bytes),
    )
    .await
    {
        Ok(Ok(bytes)) => bytes.to_vec(),
        Ok(Err(e)) => return error(protocol, StatusCode::PAYLOAD_TOO_LARGE, e),
        Err(_) => {
            return error(
                protocol,
                StatusCode::REQUEST_TIMEOUT,
                "request body read timed out",
            );
        }
    };
    let StartedGeneration {
        id,
        streaming,
        mut delivery,
    } = match start_generation(
        state.clone(),
        protocol,
        if count {
            StartMode::CountTokens
        } else {
            StartMode::Http
        },
        bytes,
        encoding,
        ingress,
        None,
        ingress_ns,
    )
    .await
    {
        StartGenerationResult::Count(tokens) => {
            return Json(json!({"input_tokens": tokens})).into_response();
        }
        StartGenerationResult::Error {
            status,
            body,
            request_id,
        } => {
            let response = (status, Json(body)).into_response();
            return match request_id {
                Some(id) => with_request_id(response, &id),
                None => response,
            };
        }
        StartGenerationResult::Started(started) => started,
    };
    if streaming {
        let request_id = id.clone();
        let log_to_stderr = state.log_to_stderr;
        let events = delivery.filter_map(move |event| {
            let event = match event {
                Delivery::Frame(frame) => {
                    if !first_response.is_recorded() && frame.has_stream_text() {
                        first_response.output();
                    }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Failed(error, frame) => {
                    if log_to_stderr { log_failure(&request_id, "stream", &error); }
                    Some(Ok::<_, Infallible>(frame.sse()))
                }
                Delivery::Cached(_) | Delivery::Complete(_) => None,
            };
            std::future::ready(event)
        });
        with_request_id(
            Sse::new(events)
                .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
                .into_response(),
            &id,
        )
    } else {
        while let Some(event) = delivery.next().await {
            match event {
                Delivery::Complete(body) => {
                    let visible = super::latency::response_text(&body);
                    let response = with_request_id(Json(body).into_response(), &id);
                    if !visible { return response; }
                    let (parts, body) = response.into_parts();
                    let body = body.into_data_stream().map(move |chunk| {
                        if chunk.as_ref().is_ok_and(|bytes| !bytes.is_empty()) { first_response.output(); }
                        chunk
                    });
                    return Response::from_parts(parts, axum::body::Body::from_stream(body));
                }
                Delivery::Failed(e, _) => return rejection(&state, protocol, &id, "generation", e),
                Delivery::Frame(_) | Delivery::Cached(_) => {}
            }
        }
        error(
            protocol,
            StatusCode::INTERNAL_SERVER_ERROR,
            "generation ended without a response",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    #[test]
    fn failure_logs_include_utc_time_request_stage_and_typed_code() {
        let error = Error::admission(AdmissionError::Capacity, "full\nretry");
        assert_eq!(
            failure_log(UNIX_EPOCH, "chatcmpl-1-2", "admission", &error),
            "[Thu, 01 Jan 1970 00:00:00 GMT] request_id=chatcmpl-1-2 stage=admission code=capacity_exhausted message=\"full\\nretry\"",
        );
    }
    #[test]
    fn compressed_bodies_share_json_and_decoded_size_limits() {
        let body = br#"{"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"}"#;
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        gzip.write_all(body).unwrap();
        let mut deflate =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        deflate.write_all(body).unwrap();
        let mut brotli = Vec::new();
        {
            let mut writer = brotli::CompressorWriter::new(&mut brotli, 4096, 5, 22);
            writer.write_all(body).unwrap();
        }
        for (encoding, data) in [
            ("identity", body.to_vec()),
            ("gzip", gzip.finish().unwrap()),
            ("deflate", deflate.finish().unwrap()),
            ("br", brotli),
            ("zstd", zstd::stream::encode_all(&body[..], 1).unwrap()),
        ] {
            assert_eq!(
                decode_body(&data, encoding, 100).unwrap(),
                json!({"input":"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"})
            );
            assert_eq!(
                decode_body(&data, encoding, 10).unwrap_err().0,
                StatusCode::PAYLOAD_TOO_LARGE
            );
        }
        assert_eq!(
            decode_body(b"{}", "unknown", 100).unwrap_err().0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        assert_eq!(
            decode_body(b"not gzip", "gzip", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            decode_body(b"{", "identity", 100).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn non_websocket_get_responses_returns_bad_request_with_guidance() {
        let response = super::websocket::non_websocket_error();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let bytes = axum::body::to_bytes(response.into_body(), 4096).await.unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            body,
            json!({
                "error": {
                    "type": "invalid_request_error",
                    "message": "GET /v1/responses requires a WebSocket upgrade; use POST /v1/responses for HTTP JSON or SSE",
                    "param": null,
                    "code": "invalid_request_error"
                }
            })
        );
    }

    #[test]
    fn preparation_error_preserves_typed_admission_errors_and_keeps_untyped_bad_requests() {
        for (input, expected_code, expected_status) in [
            (
                Error::admission(AdmissionError::Context, "prompt too long"),
                "context_length_exceeded",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Feature, "unsupported"),
                "unsupported_feature",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Grammar, "bad grammar"),
                "invalid_grammar",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Image, "bad image"),
                "invalid_image",
                StatusCode::BAD_REQUEST,
            ),
            (
                Error::admission(AdmissionError::Capacity, "capacity full"),
                "capacity_exhausted",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
            (
                Error::admission(AdmissionError::Unavailable, "runtime paused"),
                "server_unavailable",
                StatusCode::SERVICE_UNAVAILABLE,
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Failure(failure) => {
                    assert_eq!(error_code(&failure), expected_code);
                    assert_eq!(status(&failure), expected_status);
                }
                PreparationError::Http(status, message) => {
                    panic!(
                        "expected typed failure for {expected_code}, got HTTP {status}: {message}"
                    );
                }
                PreparationError::PreviousResponseNotFound(id) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
            }
        }
        for (input, expected_message) in [
            (
                Error::admission(AdmissionError::Invalid, "bad stop"),
                "bad stop",
            ),
            (
                Error::from("messages must be an array"),
                "messages must be an array",
            ),
        ] {
            match preparation_error(input) {
                PreparationError::Http(status, message) => {
                    assert_eq!(status, StatusCode::BAD_REQUEST);
                    assert_eq!(message, expected_message);
                    let body = Protocol::Chat.error(status, &message);
                    assert_eq!(body["error"]["code"], "invalid_request_error");
                }
                PreparationError::Failure(failure) => {
                    panic!("expected HTTP 400 invalid_request_error, got typed failure: {failure}");
                }
                PreparationError::PreviousResponseNotFound(id) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
            }
        }
    }
    #[test]
    fn strict_raw_decimal_bounds_fail_with_http_400_on_chat_and_responses() {
        let compiler = crate::grammar::GrammarCompiler::new(
            &crate::grammar::tests::byte_tokenizer(),
            320,
            &[256, 257],
            &[],
        )
        .unwrap();

        let admit = |protocol: Protocol,
                     raw_body: &str|
         -> std::result::Result<_, PreparationError> {
            let decoded = decode_request(protocol, raw_body.as_bytes(), "identity", 65_536, false)?;
            request::compile_strict_validators_requiring_raw(&compiler, &decoded.request)
                .map_err(preparation_error)
        };

        let chat_bad = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30000000000000001}}
                        }
                    }
                }
            ]
        }"#;
        let responses_bad = r#"{
            "input": "hi",
            "tools": [
                {"type": "custom", "name": "notes", "format": {"type": "text"}},
                {
                    "type": "function",
                    "name": "quote",
                    "strict": true,
                    "parameters": {
                        "type": "object",
                        "additionalProperties": false,
                        "required": ["count"],
                        "properties": {"count": {"type": "integer", "minimum": 9007199254740992.5}}
                    }
                }
            ]
        }"#;
        let responses_ns_bad = r#"{
            "input": "hi",
            "tools": [{
                "type": "namespace",
                "name": "math",
                "tools": [
                    {"type": "function", "name": "noop"},
                    {
                        "type": "function",
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "maximum": -0.30000000000000001}}
                        }
                    }
                ]
            }]
        }"#;

        for (protocol, raw_body) in [
            (Protocol::Chat, chat_bad),
            (Protocol::Responses, responses_bad),
            (Protocol::Responses, responses_ns_bad),
        ] {
            match admit(protocol, raw_body) {
                Err(PreparationError::Failure(failure)) => {
                    assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                    assert_eq!(error_code(&failure), "invalid_grammar");
                }
                Err(PreparationError::Http(code, msg)) => {
                    panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
                }
                Err(PreparationError::PreviousResponseNotFound(id)) => {
                    panic!("unexpected previous_response_not_found: {id}");
                }
                Ok(_) => panic!("unrepresentable raw decimal bound must be rejected"),
            }
        }

        // Mixed strict + non-strict + custom tools with exact bounds succeed.
        let chat_ok = r#"{
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "function", "function": {"name": "ping"}},
                {
                    "type": "function",
                    "function": {
                        "name": "quote",
                        "strict": true,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": false,
                            "required": ["price"],
                            "properties": {"price": {"type": "number", "minimum": 0.30}}
                        }
                    }
                }
            ]
        }"#;
        let validators = admit(Protocol::Chat, chat_ok)
            .ok()
            .expect("exact raw decimal bound must admit");
        let grammar = validators.get("quote").unwrap();
        grammar.validate(r#"{"price":0.3}"#).unwrap();
        assert!(
            grammar
                .validate(r#"{"price":0.29999999999999999}"#)
                .is_err()
        );

        // Missing raw_parameters on the HTTP compilation path fails closed with HTTP 400.
        let mut missing_raw = decode_request(
            Protocol::Chat,
            chat_ok.as_bytes(),
            "identity",
            65_536,
            false,
        )
        .ok()
        .expect("valid chat request must decode");
        missing_raw.request.tools[1].raw_parameters = None;
        let err = request::compile_strict_validators_requiring_raw(&compiler, &missing_raw.request)
            .err()
            .expect("missing raw_parameters must fail closed");
        match preparation_error(err) {
            PreparationError::Failure(failure) => {
                assert_eq!(status(&failure), StatusCode::BAD_REQUEST);
                assert_eq!(error_code(&failure), "invalid_grammar");
            }
            PreparationError::Http(code, msg) => {
                panic!("expected typed invalid_grammar failure, got HTTP {code}: {msg}");
            }
            PreparationError::PreviousResponseNotFound(id) => {
                panic!("unexpected previous_response_not_found: {id}");
            }
        }
    }

    #[test]
    fn conversation_prefix_keys_match_shared_system_and_multiturn_continuations() {
        let decode_chat = |body: &str| {
            decode_request(Protocol::Chat, body.as_bytes(), "identity", 65_536, false)
                .ok()
                .expect("valid chat request")
                .request
        };
        let s1_t1 = decode_chat(
            r#"{"messages":[{"role":"system","content":"shared sys"},{"role":"user","content":"session1 turn1"}]}"#,
        );
        let s1_t2 = decode_chat(
            r#"{"messages":[{"role":"system","content":"shared sys"},{"role":"user","content":"session1 turn1"},{"role":"assistant","content":"reply1"},{"role":"user","content":"session1 turn2"}]}"#,
        );
        let s2_t1 = decode_chat(
            r#"{"messages":[{"role":"system","content":"shared sys"},{"role":"user","content":"session2 turn1"}]}"#,
        );
        let k_s1_t1 = conversation_prefix_keys(&s1_t1).unwrap();
        let k_s1_t2 = conversation_prefix_keys(&s1_t2).unwrap();
        let k_s2_t1 = conversation_prefix_keys(&s2_t1).unwrap();
        // Shared system prompt produces identical key[0] across independent sessions.
        assert_eq!(k_s1_t1[0], k_s2_t1[0]);
        assert_eq!(k_s1_t1[0], k_s1_t2[0]);
        // Turn 2's prefix keys contain Turn 1's exact full prompt key for delta tokenization.
        let full_t1 = *k_s1_t1.last().unwrap();
        assert!(
            k_s1_t2.contains(&full_t1),
            "turn 2 keys {k_s1_t2:?} must contain turn 1 full key {full_t1}"
        );
        // Distinct sessions do not share full prompt keys.
        assert_ne!(k_s1_t1.last(), k_s2_t1.last());

        // Varying tool_choice, tool parameters, effort, or thinking_budget must separate keys.
        let mut alt_choice = s1_t1.clone();
        alt_choice.tool_choice = inference::ToolChoice::None;
        assert_ne!(conversation_prefix_keys(&alt_choice).unwrap()[0], k_s1_t1[0]);

        let mut alt_effort = s1_t1.clone();
        alt_effort.options.effort = Some(inference::Effort::High);
        assert_ne!(conversation_prefix_keys(&alt_effort).unwrap()[0], k_s1_t1[0]);

        let mut alt_budget = s1_t1.clone();
        alt_budget.options.thinking_budget = Some(inference::ThinkingBudget::Required(256));
        assert_ne!(conversation_prefix_keys(&alt_budget).unwrap()[0], k_s1_t1[0]);
    }

    #[test]
    fn rendered_prefix_cache_scales_with_fleet_slots_and_evicts_exact_lru() {
        let small: RenderedPrefixCache<u32> = RenderedPrefixCache::for_fleet_slots(64);
        assert_eq!(small.max_entries, MAX_HTTP_PREFIX_CACHE_ENTRIES);
        assert_eq!(small.max_bytes, MAX_HTTP_PREFIX_CACHE_BYTES);

        let c512: RenderedPrefixCache<u32> = RenderedPrefixCache::for_fleet_slots(512);
        assert_eq!(c512.max_entries, 2_048);
        assert_eq!(c512.max_bytes, 256 * 1024 * 1024);

        let c1024: RenderedPrefixCache<u32> = RenderedPrefixCache::for_fleet_slots(1_024);
        assert_eq!(c1024.max_entries, 4_096);
        assert_eq!(c1024.max_bytes, 512 * 1024 * 1024);

        let c2048: RenderedPrefixCache<u32> = RenderedPrefixCache::for_fleet_slots(2_048);
        assert_eq!(c2048.max_entries, 8_192);
        assert_eq!(c2048.max_bytes, 1_024 * 1024 * 1024);

        // Exact O(log N) LRU order + shared Arc deduplication.
        let mut cache: RenderedPrefixCache<u32> = RenderedPrefixCache::with_limits(3, 1_000);
        let shared = Arc::new(10u32);
        cache.insert_sized(1, shared.clone(), 100);
        cache.insert_sized(2, shared.clone(), 100);
        assert_eq!(cache.total_bytes, 100);
        cache.insert_sized(3, Arc::new(30u32), 100);
        assert_eq!(cache.total_bytes, 200);

        // Touch key 1 so key 2 becomes the oldest entry.
        assert_eq!(*cache.lookup_deepest(&[1]).unwrap(), 10);
        cache.insert_sized(4, Arc::new(40u32), 100);
        assert!(cache.lookup_deepest(&[2]).is_none(), "oldest key 2 must evict first");
        assert!(cache.lookup_deepest(&[1]).is_some());
        assert!(cache.lookup_deepest(&[3]).is_some());
        assert!(cache.lookup_deepest(&[4]).is_some());
        assert_eq!(cache.entries.len(), cache.lru_order.len());
        assert_eq!(cache.total_bytes, 300);

        // Byte-budget eviction drops oldest until total_bytes fits.
        let mut byte_cache: RenderedPrefixCache<u32> = RenderedPrefixCache::with_limits(8, 250);
        byte_cache.insert_sized(10, Arc::new(1), 100);
        byte_cache.insert_sized(20, Arc::new(2), 100);
        byte_cache.insert_sized(30, Arc::new(3), 100);
        assert!(byte_cache.lookup_deepest(&[10]).is_none());
        assert_eq!(byte_cache.entries.len(), 2);
        assert_eq!(byte_cache.lru_order.len(), 2);
        assert_eq!(byte_cache.total_bytes, 200);
    }

    #[test]
    fn rendered_prefix_cache_single_flight_coalesces_cold_arrival_storm() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;

        const WORKERS: usize = 64;
        const SYS_KEY: u64 = 0x5150_0001;
        let cache = Arc::new(Mutex::new(RenderedPrefixCache::<u32>::with_limits(
            256, 1_000_000,
        )));
        let barrier = Arc::new(Barrier::new(WORKERS));
        let pioneers = Arc::new(AtomicUsize::new(0));
        let coalesced_hits = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for i in 0..WORKERS {
                let cache = Arc::clone(&cache);
                let barrier = Arc::clone(&barrier);
                let pioneers = Arc::clone(&pioneers);
                let coalesced_hits = Arc::clone(&coalesced_hits);
                scope.spawn(move || {
                    let keys = [SYS_KEY, 10_000 + i as u64];
                    barrier.wait();
                    let (hit, guard) = RenderedPrefixCache::begin_lookup(&cache, &keys);
                    if let Some(guard) = guard {
                        pioneers.fetch_add(1, Ordering::SeqCst);
                        // Hold briefly so all 63 siblings collide on `SYS_KEY`.
                        std::thread::sleep(Duration::from_millis(20));
                        guard.publish_sized(&keys, Arc::new(42u32), 100, None);
                    } else {
                        let (matched_key, got) =
                            hit.expect("coalesced sibling must receive pioneer prefix");
                        assert_eq!(matched_key, SYS_KEY);
                        assert_eq!(*got, 42u32);
                        coalesced_hits.fetch_add(1, Ordering::SeqCst);
                        cache.lock().unwrap().publish_keys_sized(
                            &keys,
                            Arc::new(100 + i as u32),
                            100,
                            Some(matched_key),
                        );
                    }
                });
            }
        });

        assert_eq!(
            pioneers.load(Ordering::SeqCst),
            1,
            "exactly one pioneer must render shared sys_key during cold storm"
        );
        assert_eq!(coalesced_hits.load(Ordering::SeqCst), WORKERS - 1);
        let guard = cache.lock().unwrap();
        assert!(guard.inflight.is_empty());
        assert_eq!(guard.entries.get(&SYS_KEY).unwrap().tier, TIER_PROTECTED);
        assert_eq!(guard.entries.len(), guard.lru_order.len());
    }

    #[test]
    fn rendered_prefix_cache_single_flight_wakes_waiters_on_pioneer_drop() {
        const SYS_KEY: u64 = 0x5150_0002;
        let cache = Arc::new(Mutex::new(RenderedPrefixCache::<u32>::with_limits(
            64, 1_000_000,
        )));

        let (hit0, guard0) = RenderedPrefixCache::begin_lookup(&cache, &[SYS_KEY, 1]);
        assert!(hit0.is_none());
        let guard0 = guard0.expect("first caller claims pioneer guard");

        let cache_w = Arc::clone(&cache);
        let waiter = std::thread::spawn(move || {
            let (hit, guard) = RenderedPrefixCache::begin_lookup(&cache_w, &[SYS_KEY, 2]);
            (hit, guard.is_some())
        });
        std::thread::sleep(Duration::from_millis(15));
        // Simulate error/panic: drop pioneer guard without publishing.
        drop(guard0);

        let (waiter_hit, waiter_was_pioneer) = waiter.join().unwrap();
        assert!(waiter_hit.is_none());
        assert!(!waiter_was_pioneer);
        assert!(cache.lock().unwrap().inflight.is_empty());

        // Subsequent arrival cleanly acquires leadership and publishes.
        let (hit1, guard1) = RenderedPrefixCache::begin_lookup(&cache, &[SYS_KEY, 3]);
        assert!(hit1.is_none());
        guard1
            .expect("new arrival can claim pioneer after failed pioneer")
            .publish_sized(&[SYS_KEY, 3], Arc::new(99u32), 100, None);
        assert_eq!(*cache.lock().unwrap().lookup_deepest(&[SYS_KEY, 4]).unwrap(), 99);
    }

    #[test]
    fn rendered_prefix_cache_slru_protects_warm_sessions_and_sys_key_under_cold_churn() {
        const SYS_KEY: u64 = 0x5150_0003;
        const WARM_SESSIONS: usize = 128;
        const CACHE_CAP: usize = 256;
        let mut cache = RenderedPrefixCache::<u32>::with_limits(CACHE_CAP, CACHE_CAP * 1_000);

        // 1. Seed shared sys_key + 128 warm multi-turn sessions (turn 0 -> turn 1).
        let mut warm_last_key: Vec<u64> = Vec::with_capacity(WARM_SESSIONS);
        for s in 0..WARM_SESSIONS {
            let t0 = 1_000_000 + (s as u64) * 1_000;
            let hit = cache.lookup_deepest_with_key(&[SYS_KEY, t0]).map(|(k, _)| k);
            cache.publish_keys_sized(&[SYS_KEY, t0], Arc::new(s as u32), 500, hit);
            warm_last_key.push(t0);
        }
        // Turn 1 hits each session's turn-0 key: turn-1 head enters protected,
        // superseded turn-0 parent demotes to probationary, SYS_KEY stays protected.
        for s in 0..WARM_SESSIONS {
            let prev = warm_last_key[s];
            let t1 = prev + 1;
            let matched = cache
                .lookup_deepest_with_key(&[SYS_KEY, prev, t1])
                .map(|(k, _)| k);
            assert_eq!(matched, Some(prev), "warm session {s} must hit turn 0");
            cache.publish_keys_sized(&[SYS_KEY, prev, t1], Arc::new(s as u32), 500, matched);
            assert_eq!(cache.entries.get(&t1).unwrap().tier, TIER_PROTECTED);
            assert_eq!(cache.entries.get(&prev).unwrap().tier, TIER_PROBATIONARY);
            warm_last_key[s] = t1;
        }

        // 2. Multi-turn advancing sessions (turn 2..10!) interleaved with 1,000
        //    one-shot full-salted cold-churn arrivals (~4x cache capacity).
        //    This directly tests that advancing turn keys stay protected while
        //    superseded prior turns and one-shot cold arrivals evict cleanly.
        let mut warm_deep_hits = 0usize;
        let mut warm_total = 0usize;
        for step in 0..1_000u64 {
            let cold_sys = 9_000_000 + step * 2;
            let cold_t0 = cold_sys + 1;
            let ch = cache
                .lookup_deepest_with_key(&[cold_sys, cold_t0])
                .map(|(k, _)| k);
            cache.publish_keys_sized(&[cold_sys, cold_t0], Arc::new(u32::MAX), 500, ch);

            let s = (step as usize) % WARM_SESSIONS;
            let prev = warm_last_key[s];
            let next = prev + 1;
            let matched = cache
                .lookup_deepest_with_key(&[SYS_KEY, prev, next])
                .map(|(k, _)| k);
            warm_total += 1;
            if matched == Some(prev) {
                warm_deep_hits += 1;
            }
            cache.publish_keys_sized(&[SYS_KEY, prev, next], Arc::new(s as u32), 500, matched);
            warm_last_key[s] = next;
            assert!(
                cache.entries.contains_key(&SYS_KEY),
                "shared sys_key evicted at churn step {step}"
            );
        }

        // All 128 advancing warm sessions fit inside the 75% protected tier (192 slots)
        // and must maintain 100% deep continuation hit rate across 8 advancing turns each
        // despite 4x-capacity continuous cold-arrival churn.
        assert_eq!(warm_deep_hits, warm_total);
        assert_eq!(cache.entries.len(), cache.lru_order.len());
        assert!(cache.entries.len() <= CACHE_CAP);
        assert!(cache.protected_entries <= (CACHE_CAP * PROTECTED_CAP_NUM) / PROTECTED_CAP_DEN);

        // 3. Verify turnover: a brand-new set of 200 genuinely reused sessions cleanly
        //    demotes dead old warm sessions out of the protected tier instead of pinning forever.
        for n in 0..200u64 {
            let k0 = 50_000_000 + n * 2;
            let k1 = k0 + 1;
            cache.publish_keys_sized(&[SYS_KEY, k0], Arc::new(n as u32), 500, Some(SYS_KEY));
            let m = cache
                .lookup_deepest_with_key(&[SYS_KEY, k0, k1])
                .map(|(k, _)| k);
            assert_eq!(m, Some(k0));
            cache.publish_keys_sized(&[SYS_KEY, k0, k1], Arc::new(n as u32), 500, m);
        }
        assert!(cache.entries.len() <= CACHE_CAP);
        assert_eq!(cache.entries.len(), cache.lru_order.len());
        assert!(
            cache.entries.contains_key(&(50_000_000 + 199 * 2 + 1)),
            "new active multi-turn sessions must replace dead warm sessions"
        );
    }
}
