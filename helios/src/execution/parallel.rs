/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native rank coordination over process-local CUDA executors and control sockets.

#[cfg(test)]
mod socket_tests;
#[cfg(test)]
mod tests;
mod wire;

use std::{
    collections::VecDeque,
    sync::Arc,
    time::{Duration, Instant},
};

use super::{
    ExecutionManifest, FrameCompletion, GraphExecutor, OwnedUpload, RankStream, Upload,
    threaded::protocol,
    watchdog::{
        RankWedgeWatchdog, WATCHDOG_GRACE, WATCHDOG_POLL, WatchdogCallGuard, WatchdogState,
    },
};
use crate::{Error, Result, Shutdown, cache::Fence};
use wire::*;

struct Peer {
    channel: Channel,
}

struct Pending {
    fence: Fence,
    graph: usize,
    grammar: bool,
    uploads: Vec<OwnedUpload>,
    dispatched: Instant,
    committed: bool,
    queued: bool,
    ready: Vec<bool>,
    completions: Vec<Option<FrameCompletion>>,
}
impl Pending {
    fn uploads(&self) -> Vec<Upload<'_>> {
        self.uploads.iter().map(|upload| Upload {
            buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
        }).collect()
    }
}
impl protocol::PendingFrame for Pending {
    fn fence(&self) -> Fence {
        self.fence
    }
    fn graph(&self) -> usize {
        self.graph
    }
    fn blocks_following(&self) -> bool {
        self.grammar
    }
    fn committed(&self) -> bool {
        self.committed
    }
    fn ready(&self) -> &[bool] {
        &self.ready
    }
    fn ready_mut(&mut self) -> &mut [bool] {
        &mut self.ready
    }
    fn completions(&self) -> &[Option<FrameCompletion>] {
        &self.completions
    }
    fn completions_mut(&mut self) -> &mut [Option<FrameCompletion>] {
        &mut self.completions
    }
}
fn ready_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<()> {
    protocol::record_ready(pending, rank, fence, graph)
}
#[cfg(test)]
fn completion_frame(pending: &mut VecDeque<Pending>, rank: usize, fence: Fence, graph: usize) -> Result<&mut Pending> {
    let frame = pending.iter_mut().find(|frame| frame.completions[rank + 1].is_none())
        .ok_or_else(|| invalid("unexpected rank completion"))?;
    if !frame.committed || frame.fence != fence || frame.graph != graph {
        return Err(invalid("rank completion order or identity differs"));
    }
    Ok(frame)
}
fn window_available(pending: &VecDeque<Pending>, grammar: bool, manifest: &ExecutionManifest) -> bool {
    protocol::can_submit_pending(pending, grammar, manifest)
}

fn identity(fence: Fence, graph: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    number(&mut bytes, fence.0 as usize);
    number(&mut bytes, graph);
    bytes
}
fn read_identity(bytes: &[u8]) -> Result<(Fence, usize)> {
    let mut reader = Reader(bytes);
    let value = (Fence(reader.number()? as u64), reader.number()?);
    reader.end()?;
    Ok(value)
}

trait ParallelRankEngine {
    fn manifest(&self) -> &ExecutionManifest;
    fn outstanding(&self) -> usize;
    fn park(&self) -> bool;
    fn can_submit(&self, grammar: bool) -> bool;
    fn next_fence(&self) -> Result<Fence>;
    fn validate_submission(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>>;
    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>>;
    fn poll(&mut self) -> Result<Option<FrameCompletion>>;
    fn run_tuning_graph(&mut self, _index: usize) -> Result<()> {
        Ok(())
    }
    fn finish_startup(&mut self) -> Result<()> {
        Ok(())
    }
    fn close(&mut self) -> Shutdown;
    fn abandon(&mut self, error: Error) -> Shutdown;
}

impl ParallelRankEngine for GraphExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        GraphExecutor::manifest(self)
    }
    fn outstanding(&self) -> usize {
        GraphExecutor::outstanding(self)
    }
    fn park(&self) -> bool {
        GraphExecutor::park(self)
    }
    fn can_submit(&self, grammar: bool) -> bool {
        GraphExecutor::can_submit(self, grammar)
    }
    fn next_fence(&self) -> Result<Fence> {
        GraphExecutor::next_fence(self)
    }
    fn validate_submission(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::validate_submission(self, graph, uploads, grammar)
    }
    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        GraphExecutor::submit(self, graph, uploads, grammar)
    }
    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        GraphExecutor::poll(self)
    }
    fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        GraphExecutor::run_tuning_graph(self, index)
    }
    fn finish_startup(&mut self) -> Result<()> {
        GraphExecutor::finish_startup(self)
    }
    fn close(&mut self) -> Shutdown {
        GraphExecutor::close(self)
    }
    fn abandon(&mut self, error: Error) -> Shutdown {
        GraphExecutor::abandon(self, error)
    }
}

struct ParallelCoordinator<E: ParallelRankEngine> {
    local: E,
    peers: Vec<Peer>,
    pending: VecDeque<Pending>,
    watchdog_state: Arc<WatchdogState>,
    watchdog: Option<RankWedgeWatchdog>,
    poison: Option<Error>,
    shutdown: Option<Shutdown>,
    timeout: Duration,
}

/// Rank zero owns request scheduling; peer processes execute identical graph steps.
/// Two frame slots include preparation and unconsumed all-rank completions.
pub struct TensorParallelExecutor(ParallelCoordinator<GraphExecutor>);

impl TensorParallelExecutor {
    /// # Safety
    /// GraphExecutor's ownership contract applies. Each socket must connect to a
    /// distinct prepared rank in order 1..world; every owner includes its b12x IPC
    /// runtime and remains retained until coordinated shutdown confirms drain.
    pub unsafe fn new(manifest: ExecutionManifest, sockets: Vec<RankStream>) -> Result<Self> {
        ParallelCoordinator::new_with(manifest, sockets, |manifest| {
            // SAFETY: The caller retains all rank-local prepared resources through drain.
            unsafe { GraphExecutor::new_unstarted(manifest) }
        })
        .map(Self)
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    fn new_with(
        manifest: ExecutionManifest,
        sockets: Vec<RankStream>,
        make_local: impl FnOnce(ExecutionManifest) -> Result<E>,
    ) -> Result<Self> {
        let world = sockets.len() + 1;
        if world > 16 {
            return Err(invalid("tensor parallelism supports at most sixteen ranks"));
        }
        if world < 2 {
            return Err(invalid("tensor parallelism requires at least two ranks"));
        }
        if !manifest.persistent_workers.is_empty() {
            return Err(invalid(
                "persistent workers are only supported on single-rank cores",
            ));
        }
        manifest.validate()?;
        wire::validate_completion_packet(&manifest)?;
        let expected = layout(&manifest);
        let mut peers = Vec::new();
        for (index, socket) in sockets.into_iter().enumerate() {
            let mut channel = Channel::new(socket)?;
            let hello = channel.receive(HELLO)?;
            let mut reader = Reader(&hello);
            if reader.number()? != index + 1 || reader.number()? != world || reader.0 != expected {
                return Err(invalid(
                    "tensor-parallel rank identity, graph I/O schema, or cache ownership layout differs",
                ));
            }
            peers.push(Peer {
                channel,
            });
        }
        // SAFETY: The caller retains all rank-local prepared resources through drain.
        let mut local = make_local(manifest)?;
        let startup = (|| -> Result<()> {
            for index in local.manifest().referenced_tuning_graphs() {
                let mut bytes = Vec::new();
                number(&mut bytes, index);
                for (sent, peer) in peers.iter_mut().enumerate() {
                    if let Err(error) = peer.channel.send(TUNE, &bytes) {
                        // A failed socket write may have delivered the complete command.
                        eprintln!("startup rank {sent} dispatch is unconfirmed: {error}; terminating the CUDA process");
                        std::process::abort();
                    }
                }
                let mut failure = local.run_tuning_graph(index).err();
                for peer in &mut peers {
                    match peer.channel.receive(TUNED) {
                        Ok(reply) if reply.starts_with(&bytes) => {
                            if reply.len() != bytes.len() {
                                failure.get_or_insert_with(|| invalid(String::from_utf8_lossy(&reply[bytes.len()..]).into_owned()));
                            }
                        }
                        reply => {
                            let message = reply.err().map_or_else(|| "rank tuning completion identity differs".to_string(), |error| error.to_string());
                            eprintln!("startup rank completion is unconfirmed: {message}; terminating the CUDA process");
                            std::process::abort();
                        }
                    }
                }
                if let Some(error) = failure { return Err(error); }
            }
            for peer in &mut peers { peer.channel.send(READY, &[])?; }
            local.finish_startup()?;
            for peer in &mut peers {
                if !peer.channel.receive(STARTED)?.is_empty() {
                    return Err(invalid("rank startup completion payload is not empty"));
                }
            }
            Ok(())
        })();
        if let Err(error) = startup {
            // Tuning completion is confirmed on every rank before ordinary errors.
            let sent: Vec<_> = peers.iter_mut().map(|peer| peer.channel.send(DRAIN, &[]).is_ok()).collect();
            for (peer, sent) in peers.iter_mut().zip(sent) {
                if sent {
                    loop {
                        match peer.channel.wait(false) {
                            Ok((STARTED, bytes)) if bytes.is_empty() => continue,
                            Ok((DRAINED, bytes)) if bytes.is_empty() => {
                                let _ = peer.channel.send(RELEASE, &[]);
                                break;
                            }
                            _ => break,
                        }
                    }
                }
                let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
            }
            if !local.close().drained {
                eprintln!("startup coordinator cleanup did not drain; terminating the CUDA process");
                std::process::abort();
            }
            return Err(error);
        }
        let watchdog_state = Arc::new(WatchdogState::new());
        let watchdog = RankWedgeWatchdog::spawn(
            "flare-watchdog",
            || false,
            Arc::clone(&watchdog_state),
            TIMEOUT + WATCHDOG_GRACE,
            WATCHDOG_GRACE,
            WATCHDOG_POLL,
            move |reason| {
                eprintln!(
                    "tensor-parallel socket coordinator wedged ({reason:?}); terminating the CUDA process",
                );
                std::process::abort();
            },
        )?;
        Ok(Self {
            local,
            peers,
            pending: VecDeque::with_capacity(2),
            watchdog_state,
            watchdog: Some(watchdog),
            poison: None,
            shutdown: None,
            timeout: TIMEOUT,
        })
    }
}

impl TensorParallelExecutor {
    pub fn outstanding(&self) -> usize {
        self.0.outstanding()
    }

    /// Park on rank zero's own running frame; peers' completions arrive over their sockets
    /// and are polled by the caller as before. See [`GraphExecutor::park`].
    pub fn park(&self) -> bool {
        self.0.park()
    }

    pub fn manifest(&self) -> &ExecutionManifest {
        self.0.manifest()
    }

    pub fn can_submit(&self, grammar: bool) -> bool {
        self.0.can_submit(grammar)
    }

    pub fn next_fence(&self) -> Result<Fence> {
        self.0.next_fence()
    }

    pub fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        self.0.submit(graph, uploads, grammar)
    }

    pub fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        self.0.poll()
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.0.poison.is_some()
    }

    pub fn close(&mut self) -> Shutdown {
        self.0.close()
    }
}

fn drain_peers_on_close(
    peers: &mut [Peer],
    watchdog: Option<&WatchdogState>,
) -> Result<()> {
    let mut first_error: Option<Error> = None;
    let mut sent = vec![false; peers.len()];
    for (peer, did_send) in peers.iter_mut().zip(&mut sent) {
        match peer
            .channel
            .nonblocking(false)
            .and_then(|()| peer.channel.send(DRAIN, &[]))
        {
            Ok(()) => {
                *did_send = true;
            }
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    for (peer, did_send) in peers.iter_mut().zip(sent) {
        if !did_send {
            continue;
        }
        match peer.channel.receive(DRAINED) {
            Ok(bytes) if bytes.is_empty() => {}
            Ok(_) => {
                first_error.get_or_insert_with(|| invalid("unexpected rank drain payload"));
            }
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
        if let Some(watchdog) = watchdog {
            watchdog.record_progress();
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

impl<E: ParallelRankEngine> ParallelCoordinator<E> {
    fn outstanding(&self) -> usize {
        self.pending.len()
    }

    fn park(&self) -> bool {
        self.local.park()
    }

    fn manifest(&self) -> &ExecutionManifest {
        self.local.manifest()
    }

    fn can_submit(&self, grammar: bool) -> bool {
        self.poison.is_none()
            && self.shutdown.is_none()
            && window_available(&self.pending, grammar, self.local.manifest())
            && self.local.can_submit(grammar)
    }

    fn next_fence(&self) -> Result<Fence> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        match self.pending.back() {
            Some(frame) if !frame.committed => Ok(Fence(frame.fence.0 + 1)),
            _ => self.local.next_fence(),
        }
    }

    fn submit(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard =
            WatchdogCallGuard::enter(&self.watchdog_state, !self.pending.is_empty());
        let barrier = grammar
            || !self
                .local
                .manifest()
                .graphs
                .get(graph)
                .is_some_and(|g| g.kind.pipelines());
        if !self.can_submit(barrier) { return Ok(None); }
        let Some(fence) = self.local.validate_submission(graph, uploads, grammar)? else {
            return Ok(None);
        };
        let queued = !self.pending.is_empty();
        self.pending.push_back(Pending {
            fence, graph, grammar, dispatched: Instant::now(), committed: false, queued,
            uploads: uploads.iter().map(|u| OwnedUpload {
                buffer: u.buffer.to_owned(), offset: u.offset, bytes: u.bytes.to_vec(),
            }).collect(),
            ready: vec![false; self.peers.len()],
            completions: (0..=self.peers.len()).map(|_| None).collect(),
        });
        let result = wire::prepare(self.local.manifest(), fence, graph, grammar, uploads, |tag, bytes| {
            for peer in &mut self.peers { peer.channel.send(tag, bytes)?; }
            Ok(())
        });
        if let Err(error) = result {
            self.poison = Some(error.clone());
            return Err(error);
        }
        self.watchdog_state.record_progress();
        wd_guard.keep_busy = true;
        Ok(Some(fence))
    }

    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        if let Some(error) = &self.poison {
            return Err(error.clone());
        }
        if self.shutdown.is_some() {
            return Err(invalid("tensor-parallel executor is closed"));
        }
        let mut wd_guard =
            WatchdogCallGuard::enter(&self.watchdog_state, !self.pending.is_empty());
        let outcome = match self.poll_ranks() {
            Ok(None) => Ok(None),
            Ok(Some(completion)) => {
                self.watchdog_state.record_progress();
                Ok(Some(completion))
            }
            Err(error) => {
                self.poison = Some(error.clone());
                Err(error)
            }
        };
        wd_guard.keep_busy = !self.pending.is_empty();
        outcome
    }

    fn poll_ranks(&mut self) -> Result<Option<FrameCompletion>> {
        if let Some((frame, elapsed)) = self.pending.iter().find_map(|frame| {
            let elapsed = frame.dispatched.elapsed();
            (elapsed > self.timeout).then_some((frame, elapsed))
        }) {
            return Err(invalid(protocol::format_completion_deadline_error(
                frame,
                self.local.manifest(),
                elapsed,
                self.pending.len(),
            )));
        }
        if let Some(completion) = self.local.poll()? {
            protocol::record_local_completion(&mut self.pending, completion)?;
            self.watchdog_state.record_progress();
        }
        for (index, peer) in self.peers.iter_mut().enumerate() {
            peer.channel.nonblocking(true)?;
            let result = (|| -> Result<()> {
                while let Some((tag, bytes)) = peer.channel.poll()? {
                    if tag == READY {
                        let (fence, graph) = read_identity(&bytes)?;
                        ready_frame(&mut self.pending, index, fence, graph)?;
                        self.watchdog_state.record_progress();
                    } else if tag == COMPLETE {
                        let mut reader = Reader(&bytes);
                        let fence = Fence(reader.number()? as u64);
                        let graph = reader.number()?;
                        let timing = wire::timing(&mut reader)?;
                        let proposal_confidence = wire::proposal_confidence(&mut reader, self.local.manifest().request_capacity(), self.local.manifest().completion_token_capacity)?;
                        let speculative_survival = wire::speculative_survival(&mut reader, self.local.manifest().request_capacity(), self.local.manifest().completion_token_capacity)?;
                        if reader.0.len() != self.local.manifest().completion_bytes() {
                            return Err(invalid("rank completion size differs from its ABI"));
                        }
                        let is_split_proposal = self
                            .local
                            .manifest()
                            .graphs
                            .get(graph)
                            .is_some_and(|g| self.local.manifest().is_split_proposal(g));
                        let completion = FrameCompletion {
                            logprobs: None, prompt_logprobs: None, proposal_confidence, speculative_survival,
                            packed_grammar_drafts: None,
                            fence, graph_index: graph, timing,
                            records: super::transport::decode_frame_records(
                                is_split_proposal,
                                reader.0,
                                fence,
                                self.local.manifest().request_capacity(),
                                self.local.manifest().completion_fields(),
                                self.local.manifest().completion_token_capacity,
                            )?,
                        };
                        protocol::record_peer_completion(&mut self.pending, index, completion)?;
                        self.watchdog_state.record_progress();
                    } else { return Err(invalid("unexpected rank message")); }
                }
                Ok(())
            })();
            peer.channel.nonblocking(false)?;
            result?;
        }
        for frame in &mut self.pending {
            if frame.committed { continue; }
            if !protocol::ready_to_commit(frame) { break; }
            let uploads = frame.uploads();
            if self.local.validate_submission(frame.graph, &uploads, frame.grammar)? != Some(frame.fence) {
                return Err(invalid("rank-zero reservation changed before commit"));
            }
            let payload = identity(frame.fence, frame.graph);
            protocol::commit_and_launch(
                &mut self.peers,
                |peer| peer.channel.send(COMMIT, &payload),
                || {
                    if self.local.submit(frame.graph, &uploads, frame.grammar)?
                        != Some(frame.fence)
                    {
                        return Err(invalid(
                            "rank-zero submission changed after coordinated validation",
                        ));
                    }
                    Ok(())
                },
            )?;
            frame.committed = true;
            self.watchdog_state.record_progress();
        }
        let Some(mut frame) = protocol::pop_completed_front(&mut self.pending) else {
            return Ok(None);
        };
        let mut root = frame.completions[0].take().unwrap();
        for (index, completion) in frame.completions.into_iter().skip(1).enumerate() {
            let completion = completion.unwrap();
            let agreement = if uses_speculative_agreement(&self.local.manifest().graphs[root.graph_index]) {
                agree_speculative
            } else { agree };
            agreement(&root, &completion).map_err(|error| invalid(format!("rank {}: {error}", index + 1)))?;
            root.timing.merge_rank(index + 1, completion.timing)?;
        }
        root.timing.queued = frame.queued;
        root.timing.wall_ns = frame.dispatched.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(Some(root))
    }

    fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        self.watchdog_state.begin_close();
        let pending_result = (|| -> Result<()> {
            while !self.pending.is_empty() {
                self.poll()?;
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            Ok(())
        })();
        self.watchdog_state.record_progress();
        let poison = self.poison.clone();
        // When no frame remains pending, send DRAIN to idle peers even on poisoned close so
        // healthy peers synchronize their local streams instead of hitting raw socket EOF,
        // while keeping local abandoned and withholding RELEASE to preserve FailureRetainsOwnership.
        let drain_result = match pending_result {
            Ok(()) => drain_peers_on_close(&mut self.peers, Some(&self.watchdog_state)),
            Err(error) => Err(error),
        };
        let result = match (poison, drain_result) {
            (Some(error), _) => Err(error),
            (None, other) => other,
        };
        self.watchdog_state.record_progress();
        let shutdown = match result {
            Err(error) => self.local.abandon(error),
            Ok(()) => self.local.close(),
        };
        if shutdown.drained {
            // All GPU streams have drained. A lost release can retain a peer's
            // owner, but cannot make any rank free resources still used by CUDA.
            for peer in &mut self.peers {
                let _ = peer.channel.send(RELEASE, &[]);
            }
        }
        for peer in &self.peers {
            let _ = peer.channel.stream.shutdown(std::net::Shutdown::Both);
        }
        drop(self.watchdog.take());
        self.shutdown = Some(shutdown.clone());
        shutdown
    }
}

impl<E: ParallelRankEngine> Drop for ParallelCoordinator<E> {
    fn drop(&mut self) {
        self.close();
    }
}

pub(super) fn agree(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    if root.fence != peer.fence || root.graph_index != peer.graph_index {
        return Err(invalid("rank completion identity differs"));
    }
    if root.records.len() != peer.records.len() {
        return Err(invalid("rank completion record counts differ"));
    }
    match (&root.proposal_confidence, &peer.proposal_confidence) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            for (values, records) in [(root_values, &root.records), (peer_values, &peer.records)] {
                if values.len() != records.len() || values.iter().zip(records.iter()).any(|(row, record)|
                    record.vector.as_ref().is_none_or(|vector| row.len() + 1 != vector.tokens.len())) {
                    return Err(invalid("proposal confidence geometry differs from completion capacity"));
                }
            }
            // Only the root completion is returned to the shared scheduler.
            // Peer estimates do not select execution or enter the root's curve;
            // their floating-point agreement is not a control-plane invariant.
            // Validate every reported probability and keep exact request-state
            // agreement below, without requiring replicated arithmetic identity.
            for (row, (a, b)) in root_values.iter().zip(peer_values).enumerate() {
                for (draft, (&a, &b)) in a.iter().zip(b).enumerate() {
                    if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) {
                        return Err(invalid(format!(
                            "tensor-parallel proposal confidence is invalid at row {row}, draft {draft}: root {a:?}, peer {b:?}; graph {}, fence {}",
                            root.graph_index, root.fence.0,
                        )));
                    }
                }
            }
        }
        _ => return Err(invalid("tensor-parallel proposal confidence presence differs")),
    }
    match (&root.speculative_survival, &peer.speculative_survival) {
        (None, None) => {}
        (Some(root_values), Some(peer_values)) => {
            super::validate_speculative_survival(root_values, &root.records)?;
            super::validate_speculative_survival(peer_values, &peer.records)?;
            if root_values.iter().flatten().zip(peer_values.iter().flatten())
                .any(|(a, b)| (*a == -1.0) != (*b == -1.0)) {
                return Err(invalid("tensor-parallel speculative survival observation extents differ"));
            }
        }
        _ => return Err(invalid("tensor-parallel speculative survival presence differs")),
    }
    for (lane, (a, b)) in root.records.iter().zip(peer.records.iter()).enumerate() {
        if a.generation != b.generation
            || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens
            || a.error_code != b.error_code
            || !(a.status == b.status || a.status == 2 && b.status == 1)
        {
            return Err(invalid(format!(
                "tensor-parallel request epochs, consumption, or status differ at graph {}, fence {}, lane {lane}: root {a:?}, peer {b:?}",
                root.graph_index, root.fence.0,
            )));
        }
    }
    Ok(())
}

pub(super) fn uses_speculative_agreement(graph: &super::GraphDescriptor) -> bool {
    graph.kind == super::GraphKind::Speculative
        || (graph.kind == super::GraphKind::Mixed && graph.token_capacity > 1)
}

pub(super) fn agree_speculative(root: &FrameCompletion, peer: &FrameCompletion) -> Result<()> {
    agree(root, peer)?;
    for (a, b) in root.records.iter().zip(peer.records.iter()) {
        // Inactive token/vector payload is undefined. Retain the base
        // transport agreement above, and compare only committed active values.
        if a.status == 0 && b.status == 0 { continue; }
        if a.generation != b.generation || a.submission_sequence != b.submission_sequence
            || a.consumed_tokens != b.consumed_tokens || a.generated_tokens != b.generated_tokens
            || a.token_id != b.token_id || a.status != b.status || a.error_code != b.error_code
            || a.reserved != b.reserved || a.vector != b.vector {
            return Err(invalid("speculative rank completion prefixes or committed state differ"));
        }
    }
    Ok(())
}

fn startup_message<E: ParallelRankEngine>(channel: &mut Channel, executor: &mut E, expected: u8) -> Result<Option<Vec<u8>>> {
    let (tag, bytes) = channel.wait(false)?;
    if tag == DRAIN && bytes.is_empty() {
        let shutdown = executor.close();
        if !shutdown.drained {
            return Err(shutdown.error.unwrap_or_else(|| invalid("startup rank did not drain")));
        }
        channel.send(DRAINED, &[])?;
        if !channel.receive(RELEASE)?.is_empty() {
            return Err(invalid("unexpected startup release payload"));
        }
        return Ok(None);
    }
    if tag != expected { return Err(invalid("unexpected startup rank command")); }
    Ok(Some(bytes))
}

fn serve_rank_loop<E: ParallelRankEngine>(
    executor: &mut E,
    channel: &mut Channel,
    leases: &mut crate::offload::PeerGraphLeases,
    watchdog_state: &Arc<WatchdogState>,
    timeout: Duration,
) -> Result<()> {
    let mut prepared: Option<(Fence, usize, bool, Vec<OwnedUpload>)> = None;
    let mut ready_pending = false;
    let mut prepared_at: Option<Instant> = None;
    let mut started = VecDeque::new();
    loop {
        let active = executor.outstanding() != 0 || prepared.is_some();
        if active {
            watchdog_state.mark_busy();
        } else {
            watchdog_state.mark_idle();
        }
        channel.nonblocking(active)?;
        let message = if active { channel.poll()? } else { Some(channel.wait(true)?) };
        channel.nonblocking(false)?;
        if let Some((tag, bytes)) = message {
            if tag == DRAIN {
                watchdog_state.begin_close();
            } else {
                watchdog_state.mark_busy();
                watchdog_state.record_progress();
            }
            match tag {
                DRAIN if bytes.is_empty() => {
                    if active { return Err(invalid("rank drain arrived with outstanding frames")); }
                    let shutdown = executor.close();
                    if !shutdown.drained {
                        return Err(shutdown.error.unwrap_or_else(|| invalid("rank did not drain")));
                    }
                    watchdog_state.record_progress();
                    channel.send(DRAINED, &[])?;
                    watchdog_state.record_progress();
                    if !channel.receive(RELEASE)?.is_empty() {
                        return Err(invalid("unexpected rank release payload"));
                    }
                    return Ok(());
                }
                PREPARE | PREPARE_MORE => {
                    if prepared.is_some() { return Err(invalid("rank already has a prepared frame")); }
                    let (fence, graph, grammar, owned) =
                        receive_prepare(channel, executor.manifest(), tag, bytes)?;
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    if executor.validate_submission(graph, &uploads, grammar)? != Some(fence) {
                        return Err(invalid("rank submission sequence or capacity differs"));
                    }
                    prepared = Some((fence, graph, grammar, owned));
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                        prepared_at = None;
                    } else {
                        channel.send(READY, &identity(fence, graph))?;
                        prepared_at = Some(Instant::now());
                    }
                    watchdog_state.record_progress();
                }
                COMMIT => {
                    if ready_pending {
                        return Err(invalid("rank commit arrived before READY"));
                    }
                    let (fence, graph) = read_identity(&bytes)?;
                    prepared_at = None;
                    let (expected, expected_graph, grammar, owned) = prepared.take()
                        .ok_or_else(|| invalid("rank commit arrived without preparation"))?;
                    if fence != expected || graph != expected_graph {
                        return Err(invalid("rank commit identity differs"));
                    }
                    let uploads: Vec<_> = owned.iter().map(|upload| Upload {
                        buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes,
                    }).collect();
                    let submitted = leases.with_submit_lease(
                        graph,
                        executor,
                        |executor| {
                            if executor.submit(graph, &uploads, grammar)? != Some(fence) {
                                return Err(invalid("rank lost its prepared submission"));
                            }
                            Ok(Some(fence))
                        },
                        |_| true,
                    )?;
                    debug_assert_eq!(submitted, Some(fence));
                    started.push_back(Instant::now());
                    watchdog_state.record_progress();
                }
                _ => return Err(invalid("unexpected rank command")),
            }
        }
        if let Some(completed) = executor.poll()? {
            leases.release_through(completed.fence);
            started.pop_front();
            channel.send(COMPLETE, &completion(&completed))?;
            watchdog_state.record_progress();
        }
        if ready_pending && !leases.should_drain_for_offload() {
            if let Some((fence, graph, _, _)) = prepared.as_ref() {
                channel.send(READY, &identity(*fence, *graph))?;
                prepared_at = Some(Instant::now());
                watchdog_state.record_progress();
            }
            ready_pending = false;
        }
        if prepared_at.is_some_and(|time| time.elapsed() > timeout) {
            return Err(invalid("rank commit deadline expired after preparation"));
        }
        if started.front().is_some_and(|time| time.elapsed() > timeout) {
            return Err(invalid("rank graph completion deadline expired"));
        }
        // A peer waiting only on its own running frame (or draining active frames
        // before sending READY for an offload turn) parks on it; a ready frame waits
        // for rank zero's commit over the socket, which cannot end a park. The yield keeps
        // the old loop's cooperative handoff after either.
        if executor.outstanding() != 0 || prepared.is_some() {
            watchdog_state.mark_busy();
            if prepared.is_none() || ready_pending { executor.park(); }
            std::thread::yield_now();
        }
    }
}

/// Run a peer's native control loop until coordinated drain and release.
///
/// # Safety
/// The caller retains all graph owners and b12x IPC mappings when drained is
/// false. A failed collective requires coordinated process termination before
/// reclaiming those resources; this function never synchronizes a stranded graph.
pub unsafe fn serve_rank(
    manifest: ExecutionManifest,
    socket: RankStream,
    rank: usize,
    world: usize,
) -> Shutdown {
    if !manifest.persistent_workers.is_empty() {
        return Shutdown {
            drained: true,
            error: Some(invalid(
                "persistent workers are only supported on single-rank cores",
            )),
        };
    }
    if let Err(error) = manifest.validate().and_then(|_| wire::validate_completion_packet(&manifest)) {
        return Shutdown { drained: true, error: Some(error) };
    }
    let leases = crate::offload::PeerGraphLeases::new(
        manifest.offload.as_ref().and_then(|b| b.copy_gate()),
        manifest.peer_copy_graphs.clone(),
    );
    let mut executor = match unsafe { GraphExecutor::new_unstarted(manifest) } {
        Ok(executor) => executor,
        Err(error) => {
            return Shutdown {
                drained: true,
                error: Some(error),
            };
        }
    };
    executor.copy_logprobs = false;
    serve_rank_with(socket, rank, world, leases, executor)
}

fn serve_rank_with<E: ParallelRankEngine>(
    socket: RankStream,
    rank: usize,
    world: usize,
    leases: crate::offload::PeerGraphLeases,
    executor: E,
) -> Shutdown {
    // Rebind in original serve_rank declaration order so local-variable LIFO drop
    // guarantees executor always drops before leases on return, error, or unwind.
    let mut leases = leases;
    let mut executor = executor;
    let watchdog_state = Arc::new(WatchdogState::new());
    let mut watchdog: Option<RankWedgeWatchdog> = None;
    let result = (|| -> Result<()> {
        if world < 2 || !(1..world).contains(&rank) {
            return Err(invalid("invalid tensor-parallel peer identity"));
        }
        let mut channel = Channel::new(socket)?;
        let result = (|| -> Result<()> {
            let mut hello = Vec::new();
            number(&mut hello, rank);
            number(&mut hello, world);
            hello.extend(layout(executor.manifest()));
            channel.send(HELLO, &hello)?;
            for index in executor.manifest().referenced_tuning_graphs() {
                let Some(bytes) = startup_message(&mut channel, &mut executor, TUNE)? else { return Ok(()); };
                let mut reader = Reader(&bytes);
                if reader.number()? != index { return Err(invalid("rank startup tuning order differs")); }
                reader.end()?;
                let mut reply = bytes;
                if let Err(error) = executor.run_tuning_graph(index) {
                    reply.extend(error.to_string().as_bytes());
                }
                channel.send(TUNED, &reply)?;
            }
            let Some(ready) = startup_message(&mut channel, &mut executor, READY)? else { return Ok(()); };
            if !ready.is_empty() {
                return Err(invalid("unexpected coordinator readiness payload"));
            }
            executor.finish_startup()?;
            channel.send(STARTED, &[])?;
            watchdog = Some(RankWedgeWatchdog::spawn(
                "flare-peer-wd",
                || false,
                Arc::clone(&watchdog_state),
                TIMEOUT + WATCHDOG_GRACE,
                WATCHDOG_GRACE,
                WATCHDOG_POLL,
                move |reason| {
                    eprintln!(
                        "tensor-parallel peer rank {rank} wedged ({reason:?}); terminating the CUDA process",
                    );
                    std::process::abort();
                },
            )?);
            serve_rank_loop(
                &mut executor,
                &mut channel,
                &mut leases,
                &watchdog_state,
                TIMEOUT,
            )
        })();
        if let Err(error) = &result {
            watchdog_state.begin_close();
            let _ = channel.nonblocking(false);
            let _ = channel.send(FAILED, error.to_string().as_bytes());
        }
        result
    })();
    watchdog_state.begin_close();
    let shutdown = match result {
        Ok(()) => executor.close(),
        Err(error) => executor.abandon(error),
    };
    leases.finish_shutdown(&shutdown);
    drop(watchdog.take());
    shutdown
}
