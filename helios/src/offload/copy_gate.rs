/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Coordinates host prefix-cache Copy Engine transfers against in-graph peer copies.
//!
//! Tensor-parallel graphs that drive peer-to-peer transfers through CUDA Copy Engine
//! nodes (`Node::Copy` targeting `Memory::Peer`, such as `b12x`'s PCIe DMA ring
//! collectives) or kernel P2P accesses on single-host PCIe topologies can deadlock on
//! discrete PCIe GPUs when another stream issues concurrent device-to-host or
//! host-to-device Copy Engine batches on the same devices.
//!
//! This gate lets offload workers issue batches concurrently across ranks while no
//! peer-copy graph is in flight, pauses new offload batches between bounded transfer
//! windows while peer-copy graphs execute, and separates latency-critical inbound H2D
//! restores ([`OffloadPriority::Urgent`]) from opportunistic outbound D2H checkpoint
//! captures ([`OffloadPriority::Background`]). Urgent and background waiters track
//! independent peer-copy admission streaks (`MAX_PEER_STREAK_URGENT` vs
//! `MAX_PEER_STREAK_BACKGROUND`), so urgent restores never reset a waiting background
//! batch's countdown. Once a background batch reaches its streak budget (or in a
//! peer-free gap), at most [`MAX_URGENT_WAVES_BEFORE_BACKGROUND`] urgent waves or
//! unqueued urgent admissions may preempt it before it earns a bounded wave (tightened
//! to strict 1:1 alternation under GPU cache unpin pressure via
//! [`CopyEngineGate::set_background_urgent`]).
//!
//! When an executor fails after committing peer-copy graphs or closes without
//! confirming GPU drain, [`CopyEngineGate::poison`] transitions the gate to a terminal
//! poisoned state so releasing Rust [`PeerGraphGuard`] leases never unblocks waiting
//! offload Copy Engine batches while peer-copy CUDA graphs may remain live on GPU.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::{Error, ExecutionError, Result, Shutdown, cache::Fence};

/// Maximum time a model worker waits for in-flight offload Copy Engine batches
/// to drain before failing the submission rather than hanging silently.
/// Aligned with `ThreadedExecutor`'s 120 s stall deadline.
pub const PEER_GRAPH_GATE_TIMEOUT: Duration = Duration::from_secs(120);

/// Base consecutive peer-copy graph admissions while at least one urgent
/// offload batch (inbound H2D restore or pressure-promoted background unpin) is
/// waiting before the gate yields one concurrent wave to waiting offload workers.
///
/// Under `W`-rank multi-caller setups using [`CopyEngineGate::with_peer_callers_per_wave`],
/// the effective budget scales to `4·W` admissions so uniform one-gated-graph-per-rank
/// waves keep a 4-wave yield cadence. Single-host DP-EP runtimes use
/// [`CopyEngineGate::for_dp_ep`] ([`DP_EP_MAX_PEER_STREAK_URGENT`]) instead.
pub const MAX_PEER_STREAK_URGENT: usize = 4;

/// Base consecutive peer-copy graph admissions while only opportunistic
/// background offload batches (outbound D2H checkpoint capture without GPU cache
/// unpin pressure) are waiting before yielding one bounded background wave.
///
/// Under `W`-rank multi-caller setups using [`CopyEngineGate::with_peer_callers_per_wave`],
/// the effective budget scales to `64·W` admissions so uniform one-gated-graph-per-rank
/// waves keep a 64-wave yield cadence. Single-host DP-EP runtimes use
/// [`CopyEngineGate::for_dp_ep`] ([`DP_EP_MAX_PEER_STREAK_BACKGROUND`]) instead.
pub const MAX_PEER_STREAK_BACKGROUND: usize = 64;

/// Maximum urgent offload waves or unqueued urgent admissions that may preempt a
/// waiting background D2H capture once its streak budget is ready (or in a
/// peer-free gap) before background earns a bounded wave. Under GPU cache unpin
/// pressure (`set_background_urgent(true)`), this limit tightens to `1` so urgent
/// and background waves alternate strictly.
pub const MAX_URGENT_WAVES_BEFORE_BACKGROUND: usize = 2;

/// Maximum bytes transferred per gated background D2H Copy Engine batch quantum
/// when [`CopyEngineGate`] is active on tensor-parallel runtimes, bounding
/// per-wave PCIe drain stalls.
pub const GATED_BACKGROUND_BATCH_BYTES: usize = 4 << 20;

/// Base consecutive peer-copy admissions per DP-EP rank while at least one urgent
/// offload batch (inbound H2D restore or pressure-promoted background unpin) is
/// waiting before [`CopyEngineGate::for_dp_ep`] yields one concurrent offload wave.
///
/// Under `W`-rank single-host DP-EP, the effective budget is `1·W` admissions:
/// one single-graph wave (prefill or pure decode, `W` admissions) or one split
/// phase (yielding cleanly after one chained split wave too), preventing urgent
/// H2D restores from waiting behind two consecutive 200 ms prefill waves.
pub const DP_EP_MAX_PEER_STREAK_URGENT: usize = 1;

/// Base consecutive peer-copy admissions per DP-EP rank while only opportunistic
/// background offload batches (outbound D2H checkpoint capture without GPU cache
/// unpin pressure) are waiting before [`CopyEngineGate::for_dp_ep`] yields one
/// bounded background wave.
///
/// Under `W`-rank single-host DP-EP, the effective budget is `8·W` admissions:
/// four split speculative waves or eight single-graph waves (~0.8–2.0 s at high
/// concurrency), tightening to `1·W` under GPU cache unpin pressure.
pub const DP_EP_MAX_PEER_STREAK_BACKGROUND: usize = 8;

/// Maximum bytes transferred per gated Copy Engine offload lease per rank on
/// single-host DP-EP (`64 MiB`), amortizing multi-hundred-millisecond collective
/// wave cadence across queued same-priority transfers while keeping PCIe Gen5
/// drain pauses to a few milliseconds.
pub const DP_EP_OFFLOAD_QUANTUM_BYTES: usize = 64 << 20;

/// Scheduling priority of an offload Copy Engine batch at [`CopyEngineGate`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OffloadPriority {
    /// Latency-critical inbound H2D restore.
    #[default]
    Urgent,
    /// Opportunistic outbound D2H checkpoint capture.
    Background,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
enum Turn {
    #[default]
    Peer,
    UrgentOffload,
    BackgroundOffload,
}

#[derive(Clone, Default, Debug, PartialEq, Eq, Hash)]
struct State {
    peer_graphs_active: usize,
    peer_graphs_waiting: usize,
    urgent_active: usize,
    background_active: usize,
    urgent_waiting: usize,
    background_waiting: usize,
    background_urgent: bool,
    urgent_peer_streak: usize,
    background_peer_streak: usize,
    bg_deferrals: usize,
    turn: Turn,
    offload_wave_remaining: usize,
    poisoned: bool,
    /// Ghost variable mirroring `CopyEngineGate.tla`'s `unconfirmedPeerLive` for
    /// observed-edge conformance checking; production paths gate on `poisoned`.
    #[cfg(test)]
    unconfirmed_peer_live: bool,
}

impl State {
    fn offload_active(&self) -> usize {
        self.urgent_active + self.background_active
    }

    fn background_streak_limit(&self, urgent_limit: usize, background_limit: usize) -> usize {
        if self.background_urgent {
            urgent_limit
        } else {
            background_limit
        }
    }

    fn bg_deferral_limit(&self, max_bg_deferrals: usize) -> usize {
        if self.background_urgent {
            1
        } else {
            max_bg_deferrals
        }
    }

    fn urgent_ready_for_wave(&self, urgent_limit: usize) -> bool {
        self.urgent_waiting > 0 && self.urgent_peer_streak >= urgent_limit
    }

    fn background_ready_for_wave(&self, urgent_limit: usize, background_limit: usize) -> bool {
        self.background_waiting > 0
            && self.background_peer_streak
                >= self.background_streak_limit(urgent_limit, background_limit)
    }

    fn background_aged_out(&self, max_bg_deferrals: usize) -> bool {
        self.background_waiting > 0
            && self.bg_deferrals >= self.bg_deferral_limit(max_bg_deferrals)
    }

    fn arm_urgent_wave(&mut self, bg_ready: bool, max_bg_deferrals: usize) {
        self.turn = Turn::UrgentOffload;
        self.offload_wave_remaining = self.urgent_waiting;
        self.urgent_peer_streak = 0;
        if bg_ready {
            self.bg_deferrals = (self.bg_deferrals + 1).min(max_bg_deferrals);
        }
    }

    fn arm_background_wave(&mut self) {
        self.turn = Turn::BackgroundOffload;
        self.offload_wave_remaining = self.background_waiting;
        self.urgent_peer_streak = 0;
        self.background_peer_streak = 0;
        self.bg_deferrals = 0;
    }

    fn maybe_arm_offload_wave(
        &mut self,
        urgent_limit: usize,
        background_limit: usize,
        max_bg_deferrals: usize,
    ) -> bool {
        if self.poisoned
            || self.peer_graphs_active > 0
            || self.offload_active() > 0
            || self.turn != Turn::Peer
        {
            return false;
        }
        let urgent_ready = self.urgent_ready_for_wave(urgent_limit);
        let bg_ready = self.background_ready_for_wave(urgent_limit, background_limit);
        let bg_aged_out = self.background_aged_out(max_bg_deferrals);
        if urgent_ready {
            if bg_ready && bg_aged_out {
                self.arm_background_wave();
            } else {
                self.arm_urgent_wave(bg_ready, max_bg_deferrals);
            }
            true
        } else if (bg_ready && self.urgent_waiting == 0)
            || (bg_aged_out && self.peer_graphs_waiting == 0)
        {
            self.arm_background_wave();
            true
        } else {
            false
        }
    }

    fn should_yield_to_offload(&self, urgent_limit: usize, background_limit: usize) -> bool {
        !self.poisoned
            && (self.turn != Turn::Peer
                || self.urgent_ready_for_wave(urgent_limit)
                || (self.urgent_waiting == 0
                    && self.background_ready_for_wave(urgent_limit, background_limit)))
    }

    fn peer_needs_wait(&self) -> bool {
        self.offload_active() > 0
            || (self.peer_graphs_active == 0
                && self.turn != Turn::Peer
                && self.offload_wave_remaining > 0)
    }

    fn enter_peer(&mut self, urgent_limit: usize, background_limit: usize) {
        self.turn = Turn::Peer;
        if self.urgent_waiting > 0 {
            self.urgent_peer_streak = (self.urgent_peer_streak + 1).min(urgent_limit);
        } else {
            self.urgent_peer_streak = 0;
        }
        if self.background_waiting > 0 {
            self.background_peer_streak = (self.background_peer_streak + 1).min(background_limit);
        } else {
            self.background_peer_streak = 0;
            self.bg_deferrals = 0;
        }
        self.peer_graphs_active += 1;
    }

    fn exit_peer(
        &mut self,
        urgent_limit: usize,
        background_limit: usize,
        max_bg_deferrals: usize,
    ) -> bool {
        self.peer_graphs_active = self.peer_graphs_active.saturating_sub(1);
        if self.peer_graphs_active == 0 {
            if !self.poisoned
                && !self.maybe_arm_offload_wave(urgent_limit, background_limit, max_bg_deferrals)
                && self.urgent_waiting == 0
                && self.background_waiting == 0
                && self.offload_wave_remaining == 0
            {
                self.turn = Turn::Peer;
            }
            true
        } else {
            false
        }
    }

    fn offload_must_wait(&self, priority: OffloadPriority) -> bool {
        if self.peer_graphs_active > 0 {
            return true;
        }
        match priority {
            OffloadPriority::Urgent => {
                (self.turn == Turn::BackgroundOffload && self.offload_wave_remaining > 0)
                    || (self.peer_graphs_waiting > 0
                        && !(self.turn == Turn::UrgentOffload && self.offload_wave_remaining > 0))
            }
            OffloadPriority::Background => {
                if self.urgent_active > 0 {
                    return true;
                }
                if self.turn == Turn::BackgroundOffload && self.offload_wave_remaining > 0 {
                    false
                } else {
                    self.turn == Turn::UrgentOffload
                        || self.peer_graphs_waiting > 0
                        || self.urgent_waiting > 0
                }
            }
        }
    }

    fn inc_waiting(&mut self, priority: OffloadPriority) {
        match priority {
            OffloadPriority::Urgent => self.urgent_waiting += 1,
            OffloadPriority::Background => self.background_waiting += 1,
        }
    }

    fn dec_waiting(&mut self, priority: OffloadPriority) {
        match priority {
            OffloadPriority::Urgent => {
                self.urgent_waiting = self.urgent_waiting.saturating_sub(1);
                if self.urgent_waiting == 0 {
                    self.urgent_peer_streak = 0;
                }
            }
            OffloadPriority::Background => {
                self.background_waiting = self.background_waiting.saturating_sub(1);
                if self.background_waiting == 0 {
                    self.background_peer_streak = 0;
                    self.bg_deferrals = 0;
                }
            }
        }
    }

    fn take_offload_lease(&mut self, priority: OffloadPriority, max_bg_deferrals: usize) {
        let consumes_wave = match priority {
            OffloadPriority::Urgent => {
                self.turn == Turn::UrgentOffload && self.offload_wave_remaining > 0
            }
            OffloadPriority::Background => {
                self.turn == Turn::BackgroundOffload && self.offload_wave_remaining > 0
            }
        };
        if consumes_wave {
            self.offload_wave_remaining -= 1;
            if self.offload_wave_remaining == 0 {
                self.turn = Turn::Peer;
            }
        } else {
            match priority {
                OffloadPriority::Urgent => {
                    self.urgent_peer_streak = 0;
                    if self.background_waiting > 0 {
                        self.bg_deferrals = (self.bg_deferrals + 1).min(max_bg_deferrals);
                    }
                }
                OffloadPriority::Background => {
                    self.background_peer_streak = 0;
                    self.bg_deferrals = 0;
                }
            }
        }
        match priority {
            OffloadPriority::Urgent => self.urgent_active += 1,
            OffloadPriority::Background => self.background_active += 1,
        }
    }

    fn exit_offload(&mut self, priority: OffloadPriority, max_bg_deferrals: usize) -> bool {
        match priority {
            OffloadPriority::Urgent => {
                self.urgent_active = self.urgent_active.saturating_sub(1);
                if self.urgent_active == 0 {
                    if !self.poisoned
                        && self.peer_graphs_active == 0
                        && self.peer_graphs_waiting == 0
                        && self.turn == Turn::Peer
                        && self.background_aged_out(max_bg_deferrals)
                    {
                        self.arm_background_wave();
                    }
                    true
                } else {
                    false
                }
            }
            OffloadPriority::Background => {
                self.background_active = self.background_active.saturating_sub(1);
                self.offload_active() == 0
            }
        }
    }

    fn set_background_urgent(
        &mut self,
        urgent: bool,
        urgent_limit: usize,
        background_limit: usize,
        max_bg_deferrals: usize,
    ) -> bool {
        if self.poisoned || self.background_urgent == urgent {
            return false;
        }
        self.background_urgent = urgent;
        urgent && self.maybe_arm_offload_wave(urgent_limit, background_limit, max_bg_deferrals)
    }

    fn poison(&mut self) -> bool {
        let newly_poisoned = !self.poisoned;
        self.poisoned = true;
        #[cfg(test)]
        if self.peer_graphs_active > 0 || self.offload_active() == 0 {
            self.unconfirmed_peer_live = true;
        }
        self.turn = Turn::Peer;
        self.offload_wave_remaining = 0;
        newly_poisoned
    }
}

#[derive(Default, Debug)]
struct GateInner {
    state: State,
    poison_reason: Option<String>,
    #[cfg(test)]
    armed_offload_leases: usize,
    #[cfg(test)]
    peer_waits: usize,
}

/// Per-runtime gate serializing offload Copy Engine batches against peer-copy graphs.
///
/// Offload workers on different ranks may hold [`OffloadBatchGuard`] concurrently.
/// Multiple pipelined peer-copy graphs may hold [`PeerGraphGuard`] concurrently.
/// Peer-copy graphs take priority by default, yield a bounded concurrent wave to
/// waiting urgent offload batches after `MAX_PEER_STREAK_URGENT * callers_per_wave`
/// consecutive admissions (`4` for TP / single-rank, `4·W` for `W`-rank DP-EP) and
/// to background offload batches after `MAX_PEER_STREAK_BACKGROUND * callers_per_wave`
/// consecutive admissions (`64` for TP / single-rank, `64·W` for `W`-rank DP-EP, or
/// the urgent limit when GPU unpin pressure is active), and fail with a timeout error
/// if an offload batch fails to drain within [`PEER_GRAPH_GATE_TIMEOUT`]. Calling
/// [`Self::poison`] permanently blocks all new admissions and wakes waiting callers
/// with a poisoned error so stranded peer-copy CUDA graphs never overlap host Copy
/// Engine batches.
#[derive(Debug)]
pub struct CopyEngineGate {
    inner: Mutex<GateInner>,
    changed: Condvar,
    urgent_streak_limit: usize,
    background_streak_limit: usize,
    max_bg_deferrals: usize,
    urgent_quantum_bytes: usize,
    background_quantum_bytes: usize,
}

impl Default for CopyEngineGate {
    fn default() -> Self {
        Self::new()
    }
}

impl CopyEngineGate {
    pub fn new() -> Self {
        Self::with_peer_callers_per_wave(1)
    }

    /// Creates a gate whose peer-graph streak budgets are scaled by `callers_per_wave`.
    ///
    /// Tensor-parallel execution submits one collective wave from a single coordinator
    /// thread (`callers_per_wave = 1`), whereas multi-rank DP-EP submits each collective
    /// wave through `world_size` independent per-rank [`PeerGraphLeases`] sharing one
    /// gate (`callers_per_wave = world_size`). Scaling the streak limits preserves the
    /// intended [`MAX_PEER_STREAK_URGENT`] / [`MAX_PEER_STREAK_BACKGROUND`] wave cadence
    /// across all ranks instead of yielding `world_size` times too often.
    pub fn with_peer_callers_per_wave(callers_per_wave: usize) -> Self {
        let scale = callers_per_wave.max(1);
        Self::with_limits(
            MAX_PEER_STREAK_URGENT.saturating_mul(scale),
            MAX_PEER_STREAK_BACKGROUND.saturating_mul(scale),
            MAX_URGENT_WAVES_BEFORE_BACKGROUND,
        )
    }

    /// Creates a gate tuned for single-host `local_ranks`-rank DP-EP serving, where
    /// wide collective waves span hundreds of milliseconds and `local_ranks` independent
    /// rank threads acquire [`PeerGraphGuard`] per graph submission.
    ///
    /// Uses [`DP_EP_MAX_PEER_STREAK_URGENT`] (`1·W`) and
    /// [`DP_EP_MAX_PEER_STREAK_BACKGROUND`] (`8·W`) admission streaks alongside a
    /// [`DP_EP_OFFLOAD_QUANTUM_BYTES`] (`64 MiB`) per-rank raw transfer quantum so
    /// host prefix-cache restores and captures sustain throughput without starving
    /// behind multi-hundred-millisecond waves or expanding the gate state machine.
    pub fn for_dp_ep(local_ranks: usize) -> Self {
        let scale = local_ranks.max(1);
        Self::with_limits_and_quanta(
            DP_EP_MAX_PEER_STREAK_URGENT.saturating_mul(scale),
            DP_EP_MAX_PEER_STREAK_BACKGROUND.saturating_mul(scale),
            MAX_URGENT_WAVES_BEFORE_BACKGROUND,
            DP_EP_OFFLOAD_QUANTUM_BYTES,
            DP_EP_OFFLOAD_QUANTUM_BYTES,
        )
    }

    /// Maximum bytes a raw offload transfer worker may move under one
    /// [`OffloadBatchGuard`] lease at `priority` before yielding the gate.
    pub fn offload_quantum_bytes(&self, priority: OffloadPriority) -> usize {
        match priority {
            OffloadPriority::Urgent => self.urgent_quantum_bytes,
            OffloadPriority::Background => self.background_quantum_bytes,
        }
    }

    #[cfg(test)]
    pub(crate) fn streak_limits(&self) -> (usize, usize) {
        (self.urgent_streak_limit, self.background_streak_limit)
    }

    fn with_limits(
        urgent_streak_limit: usize,
        background_streak_limit: usize,
        max_bg_deferrals: usize,
    ) -> Self {
        Self::with_limits_and_quanta(
            urgent_streak_limit,
            background_streak_limit,
            max_bg_deferrals,
            crate::cuda::BATCH_BYTES,
            GATED_BACKGROUND_BATCH_BYTES,
        )
    }

    fn with_limits_and_quanta(
        urgent_streak_limit: usize,
        background_streak_limit: usize,
        max_bg_deferrals: usize,
        urgent_quantum_bytes: usize,
        background_quantum_bytes: usize,
    ) -> Self {
        debug_assert!(urgent_streak_limit > 0);
        debug_assert!(background_streak_limit >= urgent_streak_limit);
        debug_assert!(max_bg_deferrals > 0);
        debug_assert!(urgent_quantum_bytes > 0);
        debug_assert!(background_quantum_bytes > 0);
        Self {
            inner: Mutex::new(GateInner::default()),
            changed: Condvar::new(),
            urgent_streak_limit,
            background_streak_limit,
            max_bg_deferrals,
            urgent_quantum_bytes,
            background_quantum_bytes,
        }
    }

    fn poisoned_error(inner: &GateInner) -> Error {
        let detail = inner
            .poison_reason
            .as_deref()
            .unwrap_or("peer-copy graph execution failed or did not confirm drain");
        Error::execution(
            ExecutionError::Poisoned,
            format!("CopyEngineGate poisoned: {detail}"),
        )
    }

    /// Permanently poison the gate after a post-commit submission failure or
    /// unconfirmed GPU drain. Wakes all waiting peer and offload callers with an
    /// error and blocks every subsequent admission so dropping Rust leases cannot
    /// launch Copy Engine transfers against live peer-copy CUDA graphs.
    pub fn poison(&self, reason: impl Into<String>) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let newly_poisoned = inner.state.poison();
        if inner.poison_reason.is_none() {
            inner.poison_reason = Some(reason.into());
        }
        if newly_poisoned {
            self.changed.notify_all();
        }
    }

    /// True once [`Self::poison`] has permanently closed the gate.
    pub fn is_poisoned(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state
            .poisoned
    }

    /// True when at least one urgent offload batch (inbound H2D restore) is currently
    /// waiting to acquire the gate, allowing coalesced background D2H workers on any
    /// rank to yield after their current chunk instead of chaining additional D2H jobs.
    pub fn has_urgent_waiting(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state
            .urgent_waiting
            > 0
    }

    /// Promote or demote waiting background D2H captures between the background
    /// streak budget and the urgent streak budget (for GPU cache unpin pressure).
    pub fn set_background_urgent(&self, urgent: bool) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.set_background_urgent(
            urgent,
            self.urgent_streak_limit,
            self.background_streak_limit,
            self.max_bg_deferrals,
        ) {
            self.changed.notify_all();
        }
    }

    /// True when waiting offload batches have earned the next Copy Engine turn so
    /// a pipelined executor should pause submitting additional frames until active
    /// peer-copy frames drain to zero.
    pub fn should_yield_to_offload(&self) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner
            .state
            .should_yield_to_offload(self.urgent_streak_limit, self.background_streak_limit)
    }

    /// Wait up to [`PEER_GRAPH_GATE_TIMEOUT`] for any in-flight offload Copy Engine
    /// batches to finish and hold the gate open for a peer-copy graph until the
    /// returned guard drops.
    pub fn enter_peer_graph(self: &Arc<Self>) -> Result<PeerGraphGuard> {
        self.enter_peer_graph_timeout(PEER_GRAPH_GATE_TIMEOUT)
    }

    /// Bounded variant of [`Self::enter_peer_graph`] with an explicit timeout.
    fn enter_peer_graph_timeout(
        self: &Arc<Self>,
        timeout: Duration,
    ) -> Result<PeerGraphGuard> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        if inner.state.maybe_arm_offload_wave(
            self.urgent_streak_limit,
            self.background_streak_limit,
            self.max_bg_deferrals,
        ) {
            self.changed.notify_all();
        }
        // Only wait for an offload turn when no peer graph is currently active so
        // a single-threaded pipelined caller can never self-deadlock on its own frame.
        if inner.state.peer_needs_wait() {
            #[cfg(test)]
            {
                inner.peer_waits += 1;
            }
            inner.state.peer_graphs_waiting += 1;
            let deadline = Instant::now() + timeout;
            while !inner.state.poisoned && inner.state.peer_needs_wait() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    inner.state.peer_graphs_waiting =
                        inner.state.peer_graphs_waiting.saturating_sub(1);
                    if inner.state.peer_graphs_waiting == 0 {
                        self.changed.notify_all();
                    }
                    return Err(Error::execution(
                        ExecutionError::Drain,
                        format!(
                            "timed out after {timeout:?} waiting for offload Copy Engine batches to drain \
                             (offload_active={}, urgent_waiting={}, background_waiting={}, turn={:?}, wave_remaining={})",
                            inner.state.offload_active(),
                            inner.state.urgent_waiting,
                            inner.state.background_waiting,
                            inner.state.turn,
                            inner.state.offload_wave_remaining,
                        ),
                    ));
                }
                let (guard, wait_res) = self
                    .changed
                    .wait_timeout(inner, remaining)
                    .unwrap_or_else(|e| e.into_inner());
                inner = guard;
                if wait_res.timed_out() && !inner.state.poisoned && inner.state.peer_needs_wait() {
                    continue;
                }
            }
            inner.state.peer_graphs_waiting = inner.state.peer_graphs_waiting.saturating_sub(1);
            if inner.state.poisoned {
                return Err(Self::poisoned_error(&inner));
            }
        }
        inner
            .state
            .enter_peer(self.urgent_streak_limit, self.background_streak_limit);
        Ok(PeerGraphGuard {
            gate: Arc::clone(self),
        })
    }

    #[cfg(test)]
    fn record_armed_offload_lease(inner: &mut GateInner, priority: OffloadPriority) {
        let consumes_wave = match priority {
            OffloadPriority::Urgent => {
                inner.state.turn == Turn::UrgentOffload && inner.state.offload_wave_remaining > 0
            }
            OffloadPriority::Background => {
                inner.state.turn == Turn::BackgroundOffload
                    && inner.state.offload_wave_remaining > 0
            }
        };
        if consumes_wave {
            inner.armed_offload_leases += 1;
        }
    }

    fn take_offload_lease(&self, state: &mut State, priority: OffloadPriority) -> OffloadBatchGuard<'_> {
        state.take_offload_lease(priority, self.max_bg_deferrals);
        OffloadBatchGuard {
            gate: self,
            priority,
        }
    }

    /// Wait until no peer-copy graph is active and this batch is permitted to run
    /// at `priority`, returning the active offload batch lease or a poisoned error.
    pub fn enter_offload_batch(&self, priority: OffloadPriority) -> Result<OffloadBatchGuard<'_>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        if inner.state.offload_must_wait(priority) {
            inner.state.inc_waiting(priority);
            #[cfg(test)]
            self.changed.notify_all();
            while !inner.state.poisoned && inner.state.offload_must_wait(priority) {
                inner = self.changed.wait(inner).unwrap_or_else(|e| e.into_inner());
            }
            inner.state.dec_waiting(priority);
            if inner.state.poisoned {
                return Err(Self::poisoned_error(&inner));
            }
        }
        #[cfg(test)]
        Self::record_armed_offload_lease(&mut inner, priority);
        Ok(self.take_offload_lease(&mut inner.state, priority))
    }

    /// Acquire an active offload batch lease immediately when no peer-copy graph blocks
    /// entry at `priority`; returns `Ok(None)` without waiting or mutating wait/wave
    /// counters otherwise, or `Err` when the gate is terminally poisoned.
    pub fn try_enter_offload_batch(
        &self,
        priority: OffloadPriority,
    ) -> Result<Option<OffloadBatchGuard<'_>>> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        if inner.state.offload_must_wait(priority) {
            return Ok(None);
        }
        #[cfg(test)]
        Self::record_armed_offload_lease(&mut inner, priority);
        Ok(Some(self.take_offload_lease(&mut inner.state, priority)))
    }

    /// Non-mutating check of whether an offload batch at `priority` would currently block
    /// behind peer-copy graphs; returns `Err` when the gate is terminally poisoned.
    pub fn would_wait_offload(&self, priority: OffloadPriority) -> Result<bool> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.poisoned {
            return Err(Self::poisoned_error(&inner));
        }
        Ok(inner.state.offload_must_wait(priority))
    }

    /// Wait until at least `count` offload batches (urgent + background) are blocked
    /// inside [`Self::enter_offload_batch`], panicking if `timeout` elapses first.
    #[cfg(test)]
    pub(crate) fn wait_offload_waiting(&self, count: usize, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        while inner.state.urgent_waiting + inner.state.background_waiting < count {
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out after {timeout:?} waiting for {count} offload batch(es) at CopyEngineGate \
                 (saw urgent={}, background={})",
                inner.state.urgent_waiting,
                inner.state.background_waiting,
            );
            let (guard, _) = self
                .changed
                .wait_timeout(inner, remaining)
                .unwrap_or_else(|e| e.into_inner());
            inner = guard;
        }
    }
}

/// Active peer-copy graph lease; dropping resumes paused offload batches once the
/// last active peer-copy graph completes unless the gate has been poisoned.
#[derive(Debug)]
pub struct PeerGraphGuard {
    gate: Arc<CopyEngineGate>,
}

impl PeerGraphGuard {
    /// Poison the underlying [`CopyEngineGate`] terminally before releasing this lease.
    pub fn poison(self, reason: impl Into<String>) {
        self.gate.poison(reason);
        drop(self);
    }
}

impl Drop for PeerGraphGuard {
    fn drop(&mut self) {
        let mut inner = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state.exit_peer(
            self.gate.urgent_streak_limit,
            self.gate.background_streak_limit,
            self.gate.max_bg_deferrals,
        ) {
            self.gate.changed.notify_all();
        }
    }
}

/// Active offload Copy Engine batch lease; dropping unblocks waiting peer-copy
/// graphs once all active offload batches finish.
#[derive(Debug)]
pub struct OffloadBatchGuard<'a> {
    gate: &'a CopyEngineGate,
    priority: OffloadPriority,
}

impl Drop for OffloadBatchGuard<'_> {
    fn drop(&mut self) {
        let mut inner = self.gate.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner
            .state
            .exit_offload(self.priority, self.gate.max_bg_deferrals)
        {
            self.gate.changed.notify_all();
        }
    }
}

struct UnwindPoison {
    gate: Option<Arc<CopyEngineGate>>,
}

impl UnwindPoison {
    fn new(gate: Option<Arc<CopyEngineGate>>) -> Self {
        Self { gate }
    }

    fn disarm(&mut self) {
        self.gate = None;
    }
}

impl Drop for UnwindPoison {
    fn drop(&mut self) {
        if let Some(gate) = self.gate.take() {
            gate.poison("peer-copy submission panicked while holding CopyEngineGate lease");
        }
    }
}

/// Tracks active [`PeerGraphGuard`] leases in fence order for an executor loop.
#[derive(Debug, Default)]
pub struct PeerGraphLeases {
    copy_gate: Option<Arc<CopyEngineGate>>,
    peer_copy_graphs: Vec<bool>,
    guards: VecDeque<(Fence, PeerGraphGuard)>,
}

impl PeerGraphLeases {
    pub fn new(copy_gate: Option<Arc<CopyEngineGate>>, peer_copy_graphs: Vec<bool>) -> Self {
        Self {
            copy_gate,
            peer_copy_graphs,
            guards: VecDeque::new(),
        }
    }

    pub fn has_gate(&self) -> bool {
        self.copy_gate.is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.guards.is_empty()
    }

    /// Promote or demote waiting background offload captures on the attached gate.
    pub fn set_background_urgent(&self, urgent: bool) {
        if let Some(gate) = &self.copy_gate {
            gate.set_background_urgent(urgent);
        }
    }

    /// True when the executor holds at least one active peer-copy lease and waiting
    /// offload batches have earned a bounded turn, signaling the worker to drain
    /// in-flight frames before submitting another pipelined frame.
    pub fn should_drain_for_offload(&self) -> bool {
        !self.guards.is_empty()
            && self
                .copy_gate
                .as_deref()
                .is_some_and(CopyEngineGate::should_yield_to_offload)
    }

    /// Acquire a peer-copy lease when `graph` contains peer-copy nodes and a gate is attached.
    pub fn enter(&self, graph: usize) -> Result<Option<PeerGraphGuard>> {
        if self.peer_copy_graphs.get(graph).copied().unwrap_or(false) {
            self.copy_gate
                .as_ref()
                .map(CopyEngineGate::enter_peer_graph)
                .transpose()
        } else {
            Ok(None)
        }
    }

    /// Execute `submit` while holding a peer-copy lease for `graph` when required.
    ///
    /// Records the lease on `Ok(Some(fence))`, releases it cleanly on `Ok(None)`,
    /// and terminally poisons the attached [`CopyEngineGate`] before releasing the
    /// lease when `submit` returns `Err` with `poison_on_error()` true or panics.
    pub fn with_submit_lease<T, F, P>(
        &mut self,
        graph: usize,
        target: &mut T,
        submit: F,
        poison_on_error: P,
    ) -> Result<Option<Fence>>
    where
        F: FnOnce(&mut T) -> Result<Option<Fence>>,
        P: FnOnce(&T) -> bool,
    {
        let guard = self.enter(graph)?;
        let mut unwind_poison = UnwindPoison::new(
            guard
                .as_ref()
                .map(|g| Arc::clone(&g.gate))
                .or_else(|| (!self.guards.is_empty()).then(|| self.copy_gate.clone()).flatten()),
        );
        let result = submit(target);
        unwind_poison.disarm();
        match result {
            Ok(Some(fence)) => {
                self.track(Some(fence), guard);
                Ok(Some(fence))
            }
            Ok(None) => {
                drop(guard);
                Ok(None)
            }
            Err(error) => {
                if poison_on_error(target) && (guard.is_some() || !self.guards.is_empty()) {
                    self.poison(error.to_string());
                }
                drop(guard);
                Err(error)
            }
        }
    }

    /// Record an acquired lease against its submitted fence.
    pub fn track(&mut self, fence: Option<Fence>, guard: Option<PeerGraphGuard>) {
        if let (Some(fence), Some(guard)) = (fence, guard) {
            self.guards.push_back((fence, guard));
        }
    }

    /// Release every lease whose fence completed at or before `fence`.
    pub fn release_through(&mut self, fence: Fence) {
        while self
            .guards
            .front()
            .is_some_and(|(queued, _)| *queued <= fence)
        {
            self.guards.pop_front();
        }
    }

    /// Terminally poison the attached gate and drop tracked leases without unblocking
    /// waiting offload Copy Engine batches.
    pub fn poison(&mut self, reason: impl Into<String>) {
        if let Some(gate) = &self.copy_gate {
            gate.poison(reason);
        }
        self.guards.clear();
    }

    /// Finalize tracked leases after executor shutdown: release cleanly when GPU drain
    /// is confirmed, or poison [`CopyEngineGate`] terminally before clearing when drain
    /// was not confirmed.
    pub fn finish_shutdown(&mut self, shutdown: &Shutdown) {
        if shutdown.drained {
            self.clear();
        } else {
            let reason = shutdown
                .error
                .as_ref()
                .map(ToString::to_string)
                .unwrap_or_else(|| "executor closed without confirming drain".to_string());
            self.poison(reason);
        }
    }

    /// Release all remaining leases after confirmed executor drain so host-store
    /// close cannot block waiting on paused offload threads.
    pub fn clear(&mut self) {
        self.guards.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    use std::thread;

    #[test]
    fn offload_batches_run_concurrently_across_ranks() {
        let gate = Arc::new(CopyEngineGate::new());
        let barrier = Arc::new(Barrier::new(2));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    let _guard = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
                    barrier.wait();
                })
            })
            .collect();
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn peer_graph_waits_for_active_offload_and_blocks_new_batches_until_all_complete() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload_started = Arc::new(Barrier::new(2));
        let release_offload = Arc::new(Barrier::new(2));
        let peer_entered = Arc::new(AtomicBool::new(false));
        let second_offload_entered = Arc::new(AtomicBool::new(false));

        let g1 = Arc::clone(&gate);
        let started = Arc::clone(&offload_started);
        let release = Arc::clone(&release_offload);
        let first_offload = thread::spawn(move || {
            let _guard = g1.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            started.wait();
            release.wait();
        });
        offload_started.wait();

        let g2 = Arc::clone(&gate);
        let entered = Arc::clone(&peer_entered);
        let peer_ready = Arc::new(Barrier::new(2));
        let peer_release = Arc::new(Barrier::new(2));
        let pr = Arc::clone(&peer_ready);
        let pl = Arc::clone(&peer_release);
        let peer_thread = thread::spawn(move || {
            let guard1 = g2.enter_peer_graph().unwrap();
            let guard2 = g2.enter_peer_graph().unwrap();
            entered.store(true, Ordering::Release);
            pr.wait();
            drop(guard1);
            thread::sleep(Duration::from_millis(20));
            pl.wait();
            drop(guard2);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !peer_entered.load(Ordering::Acquire),
            "peer-copy graph entered while offload batch was active"
        );

        release_offload.wait();
        first_offload.join().unwrap();
        peer_ready.wait();
        assert!(peer_entered.load(Ordering::Acquire));

        let g3 = Arc::clone(&gate);
        let second_entered = Arc::clone(&second_offload_entered);
        let second_offload = thread::spawn(move || {
            let _guard = g3.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            second_entered.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(15));
        assert!(
            !second_offload_entered.load(Ordering::Acquire),
            "offload batch entered while pipelined peer-copy graph was still active"
        );

        peer_release.wait();
        peer_thread.join().unwrap();
        second_offload.join().unwrap();
        assert!(second_offload_entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_graph_takes_priority_over_continuous_offload_stream() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicUsize::new(0));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let stop = Arc::clone(&stop);
                let completed = Arc::clone(&completed);
                thread::spawn(move || {
                    while !stop.load(Ordering::Acquire) {
                        let _guard = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();

        while completed.load(Ordering::Relaxed) < 4 {
            thread::yield_now();
        }
        let started = Instant::now();
        let guard = gate.enter_peer_graph().unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "peer-copy graph was starved by continuous offload batches"
        );
        drop(guard);
        stop.store(true, Ordering::Release);
        for worker in workers {
            worker.join().unwrap();
        }
    }

    #[test]
    fn urgent_offload_makes_forward_progress_under_pipelined_peer_graphs() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let offload_completed = Arc::new(AtomicUsize::new(0));

        let gp = Arc::clone(&gate);
        let sp = Arc::clone(&stop);
        let pipeline = thread::spawn(move || {
            let mut leases = PeerGraphLeases::new(Some(gp), vec![true]);
            let mut in_flight: VecDeque<Fence> = VecDeque::new();
            let mut next_fence = 1u64;
            while !sp.load(Ordering::Acquire) {
                while in_flight.len() < 2 && !leases.should_drain_for_offload() {
                    let guard = leases.enter(0).unwrap();
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    leases.track(Some(fence), guard);
                    in_flight.push_back(fence);
                }
                thread::sleep(Duration::from_millis(1));
                if let Some(done) = in_flight.pop_front() {
                    leases.release_through(done);
                }
            }
            leases.clear();
        });

        let workers: Vec<_> = (0..2)
            .map(|_| {
                let gate = Arc::clone(&gate);
                let completed = Arc::clone(&offload_completed);
                thread::spawn(move || {
                    for _ in 0..4 {
                        let _guard = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
                        completed.fetch_add(1, Ordering::Relaxed);
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            })
            .collect();

        let started = Instant::now();
        for worker in workers {
            worker.join().unwrap();
        }
        assert_eq!(offload_completed.load(Ordering::Acquire), 8);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "urgent offload starved under 2-frame pipelined peer graphs"
        );
        stop.store(true, Ordering::Release);
        pipeline.join().unwrap();
    }

    #[test]
    fn background_offload_does_not_drain_decode_every_four_steps_and_promotes_under_pressure() {
        let gate = Arc::new(CopyEngineGate::new());
        let peer1 = gate.enter_peer_graph().unwrap();

        let g_bg = Arc::clone(&gate);
        let bg_entered = Arc::new(AtomicBool::new(false));
        let bg_flag = Arc::clone(&bg_entered);
        let bg_worker = thread::spawn(move || {
            let _guard = g_bg.enter_offload_batch(OffloadPriority::Background).unwrap();
            bg_flag.store(true, Ordering::Release);
        });
        gate.wait_offload_waiting(1, Duration::from_secs(2));

        // 16 consecutive pipelined peer admissions must not trigger should_yield_to_offload
        // for background D2H capture when unpin pressure is absent.
        let mut active = peer1;
        for _ in 0..16 {
            assert!(
                !gate.should_yield_to_offload(),
                "background D2H capture must not drain pipelined decode every 4 steps"
            );
            let next = gate.enter_peer_graph().unwrap();
            drop(active);
            active = next;
        }
        assert!(!bg_entered.load(Ordering::Acquire));

        // Emergency unpin pressure promotes background D2H to the urgent streak immediately
        // because peer_streak (16) already exceeds MAX_PEER_STREAK_URGENT (4).
        gate.set_background_urgent(true);
        assert!(
            gate.should_yield_to_offload(),
            "emergency unpin pressure must promote waiting background D2H to yield immediately"
        );
        drop(active);
        bg_worker.join().unwrap();
        assert!(bg_entered.load(Ordering::Acquire));
    }

    #[test]
    fn urgent_restore_wave_excludes_background_piggybacking() {
        let gate = Arc::new(CopyEngineGate::new());
        let peer1 = gate.enter_peer_graph().unwrap();

        let g_bg = Arc::clone(&gate);
        let bg_entered = Arc::new(AtomicBool::new(false));
        let bg_flag = Arc::clone(&bg_entered);
        let bg_worker = thread::spawn(move || {
            let _guard = g_bg.enter_offload_batch(OffloadPriority::Background).unwrap();
            bg_flag.store(true, Ordering::Release);
        });

        let g_urg = Arc::clone(&gate);
        let urg_entered = Arc::new(Barrier::new(2));
        let urg_release = Arc::new(Barrier::new(2));
        let ue = Arc::clone(&urg_entered);
        let ur = Arc::clone(&urg_release);
        let urg_worker = thread::spawn(move || {
            let _guard = g_urg.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            ue.wait();
            ur.wait();
        });

        gate.wait_offload_waiting(2, Duration::from_secs(2));
        // Reach MAX_PEER_STREAK_URGENT while keeping a peer active, then drain.
        let mut active = peer1;
        for _ in 0..MAX_PEER_STREAK_URGENT {
            let next = gate.enter_peer_graph().unwrap();
            drop(active);
            active = next;
        }
        assert!(gate.should_yield_to_offload());
        // Queue a waiting peer so Background does not enter via idle gap after Urgent finishes.
        drop(active);
        urg_entered.wait();

        let g_peer = Arc::clone(&gate);
        let peer_resumed = Arc::new(AtomicBool::new(false));
        let pr = Arc::clone(&peer_resumed);
        let peer_waiter = thread::spawn(move || {
            let _guard = g_peer.enter_peer_graph().unwrap();
            pr.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        assert!(
            !bg_entered.load(Ordering::Acquire),
            "background D2H must not piggyback onto an UrgentOffload wave"
        );

        urg_release.wait();
        urg_worker.join().unwrap();
        peer_waiter.join().unwrap();
        assert!(peer_resumed.load(Ordering::Acquire));

        // Once no peer is active or waiting, background runs in the idle gap.
        bg_worker.join().unwrap();
        assert!(bg_entered.load(Ordering::Acquire));
    }

    #[test]
    fn poison_blocks_waiting_offload_even_after_peer_guard_drops() {
        let gate = Arc::new(CopyEngineGate::new());
        let peer = gate.enter_peer_graph().unwrap();

        let entered = Arc::new(AtomicBool::new(false));
        let workers: Vec<_> = [OffloadPriority::Urgent, OffloadPriority::Background]
            .into_iter()
            .map(|priority| {
                let gate = Arc::clone(&gate);
                let entered = Arc::clone(&entered);
                thread::spawn(move || {
                    let res = gate.enter_offload_batch(priority);
                    if res.is_ok() {
                        entered.store(true, Ordering::Release);
                    }
                    res.err()
                })
            })
            .collect();

        gate.wait_offload_waiting(2, Duration::from_secs(2));
        // Poison the gate before releasing the peer lease (simulating post-commit error).
        peer.poison("post-commit local_submit failed");

        for worker in workers {
            let err = worker
                .join()
                .unwrap()
                .expect("waiting offload must fail with poisoned error");
            assert!(
                err.to_string().contains("CopyEngineGate poisoned"),
                "unexpected error: {err}"
            );
        }
        assert!(
            !entered.load(Ordering::Acquire),
            "offload batch entered after gate poison"
        );
        assert!(gate.is_poisoned());
        assert!(gate.enter_peer_graph().is_err());
        assert!(gate.enter_offload_batch(OffloadPriority::Urgent).is_err());
        assert!(gate.try_enter_offload_batch(OffloadPriority::Urgent).is_err());
        assert!(gate.would_wait_offload(OffloadPriority::Background).is_err());
    }

    #[test]
    fn finish_shutdown_poisons_gate_when_drain_unconfirmed() {
        let gate = Arc::new(CopyEngineGate::new());
        let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![true]);
        let g = leases.enter(0).unwrap();
        leases.track(Some(Fence(1)), g);

        let g_off = Arc::clone(&gate);
        let worker = thread::spawn(move || g_off.enter_offload_batch(OffloadPriority::Urgent).err());
        gate.wait_offload_waiting(1, Duration::from_secs(2));

        let unconfirmed = Shutdown {
            drained: false,
            error: Some(Error::execution(
                ExecutionError::Drain,
                "peer rank timed out during drain",
            )),
        };
        leases.finish_shutdown(&unconfirmed);

        let err = worker
            .join()
            .unwrap()
            .expect("waiting offload must abort with poisoned error on unconfirmed drain");
        assert!(err.to_string().contains("peer rank timed out during drain"));
        assert!(gate.is_poisoned());
    }

    #[test]
    fn enter_peer_graph_times_out_without_stranding_gate() {
        let gate = Arc::new(CopyEngineGate::new());
        let offload = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        let err = gate
            .enter_peer_graph_timeout(Duration::from_millis(20))
            .expect_err("peer graph must time out while offload holds the gate");
        assert!(
            err.to_string().contains("timed out"),
            "unexpected timeout error: {err}"
        );
        drop(offload);
        let peer = gate
            .enter_peer_graph_timeout(Duration::from_millis(100))
            .unwrap();
        drop(peer);
        let _offload2 = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
    }

    #[test]
    fn panic_unwind_releases_guards_without_stranding_waiters() {
        let gate = Arc::new(CopyEngineGate::new());
        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_peer_graph().unwrap();
            panic!("simulated panic holding peer graph guard");
        })
        .join();
        let offload = gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        drop(offload);

        let g = Arc::clone(&gate);
        let _ = thread::spawn(move || {
            let _guard = g.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            panic!("simulated panic holding offload batch guard");
        })
        .join();
        let _peer = gate.enter_peer_graph().unwrap();
    }

    #[test]
    fn peer_graph_leases_release_in_fence_order_and_clear_on_confirmed_close() {
        let gate = Arc::new(CopyEngineGate::new());
        let mut leases = PeerGraphLeases::new(Some(Arc::clone(&gate)), vec![false, true]);

        assert!(leases.enter(0).unwrap().is_none());

        let g1 = leases.enter(1).unwrap();
        assert!(g1.is_some());
        leases.track(Some(Fence(10)), g1);
        let g2 = leases.enter(1).unwrap();
        assert!(g2.is_some());
        leases.track(Some(Fence(11)), g2);

        leases.release_through(Fence(10));
        let entered = Arc::new(AtomicBool::new(false));
        let g_off = Arc::clone(&gate);
        let ent = Arc::clone(&entered);
        let worker = thread::spawn(move || {
            let _guard = g_off.enter_offload_batch(OffloadPriority::Urgent).unwrap();
            ent.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        assert!(
            !entered.load(Ordering::Acquire),
            "offload entered while fence 11 lease was still active"
        );

        leases.finish_shutdown(&Shutdown {
            drained: true,
            error: None,
        });
        worker.join().unwrap();
        assert!(entered.load(Ordering::Acquire));
    }

    #[test]
    fn peer_deferred_ready_drains_active_frames_for_waiting_offload() {
        let gate = Arc::new(CopyEngineGate::new());
        let stop = Arc::new(AtomicBool::new(false));
        let offload_completed = Arc::new(AtomicUsize::new(0));

        let gp = Arc::clone(&gate);
        let sp = Arc::clone(&stop);
        let peer = thread::spawn(move || {
            let mut leases = PeerGraphLeases::new(Some(gp), vec![true]);
            let mut in_flight: VecDeque<Fence> = VecDeque::new();
            let mut prepared: Option<Fence> = None;
            let mut ready_pending = false;
            let mut next_fence = 1u64;
            while !sp.load(Ordering::Acquire) {
                if prepared.is_none() && in_flight.len() < 2 {
                    let fence = Fence(next_fence);
                    next_fence += 1;
                    prepared = Some(fence);
                    if leases.should_drain_for_offload() {
                        ready_pending = true;
                    } else {
                        let fence = prepared.take().unwrap();
                        let guard = leases.enter(0).unwrap();
                        leases.track(Some(fence), guard);
                        in_flight.push_back(fence);
                    }
                }
                thread::sleep(Duration::from_millis(1));
                if let Some(done) = in_flight.pop_front() {
                    leases.release_through(done);
                }
                if ready_pending && !leases.should_drain_for_offload() {
                    ready_pending = false;
                    let fence = prepared.take().unwrap();
                    let guard = leases.enter(0).unwrap();
                    leases.track(Some(fence), guard);
                    in_flight.push_back(fence);
                }
            }
            leases.clear();
        });

        let g_off = Arc::clone(&gate);
        let completed = Arc::clone(&offload_completed);
        let worker = thread::spawn(move || {
            for _ in 0..4 {
                let _guard = g_off.enter_offload_batch(OffloadPriority::Urgent).unwrap();
                completed.fetch_add(1, Ordering::Relaxed);
                thread::sleep(Duration::from_millis(1));
            }
        });

        let started = Instant::now();
        worker.join().unwrap();
        assert_eq!(offload_completed.load(Ordering::Acquire), 4);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "peer offload starved under deferred-READY pipelining"
        );
        stop.store(true, Ordering::Release);
        peer.join().unwrap();
    }

    #[test]
    fn try_enter_offload_batch_returns_none_without_blocking_or_burning_wave_tokens() {
        let gate = Arc::new(CopyEngineGate::new());

        let peer = gate.enter_peer_graph().unwrap();
        assert!(
            gate.try_enter_offload_batch(OffloadPriority::Urgent)
                .unwrap()
                .is_none(),
            "try_enter_offload_batch must return None while peer-copy graphs block entry"
        );
        {
            let inner = gate.inner.lock().unwrap();
            assert_eq!(inner.state.offload_active(), 0);
            assert_eq!(inner.state.urgent_waiting, 0);
            assert_eq!(inner.state.background_waiting, 0);
        }
        drop(peer);

        let lease = gate
            .try_enter_offload_batch(OffloadPriority::Urgent)
            .unwrap()
            .expect("uncontended try_enter_offload_batch must succeed");
        assert_eq!(gate.inner.lock().unwrap().state.offload_active(), 1);
        drop(lease);
        assert_eq!(gate.inner.lock().unwrap().state.offload_active(), 0);

        {
            let mut inner = gate.inner.lock().unwrap();
            inner.state.peer_graphs_waiting = 1;
            inner.state.turn = Turn::Peer;
            inner.state.offload_wave_remaining = 0;
        }
        assert!(
            gate.try_enter_offload_batch(OffloadPriority::Urgent)
                .unwrap()
                .is_none()
        );
        {
            let mut inner = gate.inner.lock().unwrap();
            assert_eq!(inner.state.offload_active(), 0);
            assert_eq!(inner.state.urgent_waiting, 0);
            inner.state.peer_graphs_waiting = 0;
        }
    }

    #[test]
    fn sparse_urgent_restores_do_not_reset_background_peer_streak() {
        let gate = CopyEngineGate::with_limits(2, 6, 2);
        let mut state = State::default();
        state.background_waiting = 1;
        state.peer_graphs_waiting = 1;

        // Interleave sparse urgent restores (1 every 2 peer admissions, well below the
        // background streak limit of 6) and verify urgent waves and unqueued urgent
        // leases never zero background_peer_streak.
        for cycle in 0..3 {
            state.urgent_waiting = 1;
            for _ in 0..2 {
                state.enter_peer(gate.urgent_streak_limit, gate.background_streak_limit);
                assert!(state.exit_peer(
                    gate.urgent_streak_limit,
                    gate.background_streak_limit,
                    gate.max_bg_deferrals,
                ));
            }
            assert_eq!(
                state.turn,
                Turn::UrgentOffload,
                "cycle {cycle}: urgent wave should arm after urgent_streak_limit peer steps"
            );
            assert_eq!(
                state.background_peer_streak,
                (cycle + 1) * 2,
                "cycle {cycle}: arming UrgentOffload must not reset background_peer_streak"
            );
            state.dec_waiting(OffloadPriority::Urgent);
            state.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
            assert!(state.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals));
            assert_eq!(state.turn, Turn::Peer);

            // An unqueued Urgent lease in a peer-free gap must also preserve background_peer_streak.
            if cycle == 0 {
                state.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
                assert!(state.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals));
                assert_eq!(
                    state.background_peer_streak, 2,
                    "unqueued Urgent lease must not reset background_peer_streak"
                );
            }
        }

        // After 6 total peer admissions with no urgent waiter present, Background arms
        // immediately on the next wave check instead of restarting from 0.
        assert_eq!(state.background_peer_streak, 6);
        assert!(state.maybe_arm_offload_wave(
            gate.urgent_streak_limit,
            gate.background_streak_limit,
            gate.max_bg_deferrals,
        ));
        assert_eq!(state.turn, Turn::BackgroundOffload);
        assert_eq!(state.background_peer_streak, 0);
        assert_eq!(state.bg_deferrals, 0);
    }

    #[test]
    fn sustained_urgent_restores_do_not_starve_background_or_emergency_unpin() {
        let gate = CopyEngineGate::with_limits(2, 4, 2);

        // Part A: normal background under continuous urgent_waiting > 0 and active peers
        // wins after at most max_bg_deferrals (2) urgent waves once background_peer_streak
        // reaches 4, without spacing regressions between waves.
        let mut state = State::default();
        state.urgent_waiting = 1;
        state.background_waiting = 1;
        state.peer_graphs_waiting = 1;
        let mut waves = Vec::new();
        for _ in 0..8 {
            state.enter_peer(gate.urgent_streak_limit, gate.background_streak_limit);
            state.exit_peer(
                gate.urgent_streak_limit,
                gate.background_streak_limit,
                gate.max_bg_deferrals,
            );
            match state.turn {
                Turn::UrgentOffload => {
                    waves.push(Turn::UrgentOffload);
                    state.dec_waiting(OffloadPriority::Urgent);
                    state.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    state.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    state.inc_waiting(OffloadPriority::Urgent);
                }
                Turn::BackgroundOffload => {
                    waves.push(Turn::BackgroundOffload);
                    state.dec_waiting(OffloadPriority::Background);
                    state.take_offload_lease(OffloadPriority::Background, gate.max_bg_deferrals);
                    state.exit_offload(OffloadPriority::Background, gate.max_bg_deferrals);
                    state.inc_waiting(OffloadPriority::Background);
                    break;
                }
                Turn::Peer => {}
            }
        }
        assert_eq!(
            waves,
            vec![
                Turn::UrgentOffload,
                Turn::UrgentOffload,
                Turn::UrgentOffload,
                Turn::BackgroundOffload,
            ],
            "background must earn a bounded wave under sustained urgent waiters"
        );

        // Part B: emergency unpin promotion (background_urgent = true) strictly alternates
        // UrgentOffload and BackgroundOffload waves every urgent_streak_limit peer steps.
        let mut promoted = State::default();
        promoted.urgent_waiting = 1;
        promoted.background_waiting = 1;
        promoted.peer_graphs_waiting = 1;
        promoted.set_background_urgent(
            true,
            gate.urgent_streak_limit,
            gate.background_streak_limit,
            gate.max_bg_deferrals,
        );
        let mut promoted_waves = Vec::new();
        for _ in 0..8 {
            promoted.enter_peer(gate.urgent_streak_limit, gate.background_streak_limit);
            promoted.exit_peer(
                gate.urgent_streak_limit,
                gate.background_streak_limit,
                gate.max_bg_deferrals,
            );
            match promoted.turn {
                Turn::UrgentOffload => {
                    promoted_waves.push(Turn::UrgentOffload);
                    promoted.dec_waiting(OffloadPriority::Urgent);
                    promoted.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    promoted.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    promoted.inc_waiting(OffloadPriority::Urgent);
                }
                Turn::BackgroundOffload => {
                    promoted_waves.push(Turn::BackgroundOffload);
                    promoted.dec_waiting(OffloadPriority::Background);
                    promoted.take_offload_lease(OffloadPriority::Background, gate.max_bg_deferrals);
                    promoted.exit_offload(OffloadPriority::Background, gate.max_bg_deferrals);
                    promoted.inc_waiting(OffloadPriority::Background);
                }
                Turn::Peer => {}
            }
        }
        assert_eq!(
            promoted_waves,
            vec![
                Turn::UrgentOffload,
                Turn::BackgroundOffload,
                Turn::UrgentOffload,
                Turn::BackgroundOffload,
            ],
            "emergency unpin promotion must strictly alternate waves with sustained urgent restores"
        );

        // Part C: peer-free idle gap with continuous unqueued urgent leases arms a
        // BackgroundOffload wave once bg_deferrals reaches bg_deferral_limit.
        let mut idle = State::default();
        idle.background_waiting = 1;
        idle.urgent_waiting = 1;
        idle.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
        idle.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
        assert_eq!(idle.turn, Turn::Peer);
        idle.take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
        idle.exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
        assert_eq!(
            idle.turn,
            Turn::BackgroundOffload,
            "peer-free urgent storm must yield to waiting background after max_bg_deferrals"
        );
    }

    #[test]
    fn copy_engine_gate_matches_model() {
        use std::collections::{BTreeSet, HashSet};

        const MAX_PEERS: usize = 2;
        const MAX_OFFLOAD: usize = 2;
        const MODEL_URGENT_STREAK: usize = 2;
        const MODEL_BG_STREAK: usize = 4;
        const MODEL_MAX_BG_DEFERRALS: usize = 2;

        type GateProjection = [u64; 14];
        type GateAction = [u64; 3];

        fn project(s: &State) -> GateProjection {
            [
                s.peer_graphs_active as u64,
                s.peer_graphs_waiting as u64,
                s.urgent_active as u64,
                s.background_active as u64,
                s.urgent_waiting as u64,
                s.background_waiting as u64,
                u64::from(s.background_urgent),
                s.urgent_peer_streak.min(MODEL_URGENT_STREAK) as u64,
                s.background_peer_streak.min(MODEL_BG_STREAK) as u64,
                s.bg_deferrals.min(MODEL_MAX_BG_DEFERRALS) as u64,
                match s.turn {
                    Turn::Peer => 0,
                    Turn::UrgentOffload => 1,
                    Turn::BackgroundOffload => 2,
                },
                s.offload_wave_remaining as u64,
                u64::from(s.poisoned),
                u64::from(s.unconfirmed_peer_live),
            ]
        }

        fn canonical(mut s: State) -> State {
            s.urgent_peer_streak = s.urgent_peer_streak.min(MODEL_URGENT_STREAK);
            s.background_peer_streak = s.background_peer_streak.min(MODEL_BG_STREAK);
            s.bg_deferrals = s.bg_deferrals.min(MODEL_MAX_BG_DEFERRALS);
            s
        }

        let gate = CopyEngineGate::with_limits(
            MODEL_URGENT_STREAK,
            MODEL_BG_STREAK,
            MODEL_MAX_BG_DEFERRALS,
        );
        let initial = State::default();
        let mut visited: HashSet<GateProjection> = HashSet::new();
        let mut queue: VecDeque<State> = VecDeque::from([initial]);
        let mut edges: BTreeSet<(GateProjection, GateAction, GateProjection)> = BTreeSet::new();
        let mut seen_actions: [bool; 16] = [false; 16];

        while let Some(current) = queue.pop_front() {
            let before = project(&current);
            if !visited.insert(before) {
                continue;
            }
            assert!(
                !(current.peer_graphs_active > 0 && current.offload_active() > 0),
                "mutual exclusion violated in state {current:?}"
            );
            assert!(
                !(current.unconfirmed_peer_live && current.offload_active() > 0),
                "unconfirmed peer live excluded offload violated in state {current:?}"
            );
            gate.inner.lock().unwrap().state = current.clone();
            let expected_yield = current.should_yield_to_offload(MODEL_URGENT_STREAK, MODEL_BG_STREAK);
            assert_eq!(gate.should_yield_to_offload(), expected_yield);

            let mut record = |action_code: u64, arg: u64, next_state: State| {
                let next_state = canonical(next_state);
                let after = project(&next_state);
                seen_actions[action_code as usize] = true;
                edges.insert((before, [action_code, arg, 0], after));
                if !visited.contains(&after) {
                    queue.push_back(next_state);
                }
            };

            if !current.poisoned {
                // Action 1 / 2: peer immediate enter vs wait.
                if current.peer_graphs_active + current.peer_graphs_waiting < MAX_PEERS {
                    let mut s = current.clone();
                    s.maybe_arm_offload_wave(
                        MODEL_URGENT_STREAK,
                        MODEL_BG_STREAK,
                        MODEL_MAX_BG_DEFERRALS,
                    );
                    if !s.peer_needs_wait() {
                        s.enter_peer(MODEL_URGENT_STREAK, MODEL_BG_STREAK);
                        record(1, 0, s);
                    } else {
                        s.peer_graphs_waiting += 1;
                        record(2, 0, s);
                    }
                }

                // Action 3: waiting peer wakes and acquires lease.
                if current.peer_graphs_waiting > 0 && !current.peer_needs_wait() {
                    let mut s = current.clone();
                    s.peer_graphs_waiting -= 1;
                    s.enter_peer(MODEL_URGENT_STREAK, MODEL_BG_STREAK);
                    record(3, 0, s);
                }

                // Action 4: waiting peer times out.
                if current.peer_graphs_waiting > 0 && current.peer_needs_wait() {
                    let mut s = current.clone();
                    s.peer_graphs_waiting -= 1;
                    record(4, 0, s);
                }

                // Actions 6 / 7 / 8 / 9: offload enter / wait / wake / try_reject for both priorities.
                for (prio_code, priority) in [
                    (0u64, OffloadPriority::Urgent),
                    (1u64, OffloadPriority::Background),
                ] {
                    let total_offload = current.offload_active()
                        + current.urgent_waiting
                        + current.background_waiting;
                    if total_offload < MAX_OFFLOAD {
                        if !current.offload_must_wait(priority) {
                            gate.inner.lock().unwrap().state = current.clone();
                            let guard = gate
                                .try_enter_offload_batch(priority)
                                .unwrap()
                                .expect("try_enter_offload_batch must succeed when !offload_must_wait");
                            let after_state = gate.inner.lock().unwrap().state.clone();
                            std::mem::forget(guard);
                            record(6, prio_code, after_state);
                        } else {
                            let mut s = current.clone();
                            s.inc_waiting(priority);
                            record(7, prio_code, s);
                        }
                    }

                    let waiting_for_prio = match priority {
                        OffloadPriority::Urgent => current.urgent_waiting,
                        OffloadPriority::Background => current.background_waiting,
                    };
                    if waiting_for_prio > 0 && !current.offload_must_wait(priority) {
                        let mut s = current.clone();
                        s.dec_waiting(priority);
                        let guard = gate.take_offload_lease(&mut s, priority);
                        std::mem::forget(guard);
                        record(8, prio_code, s);
                    }

                    if current.offload_must_wait(priority) {
                        gate.inner.lock().unwrap().state = current.clone();
                        assert!(
                            gate.try_enter_offload_batch(priority).unwrap().is_none(),
                            "try_enter_offload_batch must return None when offload_must_wait"
                        );
                        let after_state = gate.inner.lock().unwrap().state.clone();
                        assert_eq!(after_state, current);
                        record(9, prio_code, after_state);
                    }
                }

                // Action 11: toggle background_urgent.
                {
                    let next_urgent = !current.background_urgent;
                    gate.inner.lock().unwrap().state = current.clone();
                    gate.set_background_urgent(next_urgent);
                    let after_state = gate.inner.lock().unwrap().state.clone();
                    record(11, u64::from(next_urgent), after_state);
                }

                // Action 12: terminal poison (post-commit submit error or unconfirmed drain).
                {
                    gate.inner.lock().unwrap().state = current.clone();
                    gate.inner.lock().unwrap().poison_reason = None;
                    gate.poison("model transition");
                    let after_state = gate.inner.lock().unwrap().state.clone();
                    record(12, 0, after_state);
                }
            } else {
                // Action 13: waiting peer aborts on poisoned gate.
                if current.peer_graphs_waiting > 0 {
                    let mut s = current.clone();
                    s.peer_graphs_waiting -= 1;
                    record(13, 0, s);
                }

                // Action 14: waiting offload aborts on poisoned gate.
                for (prio_code, priority) in [
                    (0u64, OffloadPriority::Urgent),
                    (1u64, OffloadPriority::Background),
                ] {
                    let waiting_for_prio = match priority {
                        OffloadPriority::Urgent => current.urgent_waiting,
                        OffloadPriority::Background => current.background_waiting,
                    };
                    if waiting_for_prio > 0 {
                        let mut s = current.clone();
                        s.dec_waiting(priority);
                        record(14, prio_code, s);
                    }
                }

                // Action 15: immediate rejection on poisoned gate leaves state unchanged.
                gate.inner.lock().unwrap().state = current.clone();
                assert!(gate.try_enter_offload_batch(OffloadPriority::Urgent).is_err());
                assert!(gate.try_enter_offload_batch(OffloadPriority::Background).is_err());
                assert!(gate.would_wait_offload(OffloadPriority::Urgent).is_err());
                let after_state = gate.inner.lock().unwrap().state.clone();
                assert_eq!(after_state, current);
                record(15, 0, after_state);
            }

            // Action 5: active peer guard drops (valid both before and after poison).
            if current.peer_graphs_active > 0 {
                let mut s = current.clone();
                s.exit_peer(
                    MODEL_URGENT_STREAK,
                    MODEL_BG_STREAK,
                    MODEL_MAX_BG_DEFERRALS,
                );
                record(5, 0, s);
            }

            // Action 10: active offload batch guard drops (by priority).
            if current.urgent_active > 0 {
                let mut s = current.clone();
                s.exit_offload(OffloadPriority::Urgent, MODEL_MAX_BG_DEFERRALS);
                record(10, 0, s);
            }
            if current.background_active > 0 {
                let mut s = current.clone();
                s.exit_offload(OffloadPriority::Background, MODEL_MAX_BG_DEFERRALS);
                record(10, 1, s);
            }
        }

        for code in 1..=15 {
            assert!(
                seen_actions[code],
                "CopyEngineGate conformance test missed action {code}"
            );
        }
        for (before, action, after) in &edges {
            println!("COPY_ENGINE_GATE_EDGE [{before:?}, {action:?}, {after:?}]");
        }
        println!(
            "COPY_ENGINE_GATE_COVERAGE states={} edges={}",
            visited.len(),
            edges.len()
        );
    }

    #[test]
    fn with_peer_callers_per_wave_preserves_tp_and_scales_dp_ep_wave_cadence() {
        assert_eq!(
            CopyEngineGate::new().streak_limits(),
            (MAX_PEER_STREAK_URGENT, MAX_PEER_STREAK_BACKGROUND)
        );
        assert_eq!(
            CopyEngineGate::with_peer_callers_per_wave(0).streak_limits(),
            (MAX_PEER_STREAK_URGENT, MAX_PEER_STREAK_BACKGROUND)
        );
        assert_eq!(
            CopyEngineGate::with_peer_callers_per_wave(4).streak_limits(),
            (MAX_PEER_STREAK_URGENT * 4, MAX_PEER_STREAK_BACKGROUND * 4)
        );
        assert_eq!(
            CopyEngineGate::with_peer_callers_per_wave(8).streak_limits(),
            (MAX_PEER_STREAK_URGENT * 8, MAX_PEER_STREAK_BACKGROUND * 8)
        );

        // Drive 4-rank DP4-EP4 collective waves against waiting urgent and background
        // offload batches and verify wave-level yield cadence matches single-caller TP.
        let run_waves = |gate: &Arc<CopyEngineGate>,
                         world_size: usize,
                         waves: usize,
                         priority: OffloadPriority,
                         background_urgent: bool|
         -> usize {
            if background_urgent {
                gate.set_background_urgent(true);
            }
            let mut yields = 0usize;
            for _ in 0..waves {
                // One 4-rank collective wave: all ranks hold PeerGraphGuard concurrently.
                let mut guards = Vec::with_capacity(world_size);
                for _ in 0..world_size {
                    guards.push(gate.enter_peer_graph().unwrap());
                }
                {
                    let mut inner = gate.inner.lock().unwrap();
                    if inner.state.urgent_waiting + inner.state.background_waiting == 0 {
                        inner.state.inc_waiting(priority);
                    }
                }
                // Drop all W rank leases to complete the wave.
                drop(guards);
                let mut inner = gate.inner.lock().unwrap();
                let armed_turn = match priority {
                    OffloadPriority::Urgent => Turn::UrgentOffload,
                    OffloadPriority::Background => Turn::BackgroundOffload,
                };
                if inner.state.turn == armed_turn && inner.state.offload_wave_remaining > 0 {
                    yields += 1;
                    // Simulate the armed offload wave completing cleanly.
                    inner.state.dec_waiting(priority);
                    inner.state.take_offload_lease(priority, gate.max_bg_deferrals);
                    inner.state.exit_offload(priority, gate.max_bg_deferrals);
                    // Re-arm waiting offload for the next wave's streak check.
                    inner.state.inc_waiting(priority);
                }
            }
            yields
        };

        // 1. Urgent restore waiter across 64 DP4-EP4 waves:
        //    - Unscaled gate yields after every wave (64 yields — 4x inflation!).
        //    - Scaled gate (W=4) yields every 4 waves (16 yields, matching TP).
        //    Notice on wave 1 the waiter is registered after enter_peer, so wave 1's
        //    enter_peer sees waiting=0, then waves 2..=64 each increment streak by 4.
        let unscaled_urgent = Arc::new(CopyEngineGate::new());
        let scaled_urgent = Arc::new(CopyEngineGate::with_peer_callers_per_wave(4));
        let unscaled_urgent_yields =
            run_waves(&unscaled_urgent, 4, 65, OffloadPriority::Urgent, false);
        let scaled_urgent_yields =
            run_waves(&scaled_urgent, 4, 65, OffloadPriority::Urgent, false);
        assert_eq!(unscaled_urgent_yields, 64);
        assert_eq!(scaled_urgent_yields, 16);

        // 2. Background D2H waiter across 129 DP4-EP4 waves:
        //    - Unscaled gate yields every 16 waves (8 yields — 4x inflation!).
        //    - Scaled gate (W=4) yields every 64 waves (2 yields, matching TP).
        let unscaled_bg = Arc::new(CopyEngineGate::new());
        let scaled_bg = Arc::new(CopyEngineGate::with_peer_callers_per_wave(4));
        let unscaled_bg_yields =
            run_waves(&unscaled_bg, 4, 129, OffloadPriority::Background, false);
        let scaled_bg_yields = run_waves(&scaled_bg, 4, 129, OffloadPriority::Background, false);
        assert_eq!(unscaled_bg_yields, 8);
        assert_eq!(scaled_bg_yields, 2);

        // 3. Background D2H under GPU cache unpin pressure (`set_background_urgent(true)`):
        //    - Unscaled gate yields after every wave (64 yields).
        //    - Scaled gate (W=4) yields every 4 waves (16 yields, matching TP).
        let unscaled_pressure = Arc::new(CopyEngineGate::new());
        let scaled_pressure = Arc::new(CopyEngineGate::with_peer_callers_per_wave(4));
        let unscaled_pressure_yields =
            run_waves(&unscaled_pressure, 4, 65, OffloadPriority::Background, true);
        let scaled_pressure_yields =
            run_waves(&scaled_pressure, 4, 65, OffloadPriority::Background, true);
        assert_eq!(unscaled_pressure_yields, 64);
        assert_eq!(scaled_pressure_yields, 16);
    }

    #[test]
    fn multithreaded_dp4_ep4_waves_stay_deadlock_free_and_yield_to_offload_every_four_waves() {
        use std::sync::{
            Barrier,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };
        use std::thread;

        let world_size = 4usize;
        let total_waves = 25usize;
        let gate = Arc::new(CopyEngineGate::with_peer_callers_per_wave(world_size));
        let wave_sync = Arc::new(Barrier::new(world_size));
        let wave_decision = Arc::new(Barrier::new(world_size));
        let wave_drained = Arc::new(Barrier::new(world_size));
        let wave_rearmed = Arc::new(Barrier::new(world_size));
        let stop_offload = Arc::new(AtomicBool::new(false));
        let offload_batches = Arc::new(AtomicUsize::new(0));

        // Hold one initial peer guard on main thread so the offload thread enters
        // `urgent_waiting` cleanly before wave 0 begins.
        let init_guard = gate.enter_peer_graph().unwrap();
        let offload_gate = Arc::clone(&gate);
        let offload_stop = Arc::clone(&stop_offload);
        let offload_count = Arc::clone(&offload_batches);
        let offload_thread = thread::spawn(move || {
            while !offload_stop.load(Ordering::Acquire) {
                let lease = offload_gate
                    .enter_offload_batch(OffloadPriority::Urgent)
                    .unwrap();
                offload_count.fetch_add(1, Ordering::AcqRel);
                // Hold the offload lease briefly so waiting peer threads genuinely
                // observe the active offload wave and block via `Condvar`.
                thread::sleep(Duration::from_micros(250));
                drop(lease);
            }
        });
        gate.wait_offload_waiting(1, Duration::from_secs(2));

        // First wave enters while `init_guard` is still active so `peer_graphs_active`
        // never hits zero before wave 0 begins; then `init_guard` drops.
        let init_entered = Arc::new(Barrier::new(world_size + 1));
        let init_released = Arc::new(Barrier::new(world_size + 1));

        let mut rank_threads = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            let g = Arc::clone(&gate);
            let sync_b = Arc::clone(&wave_sync);
            let dec_b = Arc::clone(&wave_decision);
            let drain_b = Arc::clone(&wave_drained);
            let rearm_b = Arc::clone(&wave_rearmed);
            let entered_b = Arc::clone(&init_entered);
            let released_b = Arc::clone(&init_released);
            rank_threads.push(thread::spawn(move || {
                let mut current = g.enter_peer_graph().unwrap();
                entered_b.wait();
                released_b.wait();
                for wave in 0..total_waves {
                    sync_b.wait();
                    let yield_now = g.should_yield_to_offload();
                    dec_b.wait();
                    if wave + 1 == total_waves {
                        drop(current);
                        break;
                    }
                    if yield_now {
                        // All 4 ranks drop their leases and sync before re-entering so
                        // `peer_graphs_active` deterministically hits zero, `exit_peer`
                        // arms the urgent offload wave, and re-entry blocks behind it.
                        drop(current);
                        drain_b.wait();
                        current = g.enter_peer_graph().unwrap();
                        if rank == 0 {
                            g.wait_offload_waiting(1, Duration::from_secs(2));
                        }
                        rearm_b.wait();
                    } else {
                        // Pipelined handoff without draining to zero: keeps the gate
                        // continuously occupied so offload cannot slip in on a free gap.
                        let next = g.enter_peer_graph().unwrap();
                        drop(current);
                        current = next;
                    }
                }
            }));
        }
        init_entered.wait();
        drop(init_guard);
        init_released.wait();
        for t in rank_threads {
            t.join().unwrap();
        }
        stop_offload.store(true, Ordering::Release);
        offload_thread.join().unwrap();

        let (armed, peer_waits) = {
            let inner = gate.inner.lock().unwrap();
            (inner.armed_offload_leases, inner.peer_waits)
        };
        let completed = offload_batches.load(Ordering::Acquire);
        // Over 25 DP4-EP4 waves with `urgent_streak_limit = 4 * 4 = 16`, the gate must
        // positively arm urgent offload waves every ~4 waves (4..=6 armed waves, never
        // the >=12 yields an unscaled gate would trigger) and block peers behind them.
        assert!(
            (4..=6).contains(&armed),
            "expected 4..=6 armed urgent offload waves across {total_waves} DP4-EP4 waves, got armed={armed} completed={completed} peer_waits={peer_waits}"
        );
        assert!(
            peer_waits >= armed,
            "expected peer threads to positively observe armed offload waits (peer_waits={peer_waits}, armed={armed})"
        );
        assert!(
            completed >= armed,
            "completed offload batches ({completed}) must cover armed waves ({armed})"
        );
    }

    #[test]
    fn mixed_gating_and_multi_submit_dp4_waves_bound_yield_cadence() {
        let gate = Arc::new(CopyEngineGate::with_peer_callers_per_wave(4));
        let run_shape = |gate: &Arc<CopyEngineGate>, admissions_per_wave: usize, waves: usize| -> usize {
            let mut yields = 0usize;
            for _ in 0..waves {
                let mut guards = Vec::with_capacity(admissions_per_wave);
                for _ in 0..admissions_per_wave {
                    guards.push(gate.enter_peer_graph().unwrap());
                }
                {
                    let mut inner = gate.inner.lock().unwrap();
                    if inner.state.urgent_waiting == 0 {
                        inner.state.inc_waiting(OffloadPriority::Urgent);
                    }
                }
                drop(guards);
                let mut inner = gate.inner.lock().unwrap();
                if inner.state.turn == Turn::UrgentOffload && inner.state.offload_wave_remaining > 0
                {
                    yields += 1;
                    inner.state.dec_waiting(OffloadPriority::Urgent);
                    inner
                        .state
                        .take_offload_lease(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    inner
                        .state
                        .exit_offload(OffloadPriority::Urgent, gate.max_bg_deferrals);
                    inner.state.inc_waiting(OffloadPriority::Urgent);
                }
            }
            yields
        };

        // Partial-rank gating (only 2 of 4 ranks submit a gated graph per wave):
        // streak advances by 2/wave against limit 16, so yields occur every 8 waves (8 over 65 waves).
        let partial_yields = run_shape(&gate, 2, 65);
        assert_eq!(partial_yields, 8);

        // Multi-submit wave (each of 4 ranks submits 2 gated graphs in one wave = 8 admissions/wave):
        // streak advances by 8/wave against limit 16, so yields occur every 2 waves (32 over 65 waves),
        // still strictly fewer yields than an unscaled gate (64 yields).
        let multi_gate = Arc::new(CopyEngineGate::with_peer_callers_per_wave(4));
        let multi_yields = run_shape(&multi_gate, 8, 65);
        assert_eq!(multi_yields, 32);
    }

    #[test]
    fn for_dp_ep_tunes_wave_streaks_and_sixty_four_mib_quanta_without_altering_tp() {
        let tp = CopyEngineGate::new();
        assert_eq!(tp.streak_limits(), (MAX_PEER_STREAK_URGENT, MAX_PEER_STREAK_BACKGROUND));
        assert_eq!(
            tp.offload_quantum_bytes(OffloadPriority::Urgent),
            crate::cuda::BATCH_BYTES
        );
        assert_eq!(
            tp.offload_quantum_bytes(OffloadPriority::Background),
            GATED_BACKGROUND_BATCH_BYTES
        );

        let dp1 = CopyEngineGate::for_dp_ep(0);
        assert_eq!(
            dp1.streak_limits(),
            (DP_EP_MAX_PEER_STREAK_URGENT, DP_EP_MAX_PEER_STREAK_BACKGROUND)
        );
        let dp4 = CopyEngineGate::for_dp_ep(4);
        assert_eq!(
            dp4.streak_limits(),
            (DP_EP_MAX_PEER_STREAK_URGENT * 4, DP_EP_MAX_PEER_STREAK_BACKGROUND * 4)
        );
        assert_eq!(
            dp4.offload_quantum_bytes(OffloadPriority::Urgent),
            DP_EP_OFFLOAD_QUANTUM_BYTES
        );
        assert_eq!(
            dp4.offload_quantum_bytes(OffloadPriority::Background),
            DP_EP_OFFLOAD_QUANTUM_BYTES
        );
        let dp8 = CopyEngineGate::for_dp_ep(8);
        assert_eq!(
            dp8.streak_limits(),
            (DP_EP_MAX_PEER_STREAK_URGENT * 8, DP_EP_MAX_PEER_STREAK_BACKGROUND * 8)
        );

        let run_dp4_waves = |admissions_per_wave: usize,
                             waves: usize,
                             priority: OffloadPriority,
                             bg_urgent: bool|
         -> usize {
            let gate = Arc::new(CopyEngineGate::for_dp_ep(4));
            if bg_urgent {
                gate.set_background_urgent(true);
            }
            let mut yields = 0usize;
            for _ in 0..waves {
                let mut guards = Vec::with_capacity(admissions_per_wave);
                for _ in 0..admissions_per_wave {
                    guards.push(gate.enter_peer_graph().unwrap());
                }
                {
                    let mut inner = gate.inner.lock().unwrap();
                    if inner.state.urgent_waiting + inner.state.background_waiting == 0 {
                        inner.state.inc_waiting(priority);
                    }
                }
                drop(guards);
                let mut inner = gate.inner.lock().unwrap();
                let armed_turn = match priority {
                    OffloadPriority::Urgent => Turn::UrgentOffload,
                    OffloadPriority::Background => Turn::BackgroundOffload,
                };
                if inner.state.turn == armed_turn && inner.state.offload_wave_remaining > 0 {
                    yields += 1;
                    inner.state.dec_waiting(priority);
                    inner.state.take_offload_lease(priority, gate.max_bg_deferrals);
                    inner.state.exit_offload(priority, gate.max_bg_deferrals);
                    inner.state.inc_waiting(priority);
                }
            }
            yields
        };

        // Split speculative DP4-EP4 waves (8 peer admissions/wave):
        // wave 1 registers waiter after enter_peer, then waves 2..=33 (32 waves) count:
        // - Urgent (limit 4): yields every 1 split wave -> 32 yields.
        // - Background (limit 32): yields every 4 split waves -> 8 yields (vs 1 on un-tuned 256).
        // - Background under unpin pressure (limit 4): yields every 1 split wave -> 32 yields.
        assert_eq!(run_dp4_waves(8, 33, OffloadPriority::Urgent, false), 32);
        assert_eq!(run_dp4_waves(8, 33, OffloadPriority::Background, false), 8);
        assert_eq!(run_dp4_waves(8, 33, OffloadPriority::Background, true), 32);

        // Single-graph DP4-EP4 waves (prefill or pure decode, 4 peer admissions/wave):
        // - Urgent (limit 4): yields every 1 wave -> 32 yields over 32 counted waves.
        // - Background (limit 32): yields every 8 waves -> 4 yields over 32 counted waves.
        // - Background under unpin pressure (limit 4): yields every 1 wave -> 32 yields.
        assert_eq!(run_dp4_waves(4, 33, OffloadPriority::Urgent, false), 32);
        assert_eq!(run_dp4_waves(4, 33, OffloadPriority::Background, false), 4);
        assert_eq!(run_dp4_waves(4, 33, OffloadPriority::Background, true), 32);

        // `has_urgent_waiting` reports blocked urgent offload waiters accurately.
        let wait_gate = Arc::new(CopyEngineGate::for_dp_ep(4));
        assert!(!wait_gate.has_urgent_waiting());
        let peer = wait_gate.enter_peer_graph().unwrap();
        let waiter_gate = Arc::clone(&wait_gate);
        let waiter = std::thread::spawn(move || {
            let _lease = waiter_gate.enter_offload_batch(OffloadPriority::Urgent).unwrap();
        });
        wait_gate.wait_offload_waiting(1, Duration::from_secs(5));
        assert!(wait_gate.has_urgent_waiting());
        drop(peer);
        waiter.join().unwrap();
        assert!(!wait_gate.has_urgent_waiting());
    }
}
