/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{marker::PhantomData, rc::Rc, time::Instant};

use crate::{
    Error, ExecutionError, Failure, Result, Shutdown,
    cache::Fence,
    cuda::{BATCH_BYTES, BATCH_ENTRIES, Event, PinnedHost, Stream},
};

use super::{ExecutionManifest, GraphKind, LaneMask, DEFAULT_COMPLETION_TOKEN_CAPACITY, REQUEST_LANES, COMPLETION_METADATA_FIELDS, ReadinessIntervals};

/// Frame-completion wake for integrated GPUs whose CPU and GPU share a SoC power budget.
/// Discrete GPUs keep the lowest-latency spin-yield loop without parking. On Linux integrated
/// aarch64 SoCs with FEAT_WFxT (HWCAP2_WFXT, e.g. GB10), the copy stream writes each frame's
/// fence to a mapped host word right after the frame's `transferred` event, and
/// [`GraphExecutor::park`] waits in WFET with the exclusive monitor armed on that word. On Linux
/// integrated SoCs without FEAT_WFxT (e.g. Jetson Orin), [`GraphExecutor::park`] uses per-graph
/// GPU execution duration to sleep in bounded OS `nanosleep` intervals during the body of a frame
/// (so Linux `schedutil` can lower CPU frequency instead of starving the GPU on shared power),
/// switching to a low-latency landing wait right before predicted completion (hardware WFE on
/// aarch64 `EVTSTRM` SoCs, or spin-yield otherwise). The event query in [`GraphExecutor::poll`]
/// stays the only completion signal; the wake word can only end a wait early, best effort.
#[cfg_attr(not(all(target_arch = "aarch64", target_os = "linux")), allow(dead_code))]
struct CompletionWake {
    word: PinnedHost,
    device: usize,
}

#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
mod host_wait {
    use std::sync::OnceLock;

    const HWCAP_EVTSTRM: libc::c_ulong = 1 << 11;
    const HWCAP2_WFXT: libc::c_ulong = 1 << 31;

    pub(super) fn wfxt_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        // SAFETY: getauxval reads the process auxiliary vector and has no preconditions.
        *AVAILABLE.get_or_init(|| unsafe { libc::getauxval(libc::AT_HWCAP2) } & HWCAP2_WFXT != 0)
    }

    pub(super) fn evtstrm_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        // SAFETY: getauxval reads the process auxiliary vector and has no preconditions.
        *AVAILABLE.get_or_init(|| unsafe { libc::getauxval(libc::AT_HWCAP) } & HWCAP_EVTSTRM != 0)
    }

    pub(super) fn ticks() -> u64 {
        let ticks: u64;
        // SAFETY: CNTVCT_EL0 is readable at EL0 on Linux; the ISB orders the read after earlier loads.
        unsafe { std::arch::asm!("isb", "mrs {t}, cntvct_el0", t = out(reg) ticks, options(nostack)) };
        ticks
    }

    pub(super) fn frequency() -> u64 {
        let hz: u64;
        // SAFETY: CNTFRQ_EL0 is readable at EL0 on Linux.
        unsafe { std::arch::asm!("mrs {f}, cntfrq_el0", f = out(reg) hz, options(nomem, nostack)) };
        hz
    }

    /// Park until `word` may differ from `old` or CNTVCT reaches `deadline`, whichever is first.
    /// Same sequence as Linux `__cmpwait_case_32`, with WFET bounded by an absolute deadline.
    ///
    /// # Safety
    /// `word` must point to a live, 4-byte aligned u32 in coherent memory, and WFxT must be available.
    pub(super) unsafe fn wait_change_wfet(word: *const u32, old: u32, deadline: u64) {
        unsafe {
            std::arch::asm!(
                "sevl",
                "wfe",
                "ldxr {tmp:w}, [{word}]",
                "eor {tmp:w}, {tmp:w}, {old:w}",
                "cbnz {tmp:w}, 2f",
                ".inst 0xd5031009", // wfet x9
                "2:",
                word = in(reg) word,
                old = in(reg) old,
                tmp = out(reg) _,
                in("x9") deadline,
                options(nostack),
            );
        }
    }

    /// Park until `word` may differ from `old` or the architectural event stream wakes the core.
    ///
    /// # Safety
    /// `word` must point to a live, 4-byte aligned u32 in coherent memory, and EVTSTRM must be
    /// available so WFE wakes periodically even if a store does not clear the local monitor.
    pub(super) unsafe fn wait_change_wfe(word: *const u32, old: u32) {
        unsafe {
            std::arch::asm!(
                "sevl",
                "wfe",
                "ldxr {tmp:w}, [{word}]",
                "eor {tmp:w}, {tmp:w}, {old:w}",
                "cbnz {tmp:w}, 2f",
                "wfe",
                "2:",
                word = in(reg) word,
                old = in(reg) old,
                tmp = out(reg) _,
                options(nostack),
            );
        }
    }
}

/// Longest intentional wait per park in WFET on FEAT_WFxT cores (DGX Spark / GB10).
/// Anything that cannot touch the wake word (a peer's socket message, a new request, a deadline
/// check) waits for this deadline, GB10's ~100-130 us WFE event stream, or a spurious wake.
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
const WFET_PARK_LIMIT_US: u64 = 100;

/// Minimum sleep duration worth issuing a Linux `nanosleep` syscall given 50 us default timer slack.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_MIN_SLEEP_US: u64 = 100;
/// Wake this many microseconds before predicted GPU completion to enter the landing wait.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_LANDING_US: u64 = 600;
/// Upper bound per OS sleep so incoming requests, cancellations, and peer messages stay responsive
/// and sudden frame-time drops are observed promptly in [`GraphExecutor::poll`].
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_MAX_SLEEP_US: u64 = 500;
/// Return to bounded OS sleep if a frame runs this many microseconds past its predicted duration.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_OVERSHOOT_CAP_US: u64 = 1_000;
/// Bounded OS sleep step for unmeasured graphs and frames that run past the landing window.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const PARK_FALLBACK_SLEEP_US: u64 = 250;

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParkAction {
    /// Put the thread to sleep in `TASK_INTERRUPTIBLE` so Linux `schedutil` can lower CPU clocks.
    Sleep(std::time::Duration),
    /// Enter the low-latency completion landing wait (WFE on aarch64 EVTSTRM, spin-yield otherwise).
    Land,
}

/// Update a graph's conservative GPU duration estimate in nanoseconds.
/// Adapts faster downward (1/2) than upward (1/4) so predictive sleeps wake before GPU completion
/// even when frame time drops on shorter chunks or smaller contexts.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn update_duration_estimate(estimate_ns: u64, observed_ns: u64) -> u64 {
    if observed_ns == 0 {
        return estimate_ns;
    }
    if estimate_ns == 0 {
        return observed_ns;
    }
    if observed_ns < estimate_ns {
        estimate_ns - (estimate_ns - observed_ns) / 2
    } else {
        estimate_ns + (observed_ns - estimate_ns) / 4
    }
}

/// Choose between a bounded OS sleep and the low-latency landing wait on an integrated SoC.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn decide_park(elapsed_us: u64, expected_us: u64) -> ParkAction {
    if expected_us == 0 {
        return ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US));
    }
    if let Some(until_landing) = expected_us
        .saturating_sub(PARK_LANDING_US)
        .checked_sub(elapsed_us)
    {
        if until_landing >= PARK_MIN_SLEEP_US {
            return ParkAction::Sleep(std::time::Duration::from_micros(
                until_landing.min(PARK_MAX_SLEEP_US),
            ));
        }
    }
    if elapsed_us > expected_us.saturating_add(PARK_OVERSHOOT_CAP_US) {
        return ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US));
    }
    ParkAction::Land
}

enum ParkMode {
    /// Discrete GPUs and non-Linux hosts keep zero-overhead spin-yield polling.
    Spin,
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    Wfet(CompletionWake),
    #[cfg(target_os = "linux")]
    Predictive {
        #[cfg(target_arch = "aarch64")]
        wfe_wake: Option<CompletionWake>,
    },
}

impl ParkMode {
    fn wake(&self) -> Option<&CompletionWake> {
        match self {
            Self::Spin => None,
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            Self::Wfet(wake) => Some(wake),
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            Self::Predictive { wfe_wake } => wfe_wake.as_ref(),
            #[cfg(all(not(target_arch = "aarch64"), target_os = "linux"))]
            Self::Predictive {} => None,
        }
    }
}

pub struct Upload<'a> {
    pub buffer: &'a str,
    pub offset: usize,
    pub bytes: &'a [u8],
}

#[cfg(kani)]
mod kani_proofs;

/// Inline storage capacity for [`TokenSlots`], covering standard speculative
/// verification widths (`completion_token_capacity <= 16`) without per-slot
/// heap allocations during completion decoding.
pub const INLINE_COMPLETION_TOKEN_CAPACITY: usize = 16;

/// Inline-backed storage for a [`TokenVector`]'s bounded emitted-token buffer.
///
/// Stores up to [`INLINE_COMPLETION_TOKEN_CAPACITY`] token slots inline so
/// `decode_records` and `CompletionRecords::idle` perform zero per-slot heap
/// allocations across all `request_capacity` slots (eliminating `512` `malloc`
/// + `free` pairs per poll at C2048), spilling to `Vec<i64>` only for manifests
/// declaring `completion_token_capacity > 16`.
#[derive(Clone, Debug)]
pub enum TokenSlots {
    Inline {
        len: u8,
        data: [i64; INLINE_COMPLETION_TOKEN_CAPACITY],
    },
    Heap(Vec<i64>),
}

impl TokenSlots {
    /// Creates a `len`-element token slot buffer filled with `value`, staying
    /// inline without heap allocation whenever `len <= INLINE_COMPLETION_TOKEN_CAPACITY`.
    #[inline]
    pub fn filled(value: i64, len: usize) -> Self {
        if len <= INLINE_COMPLETION_TOKEN_CAPACITY {
            Self::Inline {
                len: len as u8,
                data: [value; INLINE_COMPLETION_TOKEN_CAPACITY],
            }
        } else {
            Self::Heap(vec![value; len])
        }
    }

    /// Decodes `len` little-endian `i64` token slots from `bytes` (`bytes.len() == len * 8`),
    /// staying inline without heap allocation whenever `len <= INLINE_COMPLETION_TOKEN_CAPACITY`.
    #[inline]
    pub(super) fn from_le_bytes(bytes: &[u8], len: usize) -> Self {
        debug_assert_eq!(bytes.len(), len * 8);
        if len <= INLINE_COMPLETION_TOKEN_CAPACITY {
            let mut data = [-1i64; INLINE_COMPLETION_TOKEN_CAPACITY];
            for (dst, chunk) in data[..len].iter_mut().zip(bytes.chunks_exact(8)) {
                *dst = i64::from_le_bytes(chunk.try_into().unwrap());
            }
            Self::Inline {
                len: len as u8,
                data,
            }
        } else {
            let mut tokens = Vec::with_capacity(len);
            for chunk in bytes.chunks_exact(8) {
                tokens.push(i64::from_le_bytes(chunk.try_into().unwrap()));
            }
            Self::Heap(tokens)
        }
    }
}

impl Default for TokenSlots {
    #[inline]
    fn default() -> Self {
        Self::filled(-1, DEFAULT_COMPLETION_TOKEN_CAPACITY)
    }
}

impl std::ops::Deref for TokenSlots {
    type Target = [i64];

    #[inline]
    fn deref(&self) -> &[i64] {
        match self {
            Self::Inline { len, data } => &data[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl std::ops::DerefMut for TokenSlots {
    #[inline]
    fn deref_mut(&mut self) -> &mut [i64] {
        match self {
            Self::Inline { len, data } => &mut data[..usize::from(*len)],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

impl AsRef<[i64]> for TokenSlots {
    #[inline]
    fn as_ref(&self) -> &[i64] {
        self
    }
}

impl AsMut<[i64]> for TokenSlots {
    #[inline]
    fn as_mut(&mut self) -> &mut [i64] {
        self
    }
}

impl PartialEq for TokenSlots {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        &**self == &**other
    }
}

impl Eq for TokenSlots {}

impl PartialEq<[i64]> for TokenSlots {
    #[inline]
    fn eq(&self, other: &[i64]) -> bool {
        &**self == other
    }
}

impl PartialEq<&[i64]> for TokenSlots {
    #[inline]
    fn eq(&self, other: &&[i64]) -> bool {
        &**self == *other
    }
}

impl PartialEq<Vec<i64>> for TokenSlots {
    #[inline]
    fn eq(&self, other: &Vec<i64>) -> bool {
        &**self == other.as_slice()
    }
}

impl<const N: usize> PartialEq<[i64; N]> for TokenSlots {
    #[inline]
    fn eq(&self, other: &[i64; N]) -> bool {
        &**self == other.as_slice()
    }
}

impl From<Vec<i64>> for TokenSlots {
    #[inline]
    fn from(vec: Vec<i64>) -> Self {
        if vec.len() <= INLINE_COMPLETION_TOKEN_CAPACITY {
            let mut data = [-1i64; INLINE_COMPLETION_TOKEN_CAPACITY];
            data[..vec.len()].copy_from_slice(&vec);
            Self::Inline {
                len: vec.len() as u8,
                data,
            }
        } else {
            Self::Heap(vec)
        }
    }
}

impl From<&[i64]> for TokenSlots {
    #[inline]
    fn from(slice: &[i64]) -> Self {
        if slice.len() <= INLINE_COMPLETION_TOKEN_CAPACITY {
            let mut data = [-1i64; INLINE_COMPLETION_TOKEN_CAPACITY];
            data[..slice.len()].copy_from_slice(slice);
            Self::Inline {
                len: slice.len() as u8,
                data,
            }
        } else {
            Self::Heap(slice.to_vec())
        }
    }
}

impl<const N: usize> From<[i64; N]> for TokenSlots {
    #[inline]
    fn from(array: [i64; N]) -> Self {
        Self::from(array.as_slice())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TokenVector {
    pub emitted_count: i64,
    pub offered_drafts: i64,
    pub accepted_drafts: i64,
    pub copy_offered_mask: i64,
    pub model_reserved: i64,
    pub draft_cache_consumed: i64,
    pub verification_width: i64,
    pub tokens: TokenSlots,
}
impl Default for TokenVector {
    fn default() -> Self {
        Self {
            emitted_count: 0,
            offered_drafts: 0,
            accepted_drafts: 0,
            copy_offered_mask: 0,
            model_reserved: -1,
            draft_cache_consumed: 0,
            verification_width: 1,
            tokens: TokenSlots::default(),
        }
    }
}
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompletionRecord {
    pub generation: i64,
    pub submission_sequence: i64,
    pub consumed_tokens: i64,
    pub generated_tokens: i64,
    pub token_id: i64,
    pub status: i64,
    pub error_code: i64,
    pub reserved: i64,
    pub vector: Option<TokenVector>,
}

impl CompletionRecord {
    pub(crate) fn idle(token_capacity: usize) -> Self {
        Self {
            token_id: -1,
            vector: Some(TokenVector {
                tokens: TokenSlots::filled(-1, token_capacity),
                ..TokenVector::default()
            }),
            ..Self::default()
        }
    }

    pub(crate) fn validate_vector(&self) -> Result<()> {
        if self.status != 0 {
            if let Some(v) = &self.vector {
                if !(1..=v.tokens.len() as i64).contains(&v.verification_width)
                    || !(0..=v.verification_width).contains(&v.emitted_count)
                    || !(0..v.verification_width).contains(&v.offered_drafts)
                    || v.accepted_drafts < v.emitted_count.saturating_sub(1).max(0)
                    || v.accepted_drafts > v.emitted_count
                    || v.accepted_drafts > v.offered_drafts
                    || v.copy_offered_mask < 0
                    || (v.offered_drafts < 63 && (v.copy_offered_mask as u64) >= (1u64 << v.offered_drafts))
                    || v.draft_cache_consumed < -1
                    || v.tokens[..v.emitted_count as usize]
                        .iter()
                        .any(|id| u32::try_from(*id).is_err())
                    || v.tokens[v.emitted_count as usize..]
                        .iter()
                        .any(|id| *id != -1)
                    || self.token_id
                        != if v.emitted_count == 0 {
                            -1
                        } else {
                            v.tokens[v.emitted_count as usize - 1]
                        }
                    || (self.status == 3 && v.emitted_count != 0)
                {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "invalid bounded token-vector completion",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn fields(&self) -> Vec<i64> {
        let mut values = vec![
            self.generation,
            self.submission_sequence,
            self.consumed_tokens,
            self.generated_tokens,
            self.token_id,
            self.status,
            self.error_code,
            self.reserved,
        ];
        let v = self.vector.as_ref().expect("completion serialization requires a token vector");
        values.extend([
            v.emitted_count,
            v.offered_drafts,
            v.accepted_drafts,
            v.copy_offered_mask,
            v.model_reserved,
            v.draft_cache_consumed,
            0,
            v.verification_width,
        ]);
        values.extend_from_slice(&v.tokens);
        values
    }
}
/// Completion storage sized to the prepared request and token capacities.
#[derive(Debug, Clone)]
pub struct CompletionRecords {
    records: Vec<CompletionRecord>,
}

impl CompletionRecords {
    pub(crate) fn idle(capacity: usize, token_capacity: usize) -> Self {
        assert!(capacity <= REQUEST_LANES);
        Self {
            records: vec![CompletionRecord::idle(token_capacity); capacity],
        }
    }
}

pub(crate) fn decode_frame_records(
    is_split_proposal: bool,
    bytes: &[u8],
    fence: Fence,
    capacity: usize,
    fields: usize,
    token_capacity: usize,
) -> Result<CompletionRecords> {
    if is_split_proposal {
        return Ok(CompletionRecords::idle(capacity, token_capacity));
    }
    decode_records(bytes, fence, capacity, fields)
}

impl std::ops::Deref for CompletionRecords {
    type Target = [CompletionRecord];
    fn deref(&self) -> &Self::Target {
        &self.records
    }
}
impl std::ops::DerefMut for CompletionRecords {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.records
    }
}
impl<const N: usize> From<[CompletionRecord; N]> for CompletionRecords {
    fn from(values: [CompletionRecord; N]) -> Self {
        assert!(N <= REQUEST_LANES);
        Self { records: Vec::from(values) }
    }
}

impl From<Vec<CompletionRecord>> for CompletionRecords {
    fn from(records: Vec<CompletionRecord>) -> Self {
        assert!(records.len() <= REQUEST_LANES);
        Self { records }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobs {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PromptLogprobs {
    pub value: TokenLogprobs,
    pub rank: u32,
}

#[derive(Debug)]
pub struct FrameCompletion {
    pub fence: Fence,
    pub graph_index: usize,
    pub timing: ExecutionTiming,
    pub records: CompletionRecords,
    pub logprobs: Option<Vec<Vec<Option<TokenLogprobs>>>>,
    pub prompt_logprobs: Option<Vec<Option<PromptLogprobs>>>,
    /// Confidence by proposal batch row; rows and columns outside the graph shape are zero.
    pub proposal_confidence: Option<Vec<Vec<f32>>>,
    /// Verification prefix survival by physical slot; -1 marks an unobserved prefix.
    pub speculative_survival: Option<Vec<Vec<f32>>>,
    /// Published phase-1 draft token IDs by proposal batch row when a split proposal
    /// writes `packed_grammar_drafts`.
    pub packed_grammar_drafts: Option<Vec<Vec<i32>>>,
}

pub(crate) fn validate_speculative_survival(rows: &[Vec<f32>], records: &[CompletionRecord]) -> Result<()> {
    if rows.len() != records.len() || rows.len() > REQUEST_LANES {
        return Err("speculative survival does not cover completion slots".into());
    }
    for (slot, row) in rows.iter().enumerate() {
        if records.get(slot).and_then(|record| record.vector.as_ref())
            .is_some_and(|vector| row.len() + 1 != vector.tokens.len()) {
            return Err("speculative survival width differs from completion capacity".into());
        }
        let offered = records.get(slot).filter(|record| matches!(record.status, 1 | 2))
            .and_then(|record| record.vector.as_ref()).map_or(0, |vector| {
                if vector.emitted_count > vector.accepted_drafts { vector.offered_drafts }
                else { vector.accepted_drafts.min(vector.offered_drafts) }
            }).clamp(0, row.len() as i64) as usize;
        let mut bound = 1.0;
        let mut missing = false;
        for (depth, &value) in row.iter().enumerate() {
            missing |= value == -1.0;
            if value != -1.0 && (missing || depth >= offered || !value.is_finite() || !(0.0..=bound).contains(&value)) {
                return Err(format!("invalid speculative survival at slot {slot}, depth {depth}: value {value}, preceding bound {bound}, observed extent {offered}, row {row:?}").into());
            }
            bound = value;
        }
    }
    Ok(())
}

fn reads_speculative_survival(manifest: &ExecutionManifest, graph: &super::GraphDescriptor) -> bool {
    graph.token_capacity > 1
        && matches!(graph.kind, GraphKind::Speculative | GraphKind::Mixed)
        && !manifest.is_split_proposal(graph)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExecutionTiming {
    /// Local CUDA event intervals for up to sixteen ranks; absent ranks or
    /// unusable event samples have no interval.
    pub gpu_ns: [Option<u64>; 16],
    /// Per-table minima of the readiness-through-barrier and barrier-only intervals.
    pub readiness: Option<ReadinessIntervals>,
    /// Host interval from dispatch through observation of every rank's completion.
    /// Includes input staging, coordination, device queueing and completion delivery.
    pub wall_ns: u64,
    /// Another frame was outstanding when this frame was dispatched.
    pub queued: bool,
}

impl ExecutionTiming {
    pub(crate) fn merge_rank(&mut self, rank: usize, peer: Self) -> Result<()> {
        self.gpu_ns[rank] = peer.gpu_ns[0];
        match (&mut self.readiness, peer.readiness) {
            (Some(local), Some(remote)) => local.merge(remote),
            (None, None) => Ok(()),
            _ => Err(Error::execution(ExecutionError::Completion, "rank readiness timestamp bindings differ")),
        }
    }
}

struct Pending {
    logprobs: LaneMask,
    logprob_width: usize,
    logprob_token_ids: Vec<Vec<u32>>,
    prompt_rows: usize,
    fence: Fence,
    graph_index: usize,
    blocks_following: bool,
    chained_split_proposal: bool,
    read_grammar_drafts: bool,
    dispatched: Instant,
    queued: bool,
}

struct Frame {
    input: PinnedHost,
    mapped_input: usize,
    output: Readback,
    confidence: Option<Readback>,
    survival: Option<Readback>,
    packed_grammar_drafts: Option<Readback>,
    readiness: Option<Readback>,
    logprobs: Option<Readback>,
    prompt_logprobs: Option<Readback>,
    produced: Event,
    started: Event,
    transferred: Event,
    pending: Option<Pending>,
}

enum Readback {
    MappedHost { address: usize, nbytes: usize },
    DeviceCopy(PinnedHost),
}

impl Readback {
    fn new(stream: &Stream, address: usize, nbytes: usize) -> Result<Self> {
        Ok(match stream.mapped_host_address(address, nbytes)? {
            Some(address) => Self::MappedHost { address, nbytes },
            None => Self::DeviceCopy(stream.host_buffer(nbytes)?),
        })
    }

    fn device_copy_destination(&self) -> Option<u64> {
        match self {
            Self::MappedHost { .. } => None,
            Self::DeviceCopy(host) => Some(host.address() as u64),
        }
    }

    unsafe fn enqueue_pitched_copy(
        &self,
        stream: &Stream,
        source: usize,
        source_pitch: usize,
        width: usize,
        rows: usize,
    ) -> Result<()> {
        match self {
            Self::MappedHost { .. } => Ok(()),
            // SAFETY: The caller retains both allocations through the transfer event.
            Self::DeviceCopy(host) => unsafe {
                stream.download_2d(host, source, source_pitch, width, rows)
            },
        }
    }

    /// The caller has observed the frame's transfer event and retains the source
    /// allocation. The caller must prevent writes to this range while the slice is live.
    unsafe fn bytes(&self) -> &[u8] {
        match self {
            Self::MappedHost { address, nbytes } => {
                // SAFETY: The mapped allocation and producing graph obey the
                // executor's ownership and completion requirements above.
                unsafe { std::slice::from_raw_parts(*address as *const u8, *nbytes) }
            }
            Self::DeviceCopy(host) => host.bytes(),
        }
    }
}

/// Stack-allocated batcher coalescing linear per-frame DtoH telemetry readbacks
/// (`completion_records`, `prompt_logprobs`, `proposal_confidence`,
/// `completion_speculative_survival`, `readiness_timestamps`) into one
/// `cuMemcpyBatchAsync_v2` call with automatic `BATCH_BYTES` chunking and zero
/// heap allocation.
struct ReadbackCopyBatch {
    destinations: [u64; 8],
    sources: [u64; 8],
    sizes: [usize; 8],
    len: usize,
    bytes: usize,
}

impl ReadbackCopyBatch {
    fn new() -> Self {
        Self {
            destinations: [0; 8],
            sources: [0; 8],
            sizes: [0; 8],
            len: 0,
            bytes: 0,
        }
    }

    fn push_and_flush(
        &mut self,
        destination: u64,
        source: u64,
        nbytes: usize,
        submit: &mut impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < nbytes {
            if self.len == self.sizes.len() || self.bytes == BATCH_BYTES {
                self.flush(submit)?;
            }
            let chunk = (nbytes - offset).min(BATCH_BYTES - self.bytes);
            self.destinations[self.len] = destination + offset as u64;
            self.sources[self.len] = source + offset as u64;
            self.sizes[self.len] = chunk;
            self.len += 1;
            self.bytes += chunk;
            offset += chunk;
        }
        Ok(())
    }

    fn push_readback(
        &mut self,
        readback: &Readback,
        source: usize,
        nbytes: usize,
        submit: &mut impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        if let Some(dst) = readback.device_copy_destination() {
            self.push_and_flush(dst, source as u64, nbytes, submit)?;
        }
        Ok(())
    }

    fn flush(
        &mut self,
        submit: &mut impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        if self.len == 0 {
            return Ok(());
        }
        let count = self.len;
        self.len = 0;
        self.bytes = 0;
        submit(
            &self.destinations[..count],
            &self.sources[..count],
            &self.sizes[..count],
        )
    }
}

struct InputCopyBatches {
    destinations: Vec<u64>,
    sources: Vec<u64>,
    sizes: Vec<usize>,
    bytes: usize,
}

impl InputCopyBatches {
    fn new(capacity: usize) -> Self {
        let capacity = capacity.min(BATCH_ENTRIES);
        Self {
            destinations: Vec::with_capacity(capacity),
            sources: Vec::with_capacity(capacity),
            sizes: Vec::with_capacity(capacity),
            bytes: 0,
        }
    }

    fn clear(&mut self) {
        self.destinations.clear();
        self.sources.clear();
        self.sizes.clear();
        self.bytes = 0;
    }

    fn submit(
        &mut self,
        host: usize,
        copies: impl Iterator<Item = ResolvedUpload>,
        mut emit: impl FnMut(&[u64], &[u64], &[usize]) -> Result<()>,
    ) -> Result<()> {
        self.clear();
        for copy in copies {
            let mut offset = 0;
            while offset < copy.nbytes {
                if self.bytes == BATCH_BYTES || self.sizes.len() == BATCH_ENTRIES {
                    emit(&self.destinations, &self.sources, &self.sizes)?;
                    self.clear();
                }
                let nbytes = (copy.nbytes - offset).min(BATCH_BYTES - self.bytes);
                self.destinations.push((copy.device_address + offset) as u64);
                self.sources.push((host + copy.host_offset + offset) as u64);
                self.sizes.push(nbytes);
                self.bytes += nbytes;
                offset += nbytes;
            }
        }
        if !self.sizes.is_empty() {
            emit(&self.destinations, &self.sources, &self.sizes)?;
        }
        self.clear();
        Ok(())
    }
}

struct Resources {
    model: Stream,
    copy: Stream,
    frames: [Frame; 2],
    engram: Option<crate::engram::Transfers>,
    host_snapshots: Option<super::host_snapshot_overflow::HostSnapshotOverflow>,
    input_copies: InputCopyBatches,
    queued_copy: Option<crate::queued_copy::QueuedCopy>,
    park_mode: ParkMode,
}

#[derive(Clone, Copy, Debug)]
struct PreResolvedBinding {
    index: usize,
    host_offset: usize,
    device_address: usize,
    binding_nbytes: usize,
    dtype_size: usize,
}

struct GraphUploadIndex {
    frame_index: Option<ResolvedUpload>,
    submission_sequence: Option<ResolvedUpload>,
    bindings: std::collections::HashMap<String, PreResolvedBinding>,
    is_scored_prefill: bool,
    token_capacity: usize,
    samples_output: bool,
    default_logprob_width: usize,
}

impl GraphUploadIndex {
    fn for_graph(
        manifest: &ExecutionManifest,
        graph: &super::GraphDescriptor,
        default_logprob_width: usize,
    ) -> Self {
        let mut frame_index = None;
        let mut submission_sequence = None;
        let mut bindings = std::collections::HashMap::with_capacity(graph.input_bindings.len());
        for (idx, binding) in graph.input_bindings.iter().enumerate() {
            let Ok(buffer) = manifest.buffer(&binding.buffer_name) else {
                continue;
            };
            if binding.buffer_name == "frame_index" {
                frame_index = Some(ResolvedUpload {
                    host_offset: binding.host_offset,
                    device_address: buffer.address,
                    nbytes: buffer.nbytes,
                });
            } else if binding.buffer_name == "submission_sequence" {
                submission_sequence = Some(ResolvedUpload {
                    host_offset: binding.host_offset,
                    device_address: buffer.address,
                    nbytes: buffer.nbytes,
                });
            } else {
                bindings.insert(
                    binding.buffer_name.clone(),
                    PreResolvedBinding {
                        index: idx,
                        host_offset: binding.host_offset,
                        device_address: buffer.address,
                        binding_nbytes: binding.nbytes,
                        dtype_size: buffer.dtype.size(),
                    },
                );
            }
        }
        let samples_output = graph.kind.samples() && !manifest.is_split_proposal(graph);
        Self {
            frame_index,
            submission_sequence,
            bindings,
            is_scored_prefill: graph.kind == GraphKind::ScoredPrefill,
            token_capacity: graph.token_capacity,
            samples_output,
            default_logprob_width,
        }
    }

    fn default_logprob_width(manifest: &ExecutionManifest) -> usize {
        manifest
            .buffer("completion_logprobs")
            .ok()
            .filter(|b| b.shape.len() > 3 && b.shape[3] >= 2)
            .map_or(0, |b| (b.shape[3] / 2 - 1).min(super::MAX_TOP_LOGPROBS))
    }

    fn from_manifest(manifest: &ExecutionManifest) -> Vec<Self> {
        let default_logprob_width = Self::default_logprob_width(manifest);
        manifest
            .graphs
            .iter()
            .map(|graph| Self::for_graph(manifest, graph, default_logprob_width))
            .collect()
    }
}

/// Thread-bound executor over one borrowed prepared model and its CUDA context.
pub struct GraphExecutor {
    manifest: ExecutionManifest,
    upload_indices: Vec<GraphUploadIndex>,
    pub(super) copy_logprobs: bool,
    resources: Option<Resources>,
    resolved_uploads: Vec<ResolvedUpload>,
    startup_next: usize,
    startup_ready: bool,
    next_sequence: u64,
    completed: Fence,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    graph_duration_ns: Vec<u64>,
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    last_completion_at: Option<Instant>,
    poison: Option<Error>,
    shutdown: Option<Shutdown>,
    _thread_bound: PhantomData<Rc<()>>,
}

impl GraphExecutor {
    /// # Safety
    /// All manifest handles and allocations must belong to the given context,
    /// remain stable, and obey helios/manifest.md. The caller retains the owner
    /// until close confirms both streams drained. No other executor may mutate
    /// these inputs, graph executables, scratch or completion rows concurrently.
    pub unsafe fn new(manifest: ExecutionManifest) -> Result<Self> {
        let mut executor = unsafe { Self::new_unstarted(manifest)? };
        for index in executor.manifest.referenced_tuning_graphs() {
            executor.run_tuning_graph(index)?;
        }
        executor.finish_startup()?;
        Ok(executor)
    }

    /// Construct rank-local streams without launching any collective graphs.
    pub(crate) unsafe fn new_unstarted(manifest: ExecutionManifest) -> Result<Self> {
        manifest.validate()?;
        let model = Stream::open(manifest.context, manifest.device)?;
        let copy = Stream::open(manifest.context, manifest.device)?;
        unsafe { Self::new_unstarted_with_streams(manifest, model, copy) }
    }

    unsafe fn new_unstarted_with_streams(
        manifest: ExecutionManifest,
        model: Stream,
        copy: Stream,
    ) -> Result<Self> {
        manifest.validate()?;
        let upload_capacity = manifest
            .graphs
            .iter()
            .map(|graph| graph.input_bindings.len())
            .max()
            .unwrap_or(0)
            .saturating_mul(manifest.request_capacity());
        #[cfg(not(windows))]
        let queued_copy = None;
        #[cfg(windows)]
        let queued_copy = match manifest.queued_upload_module {
            Some(module) if manifest.async_transfer_channels != 0
                && model.is_single_engine_wddm_sm89(manifest.device)? =>
            {
                // The signed rank owns the module until the executor drains both frames.
                Some(crate::queued_copy::QueuedCopy::resolve(|name| unsafe {
                    model.module_function(module, name)
                })?)
            }
            _ => None,
        };
        let queued_sm_uploads = queued_copy.is_some();
        let records = manifest.buffer("completion_records")?;
        let record_bytes = manifest.completion_bytes();
        let mut frame_index = 0;
        let mut frame = || -> Result<Frame> {
            let index = frame_index;
            frame_index += 1;
            let (input, mapped_input) = if queued_sm_uploads {
                let input = model.mapped_host_buffer(manifest.input_frame_bytes)?;
                let address = model.mapped_address(&input)?;
                (input, address)
            } else {
                (model.host_buffer(manifest.input_frame_bytes)?, 0)
            };
            Ok(Frame {
                input,
                mapped_input,
                output: if queued_sm_uploads {
                    Readback::new(&model, records.address + index * record_bytes, record_bytes)?
                } else {
                    Readback::DeviceCopy(model.host_buffer(record_bytes)?)
                },
                logprobs: if manifest.max_top_logprobs()? != 0 {
                    let b = manifest.buffer("completion_logprobs")?;
                    Some(Readback::new(
                        &model, b.address + index * b.nbytes / 2, b.nbytes / 2,
                    )?)
                } else {
                    None
                },
                prompt_logprobs: if manifest.prompt_logprob_capacity()? != 0 {
                    let b = manifest.buffer("prompt_logprobs")?;
                    Some(Readback::new(
                        &model, b.address + index * b.nbytes / 2, b.nbytes / 2,
                    )?)
                } else {
                    None
                },
                confidence: manifest
                    .graphs
                    .iter()
                    .any(|graph| graph.confidence_width > 0)
                    .then(|| {
                        let buffer = manifest.buffer("proposal_confidence")?;
                        Readback::new(&model, buffer.address + index * buffer.nbytes / 2, buffer.nbytes / 2)
                    })
                    .transpose()?,
                survival: manifest.buffers.iter().find(|buffer| buffer.name == "completion_speculative_survival")
                    .map(|buffer| Readback::new(&model, buffer.address + index * buffer.nbytes / 2, buffer.nbytes / 2))
                    .transpose()?,
                packed_grammar_drafts: manifest.buffers.iter().find(|buffer| buffer.name == "packed_grammar_drafts")
                    .map(|buffer| Readback::new(&model, buffer.address, buffer.nbytes))
                    .transpose()?,
                readiness: manifest.buffers.iter().find(|buffer| buffer.name == "readiness_timestamps")
                    .map(|buffer| Readback::new(&model, buffer.address + index * buffer.nbytes / 2, buffer.nbytes / 2))
                    .transpose()?,
                produced: model.event_with_timing(true)?,
                started: model.event_with_timing(true)?,
                transferred: copy.event()?,
                pending: None,
            })
        };
        let frames = [frame()?, frame()?];
        let graph_count = manifest.graphs.len();
        #[cfg(target_os = "linux")]
        let park_mode = if model.is_integrated(manifest.device)? {
            #[cfg(target_arch = "aarch64")]
            {
                if host_wait::wfxt_available() {
                    let word = copy.mapped_host_buffer(64)?;
                    let device = copy.mapped_address(&word)?;
                    ParkMode::Wfet(CompletionWake { word, device })
                } else {
                    let wfe_wake = if host_wait::evtstrm_available() {
                        let word = copy.mapped_host_buffer(64)?;
                        let device = copy.mapped_address(&word)?;
                        Some(CompletionWake { word, device })
                    } else {
                        None
                    };
                    ParkMode::Predictive { wfe_wake }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                ParkMode::Predictive {}
            }
        } else {
            ParkMode::Spin
        };
        #[cfg(not(target_os = "linux"))]
        let park_mode = ParkMode::Spin;
        #[cfg(target_os = "linux")]
        let graph_duration_ns = if matches!(park_mode, ParkMode::Predictive { .. }) {
            vec![0; graph_count]
        } else {
            Vec::new()
        };
        #[cfg(not(target_os = "linux"))]
        let graph_duration_ns = {
            let _ = graph_count;
            Vec::new()
        };
        let engram = manifest
            .engram
            .clone()
            .map(|binding| crate::engram::Transfers::new(binding, &manifest, queued_sm_uploads))
            .transpose()?;
        let upload_indices = GraphUploadIndex::from_manifest(&manifest);
        Ok(Self {
            manifest,
            upload_indices,
            copy_logprobs: true,
            resources: Some(Resources {
                model,
                copy,
                frames,
                engram,
                host_snapshots: None,
                input_copies: InputCopyBatches::new(upload_capacity.saturating_add(2)),
                queued_copy,
                park_mode,
            }),
            resolved_uploads: Vec::with_capacity(upload_capacity),
            startup_next: 0,
            startup_ready: false,
            next_sequence: 1,
            completed: Fence(0),
            graph_duration_ns,
            last_completion_at: None,
            poison: None,
            shutdown: None,
            _thread_bound: PhantomData,
        })
    }

    pub(crate) fn run_tuning_graph(&mut self, index: usize) -> Result<()> {
        let order = self.manifest.referenced_tuning_graphs();
        if self.startup_ready || order.get(self.startup_next) != Some(&index) {
            return Err("startup tuning graph order differs from the manifest".into());
        }
        let graph = &self.manifest.tuning_graphs[index];
        let status = self.manifest.buffer(&graph.status_buffer)?;
        let resources = self.resources.as_ref().ok_or("executor is closed")?;
        let mut reset = resources.model.host_buffer(4)?;
        reset.bytes_mut().copy_from_slice(&(-1i32).to_ne_bytes());
        let readback = resources.model.host_buffer(4)?;
        let completed = resources.model.event()?;
        let started = Instant::now();
        let result = (|| -> Result<()> {
            self.manifest.check_async_transfers()?;
            // Pinned buffers remain alive until the event confirms all transfers.
            unsafe { resources.model.upload(status.address, &reset, 0, 4)?; }
            resources.model.launch(graph.handle)?;
            unsafe { resources.model.download(&readback, status.address, 4)?; }
            resources.model.record(&completed)?;
            while !completed.completed()? {
                if started.elapsed() > std::time::Duration::from_secs(120) {
                    return Err("startup tuning graph completion deadline expired".into());
                }
                if let Some(health) = &self.manifest.collectives { (health.0)()?; }
                self.manifest.check_async_transfers()?;
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            if let Some(health) = &self.manifest.collectives { (health.0)()?; }
            self.manifest.check_async_transfers()?;
            Ok(())
        })();
        if let Err(error) = result {
            // Record after any accepted commands so even a failed enqueue can drain.
            let drained = resources.model.record(&completed).and_then(|()| {
                loop {
                    if completed.completed()? { return Ok(()); }
                    if started.elapsed() > std::time::Duration::from_secs(120) {
                        return Err("startup CUDA drain deadline expired".into());
                    }
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            });
            if drained.is_err() {
                // Constructor failure cannot return an undrained ownership lease.
                eprintln!("startup tuning failed before CUDA drain: {error}; terminating the CUDA process");
                std::process::abort();
            }
            return Err(error);
        }
        let status = i32::from_ne_bytes(readback.bytes().try_into().unwrap());
        if status != 0 {
            return Err(format!("startup tuning graph {:?} failed with status {status}", graph.name).into());
        }
        self.startup_next += 1;
        Ok(())
    }

    pub(crate) fn finish_startup(&mut self) -> Result<()> {
        if self.startup_next != self.manifest.referenced_tuning_graphs().len() {
            return Err("startup tuning graphs have not completed".into());
        }
        if let Some(worker) = self.manifest.persistent_workers.first() {
            let control = worker.control.as_ref().ok_or_else(|| {
                Error::execution(
                    ExecutionError::Manifest,
                    "persistent worker requires green-context runtime control (export a core and serve with flare run)",
                )
            })?;
            control.start()?;
        }
        self.startup_ready = true;
        Ok(())
    }

    pub fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }

    /// Enables per-rank pinned host-DRAM state-snapshot overflow on this executor before
    /// any serving submission begins. Returns `Ok(true)` if activated, `Ok(false)` if a
    /// VMM-aliased manifest could not meet the minimum pinned row threshold and fell back
    /// cleanly to GPU VMM snapshots, or `Err(ExecutionError::Capacity)` if a dedicated
    /// unaliased transfer-row manifest (which has no GPU VMM-aliased fallback) could not
    /// activate host-DRAM overflow.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn enable_host_snapshot_overflow(
        &mut self,
        plan: &super::host_snapshot_overflow::HostSnapshotPlan,
        device_mapped: bool,
    ) -> Result<bool> {
        if self.next_sequence != 1 || self.completed != Fence(0) {
            return Err(Error::execution(
                ExecutionError::State,
                "host snapshot overflow must be enabled before serving begins",
            ));
        }
        let resources = self
            .resources
            .as_mut()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let allocated = super::host_snapshot_overflow::HostSnapshotOverflow::allocate(
            &resources.model,
            plan,
            device_mapped,
        )?;
        let active = super::host_snapshot_overflow::ensure_overflow_activated(
            plan,
            allocated.is_some(),
        )?;
        resources.host_snapshots = allocated;
        Ok(active)
    }

    /// Returns `(usable_kv_pages, host_rows, max_scheduled_batch)` when host-DRAM state-snapshot
    /// overflow is active on this executor.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn host_snapshot_overflow_info(&self) -> Option<(u32, u32, usize)> {
        self.resources
            .as_ref()?
            .host_snapshots
            .as_ref()
            .map(|h| (h.usable_kv_pages(), h.host_rows(), h.max_scheduled_batch()))
    }

    /// Returns the shared CUDA UVA row-address resolver for device-mapped host-DRAM
    /// snapshot overflow chunks, when active and enabled for offload transfers.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn host_snapshot_row_backing(
        &self,
    ) -> Option<std::sync::Arc<dyn crate::offload::RowAddressResolver>> {
        self.resources
            .as_ref()?
            .host_snapshots
            .as_ref()?
            .row_backing()
    }

    /// Lock-free telemetry snapshot from the manifest's persistent worker, when present.
    pub fn persistent_worker_snapshot(&self) -> Option<super::PersistentWorkerSnapshot> {
        self.manifest
            .persistent_workers
            .first()
            .and_then(super::PersistentWorkerDescriptor::snapshot)
    }
    pub fn completed_fence(&self) -> Fence {
        self.completed
    }
    /// Fence to record on resources before the next successful submission attempt.
    /// A failed CUDA enqueue poisons the executor; shutdown must drain before reuse.
    pub fn next_fence(&self) -> Result<Fence> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                "executor is closed or failed",
                error.clone(),
            ))
            .into());
        }
        if self.resources.is_none() {
            return Err(Error::execution(
                ExecutionError::Closed,
                "executor is closed or failed",
            ));
        }
        if self.next_sequence > i64::MAX as u64 {
            return Err(Error::execution(
                ExecutionError::Capacity,
                "submission sequence exhausted",
            ));
        }
        Ok(Fence(self.next_sequence))
    }
    pub fn can_submit(&self, grammar_constrained: bool) -> bool {
        let Some(resources) = &self.resources else {
            return false;
        };
        self.startup_ready && self.poison.is_none()
            && resources.frames[self.next_sequence as usize % 2].pending.is_none()
            && !resources
                .frames
                .iter()
                .filter_map(|frame| frame.pending.as_ref())
                .any(|pending| pending.blocks_following || pending.chained_split_proposal)
            && (!grammar_constrained
                || resources.frames.iter().all(|frame| frame.pending.is_none()))
    }
    /// True when this executor is configured for discrete-GPU spin-yield polling (`ParkMode::Spin`).
    pub fn prefers_spin(&self) -> bool {
        self.resources
            .as_ref()
            .is_some_and(|resources| matches!(resources.park_mode, ParkMode::Spin))
    }

    /// On integrated Linux SoCs, wait briefly for the oldest pending frame so the CPU does not
    /// burn shared SoC power in a `sched_yield` spin loop. Discrete GPUs and non-Linux hosts
    /// return `false` immediately to preserve minimum-latency spin-yield polling.
    pub fn park(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            let Some(resources) = self.resources.as_ref() else { return false };
            if matches!(resources.park_mode, ParkMode::Spin) {
                return false;
            }
            let Some(pending) = resources
                .frames
                .iter()
                .filter_map(|frame| frame.pending.as_ref())
                .min_by_key(|pending| pending.fence)
            else {
                return false;
            };
            match &resources.park_mode {
                ParkMode::Spin => false,
                #[cfg(target_arch = "aarch64")]
                ParkMode::Wfet(wake) => {
                    let word = wake.word.address() as *const u32;
                    // SAFETY: The mapped word is live, aligned and written only by the copy stream.
                    let seen = unsafe { std::sync::atomic::AtomicU32::from_ptr(word as *mut u32) }
                        .load(std::sync::atomic::Ordering::Acquire);
                    if (seen.wrapping_sub(pending.fence.0 as u32) as i32) >= 0 {
                        return false;
                    }
                    let deadline = host_wait::ticks()
                        + host_wait::frequency() * WFET_PARK_LIMIT_US / 1_000_000;
                    // SAFETY: `Wfet` is constructed only when HWCAP2_WFXT is available.
                    unsafe { host_wait::wait_change_wfet(word, seen, deadline) };
                    true
                }
                ParkMode::Predictive {
                    #[cfg(target_arch = "aarch64")]
                    wfe_wake,
                } => {
                    // For a frame pipelined behind an earlier frame, GPU execution begins once
                    // the earlier frame finishes rather than when this frame was queued.
                    let gpu_start = match self.last_completion_at {
                        Some(completed) if completed > pending.dispatched => completed,
                        _ => pending.dispatched,
                    };
                    let elapsed_us = gpu_start.elapsed().as_micros().min(u64::MAX as u128) as u64;
                    let expected_us = self
                        .graph_duration_ns
                        .get(pending.graph_index)
                        .copied()
                        .unwrap_or(0)
                        / 1_000;
                    match decide_park(elapsed_us, expected_us) {
                        ParkAction::Sleep(duration) => {
                            std::thread::sleep(duration);
                            true
                        }
                        ParkAction::Land => {
                            #[cfg(target_arch = "aarch64")]
                            if let Some(wake) = wfe_wake.as_ref() {
                                let word = wake.word.address() as *const u32;
                                // SAFETY: The mapped word is live, aligned and written only by the copy stream.
                                let seen = unsafe {
                                    std::sync::atomic::AtomicU32::from_ptr(word as *mut u32)
                                }
                                .load(std::sync::atomic::Ordering::Acquire);
                                if (seen.wrapping_sub(pending.fence.0 as u32) as i32) >= 0 {
                                    return false;
                                }
                                // SAFETY: `wfe_wake` is constructed only when HWCAP_EVTSTRM is available.
                                unsafe { host_wait::wait_change_wfe(word, seen) };
                                return true;
                            }
                            false
                        }
                    }
                }
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = &self.resources;
            false
        }
    }

    pub fn outstanding(&self) -> usize {
        self.resources.as_ref().map_or(0, |resources| {
            resources
                .frames
                .iter()
                .filter(|frame| frame.pending.is_some())
                .count()
        })
    }

    fn pending_all_non_feedback_prefill(&self) -> bool {
        let Some(resources) = &self.resources else {
            return false;
        };
        resources
            .frames
            .iter()
            .filter_map(|frame| frame.pending.as_ref())
            .all(|pending| {
                !pending.blocks_following
                    && self.manifest.graphs[pending.graph_index].kind == GraphKind::Prefill
            })
    }

    fn submission_step_constraints(
        &self,
        graph_index: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<(bool, bool)> {
        let graph = self.manifest.graphs.get(graph_index).ok_or_else(|| {
            Error::execution(ExecutionError::State, "graph index out of range")
        })?;
        let is_split_proposal = self.manifest.is_split_proposal(graph);
        let has_host_snapshot_step = self
            .resources
            .as_ref()
            .is_some_and(|resources| resources.host_snapshots.is_some())
            && matches!(graph.kind, GraphKind::Restore | GraphKind::Snapshot);
        let blocks_following =
            blocks_following || !graph.kind.pipelines() || is_split_proposal || has_host_snapshot_step;
        let must_be_empty = is_split_proposal
            || has_host_snapshot_step
            || super::threaded::protocol::step_requires_empty_queue(
                graph.kind,
                requires_empty_queue,
                blocks_following,
                self.pending_all_non_feedback_prefill(),
            );
        Ok((must_be_empty, blocks_following))
    }

    pub(crate) fn is_poisoned(&self) -> bool {
        self.poison.is_some()
    }

    pub(crate) fn can_submit_step(
        &self,
        graph_index: usize,
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> bool {
        let Ok((must_be_empty, _)) =
            self.submission_step_constraints(graph_index, requires_empty_queue, blocks_following)
        else {
            return false;
        };
        self.can_submit(must_be_empty)
    }

    /// Validate a coordinated submission without touching CUDA or advancing its fence.
    pub(super) fn validate_submission(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        grammar: bool,
    ) -> Result<Option<Fence>> {
        let requires_empty_queue = grammar
            || !self
                .manifest
                .graphs
                .get(graph)
                .is_some_and(|g| g.kind.pipelines());
        self.validate_submission_step(graph, uploads, requires_empty_queue, grammar)
    }

    pub(super) fn validate_submission_step(
        &mut self,
        graph: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        let fence = self.next_fence()?;
        if let Err(error) = self.manifest.check_async_transfers() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        validate_uploads_indexed(
            &self.manifest,
            &self.upload_indices,
            graph,
            uploads,
            &mut self.resolved_uploads,
        )?;
        let (must_be_empty, _) =
            self.submission_step_constraints(graph, requires_empty_queue, blocks_following)?;
        if !self.can_submit(must_be_empty) {
            return Ok(None);
        }
        if self.manifest.graph_consumes_engram(&self.manifest.graphs[graph]) {
            if let Some(engram) = self.resources.as_ref().and_then(|resources| resources.engram.as_ref()) {
                engram.validate(fence.0, self.manifest.graphs[graph].packed_tokens(), uploads)?;
            }
        }
        Ok(Some(fence))
    }

    /// Retain allocations after a peer failure that may strand a GPU collective.
    pub(crate) fn abandon(&mut self, error: Error) -> Shutdown {
        if let Some(resources) = self.resources.take() {
            std::mem::forget(resources);
        }
        let shutdown = Shutdown {
            drained: false,
            error: Some(error),
        };
        self.shutdown = Some(shutdown.clone());
        shutdown
    }

    /// Returns None on frame or grammar backpressure without changing CUDA state.
    pub fn submit(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        grammar_constrained: bool,
    ) -> Result<Option<Fence>> {
        let requires_empty_queue = grammar_constrained
            || !self
                .manifest
                .graphs
                .get(graph_index)
                .is_some_and(|g| g.kind.pipelines());
        self.submit_step(graph_index, uploads, requires_empty_queue, grammar_constrained)
    }

    /// Submit a graph separating whether it requires an empty queue ahead of it from
    /// whether it blocks following submissions until completion.
    pub(crate) fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
    ) -> Result<Option<Fence>> {
        self.submit_step_with_options(
            graph_index,
            uploads,
            requires_empty_queue,
            blocks_following,
            true,
        )
    }

    /// Submit a graph with explicit queue/blocking constraints and optional suppression of
    /// `packed_grammar_drafts` readback on unmasked split proposals.
    pub(crate) fn submit_step_with_options(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        requires_empty_queue: bool,
        blocks_following: bool,
        read_grammar_drafts: bool,
    ) -> Result<Option<Fence>> {
        self.check_submission_ready()?;
        let (must_be_empty, blocks_following) =
            self.submission_step_constraints(graph_index, requires_empty_queue, blocks_following)?;
        self.submit_step_inner(
            graph_index,
            uploads,
            must_be_empty,
            blocks_following,
            false,
            false,
            read_grammar_drafts,
        )
    }

    /// Submit a phase-1 unmasked `SplitProposal` into an empty double-buffered frame so its
    /// paired phase-2 graph can be queued immediately behind it on `resources.model` via
    /// [`Self::submit_chained_split_verify`] without a midpoint host synchronization.
    ///
    /// Suppresses single-buffered `packed_grammar_drafts` D2H while keeping double-buffered
    /// `proposal_confidence` D2H asynchronous on `resources.copy`.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn submit_chained_split_proposal(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        self.check_submission_ready()?;
        let graph = self.manifest.graphs.get(graph_index).ok_or_else(|| {
            Error::execution(ExecutionError::State, "graph index out of range")
        })?;
        if !self.manifest.is_split_proposal(graph) {
            return Err(Error::execution(
                ExecutionError::State,
                "chained split proposal requires a SplitProposal graph",
            ));
        }
        self.submit_step_inner(graph_index, uploads, true, false, false, true, false)
    }

    /// Submit an unmasked phase-2 `SplitVerify` (or zero-live `FullMainOnly` collective partner
    /// with `confidence_width == 0`) directly behind an in-flight chained `SplitProposal` on the
    /// same model stream, blocking further submissions until both frames drain.
    #[cfg_attr(not(feature = "server"), allow(dead_code))]
    pub(crate) fn submit_chained_split_verify(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
    ) -> Result<Option<Fence>> {
        self.check_submission_ready()?;
        let graph = self.manifest.graphs.get(graph_index).ok_or_else(|| {
            Error::execution(ExecutionError::State, "graph index out of range")
        })?;
        if !(self.manifest.is_split_verify(graph) || graph.token_capacity <= 1)
            || self.manifest.is_split_proposal(graph)
            || graph.confidence_width != 0
            || !matches!(
                graph.kind,
                GraphKind::Speculative
                    | GraphKind::Decode
                    | GraphKind::Prefill
                    | GraphKind::TerminalPrefill
            )
        {
            return Err(Error::execution(
                ExecutionError::State,
                "chained split verify requires a zero-confidence SplitVerify or zero-live partner graph",
            ));
        }
        self.submit_step_inner(graph_index, uploads, false, true, true, false, false)
    }

    fn check_submission_ready(&mut self) -> Result<()> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        if !self.startup_ready {
            return Err(Error::execution(
                ExecutionError::State,
                "startup tuning has not completed",
            ));
        }
        if let Err(error) = self.manifest.check_async_transfers() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_step_inner(
        &mut self,
        graph_index: usize,
        uploads: &[Upload<'_>],
        must_be_empty: bool,
        blocks_following: bool,
        allow_after_chained_proposal: bool,
        chained_split_proposal: bool,
        read_grammar_drafts: bool,
    ) -> Result<Option<Fence>> {
        let resources = self
            .resources
            .as_mut()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let graph = &self.manifest.graphs[graph_index];
        let has_host_snapshot_step = resources.host_snapshots.is_some()
            && matches!(graph.kind, GraphKind::Restore | GraphKind::Snapshot);
        let must_be_empty = must_be_empty || has_host_snapshot_step;
        let blocks_following = blocks_following || has_host_snapshot_step;
        let mut resolved = validate_uploads_indexed(
            &self.manifest,
            &self.upload_indices,
            graph_index,
            uploads,
            &mut self.resolved_uploads,
        )?;
        let index = self.next_sequence as usize % 2;
        if resources.frames[index].pending.is_some() {
            return Ok(None);
        }
        if allow_after_chained_proposal {
            let prev_is_chained_proposal = resources.frames[1 - index]
                .pending
                .as_ref()
                .is_some_and(|pending| pending.chained_split_proposal && !pending.blocks_following);
            if !prev_is_chained_proposal {
                return Err(Error::execution(
                    ExecutionError::State,
                    "chained split verify requires an immediately preceding chained split proposal",
                ));
            }
        } else if (resources.frames.iter().any(|frame| frame.pending.is_some()) && must_be_empty)
            || resources
                .frames
                .iter()
                .filter_map(|frame| frame.pending.as_ref())
                .any(|pending| pending.blocks_following || pending.chained_split_proposal)
        {
            return Ok(None);
        }
        if self.next_sequence > i64::MAX as u64 {
            return Err(Error::execution(
                ExecutionError::Capacity,
                "submission sequence exhausted",
            ));
        }
        let is_split_proposal = self.manifest.is_split_proposal(graph);
        let consumes_engram = self.manifest.graph_consumes_engram(graph);
        if consumes_engram {
            if let Some(engram) = &resources.engram {
                engram.validate(self.next_sequence, graph.packed_tokens(), uploads)?;
            }
        }
        let fence = Fence(self.next_sequence);
        let queued = resources.frames.iter().any(|frame| frame.pending.is_some());
        let frame = &mut resources.frames[index];
        let dispatched = Instant::now();
        resolved.stage(frame.input.bytes_mut(), index as i32, fence.0 as i64);
        let host_xfer_dir = if has_host_snapshot_step {
            let overflow = resources.host_snapshots.as_mut().unwrap();
            Some(overflow.prepare_step(graph_index, graph.kind, uploads, frame.input.bytes_mut())?)
        } else {
            None
        };
        let logprobs = if self.copy_logprobs && !is_split_proposal { resolved.logprobs } else { LaneMask::EMPTY };
        let logprob_width = resolved.logprob_width;
        let logprob_token_ids = if self.copy_logprobs && !is_split_proposal {
            std::mem::take(&mut resolved.logprob_token_ids)
        } else {
            Vec::new()
        };
        let prompt_rows = if self.copy_logprobs && !is_split_proposal && graph.kind == GraphKind::ScoredPrefill {
            let bytes = uploads.iter().filter(|u| u.buffer == "prompt_target_tokens")
                .map(|u| u.offset + u.bytes.len()).max().unwrap_or(0);
            if bytes == 0 || bytes % 4 != 0 || bytes / 4 > graph.token_capacity {
                return Err("scored prefill requires one target per live prompt row".into());
            }
            bytes / 4
        } else { 0 };
        frame.pending = Some(Pending {
            logprobs,
            logprob_width,
            logprob_token_ids,
            prompt_rows,
            fence,
            graph_index,
            blocks_following,
            chained_split_proposal,
            read_grammar_drafts,
            dispatched,
            queued,
        });
        self.next_sequence += 1;
        let mut operation = || -> Result<()> {
            // SAFETY: Upload validation bounds each range. The pinned frame stays
            // immutable until completion, including when enqueue fails partway.
            //
            // On host-snapshot Restore steps, enqueue coalesced HtoD runs on
            // `resources.copy` before `input_copies` so PCIe HtoD DMA starts
            // immediately in parallel with `resources.model` staging, then wait
            // GPU-side on `restore_ready` ahead of `cuGraphLaunch`.
            let has_host_restore_runs = host_xfer_dir
                == Some(super::host_snapshot_overflow::HostTransferDirection::HostToDevice)
                && !resources
                    .host_snapshots
                    .as_ref()
                    .unwrap()
                    .prepared_runs()
                    .is_empty();
            if has_host_restore_runs {
                let overflow = resources.host_snapshots.as_ref().unwrap();
                for &run in overflow.prepared_runs() {
                    let (chunk, host_offset, nbytes) = overflow.host_run_location(run);
                    // SAFETY: `prepare_step` validated every coalesced `(host_slot, gpu_state_row)`
                    // run within a single `HostChunk` and carved `state_pool` range; `must_be_empty`
                    // ensures prior frames completed on both streams, and `Resources` retains pinned
                    // chunks and `restore_ready` until `close()` drains both streams.
                    unsafe {
                        resources.copy.upload(
                            overflow.device_row_address(run.gpu_state_row),
                            chunk,
                            host_offset,
                            nbytes,
                        )?;
                    }
                }
                resources.copy.record(overflow.restore_ready())?;
            }
            let compute = if queued { resources.queued_copy.as_ref() } else { None };
            if let Some(copy_kernel) = compute {
                // Leave the copy engine available for expert fetches by the preceding graph.
                for copy in coalesced_uploads(resolved.copies()) {
                    unsafe {
                        copy_kernel.copy(
                            &resources.model,
                            copy.device_address,
                            frame.mapped_input + copy.host_offset,
                            copy.nbytes,
                        )?;
                    }
                }
            } else {
                resources.input_copies.submit(
                    frame.input.address(),
                    coalesced_uploads(resolved.copies()),
                    |dst, src, sizes| {
                        // SAFETY: Destinations are disjoint; CUDA consumes the descriptor slices on submission.
                        unsafe { resources.model.copy_batch(dst, src, sizes) }
                    },
                )?;
            }
            resources.model.record(&frame.started)?;
            if consumes_engram {
                if let Some(engram) = &resources.engram {
                    engram.enqueue(fence.0, graph.packed_tokens(), uploads, &frame.started, compute)?;
                }
            }
            if has_host_restore_runs {
                let overflow = resources.host_snapshots.as_ref().unwrap();
                resources.model.wait(overflow.restore_ready())?;
            }
            resources.model.launch(graph.handle)?;
            resources.model.record(&frame.produced)?;
            resources.copy.wait(&frame.produced)?;
            // Phase-1 split proposals write `proposal_confidence` and optional
            // `packed_grammar_drafts`, never `completion_records`; skipping the
            // completion download avoids reading stale prior-frame rows.
            // SAFETY: The manifest bounds all completion/sidecar rows; index selects one
            // row in each retained double-buffered allocation, while `packed_grammar_drafts`
            // is single-buffered and guarded by non-pipelined split proposal execution.
            // The copy stream waits for the model event, and pinned destinations are not
            // read or reused before `transferred` completes. Shutdown drains both streams
            // before releasing any owner.
            // Coalesce all linear DtoH telemetry readbacks into one `cuMemcpyBatchAsync_v2`
            // submission on the copy stream.
            unsafe {
                let mut downloads = ReadbackCopyBatch::new();
                let mut submit_downloads = |dst: &[u64], src: &[u64], sizes: &[usize]| {
                    resources.copy.copy_batch(dst, src, sizes)
                };
                if !is_split_proposal {
                    let address = self.manifest.buffer("completion_records")?.address
                        + index * self.manifest.completion_bytes();
                    downloads.push_readback(
                        &frame.output,
                        address,
                        self.manifest.completion_bytes(),
                        &mut submit_downloads,
                    )?;
                }
                if prompt_rows != 0 {
                    let b = self.manifest.buffer("prompt_logprobs")?;
                    downloads.push_readback(
                        frame.prompt_logprobs.as_ref().unwrap(),
                        b.address + index * b.nbytes / 2,
                        prompt_rows * super::PROMPT_FIELDS * 4,
                        &mut submit_downloads,
                    )?;
                }
                if graph.confidence_width > 0 {
                    let confidence = self.manifest.buffer("proposal_confidence")?;
                    downloads.push_readback(
                        frame.confidence.as_ref().unwrap(),
                        confidence.address + index * confidence.nbytes / 2,
                        confidence.nbytes / 2,
                        &mut submit_downloads,
                    )?;
                }
                if reads_speculative_survival(&self.manifest, graph) {
                    if let Some(readback) = &frame.survival {
                        let buffer = self.manifest.buffer("completion_speculative_survival")?;
                        downloads.push_readback(
                            readback,
                            buffer.address + index * buffer.nbytes / 2,
                            buffer.nbytes / 2,
                            &mut submit_downloads,
                        )?;
                    }
                }
                if is_split_proposal && read_grammar_drafts {
                    if let Some(readback) = &frame.packed_grammar_drafts {
                        let buffer = self.manifest.buffer("packed_grammar_drafts")?;
                        downloads.push_readback(
                            readback,
                            buffer.address,
                            buffer.nbytes,
                            &mut submit_downloads,
                        )?;
                    }
                }
                if consumes_engram {
                    if let Some(readback) = &frame.readiness {
                        let buffer = self.manifest.buffer("readiness_timestamps")?;
                        downloads.push_readback(
                            readback,
                            buffer.address + index * buffer.nbytes / 2,
                            buffer.nbytes / 2,
                            &mut submit_downloads,
                        )?;
                    }
                }
                downloads.flush(&mut submit_downloads)?;
                if !logprobs.is_empty() {
                    let b = self.manifest.buffer("completion_logprobs")?;
                    frame.logprobs.as_ref().unwrap().enqueue_pitched_copy(
                        &resources.copy, b.address + index * b.nbytes / 2,
                        b.shape[3] * 4, (2 + 2 * logprob_width) * 4,
                        self.manifest.request_capacity() * self.manifest.completion_token_capacity,
                    )?;
                }
            }
            if host_xfer_dir == Some(super::host_snapshot_overflow::HostTransferDirection::DeviceToHost) {
                let overflow = resources.host_snapshots.as_ref().unwrap();
                for &run in overflow.prepared_runs() {
                    let (chunk, host_offset, nbytes) = overflow.host_run_location(run);
                    // SAFETY: `resources.copy` waited on `frame.produced`, recorded strictly
                    // after `cuGraphLaunch(Snapshot)` on `resources.model`; `frame.transferred`
                    // is recorded strictly after every coalesced `download_at` so callers only
                    // publish checkpoints once pinned host DRAM holds all completed rows.
                    unsafe {
                        resources.copy.download_at(
                            chunk,
                            host_offset,
                            overflow.device_row_address(run.gpu_state_row),
                            nbytes,
                        )?;
                    }
                }
            }
            resources.copy.record(&frame.transferred)?;
            if let Some(wake) = resources.park_mode.wake() {
                // SAFETY: Resources retain the mapped word until close drains both streams.
                unsafe { resources.copy.write_value(wake.device, fence.0 as u32) }?;
            }
            Ok(())
        };
        if let Err(error) = operation() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        Ok(Some(fence))
    }

    pub fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        if let Some(error) = &self.poison {
            return Err(ExecutionError::Poisoned(Failure::caused_by(
                format!("executor failed: {error}"),
                error.clone(),
            ))
            .into());
        }
        let resources = self
            .resources
            .as_mut()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        let frame = resources
            .frames
            .iter_mut()
            .filter(|frame| frame.pending.is_some())
            .min_by_key(|frame| frame.pending.as_ref().unwrap().fence);
        let Some(frame) = frame else {
            return Ok(None);
        };
        match frame.transferred.completed() {
            Ok(false) => return Ok(None),
            Err(error) => {
                self.poison = Some(error.clone());
                return Err(error);
            }
            Ok(true) => {}
        }
        if let Some(health) = &self.manifest.collectives {
            if let Err(error) = (health.0)() {
                self.poison = Some(error.clone());
                return Err(error);
            }
        }
        if let Err(error) = self.manifest.check_async_transfers() {
            self.poison = Some(error.clone());
            return Err(error);
        }
        let pending = frame.pending.take().unwrap();
        let completed_graph = &self.manifest.graphs[pending.graph_index];
        let is_split_proposal = self.manifest.is_split_proposal(completed_graph);
        let consumes_engram = self.manifest.graph_consumes_engram(completed_graph);
        if consumes_engram {
            if let Some(engram) = &resources.engram {
                if let Err(error) = engram.finish(pending.fence.0) {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
            }
        }
        self.completed = pending.fence;
        // SAFETY: The transfer event covers this frame's records. Its slot cannot
        // be submitted again until poll returns the decoded completion.
        let records = match decode_frame_records(
            is_split_proposal,
            unsafe { frame.output.bytes() },
            pending.fence,
            self.manifest.request_capacity(),
            self.manifest.completion_fields(),
            self.manifest.completion_token_capacity,
        ) {
            Ok(records) => records,
            Err(error) => {
                self.poison = Some(error.clone());
                return Err(error);
            }
        };
        let logprobs = if !pending.logprobs.is_empty() {
            // SAFETY: This frame's transfer event covers its sidecar; the source
            // and pinned destination remain owned until decoding completes.
            let readback = frame.logprobs.as_ref().unwrap();
            let fields = match readback {
                Readback::MappedHost { .. } => self.manifest.buffer("completion_logprobs")?.shape[3],
                Readback::DeviceCopy(_) => 2 + 2 * pending.logprob_width,
            };
            let bytes = unsafe { readback.bytes() };
            let nbytes = records.len() * self.manifest.completion_token_capacity * fields * size_of::<f32>();
            match decode_logprobs(
                &bytes[..nbytes],
                &records,
                self.manifest.max_top_logprobs()?,
                fields,
                pending.logprobs,
                &pending.logprob_token_ids,
            ) {
                Ok(values) => Some(values),
                Err(error) => {
                    self.poison = Some(error.clone());
                    return Err(error);
                }
            }
        } else {
            None
        };
        let prompt_logprobs = if pending.prompt_rows != 0 && !records.iter().any(|r| r.status == 3) {
            // SAFETY: The transfer event covers this frame; decoding precedes its release.
            let bytes = unsafe { frame.prompt_logprobs.as_ref().unwrap().bytes() };
            match decode_prompt_logprobs(bytes, pending.prompt_rows) {
                Ok(values) => Some(values),
                Err(error) => { self.poison = Some(error.clone()); return Err(error); }
            }
        } else { None };
        let elapsed_ns = match frame.produced.elapsed_ns(&frame.started) {
            Ok(value) => value,
            Err(error) => {
                self.poison = Some(error.clone());
                return Err(error);
            }
        };
        #[cfg(target_os = "linux")]
        if let Some(slot) = self.graph_duration_ns.get_mut(pending.graph_index) {
            self.last_completion_at = Some(Instant::now());
            if let Some(elapsed_ns) = elapsed_ns {
                *slot = update_duration_estimate(*slot, elapsed_ns);
            }
        }
        let readiness = if consumes_engram {
            frame.readiness.as_ref().map(|readback| {
                // SAFETY: The frame's transfer event completed before decoding its retained readback.
                ReadinessIntervals::decode(unsafe { readback.bytes() })
            }).transpose()
        } else { Ok(None) };
        let readiness = match readiness {
            Ok(value)
                if value
                    .is_none_or(|sample| elapsed_ns.is_none_or(|ns| sample.wait_ns() <= ns)) =>
            {
                value
            }
            value => {
                let error = value.err().unwrap_or_else(|| Error::execution(ExecutionError::Completion,
                    "readiness delay exceeds its enclosing CUDA interval"));
                self.poison = Some(error.clone());
                return Err(error);
            }
        };
        let speculative_survival = if reads_speculative_survival(&self.manifest, &self.manifest.graphs[pending.graph_index]) {
            frame.survival.as_ref().map(|readback| {
                let mut rows = vec![vec![-1.0; self.manifest.completion_token_capacity - 1]; self.manifest.request_capacity()];
                // SAFETY: The completion transfer protects this frame's retained feedback bytes.
                for (row, bytes) in rows.iter_mut().zip(unsafe { readback.bytes() }.chunks_exact((self.manifest.completion_token_capacity - 1) * 4)) {
                    for (value, bytes) in row.iter_mut().zip(bytes.chunks_exact(4)) {
                        *value = f32::from_ne_bytes(bytes.try_into().unwrap());
                    }
                }
                rows
            })
        } else { None };
        if let Some(rows) = &speculative_survival {
            if let Err(error) = validate_speculative_survival(rows, &records) {
                self.poison = Some(error.clone());
                return Err(error);
            }
        }
        let packed_grammar_drafts = if is_split_proposal && pending.read_grammar_drafts {
            if let Some(readback) = &frame.packed_grammar_drafts {
                let Some(layout) = self.manifest.packed_grammar_layout() else {
                    let error = Error::execution(
                        ExecutionError::Manifest,
                        "packed_grammar_drafts buffer lacks a validated layout",
                    );
                    self.poison = Some(error.clone());
                    return Err(error);
                };
                let graph = &self.manifest.graphs[pending.graph_index];
                let row_bytes = layout.draft_depth * size_of::<i32>();
                let rows = graph.batch_capacity.min(layout.batch_capacity);
                let mut drafts = vec![vec![-1i32; layout.draft_depth]; rows];
                // SAFETY: The transfer event follows the producing split proposal graph;
                // split proposals execute non-pipelined so no later launch overwrites this buffer.
                for (row, src) in drafts
                    .iter_mut()
                    .zip(unsafe { readback.bytes() }.chunks_exact(row_bytes))
                {
                    for (dst, bytes) in row.iter_mut().zip(src.chunks_exact(4)) {
                        *dst = i32::from_ne_bytes(bytes.try_into().unwrap());
                    }
                }
                Some(drafts)
            } else {
                None
            }
        } else {
            None
        };
        Ok(Some(FrameCompletion {
            fence: pending.fence,
            graph_index: pending.graph_index,
            timing: ExecutionTiming {
                readiness,
                gpu_ns: [
                    elapsed_ns,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ],
                wall_ns: pending
                    .dispatched
                    .elapsed()
                    .as_nanos()
                    .min(u64::MAX as u128) as u64,
                queued: pending.queued,
            },
            records,
            logprobs,
            prompt_logprobs,
            speculative_survival,
            packed_grammar_drafts,
            proposal_confidence: if self.manifest.graphs[pending.graph_index].confidence_width > 0
            {
                let mut confidence = vec![vec![0.0; self.manifest.completion_token_capacity - 1]; self.manifest.request_capacity()];
                let graph = &self.manifest.graphs[pending.graph_index];
                for (row, bytes) in confidence
                    .iter_mut()
                    .take(graph.batch_capacity)
                    // SAFETY: The transfer event follows the producing graph;
                    // this frame remains reserved while its sidecar is decoded.
                    .zip(unsafe { frame.confidence.as_ref().unwrap().bytes() }
                        .chunks_exact(4 * self.manifest.buffer("proposal_confidence")?.shape[2]))
                {
                    for (value, bytes) in row.iter_mut().take(graph.confidence_width).zip(bytes.chunks_exact(4)) {
                        *value = f32::from_ne_bytes(bytes.try_into().unwrap());
                    }
                }
                Some(confidence)
            } else {
                None
            },
        }))
    }

    /// Synchronize model and copy streams (and any Engram queue) while no frames are in flight.
    pub(crate) fn synchronize_idle(&self) -> Result<()> {
        if self.outstanding() != 0 {
            return Err(Error::execution(
                ExecutionError::State,
                "cannot synchronize streams while execution frames are outstanding",
            ));
        }
        let resources = self
            .resources
            .as_ref()
            .ok_or_else(|| Error::execution(ExecutionError::Closed, "executor is closed"))?;
        resources.model.synchronize().map_err(Error::drain)?;
        resources.copy.synchronize().map_err(Error::drain)?;
        if let Some(engram) = &resources.engram {
            engram.drain().map_err(Error::drain)?;
        }
        Ok(())
    }

    pub fn close(&mut self) -> Shutdown {
        if let Some(shutdown) = &self.shutdown {
            return shutdown.clone();
        }
        let resources = self.resources.take().unwrap();
        if let Some(engram) = &resources.engram {
            engram.cancel();
        }
        let compute = resources.model.synchronize().map_err(Error::drain);
        let copy = resources.copy.synchronize().map_err(Error::drain);
        let engram = resources
            .engram
            .as_ref()
            .map_or(Ok(()), |e| e.drain())
            .map_err(Error::drain);
        let worker = self
            .manifest
            .persistent_workers
            .first()
            .and_then(|worker| worker.control.as_ref())
            .map_or(Ok(()), |control| control.stop())
            .map_err(Error::drain);
        let drained = compute.is_ok() && copy.is_ok() && engram.is_ok() && worker.is_ok();
        let error = compute
            .err()
            .or(copy.err())
            .or(engram.err())
            .or(worker.err())
            .or(self.poison.take());
        if drained {
            drop(resources);
        } else {
            std::mem::forget(resources);
        }
        let shutdown = Shutdown { drained, error };
        self.shutdown = Some(shutdown.clone());
        shutdown
    }
}

impl Drop for GraphExecutor {
    fn drop(&mut self) {
        self.close();
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ResolvedUpload {
    pub(super) host_offset: usize,
    pub(super) device_address: usize,
    pub(super) nbytes: usize,
}

fn coalesced_uploads(copies: impl Iterator<Item = ResolvedUpload>) -> impl Iterator<Item = ResolvedUpload> {
    let mut copies = copies.filter(|copy| copy.nbytes != 0).peekable();
    std::iter::from_fn(move || {
        let mut run = copies.next()?;
        while let Some(next) = copies.next_if(|next| {
            run.host_offset.checked_add(run.nbytes) == Some(next.host_offset)
                && run.device_address.checked_add(run.nbytes) == Some(next.device_address)
        }) {
            run.nbytes += next.nbytes;
        }
        Some(run)
    })
}

#[test]
fn queued_uploads_merge_only_contiguous_source_and_destination_ranges() {
    let span = |host_offset, device_address, nbytes| ResolvedUpload { host_offset, device_address, nbytes };
    let copies = [span(0, 64, 4), span(4, 68, 0), span(4, 68, 8), span(12, 100, 4),
                  span(24, 104, 4), span(28, 108, 2)];
    assert_eq!(coalesced_uploads(copies.into_iter()).collect::<Vec<_>>(),
               [span(0, 64, 12), span(12, 100, 4), span(24, 104, 6)]);
}

/// Borrowed descriptors are consumed synchronously; CUDA retains only frame bytes.
pub(super) struct ResolvedUploads<'uploads, 'bytes, 'storage> {
    uploads: &'uploads [Upload<'bytes>],
    bindings: &'storage [ResolvedUpload],
    frame_index: ResolvedUpload,
    submission_sequence: ResolvedUpload,
    pub(super) logprobs: LaneMask,
    logprob_width: usize,
    pub(super) logprob_token_ids: Vec<Vec<u32>>,
}

impl ResolvedUploads<'_, '_, '_> {
    pub(super) fn stage(&self, frame: &mut [u8], index: i32, sequence: i64) {
        for (upload, binding) in self.uploads.iter().zip(self.bindings) {
            frame[binding.host_offset..binding.host_offset + binding.nbytes]
                .copy_from_slice(upload.bytes);
        }
        for (binding, bytes) in [
            (self.frame_index, index.to_le_bytes().as_slice()),
            (self.submission_sequence, sequence.to_le_bytes().as_slice()),
        ] {
            frame[binding.host_offset..binding.host_offset + binding.nbytes].copy_from_slice(bytes);
        }
    }

    pub(super) fn copies(&self) -> impl Iterator<Item = ResolvedUpload> + '_ {
        self.bindings
            .iter()
            .copied()
            .chain([self.frame_index, self.submission_sequence])
    }
}

/// Fast-path upload validation using pre-indexed manifest graph bindings and an O(1)
/// disjoint-binding bitset when each buffer is uploaded at most once per step.
fn validate_uploads_indexed<'uploads, 'bytes, 'storage>(
    manifest: &ExecutionManifest,
    indices: &[GraphUploadIndex],
    graph_index: usize,
    uploads: &'uploads [Upload<'bytes>],
    storage: &'storage mut Vec<ResolvedUpload>,
) -> Result<ResolvedUploads<'uploads, 'bytes, 'storage>> {
    let index = indices
        .get(graph_index)
        .ok_or_else(|| Error::execution(ExecutionError::Upload, "graph index out of range"))?;
    validate_uploads_with_index(manifest, index, uploads, storage)
}

fn validate_uploads_with_index<'uploads, 'bytes, 'storage>(
    manifest: &ExecutionManifest,
    index: &GraphUploadIndex,
    uploads: &'uploads [Upload<'bytes>],
    storage: &'storage mut Vec<ResolvedUpload>,
) -> Result<ResolvedUploads<'uploads, 'bytes, 'storage>> {
    storage.clear();
    if index.is_scored_prefill {
        let bytes = uploads
            .iter()
            .filter(|upload| upload.buffer == "prompt_target_tokens")
            .map(|upload| upload.offset.saturating_add(upload.bytes.len()))
            .max()
            .unwrap_or(0);
        if bytes == 0 || bytes % 4 != 0 || bytes / 4 > index.token_capacity {
            return Err("scored prefill requires one target per live prompt row".into());
        }
    }
    if uploads.len() > manifest.input_frame_bytes {
        return Err(Error::execution(
            ExecutionError::Upload,
            "upload count exceeds the nonempty input-fragment bound",
        ));
    }
    let frame_index = index.frame_index.ok_or_else(|| {
        Error::execution(
            ExecutionError::Upload,
            "graph lacks a reserved input binding",
        )
    })?;
    let submission_sequence = index.submission_sequence.ok_or_else(|| {
        Error::execution(
            ExecutionError::Upload,
            "graph lacks a reserved input binding",
        )
    })?;
    let mut seen_mask = 0u64;
    for upload in uploads {
        if upload.buffer == "frame_index" || upload.buffer == "submission_sequence" {
            return Err(Error::execution(
                ExecutionError::Upload,
                "reserved executor inputs cannot be overridden",
            ));
        }
        let binding = index.bindings.get(upload.buffer).ok_or_else(|| {
            Error::execution(ExecutionError::Upload, "upload is not bound by this graph")
        })?;
        if upload.bytes.is_empty()
            || upload.offset % binding.dtype_size != 0
            || upload.bytes.len() % binding.dtype_size != 0
            || upload
                .offset
                .checked_add(upload.bytes.len())
                .is_none_or(|end| end > binding.binding_nbytes)
        {
            return Err(Error::execution(
                ExecutionError::Upload,
                format!("unaligned or out-of-range upload: {}", upload.buffer),
            ));
        }
        let resolved = ResolvedUpload {
            host_offset: binding.host_offset + upload.offset,
            device_address: binding.device_address + upload.offset,
            nbytes: upload.bytes.len(),
        };
        // Manifest validation guarantees distinct bindings occupy disjoint host spans; only
        // scan prior resolved uploads for overlap when the same binding appears more than once
        // or its index exceeds the 64-bit fast-path bitset.
        let need_overlap_scan = if binding.index < 64 {
            let bit = 1u64 << binding.index;
            let already = (seen_mask & bit) != 0;
            seen_mask |= bit;
            already
        } else {
            true
        };
        if need_overlap_scan
            && storage.iter().any(|prior| {
                prior.host_offset < resolved.host_offset + resolved.nbytes
                    && resolved.host_offset < prior.host_offset + prior.nbytes
            })
        {
            return Err(Error::execution(
                ExecutionError::Upload,
                "uploads overlap within one input buffer",
            ));
        }
        storage.push(resolved);
    }
    let mut logprobs = LaneMask::EMPTY;
    if index.samples_output {
        for upload in uploads.iter().filter(|u| u.buffer == "logprob_requested") {
            for (i, bytes) in upload.bytes.chunks_exact(size_of::<i32>()).enumerate() {
                if i32::from_ne_bytes(bytes.try_into().unwrap()) != 0 {
                    logprobs.insert(upload.offset / size_of::<i32>() + i);
                }
            }
        }
    }
    let mut logprob_width = if !logprobs.is_empty() {
        if index.default_logprob_width > 0 {
            index.default_logprob_width
        } else {
            (manifest.buffer("completion_logprobs")?.shape[3] / 2 - 1).min(super::MAX_TOP_LOGPROBS)
        }
    } else {
        0
    };
    let mut logprob_token_ids = Vec::new();
    if index.samples_output && manifest.logprob_token_id_capacity() != 0 {
        let capacity = manifest.request_capacity();
        if !uploads.iter().any(|u| {
            u.buffer == "logprob_requested" && u.offset == 0 && u.bytes.len() == capacity * 4
        }) {
            return Err(
                "sampling requires all generation logprob gates on every submission".into(),
            );
        }
        let counts = uploads
            .iter()
            .find(|u| {
                u.buffer == "logprob_token_id_counts"
                    && u.offset == 0
                    && u.bytes.len() == capacity * 4
            })
            .ok_or("sampling requires all logprob token ID counts on every submission")?;
        for (slot, count) in counts.bytes.chunks_exact(4).enumerate() {
            let count = i32::from_ne_bytes(count.try_into().unwrap());
            if !(0..=super::MAX_LOGPROB_TOKEN_IDS as i32).contains(&count)
                || (count != 0 && !logprobs.contains(slot))
            {
                return Err("invalid logprob token ID count or request gate".into());
            }
            if count == 0 {
                continue;
            }
            if logprob_token_ids.is_empty() {
                logprob_token_ids.resize_with(capacity, Vec::new);
            }
            let start = slot * super::MAX_LOGPROB_TOKEN_IDS * 4;
            let len = count as usize * 4;
            let ids = uploads
                .iter()
                .find_map(|u| {
                    if u.buffer != "logprob_token_ids" || u.offset > start {
                        return None;
                    }
                    let rel = start - u.offset;
                    u.bytes.get(rel..rel.checked_add(len)?)
                })
                .ok_or("missing requested logprob token ID prefix")?;
            for id in ids.chunks_exact(4) {
                let id = i32::from_ne_bytes(id.try_into().unwrap());
                if id < 0 || logprob_token_ids[slot].contains(&(id as u32)) {
                    return Err("invalid or duplicate requested logprob token ID".into());
                }
                logprob_token_ids[slot].push(id as u32);
            }
            logprob_width = logprob_width.max(count as usize);
        }
    }
    Ok(ResolvedUploads {
        uploads,
        bindings: storage,
        frame_index,
        submission_sequence,
        logprobs,
        logprob_width,
        logprob_token_ids,
    })
}

/// Resolve one command against an already validated, immutable manifest.
/// Omitted inputs and disjoint partial uploads preserve resident device ranges.
/// Storage grows only to the fragment-count high-water; valid nonempty disjoint
/// fragments are bounded by input_frame_bytes. The executor reserves four uploads
/// per binding for physical request lanes before accepting any submissions.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn validate_uploads<'uploads, 'bytes, 'storage>(
    manifest: &ExecutionManifest,
    graph_index: usize,
    uploads: &'uploads [Upload<'bytes>],
    storage: &'storage mut Vec<ResolvedUpload>,
) -> Result<ResolvedUploads<'uploads, 'bytes, 'storage>> {
    let graph = manifest
        .graphs
        .get(graph_index)
        .ok_or_else(|| Error::execution(ExecutionError::Upload, "graph index out of range"))?;
    let index = GraphUploadIndex::for_graph(
        manifest,
        graph,
        GraphUploadIndex::default_logprob_width(manifest),
    );
    validate_uploads_with_index(manifest, &index, uploads, storage)
}

pub(super) fn decode_records(
    bytes: &[u8],
    fence: Fence,
    capacity: usize,
    fields: usize,
) -> Result<CompletionRecords> {
    if !(1..=REQUEST_LANES).contains(&capacity)
        || fields <= COMPLETION_METADATA_FIELDS
        || capacity.checked_mul(fields).and_then(|n| n.checked_mul(8)) != Some(bytes.len())
    {
        return Err(Error::execution(
            ExecutionError::Completion,
            "completion extent mismatch",
        ));
    }
    let token_capacity = fields - COMPLETION_METADATA_FIELDS;
    let mut records = Vec::with_capacity(capacity);
    for row in bytes.chunks_exact(fields * 8) {
        let read_i64 = |idx: usize| -> i64 {
            let start = idx * 8;
            i64::from_le_bytes(row[start..start + 8].try_into().unwrap())
        };
        let status = read_i64(5);
        let reserved_vec = read_i64(14);
        let tokens = TokenSlots::from_le_bytes(
            &row[COMPLETION_METADATA_FIELDS * 8..],
            token_capacity,
        );
        let record = CompletionRecord {
            generation: read_i64(0),
            submission_sequence: read_i64(1),
            consumed_tokens: read_i64(2),
            generated_tokens: read_i64(3),
            token_id: read_i64(4),
            status,
            error_code: read_i64(6),
            reserved: read_i64(7),
            vector: Some(TokenVector {
                emitted_count: read_i64(8),
                offered_drafts: read_i64(9),
                accepted_drafts: read_i64(10),
                copy_offered_mask: read_i64(11),
                model_reserved: read_i64(12),
                draft_cache_consumed: read_i64(13),
                verification_width: read_i64(15),
                tokens,
            }),
        };
        if record.status != 0 && reserved_vec != 0 {
            return Err(Error::execution(
                ExecutionError::Completion,
                "reserved vector completion field must be zero",
            ));
        }
        record.validate_vector()?;
        if !(0..=3).contains(&record.status)
            || record.reserved != 0
            || (record.status != 0
                && (record.generation <= 0
                    || record.submission_sequence != fence.0 as i64
                    || record.consumed_tokens < 0
                    || record.generated_tokens < 0
                    || record.token_id < -1
                    || (record.status != 3 && record.error_code != 0)))
        {
            return Err(Error::execution(
                ExecutionError::Completion,
                "invalid or stale device completion record",
            ));
        }
        records.push(record);
    }
    Ok(CompletionRecords { records })
}

pub(super) fn decode_logprobs(
    bytes: &[u8],
    records: &[CompletionRecord],
    k: usize,
    fields: usize,
    requested: LaneMask,
    selections: &[Vec<u32>],
) -> Result<Vec<Vec<Option<TokenLogprobs>>>> {
    let token_capacity = records.first().and_then(|r| r.vector.as_ref()).map_or(DEFAULT_COMPLETION_TOKEN_CAPACITY, |v| v.tokens.len());
    if !(1..=super::MAX_TOP_LOGPROBS).contains(&k)
        || fields < 2 + 2 * k
        || fields > super::LOGPROB_FIELDS
        || fields % 2 != 0
        || bytes.len() != records.len() * token_capacity * fields * size_of::<i32>()
    {
        return Err(Error::execution(
            ExecutionError::Completion,
            "generation logprob frame extent mismatch",
        ));
    }
    let mut result: Vec<Vec<Option<TokenLogprobs>>> = (0..records.len())
        .map(|_| vec![None; token_capacity])
        .collect();
    for (slot, record) in records
        .iter()
        .enumerate()
        .filter(|(slot, r)| matches!(r.status, 1 | 2) && requested.contains(*slot))
    {
        let count = record
            .vector.as_ref()
            .map_or(usize::from(record.token_id >= 0), |v| {
                v.emitted_count as usize
            });
        if count > token_capacity {
            return Err("generation logprob emitted count exceeds the frame".into());
        }
        for position in 0..count {
            let start = (slot * token_capacity + position) * fields * size_of::<i32>();
            let int = |at: usize| {
                let offset = start + at * size_of::<i32>();
                i32::from_ne_bytes(bytes[offset..offset + size_of::<i32>()].try_into().unwrap())
            };
            let float = |at| f32::from_bits(int(at) as u32);
            let expected = record
                .vector.as_ref()
                .map_or(record.token_id, |v| v.tokens[position]);
            if int(0) < 0 || i64::from(int(0)) != expected || float(1).is_nan() {
                return Err("generated token is missing its raw logprob record".into());
            }
            let ids = selections.get(slot).map_or(&[][..], Vec::as_slice);
            let count = if ids.is_empty() { k } else { ids.len() };
            if count > super::MAX_LOGPROB_TOKEN_IDS || 2 + 2 * count > fields {
                return Err("generation logprob selection exceeds the copied width".into());
            }
            let mut value = TokenLogprobs {
                token: int(0) as u32,
                logprob: float(1),
                top: Vec::with_capacity(count + usize::from(!ids.is_empty())),
            };
            for i in 0..count {
                let id = int(super::LOGPROB_PAIR_FIELDS * (1 + i));
                if id < 0 && ids.is_empty() {
                    break;
                }
                if id < 0 || (!ids.is_empty() && id as u32 != ids[i]) {
                    return Err(
                        "generation logprob ID does not match the requested selection".into(),
                    );
                }
                let lp = float(super::LOGPROB_PAIR_FIELDS * (1 + i) + 1);
                if lp.is_nan() {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "invalid generation logprob alternative",
                    ));
                }
                if ids.is_empty() && i > 0 {
                    let (previous, p) = value.top[i - 1];
                    if lp > p || (lp == p && id as u32 <= previous) {
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            "generation logprob alternatives are not ordered",
                        ));
                    }
                }
                value.top.push((id as u32, lp));
            }
            if !ids.is_empty() && !ids.contains(&value.token) {
                value.top.push((value.token, value.logprob));
            }
            result[slot][position] = Some(value);
        }
    }
    Ok(result)
}

pub(super) fn decode_prompt_logprobs(bytes: &[u8], rows: usize) -> Result<Vec<Option<PromptLogprobs>>> {
    let fields = super::PROMPT_FIELDS;
    if bytes.len() < rows * fields * 4 {
        return Err("prompt logprob frame extent mismatch".into());
    }
    bytes[..rows * fields * 4].chunks_exact(fields * 4).map(|row| {
        let int = |i: usize| i32::from_ne_bytes(row[i * 4..(i + 1) * 4].try_into().unwrap());
        let float = |i: usize| f32::from_bits(int(i) as u32);
        if int(0) == -1 {
            if int(2) != 0 || !float(1).is_nan() {
                return Err("invalid prompt logprob guard".into());
            }
            return Ok(None);
        }
        if int(0) < 0 || int(2) <= 0 || float(1).is_nan() || float(1) > 0. {
            return Err("invalid prompt logprob result".into());
        }
        let mut value = TokenLogprobs {
            token: int(0) as u32, logprob: float(1),
            top: Vec::with_capacity(super::MAX_TOP_LOGPROBS),
        };
        for i in 0..super::MAX_TOP_LOGPROBS {
            let token = int(3 + 2 * i);
            if token == -1 {
                break;
            }
            let lp = float(4 + 2 * i);
            if token < 0 || lp.is_nan() || lp > 0. {
                return Err("invalid prompt alternative".into());
            }
            if i > 0 {
                let (previous, previous_lp) = value.top[i - 1];
                if lp > previous_lp || (lp == previous_lp && token as u32 <= previous) {
                    return Err("prompt alternatives are not ordered".into());
                }
            }
            value.top.push((token as u32, lp));
        }
        Ok(Some(PromptLogprobs { value, rank: int(2) as u32 }))
    }).collect()
}

#[cfg(test)]
mod input_copy_tests {
    use super::*;

    #[test]
    fn input_batches_preserve_every_partial_range_across_both_driver_limits() {
        let host = 0x10000;
        let mut copies = vec![ResolvedUpload {
            host_offset: 128, device_address: 0x20000000, nbytes: BATCH_BYTES + 16,
        }];
        copies.extend((0..BATCH_ENTRIES + 3).map(|i| ResolvedUpload {
            host_offset: BATCH_BYTES + 1024 + i * 8,
            device_address: 0x40000000 + i * 16,
            nbytes: 8,
        }));
        let mut batches = InputCopyBatches::new(4);
        let mut recorded = Vec::new();
        batches.submit(host, copies.iter().copied(), |dst, src, sizes| {
            assert!(sizes.len() <= BATCH_ENTRIES);
            assert!(sizes.iter().sum::<usize>() <= BATCH_BYTES);
            assert!(sizes.iter().all(|&size| size > 0));
            recorded.extend(dst.iter().zip(src).zip(sizes).map(|((&d, &s), &n)| (d, s, n)));
            Ok(())
        }).unwrap();
        let mut actual = recorded.into_iter();
        for copy in copies {
            let mut offset = 0;
            while offset < copy.nbytes {
                let (dst, src, nbytes) = actual.next().unwrap();
                assert_eq!(dst, (copy.device_address + offset) as u64);
                assert_eq!(src, (host + copy.host_offset + offset) as u64);
                assert!(nbytes <= copy.nbytes - offset);
                offset += nbytes;
            }
        }
        assert!(actual.next().is_none());
        assert!(batches.sizes.is_empty());
    }

    #[test]
    fn failed_batch_stops_submission_and_does_not_retain_descriptors_for_reuse() {
        let mut batches = InputCopyBatches::new(4);
        let copy = ResolvedUpload { host_offset: 16, device_address: 4096, nbytes: BATCH_BYTES + 8 };
        let mut calls = 0;
        assert!(batches.submit(8192, std::iter::once(copy), |_, _, _| {
            calls += 1;
            Err("copy failed".into())
        }).is_err());
        assert_eq!(calls, 1);
        batches.submit(8192, std::iter::once(ResolvedUpload { nbytes: 8, ..copy }), |dst, src, sizes| {
            assert_eq!(dst, &[4096]);
            assert_eq!(src, &[8208]);
            assert_eq!(sizes, &[8]);
            Ok(())
        }).unwrap();
        batches.submit(8192, std::iter::empty(), |_, _, _| panic!("empty input must not enqueue")).unwrap();
    }

    #[test]
    fn readback_copy_batch_coalesces_steady_telemetry_and_splits_oversized_copies() {
        let collect_calls = |ops: &[(u64, u64, usize)]| -> Vec<Vec<(u64, u64, usize)>> {
            let mut batch = ReadbackCopyBatch::new();
            let mut calls: Vec<Vec<(u64, u64, usize)>> = Vec::new();
            let mut record = |dst: &[u64], src: &[u64], sizes: &[usize]| -> Result<()> {
                assert!(!sizes.is_empty());
                assert!(sizes.iter().all(|&s| s > 0));
                assert!(sizes.iter().sum::<usize>() <= BATCH_BYTES);
                calls.push(
                    dst.iter()
                        .zip(src)
                        .zip(sizes)
                        .map(|((&d, &s), &n)| (d, s, n))
                        .collect(),
                );
                Ok(())
            };
            for &(d, s, n) in ops {
                batch.push_and_flush(d, s, n, &mut record).unwrap();
            }
            batch.flush(&mut record).unwrap();
            // Flushing an already-empty batch must be a no-op.
            batch.flush(&mut record).unwrap();
            calls
        };

        // Steady-state decode telemetry readbacks coalesce into one batch call.
        let steady = collect_calls(&[
            (0x1000, 0xA000, 2816),
            (0x2000, 0xB000, 0), // zero-byte skipped
            (0x3000, 0xC000, 320),
            (0x4000, 0xD000, 48),
        ]);
        assert_eq!(steady.len(), 1);
        assert_eq!(
            steady[0],
            vec![
                (0x1000, 0xA000, 2816),
                (0x3000, 0xC000, 320),
                (0x4000, 0xD000, 48),
            ]
        );

        // Oversized readback (> BATCH_BYTES) splits cleanly across driver limits preserving all ranges.
        let big = BATCH_BYTES + 1024;
        let split = collect_calls(&[
            (0x1000, 0xA000, 2816),
            (0x10_0000, 0x20_0000, big),
        ]);
        assert_eq!(split.len(), 2);
        let flattened: Vec<(u64, u64, usize)> = split.into_iter().flatten().collect();
        assert_eq!(flattened[0], (0x1000, 0xA000, 2816));
        let mut cursor = 0usize;
        for &(d, s, n) in &flattened[1..] {
            assert_eq!(d, 0x10_0000 + cursor as u64);
            assert_eq!(s, 0x20_0000 + cursor as u64);
            cursor += n;
        }
        assert_eq!(cursor, big);
    }
}

#[cfg(all(test, feature = "runtime-core"))]
mod confidence_tests {
    use super::*;
    use crate::runtime_core::driver::{CopyEndpoint, CopyParams, Driver};

    #[test]
    #[ignore = "requires a CUDA device selected through CUDA_VISIBLE_DEVICES"]
    fn mapped_and_device_confidence_survive_repeated_graph_replay() {
        const BYTES: usize = 160;
        let driver = Driver::load().unwrap();
        let mut context = std::ptr::null_mut();
        let (mut source, mut device_output) = (0, 0);
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            driver
                .check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, 0, device),
                )
                .unwrap();
            driver
                .check("cuMemAlloc_v2", (driver.allocate)(&mut source, BYTES))
                .unwrap();
            driver
                .check(
                    "cuMemAlloc_v2",
                    (driver.allocate)(&mut device_output, BYTES),
                )
                .unwrap();
        }
        {
            let model = Stream::open(context as usize, 0).unwrap();
            let copy = Stream::open(context as usize, 0).unwrap();
            let mapped = model.mapped_host_buffer(BYTES).unwrap();
            let mapped_address = model.mapped_address(&mapped).unwrap();
            let mut input = model.host_buffer(BYTES).unwrap();
            for address in [mapped_address, device_output as usize] {
                let confidence = Readback::new(&model, address, BYTES).unwrap();
                assert_eq!(
                    matches!(confidence, Readback::MappedHost { .. }),
                    address == mapped_address
                );
                let mut graph = std::ptr::null_mut();
                let mut executable = std::ptr::null_mut();
                unsafe {
                    driver
                        .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                        .unwrap();
                    let endpoint = |address| CopyEndpoint {
                        memory_type: 2,
                        device: address,
                        pitch: BYTES,
                        height: 1,
                        ..CopyEndpoint::default()
                    };
                    let params = CopyParams {
                        source: endpoint(source),
                        destination: endpoint(address as u64),
                        width: BYTES,
                        height: 1,
                        depth: 1,
                    };
                    let mut node = std::ptr::null_mut();
                    driver
                        .check(
                            "cuGraphAddMemcpyNode",
                            (driver.graph_copy)(
                                &mut node,
                                graph,
                                std::ptr::null(),
                                0,
                                &params,
                                context,
                            ),
                        )
                        .unwrap();
                    driver
                        .check(
                            "cuGraphInstantiateWithFlags",
                            (driver.graph_instantiate)(&mut executable, graph, 0),
                        )
                        .unwrap();
                }
                let produced = model.event().unwrap();
                let transferred = copy.event().unwrap();
                for generation in 1..=16 {
                    let values: Vec<u8> = (0..BYTES / 4)
                        .flat_map(|i| ((generation * 100 + i) as f32).to_ne_bytes())
                        .collect();
                    input.bytes_mut().copy_from_slice(&values);
                    unsafe {
                        model.upload(source as usize, &input, 0, BYTES).unwrap();
                    }
                    model.launch(executable as usize).unwrap();
                    model.record(&produced).unwrap();
                    copy.wait(&produced).unwrap();
                    unsafe {
                        let mut downloads = ReadbackCopyBatch::new();
                        let mut submit_downloads = |dst: &[u64], src: &[u64], sizes: &[usize]| {
                            copy.copy_batch(dst, src, sizes)
                        };
                        downloads
                            .push_readback(&confidence, address, BYTES, &mut submit_downloads)
                            .unwrap();
                        downloads.flush(&mut submit_downloads).unwrap();
                    }
                    copy.record(&transferred).unwrap();
                    while !transferred.completed().unwrap() {
                        std::thread::yield_now();
                    }
                    // The transfer fence covers the mapped graph output as well
                    // as the copied device output before either is read or reused.
                    assert_eq!(unsafe { confidence.bytes() }, values);
                }
                copy.synchronize().unwrap();
                model.synchronize().unwrap();
                unsafe {
                    driver
                        .check(
                            "cuGraphExecDestroy",
                            (driver.executable_destroy)(executable),
                        )
                        .unwrap();
                    driver
                        .check("cuGraphDestroy", (driver.graph_destroy)(graph))
                        .unwrap();
                }
            }
        }
        unsafe {
            driver.check("cuMemFree_v2", (driver.free)(source)).unwrap();
            driver
                .check("cuMemFree_v2", (driver.free)(device_output))
                .unwrap();
            driver
                .check("cuCtxDestroy_v2", (driver.context_destroy)(context))
                .unwrap();
        }
    }

    #[test]
    fn duration_estimate_adapts_faster_downward_than_upward() {
        assert_eq!(update_duration_estimate(0, 0), 0);
        assert_eq!(update_duration_estimate(0, 10_000), 10_000);
        assert_eq!(update_duration_estimate(10_000, 0), 10_000);
        // Shorter observation moves halfway down immediately.
        assert_eq!(update_duration_estimate(10_000, 6_000), 8_000);
        // Longer observation moves one quarter upward.
        assert_eq!(update_duration_estimate(10_000, 14_000), 11_000);
    }

    #[test]
    fn predictive_park_cruises_lands_and_bounds_overshoot_on_integrated_socs() {
        // Unmeasured integrated SoC frame sleeps in bounded steps rather than burning shared power.
        assert_eq!(
            decide_park(0, 0),
            ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US))
        );
        // Sub-landing frame enters the low-latency landing wait immediately.
        assert_eq!(decide_park(0, 500), ParkAction::Land);
        // 120 ms frame sleeps in 500 us chunks until 600 us before predicted completion, then lands.
        assert_eq!(
            decide_park(0, 120_000),
            ParkAction::Sleep(std::time::Duration::from_micros(PARK_MAX_SLEEP_US))
        );
        assert_eq!(
            decide_park(119_250, 120_000),
            ParkAction::Sleep(std::time::Duration::from_micros(150))
        );
        assert_eq!(decide_park(119_350, 120_000), ParkAction::Land);
        assert_eq!(decide_park(120_500, 120_000), ParkAction::Land);
        // Overshoot past expected + PARK_OVERSHOOT_CAP_US falls back to bounded sleep.
        assert_eq!(
            decide_park(121_001, 120_000),
            ParkAction::Sleep(std::time::Duration::from_micros(PARK_FALLBACK_SLEEP_US))
        );
    }

    #[test]
    fn validate_uploads_indexed_matches_unindexed_and_detects_overlaps() {
        use crate::execution::{
            BufferDescriptor, Dtype, GraphDescriptor, InputBinding, SamplingMode,
        };
        let manifest = ExecutionManifest {
            abi_version: 6,
            context: 1,
            device: 0,
            max_active: 1,
            graphs: vec![GraphDescriptor {
                name: "decode1".into(),
                kind: GraphKind::Decode,
                sampling_mode: SamplingMode::General,
                handle: 1,
                batch_capacity: 1,
                token_capacity: 1,
                prefill_capacity: 0,
                packed_token_capacity: 1,
                draft_tokens: 0,
                confidence_width: 0,
                estimated_duration_ns: 1_000,
                input_bindings: vec![
                    InputBinding {
                        buffer_name: "frame_index".into(),
                        host_offset: 0,
                        nbytes: 4,
                    },
                    InputBinding {
                        buffer_name: "submission_sequence".into(),
                        host_offset: 8,
                        nbytes: 8,
                    },
                    InputBinding {
                        buffer_name: "tokens".into(),
                        host_offset: 16,
                        nbytes: 16,
                    },
                ],
                tuned_bindings: Vec::new(),
            }],
            peer_copy_graphs: Vec::new(),
            tuning_graphs: Vec::new(),
            buffers: vec![
                BufferDescriptor {
                    name: "frame_index".into(),
                    address: 0x1000,
                    nbytes: 4,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "submission_sequence".into(),
                    address: 0x2000,
                    nbytes: 8,
                    dtype: Dtype::Int64,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "tokens".into(),
                    address: 0x3000,
                    nbytes: 16,
                    dtype: Dtype::Int32,
                    shape: vec![4],
                    strides: vec![1],
                },
            ],
            input_frame_bytes: 32,
            async_transfer_channels: 0,
            queued_upload_module: None,
            completion_token_capacity: 1,
            cache: None,
            collectives: None,
            async_transfers: None,
            engram: None,
            offload: None,
            persistent_workers: Vec::new(),
        };
        let indices = GraphUploadIndex::from_manifest(&manifest);
        let mut s_idx = Vec::new();
        let mut s_ref = Vec::new();
        let bytes = [1u8, 0, 0, 0, 2, 0, 0, 0];
        let disjoint = [
            Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &bytes[0..4],
            },
            Upload {
                buffer: "tokens",
                offset: 4,
                bytes: &bytes[4..8],
            },
        ];
        validate_uploads_indexed(&manifest, &indices, 0, &disjoint, &mut s_idx).unwrap();
        validate_uploads(&manifest, 0, &disjoint, &mut s_ref).unwrap();
        assert_eq!(s_idx, s_ref);

        let overlapping = [
            Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &bytes[0..8],
            },
            Upload {
                buffer: "tokens",
                offset: 4,
                bytes: &bytes[0..4],
            },
        ];
        let err = validate_uploads_indexed(&manifest, &indices, 0, &overlapping, &mut s_idx)
            .err()
            .unwrap();
        assert!(err.to_string().contains("overlap"), "{err}");

        let reserved = [Upload {
            buffer: "frame_index",
            offset: 0,
            bytes: &bytes[0..4],
        }];
        assert!(validate_uploads_indexed(&manifest, &indices, 0, &reserved, &mut s_idx).is_err());
    }
}

#[cfg(test)]
mod event_duration_tests {
    use super::*;
    use crate::{
        cuda::test_driver,
        execution::{
            ABI_VERSION, BufferDescriptor, Dtype, GraphDescriptor, InputBinding, SamplingMode,
        },
    };
    use std::cell::Cell;
    use std::rc::Rc;

    const TOKEN_CAP: usize = DEFAULT_COMPLETION_TOKEN_CAPACITY;
    const RECORD_FIELDS: usize = COMPLETION_METADATA_FIELDS + TOKEN_CAP;
    const FRAME_RECORD_BYTES: usize = RECORD_FIELDS * size_of::<i64>();

    struct BackingBuffers {
        frame_index: Box<[u8]>,
        submission_sequence: Box<[u8]>,
        completion_records: Box<[u8]>,
        tokens: Box<[u8]>,
        readiness_timestamps: Option<Box<[u8]>>,
    }

    struct Harness {
        scope: test_driver::Scope,
        executor: Option<GraphExecutor>,
        readiness_triplet: Rc<Cell<[u64; 3]>>,
        _backing: BackingBuffers,
    }

    impl Harness {
        fn new(integrated: bool, with_readiness: bool) -> Self {
            let scope = test_driver::Scope::new(integrated);
            let mut backing = BackingBuffers {
                frame_index: vec![0u8; 4].into_boxed_slice(),
                submission_sequence: vec![0u8; 8].into_boxed_slice(),
                completion_records: vec![0u8; 2 * FRAME_RECORD_BYTES].into_boxed_slice(),
                tokens: vec![0u8; 8].into_boxed_slice(),
                readiness_timestamps: with_readiness.then(|| vec![0u8; 2 * 24].into_boxed_slice()),
            };
            let frame_index_addr = backing.frame_index.as_mut_ptr() as usize;
            let seq_addr = backing.submission_sequence.as_mut_ptr() as usize;
            let records_addr = backing.completion_records.as_mut_ptr() as usize;
            let tokens_addr = backing.tokens.as_mut_ptr() as usize;
            let readiness_addr = backing
                .readiness_timestamps
                .as_mut()
                .map(|buf| buf.as_mut_ptr() as usize);

            let mut buffers = vec![
                BufferDescriptor {
                    name: "frame_index".into(),
                    address: frame_index_addr,
                    nbytes: 4,
                    dtype: Dtype::Int32,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "submission_sequence".into(),
                    address: seq_addr,
                    nbytes: 8,
                    dtype: Dtype::Int64,
                    shape: vec![1],
                    strides: vec![1],
                },
                BufferDescriptor {
                    name: "completion_records".into(),
                    address: records_addr,
                    nbytes: 2 * FRAME_RECORD_BYTES,
                    dtype: Dtype::Int64,
                    shape: vec![2, 1, RECORD_FIELDS],
                    strides: vec![RECORD_FIELDS, RECORD_FIELDS, 1],
                },
                BufferDescriptor {
                    name: "tokens".into(),
                    address: tokens_addr,
                    nbytes: 8,
                    dtype: Dtype::Int64,
                    shape: vec![1],
                    strides: vec![1],
                },
            ];
            if let Some(addr) = readiness_addr {
                buffers.push(BufferDescriptor {
                    name: "readiness_timestamps".into(),
                    address: addr,
                    nbytes: 2 * 24,
                    dtype: Dtype::Int64,
                    shape: vec![2, 3],
                    strides: vec![3, 1],
                });
            }

            let manifest = ExecutionManifest {
                abi_version: ABI_VERSION,
                context: 0x1000,
                device: 0,
                max_active: 1,
                graphs: vec![GraphDescriptor {
                    name: "speculative1x4".into(),
                    kind: GraphKind::Speculative,
                    sampling_mode: SamplingMode::General,
                    handle: 0x5000,
                    batch_capacity: 1,
                    token_capacity: 4,
                    prefill_capacity: 0,
                    packed_token_capacity: 4,
                    draft_tokens: 3,
                    confidence_width: 0,
                    estimated_duration_ns: 1_000_000,
                    input_bindings: vec![
                        InputBinding {
                            buffer_name: "frame_index".into(),
                            host_offset: 0,
                            nbytes: 4,
                        },
                        InputBinding {
                            buffer_name: "submission_sequence".into(),
                            host_offset: 8,
                            nbytes: 8,
                        },
                        InputBinding {
                            buffer_name: "tokens".into(),
                            host_offset: 16,
                            nbytes: 8,
                        },
                    ],
                    tuned_bindings: Vec::new(),
                }],
                peer_copy_graphs: Vec::new(),
                tuning_graphs: Vec::new(),
                buffers,
                input_frame_bytes: 24,
                async_transfer_channels: 0,
                queued_upload_module: None,
                completion_token_capacity: TOKEN_CAP,
                cache: None,
                collectives: None,
                async_transfers: None,
                engram: None,
                offload: None,
                persistent_workers: Vec::new(),
            };

            let readiness_triplet = Rc::new(Cell::new([1_000u64, 1_500, 2_000]));
            let readiness_for_hook = readiness_triplet.clone();
            scope.set_launch_hook(move |_graph| {
                // SAFETY: `backing` stays pinned in `Harness` until after `executor.close()`.
                let index =
                    unsafe { i32::from_ne_bytes(*(frame_index_addr as *const [u8; 4])) as usize };
                let seq = unsafe { i64::from_ne_bytes(*(seq_addr as *const [u8; 8])) };
                let mut tokens = vec![-1i64; TOKEN_CAP];
                tokens[0] = 42;
                let record = CompletionRecord {
                    generation: 1,
                    submission_sequence: seq,
                    consumed_tokens: seq,
                    generated_tokens: seq,
                    token_id: 42,
                    status: 1,
                    error_code: 0,
                    reserved: 0,
                    vector: Some(TokenVector {
                        emitted_count: 1,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: 0,
                        verification_width: 4,
                        tokens: tokens.into(),
                    }),
                };
                let dst = (records_addr + index * FRAME_RECORD_BYTES) as *mut u8;
                for (i, field) in record.fields().into_iter().enumerate() {
                    let bytes = field.to_ne_bytes();
                    unsafe {
                        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(i * 8), 8);
                    }
                }
                if let Some(addr) = readiness_addr {
                    let triplet = readiness_for_hook.get();
                    let dst = (addr + index * 24) as *mut u8;
                    for (i, ts) in triplet.into_iter().enumerate() {
                        let bytes = ts.to_ne_bytes();
                        unsafe {
                            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst.add(i * 8), 8);
                        }
                    }
                }
            });

            let model = scope.stream(manifest.context);
            let copy = scope.stream(manifest.context);
            let mut executor =
                unsafe { GraphExecutor::new_unstarted_with_streams(manifest, model, copy) }
                    .unwrap();
            executor.finish_startup().unwrap();
            Self {
                scope,
                executor: Some(executor),
                readiness_triplet,
                _backing: backing,
            }
        }

        fn executor_mut(&mut self) -> &mut GraphExecutor {
            self.executor.as_mut().unwrap()
        }

        fn submit_one(&mut self) -> Result<Option<Fence>> {
            let token_bytes = 7i64.to_ne_bytes();
            let uploads = [Upload {
                buffer: "tokens",
                offset: 0,
                bytes: &token_bytes,
            }];
            self.executor_mut().submit(0, &uploads, false)
        }
    }

    impl Drop for Harness {
        fn drop(&mut self) {
            if let Some(mut executor) = self.executor.take() {
                let _ = executor.close();
            }
        }
    }

    #[test]
    fn non_positive_and_non_finite_cuda_event_durations_do_not_poison_executor() {
        let mut harness = Harness::new(false, false);

        for bad_ms in [
            0.0,
            -0.0,
            -0.25,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e-7,
            f32::MAX,
        ] {
            harness.scope.set_elapsed_ms(bad_ms);
            let fence = harness.submit_one().unwrap().unwrap();
            let completion = harness
                .executor_mut()
                .poll()
                .unwrap_or_else(|err| panic!("bad sample {bad_ms:?} poisoned executor: {err}"))
                .unwrap();
            assert_eq!(completion.fence, fence);
            assert_eq!(completion.timing.gpu_ns[0], None, "millis={bad_ms:?}");
            assert_eq!(completion.records[0].token_id, 42);
            assert!(!harness.executor_mut().is_poisoned(), "millis={bad_ms:?}");
        }

        harness.scope.set_elapsed_ms(1.25);
        let fence = harness.submit_one().unwrap().unwrap();
        let completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.fence, fence);
        assert_eq!(completion.timing.gpu_ns[0], Some(1_250_000));
        assert!(!harness.executor_mut().is_poisoned());

        let shutdown = harness.executor.take().unwrap().close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none(), "{:?}", shutdown.error);
    }

    #[test]
    fn predictive_park_preserves_duration_estimate_when_event_duration_is_unusable() {
        let mut harness = Harness::new(true, false);

        harness.scope.set_elapsed_ms(1.25);
        let _ = harness.submit_one().unwrap().unwrap();
        let first = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(first.timing.gpu_ns[0], Some(1_250_000));
        let recorded_after_valid = harness.executor_mut().graph_duration_ns.first().copied();

        harness.scope.set_elapsed_ms(0.0);
        let _ = harness.submit_one().unwrap().unwrap();
        let second = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(second.timing.gpu_ns[0], None);
        assert!(!harness.executor_mut().is_poisoned());
        assert_eq!(
            harness.executor_mut().graph_duration_ns.first().copied(),
            recorded_after_valid,
            "unusable timing sample must preserve the predictive park duration estimate"
        );
        if let Some(expected) = recorded_after_valid {
            assert_eq!(expected, 1_250_000);
        }
    }

    #[test]
    fn cuda_driver_error_from_event_elapsed_still_poisons_executor() {
        for code in [600, 719] {
            let mut harness = Harness::new(false, false);
            harness.scope.set_elapsed_error(code);
            let _ = harness.submit_one().unwrap().unwrap();
            let err = harness.executor_mut().poll().unwrap_err();
            assert!(
                matches!(err, Error::Execution(ExecutionError::Driver(ref cuda)) if cuda.code == code),
                "expected CUDA driver error {code}, got {err:?}"
            );
            assert!(harness.executor_mut().is_poisoned());
            assert!(matches!(
                harness.executor_mut().poll().unwrap_err(),
                Error::Execution(ExecutionError::Poisoned(_))
            ));
            assert!(matches!(
                harness.submit_one().unwrap_err(),
                Error::Execution(ExecutionError::Poisoned(_))
            ));
        }
    }

    #[test]
    fn readiness_validation_handles_absent_event_duration_and_still_enforces_bounds() {
        // 1. Valid readiness timestamps with an absent CUDA event interval succeed and preserve
        //    multi-rank readiness binding symmetry.
        let mut harness = Harness::new(false, true);
        harness.readiness_triplet.set([1_000, 1_500, 2_000]);
        harness.scope.set_elapsed_ms(0.0);
        let _ = harness.submit_one().unwrap().unwrap();
        let mut completion = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(completion.timing.gpu_ns[0], None);
        assert_eq!(completion.timing.readiness.unwrap().wait_ns(), 500);
        assert_eq!(
            crate::scheduler::observed_duration_ns(completion.timing),
            None
        );
        assert!(!harness.executor_mut().is_poisoned());

        let mut peer_timing = ExecutionTiming::default();
        peer_timing.gpu_ns[0] = Some(1_250_000);
        peer_timing.readiness = Some(
            ReadinessIntervals::decode(
                &[1_000u64, 1_300, 2_000]
                    .into_iter()
                    .flat_map(u64::to_ne_bytes)
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
        );
        completion.timing.merge_rank(1, peer_timing).unwrap();
        assert_eq!(completion.timing.gpu_ns[0], None);
        assert_eq!(completion.timing.gpu_ns[1], Some(1_250_000));
        assert_eq!(completion.timing.readiness.unwrap().wait_ns(), 500);
        assert!(
            crate::scheduler::observed_duration_ns(completion.timing)
                .is_some_and(|ns| ns >= 1_250_000)
        );

        // 2. Valid readiness within a positive enclosing CUDA interval succeeds.
        harness.scope.set_elapsed_ms(0.001); // 1_000 ns
        let _ = harness.submit_one().unwrap().unwrap();
        let within = harness.executor_mut().poll().unwrap().unwrap();
        assert_eq!(within.timing.gpu_ns[0], Some(1_000));
        assert_eq!(within.timing.readiness.unwrap().wait_ns(), 500);

        // 3. Readiness exceeding a positive enclosing CUDA interval still poisons.
        harness.readiness_triplet.set([1_000, 6_000, 7_000]); // wait_ns = 5_000 > 1_000
        let _ = harness.submit_one().unwrap().unwrap();
        let err = harness.executor_mut().poll().unwrap_err();
        assert!(
            err.to_string()
                .contains("readiness delay exceeds its enclosing CUDA interval"),
            "{err}"
        );
        assert!(harness.executor_mut().is_poisoned());

        // 4. Malformed readiness timestamps still poison even when the event interval is absent.
        let mut malformed = Harness::new(false, true);
        malformed.readiness_triplet.set([0, 10, 20]);
        malformed.scope.set_elapsed_ms(0.0);
        let _ = malformed.submit_one().unwrap().unwrap();
        let err = malformed.executor_mut().poll().unwrap_err();
        assert!(
            err.to_string()
                .contains("readiness timestamps must be positive and ordered"),
            "{err}"
        );
        assert!(malformed.executor_mut().is_poisoned());
    }

    #[test]
    fn token_slots_inline_and_heap_spill_match_decode_records_and_idle_at_512_lanes() {
        // Inline bounds (`0..=16`) stay inline; `> 16` spill to `Heap` with equal semantics.
        for len in [0usize, 1, 8, INLINE_COMPLETION_TOKEN_CAPACITY] {
            let filled = TokenSlots::filled(-1, len);
            assert!(matches!(filled, TokenSlots::Inline { .. }), "len={len}");
            assert_eq!(filled.len(), len);
            assert!(filled.iter().all(|&v| v == -1));

            let raw: Vec<i64> = (0..len as i64).map(|i| i * 17 + 3).collect();
            let from_vec = TokenSlots::from(raw.clone());
            assert!(matches!(from_vec, TokenSlots::Inline { .. }), "len={len}");
            assert_eq!(from_vec, raw);
            let le_bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
            let from_bytes = TokenSlots::from_le_bytes(&le_bytes, len);
            assert!(matches!(from_bytes, TokenSlots::Inline { .. }), "len={len}");
            assert_eq!(from_bytes, from_vec);
        }
        for len in [INLINE_COMPLETION_TOKEN_CAPACITY + 1, 65] {
            let filled = TokenSlots::filled(-1, len);
            assert!(matches!(filled, TokenSlots::Heap(_)), "len={len}");
            assert_eq!(filled.len(), len);

            let raw: Vec<i64> = (0..len as i64).map(|i| i * 31 + 5).collect();
            let from_vec = TokenSlots::from(raw.clone());
            assert!(matches!(from_vec, TokenSlots::Heap(_)), "len={len}");
            assert_eq!(from_vec, raw);
            let le_bytes: Vec<u8> = raw.iter().flat_map(|v| v.to_le_bytes()).collect();
            let from_bytes = TokenSlots::from_le_bytes(&le_bytes, len);
            assert!(matches!(from_bytes, TokenSlots::Heap(_)), "len={len}");
            assert_eq!(from_bytes, from_vec);
        }

        // Cross-variant PartialEq equality (`Inline` vs explicit `Heap` holding the same slice).
        let inline = TokenSlots::from(vec![10, 20, 30]);
        let heap = TokenSlots::Heap(vec![10, 20, 30]);
        assert_eq!(inline, heap);

        // Full C2048 (`512` lanes/rank) `decode_records` + `CompletionRecords::idle` round-trip
        // across both inline (`8`, `16`) and heap-spill (`17`) token capacities.
        for token_capacity in [8usize, 16, 17] {
            let idle = CompletionRecords::idle(REQUEST_LANES, token_capacity);
            assert_eq!(idle.len(), REQUEST_LANES);
            for rec in idle.iter() {
                let v = rec.vector.as_ref().unwrap();
                assert_eq!(v.tokens.len(), token_capacity);
                assert_eq!(
                    matches!(v.tokens, TokenSlots::Inline { .. }),
                    token_capacity <= INLINE_COMPLETION_TOKEN_CAPACITY
                );
            }

            let fields = COMPLETION_METADATA_FIELDS + token_capacity;
            let fence = Fence(42);
            let mut raw = vec![0u8; REQUEST_LANES * fields * 8];
            for slot in 0..REQUEST_LANES {
                let base = slot * fields * 8;
                let mut set_i64 = |idx: usize, val: i64| {
                    raw[base + idx * 8..base + (idx + 1) * 8].copy_from_slice(&val.to_le_bytes());
                };
                if slot % 2 == 0 {
                    // Active 4-token speculative commit (`d=3, W=4`).
                    set_i64(0, 100 + slot as i64); // generation
                    set_i64(1, fence.0 as i64); // submission_sequence
                    set_i64(2, 128); // consumed_tokens
                    set_i64(3, 4); // generated_tokens
                    set_i64(4, 1000 + slot as i64 * 4 + 3); // token_id
                    set_i64(5, 1); // status = active
                    set_i64(8, 4); // emitted_count
                    set_i64(9, 3); // offered_drafts
                    set_i64(10, 3); // accepted_drafts
                    set_i64(12, -1); // model_reserved
                    set_i64(15, 4); // verification_width
                    for t in 0..token_capacity {
                        let tok = if t < 4 {
                            1000 + slot as i64 * 4 + t as i64
                        } else {
                            -1
                        };
                        set_i64(COMPLETION_METADATA_FIELDS + t, tok);
                    }
                } else {
                    set_i64(4, -1);
                    set_i64(12, -1);
                    set_i64(15, 1);
                    for t in 0..token_capacity {
                        set_i64(COMPLETION_METADATA_FIELDS + t, -1);
                    }
                }
            }

            let decoded = decode_records(&raw, fence, REQUEST_LANES, fields).unwrap();
            assert_eq!(decoded.len(), REQUEST_LANES);
            for slot in 0..REQUEST_LANES {
                let rec = &decoded[slot];
                let v = rec.vector.as_ref().unwrap();
                assert_eq!(
                    matches!(v.tokens, TokenSlots::Inline { .. }),
                    token_capacity <= INLINE_COMPLETION_TOKEN_CAPACITY
                );
                if slot % 2 == 0 {
                    assert_eq!(rec.status, 1);
                    assert_eq!(v.emitted_count, 4);
                    assert_eq!(v.tokens[3], 1000 + slot as i64 * 4 + 3);
                    assert_eq!(v.tokens[4], -1);
                } else {
                    assert_eq!(rec.status, 0);
                }
            }
        }
    }

    #[test]
    #[ignore = "off-card CPU release A/B microbenchmark; run with --release -- --ignored --nocapture --test-threads=1"]
    fn bench_decode_records_and_idle_inline_token_slots_ab() {
        use std::hint::black_box;
        use std::time::Instant;

        const CAPACITY: usize = REQUEST_LANES; // 512 (C2048 per-rank width)
        const TOKEN_CAP: usize = DEFAULT_COMPLETION_TOKEN_CAPACITY; // 8
        const FIELDS: usize = COMPLETION_METADATA_FIELDS + TOKEN_CAP;
        const ITERS: usize = 5_000;

        let fence = Fence(77);
        let mut raw = vec![0u8; CAPACITY * FIELDS * 8];
        for slot in 0..CAPACITY {
            let base = slot * FIELDS * 8;
            let mut set_i64 = |idx: usize, val: i64| {
                raw[base + idx * 8..base + (idx + 1) * 8].copy_from_slice(&val.to_le_bytes());
            };
            set_i64(0, 1 + slot as i64);
            set_i64(1, fence.0 as i64);
            set_i64(2, 512);
            set_i64(3, 4);
            set_i64(4, 2000 + slot as i64 * 4 + 3);
            set_i64(5, 1);
            set_i64(8, 4);
            set_i64(9, 3);
            set_i64(10, 3);
            set_i64(12, -1);
            set_i64(15, 4);
            for t in 0..TOKEN_CAP {
                set_i64(
                    COMPLETION_METADATA_FIELDS + t,
                    if t < 4 {
                        2000 + slot as i64 * 4 + t as i64
                    } else {
                        -1
                    },
                );
            }
        }

        // Legacy oracle: one `Vec<i64>` heap allocation per slot (matching pre-PR `TokenVector.tokens: Vec<i64>`).
        #[allow(dead_code)]
        #[derive(Clone)]
        struct LegacyTokenVector {
            emitted_count: i64,
            offered_drafts: i64,
            accepted_drafts: i64,
            copy_offered_mask: i64,
            model_reserved: i64,
            draft_cache_consumed: i64,
            verification_width: i64,
            tokens: Vec<i64>,
        }
        #[allow(dead_code)]
        #[derive(Clone)]
        struct LegacyCompletionRecord {
            generation: i64,
            submission_sequence: i64,
            consumed_tokens: i64,
            generated_tokens: i64,
            token_id: i64,
            status: i64,
            error_code: i64,
            reserved: i64,
            vector: Option<LegacyTokenVector>,
        }
        let legacy_idle = || -> Vec<LegacyCompletionRecord> {
            vec![
                LegacyCompletionRecord {
                    generation: 0,
                    submission_sequence: 0,
                    consumed_tokens: 0,
                    generated_tokens: 0,
                    token_id: -1,
                    status: 0,
                    error_code: 0,
                    reserved: 0,
                    vector: Some(LegacyTokenVector {
                        emitted_count: 0,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: 0,
                        verification_width: 1,
                        tokens: vec![-1; TOKEN_CAP],
                    }),
                };
                CAPACITY
            ]
        };
        let legacy_decode = |bytes: &[u8]| -> Vec<LegacyCompletionRecord> {
            let mut records = Vec::with_capacity(CAPACITY);
            for row in bytes.chunks_exact(FIELDS * 8) {
                let read_i64 = |idx: usize| -> i64 {
                    let start = idx * 8;
                    i64::from_le_bytes(row[start..start + 8].try_into().unwrap())
                };
                let mut tokens = Vec::with_capacity(TOKEN_CAP);
                for chunk in row[COMPLETION_METADATA_FIELDS * 8..].chunks_exact(8) {
                    tokens.push(i64::from_le_bytes(chunk.try_into().unwrap()));
                }
                records.push(LegacyCompletionRecord {
                    generation: read_i64(0),
                    submission_sequence: read_i64(1),
                    consumed_tokens: read_i64(2),
                    generated_tokens: read_i64(3),
                    token_id: read_i64(4),
                    status: read_i64(5),
                    error_code: read_i64(6),
                    reserved: read_i64(7),
                    vector: Some(LegacyTokenVector {
                        emitted_count: read_i64(8),
                        offered_drafts: read_i64(9),
                        accepted_drafts: read_i64(10),
                        copy_offered_mask: read_i64(11),
                        model_reserved: read_i64(12),
                        draft_cache_consumed: read_i64(13),
                        verification_width: read_i64(15),
                        tokens,
                    }),
                });
            }
            records
        };

        let mut legacy_sum = 0i64;
        let t0 = Instant::now();
        for _ in 0..ITERS {
            let prop = black_box(legacy_idle());
            let ver = black_box(legacy_decode(black_box(&raw)));
            legacy_sum = legacy_sum.wrapping_add(
                prop[0].token_id + ver[CAPACITY - 1].vector.as_ref().unwrap().tokens[3],
            );
        }
        let legacy_us = t0.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        let mut inline_sum = 0i64;
        let t1 = Instant::now();
        for _ in 0..ITERS {
            let prop = black_box(CompletionRecords::idle(CAPACITY, TOKEN_CAP));
            let ver = black_box(decode_records(black_box(&raw), fence, CAPACITY, FIELDS).unwrap());
            inline_sum = inline_sum.wrapping_add(
                prop[0].token_id + ver[CAPACITY - 1].vector.as_ref().unwrap().tokens[3],
            );
        }
        let inline_us = t1.elapsed().as_secs_f64() * 1e6 / ITERS as f64;

        assert_eq!(legacy_sum, inline_sum);
        eprintln!(
            "BENCH_TOKEN_SLOTS_C2048 (B=512, SplitProposal idle + SplitVerify decode+validate+drop, iters={ITERS}): \
             legacy_vec={legacy_us:.2}us/wave inline_slots={inline_us:.2}us/wave speedup={:.2}x checksum={inline_sum}",
            legacy_us / inline_us
        );
    }
}
