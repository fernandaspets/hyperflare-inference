/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Mapped-host ABI v1 layout and overflow-free command/extent validation for `AsyncTransfer`.

use std::sync::atomic::{AtomicU32, AtomicU64};

/// Current binary layout version written into [`ControlHeader::abi_version`].
pub const ABI_VERSION: u32 = 1;
/// Size in bytes of [`ControlHeader`], reserving four 64-byte cache lines.
pub const HEADER_BYTES: usize = 256;
/// Size in bytes of one [`TransferCommand`] ring slot (one 64-byte cache line).
pub const COMMAND_BYTES: usize = 64;
/// Size in bytes of one packed external-extent directory entry on disk.
pub const EXTENT_ENTRY_BYTES: usize = 24;

/// Minimum supported power-of-two command ring capacity.
pub const MIN_RING_CAPACITY: u32 = 16;
/// Maximum supported power-of-two command ring capacity.
pub const MAX_RING_CAPACITY: u32 = 4096;
/// Minimum byte alignment for direct-I/O extents and pool offsets.
pub const MIN_ALIGNMENT: u32 = 4096;
/// Sentinel [`TransferCommand::completion_slot`] requesting no completion write.
pub const NO_COMPLETION_SLOT: u32 = u32::MAX;
/// Sentinel [`TransferCommand::host_offset`] selecting an internal pinned bounce slot
/// for fused [`Opcode::DiskToDev`] transfers when no caller-managed host slot is supplied.
pub const BOUNCE_HOST_OFFSET: u64 = u64::MAX;
/// High bit set on a 64-bit completion word when an accepted transfer fails with a storage
/// or CUDA error instead of publishing the caller-requested success `signal_value`.
///
/// Valid caller-requested `signal_value` cookies occupy the lower 63 bits
/// (`(signal_value & COMPLETION_ERROR_BIT) == 0`). On [`ErrorCode::IoFailure`] or
/// [`ErrorCode::CudaFailure`], the worker publishes [`completion_error_sentinel`] so consumers
/// never mistake a failed transfer for valid payload bytes.
pub const COMPLETION_ERROR_BIT: u64 = 1u64 << 63;

/// Encode a nonzero [`ErrorCode`] into the 64-bit completion-slot fault sentinel.
#[inline]
pub const fn completion_error_sentinel(code: ErrorCode) -> u64 {
    COMPLETION_ERROR_BIT | (code as u32 as u64)
}

/// Control header feature bit indicating VRAM completion slots are configured.
pub const FLAG_DEVICE_COMPLETIONS: u32 = 1 << 0;
/// Control header feature bit indicating `cuStreamWriteValue64` v2 is active on the copy stream.
pub const FLAG_STREAM_WRITE_VALUE64: u32 = 1 << 1;

/// Transfer operation code stored in [`TransferCommand::opcode`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Opcode {
    /// Read one authenticated external extent into the runtime-sized host pool.
    DiskToHost = 1,
    /// Copy a byte range from the runtime-sized host pool to the device pool via Copy Engine DMA.
    HostToDev = 2,
    /// Read one authenticated external extent into host staging and immediately DMA it to the device pool.
    DiskToDev = 3,
    /// Raise the active cancellation epoch, dropping queued non-demand commands from older epochs.
    CancelEpoch = 4,
    /// Copy a byte range from the device pool to the runtime-sized host pool via Copy Engine DMA.
    DevToHost = 5,
}

impl Opcode {
    #[inline]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            1 => Some(Self::DiskToHost),
            2 => Some(Self::HostToDev),
            3 => Some(Self::DiskToDev),
            4 => Some(Self::CancelEpoch),
            5 => Some(Self::DevToHost),
            _ => None,
        }
    }
}

/// Dispatch priority class stored in [`TransferCommand::priority`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    /// Latency-critical transfer that preempts background queues and is never dropped by `CANCEL_EPOCH`.
    Demand = 0,
    /// Short-horizon speculative copy bounded to preserve copy-engine headroom for `Demand`.
    Prefetch = 1,
    /// Long-horizon background warming bounded to preserve storage queue headroom for `Demand`.
    Warm = 2,
}

impl Priority {
    #[inline]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Demand),
            1 => Some(Self::Prefetch),
            2 => Some(Self::Warm),
            _ => None,
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn is_background(self) -> bool {
        !matches!(self, Self::Demand)
    }
}

/// Lifecycle state published in [`ControlHeader::worker_state`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChannelState {
    #[default]
    Idle = 0,
    Running = 1,
    Draining = 2,
    Stopped = 3,
    FailedDrain = 4,
}

impl ChannelState {
    #[inline]
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::Idle,
            1 => Self::Running,
            2 => Self::Draining,
            3 => Self::Stopped,
            _ => Self::FailedDrain,
        }
    }
}

/// Nonzero status codes recorded in [`ControlHeader::last_error`].
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorCode {
    Ok = 0,
    InvalidOpcode = 1,
    InvalidPriority = 2,
    ExtentOutOfRange = 3,
    CompletionSlotOutOfRange = 4,
    UnalignedOffsetOrLength = 5,
    HostRangeOutOfBounds = 6,
    DeviceRangeOutOfBounds = 7,
    LengthMismatch = 8,
    IoFailure = 9,
    CudaFailure = 10,
    RingOverrun = 11,
    InvalidSignalValue = 12,
}

impl ErrorCode {
    #[inline]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Ok),
            1 => Some(Self::InvalidOpcode),
            2 => Some(Self::InvalidPriority),
            3 => Some(Self::ExtentOutOfRange),
            4 => Some(Self::CompletionSlotOutOfRange),
            5 => Some(Self::UnalignedOffsetOrLength),
            6 => Some(Self::HostRangeOutOfBounds),
            7 => Some(Self::DeviceRangeOutOfBounds),
            8 => Some(Self::LengthMismatch),
            9 => Some(Self::IoFailure),
            10 => Some(Self::CudaFailure),
            11 => Some(Self::RingOverrun),
            12 => Some(Self::InvalidSignalValue),
            _ => None,
        }
    }

    /// True for runtime storage, CUDA, or command-ring integrity faults that invalidate channel
    /// progress and require fail-stopping the channel rather than continuing to serve.
    #[inline]
    pub const fn is_fatal_transfer_fault(self) -> bool {
        matches!(self, Self::IoFailure | Self::CudaFailure | Self::RingOverrun)
    }
}

/// Validate that an `AsyncTransfer` channel has latched no fatal runtime fault and remains in
/// [`ChannelState::Running`].
pub fn validate_channel_health(
    name: &str,
    rank: usize,
    state: ChannelState,
    fatal_error: Option<ErrorCode>,
) -> crate::Result<()> {
    if let Some(code) = fatal_error {
        return Err(crate::Error::execution(
            crate::ExecutionError::Worker,
            format!("async transfer channel {name:?} (rank {rank}) faulted with {code:?}"),
        ));
    }
    if state != ChannelState::Running {
        return Err(crate::Error::execution(
            crate::ExecutionError::Worker,
            format!(
                "async transfer channel {name:?} (rank {rank}) stopped unexpectedly (state={state:?})"
            ),
        ));
    }
    Ok(())
}

/// Health check used while VMM sleep or a sleep/wake transition intentionally pauses channels.
///
/// Permits `Running`, `Draining`, and `Idle` states while still failing immediately on any
/// latched fatal fault, unexpected `Stopped`, or `FailedDrain`.
pub fn validate_channel_health_paused(
    name: &str,
    rank: usize,
    state: ChannelState,
    fatal_error: Option<ErrorCode>,
) -> crate::Result<()> {
    if let Some(code) = fatal_error {
        return Err(crate::Error::execution(
            crate::ExecutionError::Worker,
            format!("async transfer channel {name:?} (rank {rank}) faulted with {code:?}"),
        ));
    }
    if matches!(state, ChannelState::Stopped | ChannelState::FailedDrain) {
        return Err(crate::Error::execution(
            crate::ExecutionError::Worker,
            format!(
                "async transfer channel {name:?} (rank {rank}) stopped unexpectedly (state={state:?})"
            ),
        ));
    }
    Ok(())
}

/// One validated, read-only byte extent backed by an opened core file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtentEntry {
    pub file_index: u32,
    pub offset: u64,
    pub nbytes: u64,
}

/// Fixed-layout mapped-host header at byte offset 0 of an `AsyncTransfer` control region.
///
/// The layout occupies four 64-byte cache lines so GPU producer writes (`cmd_tail`, `active_epoch`),
/// host consumer writes (`cmd_head`, `worker_state`), and telemetry counters never false-share.
#[repr(C, align(64))]
pub struct ControlHeader {
    // Cache line 0 (bytes 0..64): immutable startup geometry written before tuning graphs launch.
    pub abi_version: u32,
    pub flags: u32,
    pub ring_capacity: u32,
    pub completion_slots: u32,
    pub extent_count: u32,
    pub alignment: u32,
    pub device_pool_base: u64,
    pub device_pool_bytes: u64,
    pub host_pool_bytes: u64,
    pub device_completions_base: u64,
    pub _pad0: u64,

    // Cache line 1 (bytes 64..128): producer-written doorbells (GPU -> host).
    pub cmd_tail: AtomicU64,
    pub active_epoch: AtomicU64,
    pub _pad1: [u64; 6],

    // Cache line 2 (bytes 128..192): consumer-written progress and lifecycle state (host -> GPU).
    pub cmd_head: AtomicU64,
    pub worker_state: AtomicU32,
    pub last_error: AtomicU32,
    pub _pad2: [u64; 6],

    // Cache line 3 (bytes 192..256): lock-free host telemetry counters.
    pub submitted_cmds: AtomicU64,
    pub completed_cmds: AtomicU64,
    pub canceled_cmds: AtomicU64,
    pub rejected_cmds: AtomicU64,
    pub bytes_disk_to_host: AtomicU64,
    pub bytes_host_to_dev: AtomicU64,
    pub bytes_disk_to_dev: AtomicU64,
    pub active_inflight: AtomicU64,
}

/// One 64-byte command ring slot written by GPU kernels and read by the Helios transfer worker.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferCommand {
    pub opcode: u32,
    pub priority: u32,
    pub extent_id: u32,
    pub completion_slot: u32,
    pub host_offset: u64,
    pub device_offset: u64,
    pub nbytes: u64,
    pub epoch: u64,
    pub signal_value: u64,
    pub _reserved: u64,
}

/// Validated, bounds-checked command ready for the transfer scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidatedCommand {
    DiskToHost {
        priority: Priority,
        extent: ExtentEntry,
        host_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    HostToDev {
        priority: Priority,
        host_offset: u64,
        device_offset: u64,
        nbytes: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    DiskToDev {
        priority: Priority,
        extent: ExtentEntry,
        /// `None` requests an internal Helios pinned bounce slot (`BOUNCE_HOST_OFFSET`).
        host_offset: Option<u64>,
        device_offset: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    CancelEpoch {
        min_epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
    DevToHost {
        priority: Priority,
        host_offset: u64,
        device_offset: u64,
        nbytes: u64,
        epoch: u64,
        completion_slot: Option<u32>,
        signal_value: u64,
    },
}

/// Byte offset of the host completion-slot array inside the mapped-host control allocation.
#[inline]
pub const fn host_completions_offset(ring_capacity: u32) -> Option<u64> {
    let Some(ring_bytes) = (ring_capacity as u64).checked_mul(COMMAND_BYTES as u64) else {
        return None;
    };
    (HEADER_BYTES as u64).checked_add(ring_bytes)
}

/// Minimum control allocation byte length required for `ring_capacity` and `completion_slots`.
#[inline]
pub const fn required_control_bytes(ring_capacity: u32, completion_slots: u32) -> Option<u64> {
    let Some(comp_offset) = host_completions_offset(ring_capacity) else {
        return None;
    };
    let Some(comp_bytes) = (completion_slots as u64).checked_mul(8) else {
        return None;
    };
    comp_offset.checked_add(comp_bytes)
}

/// Validate control allocation sizing, ring geometry, and direct-I/O alignment.
#[inline]
pub const fn validate_control_layout(
    control_bytes: u64,
    ring_capacity: u32,
    completion_slots: u32,
    alignment: u32,
) -> bool {
    if ring_capacity < MIN_RING_CAPACITY
        || ring_capacity > MAX_RING_CAPACITY
        || !ring_capacity.is_power_of_two()
    {
        return false;
    }
    if completion_slots == 0 || completion_slots == NO_COMPLETION_SLOT {
        return false;
    }
    if alignment < MIN_ALIGNMENT || !alignment.is_power_of_two() {
        return false;
    }
    let Some(required) = required_control_bytes(ring_capacity, completion_slots) else {
        return false;
    };
    control_bytes >= required
}

/// Validate one extent directory record against its backing segment length and required alignment.
#[inline]
pub const fn validate_extent_entry(
    segment_index: u32,
    segment_count: u32,
    offset: u64,
    nbytes: u64,
    segment_nbytes: u64,
    alignment: u32,
) -> bool {
    if alignment < MIN_ALIGNMENT || !alignment.is_power_of_two() {
        return false;
    }
    if segment_index >= segment_count || nbytes == 0 {
        return false;
    }
    let mask = (alignment as u64) - 1;
    if (offset & mask) != 0 || (nbytes & mask) != 0 {
        return false;
    }
    match offset.checked_add(nbytes) {
        Some(end) => end <= segment_nbytes,
        None => false,
    }
}

/// Choose a runtime pool byte size aligned down to `alignment` within both `available_bytes`
/// and `max_pool_bytes`, honoring an optional caller ceiling.
#[inline]
pub const fn resolve_pool_bytes(
    available_bytes: u64,
    requested_cap: Option<u64>,
    max_pool_bytes: u64,
    alignment: u64,
) -> u64 {
    if alignment == 0 || !alignment.is_power_of_two() || max_pool_bytes == 0 {
        return 0;
    }
    let mut target = if available_bytes < max_pool_bytes {
        available_bytes
    } else {
        max_pool_bytes
    };
    if let Some(cap) = requested_cap {
        if cap < target {
            target = cap;
        }
    }
    target & !(alignment - 1)
}

#[inline]
const fn fits_range(offset: u64, nbytes: u64, bound: u64) -> bool {
    match offset.checked_add(nbytes) {
        Some(end) => end <= bound,
        None => false,
    }
}

#[inline]
fn validate_transfer_header(raw_priority: u32, alignment: u32) -> Result<(Priority, u64), ErrorCode> {
    let priority = Priority::from_u32(raw_priority).ok_or(ErrorCode::InvalidPriority)?;
    if alignment < MIN_ALIGNMENT || !alignment.is_power_of_two() {
        return Err(ErrorCode::UnalignedOffsetOrLength);
    }
    Ok((priority, (alignment as u64) - 1))
}

/// Validate one raw command against channel bounds, extent table, and alignment rules.
///
/// No disk I/O or CUDA DMA may be issued unless this function returns `Ok(_)`.
pub fn validate_command(
    cmd: &TransferCommand,
    extents: &[ExtentEntry],
    host_pool_bytes: u64,
    device_pool_bytes: u64,
    completion_slots: u32,
    alignment: u32,
    bounce_slot_bytes: u64,
) -> Result<ValidatedCommand, ErrorCode> {
    let opcode = Opcode::from_u32(cmd.opcode).ok_or(ErrorCode::InvalidOpcode)?;
    let completion_slot = if cmd.completion_slot == NO_COMPLETION_SLOT {
        None
    } else if cmd.completion_slot < completion_slots {
        Some(cmd.completion_slot)
    } else {
        return Err(ErrorCode::CompletionSlotOutOfRange);
    };
    if completion_slot.is_some() && (cmd.signal_value & COMPLETION_ERROR_BIT) != 0 {
        return Err(ErrorCode::InvalidSignalValue);
    }

    match opcode {
        Opcode::CancelEpoch => Ok(ValidatedCommand::CancelEpoch {
            min_epoch: cmd.epoch,
            completion_slot,
            signal_value: cmd.signal_value,
        }),
        Opcode::DiskToHost => {
            let (priority, align_mask) = validate_transfer_header(cmd.priority, alignment)?;
            let extent = *extents
                .get(cmd.extent_id as usize)
                .ok_or(ErrorCode::ExtentOutOfRange)?;
            if extent.nbytes == 0 || (cmd.nbytes != 0 && cmd.nbytes != extent.nbytes) {
                return Err(ErrorCode::LengthMismatch);
            }
            if (cmd.host_offset & align_mask) != 0 || (extent.nbytes & align_mask) != 0 {
                return Err(ErrorCode::UnalignedOffsetOrLength);
            }
            if !fits_range(cmd.host_offset, extent.nbytes, host_pool_bytes) {
                return Err(ErrorCode::HostRangeOutOfBounds);
            }
            Ok(ValidatedCommand::DiskToHost {
                priority,
                extent,
                host_offset: cmd.host_offset,
                epoch: cmd.epoch,
                completion_slot,
                signal_value: cmd.signal_value,
            })
        }
        Opcode::HostToDev => {
            let (priority, _) = validate_transfer_header(cmd.priority, alignment)?;
            if cmd.nbytes == 0 {
                return Err(ErrorCode::LengthMismatch);
            }
            if !fits_range(cmd.host_offset, cmd.nbytes, host_pool_bytes) {
                return Err(ErrorCode::HostRangeOutOfBounds);
            }
            if !fits_range(cmd.device_offset, cmd.nbytes, device_pool_bytes) {
                return Err(ErrorCode::DeviceRangeOutOfBounds);
            }
            Ok(ValidatedCommand::HostToDev {
                priority,
                host_offset: cmd.host_offset,
                device_offset: cmd.device_offset,
                nbytes: cmd.nbytes,
                epoch: cmd.epoch,
                completion_slot,
                signal_value: cmd.signal_value,
            })
        }
        Opcode::DiskToDev => {
            let (priority, align_mask) = validate_transfer_header(cmd.priority, alignment)?;
            let extent = *extents
                .get(cmd.extent_id as usize)
                .ok_or(ErrorCode::ExtentOutOfRange)?;
            if extent.nbytes == 0 || (cmd.nbytes != 0 && cmd.nbytes != extent.nbytes) {
                return Err(ErrorCode::LengthMismatch);
            }
            if (extent.nbytes & align_mask) != 0 {
                return Err(ErrorCode::UnalignedOffsetOrLength);
            }
            let host_offset = if cmd.host_offset == BOUNCE_HOST_OFFSET {
                if extent.nbytes > bounce_slot_bytes {
                    return Err(ErrorCode::HostRangeOutOfBounds);
                }
                None
            } else {
                if (cmd.host_offset & align_mask) != 0 {
                    return Err(ErrorCode::UnalignedOffsetOrLength);
                }
                if !fits_range(cmd.host_offset, extent.nbytes, host_pool_bytes) {
                    return Err(ErrorCode::HostRangeOutOfBounds);
                }
                Some(cmd.host_offset)
            };
            if !fits_range(cmd.device_offset, extent.nbytes, device_pool_bytes) {
                return Err(ErrorCode::DeviceRangeOutOfBounds);
            }
            Ok(ValidatedCommand::DiskToDev {
                priority,
                extent,
                host_offset,
                device_offset: cmd.device_offset,
                epoch: cmd.epoch,
                completion_slot,
                signal_value: cmd.signal_value,
            })
        }
        Opcode::DevToHost => {
            let (priority, _) = validate_transfer_header(cmd.priority, alignment)?;
            if cmd.nbytes == 0 {
                return Err(ErrorCode::LengthMismatch);
            }
            if !fits_range(cmd.host_offset, cmd.nbytes, host_pool_bytes) {
                return Err(ErrorCode::HostRangeOutOfBounds);
            }
            if !fits_range(cmd.device_offset, cmd.nbytes, device_pool_bytes) {
                return Err(ErrorCode::DeviceRangeOutOfBounds);
            }
            Ok(ValidatedCommand::DevToHost {
                priority,
                host_offset: cmd.host_offset,
                device_offset: cmd.device_offset,
                nbytes: cmd.nbytes,
                epoch: cmd.epoch,
                completion_slot,
                signal_value: cmd.signal_value,
            })
        }
    }
}

/// Decode a packed little-endian extent directory (`[u32 seg, u32 reserved, u64 offset, u64 nbytes]`)
/// and validate every entry against resolved `(file_index, segment_base_offset, segment_nbytes)`.
pub fn decode_extent_directory(
    directory_bytes: &[u8],
    segments: &[(u32, u64, u64)],
    alignment: u32,
) -> std::result::Result<Vec<ExtentEntry>, String> {
    if alignment < MIN_ALIGNMENT || !alignment.is_power_of_two() {
        return Err(format!("invalid async transfer alignment {alignment}"));
    }
    if directory_bytes.len() % EXTENT_ENTRY_BYTES != 0 {
        return Err(format!(
            "extent directory length {} is not a multiple of {EXTENT_ENTRY_BYTES}",
            directory_bytes.len()
        ));
    }
    let count = directory_bytes.len() / EXTENT_ENTRY_BYTES;
    let mut entries = Vec::with_capacity(count);
    let seg_count = u32::try_from(segments.len())
        .map_err(|_| "extent segment count exceeds u32".to_string())?;
    let align_mask = (alignment as u64) - 1;
    for index in 0..count {
        let base = index * EXTENT_ENTRY_BYTES;
        let seg_idx = u32::from_le_bytes(directory_bytes[base..base + 4].try_into().unwrap());
        let reserved = u32::from_le_bytes(directory_bytes[base + 4..base + 8].try_into().unwrap());
        let rel_offset =
            u64::from_le_bytes(directory_bytes[base + 8..base + 16].try_into().unwrap());
        let nbytes = u64::from_le_bytes(directory_bytes[base + 16..base + 24].try_into().unwrap());
        if reserved != 0 {
            return Err(format!(
                "extent {index} has nonzero reserved field {reserved}"
            ));
        }
        let &(file_index, seg_base_offset, seg_nbytes) = segments
            .get(seg_idx as usize)
            .ok_or_else(|| format!("extent {index} references missing segment {seg_idx}"))?;
        if !validate_extent_entry(seg_idx, seg_count, rel_offset, nbytes, seg_nbytes, alignment) {
            return Err(format!(
                "extent {index} (seg={seg_idx}, offset={rel_offset}, nbytes={nbytes}) violates segment bounds or {alignment}-byte alignment"
            ));
        }
        let abs_offset = seg_base_offset
            .checked_add(rel_offset)
            .ok_or_else(|| format!("extent {index} absolute file offset overflow"))?;
        if (abs_offset & align_mask) != 0 {
            return Err(format!(
                "extent {index} absolute file offset {abs_offset} is not {alignment}-byte aligned"
            ));
        }
        entries.push(ExtentEntry {
            file_index,
            offset: abs_offset,
            nbytes,
        });
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_header_and_command_layouts_match_abi_v1() {
        assert_eq!(std::mem::size_of::<ControlHeader>(), HEADER_BYTES);
        assert_eq!(std::mem::align_of::<ControlHeader>(), 64);
        assert_eq!(std::mem::offset_of!(ControlHeader, cmd_tail), 64);
        assert_eq!(std::mem::offset_of!(ControlHeader, cmd_head), 128);
        assert_eq!(std::mem::offset_of!(ControlHeader, submitted_cmds), 192);
        assert_eq!(std::mem::size_of::<TransferCommand>(), COMMAND_BYTES);
        assert_eq!(std::mem::align_of::<TransferCommand>(), 64);
    }

    #[test]
    fn validate_command_enforces_bounds_alignment_and_bounce_slots() {
        let extents = [ExtentEntry {
            file_index: 0,
            offset: 4096,
            nbytes: 8192,
        }];
        let mut cmd = TransferCommand {
            opcode: Opcode::DiskToHost as u32,
            priority: Priority::Warm as u32,
            extent_id: 0,
            completion_slot: 3,
            host_offset: 4096,
            device_offset: 0,
            nbytes: 0,
            epoch: 7,
            signal_value: 99,
            _reserved: 0,
        };
        assert!(matches!(
            validate_command(&cmd, &extents, 16384, 16384, 8, 4096, 8192),
            Ok(ValidatedCommand::DiskToHost { .. })
        ));
        // Unaligned host offset rejected for direct I/O.
        cmd.host_offset = 512;
        assert_eq!(
            validate_command(&cmd, &extents, 16384, 16384, 8, 4096, 8192),
            Err(ErrorCode::UnalignedOffsetOrLength)
        );
        // Overflowing host range rejected.
        cmd.host_offset = u64::MAX - 4095;
        assert_eq!(
            validate_command(&cmd, &extents, 16384, 16384, 8, 4096, 8192),
            Err(ErrorCode::HostRangeOutOfBounds)
        );
        // Fused DiskToDev with bounce sentinel allowed even with zero host pool.
        let fused = TransferCommand {
            opcode: Opcode::DiskToDev as u32,
            priority: Priority::Demand as u32,
            extent_id: 0,
            completion_slot: 0,
            host_offset: BOUNCE_HOST_OFFSET,
            device_offset: 4096,
            nbytes: 8192,
            epoch: 1,
            signal_value: 42,
            _reserved: 0,
        };
        assert!(matches!(
            validate_command(&fused, &extents, 0, 16384, 8, 4096, 8192),
            Ok(ValidatedCommand::DiskToDev {
                host_offset: None,
                ..
            })
        ));
        // Rejected when extent exceeds bounce slot capacity.
        assert_eq!(
            validate_command(&fused, &extents, 0, 16384, 8, 4096, 4096),
            Err(ErrorCode::HostRangeOutOfBounds)
        );
        // Reserved error-sentinel bit in signal_value is rejected when a completion slot is used.
        let mut bad_sig = fused;
        bad_sig.signal_value = COMPLETION_ERROR_BIT | 1;
        assert_eq!(
            validate_command(&bad_sig, &extents, 0, 16384, 8, 4096, 8192),
            Err(ErrorCode::InvalidSignalValue)
        );
        // Ignored when NO_COMPLETION_SLOT is selected.
        bad_sig.completion_slot = NO_COMPLETION_SLOT;
        assert!(validate_command(&bad_sig, &extents, 0, 16384, 8, 4096, 8192).is_ok());
        assert_eq!(
            completion_error_sentinel(ErrorCode::IoFailure),
            COMPLETION_ERROR_BIT | (ErrorCode::IoFailure as u64)
        );
        assert_eq!(
            completion_error_sentinel(ErrorCode::CudaFailure),
            COMPLETION_ERROR_BIT | (ErrorCode::CudaFailure as u64)
        );
        let all_codes = [
            (0, ErrorCode::Ok, false),
            (1, ErrorCode::InvalidOpcode, false),
            (2, ErrorCode::InvalidPriority, false),
            (3, ErrorCode::ExtentOutOfRange, false),
            (4, ErrorCode::CompletionSlotOutOfRange, false),
            (5, ErrorCode::UnalignedOffsetOrLength, false),
            (6, ErrorCode::HostRangeOutOfBounds, false),
            (7, ErrorCode::DeviceRangeOutOfBounds, false),
            (8, ErrorCode::LengthMismatch, false),
            (9, ErrorCode::IoFailure, true),
            (10, ErrorCode::CudaFailure, true),
            (11, ErrorCode::RingOverrun, true),
            (12, ErrorCode::InvalidSignalValue, false),
        ];
        for (raw, expected, is_fatal) in all_codes {
            assert_eq!(ErrorCode::from_u32(raw), Some(expected));
            assert_eq!(expected as u32, raw);
            assert_eq!(expected.is_fatal_transfer_fault(), is_fatal);
        }
        assert_eq!(ErrorCode::from_u32(13), None);
        assert_eq!(ErrorCode::from_u32(u32::MAX), None);
        // DevToHost enforces nonzero length, host bounds, device bounds, and signal_value bit 63.
        let mut d2h = TransferCommand {
            opcode: Opcode::DevToHost as u32,
            priority: Priority::Warm as u32,
            extent_id: 0,
            completion_slot: 2,
            host_offset: 4096,
            device_offset: 8192,
            nbytes: 4096,
            epoch: 3,
            signal_value: 77,
            _reserved: 0,
        };
        assert!(matches!(
            validate_command(&d2h, &extents, 16384, 16384, 8, 4096, 8192),
            Ok(ValidatedCommand::DevToHost {
                priority: Priority::Warm,
                host_offset: 4096,
                device_offset: 8192,
                nbytes: 4096,
                ..
            })
        ));
        d2h.nbytes = 0;
        assert_eq!(
            validate_command(&d2h, &extents, 16384, 16384, 8, 4096, 8192),
            Err(ErrorCode::LengthMismatch)
        );
        d2h.nbytes = 4096;
        d2h.host_offset = 16384;
        assert_eq!(
            validate_command(&d2h, &extents, 16384, 16384, 8, 4096, 8192),
            Err(ErrorCode::HostRangeOutOfBounds)
        );
        d2h.host_offset = 4096;
        d2h.device_offset = 16384;
        assert_eq!(
            validate_command(&d2h, &extents, 16384, 16384, 8, 4096, 8192),
            Err(ErrorCode::DeviceRangeOutOfBounds)
        );
    }

    #[test]
    fn decode_extent_directory_checks_alignment_and_bounds() {
        let mut dir = Vec::new();
        dir.extend_from_slice(&0u32.to_le_bytes());
        dir.extend_from_slice(&0u32.to_le_bytes());
        dir.extend_from_slice(&4096u64.to_le_bytes());
        dir.extend_from_slice(&8192u64.to_le_bytes());
        let ok = decode_extent_directory(&dir, &[(2, 4096, 16384)], 4096).unwrap();
        assert_eq!(
            ok,
            vec![ExtentEntry {
                file_index: 2,
                offset: 8192,
                nbytes: 8192,
            }]
        );
        // Unaligned segment base fails even if relative offset is aligned.
        assert!(decode_extent_directory(&dir, &[(2, 512, 16384)], 4096).is_err());
        // Out-of-bounds length fails.
        assert!(decode_extent_directory(&dir, &[(2, 4096, 8192)], 4096).is_err());
    }
}
