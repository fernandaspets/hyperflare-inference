/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Stateless, domain-agnostic asynchronous byte-copy engine between authenticated core extents,
//! a runtime-sized pinned host byte pool, and a device byte pool.

pub mod io_backend;
#[cfg(kani)]
mod kani_proofs;
#[cfg(test)]
mod lifecycle_tests;
pub mod ring;
pub mod scheduler;
#[cfg(feature = "runtime-core")]
pub mod worker;

pub use ring::{
    ABI_VERSION, BOUNCE_HOST_OFFSET, COMMAND_BYTES, COMPLETION_ERROR_BIT, ChannelState,
    ControlHeader, EXTENT_ENTRY_BYTES, ErrorCode, ExtentEntry, FLAG_DEVICE_COMPLETIONS,
    FLAG_STREAM_WRITE_VALUE64, HEADER_BYTES, MAX_RING_CAPACITY, MIN_ALIGNMENT, MIN_RING_CAPACITY,
    NO_COMPLETION_SLOT, Opcode, Priority, TransferCommand, ValidatedCommand,
    completion_error_sentinel, decode_extent_directory, host_completions_offset,
    required_control_bytes, resolve_pool_bytes, validate_channel_health,
    validate_channel_health_paused, validate_command, validate_control_layout,
    validate_extent_entry,
};
pub use scheduler::{CompletionNotice, InflightDma, InflightIo, OpId, QueuedOp, TransferScheduler};
#[cfg(feature = "runtime-core")]
pub use worker::{AsyncTransferRuntime, AsyncTransferSnapshot, ChannelConfig};
