// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

// Canonical Helios AsyncTransfer ABI v1 layout shared between
// `helios/src/async_transfer/ring.rs` and captured CUDA offload kernels.
#pragma once

#include <cstddef>
#include <cstdint>

namespace flare {
namespace async_transfer {

constexpr uint32_t ABI_VERSION = 1;
constexpr size_t HEADER_BYTES = 256;
constexpr size_t COMMAND_BYTES = 64;
constexpr size_t EXTENT_ENTRY_BYTES = 24;

constexpr uint32_t MIN_RING_CAPACITY = 16;
constexpr uint32_t MAX_RING_CAPACITY = 4096;
constexpr uint32_t MIN_ALIGNMENT = 4096;

constexpr uint32_t OPCODE_DISK_TO_HOST = 1;
constexpr uint32_t OPCODE_HOST_TO_DEV = 2;
constexpr uint32_t OPCODE_DISK_TO_DEV = 3;
constexpr uint32_t OPCODE_CANCEL_EPOCH = 4;
constexpr uint32_t OPCODE_DEV_TO_HOST = 5;

constexpr uint32_t PRIO_DEMAND = 0;
constexpr uint32_t PRIO_PREFETCH = 1;
constexpr uint32_t PRIO_WARM = 2;

constexpr uint32_t STATE_IDLE = 0;
constexpr uint32_t STATE_RUNNING = 1;
constexpr uint32_t STATE_DRAINING = 2;
constexpr uint32_t STATE_STOPPED = 3;
constexpr uint32_t STATE_FAILED_DRAIN = 4;

constexpr uint32_t FLAG_DEVICE_COMPLETIONS = 1u << 0;
constexpr uint32_t FLAG_STREAM_WRITE_VALUE64 = 1u << 1;

constexpr uint32_t NO_COMPLETION_SLOT = 0xffffffffu;
constexpr uint64_t BOUNCE_HOST_OFFSET = 0xffffffffffffffffULL;
constexpr uint64_t COMPLETION_ERROR_BIT = 1ULL << 63;

struct alignas(64) ControlHeader {
    // Cache line 0 (bytes 0..64): immutable startup geometry written by Helios before tuning graphs run.
    uint32_t abi_version;
    uint32_t flags;
    uint32_t ring_capacity;
    uint32_t completion_slots;
    uint32_t extent_count;
    uint32_t alignment;
    uint64_t device_pool_base;
    uint64_t device_pool_bytes;
    uint64_t host_pool_bytes;
    uint64_t device_completions_base;
    uint64_t _pad0;
    // Cache line 1 (bytes 64..128): GPU producer doorbells.
    uint64_t cmd_tail;
    uint64_t active_epoch;
    uint64_t _pad1[6];
    // Cache line 2 (bytes 128..192): host consumer progress and lifecycle state.
    uint64_t cmd_head;
    uint32_t worker_state;
    uint32_t last_error;
    uint64_t _pad2[6];
    // Cache line 3 (bytes 192..256): lock-free host telemetry counters.
    uint64_t submitted_cmds;
    uint64_t completed_cmds;
    uint64_t canceled_cmds;
    uint64_t rejected_cmds;
    uint64_t bytes_disk_to_host;
    uint64_t bytes_host_to_dev;
    uint64_t bytes_disk_to_dev;
    uint64_t active_inflight;
};
static_assert(sizeof(ControlHeader) == HEADER_BYTES, "ControlHeader ABI size mismatch");
static_assert(offsetof(ControlHeader, cmd_tail) == 64, "ControlHeader::cmd_tail offset mismatch");
static_assert(offsetof(ControlHeader, cmd_head) == 128, "ControlHeader::cmd_head offset mismatch");
static_assert(offsetof(ControlHeader, submitted_cmds) == 192, "ControlHeader::submitted_cmds offset mismatch");

struct alignas(64) TransferCommand {
    uint32_t opcode;
    uint32_t priority;
    uint32_t extent_id;
    uint32_t completion_slot;
    uint64_t host_offset;
    uint64_t device_offset;
    uint64_t nbytes;
    uint64_t epoch;
    uint64_t signal_value;
    uint64_t _reserved;
};
static_assert(sizeof(TransferCommand) == COMMAND_BYTES, "TransferCommand ABI size mismatch");
static_assert(offsetof(TransferCommand, opcode) == 0, "TransferCommand::opcode offset mismatch");
static_assert(offsetof(TransferCommand, priority) == 4, "TransferCommand::priority offset mismatch");
static_assert(offsetof(TransferCommand, extent_id) == 8, "TransferCommand::extent_id offset mismatch");
static_assert(offsetof(TransferCommand, completion_slot) == 12, "TransferCommand::completion_slot offset mismatch");
static_assert(offsetof(TransferCommand, host_offset) == 16, "TransferCommand::host_offset offset mismatch");
static_assert(offsetof(TransferCommand, device_offset) == 24, "TransferCommand::device_offset offset mismatch");
static_assert(offsetof(TransferCommand, nbytes) == 32, "TransferCommand::nbytes offset mismatch");
static_assert(offsetof(TransferCommand, epoch) == 40, "TransferCommand::epoch offset mismatch");
static_assert(offsetof(TransferCommand, signal_value) == 48, "TransferCommand::signal_value offset mismatch");
static_assert(offsetof(TransferCommand, _reserved) == 56, "TransferCommand::_reserved offset mismatch");

}  // namespace async_transfer
}  // namespace flare
