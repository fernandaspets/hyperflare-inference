# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Canonical Helios AsyncTransfer ABI v1 constants and C++/CUDA header path."""

from __future__ import annotations

from pathlib import Path

ABI_VERSION = 1
HEADER_BYTES = 256
COMMAND_BYTES = 64
EXTENT_ENTRY_BYTES = 24
MIN_RING_CAPACITY = 16
MAX_RING_CAPACITY = 4096
MIN_ALIGNMENT = 4096

OPCODE_DISK_TO_HOST = 1
OPCODE_HOST_TO_DEV = 2
OPCODE_DISK_TO_DEV = 3
OPCODE_CANCEL_EPOCH = 4
OPCODE_DEV_TO_HOST = 5

PRIO_DEMAND = 0
PRIO_PREFETCH = 1
PRIO_WARM = 2

STATE_IDLE = 0
STATE_RUNNING = 1
STATE_DRAINING = 2
STATE_STOPPED = 3
STATE_FAILED_DRAIN = 4

FLAG_DEVICE_COMPLETIONS = 1 << 0
FLAG_STREAM_WRITE_VALUE64 = 1 << 1

NO_COMPLETION_SLOT = 0xFFFFFFFF
BOUNCE_HOST_OFFSET = 0xFFFFFFFFFFFFFFFF
COMPLETION_ERROR_BIT = 1 << 63


def include_dir() -> Path:
    """Return the directory containing ``async_transfer_abi.h``."""
    return Path(__file__).resolve().parent / "csrc"


def header_path() -> Path:
    """Return the path to the canonical ``async_transfer_abi.h`` header."""
    return include_dir() / "async_transfer_abi.h"


__all__ = [
    "ABI_VERSION",
    "BOUNCE_HOST_OFFSET",
    "COMMAND_BYTES",
    "COMPLETION_ERROR_BIT",
    "EXTENT_ENTRY_BYTES",
    "FLAG_DEVICE_COMPLETIONS",
    "FLAG_STREAM_WRITE_VALUE64",
    "HEADER_BYTES",
    "MAX_RING_CAPACITY",
    "MIN_ALIGNMENT",
    "MIN_RING_CAPACITY",
    "NO_COMPLETION_SLOT",
    "OPCODE_CANCEL_EPOCH",
    "OPCODE_DEV_TO_HOST",
    "OPCODE_DISK_TO_DEV",
    "OPCODE_DISK_TO_HOST",
    "OPCODE_HOST_TO_DEV",
    "PRIO_DEMAND",
    "PRIO_PREFETCH",
    "PRIO_WARM",
    "STATE_DRAINING",
    "STATE_FAILED_DRAIN",
    "STATE_IDLE",
    "STATE_RUNNING",
    "STATE_STOPPED",
    "header_path",
    "include_dir",
]
