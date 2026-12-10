# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify canonical C++ AsyncTransfer ABI v1 header matches Helios Rust ring definitions."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from ignition.components import async_transfer


def test_async_transfer_header_compiles_and_matches_rust_abi(tmp_path: Path):
    header = async_transfer.header_path()
    assert header.is_file(), f"missing canonical header {header}"
    assert async_transfer.include_dir().is_dir()

    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("C++ compiler unavailable for AsyncTransfer header ABI check")

    probe = tmp_path / "abi_probe.cpp"
    probe.write_text(
        """
#include <async_transfer_abi.h>
#include <cassert>
#include <cstddef>

int main() {
    using namespace flare::async_transfer;
    static_assert(ABI_VERSION == 1);
    static_assert(HEADER_BYTES == 256);
    static_assert(COMMAND_BYTES == 64);
    static_assert(EXTENT_ENTRY_BYTES == 24);
    static_assert(OPCODE_DISK_TO_HOST == 1);
    static_assert(OPCODE_HOST_TO_DEV == 2);
    static_assert(OPCODE_DISK_TO_DEV == 3);
    static_assert(OPCODE_CANCEL_EPOCH == 4);
    static_assert(OPCODE_DEV_TO_HOST == 5);
    static_assert(PRIO_DEMAND == 0 && PRIO_PREFETCH == 1 && PRIO_WARM == 2);
    static_assert(STATE_IDLE == 0 && STATE_RUNNING == 1 && STATE_DRAINING == 2 &&
                  STATE_STOPPED == 3 && STATE_FAILED_DRAIN == 4);
    static_assert(FLAG_DEVICE_COMPLETIONS == 1u);
    static_assert(FLAG_STREAM_WRITE_VALUE64 == 2u);
    static_assert(NO_COMPLETION_SLOT == 0xffffffffu);
    static_assert(BOUNCE_HOST_OFFSET == 0xffffffffffffffffULL);
    static_assert(COMPLETION_ERROR_BIT == (1ULL << 63));
    static_assert(sizeof(ControlHeader) == 256);
    static_assert(offsetof(ControlHeader, device_pool_base) == 24);
    static_assert(offsetof(ControlHeader, device_completions_base) == 48);
    static_assert(offsetof(ControlHeader, cmd_tail) == 64);
    static_assert(offsetof(ControlHeader, active_epoch) == 72);
    static_assert(offsetof(ControlHeader, cmd_head) == 128);
    static_assert(offsetof(ControlHeader, worker_state) == 136);
    static_assert(offsetof(ControlHeader, last_error) == 140);
    static_assert(offsetof(ControlHeader, submitted_cmds) == 192);
    static_assert(offsetof(ControlHeader, active_inflight) == 248);
    static_assert(sizeof(TransferCommand) == 64);
    return 0;
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / "abi_probe"
    subprocess.run(
        [cxx, "-std=c++17", f"-I{async_transfer.include_dir()}", str(probe), "-o", str(binary)],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
