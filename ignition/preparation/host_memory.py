# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Physical-memory budgets for preparation workers and kernel tuning."""

import ctypes
import gc
import os
import re
from pathlib import Path

_WORKER_BYTES = 2 << 30
# Conservative concurrency estimate; complete-forward tracing can outgrow kernel tuning workers.
FORWARD_WORKER_BYTES = 32 << 30
_HEADROOM_BYTES = 8 << 30
# Kernel modules and temporary compiler objects retained by each tuning rank.
_TUNING_GROWTH_BYTES = 1 << 30
# Linux unified-memory SoCs with <= 16 GiB DRAM (e.g. 8-16 GiB Jetson Orin) use scaled host
# budgets; > 16 GiB integrated hosts, Windows WDDM iGPUs, and discrete GPUs use the full budgets
# above. On 8 GiB Orin Nano (7.37 GiB MemTotal), a spawned PyTorch+CUDA worker used 605 MiB RSS
# (485 MiB torch import + 120 MiB CUDA context) and 1000 MiB VmHWM (930 MiB MemAvailable delta)
# on a single-op Inductor compile.
SMALL_INTEGRATED_MEMORY_BYTES = 16 << 30
_SMALL_INTEGRATED_HEADROOM_BYTES = 128 << 20
_SMALL_INTEGRATED_TUNING_GROWTH_BYTES = 128 << 20
_SMALL_INTEGRATED_WORKER_BYTES = 1 << 30
# Host memory a preparing process holds for each compiled forward it restores to warm and capture:
# its generated module and kernel launchers. On GB10, both GLM TP2 ranks grew 3.47-3.50 GB (62 MiB
# per forward) from KV allocation through loading 56 forwards, warmup and capturing 80 graphs.
COMPILED_FORWARD_BYTES = 80 << 20


def is_small_integrated_memory(total_bytes: int) -> bool:
    """Whether a Linux integrated GPU's total DRAM falls in the <= 16 GiB small-SoC tier."""
    # Windows WDDM reports ~50% of system RAM as GPU total, so a 32 GiB laptop can report <= 16 GiB.
    return os.name != "nt" and total_bytes <= SMALL_INTEGRATED_MEMORY_BYTES


def _integrated_tuning_budget(total_bytes: int) -> tuple[int, int, int]:
    """Return (os_headroom, tuning_growth, worker_bytes) for an integrated GPU of total_bytes."""
    if is_small_integrated_memory(total_bytes):
        return (
            _SMALL_INTEGRATED_HEADROOM_BYTES,
            _SMALL_INTEGRATED_TUNING_GROWTH_BYTES,
            _SMALL_INTEGRATED_WORKER_BYTES,
        )
    return (_HEADROOM_BYTES, _TUNING_GROWTH_BYTES, _WORKER_BYTES)


def cpu_workers(requested=None, *, pools=1):
    """Divide a host's compiler process budget among its preparation ranks."""
    if requested is not None and (type(requested) is not int or requested < 1):
        raise ValueError("compile workers must be a positive integer")
    if type(pools) is not int or pools < 1:
        raise ValueError("compiler pool count must be positive")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    budget = available if requested is None else requested
    if requested is not None and budget < pools:
        raise ValueError(f"compile workers must provide at least one process for each of {pools} local ranks")
    return max(1, budget // pools)


def release_unused(*, generation=2):
    """Collect preparation temporaries and release unused glibc arenas on Linux."""
    # Keep the 8 GiB threshold so <= 16 GiB integrated hosts escalate to gen-2 GC whenever
    # available memory is below 8 GiB (always on 8 GiB SoCs) against promoted tensor cycles.
    if generation == 0 and available_bytes() < _HEADROOM_BYTES:
        generation = 2
    gc.collect(generation)
    if os.name == "nt":
        return
    trim = ctypes.CDLL(None).malloc_trim
    trim.argtypes = (ctypes.c_size_t,)
    trim.restype = ctypes.c_int
    trim(0)


_CGROUP_RECLAIMABLE_STAT_KEYS = frozenset({"inactive_file", "file_dirty", "file_writeback"})


def _cgroup_reclaimable_file_bytes(directory: Path) -> int:
    """Clean inactive file-backed page cache reclaimable under a cgroup-v2 directory."""
    try:
        text = (directory / "memory.stat").read_text()
    except FileNotFoundError:
        return 0
    stats: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts or parts[0] not in _CGROUP_RECLAIMABLE_STAT_KEYS:
            continue
        if len(parts) != 2:
            raise ValueError(f"invalid cgroup memory.stat entry: {line!r}")
        value = int(parts[1])
        if value < 0:
            raise ValueError(f"negative cgroup memory.stat entry: {line!r}")
        stats[parts[0]] = value
    return max(
        0,
        stats.get("inactive_file", 0)
        - stats.get("file_dirty", 0)
        - stats.get("file_writeback", 0),
    )


def _cgroup_available_bytes(cgroups=Path("/proc/self/cgroup"), mounts=Path("/proc/self/mountinfo")):
    """Remaining memory under every visible finite cgroup-v2 ancestor limit.

    Each ancestor's hierarchical ``memory.current`` is reduced by clean reclaimable
    ``inactive_file`` bytes (``inactive_file - file_dirty - file_writeback`` clamped at
    zero) when ``memory.stat`` is present, matching non-swap-backed cache that the kernel
    can evict without swapping.
    """
    group = next((Path(line.split(":", 2)[2]) for line in cgroups.read_text().splitlines()
                  if line.startswith("0::")), None)
    if group is None:
        return None
    remaining = []
    for line in mounts.read_text().splitlines():
        location, filesystem = line.split(" - ", 1)
        if filesystem.split()[0] != "cgroup2":
            continue
        fields = location.split()
        root, mount = (Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value))
                       for value in fields[3:5])
        if not group.is_relative_to(root):
            continue
        directory = mount / group.relative_to(root)
        while True:
            try:
                limit = (directory / "memory.max").read_text().strip()
                if limit != "max":
                    limit_bytes = int(limit)
                    used = int((directory / "memory.current").read_text())
                    working_set = max(0, used - _cgroup_reclaimable_file_bytes(directory))
                    remaining.append(max(0, limit_bytes - working_set))
            except FileNotFoundError:
                pass
            if directory == mount:
                break
            directory = directory.parent
    return min(remaining, default=None)


def available_bytes():
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
                (name, ctypes.c_uint64) for name in (
                    "total_physical", "available_physical", "total_page_file",
                    "available_page_file", "total_virtual", "available_virtual", "extended_virtual")]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        if not kernel.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return status.available_physical
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            remaining = _cgroup_available_bytes()
            return available if remaining is None else min(available, remaining)
    raise RuntimeError("Linux MemAvailable is required to size preparation workers")


def device_memory_info(device):
    """Report allocatable physical memory, including reclaimable RAM on integrated GPUs."""
    import torch

    free, total = torch.cuda.mem_get_info(device)
    if os.name != "nt" and torch.cuda.get_device_properties(device).is_integrated:
        free = min(total, available_bytes())
    return free, total


def virtual_device_memory(device, group=None, *, tuning_replica=None):
    """Use one device-memory extent for corresponding TP and tuning layouts.

    CUDA can report slightly different total bytes on otherwise identical GPUs.
    Reserve matching virtual cache shapes before constructing kernel declarations;
    physical preparation backing and runtime cache sizing remain independent.
    Call once per rank, before allocating its model cache ranges.
    """
    from .rank_group import minimum_across_ranks

    total = device_memory_info(device)[1]
    if tuning_replica is None:
        return minimum_across_ranks(total, group)
    from datetime import timedelta
    import torch.distributed as dist

    role = tuning_replica
    rank = 0 if group is None else dist.get_rank(group)
    store = dist.FileStore(role.rendezvous + '.device-memory', role.processes)
    store.set_timeout(timedelta(minutes=10))
    store.set(str(role.index * role.tensor_parallel + rank), str(total))
    keys = [str(member) for member in range(role.processes)]
    store.wait(keys)
    return min(int(store.get(key)) for key in keys)


def worker_limit(limit, *, pools=1, available=None, device_bytes=0, headroom_bytes=0):
    """Estimate a worker cap from RAM after headroom, with at least one worker per pool."""
    if limit <= 0 or pools <= 0 or device_bytes < 0 or headroom_bytes < 0:
        raise ValueError("compiler and pool limits must be positive; device bytes and headroom must be nonnegative")
    available = available_bytes() if available is None else available
    headroom = max(_HEADROOM_BYTES, headroom_bytes)
    worker_bytes = _WORKER_BYTES + device_bytes
    capacity = (available - headroom) // (pools * worker_bytes)
    return min(limit, max(1, capacity))


def candidate_scratch_limit(device, *, pools=1, headroom_bytes=0, pending_persistent_bytes=0):
    """Leave physical memory for tuning fixtures, modules, and pending plan storage."""
    import torch

    available, total = device_memory_info(device)
    if torch.cuda.get_device_properties(device).is_integrated:
        if os.name == "nt":
            available = min(available, available_bytes())
        os_headroom, growth, _ = _integrated_tuning_budget(total)
        available = (available - max(os_headroom, headroom_bytes)) // pools
    else:
        growth = _TUNING_GROWTH_BYTES
        available -= headroom_bytes
    return max(0, available - growth - pending_persistent_bytes)


def tuning_limits(device, workers, *, pools=1, headroom_bytes=0, race_budget=None):
    """Size compiler pools and candidate races against their physical memory supply."""
    import torch

    if not torch.cuda.get_device_properties(device).is_integrated:
        free = device_memory_info(device)[0]
        # Candidate fixtures and loaded modules grow after reserving the kernel scratch arena.
        # Bound each device independently; compiler processes still share the host RAM budget.
        usable = free - headroom_bytes - _TUNING_GROWTH_BYTES
        race = max(1, usable // 4)
        if race_budget is not None:
            race = min(race, race_budget)
        return worker_limit(workers, pools=pools) if workers else 0, race
    available, total = device_memory_info(device)
    if os.name == "nt":
        available = min(available, available_bytes())
    os_headroom, growth, worker_bytes = _integrated_tuning_budget(total)
    headroom = max(os_headroom, headroom_bytes)
    usable = (available - headroom) // pools - growth
    if usable <= 0:
        raise MemoryError(f"kernel tuning needs more than {(headroom + pools * growth) >> 20} MiB "
                          f"available shared memory; found {available >> 20} MiB")
    race = max(1, usable // 4)
    if race_budget is not None:
        race = min(race, race_budget)
    return min(workers, (usable - race) // worker_bytes), race


def release_page_cache(paths) -> None:
    """Drop files' clean pages from the page cache once their contents have been loaded.

    An integrated GPU's free memory excludes reclaimable page cache, so checkpoint pages
    read while loading weights would otherwise count against tuning, graphs and KV pages.
    """
    # Windows checkpoint reads bypass the filesystem cache.
    if os.name == "nt":
        return
    from .checkpoint_source import source_for

    for path in paths:
        if source_for(path) is not None:
            continue
        with open(path, "rb") as file:
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
