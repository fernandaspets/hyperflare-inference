# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Aggregate compiler concurrency beside mapped model storage."""

import pytest
from types import SimpleNamespace

from ignition.preparation import host_memory
from ignition.preparation.host_memory import worker_limit


def _cgroup_files(tmp_path, *, group="/tenant/ranks/job", mount_root="/tenant", limits=None, stats=None):
    mount = tmp_path / "cgroup mount"
    mount.mkdir()
    for name, (maximum, current) in (limits or {}).items():
        directory = mount / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "memory.max").write_text(str(maximum))
        (directory / "memory.current").write_text(str(current))
    for name, content in (stats or {}).items():
        directory = mount / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "memory.stat").write_text(content)
    cgroups, mounts = tmp_path / "cgroup", tmp_path / "mountinfo"
    cgroups.write_text(f"0::{group}\n")
    escaped = str(mount).replace(" ", r"\040")
    mounts.write_text(f"42 1 0:7 {mount_root} {escaped} rw - cgroup2 cgroup rw\n")
    return cgroups, mounts


def test_cgroup_memory_uses_tightest_remaining_ancestor_allowance(tmp_path):
    files = _cgroup_files(tmp_path, limits={"": (1000, 700), "ranks": (700, 500),
                                          "ranks/job": ("max", 100)})
    assert host_memory._cgroup_available_bytes(*files) == 200


@pytest.mark.parametrize(
    ("maximum", "current", "stat_text", "expected"),
    [
        # Clean inactive file cache is credited; active_file and shmem are not.
        (1000, 950, "anon 200\nactive_file 250\nshmem 150\ninactive_file 350\n", 400),
        # Dirty and writeback file bytes reduce the credited inactive_file total.
        (1000, 950, "inactive_file 400\nfile_dirty 100\nfile_writeback 50\n", 300),
        # Dirty/writeback exceeding inactive_file clamps reclaimable credit at zero.
        (1000, 950, "inactive_file 100\nfile_dirty 120\nfile_writeback 30\n", 50),
        # Skew between non-atomic memory.current and memory.stat reads never exceeds memory.max.
        (1000, 800, "inactive_file 1200\n", 1000),
        # Exceeded memory.current stays zero when clean cache does not bring working set under limit.
        (1000, 1100, "inactive_file 50\n", 0),
        # Exceeded memory.current recovers positive allowance once clean cache clears the limit.
        (1000, 1100, "inactive_file 300\n", 200),
        # Present memory.stat without inactive_file adds zero credit.
        (1000, 700, "anon 700\n", 300),
    ],
)
def test_cgroup_memory_credits_only_clean_inactive_file_cache(tmp_path, maximum, current, stat_text, expected):
    files = _cgroup_files(
        tmp_path,
        limits={"ranks/job": (maximum, current)},
        stats={"ranks/job": stat_text},
    )
    assert host_memory._cgroup_available_bytes(*files) == expected


def test_cgroup_memory_picks_tightest_ancestor_after_reclaimable_credit(tmp_path):
    files = _cgroup_files(
        tmp_path,
        limits={"": (1000, 920), "ranks": (700, 600), "ranks/job": ("max", 100)},
        stats={"": "inactive_file 500\n", "ranks": "inactive_file 150\nfile_dirty 50\n"},
    )
    # Root working set = 420 (remaining 580); parent working set = 500 (remaining 200).
    assert host_memory._cgroup_available_bytes(*files) == 200


@pytest.mark.parametrize("bad_stat", ["inactive_file 100 extra\n", "inactive_file -1\n", "file_dirty nan\n"])
def test_cgroup_memory_rejects_malformed_reclaimable_stat_entries(tmp_path, bad_stat):
    files = _cgroup_files(
        tmp_path,
        limits={"ranks/job": (1000, 500)},
        stats={"ranks/job": bad_stat},
    )
    with pytest.raises(ValueError):
        host_memory._cgroup_available_bytes(*files)


def test_available_bytes_and_forward_worker_admission_reflect_clean_cgroup_cache(tmp_path, monkeypatch):
    from pathlib import Path
    from ignition.preparation.compile_pool import CompilerResources, allocate_workers

    gib = 1 << 30
    files = _cgroup_files(
        tmp_path,
        limits={"ranks/job": (256 * gib, 252 * gib)},
        stats={"ranks/job": f"anon {52 * gib}\ninactive_file {200 * gib}\nfile_dirty {2 * gib}\n"},
    )
    read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda path, *args, **kwargs: (
            f"MemAvailable: {180 * (1 << 20)} kB\n"
            if str(path) == "/proc/meminfo"
            else read_text(path, *args, **kwargs)
        ),
    )
    real_cgroup_available = host_memory._cgroup_available_bytes
    monkeypatch.setattr(host_memory, "_cgroup_available_bytes", lambda: real_cgroup_available(*files))
    # Cgroup allowance is 202 GiB (working set 54 GiB), clamped to host MemAvailable (180 GiB).
    available = host_memory.available_bytes()
    assert available == 180 * gib
    resources = [CompilerResources(capacity=4, available=available, limit=8,
                                   worker_bytes=host_memory.FORWARD_WORKER_BYTES,
                                   headroom=host_memory._HEADROOM_BYTES) for _ in range(2)]
    assert sum(allocate_workers(resources, [4, 4], ["node0", "node0"])) == 5


@pytest.mark.parametrize("maximum,current,expected", [(1000, 500, 500), (1000, 1100, 0), ("max", 100, None)])
def test_cgroup_memory_handles_finite_unlimited_and_exceeded_limits(tmp_path, maximum, current, expected):
    files = _cgroup_files(tmp_path, limits={"ranks/job": (maximum, current)})
    assert host_memory._cgroup_available_bytes(*files) == expected


def test_cgroup_mount_for_unrelated_subtree_does_not_limit_process(tmp_path):
    files = _cgroup_files(tmp_path, mount_root="/other", limits={"": (1000, 900)})
    assert host_memory._cgroup_available_bytes(*files) is None


def test_cgroup_v1_does_not_supply_a_unified_memory_limit(tmp_path):
    cgroups, mounts = _cgroup_files(tmp_path)
    cgroups.write_text("4:memory:/tenant/ranks/job\n")
    assert host_memory._cgroup_available_bytes(cgroups, mounts) is None


@pytest.mark.parametrize("remaining,expected", [(None, 8192), (16384, 8192), (4096, 4096), (0, 0)])
def test_host_available_memory_is_bounded_by_cgroup_allowance(monkeypatch, remaining, expected):
    from pathlib import Path

    read_text = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, *args, **kwargs:
                        "MemAvailable: 8 kB\n" if str(path) == "/proc/meminfo" else read_text(path, *args, **kwargs))
    monkeypatch.setattr(host_memory, "_cgroup_available_bytes", lambda: remaining)
    assert host_memory.available_bytes() == expected


def test_loading_reclaims_promoted_cycles_when_host_headroom_is_low(monkeypatch):
    import gc
    import weakref

    class Owner:
        pass

    enabled = gc.isenabled()
    gc.disable()
    try:
        owner = Owner()
        owner.cycle = owner
        observer = weakref.ref(owner)
        gc.collect(0)
        del owner
        monkeypatch.setattr(host_memory, "available_bytes", lambda: 2 * host_memory._HEADROOM_BYTES)
        host_memory.release_unused(generation=0)
        assert observer() is not None
        monkeypatch.setattr(host_memory, "available_bytes", lambda: host_memory._HEADROOM_BYTES - 1)
        host_memory.release_unused(generation=0)
        assert observer() is None
    finally:
        if enabled:
            gc.enable()


def test_cpu_worker_budget_uses_affinity_and_is_shared_by_local_ranks(monkeypatch):
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(sched_getaffinity=lambda _: set(range(48))))
    assert host_memory.cpu_workers() == 48
    assert host_memory.cpu_workers(pools=4) == 12
    assert host_memory.cpu_workers(24, pools=4) == 6
    assert host_memory.cpu_workers(80, pools=4) == 20
    with pytest.raises(ValueError, match="one process"):
        host_memory.cpu_workers(2, pools=4)


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_cpu_worker_budgets_are_rejected(count):
    with pytest.raises(ValueError, match="positive integer"):
        host_memory.cpu_workers(count)


def test_cpu_worker_budget_without_affinity_uses_cpu_count(monkeypatch):
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(cpu_count=lambda: 24))
    assert host_memory.cpu_workers(pools=2) == 12


@pytest.mark.parametrize("pools", [1, 2, 4])
@pytest.mark.parametrize("gib", [16, 24, 64, 128])
def test_compiler_pools_leave_host_headroom(pools, gib):
    workers = worker_limit(8, pools=pools, available=gib << 30)
    assert 1 <= workers <= 8
    assert pools * workers * (2 << 30) + (8 << 30) <= gib << 30


@pytest.mark.parametrize("limit,pools,available", [
    (8, 4, 15 << 30),
    (1, 16, 19903 << 20),
    (8, 16, 19903 << 20),
    (8, 16, 7 << 30),
    (8, 16, 0),
])
def test_low_host_ram_keeps_one_compiler_per_pool(limit, pools, available):
    assert worker_limit(limit, pools=pools, available=available) == 1


def test_unified_memory_budgets_host_and_device_storage_together():
    assert worker_limit(8, available=24 << 30) == 8
    assert worker_limit(8, available=24 << 30, device_bytes=2 << 30) == 4
    assert worker_limit(8, pools=2, available=24 << 30, device_bytes=2 << 30) == 2
    assert worker_limit(8, available=11 << 30, device_bytes=2 << 30) == 1


@pytest.mark.parametrize("platform", ["posix", "nt"])
@pytest.mark.parametrize("available,expected", [(12 << 30, 12 << 30), (40 << 30, 32 << 30)])
def test_integrated_device_uses_available_ram(monkeypatch, available, expected, platform):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: available)
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name=platform))
    assert host_memory.device_memory_info("cuda:0") == (
        4 << 30 if platform == "nt" else expected, 32 << 30)


def test_windows_device_budget_includes_dedicated_memory_beyond_host_ram(monkeypatch):
    import torch

    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (105 << 30, 110 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 48 << 30)
    assert host_memory.device_memory_info("cuda:0") == (105 << 30, 110 << 30)
    workers, race = host_memory.tuning_limits("cuda:0", 8, headroom_bytes=8 << 30)
    assert workers * (2 << 30) + race + (1 << 30) + (8 << 30) <= 48 << 30


def test_discrete_device_budget_is_independent_of_host_ram(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (24 << 30, 32 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: pytest.fail("discrete VRAM must not use host capacity"))
    assert host_memory.device_memory_info("cuda:0") == (24 << 30, 32 << 30)


@pytest.mark.parametrize("pools", [1, 16])
def test_candidate_scratch_leaves_device_headroom_growth_and_pending_storage(monkeypatch, pools):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (5 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    assert host_memory.candidate_scratch_limit(0, pools=pools, headroom_bytes=1 << 30,
        pending_persistent_bytes=512 << 20) == 2560 << 20


def test_candidate_scratch_shares_integrated_memory_between_local_ranks(monkeypatch):
    import torch

    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (40 << 30, 121 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 40 << 30)
    assert host_memory.candidate_scratch_limit(0, pools=4, headroom_bytes=1 << 30,
        pending_persistent_bytes=512 << 20) == 6656 << 20


def test_candidate_scratch_never_spends_reserved_memory(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1 << 30, 96 << 30))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    assert host_memory.candidate_scratch_limit(0, headroom_bytes=1 << 30) == 0


@pytest.mark.parametrize("pools", [1, 2, 4])
@pytest.mark.parametrize("race_budget", [None, 1 << 20, 64 << 30])
def test_discrete_tuning_keeps_device_headroom_without_dividing_vram_across_ranks(
    monkeypatch, pools, race_budget
):
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 72 << 30)
    workers, race = host_memory.tuning_limits("cuda:0", 16, pools=pools,
        headroom_bytes=1 << 30, race_budget=race_budget)
    assert workers == min(16, 32 // pools)
    assert 0 < race <= 512 << 20
    assert 4 * race + (2 << 30) <= 4 << 30
    if race_budget is not None:
        assert race <= race_budget


def test_discrete_small_workloads_keep_a_positive_race_budget_without_workers(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (768 << 20, 24 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: pytest.fail("no compiler pool needs host RAM"))
    assert host_memory.tuning_limits("cuda:0", 0, headroom_bytes=1 << 30) == (0, 1)


@pytest.mark.parametrize("race_budget,expected_race", [(None, 512 << 20), (1 << 20, 1 << 20)])
def test_discrete_tuning_keeps_one_worker_per_rank_with_low_host_ram(monkeypatch, race_budget, expected_race):
    import torch

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (4 << 30, 96 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 19903 << 20)
    assert host_memory.tuning_limits("cuda:0", 1, pools=16,
        headroom_bytes=1 << 30, race_budget=race_budget) == (1, expected_race)


@pytest.mark.parametrize("pools", [1, 2, 4])
@pytest.mark.parametrize("headroom", [0, 16 << 30])
@pytest.mark.parametrize("race_budget", [None, 1 << 20, 64 << 30])
def test_tuning_races_and_compilers_share_one_ram_budget(monkeypatch, pools, headroom, race_budget):
    import torch

    available = 40 << 30
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (available, 121 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: available)
    workers, race = host_memory.tuning_limits("cuda:0", 8, pools=pools,
        headroom_bytes=headroom, race_budget=race_budget)
    assert workers > 0 and race > 0
    assert pools * (workers * (2 << 30) + race + (1 << 30)) + max(8 << 30, headroom) <= available
    if race_budget is not None:
        assert race <= race_budget
    if race_budget == 1 << 20:
        assert race == race_budget


@pytest.mark.parametrize("total_gib,pools,available_mib,headroom_mib,expected_scratch_mib,expected_workers", [
    # 8 GiB unified SoC with ~520 MiB free (e.g. Gemma 4 E4B): positive scratch; 0 extra workers
    # (TuningSession enforces at least 1 subprocess on integrated GPUs when workers are enabled).
    (7.37, 1, 520, 128, 264, 0),
    # 8 GiB unified SoC with ~1980 MiB free (e.g. Gemma 4 E2B): 1 tuning worker at 1 GiB/worker.
    (7.37, 1, 1980, 128, 1724, 1),
    # Exact 16 GiB boundary still uses the small-SoC tier (3840 - 960 = 2880 MiB -> 2 workers).
    (16, 1, 4096, 128, 3840, 2),
    # Multiple local pools divide available memory after the shared OS floor.
    (16, 2, 4096, 128, 1856, 1),
])
def test_small_integrated_tuning_and_scratch_scale_down(
    monkeypatch, total_gib, pools, available_mib, headroom_mib, expected_scratch_mib, expected_workers
):
    import torch

    available = available_mib << 20
    total = int(total_gib * (1 << 30))
    headroom = headroom_mib << 20
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (available, total))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: available)
    assert host_memory.candidate_scratch_limit(0, pools=pools, headroom_bytes=headroom) == expected_scratch_mib << 20
    workers, race = host_memory.tuning_limits("cuda:0", 8, pools=pools, headroom_bytes=headroom)
    assert workers == expected_workers
    assert race == (expected_scratch_mib << 20) // 4


@pytest.mark.parametrize("available_mib,headroom_mib", [
    # At or below 128 MiB OS floor + 128 MiB tuning growth (usable <= 0).
    (256, 0),
    # Explicit reserve/headroom is honored verbatim on small integrated SoCs.
    (1500, 1400),
])
def test_small_integrated_tuning_still_rejects_insufficient_memory_and_honors_explicit_headroom(
    monkeypatch, available_mib, headroom_mib
):
    import torch

    available = available_mib << 20
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (available, 8 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: available)
    assert host_memory.candidate_scratch_limit(0, headroom_bytes=headroom_mib << 20) == 0
    with pytest.raises(MemoryError, match="available shared memory"):
        host_memory.tuning_limits("cuda:0", 6, headroom_bytes=headroom_mib << 20)


def test_tuning_boundary_keeps_large_integrated_windows_and_16gib_discrete_unchanged(monkeypatch):
    import torch

    # > 16 GiB Linux integrated (even 1 byte above) keeps the 8 GiB OS floor and 1 GiB tuning growth.
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (8 << 30, (16 << 30) + 1))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 8 << 30)
    with pytest.raises(MemoryError, match="9216 MiB"):
        host_memory.tuning_limits("cuda:0", 8)

    # Windows WDDM iGPU reporting <= 16 GiB GPU budget keeps the full 8 GiB OS floor and 1 GiB growth.
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (8 << 30, 16 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 8 << 30)
    with pytest.raises(MemoryError, match="9216 MiB"):
        host_memory.tuning_limits("cuda:0", 8)

    # 16 GiB discrete GPU keeps the 1 GiB discrete tuning growth unchanged.
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(is_integrated=False))
    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (2 << 30, 16 << 30))
    assert host_memory.candidate_scratch_limit(0, headroom_bytes=512 << 20) == 512 << 20


@pytest.mark.parametrize(
    ("requested_workers", "default_workers", "expected_configured", "expected_final"),
    [
        (None, 4, [None, 1], 1),
        (None, 0, [None], 0),
        (4, 4, [4, 1], 1),
    ],
)
def test_integrated_tuning_keeps_one_worker_when_small_soc_limit_is_zero(
    monkeypatch, requested_workers, default_workers, expected_configured, expected_final,
):
    from contextlib import nullcontext
    import torch
    from ignition.preparation.tuning import RecordedPreparationSession

    configured = []
    monkeypatch.setattr(host_memory, "os", SimpleNamespace(name="posix", cpu_count=lambda: 8))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda ordinal: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr(host_memory, "device_memory_info", lambda device: (520 << 20, 8 << 30))
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 520 << 20)

    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._recorded_requests = {
        "req": SimpleNamespace(
            name="req",
            plan=SimpleNamespace(
                component_id="c",
                selection=SimpleNamespace(source="cache", config=1),
                contract=SimpleNamespace(config_payload=lambda cfg: SimpleNamespace(to_dict=lambda: {})),
            ),
        ),
    }
    session.is_cancelled = lambda: False
    session.tuning_replica = None
    session._replica_coordinator = None
    session.autotune = True
    session._coordinator = None
    session.device = SimpleNamespace(ordinal=0, identity=None)
    session._reserve_scratch = lambda reqs: {}
    session.requested_compile_workers = requested_workers
    session.compile_workers = default_workers

    def set_workers(count):
        configured.append(count)
        session.compile_workers = default_workers if count is None else count

    session.configure_compile_workers = set_workers
    session.headroom_bytes = 128 << 20
    session.race_budget = None
    session._jobs = lambda reqs: []
    session._tuning_clocks = lambda: nullcontext()
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "default"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    session.tune()
    assert configured == expected_configured
    assert session.compile_workers == expected_final
    assert session.race_budget == 66 << 20
