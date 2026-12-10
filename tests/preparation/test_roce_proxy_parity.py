# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Verify native Rust RoCE proxy ABI-14 contract and Ignition RoCE runtime wiring."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_vendored_c_roce_proxy_is_removed_in_favor_of_native_rust():
    assert not (ROOT / "helios" / "native" / "roce_proxy.c").exists()
    assert not (ROOT / "helios" / "native" / "roce_proxy_dlopen.c").exists()
    assert (ROOT / "helios" / "src" / "execution" / "roce_proxy" / "engine.rs").is_file()


def test_native_rust_roce_proxy_abi_and_layout_match_ignition_roce():
    import flare_heliopause
    from ignition.components.roce._proxy import ABI_VERSION, Layout, load

    assert int(flare_heliopause.roce_abi_version()) == ABI_VERSION == 14
    assert int(flare_heliopause.roce_blob_bytes()) == 1176
    assert load().roce_abi_version() == 14
    assert load().roce_blob_bytes() == 1176

    for world, slot_bytes, pipe_bytes, varlen_bytes in (
        (2, 4096, 0, 0),
        (4, 4096, 4096, 4096),
        (8, 2 << 20, 8 << 20, 1 << 20),
        (16, 2 << 20, 16 << 20, 0),
    ):
        raw = flare_heliopause.roce_layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        layout = Layout(world, slot_bytes, pipe_bytes, varlen_bytes)
        assert len(raw) == 17
        assert layout.recv_off == raw[0] == 0
        assert layout.flag_off == raw[1]
        assert layout.send_off == raw[2]
        assert layout.ctrl_off == raw[3]
        assert layout.total_bytes == raw[4]
        assert layout.flag_stride == raw[5] == 128
        assert layout.slots == raw[6] == 2
        assert layout.pipe_send_off == raw[7]
        assert layout.pipe_recv_off == raw[8]
        assert layout.pipe_flag_off == raw[9]
        assert layout.shard_cap == raw[10]
        assert layout.max_chunks == raw[11] == 64
        assert layout.pipe_bytes == raw[12] == pipe_bytes
        assert layout.varlen_recv_off == raw[13]
        assert layout.varlen_flag_off == raw[14]
        assert layout.varlen_bytes == raw[15] == varlen_bytes
        assert layout.varlen_max_chunks == raw[16] == 512

    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(1, 4096)
    with pytest.raises(ValueError, match="unsupported RoCE geometry"):
        Layout(4, 4097)


def test_create_roce_runtime_forwards_per_hca_gids_and_rejects_silent_mixed_fallback(
    monkeypatch,
):
    from ignition.preparation import collectives

    recorded = {}

    class _AllReduceWithGids:
        def __init__(self, *, hca_names=None, gid_indices=None, gid_index=None, **kwargs):
            recorded["hca_names"] = hca_names
            recorded["gid_indices"] = gid_indices
            recorded["gid_index"] = gid_index

    class _AllReduceLegacy:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded["legacy_gid_index"] = gid_index

    from ignition.components import roce as roce_pkg

    fake_heliopause = SimpleNamespace(
        roce_devices=lambda: [("roceP2p1s0f0", 3), ("rocep1s0f0", 5)],
        roce_gid_index=lambda: 3,
    )
    monkeypatch.setitem(sys.modules, "flare_heliopause", fake_heliopause)
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceWithGids)

    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["hca_names"] == ["roceP2p1s0f0", "rocep1s0f0"]
    assert recorded["gid_indices"] == [3, 5]
    assert recorded["gid_index"] is None

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceLegacy)
    with pytest.raises(RuntimeError, match="distinct GID indices"):
        collectives.create_roce_runtime(
            group=None,
            device="cpu",
            max_tokens=16,
            pipe_tokens=16,
            hidden_size=128,
            gather_bytes=128,
        )

    fake_heliopause.roce_devices = lambda: [("roce0", 3), ("roce1", 3)]
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 3

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 5))
    collectives.create_roce_runtime(
        group=None,
        device="cpu",
        max_tokens=16,
        pipe_tokens=16,
        hidden_size=128,
        gather_bytes=128,
    )
    assert recorded["legacy_gid_index"] == 5


def test_create_roce_runtime_opens_the_devices_the_host_configuration_selects(monkeypatch):
    from ignition.cli import environment
    from ignition.components import roce as roce_pkg
    from ignition.preparation import collectives

    recorded = {}
    requests = []

    class _AllReduce:
        def __init__(self, *, hca_names=None, gid_indices=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_indices=gid_indices, traffic_class=traffic_class)

    def roce_devices(devices=None):
        requests.append(devices)
        every = [("roceP2p1s0f0", 3), ("roceP2p1s0f1", 3), ("rocep1s0f1", 3)]
        return [device for device in every if devices is None or device[0] in devices]

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_devices=roce_devices))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)
    capacities = dict(group=None, device="cpu", max_tokens=16, pipe_tokens=16, hidden_size=128, gather_bytes=128)

    monkeypatch.setattr(environment, "_roce_devices", ())
    monkeypatch.setattr(environment, "_roce_traffic_class", 0)
    collectives.create_roce_runtime(**capacities)
    assert requests == [None]
    assert recorded == {
        "hca_names": ["roceP2p1s0f0", "roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3, 3],
        "traffic_class": 0,
    }

    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(environment, "_roce_traffic_class", 106)
    collectives.create_roce_runtime(**capacities)
    assert requests[-1] == ["rocep1s0f1", "roceP2p1s0f1"]
    assert recorded == {
        "hca_names": ["roceP2p1s0f1", "rocep1s0f1"],
        "gid_indices": [3, 3],
        "traffic_class": 106,
    }

    # An AllReduce without per-HCA GIDs still opens only the selected devices...
    class _AllReduceSingleGid:
        def __init__(self, *, hca_names=None, gid_index=None, traffic_class=0, **kwargs):
            recorded.clear()
            recorded.update(hca_names=hca_names, gid_index=gid_index, traffic_class=traffic_class)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceSingleGid)
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"hca_names": ["roceP2p1s0f1", "rocep1s0f1"], "gid_index": 3, "traffic_class": 106}

    # ...and one that cannot name devices refuses a selection rather than open every device.
    class _AllReduceAnyDevice:
        def __init__(self, *, gid_index=None, **kwargs):
            recorded.clear()
            recorded.update(gid_index=gid_index)

    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduceAnyDevice)
    with pytest.raises(RuntimeError, match=r"\[roce\] devices requires a RoCE AllReduce"):
        collectives.create_roce_runtime(**capacities)
    monkeypatch.setattr(environment, "_roce_devices", ())
    collectives.create_roce_runtime(**capacities)
    assert recorded == {"gid_index": 3}
    monkeypatch.setattr(environment, "_roce_devices", ("rocep1s0f1", "roceP2p1s0f1"))
    monkeypatch.setattr(roce_pkg, "AllReduce", _AllReduce)

    # A Heliopause build that cannot select devices must not open every device instead.
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 3))
    with pytest.raises(RuntimeError, match=r"\[roce\] devices"):
        collectives.create_roce_runtime(**capacities)


def test_roce_components_do_not_read_ambient_env_switches(monkeypatch):
    from ignition.components.roce import _proxy, roce_oneshot

    for var in (
        "B12X_ROCE_TRAFFIC_CLASS",
        "NCCL_IB_TC",
        "B12X_ROCE_GID_INDEX",
        "NCCL_IB_GID_INDEX",
        "B12X_ROCE_HCA",
        "NCCL_IB_HCA",
        "B12X_ROCE_SPIN_LIMIT",
        "B12X_ROCE_LANES",
        "B12X_ROCE_RELAY",
    ):
        monkeypatch.setenv(var, "not-valid-999")

    assert _proxy._validate_traffic_class(0) == 0
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(256)
    with pytest.raises(ValueError, match="traffic_class"):
        _proxy._validate_traffic_class(True)
    # _resolve_hcas_and_gids must use explicit arguments only and ignore ambient env vars.
    hcas, gids = roce_oneshot._resolve_hcas_and_gids(
        hca_names=("mlx5_0", "mlx5_1"),
        gid_indices=(3, 5),
    )
    assert hcas == ("mlx5_0", "mlx5_1")
    assert gids == (3, 5)


def test_proxy_reports_runtime_error_when_heliopause_lacks_roce_proxy(monkeypatch):
    from ignition.components.roce import _proxy

    fake_heliopause = SimpleNamespace(
        roce_abi_version=lambda: _proxy.ABI_VERSION,
        roce_blob_bytes=lambda: 1176,
    )
    monkeypatch.setattr(_proxy, "flare_heliopause", fake_heliopause)
    with pytest.raises(RuntimeError, match="RoceProxy"):
        _proxy.Proxy(
            world_size=2,
            rank=0,
            hca_names=("mlx5_0",),
            gid_index=3,
            region_ptr=0x1000,
            region_bytes=4096,
            slot_bytes=4096,
        )
