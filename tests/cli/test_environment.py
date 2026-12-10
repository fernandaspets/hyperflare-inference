# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA toolkit environment selection and precedence in ignition.cli.environment."""

import os
from pathlib import Path

import pytest

from ignition.cli import environment
from ignition.cli.config import Configuration

pytestmark = pytest.mark.skipif(
    os.name == "nt",
    reason="POSIX CUDA toolkit environment precedence",
)

_ENV_KEYS = (
    "TORCH_CUSTOM_PYTHONPATH",
    "CUDA_VISIBLE_DEVICES",
    "HF_HUB_CACHE",
    "B12X_COMPILE_CACHE_DIR",
    "FLASHINFER_WORKSPACE_BASE",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_HOME",
    "CUDA_PATH",
    "TRITON_PTXAS_PATH",
    "TRITON_PTXAS.EXE_PATH",
    "CPATH",
    "B12X_ROCE_TRAFFIC_CLASS",
    "NCCL_IB_TC",
)


def _make_toolkit(root: Path) -> Path:
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "ptxas").write_text("")
    (root / "include").mkdir()
    return root


def _load_config(tmp_path: Path, cuda: Path | None = None, extra: str = "") -> Configuration:
    path = tmp_path / "config.toml"
    text = f'[paths]\ncuda = "{cuda.as_posix()}"\n' if cuda is not None else ""
    path.write_text(text + extra)
    return Configuration.load(path)


@pytest.fixture
def clean_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(environment.runtime_patches, "apply", lambda: None)
    monkeypatch.setattr(environment, "_roce_devices", ())
    monkeypatch.setattr(environment, "_roce_traffic_class", 0)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    # Register an undo entry for every managed variable, including keys absent
    # before the test, so mutations inside environment.apply never leak across tests.
    for key in _ENV_KEYS:
        if key in os.environ:
            monkeypatch.delenv(key)
        else:
            monkeypatch.setenv(key, "")
            os.environ.pop(key, None)
    yield tmp_path


def test_configured_cuda_overrides_inherited_cuda_home_and_default_toolkit(clean_environment, monkeypatch):
    configured = _make_toolkit(clean_environment / "configured-cuda")
    inherited = _make_toolkit(clean_environment / "inherited-cuda")
    default = _make_toolkit(clean_environment / "default-cuda")
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", default)
    monkeypatch.setenv("CUDA_HOME", str(inherited))
    monkeypatch.setenv("CPATH", "/existing/include")

    environment.apply(_load_config(clean_environment, cuda=configured), ())

    assert os.environ["CUDA_HOME"] == str(configured)
    assert os.environ["TRITON_PTXAS_PATH"] == str(configured / "bin/ptxas")
    assert os.environ["CPATH"] == f"{configured / 'include'}{os.pathsep}/existing/include"


def test_configured_cuda_keeps_preset_ptxas(clean_environment, monkeypatch):
    configured = _make_toolkit(clean_environment / "configured-cuda")
    inherited = _make_toolkit(clean_environment / "inherited-cuda")
    default = _make_toolkit(clean_environment / "default-cuda")
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", default)
    monkeypatch.setenv("CUDA_HOME", str(inherited))
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/ambient/ptxas")

    environment.apply(_load_config(clean_environment, cuda=configured), ())

    assert os.environ["CUDA_HOME"] == str(configured)
    assert os.environ["TRITON_PTXAS_PATH"] == "/ambient/ptxas"
    assert os.environ["CPATH"] == str(configured / "include")


def test_inherited_cuda_home_is_preserved_over_default_toolkit(clean_environment, monkeypatch):
    inherited = _make_toolkit(clean_environment / "inherited-cuda")
    default = _make_toolkit(clean_environment / "default-cuda")
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", default)
    monkeypatch.setenv("CUDA_HOME", str(inherited))

    environment.apply(_load_config(clean_environment), ())

    assert os.environ["CUDA_HOME"] == str(inherited)
    assert os.environ["TRITON_PTXAS_PATH"] == str(inherited / "bin/ptxas")
    assert os.environ["CPATH"] == str(inherited / "include")


def test_whitespace_padded_inherited_cuda_home_is_normalized(clean_environment, monkeypatch):
    inherited = _make_toolkit(clean_environment / "inherited-cuda")
    default = _make_toolkit(clean_environment / "default-cuda")
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", default)
    monkeypatch.setenv("CUDA_HOME", f"  {inherited}  ")

    environment.apply(_load_config(clean_environment), ())

    assert os.environ["CUDA_HOME"] == str(inherited)
    assert os.environ["TRITON_PTXAS_PATH"] == str(inherited / "bin/ptxas")
    assert os.environ["CPATH"] == str(inherited / "include")


def test_inherited_cuda_home_keeps_preset_ptxas_and_existing_cpath_entry(clean_environment, monkeypatch):
    inherited = _make_toolkit(clean_environment / "inherited-cuda")
    default = _make_toolkit(clean_environment / "default-cuda")
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", default)
    monkeypatch.setenv("CUDA_HOME", str(inherited))
    monkeypatch.setenv("TRITON_PTXAS_PATH", "/custom/ptxas")
    existing_cpath = f"/other/include{os.pathsep}{inherited / 'include'}"
    monkeypatch.setenv("CPATH", existing_cpath)

    environment.apply(_load_config(clean_environment), ())

    assert os.environ["CUDA_HOME"] == str(inherited)
    assert os.environ["TRITON_PTXAS_PATH"] == "/custom/ptxas"
    assert os.environ["CPATH"] == existing_cpath


def test_inherited_cuda_home_without_local_files_does_not_fall_back_to_default(clean_environment, monkeypatch):
    inherited = clean_environment / "custom-cuda"
    default = _make_toolkit(clean_environment / "default-cuda")
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", default)
    monkeypatch.setenv("CUDA_HOME", str(inherited))

    environment.apply(_load_config(clean_environment), ())

    assert os.environ["CUDA_HOME"] == str(inherited)
    assert "TRITON_PTXAS_PATH" not in os.environ
    assert "CPATH" not in os.environ


@pytest.mark.parametrize("inherited", [None, "", "   "])
def test_default_linux_toolkit_used_when_config_and_cuda_home_absent(clean_environment, monkeypatch, inherited):
    default = _make_toolkit(clean_environment / "default-cuda")
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", default)
    if inherited is not None:
        monkeypatch.setenv("CUDA_HOME", inherited)

    environment.apply(_load_config(clean_environment), ())

    assert os.environ["CUDA_HOME"] == str(default)
    assert os.environ["TRITON_PTXAS_PATH"] == str(default / "bin/ptxas")
    assert os.environ["CPATH"] == str(default / "include")


@pytest.mark.parametrize("inherited", [None, "", "   "])
def test_cuda_home_stays_unset_when_no_toolkit_source_exists(clean_environment, monkeypatch, inherited):
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", clean_environment / "missing-cuda")
    if inherited is not None:
        monkeypatch.setenv("CUDA_HOME", inherited)

    environment.apply(_load_config(clean_environment), ())

    assert "CUDA_HOME" not in os.environ
    assert "TRITON_PTXAS_PATH" not in os.environ
    assert "CPATH" not in os.environ


def test_roce_configuration_sets_b12x_traffic_class_and_records_devices(clean_environment, monkeypatch):
    monkeypatch.setattr(environment, "_DEFAULT_LINUX_CUDA", clean_environment / "missing-cuda")
    monkeypatch.setenv("NCCL_IB_TC", "106")
    monkeypatch.setenv("B12X_ROCE_TRAFFIC_CLASS", "106")

    # Without `[roce] traffic_class` the recipe's declaration wins over the inherited value,
    # as it did before the section existed.
    environment.apply(_load_config(clean_environment), (), {"B12X_ROCE_TRAFFIC_CLASS": "26"})

    assert os.environ["B12X_ROCE_TRAFFIC_CLASS"] == "26"
    assert os.environ["NCCL_IB_TC"] == "106"
    assert environment.roce_devices() == ()
    assert environment.roce_traffic_class() == 0

    # Without either, the inherited value stays.
    monkeypatch.setenv("B12X_ROCE_TRAFFIC_CLASS", "106")
    environment.apply(_load_config(clean_environment), ())

    assert os.environ["B12X_ROCE_TRAFFIC_CLASS"] == "106"
    assert environment.roce_traffic_class() == 0

    # The host's class replaces both, so preparation sends what serving on this host sends.
    selected = _load_config(clean_environment, extra='[roce]\ndevices = ["rocep1s0f1", "roceP2p1s0f1"]\n'
                                                     "traffic_class = 106\n")
    environment.apply(selected, (), {"B12X_ROCE_TRAFFIC_CLASS": "26"})

    assert os.environ["B12X_ROCE_TRAFFIC_CLASS"] == "106"
    assert environment.roce_devices() == ("rocep1s0f1", "roceP2p1s0f1")
    assert environment.roce_traffic_class() == 106

    # An explicit class 0 is a setting too: it replaces the recipe's and the inherited value.
    explicit_zero = _load_config(clean_environment, extra="[roce]\ntraffic_class = 0\n")
    environment.apply(explicit_zero, (), {"B12X_ROCE_TRAFFIC_CLASS": "26"})

    assert os.environ["B12X_ROCE_TRAFFIC_CLASS"] == "0"
    assert environment.roce_devices() == ()
    assert environment.roce_traffic_class() == 0
