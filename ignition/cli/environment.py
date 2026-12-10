# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Process environment that preparation libraries read, set from Flare's configuration.

PyTorch, b12x, Triton, and the CuTe DSL read these variables when they are
imported or first used. `apply` sets the environment before installing runtime
patches. Rank and compiler processes inherit the environment and install their
own patches.
"""

import hashlib
import os
import sys
from importlib import util
from pathlib import Path

from ignition import runtime_patches

_DLL_DIRECTORIES = []
_DEFAULT_LINUX_CUDA = Path("/usr/local/cuda")
# The host's `[roce]` selection, recorded by `apply` for the preparation transports in this process.
_roce_devices: tuple[str, ...] = ()
_roce_traffic_class: int = 0


def roce_devices() -> tuple[str, ...]:
    """The RoCE devices this host's configuration admits for preparation, as `apply` recorded them.

    Empty admits every eligible device. RoCEnante collectives and the checkpoint fabric helper
    open these devices, the same ones native serving on this host opens.
    """
    return _roce_devices


def roce_traffic_class() -> int:
    """The IP traffic class this host's `[roce]` configuration sets for RoCE preparation (0..255)."""
    return _roce_traffic_class


def flashinfer_workspace(kernel_cache: Path) -> Path:
    """Separate JIT build directories for independently editable installations."""
    package = util.find_spec("flashinfer")
    root = kernel_cache / "flashinfer"
    if package is None or package.origin is None:
        return root
    # FlashInfer keys build directories by version and GPU architecture. Distinct
    # checkouts can share both while requiring different sources and compiler flags.
    source = str(Path(package.origin).resolve()).encode()
    return root / hashlib.sha256(source).hexdigest()[:16]


def apply(configuration, gpus, b12x=()) -> None:
    """Select the plan's GPUs as process-local devices 0 through N-1, place every cache and set the recipe's
    b12x settings, which b12x reads only from its environment.

    A `[roce] traffic_class` on this host is recorded for `roce_traffic_class` (passed explicitly
    to `ignition.components.roce.AllReduce`) and replaces any inherited `B12X_ROCE_TRAFFIC_CLASS`
    or `NCCL_IB_TC` and the recipe's `B12X_ROCE_TRAFFIC_CLASS` for legacy b12x consumers, so
    prepared collectives send the traffic class that native serving on this host uses. `[roce]
    devices` is recorded for `roce_devices`.
    """
    global _roce_devices, _roce_traffic_class
    kernel_cache = configuration.directory("kernel_cache")
    traffic_class = configuration.get("roce.traffic_class")
    os.environ.update({
        # Preserve explicitly selected dependency roots in Inductor subprocesses.
        "TORCH_CUSTOM_PYTHONPATH": os.pathsep.join(sys.path),
        "CUDA_VISIBLE_DEVICES": ",".join(
            gpu.uuid if gpu.uuid.startswith("GPU-") else str(gpu.index) for gpu in gpus
        ),
        "HF_HUB_CACHE": str(configuration.directory("hub_cache")),
        "B12X_COMPILE_CACHE_DIR": str(kernel_cache / "b12x"),
        "FLASHINFER_WORKSPACE_BASE": str(flashinfer_workspace(kernel_cache)),
        "TRITON_CACHE_DIR": str(kernel_cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(kernel_cache / "inductor"),
        **dict(b12x),
    })
    if traffic_class.source != "default":
        # A fabric setting of this host, not of the recipe: it follows the recipe's settings.
        os.environ["B12X_ROCE_TRAFFIC_CLASS"] = str(traffic_class.value)
    _roce_devices = tuple(configuration.get("roce.devices").value)
    _roce_traffic_class = int(traffic_class.value)
    # cuTile discovers its compiler bundle independently of the native toolkit.
    # Non-Windows CUDA toolkit precedence is specified in docs/cli-design.md.
    cuda = configuration.directory("cuda")
    if cuda is None and os.name != "nt":
        inherited_cuda = os.environ.get("CUDA_HOME", "").strip()
        if inherited_cuda:
            cuda = Path(inherited_cuda)
        elif _DEFAULT_LINUX_CUDA.is_dir():
            cuda = _DEFAULT_LINUX_CUDA
        else:
            os.environ.pop("CUDA_HOME", None)
    if cuda is not None:
        os.environ["CUDA_HOME"] = str(cuda)
        if os.name == "nt":
            os.environ["CUDA_PATH"] = str(cuda)
            os.environ["TRITON_PTXAS.EXE_PATH"] = str(cuda / "bin/ptxas.exe")
            for path in (cuda / "bin", cuda / "bin/x64", cuda / "lib/x64"):
                if path.is_dir():
                    _DLL_DIRECTORIES.append(os.add_dll_directory(str(path)))
        else:
            ptxas = cuda / "bin/ptxas"
            if ptxas.is_file() and "TRITON_PTXAS_PATH" not in os.environ:
                os.environ["TRITON_PTXAS_PATH"] = str(ptxas)
            include = cuda / "include"
            if include.is_dir():
                cpath = os.environ.get("CPATH", "")
                if str(include) not in cpath.split(os.pathsep):
                    os.environ["CPATH"] = f"{include}{os.pathsep}{cpath}" if cpath else str(include)
    runtime_patches.apply()
