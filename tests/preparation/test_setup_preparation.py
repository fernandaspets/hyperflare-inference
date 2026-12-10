# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation setup synchronizes, links, inspects, and upgrades dependencies cleanly."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("setup_preparation", ROOT / "scripts/setup_preparation.py")
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


def test_setup_defaults_to_locked_sync(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main([]) == 0
    assert len(calls) == 1
    command = calls[0][0][0]
    assert command == ["uv", "sync", "--locked", "--extra", "prepare", "--extra", "test"]
    assert calls[0][1]["env"]["BUILD_NVEP"] == "0"
    assert calls[0][1]["env"]["FLASHINFER_BUILD_NO_PIP"] == "1"
    assert calls[0][1]["cwd"] == ROOT
    assert calls[0][1]["check"] is True


def test_setup_upgrade_advances_flashinfer_and_checks_lockfile(monkeypatch):
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["upgrade"]) == 0
    assert len(calls) == 3
    assert calls[0][0][0] == ["uv", "lock", "--upgrade-package", "flashinfer-python"]
    assert calls[1][0][0][1].endswith("scripts/check_lockfile.py")
    assert calls[2][0][0][:4] == ["uv", "sync", "--locked", "--extra"]


def test_setup_link_overlays_editable_flashinfer(monkeypatch, tmp_path):
    fi_dir = tmp_path / "flashinfer"
    fi_dir.mkdir()
    (fi_dir / "pyproject.toml").write_text("[project]\nname='flashinfer-python'\n", encoding="utf-8")
    calls = []
    monkeypatch.setattr(setup.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    assert setup.main(["link", "--flashinfer", str(fi_dir), "--no-sync"]) == 0
    assert len(calls) == 1
    cmd = calls[0][0][0]
    assert cmd[:4] == ["uv", "pip", "install", "--python"]
    assert "--no-deps" in cmd and "-e" in cmd and str(fi_dir.resolve()) in cmd


@pytest.mark.parametrize("error", [OSError("uv unavailable"), subprocess.CalledProcessError(1, "uv")])
def test_failed_sync_reports_error(monkeypatch, capsys, error):
    calls = 0

    def fail(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        raise error

    monkeypatch.setattr(setup.subprocess, "run", fail)
    assert setup.main([]) == 1
    assert calls == 1
    assert str(error) in capsys.readouterr().err


def test_check_lockfile_validates_live_repo():
    spec = importlib.util.spec_from_file_location(
        "flare_check_lockfile", ROOT / "scripts/check_lockfile.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.validate_repo(ROOT, check_uv=False) == []


def test_check_lockfile_scopes_cublas_version_check_to_linux_wheels(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "flare_check_lockfile_scope", ROOT / "scripts/check_lockfile.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    (tmp_path / "pyproject.toml").write_text(
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    sha = "a" * 40
    base_lock = f"""
version = 1

[[package]]
name = "flashinfer-python"
version = "0.6.6"
source = {{ git = "https://github.com/local-inference-lab/flashinfer.git?branch=main#{sha}" }}

[[package]]
name = "nvidia-cutlass-dsl"
version = "4.8.1"
source = {{ registry = "https://pypi.org/simple" }}

[[package]]
name = "nvidia-cublas"
version = "13.0.0.0"
source = {{ registry = "https://pypi.org/simple" }}
wheels = [
    {{ url = "https://example.invalid/nvidia_cublas-13.0.0.0-py3-none-win_amd64.whl" }},
]
"""
    linux_ok = """
[[package]]
name = "nvidia-cublas"
version = "13.11.0.59"
source = { registry = "https://pypi.org/simple" }
wheels = [
    { url = "https://example.invalid/nvidia_cublas-13.11.0.59-py3-none-manylinux_2_17_x86_64.whl" },
]
"""
    (tmp_path / "uv.lock").write_text(base_lock + linux_ok, encoding="utf-8")
    assert mod.validate_repo(tmp_path, check_uv=False) == []

    linux_old = """
[[package]]
name = "nvidia-cublas"
version = "13.5.0.1"
source = { registry = "https://pypi.org/simple" }
wheels = [
    { url = "https://example.invalid/nvidia_cublas-13.5.0.1-py3-none-manylinux_2_17_x86_64.whl" },
]
"""
    (tmp_path / "uv.lock").write_text(base_lock + linux_old, encoding="utf-8")
    errors = mod.validate_repo(tmp_path, check_uv=False)
    assert any("Linux nvidia-cublas version '13.5.0.1'" in err for err in errors)


def test_depends_on_resolves_open_and_merged_flashinfer_pr(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "flare_depends_on", ROOT / "scripts/depends_on.py"
    )
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["flare_depends_on"] = mod
    spec.loader.exec_module(mod)

    locked_sha = "a" * 40
    open_sha = "b" * 40
    lock_path = tmp_path / "uv.lock"
    lock_path.write_text(
        f"""
version = 1

[[package]]
name = "flashinfer-python"
version = "0.6.6"
source = {{ git = "https://github.com/local-inference-lab/flashinfer.git?branch=main#{locked_sha}" }}
""",
        encoding="utf-8",
    )

    def fake_api(path: str, _token: str | None) -> dict:
        if path == "repos/local-inference-lab/flashinfer/pulls/301":
            return {
                "state": "open",
                "merged": False,
                "author_association": "MEMBER",
                "head": {"sha": open_sha},
            }
        if path == "repos/local-inference-lab/flashinfer/pulls/303":
            return {
                "state": "open",
                "merged": False,
                "author_association": "NONE",
                "head": {"sha": open_sha},
            }
        if path == "repos/local-inference-lab/flashinfer/pulls/302":
            return {
                "state": "closed",
                "merged": True,
                "merge_commit_sha": locked_sha,
                "head": {"sha": locked_sha},
            }
        if path == f"repos/local-inference-lab/flashinfer/compare/{locked_sha}...{locked_sha}":
            return {"status": "identical"}
        raise AssertionError(f"unexpected path {path}")

    open_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#301\n",
        lock_path=lock_path,
        api_get=fake_api,
    )
    assert len(open_res) == 1
    assert open_res[0].status == "needs_override"
    assert open_res[0].fetch_ref == "refs/pull/301/head"

    untrusted_res = mod.resolve_dependencies(
        "Depends-On: local-inference-lab/flashinfer#303\n",
        lock_path=lock_path,
        api_get=fake_api,
    )
    assert len(untrusted_res) == 1 and untrusted_res[0].status == "blocked"

    merged_res = mod.resolve_dependencies(
        "Depends-On: https://github.com/local-inference-lab/flashinfer/pull/302\n",
        lock_path=lock_path,
        api_get=fake_api,
    )
    assert len(merged_res) == 1
    assert merged_res[0].status == "satisfied"

    bad_res = mod.resolve_dependencies(
        "Depends-On: other-org/other-repo#9\n",
        lock_path=lock_path,
        api_get=fake_api,
    )
    assert len(bad_res) == 1 and bad_res[0].status == "blocked"


def test_depends_on_resolve_fails_closed_on_missing_body_file(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location(
        "flare_depends_on_cli", ROOT / "scripts/depends_on.py"
    )
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["flare_depends_on_cli"] = mod
    spec.loader.exec_module(mod)

    missing = tmp_path / "does_not_exist.md"
    out_file = tmp_path / "plan.json"
    rc = mod.main(
        [
            "resolve",
            "--body-file",
            str(missing),
            "--lock-file",
            str(ROOT / "uv.lock"),
            "--output",
            str(out_file),
        ]
    )
    assert rc != 0
    assert not out_file.exists()
    assert "--body-file" in capsys.readouterr().err
