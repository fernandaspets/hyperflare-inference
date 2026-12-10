# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Synchronize, inspect, link sibling checkouts, or upgrade the Flare preparation `.venv`."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
BUILD_ENV = {"BUILD_NVEP": "0", "FLASHINFER_BUILD_NO_PIP": "1"}


def _env() -> dict[str, str]:
    return dict(os.environ, **BUILD_ENV)


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, env=_env(), check=True)


def _venv_python() -> Path:
    return ROOT / ".venv" / "bin" / "python"


def _cmd_sync(*, qualification: bool = False) -> None:
    _run(["uv", "sync", "--locked", "--extra", "prepare", "--extra", "test"])
    if qualification:
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(_venv_python()),
                "--no-deps",
                "--reinstall",
                "--config-settings",
                "build-args=--features=qualification",
                "./heliopause",
            ]
        )


def _cmd_link(*, flashinfer: Path | None, qualification: bool, skip_sync: bool) -> None:
    if not skip_sync:
        _cmd_sync(qualification=qualification)
    if flashinfer is not None:
        target = flashinfer.resolve()
        if not (target / "pyproject.toml").is_file():
            raise FileNotFoundError(f"FlashInfer checkout missing pyproject.toml: {target}")
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(_venv_python()),
                "--no-deps",
                "-e",
                str(target),
            ]
        )


def _cmd_upgrade(*, sync_after: bool) -> None:
    _run(["uv", "lock", "--upgrade-package", "flashinfer-python"])
    _run([sys.executable, str(ROOT / "scripts" / "check_lockfile.py")])
    if sync_after:
        _run(
            [
                "uv",
                "sync",
                "--locked",
                "--extra",
                "prepare",
                "--extra",
                "test",
                "--reinstall-package",
                "flashinfer-python",
                "--reinstall-package",
                "flare-heliopause",
            ]
        )


def _cmd_status() -> None:
    py = _venv_python()
    if not py.is_file():
        print("No .venv found; run `python3 scripts/setup_preparation.py sync`.")
        return
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {}
    for pkg in lock.get("package", []):
        if pkg.get("name") in ("flashinfer-python", "flare-heliopause"):
            locked[pkg["name"]] = pkg.get("source", {})
    probe = (
        "import importlib.metadata as m, json\n"
        "for name in ('ignition', 'flare-heliopause', 'flashinfer-python'):\n"
        "  try:\n"
        "    d = m.distribution(name)\n"
        "    raw = d.read_text('direct_url.json')\n"
        "    print(json.dumps({'name': name, 'version': d.version, 'direct_url': json.loads(raw) if raw else None}))\n"
        "  except m.PackageNotFoundError:\n"
        "    print(json.dumps({'name': name, 'missing': True}))\n"
    )
    out = subprocess.check_output([str(py), "-c", probe], cwd=ROOT, text=True)
    for line in out.splitlines():
        info = json.loads(line)
        name = info["name"]
        if info.get("missing"):
            print(f"{name:20s} MISSING")
            continue
        du = info.get("direct_url") or {}
        url = du.get("url", "")
        if "vcs_info" in du:
            commit = du["vcs_info"].get("commit_id", "")[:12]
            lock_git = locked.get(name, {}).get("git", "")
            lock_sha = lock_git.rsplit("#", 1)[1][:12] if "#" in lock_git else ""
            match = "matches uv.lock" if lock_sha and commit == lock_sha else f"lock={lock_sha}"
            print(f"{name:20s} git   {commit} ({match}) {url}")
        elif "dir_info" in du:
            editable = "editable" if du["dir_info"].get("editable") else "local"
            print(f"{name:20s} {editable:8s} {url}")
        else:
            print(f"{name:20s} wheel {info.get('version')}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command")

    p_sync = sub.add_parser("sync", help="Sync locked prepare+test environment from uv.lock")
    p_sync.add_argument("--qualification", action="store_true")

    p_link = sub.add_parser("link", help="Overlay editable sibling FlashInfer checkout on locked .venv")
    p_link.add_argument("--flashinfer", type=Path, default=None)
    p_link.add_argument("--qualification", action="store_true")
    p_link.add_argument("--no-sync", action="store_true")

    p_up = sub.add_parser("upgrade", help="Advance flashinfer-python in uv.lock and validate")
    p_up.add_argument("--no-sync", action="store_true")

    sub.add_parser("status", help="Show installed package origins vs uv.lock")

    args = parser.parse_args(argv)
    try:
        cmd = args.command or "sync"
        if cmd == "sync":
            _cmd_sync(qualification=getattr(args, "qualification", False))
        elif cmd == "link":
            _cmd_link(
                flashinfer=args.flashinfer,
                qualification=args.qualification,
                skip_sync=args.no_sync,
            )
        elif cmd == "upgrade":
            _cmd_upgrade(sync_after=not args.no_sync)
        elif cmd == "status":
            _cmd_status()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"preparation environment setup failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
