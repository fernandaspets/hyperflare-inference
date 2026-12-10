# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Fail-closed validation of `pyproject.toml` and `uv.lock` invariants."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tomllib

FLASHINFER_URL = "https://github.com/local-inference-lab/flashinfer.git"
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
CUTLASS_PIN_RE = re.compile(r"^nvidia-cutlass-dsl(?:\[[^\]]+\])?==([0-9][0-9A-Za-z._+-]*)$")
MIN_CUBLAS = (13, 6, 1, 10)


def _applies_to_linux(pkg: dict) -> bool:
    wheels = pkg.get("wheels")
    if not wheels:
        return True
    for wheel in wheels:
        filename = str(wheel.get("url", "")).rsplit("/", 1)[-1].lower()
        if "linux" in filename or filename.endswith("-any.whl"):
            return True
    return False


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for token in version.split("."):
        digits = re.match(r"^(\d+)", token)
        if not digits:
            break
        parts.append(int(digits.group(1)))
    return tuple(parts)


def validate_repo(root: Path, *, check_uv: bool = True) -> list[str]:
    errors: list[str] = []
    pyproject_path = root / "pyproject.toml"
    lock_path = root / "uv.lock"

    if not pyproject_path.is_file():
        return [f"missing {pyproject_path}"]
    if not lock_path.is_file():
        return [f"missing {lock_path}"]

    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))

    # 1. Tracked flashinfer-python source must track branch = "main" (never rev/tag/path).
    sources = pyproject.get("tool", {}).get("uv", {}).get("sources", {})
    fi_source = sources.get("flashinfer-python", {})
    if fi_source.get("git") != FLASHINFER_URL or fi_source.get("branch") != "main":
        errors.append(
            f"[tool.uv.sources].flashinfer-python must track {FLASHINFER_URL} branch='main', "
            f"got {fi_source!r}"
        )
    for forbidden in ("rev", "tag", "path"):
        if forbidden in fi_source:
            errors.append(
                f"[tool.uv.sources].flashinfer-python must not set {forbidden!r} "
                "(pin commits only in uv.lock so transitive consumers are never shadowed)"
            )

    # 2. prepare extra must declare an exact nvidia-cutlass-dsl[cu13]==... pin.
    prepare_deps = pyproject.get("project", {}).get("optional-dependencies", {}).get("prepare", [])
    cutlass_pins = []
    for dep in prepare_deps:
        m = CUTLASS_PIN_RE.match(dep.strip())
        if m:
            cutlass_pins.append(m.group(1))
    if len(cutlass_pins) != 1:
        errors.append(
            "project.optional-dependencies.prepare must declare exactly one exact "
            f"nvidia-cutlass-dsl[cu13]==X.Y.Z pin, found {cutlass_pins!r}"
        )
    expected_cutlass = cutlass_pins[0] if len(cutlass_pins) == 1 else None

    # 3. [tool.uv].override-dependencies must carry the Linux nvidia-cublas >= 13.6.1.10 override.
    overrides = pyproject.get("tool", {}).get("uv", {}).get("override-dependencies", [])
    if not any("nvidia-cublas>=13.6.1.10" in item and "sys_platform == 'linux'" in item for item in overrides):
        errors.append(
            "[tool.uv].override-dependencies must include Linux-scoped nvidia-cublas>=13.6.1.10"
        )

    # 4. Inspect resolved packages in uv.lock.
    packages = lock.get("package", [])
    fi_locked = [p for p in packages if p.get("name") == "flashinfer-python"]
    if len(fi_locked) != 1:
        errors.append(f"uv.lock must contain exactly one flashinfer-python entry, found {len(fi_locked)}")
    else:
        git_url = fi_locked[0].get("source", {}).get("git", "")
        expected_prefix = f"{FLASHINFER_URL}?branch=main#"
        if not git_url.startswith(expected_prefix):
            errors.append(
                f"uv.lock flashinfer-python source must start with {expected_prefix!r}, got {git_url!r}"
            )
        else:
            sha = git_url[len(expected_prefix) :]
            if not HEX40_RE.match(sha):
                errors.append(f"uv.lock flashinfer-python commit is not a 40-hex SHA: {sha!r}")

    if expected_cutlass is not None:
        cutlass_pkgs = [p for p in packages if p.get("name") == "nvidia-cutlass-dsl"]
        if len(cutlass_pkgs) != 1 or cutlass_pkgs[0].get("version") != expected_cutlass:
            found = [p.get("version") for p in cutlass_pkgs]
            errors.append(
                f"uv.lock nvidia-cutlass-dsl must resolve to {expected_cutlass}, found {found!r}"
            )

    cublas_pkgs = [p for p in packages if p.get("name") == "nvidia-cublas"]
    linux_cublas = [p for p in cublas_pkgs if _applies_to_linux(p)]
    if not linux_cublas:
        errors.append("uv.lock is missing a Linux nvidia-cublas entry")
    else:
        for pkg in linux_cublas:
            ver = str(pkg.get("version", ""))
            if _version_tuple(ver) < MIN_CUBLAS:
                errors.append(f"uv.lock Linux nvidia-cublas version {ver!r} is below 13.6.1.10")

    if check_uv:
        proc = subprocess.run(
            ["uv", "lock", "--check", "--offline"],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            errors.append(f"uv lock --check --offline failed: {detail}")

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--skip-uv-check", action="store_true")
    args = parser.parse_args(argv)
    errors = validate_repo(args.root, check_uv=not args.skip_uv_check)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Verified uv.lock and pyproject.toml invariants in {args.root}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
