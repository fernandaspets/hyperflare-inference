# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward caches track execution sources independently of terminal presentation."""

from types import SimpleNamespace

import flashinfer
import pytest

from ignition.preparation import aot, contract, rank_group
from ignition.preparation.source_identity import _EXTRA_ROOTS, source_roots


class _StubPreparedModel:
    embedding_catalog = None

    def __init__(self, report):
        self.memory_report = report

    def manifest(self):
        return {}

    def close(self):
        pass


def _record_source_roots_prepare(snapshot, config, *, rank, group, progress=None):
    original_props = aot.torch.cuda.get_device_properties
    aot.torch.cuda.get_device_properties = lambda device: SimpleNamespace(
        name="SM120", major=12, minor=0, multi_processor_count=96
    )
    try:
        cache_root = str(aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root)
    finally:
        aot.torch.cuda.get_device_properties = original_props
    extra_roots = [(label, str(path)) for label, path in _EXTRA_ROOTS.get()]
    return _StubPreparedModel({"rank": rank, "extra_roots": extra_roots, "cache_root": cache_root})


def test_presentation_edits_preserve_forward_cache_but_execution_edits_invalidate(tmp_path, monkeypatch):
    core = tmp_path / "ignition"
    preparation = core / "preparation"
    preparation.mkdir(parents=True)
    backend = preparation / "aot.py"
    backend.write_text("backend = 1\n")
    progress = core / "progress.py"
    progress.write_text("splash = 'sun'\n")
    entrypoint = core / "__main__.py"
    entrypoint.write_text("port = 8000\n")
    publication = preparation / "core_file.py"
    publication.write_text("threads = 1\n")
    kernels = tmp_path / "flashinfer"
    kernels.mkdir()
    operator = kernels / "operator.py"
    operator.write_text("kernel = 1\n")
    external = tmp_path / "external_recipes"
    external.mkdir()
    recipe = external / "recipe.py"
    recipe.write_text("recipe = 1\n")
    monkeypatch.setattr(aot, "__file__", str(backend))
    monkeypatch.setattr(flashinfer, "__file__", str(kernels / "__init__.py"))
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96))

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root

    original = root()
    progress.write_text("splash = 'solar flare'\n")
    entrypoint.write_text("port = 8001\n")
    publication.write_text("threads = 16\n")
    assert root() == original
    backend.write_text("backend = 2\n")
    changed = root()
    assert changed != original
    operator.write_text("kernel = 2\n")
    after_kernel = root()
    assert after_kernel != changed
    with source_roots((("external_recipes", external),)):
        with_external = root()
        assert with_external != after_kernel
        recipe.write_text("recipe = 2\n")
        assert root() != with_external
    with source_roots((("missing", tmp_path / "does_not_exist"),)):
        with pytest.raises(ValueError, match="does not exist"):
            root()


def test_prepare_group_propagates_source_roots_to_spawned_peers(tmp_path, monkeypatch):
    external = tmp_path / "external_recipes"
    external.mkdir()
    (external / "recipe.py").write_text("recipe = 1\n")
    monkeypatch.setattr(
        aot.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96),
    )
    baseline_root = str(aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root)

    with source_roots((("external_recipes", external),)):
        with rank_group.prepare_group(
            tmp_path,
            SimpleNamespace(devices=("cuda:0", "cuda:1")),
            _record_source_roots_prepare,
        ) as group:
            ranks = group.memory_report["ranks"]
            assert len(ranks) == 2
            rank0, rank1 = ranks
            assert rank0["extra_roots"] == [("external_recipes", str(external))]
            assert rank1["extra_roots"] == rank0["extra_roots"]
            assert rank1["cache_root"] == rank0["cache_root"]
            assert rank1["cache_root"] != baseline_root


def test_frontend_contract_validates_tool_delimiters():
    boundary = contract.prefix_boundary(("user", "assistant"))
    spec = contract.frontend(
        tools=contract.p.TAGGED_JSON,
        assistant_marker="<assistant>",
        message_end_markers=("<end>",),
        prefix_boundary=boundary,
        tool_open="<ctrl3>",
        tool_close="<ctrl4>",
    )
    assert spec["tools"]["open"] == "<ctrl3>"
    assert spec["tools"]["close"] == "<ctrl4>"

    for bad_open, bad_close in (("<ctrl3>", ""), ("", "<ctrl4>"), ("<ctrl3>", "<ctrl3>")):
        with pytest.raises(ValueError):
            contract.frontend(
                tools=contract.p.TAGGED_JSON,
                assistant_marker="<assistant>",
                message_end_markers=("<end>",),
                prefix_boundary=boundary,
                tool_open=bad_open,
                tool_close=bad_close,
            )


def test_forward_cache_hashes_execution_b12x_env_and_ignores_host_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM121", major=12, minor=1, multi_processor_count=48))
    for name in list(aot.os.environ):
        if name.startswith("B12X_"):
            monkeypatch.delenv(name, raising=False)

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0", root=tmp_path).root

    base = root()
    # Host-local cache dirs, worker counts, and logging flags must not perturb cache identity.
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "host-a"))
    monkeypatch.setenv("B12X_COMPILE_WORKERS", "4")
    monkeypatch.setenv("B12X_LOG_CUTE_COMPILES", "1")
    assert root() == base
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "host-b"))
    assert root() == base

    # Execution-affecting B12X_* variables must partition the forward cache.
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", "1")
    with_a4 = root()
    assert with_a4 != base
    monkeypatch.setenv("B12X_W4A16_SMALL_M_HOST_BARRIER_RESET", "0")
    with_both = root()
    assert with_both != with_a4 and with_both != base


def test_save_compiled_function_is_atomic_on_write_failure(tmp_path):
    target = tmp_path / "forward.bin"
    target.write_bytes(b"existing-good-bytes")

    class FailingArtifact:
        def save_compiled_function(self, destination):
            aot.Path(destination).write_bytes(b"partial")
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        aot._save_compiled_function(FailingArtifact(), target)

    assert target.read_bytes() == b"existing-good-bytes"
    assert list(tmp_path.glob("*.tmp")) == []

    class WorkingArtifact:
        def save_compiled_function(self, destination):
            aot.Path(destination).write_bytes(b"replacement-bytes")

    aot._save_compiled_function(WorkingArtifact(), target)
    assert target.read_bytes() == b"replacement-bytes"
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_file_closes_handle_before_cleanup_and_preserves_target(tmp_path, monkeypatch):
    target = tmp_path / "payload.bin"
    target.write_bytes(b"existing-bytes")
    opened = []
    unlink_closed_state = []
    original_named_tmp = aot.tempfile.NamedTemporaryFile
    original_unlink = aot.Path.unlink

    def tracked_tmp(*args, **kwargs):
        file = original_named_tmp(*args, **kwargs)
        opened.append(file)
        return file

    def tracked_unlink(self, *args, **kwargs):
        if opened and self == aot.Path(opened[-1].name):
            unlink_closed_state.append(opened[-1].closed)
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(aot.tempfile, "NamedTemporaryFile", tracked_tmp)
    monkeypatch.setattr(aot.Path, "unlink", tracked_unlink)

    def failing_writer(file):
        file.write(b"partial")
        raise OSError("write failed")

    with pytest.raises(OSError, match="write failed"):
        aot._atomic_write_file(target, failing_writer)

    assert unlink_closed_state == [True]
    assert target.read_bytes() == b"existing-bytes"
    assert list(tmp_path.glob("*.tmp")) == []

    aot._atomic_write_file(target, lambda file: file.write(b"new-bytes"))
    assert target.read_bytes() == b"new-bytes"
    assert list(tmp_path.glob("*.tmp")) == []


def test_forward_cache_recovers_from_corrupt_cached_bin_on_restore(tmp_path, monkeypatch):
    import errno
    import pickle

    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.device = aot.torch.device("cpu")
    cache.options = {}

    missing = tmp_path / "missing.bin"
    assert cache._load(lambda: None, missing, required=False) is None
    with pytest.raises(FileNotFoundError):
        cache._load(lambda: None, missing, required=True)

    corrupt = tmp_path / "corrupt.bin"
    corrupt.write_bytes(b"truncated-not-a-valid-compiled-forward")

    # Opportunistic restore (required=False) warns, unlinks corrupt archives, and returns a miss.
    with pytest.warns(RuntimeWarning, match="corrupt.bin"):
        assert cache._load(lambda: None, corrupt, required=False) is None
    assert not corrupt.exists()

    # Unlink failure (e.g., read-only cache directory) still returns a cache miss instead of crashing.
    corrupt.write_bytes(b"truncated-not-a-valid-compiled-forward")
    original_unlink = aot.Path.unlink
    monkeypatch.setattr(aot.Path, "unlink", lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("rofs")))
    try:
        with pytest.warns(RuntimeWarning, match="corrupt.bin"):
            assert cache._load(lambda: None, corrupt, required=False) is None
    finally:
        monkeypatch.setattr(aot.Path, "unlink", original_unlink)
    assert corrupt.exists()

    # Required loads (fresh compile or peer transfer) must still fail loudly and preserve the file.
    with pytest.raises(pickle.UnpicklingError):
        cache._load(lambda: None, corrupt, required=True)
    assert corrupt.exists()

    # Non-archive faults (OOM, I/O, CUDA/runtime errors, contract violations) must propagate and preserve the file.
    for failure in (
        aot.torch.OutOfMemoryError("cuda oom"),
        MemoryError("host oom"),
        OSError(errno.ENOSPC, "no space left on device"),
        RuntimeError("unsupported bundled Inductor serialization wrappers"),
        ValueError("compiled native launches must use runtime kernel bindings"),
    ):
        monkeypatch.setattr(aot.torch.compiler, "load_compiled_function",
                            lambda _file, exc=failure: (_ for _ in ()).throw(exc))
        with pytest.raises(type(failure)):
            cache._load(lambda: None, corrupt, required=False)
        assert corrupt.exists()

    # Non-FileNotFoundError open failures (e.g. PermissionError) propagate without deleting the file.
    monkeypatch.setattr(aot.Path, "open", lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("denied")))
    with pytest.raises(PermissionError, match="denied"):
        cache._load(lambda: None, corrupt, required=False)
    assert corrupt.exists()

def test_scoped_forward_cache_ignores_opaque_b12x_orchestration_and_unrelated_recipes(tmp_path, monkeypatch):
    core = tmp_path / "ignition"
    preparation = core / "preparation"
    preparation.mkdir(parents=True)
    backend = preparation / "aot.py"
    backend.write_text("backend = 1\n")
    host_mem = preparation / "host_memory.py"
    host_mem.write_text("worker_gib = 10\n")
    pool_file = preparation / "compile_pool.py"
    pool_file.write_text("pool = 1\n")

    kernels = tmp_path / "flashinfer"
    b12x_dir = kernels / "experimental" / "b12x" / "attention" / "dsa_indexer"
    b12x_dir.mkdir(parents=True)
    (kernels / "operator.py").write_text("op = 1\n")
    b12x_kernel = b12x_dir / "fused_indexer.py"
    b12x_kernel.write_text("version = 14\n")

    recipes_root = tmp_path / "hyperflare_recipes"
    (recipes_root / "components").mkdir(parents=True)
    (recipes_root / "recipes" / "deepseek41").mkdir(parents=True)
    (recipes_root / "recipes" / "kimi3").mkdir(parents=True)
    (recipes_root / "reference").mkdir(parents=True)
    (recipes_root / "fixtures").mkdir(parents=True)
    shared = recipes_root / "components" / "shared.py"
    shared.write_text("shared = 1\n")
    ds_decoder = recipes_root / "recipes" / "deepseek41" / "decoder.py"
    ds_decoder.write_text("ds = 1\n")
    kimi_decoder = recipes_root / "recipes" / "kimi3" / "decoder.py"
    kimi_decoder.write_text("kimi = 1\n")
    ref_file = recipes_root / "reference" / "model.py"
    ref_file.write_text("ref = 1\n")
    fix_file = recipes_root / "fixtures" / "bench.py"
    fix_file.write_text("fix = 1\n")

    monkeypatch.setattr(aot, "__file__", str(backend))
    monkeypatch.setattr(flashinfer, "__file__", str(kernels / "__init__.py"))
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=188))
    monkeypatch.delenv("FLARE_FORWARD_CACHE_SCOPE", raising=False)

    def root():
        return aot.ForwardCache(
            namespace={"workload_schema": "deepseek41-text", "checkpoint": "abc"},
            device="cuda:0",
        ).root

    with source_roots((("hyperflare_recipes", recipes_root),)):
        baseline = root()
        # Opaque b12x CuTe kernel, host orchestration, unrelated recipe, reference, and fixtures preserve root.
        b12x_kernel.write_text("version = 15\n")
        host_mem.write_text("worker_gib = 8\n")
        pool_file.write_text("pool = 2\n")
        kimi_decoder.write_text("kimi = 2\n")
        ref_file.write_text("ref = 2\n")
        fix_file.write_text("fix = 2\n")
        assert root() == baseline

        # Active recipe and shared component edits invalidate root.
        ds_decoder.write_text("ds = 2\n")
        after_ds = root()
        assert after_ds != baseline
        shared.write_text("shared = 2\n")
        after_shared = root()
        assert after_shared != after_ds

        # Legacy full scope hashes b12x and unrelated recipes into a separate namespace.
        monkeypatch.setenv("FLARE_FORWARD_CACHE_SCOPE", "full")
        full_before = root()
        assert full_before != after_shared
        b12x_kernel.write_text("version = 16\n")
        full_after_b12x = root()
        assert full_after_b12x != full_before
        kimi_decoder.write_text("kimi = 3\n")
        assert root() != full_after_b12x

        monkeypatch.setenv("FLARE_FORWARD_CACHE_SCOPE", "bogus")
        with pytest.raises(ValueError, match="FLARE_FORWARD_CACHE_SCOPE"):
            root()


def test_verify_inlined_sources_catches_edits_to_traced_python_code(tmp_path, monkeypatch):
    import importlib
    import sys
    import torch

    pkg = tmp_path / "traced_pkg_test"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    helper_path = pkg / "helper.py"
    helper_path.write_text("def step(x):\n    return x + 1\n")
    entry_path = pkg / "entry.py"
    entry_path.write_text("from traced_pkg_test import helper\ndef run(x):\n    return helper.step(x) * 2\n")

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        entry = importlib.import_module("traced_pkg_test.entry")
        artifact = torch.compile(entry.run, backend="eager", fullgraph=True, dynamic=False).aot_compile(
            ((torch.ones(4),), {})
        )
        assert aot._verify_inlined_sources(artifact) is None

        # Editing a function that Dynamo actually traced immediately invalidates the artifact on load.
        helper_path.write_text("def step(x):\n    return x + 2\n")
        reason = aot._verify_inlined_sources(artifact)
        assert reason is not None and "traced_pkg_test.helper" in reason

        # ForwardCache._load returns None when required=False and raises BindingMismatch when required=True.
        cache = object.__new__(aot.ForwardCache)
        cache.device = torch.device("cpu")
        cache.options = {}
        dummy_file = tmp_path / "dummy.bin"
        dummy_file.write_bytes(b"")
        monkeypatch.setattr(torch.compiler, "load_compiled_function", lambda _f: artifact)
        assert cache._load(object(), dummy_file, required=False) is None
        with pytest.raises(aot.BindingMismatch, match="traced_pkg_test.helper"):
            cache._load(object(), dummy_file, required=True)
    finally:
        for name in list(sys.modules):
            if name == "traced_pkg_test" or name.startswith("traced_pkg_test."):
                sys.modules.pop(name, None)
