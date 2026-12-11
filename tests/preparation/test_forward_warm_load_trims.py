# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for owner-only allocation sizing, publisher-only serialization retention, and digest reconciliation."""

from contextlib import nullcontext
from datetime import timedelta
import hashlib
import multiprocessing
from pathlib import Path
import pickle
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from ignition.preparation import aot, compile_pool, inductor_tuning


class _Config:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Kernel:
    def __init__(self, cubin_raw, cubin_path=None):
        self.cubin_raw = cubin_raw
        self.cubin_path = cubin_path


class _CompileResult:
    def __init__(self, config, cubin_raw, cubin_path=None):
        self.config = config
        self.kernel = _Kernel(cubin_raw, cubin_path=cubin_path)
        self.reload_calls = 0

    def reload_cubin_path(self):
        self.reload_calls += 1


class _Tuner:
    def __init__(self, name, result, *, launchers=(object(),)):
        self.inductor_meta = {"kernel_name": name}
        self.triton_meta = {"device": 0}
        self.compile_results = [result]
        self.launchers = list(launchers)
        self.compile_meta = {}
        self._cached_launcher = None
        self.installed = False

    def autotune_to_one_config(self, *args, **kwargs):
        return None

    def _combo_sequential_autotune(self, *args, **kwargs):
        return None

    def coordinate_descent_tuning(self, *args, **kwargs):
        return None

    def bench(self, *args, **kwargs):
        return 0.0

    def _precompile_config(self, *args, **kwargs):
        return None

    def _prune_compile_results_to_launcher(self, launcher):
        return None

    def _make_launchers(self):
        self.launchers = [object()]
        self.installed = True


class _Bound:
    def __init__(self, backend, *, variant="shared"):
        self.backend = backend
        self.owner = SimpleNamespace(compilation_variant=variant)
        self.execution_identity = None

    def __call__(self):
        return None


def _make_pool_class(root):
    class _FakePool:
        def __init__(self, device, **kwargs):
            self.workers = kwargs.get("workers", 1)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def submit(self, forward, path, **kwargs):
            from concurrent.futures import Future

            Path(path).parent.mkdir(parents=True, exist_ok=True)
            label = getattr(forward, "name", None)
            variant = getattr(forward, "compilation_variant", None)
            text = f"{label}.{variant}.bin" if label and variant else "stage.bin"
            Path(path).write_text(text)
            future = Future()
            future.set_result(path)
            return future

        def submit_payload(self, payload, path, **kwargs):
            from ignition.preparation.forward_metadata import loads

            return self.submit(loads(payload), path, **kwargs)

        def close(self, *, cancel=False):
            return None

    return _FakePool


def _worker_shared_and_distinct(rank, store, root, corrupt_owner, cached_frozen, output):
    import torch.distributed as dist

    try:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        size_reads = []
        retain_flags = []
        freeze_calls = []
        saves = []
        warmed = []
        size_table = {
            "small_shared.shared.bin": (64,),
            "large_shared.shared.bin": (256,),
            "per_rank.rank0.bin": (32,),
            "per_rank.rank1.bin": (512,),
        }

        class FakeSelections:
            def __init__(self, *args, **kwargs):
                pass

            def register(self, bound):
                pass

            def _check(self, failure):
                if failure is not None:
                    raise RuntimeError(failure)

            def warm(self, bound, warmup, before_run=None):
                warmed.append(bound.owner.name)
                return False

            def freeze(self, bound, *, update_serialized=True):
                freeze_calls.append((bound.owner.name, update_serialized))
                bound.backend._tuning_frozen = True
                bound.execution_identity = f"id-{bound.owner.name}"

            def release(self, bound):
                pass

        def make_bound(forward, path):
            backend = aot.StorageBackend.__new__(aot.StorageBackend)
            label = Path(path).read_text()
            backend._cuda_allocation_sizes = size_table[label]
            backend._tuning_frozen = cached_frozen
            backend._serialized_artifact = b"retained" if aot._RETAIN_SERIALIZED.get() else None
            artifact = SimpleNamespace(_artifacts=SimpleNamespace(compiled_fn=backend))
            bound = aot.BoundForward(artifact, forward, cached_frozen)
            bound.prepare_capture = lambda: 0
            return bound

        def fake_restore(self, forward, *, name, signature, deferred=False, before_run=None):
            path = root / f"{name}.bin"
            if cached_frozen:
                path.write_text(f"{name}.bin")
                return make_bound(forward, path), path
            return None, path

        def fake_load(self, forward, path, *, required=False, before_run=None):
            retain_flags.append((forward.name, aot._RETAIN_SERIALIZED.get()))
            return make_bound(forward, path)

        def fake_alloc_sizes(self, path):
            filename = Path(path).read_text()
            size_reads.append(filename)
            if corrupt_owner and filename == "large_shared.shared.bin":
                raise EOFError("corrupt shared artifact")
            return size_table[filename]

        inductor_tuning.InductorSelections = FakeSelections
        compile_pool.CompilePool = _make_pool_class(root)
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            1, 64 << 30, 8, 32 << 30, 8 << 30
        )
        aot._guard_code_cache = lambda path: nullcontext()
        aot._save_compiled_function = lambda artifact, path: saves.append(Path(path).name)
        aot.release_unused = lambda **kwargs: None
        aot.ForwardCache._restore = fake_restore
        aot.ForwardCache._load = fake_load
        aot.ForwardCache._allocation_sizes = fake_alloc_sizes

        dist.init_process_group(
            "gloo",
            init_method=f"file://{store}",
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=20),
        )
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root = root
        cache.device = "cpu"
        cache.headroom_bytes = 0
        cache.options = MappingProxyType({})
        cache.compile_workers = 1
        cache.lock_gpu_clocks = False
        functions = {
            "small_shared": SimpleNamespace(name="small_shared", compilation_variant="shared"),
            "large_shared": SimpleNamespace(name="large_shared", compilation_variant="shared"),
            "per_rank": SimpleNamespace(name="per_rank", compilation_variant=f"rank{rank}"),
        }
        signatures = {name: ("decode", 1, 1) for name in functions}
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=(0, 1),
            hosts=("host", "host"),
            spans_hosts=False,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        try:
            cache._prepare_ranks(
                functions,
                signatures,
                coordinator,
                progress=None,
                materialize=None,
                warmup=nullcontext,
                before_run=None,
                stream=True,
            )
            output.put((rank, ("ok", warmed, size_reads, retain_flags, freeze_calls, saves, aot._RETAIN_SERIALIZED.get())))
        except Exception as error:
            output.put((rank, ("error", f"{type(error).__name__}: {error}", size_reads)))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_two_rank(target, args):
    context = multiprocessing.get_context("spawn")
    output = context.Queue()
    processes = [context.Process(target=target, args=(rank, *args, output)) for rank in range(2)]
    for process in processes:
        process.start()
    try:
        results = dict(output.get(timeout=30) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        return results
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)


def test_prepare_ranks_reads_allocation_sizes_and_retains_serialized_only_on_owner(tmp_path):
    results = _run_two_rank(_worker_shared_and_distinct, (tmp_path / "store", tmp_path / "cache", False, False))
    expected_order = ["per_rank", "large_shared", "small_shared"]
    all_reads = []
    owners = {}
    for rank in (0, 1):
        status, warmed, reads, retain_flags, freeze_calls, saves, retain_after = results[rank]
        assert status == "ok"
        assert warmed == expected_order
        assert retain_after is True
        all_reads.extend(reads)
        for name, retained in retain_flags:
            if retained:
                owners.setdefault(name, []).append(rank)
        assert dict(freeze_calls) == dict(retain_flags)
        assert len(saves) == sum(1 for _, retained in retain_flags if retained)
    assert sorted(all_reads) == [
        "large_shared.shared.bin",
        "per_rank.rank0.bin",
        "per_rank.rank1.bin",
        "small_shared.shared.bin",
    ]
    assert len(owners["small_shared"]) == 1
    assert len(owners["large_shared"]) == 1
    assert sorted(owners["per_rank"]) == [0, 1]


def test_prepare_ranks_owner_size_failure_propagates_to_non_owner(tmp_path):
    results = _run_two_rank(_worker_shared_and_distinct, (tmp_path / "store", tmp_path / "cache", True, False))
    for rank in (0, 1):
        status, message, _ = results[rank]
        assert status == "error"
        assert "RuntimeError: compiled forward materialization failed:" in message
        assert "corrupt shared artifact" in message


def test_prepare_ranks_skips_freeze_repack_on_cached_frozen_hits(tmp_path):
    results = _run_two_rank(_worker_shared_and_distinct, (tmp_path / "store", tmp_path / "cache", False, True))
    for rank in (0, 1):
        status, _, reads, _, freeze_calls, saves, retain_after = results[rank]
        assert status == "ok"
        assert reads == []
        assert all(update is False for _, update in freeze_calls)
        assert saves == []
        assert retain_after is True


def _worker_staged_publisher_only(rank, store, root, output):
    import torch.distributed as dist

    try:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        stage_retain = []
        stage_freeze = []
        saves = []

        class FakeSelections:
            def __init__(self, *args, **kwargs):
                pass

            def register(self, bound):
                pass

            def _check(self, failure):
                if failure is not None:
                    raise RuntimeError(failure)

            def warm_composite(self, bounds, composite, warmup, before_run=None):
                return frozenset()

            def freeze(self, bound, *, update_serialized=True):
                stage_freeze.append((bound.template_key, update_serialized))
                bound.backend._tuning_frozen = True
                bound.execution_identity = f"exec-{bound.template_key}"

            def release(self, bound):
                pass

        stage_spec = SimpleNamespace(
            key="layer_block",
            template_key="tpl_layer",
            item_key="stage::layer_block",
            variant="shared",
            forward=SimpleNamespace(name="layer_block", compilation_variant="shared"),
            example_args=(),
            isolate_outputs=False,
            writes=(),
        )
        stages_by_name = {"f_first": (stage_spec,), "f_second": (stage_spec,)}

        def fake_load_stage(self, group_stages, path, *, required=False, before_run=None, deferred_specs=False):
            tkey = group_stages[0].template_key
            stage_retain.append((tkey, aot._RETAIN_SERIALIZED.get()))
            backend = SimpleNamespace(_cuda_allocation_sizes=(128,), _tuning_frozen=False)
            artifact = SimpleNamespace(_artifacts=SimpleNamespace(compiled_fn=backend))
            return SimpleNamespace(
                template_key=tkey,
                backend=backend,
                artifact=artifact,
                capture_allocation_sizes=(128,),
                cache_hit=False,
                execution_identity=None,
            )

        inductor_tuning.InductorSelections = FakeSelections
        compile_pool.CompilePool = _make_pool_class(root)
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            1, 64 << 30, 8, 32 << 30, 8 << 30
        )
        aot._guard_code_cache = lambda path: nullcontext()
        aot._save_compiled_function = lambda artifact, path: saves.append(Path(path).name)
        aot._composite_carry_bytes = lambda stages, templates: 0
        aot._composite_execution_identity = lambda stages, templates: "comp-id"
        aot.release_unused = lambda **kwargs: None
        aot.ForwardCache._collect_stage_templates = lambda self, functions, signatures: (
            dict(stages_by_name),
            {"tpl_layer": [("f_first", stage_spec), ("f_second", stage_spec)]},
            {"tpl_layer": (0,)},
        )
        aot.ForwardCache._stage_path = lambda self, rep: root / f"{rep.key}.{rep.variant}.bin"
        aot.ForwardCache._restore_stage = lambda self, entries, path, deferred=False, before_run=None: (None, path)
        aot.ForwardCache._load_stage = fake_load_stage
        aot.ForwardCache._allocation_sizes = lambda self, path: (128,)

        dist.init_process_group(
            "gloo",
            init_method=f"file://{store}",
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=20),
        )
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root = root
        cache.device = "cpu"
        cache.headroom_bytes = 0
        cache.options = MappingProxyType({})
        cache.compile_workers = 1
        cache.lock_gpu_clocks = False
        functions = {name: SimpleNamespace(name=name, compilation_variant="shared") for name in ("f_first", "f_second")}
        signatures = {name: ("decode", 1, 1) for name in functions}
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=(0, 1),
            hosts=("host", "host"),
            spans_hosts=False,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        compiled = cache._prepare_ranks(
            functions,
            signatures,
            coordinator,
            progress=None,
            materialize=None,
            warmup=nullcontext,
            before_run=None,
            stream=True,
        )
        sizes_out = {name: entry.capture_allocation_sizes for name, entry in compiled.items()}
        output.put((rank, (stage_retain, stage_freeze, saves, sizes_out, aot._RETAIN_SERIALIZED.get())))
    except BaseException as error:
        output.put((rank, ("exc", f"{type(error).__name__}: {error}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_prepare_ranks_staged_template_retains_and_freezes_only_until_publisher_saves(tmp_path):
    results = _run_two_rank(_worker_staged_publisher_only, (tmp_path / "store", tmp_path / "cache"))
    # Rank 0 owns the shared template; it publishes once on the first composite and skips repacking on the second.
    assert results[0] == (
        [("tpl_layer", True), ("tpl_layer", False)],
        [("tpl_layer", True), ("tpl_layer", False)],
        ["layer_block.shared.bin"],
        {"f_first": (128,), "f_second": (128,)},
        True,
    )
    assert results[1] == (
        [("tpl_layer", False), ("tpl_layer", False)],
        [("tpl_layer", False), ("tpl_layer", False)],
        [],
        {"f_first": (128,), "f_second": (128,)},
        True,
    )


def _patch_static_result(monkeypatch):
    monkeypatch.setattr(
        inductor_tuning,
        "_prune_static_compile_results",
        lambda tuner, *, require_single=True: tuner.compile_results[0],
    )


def test_selected_for_read_avoids_deepcopy_and_honors_monkeypatch(tmp_path, monkeypatch):
    _patch_static_result(monkeypatch)
    cubin_file = tmp_path / "kernel.cubin"
    cubin_file.write_bytes(b"cubin-from-disk")

    class _NoDeepCopyConfig:
        def __init__(self):
            self.BLOCK_M = 64

        def __deepcopy__(self, memo):
            raise AssertionError("unexpected deepcopy on read-only selection path")

    res = _CompileResult(_NoDeepCopyConfig(), None, cubin_path=cubin_file)
    tuner = _Tuner("k_read", res)
    got_result, got_raw = inductor_tuning._selected_for_read(tuner)
    assert got_result is res
    assert got_raw == b"cubin-from-disk"
    assert res.reload_calls == 1

    with pytest.raises(RuntimeError, match="has no final launcher"):
        inductor_tuning._selected_for_read(_Tuner("k_empty", res, launchers=()))

    sentinel = _CompileResult(_Config(BLOCK_M=128), b"patched-bytes")
    monkeypatch.setattr(inductor_tuning, "_selected", lambda t: sentinel)
    assert inductor_tuning._selected_for_read(tuner) == (sentinel, b"patched-bytes")


def test_tuner_matches_winner_accepts_digest_and_raw_bytes():
    raw = b"cubin-payload-alpha"
    digest = inductor_tuning._CubinDigest(hashlib.sha256(raw).digest())
    tuner = _Tuner("k_match", _CompileResult(_Config(num_warps=4), raw))
    hash_calls = []

    def count_hash(data):
        hash_calls.append(data)
        return hashlib.sha256(data).digest()

    assert inductor_tuning._tuner_matches_winner(tuner, ({"num_warps": 4}, digest), digest_fn=count_hash) is True
    assert len(hash_calls) == 1
    assert inductor_tuning._tuner_matches_winner(tuner, ({"num_warps": 8}, digest), digest_fn=count_hash) is False
    # Config mismatch short-circuits before hashing cubin bytes.
    assert len(hash_calls) == 1
    bad_digest = inductor_tuning._CubinDigest(hashlib.sha256(b"other").digest())
    assert inductor_tuning._tuner_matches_winner(tuner, ({"num_warps": 4}, bad_digest), digest_fn=count_hash) is False
    assert inductor_tuning._tuner_matches_winner(tuner, ({"num_warps": 4}, raw)) is True
    assert inductor_tuning._tuner_matches_winner(tuner, ({"num_warps": 4}, b"other")) is False


def test_warm_bounds_uses_digests_reuses_inventory_skips_empty_owners_and_releases(monkeypatch):
    _patch_static_result(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: None))
    cubin_a = b"A" * 8192
    cubin_b = b"B" * 8192
    tuner_a = _Tuner("k_a", _CompileResult(_Config(num_warps=4), cubin_a))
    tuner_b = _Tuner("k_a", _CompileResult(_Config(num_warps=4), cubin_b))

    sel = inductor_tuning.InductorSelections("cpu", source_identity="src-id")
    gather_payloads = []

    def recording_gather(value):
        gather_payloads.append(value)
        return [value]

    monkeypatch.setattr(sel, "_gather", recording_gather)
    monkeypatch.setattr(inductor_tuning, "_install", lambda tuner, encoded: tuner._make_launchers())

    graph = SimpleNamespace(device_idxs=(0,), source_code="def call(args): return args")
    backend_a = SimpleNamespace(_tuning_frozen=True, signature=(), inputs=(), invocations=())
    bound_a = _Bound(backend_a)
    sel.forwards[id(bound_a)] = (backend_a, graph, {"ck": ("id_a", None, tuner_a)})
    sel.instances["id_a"] = {id(tuner_a): tuner_a}

    # First warm elects winner and gathers variant inventory, first check, modified flags,
    # owner check, install check, actual-check, and actual digests (7 gathers — no duplicate inventory gather).
    sel.warm(bound_a, nullcontext)
    assert len(gather_payloads) == 7
    assert isinstance(sel.winner_keys["id_a"][1], inductor_tuning._CubinDigest)
    assert cubin_a not in pickle.dumps(gather_payloads)
    assert id(cubin_a) in sel._cubin_digests

    # freeze() matches raw-bytes _execution_identity bit-for-bit.
    sel.freeze(bound_a, update_serialized=False)
    expected_exec = inductor_tuning._execution_identity(
        "src-id",
        graph.source_code,
        0,
        (("id_a", {"num_warps": 4}, cubin_a),),
        ((), (), aot._serialized_invocations(())),
    )
    assert bound_a.execution_identity == expected_exec

    # Second registered forward shares selection instance; releasing bound_a keeps cubin_b's digest only.
    backend_b = SimpleNamespace(_tuning_frozen=True, signature=(), inputs=(), invocations=())
    bound_b = _Bound(backend_b)
    sel.forwards[id(bound_b)] = (backend_b, graph, {"ck": ("id_a", None, tuner_b)})
    sel.instances["id_a"][id(tuner_b)] = tuner_b

    gather_payloads.clear()
    # Register a matching second warm with existing winner: skips both duplicate inventory gather and owner _check (6 gathers).
    tuner_b.compile_results[0].kernel.cubin_raw = cubin_a
    sel.warm(bound_b, nullcontext)
    assert len(gather_payloads) == 6

    tuner_b.compile_results[0].kernel.cubin_raw = cubin_b
    sel._cubin_sha256(cubin_b)
    assert id(cubin_a) in sel._cubin_digests and id(cubin_b) in sel._cubin_digests
    sel.release(bound_a)
    assert id(cubin_a) not in sel._cubin_digests and id(cubin_b) in sel._cubin_digests
    assert id(tuner_a) not in sel.instances["id_a"] and id(tuner_b) in sel.instances["id_a"]
    sel.release(bound_b)
    assert sel._cubin_digests == {}
    assert sel.instances == {}

    # Standalone _reconcile_identities(bindings) without prefetched inventory still gathers sorted local keys.
    gather_payloads.clear()
    sel._reconcile_identities({"ck": ("id_a", None, tuner_a)})
    assert gather_payloads[0] == ["id_a"]


def test_warm_bounds_rejects_cubin_digest_mismatch_across_ranks(monkeypatch):
    _patch_static_result(monkeypatch)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: None))
    tuner = _Tuner("k_diff", _CompileResult(_Config(num_warps=4), b"rank0-cubin"))
    sel = inductor_tuning.InductorSelections("cpu")
    sel.winners["id_diff"] = b"encoded"
    sel.winner_keys["id_diff"] = ({"num_warps": 4}, inductor_tuning._CubinDigest(hashlib.sha256(b"rank0-cubin").digest()))
    graph = SimpleNamespace(device_idxs=(0,), source_code="")
    backend = SimpleNamespace(_tuning_frozen=True, signature=(), inputs=(), invocations=())
    bound = _Bound(backend)
    sel.forwards[id(bound)] = (backend, graph, {"ck": ("id_diff", None, tuner)})
    sel.instances["id_diff"] = {id(tuner): tuner}

    peer_digest = inductor_tuning._CubinDigest(hashlib.sha256(b"rank1-cubin").digest())

    def fake_gather(value):
        if isinstance(value, dict) and "id_diff" in value:
            return [value, {"id_diff": ({"num_warps": 4}, peer_digest)}]
        return [value, value]

    monkeypatch.setattr(sel, "_gather", fake_gather)
    with pytest.raises(RuntimeError, match="equivalent Inductor kernels disagree after frozen warmup"):
        sel.warm(bound, nullcontext)


def _worker_reconcile_cubin_digest(rank, store, output):
    import torch.distributed as dist

    try:
        inductor_tuning._prune_static_compile_results = lambda tuner, *, require_single=True: tuner.compile_results[0]
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)
        installed_raws = []

        def fake_install(tuner, encoded):
            selected = pickle.loads(encoded)
            tuner.compile_results = [selected]
            tuner._make_launchers()
            installed_raws.append(selected.kernel.cubin_raw)

        inductor_tuning._install = fake_install
        dist.init_process_group(
            "gloo",
            init_method=f"file://{store}",
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=20),
        )
        coordinator = SimpleNamespace(group=dist.group.WORLD, ranks=(0, 1))
        sel = inductor_tuning.InductorSelections("cpu", coordinator=coordinator)
        raw = b"winner-cubin-bytes" * 64 if rank == 0 else b"stale-peer-bytes!!" * 64
        tuner = _Tuner("k_shared", _CompileResult(_Config(num_warps=4), raw))
        graph = SimpleNamespace(device_idxs=(0,), source_code="")
        backend = SimpleNamespace(_tuning_frozen=False, signature=(), inputs=(), invocations=())
        bound = _Bound(backend)
        sel.forwards[id(bound)] = (backend, graph, {"ck": ("k_shared", None, tuner)})
        sel.instances["k_shared"] = {id(tuner): tuner}

        modified = sel.warm(bound, nullcontext)
        output.put((rank, (
            rank,
            modified,
            type(sel.winner_keys["k_shared"][1]).__name__,
            sel.winner_keys["k_shared"][1].sha256,
            tuner.compile_results[0].kernel.cubin_raw == b"winner-cubin-bytes" * 64,
            len(installed_raws),
        )))
    except BaseException as error:
        output.put((rank, ("exc", f"{type(error).__name__}: {error}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_reconcile_broadcasts_digest_key_and_aligns_mismatched_gloo_peer(tmp_path):
    results = _run_two_rank(_worker_reconcile_cubin_digest, (tmp_path / "store",))
    expected_sha = hashlib.sha256(b"winner-cubin-bytes" * 64).digest()
    assert results[0] == (0, True, "_CubinDigest", expected_sha, True, 0)
    assert results[1] == (1, True, "_CubinDigest", expected_sha, True, 1)
