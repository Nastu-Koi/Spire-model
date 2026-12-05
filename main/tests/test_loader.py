"""The update's loader processes: feeders forked from the feeder server, not from the
trainer, so that they copy nothing of the trainer's heap; packers forked from a feeder
with what it holds frozen from its collector."""

import gc
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from main.learn import loader


@dataclass(frozen=True)
class Config:
    loader_workers: int = 1
    loader_feeders: int = 2
    logical_batch_size: int = 4


class Shards:
    weights = None
    macros = 512

    def window_names(self, shards, shuffle):
        return [["a"], ["b"]]


class Vocabulary:
    def report(self, unregistered):
        pass


# What the trainer holds and a process forked from it would see.
HELD = []


def seen_in_feeder(connection, remainder, producers, shards, windows, weights, vocabulary, config, shuffle, seed, skip=None, first_only=False):
    """Stands in for `_feed`: reports what it sees of the trainer's heap and its parent."""
    feeder, _ = windows
    os.setsid()
    prepared = SimpleNamespace(batch=SimpleNamespace(unregistered=()))
    remainder.send([])
    remainder.close()
    connection.send(("batch", [((list(HELD), os.getppid()), prepared)]))
    connection.send(("done", feeder))
    connection.close()


def test_feeders_are_forked_from_the_server_and_hold_nothing_of_the_trainer(monkeypatch):
    monkeypatch.setattr(loader, "_feed", seen_in_feeder)
    HELD.append("the trainer's")
    try:
        seen = [part[0] for logical in loader.stream(Shards(), Vocabulary(), Config(), window_shards=2, shuffle=False)
                for part in logical]
    finally:
        HELD.clear()
    # The remainders' process has nothing to pack.
    assert len(seen) == 2
    # Not the trainer's children, and none of its objects: the server's module state.
    assert all(held == [] and parent != os.getpid() for held, parent in seen)
    assert len({parent for _, parent in seen}) == 1


@dataclass
class Item:
    run_id: str
    index: int
    macro: dict = None
    _lengths: object = None


WINDOWS = {"a": 5, "b": 6}


def _window(shards, names, weights, include, exclude, combat=None):
    return [Item(name, index, {"steps": []}) for name in names for index in range(WINDOWS[name])]


def _packed(logical, start, vocabulary, config, skip=None, *, first_only=False, cleaned=False, mutate=False):
    """Stands in for `pack`: one part naming its samples, and the packer that packed it."""
    if any(item.run_id == "fails" for item in logical):
        raise ValueError("cannot pack")
    return [(list(range(start, start + len(logical))), ([(item.run_id, item.index) for item in logical], os.getpid()))]


def _in_a_fork(target, *args):
    """Run `target(*args)` in a process forked from this one (so with its patches); the
    messages it wrote to each pipe it was handed, once it has exited."""
    import multiprocessing

    context = multiprocessing.get_context("fork")
    pipes = [context.Pipe(duplex=False) for _ in range(target.__code__.co_argcount - len(args))]
    process = context.Process(target=target, args=(*(sender for _, sender in pipes), *args))
    process.start()
    for _, sender in pipes:
        sender.close()
    told = []
    for receiver, _ in pipes:
        messages = []
        while True:
            try:
                messages.append(receiver.recv())
            except EOFError:
                break
        told.append(messages)
    process.join(timeout=30)
    assert process.exitcode == 0
    return told


def _feed_windows(connection, remainder, producers, names):
    loader._feed(connection, remainder, producers, None, (3, [[name] for name in names]), None, Vocabulary(),
                 Config(loader_workers=2, logical_batch_size=4), False, 0)


def test_a_feeder_packs_its_windows_in_packers_of_its_own_and_sends_its_last_remainder(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, "_window_samples", _window)
    monkeypatch.setattr(loader, "pack", _packed)
    batches, remainder = _in_a_fork(_feed_windows, tmp_path, ["a", "b"])
    assert batches[-1] == ("done", 3)
    packed = [value for kind, value in batches if kind == "batch"]
    assert len(packed) == 2
    # The two windows together fill two batches and leave three samples.
    contents = {}
    for (samples, (names, packer)), in packed:
        # The trainer gets samples without their frames.
        assert all(sample.macro is None for sample in samples)
        assert [(sample.run_id, sample.index) for sample in samples] == names
        contents[tuple(names)] = packer
    assert sorted(contents) == [
        (("a", 0), ("a", 1), ("a", 2), ("a", 3)),
        (("a", 4), ("b", 0), ("b", 1), ("b", 2)),
    ]
    assert len(set(contents.values())) == 2
    assert {int(path.name) for path in tmp_path.iterdir()} == set(contents.values())
    assert [[(item.run_id, item.index) for item in items] for items in remainder] == [[("b", 3), ("b", 4), ("b", 5)]]
    assert all(item.macro is not None for item in remainder[0])


def test_a_packer_that_fails_fails_its_feeder(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, "_window_samples", _window)
    monkeypatch.setattr(loader, "pack", _packed)
    monkeypatch.setitem(WINDOWS, "fails", 4)
    batches, remainder = _in_a_fork(_feed_windows, tmp_path, ["fails"])
    errors = [value for kind, value in batches if kind == "error"]
    assert len(errors) == 1 and "Loader packer failed" in errors[0] and "cannot pack" in errors[0]
    assert batches[-1] == ("done", 3)
    assert remainder == [[]]


def _remainders_of_two(connection, producers, items):
    """The remainders' process, sent the second feeder's remainder before the first's."""
    import multiprocessing
    import threading

    pipes = [multiprocessing.Pipe(duplex=False) for _ in range(2)]

    def feeders():
        pipes[1][1].send(items[1])
        pipes[0][1].send(items[0])

    # The thread is gone before the remainders' process forks its packers.
    thread = threading.Thread(target=feeders)
    thread.start()
    thread.join()
    loader._pack_remainders(connection, [receiver for receiver, _ in pipes], producers, Vocabulary(),
                            Config(loader_workers=2, logical_batch_size=4), None, False, False, 2)


def test_the_remainders_are_packed_together_in_the_feeders_order(monkeypatch, tmp_path):
    monkeypatch.setattr(loader, "pack", _packed)
    items = [[Item("first", index, {}) for index in range(3)], [Item("second", index, {}) for index in range(3)]]
    batches, = _in_a_fork(_remainders_of_two, tmp_path, items)
    assert batches[-1] == ("done", 2)
    packed = sorted(names for kind, value in batches if kind == "batch" for _, (names, _) in value)
    assert packed == [
        [("first", 0), ("first", 1), ("first", 2), ("second", 0)],
        [("second", 1), ("second", 2)],
    ]


def test_stream_delivers_all_full_batches_before_a_ready_short_remainder(monkeypatch):
    import multiprocessing

    context = multiprocessing.get_context("fork")
    received_short = context.Event()

    class Reporting(Vocabulary):
        def report(self, names):
            if "short" in names:
                received_short.set()

    def pack(logical, start, vocabulary, config, *args, **kwargs):
        full = len(logical) == config.logical_batch_size
        if full:
            assert received_short.wait(15)
        batch = SimpleNamespace(unregistered=[] if full else ["short"])
        return [(list(range(start, start + len(logical))), SimpleNamespace(batch=batch))]

    monkeypatch.setattr(loader, "_feeders", lambda: context)
    monkeypatch.setattr(loader, "_window_samples", _window)
    monkeypatch.setattr(loader, "pack", pack)
    monkeypatch.setitem(WINDOWS, "a", 7)
    # Two full feeder batches. The remainders (3 + 2) give another full batch and a single.
    replay = loader.stream(Shards(), Reporting(), Config(loader_workers=2), window_shards=2, shuffle=False)
    batches = [[(s.run_id, s.index) for items, _ in parts for s in items] for parts in replay]
    assert list(map(len, batches)) == [4, 4, 4, 1]
    assert sorted(item for batch in batches for item in batch) == [
        (name, i) for name in ("a", "b") for i in range(WINDOWS[name])
    ]


def test_early_close_releases_unread_tensors_after_their_packers_exit(monkeypatch, tmp_path):
    import multiprocessing
    import time
    import torch

    context = multiprocessing.get_context("fork")
    consumed_first = context.Event()

    def window(shards, names, *args):
        if names == ["b"]:
            assert consumed_first.wait(15)
        return _window(shards, names, *args)

    def pack(logical, start, *args, **kwargs):
        (tmp_path / f"{logical[0].run_id}-{len(logical)}").write_text(str(os.getpid()))
        prepared = SimpleNamespace(batch=SimpleNamespace(unregistered=[]), tensor=torch.ones(16))
        return [(list(range(start, start + len(logical))), prepared)]

    monkeypatch.setattr(loader, "_feeders", lambda: context)
    monkeypatch.setattr(loader, "_window_samples", window)
    monkeypatch.setattr(loader, "pack", pack)
    monkeypatch.setitem(WINDOWS, "a", 4)
    replay = loader.stream(Shards(), Vocabulary(), Config(), window_shards=2, shuffle=False)
    try:
        first, = next(replay)
        consumed_first.set()
        # Wait until the unread full batch and the short remainder have both been
        # serialized and their packers reaped. A live-process scan cannot find them.
        markers = [tmp_path / "b-4", tmp_path / "b-2"]
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if all(p.exists() and p.read_text() and not Path("/proc", p.read_text()).exists() for p in markers):
                break
            time.sleep(.01)
        else:
            raise AssertionError("Unread batches' packers did not exit")
        shared_files = [p for marker in markers for p in Path(loader.SHARED).glob(f"torch_{marker.read_text()}_*")]
        assert len(shared_files) == 2
        replay.close()
        assert not any(p.exists() for p in shared_files)
        assert first[1].tensor.tolist() == [1.] * 16
    finally:
        consumed_first.set()
        replay.close()
        loader._release_shared(p.read_text() for p in tmp_path.iterdir())


def test_deferred_shared_cleanup_only_unlinks_the_original_filename(monkeypatch, tmp_path):
    import mmap

    monkeypatch.setattr(loader, "SHARED", str(tmp_path))
    monkeypatch.setattr(loader, "_PENDING_SHARED", set())
    held = tmp_path / "torch_123_1_0"
    held.write_bytes(b"x")
    with held.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ):
        assert loader._release_shared([123]) == 0 and held.exists()
    reused_pid = tmp_path / "torch_123_2_0"
    reused_pid.touch()
    assert loader._release_shared() == 1
    assert not held.exists() and reused_pid.exists()


def test_packers_in_a_feeder_leave_what_it_inherited_frozen():
    # A feeder runs with the trainer's heap frozen; its packers' stream must not thaw it.
    gc.unfreeze()
    gc.freeze()
    try:
        assert list(loader._stream([1, 2], 1)) == [1, 2]
        assert gc.get_freeze_count() > 0  # frozen objects freed meanwhile leave the count
    finally:
        gc.unfreeze()


def test_value_pack_only_uses_first_policy_frame(monkeypatch):
    @dataclass
    class Item:
        run_id: str = "run"
        index: int = 0
        macro: dict = None
        _lengths: object = None

    steps = [{"frame": frame} for frame in ("controller", "first", "later")]
    item = Item(macro={"steps": steps})
    monkeypatch.setattr(loader, "is_policy_frame", lambda frame: frame != "controller")
    monkeypatch.setattr(loader, "sample_lengths", lambda sample, observe: len(sample.macro["steps"]))
    monkeypatch.setattr(loader, "microbatches", lambda samples, config: [samples])
    monkeypatch.setattr(loader, "batch_pad_size", lambda samples, config: samples[0]._lengths)
    monkeypatch.setattr(loader, "prepare_replay", lambda vocabulary, macros, **kwargs: (macros, kwargs["pad_to"]))
    assert loader.pack([item], 7, Vocabulary(), Config(), first_only=True) == [
        ([7], ([[steps[1]]], 1)),
    ]
    assert item.macro["steps"] == steps
    assert item._lengths is None


def test_first_only_stream_filters_skipped_items_before_batching(monkeypatch):
    @dataclass
    class Item:
        run_id: str
        index: int
        macro: dict = None
        _lengths: object = None

    items = [Item("r", i, {"steps": [{"frame": "first"}]}) for i in range(6)]
    monkeypatch.setattr(loader, "samples", lambda runs, **kwargs: list(items))
    monkeypatch.setattr(loader, "batches", lambda kept, *args, **kwargs: [([(kept, "packed")])] if kept else [])

    class SingleWindowShards:
        weights = None
        macros = 6

        def window_names(self, shards, shuffle):
            return [["a"]]

        def read(self, names):
            return ["run"]

    skip = {("r", 0), ("r", 1), ("r", 2), ("r", 3)}
    batches = list(
        loader.stream(
            SingleWindowShards(),
            Vocabulary(),
            Config(loader_workers=0, loader_feeders=1, logical_batch_size=2),
            window_shards=1,
            shuffle=False,
            skip=skip,
            first_only=True,
        )
    )
    assert len(batches) == 1
    assert [(item.run_id, item.index) for item in batches[0][0][0]] == [("r", 4), ("r", 5)]


def test_value_phase_filter_preserves_original_macro_indices(monkeypatch):
    rows = [SimpleNamespace(run_id="run", index=i, fight=f) for i,f in enumerate([False, True, False, True])]
    monkeypatch.setattr(loader, "samples", lambda *args, **kwargs: rows)
    shards = SimpleNamespace(read=lambda names: ["run"])
    assert loader._window_samples(shards, ["file"], {}, None, None, combat=False) == rows[::2]
    assert loader._window_samples(shards, ["file"], {}, {("run", 3)}, None, combat=True) == [rows[-1]]


def _share_tensor_in_worker(_):
    import torch

    loader._share_by_name()
    return torch.zeros(16).share_memory_()


def test_forkserver_context_shares_one_shm_manager_across_rounds():
    import subprocess
    import sys

    script = """
import subprocess
from concurrent.futures import ProcessPoolExecutor
from main.learn import loader
from main.tests.test_loader import _share_tensor_in_worker

def shm_manager_pids():
    out = subprocess.check_output(["ps", "-eo", "pid,comm"], text=True)
    return {int(line.split()[0]) for line in out.splitlines() if "torch_shm_manag" in line}

before = shm_manager_pids()
ctx = loader.forkserver_context()
counts = []
for _ in range(3):
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as pool:
        tensors = list(pool.map(_share_tensor_in_worker, range(3)))
    del tensors
    counts.append(len(shm_manager_pids() - before))
assert counts == [1, 1, 1], f"Expected 1 shared torch_shm_manager across rounds, got {counts}"
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or result.stdout


def _worker_threads(_):
    import torch

    return torch.get_num_threads()


def test_pool_workers_run_one_intra_op_thread_each():
    from main.learn import loader

    with loader.process_pool(2) as pool:
        assert list(pool.map(_worker_threads, range(4))) == [1, 1, 1, 1]


def test_production_modules_do_not_bypass_forkserver_context():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    offenders = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if rel.parts[0] == "tests" or rel.as_posix() == "learn/loader.py":
            continue
        if 'get_context("forkserver")' in path.read_text() or "get_context('forkserver')" in path.read_text():
            offenders.append(rel.as_posix())
    assert offenders == [], f"Use loader.forkserver_context() instead of raw forkserver: {offenders}"


def test_large_batches_dispatch_first_window_and_preserve_shuffled_membership(monkeypatch, tmp_path):
    import multiprocessing
    from dataclasses import replace
    from main.network.config import TrainConfig
    from main.tests.journeys import walked, learner

    policy = learner()
    frames = walked("Ironclad")
    steps = [dict(frame=f, candidate_ref=f["legal"]["candidates"][0]["candidate_ref"])
             for f in frames if loader.is_policy_frame(f)]
    sizes = {"a": 257, "b": 255, "c": 3}
    cfg = replace(TrainConfig(), logical_batch_size=256, microbatch_size=48, loader_feeders=1)
    shards = SimpleNamespace(weights=None, macros=sum(sizes.values()),
                             window_names=lambda *args: [[name] for name in sizes])

    def window(shards, names, *args):
        name, = names
        items = []
        for i in range(sizes[name]):
            step = steps[i % len(steps)]
            items.append(Item(name, i, dict(steps=[dict(step, frame=step["frame"].copy())])))
        return items

    context = multiprocessing.get_context("fork")
    calls = context.Value("i", 0)
    observation = loader.observation
    prepare = loader.prepare_replay

    def observe(*args, **kwargs):
        with calls.get_lock():
            calls.value += 1
        return observation(*args, **kwargs)

    def prepare_metadata(*args, **kwargs):
        # Exercise replay preparation while sending only the metadata this test consumes.
        replay = prepare(*args, **kwargs)
        return SimpleNamespace(batch=SimpleNamespace(unregistered=replay.batch.unregistered))

    pack_into = loader._pack_into

    def tracked(connection, dataset, indices, producers):
        (tmp_path / str(os.getpid())).write_text(str(len(dataset)))
        pack_into(connection, dataset, indices, producers)

    monkeypatch.setattr(loader, "_feeders", lambda: context)
    monkeypatch.setattr(loader, "_window_samples", window)
    monkeypatch.setattr(loader, "_pack_into", tracked)
    monkeypatch.setattr(loader, "observation", observe)
    monkeypatch.setattr(loader, "prepare_replay", prepare_metadata)
    expected = [(name, i) for name, size in sizes.items() for i in range(size)]
    for workers in (0, 8):
        calls.value = 0
        batches = loader.stream(shards, policy.vocabulary, replace(cfg, loader_workers=workers),
                                window_shards=1, shuffle=True)
        members = [[(item.run_id, item.index) for part, _ in batch for item in part] for batch in batches]
        assert calls.value == len(expected)
        assert list(map(len, members)) == [256, 256, 3]
        assert sorted(item for batch in members for item in batch) == expected
    # Each full batch dispatched separately. A third packer handled the remainder.
    assert sorted(int(path.read_text()) for path in tmp_path.iterdir()) == [1, 1, 1]


def test_feed_dispatches_first_full_batch_and_coalesces_only_while_busy(monkeypatch):
    from unittest.mock import Mock

    dispatched = []
    # Each window holds one full batch. The first packer finishes during the
    # second decode, while the next packer remains busy for two more windows.
    def window(shards, number, *args):
        return [number] * 4

    class Packers:
        def __init__(self, dataset, workers, producers):
            self.owed = set(range(len(dataset)))
            dispatched.append(dataset.items[::4])

        def drain(self, connection):
            if len(dispatched) == 1:
                self.owed.clear()

        def finish(self, connection):
            self.owed.clear()

    monkeypatch.setattr(loader, "_feeder_process", lambda: None)
    monkeypatch.setattr(loader, "_window_samples", window)
    monkeypatch.setattr(loader, "_Packers", Packers)
    connection = Mock()
    loader._feed(connection, Mock(), None, None, (0, range(5)), None, Vocabulary(), Config(), False, 0)
    connection.send.assert_called_once_with(("done", 0))
    assert dispatched == [[0], [1], [2, 3], [4]]


def test_pack_cleaned_mutation_preserves_every_replay_tensor(monkeypatch):
    import copy
    from dataclasses import asdict
    import numpy as np
    import torch
    from torch.utils._pytree import tree_flatten
    from main.encoding.vocabulary import Vocabulary
    from main.network.config import ModelConfig, TrainConfig
    from main.tests.journeys import walked

    frames = [f for f in walked("Ironclad") if loader.is_policy_frame(f)]
    vocabulary = Vocabulary.from_frames(frames, ModelConfig.tiny())
    items = []
    for i, frame in enumerate(frames):
        frame["privileged"] = [dict(kind="draw", symbol="test", order=i, act=1)]
        candidates = frame["legal"]["candidates"]
        logs = [-float(j + 1) for j in range(len(candidates))]
        step = dict(frame=frame, candidate_ref=candidates[-1]["candidate_ref"],
                    log_probs=logs, teacher_log_probs=logs[::-1])
        items.append(Item("run", i, {"steps": [step, step]}))
    fresh = copy.deepcopy(items)
    observe = loader.observation
    calls = []

    def tracked(frame, **kwargs):
        calls.append(id(frame))
        return observe(frame, **kwargs)

    monkeypatch.setattr(loader, "observation", tracked)
    config = TrainConfig()
    expected = loader.pack(items, 0, vocabulary, config, cleaned=True)
    assert frames == [item.macro["steps"][0]["frame"] for item in fresh]
    calls.clear()
    actual = loader.pack(fresh, 0, vocabulary, config, cleaned=True, mutate=True)
    assert len(calls) == len(set(calls)) == len(frames) > 0
    for (positions, replay), (expected_positions, reference) in zip(actual, expected, strict=True):
        assert positions == expected_positions
        left, structure = tree_flatten(asdict(replay))
        right, expected_structure = tree_flatten(asdict(reference))
        assert structure == expected_structure
        for a, b in zip(left, right, strict=True):
            if isinstance(a, (torch.Tensor, np.ndarray)):
                assert a.dtype == b.dtype and a.shape == b.shape
                assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
            else:
                assert a == b


def test_stream_cached_bounds_inflight_batches(monkeypatch, tmp_path):
    import multiprocessing
    import time

    marker_dir = tmp_path / "packed"
    marker_dir.mkdir()

    class MarkerRun:
        def __init__(self, run_id, count):
            self.run_id = run_id
            self.count = count
            self.marker_dir = str(marker_dir)

        def samples(self, weights, include=None, exclude=None, combat=None, first_only=False):
            return [Item(self.run_id, i) for i in range(self.count)]

    class MarkerReader:
        def __init__(self, directories):
            self.directories = directories

        def has_all(self, run_ids):
            return True

        def read_run(self, rid, vocabulary):
            return MarkerRun(rid, 4)

    class FakeShards:
        directories = [tmp_path]
        rows = [{"run_id": f"r{i}"} for i in range(12)]

    def pack_with_marker(logical, start, runs_by_id, vocabulary, config, skip=None, *, first_only=False):
        import torch

        any_run = next(iter(runs_by_id.values()))
        (Path(any_run.marker_dir) / f"batch-{start:04d}").write_text(str(os.getpid()))
        batch = SimpleNamespace(unregistered=(), tensor=torch.zeros(1024, dtype=torch.float32))
        return [(list(range(start, start + len(logical))), SimpleNamespace(batch=batch))]

    monkeypatch.setattr(loader, "ObsCacheReader", MarkerReader)
    monkeypatch.setattr(loader, "pack_cached_logical", pack_with_marker)
    monkeypatch.setattr(loader, "CACHED_INFLIGHT_BATCHES", 4)
    ctx = multiprocessing.get_context("fork")
    monkeypatch.setattr(loader, "_feeders", lambda preload=(): ctx)

    cfg = Config(loader_workers=4, logical_batch_size=4)
    gen = loader._stream_cached(
        FakeShards(), Vocabulary(), cfg,
        weights=None, shuffle=False, skip=None, first_only=False, include=None, combat=None, inline=False,
    )
    assert gen is not None
    try:
        first = next(gen)
        assert len(first) == 1
        # Give packers plenty of time to race ahead if unbounded.
        time.sleep(0.4)
        packed_so_far = len(list(marker_dir.iterdir()))
        assert packed_so_far <= 4, f"Expected <= 4 inflight packed batches, saw {packed_so_far} of 12"

        received = [first]
        received.extend(gen)
        assert len(received) == 12
        assert len(list(marker_dir.iterdir())) == 12
    finally:
        gen.close()

    # Early termination must close cleanly without deadlocking the credit pipe.
    for p in marker_dir.iterdir():
        p.unlink()
    gen2 = loader._stream_cached(
        FakeShards(), Vocabulary(), cfg,
        weights=None, shuffle=False, skip=None, first_only=False, include=None, combat=None, inline=False,
    )
    try:
        assert next(gen2) is not None
    finally:
        gen2.close()

