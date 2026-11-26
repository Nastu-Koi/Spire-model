"""The update's loader processes: feeders forked from the feeder server, not from the
trainer, so that they copy nothing of the trainer's heap; packers forked from a feeder
with what it holds frozen from its collector."""

import gc
import os
from dataclasses import dataclass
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


def seen_in_feeder(connection, shards, windows, weights, vocabulary, config, shuffle, seed, skip=None, first_only=False):
    """Stands in for `_feed`: reports what it sees of the trainer's heap and its parent."""
    feeder, _ = windows
    os.setsid()
    prepared = SimpleNamespace(batch=SimpleNamespace(unregistered=()))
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
    assert len(seen) == 2
    # Not the trainer's children, and none of its objects: the server's module state.
    assert all(held == [] and parent != os.getpid() for held, parent in seen)
    assert len({parent for _, parent in seen}) == 1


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
