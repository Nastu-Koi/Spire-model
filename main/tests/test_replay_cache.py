from dataclasses import fields, is_dataclass, replace
from unittest.mock import patch

import gzip
import json
import pickle
import struct

import numpy as np
import pytest
import torch

from main.data.replay_cache import ReplayCacheWriter, read_shard_cache, remove_cache
from main.data.shards import RunShards
from main.encoding.representation import encoding_version, observation
from main.learn import loader
from main.play import sampling
from main.network.critic import encode_private
from main.network.policy import prepare_replay
from main.play.groups import WaveWriter
from main.play.rollout import SEGMENTS
from main.play.testing import SyntheticEngine
from main.tests.test_sampling import samplers, setup_round


META = dict(vocabulary_digest="vocab", encoding_version="version")
SHARD = "accepted/00000.jsonl.gz"


def test_cache_resume_and_invalidation(tmp_path):
    for i in range(2):
        writer = ReplayCacheWriter(tmp_path, **META, resume=bool(i))
        writer.write(SHARD, pickle.dumps(dict(run_id=str(i))))
        writer.close()
    assert set(read_shard_cache(tmp_path, SHARD, **META, expected_run_ids=["0", "1"])) == {"0", "1"}
    assert read_shard_cache(tmp_path, SHARD, **META, expected_run_ids=["missing"]) is None
    other = dict(META, encoding_version="new")
    assert read_shard_cache(tmp_path, SHARD, **other) is None
    ReplayCacheWriter(tmp_path, **other, resume=True).close()
    assert read_shard_cache(tmp_path, SHARD, **other) is None
    remove_cache(tmp_path)
    remove_cache(tmp_path)
    assert read_shard_cache(tmp_path, SHARD, **META) is None


@pytest.mark.parametrize("tail", [
    b"\x01", struct.pack("<Q", 200) + b"x", struct.pack("<Q", 3) + b"bad",
    struct.pack("<Q", len(pickle.dumps({}))) + pickle.dumps({}),
])
def test_invalid_tail_discards_whole_shard(tmp_path, tail):
    writer = ReplayCacheWriter(tmp_path, **META)
    writer.write(SHARD, pickle.dumps(dict(run_id="first")))
    writer.close()
    with (tmp_path / "replay-cache" / (SHARD + ".rc")).open("ab") as stream:
        stream.write(tail)
    assert read_shard_cache(tmp_path, SHARD, **META) is None


class PrivateEngine(SyntheticEngine):
    def __init__(self):
        super().__init__(4, 2, forced_first=True)

    def frame(self):
        frame = super().frame()
        frame["privileged"] = [dict(kind="draw", symbol="test-card", order=self.version, act=1)]
        return frame


@pytest.mark.parametrize("sample", [True, False])
def test_worker_replay_matches_shard_after_rotation(tmp_path, sample):
    _, runner, _ = setup_round()
    jobs = [("Ironclad", dict(seed=str(i), until_act=99, run_id=f"run-{i}", group="g"), None) for i in range(2)]
    writer = WaveWriter(tmp_path, shard_samples=1, replay_cache=tuple(META.values()))
    try:
        with samplers(runner, PrivateEngine, engines=1, processes=1) as pool:
            summaries = pool.collect(runner, jobs, sample=sample, layout=dict(SEGMENTS, replay_cache=True),
                                     on_run=lambda _, run: writer.add(run))
    finally:
        writer.close_files()
    assert all("replay_cache" not in run for run in summaries)
    assert len(writer.shards.shards) == 2
    for shard in writer.shards.shards:
        with gzip.open(tmp_path / shard) as stream:
            run = json.load(stream)
        assert "_replay_macros" not in run and "replay_cache" not in run
        cached = read_shard_cache(tmp_path, shard, **META, expected_run_ids=[run["run_id"]])[run["run_id"]]
        for macro, row in zip(run["macros"], cached["macros"], strict=True):
            replay = prepare_replay(runner.vocabulary, [macro["steps"]])
            policy_steps = [s for s in macro["steps"] if not s["forced"]]
            expected_private = encode_private(policy_steps[0]["frame"]["privileged"])
            np.testing.assert_array_equal(row["privileged_row"], expected_private)
            assert row["reward"] == macro["reward"]
            for i, (step, (obs, mask, label, drawn)) in enumerate(zip(policy_steps, row["replay_steps"], strict=True)):
                assert obs._source is obs._digest is None
                assert obs == observation(step["frame"], **runner.vocabulary.reading)
                assert mask == replay.masks[i, :len(mask)].tolist()
                assert label == replay.labels[i].item()
                if sample:
                    assert torch.equal(torch.tensor(drawn), replay.reference[i, :len(mask)])
                else:
                    assert drawn is replay.reference is None

def assert_replay_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert actual.dtype == expected.dtype and torch.equal(actual, expected)
    elif isinstance(expected, np.ndarray):
        np.testing.assert_array_equal(actual, expected)
    elif is_dataclass(expected):
        for field in fields(expected):
            if field.name != "unregistered":  # vocabulary reports new names once per process
                assert_replay_equal(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, (tuple, list)):
        for a, b in zip(actual, expected, strict=True):
            assert_replay_equal(a, b)
    else:
        assert actual == expected


def test_stream_cache_matches_gzip_across_waves(tmp_path):
    learner, runner, _ = setup_round()
    vocab = runner.vocabulary
    paths = [tmp_path / name for name in ("runs-000", "practice")]
    with samplers(runner, PrivateEngine, engines=1, processes=1) as pool:
        for i, path in enumerate(paths):
            writer = WaveWriter(path, replay_cache=(vocab.digest, encoding_version(runner.model.config.architecture_version)))
            jobs = [("Ironclad", dict(seed=str(i), until_act=99, run_id=f"run-{i}", group="g"), None)]
            try:
                pool.collect(runner, jobs, sample=True, layout=dict(SEGMENTS, replay_cache=True),
                             on_run=lambda _, run: writer.add(run))
            finally:
                writer.close_files()
    shards = RunShards(paths)
    config = replace(learner.config, microbatch_size=2)

    def read():
        return [[([replace(item, macro=None, _lengths=None) for item in items], replay)
                 for items, replay in logical] for logical in
                loader.stream(shards, vocab, config, window_shards=2, shuffle=False)]

    with patch.object(loader, "observation", side_effect=AssertionError("parsed a frame")), \
         patch.object(shards, "read", side_effect=AssertionError("opened gzip")), \
         patch("main.network.critic.encode_private", side_effect=AssertionError("encoded private row")):
        cached = read()
    assert sum(map(len, cached)) > 1
    remove_cache(paths[0])
    mixed = read()
    remove_cache(paths[1])
    with patch.object(loader, "observation", wraps=loader.observation) as observe:
        canonical = read()
    assert observe.call_count > 0
    assert_replay_equal(cached, canonical)
    assert_replay_equal(mixed, canonical)


def test_teacher_distribution_uses_canonical_shard(monkeypatch):
    run = dict(status="complete", run_id="teacher", macros=[dict(phase="map", steps=[
        dict(forced=False, teacher_log_probs=[-0.5, -0.9])])], _replay_macros=[[]])
    monkeypatch.setattr(sampling, "_shard_line", lambda run: dict(member=b"canonical"))
    handed = sampling._handed(run, dict(trajectory=False, replay_cache=True))
    assert handed["member"] == b"canonical"
    assert "replay_cache" not in handed
