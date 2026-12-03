import gzip
import json
import pickle
import struct

import numpy as np
import pytest
import torch

from main.data.replay_cache import ReplayCacheWriter, read_shard_cache, remove_cache
from main.encoding.representation import observation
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
