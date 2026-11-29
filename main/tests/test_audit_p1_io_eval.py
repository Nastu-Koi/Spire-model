import gzip
import json
import sys

import pytest
import torch

from main.data.index import ShardWriter, member, read_index
from main.encoding.vocabulary import Vocabulary
from main.network.checkpoint import load_model, save_checkpoint
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.play import digests, fights
from main.play.evaluation import compare_evaluations
from main.play.groups import WaveWriter
from scripts import expand_checkpoint_vocabulary


@pytest.mark.parametrize("legacy", [False, True])
def test_open_flushed_index_is_readable(tmp_path, legacy):
    row = dict(contract="contract", split_group="seed", run_id="old")
    if legacy:
        writer = ShardWriter(tmp_path, 2)
        writer.write(member(row), row, 1, {})
        writer.close()
    writer = ShardWriter(tmp_path, 2, flush=True, resume=legacy)
    try:
        expected = ["old"] if legacy else []
        assert [r["run_id"] for r in read_index(tmp_path)] == expected
        for run_id in ("one", "two"):
            writer.write(member(dict(run_id=run_id)), dict(row, run_id=run_id), 1, {})
            expected.append(run_id)
            rows = read_index(tmp_path)
            assert [r["run_id"] for r in rows] == expected
            with gzip.open(tmp_path / rows[-1]["shard"], "rt") as stream:
                assert json.loads(stream.readlines()[-1])["run_id"] == run_id
    finally:
        writer.close()


def test_wave_commits_after_auxiliary_flush_and_can_retry(tmp_path, monkeypatch):
    def add(writer):
        run = dict(run_id="job", character="Silent", seed="A", ascension=10, status="complete",
                   group="A", outcome="loss", source="rollout", contract={}, stored_steps=1,
                   phases={"combat": 1}, digest=member({"run_id": "job"}), member=member({}),
                   fight_records=[dict(run_id="job", save=None, died=True, kind="normal")])
        writer.add(run)

    def fail_at_commit(*args):
        assert list(digests.entries(tmp_path / digests.FILE)) == [{"run_id": "job"}]
        assert len(fights.read_rows(tmp_path / fights.FILE)) == 1
        raise OSError("interrupted before commit")

    writer = WaveWriter(tmp_path, fight_entries=True, async_io=False)
    monkeypatch.setattr(writer.shards, "write", fail_at_commit)
    try:
        with pytest.raises(OSError, match="before commit"):
            add(writer)
        assert read_index(tmp_path) == []
    finally:
        writer.close_files()
    writer = WaveWriter(tmp_path, resume=True, fight_entries=True, async_io=False)
    try:
        add(writer)
        assert len(read_index(tmp_path)) == len(list(digests.entries(tmp_path / digests.FILE))) == 1
        assert len(fights.read_rows(tmp_path / fights.FILE)) == 1
    finally:
        writer.close_files()


def test_catalog_override_is_opt_in():
    config = ModelConfig.tiny()
    vocabulary = Vocabulary(["old"])
    state = dict(vocabulary.state(), mechanism_catalog_sha256="old")
    with pytest.raises(ValueError, match="catalog changed"):
        Vocabulary.from_state(state, config)
    restored = Vocabulary.from_state(state, config, allow_catalog_mismatch=True)
    assert restored.lookup == vocabulary.lookup
    assert restored.state() == vocabulary.state()


@pytest.mark.parametrize("digest_only", [False, True])
def test_official_checkpoint_migration(tmp_path, monkeypatch, digest_only):
    config = ModelConfig.tiny()
    saved = Vocabulary.from_state(Vocabulary(["legacy-symbol"]).state(), config)
    expanded = saved.expanded(alpha_rules=config.asymmetric_value)
    if digest_only:
        saved = expanded
    source, output = tmp_path / "source", tmp_path / "migrated"
    model = PolicyNetwork(config)
    save_checkpoint(source, model, saved)
    path = source / "manifest.json"
    historical = json.loads(path.read_text())
    historical["vocabulary"]["mechanism_catalog_sha256"] = "old"
    path.write_text(json.dumps(historical))
    monkeypatch.setattr(sys, "argv", ["expand_checkpoint_vocabulary", str(source), str(output)])
    expand_checkpoint_vocabulary.main()
    loaded, vocab, migrated = load_model(output)
    assert json.loads(path.read_text()) == historical
    assert migrated["vocabulary"] == expanded.state()
    count = len(saved.symbols)
    assert vocab.symbols[:count] == saved.symbols
    weights = loaded.encoder.symbol.weight
    torch.testing.assert_close(weights[:count], model.encoder.symbol.weight[:count])
    if not digest_only:
        new = weights[count:len(vocab.symbols)]
        assert len(new) > 0
        torch.testing.assert_close(new, model.encoder.symbol.weight[1].expand_as(new))


def evaluation(directory, runs, seeds=None):
    (directory / "metadata").mkdir(parents=True)
    assigned = seeds if seeds is not None else [r["seed"] for r in runs]
    (directory / "metadata/seeds.json").write_text(json.dumps({"Silent": assigned}))
    for i, run in enumerate(runs):
        (directory / f"Silent-{i}.json").write_text(json.dumps(run))
    return directory


RUN = dict(character="Silent", seed="A", ascension=10, status="complete", victory=True)


@pytest.mark.parametrize("change,seeds", [
    ({"seed": "B"}, None), ({"seed": "B"}, ["A"]), ({"character": "Defect"}, None),
    ({"ascension": 0}, None),
])
def test_compare_rejects_mismatched_runs(tmp_path, change, seeds):
    first = evaluation(tmp_path / "first", [RUN])
    second = evaluation(tmp_path / "second", [dict(RUN, **change)], seeds)
    with pytest.raises(ValueError, match="identity|assignments|ascension"):
        compare_evaluations([first, second])


def test_compare_counts_attempts_and_tests_only_completed_pairs(tmp_path):
    first = [dict(RUN, seed=" oI "), dict(RUN, seed="B"), dict(RUN, seed="C", status="engine_error")]
    second = [dict(RUN, seed="01", victory=False), dict(RUN, seed="B", status="engine_error"),
              dict(RUN, seed="C")]
    report = compare_evaluations([evaluation(tmp_path / "first", first), evaluation(tmp_path / "second", second)])
    assert [e["report"]["pooled"]["attempts"] for e in report["evaluations"]] == [3, 3]
    paired = report["paired"]
    for view in (paired, paired["head"], paired["by_character"]["Silent"]):
        assert (view["pairs"], view["comparable_pairs"], view["infrastructure_failures"]) == (3, 1, 2)
        assert view["win"]["pairs"] == 1
        assert (view["win"]["only_first"], view["win"]["only_second"]) == (1, 0)
        assert view["act_1_passed"]["pairs"] == view["act_2_passed"]["pairs"] == 1
