"""Regular PPO checkpoint ownership and content-based configuration identity."""
import hashlib
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from main import ppo


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    output = tmp_path / "output"
    checkpoints = tmp_path / "checkpoints"
    config = tmp_path / "config.json"
    rates = tmp_path / "rates.json"
    config.write_text('{"training": {}}')
    rates.write_text('{"muon": 0.01, "backbone": 0.01, "embedding": 0.01, "head": 0.01}')
    settings = ppo.Settings(
        checkpoint=str(tmp_path / "initial"), config=str(config), learning_rates=str(rates),
        distill_run=None, runs_per_character=1, characters=["Ironclad"], seed_root="test",
        exclude_seeds=[], workers=1, processes=None, max_steps=1, engine_root=None,
        ascensions=[], window_shards=1, clip=0.2, fight_groups=0, dev_seeds="dev",
    )
    model = SimpleNamespace(config=ppo.ModelConfig())
    cfg = ppo.TrainConfig()
    gate = dict(passed=True, min_outside_ev=0.1, min_combat_ev=0.1)

    def load(path, device, **kwargs):
        progress = (json.loads((path / "progress.json").read_text()) if path.name == "current"
                    else dict(value_gate=gate, reward_version=model.config.reward_version))

        def save(destination, extra=None):
            destination.mkdir(exist_ok=True)
            (destination / "progress.json").write_text(json.dumps(metadata | (extra or {})))

        metadata = progress.copy()
        learner = SimpleNamespace(model=model, config=cfg, vocabulary=SimpleNamespace(digest="vocab"),
                                  checkpoint_metadata=metadata, policy_version=0, save=save)
        return learner, dict(progress=progress)

    monkeypatch.setattr(ppo.Learner, "load", load)
    monkeypatch.setattr(ppo, "policy_digest", lambda model: "policy")
    monkeypatch.setattr(ppo, "Samplers", lambda *a, **kw: nullcontext(SimpleNamespace(clear_tables=lambda: None)))
    monkeypatch.setattr(ppo, "start_replay_server", lambda: None)
    monkeypatch.setattr(ppo, "RolloutRunner", lambda *a, **kw: None)
    monkeypatch.setattr(ppo, "excluded_seeds", lambda *a: set())
    monkeypatch.setattr(ppo, "round_seeds", lambda *a: {})
    monkeypatch.setattr(ppo, "start_jobs", lambda *a: [])
    monkeypatch.setattr(ppo, "_wave", lambda *a, **kw: cfg.ppo_batch_size)
    monkeypatch.setattr(ppo, "RunShards", lambda path: SimpleNamespace(macros=cfg.ppo_batch_size))
    monkeypatch.setattr(ppo.practice, "planned_starts", lambda *a: [])
    monkeypatch.setattr(ppo.gae, "price", lambda *a, **kw: None)
    monkeypatch.setattr(ppo.gae, "fit_epochs", lambda *a, **kw: [dict(duration_seconds=1, samples=1)])

    def run(directory=output):
        return ppo.run(directory, settings, "cpu", checkpoints, 1)

    run()
    return SimpleNamespace(run=run, identity=output / "iterate.json", report=output / "round-0001/report.json",
                           progress=checkpoints / "current/progress.json", config=config, rates=rates)


def test_empty_output_rejects_existing_current(experiment, tmp_path):
    other = tmp_path / "other"
    with pytest.raises(ValueError, match="original run identity"):
        experiment.run(other)
    assert not (other / "iterate.json").exists()


@pytest.mark.parametrize("file,field", [("config", "config_sha256"), ("rates", "learning_rates_sha256")])
def test_same_path_content_edit_rejected(experiment, file, field):
    path = getattr(experiment, file)
    identity = experiment.identity.read_bytes()
    assert json.loads(identity)["settings"][field] == hashlib.sha256(path.read_bytes()).hexdigest()
    # Even an edit that parses to identical settings changes the file's digest.
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="settings changed"):
        experiment.run()
    assert experiment.identity.read_bytes() == identity


def test_mismatched_checkpoint_identity_rejected(experiment):
    progress = json.loads(experiment.progress.read_text())
    progress["run_identity_sha256"] = "0" * 64
    experiment.progress.write_text(json.dumps(progress))
    with pytest.raises(ValueError, match="different PPO experiment"):
        experiment.run()


def test_same_experiment_resume_recovers_interrupted_report(experiment):
    identity = experiment.identity.read_bytes()
    progress = json.loads(experiment.progress.read_text())
    assert progress["run_identity_sha256"] == ppo._config_digest(json.loads(identity))
    experiment.report.unlink()
    assert experiment.run()["iterations"]["1"] == progress["ppo_report"]
    assert json.loads(experiment.report.read_text()) == progress["ppo_report"]
    assert experiment.identity.read_bytes() == identity


def test_legacy_resume_requires_matching_contract(experiment):
    contract = json.loads(experiment.identity.read_text())
    del contract["settings"]["config_sha256"], contract["settings"]["learning_rates_sha256"]
    experiment.identity.write_text(json.dumps(contract))
    progress = json.loads(experiment.progress.read_text())
    del progress["run_identity_sha256"]
    progress["ppo_experiment"] = dict(contract, experiment_id="foreign")
    experiment.progress.write_text(json.dumps(progress))
    with pytest.raises(ValueError, match="different PPO experiment"):
        experiment.run()
    assert json.loads(experiment.identity.read_text()) == contract
    progress["ppo_experiment"] = contract
    experiment.progress.write_text(json.dumps(progress))
    experiment.run()
    assert "config_sha256" in json.loads(experiment.identity.read_text())["settings"]
    experiment.run()  # Upgraded identity with the still-legacy current.


def test_sampling_summary_persists_full_run_win_rates(tmp_path):
    import gzip
    from main.data.index import HEADER, INDEX

    def write_index(directory, rows):
        directory.mkdir(parents=True, exist_ok=True)
        with gzip.open(directory / INDEX, "wt", encoding="utf-8") as f:
            f.write(json.dumps(HEADER) + "\n")
            for row in rows:
                f.write(json.dumps(row) + "\n")

    write_index(tmp_path / "runs-000", [
        {"character": "Ironclad", "victory": True, "outcome": "win"},
        {"character": "Ironclad", "victory": False, "outcome": "loss"},
        {"character": "Silent", "victory": False, "outcome": "loss"},
    ])
    write_index(tmp_path / "runs-001", [
        {"character": "Silent", "victory": True, "outcome": "win"},
    ])
    write_index(tmp_path / "practice", [
        {"character": "Ironclad", "victory": True, "outcome": "practice_win"},
    ])

    summary = ppo._sampling_summary({
        "runs-000": tmp_path / "runs-000",
        "runs-001": tmp_path / "runs-001",
        "practice": tmp_path / "practice",
    })
    assert summary["sampling_runs"] == 4
    assert summary["sampling_wins"] == 2
    assert summary["sampling_win_rate"] == pytest.approx(0.5)
    assert summary["sampling_by_character"] == {
        "Ironclad": {"wins": 1, "runs": 2, "win_rate": 0.5},
        "Silent": {"wins": 1, "runs": 2, "win_rate": 0.5},
    }


def test_ppo_uses_all_full_step_multiples_beyond_batch_size(tmp_path, monkeypatch):
    output = tmp_path / "output"
    checkpoints = tmp_path / "checkpoints"
    config = tmp_path / "config.json"
    config.write_text('{"training": {"ppo_batch_size": 8, "ppo_step_size": 4, "logical_batch_size": 4}}')
    settings = ppo.Settings(
        checkpoint=str(tmp_path / "initial"), config=str(config), learning_rates=None,
        distill_run=None, runs_per_character=1, characters=["Ironclad"], seed_root="test",
        exclude_seeds=[], workers=1, processes=None, max_steps=1, engine_root=None,
        ascensions=[], window_shards=1, clip=0.2, fight_groups=0, dev_seeds="dev",
    )
    model = SimpleNamespace(config=ppo.ModelConfig())
    cfg = ppo.TrainConfig(ppo_batch_size=8, ppo_step_size=4, logical_batch_size=4)
    gate = dict(passed=True, min_outside_ev=0.1, min_combat_ev=0.1)

    def load(path, device, **kwargs):
        metadata = dict(value_gate=gate, reward_version=model.config.reward_version)
        learner = SimpleNamespace(model=model, config=cfg, vocabulary=SimpleNamespace(digest="vocab"),
                                  checkpoint_metadata=metadata, policy_version=0,
                                  save=lambda dst, extra=None: dst.mkdir(exist_ok=True))
        return learner, dict(progress=metadata)

    seen_sizes = []
    monkeypatch.setattr(ppo.Learner, "load", load)
    monkeypatch.setattr(ppo, "policy_digest", lambda m: "policy")
    monkeypatch.setattr(ppo, "Samplers", lambda *a, **kw: nullcontext(SimpleNamespace(clear_tables=lambda: None)))
    monkeypatch.setattr(ppo, "start_replay_server", lambda: None)
    monkeypatch.setattr(ppo, "RolloutRunner", lambda *a, **kw: None)
    monkeypatch.setattr(ppo, "excluded_seeds", lambda *a: set())
    monkeypatch.setattr(ppo, "round_seeds", lambda *a: {})
    monkeypatch.setattr(ppo, "start_jobs", lambda *a: [])
    monkeypatch.setattr(ppo, "_wave", lambda *a, **kw: 15)
    monkeypatch.setattr(ppo, "RunShards", lambda path: SimpleNamespace(macros=15))
    monkeypatch.setattr(ppo.practice, "planned_starts", lambda *a: [])
    monkeypatch.setattr(ppo.gae, "price", lambda *a, **kw: seen_sizes.append(kw["size"]))
    monkeypatch.setattr(ppo.gae, "fit_epochs", lambda *a, **kw: [dict(duration_seconds=1, samples=12)])

    ppo.run(output, settings, "cpu", checkpoints, 1)
    assert seen_sizes == [12]
