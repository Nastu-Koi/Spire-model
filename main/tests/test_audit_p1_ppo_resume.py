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
    monkeypatch.setattr(ppo, "excluded_seeds", lambda files, seeds: set(seeds))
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
    monkeypatch.setattr(ppo, "excluded_seeds", lambda files, seeds: set(seeds))
    monkeypatch.setattr(ppo, "round_seeds", lambda *a: {})
    monkeypatch.setattr(ppo, "start_jobs", lambda *a: [])
    monkeypatch.setattr(ppo, "_wave", lambda *a, **kw: 15)
    monkeypatch.setattr(ppo, "RunShards", lambda path: SimpleNamespace(macros=15))
    monkeypatch.setattr(ppo.practice, "planned_starts", lambda *a: [])
    monkeypatch.setattr(ppo.gae, "price", lambda *a, **kw: seen_sizes.append(kw["size"]))
    monkeypatch.setattr(ppo.gae, "fit_epochs", lambda *a, **kw: [dict(duration_seconds=1, samples=12)])

    ppo.run(output, settings, "cpu", checkpoints, 1)
    assert seen_sizes == [12]


@pytest.mark.parametrize("epochs,kl,fail_hook", [(1, 0., False), (2, 0., False), (2, 1., False), (2, 0., True)])
def test_epoch_hook_after_replay_cleanup(monkeypatch, epochs, kl, fail_hook):
    from main.data import shards
    from main.learn import advantage, clipped, loader

    events = []
    cfg = ppo.TrainConfig(ppo_batch_size=1, ppo_step_size=1, logical_batch_size=1)
    agent = SimpleNamespace(config=cfg, vocabulary=None, model=None, updates=0)
    table = {("game", 0): 0.}
    monkeypatch.setattr(shards, "RunShards", lambda _: SimpleNamespace(source_counts={"game": 1}))
    monkeypatch.setattr(advantage, "read", lambda _: table)
    monkeypatch.setattr(advantage, "read_targets", lambda _: table)
    monkeypatch.setattr(advantage, "read_aux", lambda _: {})
    monkeypatch.setattr(clipped, "with_advantages", lambda *a, **kw: lambda batch: (batch, None))
    monkeypatch.setattr(clipped.Clipped, "summary", lambda _: dict(approx_kl=kl, entropy_by_phase={}))
    monkeypatch.setattr(loader, "_release_shared", lambda: events.append("released"))

    def stream(*a, **kw):
        try:
            yield [([SimpleNamespace(run_id="game", index=0)], None)]
        finally:
            events.append("closed")

    def fit(batches, **kw):
        list(batches)
        agent.updates += 1
        return dict(samples=1)

    def hook(epoch, report):
        assert events == ["closed", "released"]
        assert epoch == 0 and report["optimizer_steps"] == 1
        events.append("hook")
        if fail_hook:
            raise RuntimeError("hook failed")

    monkeypatch.setattr(loader, "stream", stream)
    agent.fit = fit
    with pytest.raises(RuntimeError, match="hook failed") if fail_hook else nullcontext():
        reports = ppo.gae.fit_epochs(agent, {"wave": "path"}, epochs=epochs, clip=.2, window_shards=1,
                                     target_kl=.1, on_epoch_end=hook)
        assert len(reports) == (1 if kl else epochs)
    assert events.count("hook") == int(epochs > 1 and not kl)
    assert events[-1] == "released"


@pytest.mark.parametrize("fail_training", [False, True])
def test_async_first_wave_snapshot_refill_and_shutdown(tmp_path, monkeypatch, fail_training):
    from contextlib import contextmanager
    from threading import Event, current_thread, enumerate as threads

    import torch

    class TinyModel(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.weight = torch.nn.Parameter(torch.tensor(0.))

        def enable_compile(self, enabled):
            pass

    cfg = ppo.TrainConfig(async_collection=True, ppo_batch_size=2, ppo_step_size=1, logical_batch_size=1)
    model = TinyModel(ppo.ModelConfig())
    model.weight.data.fill_(3.)
    settings = ppo.Settings(str(tmp_path/"initial"), None, None, 1, ["Ironclad"], "test", [], 1, None,
                            1, None, [], 1, None, .2, 0, "dev")
    metadata = dict(value_gate=dict(passed=True, min_outside_ev=.1, min_combat_ev=.1))
    def save(dst, extra=None):
        dst.mkdir(exist_ok=True)
        metadata.update(extra or {})

    agent = SimpleNamespace(model=model, config=cfg, vocabulary=SimpleNamespace(digest="v"), policy_version=0,
                            checkpoint_metadata=metadata, save=save)
    started, resume, ended = Event(), Event(), Event()
    calls = []

    @contextmanager
    def samplers(factory, actor, vocab, **kw):
        assert actor is not model and not actor.training and not actor.weight.requires_grad

        def clear():
            assert not started.is_set() or ended.is_set()

        try:
            yield SimpleNamespace(model=actor, clear_tables=clear)
        finally:
            assert ended.is_set()
            assert not any(t.name.startswith("prefetch") for t in threads())

    def wave(pool, runner, directory, jobs, *, timings, **kw):
        assert runner.model is pool.model
        n = runner.iteration
        assert runner.version == n - 1
        if n == 2 and directory.name == "runs-000":
            assert current_thread().name.startswith("prefetch")
            started.set()
            assert resume.wait(3)
            ended.set()
        assert runner.model.weight.item() == (3 if n == 1 else 4)
        calls.append((n, directory.name, jobs[0][1]["seed"]))
        timings[directory.name] = dict(new_decisions=1)
        return 1

    def fit(agent, waves, *, on_epoch_end=None, **kw):
        agent.policy_version += 1
        model.weight.data.add_(1)
        if on_epoch_end:
            on_epoch_end(0, {})
            assert started.wait(3)
            model.weight.data.add_(5)
            resume.set()
            if fail_training:
                raise RuntimeError("epoch 2 failed")
        return [dict(duration_seconds=.01, samples=2)]

    monkeypatch.setattr(ppo, "_CollectionActor", TinyModel)
    monkeypatch.setattr(ppo, "Samplers", samplers)
    monkeypatch.setattr(ppo.Learner, "load", lambda *a, **kw: (agent, {}))
    monkeypatch.setattr(ppo, "policy_digest", lambda m: "initial")
    monkeypatch.setattr(ppo, "RolloutRunner", lambda model, vocab, **kw: SimpleNamespace(model=model, **kw))
    monkeypatch.setattr(ppo, "excluded_seeds", lambda files, seeds: set(seeds))
    # Force collisions between rounds and waves so disjointness requires the exclusion set.
    monkeypatch.setattr(ppo, "round_seeds", lambda root, n, counts, exclude, chars:
                        {chars[0]: [next(str(i) for i in range(8) if str(i) not in exclude)]})
    monkeypatch.setattr(ppo, "start_replay_server", lambda: None)
    monkeypatch.setattr(ppo, "RunShards", lambda path: SimpleNamespace(macros=1))
    monkeypatch.setattr(ppo, "_wave", wave)
    monkeypatch.setattr(ppo.practice, "planned_starts", lambda *a: [])
    monkeypatch.setattr(ppo.gae, "price", lambda *a, **kw: None)
    monkeypatch.setattr(ppo.gae, "fit_epochs", fit)
    output = tmp_path/"output"
    with pytest.raises(RuntimeError, match="epoch 2 failed") if fail_training else nullcontext():
        ppo.run(output, settings, "cpu", tmp_path/"checkpoints", 2)
    if not fail_training:
        assert calls == [(1, "runs-000", "0"), (1, "runs-001", "1"),
                         (2, "runs-000", "2"), (2, "runs-001", "3")]
        for n in (1, 2):
            report = json.loads((output/f"round-{n:04d}"/"report.json").read_text())
            assert report["async_prefetched"] == (n == 2)
            assert (report["prefetch_overlap_seconds"] > 0.) == (n == 2)
        assert not (output/"round-0003").exists()


def test_periodic_archive_and_eval_preserve_resume_identity(experiment, monkeypatch):
    eval_calls = []
    rest_calls = []

    def fake_eval(checkpoint, dev_seeds, output_dir, *, device, ascension, workers):
        eval_calls.append((checkpoint.name, dev_seeds, output_dir.name, ascension, workers))
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "report.json").write_text("{}")

    monkeypatch.setattr(ppo, "_run_periodic_eval", fake_eval)
    monkeypatch.setattr(
        ppo,
        "Samplers",
        lambda *a, **kw: nullcontext(SimpleNamespace(clear_tables=lambda: None, rest=lambda: rest_calls.append(1))),
    )
    output = experiment.identity.parent
    checkpoints = experiment.progress.parent.parent
    saved = json.loads(experiment.identity.read_text())["settings"]
    clean = {k: v for k, v in saved.items() if k not in ("config_sha256", "learning_rates_sha256")}
    settings = ppo.Settings(**clean)
    ppo.run(output, settings, "cpu", checkpoints, 2, archive_every=2, eval_every=2)
    assert (checkpoints / "round-0002" / "progress.json").is_file()
    assert eval_calls == [("round-0002", "dev", "eval-r0002-ema", 10, 1)]
    assert rest_calls == [1]
