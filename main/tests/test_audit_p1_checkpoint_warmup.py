import json
import os
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from main.env.seeds import canonical, round_seeds, split_group
from main.learn import value
from main.network import checkpoint
from main.network.config import ModelConfig, TrainConfig
from main.network.model import PolicyNetwork
from main.play.testing import vocabulary_for


def parent_checkpoint(path, progress):
    config = ModelConfig.tiny()
    model = PolicyNetwork(config)
    vocab = vocabulary_for([], config)
    checkpoint.save_checkpoint(path, model, vocab, progress=progress, training=TrainConfig(precision="no"))
    return model, vocab


@pytest.mark.skipif(os.open not in os.supports_dir_fd, reason="requires directory-relative open")
@pytest.mark.parametrize("keep_old", [True, False])
def test_swap_after_manifest(tmp_path, monkeypatch, keep_old):
    path = tmp_path / "current"
    model, vocab = parent_checkpoint(path, {"generation": 1})
    name, param = next(model.named_parameters())
    first = param.detach().clone()
    with torch.no_grad():
        param.add_(1)
    second = param.detach().clone()
    if keep_old:
        # Pause writer cleanup immediately after the real directory exchange.
        monkeypatch.setattr(checkpoint.shutil, "rmtree", lambda *a, **kw: None)
    read_manifest = json.load

    def swap(stream):
        manifest = read_manifest(stream)
        if manifest.get("progress", {}).get("generation") == 1:
            checkpoint.save_checkpoint(path, model, vocab, overwrite=True, progress={"generation": 2})
        return manifest

    monkeypatch.setattr(checkpoint.json, "load", swap)
    loaded, _, manifest = checkpoint.load_model(path)
    assert manifest["progress"]["generation"] == (1 if keep_old else 2)
    expected = first if keep_old else second
    assert torch.equal(dict(loaded.named_parameters())[name], expected)
    assert json.loads((path / "manifest.json").read_text())["progress"]["generation"] == 2


def test_reset_preserves_and_merges_seed_manifests(tmp_path, monkeypatch):
    from main.learn import combat_targets
    from main.play import sampling

    parent = tmp_path / "parent"
    group = split_group("import")
    parent_checkpoint(parent, dict(training_seeds=[" old ", group], validation_seeds=[" prior "], updates=17))
    monkeypatch.setattr(sampling, "Samplers", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(value, "_warmup_wave", lambda *a: 1)
    monkeypatch.setattr(value, "RunShards", Mock())
    targets = {0: 0., 1: 1.}
    monkeypatch.setattr(combat_targets, "warmup_targets", lambda *a, **kw: (targets, {}))
    fitter = Mock()
    fitter.read.return_value = targets
    fitter.fit.return_value = {}
    monkeypatch.setattr(value, "Values", Mock(return_value=fitter))
    monkeypatch.setattr(value, "aux_targets_for", lambda *a: {})
    monkeypatch.setattr(value, "evaluate_aux", lambda *a: {})
    chars = ["Ironclad"]
    value.warmup_value_checkpoint(parent, tmp_path, device="cpu", seed_root="demo", characters=chars,
                                  target_decisions=2, runs_per_wave=1, held_runs=1, reset_critic=True)
    progress = json.loads((tmp_path / "calibrated" / "manifest.json").read_text())["progress"]
    train = [round_seeds("demo:warmup", n, 1, characters=chars)[chars[0]][0] for n in (1, 2)]
    held = round_seeds("demo:warmup-held", 1, 1, characters=chars)[chars[0]][0]
    assert progress["training_seeds"] == sorted([canonical("old"), group, *train])
    assert progress["validation_seeds"] == sorted([canonical("prior"), held])
    assert progress["source_updates"] == 17


@pytest.mark.parametrize("name", ["warmup-wave-001", "warmup-held"])
def test_wave_identity(tmp_path, monkeypatch, name):
    from main import ppo
    from main.env.value_boundaries import value_target_version
    from main.env.rewards import DENSE_REWARD_VERSION

    sample = Mock(return_value=3)
    monkeypatch.setattr(ppo, "_wave", sample)
    runner = SimpleNamespace(digest="first", vocabulary=SimpleNamespace(digest="v"), ascension=10,
                             reward_version=DENSE_REWARD_VERSION, temperatures={}, precision="no")
    directory = tmp_path / name

    def wave(seeds):
        return value._warmup_wave(None, runner, directory, {"Ironclad": seeds}, name, "dense", ["Ironclad"])

    assert wave(["a", "b"]) == wave(["a", "b"]) == 3
    marker = directory / "sampling-identity.json"
    assert json.loads(marker.read_text())["value_target_version"] == value_target_version(runner.reward_version)
    with pytest.raises(ValueError, match="identity"):
        wave(["b", "a"])
    runner.digest = "second"
    with pytest.raises(ValueError, match="identity"):
        wave(["a", "b"])
    marker.unlink()
    (directory / "index.jsonl").touch()
    with pytest.raises(ValueError, match="identity"):
        wave(["a", "b"])
    assert sample.call_count == 2


def test_load_model_ema_weights(tmp_path):
    from main.network import ema

    path = tmp_path / "ckpt"
    config = ModelConfig.tiny()
    model = PolicyNetwork(config)
    vocab = vocabulary_for([], config)
    ema.reset(model)
    name, param = next(model.named_parameters())
    shadow_value = param.detach().clone()
    with torch.no_grad():
        param.add_(1.0)
    raw_value = param.detach().clone()
    checkpoint.save_checkpoint(path, model, vocab, progress={}, training=TrainConfig(precision="no"))

    raw_loaded, _, _ = checkpoint.load_model(path, weights="raw")
    ema_loaded, _, _ = checkpoint.load_model(path, weights="ema")
    assert torch.equal(dict(raw_loaded.named_parameters())[name], raw_value)
    assert torch.equal(dict(ema_loaded.named_parameters())[name], shadow_value)
