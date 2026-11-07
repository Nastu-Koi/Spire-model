"""Structure version 4 (ADR 0006): the tensors and the function of version 3, trained with
the global layers' relation bias kept sparse (flex attention) and the entity encoder
recomputed in blocks of rows; and the 450M profile."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import main.network.model as network
from main.play.testing import vocabulary_for
from main.data.shards import samples
from main.network.attention import flex_relation_biases
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import prepare_replay
from main.play.testing import demonstration

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _replay(version, *, device="cpu", backend="reference", seed=5):
    runs = [demonstration("Silent", f"v4-{i}", 7 + i, 2) for i in range(2)]
    config = replace(ModelConfig.tiny(), backend=backend, checkpoint_layers=True)
    vocabulary = vocabulary_for(runs, config)
    prepared = prepare_replay(vocabulary, [item.macro["steps"] for item in samples(runs)[:6]]).to(device)
    torch.manual_seed(seed)
    model = PolicyNetwork(replace(config, architecture_version=version)).to(device)
    return model, prepared


def _gradients(model, prepared):
    model.train()
    model.zero_grad(set_to_none=True)
    log_prob, entropy = model.replay(prepared)
    (log_prob.sum() + 0.1 * entropy.sum()).backward()
    return log_prob.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


def test_a_version_4_checkpoint_configuration_is_accepted_and_others_refused():
    values = dict(vars(ModelConfig.tiny()), architecture_version=4)
    assert ModelConfig.from_dict(values).architecture_version == 4
    with pytest.raises(ValueError, match="version 3 or 4"):
        ModelConfig.from_dict(dict(values, architecture_version=5))


def test_the_encoder_recomputed_in_blocks_gives_version_3s_values_and_gradients(monkeypatch):
    # Blocks of a few rows, so that every field and program pass is split.
    monkeypatch.setattr(network, "RECOMPUTE_FIELD_SLOTS", 16)
    old, prepared = _replay(3)
    new, _ = _replay(4)
    new.load_state_dict(old.state_dict())
    expected, wanted = _gradients(old, prepared)
    found, grads = _gradients(new, prepared)
    assert torch.allclose(found, expected, atol=1e-6)
    assert grads.keys() == wanted.keys()
    assert all(torch.allclose(grads[name], wanted[name], atol=1e-6) for name in wanted)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_sparse_bias_trains_as_the_dense_one():
    old, prepared = _replay(3, device="cuda", backend="sdpa")
    new, _ = _replay(4, device="cuda", backend="sdpa")
    new.load_state_dict(old.state_dict())
    for table in old.relation:  # tables with values, so that their gradients are not trivial
        torch.nn.init.normal_(table.weight, std=0.5)
        with torch.no_grad():
            table.weight[0].zero_()
    new.load_state_dict(old.state_dict())
    expected, wanted = _gradients(old, prepared)
    found, grads = _gradients(new, prepared)
    assert (found - expected).abs().max() < 1e-3
    tables = [f"relation.{i}.weight" for i in range(len(old.relation))]
    dense = torch.cat([wanted[name].flatten() for name in tables])
    sparse = torch.cat([grads[name].flatten() for name in tables])
    assert F.cosine_similarity(dense, sparse, dim=0) > 0.999
    # The row of "no relation" stays a constant zero, as on the dense path.
    assert all(grads[name][0].eq(0).all() for name in tables)
    # Sampling (no gradient) takes the dense bias, which CUDA graphs replay.
    batch = prepared.batch
    valid = torch.arange(batch.pad, device="cuda").unsqueeze(0) < batch.lengths.unsqueeze(1)
    new.eval()
    with torch.no_grad():
        assert all(isinstance(bias, torch.Tensor) for bias in new._relation_biases(batch.relations, valid))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_pair_with_two_relations_is_refused_by_the_sparse_bias():
    tables = [torch.nn.Embedding(16, 4, padding_idx=0).cuda()]
    valid = torch.ones(1, 4, dtype=torch.bool, device="cuda")
    edges = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 5]], device="cuda")
    with pytest.raises(ValueError, match="more than one relation"):
        flex_relation_biases(tables, edges, valid)
    assert len(flex_relation_biases(tables, edges[:1], valid)) == 1


def test_the_450m_profile_is_version_4_at_32_by_1024():
    spec = json.loads((CONFIGS / "rtxpro6000-450m.json").read_text())
    config = ModelConfig(**spec["model"])
    assert config.architecture_version == 4 and config.checkpoint_layers
    assert (config.layers, config.hidden_size, config.ffn_size) == (32, 1024, 3072)
    assert config.hidden_size // config.num_heads == 64 == config.local_size // config.local_heads
    assert 2 * config.local_size == config.hidden_size
    with torch.device("meta"):
        model = PolicyNetwork(config)
    assert 440e6 <= sum(p.numel() for p in model.parameters()) <= 470e6
