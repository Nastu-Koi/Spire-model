"""Versioned public architecture and optimizer boundaries."""

from dataclasses import replace
import pytest
import torch
from main.network.config import ModelConfig, TrainConfig
from main.network.model import PolicyNetwork, ValueHead
from main.network.optim import build_optimizer
from main.network.policy import prepare_replay
from main.play.testing import demonstration, vocabulary_for
from main.encoding.batch import collate
from main.encoding.representation import observation
from main.tests.test_encoding import frame, action


def test_default_model_is_single_stack_and_near_budget():
    config = ModelConfig()
    model = PolicyNetwork(config)
    assert (config.layers, config.pre_layers, config.hidden_size, config.num_heads) == (
        16,
        4,
        288,
        6,
    )
    assert config.architecture_version == 7 and not hasattr(model, "reader")
    assert 19_000_000 < sum(p.numel() for p in model.parameters()) < 23_000_000
    assert sum(isinstance(m, torch.nn.Linear) for m in model.value_head.modules()) == 5
    for version in (3, 4, 5):
        with pytest.raises(ValueError):
            ModelConfig(architecture_version=version)


def test_value_backward_cannot_change_backbone_and_actor_optimizer_excludes_head():
    runs = [demonstration("Defect", "value-grad", 4, 2)]
    config = ModelConfig.tiny()
    vocab = vocabulary_for(runs, config)
    model = PolicyNetwork(config)
    prepared = prepare_replay(vocab, [runs[0]["macros"][0]["steps"]])
    prediction = model.values(prepared)
    (prediction - 1).square().mean().backward()
    assert any(p.grad is not None for p in model.value_head.parameters())
    assert all(
        p.grad is None
        for name, p in model.named_parameters()
        if not name.startswith("value_head.")
    )
    optimizer = build_optimizer(model, TrainConfig(optimizer="adamw"))
    actor_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    assert not actor_ids.intersection(id(p) for p in model.value_head.parameters())


@pytest.mark.parametrize("backend", ["reference", "sdpa"])
def test_rules_are_contextual_differentiable_and_do_not_remove_candidates(backend):
    config = replace(ModelConfig.tiny(), architecture_version=6, backend=backend)
    f = frame(
        [
            dict(
                ref="enemy",
                entity_type="enemy",
                content_id="MONSTER.DAMP_CULTIST",
                hp=50,
                max_hp=54,
            )
        ],
        [action("end", "END_TURN"), action("other", "PLAY_CARD")],
    )
    from main.encoding.vocabulary import Vocabulary

    vocab = Vocabulary.from_frames([f], config)
    model = PolicyNetwork(config)
    obs = observation(f)
    batch = collate([obs], vocab)
    hidden = model.hidden(batch)
    assert hidden.shape[1] > len(obs.tokens)
    loss = hidden[0, obs.action_indices[0]].square().sum()
    loss.backward()
    assert model.rule_queries.grad is not None
    assert torch.isfinite(model.rule_queries.grad).all()
    assert any(p.grad is not None for p in model.reader.parameters())
    f["public"]["entities"][0]["hp"] = 1
    other = model.hidden(collate([observation(f)], vocab))
    assert not torch.allclose(hidden[0, 0], other[0, 0])
