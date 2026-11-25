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
        8,
        4,
        384,
        6,
    )
    assert config.architecture_version == 7 and not hasattr(model, "reader")
    assert 18_000_000 < sum(p.numel() for p in model.parameters()) < 23_000_000
    assert sum(isinstance(m, torch.nn.Linear) for m in model.value_head.combat.modules()) == 5
    assert model.value_head.combat is not model.value_head.outside
    for version in (3, 4, 5):
        with pytest.raises(ValueError):
            ModelConfig(architecture_version=version)


def test_value_backward_cannot_change_backbone_and_actor_optimizer_excludes_head():
    runs = [demonstration("Defect", "value-grad", 4, 2)]
    config = replace(ModelConfig.tiny(), asymmetric_value=False)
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


def test_actual_selected_move_is_critic_only_and_joint_value_has_backbone_gradients():
    from copy import deepcopy
    config = ModelConfig.tiny()
    run = demonstration("Ironclad", "critic-test", 5, 2)
    steps = run["macros"][0]["steps"]
    other = deepcopy(steps)
    for seq, move in ((steps, "RAGE_MOVE"), (other, "SLAM_MOVE")):
        for step in seq:
            step["frame"]["privileged"] = [dict(kind="selected_move", symbol="MOVE:SLUDGE_SPINNER." + move, order=0, act=0)]
    vocab = vocabulary_for([run], config)
    model = PolicyNetwork(config).eval()
    a, b = (prepare_replay(vocab, [seq]) for seq in (steps, other))
    with torch.no_grad():
        for head in (model.value_head.combat, model.value_head.outside):
            head.output.weight.normal_()
        model.value_head.projection.weight.normal_()
    assert not torch.equal(a.privileged, b.privileged)
    assert torch.equal(model.decision_log_probs(a), model.decision_log_probs(b))
    public = deepcopy(steps)
    for step in public:
        del step["frame"]["privileged"]
    zero = prepare_replay(vocab, [public])
    assert zero.privileged is None
    assert torch.equal(model.decision_log_probs(a), model.decision_log_probs(zero))
    assert not torch.equal(model.values(a), model.values(b))
    model.values(a).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.blocks.parameters())


def test_ema_clone_and_denoise_survive_strict_checkpoint_resume(tmp_path):
    from dataclasses import replace
    from main.learn.trainer import Learner
    from main.network import ema
    from main.encoding.vocabulary import Vocabulary
    from main.ppo import reduce_noise

    config = replace(ModelConfig.tiny(), split_phase_heads=False)
    model = PolicyNetwork(config)
    ema.reset(model)
    with torch.no_grad():
        model.query.weight.add_(1)
    model.enable_phase_heads()
    assert model.ema.keys() == model.state_dict().keys()
    assert torch.equal(model.ema["outside_query.weight"], model.query.weight)
    vocabulary = Vocabulary.from_frames([], model.config)
    learner = Learner(model, vocabulary, TrainConfig(precision="no"))
    groups = {g["name"]: g for g in learner.optimizer.param_groups}
    assert groups["critic_decay"]["lr"] == learner.config.critic_lr
    assert groups["critic_no_decay"]["lr"] == learner.config.critic_lr
    assert groups["critic_no_decay"]["weight_decay"] == 0.0
    assert any(p is model.value_head.kind.weight for p in groups["critic_no_decay"]["params"])
    initial = learner.scheduler.base_lrs.copy()
    n = learner.config.ppo_batch_size
    s = learner.config.ppo_step_size
    c_lr = learner.config.critic_lr
    reduce_noise(learner)
    assert learner.scheduler.base_lrs == [x/2 for x in initial]
    assert learner.config.ppo_batch_size == 2*n
    assert learner.config.ppo_step_size == 2*s
    assert learner.config.critic_lr == c_lr / 2
    learner.save(tmp_path / "policy")
    resumed, _ = Learner.load(tmp_path / "policy", "cpu")
    assert resumed.config.ppo_batch_size == 2*n
    assert resumed.config.ppo_step_size == 2*s
    assert resumed.config.critic_lr == c_lr / 2
    assert resumed.scheduler.base_lrs == learner.scheduler.base_lrs
    assert torch.equal(resumed.model.ema["outside_query.weight"], learner.model.ema["outside_query.weight"])


def test_explicit_vocabulary_expansion_resets_ema_for_new_symbol_rows(tmp_path, monkeypatch):
    import sys
    from main.encoding.vocabulary import Vocabulary
    from main.learn.trainer import Learner
    from scripts.expand_checkpoint_vocabulary import main as expand

    config = ModelConfig.tiny()
    complete = Vocabulary.from_frames([], config)
    state = complete.state()
    symbol = "end_hp_mean=<number>"
    state["symbols"].remove(symbol)
    old = Vocabulary.from_state(state, config)
    source, destination = tmp_path / "old", tmp_path / "expanded"
    learner = Learner(PolicyNetwork(config), old, TrainConfig(precision="no"))
    with torch.no_grad():
        learner.model.encoder.symbol.weight[1].fill_(3.5)
        learner.model.ema["encoder.symbol.weight"].zero_()
    learner.save(source, extra={"value_gate": {"passed": True}})
    monkeypatch.setattr(sys, "argv", ["expand", str(source), str(destination)])
    expand()
    resumed, _ = Learner.load(destination, "cpu")
    index = resumed.vocabulary.encode(symbol)
    assert index >= len(old.symbols)
    expected = torch.full_like(resumed.model.encoder.symbol.weight[1], 3.5)
    assert torch.equal(resumed.model.encoder.symbol.weight[index], expected)
    assert torch.equal(resumed.model.ema["encoder.symbol.weight"][index], expected)
    assert "value_gate" not in resumed.checkpoint_metadata


def test_outside_win_probability_scale_and_legacy_checkpoint_outputs():
    from dataclasses import asdict
    from main.env.rewards import GAE_REWARD_VERSION, PROGRESS_REWARD_VERSION

    config = ModelConfig.tiny()
    saved = asdict(config)
    del saved["outside_win_probability"]
    old_config = ModelConfig.from_dict(saved)
    assert old_config.reward_version == PROGRESS_REWARD_VERSION
    assert ModelConfig.from_dict(asdict(config)).reward_version == GAE_REWARD_VERSION
    model = PolicyNetwork(config)
    old = PolicyNetwork(old_config)
    with torch.no_grad():
        model.value_head.outside.output.bias.fill_(torch.logit(torch.tensor(.3)))
        model.value_head.combat.output.bias.fill_(-1.6)
    old.load_state_dict(model.state_dict())
    state = torch.zeros((2, config.hidden_size))
    phase = torch.tensor([False, True])
    values = model.value_from_state(state, phase)
    torch.testing.assert_close(values, torch.tensor([-.4, -1.6]))
    assert -1 - values[0].item() == pytest.approx(-.6)
    torch.testing.assert_close(old.value_from_state(state, phase)[0], torch.logit(torch.tensor(.3)))
    for logit in (-100., 100.):
        with torch.no_grad():
            model.value_head.outside.output.bias.fill_(logit)
        outside = model.value_from_state(state, phase)[0].item()
        assert -1 <= outside <= 1 and -2 <= -1 - outside <= 0


def test_private_transport_pads_slots_and_preserves_unknown_utf8():
    from main.network.critic import encode_private, pack_private, pad_private
    row = dict(kind="selected_move", symbol="新", order=2, act=1)
    data = encode_private([row])
    assert data.tolist() == [[1, 2, 3, 2], *[[byte + 2, 2, i + 4, 2] for i, byte in enumerate("新".encode())]]
    packed = pad_private([encode_private([]), data])
    assert packed[0].count_nonzero() == 0
    assert torch.equal(packed, pack_private([{}, {"privileged": [row]}]))
    assert pad_private([encode_private([])]) is None
