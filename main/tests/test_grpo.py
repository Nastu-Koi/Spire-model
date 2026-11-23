import copy
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from main.play.testing import vocabulary_for
from main.data.shards import samples
from main.env.protocol import ProtocolError
from main.learn.clipped import Clipped
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.network.policy import prepare_replay
from main.play.testing import demonstration


def setup(temperature=0.5):
    """A policy, a frozen copy of it, and a run's macro-actions as sampled decisions drawn
    by it at `temperature`: their log-probabilities are the policy's own."""
    config = ModelConfig.tiny()
    run = demonstration("Silent", "paths", 6, 3)
    vocabulary = vocabulary_for([run], config)
    torch.manual_seed(0)
    model = PolicyNetwork(config)
    reference = copy.deepcopy(model)
    items = samples([run])
    prepared = prepare_replay(vocabulary, [item.macro["steps"] for item in items])
    with torch.no_grad():
        drawn = model.replay(prepared, temperatures=[temperature] * len(items))[0]
    items = [replace(item, temperature=temperature, old_log_prob=float(log_prob), advantage=0.0)
             for item, log_prob in zip(items, drawn)]
    learner = SimpleNamespace(model=model, config=SimpleNamespace(precision="fp32"))
    return learner, reference, prepared, items


def gradient(learner, objective, prepared, items):
    learner.model.zero_grad(set_to_none=True)
    loss, entropy, accuracy = objective(learner, prepared, items)
    loss.sum().backward()
    norms = [p.grad.norm() for p in learner.model.parameters() if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def test_no_advantage_and_no_drift_from_the_reference_is_no_step():
    learner, reference, prepared, items = setup()
    objective = Clipped(reference, clip=0.2, kl=0.01)
    assert gradient(learner, objective, prepared, items) < 1e-6
    seen = objective.take()
    assert seen["ratio_mean"] == pytest.approx(1.0, abs=1e-5) and seen["kl"] == pytest.approx(0.0, abs=1e-6)
    assert seen["zero_share"] == 1.0 and seen["clip_fraction"] == 0.0
    # An advantage moves it.
    moved = [replace(item, advantage=1.0 if index % 2 else -1.0) for index, item in enumerate(items)]
    assert gradient(learner, objective, prepared, moved) > 1e-4
    assert objective.take()["zero_share"] == 0.0


def test_a_ratio_beyond_the_clip_in_the_advantages_direction_stops_pushing():
    learner, reference, prepared, items = setup()
    objective = Clipped(reference, clip=0.2, kl=0.0)
    # Drawn with half the probability the policy now gives it: r = 2.
    doubled = [replace(item, old_log_prob=item.old_log_prob - 0.6931471805599453) for item in items]
    up = [replace(item, advantage=1.0) for item in doubled]
    assert gradient(learner, objective, prepared, up) < 1e-6
    seen = objective.take()
    assert seen["ratio_mean"] == pytest.approx(2.0, rel=1e-4) and seen["clip_fraction"] == 1.0
    # A negative advantage at the same ratio is not clipped: the policy is pulled back.
    down = [replace(item, advantage=-1.0) for item in doubled]
    assert gradient(learner, objective, prepared, down) > 1e-4
    assert objective.take()["clip_fraction"] == 0.0
    # Inside the clip both directions push.
    assert gradient(learner, objective, prepared, [replace(item, advantage=1.0) for item in items]) > 1e-4


def gradients(learner, objective, prepared, items):
    learner.model.zero_grad(set_to_none=True)
    loss, _, _ = objective(learner, prepared, items)
    loss.sum().backward()
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                      for p in learner.model.parameters()])


def test_the_kl_pulls_back_toward_the_reference_and_is_what_is_reported():
    learner, reference, prepared, items = setup()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    objective = Clipped(reference, clip=0.2, kl=0.01)
    assert gradient(learner, objective, prepared, items) > 1e-6
    assert objective.take()["kl"] > 0
    assert all(not parameter.requires_grad for parameter in reference.parameters())
    assert objective.summary()["samples"] == len(items)


def test_the_kl_can_be_to_the_distributions_the_decisions_were_drawn_from():
    learner, reference, prepared, items = setup()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
        drawn = reference.decision_log_probs(prepared, [item.temperature for item in items])
    moved = [replace(item, advantage=1.0 if index % 2 else -1.0) for index, item in enumerate(items)]
    forward, recorded = Clipped(reference, clip=0.2, kl=0.01), Clipped(None, clip=0.2, kl=0.01)
    # Recorded as the reference would compute them, they are the same objective, with no pass of it.
    loss = forward(learner, prepared, moved)[0]
    assert torch.allclose(loss, recorded(learner, replace(prepared, reference=drawn), moved)[0])
    kl = recorded.take()["kl"]
    assert kl == pytest.approx(forward.take()["kl"]) and kl > 0
    with pytest.raises(ProtocolError, match="distribution"):
        recorded(learner, prepared, moved)


def test_a_decision_without_what_the_ratio_needs_is_refused():
    learner, reference, prepared, items = setup()
    with pytest.raises(ProtocolError, match="temperature"):
        Clipped(reference)(learner, prepared, [replace(items[0], temperature=None)] + items[1:])
    with pytest.raises(ValueError):
        Clipped(reference, clip=1.5)


def test_the_ratios_are_tallied_by_the_sign_of_the_advantage_with_their_largest():
    """Decisions by the sign of their advantage: how many, how many with a ratio above
    `OVER`, the largest ratio; summed over what was seen, the largest kept."""
    learner, reference, prepared, items = setup()
    objective = Clipped(reference, clip=0.2, kl=0.0)
    count = len(items)
    kinds = dict(negative=dict(advantage=-1.0), positive=dict(advantage=1.0), zero=dict(advantage=0.0))
    for ratio in (30.0, 2.0):  # above OVER, then not
        for changes in kinds.values():
            objective(learner, prepared, [replace(item, old_log_prob=item.old_log_prob - math.log(ratio), **changes)
                                          for item in items])
    seen = objective.take()
    for kind in ("negative", "positive"):
        assert seen[f"ratio_samples_{kind}"] == 2 * count and seen[f"ratio_over_{kind}"] == count
        assert seen[f"ratio_max_{kind}"] == pytest.approx(30.0, rel=1e-3)
    # A zero advantage is neither; nothing seen, no largest.
    assert sum(seen[f"ratio_samples_{kind}"] for kind in ("negative", "positive")) == 4 * count
    assert Clipped.means(None, 0)["ratio_max_negative"] is None


def test_without_a_kl_the_zero_advantage_samples_stay_in_their_batches_unrun_and_change_nothing():
    """A decision whose advantage is 0 has no loss and no gradient when there is no KL: a
    pass leaves it unpacked and unrun (`loader.pack`), and every step's gradient is the one
    of a pass that runs it."""
    from main.learn.loader import batches
    from main.learn.trainer import Learner
    from main.network.config import TrainConfig

    runs = [demonstration("Ironclad", f"unrun-{i}", 4 + i, 2) for i in range(3)]
    config = ModelConfig.tiny()
    vocabulary = vocabulary_for(runs, config)
    items = samples(runs)
    torch.manual_seed(3)
    start = PolicyNetwork(config).cpu()
    prepared = prepare_replay(vocabulary, [item.macro["steps"] for item in items])
    with torch.no_grad():
        drawn = start.replay(prepared, temperatures=[0.5] * len(items))[0]
    items = [replace(item, temperature=0.5, old_log_prob=float(log_prob),
                     advantage=(0.0, 0.7, -0.4)[index % 3]) for index, (item, log_prob) in enumerate(zip(items, drawn))]
    unrun = frozenset((item.run_id, item.index) for item in items if item.advantage == 0)
    assert unrun and len(unrun) < len(items)
    # Keep the nonzero macros' reduction shapes identical in both passes so that
    # the comparison isolates the skipped loss. Two logical batches form the
    # first AdamW update; the short final accumulation forms the second.
    training = TrainConfig(optimizer="adamw", precision="no", loader_workers=0, logical_batch_size=2,
                           microbatch_size=1, bootstrap_warmup_updates=0)
    found = {}
    for skip in (None, unrun):
        learner = Learner(copy.deepcopy(start), vocabulary, training)
        steps, step = [], learner.optimizer.step

        def recorded(*args, steps=steps, step=step, model=learner.model, **kwargs):
            steps.append({name: (None if p.grad is None else p.grad.clone()) for name, p in model.named_parameters()})
            return step(*args, **kwargs)

        learner.optimizer.step = recorded
        result = learner._optimize(batches(items, vocabulary, training, skip=skip), total=len(items),
                                   objective=Clipped(None, clip=0.2, kl=0.0), accumulate=2)
        found[skip is not None] = (result, steps, learner.model)
    (ran, ran_steps, ran_model), (left, left_steps, left_model) = found[False], found[True]
    assert ran["unrun"] == 0 and left["unrun"] == len(unrun)
    assert ran["samples"] == left["samples"] == len(items)
    assert ran["updates"] == left["updates"] == len(ran_steps) == 2
    for ran_step, left_step in zip(ran_steps, left_steps, strict=True):
        for name, gradient in ran_step.items():
            if gradient is None:
                assert left_step[name] is None
                continue
            assert torch.equal(left_step[name], gradient), name
    assert any(g is not None and g.abs().max() > 0 for step in ran_steps for g in step.values())
    torch.testing.assert_close(left_model.state_dict(), ran_model.state_dict(), rtol=0, atol=0)


def drifted(reference):
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))


def test_a_kl_coefficient_for_each_source_is_its_microbatchs_own():
    """κ by source: a microbatch takes its source's, the same objective as that one κ for every
    decision; a source at κ = 0 needs no reference at all; the summary tells the sources apart."""
    learner, reference, prepared, items = setup()
    drifted(reference)
    moved = [replace(item, advantage=1.0 if index % 2 else -1.0) for index, item in enumerate(items)]
    run, fights = [replace(item, source="run") for item in moved], [replace(item, source="fights") for item in moved]
    one, by_source = Clipped(reference, clip=0.2, kl=0.01), Clipped(reference, clip=0.2, kl=dict(run=0.01, fights=0.0))
    assert torch.allclose(one(learner, prepared, moved)[0], by_source(learner, prepared, run)[0])
    assert by_source(learner, prepared, fights)[0].shape == (len(items),)
    assert "sources" not in one.summary()
    sources = by_source.summary()["sources"]
    assert set(sources) == {"run", "fights"} and sources["run"]["samples"] == sources["fights"]["samples"] == len(items)
    assert sources["run"]["kl"] > 0 and sources["fights"]["kl"] == 0.0
    assert by_source.summary()["kl"] == pytest.approx(sources["run"]["kl"] / 2)
    # At κ = 0 the reference is not asked for: no recorded distribution, no frozen network.
    recorded = Clipped(None, clip=0.2, kl=dict(run=0.01, fights=0.0))
    recorded(learner, prepared, fights)
    with pytest.raises(ProtocolError, match="distribution"):
        recorded(learner, prepared, run)


def test_a_microbatch_of_no_one_known_source_is_refused():
    learner, reference, prepared, items = setup()
    objective = Clipped(reference, clip=0.2, kl=dict(run=0.01, fights=0.0))
    mixed = [replace(item, source="run" if index % 2 else "fights") for index, item in enumerate(items)]
    with pytest.raises(ProtocolError, match="KL coefficient"):
        objective(learner, prepared, mixed)
    with pytest.raises(ProtocolError, match="KL coefficient"):
        objective(learner, prepared, [replace(item, source="other") for item in items])
    with pytest.raises(ValueError):
        Clipped(reference, kl=dict(run=-0.1))


def test_an_update_skips_and_packs_each_wave_by_its_own_coefficient_and_budget(monkeypatch):
    """`group_update` with κ and a token budget by wave: the zero-advantage decisions of a wave
    at κ = 0 are left unrun, those of a wave with a KL are run; a wave with a budget of its own
    packs to it, the others to the profile's."""
    from main.learn import batches, grpo, streams

    tables = {"run": {("a", 0): 0.0, ("a", 1): 0.5}, "fight-groups": {("b", 0): 0.0, ("b", 1): -0.5}}
    shards = {name: SimpleNamespace(macros=2, source_counts={("Defect", "combat", "rollout"): 2})
              for name in tables}
    monkeypatch.setattr(batches, "priced_waves", lambda waves: {name: (shards[name], tables[name]) for name in waves})
    monkeypatch.setattr(grpo, "extent", lambda wave: {})
    made = {}

    def stream(learner, wave, weights, size, window, feeders, skip=None, token_budget=None):
        name = next(key for key, value in shards.items() if value is wave)
        made[name] = dict(skip=skip, token_budget=token_budget)
        return lambda: iter(())
    monkeypatch.setattr(streams, "batches", stream)
    seen = {}

    def fit(joint, *, total, on_update, objective, accumulate):
        seen.update(kl=objective.kl)
        return dict(sources={}, loss=0.0)
    learner = SimpleNamespace(config=SimpleNamespace(logical_batch_size=4, loader_feeders=2), fit=fit,
                              vocabulary=SimpleNamespace(digest="d"))
    reference = SimpleNamespace(model=None, vocabulary_digest=None)
    metrics = grpo.group_update(learner, {"run": "r", "fight-groups": "f"}, reference,
                                kl={"run": 0.1, "fight-groups": 0.0}, budgets={"fight-groups": 1000})
    assert made["run"] == dict(skip=None, token_budget=None)
    assert made["fight-groups"] == dict(skip=frozenset({("b", 0)}), token_budget=1000)
    assert seen["kl"] == {"run": 0.1, "fight-groups": 0.0}
    assert metrics["groups"]["unrun"] == 1 and metrics["groups"]["budgets"] == {"fight-groups": 1000}
    assert metrics["groups"]["kl"] == {"run": 0.1, "fight-groups": 0.0}
    with pytest.raises(ValueError, match="every wave"):
        grpo.group_update(learner, {"run": "r", "fight-groups": "f"}, reference, kl={"run": 0.1})


def test_an_update_weighs_its_decisions_by_phase_group_or_every_one_alike(monkeypatch):
    """`group_update`'s `phase_weights`: by default every (character, phase) group of a wave has the
    same share, so a decision of a rare phase weighs more; with `even` every decision weighs the
    same, the plain policy gradient. The update's record says which."""
    from main.learn import batches, grpo, streams

    counts = {("Defect", "map", "rollout"): 6, ("Defect", "rest_site", "rollout"): 2}
    shards = {name: SimpleNamespace(macros=8, source_counts=counts) for name in ("run", "fight-groups")}
    table = {("a", index): 0.5 for index in range(8)}
    monkeypatch.setattr(batches, "priced_waves", lambda waves: {name: (shards[name], table) for name in waves})
    monkeypatch.setattr(grpo, "extent", lambda wave: {})
    given = {}

    def stream(learner, wave, weights, size, window, feeders, skip=None, token_budget=None):
        given[next(key for key, value in shards.items() if value is wave)] = weights
        return lambda: iter(())
    monkeypatch.setattr(streams, "batches", stream)
    learner = SimpleNamespace(config=SimpleNamespace(logical_batch_size=4, loader_feeders=2),
                              fit=lambda joint, **options: dict(sources={}, loss=0.0),
                              vocabulary=SimpleNamespace(digest="d"))
    reference = SimpleNamespace(model=None, vocabulary_digest=None)
    waves = {"run": "r", "fight-groups": "f"}
    metrics = grpo.group_update(learner, waves, reference, phase_weights="group")
    assert metrics["groups"]["phase_weights"] == "group"
    for name in waves:
        assert given[name] == {("Defect", "map", "rollout"): pytest.approx(1 / 12),
                               ("Defect", "rest_site", "rollout"): pytest.approx(1 / 4)}
    metrics = grpo.group_update(learner, waves, reference, phase_weights="even")
    assert metrics["groups"]["phase_weights"] == "even"
    for name in waves:
        assert given[name] == {key: pytest.approx(1 / 8) for key in counts}
    with pytest.raises(ValueError, match="Phase weights"):
        grpo.group_update(learner, waves, reference, phase_weights="uniform")

