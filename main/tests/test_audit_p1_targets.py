from contextlib import ExitStack
from dataclasses import replace

import pytest
import torch

from main.env.rewards import DENSE_REWARD_VERSION
from main.learn.combat_targets import FightTargets
from main.network.config import ModelConfig
from main.network.policy import prepare_replay
from main.play.rollout import RolloutRunner
from main.tests.journeys import Journey, learner


class ActThree(Journey):
    """Script the encounter kinds and terminal outcome while the policy plays each room."""

    def __init__(self, kinds, victory=True):
        super().__init__(rooms=len(kinds))
        self.kinds, self.victory = kinds, victory

    def is_boss(self, room):
        return self.kinds[room] == "boss"

    def enter_room(self):
        self.enter(f"room-{self.room}", 3, self.kinds[self.room])

    def frame(self):
        frame = super().frame()
        for event in frame["events"]:
            if event["type"] != "encounter_completed":
                continue
            last = self.room + 1 == self.rooms
            event.update(act=3, kind=self.kinds[self.room], final_in_act=last)
            if last:
                outcome = dict(victory=self.victory, hp=37 if self.victory else 0, max_hp=80)
                frame.update(boundary="terminal", public=dict(phase="terminal", outcome=outcome),
                             legal=dict(candidates=[]))
                frame["events"] = ([event] if self.victory else []) + [
                    dict(type="run_completed", act=3, victory=self.victory, final_boss_defeated=self.victory)
                ]
        return frame

    def send(self, command):
        if command["cmd"] == "fight_value_boundary":
            entry = dict(current_hp=75, max_hp=80)
            player = entry if command["died"] else dict(entry, current_hp=50)
            return dict(type="fight_value_boundary", entry_player=entry, context=dict(players=[player]))
        return super().send(command)

    def value_map(self, save):
        return dict(public=dict(phase="map"), privileged=["same map"], hp=save["players"][0]["current_hp"])


@pytest.fixture(scope="module", params=[False, True], ids=["terminal", "dense"])
def agent(request):
    dense = request.param
    return learner(model_config=replace(ModelConfig.tiny(), dense_progress_rewards=dense,
                                        outside_win_probability=not dense))


@pytest.mark.parametrize(("ascension", "kinds", "victory", "practice", "expected"), [
    pytest.param(0, ["boss"], True, False, ["win"], id="a0-single"),
    pytest.param(10, ["boss", "boss"], True, False, ["survived", "win"], id="a10-both"),
    pytest.param(10, ["boss", "boss"], False, False, ["survived", "death"], id="a10-second-death"),
    pytest.param(0, ["normal", "boss"], True, True, ["survived"], id="practice-normal"),
    pytest.param(0, ["boss"], True, True, ["win"], id="practice-final-boss"),
])
def test_combat_boundaries_and_targets(agent, ascension, kinds, victory, practice, expected, monkeypatch):
    engine = ActThree(kinds, victory)
    reward = agent.model.config.reward_version
    runner = RolloutRunner(agent.model, agent.vocabulary, ascension=ascension, two_chain=True, reward_version=reward)
    resume = dict(at="fight", save=dict(seed="audit", room=0, ascension=ascension),
                  fight=dict(kind=kinds[0], act=3, second_boss=False)) if practice else None
    run = runner.run(engine, "Ironclad", "audit", resume=resume, until_fight_end=practice)
    assert run["status"] == "complete", run.get("error")
    assert run["victory"] is (None if expected[-1] == "survived" else victory)
    if practice:
        assert run["outcome"] == "practice_win"

    dense = reward == DENSE_REWARD_VERSION
    assert run["value_target_version"] != ("dense-return-resource-difference-v2" if dense
                                            else "signed-win-resource-difference-v4")
    endpoints = {"survived": .50, "win": 3. if dense else 1., "death": 0. if dense else -1.}
    records = list(run["value_boundaries"].values())
    for record, result in zip(records, expected, strict=True):
        assert record["final"] is (result == "win")
        assert record["died"] is (result == "death")
        assert record["exit_hp"] == {"survived": 50, "win": 37, "death": 0}[result]
        assert record["context"]["players"][0]["current_hp"] == (50 if result == "survived" else 75)
    with ExitStack() as stack:
        scorer = FightTargets(agent.model, agent.vocabulary, stack, engine_factory=lambda: engine, workers=1)
        monkeypatch.setattr(scorer, "map_values", lambda frames: [frame["hp"] / 100 for frame in frames])
        assert scorer.score_many(records) == pytest.approx([endpoints[result] - .75 for result in expected])


def test_tiered_combat_macro_temperatures_replay_at_unit_ratio():
    policy = learner()
    temperatures = dict(combat=.35, other=.7, combat_normal=.45, combat_elite=.35, combat_boss=.30)
    runner = RolloutRunner(policy.model, policy.vocabulary, precision="fp32", temperatures=temperatures)
    run = runner.run(ActThree(["normal", "elite", "boss"]), "Ironclad", "tiers")
    assert run["status"] == "complete", run.get("error")
    macros = run["macros"]
    assert [(m["fight"], m["temperature"]) for m in macros] == [
        (1, .45), (None, .7), (2, .35), (None, .7), (3, .30)]
    prepared = prepare_replay(policy.vocabulary, [m["steps"] for m in macros])
    with torch.no_grad():
        replayed, _ = policy.model.replay(prepared, temperatures=[m["temperature"] for m in macros])
    delta = replayed - torch.tensor([m["old_log_prob"] for m in macros])
    torch.testing.assert_close(delta, torch.zeros_like(delta), rtol=0, atol=1e-5)
    torch.testing.assert_close(delta.exp(), torch.ones_like(delta), rtol=0, atol=1e-5)


def test_warm_price_uses_current_weights_and_exact_outside_values(agent, monkeypatch):
    from contextlib import contextmanager
    from main.encoding.batch import collate
    from main.learn import gae
    from main.network.critic import pack_private
    from main.network.policy import observer
    from main.tests.test_two_chain import _boss_map, _boundary

    opened, closed = [], []
    record = _boundary(25, 0, died=True)
    model = agent.model
    saved = model.value_head.outside.state_dict()
    saved = {key: value.clone() for key, value in saved.items()}

    @contextmanager
    def reader():
        from types import SimpleNamespace
        opened.append(1)
        try:
            yield SimpleNamespace(value_map=_boss_map)
        finally:
            closed.append(1)

    def price_boundary(waves, size, seed, scorer, **kwargs):
        scorer.start()
        return scorer.score(record)

    monkeypatch.setattr(gae, "_price", price_boundary)
    with ExitStack() as stack, torch.no_grad():
        stack.callback(model.value_head.outside.load_state_dict, saved)
        scorer = FightTargets(model, agent.vocabulary, stack, engine_factory=reader, workers=1)
        frames = [_boss_map(record["context"])]
        batch = collate([observer(agent.vocabulary)(f) for f in frames], agent.vocabulary)
        with torch.inference_mode():
            hidden = model.hidden(batch)
            reference = model.value_from_state(hidden[:, 0].float(), batch.in_combat, pack_private(frames),
                                               public=hidden.float(), public_valid=model._public_valid(hidden, batch.lengths))
            assert torch.equal(torch.tensor(scorer.map_values(frames)), reference)
        kwargs = dict(model=model, vocabulary=agent.vocabulary, scorer=scorer)
        first = gae.price({}, **kwargs)
        list(model.value_head.outside.parameters())[-1].add_(0.5)
        assert gae.price({}, **kwargs) != first
        assert opened == [1] and not closed
    assert closed == [1]
