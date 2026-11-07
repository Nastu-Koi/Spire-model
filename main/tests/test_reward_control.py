"""Policy rewards retain downstream returns across controller actions."""

from copy import deepcopy
from types import SimpleNamespace

from main.network.config import ModelConfig
from main.data.shards import validate_run
from main.network.model import PolicyNetwork
from main.encoding.vocabulary import Vocabulary
from main.play.rollout import RolloutRunner
from main.play.testing import SyntheticEngine
from main.tests.test_crystal_planner import board_frame, corners


def policy_frame(phase, verbs, index):
    frame = SyntheticEngine(4, 2).reset("Ironclad", "control", ascension=0)
    frame["routing"].update(decision_id=f"control:{index}", state_version=index,
                           base_public_version=index, action_bank_version=str(index))
    frame["routing"].pop("selection_id", None)
    frame["routing"].pop("selection_revision", None)
    frame["public"] = dict(phase=phase, memory=[], relations=[], entities=[
        dict(entity_type="player", ref="player", hp=50, max_hp=80, act=3),
        dict(entity_type="event", ref="sphere", content_id="CRYSTAL_SPHERE"),
        dict(entity_type="reward", ref="gold", content_id="GoldReward", gold=20),
    ])
    frame["legal"] = dict(candidates=[dict(verb=verb, candidate_ref=f"{index}:{i}",
        decoder_slot_ref=f"action:{i}", source_refs=["gold"] if verb == "TAKE_REWARD" else [])
        for i, verb in enumerate(verbs)])
    return frame


class ScriptedEngine:
    def __init__(self, frames):
        self.frames = deepcopy(frames)
        self.actions = []

    def reset(self, character, seed, ascension):
        assert ascension == 0
        return self.frames.pop(0)

    def send(self, command):
        self.actions.append(command)
        return self.frames.pop(0)


class Policy:
    def __init__(self):
        self.phases = []

    def reset(self):
        pass

    def choose(self, frame, *, sample=True, temperature=1.0):
        self.phases.append(frame["public"]["phase"])
        return SimpleNamespace(candidate_ref=frame["legal"]["candidates"][-1]["candidate_ref"],
                               log_prob=-0.7)


def test_payment_and_leaving_rewards_are_policy_choices_across_grid_environment_steps():
    payment = policy_frame("event", ["CHOOSE_EVENT_OPTION", "CHOOSE_EVENT_OPTION"], 0)
    crystal = policy_frame("crystal_sphere", [], 1)
    crystal.update(board_frame(revealed=corners(), remaining=1))
    rewards = policy_frame("rewards", ["TAKE_REWARD", "LEAVE_REWARDS"], 2)
    terminal = policy_frame("terminal", [], 3)
    terminal.update(boundary="terminal", events=[dict(type="run_completed", victory=True,
                    act=3, final_boss_defeated=True)])
    terminal["public"]["outcome"] = dict(victory=True)
    engine = ScriptedEngine([payment, crystal, rewards, terminal])
    config = ModelConfig.tiny()
    vocabulary = Vocabulary.from_frames([payment, rewards], config)
    policy = Policy()
    trace = RolloutRunner(PolicyNetwork(config), vocabulary).run(
        engine, "Ironclad", "control", _policy=policy)
    assert trace["status"] == "complete", trace.get("error")
    assert policy.phases == ["event", "rewards"]
    assert [m["phase"] for m in trace["macros"]] == ["event", "rewards"]
    assert [m["reward"] for m in trace["macros"]] == [0, 1]
    assert [m["old_log_prob"] for m in trace["macros"]] == [-0.7, -0.7]
    assert trace["macros"][-1]["steps"][0]["candidate_ref"] == "2:1"
    assert trace["automatic_steps"] == 1
    assert trace["environment_actions"][0]["actor"] == "crystal_sphere_planner"
    assert trace["environment_actions"][0]["candidate_ref"] == "Big:5:5"
    assert trace["environment_actions"][0]["planner"]["opening"] is True
    validate_run(trace, on_policy=True)


def reward_screen(index, rewards, extra=("LEAVE_REWARDS",)):
    frame = policy_frame("rewards", [], index)
    frame["public"]["entities"] = [dict(entity_type="player", ref="player", hp=50, max_hp=80, act=1)] + [
        dict(entity_type="reward", ref=f"reward:{i}", content_id=content) for i, content in enumerate(rewards)]
    takes = [dict(verb="TAKE_REWARD", candidate_ref=f"{index}:take:{i}", decoder_slot_ref=f"take:reward:{i}",
                  source_refs=[f"reward:{i}"]) for i, content in enumerate(rewards) if content != "CardReward"]
    others = [dict(verb=verb, candidate_ref=f"{index}:{verb}", decoder_slot_ref=verb, source_refs=[]) for verb in extra]
    frame["legal"] = dict(candidates=takes + others)
    return frame
