"""Only event advances without meaningful alternatives leave the policy."""

from copy import deepcopy

import pytest

from main.network.config import ModelConfig
from main.env.control import CONTROL_VERSION, EVENT_RULE, environment_action, is_policy_frame
from main.data.shards import validate_run
from main.network.model import PolicyNetwork
from main.network.policy import prepare_replay
from main.env.protocol import ProtocolError
from main.encoding.vocabulary import Vocabulary
from main.play.rollout import RolloutRunner
from main.steam import choose_action
from main.tests.test_reward_control import Policy, ScriptedEngine, policy_frame
from main.tests.test_steam import Policy as SteamPolicy, message


@pytest.mark.parametrize("phase,verbs,automatic", [
    ("event", ["CHOOSE_EVENT_OPTION"], True),
    ("event", ["DISCARD_POTION", "CHOOSE_EVENT_OPTION", "DISCARD_POTION"], True),
    ("event", ["CHOOSE_EVENT_OPTION", "USE_POTION", "DISCARD_POTION"], False),
    ("event", ["CHOOSE_EVENT_OPTION", "CHOOSE_EVENT_OPTION", "DISCARD_POTION"], False),
    ("event", ["ABANDON_RUN", "DISCARD_POTION"], False),
    ("event", ["CHOOSE_EVENT_OPTION", "LEAVE_ROOM"], False),
    ("shop", ["LEAVE_ROOM", "DISCARD_POTION"], False),
    ("combat", ["END_TURN", "DISCARD_POTION"], False),
    ("rewards", ["LEAVE_REWARDS", "DISCARD_POTION"], False),
    ("map", ["CHOOSE_MAP_NODE", "DISCARD_POTION"], False),
    ("card_select", ["SELECT_ONE", "SELECT_ONE"], False),
])
def test_only_the_agreed_event_case_bypasses_the_policy(phase, verbs, automatic):
    frame = policy_frame(phase, verbs, 0)
    before = deepcopy(frame)
    action = environment_action(frame)
    assert (action is not None) == automatic
    assert is_policy_frame(frame) == (not automatic)
    if action:
        assert action["actor"] == "event_controller" and action["rule"] == EVENT_RULE
        chosen = next(c for c in frame["legal"]["candidates"] if c["candidate_ref"] == action["candidate_ref"])
        assert chosen["verb"] == "CHOOSE_EVENT_OPTION"
    assert frame == before  # Classification never reveals or changes the public state.


def macro(phase, verbs, index):
    frame = policy_frame(phase, verbs, index)
    return dict(phase=phase, steps=[dict(frame=frame, candidate_ref=frame["legal"]["candidates"][-1]["candidate_ref"],
                                       forced=len(verbs) == 1)])


def test_event_advance_preserves_followup_choices_and_the_run_outcome():
    frames = [
        policy_frame("map", ["CHOOSE_MAP_NODE", "CHOOSE_MAP_NODE"], 0),
        policy_frame("event", ["DISCARD_POTION", "CHOOSE_EVENT_OPTION"], 1),
        policy_frame("event", ["CHOOSE_EVENT_OPTION", "CHOOSE_EVENT_OPTION"], 2),
        policy_frame("card_select", ["SELECT_ONE", "SELECT_ONE"], 3),
    ]
    terminal = policy_frame("terminal", [], 4)
    terminal.update(boundary="terminal", events=[dict(type="run_completed", victory=True,
                    act=3, final_boss_defeated=True)])
    terminal["public"]["outcome"] = dict(victory=True)
    config, policy = ModelConfig.tiny(), Policy()
    engine = ScriptedEngine([*frames, terminal])
    vocabulary = Vocabulary.from_frames(frames, config)
    trace = RolloutRunner(PolicyNetwork(config), vocabulary).run(engine, "Ironclad", "control", _policy=policy)
    assert trace["status"] == "complete", trace.get("error")
    assert trace["control_version"] == CONTROL_VERSION
    assert policy.phases == ["map", "event", "card_select"]
    assert [m["phase"] for m in trace["macros"]] == policy.phases
    assert [m["reward"] for m in trace["macros"]] == [0, 0, 1]
    assert [m["old_log_prob"] for m in trace["macros"]] == [-0.7] * 3
    assert trace["automatic_steps"] == 1
    assert trace["environment_actions"][0]["candidate_ref"] == "1:1"
    validate_run(trace, on_policy=True)
    bad = dict(trace["macros"][1], steps=[dict(frame=frames[1], candidate_ref="1:1", forced=False)])
    trace["macros"].insert(1, bad)
    with pytest.raises(ProtocolError, match="environment steps"):
        validate_run(trace, on_policy=True)
    with pytest.raises(ProtocolError, match="without policy decisions"):
        prepare_replay(vocabulary, [bad["steps"]])


def event_message():
    action = dict(command="choose_event_option", args=dict(option_instance_id="o0"))
    discard = dict(command="discard_potion", args=dict(potion_instance_id="p0"))
    shown = message("event_choice", [action, discard], dict(event_id="TINKER_TIME", options=[
        dict(instance_id="o0", text_key="TINKER_TIME.pages.INITIAL.options.CHOOSE_CARD_TYPE", locked=False),
        dict(instance_id="locked", text_key="UNAVAILABLE", locked=True)]), ascension=0)
    shown["state"]["players"][0]["potions"] = [dict(slot=0, potion=dict(id="FIRE_POTION", instance_id="p0"))]
    return shown, action


def test_steam_uses_the_public_legal_options_and_retains_the_next_real_choice():
    shown, action = event_message()
    policy = SteamPolicy("CHOOSE_EVENT_OPTION")
    assert choose_action(policy, shown) == action
    assert policy.frames == []
    next_action = dict(command="choose_event_option", args=dict(option_instance_id="o1"))
    shown["state"]["legal"]["actions"].append(next_action)
    shown["state"]["legal"]["context"]["options"].append(
        dict(instance_id="o1", text_key="TINKER_TIME.pages.TYPES.options.SKILL", locked=False))
    assert choose_action(policy, shown) == action
    assert len(policy.frames) == 1
