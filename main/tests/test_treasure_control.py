"""Fixed chests agree across rollout, Steam and the training samples."""

from copy import deepcopy

import pytest

from main.network.config import ModelConfig
from main.env.control import CONTROL_VERSION
from main.data.shards import validate_run
from main.network.model import PolicyNetwork
from main.env.protocol import ProtocolError
from main.encoding.vocabulary import Vocabulary
from main.play.rollout import RolloutRunner
from main.steam import choose_action
from main.tests.test_reward_control import Policy, ScriptedEngine, policy_frame
from main.tests.test_steam import Policy as SteamPolicy, message
from main.env.treasure_rule import RULE_VERSION, collection_candidate


@pytest.mark.parametrize("verbs,expected", [
    (["LEAVE_ROOM", "OPEN_CHEST", "DISCARD_POTION", "USE_POTION"], "OPEN_CHEST"),
    (["LEAVE_ROOM", "TAKE_TREASURE_RELIC", "DISCARD_POTION"], "TAKE_TREASURE_RELIC"),
    (["DISCARD_POTION", "LEAVE_ROOM"], "LEAVE_ROOM"),
])
def test_treasure_uses_the_fixed_flow_even_with_other_legal_actions(verbs, expected):
    frame = policy_frame("treasure", verbs, 0)
    assert collection_candidate(frame)["verb"] == expected
    frame["public"]["phase"] = "event"
    assert collection_candidate(frame) is None


def test_ordinary_treasure_does_not_invent_a_choice_between_multiple_relics():
    frame = policy_frame("treasure", ["TAKE_TREASURE_RELIC", "TAKE_TREASURE_RELIC", "LEAVE_ROOM"], 0)
    with pytest.raises(ProtocolError, match="requires one TAKE_TREASURE_RELIC"):
        collection_candidate(frame)


def test_rollout_chest_steps_have_no_policy_probability_but_keep_downstream_returns():
    frames = [
        policy_frame("map", ["CHOOSE_MAP_NODE", "CHOOSE_MAP_NODE"], 0),
        policy_frame("treasure", ["OPEN_CHEST", "LEAVE_ROOM", "DISCARD_POTION"], 1),
        policy_frame("treasure", ["TAKE_TREASURE_RELIC", "LEAVE_ROOM", "DISCARD_POTION"], 2),
        # A relic's follow-up choice still belongs to the policy.
        policy_frame("card_select", ["SELECT_ONE", "SELECT_ONE"], 3),
        policy_frame("treasure", ["LEAVE_ROOM", "DISCARD_POTION"], 4),
    ]
    terminal = policy_frame("terminal", [], 5)
    terminal.update(boundary="terminal", events=[dict(type="run_completed", victory=True,
                    act=3, final_boss_defeated=True)])
    terminal["public"]["outcome"] = dict(victory=True)
    engine = ScriptedEngine([*frames, terminal])
    config = ModelConfig.tiny()
    vocabulary = Vocabulary.from_frames(frames, config)
    policy = Policy()
    trace = RolloutRunner(PolicyNetwork(config), vocabulary).run(
        engine, "Ironclad", "control", _policy=policy)
    assert trace["status"] == "complete", trace.get("error")
    assert policy.phases == ["map", "card_select"]
    assert [m["phase"] for m in trace["macros"]] == policy.phases
    assert [m["reward"] for m in trace["macros"]] == [0, 1]
    assert [m["old_log_prob"] for m in trace["macros"]] == [-0.7, -0.7]
    assert trace["automatic_steps"] == 3
    actions = trace["environment_actions"]
    assert [a["candidate_ref"] for a in actions] == ["1:0", "2:0", "4:0"]
    assert all(a["actor"] == "treasure_controller" and a["rule"] == RULE_VERSION for a in actions)
    validate_run(trace, on_policy=True)
    del trace["control_version"]
    with pytest.raises(ProtocolError, match="current policy control version"):
        validate_run(trace, on_policy=True)
    trace["control_version"] = CONTROL_VERSION
    bad = deepcopy(trace["macros"][0])
    bad.update(phase="treasure", steps=[dict(frame=frames[1], candidate_ref="1:0", forced=False)])
    trace["macros"].insert(1, bad)
    with pytest.raises(ProtocolError, match="environment steps"):
        validate_run(trace, on_policy=True)


def test_steam_uses_the_same_chest_flow_without_calling_the_model():
    leave = dict(command="pick_relic", args=dict(index=None))
    open_chest = dict(command="open_chest", args={})
    take = dict(command="pick_relic", args=dict(index=0))
    policy = SteamPolicy("LEAVE_ROOM")
    for actions, context, expected in (
        ([open_chest, leave], [], open_chest),
        ([take, leave], [dict(index=0, relic=dict(id="ANCHOR"))], take),
        ([leave], [], leave),
    ):
        assert choose_action(policy, message("treasure", actions, context)) == expected
    assert policy.frames == []
