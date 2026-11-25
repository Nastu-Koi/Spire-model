"""Version 7 predicts enemy turns only from public displays and pinned game rules."""
import pytest

from main.encoding import behavior
from main.encoding.representation import observation
from main.tests.test_encoding import action, frame


def values(row, name):
    return [f.number[0] if f.number[3] else f.symbol.split("=", 1)[-1]
            for f in row if f.name == name]


def moves(effect):
    return {tuple(values(row, "attempt")): values(row, "move_probability")[0]
            for row in effect.nodes}


def test_all_graphs_parse_and_every_declared_icon_survives():
    for content, entry in behavior.catalog().items():
        graph = behavior._move_graph(content)
        for state in entry["states"]:
            if state["kind"] == "move":
                assert len(graph.moves[state["id"]][0]) == len(state["intents"]), (content, state["id"])


def test_fixed_cycle_keeps_grouped_intents_and_hit_count_disambiguates_moves():
    first, second = behavior.forecast("MONSTER.AEONGLASS", ("Defend,Attack:1",), True)
    assert values(first.nodes[0], "hits") == [2]
    assert values(second.nodes[0], "intent") == ["Buff", "StatusCard"]
    assert values(second.nodes[0], "move_probability") == [1]
    first, second = behavior.forecast("MONSTER.TOADPOLE", ("Attack:3",), False)
    assert moves(first) == {("whirl", "move"): 1}
    assert moves(second) == {("spiken", "move"): 1}


def test_random_weights_repeat_limit_and_merged_paths():
    first, second = behavior.forecast("MONSTER.SLUDGE_SPINNER", ("Attack:1,Debuff",), True)
    assert moves(first) == {("rage", "move"): .5, ("slam", "move"): .5}
    assert moves(second) == {("oil", "spray", "move"): .5, ("rage", "move"): .25, ("slam", "move"): .25}
    first, _ = behavior.forecast("MONSTER.FOGMOG", ("Summon", "Attack:1,Buff"), True)
    assert moves(first) == {("headbutt", "move"): .6, ("swipe", "random", "move"): .4}


def test_rat_summon_requires_two_actions_and_cannot_repeat_once_used():
    first, _ = behavior.forecast("MONSTER.TWO_TAILED_RAT", ("Debuff",), True)
    assert moves(first) == {("disease", "bite", "move"): .5, ("scratch", "move"): .5}
    first, second = behavior.forecast("MONSTER.TWO_TAILED_RAT", ("Debuff", "Attack:1", "Summon"), True)
    for effect in (first, second):
        assert ("call", "for", "backup", "move") not in moves(effect)
    assert ("screech", "move") not in moves(first)  # three-move cooldown


def test_equal_icons_preserve_known_prior_probabilities_across_history(monkeypatch):
    graph = behavior.MoveGraph("MONSTER.FIXTURE", {
        "initial": ["R"],
        "states": [{"id": move, "kind": "move", "rules": [f"new {icon}Intent()"]}
                   for move, icon in (("A", "Buff"), ("B", "Buff"), ("C", "Defend"), ("D", "Defend"),
                                      ("E", "Heal"), ("F", "Debuff"), ("G", "Stun"))]
                  + [{"id": "R", "kind": "random"}],
        "edges": [{"source": "R", "target": move, "kind": "random", "rule": f"MoveRepeatType.CanRepeatForever {weight}f"}
                  for move, weight in (("A", 1), ("B", 3))]
                 + [{"source": x, "target": y, "kind": "fixed", "rule": ""}
                    for x, y in (("A", "C"), ("B", "D"), ("C", "E"), ("D", "F"), ("E", "G"), ("F", "G"))],
    })
    monkeypatch.setattr(behavior, "_move_graph", lambda *args: graph)
    first, second = behavior.forecast("MONSTER.FIXTURE", ("Buff", "Defend"), True)
    assert moves(first) == {("e",): .25, ("f",): .75}
    assert moves(second) == {("g",): 1}


@pytest.mark.parametrize(("slot", "next_move"), [
    ("wriggler3", ("nasty", "bite", "move")), ("wriggler4", ("wriggle", "move")),
])
def test_summoned_wriggler_uses_published_start_slot_without_an_extra_turn(slot, next_move):
    first, _ = behavior.forecast("MONSTER.WRIGGLER", ("Stun",), True, slot)
    assert moves(first) == {next_move: 1}
    ambiguous, _ = behavior.forecast("MONSTER.WRIGGLER", ("Stun",), True)
    assert set(moves(ambiguous).values()) == {"<unknown>"}


@pytest.mark.parametrize(("deadly", "repeats"), [(True, 4), (False, 3), (None, "<unknown>")])
def test_ascension_dependent_repeat_on_alternative_attack(deadly, repeats):
    first, _ = behavior.forecast("MONSTER.EXOSKELETON", ("Buff",), True, "third", deadly)
    by_move = {values(row, "attempt")[0]: values(row, "hits")[0] for row in first.nodes}
    assert by_move == {"mandibles": 1, "skitter": repeats}


def test_current_turn_override_resumes_correct_move_and_multiple_revivals_advance_phases():
    first, second = behavior.forecast("MONSTER.AEONGLASS", ("Attack:1,Defend>Stun",), True)
    assert moves(first) == {("ebb", "move"): 1}
    assert moves(second) == {("eye", "lasers", "move"): 1}
    first, _ = behavior.forecast("MONSTER.PARAFRIGHT", ("Attack:1>Heal",), True)
    assert moves(first) == {("slam", "move"): 1}
    first, _ = behavior.forecast("MONSTER.TEST_SUBJECT", ("Attack:1>Heal,Buff",), True)
    assert moves(first) == {("multi", "claw", "move"): 1}
    first, _ = behavior.forecast("MONSTER.TEST_SUBJECT", ("Attack:1>Heal,Buff", "Attack:2>Heal,Buff"), True)
    assert moves(first) == {("phase3", "lacerate", "move"): 1}


def test_missing_history_leaves_condition_unknown_until_observed_threshold():
    turn = ("Debuff", "Attack:1", "Attack:3", "Heal,Buff,Attack:1")
    first, _ = behavior.forecast("MONSTER.KNOWLEDGE_DEMON", turn, True)
    assert moves(first) == {("curse", "of", "knowledge", "move"): 1}
    first, _ = behavior.forecast("MONSTER.KNOWLEDGE_DEMON", turn[-1:], False)
    assert set(moves(first).values()) == {"<unknown>"}
    first, _ = behavior.forecast("MONSTER.KNOWLEDGE_DEMON", turn * 3, True)
    assert moves(first) == {("slap", "move"): 1}


def test_exactly_three_owned_positions_per_enemy_and_no_legacy_duplicate():
    enemies = [dict(ref=r, entity_type="enemy", content_id="MONSTER.AEONGLASS") for r in ("left", "right")]
    current = [dict(owner_ref="left", entity_type="intent", intent="Attack", damage=12, hits=1, total_damage=12),
               dict(owner_ref="left", entity_type="intent", intent="Defend")]
    raw = frame(enemies + current, [action("end", "END_TURN")])
    raw["public"]["memory"] = [dict(owner_ref="left", entity_type="previous_intent", known=True, applicable=False)]
    obs = observation(raw, single_stack=True)
    def owned(owner):
        return {values(obs.tokens[i], "horizon")[0]: obs.effects[i] for i, j, relation in obs.edges
                if relation == "owner" and j == obs.refs[owner] and values(obs.tokens[i], "horizon")}
    assert list(owned("left")) == list(owned("right")) == [0, 1, 2]
    assert [values(r, "intent") for r in owned("left")[0].nodes] == [["Attack"], ["Defend"]]
    assert values(owned("left")[0].nodes[0], "total_damage") == [12]
    assert all(values(r.nodes[0], "intent") == ["Unknown"] for r in owned("right").values())
    assert not any(values(row, "entity_type") in (["intent"], ["previous_intent"]) for row in obs.tokens)
    legacy = observation(raw, single_stack=False)
    assert sum(values(row, "entity_type") == ["intent"] for row in legacy.tokens) == 2
    raw["public"]["entities"][2]["damage"] = 11
    assert observation(raw, single_stack=True).digest != obs.digest


def test_visible_stun_source_changes_eels_followup():
    args = ("MONSTER.TERROR_EEL", ("Attack:1>Stun",), True)
    def forecasts(source):
        return behavior.forecast(*args, revision=behavior.ALPHA_GAME, current=True, stun_sources=(source,))
    power_now, power_next, _ = forecasts("POWER.SHRIEK_POWER")
    card_now, card_next, _ = forecasts("CARD.WHISTLE")
    expected = ["MOVE:TERROR_EEL.STUNNED"]
    assert values(power_now.nodes[0], "content_id") == values(card_now.nodes[0], "content_id") == expected
    assert moves(power_next) == {("terror", "move"): 1}
    assert moves(card_next) == {("crash", "move"): 1}
    partial, _, _ = behavior.forecast("MONSTER.TERROR_EEL", ("Stun",), False, revision=behavior.ALPHA_GAME, current=True)
    assert {v for row in partial.nodes for v in values(row, "content_id")} == {
        "MOVE:TERROR_EEL.STUNNED", "MOVE:TERROR_EEL.STUN_MOVE"}
