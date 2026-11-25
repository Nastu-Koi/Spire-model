"""Steam frames follow the engine protocol: a card reward is published with its cards."""

import json
from pathlib import Path

import pytest

from main import steam
from main.env.protocol import ProtocolError
from main.steam.snapshot import card_fields
from main.encoding.frames import clean_public
from main.steam import PROTOCOL, SteamBridge, choose_action, live_frame

FIXTURES = Path(__file__).parent / "fixtures"


def card(name, key):
    return dict(id=name, instance_id=key, card_type="Attack", rarity="Common", upgraded=False)


def message(scope, actions, context, ascension=7):
    player = dict(creature=dict(hp=50, max_hp=80, block=0, instance_id="hero"), character="IRONCLAD", gold=99,
                  deck=[card("STRIKE_IRONCLAD", "d1")], relics=[], potions=[])
    return dict(episode="e", token="t", state=dict(
        run=dict(ascension=ascension, act=1, floor=3), players=[player],
        legal=dict(schema=1, status="complete", scope=scope, actions=actions, context=context)))


class Policy:
    """Takes the candidate with the wanted verb; records what it was shown."""

    def __init__(self, verb):
        self.verb, self.frames = verb, []

    def choose(self, frame, sample=False, top_k=0):
        self.frames.append(frame)
        return type("Choice", (), dict(candidate_ref=next(
            c["candidate_ref"] for c in frame["legal"]["candidates"] if c["verb"] == self.verb)))


GOLD = dict(command="take_reward", args=dict(reward_instance_id="r0"))
LEAVE = dict(command="skip_rewards", args=dict(reward_set_id=0))


def take(key):
    return dict(command="take_card_reward", args=dict(reward_instance_id="r1", card_instance_id=key))


def rewards(*names, gold=True, alternatives=(), expanded=True):
    """The rewards screen after a fight: gold, and a card reward with its cards."""
    cards = [card(n, f"c{i}") for i, n in enumerate(names)]
    options = [dict(command="take_reward_alternative", args=dict(reward_instance_id="r1", option_id=a))
               for a in alternatives]
    offered = [take(c["instance_id"]) for c in cards] + options if expanded else [
        dict(command="take_reward", args=dict(reward_instance_id="r1"))]
    return message("reward_choice", ([GOLD] if gold else []) + offered + [LEAVE], dict(rewards=[
        dict(reward_type="Gold", instance_id="r0", value=12, selected=not gold),
        dict(reward_type="Card", instance_id="r1", selected=False, cards=cards, expanded_card_reward=expanded,
             alternatives=[dict(OptionId=a) for a in alternatives])]))


def offer(*names):
    cards = [card(n, f"c{i}") for i, n in enumerate(names)]
    picks = [dict(command="select_reward_option", args=dict(index=i)) for i in range(len(cards))]
    return message("card_reward", picks + [dict(command="select_reward_option", args=dict(index=None))],
                   dict(cards=cards, alternatives=[]))


def test_taking_a_card_is_one_action_on_the_rewards_screen():
    policy = Policy("TAKE_CARD_REWARD")
    # The policy can take a card before gold; collection order is a real choice.
    assert choose_action(policy, rewards("FEED", "ANGER", "HAVOC")) == take("c0")
    shown = policy.frames[0]["public"]
    assert shown["phase"] == "rewards"
    assert sorted(c["verb"] for c in policy.frames[0]["legal"]["candidates"]) == [
        "LEAVE_REWARDS"] + ["TAKE_CARD_REWARD"] * 3 + ["TAKE_REWARD"]
    offered = {e["ref"]: e["content_id"] for e in shown["entities"]
               if e["entity_type"] == "card" and e.get("zone") == "reward"}
    assert list(offered.values()) == ["CARD.FEED", "CARD.ANGER", "CARD.HAVOC"]
    # Both uncollected rewards remain visible; an offer is not a pile.
    assert [e["content_id"] for e in shown["entities"] if e["entity_type"] == "reward"] == ["GoldReward", "CardReward"]
    assert [(r["source"], r["target"]) for r in shown["relations"] if r["role"] == "offers"] == [
        ("reward:1", ref) for ref in offered]
    assert not any(e["entity_type"] == "pile_summary" and e["zone"] == "reward" for e in shown["entities"])


@pytest.mark.parametrize("verb,expected", [("TAKE_REWARD", GOLD), ("LEAVE_REWARDS", LEAVE)])
def test_gold_and_leaving_are_policy_choices(verb, expected):
    policy = Policy(verb)
    assert choose_action(policy, rewards("FEED", "ANGER")) == expected
    assert len(policy.frames) == 1


def test_declining_a_card_reward_is_leaving_and_an_alternative_is_its_own_action():
    shown = rewards("FEED", "ANGER", gold=False, alternatives=["REROLL"])
    assert choose_action(Policy("LEAVE_REWARDS"), shown) == LEAVE
    policy = Policy("CHOOSE_REWARD_ALTERNATIVE")
    assert choose_action(policy, shown)["args"] == dict(reward_instance_id="r1", option_id="REROLL")
    chosen = next(c for c in policy.frames[0]["legal"]["candidates"] if c["verb"] == "CHOOSE_REWARD_ALTERNATIVE")
    entity = next(e for e in policy.frames[0]["public"]["entities"] if e["entity_type"] == "reward_alternative")
    assert chosen["source_refs"] == [entity["ref"]] and entity["content_id"] == "REROLL"


def test_a_card_reward_without_its_cards_is_not_a_decision():
    # Opening the offer would be the only way to see it: that is the bridge's work.
    with pytest.raises(ProtocolError, match="without its cards"):
        live_frame(rewards("FEED", "ANGER", gold=False, expanded=False))


def test_the_installed_bridge_rewards_screen_is_a_frame():
    shown = json.loads((FIXTURES / "steam-rewards.json").read_text())
    frame, commands = live_frame(shown)
    verbs = [c["verb"] for c in frame["legal"]["candidates"]]
    assert verbs == ["TAKE_REWARD"] + ["TAKE_CARD_REWARD"] * 3 + ["LEAVE_REWARDS"]
    assert len(commands) == len(shown["state"]["legal"]["actions"])
    taken = [commands[c["candidate_ref"]] for c in frame["legal"]["candidates"] if c["verb"] == "TAKE_CARD_REWARD"]
    assert all(a["command"] == "take_card_reward" for a in taken)
    cards = {e["ref"]: e["content_id"] for e in frame["public"]["entities"] if e.get("zone") == "reward"}
    assert list(cards.values()) == ["CARD.STOMP", "CARD.FLAME_BARRIER", "CARD.FIGHT_ME"]
    assert [c["source_refs"] for c in frame["legal"]["candidates"] if c["verb"] == "TAKE_CARD_REWARD"] == [
        [ref] for ref in cards]


def test_a_recorded_card_has_the_fields_of_an_engine_card():
    shown = json.loads((FIXTURES / "steam-rewards.json").read_text())
    stomp = shown["state"]["legal"]["context"]["rewards"][1]["cards"][0]
    # RunSimulator.PublicSelectionCard for the same card.
    engine = dict(
        entity_type="card", content_id="CARD.STOMP", cost=3, card_type="Attack", rarity="Uncommon", upgraded=False,
        upgrade_level=0, x_cost=False, star_cost=-1, base_star_cost=-1, stars_x=False, retain=False,
        exhaust_on_next_play=False, rider_effect=None, keywords=[], stats=dict(Damage=12), enchantment=None,
        enchantment_amount=None, affliction=None, affliction_amount=None, target_type="AllEnemies",
        effect_coverage="opaque",
        semantic_program=dict(kind="effect", op="OPAQUE_RULE", content_id="CARD.STOMP", coverage="opaque"))

    def cleaned(entity):
        return clean_public(dict(phase="rewards", entities=[entity], relations=[], memory=[],
                                 decoder_bank=[]))["entities"][0]
    assert cleaned(card_fields(stomp)) == cleaned(engine)
    nimble = card_fields(dict(stomp, enchantment=dict(id="NIMBLE", amount=2)))
    assert (nimble["enchantment"], nimble["enchantment_amount"]) == ("ENCHANTMENT.NIMBLE", 2)


def test_the_offered_cards_and_the_ascension_change_the_frame():
    feed, strike = (live_frame(offer(name, "ANGER"))[0] for name in ("FEED", "STRIKE_IRONCLAD"))
    assert feed["public"] != strike["public"]
    hero = next(e for e in feed["public"]["entities"] if e["entity_type"] == "player")
    assert hero["ascension"] == 7 == feed["contract"]["fixed_ascension"]


def test_an_event_shows_the_numbers_of_its_options_and_a_closed_chest_only_its_lid():
    option = dict(instance_id="o1", text_key="WOOD_CARVINGS.pages.INITIAL.options.BIRD", locked=False,
                  displayed_variables=dict(Gold=50), displayed_names=dict(Card="CARD.PECK"))
    event = message("event_choice", [dict(command="choose_event_option", args=dict(option_instance_id="o1"))],
                    dict(event_id="WOOD_CARVINGS", options=[option]))
    # Left over from the last fight; shown, and published by the engine, only during one.
    event["state"]["players"][0]["combat"] = dict(energy=2, max_energy=3, stars=0)
    shown = live_frame(event)[0]["public"]["entities"]
    assert dict(entity_type="displayed_variable", owner_ref="option:0", content_id="Gold", amount=50,
                known=True) in shown
    # A name the option shows is published as the content it names, as the headless engine does.
    assert dict(entity_type="displayed_variable", owner_ref="option:0", content_id="Card", names="CARD.PECK",
                known=True) in shown
    hero = next(e for e in shown if e["entity_type"] == "player")
    assert (hero["energy"], hero["max_energy"], hero["stars"], hero["round"]) == (None,) * 4
    chest, commands = live_frame(message("treasure", [dict(command="open_chest", args={})], []))
    assert [c["verb"] for c in chest["legal"]["candidates"]] == ["OPEN_CHEST"]
    assert not any(e.get("zone") == "treasure" for e in chest["public"]["entities"])
    opened = message("treasure", [dict(command="pick_relic", args=dict(index=0)),
                                  dict(command="pick_relic", args=dict(index=None))],
                     [dict(index=0, relic=dict(id="ANCHOR"))])
    frame = live_frame(opened)[0]
    assert [c["verb"] for c in frame["legal"]["candidates"]] == ["TAKE_TREASURE_RELIC", "LEAVE_ROOM"]
    relic = next(e for e in frame["public"]["entities"] if e.get("zone") == "treasure")
    assert relic["content_id"] == "RELIC.ANCHOR" and "enabled" not in relic


def test_a_rest_site_with_options_left_after_a_choice_offers_them_and_leaving():
    # Miniature Tent: the options not yet taken stay, and the native Proceed is the
    # policy's choice, as LEAVE_ROOM is in the headless engine.
    rest = message("rest_site", [dict(command="choose_rest_option", args=dict(index=0)),
                                 dict(command="leave_rest_site", args={})],
                   [dict(index=0, option_id="SMITH", enabled=True), dict(index=1, option_id="DIG", enabled=False)])
    frame = live_frame(rest)[0]
    assert [(c["verb"], c["source_refs"]) for c in frame["legal"]["candidates"]] == [
        ("CHOOSE_REST_OPTION", ["option:0"]), ("LEAVE_ROOM", [])]
    assert choose_action(Policy("LEAVE_ROOM"), rest) == dict(command="leave_rest_site", args={})


def test_a_shop_entry_is_an_item_that_offers_its_card():
    def entry(key, kind, cost, stocked=True, **value):
        return dict(instance_id=key, value=dict(type="MegaCrit.Sts2.Core.Entities.Merchant." + kind, Cost=cost,
                                                IsStocked=stocked, **value))
    shop = message("shop", [dict(command="purchase", args=dict(entry_instance_id="e0")),
                            dict(command="purchase", args=dict(entry_instance_id="e2")),
                            dict(command="leave_shop", args={})],
                   [entry("e0", "MerchantCardEntry", 50, CreationResult=dict(Card=card("FEED", "s0"))),
                    entry("e1", "MerchantRelicEntry", 150, Model=dict(id="ANCHOR")),
                    entry("e2", "MerchantCardRemovalEntry", 75),
                    entry("e3", "MerchantCardEntry", 60, stocked=False)])
    frame = live_frame(shop)[0]
    items = [e for e in frame["public"]["entities"] if e["entity_type"] == "shop_item"]
    assert [(e["content_id"], e["price"], e["sold_out"]) for e in items] == [
        ("CARD.FEED", 50, False), ("RELIC.ANCHOR", 150, False), ("MerchantCardRemovalEntry", 75, False),
        ("MerchantCardEntry", 60, True)]
    assert not any("zone" in e for e in items)
    sold = next(e for e in frame["public"]["entities"] if e.get("zone") == "shop")
    assert (sold["entity_type"], sold["content_id"]) == ("card", "CARD.FEED")
    assert dict(source=items[0]["ref"], target=sold["ref"], role="offers") in frame["public"]["relations"]
    assert [(c["verb"], c["source_refs"]) for c in frame["legal"]["candidates"]] == [
        ("BUY_ITEM", [items[0]["ref"]]), ("BUY_ITEM", [items[2]["ref"]]), ("LEAVE_ROOM", [])]


def reply(tmp_path, monkeypatch, **payload):
    """One bridge answer, as the mod writes it."""
    monkeypatch.setattr(steam.uuid, "uuid4", lambda: type("Id", (), dict(hex="request"))())
    (tmp_path / "response-request.json").write_text(json.dumps(dict(payload, id="request")))
    bridge = SteamBridge(tmp_path, timeout=1)
    try:
        return bridge.request("observe")
    finally:
        bridge.close()


def test_the_bridge_must_speak_the_controllers_protocol(tmp_path, monkeypatch):
    assert reply(tmp_path, monkeypatch, status="waiting", protocol=PROTOCOL)["status"] == "waiting"
    with pytest.raises(ProtocolError, match="reinstall"):
        reply(tmp_path, monkeypatch, status="waiting")
    # Control switched off in the panel is an idle answer the controller waits out, not an error.
    assert reply(tmp_path, monkeypatch, status="paused", protocol=PROTOCOL)["status"] == "paused"
    with pytest.raises(ProtocolError, match="not ready"):
        reply(tmp_path, monkeypatch, status="error", error="Game UI is not ready", protocol=PROTOCOL)


def test_the_map_names_the_bosses_of_the_act():
    def named(**run):
        shown = offer("FEED", "ANGER")
        shown["state"]["run"].update(run)
        shown["state"]["map"] = [dict(col=3, row=17, type="Boss", children=[]),
                                 dict(col=3, row=15, type="RestSite", quest_marker=True, children=[dict(col=3, row=16)]),
                                 dict(col=3, row=16, type="Boss", children=[dict(col=3, row=17)])]
        frame = live_frame(shown)[0]
        nodes = {e["floor"]: e for e in frame["public"]["entities"] if e["entity_type"] == "map_node"}
        assert nodes[15]["quest_marker"] is True and "quest_marker" not in nodes[16]
        return {e["floor"]: e.get("encounter") for e in frame["public"]["entities"] if e["entity_type"] == "map_node"}
    # In the order they are fought, whatever order the nodes arrive in.
    assert named(boss="QUEEN_BOSS", second_boss="AEONGLASS_BOSS") == {
        15: None, 16: "ENCOUNTER.QUEEN_BOSS", 17: "ENCOUNTER.AEONGLASS_BOSS"}
    # A recording that does not say who a boss is leaves it unknown.
    assert named(boss="QUEEN_BOSS") == {15: None, 16: "ENCOUNTER.QUEEN_BOSS", 17: None}
    assert named() == {15: None, 16: None, 17: None}


def test_a_recorded_card_being_played_is_in_the_play_zone():
    from main.steam.snapshot import PublicSnapshot

    state = message("combat_play", [], {})["state"]
    hero = state["players"][0]
    hero["combat"] = dict(energy=1, max_energy=3, hand=[card("STRIKE_IRONCLAD", "h1")], draw=[],
                          discard=[card("BASH", "x1")], exhaust=[], play=[card("HEADBUTT", "p1")])
    state["combat"] = dict(in_progress=True, enemies=[])

    def played():
        return [e for e in PublicSnapshot(state).entities if e.get("zone") == "play"]
    assert [(e["entity_type"], e.get("content_id"), e.get("position")) for e in played()] == [
        ("card", "CARD.HEADBUTT", 0), ("pile_summary", None, None)]
    # An empty play pile, as the engine leaves it out, and the pile object older recordings
    # exported instead of its cards, publish nothing.
    for old in ([], {"Type": "Play"}):
        hero["combat"]["play"] = old
        assert not played()


def test_midplay_source_has_target_and_remaining_replays():
    from main.steam.snapshot import PublicSnapshot

    state = message("combat_play", [], {})["state"]
    playing = dict(card("HEADBUTT", "p"), resolving_target="foe", remaining_replays=2)
    state["players"][0]["combat"] = dict(play=[playing])
    state["combat"] = dict(in_progress=True, enemies=[dict(id="SHRINKER_BEETLE", instance_id="foe")])
    snapshot = PublicSnapshot(state)
    source = next(e for e in snapshot.entities if e.get("zone") == "play" and e.get("entity_type") == "card")
    assert source["remaining_replays"] == 2
    assert dict(source=source["ref"], target=snapshot.refs["foe"], role="target") in snapshot.relations


def test_random_attack_uses_one_hit_count_for_all_eligible_targets():
    attack = dict(command="play_card", args=dict(card_instance_id="hand-card", previews=[
        dict(target=key, value=dict(damage=damage, hit_scope="if_hit", hits=3))
        for key, damage in (("a", 4), ("b", 6))
    ]))
    screen = message("combat_play", [attack], {})
    screen["state"]["players"][0]["combat"] = dict(hand=[card("SWORD_BOOMERANG", "hand-card")])
    screen["state"]["combat"] = dict(in_progress=True, enemies=[
        dict(id="SHRINKER_BEETLE", instance_id=key) for key in ("a", "b")
    ])
    frame, _ = live_frame(screen)
    candidate, = frame["legal"]["candidates"]
    assert candidate["hits"] == 3 and candidate["target_refs"] == []
    assert [p["damage"] for p in candidate["public_previews"]] == [4, 6]
    assert all("hits" not in p for p in candidate["public_previews"])


def test_combat_counter_fields_reach_model_and_old_recordings_stay_unknown():
    from main.encoding.representation import observation
    from main.steam.snapshot import PublicSnapshot

    state = message("combat_play", [], {})["state"]
    hero = state["players"][0]
    hero["creature"]["powers"] = [
        dict(id=name, amount=stacks, show_counter=True, counter=icon)
        for name, stacks, icon in (("JUGGLING_POWER", 2, 2), ("NOSTALGIA_POWER", 4, 4),
                                   ("ECHO_FORM_POWER", 2, 2), ("PHANTOM_BLADES_POWER", 1, 1),
                                   ("PANACHE_POWER", 7, 2))
    ]
    hero["combat"] = dict(energy=3, public_counters=dict(
        attacks_played_this_turn=2, skills_played_this_turn=1,
        play_series_this_turn=1, shivs_finished_this_turn=0))
    hero["combat"]["hand"] = [dict(card("BOLAS", "b"), public_plays=dict(
        instance_plays_this_turn=0, instance_plays_last_player_turn=1))]
    hero["creature"]["powers"].append(dict(id="VOID_FORM_POWER", amount=3, remaining_free_plays=2))
    hero["relics"] = [dict(id="METRONOME", show_counter=False, status="Normal",
                           public_flashes=dict(flashes_this_combat=1, flashes_this_round=0))]
    state["combat"] = dict(in_progress=True, round=2, enemies=[dict(
        id="SHRINKER_BEETLE", instance_id="beetle", public_hits=dict(hits_from_player_this_turn=2,
                                                                     hits_from_allies_this_turn=0))])

    def entities():
        snap = PublicSnapshot(state)
        obs = observation({"public": {"phase": "combat", "entities": snap.entities, "memory": snap.memory,
                                      "relations": snap.relations}, "legal": {"candidates": []}})
        return {e["content_id"]: e for e in obs._source[0] if "content_id" in e}

    rows = entities()
    assert rows["POWER.JUGGLING_POWER"]["remaining"] == 1
    assert rows["POWER.NOSTALGIA_POWER"]["remaining"] == 1
    assert rows["POWER.ECHO_FORM_POWER"]["remaining"] == 1
    assert rows["POWER.PHANTOM_BLADES_POWER"]["remaining"] == 1
    assert (rows["POWER.PANACHE_POWER"]["stacks"], rows["POWER.PANACHE_POWER"]["counter"]) == (7, 2)
    assert rows["POWER.VOID_FORM_POWER"]["remaining"] == 2
    assert rows["CARD.BOLAS"]["instance_plays_last_player_turn"] == 1
    assert rows["MONSTER.SHRINKER_BEETLE"]["hits_from_player_this_turn"] == 2
    metronome = rows["RELIC.METRONOME"]
    assert (metronome["remaining"], metronome["flashes_this_combat"], metronome["flashes_this_round"]) == (0, 1, 0)
    del hero["combat"]["public_counters"]
    del hero["relics"][0]["show_counter"]
    rows = entities()
    assert rows["POWER.JUGGLING_POWER"]["remaining"] == {"known": False}
    assert rows["RELIC.METRONOME"]["remaining"] == {"known": False}


def test_infinite_health_and_enemy_power_progress_survive_steam_conversion():
    from main.steam.snapshot import PublicSnapshot

    state = message("combat_play", [], {})["state"]
    giant = dict(id="WATERFALL_GIANT", hp=999999990, max_hp=999999999,
                 powers=[dict(id="SKITTISH_POWER", amount=7, public_progress={"used": False})])
    state["combat"] = dict(in_progress=True, round=2, enemies=[giant])

    def entities():
        snapshot = PublicSnapshot(state)
        return {e["entity_type"]: e for e in snapshot.entities}

    enemy = entities()["enemy"]
    assert enemy["hp_display"] == "InfiniteWithoutNumbers" and enemy["hp"] is enemy["max_hp"] is None
    assert entities()["power"]["used"] is False
    del giant["powers"][0]["public_progress"]
    assert "used" not in entities()["power"]
    giant.update(hp_display="InfiniteWithNumbers", hp=4, max_hp=100)
    enemy = entities()["enemy"]
    assert (enemy["hp_display"], enemy["hp"], enemy["max_hp"]) == ("InfiniteWithNumbers", 4, 100)


def test_unplayable_steam_hand_attack_keeps_one_bound_estimate_per_target():
    from main.encoding.behavior import ALPHA_GAME
    from main.encoding.representation import observation

    screen = message("combat_play", [dict(command="end_turn", args={})], {})
    attack = card("SWORD_BOOMERANG", "hand-card")
    attack["hand_attack_previews"] = [dict(target=key, value=dict(damage=d, hit_scope="if_hit", hits=3))
                                      for key, d in (("a", 4), ("b", 6))]
    screen["state"]["players"][0]["combat"] = dict(hand=[attack])
    screen["state"]["combat"] = dict(in_progress=True, enemies=[
        dict(id="SHRINKER_BEETLE", instance_id=key) for key in ("a", "b")])
    frame, _ = live_frame(screen)
    frame["contract"]["game_assembly_sha256"] = ALPHA_GAME
    obs = observation(frame, single_stack=True)
    hand = next(row for row in frame["public"]["entities"] if row.get("zone")=="hand" and row["entity_type"]=="card")
    previews = hand["public_previews"]
    assert len(previews) == 2
    damage = {}
    for src, dst, role in obs.edges:
        if role != "owner" or dst != obs.refs[hand["ref"]]:
            continue
        nums = [f.number[0] for f in obs.tokens[src] if f.name=="damage"]
        if nums:
            target, = [j for i,j,role in obs.edges if i==src and role=="target"]
            damage[target] = nums[0]
    assert damage == {obs.refs[p["target_refs"][0]]:p["damage"] for p in previews}
