"""Real-engine checks for versioned decisions and native selection semantics."""

import json

import pytest


def prepare(game, deck=None):
    state = game.start(seed="protocol_a10", ascension=10)
    game.skip_neow(state)
    game.set_player(
        hp=70,
        max_hp=80,
        gold=999,
        relics=[],
        potions=[],
        deck=deck or ["STRIKE_IRONCLAD"] * 5 + ["DEFEND_IRONCLAD"] * 4 + ["BASH"],
    )


def advance(game):
    return game.send({"cmd": "advance_to_boundary"})


def execute(game, frame, candidate=None, **overrides):
    routing = frame["routing"]
    command = {
        "cmd": "execute_candidate",
        "decision_id": routing["decision_id"],
        "state_version": routing["state_version"],
        "candidate_ref": (candidate or frame["legal"]["candidates"][0])[
            "candidate_ref"
        ],
    }
    if "selection_revision" in routing:
        command["selection_revision"] = routing["selection_revision"]
    return game.send(command | overrides)


def smith(game):
    prepare(game)
    state = game.enter_room("rest_site")
    choice = next(o for o in state["options"] if o["option_id"] == "SMITH")
    state = game.act("choose_option", option_index=choice["index"])
    assert state["decision"] == "card_select"
    return advance(game)


def test_query_stable_and_rejected_commands_do_not_edit_prefix(game):
    frame = smith(game)
    assert frame["boundary"] == "decision", frame
    assert frame["contract"]["training_ready"] is False
    # Ten upgradable cards. Native Smith is cancelable, but outside combat the
    # protocol never offers the undo.
    assert len(frame["legal"]["candidates"]) == 10
    assert frame == advance(game)
    for overrides, code in [
        ({"state_version": -1}, "stale_decision"),
        ({"decision_id": "old"}, "stale_decision"),
        ({"selection_revision": 99}, "stale_selection"),
        ({"selection_revision": None}, "stale_selection"),
        ({"candidate_ref": "invented"}, "unknown_candidate"),
    ]:
        result = execute(game, frame, **overrides)
        assert result["error"]["code"] == code
        assert advance(game) == frame
    result = execute(game, frame)
    assert result["public"]["selection_context"]["selected_count"] == 1
    assert result["routing"]["selection_revision"] == 1
    assert (
        result["routing"]["base_public_version"]
        == frame["routing"]["base_public_version"]
    )
    assert (
        result["routing"]["action_bank_version"]
        == frame["routing"]["action_bank_version"]
    )
    assert result["public"]["decoder_bank"] == frame["public"]["decoder_bank"]
    assert result["events"][0]["type"] == "candidate_executed"
    assert advance(game)["events"] == []
    assert execute(game, frame)["error"]["code"] == "stale_decision"
    assert [c["verb"] for c in result["legal"]["candidates"]] == ["FINISH_SELECTION"]
    finished = execute(game, result)
    assert finished["boundary"] == "decision"
    assert finished["public"]["phase"] == "map"
    state = game.set_player()
    assert sum(card["upgraded"] for card in state["player"]["deck"]) == 1


def settle(game, frame):
    while frame.get("boundary") == "waiting":
        frame = advance(game)
    return frame


def play_from_frame(game, frame, name):
    refs = {e["ref"] for e in frame["public"]["entities"] if e.get("zone") == "hand"
            and e.get("content_id") == "CARD." + name}
    choices = [c for c in frame["legal"]["candidates"] if c["verb"] == "PLAY_CARD"
               and refs.intersection(c["source_refs"])]
    assert choices, (name, frame["public"]["phase"], [e.get("content_id") for e in frame["public"]["entities"]
                                                      if e.get("zone") == "hand"])
    return settle(game, execute(game, frame, choices[0]))


def test_acquired_powers_count_earlier_plays_and_reset(game):
    from main.encoding.representation import observation

    deck = ["ANGER", "JUGGLING", "NOSTALGIA", "ANGER", "ANGER"]
    prepare(game, deck)
    entered = game.enter_room("combat", encounter="SHRINKER_BEETLE_WEAK")
    assert entered.get("decision") == "combat_play", entered
    frame = settle(game, advance(game))

    def progress(frame, name):
        rows = observation(frame, monster_behavior=False)._source[0]
        power = next(e for e in rows if e.get("content_id") == "POWER." + name)
        return power["stacks"], power["count"], power["remaining"]

    for name in ("ANGER", "JUGGLING", "NOSTALGIA"):
        frame = play_from_frame(game, frame, name)
    assert progress(frame, "JUGGLING_POWER") == (1, 1, 2)
    assert progress(frame, "NOSTALGIA_POWER") == (1, 1, 0)
    frame = play_from_frame(game, frame, "ANGER")
    assert progress(frame, "JUGGLING_POWER") == (1, 2, 1)
    frame = play_from_frame(game, frame, "ANGER")
    assert progress(frame, "JUGGLING_POWER") == (1, 3, 0)
    assert any(e.get("zone") == "hand" and e.get("content_id") == "CARD.ANGER" for e in frame["public"]["entities"])
    end = next(c for c in frame["legal"]["candidates"] if c["verb"] == "END_TURN")
    frame = settle(game, execute(game, frame, end))
    assert progress(frame, "JUGGLING_POWER") == (1, 0, 3)
    assert progress(frame, "NOSTALGIA_POWER") == (1, 0, 1)
    frame = play_from_frame(game, frame, "ANGER")
    assert progress(frame, "JUGGLING_POWER") == (1, 1, 2)
    assert progress(frame, "NOSTALGIA_POWER") == (1, 1, 0)


def test_gardener_first_hit_is_per_enemy_and_resets(game):
    prepare(game, ["ANGER"] * 5)
    game.enter_room("combat", encounter="PHANTASMAL_GARDENERS_ELITE")
    frame = settle(game, advance(game))

    def usage(frame):
        return {e["owner_ref"]: e["used"] for e in frame["public"]["entities"]
                if e.get("content_id") == "POWER.SKITTISH_POWER"}

    assert list(usage(frame).values()) == [False] * 4
    frame = play_from_frame(game, frame, "ANGER")
    assert sum(usage(frame).values()) == 1
    end = next(c for c in frame["legal"]["candidates"] if c["verb"] == "END_TURN")
    assert list(usage(settle(game, execute(game, frame, end))).values()) == [False] * 4


def test_pale_blue_dot_and_rainbow_ring_track_separate_conditions(game):
    prepare(game, ["PALE_BLUE_DOT", "DEFEND_IRONCLAD"] + ["ANGER"] * 3)
    game.set_player(relics=["RAINBOW_RING"])
    game.enter_room("combat", encounter="WATERFALL_GIANT_BOSS")
    frame = play_from_frame(game, settle(game, advance(game)), "PALE_BLUE_DOT")

    def progress(frame):
        power = next(e for e in frame["public"]["entities"] if e.get("content_id") == "POWER.PALE_BLUE_DOT_POWER")
        return power["counter"], power["used"]

    def missing(frame):
        relic = next(e for e in frame["public"]["entities"] if e.get("content_id") == "RELIC.RAINBOW_RING")
        return relic["needs_attack"], relic["needs_skill"], relic["needs_power"]

    assert progress(frame) == (4, False)
    assert missing(frame) == (True, True, False)
    for remaining in (3, 2, 1):
        frame = play_from_frame(game, frame, "ANGER")
        assert progress(frame) == (remaining, False)
        assert missing(frame) == (False, True, False)
    frame = play_from_frame(game, frame, "DEFEND_IRONCLAD")
    assert progress(frame) == (0, True)
    assert missing(frame) == (False, False, False)
    end = next(c for c in frame["legal"]["candidates"] if c["verb"] == "END_TURN")
    frame = settle(game, execute(game, frame, end))
    assert progress(frame) == (5, False)
    assert missing(frame) == (True, True, True)


def test_bound_play_is_distinct_from_the_number_of_afflicted_cards(game):
    prepare(game, ["ANGER"] * 5)
    game.enter_room("combat", encounter="QUEEN_BOSS")
    frame = settle(game, advance(game))
    end = next(c for c in frame["legal"]["candidates"] if c["verb"] == "END_TURN")
    frame = settle(game, execute(game, frame, end))

    def used(frame):
        return next(e["used"] for e in frame["public"]["entities"]
                    if e.get("content_id") == "POWER.CHAINS_OF_BINDING_POWER")

    bound = {e["ref"] for e in frame["public"]["entities"] if e.get("zone") == "hand"
             and e.get("affliction") == "AFFLICTION.BOUND"}
    assert len(bound) == 3 and not used(frame)
    play = next(c for c in frame["legal"]["candidates"] if c["verb"] == "PLAY_CARD" and bound.intersection(c["source_refs"]))
    frame = settle(game, execute(game, frame, play))
    assert used(frame)
    still_bound = {e["ref"] for e in frame["public"]["entities"] if e.get("zone") == "hand"
                   and e.get("affliction") == "AFFLICTION.BOUND"}
    assert len(still_bound) == 2
    assert not any(c["verb"] == "PLAY_CARD" and still_bound.intersection(c["source_refs"])
                   for c in frame["legal"]["candidates"])


def test_waterfall_giant_infinite_health_and_hellraiser_allowance(game):
    prepare(game, ["HELLRAISER"] + ["POMMEL_STRIKE"] * 4)
    game.set_player(hp=500, max_hp=500)
    game.enter_room("combat", encounter="WATERFALL_GIANT_BOSS")
    frame = play_from_frame(game, settle(game, advance(game)), "HELLRAISER")
    for _ in range(10):
        giant = next(e for e in frame["public"]["entities"] if e.get("content_id") == "MONSTER.WATERFALL_GIANT")
        power = next(e for e in frame["public"]["entities"] if e.get("content_id") == "POWER.HELLRAISER_POWER")
        if giant["hp_display"] == "InfiniteWithoutNumbers":
            assert giant.get("hp") is None and giant.get("max_hp") is None
            assert power["remaining"] == 0
            return
        assert giant["hp_display"] == "Normal" and 0 < giant["hp"] <= giant["max_hp"]
        assert power["remaining"] == 9
        choices = frame["legal"]["candidates"]
        action = next((c for c in choices if c["verb"] == "PLAY_CARD"), None)
        if action is None:
            action = next(c for c in choices if c["verb"] == "END_TURN")
        frame = settle(game, execute(game, frame, action))
    pytest.fail("the giant did not transition to its infinite-health phase")


def test_card_instance_and_target_histories_are_independent(game):
    prepare(game, ["BOLAS", "BOLAS", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"])
    game.set_player(relics=["HISTORY_COURSE"])
    entered = game.enter_room("combat", encounter="TWO_TAILED_RATS_NORMAL")
    assert entered.get("decision") == "combat_play", entered
    frame = play_from_frame(game, settle(game, advance(game)), "BOLAS")
    entities = frame["public"]["entities"]
    copies = [e for e in entities if e.get("content_id") == "CARD.BOLAS" and e.get("zone") != "deck"]
    assert sorted((e["zone"], e["instance_plays_this_turn"]) for e in copies) == [("discard_pile", 1), ("hand", 0)]
    enemies = [e for e in entities if e.get("entity_type") == "enemy"]
    assert len(enemies) >= 2
    assert sorted(e["hits_from_player_this_turn"] for e in enemies) == [0] * (len(enemies) - 1) + [1]
    assert all(e["hits_from_allies_this_turn"] == 0 for e in enemies)
    end = next(c for c in frame["legal"]["candidates"] if c["verb"] == "END_TURN")
    frame = settle(game, execute(game, frame, end))
    copies = [e for e in frame["public"]["entities"] if e.get("content_id") == "CARD.BOLAS" and e.get("zone") != "deck"]
    assert sorted(e["instance_plays_last_player_turn"] for e in copies) == [0, 1]
    assert all(e["instance_plays_this_turn"] == 0 for e in copies)
    history = {e["scope"]: e for e in frame["public"]["memory"] if e.get("scope", "").startswith("history_course_")}
    assert history["history_course_last_player_turn"]["content_id"] == "CARD.BOLAS"
    assert history["history_course_this_turn"]["applicable"] is False


def test_first_status_and_zero_cost_attacks_count_before_acquisition(game):
    from main.encoding.representation import observation

    prepare(game, ["WOUND", "ANGER", "FERAL", "ITERATION", "DEFEND_IRONCLAD"])
    entered = game.enter_room("combat", encounter="SHRINKER_BEETLE_WEAK")
    assert entered.get("decision") == "combat_play", entered
    frame = settle(game, advance(game))
    for name in ("ANGER", "FERAL", "ITERATION"):
        frame = play_from_frame(game, frame, name)
    rows = observation(frame, monster_behavior=False)._source[0]
    feral = next(e for e in rows if e.get("content_id") == "POWER.FERAL_POWER")
    iteration = next(e for e in rows if e.get("content_id") == "POWER.ITERATION_POWER")
    assert feral["remaining"] == max(0, feral["stacks"] - 1)
    assert (iteration["count"], iteration["remaining"]) == (1, 0)


def test_void_form_free_plays_are_reset_by_owner_turn(game):
    prepare(game, ["VOID_FORM", "BASH", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"])
    entered = game.enter_room("combat", encounter="SHRINKER_BEETLE_WEAK")
    assert entered.get("decision") == "combat_play", entered
    frame = play_from_frame(game, settle(game, advance(game)), "VOID_FORM")

    def power(frame):
        return next(e for e in frame["public"]["entities"] if e.get("content_id") == "POWER.VOID_FORM_POWER")

    assert power(frame)["remaining"] == power(frame)["stacks"] > 0
    frame = play_from_frame(game, frame, "BASH")
    assert power(frame)["remaining"] == power(frame)["stacks"] - 1


def test_metronome_keeps_completed_progress_after_label_disappears(game):
    from main.encoding.representation import observation

    game.skip_neow(game.start(character="Defect", seed="metronome-progress"))
    deck = ["RAINBOW", "BLOODLETTING", "RAINBOW", "BLOODLETTING", "RAINBOW"]
    game.set_player(hp=80, max_hp=80, deck=deck, relics=["METRONOME"], potions=[])
    entered = game.enter_room("combat", encounter="SOUL_NEXUS_ELITE")
    assert entered.get("decision") == "combat_play", entered
    frame = settle(game, advance(game))
    for name, channels in [(None, 0), ("RAINBOW", 3), ("BLOODLETTING", 3), ("RAINBOW", 6),
                           ("BLOODLETTING", 6), ("RAINBOW", 9)]:
        if name:
            frame = play_from_frame(game, frame, name)
        rows = observation(frame, monster_behavior=False)._source[0]
        relic = next(e for e in rows if e.get("content_id") == "RELIC.METRONOME")
        player = next(e for e in rows if e.get("ref") == "player")
        assert player["orbs_channeled_this_combat"] == channels
        assert relic["remaining"] == max(0, 7 - channels)
        if channels < 7:
            assert relic["counter"] == channels and relic["counter_visible"]
        else:
            assert relic["flashes_this_combat"] == 1


def deck_size(frame):
    # Reading through set_player would invalidate the live decision handle.
    return sum(e.get("entity_type") == "card" and e.get("zone") == "deck"
               for e in frame["public"]["entities"])


def assert_no_cancel(frame):
    assert frame["contract"]["selection_cancel"] == "combat-or-dead-end-v1"
    assert frame["public"]["selection_context"]["can_cancel"] is False
    assert "CANCEL" not in {c["verb"] for c in frame["legal"]["candidates"]}
    assert "CANCEL" not in {c["verb"] for c in frame["public"]["decoder_bank"]}


def test_noncombat_smith_commits_without_cancel(game):
    frame = smith(game)
    assert_no_cancel(frame)
    card = next(c for c in frame["legal"]["candidates"] if c["verb"] == "SELECT_ONE")
    frame = settle(game, execute(game, frame, card))
    assert_no_cancel(frame)
    assert [c["verb"] for c in frame["legal"]["candidates"]] == ["FINISH_SELECTION"]


def test_shop_removal_commits_without_cancel(game):
    prepare(game)
    game.enter_room("shop")
    frame = settle(game, advance(game))
    assert frame["public"]["phase"] == "shop"
    removal_refs = {e["ref"] for e in frame["public"]["entities"]
                    if e.get("content_id") == "MerchantCardRemovalEntry"}
    buy = next(c for c in frame["legal"]["candidates"]
               if c["verb"] == "BUY_ITEM" and set(c["source_refs"]) & removal_refs)
    before = deck_size(frame)
    frame = settle(game, execute(game, frame, buy))
    assert frame.get("boundary") == "decision", frame
    assert frame["public"]["phase"] == "card_select"
    assert frame["public"]["selection_context"]["operation"] == "remove"
    assert_no_cancel(frame)
    card = next(c for c in frame["legal"]["candidates"] if c["verb"] == "SELECT_ONE")
    frame = settle(game, execute(game, frame, card))
    assert [c["verb"] for c in frame["legal"]["candidates"]] == ["FINISH_SELECTION"]
    frame = settle(game, execute(game, frame))
    assert frame["public"]["phase"] == "shop"
    assert not any(c["verb"] == "BUY_ITEM" and set(c["source_refs"]) & removal_refs
                   for c in frame["legal"]["candidates"])
    assert deck_size(frame) == before - 1


@pytest.mark.parametrize("indices", ["-1", "500", "0,0", "0,1", "0,x", "", "0,"])
def test_legacy_selection_rejects_invalid_array_without_completing(game, indices):
    smith(game)
    assert game.act("select_cards", indices=indices)["type"] == "error"
    frame = advance(game)
    assert frame["boundary"] == "decision"
    assert frame["public"]["selection_context"]["selected_count"] == 0
    assert len(frame["legal"]["candidates"]) == 10
    assert game.act("skip_select")["type"] == "error"
    state = game.act("select_cards", indices="0")
    assert sum(card["upgraded"] for card in state["player"]["deck"]) == 1


@pytest.mark.parametrize("count", [0, 1, 2, 3])
def test_purity_stop_exhausts_only_selected_cards(game, count):
    deck = ["PURITY", "BASH", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "ANGER"]
    prepare(game, deck)
    game.set_draw_order(deck)
    state = game.enter_room("combat", encounter="SHRINKER_BEETLE_WEAK")
    purity = next(card for card in state["hand"] if card["id"] == "CARD.PURITY")
    energy = state["energy"]
    state = game.act("play_card", card_index=purity["index"])
    assert state["decision"] == "card_select", state
    frame = advance(game)
    assert frame["public"]["selection_context"]["min_total"] == 0
    assert frame["public"]["selection_context"]["max_total"] == 3
    selected = []
    for _ in range(count):
        candidate = next(
            c for c in frame["legal"]["candidates"] if c["verb"] == "SELECT_ONE"
        )
        ref = candidate["source_refs"][0]
        selected.append(
            next(
                c["content_id"]
                for c in frame["public"]["entities"]
                if c.get("ref") == ref
            )
        )
        old = frame
        frame = execute(game, old, candidate)
        assert ref not in [
            c["source_refs"][0]
            for c in frame["legal"]["candidates"]
            if c["verb"] == "SELECT_ONE"
        ]
    stop = next(
        c for c in frame["legal"]["candidates"] if c["verb"] == "FINISH_SELECTION"
    )
    result = execute(game, frame, stop)
    assert result["public"]["phase"] == "combat"
    # Legacy proceed in an active combat only queries the settled public state.
    state = game.act("proceed")
    assert state["decision"] == "combat_play", state
    assert len(state["hand"]) == 4 - count
    assert state["energy"] == energy - purity["cost"]
    assert not set(selected) & {card["id"] for card in state["hand"]}


def test_debug_mutation_invalidates_handles(game):
    frame = smith(game)
    game.set_player(gold=50)
    assert execute(game, frame)["error"]["code"] == "stale_decision"


def test_rest_boundary_does_not_auto_choose(game):
    prepare(game)
    state = game.enter_room("rest_site")
    frame = advance(game)
    assert frame["boundary"] == "decision"
    assert frame["public"]["phase"] == "rest_site"
    assert {c["verb"] for c in frame["legal"]["candidates"]} == {"CHOOSE_REST_OPTION"}
    assert advance(game) == frame
    assert game.set_player()["player"] == state["player"]


def test_event_enchantment_is_visible_before_card_selection(game):
    prepare(game)
    game.enter_room("event", event="SAPPHIRE_SEED")
    page = advance(game)["public"]
    assert next(e for e in page["entities"] if e["entity_type"] == "event")["page_key"] == "SAPPHIRE_SEED.pages.INITIAL"
    game.act("choose_option", option_index=1)
    selection = advance(game)["public"]
    assert selection["selection_context"]["operation"] == "enchant"
    assert any(e["entity_type"] == "pending_enchantment" and e["content_id"] == "ENCHANTMENT.SOWN"
               and e["stacks"] == 1 for e in selection["entities"])


def test_public_packet_has_no_internal_routing_or_rng(game):
    frame = smith(game)
    public = json.dumps(frame["public"]).lower()
    for forbidden in [
        "seed",
        "rng",
        "instance_id",
        "state_version",
        "decision_id",
        "engine_command",
    ]:
        assert forbidden not in public
    assert frame["public"]["selection_context"]["known_masks"]["operation"] is True
    assert frame["public"]["selection_context"]["operation"] == "upgrade"


@pytest.mark.parametrize("ascension", [0, 10])
def test_accepts_verified_ascension_endpoints(game, ascension):
    game.send(
        {
            "cmd": "start_run",
            "character": "Ironclad",
            "seed": "protocol_endpoints",
            "ascension": ascension,
            "decision_protocol": True,
        }
    )
    frame = advance(game)
    assert frame["boundary"] == "decision", frame
    assert frame["contract"]["fixed_ascension"] == ascension
    assert frame["contract"]["training_ready"] is True


def test_public_selection_bank_ignores_deck_order(game):
    from conftest import Game

    deck = ["BASH", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "ANGER"]

    def selection(client, cards):
        prepare(client, cards)
        state = client.enter_room("rest_site")
        smith = next(o for o in state["options"] if o["option_id"] == "SMITH")
        client.act("choose_option", option_index=smith["index"])
        return advance(client)

    other = Game()
    try:
        first = selection(game, deck)
        second = selection(other, list(reversed(deck)))
        assert first["public"] == second["public"]
        assert first["legal"] == second["legal"]
    finally:
        other.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("state_version", "bad"),
        ("selection_revision", {}),
        ("candidate_ref", 0),
        ("decision_id", None),
    ],
)
def test_malformed_protocol_request_does_not_consume_frame(game, field, value):
    frame = smith(game)
    result = execute(game, frame, **{field: value})
    assert result["code"] == "invalid_candidate_request"
    assert advance(game) == frame


def test_bundle_selection_and_invalid_legacy_index(game):
    state = game.start(seed="run_5", ascension=10)
    option = next(o for o in state["options"] if o["title"] == "Scroll Boxes")
    state = game.act("choose_option", option_index=option["index"])
    assert state["decision"] == "bundle_select"
    before = state["player"]["deck_size"]
    assert game.act("select_bundle", bundle_index=999)["type"] == "error"
    frame = advance(game)
    assert frame["public"]["phase"] == "bundle_select"
    assert len(frame["legal"]["candidates"]) == len(state["bundles"])
    candidate = frame["legal"]["candidates"][-1]
    bundle = next(
        e
        for e in frame["public"]["entities"]
        if e.get("ref") == candidate["source_refs"][0]
    )
    result = execute(game, frame, candidate)
    assert result["public"]["phase"] == "map"
    assert game.set_player()["player"]["deck_size"] == before + len(bundle["cards"])


def test_optional_single_card_keeps_stop_candidate(game):
    prepare(game, ["PURITY", "BASH"])
    state = game.enter_room("combat", encounter="SHRINKER_BEETLE_WEAK")
    purity = next(c for c in state["hand"] if c["id"] == "CARD.PURITY")
    game.act("play_card", card_index=purity["index"])
    frame = advance(game)
    assert [c["verb"] for c in frame["legal"]["candidates"]] == [
        "SELECT_ONE",
        "FINISH_SELECTION",
    ]


def zone(frame, name):
    return [
        e["content_id"]
        for e in frame["public"]["entities"]
        if e.get("entity_type") == "card" and e.get("zone") == name
    ]


def test_selection_shows_the_card_being_played_and_its_pile(game):
    deck = ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "HEADBUTT", "BASH", "STRIKE_IRONCLAD"]
    prepare(game, deck)
    game.set_draw_order(deck)
    state = game.enter_room("combat", encounter="SHRINKER_BEETLE_WEAK")
    for card_id in ("CARD.STRIKE_IRONCLAD", "CARD.DEFEND_IRONCLAD"):
        card = next(c for c in state["hand"] if c["id"] == card_id)
        state = game.act("play_card", card_index=card["index"])
    frame = advance(game)
    # Between plays the play pile is empty and left out of the public state.
    assert frame["public"]["phase"] == "combat" and not zone(frame, "play")
    headbutt = next(c for c in state["hand"] if c["id"] == "CARD.HEADBUTT")
    state = game.act("play_card", card_index=headbutt["index"])
    assert state["decision"] == "card_select", state
    frame = advance(game)
    assert zone(frame, "play") == ["CARD.HEADBUTT"]
    played = next(e for e in frame["public"]["entities"] if e.get("zone") == "play")
    assert played["position"] == 0
    assert frame["public"]["selection_context"]["source"] == "discard_pile"
    assert frame["public"]["selection_context"]["known_masks"]["source"] is True
    offered = {
        e["ref"]: e.get("zone") for e in frame["public"]["entities"] if e.get("ref")
    }
    assert {
        offered[c["source_refs"][0]]
        for c in frame["legal"]["candidates"]
        if c["verb"] == "SELECT_ONE"
    } == {"discard_pile"}
    candidate = next(c for c in frame["legal"]["candidates"] if c["verb"] == "SELECT_ONE")
    frame = execute(game, frame, candidate)
    if frame["public"]["phase"] == "card_select":
        stop = next(c for c in frame["legal"]["candidates"] if c["verb"] == "FINISH_SELECTION")
        frame = execute(game, frame, stop)
    assert frame["public"]["phase"] == "combat" and not zone(frame, "play")


def start(client, seed, ascension=10):
    return client.send(
        {
            "cmd": "start_run",
            "character": "Ironclad",
            "seed": seed,
            "ascension": ascension,
            "decision_protocol": True,
        }
    )


def test_next_run_of_a_process_equals_the_first_run_of_a_new_one(game):
    from conftest import Game

    # Leave the first run at an open card selection: the game is waiting for the
    # player, which is where a run can be ended.
    assert smith(game)["public"]["phase"] == "card_select"
    second = start(game, "protocol_second")
    fresh = Game()
    try:
        first = start(fresh, "protocol_second")
    finally:
        fresh.close()
    assert second["boundary"] == "decision", second
    assert second["contract"] == first["contract"] and second["contract"]["training_ready"] is True
    assert second["public"] == first["public"]
    assert second["legal"] == first["legal"]
    # The simulator of the run is new: versions restart, the episode differs.
    for key in ("state_version", "base_public_version"):
        assert second["routing"][key] == first["routing"][key]
    assert second["routing"]["episode_id"] != first["routing"]["episode_id"]
    # The new run is played like any other.
    assert execute(game, second)["boundary"] in ("decision", "waiting")


def test_map_names_the_boss_of_the_act(game):
    frame = start(game, "protocol_boss")
    nodes = [e for e in frame["public"]["entities"] if e["entity_type"] == "map_node"]
    drawn = game.get_map()["boss"]["id"]
    # Shown on the map from the first decision of the act, and on no other node.
    assert [e.get("encounter") for e in nodes if e["content_id"] == "Boss"] == ["ENCOUNTER." + drawn]
    assert not any("encounter" in e for e in nodes if e["content_id"] != "Boss")
    assert frame["contract"]["observation_schema"] == "public-state-v7"
    assert frame["contract"]["public_history_version"] == "public-history-v1"


def test_run_in_combat_is_not_ended(game):
    prepare(game)
    game.enter_room("combat", decision_protocol=True)
    frame = advance(game)
    assert frame["public"]["phase"] == "combat"
    refused = start(game, "protocol_refused")
    assert (refused["type"], refused["code"]) == ("error", "run_not_ended")
    # The run in progress is untouched, its published decision included.
    assert advance(game) == frame
    assert execute(game, frame)["boundary"] == "decision"
