from main.encoding import rules
from main.encoding.frames import clean_entity, clean_frame
from main.encoding.maps import _map_key, _route_program, compress_map
from main.encoding.operations import deck_entry_previews
from main.encoding.programs import Effect
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary
from main.network.config import ModelConfig
from main.network.policy import prepare_decisions, prepare_replay
from main.tests.test_steam import card, live_frame, message, offer


def _ops(content, **values):
    effect = rules.program(dict(entity_type="event_option", content_id=content, stats=values), compact=True)
    return [{f.name: (f.number[0] if f.number[3] else f.symbol) for f in row}
            for row in effect.nodes if any(f.name == "op" for f in row)]


def test_event_steps_bind_delays_counts_and_their_source():
    combat = _ops("BATTLEWORN_DUMMY.pages.INITIAL.options.SETTING_2", Setting2Hp=68)
    assert [(row["op"], row["timing"]) for row in combat] == [
        ("op=ENTER_COMBAT", "timing=resolution"), ("op=UPGRADE_CARD", "timing=after_victory")]
    assert combat[0]["hp"] == 68 and combat[1]["amount"] == 2
    assert combat[1]["selection"] == "selection=random"
    take = _ops("AMALGAMATOR.pages.INITIAL.options.COMBINE_STRIKES")
    assert take[0]["amount"] == 2 and take[0]["selection"] == "selection=player"
    assert take[1]["source"] == "source=reward"
    random = _ops("MORPHIC_GROVE.pages.INITIAL.options.GROUP")
    assert random[0]["quantity"] == "quantity=all" and random[-1]["reveal"] == "reveal=after_choice"
    shown = _ops("WOOD_CARVINGS.pages.INITIAL.options.TORUS")
    assert shown[0]["reveal"] == "reveal=offered"
    hold = _ops("TINKER_TIME.pages.CHOOSE_RIDER.options.CHAOS")
    assert not any(row["op"] == "op=OBTAIN_CARD" for row in hold)
    shown = _ops("COLOSSAL_FLOWER.pages.REACH_DEEPER_2.options.POLLINOUS_CORE")[-1]
    assert (shown["op"], shown["content_id"], shown["reveal"]) == (
        "op=OBTAIN_RELIC", "content_id=RELIC.POLLINOUS_CORE", "reveal=offered")
    page = rules.program(dict(entity_type="event", content_id="EVENT.BATTLEWORN_DUMMY",
                              page_key="BATTLEWORN_DUMMY.pages.INITIAL"), compact=True)
    assert any(f.name == "turn_limit" and f.number[0] == 3 for f in page.nodes[0])
    rewards, = _ops("COLORFUL_PHILOSOPHERS.pages.INITIAL.options.DEFECT", Cards=3)
    assert (rewards["op"], rewards["amount"], rewards["selection"]) == ("op=OBTAIN_REWARD", 3, "selection=player")
    enchant, = _ops("SPIRALING_WHIRLPOOL.pages.INITIAL.options.OBSERVE")
    assert enchant["content_id"] == "content_id=ENCHANTMENT.SPIRAL"


def test_upgrade_preview_keeps_this_cards_displayed_variables():
    shown = clean_entity(dict(entity_type="card", content_id="CARD.CLAW",
                              after_upgrade=dict(stats=dict(Increase=3, private=80))))
    assert shown["after_upgrade"] == {"stats": {"Increase": 3}}
    vocab = Vocabulary.from_frames([], ModelConfig.tiny())
    for key in ("after_upgrade.stats.Increase=<number>", "after_upgrade.keywords=Ethereal"):
        assert key in vocab.symbols and key.split("=")[0] in vocab.fields.names


def test_enchant_selection_shows_rule_before_the_player_picks_a_card():
    raw = message("card_select", [dict(command="select_card", args=dict(card_instance_id="s0"))], [card("ANGER", "s0")])
    raw["state"]["legal"]["selection"] = dict(min=1, max=1, cancelable=False, metadata=dict(
        operation="enchant", source="deck", destination="deck", enchantment="ENCHANTMENT.SOWN", enchantment_amount=1))
    public = live_frame(raw)[0]["public"]
    enchant, = [e for e in public["entities"] if e["entity_type"] == "pending_enchantment"]
    assert enchant["content_id"] == "ENCHANTMENT.SOWN" and enchant["stacks"] == 1
    assert public["selection_context"]["operation"] == "enchant"
    tooltip = rules.program(enchant, compact=True)
    assert any(f.symbol == "word=first" for row in tooltip.nodes for f in row)


def test_relic_progress_distinguishes_elites_and_combats_without_disclosing_the_reward():
    for content, counter, stats, expected in (
        ("SWORD_OF_STONE", 2, dict(Elites=5), ("op=REPLACE_RELIC", "trigger=elite_victory", 3)),
        ("WONGOS_MYSTERY_TICKET", 4, dict(Repeat=3, RemainingCombats=4), ("op=OBTAIN_RELIC", "trigger=combat_end", 4)),
    ):
        effect = rules.program(dict(entity_type="relic", content_id="RELIC." + content, counter=counter, stats=stats), compact=True)
        fields = {f.name: f for f in effect.nodes[0]}
        assert (fields["op"].symbol, fields["trigger"].symbol, fields["remaining_count"].number[0]) == expected
        assert fields["reveal"].symbol == "reveal=after_trigger" and "content_id" not in fields


def test_active_card_reward_and_alternatives_have_one_group():
    message = offer("ANGER", "HAVOC")
    legal = message["state"]["legal"]
    legal["context"]["alternatives"] = [dict(OptionId="REROLL")]
    legal["actions"].append(dict(command="select_reward_option", args=dict(index=2)))
    public = live_frame(message)[0]["public"]
    group, = [e for e in public["entities"] if e.get("content_id") == "CardReward"]
    offers = {e["ref"] for e in public["entities"] if e.get("zone") == "reward" or e["entity_type"] == "reward_alternative"}
    assert offers == {r["target"] for r in public["relations"] if r["source"] == group["ref"] and r["role"] == "offers"}


def test_finite_flight_budget_excludes_infeasible_room_order():
    # The far elite is reachable by flying on the last step. Reaching the
    # earlier rest site first requires a separate flight. One charge cannot do both.
    nodes = {key: dict(ref=key, entity_type="map_node", floor=i, content_id=kind)
             for key, i, kind in (("a", 0, "Unknown"), ("b", 1, "RestSite"), ("c", 1, "Shop"),
                                  ("d", 2, "Elite"), ("e", 2, "Treasure"))}
    direct = {"a": ["c"], "b": ["e"], "c": ["e"], "d": [], "e": []}
    steps = {"a": ["c", "b"], "b": ["e", "d"], "c": ["e", "d"], "d": [], "e": []}
    for budget, linked in ((0, False), (1, False), (2, True)):
        p = _route_program(_map_key("a", nodes, direct, steps, budget, summary=True))
        ids = {f.symbol: i for i, row in enumerate(p.nodes) for f in row if f.name == "content_id"}
        if budget == 0:
            assert "content_id=Elite" not in ids and "content_id=RestSite" not in ids
        else:
            assert ((ids["content_id=RestSite"], ids["content_id=Elite"], "map_free_direct") in p.edges) == linked


def test_visible_marker_requires_held_source_and_compatible_room_type():
    def marker(with_coat, kind):
        room = dict(content_id=kind, entity_type="map_node", ref="r", floor=2, quest_marker=True)
        ents = [room] + ([dict(entity_type="relic", content_id="RELIC.FUR_COAT", owner_ref="player")] if with_coat else [])
        kept, *_ = compress_map(ents, [Effect() for _ in ents], [], [], summary=True)
        return kept[0]["marker_source"]
    assert marker(True, "Elite") == "RELIC.FUR_COAT"
    assert marker(False, "Elite") == marker(True, "Treasure") == {"known": False}


def test_card_entry_previews_tell_copies_triggers_and_purchase_balance_apart():
    relics = [dict(entity_type="relic", owner_ref="player", content_id="RELIC." + name, **fields)
              for name, fields in (("BING_BONG", {}), ("LUCKY_FYSH", {"stats": {"Gold": 15}}),
                                   ("BOOK_OF_FIVE_RINGS", {"stats": {"Cards": 5, "Heal": 20}, "counter": 3}),
                                   ("DARKSTONE_PERIAPT", {"stats": {"MaxHp": 6}}))]
    entities = relics + [dict(entity_type="card", ref="c", card_type="Curse"), dict(entity_type="shop_item", ref="s", price=20)]
    actions = [dict(verb=verb, source_refs=[ref]) for verb, ref in (("BUY_ITEM", "s"), ("TAKE_CARD_REWARD", "c"), ("LEAVE_ROOM", "s"))]
    result = deck_entry_previews(entities, [dict(source="s", target="c", role="offers")], actions)
    assert result[0]["public_previews"] == result[1]["public_previews"]
    assert {p["operation"]: (p["amount"], p["count"]) for p in result[0]["public_previews"]} == {
        "COPY_CARD": (1, 1), "GAIN_GOLD": (15, 2), "HEAL_HP": (20, 1), "GAIN_MAX_HP": (6, 2)}
    assert all(p["target_refs"] == ["c"] for p in result[0]["public_previews"])
    assert result[2] == actions[2] and entities[-1]["price"] == 20


def test_sample_and_replay_read_identical_on_entry_effects():
    raw = live_frame(offer("ANGER", "HAVOC"))[0]
    raw["public"]["entities"].append(dict(entity_type="relic", owner_ref="player",
                                          content_id="RELIC.LUCKY_FYSH", stats={"Gold": 15}))
    vocab = Vocabulary.from_frames([], ModelConfig.tiny())
    (sampled,), _ = prepare_decisions(vocab, [raw])
    rows = [row for row in sampled.tokens if any(f.symbol == "operation=GAIN_GOLD" for f in row)]
    assert len(rows) == 2 and all(any(f.name == "amount" and f.number[0] == 15 for f in row) for row in rows)
    replayed = []
    def from_clean(frame):
        replayed.append(observation(frame, cleaned=True, **vocab.reading))
        return replayed[-1]
    picked = raw["legal"]["candidates"][0]["candidate_ref"]
    replay = prepare_replay(vocab, [[dict(frame=clean_frame(raw), candidate_ref=picked)]], observe=from_clean)
    assert replay.labels.tolist() == [0] and sampled.tokens == replayed[0].tokens
    assert sampled.edges == replayed[0].edges and sampled.slot_refs == replayed[0].slot_refs
