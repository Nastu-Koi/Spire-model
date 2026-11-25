"""Public game tags are properties of cards even in reward and shop decisions."""
from main.encoding.representation import observation
from main.encoding.vocabulary import names_from_frames
from main.steam.snapshot import card_fields
from main.tests.test_encoding import action, frame


def test_visible_melodies_and_native_family_matches_survive_encoding():
    rows = [dict(ref="player", entity_type="player", character="FOOL",
                 melody_wah_this_turn=1, melody_cho_this_turn=0, melody_ki_this_turn=1)]
    for ref, family, rarity, melodies in (
        ("strike", ["Strike"], "Basic", ["Wah", "Ki"]),
        ("other", ["Strike"], "Common", ["Cho"]),
        ("defend", ["Defend"], "Basic", ["None"]),
        ("printed_strike", [], "Basic", ["None"]),
    ):
        rows.append(dict(ref=ref, entity_type="card", content_id="CARD." + ref.upper(), zone="reward",
                         card_family=family, melodies=melodies, rarity=rarity))
    for ref, kind, content in (("dummy", "relic", "RELIC.STRIKE_DUMMY"),
                               ("seed", "relic", "RELIC.GHOST_SEED"),
                               ("fasten", "power", "POWER.FASTEN_POWER")):
        rows.append(dict(ref=ref, entity_type=kind, content_id=content, owner_ref="player"))
    obs = observation(frame(rows, [action("pick", "TAKE_CARD_REWARD", ["strike"])], phase="rewards"))
    assert {"melodies=Wah", "melodies=Ki", "card_family=Strike"} <= {f.symbol for f in obs.tokens[obs.refs["strike"]]}
    refs = {i: name for name, i in obs.refs.items()}
    assert {(refs[i], refs[j]) for i, j, role in obs.edges if role == "matches_card_family"} == {
        ("dummy", "strike"), ("dummy", "other"), ("seed", "strike"), ("seed", "defend"), ("fasten", "defend"),
    }
    flags = {f.name: f.number[0] for f in obs.tokens[obs.refs["player"]] if f.name.startswith("melody_")}
    assert flags == {"melody_wah_this_turn": 1, "melody_cho_this_turn": 0, "melody_ki_this_turn": 1}
    symbols, fields, relations = names_from_frames([])
    assert {"melodies=None", "melodies=Wah", "melodies=Cho", "melodies=Ki", "card_family=Strike", "card_family=Defend"} <= symbols
    assert {"melodies", "card_family"} <= fields
    assert {"matches_card_family", "reverse_matches_card_family"} <= relations


def test_steam_card_reads_public_tags_including_known_no_melody():
    raw = dict(id="CARD.TEST", card_family=["Defend"], melodies=["None"])
    assert card_fields(raw)["card_family"] == ["Defend"]
    assert card_fields(raw)["melodies"] == ["None"]
    del raw["melodies"]
    assert "melodies" not in card_fields(raw)
