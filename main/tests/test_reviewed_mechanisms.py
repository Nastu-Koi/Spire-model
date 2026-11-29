from copy import deepcopy

import pytest
import torch

from main.encoding import mechanisms
from main.encoding.batch import collate
from main.encoding.frames import clean_frame
from main.encoding.representation import observation
from main.encoding.vocabulary import Vocabulary
from main.network.checkpoint import load_model, save_checkpoint
from main.network.config import ModelConfig
from main.network.model import PolicyNetwork
from main.play.sampling import _observe
from main.steam import live_frame
from main.tests.test_encoding import rule_program
from main.tests.test_rules import frame
from main.tests.test_steam import offer


def battle(**card):
    raw = frame(dict(content_id="CARD.JUGGERNAUT", stats={"JuggernautPower": 8}, **card))
    raw["contract"] = {"game_assembly_sha256": mechanisms.catalog()["assemblies"][0]}
    raw["public"]["entities"] += [
        dict(entity_type="power", ref="buff", content_id="POWER.JUGGERNAUT_POWER", owner_ref="player", stacks=6),
        dict(entity_type="enemy", ref="foe", content_id="MONSTER.TOADPOLE"),
        dict(entity_type="power", ref="enemy-buff", content_id="POWER.JUGGERNAUT_POWER", owner_ref="foe", stacks=4),
    ]
    return raw


def labels(obs, ref, field="mechanism"):
    return {f.symbol.split("=", 1)[1] for f in obs.tokens[obs.refs[ref]] if f.name == field}


def test_reviewed_tags_and_bound_rules_reach_the_model_on_their_owners():
    raw = battle()
    vocab = Vocabulary.from_frames([], ModelConfig.tiny())
    obs = observation(raw, **vocab.reading)
    assert _observe(clean_frame(raw), **vocab.reading).digest == obs.digest
    assert labels(obs, "card:0") == {"operation.apply_power", "trigger.on_use_or_play"}
    assert labels(obs, "buff") == labels(obs, "enemy-buff") == {"operation.deal_damage", "trigger.block"}
    assert not labels(obs, "player")
    for ref, holder, amount in (("buff", "player", 6), ("enemy-buff", "foe", 4)):
        assert (obs.refs[ref], obs.refs[holder], "owner") in obs.edges
        rule, = [b for a, b, role in obs.edges if a == obs.refs[ref] and role == "uses_power_rule"]
        effect = obs.effects[rule]
        trigger, = [i for i, n in enumerate(effect.nodes) if any(f.symbol == "mechanism=trigger.block" for f in n)]
        damage, = [i for i, n in enumerate(effect.nodes) if any(f.symbol == "mechanism=operation.deal_damage" for f in n)]
        assert (damage, trigger, "effect_trigger") in effect.edges
        assert {"target_type=RandomEnemy", "timing=event", "mode=apply"} <= {f.symbol for f in effect.nodes[damage]}
        assert next(f.number[0] for f in obs.tokens[obs.refs[ref]] if f.name == "stacks") == amount
        assert any(a == damage and role == "binds_variable" and any(f.symbol == "amount_source=stacks"
                   for f in effect.nodes[b]) for a, b, role in effect.edges)
    apply, = [n for n in rule_program(obs, "card:0").nodes if any(f.symbol == "op=APPLY_POWER" for f in n)]
    assert {"mechanism=operation.apply_power", "mechanism=trigger.on_use_or_play",
            "content_id=POWER.JUGGERNAUT_POWER", "target_type=Self", "timing=resolution"} <= {f.symbol for f in apply}
    assert next(f.number[0] for f in apply if f.name == "amount") == 8

    packed = collate([obs], vocab)
    tag = vocab.encode("mechanism=operation.apply_power")
    row = obs.refs["card:0"]
    assert packed.tokens.numbers[row, packed.tokens.ids[row] == tag, 4].tolist() == [1]
    model = PolicyNetwork(ModelConfig.tiny())
    model.encode([obs], vocab)[0].actions.square().mean().backward()
    assert model.encoder.symbol.weight.grad[tag].abs().sum() > 0
    assert not [name for name in vocab.unregistered() if "mechanism" in name]


def test_attachment_and_unknown_mechanisms_preserve_attribution_and_masks():
    raw = battle(enchantment="ENCHANTMENT.ADROIT", enchantment_amount=3, affliction="AFFLICTION.HEXED")
    obs = observation(raw)
    assert "operation.gain_block" not in labels(obs, "card:0")
    assert "operation.gain_block" in labels(obs, "card:0", "enchantment.mechanism")
    assert "trigger.card_moved_or_created" in labels(obs, "card:0", "affliction.mechanism")
    card = raw["public"]["entities"][1]
    card["known_masks"] = {"enchantment": False, "stats": False}
    masked = observation(raw)
    assert not labels(masked, "card:0", "enchantment.mechanism")
    nodes = rule_program(masked, "card:0").nodes
    apply, = [n for n in nodes if any(f.symbol == "op=APPLY_POWER" for f in n)]
    assert next(f.number for f in apply if f.name == "amount")[1] == 0
    assert not any(f.symbol == "mechanism=operation.gain_block" for n in nodes for f in n)
    for flags in ({"known_masks": {"content_id": False}}, {"known": False},
                  {"content_id": "CARD.CLUMSY"}, {"content_id": "CARD.UNREVIEWED"}):
        copy = deepcopy(raw)
        copy["public"]["entities"][1].update(flags)
        assert not labels(observation(copy), "card:0")


def test_reviewed_operations_bind_only_their_own_public_arguments():
    raw = frame({"content_id": "CARD.BLOODLETTING", "stats": {"HpLoss": 3, "Energy": 2}})
    raw["contract"] = {"game_assembly_sha256": mechanisms.catalog()["assemblies"][0]}
    obs = observation(raw)
    assert {"operation.lose_hp", "operation.deal_damage", "operation.gain_energy"} <= labels(obs, "card:0")
    amounts = {}
    for node in rule_program(obs, "card:0").nodes:
        tag = next((f.symbol for f in node if f.name == "mechanism"), None)
        if tag:
            amounts[tag] = next(f.number for f in node if f.name == "amount")
    assert amounts == {"mechanism=operation.lose_hp": (3, 1, 1, 1),
                       "mechanism=operation.gain_energy": (2, 1, 1, 1)}


def test_positive_index_preserves_reviewed_empty_entries_and_unassigned_labels():
    data = mechanisms.catalog()
    assert len(data["models"]) == 1663 and len(data["definitions"]) == 64
    assert sum(map(len, data["models"].values())) == 4334
    assigned = set().union(*data["models"].values())
    assert data["definitions"].keys() - assigned == {"operation.lose_stars"}
    assert data["models"]["CARD.CLUMSY"] == []
    vocab = Vocabulary.from_frames([], ModelConfig.tiny())
    assert len({vocab.lookup["mechanism=" + code] for code in data["definitions"]}) == 64


def test_fool_shoot_arrow_and_reviewed_mechanisms_structured_encoding():
    from main.encoding import rules
    from main.env.protocol import ALPHA_GAME

    assert ALPHA_GAME in mechanisms.catalog()["assemblies"]
    shot = {"entity_type": "card", "content_id": "CARD.TRICK_SHOT", "stats": {"Damage": 10, "Cards": 1}}
    mechanisms.add_labels(shot)
    assert {"operation.shoot_arrow", "operation.deal_damage", "operation.draw_cards"} <= set(shot["mechanism"])
    prog = rules.program(shot, alpha=True)
    ops = {}
    for node in prog.nodes:
        op = next((f.symbol for f in node if f.name == "op"), None)
        if op:
            ops[op] = {f.symbol for f in node}
    assert "op=SHOOT_ARROW" in ops and "mechanism=operation.shoot_arrow" in ops["op=SHOOT_ARROW"]
    assert "op=DAMAGE" in ops and "conditional=True" in ops["op=DAMAGE"]
    assert "op=DRAW" in ops and "conditional=True" in ops["op=DRAW"]

    serrated = {"entity_type": "card", "content_id": "CARD.SERRATED_ARROWS", "stats": {"SerratedArrowsPower": 50}}
    prog_s = rules.program(serrated, alpha=True)
    apply_nodes = [n for n in prog_s.nodes if any(f.symbol == "op=APPLY_POWER" for f in n)]
    assert len(apply_nodes) == 1
    assert any(f.symbol == "content_id=POWER.SERRATED_ARROWS_POWER" for f in apply_nodes[0])


def test_build_and_checkpoint_choose_the_reviewed_catalog(tmp_path):
    raw = battle()
    tagged = observation(raw)
    for contract in ({}, {"game_assembly_sha256": "another-build"}):
        other = observation(dict(raw, contract=contract))
        assert not labels(other, "buff") and other.digest != tagged.digest
        assert not any(f.symbol == "op=APPLY_POWER" for n in rule_program(other, "card:0").nodes for f in n)

    config = ModelConfig.tiny()
    old = Vocabulary.from_state({"symbols": ["<pad>", "<unknown>"], "fields": [], "relations": [],
                                 "shared_effects": 2}, config).expanded(shared_effects=2)
    assert not labels(observation(raw, **old.reading), "buff")
    new = old.expanded()
    assert old.lookup.items() <= new.lookup.items() and old.fields.lookup.items() <= new.fields.lookup.items()
    path = tmp_path / "tagged"
    save_checkpoint(path, PolicyNetwork(config), new)
    _, restored, _ = load_model(path)
    assert restored.digest == new.digest != old.digest
    assert labels(observation(raw, **restored.reading), "buff") == labels(tagged, "buff")
    state = new.state()
    state["mechanism_catalog_sha256"] = "other-catalog"
    with pytest.raises(ValueError, match="mechanism catalog changed"):
        Vocabulary.from_state(state, config)


def test_steam_uses_the_game_assembly_reported_by_the_snapshot():
    message = offer("JUGGERNAUT", "ANGER")
    for game_hash in (None, *mechanisms.catalog()["assemblies"], "other"):
        message["state"]["game_assembly_sha256"] = game_hash
        decision, _ = live_frame(message)
        card = next(e for e in decision["public"]["entities"] if e.get("content_id") == "CARD.JUGGERNAUT")
        assert bool(labels(observation(decision), card["ref"])) == (game_hash in mechanisms.catalog()["assemblies"])
