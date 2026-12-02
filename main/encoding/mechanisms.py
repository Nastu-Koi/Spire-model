"""Reviewed positive mechanism labels and source-backed bindings for the pinned game."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

CATALOG = Path(__file__).with_name("reviewed_mechanisms.json")
FIELDS = {"mechanism", "enchantment.mechanism", "affliction.mechanism"}
# These entities name their own model or an item actually offered to the player.
MODELS = {"card", "enemy", "monster", "summon", "event", "potion", "power", "relic",
          "orb", "enchantment", "affliction", "shop_item", "reward"}
APPLY_TAG = "operation.apply_power"
PLAY_TAG = "trigger.on_use_or_play"


@lru_cache(maxsize=1)
def _read():
    raw = CATALOG.read_bytes()
    data = json.loads(raw)
    if data["version"] != 1:
        raise ValueError("Unknown reviewed mechanism catalog version")
    return data, hashlib.sha256(raw).hexdigest()


def catalog():
    return _read()[0]


def digest():
    return _read()[1]


def symbols():
    data = catalog()
    return ({"mechanism=" + code for code in data["definitions"]}
            | {"content_id=" + app["power"] for app in data["applications"].values()}
            | {"op=APPLY_POWER", "target_type=Self"})


def visible_id(entity, field="content_id"):
    value = entity.get(field)
    if type(value) is not str:
        return None
    if (
        entity.get("known") is False
        or entity.get("revealed") is False
        or entity.get("applicable") is False
    ):
        return None
    km = entity.get("known_masks")
    if km and km.get(field) is False:
        return None
    am = entity.get("applicable_masks")
    if am and am.get(field) is False:
        return None
    return value


def add_labels(entity):
    kind = entity.get("entity_type")
    if kind == "entity_component":
        kind = entity.get("component_type")
    if kind not in MODELS:
        return
    models = catalog()["models"]
    for key in (("content_id", "enchantment", "affliction") if kind == "card" else ("content_id",)):
        tags = models.get(visible_id(entity, key))
        if tags:
            field = "mechanism" if key == "content_id" else key + ".mechanism"
            entity[field] = tags


def apply_power_node(content, values):
    binding = catalog()["applications"].get(content)
    if binding is None:
        return None
    if "variable" in binding:
        amount = values.get(binding["variable"].lower())
        if type(amount) not in (int, float):
            amount = None
        elif binding.get("integer"):
            amount = int(amount)
    else:
        amount = binding["amount"]
    return {"op": "APPLY_POWER", "mode": "apply", "timing": "resolution", "target_type": "Self",
            "content_id": binding["power"], "amount": amount, "mechanism": [APPLY_TAG, PLAY_TAG]}


def clause_label(node, accepted):
    """Bind a reviewed label only where a parsed clause itself identifies that role."""
    op, mode = node["op"], node["mode"]
    if mode == "apply":
        tag = {"DRAW": "operation.draw_cards", "BLOCK": "operation.gain_block",
               "DAMAGE": "operation.deal_damage", "DISCARD": "operation.move_cards",
               "SHOOT_ARROW": "operation.shoot_arrow",
               "DISLODGE_ARROW": "operation.dislodge_arrow"}.get(op, "operation." + op.lower())
    elif mode == "trigger":
        tag = {"DRAW": "trigger.card_drawn", "BLOCK": "trigger.block",
               "DAMAGE": "trigger.hp_or_damage", "DISCARD": "trigger.card_moved_or_created",
               "SHOOT_ARROW": "trigger.shoot_arrow",
               "DISLODGE_ARROW": "trigger.dislodge_arrow"}.get(op)
    elif mode == "prohibit" and op == "DRAW":
        tag = "operation.prevent_draw"
    elif mode == "prohibit" and op == "DISCARD" and node.get("quantity") == "hand" and node.get("timing") == "turn_end":
        tag = "operation.retain_hand"
    else:
        return
    if tag in accepted:
        node["mechanism"] = tag


def card_family_matches(entities):
    """Public eligibility of cards for a visible relic, ability or offer."""
    rules = {"RELIC.STRIKE_DUMMY": ("Strike",), "POWER.FASTEN_POWER": ("Defend",),
             "CARD.FASTEN": ("Defend",), "RELIC.GHOST_SEED": ("Strike", "Defend")}
    sources = [(i, content) for i, e in enumerate(entities)
               if (content := visible_id(e)) in rules and e.get("entity_type") in MODELS]
    if not sources:
        return
    for j, card in enumerate(entities):
        if card.get("entity_type") != "card" or not card.get("card_family") or not visible_id(card):
            continue
        for i, content in sources:
            if content == "RELIC.GHOST_SEED" and card.get("rarity") != "Basic":
                continue
            if any(tag in card["card_family"] for tag in rules[content]):
                yield i, j
