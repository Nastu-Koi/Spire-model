"""Build training deck entities from versioned public card definitions and live instances."""
import gzip
import json
from . import _encode
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def catalog(game, adapter):
    root = Path(__file__).resolve().parents[1] / "versions"
    with gzip.open(root / f"{game}.{adapter}.public-cards.json.gz", "rt") as stream:
        data = json.load(stream)
    if data["game"] != game or data["adapter"] != adapter:
        raise ValueError("Public card catalog belongs to a different version")
    return data["cards"]


def describe(instance, faces):
    card_id = instance["id"]
    level = instance["level"]
    template = faces[card_id][int(level > 0)]
    face = dict(template)
    face["semantic_program"] = template["semantic_program"].copy()
    face["card_family"] = template["card_family"].copy()
    face["melodies"] = template["melodies"].copy()
    face["upgrade_level"] = level
    face["cost"] += instance["cost_delta"] or 0
    face["keywords"] = instance["keywords"]
    face["stats"] = dict(face["stats"])
    for field, change in (("Damage", "damage_delta"), ("Block", "block_delta")):
        if field in face["stats"] and instance[change] is not None:
            face["stats"][field] += instance[change]
    if instance.get("remaining_combats") is not None:
        face["stats"]["Combats"] = instance["remaining_combats"]
    enchants = instance["enchantments"]
    if len(enchants) > 1:
        raise ValueError(f"Cannot encode multiple native enchantments on {card_id}")
    if enchants:
        face["enchantment"], face["enchantment_amount"] = enchants[0]
        face["enchantment_status"] = "Normal"
    if instance["affliction"] is not None:
        face["affliction"], face["affliction_amount"] = instance["affliction"]
    repeats = instance["base_replays"]
    if face.get("enchantment") in ("ENCHANTMENT.GLAM", "ENCHANTMENT.SPIRAL"):
        repeats += 1
    if repeats:
        face["replay_count"] = repeats
    if instance["mad_science"] is not None:
        face["card_type"], face["rider_effect"] = instance["mad_science"]
        face["target_type"] = "AnyEnemy" if face["card_type"] == "Attack" else "Self"
    return face


def build_pile(instances, faces, zone, offset=0):
    ordered = zone in ("hand", "play")
    described = []
    for position, instance in enumerate(instances):
        face = describe(instance, faces)
        if "live" in instance:
            live = instance["live"]
            face["cost"] = live["cost"]
            face["retain"] = live["retain"]
            face["exhaust_on_next_play"] = live["exhaust_on_next_play"]
            if live["ethereal"] and "Ethereal" not in face["keywords"]:
                face["keywords"] = sorted([*face["keywords"], "Ethereal"])
            if live["star_free"] and face["star_cost"] >= 0:
                face["star_cost"] = 0
            if live["extra_damage"]:
                face["stats"]["Damage"] += live["extra_damage"]
            if live["seeking_edge"]:
                face["target_type"] = "AllEnemies"
            if live["generated"] and face.get("growth_scope") == "run":
                face["growth_scope"] = "combat"
            if live["enchantment_used"] and face["enchantment"]:
                face["enchantment_status"] = "Disabled"
            if live["replays"]:
                face["replay_count"] = live["replays"]
            else:
                face.pop("replay_count", None)
            if live["sly_keyword"] and "Sly" not in face["keywords"]:
                face["keywords"] = sorted([*face["keywords"], "Sly"])
            show_block = (zone == "hand" or live.get("automatic_pile_preview")
                          or zone in ("draw_pile", "discard_pile") and face["content_id"] == "CARD.I_AM_INVINCIBLE")
            if show_block and ("Block" in face["stats"] or "CalculatedBlock" in face["stats"] or face["content_id"] == "CARD.ENTRENCH"):
                if face["content_id"] != "CARD.MAD_SCIENCE" or face["card_type"] == "Skill":
                    face["displayed_block"] = live["displayed_block"]
            if (show_block or zone == "play") and live["enchantment_block"] is not None:
                face["enchantment_block"] = live["enchantment_block"]
            if live["modifiers"]:
                face["modifiers"] = [dict(scope=scope,amount=amount,mode=mode,valid_until=expiry,
                                          reduce_only=reduce,step_index=i)
                                     for i,(scope,amount,mode,expiry,reduce) in enumerate(live["modifiers"])]
            if live["instance_plays"] is not None:
                this_turn, prior = live["instance_plays"]
                face["instance_plays_this_turn"] = this_turn
                if face["content_id"] != "CARD.FETCH":
                    face["instance_plays_last_player_turn"] = prior
            if zone == "play":
                if live["remaining_replays"] is not None:
                    face["remaining_replays"] = live["remaining_replays"]
                face["resolving_post_play"] = False
        sort_key = None if ordered else _encode(face)
        described.append((sort_key, position, face))
    if not ordered:
        described.sort(key=lambda item: item[0])
    refs = [None] * len(instances)
    entities = []
    for index, (_, position, face) in enumerate(described):
        reference = f"card:{offset + index}"
        refs[position] = reference
        row = dict(face, ref=reference, zone=zone, owner_ref="player")
        # The native host assigns unordered references before it appends attack previews.
        if "pile_attack_previews" in instances[position].get("live", {}):
            row["public_previews"] = instances[position]["live"]["pile_attack_previews"]
        if ordered:
            row["position"] = position
        entities.append(row)
    entities.append(dict(entity_type="pile_summary",zone=zone,count=len(refs),complete=True,order_known=ordered))
    return entities, refs


def deck(instances, game, adapter):
    entities, refs = build_pile(instances, catalog(game, adapter), "deck")
    return {"entities":entities, "deck_refs":refs}


def combat_piles(piles, offset, game, adapter, hand_bindings=()):
    faces = catalog(game, adapter)
    entities = []
    references = {}
    for zone in ("hand", "draw_pile", "discard_pile", "exhaust_pile", "play"):
        if zone not in piles:
            continue
        instances = piles[zone]
        rows, refs = build_pile(instances, faces, zone, offset)
        if zone == "hand":
            for row, binding in zip(rows, hand_bindings):
                if "public_previews" in binding:
                    row["public_previews"] = binding["public_previews"]
        entities.extend(rows)
        references.update((card["uid"], ref) for card, ref in zip(instances, refs))
        offset += len(refs)
    relations = [dict(source=references[uid], target=target, role="target") for uid, target in piles.get("targets", ())]
    return {"entities":entities, "uid_refs":references, "relations":relations}
