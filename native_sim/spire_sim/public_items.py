"""Native public inventory entities with versioned item data and live campaign counters."""
import gzip
import json
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=4)
def catalog(game, adapter):
    root = Path(__file__).resolve().parents[1] / "versions"
    with gzip.open(root/f"{game}.{adapter}.public-items.json.gz", "rt") as stream:
        data = json.load(stream)
    if data["game"] != game or data["adapter"] != adapter:
        raise ValueError("Public item catalog belongs to a different version")
    return data["items"]

def opaque(content_id):
    return dict(kind="effect",op="OPAQUE_RULE",content_id=content_id,coverage="opaque")

def potions(slots, faces):
    rows=[]
    for slot, item in slots:
        face=faces[item]
        rows.append(dict(ref=f"potion:{slot}",entity_type="potion",slot=slot,content_id=item,
            owner_ref="player",target_type=face["target_type"],stats=face["stats"].copy(),
            effect_coverage="opaque",semantic_program=opaque(item)))
    return rows

# These counters are defined modulo their activation threshold in native DisplayAmount.
PERIOD = dict(BOOK_OF_FIVE_RINGS=5,FAKE_HAPPY_FLOWER=5,HAPPY_FLOWER=3,KUNAI=3,KUSARIGAMA=3,
    IRON_CLUB=4, TUNING_FORK=10, PENDULUM=3, LASTING_CANDY=2,LETTER_OPENER=3,NUNCHAKU=10,ORNAMENTAL_FAN=3,PEN_NIB=10,
    POLLINOUS_CORE=4,SHURIKEN=3)
COMBAT_COUNTER = {"KUNAI","KUSARIGAMA","LETTER_OPENER","ORNAMENTAL_FAN","POCKETWATCH","SHURIKEN"}

def relics(facts, faces):
    rows=[]
    round_number=facts["round"]
    for instance in facts["relics"]:
        item=instance["id"]
        name=item.partition(".")[2]
        face=faces[item]
        visible=face["counter_visible"] or (name in COMBAT_COUNTER and round_number is not None)
        raw=instance["counter"]
        count=raw if name not in PERIOD else raw % PERIOD[name]
        if name == "PAELS_WING":
            count = instance["run_counter"] % face["stats"]["Sacrifices"]
        if name == "SWORD_OF_STONE":
            count = face["stats"]["Elites"] - raw
        if name == "FISHING_ROD":
            count=raw % face["stats"]["Combats"]
        if name == "POCKETWATCH":
            count=raw & 255
        status=face["relic_status"]
        if name in ("LIZARD_TAIL","LAVA_ROCK","SILKEN_TRESS") and raw>0 and not (name=="LAVA_ROCK" and facts.get("reloaded_lava_rock")):
            status="Disabled"
        elif name in ("VENERABLE_TEA_SET","FAKE_VENERABLE_TEA_SET") and raw:
            status="Active"
        elif name == "PAELS_LEGION" and round_number is not None:
            visible = raw > 0
            if not visible and facts["side_started"]:
                status = "Active"
        elif name in ("EMBER_TEA", "TEA_OF_DISCOURTESY") and raw <= 0:
            status = "Disabled"
        elif name == "PAELS_FLESH" and round_number is not None:
            active = bool((instance.get("flashes") or (0, 0))[0])
            status = "Active" if active else "Normal"
            visible = not active
            count = facts["turn"]
        elif name == "STONE_CALENDAR" and round_number is not None:
            count = facts["turn"]
            visible = count < face["stats"]["DamageTurn"]
            if count == face["stats"]["DamageTurn"] and facts["side_started"]:
                status = "Active"
        elif name == "RED_SKULL" and round_number is not None and raw:
            status = "Active"
        elif name == "UNSETTLING_LAMP" and round_number is not None and raw != 2:
            status = "Active"
        elif name == "POLLINOUS_CORE" and facts.get("reloaded_pollinous") and count == PERIOD[name]-1:
            status="Active"
        elif name == "JOSS_PAPER" and raw == face["stats"]["ExhaustAmount"] - 1:
            status = "Active"
        elif name in PERIOD and name not in ("LASTING_CANDY", "BOOK_OF_FIVE_RINGS") and count==PERIOD[name]-1 and visible and (round_number is not None or name in ("NUNCHAKU","PEN_NIB","IRON_CLUB","TUNING_FORK")):
            status="Active"
        elif name=="POCKETWATCH" and visible:
            # Before the side-turn start notification, the face still shows the
            # previous turn's status. A turn-one Toolbox choice precedes that notification.
            before_side = not facts["side_started"] and count == 0
            shown = raw >> 8 if before_side else count
            if (not before_side or round_number > 1) and shown <= face["stats"]["CardThreshold"]:
                status="Active"
        elif name=="VAMBRACE" and round_number is not None and (instance.get("flashes") or (0,0))[0]==0:
            status="Active"
        elif name=="RAINBOW_RING" and raw & 8:
            status="Active"
        elif name == "MEAT_ON_THE_BONE" and raw:
            status = "Active"
        elif name=="RIPPLE_BASIN" and facts["ripple_basin_active"]:
            status="Active"
        elif name=="ART_OF_WAR" and round_number is not None and raw==0:
            status="Active"
        elif name=="PANTOGRAPH" and facts["next_is_first_boss"]:
            status="Active"
        elif name=="REGAL_PILLOW" and facts["room"]=="RestSite" and not facts["rested"]:
            status="Active"
        row=dict(entity_type="relic",content_id=item,owner_ref="player",stats=face["stats"].copy(),
                 effect_coverage="opaque",semantic_program=opaque(item),relic_status=status,counter_visible=visible)
        if name == "WINGED_BOOTS":
            count = max(0, face["stats"]["Rooms"] - instance["run_counter"])
            visible = count > 0
            row["counter_visible"] = visible
            row["stats"] = {**row["stats"], "Rooms": count}
            if not visible:
                row["relic_status"] = "Disabled"
        if name in ("EMBER_TEA", "TEA_OF_DISCOURTESY"):
            row["stats"] = {**row["stats"], "Combats": raw}
        if visible:
            row["counter"]=count
        if round_number is not None:
            row["flashes_this_combat"], row["flashes_this_round"] = instance.get("flashes") or (0, 0)
            if name=="PANTOGRAPH" and facts["room"]=="Boss":
                row.update(flashes_this_combat=1,flashes_this_round=int(round_number==1))
            if name=="DEMON_TONGUE":
                row["remaining"]=int(facts["hp_lost_this_turn"]==0)
            elif name=="BEATING_REMNANT":
                row["remaining"]=max(0,face["stats"]["MaxHpLoss"]-facts["hp_lost_this_turn"])
            if name=="RAINBOW_RING":
                row.update(needs_attack=not bool(raw & 1),needs_skill=not bool(raw & 2),needs_power=not bool(raw & 4))
        rows.append(row)
    return rows

def owned(facts, game, adapter):
    faces=catalog(game, adapter)
    return relics(facts,faces)+potions(facts["potions"],faces)

def offered(frame):
    """Additional item rows emitted while AlphaHost iterates the legal choice sequence."""
    rows=[]
    rewards={group["index"]:group["content"] for group in (frame.get("rewards") or [])}
    options=frame.get("ancient_offers")
    if frame.get("neow") is not None:
        options=["RELIC."+entry for entry in frame["neow"]]
    elif frame.get("event")=="HungryForMushrooms":
        options=["RELIC.BIG_MUSHROOM","RELIC.FRAGRANT_MUSHROOM"]
    for index, action in enumerate(frame["legal"]):
        if not isinstance(action,dict):
            continue
        if "event" in action and options is not None:
            choice=action["event"]
            if choice < len(options):
                rows.append(dict(entity_type="relic",owner_ref=f"option:{index}",zone="reward",content_id=options[choice]))
        elif "chest_relic" in action:
            slot=action["chest_relic"]
            item=rewards.get(slot,{}).get("relic")
            if item:
                rows.append(dict(entity_type="relic",ref=f"treasure:{index}",content_id=item,semantic_program=opaque(item),zone="treasure"))
        elif "reward" in action and "card" not in action:
            group=action["reward"]
            contents=rewards.get(group,{})
            item=contents.get("relic") or contents.get("potion")
            if item:
                rows.append(dict(entity_type="reward",ref=f"reward:{group}",content_id=item,semantic_program=opaque(item)))
        elif "buy_relic" in action or "buy_potion" in action:
            item=action["item"]
            rows.append(dict(entity_type="shop_item",ref=f"shop:{index}",content_id=item,semantic_program=opaque(item),price=action["price"]))
    return rows
