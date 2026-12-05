"""Verify native checkpoints against an independently reconstructed campaign."""
from . import CampaignEngine
from .protocol import GAME

PLAYER_RESOURCES = ("current_hp", "max_hp", "gold", "max_energy", "max_potion_slot_count",
                    "base_orb_slot_count", "potions", "deck", "relics")


def _reference(point):
    return f"map:{point['col']}:{point['row']}"


def _matches(engine, save, frame):
    meta = save["spire_alpha"]
    if (frame["phase"], frame["act"], frame["floor"]) != ("map", save["current_act_index"] + 1, meta["floor"]):
        return "act, floor or phase"
    owner, = save["players"]
    if engine.request("persistent_player") != {key:owner[key] for key in PLAYER_RESOURCES if key in owner}:
        return "persistent player resources"
    if engine.request("audit_rng") != {"run":save["rng"]["rngs"], "player":owner["rng"]["rngs"]}:
        return "random stream words or counters"
    raw = save["acts"][save["current_act_index"]]["saved_map"]
    points = [*raw["points"], *(raw[k] for k in ("start","boss","second_boss") if raw.get(k))]
    nodes = {_reference(n["coord"]):n["type"].replace("_","").lower() for n in points}
    edges = {(_reference(n["coord"]),_reference(c)) for n in points for c in n.get("children", ())}
    m = engine.request("public_map")
    if nodes != {n["ref"]:n["content_id"].replace("_","").lower() for n in m["entities"]}:
        return "map nodes"
    if engine.request("map_checkpoint")["spire_public_history"] != save.get("spire_public_history"):
        return "observed public history"
    if edges != {(e["source"],e["target"]) for e in m["relations"]}:
        return "map edges"
    if {_reference(c) for c in save["visited_map_coords"]} != {n["ref"] for n in m["entities"] if n["visited"]}:
        return "visited map coordinates"
    return None


def _opening(engine, save, frame):
    # The opening history identifies Neow's chosen option. Some rewards require
    # extra card selections. Stop the moment the original first map is reached.
    choices = save["map_point_history"][0][0]["player_stats"][0].get("ancient_choice", ())
    choice = next((row["TextKey"] for row in choices if row["was_chosen"]), None)
    if not choice or choice not in (frame.get("neow") or []):
        raise ValueError("Native opening history does not identify the chosen ancient option")
    index = frame["neow"].index(choice)
    frame = engine.request("step", index=index)
    def search(frame, depth, ancestors):
        if frame["phase"]=="map":
            return engine.request("save") if _matches(engine, save, frame) is None else None
        state = (repr(frame), repr(engine.request("action_inputs").get("selection")))
        if frame["phase"] not in ("card_select","rewards","card_reward") or state in ancestors:
            return None
        ancestors = ancestors | {state}
        engine.request("checkpoint",slot=depth)
        try:
            for i in range(len(frame["legal"])):
                child = engine.request("step",index=i)
                result = search(child,depth+1,ancestors)
                if result is not None:
                    return result
                engine.request("restore_checkpoint",slot=depth)
            return None
        finally:
            engine.request("release_checkpoint",slot=depth)
    result = search(frame,0,set())
    if result is None:
        raise ValueError("Native opening could not be reconstructed from its ancient choice and player resources")
    return result


def import_native_checkpoint(backend, save, actions=None, *, reseeds=()):
    """Create a portable checkpoint after checking the original map, player and all 16 random streams."""
    meta = save["spire_alpha"]
    ascension = save.get("ascension", 10)
    if meta["game"]!=GAME or meta["version"]!=1 or not (isinstance(ascension, int) and 0 <= ascension <= 10) or len(save["players"])!=1:
        raise ValueError("Expected a compatible single-player native checkpoint")
    if "spire_public_history" not in save:
        raise ValueError("Native checkpoint is missing the public history required for an equivalent training observation")
    with CampaignEngine(backend.process.args[0]) as engine:
        owner, = save["players"]
        frame = engine.request("reset",game=GAME,ascension=ascension,character=owner["character_id"],seed=save["rng"]["seed"])
        if actions is None:
            if save["current_act_index"]!=0 or meta["floor"]!=1 or reseeds:
                raise ValueError("After the opening, a native checkpoint needs its action prefix and any reseeds")
            raw = _opening(engine,save,frame)
        else:
            raw = engine.request("save")
            raw.update(actions=list(actions),reseeds=list(reseeds))
            frame = engine.request("restore",save=raw)
            mismatch = _matches(engine,save,frame)
            if mismatch:
                raise ValueError(f"Native checkpoint does not match the action prefix at {mismatch}")
        return {**save,"spire_standalone":raw}
