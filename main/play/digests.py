"""What the advantages of a round need of each decision, taken as a segment is handed over
(`main/learn/segments.py`).

A wave's digest (`FILE`, beside its shards) holds a line for each segment the wave
wrote: its run id, group, character, outcome and ascension, and for each of its
policy macro-actions what the advantages compare (`FIELDS`): the macro-action's place in
the segment, its frame as the segments compare it, the candidates chosen, where the
player stands and what they have, whether it was in a fight, and the frame's phase. The
sampling process takes it from the frames it decodes to write the segment's shard line
anyway (`rollout.packed_line`); the advantages read it instead of decoding every frame of
the round a second time.
"""

import gzip
import json
import orjson

from main.env.protocol import fingerprint

FILE = "decisions.jsonl.gz"
GAE_FILE = "gae-scalars.jsonl.gz"
# The trailing sampled_value is present only for valued outside decisions.
FIELDS = ("index", "key", "action", "act", "floor", "hp", "max_hp", "gold", "deck", "relics", "potions",
          "fight", "phase", "sampled_value")
STATE = ("hp", "max_hp", "gold", "deck", "relics", "potions")
# What the state counts, by entity type: the cards count only in the deck.
STATE_COUNTS = {"card": "deck", "relic": "relics", "potion": "potions"}


def frame_key(frame):
    """What makes two frames the same decision: the public state and the candidates."""
    return fingerprint({"public": frame["public"], "legal": frame["legal"]})


def where(frame):
    """The player's act, floor and the state summary of a frame."""
    player, counts = None, dict.fromkeys(STATE_COUNTS.values(), 0)
    # One pass over the entities: a frame holds a hundred or so, and a round a million frames.
    for entity in frame["public"]["entities"]:
        kind = entity.get("entity_type")
        if kind in STATE_COUNTS:
            if kind != "card" or entity.get("zone") == "deck":
                counts[STATE_COUNTS[kind]] += 1
        elif kind == "player" and player is None:
            player = entity
    if player is None or type(player.get("act")) is not int or type(player.get("floor")) is not int:
        raise ValueError("A decision frame needs a player entity with an act and a floor")
    state = {key: player.get(key) for key in ("hp", "max_hp", "gold")}
    state.update(counts)
    return player["act"], player["floor"], state


def decision(index, macro, frame):
    """The digest of a policy macro-action (`FIELDS`), the `index`-th of its segment,
    `frame` its first step's frame."""
    act, floor, state = where(frame)
    steps = macro["steps"]
    row = [index, frame_key(frame), [step["candidate_ref"] for step in steps], act, floor,
           *(state[key] for key in STATE), macro.get("fight") is not None, frame["public"].get("phase")]
    if "sampled_value" in macro:
        row.append(macro["sampled_value"])
    return row


def frameless(run):
    """How many of a run's macro-actions kept no frames: the fights of a segment played
    with greedy fights (`RolloutRunner.greedy_fights`), which have no line of their own
    and no advantage."""
    return sum("steps" not in macro for macro in run["macros"])


def step_info(macro, first_frame):
    """(player_round, potions_drunk) of a macro-action whose first step's unpacked frame is `first_frame`."""
    from main.play.fights import potion_of
    from main.play.rollout import _unpack

    shown = None
    for entity in first_frame["public"]["entities"]:
        if entity.get("entity_type") == "player":
            found = entity.get("round")
            shown = found if type(found) is int else None
            break
    drunk = []
    for index, step in enumerate(macro["steps"]):
        if index == 0:
            frame = first_frame
        elif isinstance(step["frame"], (bytes, bytearray)):
            frame = _unpack(step["frame"])
        else:
            frame = step["frame"]
        chosen = next((c for c in frame["legal"]["candidates"] if c["candidate_ref"] == step["candidate_ref"]), None)
        if chosen is not None and chosen.get("verb") == "USE_POTION":
            drunk.append(potion_of(frame, chosen))
    return shown, drunk


def line(run, decisions, *, steps=None):
    """A segment's line of its wave's digest, as a gzip member: the members of a wave's
    segments, written one after another, read back as one gzip file. `frameless` counts
    the macro-actions it has no line for (`frameless`)."""
    payload = dict(run_id=run["run_id"], group=run["group"], character=run["character"],
                   outcome=run["outcome"], ascension=run.get("ascension"), decisions=decisions,
                   frameless=frameless(run))
    if steps is not None:
        payload["steps"] = steps
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return gzip.compress((text + "\n").encode("utf-8"), compresslevel=6, mtime=0)


def entries(path):
    """The lines of a wave's digest, one at a time. A segment written twice (a wave gone
    on with after it was cut off) has two lines: the later is the one that stands."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def gae_line(run):
    """Compact scalar summary of a sampled run for GAE pricing, avoiding full-frame decoding."""
    if run.get("value_boundaries") is None or "reward_version" not in run:
        return None
    raw_macros = run.get("macros", ())
    if not all("act" in m and "reward" in m and "sampled_value" in m for m in raw_macros):
        return None
    macros = [
        dict(
            act=m["act"],
            phase=m.get("phase"),
            fight=m.get("fight"),
            reward=m["reward"],
            sampled_value=m["sampled_value"],
        )
        for m in raw_macros
    ]
    fights = sorted({m["fight"] for m in macros if m["fight"] is not None})
    boundaries = {str(f): run["value_boundaries"][str(f)] for f in fights if str(f) in run["value_boundaries"]}
    payload = dict(
        run_id=run["run_id"],
        character=run.get("character"),
        reward_version=run.get("reward_version"),
        value_target_version=run.get("value_target_version"),
        outcome=run.get("outcome"),
        victory=run.get("victory"),
        bootstrap_frame=run.get("bootstrap_frame"),
        macros=macros,
        value_boundaries=boundaries,
    )
    raw = orjson.dumps(payload) + b"\n"
    return gzip.compress(raw, compresslevel=1, mtime=0)


def gae_entries(path):
    """Read compact GAE scalar summaries written alongside a wave's shards."""
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if line:
                yield orjson.loads(line)
