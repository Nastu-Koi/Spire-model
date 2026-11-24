"""The segments of a round's waves and what they came to.

A segment is a whole run of an outside round (its return ±1 by its outcome, `RETURNS`) or a
fight group's segment (its return its fight's cost, `main/learn/fight_groups.py`). The
segments of a group are laid along a tree (`tree`): a node is a frame every segment that
reached it saw alike (same public state and candidates), and the node branches by the action
chosen there; a node reached by at least two segments has their mean return as its value.

A segment is read with what pricing its decisions needs and nothing else of its frames
(`read_waves`): from its wave's digest (`play.digests`), or from the shards.
"""

import gc
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

from main.data.shards import RunShards
from main.env.control import policy_macros
from main.play import digests

RETURNS = {"win": 1.0, "loss": -1.0}


@dataclass(slots=True)
class Decision:
    index: int  # the macro-action's place in its segment
    key: str  # the frame as the segments compare it
    action: tuple  # what was chosen, a candidate per step
    fight: bool = False  # made inside a fight
    phase: str | None = None  # the frame's phase
    # (act, floor, hp, max_hp, gold, relics) as the digest has them.
    state: tuple | None = None
    sampled_value: float | None = None


@dataclass(slots=True)
class Segment:
    run_id: str
    group: str
    character: str
    outcome: str
    decisions: list
    ascension: int | None = None
    # Its macro-actions kept without frames, which have no decision here: the fights of a
    # segment played with greedy fights (`RolloutRunner.greedy_fights`, `digests.frameless`).
    frameless: int = 0


def _shard_segments(task):
    """The segments of one shard (`task` is the shard's part of the wave's data and
    its name), with what the advantages need of each decision and nothing else of
    its frames, as a digest has it (`play.digests`): a run at a time, so that a
    reader holds one decoded run."""
    shards, name = task
    found = []
    for run in shards.runs([name]):
        place = {id(macro): index for index, macro in enumerate(run["macros"])}
        found.append(_digested(dict(run, decisions=[
            digests.decision(place[id(macro)], macro, macro["steps"][0]["frame"]) for macro in policy_macros(run)],
            frameless=digests.frameless(run))))
    return found


def _digested(entry):
    """A segment as its wave's digest has it (`play.digests`)."""
    decisions = []
    count = len(digests.STATE)
    for index, key, action, act, floor, *rest in entry["decisions"]:
        state = rest[:count]
        fight, phase, *baseline = rest[count:]
        values = dict(zip(digests.STATE, state))
        decisions.append(Decision(index, key, tuple(action), bool(fight), phase,
                                  (act, floor, values["hp"], values["max_hp"], values["gold"], values["relics"]),
                                  baseline[0] if baseline else None))
    return Segment(entry["run_id"], entry["group"], entry["character"], entry["outcome"], decisions,
                   entry.get("ascension"), entry.get("frameless", 0))


def read_waves(directory, waves, processes=None):
    """{wave: its segments, in the order of its shards} of a round's `waves`. A wave
    whose digest (`play.digests`) holds every segment of its index is read from it.
    The others are read from their shards, which is decoding every frame they hold:
    their shards are read `processes` abreast (half the machine's CPUs by default: its
    cores, beyond which the decoding gains little and every worker holds a decoded
    run), each by a worker handed the index rows of its own shard alone."""
    tasks, found = [], {}
    for wave in waves:
        shards = RunShards(Path(directory) / wave)
        rows = sorted(shards.rows, key=lambda row: (row["shard"], row["line"]))
        path = Path(directory) / wave / digests.FILE
        # A line at a time, kept only as the segment it makes: the later line of a run stands.
        digested = {entry["run_id"]: _digested(entry) for entry in digests.entries(path)} if path.is_file() else {}
        if all(row["run_id"] in digested for row in rows):
            found[wave] = [digested[row["run_id"]] for row in rows]
            continue
        found[wave] = []
        by_shard = defaultdict(list)
        for row in rows:
            by_shard[row["shard"]].append(row)
        tasks += [(wave, RunShards(shards.directories, part), name) for name, part in sorted(by_shard.items())]
    if processes is None:
        processes = max(1, (os.cpu_count() or 1) // 2)
    if min(processes, len(tasks)) <= 1:
        for wave, shards, name in tasks:
            found[wave] += _shard_segments((shards, name))
        return found
    # A collection in a worker would write to every object it inherits from the
    # driver and so copy it: what exists now is set aside first.
    thawed = not gc.get_freeze_count()
    gc.collect()
    gc.freeze()
    try:
        with ProcessPoolExecutor(min(processes, len(tasks)), mp_context=get_context("fork")) as pool:
            read = pool.map(_shard_segments, [(shards, name) for _, shards, name in tasks])
            for (wave, _, _), segments in zip(tasks, read):
                found[wave] += segments
    finally:
        if thawed:
            gc.unfreeze()
    return found


def tree(members, table, *, score=None):
    """The advantages on the shared prefix of one group: {(segment id, macro index):
    (node value, advantage)} and the counts of the tree's nodes. A node's value is the
    mean return of the segments that reached it; a decision's advantage there is the
    mean return of the segments that took its action less the node's value."""
    found, counts = {}, Counter()

    def visit(reached, depth):
        alive = [s for s in reached if depth < len(s.decisions)]
        if len(alive) < 2:
            return
        by_frame = defaultdict(list)
        for segment in alive:
            by_frame[segment.decisions[depth].key].append(segment)
        for same in by_frame.values():
            if len(same) < 2:
                continue
            scores = score([s.run_id for s in same], table) if score else table
            value = sum(scores[s.run_id] for s in same) / len(same)
            by_action = defaultdict(list)
            for segment in same:
                by_action[segment.decisions[depth].action].append(segment)
            counts["nodes"] += 1
            counts["decisions"] += len(same)
            if len(by_action) > 1:
                counts["branching_nodes"] += 1
                counts["branching_decisions"] += len(same)
            for chosen in by_action.values():
                quality = sum(scores[s.run_id] for s in chosen) / len(chosen)
                for segment in chosen:
                    advantage = quality - value if len(by_action) > 1 else 0.0
                    found[segment.run_id, segment.decisions[depth].index] = (value, advantage)
                visit(chosen, depth + 1)

    visit(members, 0)
    return found, counts
