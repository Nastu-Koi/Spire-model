"""Advantages of fight groups (`main/play/fight_groups.py`), from the groups themselves.

A fight segment's return R is its fight's, counted from the fight's record
(`main/play/fights.py`) at the prices the caller gives (`costs.fight_return`): the
returns are not written anywhere, so that other prices (a fitted table) price the same
segments again without playing them again. A group's segments start from one entry
save, so their mean is the baseline each is measured against, and the shared
prefix is refined by a tree:

- On the shared prefix. The segments are laid along a tree (`segments.tree`): at a
  node reached by at least two segments, a decision's advantage is the mean return of
  the segments that chose its action minus the mean return of all that reached the
  node. Played from the same save with the same actions a fight comes out the same,
  so the segments share every frame up to their first different action.
- After the segments part, a decision's advantage is its segment's return minus the
  group's mean: no regression on the state, which within one fight hardly differs.
  With `reward_to_go` (ticket 56) it is instead what the fight cost from that decision
  on (`costs_to_go`: the HP lost after it, the potions drunk at it and after, the death)
  against the same of the group's other segments still fighting in its round, from
  their first decision of that round, each counted once and its own left out: a
  decision of the eighth round no longer answers for the HP lost in the first seven.
  No other segment in the round, nothing to compare: its advantage is 0. The shared
  prefix keeps its tree: the segments of a node have paid the same up to it, so its
  comparison is already one of the costs after it. The rounds and the potions drunk
  are read from the wave's shards (`wave_steps`), the HP from the decisions' digest.

A group whose segments all came to the same return (a uniform group) has nothing to
compare: its advantages are 0. With `drop_uniform` its segments are left out: their decisions
get no advantage and enter no update.

Written beside the wave's shards in the advantage file an outside round's are
(`main/learn/advantage.py`, the same format, so that an update reads it alike), with what they
were computed from and the diagnostics of the groups (`diagnostics`): by kind of fight, how
many groups were uniform, how many split on dying and in how many every segment died, and
within the groups where some segments used a potion and others did not, how the users fared
against the others.
"""

import gc
import os
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np

from main.data.shards import RunShards
from main.learn import costs
from main.learn.advantage import write
from main.learn.segments import read_waves, tree
from main.play.fight_groups import WAVE, wave_summary
from main.play.fights import fight_rows, potion_of
from main.play.groups import groups_summary

KIND = "fight-groups"
class Fought(NamedTuple):
    """What the diagnostics take of a fight segment's record."""

    died: bool
    used: int  # the potions the policy used in the fight
    lost: int | None  # entry HP − exit HP, of a fight survived with a decision after it
    cost: float  # at the prices given


def fought(record, prices):
    died = bool(record["died"])
    lost = None if died or record.get("exit_hp") is None else record["entry_hp"] - record["exit_hp"]
    return Fought(died, len(record.get("potions_used") or ()), lost, costs.cost(record, prices).total)


def records_of(wave_segments, rows):
    """{segment id: its fight's record}: every segment of a fight group has the one
    record of the fight it played."""
    found = {}
    for row in rows:
        if row["run_id"] in found:
            raise ValueError(f"Fight segment {row['run_id']} has more than one fight record")
        found[row["run_id"]] = row
    missing = [segment.run_id for segment in wave_segments if segment.run_id not in found]
    if missing:
        raise ValueError(f"{len(missing)} fight segments have no fight record, {missing[0]} among them")
    return found


def describe(prices):
    """What the advantage header says of the prices: a `costs.Prices`' tables, what
    another price object says of itself (`describe()`), or its type's name."""
    if isinstance(prices, costs.Prices):
        return dict(tiers=list(prices.tiers), final=list(prices.final), free=sorted(prices.free))
    told = getattr(prices, "describe", None)
    return told() if callable(told) else type(prices).__name__


def share(values_by_group):
    """The between-group share of the returns' variance (one-way ANOVA, unbalanced),
    over the groups with at least two returns; and the mean return."""
    groups = [np.asarray(g, float) for g in values_by_group if len(g) >= 2]
    if len(groups) < 2:
        return None, None
    sizes = np.array([len(g) for g in groups])
    total, count = sizes.sum(), len(groups)
    grand = float(np.concatenate(groups).mean())
    within = sum(((g - g.mean()) ** 2).sum() for g in groups) / (total - count)
    between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (count - 1)
    n0 = (total - (sizes ** 2).sum() / total) / (count - 1)
    tau = max((between - within) / n0, 0.0)
    return (tau / (tau + within) if tau + within > 0 else 0.0), grand


def uniform(members, table):
    """Whether every segment of a group came to the same return."""
    return len({table[s.run_id] for s in members}) == 1


def within_variance(values_by_group):
    """The variance of the returns within groups, pooled over the groups with at least
    two (each group's squared deviations from its mean over its degrees of freedom)."""
    groups = [values for values in values_by_group if len(values) >= 2]
    freedom = sum(len(values) - 1 for values in groups)
    if not freedom:
        return None
    squares = 0.0
    for values in groups:
        mean = statistics.fmean(values)
        squares += sum((value - mean) ** 2 for value in values)
    return squares / freedom


def _mean(values, digits=5):
    return round(statistics.mean(values), digits) if values else None


def diagnostics(groups, facts, table):
    """Each kind of fight's groups (`groups` maps a group to its segments and their
    kind, `facts` a segment to what it came to): how many, of how many segments, how
    many were uniform, the mean return and its variance within groups; the mean
    within groups of the share of segments that died, how many groups split on it and
    in how many every segment died; how many groups used a potion somewhere, the potions per segment (the mean
    within groups); and of the groups where some segments used a potion and others
    did not, the mean within them of the users' death rate, HP lost (of the segments
    that survived with a decision after the fight, where both sides have one) and
    cost less the others'."""
    found = {}
    for kind in costs.KINDS:
        cells = [members for fight_kind, members in groups.values() if fight_kind == kind]
        death, death_varies, all_died, somewhere, potions = [], 0, 0, 0, []
        varies, d_death, d_lost, d_cost = 0, [], [], []
        for members in cells:
            those = [facts[s.run_id] for s in members]
            died = sum(f.died for f in those)
            death.append(died / len(those))
            death_varies += 0 < died < len(those)
            all_died += died == len(those)
            somewhere += any(f.used for f in those)
            potions.append(statistics.mean(f.used for f in those))
            users = [f for f in those if f.used]
            others = [f for f in those if not f.used]
            if users and others:
                varies += 1
                d_death.append(statistics.mean(f.died for f in users) - statistics.mean(f.died for f in others))
                d_cost.append(statistics.mean(f.cost for f in users) - statistics.mean(f.cost for f in others))
                lost_users = [f.lost for f in users if f.lost is not None]
                lost_others = [f.lost for f in others if f.lost is not None]
                if lost_users and lost_others:
                    d_lost.append(statistics.mean(lost_users) - statistics.mean(lost_others))
        returns = [[table[s.run_id] for s in members] for members in cells]
        spread = within_variance(returns)
        found[kind] = dict(
            groups=len(cells), segments=sum(map(len, cells)),
            uniform_groups=sum(uniform(members, table) for members in cells),
            return_mean=_mean([value for values in returns for value in values]),
            within_variance=None if spread is None else round(spread, 6),
            death_rate=_mean(death), death_varies=death_varies, all_died=all_died, potion_somewhere=somewhere,
            potions_per_segment=_mean(potions), potion_varies=varies,
            users_minus_others_death=_mean(d_death), users_minus_others_hp_lost=_mean(d_lost),
            n_hp_pairs=len(d_lost), users_minus_others_cost=_mean(d_cost))
    return found


def player_round(frame):
    """The round of the fight a frame stands in, as its player shows it; None if it shows none."""
    for entity in frame["public"]["entities"]:
        if entity.get("entity_type") == "player":
            found = entity.get("round")
            return found if type(found) is int else None
    return None


def run_steps(run):
    """{macro index: (round, the potions drunk in it)} of a fight segment's macro-actions
    that kept their frames, in the order they were played; a frame that shows no round
    takes the macro-action's before it."""
    found, current = {}, None
    for index, macro in enumerate(run["macros"]):
        steps = macro.get("steps")
        if not steps:
            continue
        drunk = []
        for step in steps:
            frame = step["frame"]
            chosen = next((c for c in frame["legal"]["candidates"] if c["candidate_ref"] == step["candidate_ref"]), None)
            if chosen is not None and chosen.get("verb") == "USE_POTION":
                drunk.append(potion_of(frame, chosen))
        shown = player_round(steps[0]["frame"])
        current = shown if shown is not None else current
        found[index] = (current, drunk)
    return found


def _shard_steps(task):
    shards, name = task
    return {run["run_id"]: run_steps(run) for run in shards.runs([name])}


def wave_steps(directory, wave, processes=None):
    """{segment id: `run_steps`} of a wave of fight groups, from its shards: decoding
    every frame they hold, `processes` shards abreast (half the machine's CPUs by
    default), as `segments.read_waves` decodes a wave without its digest."""
    shards = RunShards(Path(directory) / wave)
    names = sorted({row["shard"] for row in shards.rows})
    tasks = [(RunShards(shards.directories, [row for row in shards.rows if row["shard"] == name]), name)
             for name in names]
    if processes is None:
        processes = max(1, (os.cpu_count() or 1) // 2)
    found = {}
    if min(processes, len(tasks)) <= 1:
        for task in tasks:
            found.update(_shard_steps(task))
        return found
    # What exists now is set aside first, so that the workers do not copy it (`read_waves`).
    thawed = not gc.get_freeze_count()
    gc.collect()
    gc.freeze()
    try:
        with ProcessPoolExecutor(min(processes, len(tasks)), mp_context=get_context("fork")) as pool:
            for part in pool.map(_shard_steps, tasks):
                found.update(part)
    finally:
        if thawed:
            gc.unfreeze()
    return found


def costs_to_go(segment, record, prices, steps):
    """[(decision's macro index, its round, the fight's cost from it on)] of a segment
    (`costs.cost`'s items less what was paid before the decision): its record's cost, less
    the HP lost before it (by its digest's HP, at the fight's HP weight), the max HP lost
    before it, and the potions drunk before it (none where the fight was died in: a death
    prices no potion). The death is the fight's end's: every
    decision has it after it. `steps` is the segment's `run_steps`; the potions they
    drank must be those the record says."""
    drunk = sorted(potion for _, potions in steps.values() for potion in potions)
    if drunk != sorted(record["potions_used"] or ()):
        raise ValueError(f"Fight segment {segment.run_id} drank {drunk} by its frames and {record['potions_used']} "
                         "by its record: the potions are priced by its record")
    total = costs.cost(record, prices).total
    died = bool(record["died"])
    weight = costs.HP_WEIGHTS[costs.relief(record)]
    max_after = record.get("exit_max_hp") if record.get("exit_max_hp") is not None else record.get("last_max_hp")
    found = []
    for decision in segment.decisions:
        hp, max_hp = decision.state[2], decision.state[3]
        before = weight * (record["entry_hp"] - hp)
        if max_after is not None:
            before += record["entry_max_hp"] - max_hp
        if not died:
            before += sum(prices.price(potion, record) for index, (_, potions) in steps.items()
                          if index < decision.index for potion in potions)
        found.append((decision.index, steps[decision.index][0], total - before))
    return found


def rewards_to_go(members, records, prices, steps):
    """{(segment id, macro index): (value, advantage)} of a group by its costs to go
    (`costs_to_go`): a decision's baseline is the mean, over the group's other segments
    still fighting in its round, of their cost from their first decision of that round
    on; with none, the decision has nothing to compare and its advantage is 0. In return
    units (−cost / `costs.SCALE`); and the decisions that had nothing to compare."""
    to_go = {s.run_id: costs_to_go(s, records[s.run_id], prices, steps[s.run_id]) for s in members}
    opening = {run: {} for run in to_go}
    for run, entries in to_go.items():
        for _, round_, cost in entries:
            opening[run].setdefault(round_, cost)
    found, nothing = {}, set()
    for run, entries in to_go.items():
        for index, round_, cost in entries:
            others = [opening[other][round_] for other in to_go if other != run and round_ in opening[other]]
            if others:
                baseline = statistics.fmean(others)
                found[run, index] = (-baseline / costs.SCALE, (baseline - cost) / costs.SCALE)
            else:
                found[run, index] = (-cost / costs.SCALE, 0.0)
                nothing.add((run, index))
    return found, nothing


def wave_advantages(wave_segments, rows, prices, drop_uniform=False, to_go=None):
    """{segment id: [(macro index, value, advantage)]} of a wave of fight groups, its
    segments' returns counted from their fights' records `rows` at `prices`, and the
    statistics of how they were computed. With `drop_uniform` the uniform groups'
    segments are left out; the counts of the groups, of their returns and the
    diagnostics by kind still take in every group, the advantages' and the tree's the
    groups kept. With `to_go` ({segment id: `run_steps`}, `wave_steps`) the decisions
    off the tree are priced by their rewards to go (`rewards_to_go`)."""
    records = records_of(wave_segments, rows)
    table = {segment.run_id: costs.fight_return(records[segment.run_id], prices) for segment in wave_segments}
    facts = {segment.run_id: fought(records[segment.run_id], prices) for segment in wave_segments}
    groups = defaultdict(list)
    for segment in wave_segments:
        groups[segment.group].append(segment)
    kinds = {name: (records[members[0].run_id]["kind"], members) for name, members in groups.items()}
    kept = {name: members for name, members in groups.items() if not (drop_uniform and uniform(members, table))}
    counts, runs, to_go_counts = Counter(), {}, Counter()
    for members in kept.values():
        found, node_counts = tree(members, table)
        counts.update(node_counts)
        returns = [table[s.run_id] for s in members]
        alike = uniform(members, table)
        later, nothing = rewards_to_go(members, records, prices, to_go) if to_go is not None and not alike else ({}, set())
        mean = statistics.fmean(returns)
        for segment in members:
            entries = []
            for decision in segment.decisions:
                if alike:
                    # Nothing to compare: exactly 0, whatever the means' rounding.
                    value, advantage = table[segment.run_id], 0.0
                elif (segment.run_id, decision.index) in found:
                    value, advantage = found[segment.run_id, decision.index]
                elif later:
                    value, advantage = later[segment.run_id, decision.index]
                    to_go_counts["decisions"] += 1
                    to_go_counts["unmatched"] += (segment.run_id, decision.index) in nothing
                else:
                    value, advantage = mean, table[segment.run_id] - mean
                entries.append((decision.index, value, advantage))
            runs[segment.run_id] = entries
    returns = [[table[s.run_id] for s in members] for members in groups.values()]
    between, _ = share(returns)
    spread = within_variance(returns)
    decisions = sum(len(entries) for entries in runs.values())
    stats = dict(
        groups=len(groups), segments=len(runs), decisions=decisions,
        return_mean=_mean([value for values in returns for value in values]),
        between_share=None if between is None else round(between, 5),
        within_variance=None if spread is None else round(spread, 6),
        uniform_groups=sum(uniform(members, table) for members in groups.values()),
        tree=dict({name: counts[name] for name in ("nodes", "decisions", "branching_nodes", "branching_decisions")},
                  share=round(counts["decisions"] / decisions, 5) if decisions else 0.0,
                  branching_share=round(counts["branching_decisions"] / decisions, 5) if decisions else 0.0),
        kinds=diagnostics(kinds, facts, table))
    if drop_uniform:
        left = [members for name, members in groups.items() if name not in kept]
        stats["dropped"] = dict(groups=len(left), segments=sum(map(len, left)),
                                decisions=sum(len(s.decisions) for members in left for s in members))
    if to_go is not None:
        stats["reward_to_go"] = dict(decisions=to_go_counts["decisions"], unmatched=to_go_counts["unmatched"])
    return runs, stats


def advantages(directory, prices, drop_uniform=False, processes=None, reward_to_go=False, held=False):
    """Compute and write the advantages of the fight groups of the round in `directory`,
    their returns at `prices` (`costs.Prices`, or anything with its `price(potion, fight)`),
    the uniform groups left out with `drop_uniform`, the decisions off the tree by their
    rewards to go with `reward_to_go` (their rounds and potions decoded from the wave's
    shards, `wave_steps`; `wave_advantages`). With `held` every decision of every group is
    written with an advantage of 0: an update pushes none of them and its KL alone holds
    them where they were drawn; the statistics are the groups' all the same. Made anew
    every time, the prices being the caller's. Returns the header."""
    if held and drop_uniform:
        raise ValueError("Fight groups that are held are all kept: the uniform ones are frames to hold too")
    directory = Path(directory)
    summary = groups_summary(directory)
    if summary is None or not summary.get("fight_groups"):
        raise FileNotFoundError(f"{directory} holds no finished round with fight groups")
    if wave_summary(directory / WAVE) is None:
        raise FileNotFoundError(f"{directory / WAVE} holds no finished wave of fight groups")
    segments = read_waves(directory, [WAVE], processes)[WAVE]
    rows = fight_rows(directory, WAVE)
    steps = wave_steps(directory, WAVE, processes) if reward_to_go else None
    runs, stats = wave_advantages(segments, rows, prices, drop_uniform, steps)
    identity = dict(kind=KIND, wave=WAVE, prices=describe(prices), policy_version=summary["policy_version"],
                    written=summary["fight_groups"]["written"])
    if drop_uniform:
        identity["drop_uniform_groups"] = True
    if reward_to_go:
        identity["reward_to_go"] = True
    if held:
        identity["held"] = True
        runs = {run: [(index, value, 0.0) for index, value, _ in entries] for run, entries in runs.items()}
    return write(directory / WAVE, dict(identity, stats=stats), runs)
