"""Advantages of fight groups (`main/play/fight_groups.py`), from the groups themselves.

A fight segment's return R is its fight's, counted from the fight's record
(`main/play/fights.py`) at the prices the caller gives (`costs.fight_return`): the
returns are not written anywhere, so that other prices (a fitted table) price the same
segments again without playing them again. A group's segments start from one entry
save, so their mean is the baseline each is measured against, as an act group's is
(`main/learn/groups.py`), and the shared prefix is refined the same way:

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
compare: its advantages are 0. With `drop_uniform` its segments are left out, as an
act group's are: their decisions get no advantage and enter no update.

Written beside the wave's shards as an act wave's advantages are (`main/learn/advantage.py`,
the same file and format, so that an update reads it as it reads an act wave's), with
what they were computed from and the diagnostics of the groups (`diagnostics`): by
kind of fight, how many groups were uniform, how many split on dying and in how many
every segment died, and within the groups where some segments used a potion and
others did not, how the users fared against the others; and the explored decisions'
advantages by the HP they were made at (`HP_BANDS`).

The hindsight forks of a round (`main.play.fight_groups.sample_hindsight`) are priced
the same way, each fork a group: its arms start at the fork's frame, so the tree gives
each action taken there the mean return of the arms that took it against the fork's
mean, and the decisions after it their return against the group's mean. Their header
says beside it, by the kind of decision forked at, how many groups split on dying,
how the arms that drank a potion fared against those that drew, and how the arms
that took the policy's most likely action fared against those that took its second
(`hindsight_diagnostics`). With `fork_only` (ticket 46) only the decision at the fork
of each arm gets an advantage: what a candidate fork is for is the arms' means by
candidate against the fork's, and the decisions after the fork would take the arm's
whole return again, diluted over the rest of the fight. The header then says, by the
place of the fork, how far the policy's most likely candidate stood from the best other
one and how often another was better by more than twice its standard error
(`candidate_diagnostics`).
"""

import gc
import os
import statistics
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

from main.data.shards import RunShards
from main.learn import costs
from main.learn.advantage import write
from main.learn.features import NAMES
from main.learn.groups import share, signed, uniform
from main.learn.segments import read_waves, tree
from main.play.fight_groups import HINDSIGHT, TOP, WAVE, arms, hindsight_summary, read_picks, wave_summary
from main.play.fights import fight_rows, potion_of
from main.play.groups import groups_summary

KIND = "fight-groups"
HP_RATIO = NAMES.index("hp_ratio")  # of a decision's features
# The HP bands the explored decisions' advantages are told apart by, as the share of maximum HP.
HP_BANDS = (("hp<0.3", 0.3), ("hp<0.6", 0.6), ("hp>=0.6", float("inf")))


def hp_band(decision):
    """The HP band (`HP_BANDS`) of a decision, by its HP share at its frame."""
    return next(name for name, bound in HP_BANDS if decision.features[HP_RATIO] < bound)


class Fought(NamedTuple):
    """What the diagnostics take of a fight segment's record."""

    died: bool
    used: int  # the potions the policy used in the fight
    lost: int | None  # entry HP − exit HP, of a fight survived with a decision after it
    cost: float  # at the prices given
    grown: int = 0  # its growth events (`costs.growth_events`), whatever they are priced at


def fought(record, prices):
    died = bool(record["died"])
    lost = None if died or record.get("exit_hp") is None else record["entry_hp"] - record["exit_hp"]
    return Fought(died, len(record.get("potions_used") or ()), lost, costs.cost(record, prices).total,
                  costs.growth_events(record))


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
    another price object says of itself (`describe()`), or its type's name; with a
    growth reward (`costs.Growing`), the reward and the prices under it."""
    if isinstance(prices, costs.Growing):
        return dict(growth=prices.bonus, prices=describe(prices.prices))
    if isinstance(prices, costs.Prices):
        return dict(tiers=list(prices.tiers), final=list(prices.final), free=sorted(prices.free))
    told = getattr(prices, "describe", None)
    return told() if callable(told) else type(prices).__name__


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
    within groups); the growth events per segment and in how many groups they differ
    (`costs.growth_events`); and of the groups where some segments used a potion and others
    did not, the mean within them of the users' death rate, HP lost (of the segments
    that survived with a decision after the fight, where both sides have one) and
    cost less the others'."""
    found = {}
    for kind in costs.KINDS:
        cells = [members for fight_kind, members in groups.values() if fight_kind == kind]
        death, death_varies, all_died, somewhere, potions, grown, grown_varies = [], 0, 0, 0, [], [], 0
        varies, d_death, d_lost, d_cost = 0, [], [], []
        for members in cells:
            those = [facts[s.run_id] for s in members]
            died = sum(f.died for f in those)
            death.append(died / len(those))
            death_varies += 0 < died < len(those)
            all_died += died == len(those)
            somewhere += any(f.used for f in those)
            potions.append(statistics.mean(f.used for f in those))
            grown.append(statistics.mean(f.grown for f in those))
            grown_varies += len({f.grown for f in those}) > 1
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
            growth_per_segment=_mean(grown), growth_varies=grown_varies,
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
    prices no potion). The death and the growth reward are the fight's end's: every
    decision has them after it. `steps` is the segment's `run_steps`; the potions they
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


def wave_advantages(wave_segments, rows, prices, drop_uniform=False, sqrt_scale=False, fork_only=False, to_go=None):
    """{segment id: [(macro index, value, advantage)]} of a wave of fight groups, its
    segments' returns counted from their fights' records `rows` at `prices`, and the
    statistics of how they were computed. With `drop_uniform` the uniform groups'
    segments are left out; the counts of the groups, of their returns and the
    diagnostics by kind still take in every group, the advantages' and the tree's the
    groups kept. With `sqrt_scale` a group's advantages are divided by the root of its
    returns' standard deviation and the wave's by one factor, so that their total size
    stays what it was: a group split by a death speaks less loud, one apart by a few HP
    louder. The statistics stay the unscaled advantages'. With `fork_only` (hindsight
    forks) each segment's first decision alone, the one at its fork, gets an advantage;
    the tree is still laid over every decision. With `to_go` ({segment id: `run_steps`},
    `wave_steps`) the decisions off the tree are priced by their rewards to go
    (`rewards_to_go`)."""
    records = records_of(wave_segments, rows)
    table = {segment.run_id: costs.fight_return(records[segment.run_id], prices) for segment in wave_segments}
    facts = {segment.run_id: fought(records[segment.run_id], prices) for segment in wave_segments}
    groups = defaultdict(list)
    for segment in wave_segments:
        groups[segment.group].append(segment)
    kinds = {name: (records[members[0].run_id]["kind"], members) for name, members in groups.items()}
    kept = {name: members for name, members in groups.items() if not (drop_uniform and uniform(members, table))}
    counts, runs, explored, forked = Counter(), {}, [], []
    explored_by_hp = {name: [] for name, _ in HP_BANDS}
    plain_size = scaled_size = 0.0
    to_go_counts = Counter()
    for members in kept.values():
        found, node_counts = tree(members, table)

        counts.update(node_counts)
        returns = [table[s.run_id] for s in members]
        alike = uniform(members, table)
        later, nothing = rewards_to_go(members, records, prices, to_go) if to_go is not None and not alike else ({}, set())
        mean = statistics.fmean(returns)
        factor = 1.0 / statistics.pstdev(returns) ** 0.5 if sqrt_scale and not alike else 1.0
        for segment in members:
            entries = []
            for decision in segment.decisions[:1] if fork_only else segment.decisions:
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
                entries.append((decision.index, value, advantage * factor))
                plain_size += abs(advantage)
                scaled_size += abs(advantage * factor)
                if decision.explored:
                    explored.append(advantage)
                    explored_by_hp[hp_band(decision)].append(advantage)
                if decision.forked:
                    forked.append(advantage)
            runs[segment.run_id] = entries
    if sqrt_scale and scaled_size:
        restore = plain_size / scaled_size
        runs = {run: [(index, value, advantage * restore) for index, value, advantage in entries]
                for run, entries in runs.items()}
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
        explored=signed(explored), forked=signed(forked),
        explored_by_hp={name: signed(values) for name, values in explored_by_hp.items()},
        kinds=diagnostics(kinds, facts, table))
    if drop_uniform:
        left = [members for name, members in groups.items() if name not in kept]
        stats["dropped"] = dict(groups=len(left), segments=sum(map(len, left)),
                                decisions=sum(len(s.decisions) for members in left for s in members))
    if fork_only:
        stats["fork_only"] = dict(decisions_after_forks=sum(len(s.decisions) - 1 for members in kept.values()
                                                            for s in members if s.decisions))
    if to_go is not None:
        stats["reward_to_go"] = dict(decisions=to_go_counts["decisions"], unmatched=to_go_counts["unmatched"])
    return runs, stats


def candidate_diagnostics(groups, facts, named):
    """How the candidate forks came out, by the place of the fork, over the groups
    whose arms are labelled candidates (`play.fight_groups.candidate_arms`): how many
    groups; how many came to one cost on every arm (`uniform`); the mean over the
    others of the cost of the policy's most likely candidate less the best of its other
    ranked ones (`top1_minus_best_alt_cost`, positive where another was better) and
    less the best of every other candidate; how many groups had a ranked alternative
    better than the most likely by more than twice the standard error of their
    difference (`alt_better`), the most likely better than every alternative by as
    much (`top1_better`), and an explore or potion candidate better than the most
    likely by as much (`extra_better`), with how many groups had one (`extras`)."""
    cells = defaultdict(lambda: dict(groups=0, uniform=0, gap=[], any_gap=[], alt_better=0, top1_better=0,
                                     extras=0, extra_better=0))

    def mean_error(values):
        mean = statistics.fmean(values)
        error = statistics.variance(values) / len(values) if len(values) > 1 else 0.0
        return mean, error

    for members in groups.values():
        fork = named[members[0].run_id][0]
        by_label = defaultdict(list)
        for s in members:
            arm = named[s.run_id][1]
            if arm is None or "label" not in arm:
                by_label = None
                break
            by_label[arm["label"]].append(facts[s.run_id].cost)
        if not by_label or f"{TOP}1" not in by_label:
            continue
        cell = cells[fork["place"]]
        cell["groups"] += 1
        if len({cost for costs_ in by_label.values() for cost in costs_}) == 1:
            cell["uniform"] += 1
            continue
        first, first_error = mean_error(by_label[f"{TOP}1"])
        ranked = {label: mean_error(values) for label, values in by_label.items()
                  if label.startswith(TOP) and label != f"{TOP}1"}
        extras = {label: mean_error(values) for label, values in by_label.items() if not label.startswith(TOP)}
        if ranked:
            best = min(ranked.values(), key=lambda item: item[0])
            cell["gap"].append(first - best[0])
            cell["alt_better"] += first - best[0] > 2 * (first_error + best[1]) ** 0.5
            cell["top1_better"] += all(mean - first > 2 * (first_error + error) ** 0.5 for mean, error in ranked.values()) \
                and all(mean - first > 2 * (first_error + error) ** 0.5 for mean, error in extras.values())
        if extras:
            cell["extras"] += 1
            cell["extra_better"] += any(first - mean > 2 * (first_error + error) ** 0.5 for mean, error in extras.values())
        everything = {**ranked, **extras}
        if everything:
            cell["any_gap"].append(first - min(mean for mean, _ in everything.values()))
    return {place: dict(groups=cell["groups"], uniform=cell["uniform"], top1_minus_best_alt_cost=_mean(cell["gap"]),
                        top1_minus_best_other_cost=_mean(cell["any_gap"]), alt_better=cell["alt_better"],
                        top1_better=cell["top1_better"], extras=cell["extras"], extra_better=cell["extra_better"])
            for place, cell in sorted(cells.items())}


def hindsight_diagnostics(groups, facts, named):
    """How the hindsight groups came out (`named` maps a segment to its fork and arm,
    `play.fight_groups.arms`). By the place of the fork (`places`): how many groups,
    how many split on dying, the mean over groups of the spread of their costs. For
    the groups where some arms drank and some drew, by kind of fight, by place and by
    potion (`kinds`, `drinks`, `potions`): how many groups (arms for a potion), the
    drawing arms' death rate, and the mean over groups (arms) of the drinkers' death
    rate and cost less the drawing arms'. For the uncertain forks (`uncertain`, by kind
    of fight): how many groups and the mean over groups of the cost and the death rate
    of the arms that took the policy's most likely action less those that took its
    second, with how often the first cost less."""
    cells = defaultdict(lambda: dict(groups=0, control=[], death=[], cost=[]))
    places = defaultdict(lambda: dict(groups=0, split=0, spread=[]))
    uncertain = defaultdict(lambda: dict(groups=0, cost=[], death=[], first_better=0))
    for members in groups.values():
        fork = named[members[0].run_id][0]
        outcomes = [facts[s.run_id] for s in members]
        place = places[fork["place"]]
        place["groups"] += 1
        place["split"] += len({f.died for f in outcomes}) > 1
        place["spread"].append(max(f.cost for f in outcomes) - min(f.cost for f in outcomes))
        if fork["place"] == "uncertain":
            first = fork["arms"][0]["force"]
            taking = defaultdict(list)
            for s in members:
                taking[named[s.run_id][1]["force"] == first].append(facts[s.run_id])
            if taking[True] and taking[False]:
                cell = uncertain[fork["kind"]]
                cell["groups"] += 1
                cost = statistics.fmean(f.cost for f in taking[True]) - statistics.fmean(f.cost for f in taking[False])
                cell["cost"].append(cost)
                cell["death"].append(statistics.fmean(f.died for f in taking[True])
                                     - statistics.fmean(f.died for f in taking[False]))
                cell["first_better"] += cost < 0
        controls = [facts[s.run_id] for s in members if named[s.run_id][1] is None]
        drinkers = [(named[s.run_id][1]["potion"], facts[s.run_id]) for s in members
                    if named[s.run_id][1] is not None and "potion" in named[s.run_id][1]]
        if not controls or not drinkers:
            continue
        died = statistics.fmean(f.died for f in controls)
        cost = statistics.fmean(f.cost for f in controls)
        for name in (("kinds", fork["kind"]), ("drinks", fork["place"])):
            cell = cells[name]
            cell["groups"] += 1
            cell["control"].append(died)
            cell["death"].append(statistics.fmean(f.died for _, f in drinkers) - died)
            cell["cost"].append(statistics.fmean(f.cost for _, f in drinkers) - cost)
        for potion, fact in drinkers:
            cell = cells["potions", potion]
            cell["groups"] += 1
            cell["control"].append(died)
            cell["death"].append(fact.died - died)
            cell["cost"].append(fact.cost - cost)
    found = dict(places={name: dict(groups=cell["groups"], split=cell["split"], spread=_mean(cell["spread"]))
                         for name, cell in sorted(places.items())},
                 kinds={}, drinks={}, potions={},
                 uncertain={kind: dict(groups=cell["groups"], first_minus_second_cost=_mean(cell["cost"]),
                                       first_minus_second_death=_mean(cell["death"]),
                                       first_better=cell["first_better"])
                            for kind, cell in sorted(uncertain.items())})
    for (part, name), cell in sorted(cells.items()):
        found[part][name] = dict(groups=cell["groups"], control_death=_mean(cell["control"]),
                                 drinkers_minus_controls_death=_mean(cell["death"]),
                                 drinkers_minus_controls_cost=_mean(cell["cost"]))
    return found


def advantages(directory, prices, drop_uniform=False, processes=None, wave=WAVE, sqrt_scale=False, fork_only=False,
               reward_to_go=False):
    """Compute and write the advantages of the fight groups of the round of act groups
    in `directory`, or with `wave` `HINDSIGHT` of its hindsight forks, their returns at
    `prices` (`costs.Prices`, or anything with its `price(potion, fight)`), the uniform
    groups left out with `drop_uniform`, each group scaled with `sqrt_scale`, the
    forks' decisions alone with `fork_only` (hindsight forks played so alone, `sample_hindsight(fork_only=)`;
    `wave_advantages`), the decisions off the tree by their rewards to go with
    `reward_to_go` (their rounds and potions decoded from the wave's shards, `wave_steps`).
    Made anew every time, the
    prices being the caller's: reading the wave's digest and records takes seconds.
    Returns the header."""
    if wave not in (WAVE, HINDSIGHT):
        raise ValueError(f"No fight wave {wave}")
    if fork_only and wave != HINDSIGHT:
        raise ValueError("Only the hindsight forks learn their forks' decisions alone")
    directory = Path(directory)
    summary = groups_summary(directory)
    part, finished, named = (("fight_groups", wave_summary, "fight groups") if wave == WAVE
                             else ("fight_hindsight", hindsight_summary, "hindsight forks"))
    if summary is None or not summary.get(part):
        raise FileNotFoundError(f"{directory} holds no finished round with {named}")
    played = finished(directory / wave)
    if played is None:
        raise FileNotFoundError(f"{directory / wave} holds no finished wave of {named}")
    if fork_only and not (played.get("plan") or {}).get("fork_only"):
        raise ValueError("The hindsight forks learn their forks' decisions alone when played so "
                         "(sample_hindsight(fork_only=)): the update draws every decision an arm holds")
    segments = read_waves(directory, [wave], processes)[wave]
    rows = fight_rows(directory, wave)
    steps = wave_steps(directory, wave, processes) if reward_to_go else None
    runs, stats = wave_advantages(segments, rows, prices, drop_uniform, sqrt_scale, fork_only, steps)
    if wave == HINDSIGHT:
        named = arms(read_picks(directory / wave)["forks"])
        records = records_of(segments, rows)
        facts = {segment.run_id: fought(records[segment.run_id], prices) for segment in segments}
        groups = defaultdict(list)
        for segment in segments:
            groups[segment.group].append(segment)
        stats["hindsight"] = hindsight_diagnostics(groups, facts, named)
        candidates = candidate_diagnostics(groups, facts, named)
        if candidates:
            stats["hindsight"]["candidates"] = candidates
    identity = dict(kind=KIND, wave=wave, prices=describe(prices), policy_version=summary["policy_version"],
                    written=summary[part]["written"])
    if drop_uniform:
        identity["drop_uniform_groups"] = True
    if sqrt_scale:
        identity["sqrt_scale"] = True
    if fork_only:
        identity["fork_only"] = True
    if reward_to_go:
        identity["reward_to_go"] = True
    return write(directory / wave, dict(identity, stats=stats), runs)
