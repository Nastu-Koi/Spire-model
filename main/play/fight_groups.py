"""Fight groups: fights an outside round played, played again from their entry saves.

An outside round with fight entries (`iterate.sample_runs(fight_entries=True)`) records every
fight its runs played and writes the entry save of each one not begun by an event
(`main/play/fights.py`). Some of those fights are picked (`pick`), and each is played `size`
times from its entry save (`jobs`): a fight group, whose segments stop at the first decision
after the fight, or with the run's end inside it (`RolloutRunner.run(until_fight_end=True)`). A
segment's return is its fight's cost, counted from its record by the learning side
(`main/learn/costs.py`); the group's mean is the baseline each segment is measured against.

The pick is of the fights not begun by an event, `count` of them, shared among normal, elite
and boss fights by `shares` (`quotas`). A kind's fights are first thinned to `THIN` times its
quota by a draw at their natural weights (`natural_weights`: one over the segments their run has
in its wave). Of what is kept a `priority` share (half by default) is taken by priority, deaths
first and then by cost, highest first; the rest is drawn evenly. A kind with fewer fights than
its quota gives what it has and is named short; no other kind makes up for it. The cost is the
caller's (`cost`): what a fight cost is for the learning side to say. The draws are seeded by
`key` (the run's seed root and the round), so that a round picks the same fights whenever it is
played. A kind's groups may be of a size of its own (`size` as {kind: segments}, `group_size`).

The fights are played by the round's policy at its temperatures and drawn, not greedy
(`RolloutRunner(greedy_fights=False)`): every frame is kept. The wave (`WAVE`) is written beside
the round's run wave as one (`groups.WaveWriter`): shards and index, a digest, each segment's
fight record (`fights.FILE`, without saves), a `summary.json`, and the pick (`PICKS`), written
before anything is played. The round's summary takes the wave's summary under `fight_groups`.
"""

import json
import random
import time
from pathlib import Path
from collections import Counter, defaultdict

from main.data.index import INDEX
from main.play.fights import fight_rows
from main.play.groups import WaveWriter, groups_summary, set_aside, write_summary
from main.play.rollout import SEGMENTS

WAVE = "fight-groups"
FORMAT = "fight-groups-v1"
PICKS = "picks.json"
SIZE = 8  # segments from each fight
PRIORITY = 0.5  # the share of a kind's fights taken by priority
THIN = 2  # a natural pick keeps this many times a kind's quota before its priority (`pick`)
# The kinds' shares a round's plan does not name (`sample_fight_groups`); the training gives its own.
SHARES = {"normal": 3, "elite": 4, "boss": 4}


def quotas(count, shares=SHARES):
    """`count` fights shared among the kinds in proportion to `shares`, each its whole
    part and the rest one at a time by the largest remainders (ties in the kinds' order).
    """
    total = sum(shares.values())
    # Whole numbers of fights whatever the shares are: the command line gives them as floats.
    quota = {kind: int(count * share // total) for kind, share in shares.items()}
    remainders = sorted(shares, key=lambda kind: -(count * shares[kind] % total))
    for kind in remainders[: count - sum(quota.values())]:
        quota[kind] += 1
    return quota


def candidates(directory, waves):
    """The fights the round's `waves` recorded (`fights.fight_rows`), each with its
    wave, in an order of their own: by wave, segment and fight."""
    rows = []
    for wave in waves:
        rows += sorted(
            (dict(row, wave=wave) for row in fight_rows(directory, wave)),
            key=lambda row: (row["run_id"], row["fight"]),
        )
    return rows


def natural_weights(rows):
    """Each row's weight: one over the segments its run (character and seed) has in its
    wave, as many as its fights there name."""
    segments = {}
    for row in rows:
        segments.setdefault((row["wave"], row["character"], row["seed"]), set()).add(
            row["run_id"]
        )
    return [
        1.0 / len(segments[(row["wave"], row["character"], row["seed"])])
        for row in rows
    ]


def _drawn(pairs, rng):
    """`(row, weight)` pairs in the order of a draw without replacement at those weights
    (each the larger of its key u ** (1 / weight) first)."""
    return [
        row
        for _, row in sorted(
            ((rng.random() ** (1.0 / weight), row) for row, weight in pairs),
            key=lambda item: -item[0],
        )
    ]


def pick(rows, count, cost, key, priority=PRIORITY, shares=SHARES):
    """The fights of `rows` (`candidates`) to play again, `count` of them shared among
    the kinds by `shares` (`quotas`), and an account of the pick. The fights begun by
    an event (no entry save, `path` None) are left out. A kind's fights are first thinned
    to `THIN` times its quota by a draw at their natural weights (`natural_weights`), so
    that every run counts once in each act. Of the kind's quota a `priority` share
    (rounded half up) is then the kept fights' deaths and then their costliest
    (`cost(row)`, in HP), the rest is drawn evenly from the others; a kind short of its
    quota gives what it has. Each fight picked is its row with its `cost` and `reason`
    (`priority` or `uniform`)."""
    if type(count) is not int or count < 0:
        raise ValueError("Fight groups: a number of fights, 0 or more")
    if (
        isinstance(priority, bool)
        or not isinstance(priority, (int, float))
        or not 0 <= priority <= 1
    ):
        raise ValueError("The share of the fights picked by priority is in [0, 1]")
    entered = [row for row in rows if row["path"] is not None]
    picked, kinds = [], {}
    for kind, quota in quotas(count, shares).items():
        pool = [row for row in entered if row["kind"] == kind]
        kind_fights = len(pool)
        draw = random.Random(f"{key}:{kind}")
        pool = _drawn(list(zip(pool, natural_weights(pool))), draw)[: THIN * quota]
        # Fights of equal priority are taken in the order of the draw.
        draw.shuffle(pool)
        ranked = sorted(
            ((row, float(cost(row))) for row in pool),
            key=lambda item: (not item[0]["died"], -item[1]),
        )
        taken = min(quota, len(pool))
        first = min(int(quota * priority + 0.5), taken)
        picked += [
            dict(row, cost=price, reason="priority") for row, price in ranked[:first]
        ]
        picked += [
            dict(row, cost=price, reason="uniform")
            for row, price in draw.sample(ranked[first:], taken - first)
        ]
        kinds[kind] = dict(
            fights=kind_fights,
            died=sum(bool(row["died"]) for row in pool),
            quota=quota,
            priority=first,
            uniform=taken - first,
            short=quota - taken,
        )
    account = dict(
        fights=len(rows),
        events=len(rows) - len(entered),
        picked=len(picked),
        kinds=kinds,
        short=[kind for kind, counts in kinds.items() if counts["short"]],
        natural=dict(thin=THIN),
    )
    return picked, account


def group_name(row):
    """The group of a fight picked: its segment and its place there."""
    return f"{row['run_id']}:fight{row['fight']}"


def pick_by_character(rows, count, cost, key, priority, shares, characters):
    """Fill the kind quotas and balance available role coverage."""
    pools = defaultdict(list)
    for row in rows:
        if row["path"] is not None and row["character"] in characters and shares.get(row["kind"]):
            pools[row["kind"], row["character"]].append(row)
    assigned, totals = Counter(), Counter()
    order = list(characters)
    random.Random(f"{key}:characters").shuffle(order)
    targets = quotas(count, shares)

    def allocate(kind):
        available = [c for c in order if assigned[kind, c] < len(pools[kind, c])]
        if not available:
            return False
        character = min(available, key=lambda c: (totals[c], assigned[kind, c]))
        assigned[kind, character] += 1
        totals[character] += 1
        return True

    for kind, target in targets.items():
        for _ in range(target):
            if not allocate(kind):
                break
    for _ in range(min(count, sum(map(len, pools.values()))) - sum(totals.values())):
        for kind in targets:
            if allocate(kind):
                break
    picked = []
    for (kind, character), size in assigned.items():
        draws, _ = pick(pools[kind, character], size, cost, f"{key}:{character}", priority, {kind: 1})
        picked.extend(draws)
    return picked, dict(picked=len(picked), by_character=dict(totals),
                        by_kind=dict(Counter(row["kind"] for row in picked)), quotas=targets)


def group_size(size, kind):
    """The segments of a fight group of `kind`: `size`, or its kind's of {kind: segments}
    (the kinds it does not name take `SIZE`)."""
    return size.get(kind, SIZE) if isinstance(size, dict) else size


def jobs(picked, size=SIZE):
    """The jobs of the fight groups: `size` segments (`group_size`) from the entry save
    of each fight picked, each to the fight's end, at the ascension the save was written
    at."""
    found = []
    for row in picked:
        group = group_name(row)
        level = {} if row.get("ascension") is None else dict(ascension=row["ascension"])
        segments = group_size(size, row["kind"])
        for number in range(segments):
            found.append(
                (
                    row["character"],
                    dict(
                        seed=row["seed"],
                        run_id=f"{group}-{number}",
                        group=group,
                        resume=row["path"],
                        until_fight_end=True,
                        **level,
                    ),
                    None,
                )
            )
    return found


def read_picks(directory):
    path = Path(directory) / PICKS
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def wave_summary(directory):
    """The summary of a finished wave of fight groups, or None."""
    path = Path(directory) / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    return (
        summary
        if summary.get("kind") == "fight_groups_wave"
        and summary.get("format") == FORMAT
        else None
    )


def sample_fight_groups(
    samplers,
    runner,
    directory,
    count,
    *,
    cost,
    key,
    size=SIZE,
    priority=PRIORITY,
    shares=SHARES,
    shard_samples=2000,
    on_run=None,
    target_macros=None,
    characters=None,
):
    """Pick `count` fights of the finished round in `directory` (`pick`, by `cost` and
    seeded by `key`) and play each `size` times from its entry save, to the fight's end,
    by the sampling processes `samplers` with `runner` (the round's policy, its fights
    drawn), into the round's `WAVE`. Returns the round's summary, the wave's under
    `fight_groups`. A wave cut off on the same pick goes on from the segments it
    finished; one on another pick is set aside and played again."""
    directory = Path(directory)
    summary = groups_summary(directory)
    if summary is None:
        raise FileNotFoundError(f"{directory} holds no finished round")
    if not summary.get("fight_entries"):
        raise ValueError(
            "Fight groups are picked from the fights a round recorded: play it with fight entries"
        )
    if runner.greedy_fights:
        raise ValueError(
            "The segments of fight groups draw their decisions: not with greedy fights"
        )
    if any(
        type(n) is not int or n < 2
        for n in (size.values() if isinstance(size, dict) else [size])
    ):
        raise ValueError("A fight group has at least two segments")
    plan = dict(
        count=count,
        size=size,
        priority=priority,
        key=key,
        temperature=dict(runner.temperatures),
        policy_digest=runner.digest,
        target_macros=target_macros,
    )
    # Named only when not the default, so that a round played before goes on as it was.
    if shares != SHARES:
        plan["shares"] = dict(shares)
    plan["natural"] = dict(thin=THIN)
    if characters:
        plan["entry_sampling"] = dict(version=1, characters=list(characters))
    wave = directory / WAVE
    finished = wave_summary(wave)
    if finished is not None and finished["plan"] == plan:
        summary["fight_groups"] = finished
        write_summary(directory, summary)
        return summary
    stored = read_picks(wave)
    same_plan = stored is not None and stored["plan"] == plan
    partial = same_plan and (wave / INDEX).is_file()
    if wave.exists() and not same_plan:
        set_aside(wave)
    pool = candidates(directory, summary["waves"]) if characters or not same_plan else []
    cost_cache = {}

    def cached_cost(row):
        row_key = (row.get("run_id"), row.get("fight"))
        if row_key not in cost_cache:
            cost_cache[row_key] = float(cost(row))
        return cost_cache[row_key]

    def save_picks():
        stage = wave / (PICKS + ".tmp")
        stage.write_text(json.dumps(stored, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        stage.replace(wave / PICKS)

    if not same_plan:
        picked, account = (pick_by_character(pool, count, cached_cost, key, priority, shares, characters)
                           if characters else pick(pool, count, cached_cost, key, priority, shares))
        stored = dict(plan=plan, account=account, picks=picked)
        wave.mkdir(parents=True, exist_ok=True)
        save_picks()
    picked, account = stored["picks"], stored["account"]
    batches = stored.get("batches", [picked])
    # Persist the start of the current pass through the pool for interrupted waves.
    cycle_used = {group_name(row) for batch in batches[stored.get("cycle_start", 0):] for row in batch}
    begun = time.monotonic()
    writer = WaveWriter(wave, shard_samples, resume=partial, fight_entries=True)

    def arrived(index, run):
        # A fight segment stops with no save: nothing goes on from it.
        writer.add(run)
        if on_run:
            on_run(WAVE, index, run)

    batch_number = 0
    scheduled = 0
    batch_macros = []
    pending = []
    try:
        while True:
            before_macros = sum(writer.phases.values())
            end_batch = len(batches) if characters and batch_number < len(batches) else batch_number + 1
            pending = []
            for current in range(batch_number, end_batch):
                selected = batches[current] if characters else picked
                played = jobs(selected if not current else [
                    dict(row, run_id=row["run_id"] + f":fresh-{current}") for row in selected
                ], size)
                scheduled += len(played)
                pending.extend(job for job in played if job[1]["run_id"] not in writer.done)
            if pending:
                samplers.collect(runner, pending, sample=True, on_run=arrived, layout=SEGMENTS)
            collected = sum(writer.phases.values())
            gained = collected - before_macros
            if gained > 0:
                batch_macros.append(gained / max(1, end_batch - batch_number))
            batch_number = end_batch
            if target_macros is None or collected >= target_macros:
                break
            if not picked or collected == 0:
                raise ValueError("Fight sampling cannot reach its macro target with no usable decisions")
            if batch_number > 10000:
                raise ValueError("Fight target made no bounded progress")
            if characters:
                peak_batch = max(batch_macros) if batch_macros else collected / max(1, batch_number)
                needed = max(1, int((target_macros - collected) // (peak_batch * 1.25))) if peak_batch > 0 else 1
                needed = min(needed, 10000 - batch_number + 1)
                for offset in range(needed):
                    remaining = [row for row in pool if group_name(row) not in cycle_used]
                    batch_key = f"{key}:{batch_number + offset}"
                    selected, _ = pick_by_character(remaining, count, cached_cost, batch_key, priority, shares, characters)
                    if not selected:
                        stored["cycle_start"] = batch_number + offset
                        cycle_used.clear()
                        selected, _ = pick_by_character(pool, count, cached_cost, batch_key, priority, shares, characters)
                    cycle_used.update(map(group_name, selected))
                    batches.append(selected)
                stored["batches"] = batches
                save_picks()
    finally:
        writer.close_files()
    collector = getattr(samplers, "timing", None) if pending else None
    finished = dict(
        kind="fight_groups_wave",
        format=FORMAT,
        wave=WAVE,
        plan=plan,
        picks=account,
        segments=scheduled,
        target_macros=target_macros,
        collected_macros=sum(writer.phases.values()),
        **writer.tally(),
        fights=writer.fights.summary(),
        seconds=round(time.monotonic() - begun, 1),
        collector=collector,
    )
    if characters:
        unique = {group_name(row): row["character"] for batch in batches for row in batch}
        finished.update(unique_entries=len(unique), unique_entries_by_character=dict(Counter(unique.values())),
                        entry_groups=sum(map(len, batches)))
    write_summary(wave, finished)
    summary["fight_groups"] = finished
    write_summary(directory, summary)
    return summary
