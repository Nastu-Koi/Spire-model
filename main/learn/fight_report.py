"""The report of a fight evaluation (`main/play/fight_eval.py`): what the fights cost.

Each fight is priced from its record (`costs.cost`) at the prices given, so that other
prices report the same fights again without playing them again. The report:

- `summary`: by kind of fight (and all together; and all but the second boss of the
  last act, and that boss alone: a network trained where there is none, A9, has never
  fought it) the mean cost and its items, the mean HP the fights took (`hp_lost`), the
  death rate, the potions used per fight and the share of fights that used one, the
  deaths outside the run's last fight with a potion to drink left unused
  (`held_at_death`), and the danger decisions (below 30% of max
  HP with a potion to use): how often a potion was used there and, for the policy, its
  probability of using one at temperature 1 and at the fight temperature;
- `gap`: against the solver's fights of the same saves (`fight_eval.solver_rows`),
  fight by fight, the mean difference of the costs by kind;
- `behavior`: the table of how the two played the fights both finished, a row for each
  kind of action and what it did: each potion (the fights that held it, those that
  used it), each choice that sets a fight up (by the relic that offers it: how many
  cards Gambling Chip discarded, which card Toasty Mittens exhausted or Toolbox took)
  and each other selection (by what opened it: how many cards it picked);
- `paired`: two plays of the same set fight by fight (`paired_plays`): the fights
  played with other actions or come to another record, and the mean differences of
  their costs, of the HP they took and of the potions they used. A cost alone reads
  HP spent to keep potions as fighting better, the HP alone as fighting worse: the
  three are read together.

A fight the run ended with, won, has no decision after it: its HP after is the HP at
its last decision, for the solver's fights as for the policy's (`record`).
"""

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from main.learn.costs import FIXED, KINDS, RUN_ENDING, cost, relief

ALL = "all"
# The groups beside the kinds: every fight but the second boss of the last act, and that boss.
ALL_BUT_SECOND, SECOND = "all_but_second_boss", "second_boss"
# What a row's record is compared on between two plays of a fight.
OUTCOME = ("exit_hp", "exit_max_hp", "last_hp", "last_max_hp", "potions_used", "died", "decisions")
# Potions that act by themselves and are never drunk: the engine offers USE_POTION only
# for a potion of usage AnyTime or CombatOnly, and a bottled fairy is neither.
AUTOMATIC = frozenset({"POTION.FAIRY_IN_A_BOTTLE"})


def record(row):
    """A row's fight record as `costs.cost` reads it. A fight won that ended the run
    takes the HP at its last decision for the HP after it, whatever else was told."""
    found = dict(row["record"], kind=row["kind"], act=row["act"], floor=row["floor"],
                 second_boss=row["second_boss"], ascension=row["ascension"], character=row.get("character"),
                 run_id=row["id"])
    if not found["died"] and relief(found) == RUN_ENDING:
        found.update(exit_hp=None, exit_max_hp=None)
    return found


def finished(rows):
    """The rows of the fights that were played to their end."""
    return [row for row in rows if row["status"] == "complete" and row.get("record")]


def priced(row, prices=FIXED):
    """A row with its cost by item and in all (`cost`), in HP."""
    items = cost(record(row), prices)
    return dict(row, cost=dict(items._asdict(), total=items.total))


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def mean_error(values):
    """The mean of `values` and its standard error (None for fewer than two)."""
    values = list(values)
    if not values:
        return None, None
    center = sum(values) / len(values)
    if len(values) < 2:
        return center, None
    spread = sum((value - center) ** 2 for value in values) / (len(values) - 1)
    return center, math.sqrt(spread / len(values))


def _round(value, digits=3):
    return None if value is None else round(value, digits)


def by_kind(rows):
    groups = {kind: [row for row in rows if row["kind"] == kind] for kind in KINDS}
    groups[ALL] = list(rows)
    return groups


def by_group(rows):
    """`by_kind`, then every fight but the last act's second boss and that boss alone."""
    groups = by_kind(rows)
    groups[ALL_BUT_SECOND] = [row for row in rows if not row["second_boss"]]
    groups[SECOND] = [row for row in rows if row["second_boss"]]
    return groups


def hp_lost(row):
    """The HP a finished fight took: its entry HP less the HP after it, the HP at its last
    decision where there is none after (`record`), 0 where it died."""
    found = record(row)
    after = found["exit_hp"] if found["exit_hp"] is not None else found["last_hp"]
    return found["entry_hp"] - after


def held_at_death(rows):
    """Of the deaths in `rows` (finished) where a potion is priced, those not in the run's
    last fight: how many there were, and in how many the belt held a potion that could be
    drunk at the fight's first decision and none was used. Fitting the potions' prices
    waits on this share (ticket 10 of .scratch/training-plan): a policy that dies with its
    potions in the belt gains next to nothing from keeping one."""
    deaths = [row for row in rows if row["record"]["died"] and relief(record(row)) != RUN_ENDING]
    holding = sum(any(potion not in AUTOMATIC for potion in (row.get("behavior") or {}).get("held", ()))
                  and not row["record"]["potions_used"] for row in deaths)
    return dict(deaths=len(deaths), holding=holding, share=_round(holding / len(deaths) if deaths else None))


def tally(rows, prices=FIXED):
    """The account of a kind's fights (`summary`)."""
    done = finished(rows)
    costs = [priced(row, prices)["cost"] for row in done]
    center, error = mean_error(cost["total"] for cost in costs)
    lost, lost_error = mean_error(map(hp_lost, done))
    deaths = sum(bool(row["record"]["died"]) for row in done)
    used = [len(row["record"]["potions_used"] or ()) for row in done]
    with_potion = sum(count > 0 for count in used)
    danger = [entry for row in done for entry in (row.get("behavior") or {}).get("danger", ())]
    scored = [entry for entry in danger if "probability" in entry]
    return dict(
        fights=len(rows), finished=len(done), unfinished=len(rows) - len(done), deaths=deaths,
        death_rate=_round(deaths / len(done) if done else None, 4),
        cost=_round(center), cost_error=_round(error),
        items={item: _round(mean(cost[item] for cost in costs))
               for item in ("hp", "max_hp", "potions", "death")},
        potions_per_fight=_round(mean(used)), fights_with_potion=with_potion,
        fights_with_potion_share=_round(with_potion / len(done) if done else None),
        held_at_death=held_at_death(done), hp_lost=_round(lost), hp_lost_error=_round(lost_error),
        danger=dict(decisions=len(danger), fights=sum(bool((row.get("behavior") or {}).get("danger")) for row in done),
                    used=sum(entry["used"] for entry in danger),
                    use_rate=_round(mean(entry["used"] for entry in danger), 4),
                    probability=_round(mean(entry["probability"] for entry in scored), 4),
                    tempered=_round(mean(entry["tempered"] for entry in scored), 4)))


def summary(rows, prices=FIXED):
    """`tally` by kind of fight, of all of them, of all but the second boss and of it (`by_group`)."""
    return {name: tally(group, prices) for name, group in by_group(rows).items()}


def pairs(first, second):
    """The fights both played to their end, as (first's row, second's row) by id, in
    the first's order."""
    other = {row["id"]: row for row in finished(second)}
    return [(row, other[row["id"]]) for row in finished(first) if row["id"] in other]


def gap(policy, solver, prices=FIXED):
    """The policy's fights against the solver's, fight by fight over those both played
    to their end: by kind, the mean costs, their mean difference (policy − solver)
    with its standard error, the deaths and the potions per fight of each."""
    matched = pairs(policy, solver)
    found = {}
    for kind, group in by_kind([first for first, _ in matched]).items():
        ids = {row["id"] for row in group}
        chosen = [(a, b) for a, b in matched if a["id"] in ids]
        ours = [priced(a, prices)["cost"]["total"] for a, _ in chosen]
        theirs = [priced(b, prices)["cost"]["total"] for _, b in chosen]
        center, error = mean_error(a - b for a, b in zip(ours, theirs))
        found[kind] = dict(
            fights=len(chosen), policy=_round(mean(ours)), solver=_round(mean(theirs)), difference=_round(center),
            difference_error=_round(error),
            policy_deaths=sum(bool(a["record"]["died"]) for a, _ in chosen),
            solver_deaths=sum(bool(b["record"]["died"]) for _, b in chosen),
            policy_potions=_round(mean(len(a["record"]["potions_used"] or ()) for a, _ in chosen)),
            solver_potions=_round(mean(len(b["record"]["potions_used"] or ()) for _, b in chosen)),
            costlier=sum(a > b for a, b in zip(ours, theirs)), cheaper=sum(a < b for a, b in zip(ours, theirs)))
    played = {row["id"] for row in solver}
    found["unpaired"] = dict(
        policy_unfinished=sum(row["status"] != "complete" or not row.get("record") for row in policy),
        solver_unfinished=sum(row["status"] != "complete" or not row.get("record") for row in solver),
        solver_missing=sum(row["id"] not in played for row in policy))
    return found


def setup_content(setup):
    """What a choice that sets a fight up did: how many cards it picked where it may
    pick several (Gambling Chip's discards), the card it picked where one (or none)."""
    if setup["max"] is None or setup["max"] > 1:
        return f"picked {setup['picks']}"
    return setup["picked"][0] if setup["picked"] else "none"


def behavior_counts(rows):
    """How a side played its fights, counted: for each potion the fights that held it
    and those that used it (and its uses), for each setup source and each selection
    trigger the selections by what they did."""
    held, used, uses = Counter(), Counter(), Counter()
    setups, selections = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        found = row["behavior"]
        held.update(set(found["held"]))
        used.update(set(found["used"]))
        uses.update(found["used"])
        for setup in found["setups"]:
            setups[setup["relic"] or f"other {setup['source']}/{setup['operation']} {setup['min']}-{setup['max']}"][
                setup_content(setup)] += 1
        for selection in found["selections"]:
            key = f"{selection['trigger']} {selection['operation']} {selection['min']}-{selection['max']}"
            selections[key][f"picked {selection['picks']}"] += 1
    return dict(held=held, used=used, uses=uses, setups=setups, selections=selections)


def _share(count, total):
    return dict(count=count, of=total, share=_round(count / total if total else None, 4))


def behavior(policy, solver):
    """The table of how the policy and the solver played the fights both played to
    their end (`pairs`): a row for each kind of action (`potion`, `setup`,
    `selection`), its key (the potion; the relic that offers the setup, or its shape;
    what opened the selection, its operation and bounds) and what it did (`content`),
    with each side's count, out of what (`of`), and the share. A potion's row counts
    the fights that used it out of those that held it at their start; a setup's or a
    selection's counts the selections that did this out of that side's selections of
    the key, which may differ between the sides when their plays differ."""
    matched = pairs(policy, solver)
    ours, theirs = behavior_counts([a for a, _ in matched]), behavior_counts([b for _, b in matched])
    table = []
    for potion in sorted(set(ours["held"]) | set(theirs["held"])):
        table.append(dict(kind="potion", key=potion, content="used",
                          policy=dict(_share(ours["used"][potion], ours["held"][potion]), uses=ours["uses"][potion]),
                          solver=dict(_share(theirs["used"][potion], theirs["held"][potion]),
                                      uses=theirs["uses"][potion])))
    for kind, name in (("setup", "setups"), ("selection", "selections")):
        for key in sorted(set(ours[name]) | set(theirs[name])):
            mine, other = ours[name][key], theirs[name][key]
            for content in sorted(set(mine) | set(other), key=lambda value: (-(mine[value] + other[value]), value)):
                table.append(dict(kind=kind, key=key, content=content,
                                  policy=_share(mine[content], sum(mine.values())),
                                  solver=_share(other[content], sum(other.values()))))
    return dict(fights=len(matched), rows=table)


def paired_plays(first, second, prices=FIXED):
    """Two plays of the same fights, fight by fight over those both played to their
    end: by group (`by_group`), the fights played with other actions (`actions`), the
    fights whose record differs (`OUTCOME`), and the mean differences (second − first)
    of the costs, of the HP taken (`hp_lost`) and of the potions used, each with its
    standard error; and the ids of the fights that differ."""
    matched = pairs(first, second)
    found = {}
    for kind, group in by_group([a for a, _ in matched]).items():
        ids = {row["id"] for row in group}
        chosen = [(a, b) for a, b in matched if a["id"] in ids]
        center, error = mean_error(priced(b, prices)["cost"]["total"] - priced(a, prices)["cost"]["total"]
                                   for a, b in chosen)
        lost, lost_error = mean_error(hp_lost(b) - hp_lost(a) for a, b in chosen)
        drunk, drunk_error = mean_error(len(b["record"]["potions_used"] or ()) - len(a["record"]["potions_used"] or ())
                                        for a, b in chosen)
        found[kind] = dict(
            fights=len(chosen), other_actions=sum(a["actions"] != b["actions"] for a, b in chosen),
            other_records=sum(any(a["record"][key] != b["record"][key] for key in OUTCOME) for a, b in chosen),
            other_deaths=sum(bool(a["record"]["died"]) != bool(b["record"]["died"]) for a, b in chosen),
            difference=_round(center), difference_error=_round(error),
            hp_lost_difference=_round(lost), hp_lost_difference_error=_round(lost_error),
            potions_difference=_round(drunk), potions_difference_error=_round(drunk_error))
    found["differing"] = [a["id"] for a, b in matched if a["actions"] != b["actions"]]
    found["unpaired"] = dict(first=len(first) - len(matched), second=len(second) - len(matched))
    return found


def report(policy, solver=None, prices=FIXED):
    """The report of the policy's fights of a set and, with the solver's, the gap and
    the table of behavior."""
    found = dict(prices=dict(tiers=list(prices.tiers), final=list(prices.final), free=sorted(prices.free))
                 if hasattr(prices, "tiers") else None, summary=summary(policy, prices))
    if solver:
        found.update(solver=summary(solver, prices), gap=gap(policy, solver, prices), behavior=behavior(policy, solver))
    return found


def _cells(values):
    return "| " + " | ".join("" if value is None else str(value) for value in values) + " |"


def text(found):
    """The tables of a report (`report`, with `paired` if there is one) as text."""
    lines = ["## policy", "",
             _cells(("kind", "fights", "deaths", "death rate", "cost", "±", "hp", "max hp", "potions", "death",
                     "potions/fight", "with potion", "died holding", "danger", "danger used", "P(use) T=1",
                     "P(use) T", "hp lost", "±")),
             _cells(("---",) * 19)]
    for kind, entry in found["summary"].items():
        danger, held = entry["danger"], entry["held_at_death"]
        lines.append(_cells((kind, entry["finished"], entry["deaths"], entry["death_rate"], entry["cost"],
                             entry["cost_error"], *entry["items"].values(), entry["potions_per_fight"],
                             entry["fights_with_potion_share"], f"{held['holding']}/{held['deaths']}",
                             danger["decisions"], danger["used"], danger["probability"], danger["tempered"],
                             entry["hp_lost"], entry["hp_lost_error"])))
    if "gap" in found:
        lines += ["", "## solver", "",
                  _cells(("kind", "fights", "deaths", "death rate", "cost", "±", "potions/fight", "danger",
                          "danger used")), _cells(("---",) * 9)]
        for kind, entry in found["solver"].items():
            lines.append(_cells((kind, entry["finished"], entry["deaths"], entry["death_rate"], entry["cost"],
                                 entry["cost_error"], entry["potions_per_fight"], entry["danger"]["decisions"],
                                 entry["danger"]["used"])))
        lines += ["", "## policy − solver", "",
                  _cells(("kind", "fights", "policy", "solver", "difference", "±", "policy deaths", "solver deaths",
                          "policy potions", "solver potions")), _cells(("---",) * 10)]
        for kind in (*KINDS, ALL):
            entry = found["gap"][kind]
            lines.append(_cells((kind, entry["fights"], entry["policy"], entry["solver"], entry["difference"],
                                 entry["difference_error"], entry["policy_deaths"], entry["solver_deaths"],
                                 entry["policy_potions"], entry["solver_potions"])))
        lines += ["", f"## behavior ({found['behavior']['fights']} fights)", "",
                  _cells(("kind", "key", "content", "policy", "of", "share", "solver", "of", "share")),
                  _cells(("---",) * 9)]
        for row in found["behavior"]["rows"]:
            lines.append(_cells((row["kind"], row["key"], row["content"], row["policy"]["count"], row["policy"]["of"],
                                 row["policy"]["share"], row["solver"]["count"], row["solver"]["of"],
                                 row["solver"]["share"])))
    if "paired" in found:
        lines += ["", "## paired plays", "",
                  _cells(("kind", "fights", "other actions", "other records", "other deaths", "difference", "±",
                          "hp lost difference", "±", "potions difference", "±")),
                  _cells(("---",) * 11)]
        for kind in (*KINDS, ALL, ALL_BUT_SECOND, SECOND):
            entry = found["paired"][kind]
            lines.append(_cells((kind, entry["fights"], entry["other_actions"], entry["other_records"],
                                 entry["other_deaths"], entry["difference"], entry["difference_error"],
                                 entry["hp_lost_difference"], entry["hp_lost_difference_error"],
                                 entry["potions_difference"], entry["potions_difference_error"])))
    return "\n".join(lines) + "\n"


# ---- Against the humans (a set of human fights, `human.json`) ----

HUMAN_CELLS = ["1:normal", "1:elite", "1:boss", "2:normal", "2:elite", "2:boss", "3:normal", "3:elite", "3:boss", "3:boss2"]
HUMAN_NAMES = dict(normal="普通", elite="精英", boss="Boss", boss2="第二个 Boss")


def human_table(humans, rows):
    """The policy's fights of a human fight set against the humans', paired by fight: by act and kind
    the net HP lost (all of the entry HP for a death), the difference ± its standard error, deaths and
    potions; by character; and the fights the policy lived through. `humans` is the set's
    `human.json`, `rows` the fight evaluation's rows. Markdown."""
    from collections import defaultdict
    from math import sqrt
    from statistics import mean, stdev

    human = json.loads(Path(humans).read_text())["fights"]
    cells = defaultdict(list)
    for row in rows:
        r = row.get("record")
        if row.get("status") != "complete" or not r:
            continue
        h = human[row["id"]]
        if r["entry_hp"] != h["entry_hp"]:
            raise ValueError(f"{row['id']}: the policy entered with {r['entry_hp']} HP, the human with {h['entry_hp']}")
        model = r["entry_hp"] if r["died"] else r["entry_hp"] - (r["exit_hp"] if r["exit_hp"] is not None else r["last_hp"])
        item = dict(char=row["character"], human=h["entry_hp"] - h["human_exit_hp"], gross=h["human_damage"],
                    model=model, died=r["died"], potions=len(r["potions_used"]), entry=r["entry_hp"])
        cells[h["cell"]].append(item)
        cells["all"].append(item)

    def se(xs):
        return stdev(xs) / sqrt(len(xs)) if len(xs) > 1 else float("nan")

    def named(key):
        return key.split(":") if key != "all" else ("合计", "")

    out = ["| 幕 | 种类 | 场数 | 入场 HP | 人类净掉血 | 人类毛掉血 | 策略净掉血 | 差（策略−人类）± 标准误 | 策略更少/持平/更多 | 策略死亡 | 策略每场用药 |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in HUMAN_CELLS + ["all"]:
        g = cells.get(key)
        if not g:
            continue
        act, kind = named(key)
        d = [x["model"] - x["human"] for x in g]
        out.append(f"| {act} | {HUMAN_NAMES.get(kind, kind)} | {len(g)} | {mean(x['entry'] for x in g):.0f} | "
                   f"{mean(x['human'] for x in g):.1f} | {mean(x['gross'] for x in g):.1f} | {mean(x['model'] for x in g):.1f} | "
                   f"{mean(d):+.1f} ± {se(d):.1f} | {sum(v < 0 for v in d)}/{sum(v == 0 for v in d)}/{sum(v > 0 for v in d)} | "
                   f"{sum(x['died'] for x in g)} | {mean(x['potions'] for x in g):.2f} |")
    out += ["", "| 角色 | 场数 | 人类净掉血 | 策略净掉血 | 差 ± 标准误 |", "|---|---|---|---|---|"]
    by = defaultdict(list)
    for x in cells["all"]:
        by[x["char"]].append(x)
    for char, g in sorted(by.items()):
        d = [x["model"] - x["human"] for x in g]
        out.append(f"| {char} | {len(g)} | {mean(x['human'] for x in g):.1f} | {mean(x['model'] for x in g):.1f} | "
                   f"{mean(d):+.1f} ± {se(d):.1f} |")
    out += ["", "只看策略活下来的场次（人类在这些战斗里都活着）：",
            "| 幕 | 种类 | 策略死亡率 | 活下来的场数 | 人类净掉血 | 策略净掉血 | 差 ± 标准误 |", "|---|---|---|---|---|---|---|"]
    for key in HUMAN_CELLS + ["all"]:
        g = cells.get(key)
        if not g:
            continue
        act, kind = named(key)
        alive = [x for x in g if not x["died"]]
        d = [x["model"] - x["human"] for x in alive]
        died = f"| {act} | {HUMAN_NAMES.get(kind, kind)} | {100 * mean(x['died'] for x in g):.0f}% | {len(alive)} | "
        # A cell whose every fight the policy died in has nothing to set against the humans.
        out.append(died + (f"{mean(x['human'] for x in alive):.1f} | {mean(x['model'] for x in alive):.1f} | "
                           f"{mean(d):+.1f} ± {se(d):.1f} |" if alive else "— | — | — |"))
    return "\n".join(out) + "\n"
