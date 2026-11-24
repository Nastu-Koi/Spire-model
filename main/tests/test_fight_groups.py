"""Fight groups: segments played from a fight's entry save to the fight's end
(`RolloutRunner.run(until_fight_end=True)`), the fights a round picks for them and the
wave they make (`main.play.fight_groups`)."""

from collections import Counter

import pytest

from main.data.shards import RunShards
from main.env.protocol import CHARACTERS
from main.iterate import WAVE as RUNS, fight_cost, sample_runs
from main.play import digests
from main.play.fight_groups import (THIN, WAVE, candidates, group_name, jobs, pick, pick_by_character, quotas, read_picks,
                                    sample_fight_groups)
from main.play.fights import ROW, SAVES, fight_rows
from main.play.groups import groups_summary
from main.play.rollout import RolloutRunner
from main.play.sampling import Samplers
from main.tests.journeys import TEMPERATURES, Journey, learner


# ---- The pick ----

def test_the_kinds_share_the_fights_three_four_four():
    assert quotas(11) == dict(normal=3, elite=4, boss=4)
    assert quotas(450) == dict(normal=123, elite=164, boss=163)
    assert quotas(0) == dict(normal=0, elite=0, boss=0)
    assert quotas(1) == dict(normal=0, elite=1, boss=0)
    assert all(sum(quotas(count).values()) == count for count in range(100))


def test_ranked_plan_picks_sixty_four_distinct_entries_with_role_coverage():
    shares = dict(normal=2, elite=4, boss=5)
    rows = [dict(fight(i, kind, 30, run=f"{character}-{kind}-{i}"), character=character)
            for kind in shares for character in CHARACTERS for i in range(12)]
    picked, account = pick_by_character(rows, 64, flat, "fixed", 0.5, shares, CHARACTERS)
    assert len({group_name(row) for row in picked}) == 64
    assert account["by_kind"] == dict(normal=12, elite=23, boss=29)
    assert set(account["by_character"]) == set(CHARACTERS)
    assert len(jobs(picked, dict(boss=16))) == 744


def fight(number, kind, cost, died=False, event=False, run=None):
    """A fight's row whose cost is its `entry_hp` (`flat`), of a run of its own unless named."""
    run = run or f"r{number}"
    return dict(run_id=run, fight=number, kind=kind, died=died, entry_hp=cost, wave=RUNS, character="Silent",
                seed=run, path=None if event else f"saves/{run}-{number}.json.gz")


def flat(row):
    return row["entry_hp"] + 100 * row["died"]


def test_half_of_each_kind_is_picked_by_priority_and_half_evenly_from_the_rest():
    rows = [fight(n, "normal", cost=n) for n in range(20)]
    rows += [fight(100 + n, "elite", cost=n, died=n == 3) for n in range(20)]
    rows += [fight(200 + n, "boss", cost=n) for n in range(3)]  # short of its quota
    rows += [fight(300 + n, kind, cost=1000, event=True) for n, kind in enumerate(["normal", "elite", "boss"])]
    picked, account = pick(rows, 22, flat, key="root:0")
    by = {kind: [row for row in picked if row["kind"] == kind] for kind in ("normal", "elite", "boss")}
    # 22 fights 3:4:4: six normal, eight elite and eight boss fights, three of which there are.
    kinds = account["kinds"]
    assert {kind: (k["fights"], k["quota"], k["priority"], k["uniform"], k["short"]) for kind, k in kinds.items()} == dict(
        normal=(20, 6, 3, 3, 0), elite=(20, 8, 4, 4, 0), boss=(3, 8, 3, 0, 5))
    assert (account["fights"], account["events"], account["picked"], account["short"]) == (46, 3, 17, ["boss"])
    assert account["natural"] == dict(thin=THIN)
    # No fight an event began, however costly; no kind makes up for another.
    assert all(row["path"] is not None for row in picked) and len(picked) == 6 + 8 + 3
    # By priority among the fights the thinning kept: the deaths first, then the costliest.
    for chosen in by.values():
        first = [row for row in chosen if row["reason"] == "priority"]
        assert first == sorted(first, key=lambda row: (not row["died"], -row["cost"]))
        rest = [row for row in chosen if row["reason"] == "uniform"]
        assert all((not row["died"], -row["cost"]) >= (not first[-1]["died"], -first[-1]["cost"]) for row in rest)
        assert len({row["fight"] for row in chosen}) == len(chosen)
    assert {row["fight"] for row in by["boss"]} == {200, 201, 202}
    # The draws are the key's: the same pick again, another for another round.
    assert pick(rows, 22, flat, key="root:0") == (picked, account)
    assert pick(rows, 22, flat, key="root:1")[0] != picked
    # The share taken by priority can be another, rounded half up.
    everything, counts = pick(rows, 11, flat, key="root:0", priority=1.0)
    assert {row["reason"] for row in everything} == {"priority"}
    assert counts["kinds"]["normal"]["priority"] == 3
    assert pick(rows, 11, flat, key="root:0", priority=0.0)[1]["kinds"]["elite"]["priority"] == 0
    assert pick(rows, 11, flat, key="root:0")[1]["kinds"]["normal"]["priority"] == 2
    for count, share in ((-1, 0.5), (2.0, 0.5), (3, 1.5), (3, True)):
        with pytest.raises(ValueError):
            pick(rows, count, flat, key="k", priority=share)


def test_a_pick_counts_every_run_once_whatever_its_segments():
    """A kind's fights are first thinned at one over their run's segments in their wave:
    a run of eight segments counts no more than a run of two."""
    rows = []
    for seed in range(40):
        for wave, segments in (("few", 2), ("many", 8)):
            for number in range(segments):
                run = f"s{seed}:{wave}:{number}"
                rows.append(dict(fight(1, "boss", 10 + seed % 7, died=seed % 9 == 0 and wave == "many", run=run),
                                 wave=wave, seed=f"s{seed}"))
    shares = dict(normal=0, elite=0, boss=1)
    natural, account = pick(rows, 40, flat, key="k", shares=shares)
    assert 12 <= Counter(row["wave"] for row in natural)["few"] <= 28
    assert account["kinds"]["boss"]["fights"] == len(rows)
    # Deaths still come first among the fights the thinning keeps.
    assert all(row["died"] for row in natural if row["reason"] == "priority") or \
        not any(row["died"] for row in natural if row["reason"] == "uniform")
    assert pick(rows, 40, flat, key="k", shares=shares) == (natural, account)


def test_a_fight_picked_is_played_from_its_entry_save_by_its_group():
    row = dict(fight(4, "boss", 30, run="Regent:S:run-0"), character="Regent", seed="S", ascension=3)
    played = jobs([row], size=4)
    assert [spec["run_id"] for _, spec, _ in played] == [f"Regent:S:run-0:fight4-{n}" for n in range(4)]
    for number, (character, spec, path) in enumerate(played):
        assert (character, path, spec["group"], spec["seed"], spec["ascension"]) == (
            "Regent", None, group_name(row), "S", 3)
        assert spec["resume"] == row["path"] and spec["until_fight_end"] is True


def test_the_kinds_can_share_the_fights_otherwise_and_have_groups_of_their_own_size():
    shares = dict(normal=2, elite=4, boss=5)
    assert quotas(11, shares) == dict(normal=2, elite=4, boss=5)
    assert quotas(10, dict(normal=0, elite=4, boss=5)) == dict(normal=0, elite=4, boss=6)
    # As the command line gives them: numbers that need not be whole.
    floats = quotas(1000, dict(normal=2.0, elite=4.0, boss=5.0))
    assert floats == dict(normal=182, elite=364, boss=454) and all(type(n) is int for n in floats.values())
    rows = [fight(n, kind, cost=n, run=f"{kind}{n}") for kind in ("normal", "elite", "boss") for n in range(20)]
    picked, account = pick(rows, 22, flat, key="root:0", shares=shares)
    assert {kind: counts["quota"] for kind, counts in account["kinds"].items()} == dict(normal=4, elite=8, boss=10)
    boss = dict(fight(4, "boss", 30), character="Regent", seed="S")
    normal = dict(fight(5, "normal", 3), character="Regent", seed="S")
    played = jobs([boss, normal], size=dict(normal=8, elite=8, boss=16))
    assert Counter(spec["group"] for _, spec, _ in played) == {group_name(boss): 16, group_name(normal): 8}


# ---- Playing to the fight's end ----

class Rooms(Journey):
    """Rooms whose HP drops by 5 a room, and by 3 more once the room's fight is over;
    counts the saves it writes."""

    saves = 0

    def frame(self):
        frame = super().frame()
        hp = 70 - 5 * self.room - (3 if self.stage == "combat_play" else 0)
        frame["public"]["entities"][0]["hp"] = hp
        return frame

    def send(self, command):
        if command["cmd"] == "write_continue_save":
            self.saves += 1
        return super().send(command)


class Twin(Rooms):
    """The fights of the first two rooms follow each other: the second begins at the
    first decision after the first."""

    def send(self, command):
        reply = super().send(command)
        if self.stage == "combat_play" and self.room == 0:
            self.room += 1
            self.enter_room()
            self.events = reply["events"] + self.events
            return self.frame()
        return reply


class Ending(Rooms):
    """The last room's fight ends the run: lost, or won at its finish."""

    def __init__(self, *args, victory, **kwargs):
        super().__init__(*args, **kwargs)
        self.victory = victory

    def send(self, command):
        reply = super().send(command)
        if self.stage == "combat_play" and self.room == self.rooms - 1:
            self.stage, self.won = "terminal", self.victory
            self.events = [dict(type="run_completed", victory=self.victory, act=3, final_boss_defeated=self.victory)]
            return self.frame()
        return reply


def entry(room, kind="normal", act=1):
    """The entry save of a room's fight, as a round's fights write it."""
    return dict(at="fight", save=dict(seed="S", room=room, character="Regent", ascension=0),
                fight=dict(fight=room + 1, kind=kind, act=act, encounter="ENCOUNTER.SYNTHETIC", from_event=False,
                           second_boss=False, map_point_type="monster", floor=room + 1))


def runner(policy, **changes):
    return RolloutRunner(policy.model, policy.vocabulary, version=policy.policy_version, precision="no",
                         ascension=0, temperatures=TEMPERATURES, iteration=0, **changes)


def fight_decisions(run):
    return [macro["fight"] for macro in run["macros"]]


def test_a_segment_played_to_its_fights_end_stops_at_the_first_decision_after_it():
    policy = learner()
    played, engine = runner(policy), Rooms(4, 2, rooms=4)
    run = played.run(engine, "Regent", "S", resume=entry(1), until_fight_end=True, run_id="g-0", group="g")
    assert (run["status"], run["outcome"], run["victory"]) == ("complete", "reached", None)
    assert run["segment"] == dict(resumed=True, until_act=None, until_fight_end=True)
    # The fight's decisions alone (the room's selection, one macro-action), drawn at the
    # fight's temperature; the decision after it would be the next segment's.
    assert fight_decisions(run) == [1] and run["macros"][0]["temperature"] == 0.5
    assert all(step["frame"]["public"]["phase"] == "combat" for macro in run["macros"] for step in macro["steps"])
    (record,) = run["fight_records"]
    assert {key: record[key] for key in ROW if key not in ("path", "entry_state")} == dict(
        fight=1, kind="normal", act=3, floor=2, encounter="ENCOUNTER.SYNTHETIC", second_boss=False, from_event=False,
        entry_hp=65, entry_max_hp=80, exit_hp=62, exit_max_hp=80, last_hp=65, last_max_hp=80, potions_used=[],
        opening_selection=True, died=False, decisions=3, enemy_hp=None, enemy_peak=None, run_id="g-0", group="g",
        character="Regent", seed="S", ascension=0)
    assert (record["entry_state"]["act"], record["entry_state"]["hp"]) == (3, 65)
    # It keeps its fight's record and writes no entry save: it was resumed from one.
    assert record["save"] is None and engine.saves == 0
    # A greedy segment stops at the same place (a fixed set of fights played greedily).
    greedy = played.run(Rooms(4, 2, rooms=4), "Regent", "S", sample=False, resume=entry(1), until_fight_end=True,
                        run_id="g-0", group="g")
    assert greedy["outcome"] == "reached" and fight_decisions(greedy) == [1]
    # With fight entries as well, still no save.
    again = played.run(Rooms(4, 2, rooms=4), "Regent", "S", resume=entry(1), until_fight_end=True, fight_entries=True)
    assert [record["save"] for record in again["fight_records"]] == [None]
    for wrong in (dict(), dict(resume=dict(at="act", save={})), dict(resume=entry(1), until_act=3)):
        with pytest.raises(ValueError):
            played.run(Rooms(4, 2, rooms=4), "Regent", "S", until_fight_end=True, **wrong)


def test_a_fight_followed_at_once_by_another_stops_at_the_others_first_decision():
    policy = learner()
    run = runner(policy).run(Twin(4, 2, rooms=4), "Regent", "S", resume=entry(0), until_fight_end=True,
                             run_id="g-0", group="g")
    # The fight after it began with no decision between them: its first decision is not
    # the segment's, and it holds the HP the first fight left.
    assert (run["status"], run["outcome"]) == ("complete", "reached") and fight_decisions(run) == [1]
    (record,) = run["fight_records"]
    assert (record["fight"], record["entry_hp"], record["exit_hp"], record["decisions"]) == (1, 70, 65, 3)
    # Without the stop the segment plays on into the second fight.
    whole = runner(policy).run(Twin(4, 2, rooms=4), "Regent", "S", resume=entry(0), until_act=9, fight_entries=True)
    assert fight_decisions(whole)[:3] == [1, 2, None]


def test_a_fight_resumed_at_is_the_one_its_save_names():
    # Begun at the last act's second boss, the run has not seen the first: the save says it.
    save = entry(1, kind="boss")
    save["fight"].update(second_boss=True, map_point_type="boss")
    run = runner(learner()).run(Rooms(4, 2, rooms=4, acts=2), "Regent", "S", resume=save, until_fight_end=True)
    (record,) = run["fight_records"]
    assert (record["kind"], record["second_boss"], run["outcome"]) == ("boss", True, "reached")
    save["fight"]["second_boss"] = False
    run = runner(learner()).run(Rooms(4, 2, rooms=4, acts=2), "Regent", "S", resume=save, until_fight_end=True)
    assert run["fight_records"][0]["second_boss"] is False


@pytest.mark.parametrize("victory", [False, True])
def test_a_run_that_ends_in_the_fight_ends_the_segment_with_its_outcome(victory):
    policy = learner()
    engine = Ending(4, 2, rooms=3, victory=victory)
    run = runner(policy).run(engine, "Regent", "S", resume=entry(2), until_fight_end=True, run_id="g-0", group="g")
    assert (run["status"], run["victory"], run["outcome"]) == ("complete", victory, "win" if victory else "loss")
    (record,) = run["fight_records"]
    assert record["died"] is not victory and record["last_hp"] == 60 and record["save"] is None
    # Won, the terminal frame says nothing of the HP; lost, there is none left.
    assert (record["exit_hp"], record["exit_max_hp"]) == ((60, 80) if victory else (0, 80))


# ---- The wave ----

ROOMS, ACTS = 6, 2  # three acts of two rooms: a normal fight and the act's boss


def chain():
    return Rooms(4, 2, rooms=ROOMS, acts=ACTS)


class Idle:
    """Sampling processes that must not be asked to play."""

    def collect(self, *_, **__):
        raise AssertionError("A finished wave of fight groups is played again")


def test_a_rounds_fight_groups_play_its_fights_again_beside_its_run_wave(tmp_path):
    policy = learner()
    seeds = {character: [f"{character}-seed"] for character in CHARACTERS}
    greedy = runner(policy, greedy_fights=True)
    directory = tmp_path / "round"
    with Samplers(chain, policy.model, policy.vocabulary, engines=4, processes=2) as pool:
        sample_runs(pool, greedy, seeds, directory, None, fight_entries=True)
        before = {wave: (directory / wave / "summary.json").read_text()
                  for wave in groups_summary(directory)["waves"]}
        fights = runner(policy)
        summary = sample_fight_groups(pool, fights, directory, 11, cost=fight_cost, key="test:0", size=3)
    rows = candidates(directory, summary["waves"])
    assert len(rows) == ROOMS * summary[RUNS]["written"]
    wave = summary["fight_groups"]
    assert wave["wave"] == WAVE and summary["waves"] == [RUNS]
    # Rooms of a normal fight and a boss: the elites are short, and nothing makes up for them.
    assert wave["picks"]["kinds"]["elite"] == dict(fights=0, died=0, quota=4, priority=0, uniform=0, short=4)
    assert wave["picks"]["kinds"]["normal"]["quota"] == 3 and wave["picks"]["kinds"]["boss"]["quota"] == 4
    assert wave["picks"]["short"] == ["elite"] and wave["picks"]["picked"] == 7
    picked = read_picks(directory / WAVE)["picks"]
    assert Counter(row["reason"] for row in picked) == dict(priority=4, uniform=3)
    assert wave["groups"] == 7 and wave["segments"] == wave["written"] == 21 and wave["failed"] == {}
    # Each segment plays its fight alone, every frame kept, and records it with no save.
    segments = {run["run_id"]: run for window in RunShards(directory / WAVE).windows(shards=1) for run in window}
    records = fight_rows(directory, WAVE)
    assert len(segments) == len(records) == 21 and wave["fights"]["saves"] == 0
    assert not (directory / WAVE / SAVES).exists()
    source = {group_name(row): row for row in picked}
    for record in records:
        run = segments[record["run_id"]]
        row = source[run["group"]]
        assert record["group"] == run["group"] and record["path"] is None
        assert (record["kind"], record["act"], record["floor"], record["entry_hp"]) == (
            row["kind"], row["act"], row["floor"], row["entry_hp"])
        assert run["segment"]["until_fight_end"] is True and "greedy_fights" not in run
        assert all(macro["fight"] == 1 for macro in run["macros"]) and run["outcome"] in ("reached", "win", "loss")
    assert wave["phases"] == dict(combat=sum(len(run["macros"]) for run in segments.values()))
    # A digest line for every segment, as a run wave has.
    assert {entry["run_id"] for entry in digests.entries(directory / WAVE / digests.FILE)} == set(segments)
    # Not one of the round's waves: the run wave stands as it was.
    assert groups_summary(directory)["fight_groups"] == wave
    assert {name: (directory / name / "summary.json").read_text() for name in summary["waves"]} == before
    # Played again on the same pick, the finished wave stands.
    assert sample_fight_groups(Idle(), fights, directory, 11, cost=fight_cost, key="test:0",
                               size=3)["fight_groups"] == wave


def test_a_cut_off_wave_of_fight_groups_goes_on_with_its_pick(tmp_path):
    policy = learner()
    seeds = {character: [f"{character}-seed"] for character in CHARACTERS}
    greedy = runner(policy, greedy_fights=True)
    directory = tmp_path / "round"
    with Samplers(chain, policy.model, policy.vocabulary, engines=2) as pool:
        sample_runs(pool, greedy, seeds, directory, None, fight_entries=True)
        fights = runner(policy)
        first = sample_fight_groups(pool, fights, directory, 4, cost=fight_cost, key="test:0", size=2)["fight_groups"]
        # Cut off after some of its segments: the pick stands, the rest are played.
        (directory / WAVE / "summary.json").unlink()
        kept = Counter()

        def counted(wave, number, run):
            kept[wave] += 1

        again = sample_fight_groups(pool, fights, directory, 4, cost=fight_cost, key="test:0", size=2,
                                    on_run=counted)["fight_groups"]
        assert len(RunShards(directory / WAVE).rows) == 4 and kept == {}
        assert {key: again[key] for key in ("picks", "segments", "written", "outcomes")} == {
            key: first[key] for key in ("picks", "segments", "written", "outcomes")}
        # Another pick sets the wave aside and plays it anew.
        other = sample_fight_groups(pool, fights, directory, 11, cost=fight_cost, key="test:0", size=2,
                                    on_run=counted)["fight_groups"]
    assert first["picks"]["picked"] == 2 and other["picks"]["picked"] == 7
    assert kept[WAVE] == other["written"] == 14
    assert any((directory / "interrupted").iterdir())
    # Only a round of greedy fights with fight entries has fights to pick.
    plain = tmp_path / "plain"
    with Samplers(chain, policy.model, policy.vocabulary, engines=2) as pool:
        sample_runs(pool, greedy, seeds, plain, None)
        with pytest.raises(ValueError, match="fight entries"):
            sample_fight_groups(pool, fights, plain, 4, cost=fight_cost, key="k")
    with pytest.raises(ValueError, match="greedy"):
        sample_fight_groups(Idle(), greedy, directory, 4, cost=fight_cost, key="k")
    with pytest.raises(ValueError, match="two segments"):
        sample_fight_groups(Idle(), fights, directory, 4, cost=fight_cost, key="k", size=1)


def test_ranked_refill_uses_new_entries_and_reloads_the_same_plan(tmp_path):
    policy = learner()
    seeds = {character: [f"{character}-seed"] for character in CHARACTERS}
    options = dict(cost=fight_cost, key="test:ranked", size=2, target_macros=30,
                   characters=CHARACTERS)
    with Samplers(chain, policy.model, policy.vocabulary, engines=2) as pool:
        sample_runs(pool, runner(policy, greedy_fights=True), seeds, tmp_path, None, fight_entries=True)
        first = sample_fight_groups(pool, runner(policy), tmp_path, 1, **options)["fight_groups"]
        saved = read_picks(tmp_path / WAVE)
        assert saved["batches"][0][0]["path"] != saved["batches"][1][0]["path"]
        assert first["unique_entries"] > first["picks"]["picked"]
        (tmp_path / WAVE / "summary.json").unlink()
        again = sample_fight_groups(Idle(), runner(policy), tmp_path, 1, **options)["fight_groups"]
    assert again["resumed"] == first["written"]
    assert again["entry_groups"] == first["entry_groups"]
    assert read_picks(tmp_path / WAVE) == saved
