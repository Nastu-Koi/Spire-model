"""Difficulty, evaluation reports and paired comparisons."""

import json

import pytest

from main.cli import main
from main.play.testing import vocabulary_for
from main.network.config import ModelConfig, TrainConfig
from main.play.evaluation import evaluate_runs, sign_test, wilson_interval
from main.network.model import PolicyNetwork
from main.env.protocol import CHARACTERS
from main.encoding.representation import observation
from main.play.rollout import RolloutRunner, write_run
from main.env.seeds import validate_evaluation_seeds
from main.play.testing import SyntheticEngine, demonstration
from main.env.seeds import split_group


def test_unfinished_runs_are_not_wins():
    runs = [dict(character=c, status="complete" if i == 0 else "unresolved", victory=i == 0, ascension=10)
            for c in CHARACTERS for i in range(10)]
    report = evaluate_runs(runs)
    # All six characters count, including unfinished attempts.
    assert report["equal_character_win_rate"] == pytest.approx(0.1)
    assert report["equal_character_completed_win_rate"] == 1.0
    assert report["equal_character_completion_rate"] == pytest.approx(0.1)
    assert report["comparable"] is False and report["ascensions"] == [10]
    assert report["characters"]["Silent"]["errors_or_unresolved"] == 9
    # The five characters pooled, with the uncertainty of the pooled rates.
    pooled = report["pooled"]
    assert (pooled["attempts"], pooled["wins"], pooled["win_rate"]) == (60, 6, 0.1)
    assert pooled["wilson_95"] == wilson_interval(6, 60)
    assert report["original_five"] == {"wins": 5, "attempts": 50, "win_rate": .1}
    assert pooled["acts_passed"] == [0, 0, 6] and pooled["act_pass_wilson_95"][2] == pooled["wilson_95"]
    assert report["characters"]["Silent"]["act_pass_wilson_95"] == [wilson_interval(0, 10)] * 2 + [wilson_interval(1, 10)]
    finished = evaluate_runs([dict(r, status="complete") for r in runs])
    assert finished["comparable"] is True
    assert finished["equal_character_win_rate"] == finished["equal_character_completed_win_rate"]


def climbing_run(character, stops, victory=False):
    """A finished run whose recorded decisions stood at `stops`: (act, floor) in play order."""
    def frame(act, floor):
        return {"public": {"entities": [
            {"entity_type": "player", "act": act, "floor": floor},
            # The map names its rows from zero.
            *({"entity_type": "map_node", "floor": row} for row in range((17, 16, 15)[act - 1])),
        ]}}

    passed = sorted({act for act, _ in stops if act < stops[-1][0]} | ({3} if victory else set()))
    return dict(
        character=character, status="complete", victory=victory, ascension=0,
        macros=[{"steps": [{"frame": frame(*stop)}]} for stop in stops[:-1]],
        environment_actions=[{"frame": frame(*stops[-1])}],
        ledger={"bosses": [act for act in passed if not (victory and act == 3)],
                "components": {"combat": 0.0, "boss": float(sum(act for act in passed if act < 3)),
                               "victory": 5.0 if victory else 0.0}},
    )


def test_reports_how_far_finished_runs_climbed():
    runs = []
    for c in CHARACTERS:
        runs += [
            climbing_run(c, [(1, 1), (1, 9)]),
            # Floors count across acts: the whole first act, then five of the second.
            climbing_run(c, [(1, 17), (2, 0), (2, 5)]),
            climbing_run(c, [(1, 17), (2, 16), (3, 15)]),
            climbing_run(c, [(1, 17), (2, 16), (3, 15)], victory=True),
            dict(climbing_run(c, [(1, 1), (1, 3)]), status="unresolved"),
        ]
    report = evaluate_runs(runs)
    silent = report["characters"]["Silent"]
    # A defeat at the last boss and a win stand on the same floor; only the defeat is a death.
    assert silent["death_floors"] == [[9, 1], [22, 1], [48, 1]]
    assert silent["mean_floor"] == pytest.approx((9 + 22 + 48 + 48) / 4)
    # The win was confirmed by the run's end, not by a boss event: the act is passed all the same.
    assert silent["acts_passed"] == [3, 2, 1]
    assert silent["act_pass_rates"] == pytest.approx([3 / 5, 2 / 5, 1 / 5])
    assert silent["mean_score"] == pytest.approx((0 + 1 + 3 + 8) / 4)
    assert report["act_floors"] == [17, 16, 15]
    assert report["equal_character_act_pass_rates"] == pytest.approx([0.6, 0.4, 0.2])
    assert report["equal_character_act_pass_rates"][2] == pytest.approx(report["equal_character_win_rate"])
    assert report["equal_character_mean_floor"] == pytest.approx(31.75)
    assert report["equal_character_mean_score"] == pytest.approx(3.0)
    # Runs that recorded no decisions say nothing about floors; the wins are still counted.
    bare = evaluate_runs([dict(character=c, status="complete", victory=True) for c in CHARACTERS])
    assert bare["act_floors"] == [] and bare["equal_character_mean_floor"] is None
    assert bare["characters"]["Regent"]["death_floors"] == []
    assert bare["characters"]["Regent"]["acts_passed"] == [0, 0, 1]


def test_runs_are_read_once_so_they_can_come_one_at_a_time():
    runs = [climbing_run(c, stops, victory) for c in CHARACTERS for stops, victory in (
        ([(1, 1), (1, 9)], False), ([(1, 17), (2, 16), (3, 15)], True))]
    runs.append(dict(climbing_run("Silent", [(1, 1), (1, 3)]), status="unresolved"))
    read = []

    def one_at_a_time():
        for run in runs:
            read.append(run["character"])
            yield run

    assert evaluate_runs(one_at_a_time()) == evaluate_runs(runs)
    assert len(read) == len(runs)
    assert evaluate_runs(iter(()))["comparable"] is False


def test_rollouts_play_the_configured_ascension():
    with pytest.raises(ValueError):
        TrainConfig(ascension=11)
    config = ModelConfig.tiny()
    runs = [demonstration(c, "ascension", 4, 2) for c in CHARACTERS]
    vocabulary = vocabulary_for(runs, config)
    runner = RolloutRunner(PolicyNetwork(config), vocabulary, ascension=4)
    trace = runner.run(SyntheticEngine(4, 2), "Ironclad", "ascension-rollout")
    assert trace["ascension"] == 4 and trace["contract"]["fixed_ascension"] == 4
    assert evaluate_runs([trace])["ascensions"] == [4]


def test_ascension_on_the_player_is_model_input():
    frame = SyntheticEngine(4, 2).reset("Ironclad", "input")

    def digest(ascension):
        public = dict(frame["public"], entities=frame["public"]["entities"] + [
            dict(entity_type="player", ref="hero", character="IRONCLAD", ascension=ascension)])
        return observation(dict(frame, public=public)).digest

    assert digest(0) != digest(10)


def test_an_evaluation_seed_is_refused_however_training_recorded_it():
    queue = {c: [f"SEED{i}"] for i, c in enumerate(CHARACTERS)}
    assert validate_evaluation_seeds(queue, {"training_seeds": ["OTHER", split_group("OTHER")]}) is queue
    # A rollout is kept under its game seed, an independent sample under the seed's split group.
    for known in ("SEED0", " seedo ", split_group("SEED0"), split_group("seedo")):
        with pytest.raises(ValueError, match="overlaps"):
            validate_evaluation_seeds(queue, {"training_seeds": [known]})

    queue[CHARACTERS[1]] = ["seedo"]
    with pytest.raises(ValueError, match="unique"):
        validate_evaluation_seeds(queue, {})


def test_an_evaluation_may_be_of_some_characters_alone():
    alone = {"Defect": ["SEED0", "SEED1"]}
    assert validate_evaluation_seeds(alone, {"training_seeds": ["OTHER"]}) is alone
    assert validate_evaluation_seeds({"Defect": ["A"], "Silent": ["B"]}, {})
    for wrong in ({}, {"Defect": []}, {"Nobody": ["A"]}, {"Defect": "A"}, ["A"]):
        with pytest.raises(ValueError, match="nonempty seed list"):
            validate_evaluation_seeds(wrong, {})
    with pytest.raises(ValueError, match="overlaps"):
        validate_evaluation_seeds(alone, {"training_seeds": ["seedo"]})
    runs = [dict(character="Defect", status="complete", victory=i < 3, ascension=9) for i in range(10)]
    report = evaluate_runs(runs)
    # The report is of the characters played: their mean is the Defect's rate alone.
    assert list(report["characters"]) == ["Defect"] and report["equal_character_win_rate"] == pytest.approx(0.3)
    assert report["worst_character_win_rate"] == pytest.approx(0.3) and report["comparable"] is True
    assert report["equal_character_act_pass_rates"] == [0.0, 0.0, pytest.approx(0.3)]
    assert (report["pooled"]["attempts"], report["pooled"]["wins"]) == (10, 3) and report["ascensions"] == [9]


def test_sign_test_counts_only_the_pairs_that_disagree():
    assert sign_test([1] * 8, [0] * 8) == {"pairs": 8, "first": 8, "second": 0, "only_first": 8,
                                           "only_second": 0, "p_value": 2 / 256}
    assert sign_test([0] * 8, [1] * 8)["p_value"] == sign_test([1] * 8, [0] * 8)["p_value"]
    assert sign_test([1, 0, 1], [1, 0, 1]) == {"pairs": 3, "first": 2, "second": 2, "only_first": 0,
                                               "only_second": 0, "p_value": 1.0}
    assert sign_test([1, 1, 0, 0, 1], [0, 1, 1, 0, 1])["p_value"] == 1.0  # one each way
    assert sign_test([1] * 5 + [0] * 300, [0] * 305)["p_value"] == pytest.approx(0.0625)


def test_compare_pairs_two_evaluations_seed_by_seed(tmp_path, capsys):
    seeds = {c: [f"{c}-{i}" for i in range(3)] for c in CHARACTERS}

    def evaluation(name, won, reached_act_3, unfinished=()):
        directory = tmp_path / name
        write_run(directory / "metadata" / "seeds.json", seeds)
        for c in CHARACTERS:
            for i in range(3):
                stops = [(1, 17), (2, 16), (3, 15)] if i in reached_act_3 else [(1, 17), (2, 5)]
                run = dict(climbing_run(c, stops, victory=i in won), seed=f"{c}-{i}", ascension=0)
                if (c, i) in unfinished:
                    run = dict(run, status="unresolved", victory=None)
                write_run(directory / f"{c}-{i}.json", run)
        return directory

    first = evaluation("first", won={0}, reached_act_3={0, 1})
    second = evaluation("second", won={0, 1}, reached_act_3={0, 1, 2}, unfinished={("Silent", 2)})
    assert main(["compare", str(first), str(second), "--head", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    whole, head = report["evaluations"][1]["report"], report["evaluations"][1]["head"]
    assert whole["pooled"]["wins"] == 12 and whole["comparable"] is False
    assert head["seeds_per_character"] == 1 and head["report"]["pooled"] == dict(
        attempts=6, wins=6, win_rate=1.0, wilson_95=wilson_interval(6, 6), acts_passed=[6, 6, 6],
        act_pass_rates=[1.0, 1.0, 1.0], act_pass_wilson_95=[wilson_interval(6, 6)] * 3)
    paired = report["paired"]
    assert paired["pairs"] == 18 and paired["unpaired"] == {"first": 0, "second": 0}
    assert paired["comparable_pairs"] == 17 and paired["infrastructure_failures"] == 1
    assert paired["win"] == {"pairs": 17, "first": 6, "second": 12, "only_first": 0, "only_second": 6, "p_value": 0.03125}
    # The unfinished run is excluded from comparable paired sign tests rather than counted as a paired loss.
    assert paired["act_1_passed"] == {"pairs": 17, "first": 17, "second": 17, "only_first": 0, "only_second": 0, "p_value": 1.0}
    assert paired["act_2_passed"] == {"pairs": 17, "first": 12, "second": 17, "only_first": 0, "only_second": 5, "p_value": 0.0625}
    assert paired["head"]["seeds_per_character"] == 1 and paired["head"]["win"]["pairs"] == 6
    assert paired["head"]["win"]["p_value"] == 1.0 and paired["head"]["act_2_passed"]["only_second"] == 0
    # One evaluation reports alone; a missing run is an error, not a silent gap.
    assert main(["compare", str(first)]) == 0
    alone = json.loads(capsys.readouterr().out)
    assert "paired" not in alone and alone["evaluations"][0]["runs"] == 18
    (first / "Defect-1.json").unlink()
    assert main(["compare", str(first)]) == 1
    assert "missing" in capsys.readouterr().err


def test_a10_report_distinguishes_reaching_the_chain_from_winning_each_fight():
    runs = []
    for result in ([], ["loss"], ["win", "loss"], ["win", "win"]):
        wins = result == ["win", "win"]
        stops = [(1, 1), (2, 10), (3, 14)] if result else [(1, 1)]
        runs.append(dict(climbing_run("Fool", stops, victory=wins), ascension=10, third_act_boss_results=result))
    report = evaluate_runs(runs)
    for view in (report["pooled"], report["characters"]["Fool"]):
        assert view["act_arrivals"] == [4, 3, 3]
        assert view["third_act_double_boss"] == dict(first_entries=3, second_entries=2, wins=1,
                                                   win_rate=1/3, second_win_rate=.5)
    assert report["original_five"]["attempts"] == 0


def test_formal_pairing_uses_all_three_weights_and_only_retries_missing_games(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from main.network import checkpoint
    from main.play import evaluation, rollout, sampling

    seeds = {c: [format(i * 100 + j + 1, "08X") for j in range(100)] for i, c in enumerate(CHARACTERS)}
    seed_path = tmp_path / "fixture-seeds.json"
    seed_path.write_text(json.dumps(seeds))
    monkeypatch.setattr(checkpoint, "load_model", lambda ck, device, weights:
                        (str(ck) + weights, SimpleNamespace(digest="vocab"), {"progress":{"policy_version":1}}))
    monkeypatch.setattr(rollout, "RolloutRunner", lambda model, vocab, **kw: SimpleNamespace(digest=model))
    calls = []
    class Pool:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def collect(self, runner, jobs, *, sample, layout):
            assert not sample and layout == rollout.SUMMARY_RUNS
            calls.append((runner.digest, len(jobs)))
            for c, seed, target in jobs:
                record = climbing_run(c, [(1, 1)])
                rollout.write_run(target, dict(record, seed=seed, ascension=10, policy_digest=runner.digest,
                                               third_act_boss_results=[], policy_macros=31))
    monkeypatch.setattr(sampling, "Samplers", Pool)
    settings = SimpleNamespace(dev_seeds=seed_path, engine_root=None, max_steps=100, workers=1, processes=1)
    path = tmp_path / "formal"
    result = evaluation.compare_a10_checkpoints(path, "initial", "trained", "cpu", settings)
    assert calls == [("initialraw",600), ("trainedraw",600), ("trainedema",600)]
    assert result["evaluations"]["ema"]["pooled"]["attempts"] == 600
    for pair in result["paired"].values():
        assert pair["pairs"] == 600 and pair["original_five"]["pairs"] == 500
    (path / "ema/Fool-7.json").unlink()
    evaluation.compare_a10_checkpoints(path, "initial", "trained", "cpu", settings)
    assert calls[-1] == ("trainedema",1) and len(calls) == 4
