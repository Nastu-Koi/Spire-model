"""A training round's wave of runs (`iterate.sample_runs`, `main.play.groups`), and segments
of runs that stop at an act or go on from a save."""

from collections import Counter

import pytest
import torch

from main.data.index import read_index
from main.data.shards import RunShards, validate_run
from main.env.control import policy_macros
from main.env.protocol import CHARACTERS, ProtocolError
from main.iterate import WAVE, NO_ACT, sample_runs
from main.learn.segments import read_waves
from main.network.policy import prepare_replay
from main.play import digests
from main.play.groups import groups_summary, start_jobs
from main.play.rollout import RolloutRunner, stand
from main.play.sampling import Samplers
from main.tests.journeys import TEMPERATURES, Journey, learner

ROOMS, ACTS = 6, 2  # three acts of two rooms
SEEDS = {character: [f"{character}-seed"] for character in CHARACTERS}


def engine():
    return Journey(4, 2, rooms=ROOMS, acts=ACTS)


def runner(policy, iteration=0):
    return RolloutRunner(policy.model, policy.vocabulary, version=policy.policy_version, precision="no",
                         ascension=0, temperatures=TEMPERATURES, iteration=iteration)


def play_round(policy, directory, *, played=None, seeds=SEEDS, fight_entries=False, ascensions=None, engines=4):
    """A round of whole runs of `seeds` on synthetic engines, as an outside round plays them."""
    with Samplers(engine, policy.model, policy.vocabulary, engines=engines, processes=2) as pool:
        return sample_runs(pool, played or runner(policy), seeds, directory, ascensions, fight_entries)


def frames(run):
    return [step["frame"] for macro in run["macros"] for step in macro["steps"]]


def test_a_segment_stops_at_the_act_and_the_next_goes_on_from_its_save():
    policy = learner()
    played = runner(policy)
    first = played.run(engine(), "Ironclad", "seed", until_act=2, run_id="Ironclad:seed:act1-0",
                       group="Ironclad:seed:act1")
    assert first["status"] == "complete" and first["outcome"] == "reached" and first["victory"] is None
    assert first["reached_act"] == 2 and first["segment"] == {"resumed": False, "until_act": 2}
    assert first["run_id"] == "Ironclad:seed:act1-0" and first["group"] == "Ironclad:seed:act1"
    # The first decision of the second act is not part of the segment; the save stands there.
    assert frames(first) and all(stand(frame)[0] == 1 for frame in frames(first))
    assert first["save"]["at"] == "act" and first["save"]["save"]["room"] == ACTS
    validate_run(first, on_policy=True)

    second = played.run(engine(), "Ironclad", "seed", resume=first["save"], until_act=3,
                        run_id="Ironclad:seed:act1-0:act2-0", group="Ironclad:seed:act1-0:act2")
    assert second["segment"] == {"resumed": True, "until_act": 3} and second["outcome"] == "reached"
    assert second["reached_act"] == 3 and second["save"]["save"]["room"] == 2 * ACTS
    assert stand(frames(second)[0]) == (2, 1, None) and all(stand(frame)[0] == 2 for frame in frames(second))
    validate_run(second, on_policy=True)

    last = played.run(engine(), "Ironclad", "seed", resume=second["save"], run_id="Ironclad:seed:act1-0:act2-0:act3-0",
                      group="Ironclad:seed:act1-0:act2-0:act3")
    assert last["segment"] == {"resumed": True, "until_act": None} and last["outcome"] in ("win", "loss")
    assert last["victory"] is (last["outcome"] == "win")
    assert stand(frames(last)[0]) == (3, 1, None) and all(stand(frame)[0] == 3 for frame in frames(last))
    assert "save" not in last
    validate_run(last, on_policy=True)


def test_a_segment_is_played_at_its_own_ascension_and_goes_on_at_its_saves():
    policy = learner()
    played = runner(policy)  # the runner's own ascension is 0
    first = played.run(engine(), "Ironclad", "seed", until_act=2, run_id="Ironclad:seed:act1-0",
                       group="Ironclad:seed:act1", ascension=5)
    assert first["ascension"] == 5 and all(frame["contract"]["fixed_ascension"] == 5 for frame in frames(first))
    validate_run(first, on_policy=True)
    second = played.run(engine(), "Ironclad", "seed", resume=first["save"], until_act=3, ascension=5,
                        run_id="Ironclad:seed:act1-0:act2-0", group="Ironclad:seed:act1-0:act2")
    assert second["ascension"] == 5 and all(frame["contract"]["fixed_ascension"] == 5 for frame in frames(second))
    validate_run(second, on_policy=True)
    # A save goes on at the ascension it was written at, not at another one asked for.
    other = played.run(engine(), "Ironclad", "seed", resume=first["save"], until_act=3, ascension=3,
                       run_id="Ironclad:seed:act1-0:act2-1", group="Ironclad:seed:act1-0:act2")
    assert other["status"] == "error" and "ascension" in other["error"]
    with pytest.raises(ValueError, match="Ascension"):
        played.run(engine(), "Ironclad", "seed", until_act=2, ascension=11, run_id="x", group="x")
    # Without one the run is at the runner's.
    plain = played.run(engine(), "Ironclad", "seed", until_act=2, run_id="Ironclad:seed:act1-1", group="Ironclad:seed:act1")
    assert plain["ascension"] == 0


def test_a_run_without_an_outcome_is_only_a_segment_that_reached_its_act():
    policy = learner()
    first = runner(policy).run(engine(), "Silent", "seed", until_act=2, run_id="x", group="g")
    bogus = dict(first)
    del bogus["segment"]
    with pytest.raises(ProtocolError):
        validate_run(bogus, on_policy=True)


def test_a_rounds_jobs_are_whole_runs_named_by_their_seed():
    jobs = start_jobs({c: [f"{c}-1"] for c in CHARACTERS}, 1, WAVE, ("act", NO_ACT))
    assert len(jobs) == 6
    character, spec, _ = jobs[1]
    assert spec == dict(seed=f"{character}-1", run_id=f"{character}:{character}-1:{WAVE}-0",
                        group=f"{character}:{character}-1:{WAVE}", until_act=NO_ACT)
    jobs = start_jobs({"Ironclad": ["s"]}, 1, WAVE, ("act", NO_ACT), {"Ironclad": {"s": 7}})
    assert jobs[0][1]["ascension"] == 7


def test_a_round_writes_one_wave_of_whole_runs_with_their_digest(tmp_path):
    policy = learner()
    directory = tmp_path / "round"
    summary = play_round(policy, directory)
    assert groups_summary(directory) == summary and summary["waves"] == [WAVE] and summary["channels"]
    wave = summary[WAVE]
    assert wave["written"] == len(CHARACTERS) and sum(wave["outcomes"].values()) == len(CHARACTERS)
    assert set(wave["outcomes"]) <= {"win", "loss"} and not wave["failed"]
    rows = list(read_index(directory / WAVE))
    assert sorted(row["run_id"] for row in rows) == sorted(f"{c}:{c}-seed:{WAVE}-0" for c in CHARACTERS)
    # The digest holds every run's decisions, as the shards do.
    segments = read_waves(directory, [WAVE])[WAVE]
    runs = [run for window in RunShards(directory / WAVE).windows(shards=8) for run in window]
    assert Counter(s.run_id for s in segments) == Counter(run["run_id"] for run in runs)
    for segment, run in zip(sorted(segments, key=lambda s: s.run_id), sorted(runs, key=lambda r: r["run_id"])):
        assert [d.index for d in segment.decisions] == [
            index for index, macro in enumerate(run["macros"]) if macro in list(policy_macros(run))]
        assert segment.outcome == run["outcome"]
        validate_run(run, on_policy=True)


def test_a_round_plays_each_run_at_its_seeds_ascension(tmp_path):
    policy = learner()
    levels = {character: {f"{character}-seed": number} for number, character in enumerate(CHARACTERS)}
    summary = play_round(policy, tmp_path / "round", ascensions=levels)
    runs = [run for window in RunShards(tmp_path / "round" / WAVE).windows(shards=8) for run in window]
    assert {run["character"]: run["ascension"] for run in runs} == {c: n for n, c in enumerate(CHARACTERS)}
    assert sum(entry["written"] for entry in summary[WAVE]["by_ascension"].values()) == len(CHARACTERS)


def test_outside_gae_reuses_sampled_values_and_replays_only_missing_macros(tmp_path):
    from dataclasses import replace
    from main.iterate import Driver, Settings
    from main.learn import advantage
    from main.learn.value import Values
    from main.network.config import ModelConfig

    policy = learner(model_config=replace(ModelConfig.tiny(), asymmetric_value=False))
    with torch.no_grad():
        policy.model.value_head.output.weight.normal_(std=0.1)
    driver = Driver(tmp_path, Settings(checkpoint="test"), checkpoints=tmp_path / "policies")
    driver.learner = policy
    driver.value_vocabulary = policy.vocabulary
    driver.values = Values(tmp_path / "value.pt", policy.model, policy.config, "cpu")
    wave = driver.wave(0)
    play_round(policy, wave.parent, played=driver.runner(0, greedy_fights=True),
               seeds={"Ironclad": ["seed"]})
    shards = RunShards(wave)
    (run,) = next(shards.windows())
    (segment,) = driver.segments(0)
    replayed = driver.values.read(shards, policy.vocabulary)
    for d in segment.decisions:
        assert d.sampled_value == run["macros"][d.index]["sampled_value"]
        assert d.sampled_value == pytest.approx(replayed[segment.run_id, d.index], abs=1e-5)
    assert all("sampled_value" not in m for m in run["macros"] if m["fight"] is not None)

    before = policy.model.encoder_calls
    driver.advantages(0)
    assert policy.model.encoder_calls == before
    expected = advantage.read([wave])
    # Mix a historical decision with cached ones. A real zero baseline must survive.
    first, second, *_ = segment.decisions
    first.sampled_value = None
    second.sampled_value = 0.0
    rows = []
    hook = policy.model.value_head.register_forward_pre_hook(lambda _, args: rows.append(len(args[0])))
    try:
        driver.advantages(0)
    finally:
        hook.remove()
    assert rows == [1]
    result = advantage.read([wave])
    assert result[segment.run_id, first.index] == pytest.approx(expected[segment.run_id, first.index], abs=1e-5)
    assert result[segment.run_id, second.index] == (1 if segment.outcome == "win" else -1)


def test_a_run_keeps_the_distribution_each_of_its_decisions_was_drawn_from(tmp_path):
    policy = learner()
    summary = play_round(policy, tmp_path / "round")
    assert summary["distributions"] and summary[WAVE]["distributions"]
    shards = RunShards(tmp_path / "round" / WAVE)
    macros = [macro for window in shards.windows(shards=8) for run in window for macro in policy_macros(run)]
    for macro in macros:
        for step in macro["steps"]:
            candidates = step["frame"]["legal"]["candidates"]
            if step["forced"]:
                assert "log_probs" not in step
                continue
            # Every candidate's log-probability at the temperature it was drawn at: the
            # chosen one's is what the macro-action's own sums.
            assert len(step["log_probs"]) == len(candidates)
            chosen = [c["candidate_ref"] for c in candidates].index(step["candidate_ref"])
            if len(macro["steps"]) == 1:
                assert step["log_probs"][chosen] == pytest.approx(macro["old_log_prob"], abs=1e-5)
    # Replayed, they are the distributions the policy gives the same decisions again.
    prepared = prepare_replay(policy.vocabulary, [macro["steps"] for macro in macros])
    with torch.no_grad():
        again = policy.model.decision_log_probs(prepared, [macro["temperature"] for macro in macros])
    assert torch.equal(torch.isinf(prepared.reference), ~prepared.masks)
    assert (prepared.reference - again)[prepared.masks].abs().max() < 1e-4


def greedy(policy, iteration=0):
    return RolloutRunner(policy.model, policy.vocabulary, version=policy.policy_version, precision="no",
                         ascension=0, temperatures=TEMPERATURES, iteration=iteration, greedy_fights=True)


def test_a_round_with_greedy_fights_keeps_no_frames_of_its_fights(tmp_path):
    policy = learner()
    directory = tmp_path / "round"
    summary = play_round(policy, directory, played=greedy(policy))
    assert summary["greedy_fights"] is True and summary["waves"] == [WAVE]
    for wave in summary["waves"]:
        # The round's decisions are those outside the fights, the fights' selections counted nowhere.
        assert summary[wave]["phases"] and "combat" not in summary[wave]["phases"]
        runs = [run for window_ in RunShards(directory / wave).windows(shards=8) for run in window_]
        frameless = 0
        for run in runs:
            assert run["greedy_fights"] is True
            fights = [macro for macro in run["macros"] if macro["fight"] is not None]
            # A fight's macro-actions keep their counts and how likely their play was,
            # with no temperature and no frames; the rest are the run's samples.
            assert fights and all("steps" not in macro and macro["temperature"] is None
                                  and 1 <= macro["branches"] <= macro["decisions"] for macro in fights)
            assert all(macro["fight"] is None and macro["temperature"] == TEMPERATURES["other"]
                       for macro in policy_macros(run))
            assert all(frame["public"]["phase"] != "combat" for frame in frames(dict(macros=list(policy_macros(run)))))
            frameless += len(fights)
        # The digest has a line for every decision kept, none of them in a fight, and
        # counts the fights' macro-actions it has none for.
        lines = list(digests.entries(directory / wave / digests.FILE))
        assert not any(decision[digests.FIELDS.index("fight")] for line in lines for decision in line["decisions"])
        assert sum(line["frameless"] for line in lines) == frameless > 0
