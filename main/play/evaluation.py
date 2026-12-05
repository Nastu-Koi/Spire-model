"""Evaluation reports: the win rates of played runs, and two evaluations of the same seeds
set against each other."""

import json
import math
from pathlib import Path

from main.env.protocol import CHARACTERS, FROZEN_CHARACTERS
from main.env.seeds import canonical
from main.play.rollout import climbed, stand


def _progress_metrics(tally):
    if not tally["chain_records"]:
        return {}
    attempts = tally["attempts"]
    reached = tally["act_arrivals"]
    first, second, wins = tally["chain"]
    return dict(act_arrivals=reached, act_arrival_rates=[n / attempts for n in reached] if attempts else None,
                third_act_double_boss=dict(first_entries=first, second_entries=second, wins=wins,
                                           win_rate=wins / first if first else None,
                                           second_win_rate=wins / second if second else None))


def _combined_progress(tallies):
    rows = list(tallies)
    return _progress_metrics(dict(attempts=sum(t["attempts"] for t in rows),
                                  chain_records=sum(t["chain_records"] for t in rows),
                                  act_arrivals=[sum(t["act_arrivals"][i] for t in rows) for i in range(3)],
                                  chain=[sum(t["chain"][i] for t in rows) for i in range(3)]))


def wilson_interval(wins, n, z=1.96):
    """The Wilson score interval of a proportion; None without attempts."""
    if not n:
        return None
    rate = wins / n
    center = (rate + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def climb(run):
    """Where a run stood: the furthest floor of each act it entered, and how many
    floors those acts have. A run records it over every decision it played (`climb`,
    with the acts as JSON keys); one from before that is read from the frames it
    kept. Both are empty when the frames do not say."""
    if "climb" in run:
        stored = run["climb"]
        if isinstance(stored, dict):
            return ({int(act): floor for act, floor in stored["reached"].items()},
                    {int(act): length for act, length in stored["lengths"].items()})
        return stored
    frames = [step["frame"] for macro in run.get("macros", ()) for step in macro.get("steps", ())]
    frames += [action["frame"] for action in run.get("environment_actions", ())]
    return climbed(map(stand, frames))


class RunTally:
    """Win rates over every attempt: a run that did not finish is not a win.

    The rate among finished runs is reported beside it, and `comparable` says
    whether every attempt finished; only then do the two agree and can reports
    be set against each other.

    Beside the wins stands how far the finished runs got: the acts they passed,
    the reward they were paid, and the floor each defeat stopped at, counted across
    acts. A win is far rarer than a floor climbed, so these move before it does.

    Runs are added one at a time and nothing of a run is kept but what it adds to
    the report: an evaluation is more runs than memory holds, so they are passed
    from where they were written, and one pass can feed several tallies.
    """

    def __init__(self):
        self.tallies = {
            character: {"attempts": 0, "complete": 0, "wins": 0, "passed": [0, 0, 0],
                        "scores": [], "floors": [], "deaths": {}, "act_arrivals": [0, 0, 0], "chain": [0, 0, 0],
                        "chain_records": 0}
            for character in CHARACTERS
        }
        self.act_floors, self.ascensions = {}, set()
        self.attempts = self.unfinished = 0

    def add(self, run):
        self.attempts += 1
        self.unfinished += run["status"] != "complete"
        if "ascension" in run:
            self.ascensions.add(run["ascension"])
        tally = self.tallies.get(run["character"])
        if tally is None:
            return
        tally["attempts"] += 1
        if run["status"] != "complete":
            return
        tally["complete"] += 1
        tally["wins"] += run.get("victory", False)
        ledger = run.get("ledger", {})
        # The last act is passed by winning the run, whichever event confirmed it.
        for act in set(ledger.get("bosses", ())) | ({3} if run.get("victory") else set()):
            tally["passed"][act - 1] += 1
        if "components" in ledger:
            tally["scores"].append(sum(ledger["components"].values()))
        reached, lengths = climb(run)
        for act in reached:
            tally["act_arrivals"][act - 1] += 1
        if "third_act_boss_results" in run:
            tally["chain_records"] += 1
            results = run["third_act_boss_results"]
            tally["chain"][0] += len(results) >= 1
            tally["chain"][1] += len(results) >= 2
            tally["chain"][2] += len(results) == 2 and all(result == "win" for result in results)
        for act, length in lengths.items():
            self.act_floors[act] = max(self.act_floors.get(act, 0), length)
        if reached:
            floor = sum(reached.values())
            tally["floors"].append(floor)
            if not run.get("victory"):
                tally["deaths"][floor] = tally["deaths"].get(floor, 0) + 1

    def report(self):
        report = {}
        for character, tally in self.tallies.items():
            total, n, wins = tally["attempts"], tally["complete"], tally["wins"]
            if not total:
                continue  # a character the evaluation's seeds did not name
            scores, floors, deaths = tally["scores"], tally["floors"], tally["deaths"]
            report[character] = {
                "attempts": total,
                "complete": n,
                "wins": wins,
                "win_rate": wins / total if total else None,
                "wilson_95": wilson_interval(wins, total),
                "completed_win_rate": wins / n if n else None,
                "completion_rate": n / total if total else None,
                "errors_or_unresolved": total - n,
                "acts_passed": tally["passed"],
                "act_pass_rates": [count / total for count in tally["passed"]] if total else None,
                "act_pass_wilson_95": [wilson_interval(count, total) for count in tally["passed"]],
                "mean_score": sum(scores) / len(scores) if scores else None,
                "mean_floor": sum(floors) / len(floors) if floors else None,
                # [floor, runs] for the finished runs that were lost, floors counted across acts.
                "death_floors": [[floor, deaths[floor]] for floor in sorted(deaths)],
                **_progress_metrics(tally),
            }

        def mean(key):
            # Over the characters played: all five, or the characters a run is about.
            values = [x[key] for x in report.values()]
            return sum(values) / len(values) if values and all(v is not None for v in values) else None

        rates = [x["win_rate"] for x in report.values()]
        passes = [x["act_pass_rates"] for x in report.values()]
        attempts = sum(x["attempts"] for x in report.values())
        wins = sum(x["wins"] for x in report.values())
        passed = [sum(acts) for acts in zip(*(x["acts_passed"] for x in report.values()))]
        original = [report[c] for c in FROZEN_CHARACTERS if c in report]
        original_attempts = sum(r["attempts"] for r in original)
        original_wins = sum(r["wins"] for r in original)
        return {
            "original_five": {"attempts": original_attempts, "wins": original_wins,
                              **_combined_progress(self.tallies[c] for c in FROZEN_CHARACTERS),
                              "win_rate": original_wins / original_attempts if original_attempts else None},
            "characters": report,
            "ascensions": sorted(self.ascensions),
            "comparable": bool(self.attempts) and not self.unfinished,
            "equal_character_win_rate": mean("win_rate"),
            "worst_character_win_rate": min(rates) if rates and all(r is not None for r in rates) else None,
            "equal_character_completed_win_rate": mean("completed_win_rate"),
            "equal_character_completion_rate": mean("completion_rate"),
            "equal_character_act_pass_rates": (
                [sum(act) / len(passes) for act in zip(*passes)] if passes and all(p is not None for p in passes)
                else None
            ),
            "equal_character_mean_score": mean("mean_score"),
            "equal_character_mean_floor": mean("mean_floor"),
            # All attempts of the characters played together, with the uncertainty of
            # their rates. With equal attempts per character, as a round assigns them, the
            # pooled rates are the equal-character rates.
            "pooled": {
                **_combined_progress(self.tallies.values()),
                "attempts": attempts,
                "wins": wins,
                "win_rate": wins / attempts if attempts else None,
                "wilson_95": wilson_interval(wins, attempts),
                "acts_passed": passed,
                "act_pass_rates": [count / attempts for count in passed] if attempts else None,
                "act_pass_wilson_95": [wilson_interval(count, attempts) for count in passed],
            },
            # Floors of acts 1, 2, ... as far as any finished run entered them.
            "act_floors": [self.act_floors.get(act) for act in range(1, max(self.act_floors, default=0) + 1)],
        }


def evaluate_runs(runs):
    """The report of `RunTally` over `runs`, which are read once, one at a time."""
    tally = RunTally()
    for run in runs:
        tally.add(run)
    return tally.report()


def outcome(run):
    """What a run came to, for setting it against the same seed of another evaluation:
    whether it finished, won and passed each act. A run that did not finish won and
    passed nothing, as the win rate over attempts counts it."""
    complete = run.get("status") == "complete"
    victory = bool(complete and run.get("victory"))
    bosses = set(run.get("ledger", {}).get("bosses", ())) if complete else set()
    return {"complete": complete, "win": victory,
            "acts_passed": [1 in bosses, 2 in bosses, 3 in bosses or victory]}


def sign_test(first, second):
    """The two-sided exact sign test of paired yes/no outcomes: `first` and `second`
    are the outcomes of the same seeds in two evaluations, in the same order. Only the
    pairs that disagree count; the p-value is the chance of a split at least this
    uneven when either side is equally likely to win a disagreement."""
    only_first = sum(bool(a) and not b for a, b in zip(first, second))
    only_second = sum(bool(b) and not a for a, b in zip(first, second))
    n = only_first + only_second
    if n:
        tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1))
        p_value = min(1.0, 2 * tail / 2**n)
    else:
        p_value = 1.0
    return {"pairs": len(first), "first": sum(map(bool, first)), "second": sum(map(bool, second)),
            "only_first": only_first, "only_second": only_second, "p_value": p_value}


PAIRED_OUTCOMES = {
    "win": lambda outcome: outcome["win"],
    "act_1_passed": lambda outcome: outcome["acts_passed"][0],
    "act_2_passed": lambda outcome: outcome["acts_passed"][1],
}


def paired_comparison(first, second):
    """Two evaluations set against each other seed by seed. `first` and `second` map
    (character, seed) to `outcome`s; over the seeds both played, the sign test of
    winning and of passing the first two acts. Seeds only one of them played are
    counted and left out."""
    keys = sorted(set(first) & set(second))
    report = {"pairs": len(keys),
              "unpaired": {"first": len(first) - len(keys), "second": len(second) - len(keys)}}
    for key in keys:
        if first[key]["ascension"] != second[key]["ascension"]:
            raise ValueError(f"Evaluation ascension mismatch for {key}")
    comparable = [key for key in keys if first[key]["complete"] and second[key]["complete"]]
    report.update(comparable_pairs=len(comparable), infrastructure_failures=len(keys) - len(comparable))
    for name, pick in PAIRED_OUTCOMES.items():
        report[name] = sign_test([pick(first[key]) for key in comparable], [pick(second[key]) for key in comparable])
    return report


def evaluation_runs(directory):
    """The runs of an evaluation directory as `collect_round` wrote it, one at a time in
    the order of its seed assignment: (character, index, seed, run)."""
    directory = Path(directory)
    seeds = json.loads((directory / "metadata" / "seeds.json").read_text())
    for character in CHARACTERS:
        for index, seed in enumerate(seeds.get(character, [])):
            path = directory / f"{character}-{index}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Evaluation is missing its run {path}")
            yield character, index, str(seed), json.loads(path.read_text())


def summarize_evaluation(directory, head=60):
    """The report of an evaluation and of its first `head` seeds of every character, in
    one pass over its runs; with the outcome of every run keyed by (character, seed),
    for pairing."""
    whole, first = RunTally(), RunTally()
    outcomes = {}
    for character, index, seed, run in evaluation_runs(directory):
        key = character, canonical(seed)
        if (run.get("character") != character or run.get("seed") is None
                or canonical(run["seed"]) != key[1] or type(run.get("ascension")) is not int):
            raise ValueError(f"Evaluation run identity mismatch for {key} in {directory}")
        if key in outcomes:
            raise ValueError(f"Duplicate evaluation seed for {key} in {directory}")
        whole.add(run)
        if index < head:
            first.add(run)
        outcomes[key] = dict(outcome(run), index=index, ascension=run["ascension"])
    summary = {"directory": str(directory), "runs": len(outcomes), "report": whole.report(),
               "head": {"seeds_per_character": head, "report": first.report()}}
    return summary, outcomes


def compare_evaluations(directories, head=60):
    """The reports of one or two evaluations, whole and over the first `head` seeds of
    every character; two are also paired seed by seed, whole and over the head."""
    if not 1 <= len(directories) <= 2:
        raise ValueError("Compare one evaluation, or two played on the same seeds")
    summaries, outcomes = [], []
    for directory in directories:
        summary, played = summarize_evaluation(directory, head)
        summaries.append(summary)
        outcomes.append(played)
    report = {"evaluations": summaries}
    if len(directories) == 2:
        first, second = outcomes
        if first.keys() != second.keys():
            raise ValueError("Evaluation character or seed assignments differ")
        report["paired"] = paired_comparison(first, second)
        report["paired"]["by_character"] = {
            character: paired_comparison(
                {key: row for key, row in first.items() if key[0] == character},
                {key: row for key, row in second.items() if key[0] == character},
            )
            for character in CHARACTERS if any(key[0] == character for key in first.keys() | second.keys())
        }
        report["paired"]["head"] = dict(
            seeds_per_character=head,
            **paired_comparison({key: value for key, value in first.items() if value["index"] < head},
                                {key: value for key, value in second.items() if value["index"] < head}))
    return report


def compare_a10_checkpoints(directory, starting, trained, device, settings, *, baseline="distilled"):
    """Run the three public, paired evaluations on the fixed six-character development set."""
    import time
    import torch
    from main.env.engine import AlphaEngine
    from main.env.seeds import validate_evaluation_seeds
    from main.network.checkpoint import load_model
    from main.play.native_pool import NativeSamplers, is_native_rust_engine
    from main.play.rollout import RolloutRunner, SUMMARY_RUNS, write_run
    from main.play.sampling import Samplers, bias_budget

    directory = Path(directory)
    seeds = json.loads(Path(settings.dev_seeds).read_text())
    if set(seeds) != set(CHARACTERS) or any(len(v) != 100 for v in seeds.values()):
        raise ValueError("Formal A10 comparison requires 100 fixed seeds per character")
    summaries, outcomes = {}, {}
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        for name, checkpoint, weights in ((baseline, starting, "raw"), ("raw", trained, "raw"), ("ema", trained, "ema")):
            model, vocabulary, manifest = load_model(checkpoint, device, weights=weights)
            validate_evaluation_seeds(seeds, manifest["progress"])
            validate_evaluation_seeds(seeds, {"training_seeds": manifest["progress"].get("validation_seeds", [])})
            runner = RolloutRunner(model, vocabulary, precision="no", version=manifest["progress"]["policy_version"],
                                   ascension=10, max_steps=settings.max_steps)
            path = directory / name
            identity = dict(policy_digest=runner.digest, vocabulary=vocabulary.digest, weights=weights,
                            max_steps=settings.max_steps, ascension=10, seeds=seeds)
            metadata = path / "metadata/contract.json"
            if metadata.exists() and json.loads(metadata.read_text()) != identity:
                raise ValueError(f"Formal evaluation input changed in {path}")
            write_run(metadata, identity)
            write_run(path / "metadata/seeds.json", seeds)
            todo = []
            for character, listed in seeds.items():
                for index, seed in enumerate(listed):
                    target = path / f"{character}-{index}.json"
                    if target.is_file():
                        saved = json.loads(target.read_text())
                        if (saved["policy_digest"], saved["character"], saved["seed"]) != (runner.digest, character, str(seed)):
                            raise ValueError(f"Formal evaluation trajectory identity changed in {target}")
                        if saved["status"] == "complete":
                            continue
                    todo.append((character, seed, target))
            timing = path / "metadata/timing.json"
            elapsed = json.loads(timing.read_text()) if timing.exists() else dict(seconds=0., decisions=0)
            if todo:
                start = time.monotonic()
                with (
                    NativeSamplers(
                        model,
                        vocabulary,
                        engines=settings.workers,
                        processes=settings.processes,
                        bias_budget=bias_budget(model.config),
                    )
                    if is_native_rust_engine(settings.engine_root)
                    else Samplers(
                        lambda: AlphaEngine(root=settings.engine_root),
                        model,
                        vocabulary,
                        engines=settings.workers,
                        processes=settings.processes,
                    )
                ) as pool:
                    pool.collect(runner, todo, sample=False, layout=SUMMARY_RUNS)
                elapsed["seconds"] += time.monotonic() - start
                elapsed["decisions"] += sum(json.loads(job[2].read_text())["policy_macros"] for job in todo)
                write_run(timing, elapsed)
            summary, played = summarize_evaluation(path)
            report = summary["report"]
            if not report["comparable"] or report["pooled"]["attempts"] != 600:
                raise ValueError(f"Incomplete native games in {path}; resume to retry the affected seeds")
            report.update(weights=weights, policy_digest=runner.digest,
                          decisions_per_second=elapsed["decisions"] / elapsed["seconds"] if elapsed["seconds"] else None)
            summaries[name], outcomes[name] = report, played
            write_run(path / "report.json", report)
            del runner, model
    finally:
        torch.set_float32_matmul_precision(old_precision)
    pairs = {}
    for a, b in ((baseline, "raw"), (baseline, "ema"), ("raw", "ema")):
        pair = paired_comparison(outcomes[a], outcomes[b])
        pair["original_five"] = paired_comparison(*({key: v for key, v in outcomes[name].items()
                                                     if key[0] in FROZEN_CHARACTERS} for name in (a, b)))
        pairs[f"{a}_vs_{b}"] = pair
    report = dict(precision="fp32", sampling="argmax", evaluations=summaries, paired=pairs)
    write_run(directory / "report.json", report)
    return report
