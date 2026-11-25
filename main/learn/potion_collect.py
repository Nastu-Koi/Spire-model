"""Collect current-policy post-fight opportunity labels, excluding the completed fight."""

import json
import time
from pathlib import Path
from collections import Counter
from main.play.potion_points import LAYOUT, PointEngine, read_point, branch_saves
from main.play.groups import read_save
from main.play.rollout import RolloutRunner, policy_digest
from main.learn import costs
from main.learn.potion_prices import features
from main.env.protocol import CHARACTERS
from main.env.seeds import canonical


def _fight_continuation_cost(row, no_potion_fee, *, actual_hp=False):
    if not row["died"] and costs.relief(row) == costs.RUN_ENDING:
        return 0.0
    return costs.cost(row, no_potion_fee, actual_hp=actual_hp).total


def continuation_cost(run, previous, *, actual_hp=False, branch=None):
    if run.get("status") != "complete":
        raise ValueError(
            f"Unfinished potion continuation {branch or run.get('run_id')} "
            f"({run.get('status')}): {run.get('error', 'no engine diagnostic')}"
        )
    no_potion_fee = costs.Prices(tiers=(0.0, 0.0, 0.0), final=(0.0, 0.0, 0.0))
    total = sum(
        _fight_continuation_cost(row, no_potion_fee, actual_hp=actual_hp)
        for row in run.get("fight_records", [])
    )
    if run.get("outcome") == "reached":
        state = run.get("cut_state")
        if not state:
            raise ValueError("Potion continuation lacks public boundary inventory")
        context = dict(
            kind="normal",
            act=state["act"],
            second_boss=False,
            ascension=run["ascension"],
            character=run["character"],
            entry_state=state,
        )
        total -= sum(previous.price(p, context) for p in state.get("potions", []))
    return total


def collect(
    learner, points, directory, previous, engine_factory, *, pairs=256, excluded=(),
    included=None, actual_hp=False, samplers=None,
):
    """A single potion per seed; replay prefix verification precedes both interventions."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    digest = policy_digest(learner.model)
    excluded = {canonical(s) for s in excluded}
    included = None if included is None else {canonical(s) for s in included}
    candidates = []
    frequency = Counter()
    for path in sorted(Path(points).glob("*.json.gz")):
        stem = path.name[:-8] if path.name.endswith(".json.gz") else ""
        parts = stem.split("-")
        if len(parts) >= 3 and parts[0] in CHARACTERS and parts[-1].isdigit():
            quick_seed = canonical("-".join(parts[1:-1]))
            if quick_seed in excluded or (included is not None and quick_seed not in included):
                continue
        point = read_point(path)
        seed = canonical(point["seed"])
        if seed in excluded or (included is not None and seed not in included) or not point.get("entry_state"):
            continue
        held = point["state"].get("potions", [])
        entry = point["entry_state"].get("potions", [])
        for slot, potion in enumerate(held):
            if potion in entry and potion not in costs.FIXED.free:
                candidates.append((point, slot, potion))
                frequency[potion] += 1
    candidates.sort(key=lambda item: (frequency[item[2]], item[0]["id"], item[1]))
    chosen = []
    seen = set()
    for point, slot, potion in candidates:
        key = canonical(point["seed"])
        if key not in seen:
            chosen.append((point, slot, potion))
            seen.add(key)
        if len(chosen) >= pairs:
            break
    by_id = {}
    pending = []
    began = time.monotonic()
    for point, slot, potion in chosen:
        label_path = directory / (point["id"] + ".json")
        if label_path.exists():
            label = json.loads(label_path.read_text())
            if label["policy_digest"] != digest:
                raise ValueError("Cached potion pair belongs to another policy")
            by_id[point["id"]] = label
        else:
            pending.append((point, slot, potion))

    def write_label(point, slot, potion, outputs):
        label_path = directory / (point["id"] + ".json")
        label = dict(
            seed=point["seed"],
            potion=potion,
            features=features(
                point["entry_state"], point["character"], point["ascension"]
            ),
            target=outputs[f"drop{slot}"] - outputs["keep"],
            policy_digest=digest,
            point=point["id"],
            branches=outputs,
        )
        temp = label_path.with_suffix(".tmp")
        temp.write_text(json.dumps(label, allow_nan=False))
        temp.replace(label_path)
        by_id[point["id"]] = label

    if pending and samplers is not None:
        jobs = []
        job_meta = []
        outputs_by_point = {point["id"]: {} for point, _, _ in pending}
        for point, slot, potion in pending:
            branches = branch_saves([point], directory / "branches")
            until_act = point["state"]["act"] + 1 if point["state"]["act"] < 3 else None
            for variant in ("keep", f"drop{slot}"):
                branch = next(b for b in branches if b["branch"] == variant)
                jobs.append((
                    point["character"],
                    dict(
                        seed=point["seed"],
                        run_id=f"{point['id']}:{variant}",
                        group=point["id"],
                        resume=branch["path"],
                        until_act=until_act,
                        ascension=point["ascension"],
                    ),
                    None,
                ))
                job_meta.append((point, slot, potion, variant))
        runner = RolloutRunner(
            learner.model,
            learner.vocabulary,
            precision="fp32",
            version=learner.policy_version,
            ascension=learner.config.ascension,
        )

        def arrived(index, run):
            point, slot, potion, variant = job_meta[index]
            outputs = outputs_by_point[point["id"]]
            outputs[variant] = continuation_cost(
                run, previous, actual_hp=actual_hp, branch=f"{point['id']}:{variant}"
            )
            if len(outputs) == 2:
                write_label(point, slot, potion, outputs)

        samplers.collect(runner, jobs, sample=False, on_run=arrived, layout=LAYOUT)
    else:
        for point, slot, potion in pending:
            branches = branch_saves([point], directory / "branches")
            outputs = {}
            for variant in ["keep", f"drop{slot}"]:
                branch = next(b for b in branches if b["branch"] == variant)
                with PointEngine(engine_factory(), points, ()) as engine:
                    runner = RolloutRunner(
                        learner.model,
                        learner.vocabulary,
                        precision="fp32",
                        ascension=point["ascension"],
                    )
                    run = runner.run(
                        engine,
                        point["character"],
                        point["seed"],
                        sample=False,
                        resume=read_save(branch["path"]),
                        until_act=(
                            point["state"]["act"] + 1 if point["state"]["act"] < 3 else None
                        ),
                        combat_frames=False,
                        fight_entries=True,
                        entry_saves=False,
                    )
                outputs[variant] = continuation_cost(
                    run, previous, actual_hp=actual_hp, branch=f"{point['id']}:{variant}"
                )
            write_label(point, slot, potion, outputs)
    results = [by_id[point["id"]] for point, _, _ in chosen]
    (directory / "collection.json").write_text(
        json.dumps(
            dict(
                pairs=len(results),
                requested=pairs,
                seconds=time.monotonic() - began,
                policy_digest=digest,
            ),
            indent=2,
        )
    )
    return results
