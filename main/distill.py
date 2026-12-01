"""Frozen-source DAgger distillation with concurrent detached value estimation."""

import gzip
import json
import math
import shutil
from pathlib import Path
from dataclasses import replace
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import count, islice
from contextlib import ExitStack
import threading
import time
import torch
from main.data.shards import RunShards
from main.data.index import INDEX, read_index
from main.env.protocol import ALPHA_GAME, CHARACTERS, FROZEN_CHARACTERS, ProtocolError
from main.env.seeds import round_seeds, excluded_seeds, split_group
from main.encoding.vocabulary import Vocabulary
from main.network.config import LearningRates, ModelConfig, TrainConfig
from main.network.model import PolicyNetwork
from main.network.checkpoint import archive_checkpoint
from main.learn.trainer import Learner
from main.learn.loader import start_replay_server, stream
from main.learn.value import Values, decisions, explained
from main.learn.combat_targets import warmup_targets
from main.env.value_boundaries import VALUE_TARGET_VERSION
from main.learn.segments import RETURNS
from main.learn.teachers import Teachers, FrozenTeacher, adapter_hash
from main.learn.distillation import LabeledPolicy, StudentBatches
from main.play.rollout import RolloutRunner, precision_context, policy_digest, _pack
from main.play.groups import WaveWriter, start_jobs, write_summary
from main.play.sampling import _handed
from main.env.engine import AlphaEngine

WAVE = "run"


def prune_distill_round(output, completed_round, *, keep=1):
    """Remove raw rollout/value shards from earlier completed distillation rounds,
    keeping summary.json and sampling-identity.json."""
    cutoff = completed_round - keep
    if cutoff < 1:
        return []
    removed = []
    for rdir in sorted(Path(output).glob("round-*")):
        if not rdir.is_dir():
            continue
        try:
            round_num = int(rdir.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        if round_num > cutoff:
            continue
        for child in list(rdir.iterdir()):
            if child.name not in ("summary.json", "sampling-identity.json", "report.json"):
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
                removed.append(child)
    return removed


def terms(logits, prepared):
    """Per-decision temperature-1 KL, agreement, and choice mask."""
    if prepared.teacher_reference is None:
        raise ProtocolError(
            "A decision kept no distribution; distillation needs every one"
        )
    legal = prepared.masks
    source = prepared.teacher_reference.float().log_softmax(-1)
    student = logits.float().log_softmax(-1)
    weight = source.exp()
    kl = torch.where(
        legal & (weight > 0), weight * (source - student), torch.zeros_like(student)
    ).sum(-1)
    choice = legal.sum(-1) > 1
    agree = (student.argmax(-1) == source.argmax(-1)) & choice
    return kl, agree, choice, student


TALLY = ("kl", "decisions", "agree", "choices")


class Distill:
    """`Learner.fit`'s objective: a macro-action's loss is the sum of its decisions' KL."""

    def __init__(self):
        self._seen, self._samples = None, 0

    def __call__(self, learner, prepared, micro):
        model = learner.model
        prepared = prepared.to(model.device)
        if any(item.temperature is None for item in micro):
            raise ProtocolError("A sampled macro-action has no temperature")
        with precision_context(model, learner.config.precision):
            logits = model._replay_scores(prepared)
        kl, agree, choice, student = terms(logits, prepared)
        macros = len(prepared.first)
        loss = kl.new_zeros(macros).index_add(0, prepared.owners, kl)
        entropy = -(student.exp() * student.masked_fill(~prepared.masks, 0)).sum(-1)
        entropy = entropy.new_zeros(macros).index_add(
            0, prepared.owners, entropy.detach()
        )
        counts = torch.stack((agree.long(), choice.long()), dim=1)
        accuracy = counts.new_zeros((macros, 2)).index_add(0, prepared.owners, counts)
        with torch.no_grad():
            tally = torch.stack(
                [
                    kl.detach().sum(),
                    kl.new_tensor(float(len(kl))),
                    agree.sum().to(kl.dtype),
                    choice.sum().to(kl.dtype),
                ]
            ).double()
        self._seen = tally if self._seen is None else self._seen + tally
        self._samples += len(micro)
        return loss, entropy, accuracy

    def flush(self):
        seen, samples = self._seen, self._samples
        self._seen, self._samples = None, 0
        return seen, samples

    @staticmethod
    def means(tally, samples):
        values = dict(
            zip(TALLY, tally.tolist() if tally is not None else [0.0] * len(TALLY))
        )
        return dict(
            distill_kl=values["kl"] / max(values["decisions"], 1),
            distill_agreement=values["agree"] / max(values["choices"], 1),
        )


def sample_round(
    learner,
    teachers,
    seeds,
    directory,
    number,
    *,
    workers=1,
    source_only=False,
    greedy_teacher=False,
    student_only=False,
    greedy_fights=False,
    engine_factory=None,
    overlap_teacher=False,
    parallel_rollouts=False,
    private_value=False,
    unlabelled_student=False,
    student_greedy=False,
):
    """Bounded engine threads feed independent teacher and student batches."""
    if engine_factory is None:
        engine_factory = lambda: AlphaEngine(privileged=private_value)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    value_only = student_only and (greedy_fights or unlabelled_student)
    if source_only and student_only:
        raise ValueError("Invalid source/student assignment for distillation wave")
    identity = dict(
        format="distill-public-v6",
        round=number,
        seeds=seeds,
        student_only=student_only,
        greedy_fights=greedy_fights,
        value_only=value_only,
        student_digest=policy_digest(learner.model),
        teachers=teachers.identity,
    )
    if private_value or student_greedy or unlabelled_student:
        identity.update(private_value=private_value, student_greedy=student_greedy, unlabelled_student=unlabelled_student)
    if private_value:
        identity["game_assembly_sha256"] = ALPHA_GAME
        identity["value_target_version"] = VALUE_TARGET_VERSION
    if source_only:
        identity["source_only"] = True
    if greedy_teacher:
        identity["greedy_teacher"] = True
    saved = directory / "summary.json"
    marker = directory / "sampling-identity.json"
    # A crash after an optimizer step can leave student-only trajectories from a
    # recomputed step. Preserve that wave; only the exact current student qualifies.
    if student_only and (saved.is_file() or marker.is_file()):
        previous = json.loads(saved.read_text())["identity"] if saved.is_file() else json.loads(marker.read_text())
        if previous != identity and previous == dict(identity, student_digest=previous.get("student_digest")):
            directory.rename(directory.with_name(f"{directory.name}-superseded-{time.time_ns()}"))
            directory.mkdir()
    if saved.is_file():
        found = json.loads(saved.read_text())
        if found["identity"] != identity:
            raise ValueError(
                "Cached distillation data came from another policy/source/config"
            )
        return found
    jobs = [
        (character, str(seeds[character][index]), index)
        for index in range(max(map(len, seeds.values()), default=0))
        for character in CHARACTERS
        if index < len(seeds.get(character, ()))
    ]
    wave = directory / WAVE
    student_wave = directory / "student-value"
    legacy = directory / "source-wave.json"
    if not marker.exists() and legacy.is_file():
        marker = legacy
    resume = marker.is_file() and (wave / INDEX).is_file()
    student_index = student_wave / INDEX
    resume_student = resume and student_index.is_file() and student_index.stat().st_size > 0
    accepted = skipped = set()
    missing_student = []
    prior_failures = []
    expected = {
        f"{character}:{seed}:run": (
            character,
            seed,
            student_only or (not source_only and number > 1 and index % 2 == 1),
        )
        for character, seed, index in jobs
    }
    if resume:
        if json.loads(marker.read_text()) != identity:
            raise ValueError(
                "Interrupted distillation wave has a different policy/source/seed identity"
            )
        rows = read_index(wave)
        accepted = {row["run_id"] for row in rows}
        if len(accepted) != len(rows) or any(
            row["run_id"] not in expected
            or expected[row["run_id"]][:2] != (row["character"], str(row["seed"]))
            or row["policy_digest"] != identity["student_digest"]
            or row["iteration"] != number
            or row["ascension"] != learner.config.ascension
            or (row.get("sampling") == "argmax") != ((student_greedy if expected[row["run_id"]][2] else greedy_teacher))
            or (not value_only and row.get("sampling") != "argmax" and not row["distributions"])
            for row in rows
        ):
            raise ValueError("Interrupted distillation wave has unexpected run records")
        students = [row for row in rows if expected[row["run_id"]][2]]
        by_id = {row["run_id"]: row for row in students}
        student_rows = read_index(student_wave) if resume_student else []
        student_ids = {row["run_id"] for row in student_rows}
        if len(student_ids) != len(student_rows) or any(
            row["run_id"] not in by_id
            or any(
                row.get(key) != by_id[row["run_id"]].get(key)
                for key in (
                    "seed",
                    "character",
                    "ascension",
                    "iteration",
                    "policy_digest",
                    "outcome",
                    "phases",
                )
            )
            for row in student_rows
        ):
            raise ValueError("Interrupted student wave disagrees with the main wave")
        missing_student = [row for row in students if row["run_id"] not in student_ids]
        skipped = set()
        for run_id in expected.keys() - accepted:
            quarantined = wave / "quarantine" / (run_id.replace(":", "-") + ".json.gz")
            if quarantined.is_file():
                with gzip.open(quarantined, "rt", encoding="utf-8") as source:
                    failed = json.load(source)
                if (
                    failed["run_id"] != run_id
                    or failed["status"] == "complete"
                    or failed["behavior"]
                    != ("student" if expected[run_id][2] else "source")
                    or failed["iteration"] != number
                    or failed["ascension"] != learner.config.ascension
                    or failed["policy_digest"] != identity["student_digest"]
                ):
                    raise ValueError(
                        "Interrupted distillation quarantine has an unexpected record"
                    )
                skipped.add(run_id)
                prior_failures.append(failed.get("error") or failed["status"])
        jobs = [
            job for job in jobs if f"{job[0]}:{job[1]}:run" not in accepted | skipped
        ]
    elif wave.exists():
        # Keep interrupted partial data for inspection, regenerate a whole deterministic assignment.
        aside = directory / ("interrupted-" + str(time.time_ns()))
        wave.rename(aside)
        if student_wave.exists():
            student_wave.rename(directory / (aside.name + "-student-value"))
    if not resume:
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(identity, indent=2))
        temporary.replace(marker)
    if not resume_student and student_wave.exists():
        student_wave.rename(directory / f"interrupted-{time.time_ns()}-student-value")
    writer = WaveWriter(wave, resume=resume)
    student_writer = WaveWriter(student_wave, resume=resume_student)
    if resume:
        print(
            json.dumps(
                dict(
                    sampling_round=number,
                    directory=str(directory),
                    reused=writer.resumed,
                    skipped=len(skipped),
                    recovered_student=len(missing_student),
                    remaining=len(jobs),
                )
            ),
            flush=True,
        )
    lock = threading.Lock()
    began = time.monotonic()
    teacher_counters = {
        name: (source, source.profile())
        for name, source in getattr(teachers, "sources", {}).items()
        if hasattr(source, "profile")
    }
    writer.failed.update(prior_failures)

    def play(job):
        character, seed, index = job
        student = expected[f"{character}:{seed}:run"][2]
        runner = RolloutRunner(
            learner.model,
            learner.vocabulary,
            precision="fp32",
            version=learner.policy_version,
            ascension=learner.config.ascension,
            temperatures=learner.config.temperatures,
            greedy_fights=greedy_fights,
            value_boundaries=private_value,
            iteration=number,
        )
        runner._digest = identity["student_digest"]
        policy = LabeledPolicy(
            learner.model,
            learner.vocabulary,
            teachers,
            character,
            student=student,
            lock=lock,
            label_teacher=not value_only,
            student_batches=student_batches,
            overlap_teacher=overlap_teacher,
        )
        run_id = f"{character}:{seed}:run"
        try:
            engine = engine_factory()
        except (OSError, ProtocolError) as exc:
            return (
                dict(
                    run_id=run_id,
                    character=character,
                    seed=seed,
                    iteration=number,
                    ascension=learner.config.ascension,
                    policy_digest=identity["student_digest"],
                    status="error",
                    error=f"engine_start: {exc}",
                    macros=[],
                    group=f"{character}:{seed}",
                    outcome=None,
                    behavior="student" if student else "source",
                ),
                student,
            )
        with engine:
            run = runner.run(
                engine,
                character,
                seed,
                run_id=run_id,
                group=f"{character}:{seed}",
                sample=not (student_greedy if student else greedy_teacher),
                packed=True,
                combat_frames=private_value or not value_only,
                until_act=4,
                _policy=policy,
            )
            if run["status"] != "complete" and hasattr(engine, "stderr_tail"):
                run["engine_stderr"] = engine.stderr_tail()
        run.setdefault("run_id", run_id)
        run.setdefault("outcome", None)
        run["behavior"] = "student" if student else "source"
        return run, student

    learner.model.eval()
    try:
        if missing_student:
            recovery = RunShards(wave, missing_student)
            for names in recovery.window_names():
                for run in recovery.runs(names):
                    if run.get("behavior") != "student":
                        raise ValueError(
                            "Recovered run was not executed by the student"
                        )
                    for macro in run["macros"]:
                        for step in macro.get("steps", []):
                            step["frame"] = _pack(step["frame"])
                    for action in run.get("environment_actions", []):
                        action["frame"] = _pack(action["frame"])
                    student_writer.add(_handed(run, {"trajectory": False}))
        def write_run(handed, student):
            if not writer.add(dict(handed)):
                print(
                    json.dumps(
                        dict(
                            sampling_round=number,
                            skipped_run=handed["run_id"],
                            error=handed.get("error") or handed["status"],
                        )
                    ),
                    flush=True,
                )
            elif student:
                student_writer.add(dict(handed))

        if jobs and parallel_rollouts and not student_only:
            from main.learn.distillation_workers import collect

            # Rollout workers share the process server with the replay loader.
            start_replay_server("main.play.rollout", "main.play.sampling")
            if source_only:
                # The process runner assigns odd slots to the student.
                jobs = [(character, seed, index * 2) for character, seed, index in jobs]
            collect(learner, teachers, jobs, number, identity["student_digest"], workers, write_run,
                    greedy_teacher=greedy_teacher, private_value=private_value)
        elif jobs:
            with (
                StudentBatches(
                    learner.model,
                    learner.vocabulary,
                    limit=min(workers, 16),
                    cleaned_frames=True,
                ) as student_batches,
                ThreadPoolExecutor(max_workers=workers) as pool,
            ):
                remaining = iter(jobs)
                active = {pool.submit(play, job) for job in islice(remaining, workers)}
                while active:
                    finished, active = wait(active, return_when=FIRST_COMPLETED)
                    for future in finished:
                        run, student = future.result()
                        write_run(_handed(run, {"trajectory": False}), student)
                        if (job := next(remaining, None)) is not None:
                            active.add(pool.submit(play, job))
    finally:
        writer.close_files()
        student_writer.close_files()
    if not sum(writer.phases.values()):
        raise ProtocolError(
            f"Distillation sampling has no usable decisions: {directory}"
        )
    result = dict(
        identity=identity,
        seconds=time.monotonic() - began,
        run=writer.tally(),
        student_value=student_writer.tally(),
    )
    if teacher_counters:
        profile = {}
        for name, (source, before) in teacher_counters.items():
            batches, frames, seconds, coalescing, waiting = (
                after - previous
                for after, previous in zip(source.profile(), before, strict=True)
            )
            profile[name] = dict(
                batches=batches,
                frames=frames,
                service_seconds=round(seconds, 3),
                frames_per_batch=round(frames / batches, 2) if batches else None,
                coalescing_ms_per_batch=(
                    round(1000 * coalescing / batches, 3) if batches else None
                ),
                wait_before_service_ms_per_frame=(
                    round(1000 * waiting / frames, 3) if frames else None
                ),
            )
        result["teacher_profile"] = profile
    write_summary(directory, result)
    return result


@torch.no_grad()
def score(model, vocabulary, shards, config):
    total = 0
    tally = torch.zeros(3, dtype=torch.float64, device=model.device)
    model.eval()
    for logical in stream(shards, vocabulary, config, window_shards=2, shuffle=False):
        for _, prepared in logical:
            prepared = prepared.to(model.device)
            kl, a, c, _ = terms(model._replay_scores(prepared), prepared)
            tally += torch.stack(
                (kl.sum().double(), a.sum().double(), c.sum().double())
            )
            total += len(kl)
    kl_sum, agree, choices = tally.tolist()
    return dict(
        kl=kl_sum / max(total, 1), agreement=agree / max(choices, 1), decisions=total
    )


def _start_round(output, mode, flag, requested, done):
    path = output / f"{mode}-from-round.json"
    if path.is_file():
        recorded = json.loads(path.read_text())["round"]
        if requested is not None and recorded != requested:
            raise ValueError(f"{mode} start round changed")
        return recorded
    if requested is not None:
        if requested <= done:
            raise ValueError(f"{mode} must start after the last saved round")
        wave = output / f"round-{requested:04d}"
        for name in ("sampling-identity.json", "source-wave.json"):
            marker = wave / name
            if marker.is_file() and not json.loads(marker.read_bytes()).get(flag):
                raise ValueError(f"{mode} cannot change a wave that has already started")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"round": requested}) + "\n")
        temporary.replace(path)
    return requested


def win_target(output, first_round, target):
    """Persist the milestone schedule across restarts."""
    path = output / "student-win-target.json"
    if target is None and not path.exists():
        return None
    if target is None or not 0 < target <= 1 or first_round < 1:
        raise ValueError("Student win target requires --target-win-rate in (0, 1] and a positive --rounds")
    schedule = dict(first_round=first_round, interval=10, target=target)
    if path.exists():
        if json.loads(path.read_bytes()) != schedule:
            raise ValueError("Student win target schedule changed")
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(schedule, indent=1) + "\n")
        temporary.replace(path)
    return schedule


def evaluate_student(learner, values, teachers, output, number, seeds, workers, *, policy_only=False):
    held = output / f"value-held-{number:04d}"
    began = time.monotonic()
    asymmetric = learner.model.config.asymmetric_value
    summary = sample_round(learner, teachers, seeds, held, number, workers=workers,
                           student_only=True, greedy_fights=True,
                           private_value=asymmetric and not policy_only, student_greedy=asymmetric)
    rollout_seconds = time.monotonic() - began
    began = time.monotonic()
    if policy_only:
        gate = dict(explained=None, passed=True, policy_digest=policy_digest(learner.model), student=True,
                    ascension=learner.config.ascension, seeds=seeds, skipped_value_ev="policy_only")
        completed = summary["student_value"]
        wins = completed["outcomes"].get("win", 0)
        attempted = sum(map(len, seeds.values()))
        result = dict(wins=wins, attempted=attempted, completed=completed["written"], win_rate=wins / attempted)
        return gate, result, dict(student_rollout=rollout_seconds, student_value_read=0.0)
    shards = RunShards(held / "student-value")
    predictions = values.read(shards, learner.vocabulary)

    def phase_ev(combat):
        samples = decisions([held], "student-value", combat=combat)
        return explained(samples.returns, [predictions[key] for key in samples.keys])

    details = {}
    if asymmetric:
        outside, _ = warmup_targets(shards, learner.model, learner.vocabulary, combat=False)
        combat, groups = warmup_targets(shards, learner.model, learner.vocabulary, combat=True)
        if predictions.keys() != outside.keys() | combat.keys():
            raise ValueError("Held value predictions and decision targets differ")
        def metric(keys, table):
            ev = explained([table[k] for k in keys], [predictions[k] for k in keys])
            return dict(decisions=len(keys), ev=ev if math.isfinite(ev) else None)
        details["outside"] = metric(outside, outside)
        for kind in ["resource_difference", "final_boss"]:
            details[kind] = metric([k for k in groups if groups[k] == kind], combat)
        ev = details["outside"]["ev"]
        combat_ev = metric(combat, combat)["ev"]
    else:
        ev = phase_ev(False)
    gate = dict(explained=ev if ev is not None and math.isfinite(ev) else None,
                passed=ev is not None and math.isfinite(ev) and ev >= 0.1,
                policy_digest=policy_digest(learner.model), student=True,
                ascension=learner.config.ascension, seeds=seeds)
    if asymmetric:
        gate.update(ev_by_phase={"combat": combat_ev, "outside": ev}, by_target=details,
                    value_target_version=VALUE_TARGET_VERSION)
        gate["passed"] &= combat_ev is not None and combat_ev >= .1
    completed = summary["student_value"]
    wins = completed["outcomes"].get("win", 0)
    attempted = sum(map(len, seeds.values()))
    result = dict(wins=wins, attempted=attempted, completed=completed["written"], win_rate=wins / attempted)
    return gate, result, dict(student_rollout=rollout_seconds, student_value_read=time.monotonic() - began)


def run(args):
    teacher_only_from = getattr(args, "teacher_only_from_round", None)
    greedy_from = getattr(args, "greedy_teacher_from_round", None)
    if any(value is not None and value < 1 for value in (teacher_only_from, greedy_from)):
        raise ValueError("Teacher mode start round must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = Path(args.checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    policy_only = bool(getattr(args, "policy_only", False))
    profile = json.loads(Path(args.profile).read_text())
    config = ModelConfig(**profile["model"])
    if config.asymmetric_value and not (config.outside_win_probability or config.dense_progress_rewards):
        raise ValueError("New A10 distillation requires either dense progress or signed win-probability outside critic")
    training = replace(TrainConfig(**profile["training"]), ascension=args.ascension)
    rate_path = getattr(args, "learning_rates", None)
    rates = LearningRates.load(rate_path) if rate_path else None
    backup = Path(args.teachers).resolve()
    metadata = json.loads((backup / "backup.json").read_text())
    transport = getattr(args, "teacher_transport", "legacy")
    adapter_digest = adapter_hash(transport)
    identity = dict(
        format="distill-v6",
        backup=str(backup),
        backup_files=metadata["files"],
        profile=profile,
        adapter=adapter_digest,
        device=args.device,
        seed_root=args.seed_root,
        characters=args.characters,
        runs=args.runs,
        ascension=args.ascension,
        held_runs=args.held_runs,
    )
    if config.asymmetric_value:
        identity["game_assembly_sha256"] = ALPHA_GAME
        identity["value_target_version"] = VALUE_TARGET_VERSION
    identity_path = output / "distill.json"
    if identity_path.is_file():
        existing = json.loads(identity_path.read_text())
        prior_adapter = existing.get("adapter")
        allowed = (transport == "parallel" and prior_adapter == adapter_hash("legacy")
                   and existing == dict(identity, adapter=prior_adapter))
        if existing != identity and not allowed:
            raise ValueError("Distillation configuration changed")
        if allowed:
            print(json.dumps(dict(teacher_transport=transport, adapter=adapter_digest)), flush=True)
    else:
        identity_path.write_text(json.dumps(identity, indent=1))
    write_summary(output, identity)
    saved = sorted(checkpoints.glob("round-*"))
    if saved:
        learner, _ = Learner.load(saved[-1], args.device, rates=rates)
        if config.asymmetric_value and not (
            learner.model.config.asymmetric_value
            and (learner.model.config.outside_win_probability or learner.model.config.dense_progress_rewards)
        ):
            raise ValueError("Distillation checkpoint lacks a compatible asymmetric critic")
        done = int(saved[-1].name.split("-")[-1])
    else:
        torch.manual_seed(args.seed)
        vocabulary = Vocabulary.from_frames([], config)
        learner = Learner(PolicyNetwork(config).to(args.device), vocabulary,
                          training.with_rates(rates) if rates else training)
        done = 0
    if rates is not None:
        learner.scheduler.prepare()
        print(json.dumps(dict(
            distill_start_round=done + 1,
            updates=learner.updates,
            learning_rates={g["name"]: g["lr"] for g in learner.optimizer.param_groups},
        )), flush=True)
    teacher_only_from = _start_round(output, "teacher-only", "source_only", teacher_only_from, done)
    greedy_from = _start_round(output, "greedy-teacher", "greedy_teacher", greedy_from, done)
    inherited = set(learner.checkpoint_metadata.get("training_seeds", []))
    for name in ("defect-best", "all-outside", "all-fight"):
        manifest_path = backup / "models" / name / "manifest.json"
        if manifest_path.exists():
            inherited.update(
                json.loads(manifest_path.read_text())
                .get("progress", {})
                .get("training_seeds", [])
            )
    learner.checkpoint_metadata["training_seeds"] = sorted(inherited)
    state_path = output / "state.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.is_file()
        else dict(best=None, best_round=None)
    )
    if saved and learner.checkpoint_metadata.get("distill_state") is not None:
        state = learner.checkpoint_metadata["distill_state"]
    schedule = win_target(output, args.rounds, getattr(args, "target_win_rate", None))
    if schedule and state.get("student_win_gate", {}).get("passed"):
        return dict(rounds=done, state=state, automatic_rl=False)
    values = Values(
        checkpoints / "value/current.pt",
        learner.model,
        learner.config,
        args.device,
        restore=False,
    )
    names = ("defect-best", "all-outside", "all-fight")
    teachers = Teachers.__new__(Teachers)
    teachers.identity = {
        name: metadata["files"][f"models/{name}/weights.pt"]["sha256"]
        for name in names
    }
    teachers.identity.update(adapter=adapter_digest, device=args.device)

    def sample_teacher_round(learner, teachers, seeds, directory, number, **options):
        teachers.sources = {}
        with ExitStack() as services:
            services.callback(teachers.sources.clear)
            if not (directory / "summary.json").is_file():
                for name in names:
                    if transport == "parallel":
                        from scripts.frozen_teacher_parallel import ParallelTeacher

                        source = ParallelTeacher(
                            backup, name, device=args.device,
                            packers=8 if name == "all-fight" else 2, graphs=args.device == "cuda",
                        )
                    else:
                        source = FrozenTeacher(
                            backup,
                            name,
                            device=args.device,
                            **(
                                {"cleaned_frames": True, "cache_tables": transport == "wire"}
                                if transport != "legacy"
                                else {}
                            ),
                        )
                    services.callback(source.close)
                    teachers.sources[name] = source
            return sample_round(learner, teachers, seeds, directory, number, private_value=config.asymmetric_value, **options)

    excluded = excluded_seeds(
        args.exclude_seeds, learner.checkpoint_metadata.get("training_seeds", [])
    )
    excluded.update(learner.checkpoint_metadata.get("validation_seeds", []))
    held_seeds = round_seeds(
        args.seed_root + ":held-kd",
        0,
        args.held_runs,
        excluded,
        characters=args.characters,
    )
    held_path = output / "held-kd" / "summary.json"
    if held_path.exists():
        held_seeds = json.loads(held_path.read_text())["identity"]["seeds"]
    held_flat = {s for rows in held_seeds.values() for s in rows}
    excluded |= held_flat
    paired_six = config.asymmetric_value and set(args.characters) == set(FROZEN_CHARACTERS)
    paired_seeds = {}
    if paired_six:
        seed_file = output / "paired-calibration-seeds.json"
        if seed_file.is_file():
            paired_seeds = json.loads(seed_file.read_text())
        else:
            paired_seeds = round_seeds(args.seed_root + ":paired-calibration", 0, args.held_runs,
                                       excluded, characters=CHARACTERS)
            temp = seed_file.with_suffix(".tmp")
            temp.write_text(json.dumps(paired_seeds, indent=2))
            temp.replace(seed_file)
        excluded.update(seed for listed in paired_seeds.values() for seed in listed)
    # Source-only held states remain fixed for comparable KD selection.
    held_dir = output / "held-kd"
    if not (held_dir / "summary.json").exists():
        sample_teacher_round(
            learner, teachers, held_seeds, held_dir, 1, workers=args.workers,
            parallel_rollouts=transport == "parallel",
        )
    for number in count(done + 1) if schedule else range(done + 1, args.rounds + 1):
        source_only = teacher_only_from is not None and number >= teacher_only_from
        seeds = round_seeds(
            args.seed_root, number, args.runs, excluded, characters=args.characters
        )
        directory = output / f"round-{number:04d}"
        stage_started = time.monotonic()
        summary = sample_teacher_round(
            learner,
            teachers,
            seeds,
            directory,
            number,
            workers=args.workers,
            source_only=source_only,
            greedy_teacher=greedy_from is not None and number >= greedy_from,
            overlap_teacher=transport in ("wire", "parallel"),
            parallel_rollouts=transport == "parallel",
        )
        seconds = {"teacher_sampling": time.monotonic() - stage_started}
        stage_started = time.monotonic()
        train = RunShards(directory / WAVE)
        weights = {key: 1 / train.macros for key in train.source_counts}
        metrics = learner.fit(
            stream(
                train,
                learner.vocabulary,
                learner.config,
                window_shards=8,
                shuffle=True,
                weights=weights,
            ),
            total=train.macros,
            objective=Distill(),
        )
        seconds["policy_update"] = time.monotonic() - stage_started
        stage_started = time.monotonic()
        fool_seeds = {}
        if policy_only:
            fitted = dict(skipped="policy_only")
        else:
            value_data = train if source_only or number == 1 else RunShards(directory / "student-value")
            if config.asymmetric_value and set(args.characters) == set(FROZEN_CHARACTERS):
                fool_seeds = round_seeds(args.seed_root + ":fool-value", number, args.runs,
                                         excluded | train.seeds, characters=["Fool"])
                fool_directory = output / f"fool-value-{number:04d}"
                sample_round(learner, teachers, fool_seeds, fool_directory, number, workers=args.workers,
                             student_only=True, unlabelled_student=True, private_value=True)
                value_data = RunShards([*value_data.directories, fool_directory / "student-value"])
            if config.asymmetric_value:
                outside, _ = warmup_targets(value_data, learner.model, learner.vocabulary, combat=False)
                outside_fit = values.fit(value_data, learner.vocabulary, outside, phase="outside")
                combat, _ = warmup_targets(value_data, learner.model, learner.vocabulary, combat=True)
                combat_fit = values.fit(value_data, learner.vocabulary, combat, phase="combat")
                fitted = dict(outside=outside_fit, combat=combat_fit, value_target_version=VALUE_TARGET_VERSION)
            else:
                returns = {r["run_id"]: RETURNS[r["outcome"]] for r in value_data.rows}
                fitted = values.fit(value_data, learner.vocabulary, returns)
            values.save()
        seconds["value_fit"] = time.monotonic() - stage_started
        stage_started = time.monotonic()
        kd = score(
            learner.model,
            learner.vocabulary,
            RunShards(held_dir / WAVE),
            learner.config,
        )
        seconds["teacher_held"] = time.monotonic() - stage_started
        held_value_seeds = {}
        gate = student_evaluation = None
        eval_every = max(1, int(getattr(args, "eval_every", 1) or 1))
        should_eval = (
            (number % eval_every == 0 or number == args.rounds)
            if schedule is None
            else (number >= schedule["first_round"] and (number - schedule["first_round"]) % schedule["interval"] == 0)
        )
        if should_eval:
            held_value_seeds = paired_seeds or round_seeds(
                args.seed_root + ":held-value", number, args.held_runs,
                excluded | {s for rows in seeds.values() for s in rows}, characters=args.characters,
            )
            gate, student_evaluation, elapsed = evaluate_student(
                learner, values, teachers, output, number, held_value_seeds, args.workers,
                **({"policy_only": True} if policy_only else {}),
            )
            seconds.update(elapsed)
            if paired_six:
                teacher_seeds = {c: paired_seeds[c] for c in FROZEN_CHARACTERS}
                baseline_dir = output / "paired-calibration-teachers"
                if not (baseline_dir / "summary.json").is_file():
                    sample_teacher_round(learner, teachers, teacher_seeds, baseline_dir, number, workers=args.workers,
                                         source_only=True, greedy_teacher=True, parallel_rollouts=transport == "parallel")
                baseline = json.loads((baseline_dir / "summary.json").read_text())
                if baseline["identity"]["seeds"] != teacher_seeds or baseline["identity"]["teachers"] != teachers.identity:
                    raise ValueError("Paired calibration teacher or seeds changed")
                teacher = baseline["run"]
                rows = read_index(output / f"value-held-{number:04d}" / "student-value")
                n = sum(map(len, teacher_seeds.values()))
                original = [r for r in rows if r["character"] in teacher_seeds]
                wins = sum(r["outcome"] == "win" for r in original)
                ref_wins = teacher["outcomes"].get("win", 0)
                parity = len(original) == teacher["written"] == n and wins >= ref_wins
                gate.update(paired_teacher=dict(wins=ref_wins, attempts=n), paired_student=dict(wins=wins, attempts=n),
                            fool=dict(wins=sum(r["outcome"] == "win" for r in rows if r["character"] == "Fool"),
                                      attempts=len(paired_seeds["Fool"])), parity=parity)
                gate["passed"] = (True if policy_only else gate["passed"]) and parity and len(rows) == n + len(paired_seeds["Fool"])
            if schedule:
                state["student_win_gate"] = dict(
                    student_evaluation, round=number, target=schedule["target"],
                    passed=student_evaluation["win_rate"] >= schedule["target"],
                )
        eligible = not paired_six or (gate is not None and gate["passed"])
        if eligible and (state["best"] is None or kd["kl"] < state["best"]):
            state.update(best=kd["kl"], best_round=number)
        all_seeds = sorted(train.seeds | {seed for listed in fool_seeds.values() for seed in listed})
        learner.save(
            checkpoints / f"round-{number:04d}",
            extra=dict(
                training_seeds=all_seeds,
                validation_seeds=sorted(
                    held_flat
                    | {s for rows in held_value_seeds.values() for s in rows}
                ),
                distill_round=number,
                value_gate=gate,
                student_evaluation=student_evaluation,
                distill_state=state,
            ),
        )
        if state["best_round"] == number:
            import shutil

            if (checkpoints / "best").exists():
                shutil.rmtree(checkpoints / "best")
            archive_checkpoint(
                checkpoints / f"round-{number:04d}", checkpoints / "best"
            )
        state_path.write_text(json.dumps(state, indent=1))
        row = dict(
            round=number,
            kd=kd,
            value_fit=fitted,
            value_gate=gate,
            student_evaluation=student_evaluation,
            updates=learner.updates,
            learning_rates=metrics["learning_rates"],
            gradient_clip_fraction=metrics["gradient_clip_fraction"],
            trajectory=summary["identity"],
            seconds=seconds,
        )
        with (output / "rounds.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        prune_distill_round(output, number)
        excluded |= set(train.seeds) | {
            s for rows in held_value_seeds.values() for s in rows
        }
        done = number
        if schedule and state.get("student_win_gate", {}).get("passed"):
            break
    return dict(rounds=done, state=state, automatic_rl=False)
