"""Frozen-source DAgger distillation with concurrent detached value estimation."""

import gzip
import json
import math
from pathlib import Path
from dataclasses import replace
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from contextlib import ExitStack
import threading
import time
import torch
from main.data.shards import RunShards
from main.data.index import INDEX, read_index
from main.env.protocol import CHARACTERS, ProtocolError
from main.env.seeds import round_seeds, excluded_seeds, split_group
from main.encoding.vocabulary import Vocabulary
from main.network.config import ModelConfig, TrainConfig
from main.network.model import PolicyNetwork
from main.network.checkpoint import archive_checkpoint
from main.learn.trainer import Learner
from main.learn.loader import start_replay_server, stream
from main.learn.value import Values, decisions, check
from main.learn.segments import RETURNS
from main.learn.teachers import Teachers, FrozenTeacher, adapter_hash
from main.learn.distillation import LabeledPolicy, StudentBatches
from main.play.rollout import RolloutRunner, precision_context, policy_digest, _pack
from main.play.groups import WaveWriter, start_jobs, write_summary
from main.play.sampling import _handed
from main.env.engine import CliEngine

WAVE = "run"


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
    student_only=False,
    greedy_fights=False,
    engine_factory=None,
    overlap_teacher=False,
    parallel_rollouts=False,
):
    """Bounded engine threads feed independent teacher and student batches."""
    engine_factory = engine_factory or CliEngine
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    value_only = student_only and greedy_fights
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
    if source_only:
        identity["source_only"] = True
    saved = directory / "summary.json"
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
    marker = directory / "sampling-identity.json"
    legacy = directory / "source-wave.json"
    if not marker.exists() and legacy.is_file():
        marker = legacy
    resume = marker.is_file() and (wave / INDEX).is_file()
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
            or (not value_only and not row["distributions"])
            for row in rows
        ):
            raise ValueError("Interrupted distillation wave has unexpected run records")
        students = [row for row in rows if expected[row["run_id"]][2]]
        by_id = {row["run_id"]: row for row in students}
        student_rows = (
            read_index(student_wave) if (student_wave / INDEX).is_file() else []
        )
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
    writer = WaveWriter(wave, resume=resume)
    student_writer = WaveWriter(
        student_wave, resume=resume and (student_wave / INDEX).is_file()
    )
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
                packed=True,
                combat_frames=not value_only,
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
            collect(learner, teachers, jobs, number, identity["student_digest"], workers, write_run)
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


def run(args):
    teacher_only_from = getattr(args, "teacher_only_from_round", None)
    if teacher_only_from is not None and teacher_only_from < 1:
        raise ValueError("Teacher-only start round must be positive")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = Path(args.checkpoints)
    checkpoints.mkdir(parents=True, exist_ok=True)
    profile = json.loads(Path(args.profile).read_text())
    config = ModelConfig(**profile["model"])
    training = replace(TrainConfig(**profile["training"]), ascension=args.ascension)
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
    identity_path = output / "distill.json"
    if identity_path.is_file():
        existing = json.loads(identity_path.read_text())
        allowed = (
            transport == "parallel"
            and existing == dict(identity, adapter=adapter_hash("legacy"))
        )
        if existing != identity and not allowed:
            raise ValueError("Distillation configuration changed")
        if allowed:
            print(json.dumps(dict(teacher_transport=transport, adapter=adapter_digest)), flush=True)
    else:
        identity_path.write_text(json.dumps(identity, indent=1))
    write_summary(output, identity)
    saved = sorted(checkpoints.glob("round-*"))
    if saved:
        learner, _ = Learner.load(saved[-1], args.device)
        done = int(saved[-1].name.split("-")[-1])
    else:
        torch.manual_seed(args.seed)
        vocabulary = Vocabulary.from_frames([], config)
        learner = Learner(PolicyNetwork(config).to(args.device), vocabulary, training)
        done = 0
    mode_path = output / "teacher-only-from-round.json"
    if mode_path.exists():
        recorded_mode = json.loads(mode_path.read_text())["round"]
        if teacher_only_from is not None and teacher_only_from != recorded_mode:
            raise ValueError("Teacher-only start round changed")
        teacher_only_from = recorded_mode
    elif teacher_only_from is not None:
        if teacher_only_from <= done:
            raise ValueError("Teacher-only mode must start after the last saved round")
        temporary = mode_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"round": teacher_only_from}) + "\n")
        temporary.replace(mode_path)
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
            return sample_round(learner, teachers, seeds, directory, number, **options)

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
    # Source-only held states remain fixed for comparable KD selection.
    held_dir = output / "held-kd"
    if not (held_dir / "summary.json").exists():
        sample_teacher_round(
            learner, teachers, held_seeds, held_dir, 1, workers=args.workers,
            parallel_rollouts=transport == "parallel",
        )
    for number in range(done + 1, args.rounds + 1):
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
        value_data = train if source_only or number == 1 else RunShards(directory / "student-value")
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
        held_value_seeds = round_seeds(
            args.seed_root + ":held-value",
            number,
            args.held_runs,
            excluded | {s for rows in seeds.values() for s in rows},
            characters=args.characters,
        )
        held_value = output / f"value-held-{number:04d}"
        stage_started = time.monotonic()
        sample_round(
            learner,
            teachers,
            held_value_seeds,
            held_value,
            number,
            workers=args.workers,
            student_only=True,
            greedy_fights=True,
        )
        seconds["student_rollout"] = time.monotonic() - stage_started
        stage_started = time.monotonic()
        reading = check(
            values, decisions([held_value], "student-value"), learner.vocabulary
        )
        seconds["student_value_read"] = time.monotonic() - stage_started
        ev = reading["explained"]
        gate = dict(
            explained=ev if math.isfinite(ev) else None,
            passed=math.isfinite(ev) and ev >= 0.1,
            policy_digest=policy_digest(learner.model),
            student=True,
            ascension=learner.config.ascension,
            seeds=held_value_seeds,
        )
        if state["best"] is None or kd["kl"] < state["best"]:
            state.update(best=kd["kl"], best_round=number)
        all_seeds = sorted(train.seeds)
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
            updates=learner.updates,
            trajectory=summary["identity"],
            seconds=seconds,
        )
        with (output / "rounds.jsonl").open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(json.dumps(row, allow_nan=False), flush=True)
        excluded |= set(train.seeds) | {
            s for rows in held_value_seeds.values() for s in rows
        }
    return dict(rounds=args.rounds, state=state, automatic_rl=False)
