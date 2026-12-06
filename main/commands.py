"""What each command of `python -m main` does, one function per command, called with
the parsed arguments and the runtime manifest (`main/cli.py` parses and dispatches).
A command returns its exit status, or None for success."""

import json
import os
import time
from pathlib import Path

from main.env.dist import all_gather_object, barrier, destroy_distributed, init_distributed
from main.env.engine import AlphaEngine, CliEngine
from main.env.protocol import CHARACTERS
from main.env.seeds import validate_evaluation_seeds
from main.learn.trainer import Learner
from main.network.checkpoint import checkpoints_for
from main.play.evaluation import compare_evaluations, evaluate_runs
from main.play.native_pool import NativeSamplers, is_native_rust_engine
from main.play.rollout import SUMMARY_RUNS, RolloutRunner, collect_round
from main.play.sampling import Samplers, bias_budget


def emit(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))


def run_iterate(args, runtime):
    """The rounds of the training (`main/iterate.py`)."""
    from main.network.checkpoint import distill_start

    identity = Path(args.output) / "iterate.json"
    saved = json.loads(identity.read_text())["settings"] if identity.is_file() else {}
    ranked = saved.get("ranked_combat", not identity.is_file())
    characters = args.characters or saved.get("characters", list(CHARACTERS))
    ascension = args.ascension if args.ascension is not None else (saved.get("ascensions") or [10])[0]
    distill = str(Path(args.distill_run).resolve()) if args.distill_run else None
    checkpoint = args.checkpoint
    if distill:
        checkpoint = (saved["checkpoint"] if saved.get("distill_run") == distill
                      else str(distill_start(distill, characters, ascension)))

    checkpoints = checkpoints_for(args.output, args.checkpoints)
    if args.fresh_dense:
        checkpoint = str(checkpoints / "initial")
    manifest = Path(checkpoint) / "manifest.json" if checkpoint else None
    asymmetric = manifest and manifest.is_file() and json.loads(manifest.read_text())["model"].get("asymmetric_value")
    dev = args.dev_seeds or saved.get("dev_seeds") or ("configs/dev-a10-six.json" if "Fool" in characters else
        "configs/seeds/seeds-dev-defect-500.json" if characters == ["Defect"] else
        "configs/seeds/seeds-dev.json")
    engine_root = "native-rust" if getattr(args, "native_rust", False) and not args.engine_root else args.engine_root
    common = dict(checkpoint=checkpoint, distill_run=distill, config=args.config,
                  runs_per_character=(args.runs_per_character if args.runs_per_character is not None else saved.get("runs_per_character", 320)),
                  characters=characters, seed_root=args.seed_root, exclude_seeds=args.exclude_seeds, workers=args.workers,
                  processes=args.processes, max_steps=args.max_steps, engine_root=engine_root, ascensions=[ascension, ascension],
                  window_shards=args.window_shards, learning_rates=args.learning_rates, clip=args.clip, dev_seeds=dev,
                  fight_groups=args.fight_groups if args.fight_groups is not None else saved.get("fight_groups", 64))
    if asymmetric or args.fresh_dense:
        from main import ppo
        character_runs = saved.get("character_runs")
        if args.character_runs:
            character_runs = {}
            for spec in args.character_runs:
                if "=" not in spec:
                    raise ValueError(f"Expected Character=N in --character-runs, got {spec!r}")
                name, count_text = spec.split("=", 1)
                character_runs[name] = int(count_text)
        settings = ppo.Settings(**common, initial_seed=args.seed if args.fresh_dense else None,
                                character_runs=character_runs)
        async_role = os.environ.get("SPIRE_ASYNC_ROLE")
        if async_role:
            from main import async_ppo

            ipc_dir = os.environ["SPIRE_ASYNC_IPC_DIR"]
            if async_role == "actor":
                async_ppo.run_actor(
                    args.output,
                    settings,
                    args.device,
                    args.iterations,
                    ipc_dir=ipc_dir,
                    max_lag=args.async_max_lag,
                    actor_workers=args.async_actor_workers,
                )
                return 0
            if async_role == "learner":
                state = async_ppo.run_learner(
                    args.output,
                    settings,
                    args.device,
                    checkpoints,
                    args.iterations,
                    denoise=args.denoise,
                    ipc_dir=ipc_dir,
                    actor_gpus=async_ppo.parse_gpu_list(args.async_actor_gpus),
                    learner_gpus=async_ppo.parse_gpu_list(args.async_learner_gpus),
                )
            else:
                raise ValueError(f"Unknown SPIRE_ASYNC_ROLE: {async_role!r}")
        else:
            state = ppo.run(
                args.output, settings, args.device, checkpoints, args.iterations,
                denoise=args.denoise, archive_every=args.archive_every, eval_every=args.eval_every,
            )
    else:
        if args.forever:
            raise ValueError("Continuous training requires an A10 two-chain PPO run")
        from main.iterate import Driver, Settings
        settings = Settings(**common, ranked_combat=ranked, batch=args.batch, kl=args.kl,
                            archive_every=(20 if args.archive_every is None else args.archive_every),
                            fight_macro_ratio=(args.fight_macro_ratio if args.fight_macro_ratio is not None else saved.get("fight_macro_ratio", .5)),
                            outside_pg_scale=(args.outside_pg_scale if args.outside_pg_scale is not None else saved.get("outside_pg_scale", 2.)),
                            price_every=(args.price_every if args.price_every is not None else saved.get("price_every", 1)),
                            price_pairs=(args.price_pairs if args.price_pairs is not None else saved.get("price_pairs", 1024)),
                            split_phase_heads=(False if args.no_split_phase_heads else saved.get("split_phase_heads", ranked)),
                            eval_every=(20 if args.eval_every is None else args.eval_every))
        state = Driver(args.output, settings, args.device, runtime=runtime, checkpoints=checkpoints,
                       allow_low_value_ev=args.allow_low_value_ev).run(args.iterations)
    if int(os.environ.get("RANK", 0)) == 0:
        emit(
            {
                "output": str(args.output),
                "iterations": sum(
                    bool(entry.get("complete")) for entry in state["iterations"].values()
                ),
            }
        )


def run_distill(args, runtime):
    """Distillation of a student from one or two source networks (`main/distill.py`)."""
    from main.distill import run

    emit(run(args))


def run_evaluate(args, runtime):
    """The policy plays greedily, in the engines of sampling processes; each run's summary and the
    report (`report.json`) go to the output."""
    if args.workers < 1 or (args.processes is not None and args.processes < 1):
        raise ValueError("Sampling needs positive numbers of engines and processes")
    dist_ctx = init_distributed(args.device)
    try:
        learner, manifest = Learner.load(args.checkpoint, dist_ctx.device, inference=True, weights=args.weights)
        seeds = json.loads(Path(args.seeds).read_text())
        if args.limit:
            seeds = {character: listed[: args.limit] for character, listed in seeds.items()}
        validate_evaluation_seeds(seeds, manifest["progress"])
        directory = Path(args.output)
        if dist_ctx.is_main:
            directory.mkdir(parents=True, exist_ok=True)
        barrier(dist_ctx)
        local_seeds = (
            {character: listed[dist_ctx.rank::dist_ctx.world_size] for character, listed in seeds.items()}
            if dist_ctx.is_distributed
            else seeds
        )
        runner = RolloutRunner(
            learner.model,
            learner.vocabulary,
            precision=args.precision or "no",
            version=learner.policy_version,
            max_steps=args.max_steps,
            ascension=(
                learner.config.ascension if args.ascension is None else args.ascension
            ),
            temperatures=learner.config.temperatures,
            iteration=None,
        )
        engine_root = "native-rust" if getattr(args, "native_rust", False) and not args.engine_root else args.engine_root
        began = time.monotonic()
        with (
            NativeSamplers(
                learner.model,
                learner.vocabulary,
                engines=args.workers,
                processes=args.processes,
                bias_budget=bias_budget(learner.model.config),
            )
            if is_native_rust_engine(engine_root)
            else Samplers(
                lambda: AlphaEngine(root=engine_root),
                learner.model,
                learner.vocabulary,
                engines=args.workers,
                processes=args.processes,
            )
        ) as samplers:
            paths = collect_round(
                samplers, runner, local_seeds, directory, sample=False, layout=SUMMARY_RUNS
            )
        if dist_ctx.is_distributed:
            barrier(dist_ctx)
            gathered = all_gather_object([str(p) for p in paths], dist_ctx)
            paths = [Path(p) for chunk in gathered for p in chunk]
        if not dist_ctx.is_main:
            return
        # One run in memory at a time.
        report = evaluate_runs(json.loads(p.read_text()) for p in paths)
        report.update(
            checkpoint=str(args.checkpoint),
            policy_version=learner.policy_version,
            ascension=runner.ascension,
            precision=runner.precision,
            weights=args.weights,
            seconds=round(time.monotonic() - began, 1),
        )
        (directory / "report.json").write_text(json.dumps(report, indent=1) + "\n")
        emit(
            {
                key: report[key]
                for key in report
                if "win" in key or key in ("checkpoint", "seconds")
            }
        )
    finally:
        if dist_ctx.is_distributed:
            destroy_distributed()


def run_compare(args, runtime):
    emit(compare_evaluations(args.directories, head=args.head))


def run_fight_set(args, runtime):
    from main.play.fight_eval import build_set

    emit(
        build_set(
            args.sources,
            args.output,
            count=args.count,
            root=args.root,
            exclude=args.exclude,
        )
    )


def _fight_solver(solver, fights_dir):
    """The solver's fights to set against: `--solver`, or the set's own (`fight_eval.SOLVER`) if it has them."""
    from main.play.fight_eval import SOLVER

    if solver:
        return Path(solver)
    default = Path(fights_dir) / SOLVER
    return default if (default / "selection.json").is_file() else None


def run_fight_eval(args, runtime):
    """The policy plays every fight of a fight evaluation set greedily, from its entry save to its
    end, in the engines of sampling processes; each fight's row and the report go to the output,
    and for a set of human fights (`human.json`) the table against the humans (`report-human.md`).
    """
    from main.learn.costs import FIXED
    from main.learn.fight_report import human_table, priced, report, text
    from main.play.fight_eval import load_set, play_set, solver_rows

    if args.workers < 1 or (args.processes is not None and args.processes < 1):
        raise ValueError("Sampling needs positive numbers of engines and processes")
    directory = Path(args.output)
    if (directory / "fights.jsonl").exists():
        raise FileExistsError(
            f"{directory} holds a fight evaluation already; choose a new output"
        )
    learner, manifest = Learner.load(args.checkpoint, args.device, inference=True)
    fights, seeds = load_set(args.fights)
    validate_evaluation_seeds(seeds, manifest["progress"])
    if args.per_kind is not None:
        # A trial on part of the set: the first fights of each kind.
        fights = [
            fight
            for kind in ("normal", "elite", "boss")
            for fight in [fight for fight in fights if fight["kind"] == kind][
                : args.per_kind
            ]
        ]
    if args.characters:
        fights = [
            fight for fight in fights if fight["character"] in set(args.characters)
        ]
        if not fights:
            raise ValueError(
                f"{args.fights} has no fight of {', '.join(args.characters)}"
            )
    precision = args.precision or learner.config.precision
    runner = RolloutRunner(
        learner.model,
        learner.vocabulary,
        precision=precision,
        version=learner.policy_version,
        max_steps=args.max_steps,
        ascension=learner.config.ascension,
        temperatures=learner.config.temperatures,
        iteration=None,
    )
    temperature = learner.config.temperatures["combat"]
    engine_root = "native-rust" if getattr(args, "native_rust", False) and not args.engine_root else args.engine_root
    began = time.monotonic()
    with (
        NativeSamplers(
            learner.model,
            learner.vocabulary,
            engines=args.workers,
            processes=args.processes,
            bias_budget=bias_budget(learner.model.config),
        )
        if is_native_rust_engine(engine_root)
        else Samplers(
            lambda: CliEngine(root=engine_root),
            learner.model,
            learner.vocabulary,
            engines=args.workers,
            processes=args.processes,
        )
    ) as samplers:
        rows = play_set(samplers, runner, fights, temperature=temperature)
        timing = samplers.timing
    seconds = time.monotonic() - began
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "fights.jsonl", "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    (
                        priced(row, FIXED)
                        if row["status"] == "complete" and row["record"]
                        else row
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
    metadata = dict(
        checkpoint=str(args.checkpoint),
        policy_version=learner.policy_version,
        policy_digest=runner.digest,
        precision=precision,
        fights=str(args.fights),
        played=len(rows),
        characters=args.characters,
        workers=args.workers,
        processes=args.processes,
        danger_temperature=temperature,
        seconds=round(seconds, 1),
        collector=timing,
    )
    (directory / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    )
    solver = _fight_solver(args.solver, args.fights)
    found = dict(
        report(rows, solver_rows(solver, fights) if solver else None, FIXED),
        checkpoint=str(args.checkpoint),
        precision=precision,
        seconds=round(seconds, 1),
        solver_dir=None if solver is None else str(solver),
    )
    (directory / "report.json").write_text(
        json.dumps(found, ensure_ascii=False, indent=2) + "\n"
    )
    (directory / "report.txt").write_text(text(found), encoding="utf-8")
    humans = Path(args.fights) / "human.json"
    if humans.is_file():
        (directory / "report-human.md").write_text(
            human_table(humans, rows), encoding="utf-8"
        )
    emit(found)


def run_fight_compare(args, runtime):
    """The report of one fight evaluation again, from its rows (at the fixed prices, against the
    solver's fights if there are any); of two, also fight by fight."""
    from main.learn.costs import FIXED
    from main.learn.fight_report import paired_plays, report, text
    from main.play.fight_eval import load_set, read_rows, solver_rows

    if not 1 <= len(args.results) <= 2:
        raise ValueError("Compare one fight evaluation, or two of the same set")
    played = [read_rows(Path(directory) / "fights.jsonl") for directory in args.results]
    fights_dir = (
        args.fights
        or json.loads((Path(args.results[0]) / "metadata.json").read_text())["fights"]
    )
    solver = _fight_solver(args.solver, fights_dir)
    found = report(
        played[0],
        solver_rows(solver, load_set(fights_dir)[0]) if solver else None,
        FIXED,
    )
    found["solver_dir"] = None if solver is None else str(solver)
    if len(played) == 2:
        found["second"] = report(played[1], None, FIXED)["summary"]
        found["paired"] = paired_plays(played[0], played[1], FIXED)
    if args.text:
        print(text(found), end="")
    else:
        emit(found)


def run_play_steam(args, runtime):
    from main.steam import play

    emit(
        play(
            args.checkpoint,
            args.bridge_dir,
            args.device,
            request_timeout=args.request_timeout,
            run_for=args.run_for,
            max_decisions=args.max_decisions,
        )
    )


def run_warmup_value(args, runtime):
    from main.learn.value import warmup_value_checkpoint

    engine_root = "native-rust" if getattr(args, "native_rust", False) and not args.engine_root else args.engine_root
    emit(
        warmup_value_checkpoint(
            args.checkpoint,
            args.output,
            device=args.device,
            seed_root=args.seed_root,
            characters=args.characters,
            ascension=args.ascension,
            target_decisions=args.target_decisions,
            runs_per_wave=args.runs_per_wave,
            held_runs=args.held_runs,
            phase=args.phase,
            reset_critic=args.reset_critic,
            min_outside_ev=args.min_outside_ev,
            min_combat_ev=args.min_combat_ev,
            allow_low_value_ev=args.allow_low_value_ev,
            workers=args.workers,
            engine_root=engine_root,
            exclude_seeds=args.exclude_seeds,
            save_checkpoint_path=args.save_checkpoint,
        )
    )


COMMANDS = {
    "iterate": run_iterate,
    "distill": run_distill,
    "warmup-value": run_warmup_value,
    "evaluate": run_evaluate,
    "compare": run_compare,
    "fight-set": run_fight_set,
    "fight-eval": run_fight_eval,
    "fight-compare": run_fight_compare,
    "play-steam": run_play_steam,
}
