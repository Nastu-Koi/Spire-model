"""Joint A10 run/practice collection and two-chain PPO updates."""
import json
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from itertools import count
from pathlib import Path

from main.data.index import read_index
from main.data.shards import RunShards
from main.env.protocol import ALPHA_GAME, CHARACTERS
from main.env.engine import AlphaEngine
from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION
from main.env.value_boundaries import value_target_version
from main.env.seeds import excluded_seeds, round_seeds
from main.learn import gae, practice
from main.learn.loader import start_replay_server
from main.learn.trainer import Learner
from main.network.config import LearningRates, ModelConfig, TrainConfig
from main.network.checkpoint import archive_checkpoint
from main.play.evaluation import compare_a10_checkpoints
from main.play.groups import WaveWriter, start_jobs
from main.play.rollout import RolloutRunner, SEGMENTS, policy_digest, write_run
from main.play.sampling import Samplers, bias_budget


@dataclass
class Settings:
    checkpoint: str
    distill_run: str | None
    config: str | None
    runs_per_character: int
    characters: list[str]
    seed_root: str
    exclude_seeds: list[str]
    workers: int
    processes: int | None
    max_steps: int
    engine_root: str | None
    ascensions: list[int]
    window_shards: int
    learning_rates: str | None
    clip: float
    fight_groups: int
    dev_seeds: str
    initial_seed: int | None = None

    def __post_init__(self):
        if min(self.runs_per_character, self.workers, self.window_shards, self.max_steps) < 1 or self.fight_groups < 0:
            raise ValueError("Invalid PPO collection or replay size")
        if self.processes is not None and self.processes < 1:
            raise ValueError("Sampling needs a positive process count")
        if self.initial_seed is not None and (self.ascensions != [10, 10]
                or sorted(self.characters) != sorted(CHARACTERS)):
            raise ValueError("Fresh dense PPO requires all six characters at A10")


def _wave(pool, runner, directory, jobs, *, practice_mode, timings=None):
    started = time.monotonic()
    writer = WaveWriter(directory, resume=True, fight_entries=True)
    resumed = sum(writer.phases.values())
    todo = [job for job in jobs if job[1]["run_id"] not in writer.done]
    try:
        if todo:
            pool.collect(runner, todo, sample=True, on_run=lambda _, run: writer.add(run),
                         layout=dict(SEGMENTS, combat_frames=True, fight_entries=True, entry_saves=not practice_mode))
    finally:
        writer.close_files()
    if writer.failed:
        raise ValueError(f"Native collection failed in {directory}: {dict(writer.failed)}")
    decisions = RunShards(directory).macros
    if timings is not None:
        timings[directory.name] = dict(seconds=time.monotonic() - started, new_decisions=decisions - resumed,
                                       resumed_decisions=resumed, collector=pool.timing if todo else None)
    return decisions


def reduce_noise(learner):
    """Halve optimizer and scheduler rates and double the next effective batch and step size."""
    cfg = learner.config
    rates = LearningRates.of(cfg)
    learner.config = replace(cfg.with_rates(LearningRates(**{k: v / 2 for k, v in asdict(rates).items()})),
                             ppo_batch_size=cfg.ppo_batch_size * 2,
                             ppo_step_size=cfg.ppo_step_size * 2)
    learner.scheduler.base_lrs = [v / 2 for v in learner.scheduler.base_lrs]
    for group in learner.optimizer.param_groups:
        for key in ("lr", "base_lr", "initial_lr"):
            if key in group:
                group[key] *= .5


def run(output, settings, device, checkpoints, iterations, *, denoise=False):
    output, checkpoints = Path(output), Path(checkpoints)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    identity = output / "iterate.json"
    fresh = settings.initial_seed is not None
    reward_version = DENSE_REWARD_VERSION if fresh else GAE_REWARD_VERSION
    target_version = value_target_version(reward_version)
    recorded_settings = asdict(settings)
    if not fresh:
        recorded_settings.pop("initial_seed")
    contract = dict(format="two-chain-ppo-v3", game_assembly_sha256=ALPHA_GAME, reward_version=reward_version,
                    value_target_version=target_version, settings=recorded_settings)
    if identity.exists():
        saved = json.loads(identity.read_text())
        previous = saved["settings"]
        if saved.get("reward_version") != reward_version or saved.get("value_target_version") != target_version:
            raise ValueError("The saved PPO run uses a different reward contract")
        if saved.get("game_assembly_sha256") != ALPHA_GAME:
            raise ValueError("PPO trajectories must come from the current game build")
        if saved["format"] != contract["format"] or any(previous.get(k) != v for k, v in contract["settings"].items()):
            raise ValueError("The PPO run configuration changed")
    current = checkpoints / "current"
    resume = current.exists()
    profile = TrainConfig.from_profile(settings.config) if settings.config else None
    rates = LearningRates.load(settings.learning_rates) if settings.learning_rates else None
    initial = Path(settings.checkpoint)
    if fresh and initial.exists():
        start = json.loads((initial / "manifest.json").read_text())
        if (start["progress"].get("initial_seed") != settings.initial_seed
                or start["progress"].get("reward_version") != reward_version
                or start["progress"].get("updates") != 0):
            raise ValueError("The dense PPO starting checkpoint differs from the requested random initialization")
    create = fresh and not initial.exists()
    if fresh and resume and (create or not identity.is_file()):
        raise ValueError("Dense PPO resume requires its original initialization and run identity")
    if denoise and not resume:
        raise ValueError("Plateau adjustment requires a resumable PPO checkpoint")
    if create:
        import torch
        from main.encoding.vocabulary import Vocabulary
        from main.network.model import PolicyNetwork

        torch.manual_seed(settings.initial_seed)
        model_profile = json.loads(Path(settings.config).read_text())["model"] if settings.config else {}
        model_config = ModelConfig(**(model_profile | dict(
            asymmetric_value=True, outside_win_probability=False, dense_progress_rewards=True)))
        training = profile or TrainConfig()
        learner = Learner(PolicyNetwork(model_config).to(device), Vocabulary.from_frames([], model_config),
                          training.with_rates(rates) if rates else training)
        manifest = {}
    else:
        learner, manifest = Learner.load(current if resume else initial, device, weights_only=not (resume or fresh),
                                         training=None if resume or fresh else profile,
                                         rates=None if resume or fresh else rates)
    if (learner.model.config.reward_version != reward_version
            or resume and manifest.get("progress", {}).get("reward_version") != reward_version):
        raise ValueError("The PPO checkpoint uses a different reward contract")
    if not fresh:
        gate = learner.checkpoint_metadata.get("value_gate") or {}
        warmup_calibrated = bool(gate.get("passed") and "min_outside_ev" in gate and "min_combat_ev" in gate)
        if not warmup_calibrated:
            if (gate.get("value_target_version") != target_version or not gate.get("passed") or not gate.get("parity")
                    or any((gate.get("ev_by_phase", {}).get(k) or 0) < .1 for k in ("combat", "outside"))):
                raise ValueError("A10 PPO requires the paired teacher win gate and both held-out phase EVs")
            if not resume and (gate.get("policy_digest") != policy_digest(learner.model)
                               or set(gate.get("seeds", {})) != set(settings.characters)):
                raise ValueError("The paired calibration must describe the starting policy and its characters")
    if settings.ascensions and settings.ascensions[0] != learner.config.ascension:
        raise ValueError("The starting checkpoint or profile and PPO ascension differ")
    if denoise:
        reduce_noise(learner)
    cfg = learner.config
    if cfg.ppo_batch_size % cfg.ppo_step_size or cfg.ppo_step_size % cfg.logical_batch_size:
        raise ValueError("PPO batch must divide into step sizes that are multiples of the loader batch")
    if create:
        learner.save(initial, extra=dict(initial_seed=settings.initial_seed))
    if fresh:
        print(json.dumps(dict(reward_version=reward_version, initial=str(initial), resuming=resume)), flush=True)
    write_run(identity, contract)
    last = manifest.get("progress", {}).get("ppo_round", 0) if resume else 0
    history = dict(iterations={})
    if last:
        latest_report = output / f"round-{last:04d}" / "report.json"
        if not latest_report.is_file() and learner.checkpoint_metadata.get("ppo_report"):
            write_run(latest_report, learner.checkpoint_metadata["ppo_report"])
    if iterations is not None:
        for number in range(1, last + 1):
            summary = output / f"round-{number:04d}" / "report.json"
            if summary.is_file():
                history["iterations"][str(number)] = json.loads(summary.read_text())
    final_checkpoint = checkpoints / "round-0010"
    if last == 10 and not final_checkpoint.exists():
        archive_checkpoint(current, final_checkpoint)
    rounds = count(last + 1) if iterations is None else range(last + 1, iterations + 1)
    with ExitStack() as stack:
        pool = (
            stack.enter_context(
                Samplers(
                    lambda: AlphaEngine(root=settings.engine_root, privileged=True),
                    learner.model,
                    learner.vocabulary,
                    engines=settings.workers,
                    processes=settings.processes,
                    bias_budget=bias_budget(learner.model.config),
                )
            )
            if iterations is None or last < iterations
            else None
        )
        if pool is not None:
            start_replay_server()
        for number in rounds:
            directory = output / f"round-{number:04d}"
            directory.mkdir(exist_ok=True)
            exclude = excluded_seeds([*settings.exclude_seeds, settings.dev_seeds],
                                     learner.checkpoint_metadata.get("training_seeds", []) +
                                     learner.checkpoint_metadata.get("validation_seeds", []))
            runner = RolloutRunner(learner.model, learner.vocabulary, precision=cfg.precision,
                                   version=learner.policy_version, ascension=cfg.ascension, max_steps=settings.max_steps,
                                   temperatures=cfg.temperatures, two_chain=True, reward_version=reward_version,
                                   iteration=number)
            t0 = time.monotonic()
            waves = {}
            wave_timings = {}
            seeds_used = set()
            # Add full waves until 32k new macros have actually been collected.
            # Each seed occurs in one game, including after resuming an interrupted wave.
            collected_macros = 0
            while collected_macros < cfg.ppo_batch_size:
                slot = len(waves)
                name = f"runs-{slot:03d}"
                batch = round_seeds(f"{settings.seed_root}:full:{slot}", number,
                                    min(settings.runs_per_character, 16), exclude | seeds_used, settings.characters)
                seeds_used.update(seed for lst in batch.values() for seed in lst)
                jobs = start_jobs(batch, 1, name, ("act", 4))
                collected_macros += _wave(pool, runner, directory/name, jobs, practice_mode=False, timings=wave_timings)
                waves[name] = directory/name
            planning_started = time.monotonic()
            choices = practice.planned_starts(output, number, learner.model, learner.vocabulary,
                                             settings.fight_groups, f"{settings.seed_root}:{number}")
            planning_seconds = time.monotonic() - planning_started
            if choices:
                jobs = []
                for i, row in enumerate(choices):
                    group = f"practice-{number}-{i}"
                    jobs.append((row["character"], dict(seed=row["seed"], run_id=group, group=group,
                                resume=row["path"], fresh_seed=row["fresh_seed"], until_fight_end=True), None))
                _wave(pool, runner, directory/"practice", jobs, practice_mode=True, timings=wave_timings)
                waves["practice"] = directory/"practice"
            pool.clear_tables()
            collected = time.monotonic()
            gae.price(waves, size=cfg.ppo_batch_size, seed=f"{settings.seed_root}:{number}:ppo",
                      model=learner.model, vocabulary=learner.vocabulary, engine_root=settings.engine_root)
            priced = time.monotonic()
            updates = gae.fit_epochs(learner, waves, epochs=cfg.ppo_epochs, clip=settings.clip,
                                     window_shards=settings.window_shards, seed=f"{settings.seed_root}:{number}:epochs",
                                     target_kl=cfg.target_kl)
            epoch_seconds = [m["duration_seconds"] for m in updates]
            finished = time.monotonic()
            counts = {k: RunShards(v).macros for k,v in waves.items()}
            practiced = read_index(waves["practice"]) if "practice" in waves else []
            report = dict(complete=True, iteration=number, decisions=counts, updates=updates,
                          sampling_decisions_per_second=sum(w["new_decisions"] for w in wave_timings.values()) / (collected - t0),
                          collection_seconds=collected - t0, wave_timings=wave_timings, practice_plan_seconds=planning_seconds,
                          gae_seconds=priced - collected, ppo_epoch_seconds=epoch_seconds,
                          training_decisions_per_second=sum(m["samples"] for m in updates) / (finished-collected),
                          practice_p=[row["p_win"] for row in choices],
                          practice_wins=sum(row.get("outcome") == "practice_win" for row in practiced))
            extra = dict(ppo_round=number, ppo_report=report, training_seeds=sorted(seeds_used))
            learner.save(current, extra=extra)
            if number == 10:
                archive_checkpoint(current, final_checkpoint)
            write_run(directory/"report.json", report)
            if iterations is not None:
                history["iterations"][str(number)] = report
    if iterations is not None and iterations >= 10:
        if len(history["iterations"]) < 10 or any(min(u["distinct_decisions"] for u in history["iterations"][str(i)]["updates"]) < 32768
                                                  for i in range(1, 11)):
            raise ValueError("Formal comparison needs ten recorded rounds of at least 32,768 decisions each")
        del learner
        history["evaluation"] = compare_a10_checkpoints(output/"evaluation-0010", settings.checkpoint, final_checkpoint,
                                                       device, settings, baseline="initial" if fresh else "distilled")
    return history
