"""Joint A10 run/practice collection and two-chain PPO updates."""
import fcntl
import hashlib
import json
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import count
from pathlib import Path

import torch

from main.data.index import INDEX, read_index
from main.data.shards import RunShards
from main.env.dist import SINGLE, all_gather_object, barrier, broadcast_object, destroy_distributed, init_distributed
from main.env.protocol import ALPHA_GAME, CHARACTERS
from main.env.engine import AlphaEngine
from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION
from main.env.value_boundaries import value_target_version
from main.env.seeds import excluded_seeds, round_seeds
from main.learn import gae, practice
from main.learn.combat_targets import VALUE_READ_ENGINES, FightTargets
from main.learn.loader import start_replay_server
from main.learn.trainer import Learner
from main.network.config import LearningRates, ModelConfig, TrainConfig
from main.network.model import PolicyNetwork
from main.network.checkpoint import archive_checkpoint
from main.play.evaluation import compare_a10_checkpoints
from main.play.groups import WaveWriter, merge_rank_waves, start_jobs
from main.play.native_pool import NativeRustEngine, NativeSamplers, is_native_rust_engine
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
    character_runs: dict[str, int] | None = None

    def __post_init__(self):
        if min(self.runs_per_character, self.workers, self.window_shards, self.max_steps) < 1 or self.fight_groups < 0:
            raise ValueError("Invalid PPO collection or replay size")
        if self.processes is not None and self.processes < 1:
            raise ValueError("Sampling needs a positive process count")
        if self.character_runs is not None:
            unknown = set(self.character_runs) - set(self.characters)
            if unknown or any(type(v) is not int or v < 1 for v in self.character_runs.values()):
                raise ValueError("character_runs must map active characters to positive integers")
        if self.initial_seed is not None and (self.ascensions != [10, 10]
                or sorted(self.characters) != sorted(CHARACTERS)):
            raise ValueError("Fresh dense PPO requires all six characters at A10")


def _wave_per_character(settings, ppo_batch_size, slot):
    scale = max(1, ppo_batch_size // 32768) if slot == 0 else 1
    return min(settings.runs_per_character, max(16, 96 * scale // max(len(settings.characters), 1)))


def _first_wave_size(directory, settings, ppo_batch_size):
    size = _wave_per_character(settings, ppo_batch_size, 0)
    refill = _wave_per_character(settings, ppo_batch_size, 1)
    if size == refill:
        return size
    plan = directory / "first-wave-size.json"
    if plan.exists():
        return json.loads(plan.read_text())
    if (directory / "runs-000").exists():
        # A round started before scaled waves used the refill size.
        return refill
    write_run(plan, size)
    return size


def _wave(pool, runner, directory, jobs, *, practice_mode, timings=None, dist_ctx=None):
    started = time.monotonic()
    distributed = dist_ctx is not None and dist_ctx.is_distributed
    resumed_runs = 0
    if distributed:
        plan = None
        if dist_ctx.is_main:
            previous = WaveWriter(directory, resume=True, fight_entries=True, async_io=False)
            try:
                plan = ([job for job in jobs if job[1]["run_id"] not in previous.done], sum(previous.phases.values()))
                resumed_runs = previous.written
            finally:
                previous.close_files()
        todo, resumed = broadcast_object(plan, dist_ctx)
        todo = todo[dist_ctx.rank::dist_ctx.world_size]
        rank_dir = directory / f".rank-{dist_ctx.rank}"
        if rank_dir.exists():
            shutil.rmtree(rank_dir)
        writer = WaveWriter(rank_dir, resume=False, fight_entries=True)
    else:
        writer = WaveWriter(directory, resume=True, fight_entries=True)
        resumed = sum(writer.phases.values())
        todo = [job for job in jobs if job[1]["run_id"] not in writer.done]
    try:
        if todo:
            shard_frames = not isinstance(pool, NativeSamplers)
            pool.collect(
                runner,
                todo,
                sample=True,
                on_run=lambda _, run: writer.add(run),
                layout=dict(
                    SEGMENTS,
                    combat_frames=True,
                    fight_entries=True,
                    entry_saves=not practice_mode,
                    shard_frames=shard_frames,
                ),
            )
    finally:
        writer.close_files()
    written, failed = writer.written, writer.failed
    if distributed:
        barrier(dist_ctx)
        counts = all_gather_object((written, dict(failed)), dist_ctx)
        written = resumed_runs + sum(n for n, _ in counts)
        failed = Counter()
        for _, errors in counts:
            failed.update(errors)
        if dist_ctx.is_main:
            merge_rank_waves(directory, [directory / f".rank-{r}" for r in range(dist_ctx.world_size)])
        barrier(dist_ctx)
        written = broadcast_object(written, dist_ctx)
    if failed:
        if not practice_mode or sum(failed.values()) > 2 or written == 0:
            raise ValueError(f"Native collection failed in {directory}: {dict(failed)}")
        if not distributed or dist_ctx.is_main:
            print(json.dumps(dict(warning="practice_collection_partial_failure", directory=str(directory),
                                  failed=dict(failed), written=written)), flush=True)
    decisions = RunShards(directory).macros
    if timings is not None:
        timings[directory.name] = dict(seconds=time.monotonic() - started, new_decisions=decisions - resumed,
                                       resumed_decisions=resumed, collector=pool.timing if todo else None)
    return decisions


class _CollectionActor(PolicyNetwork):
    def graphed(self, enabled=True):
        # CUDA graph capture disallows concurrent CUDA work in the training thread.
        return super().graphed(False)


def _sync_actor(actor, model, device):
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
    with torch.no_grad():
        actor.load_state_dict(model.state_dict())
    if cuda:
        # Publish the device-to-device copies before the worker uses its own stream.
        torch.cuda.current_stream(device).synchronize()


def _full_wave(pool, runner, directory, settings, batch_size, number, slot, exclude, timings, dist_ctx=SINGLE):
    name = f"runs-{slot:03d}"
    if slot == 0:
        size = _first_wave_size(directory, settings, batch_size) if dist_ctx.is_main else None
        per_char = broadcast_object(size, dist_ctx)
    else:
        per_char = _wave_per_character(settings, batch_size, slot)
    counts = ({c: settings.character_runs.get(c, per_char) for c in settings.characters}
              if settings.character_runs else per_char)
    batch = round_seeds(f"{settings.seed_root}:full:{slot}", number, counts, exclude, settings.characters)
    jobs = start_jobs(batch, 1, name, ("act", 4))
    macros = _wave(pool, runner, directory/name, jobs, practice_mode=False, timings=timings, dist_ctx=dist_ctx)
    return macros, {seed for seeds in batch.values() for seed in seeds}


def _prefetch_wave(device, pool, runner, directory, settings, batch_size, number, exclude):
    timings = {}
    stream = torch.cuda.Stream(device=device) if torch.device(device).type == "cuda" else None
    with torch.cuda.stream(stream) if stream is not None else nullcontext():
        started = time.monotonic()
        try:
            macros, seeds = _full_wave(pool, runner, directory, settings, batch_size, number, 0, exclude, timings)
        finally:
            if stream is not None:
                stream.synchronize()
    return macros, seeds, timings, started, time.monotonic()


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


def _run_periodic_eval(checkpoint, dev_seeds, output_dir, *, device, ascension, workers):
    cmd = [
        sys.executable, "-m", "main", "--device", str(device), "evaluate",
        "--checkpoint", str(checkpoint),
        "--weights", "ema",
        "--precision", "fp32",
        "--ascension", str(ascension),
        "--seeds", str(dev_seeds),
        "--workers", str(max(1, min(64, int(workers)))),
        "--output", str(output_dir),
    ]
    subprocess.run(cmd, check=True)


def run(output, settings, device, checkpoints, iterations, *, denoise=False,
        archive_every=None, eval_every=None):
    if archive_every is not None and archive_every < 0:
        raise ValueError("archive_every must be non-negative")
    if eval_every is not None and eval_every < 0:
        raise ValueError("eval_every must be non-negative")
    output, checkpoints = Path(output), Path(checkpoints)
    already = torch.distributed.is_available() and torch.distributed.is_initialized()
    dist_ctx = init_distributed(device)
    try:
        with ExitStack() as locks:
            if dist_ctx.is_main:
                for directory in sorted({output.resolve(), checkpoints.resolve()}):
                    directory.mkdir(parents=True, exist_ok=True)
                    lock = locks.enter_context((directory / ".training.lock").open("a"))
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        raise ValueError(f"Another trainer is writing to {directory}") from None
            barrier(dist_ctx)
            result = _run(
                output, settings, dist_ctx.device, checkpoints, iterations, denoise,
                dist_ctx=dist_ctx, archive_every=archive_every, eval_every=eval_every,
            )
            barrier(dist_ctx)
            return result
    finally:
        if dist_ctx.is_distributed and not already:
            destroy_distributed()



KEEP_RAW_ROUNDS = 3


def prune_round_artifacts(output, completed_round, *, keep=KEEP_RAW_ROUNDS):
    """Remove raw trajectory/practice/fight shards older than the retained practice window,
    keeping report.json and practice-starts.json for every round."""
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
            if (child.name.startswith("runs-")
                    or child.name in ("practice", "fights", "accepted")
                    or child.name.endswith(".jsonl.gz")):
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
                removed.append(child)
    return removed


def _config_digest(content):
    return hashlib.sha256(json.dumps(content, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sampling_summary(waves):
    runs = 0
    wins = 0
    by_character = {}
    for name, directory in waves.items():
        if name == "practice" or not (Path(directory) / INDEX).is_file():
            continue
        for row in read_index(directory):
            character = row.get("character") or "unknown"
            won = bool(row.get("victory")) or row.get("outcome") == "win"
            runs += 1
            wins += int(won)
            entry = by_character.setdefault(character, [0, 0])
            entry[0] += int(won)
            entry[1] += 1
    return dict(
        sampling_runs=runs,
        sampling_wins=wins,
        sampling_win_rate=(wins / runs) if runs else None,
        sampling_by_character={
            character: dict(wins=w, runs=n, win_rate=w / n)
            for character, (w, n) in sorted(by_character.items())
        },
    )


def _run(output, settings, device, checkpoints, iterations, denoise, *, dist_ctx=SINGLE,
         archive_every=None, eval_every=None):
    identity = output / "iterate.json"
    saved = json.loads(identity.read_text()) if identity.is_file() else None
    fresh = settings.initial_seed is not None
    current = checkpoints / "current"
    resume = current.exists()
    initial = Path(settings.checkpoint)
    baseline = initial if fresh else checkpoints / "ppo-start"
    if saved is None and (resume or any(output.glob("round-*")) or any(checkpoints.glob("round-*"))
                          or (not fresh and baseline.exists())):
        raise ValueError("Existing PPO checkpoints or rounds require their original run identity")
    if not resume and (any(output.glob("round-*/report.json")) or any(checkpoints.glob("round-*"))):
        raise ValueError("PPO reports or archived rounds exist without their current checkpoint")
    if resume and not baseline.is_dir():
        raise ValueError("PPO resume requires its original starting checkpoint")
    recorded_settings = asdict(settings)
    if not fresh:
        recorded_settings.pop("initial_seed")
    if settings.character_runs is None:
        recorded_settings.pop("character_runs")
    legacy_settings = recorded_settings.copy()
    profile_content = Path(settings.config).read_bytes() if settings.config else None
    rate_content = Path(settings.learning_rates).read_bytes() if settings.learning_rates else None
    if profile_content is not None:
        recorded_settings["config_sha256"] = hashlib.sha256(profile_content).hexdigest()
    if rate_content is not None:
        recorded_settings["learning_rates_sha256"] = hashlib.sha256(rate_content).hexdigest()
    if saved is not None and (not saved.get("experiment_id")
                              or saved.get("settings") not in (recorded_settings, legacy_settings)):
        raise ValueError("The PPO experiment identity or settings changed")
    profile_data = json.loads(profile_content) if profile_content is not None else None
    profile = TrainConfig(**profile_data["training"]) if profile_data is not None else None
    try:
        rates = LearningRates(**json.loads(rate_content)) if rate_content is not None else None
    except TypeError as exc:
        raise ValueError("Invalid learning-rate file") from exc
    create = fresh and not initial.exists()
    if denoise and not resume:
        raise ValueError("Plateau adjustment requires a resumable PPO checkpoint")
    if create:
        from main.encoding.vocabulary import Vocabulary

        torch.manual_seed(settings.initial_seed)
        model_profile = profile_data["model"] if profile_data is not None else {}
        model_config = ModelConfig(**(model_profile | dict(
            asymmetric_value=True, outside_win_probability=False, dense_progress_rewards=True)))
        training = profile or TrainConfig()
        learner = Learner(PolicyNetwork(model_config).to(device), Vocabulary.from_frames([], model_config),
                          training.with_rates(rates) if rates else training)
        manifest = {}
    else:
        learner, manifest = Learner.load(initial, device, weights_only=not fresh,
                                         training=None if fresh else profile, rates=None if fresh else rates)
        if fresh and (manifest["progress"].get("initial_seed") != settings.initial_seed
                      or manifest["progress"].get("updates") != 0):
            raise ValueError("The dense PPO starting checkpoint differs from the requested random initialization")
    reward_version = DENSE_REWARD_VERSION if fresh or learner.model.config.dense_progress_rewards else GAE_REWARD_VERSION
    target_version = value_target_version(reward_version)
    training_identity = asdict(learner.config)
    if not learner.config.async_collection:
        training_identity.pop("async_collection")  # Preserve pre-async checkpoint identities.
    if learner.config.outside_value_backbone_grad_scale is None:
        training_identity.pop("outside_value_backbone_grad_scale")
    if learner.config.advantage_clip is None:
        training_identity.pop("advantage_clip")
    if not learner.config.act_stratified_gae:
        training_identity.pop("act_stratified_gae")
    if not learner.config.practice_use_aux:
        training_identity.pop("practice_use_aux")
    experiment_id = saved["experiment_id"] if saved else broadcast_object(uuid.uuid4().hex if dist_ctx.is_main else None, dist_ctx)
    contract = dict(format="two-chain-ppo-v3", experiment_id=experiment_id,
                    game_assembly_sha256=ALPHA_GAME, reward_version=reward_version, value_target_version=target_version,
                    settings=recorded_settings, starting_policy_digest=policy_digest(learner.model),
                    vocabulary_digest=learner.vocabulary.digest,
                    config_digest=_config_digest(dict(profile=profile_data, rates=asdict(rates) if rates else None,
                                                      training=training_identity, model=asdict(learner.model.config))))
    legacy_contract = dict(contract, settings=legacy_settings)
    if saved is not None and saved not in (contract, legacy_contract):
        raise ValueError("The starting policy or configuration of the PPO experiment changed")
    run_identity_sha256 = _config_digest(contract)
    if resume:
        del learner
        learner, manifest = Learner.load(current, device)
        progress = manifest["progress"]
        # An interrupted upgrade can leave a legacy current beside the upgraded iterate.json.
        if "run_identity_sha256" in progress:
            matches = (saved == contract and progress["run_identity_sha256"] == run_identity_sha256
                       and progress.get("ppo_experiment") == contract)
        else:
            matches = progress.get("ppo_experiment") in (saved, legacy_contract)
        if not matches:
            raise ValueError("The current checkpoint belongs to a different PPO experiment")
    if (learner.model.config.reward_version != reward_version
            or resume and manifest.get("progress", {}).get("reward_version") != reward_version):
        raise ValueError("The PPO checkpoint uses a different reward contract")
    if not fresh:
        gate = learner.checkpoint_metadata.get("value_gate") or {}
        warmup_calibrated = bool(
            (gate.get("passed") or gate.get("continued_with_low_ev"))
            and "min_outside_ev" in gate
            and "min_combat_ev" in gate
        )
        if not warmup_calibrated:
            if (gate.get("value_target_version") != target_version or not gate.get("passed") or not gate.get("parity")
                    or any((gate.get("ev_by_phase", {}).get(k) or 0) < .1 for k in ("combat", "outside"))):
                raise ValueError("A10 PPO requires the paired teacher win gate and both held-out phase EVs")
            if not resume and (gate.get("policy_digest") != contract["starting_policy_digest"]
                               or set(gate.get("seeds", {})) != set(settings.characters)):
                raise ValueError("The paired calibration must describe the starting policy and its characters")
    if settings.ascensions and settings.ascensions[0] != learner.config.ascension:
        raise ValueError("The starting checkpoint or profile and PPO ascension differ")
    if denoise:
        reduce_noise(learner)
    cfg = learner.config
    if cfg.async_collection and dist_ctx.is_distributed:
        raise ValueError("async_collection is not supported with distributed multi-GPU PPO")
    if cfg.ppo_batch_size % cfg.ppo_step_size or cfg.ppo_step_size % cfg.logical_batch_size:
        raise ValueError("PPO batch must divide into step sizes that are multiples of the loader batch")
    learner.checkpoint_metadata["ppo_experiment"] = contract
    if dist_ctx.is_main and saved != contract:
        write_run(identity, contract)
    if dist_ctx.is_main and not baseline.exists():
        learner.save(baseline, extra=dict(initial_seed=settings.initial_seed) if fresh else None)
    barrier(dist_ctx)
    if create and not dist_ctx.is_main:
        del learner
        learner, manifest = Learner.load(baseline, device)
    if fresh and dist_ctx.is_main:
        print(json.dumps(dict(reward_version=reward_version, initial=str(initial), resuming=resume)), flush=True)
    last = manifest.get("progress", {}).get("ppo_round", 0) if resume else 0
    history = dict(iterations={})
    if last and dist_ctx.is_main:
        latest_report = output / f"round-{last:04d}" / "report.json"
        if not latest_report.is_file() and learner.checkpoint_metadata.get("ppo_report"):
            write_run(latest_report, learner.checkpoint_metadata["ppo_report"])
    barrier(dist_ctx)
    if iterations is not None:
        for number in range(1, last + 1):
            summary = output / f"round-{number:04d}" / "report.json"
            if summary.is_file():
                history["iterations"][str(number)] = json.loads(summary.read_text())
    final_checkpoint = checkpoints / "round-0010"
    if dist_ctx.is_main and last == 10 and not final_checkpoint.exists():
        archive_checkpoint(current, final_checkpoint)
    barrier(dist_ctx)
    rounds = count(last + 1) if iterations is None else range(last + 1, iterations + 1)
    with ExitStack() as stack:
        actor = learner.model
        if cfg.async_collection and (iterations is None or last < iterations):
            actor = _CollectionActor(learner.model.config).to(device).eval().requires_grad_(False)
            actor.enable_compile(cfg.compile_model)
        prefetch = next_runner = None
        training_resumed = training_finished = 0.
        use_native = is_native_rust_engine(settings.engine_root)
        engine_factory = (
            (lambda: NativeRustEngine(privileged=True))
            if use_native
            else (lambda: AlphaEngine(root=settings.engine_root, privileged=True))
        )
        pool = (
            stack.enter_context(
                NativeSamplers(
                    actor,
                    learner.vocabulary,
                    engines=settings.workers,
                    processes=settings.processes,
                    bias_budget=bias_budget(learner.model.config),
                )
                if use_native
                else Samplers(
                    engine_factory,
                    actor,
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
            workers = {"workers": max(4, VALUE_READ_ENGINES // dist_ctx.world_size)} if dist_ctx.is_distributed else {}
            scorer = FightTargets(actor, learner.vocabulary, stack,
                                  engine_factory=engine_factory, **workers)
            if cfg.async_collection:
                executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prefetch")
                stack.callback(executor.shutdown, wait=True, cancel_futures=True)

        def make_runner(number):
            return RolloutRunner(actor, learner.vocabulary, precision=cfg.precision,
                                 version=learner.policy_version, ascension=cfg.ascension, max_steps=settings.max_steps,
                                 temperatures=cfg.temperatures, two_chain=True, reward_version=reward_version,
                                 iteration=number)

        for number in rounds:
            directory = output / f"round-{number:04d}"
            directory.mkdir(exist_ok=True)
            exclude = excluded_seeds([*settings.exclude_seeds, settings.dev_seeds],
                                     learner.checkpoint_metadata.get("training_seeds", []) +
                                     learner.checkpoint_metadata.get("validation_seeds", []))
            t0 = time.monotonic()
            waves = {}
            prefetched = prefetch is not None
            overlap = 0.
            if prefetched:
                collected_macros, seeds_used, wave_timings, started, ended = prefetch.result()
                overlap = max(0., min(ended, training_finished) - max(started, training_resumed))
                runner = next_runner
                waves["runs-000"] = directory/"runs-000"
                prefetch = None
            else:
                if cfg.async_collection:
                    _sync_actor(actor, learner.model, device)
                runner = make_runner(number)
                collected_macros, seeds_used, wave_timings = 0, set(), {}

            while collected_macros < cfg.ppo_batch_size:
                slot = len(waves)
                macros, seeds = _full_wave(pool, runner, directory, settings, cfg.ppo_batch_size,
                                           number, slot, exclude | seeds_used, wave_timings, dist_ctx)
                collected_macros += macros
                seeds_used.update(seeds)
                name = f"runs-{slot:03d}"
                waves[name] = directory/name
            planning_started = time.monotonic()
            choices = None
            if dist_ctx.is_main:
                choices = practice.planned_starts(
                    output, number, actor, learner.vocabulary,
                    settings.fight_groups, f"{settings.seed_root}:{number}",
                    **({"use_aux": True} if cfg.practice_use_aux else {}),
                )
            choices = broadcast_object(choices, dist_ctx)
            planning_seconds = time.monotonic() - planning_started
            if choices:
                jobs = []
                for i, row in enumerate(choices):
                    group = f"practice-{number}-{i}"
                    jobs.append((row["character"], dict(seed=row["seed"], run_id=group, group=group,
                                resume=row["path"], fresh_seed=row["fresh_seed"], until_fight_end=True), None))
                _wave(pool, runner, directory/"practice", jobs, practice_mode=True, timings=wave_timings, dist_ctx=dist_ctx)
                waves["practice"] = directory/"practice"
            pool.clear_tables()
            collected = time.monotonic()
            counts = {k: RunShards(v).macros for k, v in waves.items()}
            step_size = min(cfg.ppo_step_size, cfg.ppo_batch_size)
            train_size = max(cfg.ppo_batch_size, (sum(counts.values()) // step_size) * step_size)
            gae.price(waves, size=train_size, seed=f"{settings.seed_root}:{number}:ppo",
                      model=actor, vocabulary=learner.vocabulary, scorer=scorer, dist_ctx=dist_ctx,
                      act_stratified=cfg.act_stratified_gae)
            priced = time.monotonic()
            def start_prefetch(epoch, report):
                nonlocal prefetch, next_runner, training_resumed
                if epoch != 0:
                    return
                next_number = number + 1
                next_directory = output / f"round-{next_number:04d}"
                next_directory.mkdir(exist_ok=True)
                _sync_actor(actor, learner.model, device)
                next_runner = make_runner(next_number)
                prefetch = executor.submit(_prefetch_wave, device, pool, next_runner, next_directory, settings,
                                           cfg.ppo_batch_size, next_number, exclude | seeds_used)
                training_resumed = time.monotonic()

            can_prefetch = cfg.async_collection and (iterations is None or number < iterations)
            updates = gae.fit_epochs(learner, waves, epochs=cfg.ppo_epochs, clip=settings.clip,
                                     window_shards=settings.window_shards, seed=f"{settings.seed_root}:{number}:epochs",
                                     target_kl=cfg.target_kl, dist_ctx=dist_ctx, **({"on_epoch_end": start_prefetch} if can_prefetch else {}))
            training_finished = time.monotonic()
            epoch_seconds = [m["duration_seconds"] for m in updates]
            finished = time.monotonic()
            practiced = read_index(waves["practice"]) if "practice" in waves else []
            report = dict(complete=True, iteration=number, decisions=counts, updates=updates,
                          sampling_decisions_per_second=sum(w["new_decisions"] for w in wave_timings.values()) / (collected - t0),
                          collection_seconds=collected - t0, wave_timings=wave_timings, practice_plan_seconds=planning_seconds,
                          gae_seconds=priced - collected, ppo_epoch_seconds=epoch_seconds,
                          training_decisions_per_second=sum(m["samples"] for m in updates) / (finished-collected),
                          practice_p=[row["p_win"] for row in choices],
                          practice_wins=sum(row.get("outcome") == "practice_win" for row in practiced),
                          **_sampling_summary(waves))
            if cfg.async_collection:
                report.update(async_prefetched=prefetched, prefetch_overlap_seconds=overlap)
            extra = dict(run_identity_sha256=run_identity_sha256, ppo_round=number,
                         ppo_report=report, training_seeds=sorted(seeds_used))
            if dist_ctx.is_main:
                learner.save(current, extra=extra)
                if number == 10:
                    archive_checkpoint(current, final_checkpoint)
                periodic_archive = (archive_every and number % archive_every == 0) or (
                    eval_every and number % eval_every == 0
                )
                if periodic_archive and number != 10:
                    archive_checkpoint(current, checkpoints / f"round-{number:04d}")
                write_run(directory/"report.json", report)
                prune_round_artifacts(output, number)
            else:
                prior = learner.checkpoint_metadata.get("training_seeds", [])
                learner.checkpoint_metadata["training_seeds"] = sorted(set(prior) | seeds_used)
            barrier(dist_ctx)
            if eval_every and number % eval_every == 0 and settings.dev_seeds:
                if hasattr(pool, "rest"):
                    pool.rest()
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
                if dist_ctx.is_main:
                    eval_ckpt = final_checkpoint if number == 10 else checkpoints / f"round-{number:04d}"
                    eval_out = output / f"eval-r{number:04d}-ema"
                    if not (eval_out / "report.json").is_file():
                        _run_periodic_eval(
                            eval_ckpt, settings.dev_seeds, eval_out,
                            device=device, ascension=cfg.ascension, workers=settings.workers,
                        )
                barrier(dist_ctx)
            if iterations is not None:
                history["iterations"][str(number)] = report
    if iterations is not None and iterations >= 10:
        if len(history["iterations"]) < 10 or any(min(u["distinct_decisions"] for u in history["iterations"][str(i)]["updates"]) < 32768
                                                  for i in range(1, 11)):
            raise ValueError("Formal comparison needs ten recorded rounds of at least 32,768 decisions each")
        del learner
        barrier(dist_ctx)
        if dist_ctx.is_main:
            history["evaluation"] = compare_a10_checkpoints(output/"evaluation-0010", baseline, final_checkpoint,
                                                       device, settings, baseline="initial" if fresh else "distilled")
        barrier(dist_ctx)
    return history
