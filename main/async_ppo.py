"""Cross-process Actor-Learner asynchronous two-chain PPO pipeline.

Runs sampling (Actor group) and pricing/optimization (Learner group) in completely
separate OS processes (and optionally disjoint GPU subsets via CUDA_VISIBLE_DEVICES),
eliminating Python GIL contention, TorchDynamo/Inductor cross-thread conflicts, and
preserving Actor `SamplingGraphs` CUDA Graphs at 100% speed.

Bounded staleness (`max_lag`, default 1) is enforced via an atomic file-based IPC
directory (in `/dev/shm` when available):
- Learner publishes `bootstrap.json` after verifying contract/checkpoints and acquiring locks.
- Actor collects round `N` (`runs-*` + `practice` with `obs-cache/`), atomically writes
  `ready/round-NNNN.json`, and immediately starts round `N+1` while Learner prices & trains `N`,
  blocking only if round `N - max_lag` has not yet been committed in `done/`.
- After each round, Learner atomically publishes versioned immutable weight snapshots
  `weights/vNNNNNN.pt` + `weights/latest.json` (retaining the latest 2 snapshots) and writes
  `done/round-NNNN.json`. Actor reloads the newest published weights before starting every round.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import signal
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import ExitStack
from dataclasses import asdict
from itertools import count
from pathlib import Path

import torch

from main.data.index import read_index
from main.data.shards import RunShards
from main.env.dist import SINGLE, barrier, broadcast_object, destroy_distributed, init_distributed
from main.env.engine import AlphaEngine
from main.env.protocol import ALPHA_GAME
from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION
from main.env.seeds import excluded_seeds
from main.env.value_boundaries import value_target_version
from main.learn import gae, practice
from main.learn.combat_targets import VALUE_READ_ENGINES, FightTargets
from main.learn.loader import start_replay_server
from main.learn.trainer import Learner
from main.network.checkpoint import archive_checkpoint
from main.network.config import LearningRates, ModelConfig, TrainConfig
from main.network.model import PolicyNetwork
from main.play.evaluation import compare_a10_checkpoints
from main.play.native_pool import NativeRustEngine, NativeSamplers, is_native_rust_engine
from main.play.rollout import RolloutRunner, policy_digest, write_run
from main.play.sampling import Samplers, bias_budget
from main.ppo import (
    KEEP_RAW_ROUNDS,
    _config_digest,
    _full_wave,
    _sampling_summary,
    _wave,
    prune_round_artifacts,
    reduce_noise,
)

ENV_IPC_DIR = "SPIRE_ASYNC_IPC_DIR"
ENV_ROLE = "SPIRE_ASYNC_ROLE"
POLL_SECONDS = 0.05


def parse_gpu_list(spec: str) -> list[str]:
    gpus = [item.strip() for item in str(spec).split(",") if item.strip()]
    if not gpus:
        raise ValueError(f"Expected non-empty comma-separated GPU list, got {spec!r}")
    return gpus


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class AsyncBus:
    """Atomic file-based IPC channel coordinating Actor and Learner process groups."""

    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.weights_dir = self.root / "weights"
        self.ready_dir = self.root / "ready"
        self.done_dir = self.root / "done"
        self.bootstrap_path = self.root / "bootstrap.json"
        self.latest_weights_path = self.weights_dir / "latest.json"
        self.stop_path = self.root / "stop"
        for d in (self.root, self.weights_dir, self.ready_dir, self.done_dir):
            d.mkdir(parents=True, exist_ok=True)

    def stopped(self) -> bool:
        return self.stop_path.exists()

    def request_stop(self, reason: str = "") -> None:
        if not self.stop_path.exists():
            try:
                _atomic_json(self.stop_path, {"reason": reason, "pid": os.getpid(), "time": time.time()})
            except OSError:
                pass

    def write_bootstrap(self, payload: dict) -> None:
        _atomic_json(self.bootstrap_path, payload)

    def wait_bootstrap(self, *, poll: float = POLL_SECONDS) -> dict:
        while not self.bootstrap_path.is_file():
            if self.stopped():
                raise RuntimeError("Async training stopped before bootstrap completed")
            time.sleep(poll)
        return json.loads(self.bootstrap_path.read_text(encoding="utf-8"))

    def publish_weights(self, model: torch.nn.Module, policy_version: int, round_num: int, *, keep: int = 2) -> Path:
        target = self.weights_dir / f"v{policy_version:06d}-r{round_num:04d}.pt"
        tmp = target.with_suffix(".pt.tmp")
        cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(cpu_state, tmp)
        os.replace(tmp, target)
        _atomic_json(
            self.latest_weights_path,
            {"policy_version": int(policy_version), "round": int(round_num), "path": str(target)},
        )
        # Retain the newest `keep` immutable snapshots so concurrent Actor ranks finish loading safely.
        snapshots = sorted(self.weights_dir.glob("v*.pt"), key=lambda p: p.stat().st_mtime)
        for old in snapshots[:-keep]:
            try:
                old.unlink()
            except OSError:
                pass
        return target

    def latest_weights(self) -> dict | None:
        if not self.latest_weights_path.is_file():
            return None
        return json.loads(self.latest_weights_path.read_text(encoding="utf-8"))

    def ready_path(self, round_num: int) -> Path:
        return self.ready_dir / f"round-{round_num:04d}.json"

    def done_path(self, round_num: int) -> Path:
        return self.done_dir / f"round-{round_num:04d}.json"

    def publish_ready(self, round_num: int, payload: dict) -> None:
        _atomic_json(self.ready_path(round_num), payload)

    def wait_ready(self, round_num: int, *, poll: float = POLL_SECONDS) -> tuple[dict, float]:
        path = self.ready_path(round_num)
        t0 = time.monotonic()
        while not path.is_file():
            if self.stopped():
                raise RuntimeError(f"Async training stopped while Learner waited for round {round_num}")
            time.sleep(poll)
        return json.loads(path.read_text(encoding="utf-8")), time.monotonic() - t0

    def publish_done(self, round_num: int, payload: dict) -> None:
        _atomic_json(self.done_path(round_num), payload)

    def wait_done(self, round_num: int, *, poll: float = POLL_SECONDS) -> tuple[dict, float]:
        path = self.done_path(round_num)
        t0 = time.monotonic()
        while not path.is_file():
            if self.stopped():
                raise RuntimeError(f"Async training stopped while Actor waited for round {round_num} completion")
            time.sleep(poll)
        return json.loads(path.read_text(encoding="utf-8")), time.monotonic() - t0


def required_done_round(round_num: int, last_round: int, max_lag: int) -> int | None:
    """Return the round that Learner must have committed before Actor starts `round_num`, or None."""
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    req = round_num - max_lag - 1
    return req if req > last_round else None


def _reload_actor_weights(model: torch.nn.Module, current_version: int, bus: AsyncBus, device, dist_ctx) -> tuple[int, int]:
    """Load the latest Learner weights if newer than `current_version`. Returns (policy_version, weight_round)."""
    meta = bus.latest_weights() if dist_ctx.is_main else None
    meta = broadcast_object(meta, dist_ctx)
    if meta is None or int(meta["policy_version"]) <= current_version:
        return current_version, -1
    state = torch.load(meta["path"], map_location=device, weights_only=True)
    with torch.no_grad():
        model.load_state_dict(state, strict=True)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    barrier(dist_ctx)
    return int(meta["policy_version"]), int(meta["round"])


def run_actor(output, settings, device, iterations, *, ipc_dir, max_lag: int = 1, actor_workers: int | None = None):
    """Actor process group: samples waves + practice with SamplingGraphs CUDA Graphs and posts ready rounds."""
    output = Path(output)
    bus = AsyncBus(ipc_dir)
    already = torch.distributed.is_available() and torch.distributed.is_initialized()
    dist_ctx = init_distributed(device)
    try:
        boot = bus.wait_bootstrap() if dist_ctx.is_main else None
        boot = broadcast_object(boot, dist_ctx)
        last = int(boot["last_round"])
        if iterations is not None and last >= iterations:
            return
        learner_view, _ = Learner.load(boot["checkpoint_dir"], dist_ctx.device, inference=True)
        actor = learner_view.model
        vocabulary = learner_view.vocabulary
        policy_version = int(boot["policy_version"])
        actor_weight_round = last
        reward_version = boot["reward_version"]
        ppo_batch_size = int(boot["ppo_batch_size"])
        ascension = int(boot["ascension"])
        precision = boot["precision"]
        temperatures = boot["temperatures"]
        workers = actor_workers if actor_workers is not None else settings.workers
        base_exclude = excluded_seeds(
            [*settings.exclude_seeds, settings.dev_seeds],
            list(boot.get("training_seeds", [])) + list(boot.get("validation_seeds", [])),
        )
        seen_seeds: set[str] = set()
        rounds = count(last + 1) if iterations is None else range(last + 1, iterations + 1)
        with ExitStack() as stack:
            pool = stack.enter_context(
                NativeSamplers(
                    actor,
                    vocabulary,
                    engines=workers,
                    processes=settings.processes,
                    bias_budget=bias_budget(actor.config),
                )
                if is_native_rust_engine(settings.engine_root)
                else Samplers(
                    lambda: AlphaEngine(root=settings.engine_root, privileged=True),
                    actor,
                    vocabulary,
                    engines=workers,
                    processes=settings.processes,
                    bias_budget=bias_budget(actor.config),
                )
            )
            start_replay_server()
            for number in rounds:
                if bus.stopped():
                    return
                actor_wait = 0.0
                req = required_done_round(number, last, max_lag)
                if req is not None:
                    if dist_ctx.is_main:
                        _, actor_wait = bus.wait_done(req)
                    actor_wait = float(broadcast_object(actor_wait, dist_ctx))
                new_ver, new_round = _reload_actor_weights(actor, policy_version, bus, dist_ctx.device, dist_ctx)
                if new_ver > policy_version:
                    policy_version = new_ver
                    actor_weight_round = new_round
                    pool.clear_tables()

                directory = output / f"round-{number:04d}"
                if dist_ctx.is_main:
                    directory.mkdir(parents=True, exist_ok=True)
                barrier(dist_ctx)

                runner = RolloutRunner(
                    actor,
                    vocabulary,
                    precision=precision,
                    version=policy_version,
                    ascension=ascension,
                    max_steps=settings.max_steps,
                    temperatures=temperatures,
                    two_chain=True,
                    reward_version=reward_version,
                    iteration=number,
                )
                t0 = time.monotonic()
                waves = {}
                collected_macros = 0
                seeds_used: set[str] = set()
                wave_timings: dict = {}
                while collected_macros < ppo_batch_size:
                    slot = len(waves)
                    macros, seeds = _full_wave(
                        pool,
                        runner,
                        directory,
                        settings,
                        ppo_batch_size,
                        number,
                        slot,
                        base_exclude | seen_seeds | seeds_used,
                        wave_timings,
                        dist_ctx,
                    )
                    collected_macros += macros
                    seeds_used.update(seeds)
                    name = f"runs-{slot:03d}"
                    waves[name] = directory / name
                seen_seeds.update(seeds_used)

                planning_started = time.monotonic()
                choices = None
                if dist_ctx.is_main:
                    choices = practice.planned_starts(
                        output, number, actor, vocabulary, settings.fight_groups, f"{settings.seed_root}:{number}",
                        **({"use_aux": True} if cfg.practice_use_aux else {}),
                    )
                choices = broadcast_object(choices, dist_ctx)
                planning_seconds = time.monotonic() - planning_started
                if choices:
                    jobs = []
                    for i, row in enumerate(choices):
                        group = f"practice-{number}-{i}"
                        jobs.append(
                            (
                                row["character"],
                                dict(
                                    seed=row["seed"],
                                    run_id=group,
                                    group=group,
                                    resume=row["path"],
                                    fresh_seed=row["fresh_seed"],
                                    until_fight_end=True,
                                ),
                                None,
                            )
                        )
                    _wave(pool, runner, directory / "practice", jobs, practice_mode=True, timings=wave_timings, dist_ctx=dist_ctx)
                    waves["practice"] = directory / "practice"
                collected = time.monotonic()
                barrier(dist_ctx)
                if dist_ctx.is_main:
                    counts = {k: RunShards(v).macros for k, v in waves.items()}
                    bus.publish_ready(
                        number,
                        {
                            "round": number,
                            "waves": {k: str(v) for k, v in waves.items()},
                            "counts": counts,
                            "seeds_used": sorted(seeds_used),
                            "wave_timings": wave_timings,
                            "practice_plan_seconds": planning_seconds,
                            "practice_p": [row["p_win"] for row in choices],
                            "collection_seconds": collected - t0,
                            "actor_wait_seconds": actor_wait,
                            "actor_policy_version": policy_version,
                            "actor_weight_round": actor_weight_round,
                            "collected_at": time.time(),
                        },
                    )
                barrier(dist_ctx)
    except BaseException as exc:
        bus.request_stop(f"actor error: {exc}")
        raise
    finally:
        if dist_ctx.is_distributed and not already:
            destroy_distributed()


def run_learner(
    output,
    settings,
    device,
    checkpoints,
    iterations,
    *,
    denoise: bool = False,
    ipc_dir,
    actor_gpus: list[str],
    learner_gpus: list[str],
):
    """Learner process group: owns locks/contract/checkpoints, runs GAE pricing + PPO epochs, publishes weights."""
    output, checkpoints = Path(output), Path(checkpoints)
    bus = AsyncBus(ipc_dir)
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
            result = _run_learner_loop(
                output,
                settings,
                dist_ctx.device,
                checkpoints,
                iterations,
                denoise,
                bus=bus,
                dist_ctx=dist_ctx,
                actor_gpus=actor_gpus,
                learner_gpus=learner_gpus,
            )
            barrier(dist_ctx)
            return result
    except BaseException as exc:
        bus.request_stop(f"learner error: {exc}")
        raise
    finally:
        if dist_ctx.is_distributed and not already:
            destroy_distributed()


def _run_learner_loop(
    output,
    settings,
    device,
    checkpoints,
    iterations,
    denoise,
    *,
    bus: AsyncBus,
    dist_ctx=SINGLE,
    actor_gpus: list[str],
    learner_gpus: list[str],
):
    identity = output / "iterate.json"
    saved = json.loads(identity.read_text()) if identity.is_file() else None
    fresh = settings.initial_seed is not None
    current = checkpoints / "current"
    resume = current.exists()
    initial = Path(settings.checkpoint)
    baseline = initial if fresh else checkpoints / "ppo-start"
    if saved is None and (
        resume
        or any(output.glob("round-*"))
        or any(checkpoints.glob("round-*"))
        or (not fresh and baseline.exists())
    ):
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
    if saved is not None and (
        not saved.get("experiment_id") or saved.get("settings") not in (recorded_settings, legacy_settings)
    ):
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
        model_config = ModelConfig(
            **(model_profile | dict(asymmetric_value=True, outside_win_probability=False, dense_progress_rewards=True))
        )
        training = profile or TrainConfig()
        learner = Learner(
            PolicyNetwork(model_config).to(device),
            Vocabulary.from_frames([], model_config),
            training.with_rates(rates) if rates else training,
        )
        manifest = {}
    else:
        learner, manifest = Learner.load(
            initial,
            device,
            weights_only=not fresh,
            training=None if fresh else profile,
            rates=None if fresh else rates,
        )
        if fresh and (
            manifest["progress"].get("initial_seed") != settings.initial_seed
            or manifest["progress"].get("updates") != 0
        ):
            raise ValueError("The dense PPO starting checkpoint differs from the requested random initialization")
    reward_version = DENSE_REWARD_VERSION if fresh or learner.model.config.dense_progress_rewards else GAE_REWARD_VERSION
    target_version = value_target_version(reward_version)
    training_identity = asdict(learner.config)
    if not learner.config.async_collection:
        training_identity.pop("async_collection")
    if learner.config.outside_value_backbone_grad_scale is None:
        training_identity.pop("outside_value_backbone_grad_scale")
    if learner.config.advantage_clip is None:
        training_identity.pop("advantage_clip")
    if not learner.config.act_stratified_gae:
        training_identity.pop("act_stratified_gae")
    if not learner.config.practice_use_aux:
        training_identity.pop("practice_use_aux")
    experiment_id = (
        saved["experiment_id"] if saved else broadcast_object(uuid.uuid4().hex if dist_ctx.is_main else None, dist_ctx)
    )
    contract = dict(
        format="two-chain-ppo-v3",
        experiment_id=experiment_id,
        game_assembly_sha256=ALPHA_GAME,
        reward_version=reward_version,
        value_target_version=target_version,
        settings=recorded_settings,
        starting_policy_digest=policy_digest(learner.model),
        vocabulary_digest=learner.vocabulary.digest,
        config_digest=_config_digest(
            dict(
                profile=profile_data,
                rates=asdict(rates) if rates else None,
                training=training_identity,
                model=asdict(learner.model.config),
            )
        ),
    )
    legacy_contract = dict(contract, settings=legacy_settings)
    if saved is not None and saved not in (contract, legacy_contract):
        raise ValueError("The starting policy or configuration of the PPO experiment changed")
    run_identity_sha256 = _config_digest(contract)
    if resume:
        del learner
        learner, manifest = Learner.load(current, device)
        progress = manifest["progress"]
        if "run_identity_sha256" in progress:
            matches = (
                saved == contract
                and progress["run_identity_sha256"] == run_identity_sha256
                and progress.get("ppo_experiment") == contract
            )
        else:
            matches = progress.get("ppo_experiment") in (saved, legacy_contract)
        if not matches:
            raise ValueError("The current checkpoint belongs to a different PPO experiment")
    if (
        learner.model.config.reward_version != reward_version
        or resume
        and manifest.get("progress", {}).get("reward_version") != reward_version
    ):
        raise ValueError("The PPO checkpoint uses a different reward contract")
    if not fresh:
        gate = learner.checkpoint_metadata.get("value_gate") or {}
        warmup_calibrated = bool(
            (gate.get("passed") or gate.get("continued_with_low_ev"))
            and "min_outside_ev" in gate
            and "min_combat_ev" in gate
        )
        if not warmup_calibrated:
            if (
                gate.get("value_target_version") != target_version
                or not gate.get("passed")
                or not gate.get("parity")
                or any((gate.get("ev_by_phase", {}).get(k) or 0) < 0.1 for k in ("combat", "outside"))
            ):
                raise ValueError("A10 PPO requires the paired teacher win gate and both held-out phase EVs")
            if not resume and (
                gate.get("policy_digest") != contract["starting_policy_digest"]
                or set(gate.get("seeds", {})) != set(settings.characters)
            ):
                raise ValueError("The paired calibration must describe the starting policy and its characters")
    if settings.ascensions and settings.ascensions[0] != learner.config.ascension:
        raise ValueError("The starting checkpoint or profile and PPO ascension differ")
    if denoise:
        reduce_noise(learner)
    cfg = learner.config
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

    # Hand off initial checkpoint & config metadata to Actor group.
    if dist_ctx.is_main:
        bus.write_bootstrap(
            {
                "last_round": last,
                "policy_version": int(learner.policy_version),
                "reward_version": reward_version,
                "ppo_batch_size": int(cfg.ppo_batch_size),
                "ppo_step_size": int(cfg.ppo_step_size),
                "ascension": int(cfg.ascension),
                "precision": cfg.precision,
                "temperatures": dict(cfg.temperatures),
                "training_seeds": list(learner.checkpoint_metadata.get("training_seeds", [])),
                "validation_seeds": list(learner.checkpoint_metadata.get("validation_seeds", [])),
                "checkpoint_dir": str(current if resume else baseline),
            }
        )
    barrier(dist_ctx)

    rounds = count(last + 1) if iterations is None else range(last + 1, iterations + 1)
    run_started = time.monotonic()
    prev_commit = run_started

    with ExitStack() as stack:
        if iterations is None or last < iterations:
            start_replay_server()
            workers = {"workers": max(4, VALUE_READ_ENGINES // dist_ctx.world_size)} if dist_ctx.is_distributed else {}
            scorer = FightTargets(
                learner.model,
                learner.vocabulary,
                stack,
                engine_factory=(
                    (lambda: NativeRustEngine(privileged=True))
                    if is_native_rust_engine(settings.engine_root)
                    else (lambda: AlphaEngine(root=settings.engine_root, privileged=True))
                ),
                **workers,
            )

        for number in rounds:
            ready_info = None
            learner_wait = 0.0
            if dist_ctx.is_main:
                ready_info, learner_wait = bus.wait_ready(number)
            ready_info, learner_wait = broadcast_object((ready_info, learner_wait), dist_ctx)

            directory = output / f"round-{number:04d}"
            waves = {k: Path(v) for k, v in ready_info["waves"].items()}
            counts = ready_info["counts"]
            seeds_used = set(ready_info["seeds_used"])
            wave_timings = ready_info["wave_timings"]
            planning_seconds = float(ready_info["practice_plan_seconds"])
            practice_p = ready_info["practice_p"]
            collection_seconds = float(ready_info["collection_seconds"])
            actor_wait_seconds = float(ready_info["actor_wait_seconds"])
            actor_policy_version = int(ready_info["actor_policy_version"])
            actor_weight_round = int(ready_info["actor_weight_round"])
            learner_version_before = int(learner.policy_version)

            step_size = min(cfg.ppo_step_size, cfg.ppo_batch_size)
            train_size = max(cfg.ppo_batch_size, (sum(counts.values()) // step_size) * step_size)

            price_started = time.monotonic()
            gae.price(
                waves,
                size=train_size,
                seed=f"{settings.seed_root}:{number}:ppo",
                model=learner.model,
                vocabulary=learner.vocabulary,
                scorer=scorer,
                dist_ctx=dist_ctx,
                act_stratified=cfg.act_stratified_gae,
            )
            priced = time.monotonic()
            updates = gae.fit_epochs(
                learner,
                waves,
                epochs=cfg.ppo_epochs,
                clip=settings.clip,
                window_shards=settings.window_shards,
                seed=f"{settings.seed_root}:{number}:epochs",
                target_kl=cfg.target_kl,
                dist_ctx=dist_ctx,
            )
            finished = time.monotonic()
            epoch_seconds = [m["duration_seconds"] for m in updates]
            effective_round_seconds = finished - prev_commit
            prev_commit = finished
            total_decisions = sum(counts.values())
            practiced = read_index(waves["practice"]) if "practice" in waves else []
            report = dict(
                complete=True,
                iteration=number,
                decisions=counts,
                updates=updates,
                sampling_decisions_per_second=sum(w["new_decisions"] for w in wave_timings.values())
                / max(collection_seconds, 1e-6),
                collection_seconds=collection_seconds,
                wave_timings=wave_timings,
                practice_plan_seconds=planning_seconds,
                gae_seconds=priced - price_started,
                ppo_epoch_seconds=epoch_seconds,
                training_decisions_per_second=sum(m["samples"] for m in updates) / max(finished - price_started, 1e-6),
                practice_p=practice_p,
                practice_wins=sum(row.get("outcome") == "practice_win" for row in practiced),
                async_mode=True,
                async_actor_gpus=actor_gpus,
                async_learner_gpus=learner_gpus,
                async_actor_policy_version=actor_policy_version,
                async_learner_policy_version_before=learner_version_before,
                async_policy_lag=learner_version_before - actor_policy_version,
                async_round_lag=max(0, (number - 1) - actor_weight_round),
                async_actor_wait_seconds=actor_wait_seconds,
                async_learner_wait_seconds=float(learner_wait),
                effective_round_seconds=effective_round_seconds,
                effective_decisions_per_second=total_decisions / max(effective_round_seconds, 1e-6),
                **_sampling_summary(waves),
            )
            extra = dict(
                run_identity_sha256=run_identity_sha256,
                ppo_round=number,
                ppo_report=report,
                training_seeds=sorted(seeds_used),
            )
            if dist_ctx.is_main:
                # Publish fresh weights to Actor BEFORE slow checkpoint save / artifact prune so Actor gets them asap.
                bus.publish_weights(learner.model, learner.policy_version, number)
                learner.save(current, extra=extra)
                if number == 10:
                    archive_checkpoint(current, final_checkpoint)
                write_run(directory / "report.json", report)
                # Keep one extra raw round in async mode so Actor's practice.planned_starts never races pruning.
                prune_round_artifacts(output, number, keep=KEEP_RAW_ROUNDS + 1)
                bus.publish_done(number, {"round": number, "policy_version": int(learner.policy_version), "completed_at": time.time()})
            else:
                prior = learner.checkpoint_metadata.get("training_seeds", [])
                learner.checkpoint_metadata["training_seeds"] = sorted(set(prior) | seeds_used)
            barrier(dist_ctx)
            if iterations is not None:
                history["iterations"][str(number)] = report

    if iterations is not None and iterations >= 10:
        if len(history["iterations"]) < 10 or any(
            min(u["distinct_decisions"] for u in history["iterations"][str(i)]["updates"]) < 32768
            for i in range(1, 11)
        ):
            raise ValueError("Formal comparison needs ten recorded rounds of at least 32,768 decisions each")
        del learner
        barrier(dist_ctx)
        if dist_ctx.is_main:
            history["evaluation"] = compare_a10_checkpoints(
                output / "evaluation-0010",
                baseline,
                final_checkpoint,
                device,
                settings,
                baseline="initial" if fresh else "distilled",
            )
        barrier(dist_ctx)
    return history


def _build_child_command(gpu_ids: list[str], argv: list[str], master_port: int) -> list[str]:
    if len(gpu_ids) > 1:
        return [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(gpu_ids)}",
            f"--master_port={master_port}",
            "-m",
            "main",
            *argv,
        ]
    return [sys.executable, "-m", "main", *argv]


def _terminate_process_group(proc: subprocess.Popen, grace: float = 10.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def launch_supervisor(argv: list[str], *, actor_gpus: list[str], learner_gpus: list[str]) -> int:
    """CPU-only supervisor: spawns disjoint Actor and Learner process groups and supervises lifecycle."""
    base_tmp = "/dev/shm" if Path("/dev/shm").is_dir() and os.access("/dev/shm", os.W_OK) else None
    ipc_root = Path(tempfile.mkdtemp(prefix="spire-async-", dir=base_tmp))
    bus = AsyncBus(ipc_root)
    procs: list[subprocess.Popen] = []

    def _spawn(role: str, gpu_ids: list[str]) -> subprocess.Popen:
        env = os.environ.copy()
        # Strip inherited torchrun env vars so single-GPU children do not think they are distributed.
        for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(key, None)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        env[ENV_IPC_DIR] = str(ipc_root)
        env[ENV_ROLE] = role
        cmd = _build_child_command(gpu_ids, argv, _free_port())
        return subprocess.Popen(cmd, env=env, start_new_session=True)

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    interrupted = False

    def _handle_signal(signum, frame):
        nonlocal interrupted
        interrupted = True
        bus.request_stop(f"signal {signum}")

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        learner_proc = _spawn("learner", learner_gpus)
        procs.append(learner_proc)
        actor_proc = _spawn("actor", actor_gpus)
        procs.append(actor_proc)

        while True:
            l_rc = learner_proc.poll()
            a_rc = actor_proc.poll()
            if interrupted:
                return 130
            if l_rc is not None and l_rc != 0:
                bus.request_stop(f"learner exited with {l_rc}")
                return l_rc
            if a_rc is not None and a_rc != 0:
                bus.request_stop(f"actor exited with {a_rc}")
                return a_rc
            if l_rc == 0 and a_rc == 0:
                return 0
            time.sleep(0.2)
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        bus.request_stop("supervisor exit")
        for proc in procs:
            _terminate_process_group(proc)
        shutil.rmtree(ipc_root, ignore_errors=True)
