"""Joint whole-game/combat PPO with detached value fitting and versioned prices.

Each round freezes a price version, samples whole games and enough complete combat
groups, fixes baselines/advantages, updates the actor, then fits the value head.
The current checkpoint atomically includes the head optimizer and completion marker.
"""

import gc
import hashlib
import json
import shutil
import signal
import threading
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np
import torch

from main.data.shards import RunShards
from main.env.protocol import CHARACTERS, ProtocolError
from main.env.seeds import excluded_seeds, round_ascensions, round_seeds, seeds_of
from main.learn import advantage, batches, clipped, costs, grpo, potion_prices, streams
from main.learn.fight_groups import (
    advantages as fight_advantages,
    describe as describe_prices,
)
from main.learn.history import TrainingHistory
from main.learn.segments import RETURNS, read_waves
from main.learn.trainer import Learner
from main.learn.value import Values, check as check_values, decisions as value_decisions, explained, gae
from main.network.checkpoint import archive_checkpoint
from main.network.config import LearningRates, TrainConfig
from main.play import digests, fight_groups as fight_waves, fights as fight_files
from main.play.groups import (
    FORMAT as ROUND_FORMAT,
    WaveWriter,
    group_rounds,
    groups_summary,
    start_jobs,
    write_summary,
)
from main.play.rollout import SEGMENTS, RolloutRunner, policy_digest, write_run
from main.play.sampling import POLICY, Samplers

FORMAT = "iterate-v1"
# The groups whose segments all came to one return are left out of the update: they have no
# signal, and the pass is then of the decisions kept.
DROP_UNIFORM = False
# What a checkpoint's update says its advantages were (`Learner.save`): the clipped objective's.
ADVANTAGE_KIND = "act-groups"
WAVE = "run"
KIND = "ppo-gae"
NO_ACT = 4  # an act no run reaches: a job plays to the run's end
# Whose a round is (`Settings.turn`).
PRETRAIN, OUTSIDE, FIGHTS, JOINT = "pretrain", "outside", "fights", "joint"
# The fight decisions' KL coefficient in a fight round unless `fight_kl` gives one.
FIGHT_KL = 0.0
# A joint round's update is archived to stay every this many rounds (`Settings.keeps_archive`).
ARCHIVE_EVERY = 20
# The fight groups: how many of each kind are picked, and the size of a boss's group.
FIGHT_SHARES = {"normal": 2, "elite": 4, "boss": 5}
FIGHT_KIND_SIZE = {"boss": 16}
FIGHT_PRIORITY = 0.65
FIGHT_MACRO_RATIO = 0.5
OUTSIDE_PG_SCALE = 2.0
GAE_SHRINK = 64.0
FIGHT_TOKEN_BUDGET = 122880  # the fight update's packing, never above the profile's own
# A pass's relation biases are every global layer's [rows, heads, width, width] at once: about
# 176 bytes × rows × width² for the 20M model, past the card's memory once one state of ~600 tokens
# widens every row of a pass (ticket 59). The 20M's budget (24 layers × 4 heads), scaled down by
# a larger network's layers × heads (about 2.2e7 for the 450M).
BIAS_BUDGET, BIAS_BASE_HEADS = 1.2e8, 24 * 4
# The fights' cost without `potion_prices`: the fixed potion prices, a death by the enemies' HP left.
PRICES = costs.ByEnemies(costs.FIXED)
# How many compiled variants of one function the driver's process may hold.
COMPILED_VARIANTS = 64


@dataclass
class Settings:
    """What a run of rounds is played and learned with."""

    checkpoint: str  # the policy the first round starts from, resumed strictly
    config: str | None = (
        None  # a profile whose training settings and temperatures replace the checkpoint's
    )
    runs_per_character: int = 960  # whole runs of each character an outside round plays
    characters: list = field(default_factory=lambda: ["Defect"])
    seed_root: str = "iterate"  # what every round's seeds are derived from
    exclude_seeds: list = field(
        default_factory=list
    )  # seed files a round's seeds must avoid
    workers: int = 64  # engines
    processes: int | None = None  # sampling processes; one per engine by default
    max_steps: int = 10000
    engine_root: str | None = None
    quarantine: float = 0.02  # the share of a round's runs that may fail to finish
    ascensions: list | None = None  # [lowest, highest] the rounds' runs are played at
    batch: int | None = 1024  # macro-actions of an optimizer step
    window_shards: int = 8
    learning_rates: str | None = None
    clip: float = clipped.CLIP
    kl: float = 0.1
    warmup: int = 0  # the pretraining's rounds
    lam: float = 1.0  # GAE's λ
    fight_groups: int = 32  # fights a fight round plays again
    fight_group_size: int = fight_waves.SIZE
    fight_group_priority: float = FIGHT_PRIORITY
    fight_group_kind_size: dict = field(default_factory=lambda: dict(FIGHT_KIND_SIZE))
    fight_group_shares: dict = field(default_factory=lambda: dict(FIGHT_SHARES))
    fight_macro_ratio: float = FIGHT_MACRO_RATIO
    outside_pg_scale: float = OUTSIDE_PG_SCALE
    fight_reward_to_go: bool = True
    joint: bool = (
        True  # every round after the pretraining a joint round, not outside and fight rounds by turns
    )
    fight_kl: float | None = (
        None  # the fight decisions' KL coefficient: `kl` in a joint round, FIGHT_KL in a fight round
    )
    # Without it a joint round's fight decisions are not pushed by their advantages: its fight groups
    # are frames the update holds at the distributions they were drawn from, by their KL alone.
    fight_gradient: bool = True
    # How an update weighs a wave's decisions (`streams.buffer_weights`): every (character, phase) group
    # the same share (`group`), or every decision alike (`even`), the plain policy gradient.
    phase_weights: str = "even"
    archive_every: int = (
        ARCHIVE_EVERY  # a joint round's archive stays every this many rounds
    )

    price_every: int = 20
    price_pairs: int = 1024
    eval_every: int = 20
    dev_seeds: str | None = None
    ranked_combat: bool = False  # old serialized runs used HP-valued returns
    distill_run: str | None = None
    split_phase_heads: bool | None = None

    def __post_init__(self):
        if min(self.price_every, self.price_pairs, self.eval_every) < 1:
            raise ValueError("Refresh and evaluation budgets must be positive")
        if (
            not self.joint
            or self.warmup
            or not self.fight_gradient
            or not self.fight_reward_to_go
        ):
            raise ValueError(
                "Version 6 uses joint reward updates with RTG and concurrent value fitting"
            )
        if self.runs_per_character < 1:
            raise ValueError("Runs per character are positive")
        self.characters = list(self.characters)
        if (
            not self.characters
            or len(set(self.characters)) != len(self.characters)
            or not set(self.characters) <= set(CHARACTERS)
        ):
            raise ValueError("Characters: one or more of the five, each once")
        if not 0 <= self.lam <= 1:
            raise ValueError("GAE's λ is in [0, 1]")
        if type(self.fight_groups) is not int or self.fight_groups < 1:
            raise ValueError(
                "Fight and joint rounds need fight groups: a number of fights"
            )
        if self.fight_kl is not None and self.fight_kl < 0:
            raise ValueError("The fight decisions' KL coefficient is not negative")
        if type(self.archive_every) is not int or self.archive_every < 1:
            raise ValueError("A joint round's archive stays every one or more rounds")
        shares = self.fight_group_shares
        if (
            set(shares) != set(fight_waves.SHARES)
            or not sum(shares.values()) > 0
            or any(v < 0 for v in shares.values())
        ):
            raise ValueError(
                "fight_group_shares: a share for each of normal, elite and boss, not all 0"
            )
        sizes = self.fight_group_kind_size
        if not set(sizes) <= set(fight_waves.SHARES) or any(
            type(n) is not int or n < 2 for n in sizes.values()
        ):
            raise ValueError(
                "fight_group_kind_size: kinds of fight, each 2 segments or more"
            )
        if type(self.fight_group_size) is not int or self.fight_group_size < 2:
            raise ValueError("A fight group has at least two segments")
        if not 0 <= self.fight_group_priority <= 1:
            raise ValueError("The share of the fights picked by priority is in [0, 1]")
        if not 0 < self.fight_macro_ratio <= 2.0:
            raise ValueError("fight_macro_ratio must be in (0, 2]")
        if self.outside_pg_scale <= 0:
            raise ValueError("outside_pg_scale must be positive")
        if self.split_phase_heads is None:
            self.split_phase_heads = bool(self.ranked_combat)
        if self.learning_rates is not None:
            LearningRates.load(self.learning_rates)
        if not 0 < self.clip < 1 or self.kl < 0:
            raise ValueError(
                "The clip ε is in (0, 1) and the KL coefficient not negative"
            )
        if not self.fight_gradient and not (
            self.joint and self.fight_coefficient(JOINT) > 0
        ):
            raise ValueError(
                "Fight decisions without their gradient are held by a KL: joint rounds, and a "
                "KL coefficient of theirs above 0"
            )
        if self.phase_weights not in streams.PHASE_WEIGHTS:
            raise ValueError("Phase weights are `group` or `even`")
        if self.batch is not None and (type(self.batch) is not int or self.batch < 1):
            raise ValueError(
                "An optimizer step's batch is a positive number of macro-actions"
            )
        if self.ascensions is not None:
            window = list(self.ascensions)
            if (
                len(window) != 2
                or not all(type(a) is int for a in window)
                or not 0 <= window[0] <= window[1] <= 10
            ):
                raise ValueError(
                    "The ascension window is two integers, lowest and highest, from 0 to 10"
                )
            self.ascensions = window

    def turn(self, iteration):
        return JOINT

    def entries_round(self, iteration):
        return iteration

    def records_entries(self, iteration):
        return True

    def fight_coefficient(self, turn):
        return self.kl if self.fight_kl is None else self.fight_kl

    def keeps_archive(self, iteration):
        return (iteration + 1) % self.archive_every == 0

    def fight_group_sizes(self):
        """The fight groups' size by kind (`fight_groups.group_size`)."""
        return {
            kind: self.fight_group_kind_size.get(kind, self.fight_group_size)
            for kind in fight_waves.SHARES
        }


def _stop(*_):
    raise KeyboardInterrupt


def allow_compiled_variants(limit=COMPILED_VARIANTS):
    """Let the compiler keep more variants of a function than its default of eight: the
    process samples, trains and scores, each with its own gradient mode, precision and
    module, and past the limit the compiler leaves whatever comes next uncompiled."""
    import torch._dynamo

    for name in ("recompile_limit", "cache_size_limit"):
        if isinstance(getattr(torch._dynamo.config, name, None), int):
            setattr(
                torch._dynamo.config,
                name,
                max(getattr(torch._dynamo.config, name), limit),
            )


def finite_explained(returns, values):
    ev = explained(returns, values)
    return round(ev, 4) if np.isfinite(ev) else None


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def set_aside(output, path):
    """Move what an interrupted step left out of the way of its second attempt."""
    path = Path(path)
    if not path.exists():
        return
    aside = Path(output) / "interrupted"
    aside.mkdir(exist_ok=True)
    number = 0
    while (aside / f"{path.parent.name}-{path.name}.{number}").exists():
        number += 1
    shutil.move(str(path), str(aside / f"{path.parent.name}-{path.name}.{number}"))


def accumulation(settings, config):
    """How many of the profile's logical batches make one optimizer step of the settings' `batch`."""
    if settings.batch is None:
        return 1
    if settings.batch % config.logical_batch_size:
        raise ValueError(
            f"An optimizer step's batch ({settings.batch}) is a multiple of the profile's "
            f"logical batch ({config.logical_batch_size}), whose batches it accumulates"
        )
    return settings.batch // config.logical_batch_size


def bias_budget(config):
    """The rows × width² a sampling pass may hold, for a network of `config`'s layers and heads."""
    return (
        BIAS_BUDGET
        * BIAS_BASE_HEADS
        / max(BIAS_BASE_HEADS, config.layers * config.num_heads)
    )


def fight_cost(fight, prices=PRICES):
    """What a fight a round recorded cost, in HP: the order its fight groups are picked by (`fight_groups.pick`)."""
    return costs.cost(fight, prices).total


def ranked_fight_cost(fight, prices):
    """Fight priority cost under ranked RL: Act 1/2 boss heal relief applies; a won final boss costs 0."""
    if not fight["died"] and costs.relief(fight) == costs.RUN_ENDING:
        return 0.0
    return costs.cost(fight, prices, actual_hp=False).total


def prices_digest(prices=PRICES):
    return hashlib.sha256(
        json.dumps(describe_prices(prices), sort_keys=True).encode()
    ).hexdigest()


def distill_start(directory, characters, ascension):
    """Choose the best admitted student, then a student eligible for head calibration."""
    from main.network.checkpoint import checkpoints_for

    directory = Path(directory)
    models = checkpoints_for(directory)
    admitted, calibrate = [], []
    for line in (directory / "rounds.jsonl").read_text().splitlines(keepends=True):
        if not line.endswith("\n"):
            continue
        row = json.loads(line)
        gate = row["value_gate"]
        if not gate or gate["ascension"] != ascension or set(gate["seeds"]) != set(characters):
            continue
        number = row["round"]
        path = models / f"round-{number:04d}"
        if not (path / "manifest.json").is_file():
            continue
        option = (row["kd"]["kl"], number, path)
        if gate["passed"] and gate["student"] and gate["explained"] >= 0.1:
            admitted.append(option)
        elif (directory / f"value-held-{number:04d}" / "summary.json").is_file():
            outcomes = json.loads(
                (directory / f"value-held-{number:04d}" / "summary.json").read_text()
            )["run"]["outcomes"]
            if outcomes.get("win") and outcomes.get("loss"):
                calibrate.append(option)
    if not admitted and not calibrate:
        raise ValueError("No matching student checkpoint has a passed value gate or both wins and losses")
    return min(admitted or calibrate)[2]


def sample_runs(samplers, runner, seeds, directory, ascensions, fight_entries=False):
    """A round of whole runs, one wave (`groups.WaveWriter`); with `fight_entries` its fights'
    records and entry saves too, for the fight groups."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    write_run(directory / "metadata" / "seeds.json", seeds)
    if ascensions is not None:
        write_run(directory / "metadata" / "ascensions.json", ascensions)
    began = time.monotonic()
    # An act no run reaches: what makes a job a segment, with an outcome of its own (`RolloutRunner.run`).
    jobs = start_jobs(seeds, 1, WAVE, ("act", NO_ACT), ascensions)
    writer = WaveWriter(directory / WAVE, fight_entries=fight_entries)

    def arrived(_, run):
        run.pop("save", None)
        writer.add(run)

    try:
        samplers.collect(
            runner,
            jobs,
            sample=True,
            on_run=arrived,
            layout=dict(SEGMENTS, combat_frames=False, fight_entries=fight_entries),
        )
    finally:
        writer.close_files()
    wave = writer.close(WAVE, None, jobs, time.monotonic() - began, samplers.timing)
    channels = dict(samplers.channels)
    # Every decision with a choice outside fights is a macro-action's or one of its steps; the
    # fights' are on the same channel.
    if channels.get(POLICY, 0) < sum(wave["phases"].values()):
        raise ProtocolError(
            f"The network took {channels} of a round of {wave['phases']}"
        )
    summary = dict(
        kind="act_groups",
        format=ROUND_FORMAT,
        iteration=runner.iteration,
        policy_version=runner.version,
        channels=channels,
        split=dict(samplers.split),
        policy_digest=runner.digest,
        temperature=dict(runner.temperatures),
        greedy_fights=True,
        ascension=runner.ascension,
        n=1,
        m=[],
        boundaries=[],
        cuts=[],
        waves=[WAVE],
        seeds="metadata/seeds.json",
        ascensions=None if ascensions is None else "metadata/ascensions.json",
        groups=len(jobs),
        saves={},
        distributions=bool(wave.get("distributions")),
        seconds=round(time.monotonic() - began, 1),
        **{WAVE: wave},
    )
    if fight_entries:
        summary["fight_entries"] = True
    write_summary(directory, summary)
    return summary


def fight_groups_result(wave, directory, settings):
    """What the `sample` step records of a round's fight groups: the pick and how the segments came out."""
    failed = sum(wave["failed"].values())
    if failed > settings.quarantine * wave["segments"]:
        raise ProtocolError(
            f"The fight groups of round {directory} finished {wave['written']} of "
            f"{wave['segments']} segments; inspect the quarantine of {fight_waves.WAVE}"
        )
    return dict(
        groups=wave["groups"],
        segments=wave["segments"],
        written=wave["written"],
        failed=failed,
        outcomes=wave["outcomes"],
        picks=wave["picks"],
        decisions=sum(wave["phases"].values()),
        fights=wave["fights"],
        seconds=wave["seconds"],
        collector=wave["collector"],
        **{key: wave[key] for key in ("unique_entries", "unique_entries_by_character", "entry_groups")
           if key in wave},
    )


def fight_groups_advantages(head):
    """What the `fight_advantages` step records: the advantage header (`fight_groups.advantages`)
    without its tree's counts, by kind of fight the diagnostics of the groups."""
    stats = head["stats"]
    return dict(
        runs=head["runs"],
        decisions=head["decisions"],
        advantage=head["advantage"],
        prices=head["prices"],
        **{
            key: stats[key]
            for key in (
                "groups",
                "return_mean",
                "between_share",
                "within_variance",
                "uniform_groups",
            )
        },
        dropped=stats.get("dropped"),
        tree_share=stats["tree"]["share"],
        branching_share=stats["tree"]["branching_share"],
        kinds=stats["kinds"],
        **({"objective": head["objective"], "nonzero_advantages": stats["nonzero_advantages"]}
           if "objective" in head else {}),
        **({"reward_to_go": stats["reward_to_go"]} if "reward_to_go" in stats else {}),
        **({"held": True} if head.get("held") else {}),
    )


class _Resting:
    """The run's sampling processes for one round: their engines rest after it."""

    def __init__(self, pool):
        self.pool = pool

    def __enter__(self):
        return self.pool

    def __exit__(self, kind, *_):
        # A round that failed has ended the processes already (`Samplers.collect`).
        if kind is None:
            self.pool.rest()


class Driver:
    """The rounds of one output directory, their policies in `checkpoints`. `engine` makes an
    engine for a sampling process: the real one unless a test hands in another."""

    def __init__(
        self,
        output,
        settings,
        device="cpu",
        *,
        checkpoints,
        engine=None,
        runtime=None,
        say=None,
    ):
        self.output, self.settings, self.device = Path(output), settings, device
        self.runtime = runtime or {}
        self.say = say or (
            lambda value: print(
                json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True
            )
        )
        if engine is None:
            from main.env.engine import CliEngine

            engine = lambda: CliEngine(root=settings.engine_root)  # noqa: E731
        self.base_engine = engine
        from main.play.potion_points import DISABLED, PointEngine

        self.price_points = self.output / "price-points"
        if settings.ranked_combat:
            self.price_points.mkdir(parents=True, exist_ok=True)
            (self.price_points / DISABLED).write_text("")
        self.engine = lambda: PointEngine(engine(), self.price_points, None)
        # The fights' cost, read before any round so that a table that does not load stops the run at once.
        from main.learn.potion_model import PriceVersions

        self.price_versions = PriceVersions(self.output / "prices", opportunity=settings.ranked_combat)
        self.prices = self.prices_for(self.price_versions.version)
        self.policy, self.groups = Path(checkpoints), self.output / "groups"
        self.fight_policy = self.policy / "fights"
        self.learner = self.history = self.values = self.value_vocabulary = None
        # The sampling processes of every round, forked before anything is trained.
        self.pool = None
        self._segment_cache = None
        self.resumed = False  # the policy in hand is this run's own (`load`)
        self.at = {}  # the round and the step under way, for the status
        self.output.mkdir(parents=True, exist_ok=True)
        identity = dict(
            format=FORMAT,
            checkpoint=str(Path(settings.checkpoint).resolve()),
            seed_root=settings.seed_root,
            settings={
                k: v
                for k, v in asdict(settings).items()
                if k not in {"workers", "processes", "window_shards"}
                and (k not in {"ranked_combat", "distill_run"} or v)
            },
        )
        path = self.output / "iterate.json"
        if path.exists():
            if json.loads(path.read_text()) != identity:
                raise ValueError(
                    f"{self.output} holds the rounds of another checkpoint or seed root; "
                    "use a new output directory"
                )
        else:
            write_json(path, identity)
        path = self.output / "state.json"
        self.state = (
            json.loads(path.read_text())
            if path.exists()
            else dict(format=FORMAT, iterations={})
        )
        if self.state.get("format") != FORMAT:
            raise ValueError("Unsupported iteration state")
        kept = self.state.setdefault("checkpoints", str(self.policy))
        if Path(kept).resolve() != self.policy.resolve():
            raise ValueError(
                f"The policies of {self.output} are in {kept}, not {self.policy}"
            )
        write_json(path, self.state)

    # ---- State ----

    def entry(self, iteration):
        return self.state["iterations"].setdefault(str(iteration), {})

    def record(self, iteration, step, value):
        self.entry(iteration)[step] = value
        write_json(self.output / "state.json", self.state)
        if step != "settings":
            self.say(
                dict(
                    iteration=iteration,
                    step=step,
                    **(value if isinstance(value, dict) else dict(value=value)),
                )
            )
        return value

    def begin(self, iteration, name):
        """Say which step of which round is under way."""
        self.at = dict(round=iteration, step=name)
        self.history.status("running", **self.at)

    def step(self, iteration, name, function):
        """A step's recorded result, made now if it is not there yet."""
        done = self.entry(iteration).get(name)
        if done is not None:
            return done
        self.begin(iteration, name)
        return self.record(iteration, name, function(iteration))

    def set_aside(self, path):
        set_aside(self.output, path)

    def release(self):
        """Give back what a step held on the GPU and in the heap before the next one."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def remove(path):
        """Remove a file or a directory; returns the bytes it held."""
        if path.is_dir():
            size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
            shutil.rmtree(path)
            return size
        if path.exists():
            size = path.stat().st_size
            path.unlink()
            return size
        return 0

    # ---- The policy, the value network, the sampling ----

    def load(self):
        """The policy with its optimizer: the last update's, or the starting checkpoint's. `resumed`
        says which: only a policy of this run's own may be the update of a round that was cut off
        after it was saved."""
        current = self.policy / "current"
        self.resumed = current.exists()
        if not self.resumed and any(
            entry.get("update") or entry.get("fight_update")
            for entry in self.state["iterations"].values()
        ):
            raise ValueError(
                f"{self.output} has updated its policy, but {current} is missing"
            )
        rates = self.settings.learning_rates
        initial = self.policy / "initial"
        prepared = self.settings.ranked_combat and initial.is_dir()
        learner, manifest = Learner.load(
            current if self.resumed else initial if prepared else self.settings.checkpoint,
            self.device,
            weights_only=not (self.resumed or prepared),
            training=(
                TrainConfig.from_profile(self.settings.config)
                if self.settings.config
                else None
            ),
            rates=LearningRates.load(rates) if rates else None,
            split_phase_heads=bool(self.settings.split_phase_heads) and not (self.resumed or prepared),
        )
        if self.settings.ascensions:
            learner.config = replace(
                learner.config, ascension=self.settings.ascensions[0]
            )
        accumulation(self.settings, learner.config)
        return learner

    def value_gate_valid(self):
        gate = self.learner.checkpoint_metadata.get("value_gate")
        valid = gate and gate.get("passed") and gate.get("student")
        if valid:
            ev = gate.get("explained")
            valid = isinstance(ev, (int, float)) and np.isfinite(ev) and ev >= 0.1
            expected_digests = {policy_digest(self.learner.model)}
            source_digest = self.learner.checkpoint_metadata.get("source_policy_digest")
            if source_digest:
                expected_digests.add(source_digest)
            valid = valid and gate.get("policy_digest") in expected_digests
            valid = valid and gate.get("ascension") == self.learner.config.ascension
            if self.settings.ranked_combat:
                valid = valid and set(gate.get("seeds", {})) == set(self.settings.characters)
        return bool(valid)

    def open_values(self):
        if self.values is not None:
            return
        if not self.resumed and not self.settings.ranked_combat and not self.value_gate_valid():
            raise ProtocolError(
                "RL requires student held-out value EV >= 0.1 for this policy and ascension"
            )
        self.value_vocabulary = self.learner.vocabulary
        self.values = Values(
            self.policy / "value" / "current.pt",
            self.learner.model,
            self.learner.config,
            self.device,
            restore=False,
        )
        self.say(
            dict(
                value_parameters=self.values.parameters(), value_steps=self.values.steps
            )
        )

    def excluded(self):
        """Seeds no round may be played on: the listed files', and what the policy was trained on."""
        excluded = excluded_seeds(
            [*self.settings.exclude_seeds, *([self.settings.dev_seeds] if self.settings.dev_seeds else [])],
            getattr(self.learner, "checkpoint_metadata", {}).get("training_seeds", [])
            + getattr(self.learner, "checkpoint_metadata", {}).get(
                "validation_seeds", []
            ),
        )
        for path in (self.output / "prep").glob("*/metadata/seeds.json"):
            excluded.update(seeds_of(path))
        return excluded

    def runner(self, iteration, *, greedy_fights):
        """The runner of a round: the outside's, its fights by argmax, or the fight groups', drawn."""
        learner, settings = self.learner, self.settings
        return RolloutRunner(
            learner.model,
            learner.vocabulary,
            precision=learner.config.precision,
            version=learner.policy_version,
            max_steps=settings.max_steps,
            ascension=learner.config.ascension,
            temperatures=(
                {
                    "combat": 0.35,
                    "combat_normal": 0.45,
                    "combat_elite": 0.35,
                    "combat_boss": 0.30,
                    "other": 0.7,
                }
                if settings.ranked_combat
                else learner.config.temperatures
            ),
            greedy_fights=greedy_fights,
            record_outside_values=greedy_fights,
            iteration=iteration,
        )

    def prices_for(self, version):
        prices = self.price_versions.snapshot(version)
        return prices if self.settings.ranked_combat else costs.ByEnemies(prices)

    def preparation_wave(self, name, count):
        directory = self.output / "prep" / name
        if groups_summary(directory) is None:
            seed_path = directory / "metadata" / "seeds.json"
            seeds = (json.loads(seed_path.read_text()) if seed_path.is_file()
                     else round_seeds(f"{self.settings.seed_root}:{name}", 0, count,
                                      self.excluded(), characters=self.settings.characters))
            self.set_aside(directory)
            with self.samplers() as pool:
                sample_runs(pool, self.runner(None, greedy_fights=True), seeds, directory, None)
        return directory

    def value_report(self, directory, wave):
        shards = RunShards(directory / wave)
        counts = defaultdict(lambda: dict(wins=0, runs=0))
        for row in shards.rows:
            count = counts[row["character"]]
            count["wins"] += int(row["outcome"] == "win")
            count["runs"] += 1
        reading = check_values(self.values, value_decisions([directory], wave), self.learner.vocabulary)
        for character, count in counts.items():
            ev = reading["by_character"].get(character, float("nan"))
            count["explained"] = ev if np.isfinite(ev) else None
        ev = reading["explained"]
        return dict(explained=ev if np.isfinite(ev) else None, by_character=dict(counts))

    def prepare_value(self):
        if self.value_gate_valid():
            gate = dict(self.learner.checkpoint_metadata["value_gate"])
            if (self.policy / "initial").is_dir():
                return gate
            if self.settings.distill_run:
                number = Path(self.settings.checkpoint).name
                held = Path(self.settings.distill_run) / number.replace("round-", "value-held-", 1)
                if (held / "student-value").is_dir():
                    gate = dict(gate, **self.value_report(held, "student-value"))
            gate["policy_digest"] = policy_digest(self.learner.model)
            self.learner.checkpoint_metadata["value_gate"] = gate
            self.learner.save(self.policy / "initial")
            return gate
        taught = self.preparation_wave("value-train", self.settings.runs_per_character)
        shards = RunShards(taught / WAVE)
        returns = {row["run_id"]: RETURNS[row["outcome"]] for row in shards.rows}
        if len(set(returns.values())) < 2:
            raise ProtocolError("Student value calibration needs both wins and losses")
        fitted = self.values.fit(shards, self.learner.vocabulary, returns)
        held = self.preparation_wave("value-held", 48)
        result = self.value_report(held, WAVE)
        ev = result["explained"]
        held_seeds = json.loads((held / "metadata" / "seeds.json").read_text())
        gate = dict(result, fitted=fitted, passed=ev is not None and ev >= 0.1,
                    policy_digest=policy_digest(self.learner.model), student=True,
                    ascension=self.learner.config.ascension, seeds=held_seeds)
        write_json(self.output / "prep" / "value-report.json", gate)
        if not gate["passed"]:
            raise ProtocolError("Student held-out value EV must reach 0.1 after calibration")
        self.learner.checkpoint_metadata.update(
            value_gate=gate,
            training_seeds=sorted(set(self.learner.checkpoint_metadata["training_seeds"]) | shards.seeds),
            validation_seeds=sorted(set(self.learner.checkpoint_metadata["validation_seeds"])
                                    | {seed for listed in held_seeds.values() for seed in listed}),
        )
        self.learner.save(self.policy / "initial")
        return gate

    def prepare(self):
        preflight = self.state.setdefault("preflight", {})
        for name, action in (
            ("value", self.prepare_value),
            ("baseline", lambda: self.evaluate(None)),
            ("prices", lambda: self.refresh_prices(None)),
        ):
            if name not in preflight:
                self.history.status("running", step=f"prepare_{name}")
                preflight[name] = action()
                write_json(self.output / "state.json", self.state)

    def samplers(self):
        """The run's sampling processes for one round."""
        return _Resting(self.pool)

    def round_seeds(self, iteration):
        """The seeds of a round, written under `seeds/`."""
        settings = self.settings
        excluded = self.excluded()
        seeds = round_seeds(
            settings.seed_root,
            iteration,
            settings.runs_per_character,
            excluded,
            characters=settings.characters,
        )
        if excluded & {seed for listed in seeds.values() for seed in listed}:
            raise ProtocolError(
                "A round's seeds overlap the seeds kept apart from sampling"
            )
        write_json(self.output / "seeds" / f"iteration-{iteration:04d}.json", seeds)
        return seeds

    def round_ascensions(self, iteration, seeds):
        """The ascension of each run of a round, written under `seeds/`; None without a window."""
        settings = self.settings
        if settings.ascensions is None:
            return None
        levels = round_ascensions(
            settings.seed_root, iteration, seeds, settings.ascensions
        )
        write_json(
            self.output / "seeds" / f"iteration-{iteration:04d}-ascensions.json", levels
        )
        return levels

    def wave(self, iteration):
        return self.groups / f"round-{iteration}" / WAVE

    def segments(self, iteration):
        if self._segment_cache is None or self._segment_cache[0] != iteration:
            segments = read_waves(self.groups / f"round-{iteration}", [WAVE])[WAVE]
            self._segment_cache = (iteration, segments)
        return self._segment_cache[1]

    # ---- Steps ----

    def sample(self, iteration):
        """A pretraining or outside round's whole runs, or a fight round's fight groups."""
        settings, directory = self.settings, self.groups / f"round-{iteration}"
        summary = groups_summary(directory)
        if summary is None:
            with self.samplers() as pool:
                seeds = self.round_seeds(iteration)
                levels = self.round_ascensions(iteration, seeds)
                self.set_aside(directory)
                summary = sample_runs(
                    pool,
                    self.runner(iteration, greedy_fights=True),
                    seeds,
                    directory,
                    levels,
                    settings.records_entries(iteration),
                )
            self.release()
        wave = summary[WAVE]
        failed = sum(wave["failed"].values())
        if failed > settings.quarantine * wave["segments"]:
            raise ProtocolError(
                f"Round {iteration} finished {wave['written']} of {wave['segments']} runs"
            )
        outcomes = wave["outcomes"]
        found = dict(
            games=wave["written"],
            failed=failed,
            outcomes=outcomes,
            win_rate=round(outcomes.get("win", 0) / wave["written"], 4),
            decisions=sum(wave["phases"].values()),
            phases=wave["phases"],
            seconds=wave["seconds"],
            channels=summary["channels"],
            split=summary.get("split"),
            policy_version=summary["policy_version"],
            policy_digest=summary["policy_digest"],
            collector={
                key: wave["collector"][key]
                for key in ("decisions", "passes", "decisions_per_second")
            },
        )
        if summary.get("fight_entries"):
            found["fight_entries"] = True
        return found

    def play_fight_groups(self, iteration, directory, summary):
        """The round's fight groups, of the fights its directory's run wave recorded, played now
        unless they are there; returns the round's summary."""
        settings = self.settings
        if not summary.get("fight_groups"):
            with self.samplers() as pool:
                summary = fight_waves.sample_fight_groups(
                    pool,
                    self.runner(iteration, greedy_fights=False),
                    directory,
                    max(settings.fight_groups, 6),
                    cost=partial(ranked_fight_cost if settings.ranked_combat else fight_cost, prices=self.prices),
                    key=f"{settings.seed_root}:{iteration}",
                    size=settings.fight_group_sizes(),
                    priority=settings.fight_group_priority,
                    shares=settings.fight_group_shares,
                    characters=settings.characters if settings.ranked_combat else None,
                    target_macros=(
                        max(
                            1,
                            int(
                                __import__("main.learn.coverage", fromlist=["counts"]).counts(
                                    self.segments(iteration)
                                )["fights"]
                                * (settings.fight_macro_ratio if settings.ranked_combat else 1.0)
                            ),
                        )
                        if settings.joint
                        else None
                    ),
                )
            self.release()
        return summary

    def sample_joint_fights(self, iteration):
        """A joint round's fight groups, of the fights its own whole runs recorded, in its directory."""
        directory = self.groups / f"round-{iteration}"
        summary = groups_summary(directory)
        if summary is None or not summary.get("fight_entries"):
            raise ProtocolError(
                f"Joint round {iteration} has no whole runs with fight entries to pick from"
            )
        summary = self.play_fight_groups(iteration, directory, summary)
        return fight_groups_result(summary["fight_groups"], directory, self.settings)

    def advantages(self, iteration):
        """Write GAE from each outside decision's sampling-time baseline.

        Older waves may need values from the still-unmodified policy.
        """
        began = time.monotonic()
        segments = self.segments(iteration)
        fallback = {}
        if any(d.sampled_value is None for segment in segments for d in segment.decisions):
            recorded = {
                (segment.run_id, d.index)
                for segment in segments for d in segment.decisions
                if d.sampled_value is not None
            }
            fallback = self.values.read(
                RunShards(self.wave(iteration)), self.value_vocabulary, skip=recorded
            )
        read = time.monotonic() - began
        raw_runs, returns, values = {}, [], []
        by_act = defaultdict(lambda: ([], []))
        buckets = defaultdict(list)
        for segment in segments:
            if not segment.decisions:
                continue
            outcome = RETURNS[segment.outcome]
            seen = [d.sampled_value if d.sampled_value is not None else fallback[segment.run_id, d.index]
                    for d in segment.decisions]
            found = gae(seen, outcome, self.settings.lam)
            raw_runs[segment.run_id] = (segment.character, list(zip(segment.decisions, seen, found, strict=True)))
            returns += [outcome] * len(seen)
            values += seen
            for d, v, a in zip(segment.decisions, seen, found, strict=True):
                act = d.state[0] if d.state else None
                by_act[act][0].append(outcome)
                by_act[act][1].append(v)
                buckets[segment.character, act].append(a)
        offsets = (
            {bucket: sum(vals) / (len(vals) + GAE_SHRINK) for bucket, vals in buckets.items()}
            if self.settings.ranked_combat
            else {}
        )
        runs, gaes = {}, []
        by_character_gae = defaultdict(list)
        for run_id, (character, items) in raw_runs.items():
            adjusted = []
            for d, v, a in items:
                act = d.state[0] if d.state else None
                debiased = a - offsets.get((character, act), 0.0)
                adjusted.append((d.index, v, debiased))
                gaes.append(debiased)
                by_character_gae[character].append(debiased)
            runs[run_id] = adjusted
        head = advantage.write(
            self.wave(iteration),
            dict(kind=KIND, lam=self.settings.lam, wave=WAVE, stats={}),
            runs,
        )
        monte_carlo = np.asarray(returns) - np.asarray(values)
        return dict(
            runs=head["runs"],
            decisions=head["decisions"],
            advantage=head["advantage"],
            read_seconds=round(read, 1),
            explained=finite_explained(returns, values),
            explained_by_act={
                str(act): finite_explained(*pair)
                for act, pair in sorted(by_act.items(), key=lambda x: str(x[0]))
            },
            value_mean=round(float(np.mean(values)), 4),
            value_std=round(float(np.std(values)), 4),
            return_mean=round(float(np.mean(returns)), 4),
            gae_std=round(float(np.std(gaes)), 4),
            gae_mean_by_character={
                c: round(float(np.mean(vals)), 4) for c, vals in sorted(by_character_gae.items())
            },
            monte_carlo_std=round(float(monte_carlo.std()), 4),
            steps_per_run=round(head["decisions"] / max(head["runs"], 1), 1),
        )

    def _saved_update(self, iteration, archived):
        """The update of `iteration` if it was saved before the run was cut off: the policy in hand is its result."""
        applied = (
            getattr(self.learner, "checkpoint_metadata", {}) if self.resumed else {}
        )
        if applied.get("iteration") == iteration and applied.get("update"):
            if not archived.exists():
                archive_checkpoint(self.policy / "current", archived)
            return applied["update"]
        return None

    def _fresh_momentum(self, iteration):
        """Before the update of round `iteration`: clear the policy's momentum buffers unless the
        update before it in this run was of a round of the same turn, and return how many were
        cleared. The momentum an outside round leaves would carry on through a fight round, and a
        fight round's through an outside one, moving the decisions that round does not train
        (`optim.clear_momentum`); the start checkpoint's is of whatever trained it."""
        turns = [
            entry.get("settings", {}).get("turn")
            for number, entry in sorted(
                (int(number), entry)
                for number, entry in self.state["iterations"].items()
            )
            if number < iteration and (entry.get("update") or entry.get("fight_update"))
        ]
        if turns and turns[-1] == self.settings.turn(iteration):
            return 0
        return self.learner.clear_momentum()

    def _save(self, iteration, result, wave, archived):
        self.learner.save(
            self.policy / "current",
            dict(
                runtime=self.runtime,
                iteration=iteration,
                update=result,
                advantage=ADVANTAGE_KIND,
                training_seeds=sorted(RunShards(wave).seeds),
            ),
        )
        self.set_aside(archived)
        archive_checkpoint(self.policy / "current", archived)

    def update(self, iteration):
        """One pass over an outside round by the clipped objective (`grpo.group_update`), the KL to the
        distributions the decisions were drawn from; over a joint round's run wave and fight groups
        alike, each wave at its own KL coefficient, the fight groups at the fight token budget.
        """
        settings, learner, directory = (
            self.settings,
            self.learner,
            self.groups / f"round-{iteration}",
        )
        archived = self.policy / f"iteration-{iteration:04d}"
        saved = self._saved_update(iteration, archived)
        if saved is not None:
            return saved
        summary = groups_summary(directory)
        joint = settings.turn(iteration) == JOINT
        waves = {
            WAVE: directory / WAVE,
            **({fight_waves.WAVE: directory / fight_waves.WAVE} if joint else {}),
        }
        macros = batches.priced_macros(waves)
        accumulate = accumulation(settings, learner.config)
        from main.learn import coverage

        natural = coverage.counts(self.segments(iteration)) if joint else None
        shares = (
            coverage.shares(natural, list(waves))
            if joint
            else batches.wave_shares(macros)
        )
        # At the decisions' shares a pass of ⌈ΣN / B⌉ logical batches sees every wave about once.
        updates = None if settings.ranked_combat else batches.pass_updates(macros, learner.config.logical_batch_size)
        started = time.monotonic()
        told = lambda update: self.history.append_update(  # noqa: E731
            update,
            round=iteration,
            stage=JOINT if joint else "groups",
            policy_version=learner.policy_version,
        )
        # The policy in hand played the round: its recorded distributions are the reference.
        recorded = (
            bool(summary.get("distributions"))
            and policy_digest(learner.model) == summary["policy_digest"]
            and (not joint or bool(summary["fight_groups"].get("distributions")))
        )
        anchored = next(
            (path for path in (self.policy / "current", self.policy / "initial") if path.exists()),
            Path(settings.checkpoint),
        )
        reference = (
            clipped.Reference.recorded()
            if recorded
            else clipped.Reference.load(anchored, self.device)
        )
        kl, budgets, advantage_scales = settings.kl, None, None
        if joint:
            kl = {
                WAVE: settings.kl,
                fight_waves.WAVE: settings.fight_coefficient(JOINT),
            }
            budgets = {
                fight_waves.WAVE: min(FIGHT_TOKEN_BUDGET, learner.config.token_budget)
            }
            if settings.ranked_combat and settings.outside_pg_scale != 1.0:
                advantage_scales = {
                    WAVE: settings.outside_pg_scale,
                    fight_waves.WAVE: 1.0,
                }
        cleared = self._fresh_momentum(iteration)
        metrics = grpo.group_update(
            learner,
            waves,
            reference,
            clip=settings.clip,
            kl=kl,
            updates=updates,
            window_shards=settings.window_shards,
            shares=shares,
            on_update=told,
            once=settings.ranked_combat,
            accumulate=accumulate,
            budgets=budgets,
            phase_weights=settings.phase_weights,
            advantage_scales=advantage_scales,
        )
        del reference
        self.release()
        done = metrics["groups"]
        seen = done["seen"]
        result = dict(
            policy=str(archived),
            policy_version=learner.policy_version,
            updates=learner.updates,
            pass_updates=-(
                -max(wave["batches"] for wave in done["waves"].values()) // accumulate
            ),
            batch=done["batch"],
            accumulate=accumulate,
            round=directory.name,
            advantages=self.entry(iteration)["advantages"],
            loss=metrics["loss"],
            accuracy=metrics["accuracy"],
            entropy=metrics.get("entropy"),
            losses=done["losses"],
            shares=done["shares"],
            sizes=done["sizes"],
            natural_macros=natural,
            collected_macros=macros,
            decisions=done["decisions"],
            waves=done["waves"],
            grad_norm=metrics.get("grad_norm"),
            seconds=round(time.monotonic() - started, 1),
            wait_seconds=round(metrics["wait_seconds"], 1),
            wait_share=round(
                metrics["wait_seconds"] / max(metrics["duration_seconds"], 1e-9), 4
            ),
            shapes=metrics["shapes"],
            clip=done["clip"],
            kl=done["kl"],
            phase_weights=done["phase_weights"],
            seen=seen,
            reference=str(anchored),
            reference_recorded=recorded,
            greedy_fights=summary.get("greedy_fights", False),
            momentum_cleared=cleared,
            passes=[
                dict(
                    kl=seen["kl"],
                    clip_fraction=seen["clip_fraction"],
                    ratio_mean=seen["ratio_mean"],
                    loss=metrics["loss"],
                )
            ],
        )
        if joint:
            result.update(
                fight_advantages=self.entry(iteration)["fight_advantages"],
                unrun=done["unrun"],
                budgets=done["budgets"],
            )
        self._save(iteration, result, directory / WAVE, archived)
        return result

    def fit_value(self, iteration):
        saved = self.learner.checkpoint_metadata
        if saved.get("completed_value_iteration") == iteration:
            return saved["value_fit"]
        began = time.monotonic()
        returns = {s.run_id: RETURNS[s.outcome] for s in self.segments(iteration)}
        found = self.values.fit(
            RunShards(self.wave(iteration)), self.value_vocabulary, returns
        )
        result = dict(
            found,
            seconds=round(time.monotonic() - began, 1),
            total_steps=self.values.steps,
        )
        # Model, head optimizer, and completion marker publish as one transaction.
        self.learner.save(
            self.policy / "current",
            extra=dict(completed_value_iteration=iteration, value_fit=result),
        )
        self.values.save()
        archived = self.policy / f"iteration-{iteration:04d}"
        if archived.exists():
            shutil.rmtree(archived)
            archive_checkpoint(self.policy / "current", archived)
        self.release()
        return result

    def evaluate(self, iteration):
        from main.play.evaluation import evaluate_runs
        from main.env.seeds import validate_evaluation_seeds

        seeds = json.loads(Path(self.settings.dev_seeds).read_text())
        seeds = {c: seeds[c] for c in self.settings.characters}
        validate_evaluation_seeds(seeds, self.learner.checkpoint_metadata)
        directory = self.output / "eval" / ("initial" if iteration is None else f"round-{iteration:04d}")
        runner = RolloutRunner(
            self.learner.model,
            self.learner.vocabulary,
            precision="fp32",
            version=self.learner.policy_version,
            ascension=self.learner.config.ascension,
        )
        with self.samplers() as pool:
            from main.play.rollout import collect_round, SUMMARY_RUNS

            paths = collect_round(
                pool, runner, seeds, directory, sample=False, layout=SUMMARY_RUNS
            )
        result = evaluate_runs(json.loads(Path(path).read_text()) for path in paths)
        write_json(directory / "report.json", result)
        if iteration is not None and self.settings.ranked_combat:
            from main.play.evaluation import compare_evaluations

            paired = compare_evaluations([self.output / "eval" / "initial", directory])
            write_json(directory / "paired.json", paired)
        return result

    def refresh_prices(self, iteration):
        from main.learn.potion_collect import collect
        from main.play.potion_points import DISABLED
        from main.play.rollout import policy_digest

        ranked = self.settings.ranked_combat
        included = None
        number = iteration
        if ranked:
            number = 0 if iteration is None else iteration + 1
            count = (2 * self.settings.price_pairs + len(self.settings.characters) - 1) // len(self.settings.characters)
            disabled = self.price_points / DISABLED
            disabled.unlink(missing_ok=True)
            try:
                directory = self.preparation_wave(f"price-{number:04d}", count)
            finally:
                self.price_points.mkdir(parents=True, exist_ok=True)
                disabled.write_text("")
            included = seeds_of(directory / "metadata" / "seeds.json")
        with self.samplers() as pool:
            labels = collect(
                self.learner,
                self.price_points,
                self.output / "prices" / f"labels-{number:04d}",
                self.price_versions.accepted,
                self.base_engine,
                pairs=self.settings.price_pairs,
                excluded=excluded_seeds(self.settings.exclude_seeds),
                included=included,
                actual_hp=False,
                samplers=pool,
            )
        return self.price_versions.refresh(
            labels,
            round_number=number,
            policy_digest=policy_digest(self.learner.model),
        )

    def price_fights(self, iteration):
        """The round's fight groups' advantages; held at 0, every group kept, without the fight
        decisions' gradient (`Settings.fight_gradient`)."""
        pushed = self.settings.fight_gradient
        return fight_groups_advantages(
            fight_advantages(
                self.groups / f"round-{iteration}",
                self.prices,
                drop_uniform=DROP_UNIFORM and pushed,
                reward_to_go=self.settings.fight_reward_to_go and pushed,
                held=not pushed,
                ranked=self.settings.ranked_combat,
            )
        )

    def prune_archives(self, iteration):
        """An evaluation reads the policy as a turn of its ended, or every `archive_every` joint
        rounds: the archives of earlier rounds within a turn go, and the joint rounds' between
        (`Settings.keeps_archive`)."""
        freed = 0
        for directory in (self.policy, self.fight_policy):
            for archive in directory.glob("iteration-*"):
                number = int(archive.name.split("-")[1])
                if number < iteration and not self.settings.keeps_archive(number):
                    freed += self.remove(archive)
        return freed

    def cleanup(self, iteration):
        """Remove what nothing reads after this round's update: the shards, saves, indexes and
        advantages of the rounds up to it, their fights' records and entry saves and their fight
        groups' (the summaries and quarantines stay) — but the entry saves and records of the round a
        later fight round still picks from, and nothing through a fight round's link to them —, the
        policy archives nothing refers to (`prune_archives`), and what interrupted steps left.
        """
        kept_round = self.settings.entries_round(iteration + 1)
        kept_wave = (
            None if kept_round is None else self.groups / f"round-{kept_round}" / WAVE
        )
        kept = (
            set()
            if kept_wave is None
            else {kept_wave / fight_files.SAVES, kept_wave / fight_files.FILE}
        )
        links = [
            link for link in self.groups.glob(f"round-*/{WAVE}") if link.is_symlink()
        ]

        def remove(path):
            if path in kept or any(link in path.parents for link in links):
                return 0
            return self.remove(path)

        freed = 0
        for directory in group_rounds(self.groups):
            summary = groups_summary(directory)
            if summary["iteration"] > iteration:
                continue
            for wave in [*summary["waves"], fight_waves.WAVE]:
                for name in (
                    "accepted",
                    "index.jsonl.gz",
                    advantage.FILE,
                    digests.FILE,
                    fight_files.SAVES,
                    fight_files.FILE,
                    fight_waves.PICKS,
                ):
                    freed += remove(directory / wave / name)
        freed += self.prune_archives(iteration)
        freed += self.remove(self.output / "interrupted")
        return dict(freed_gb=round(freed / 2**30, 3))

    def iterate(self, iteration):
        settings, started = self.settings, time.monotonic()
        version = self.entry(iteration).get("price_version")
        if version is None:
            version = self.record(
                iteration, "price_version", self.price_versions.version
            )
        self.prices = self.prices_for(version)
        self.record(iteration, "settings", dict(asdict(settings), turn=JOINT))
        sampled = self.step(iteration, "sample", self.sample)
        fought = self.step(iteration, "fight_sample", self.sample_joint_fights)
        priced = self.step(iteration, "advantages", self.advantages)
        fight_priced = self.step(iteration, "fight_advantages", self.price_fights)
        update = self.step(iteration, "update", self.update)
        fitted = self.step(iteration, "value", self.fit_value)
        if (iteration + 1) % settings.price_every == 0:
            self.step(iteration, "price_refresh", self.refresh_prices)
        if settings.dev_seeds and (iteration + 1) % settings.eval_every == 0:
            self.step(iteration, "evaluation", self.evaluate)
        self.step(iteration, "cleanup", self.cleanup)
        metrics = dict(
            turn=JOINT,
            games=sampled["games"],
            win_rate=sampled["win_rate"],
            sample_seconds=sampled["seconds"],
            loss=update["loss"],
            updates=self.learner.updates,
            value_mse=fitted["mse"],
            value_seconds=fitted["seconds"],
            fight_sample_seconds=fought["seconds"],
            fight_prices=prices_digest(self.prices),
            natural_macros=update["natural_macros"],
            collected_macros=update["collected_macros"],
        )
        self.history.append(
            iteration,
            metrics,
            policy_version=self.learner.policy_version,
            duration_seconds=time.monotonic() - started,
        )
        self.record(iteration, "complete", True)

    def run(self, iterations):
        """Bring the output to `iterations` finished rounds. Returns the state."""
        if iterations < 1:
            raise ValueError("At least one round")
        self.history = TrainingHistory(self.output, "iterate", asdict(self.settings))
        # A request to stop ends the step under way as an interruption does: the engines and the
        # loaders go with it.
        handled = threading.current_thread() is threading.main_thread()
        previous = signal.signal(signal.SIGTERM, _stop) if handled else None
        try:
            allow_compiled_variants()
            self.learner = self.load()
            self.open_values()
            # Forked now, the processes share the heap of a policy just loaded; forked after an
            # update, each copies page by page the trainer's heap it allocates in.
            self.pool = Samplers(
                self.engine,
                self.learner.model,
                self.learner.vocabulary,
                engines=self.settings.workers,
                processes=self.settings.processes,
                bias_budget=bias_budget(self.learner.model.config),
            )
            if self.settings.ranked_combat and not self.resumed:
                self.prepare()
            self.history.status("running", updates=self.learner.updates)
            for iteration in range(iterations):
                if not self.entry(iteration).get("complete"):
                    self.iterate(iteration)
            self.history.status("completed", round=iterations - 1)
        except KeyboardInterrupt:
            self.history.status("interrupted", **self.at)
            raise
        except BaseException as error:
            self.history.status("failed", error=str(error), **self.at)
            raise
        finally:
            if self.pool is not None:
                self.pool.close()
                self.pool = None
            self.history.close()
            if handled:
                signal.signal(signal.SIGTERM, previous)
        return self.state
