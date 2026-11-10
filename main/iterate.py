"""The training: whole-run PPO of one network, a value network the baseline of its outside decisions.

One network takes every decision, outside fights and inside them. Its rounds take turns
(`Settings.turn`):

- **Pretraining** (rounds before `warmup`): the start policy plays rounds of whole runs that stay on
  disk for the value network's pretraining (`python -m main value-pretrain`,
  `main/learn/value.py`), which must have left the value network before the first update.
- **Outside** (`outside_rounds` of them): `runs_per_character` whole runs of each character
  (`sample_runs`), the decisions outside fights drawn at the policy's temperature, the fights played
  by argmax and kept without frames, each pass of the network taking both alike. The value network
  reads every outside decision before it has seen the round; the advantages are GAE over a run's
  decisions toward its ±1 (`value.gae`), written as the wave's advantage file; the policy takes one
  pass over the round by the clipped objective with a KL to the distributions the decisions were
  drawn from (`grpo.group_update`); then the value network takes one pass, its target the run's
  return. The last outside round of a turn records its fights' entry saves.
- **Fights** (`fight_rounds` of them): each picks `fight_groups` of the fights the turn's last
  outside round recorded and plays each several times from its entry save to the fight's end, drawn
  at the fight temperature (`main/play/fight_groups.py`). A segment's return is its fight's cost at
  the potion prices (the fixed ones, or `potion_prices`' table, `main/learn/potion_prices.py`), a
  death priced by the enemies' HP left (`costs.ByEnemies`); with
  `fight_reward_to_go` a decision is credited with the cost from it on (`main/learn/fight_groups.py`).
  The policy takes one pass over the fight groups, saved as the policy and archived under `fights/`.

With `joint` the rounds after the pretraining are all **joint** rounds instead, the outside's and
the fights' in one: the whole runs of an outside round, its fights' entry saves recorded; fight
groups of those fights, in the same round's directory; the GAE of the outside decisions and the
fight groups' advantages; one pass over both waves, each with its own KL coefficient (`fight_kl`,
`kl` by default) and the fights' at their own token budget; the value network's pass. The archive
of every `archive_every`-th joint round's update is kept.

The records are written under one output directory, the policies under a checkpoints directory of
the run's own (`checkpoints_for`), and every step is skipped when its result is already there: an
interrupted run goes on from the step it was in. What an interrupted step left is moved under
`interrupted/` and removed at the round's cleanup.

    groups/round-N/            the rounds: the run wave `run`, a fight or joint round's
                               `fight-groups` (a fight round's with a link to the outside round it
                               picks from); after the cleanup only the summaries
    seeds/                     the seeds of each round
    state.json                 what every round's steps came to
    value-pretrain.json        the value network's pretraining
    status.json, history.jsonl, updates.jsonl   the status, one line per round, one per update

and in the checkpoints directory

    current/, iteration-NNNN/  the policy after its update of round N (an outside round's archive
                               is kept only at the end of a turn, a joint round's every
                               `archive_every` rounds)
    fights/iteration-NNNN/     the policy after a fight round's update
    value/current.pt           the value network (`pretrained.pt`: as the pretraining left it)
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
from main.env.seeds import excluded_seeds, round_ascensions, round_seeds
from main.learn import advantage, batches, clipped, costs, grpo, potion_prices, streams
from main.learn.fight_groups import advantages as fight_advantages, describe as describe_prices
from main.learn.history import TrainingHistory
from main.learn.segments import RETURNS, read_waves
from main.learn.trainer import Learner
from main.learn.value import Values, explained, gae, value_reader
from main.network.checkpoint import archive_checkpoint
from main.network.config import LearningRates, TrainConfig
from main.play import digests, fight_groups as fight_waves, fights as fight_files
from main.play.groups import (FORMAT as ROUND_FORMAT, WaveWriter, group_rounds, groups_summary, start_jobs,
                              write_summary)
from main.play.rollout import SEGMENTS, RolloutRunner, policy_digest, write_run
from main.play.sampling import POLICY, Samplers

FORMAT = "iterate-v1"
# The groups whose segments all came to one return are left out of the update: they have no
# signal, and the pass is then of the decisions kept.
DROP_UNIFORM = True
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
ARCHIVE_EVERY = 5
# The fight groups: how many of each kind are picked, and the size of a boss's group.
FIGHT_SHARES = {"normal": 2, "elite": 4, "boss": 5}
FIGHT_KIND_SIZE = {"boss": 16}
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
    config: str | None = None  # a profile whose training settings and temperatures replace the checkpoint's
    runs_per_character: int = 192  # whole runs of each character an outside round plays
    characters: list = field(default_factory=lambda: list(CHARACTERS))
    seed_root: str = "iterate"  # what every round's seeds are derived from
    exclude_seeds: list = field(default_factory=list)  # seed files a round's seeds must avoid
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
    warmup: int = 4  # the pretraining's rounds
    lam: float = 0.99  # GAE's λ
    outside_rounds: int = 15
    fight_rounds: int = 5
    fight_groups: int = 600  # fights a fight round plays again
    fight_group_size: int = fight_waves.SIZE
    fight_group_priority: float = fight_waves.PRIORITY
    fight_group_kind_size: dict = field(default_factory=lambda: dict(FIGHT_KIND_SIZE))
    fight_group_shares: dict = field(default_factory=lambda: dict(FIGHT_SHARES))
    fight_reward_to_go: bool = True
    potion_prices: str | None = None  # a price table the fights cost at (`potion_prices.load`); the fixed prices without
    joint: bool = False  # every round after the pretraining a joint round, not outside and fight rounds by turns
    fight_kl: float | None = None  # the fight decisions' KL coefficient: `kl` in a joint round, FIGHT_KL in a fight round
    # Without it a joint round's fight decisions are not pushed by their advantages: its fight groups
    # are frames the update holds at the distributions they were drawn from, by their KL alone.
    fight_gradient: bool = True
    # How an update weighs a wave's decisions (`streams.buffer_weights`): every (character, phase) group
    # the same share (`group`), or every decision alike (`even`), the plain policy gradient.
    phase_weights: str = "group"
    archive_every: int = ARCHIVE_EVERY  # a joint round's archive stays every this many rounds
    value_vocabulary: str | None = None  # a checkpoint whose vocabulary and sizes the value network reads in
    value_config: str | None = None  # the value network's training profile; `config` without it

    def __post_init__(self):
        if self.runs_per_character < 1:
            raise ValueError("Runs per character are positive")
        self.characters = list(self.characters)
        if not self.characters or len(set(self.characters)) != len(self.characters) \
                or not set(self.characters) <= set(CHARACTERS):
            raise ValueError("Characters: one or more of the five, each once")
        if self.warmup < 1 or self.outside_rounds < 1 or self.fight_rounds < 0:
            raise ValueError("At least one pretraining and one outside round; fight rounds 0 or more")
        if not 0 <= self.lam <= 1:
            raise ValueError("GAE's λ is in [0, 1]")
        if type(self.fight_groups) is not int or self.fight_groups < (1 if self.fight_rounds or self.joint else 0):
            raise ValueError("Fight and joint rounds need fight groups: a number of fights")
        if self.fight_kl is not None and self.fight_kl < 0:
            raise ValueError("The fight decisions' KL coefficient is not negative")
        if type(self.archive_every) is not int or self.archive_every < 1:
            raise ValueError("A joint round's archive stays every one or more rounds")
        shares = self.fight_group_shares
        if set(shares) != set(fight_waves.SHARES) or not sum(shares.values()) > 0 or any(v < 0 for v in shares.values()):
            raise ValueError("fight_group_shares: a share for each of normal, elite and boss, not all 0")
        sizes = self.fight_group_kind_size
        if not set(sizes) <= set(fight_waves.SHARES) or any(type(n) is not int or n < 2 for n in sizes.values()):
            raise ValueError("fight_group_kind_size: kinds of fight, each 2 segments or more")
        if type(self.fight_group_size) is not int or self.fight_group_size < 2:
            raise ValueError("A fight group has at least two segments")
        if not 0 <= self.fight_group_priority <= 1:
            raise ValueError("The share of the fights picked by priority is in [0, 1]")
        if self.learning_rates is not None:
            LearningRates.load(self.learning_rates)
        if not 0 < self.clip < 1 or self.kl < 0:
            raise ValueError("The clip ε is in (0, 1) and the KL coefficient not negative")
        if not self.fight_gradient and not (self.joint and self.fight_coefficient(JOINT) > 0):
            raise ValueError("Fight decisions without their gradient are held by a KL: joint rounds, and a "
                             "KL coefficient of theirs above 0")
        if self.phase_weights not in streams.PHASE_WEIGHTS:
            raise ValueError("Phase weights are `group` or `even`")
        if self.batch is not None and (type(self.batch) is not int or self.batch < 1):
            raise ValueError("An optimizer step's batch is a positive number of macro-actions")
        if self.ascensions is not None:
            window = list(self.ascensions)
            if len(window) != 2 or not all(type(a) is int for a in window) or not 0 <= window[0] <= window[1] <= 10:
                raise ValueError("The ascension window is two integers, lowest and highest, from 0 to 10")
            self.ascensions = window

    def turn(self, iteration):
        """Whose round `iteration` is: the pretraining's, then the outside's and the fights' by turns,
        or with `joint` the joint rounds'."""
        if iteration < self.warmup:
            return PRETRAIN
        if self.joint:
            return JOINT
        place = (iteration - self.warmup) % (self.outside_rounds + self.fight_rounds)
        return OUTSIDE if place < self.outside_rounds else FIGHTS

    def entries_round(self, iteration):
        """The round whose fights a fight or joint round picks its groups from: a fight round's
        turn's last outside round, a joint round itself. None for a round of another turn."""
        turn = self.turn(iteration)
        if turn == JOINT:
            return iteration
        if turn != FIGHTS:
            return None
        place = (iteration - self.warmup) % (self.outside_rounds + self.fight_rounds)
        return iteration - place + self.outside_rounds - 1

    def records_entries(self, iteration):
        """Whether a round records its fights' entry saves: the last outside round before fights, a
        joint round."""
        turn = self.turn(iteration)
        return turn == JOINT or (turn == OUTSIDE and self.turn(iteration + 1) == FIGHTS)

    def fight_coefficient(self, turn):
        """The fight decisions' KL coefficient in a round of `turn`: `fight_kl`, or by default
        `kl` in a joint round and FIGHT_KL in a fight round."""
        if self.fight_kl is not None:
            return self.fight_kl
        return self.kl if turn == JOINT else FIGHT_KL

    def keeps_archive(self, iteration):
        """Whether the archive of round `iteration`'s update stays: a turn's last, or every
        `archive_every`-th joint round."""
        turn = self.turn(iteration)
        if turn == JOINT:
            return (iteration - self.warmup + 1) % self.archive_every == 0
        return turn != self.turn(iteration + 1)

    def fight_group_sizes(self):
        """The fight groups' size by kind (`fight_groups.group_size`)."""
        return {kind: self.fight_group_kind_size.get(kind, self.fight_group_size) for kind in fight_waves.SHARES}


def _stop(*_):
    raise KeyboardInterrupt


def allow_compiled_variants(limit=COMPILED_VARIANTS):
    """Let the compiler keep more variants of a function than its default of eight: the
    process samples, trains and scores, each with its own gradient mode, precision and
    module, and past the limit the compiler leaves whatever comes next uncompiled."""
    import torch._dynamo

    for name in ("recompile_limit", "cache_size_limit"):
        if isinstance(getattr(torch._dynamo.config, name, None), int):
            setattr(torch._dynamo.config, name, max(getattr(torch._dynamo.config, name), limit))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8")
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
        raise ValueError(f"An optimizer step's batch ({settings.batch}) is a multiple of the profile's "
                         f"logical batch ({config.logical_batch_size}), whose batches it accumulates")
    return settings.batch // config.logical_batch_size


def bias_budget(config):
    """The rows × width² a sampling pass may hold, for a network of `config`'s layers and heads."""
    return BIAS_BUDGET * BIAS_BASE_HEADS / max(BIAS_BASE_HEADS, config.layers * config.num_heads)


def fight_cost(fight, prices=PRICES):
    """What a fight a round recorded cost, in HP: the order its fight groups are picked by (`fight_groups.pick`)."""
    return costs.cost(fight, prices).total


def prices_digest(prices=PRICES):
    return hashlib.sha256(json.dumps(describe_prices(prices), sort_keys=True).encode()).hexdigest()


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
        samplers.collect(runner, jobs, sample=True, on_run=arrived,
                         layout=dict(SEGMENTS, combat_frames=False, fight_entries=fight_entries))
    finally:
        writer.close_files()
    wave = writer.close(WAVE, None, jobs, time.monotonic() - began, samplers.timing)
    channels = dict(samplers.channels)
    # Every decision with a choice outside fights is a macro-action's or one of its steps; the
    # fights' are on the same channel.
    if channels.get(POLICY, 0) < sum(wave["phases"].values()):
        raise ProtocolError(f"The network took {channels} of a round of {wave['phases']}")
    summary = dict(kind="act_groups", format=ROUND_FORMAT, iteration=runner.iteration, policy_version=runner.version,
                   channels=channels, split=dict(samplers.split), policy_digest=runner.digest,
                   temperature=dict(runner.temperatures), greedy_fights=True, ascension=runner.ascension, n=1, m=[],
                   boundaries=[], cuts=[], waves=[WAVE], seeds="metadata/seeds.json",
                   ascensions=None if ascensions is None else "metadata/ascensions.json", groups=len(jobs), saves={},
                   distributions=bool(wave.get("distributions")), seconds=round(time.monotonic() - began, 1),
                   **{WAVE: wave})
    if fight_entries:
        summary["fight_entries"] = True
    write_summary(directory, summary)
    return summary


def fight_groups_result(wave, directory, settings):
    """What the `sample` step records of a round's fight groups: the pick and how the segments came out."""
    failed = sum(wave["failed"].values())
    if failed > settings.quarantine * wave["segments"]:
        raise ProtocolError(f"The fight groups of round {directory} finished {wave['written']} of "
                            f"{wave['segments']} segments; inspect the quarantine of {fight_waves.WAVE}")
    return dict(groups=wave["groups"], segments=wave["segments"], written=wave["written"], failed=failed,
                outcomes=wave["outcomes"], picks=wave["picks"], decisions=sum(wave["phases"].values()),
                fights=wave["fights"], seconds=wave["seconds"],
                collector=wave["collector"])


def fight_groups_advantages(head):
    """What the `fight_advantages` step records: the advantage header (`fight_groups.advantages`)
    without its tree's counts, by kind of fight the diagnostics of the groups."""
    stats = head["stats"]
    return dict(runs=head["runs"], decisions=head["decisions"], advantage=head["advantage"], prices=head["prices"],
                **{key: stats[key] for key in ("groups", "return_mean", "between_share", "within_variance",
                                               "uniform_groups")},
                dropped=stats.get("dropped"), tree_share=stats["tree"]["share"],
                branching_share=stats["tree"]["branching_share"], kinds=stats["kinds"],
                **({"reward_to_go": stats["reward_to_go"]} if "reward_to_go" in stats else {}),
                **({"held": True} if head.get("held") else {}))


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

    def __init__(self, output, settings, device="cpu", *, checkpoints, engine=None, runtime=None, say=None):
        self.output, self.settings, self.device = Path(output), settings, device
        self.runtime = runtime or {}
        self.say = say or (lambda value: print(json.dumps(value, ensure_ascii=False, allow_nan=False), flush=True))
        if engine is None:
            from main.env.engine import CliEngine

            engine = lambda: CliEngine(root=settings.engine_root)  # noqa: E731
        self.engine = engine
        # The fights' cost, read before any round so that a table that does not load stops the run at once.
        self.prices = costs.ByEnemies(potion_prices.load(settings.potion_prices))
        self.policy, self.groups = Path(checkpoints), self.output / "groups"
        self.fight_policy = self.policy / "fights"
        self.learner = self.history = self.values = self.value_vocabulary = None
        # The sampling processes of every round, forked before anything is trained.
        self.pool = None
        self.resumed = False  # the policy in hand is this run's own (`load`)
        self.at = {}  # the round and the step under way, for the status
        self.output.mkdir(parents=True, exist_ok=True)
        identity = dict(format=FORMAT, checkpoint=str(Path(settings.checkpoint).resolve()), seed_root=settings.seed_root)
        path = self.output / "iterate.json"
        if path.exists():
            if json.loads(path.read_text()) != identity:
                raise ValueError(f"{self.output} holds the rounds of another checkpoint or seed root; "
                                 "use a new output directory")
        else:
            write_json(path, identity)
        path = self.output / "state.json"
        self.state = json.loads(path.read_text()) if path.exists() else dict(format=FORMAT, iterations={})
        if self.state.get("format") != FORMAT:
            raise ValueError("Unsupported iteration state")
        kept = self.state.setdefault("checkpoints", str(self.policy))
        if Path(kept).resolve() != self.policy.resolve():
            raise ValueError(f"The policies of {self.output} are in {kept}, not {self.policy}")
        write_json(path, self.state)

    # ---- State ----

    def entry(self, iteration):
        return self.state["iterations"].setdefault(str(iteration), {})

    def record(self, iteration, step, value):
        self.entry(iteration)[step] = value
        write_json(self.output / "state.json", self.state)
        if step != "settings":
            self.say(dict(iteration=iteration, step=step, **(value if isinstance(value, dict) else dict(value=value))))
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
        if not self.resumed and any(entry.get("update") or entry.get("fight_update")
                                    for entry in self.state["iterations"].values()):
            raise ValueError(f"{self.output} has updated its policy, but {current} is missing")
        rates = self.settings.learning_rates
        learner, _ = Learner.load(current if self.resumed else self.settings.checkpoint, self.device,
                                  training=TrainConfig.from_profile(self.settings.config) if self.settings.config else None,
                                  rates=LearningRates.load(rates) if rates else None)
        accumulation(self.settings, learner.config)
        return learner

    def open_values(self):
        if self.values is not None:
            return
        path = self.policy / "value" / "current.pt"
        if not path.is_file():
            raise ProtocolError(f"The pretraining's rounds are over, and {path} is not there: "
                                "run `python -m main value-pretrain` first")
        sizes, self.value_vocabulary = value_reader(self.settings.value_vocabulary, self.learner.model,
                                                    self.learner.vocabulary)
        config = (TrainConfig.from_profile(self.settings.value_config) if self.settings.value_config
                  else self.learner.config)
        self.values = Values(path, sizes, config, self.device)
        self.say(dict(value_parameters=self.values.parameters(), value_steps=self.values.steps))

    def excluded(self):
        """Seeds no round may be played on: the listed files', and what the policy was trained on."""
        return excluded_seeds(self.settings.exclude_seeds,
                              getattr(self.learner, "checkpoint_metadata", {}).get("training_seeds", []))

    def runner(self, iteration, *, greedy_fights):
        """The runner of a round: the outside's, its fights by argmax, or the fight groups', drawn."""
        learner, settings = self.learner, self.settings
        return RolloutRunner(learner.model, learner.vocabulary, precision=learner.config.precision,
                             version=learner.policy_version, max_steps=settings.max_steps,
                             ascension=learner.config.ascension, temperatures=learner.config.temperatures,
                             greedy_fights=greedy_fights, iteration=iteration)

    def samplers(self):
        """The run's sampling processes for one round."""
        return _Resting(self.pool)

    def round_seeds(self, iteration):
        """The seeds of a round, written under `seeds/`."""
        settings = self.settings
        excluded = self.excluded()
        seeds = round_seeds(settings.seed_root, iteration, settings.runs_per_character, excluded,
                            characters=settings.characters)
        if excluded & {seed for listed in seeds.values() for seed in listed}:
            raise ProtocolError("A round's seeds overlap the seeds kept apart from sampling")
        write_json(self.output / "seeds" / f"iteration-{iteration:04d}.json", seeds)
        return seeds

    def round_ascensions(self, iteration, seeds):
        """The ascension of each run of a round, written under `seeds/`; None without a window."""
        settings = self.settings
        if settings.ascensions is None:
            return None
        levels = round_ascensions(settings.seed_root, iteration, seeds, settings.ascensions)
        write_json(self.output / "seeds" / f"iteration-{iteration:04d}-ascensions.json", levels)
        return levels

    def wave(self, iteration):
        return self.groups / f"round-{iteration}" / WAVE

    def segments(self, iteration):
        return read_waves(self.groups / f"round-{iteration}", [WAVE])[WAVE]

    # ---- Steps ----

    def sample(self, iteration):
        """A pretraining or outside round's whole runs, or a fight round's fight groups."""
        settings, directory = self.settings, self.groups / f"round-{iteration}"
        if settings.turn(iteration) == FIGHTS:
            return self.sample_fights(iteration, directory)
        summary = groups_summary(directory)
        if summary is None:
            with self.samplers() as pool:
                seeds = self.round_seeds(iteration)
                levels = self.round_ascensions(iteration, seeds)
                self.set_aside(directory)
                summary = sample_runs(pool, self.runner(iteration, greedy_fights=True), seeds, directory, levels,
                                      settings.records_entries(iteration))
            self.release()
        wave = summary[WAVE]
        failed = sum(wave["failed"].values())
        if failed > settings.quarantine * wave["segments"]:
            raise ProtocolError(f"Round {iteration} finished {wave['written']} of {wave['segments']} runs")
        outcomes = wave["outcomes"]
        found = dict(games=wave["written"], failed=failed, outcomes=outcomes,
                     win_rate=round(outcomes.get("win", 0) / wave["written"], 4),
                     decisions=sum(wave["phases"].values()), phases=wave["phases"], seconds=wave["seconds"],
                     channels=summary["channels"], split=summary.get("split"),
                     policy_version=summary["policy_version"], policy_digest=summary["policy_digest"],
                     collector={key: wave["collector"][key] for key in ("decisions", "passes", "decisions_per_second")})
        if summary.get("fight_entries"):
            found["fight_entries"] = True
        return found

    def sample_fights(self, iteration, directory):
        """A fight round's groups, of the fights its turn's last outside round recorded: that round's
        run wave stands in this round's directory as a link, and its summary as this round's, for
        `fight_groups.sample_fight_groups` to pick from."""
        settings = self.settings
        source = self.groups / f"round-{settings.entries_round(iteration)}"
        summary = groups_summary(directory)
        if summary is None:
            recorded = groups_summary(source)
            if recorded is None or not recorded.get("fight_entries"):
                raise ProtocolError(f"Round {iteration} picks its fights from {source.name}, which recorded none")
            self.set_aside(directory)
            directory.mkdir(parents=True)
            (directory / WAVE).symlink_to(Path("..") / source.name / WAVE, target_is_directory=True)
            summary = {key: value for key, value in recorded.items() if key != "fight_groups"}
            write_summary(directory, dict(summary, iteration=iteration, entries_from=source.name))
            summary = groups_summary(directory)
        summary = self.play_fight_groups(iteration, directory, summary)
        return dict(games=0, win_rate=None, seconds=0.0, entries_from=summary["entries_from"],
                    fight_groups=fight_groups_result(summary["fight_groups"], directory, settings))

    def play_fight_groups(self, iteration, directory, summary):
        """The round's fight groups, of the fights its directory's run wave recorded, played now
        unless they are there; returns the round's summary."""
        settings = self.settings
        if not summary.get("fight_groups"):
            with self.samplers() as pool:
                summary = fight_waves.sample_fight_groups(
                    pool, self.runner(iteration, greedy_fights=False), directory, settings.fight_groups,
                    cost=partial(fight_cost, prices=self.prices), key=f"{settings.seed_root}:{iteration}",
                    size=settings.fight_group_sizes(), priority=settings.fight_group_priority,
                    shares=settings.fight_group_shares)
            self.release()
        return summary

    def sample_joint_fights(self, iteration):
        """A joint round's fight groups, of the fights its own whole runs recorded, in its directory."""
        directory = self.groups / f"round-{iteration}"
        summary = groups_summary(directory)
        if summary is None or not summary.get("fight_entries"):
            raise ProtocolError(f"Joint round {iteration} has no whole runs with fight entries to pick from")
        summary = self.play_fight_groups(iteration, directory, summary)
        return fight_groups_result(summary["fight_groups"], directory, self.settings)

    def advantages(self, iteration):
        """Every outside decision's V, read before this round has taught the value network anything,
        and its GAE, in the wave's advantage file."""
        began = time.monotonic()
        table = self.values.read(RunShards(self.wave(iteration)), self.value_vocabulary)
        read = time.monotonic() - began
        runs, returns, values, gaes = {}, [], [], []
        by_act = defaultdict(lambda: ([], []))
        for segment in self.segments(iteration):
            if not segment.decisions:
                continue
            outcome = RETURNS[segment.outcome]
            seen = [table[segment.run_id, d.index] for d in segment.decisions]
            found = gae(seen, outcome, self.settings.lam)
            runs[segment.run_id] = [(d.index, v, a) for d, v, a in zip(segment.decisions, seen, found, strict=True)]
            returns += [outcome] * len(seen)
            values += seen
            gaes += found
            for d, v in zip(segment.decisions, seen, strict=True):
                by_act[d.state[0]][0].append(outcome)
                by_act[d.state[0]][1].append(v)
        head = advantage.write(self.wave(iteration), dict(kind=KIND, lam=self.settings.lam, wave=WAVE, stats={}), runs)
        monte_carlo = np.asarray(returns) - np.asarray(values)
        return dict(runs=head["runs"], decisions=head["decisions"], advantage=head["advantage"], read_seconds=round(read, 1),
                    explained=round(explained(returns, values), 4),
                    explained_by_act={str(act): round(explained(*pair), 4)
                                      for act, pair in sorted(by_act.items(), key=lambda x: str(x[0]))},
                    value_mean=round(float(np.mean(values)), 4), value_std=round(float(np.std(values)), 4),
                    return_mean=round(float(np.mean(returns)), 4), gae_std=round(float(np.std(gaes)), 4),
                    monte_carlo_std=round(float(monte_carlo.std()), 4),
                    steps_per_run=round(head["decisions"] / max(head["runs"], 1), 1))

    def _saved_update(self, iteration, archived):
        """The update of `iteration` if it was saved before the run was cut off: the policy in hand is its result."""
        applied = getattr(self.learner, "checkpoint_metadata", {}) if self.resumed else {}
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
        turns = [entry.get("settings", {}).get("turn") for number, entry in sorted(
                     (int(number), entry) for number, entry in self.state["iterations"].items())
                 if number < iteration and (entry.get("update") or entry.get("fight_update"))]
        if turns and turns[-1] == self.settings.turn(iteration):
            return 0
        return self.learner.clear_momentum()

    def _save(self, iteration, result, wave, archived):
        self.learner.save(self.policy / "current", dict(runtime=self.runtime, iteration=iteration, update=result,
                                                        advantage=ADVANTAGE_KIND, training_seeds=sorted(RunShards(wave).seeds)))
        self.set_aside(archived)
        archive_checkpoint(self.policy / "current", archived)

    def update(self, iteration):
        """One pass over an outside round by the clipped objective (`grpo.group_update`), the KL to the
        distributions the decisions were drawn from; over a joint round's run wave and fight groups
        alike, each wave at its own KL coefficient, the fight groups at the fight token budget."""
        settings, learner, directory = self.settings, self.learner, self.groups / f"round-{iteration}"
        archived = self.policy / f"iteration-{iteration:04d}"
        saved = self._saved_update(iteration, archived)
        if saved is not None:
            return saved
        summary = groups_summary(directory)
        joint = settings.turn(iteration) == JOINT
        waves = {WAVE: directory / WAVE, **({fight_waves.WAVE: directory / fight_waves.WAVE} if joint else {})}
        macros = batches.priced_macros(waves)
        accumulate = accumulation(settings, learner.config)
        shares = batches.wave_shares(macros)
        # At the decisions' shares a pass of ⌈ΣN / B⌉ logical batches sees every wave about once.
        updates = batches.pass_updates(macros, learner.config.logical_batch_size)
        started = time.monotonic()
        told = lambda update: self.history.append_update(  # noqa: E731
            update, round=iteration, stage=JOINT if joint else "groups", policy_version=learner.policy_version)
        # The policy in hand played the round: its recorded distributions are the reference.
        recorded = (bool(summary.get("distributions")) and policy_digest(learner.model) == summary["policy_digest"]
                    and (not joint or bool(summary["fight_groups"].get("distributions"))))
        anchored = self.policy / "current" if (self.policy / "current").exists() else Path(settings.checkpoint)
        reference = clipped.Reference.recorded() if recorded else clipped.Reference.load(anchored, self.device)
        kl, budgets = settings.kl, None
        if joint:
            kl = {WAVE: settings.kl, fight_waves.WAVE: settings.fight_coefficient(JOINT)}
            budgets = {fight_waves.WAVE: min(FIGHT_TOKEN_BUDGET, learner.config.token_budget)}
        cleared = self._fresh_momentum(iteration)
        metrics = grpo.group_update(learner, waves, reference, clip=settings.clip, kl=kl, updates=updates,
                                    window_shards=settings.window_shards, shares=shares, on_update=told,
                                    accumulate=accumulate, budgets=budgets, phase_weights=settings.phase_weights)
        del reference
        self.release()
        done = metrics["groups"]
        seen = done["seen"]
        result = dict(
            policy=str(archived), policy_version=learner.policy_version, updates=learner.updates,
            pass_updates=-(-max(wave["batches"] for wave in done["waves"].values()) // accumulate),
            batch=done["batch"], accumulate=accumulate, round=directory.name,
            advantages=self.entry(iteration)["advantages"], loss=metrics["loss"], accuracy=metrics["accuracy"],
            entropy=metrics.get("entropy"), losses=done["losses"], shares=done["shares"], sizes=done["sizes"],
            decisions=done["decisions"], waves=done["waves"], grad_norm=metrics.get("grad_norm"),
            seconds=round(time.monotonic() - started, 1), wait_seconds=round(metrics["wait_seconds"], 1),
            wait_share=round(metrics["wait_seconds"] / max(metrics["duration_seconds"], 1e-9), 4),
            shapes=metrics["shapes"], clip=done["clip"], kl=done["kl"], phase_weights=done["phase_weights"], seen=seen,
            reference=str(anchored), reference_recorded=recorded, greedy_fights=summary.get("greedy_fights", False),
            momentum_cleared=cleared,
            passes=[dict(kl=seen["kl"], clip_fraction=seen["clip_fraction"],
                                          ratio_mean=seen["ratio_mean"], loss=metrics["loss"])])
        if joint:
            result.update(fight_advantages=self.entry(iteration)["fight_advantages"], unrun=done["unrun"],
                          budgets=done["budgets"])
        self._save(iteration, result, directory / WAVE, archived)
        return result

    def fit_value(self, iteration):
        began = time.monotonic()
        returns = {s.run_id: RETURNS[s.outcome] for s in self.segments(iteration)}
        found = self.values.fit(RunShards(self.wave(iteration)), self.value_vocabulary, returns)
        self.values.save()
        self.release()
        return dict(found, seconds=round(time.monotonic() - began, 1), total_steps=self.values.steps)

    def price_fights(self, iteration):
        """The round's fight groups' advantages; held at 0, every group kept, without the fight
        decisions' gradient (`Settings.fight_gradient`)."""
        pushed = self.settings.fight_gradient
        return fight_groups_advantages(fight_advantages(self.groups / f"round-{iteration}", self.prices,
                                                        drop_uniform=DROP_UNIFORM and pushed,
                                                        reward_to_go=self.settings.fight_reward_to_go and pushed,
                                                        held=not pushed))

    def update_fights(self, iteration):
        """One pass over a fight round's groups by the clipped objective at the distributions they were
        drawn from, saved as the policy and archived under `fights/`."""
        settings, learner, directory = self.settings, self.learner, self.groups / f"round-{iteration}"
        archived = self.fight_policy / f"iteration-{iteration:04d}"
        saved = self._saved_update(iteration, archived)
        if saved is not None:
            return saved
        wave, started = directory / fight_waves.WAVE, time.monotonic()
        told = lambda update: self.history.append_update(  # noqa: E731
            update, round=iteration, stage="fights", policy_version=learner.policy_version)
        cleared = self._fresh_momentum(iteration)
        profile, learner.config = learner.config, replace(learner.config, token_budget=min(FIGHT_TOKEN_BUDGET,
                                                                                           learner.config.token_budget))
        try:
            metrics = grpo.group_update(learner, {fight_waves.WAVE: wave}, clipped.Reference.recorded(),
                                        clip=settings.clip, kl=settings.fight_coefficient(FIGHTS),
                                        window_shards=settings.window_shards,
                                        on_update=told, accumulate=accumulation(settings, learner.config),
                                        phase_weights=settings.phase_weights)
        finally:
            learner.config = profile
        self.release()
        done = metrics["groups"]
        batches_made = max(part["batches"] for part in done["waves"].values())
        result = dict(policy=str(archived), policy_version=learner.policy_version, updates=learner.updates,
                      pass_updates=-(-batches_made // done["accumulate"]), decisions=done["decisions"],
                      unrun=metrics.get("unrun", 0), loss=metrics["loss"],
                      accuracy=metrics["accuracy"], entropy=metrics.get("entropy"), seen=done["seen"],
                      grad_norm=metrics.get("grad_norm"), seconds=round(time.monotonic() - started, 1),
                      momentum_cleared=cleared, phase_weights=done["phase_weights"])
        self.fight_policy.mkdir(parents=True, exist_ok=True)
        self._save(iteration, result, wave, archived)
        return result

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
        policy archives nothing refers to (`prune_archives`), and what interrupted steps left."""
        kept_round = self.settings.entries_round(iteration + 1)
        kept_wave = None if kept_round is None else self.groups / f"round-{kept_round}" / WAVE
        kept = set() if kept_wave is None else {kept_wave / fight_files.SAVES, kept_wave / fight_files.FILE}
        links = [link for link in self.groups.glob(f"round-*/{WAVE}") if link.is_symlink()]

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
                for name in ("accepted", "index.jsonl.gz", advantage.FILE, digests.FILE, fight_files.SAVES,
                             fight_files.FILE, fight_waves.PICKS):
                    freed += remove(directory / wave / name)
        freed += self.prune_archives(iteration)
        freed += self.remove(self.output / "interrupted")
        return dict(freed_gb=round(freed / 2**30, 3))

    def iterate(self, iteration):
        settings, started = self.settings, time.monotonic()
        turn = settings.turn(iteration)
        begun = self.entry(iteration).get("settings")
        if begun is not None and begun.get("turn") != turn and set(self.entry(iteration)) - {"settings"}:
            raise ValueError(f"Round {iteration} was begun as a {begun.get('turn')} round, not a {turn} one: "
                             "finish it with the settings it was begun with")
        self.record(iteration, "settings", dict(asdict(settings), turn=turn))
        sampled = self.step(iteration, "sample", self.sample)
        metrics = dict(turn=turn, games=sampled["games"], win_rate=sampled["win_rate"], sample_seconds=sampled["seconds"])
        if sampled.get("entries_from"):
            metrics["entries_from"] = sampled["entries_from"]
        if turn == JOINT:
            fought = self.step(iteration, "fight_sample", self.sample_joint_fights)
        if turn != PRETRAIN:
            self.open_values()
        if turn in (OUTSIDE, JOINT):
            priced = self.step(iteration, "advantages", self.advantages)
            if turn == JOINT:
                fights_priced = self.step(iteration, "fight_advantages", self.price_fights)
            if "update" not in self.entry(iteration):
                self.begin(iteration, "update")
                self.record(iteration, "update", self.update(iteration))
            update = self.entry(iteration)["update"]
            seen = update["seen"]
            # A joint round's KL, clip and ratio of the outside decisions, its fights' apart.
            outside = seen["sources"][WAVE] if turn == JOINT else seen
            metrics.update(explained=priced["explained"], gae_std=priced["gae_std"], monte_carlo_std=priced["monte_carlo_std"],
                           policy_updated=True, pass_updates=update["pass_updates"], loss=update["loss"],
                           entropy=update.get("entropy"), kl=outside["kl"], clip_fraction=outside["clip_fraction"],
                           ratio_mean=outside["ratio_mean"], update_seconds=update["seconds"])
            if turn == JOINT:
                fights = seen["sources"][fight_waves.WAVE]
                metrics.update(fight_between_share=fights_priced["between_share"],
                               fight_return_mean=fights_priced["return_mean"], fight_kl=fights["kl"],
                               fight_clip_fraction=fights["clip_fraction"], fight_ratio_mean=fights["ratio_mean"],
                               fight_loss=update["losses"].get(fight_waves.WAVE),
                               fight_sample_seconds=fought["seconds"], fight_prices=prices_digest(self.prices))
            fitted = self.step(iteration, "value", self.fit_value)
            metrics.update(value_mse=fitted["mse"], value_seconds=fitted["seconds"])
        if turn == FIGHTS:
            priced = self.step(iteration, "fight_advantages", self.price_fights)
            update = self.step(iteration, "fight_update", self.update_fights)
            metrics.update(fight_between_share=priced["between_share"], fight_return_mean=priced["return_mean"],
                           fight_pass_updates=update["pass_updates"], fight_loss=update["loss"],
                           fight_entropy=update.get("entropy"), fight_clip_fraction=update["seen"]["clip_fraction"],
                           fight_ratio_mean=update["seen"]["ratio_mean"],
                           fight_sample_seconds=sampled["fight_groups"]["seconds"],
                           fight_update_seconds=update["seconds"], fight_updates=self.learner.updates,
                           fight_prices=prices_digest(self.prices))
        if turn != PRETRAIN:
            self.step(iteration, "cleanup", self.cleanup)
        self.history.append(iteration, dict(metrics, updates=self.learner.updates),
                            policy_version=self.learner.policy_version, duration_seconds=time.monotonic() - started)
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
            # Forked now, the processes share the heap of a policy just loaded; forked after an
            # update, each copies page by page the trainer's heap it allocates in.
            self.pool = Samplers(self.engine, self.learner.model, self.learner.vocabulary,
                                 engines=self.settings.workers, processes=self.settings.processes,
                                 bias_budget=bias_budget(self.learner.model.config))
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
