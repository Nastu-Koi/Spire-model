"""Audited complete-run data. Never invent candidates from a teacher's label."""

import gzip
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import orjson

from main.env.protocol import CHARACTERS, SCHEMA, ProtocolError, segment_key, validate_frame
from main.env.rewards import DENSE_REWARD_VERSION, TWO_CHAIN_REWARD_VERSIONS, require_reward_version
from main.env.control import CONTROL_VERSION, controller_for, is_policy_frame, policy_macros
from main.data.index import INDEX, read_index, row_source, sample_source


SOURCES = {"demonstration", "recorder_bc", "independent", "rollout", "evaluation"}


def _finite(macro, version):
    """What a sampled run records of each macro-action: the log-probability it was
    played with and the reward paid after it."""
    for key in ("old_log_prob", "reward"):
        if not isinstance(macro.get(key), (float, int)) or not math.isfinite(macro[key]):
            raise ProtocolError(f"Missing or non-finite sampled {key}")
    if "sampled_value" in macro:
        value = macro["sampled_value"]
        if version in TWO_CHAIN_REWARD_VERSIONS:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ProtocolError("A sampled phase value must be finite")
            if macro.get("fight") is None:
                if version == DENSE_REWARD_VERSION and value < 0:
                    raise ProtocolError("A sampled outside progress value must be nonnegative")
                if version != DENSE_REWARD_VERSION and not -1 <= value <= 1:
                    raise ProtocolError("A sampled outside win value must be in [-1, 1]")
        elif macro.get("fight") is not None or type(value) not in (int, float) or not -1 <= value <= 1:
            raise ProtocolError("A sampled value must be an outside baseline in [-1, 1]")


def validate_run(run, *, on_policy=False):
    """Check a run as data. A sampled run (`source == "rollout"`) is held to the
    sampled checks whether or not `on_policy` asks for one: its versions, its
    log-probabilities, and that controller steps are not among its samples. The
    macro-actions it played inside fights keep counts instead of frames."""
    recorder_bc = run.get("source") == "recorder_bc"
    if recorder_bc and (
        on_policy
        or run.get("provenance", {}).get("bc_only") is not True
        or run.get("teacher_visibility") != "unverified"
    ):
        raise ProtocolError(
            "Recorder Bootstrap data is supervised-only with unverified teacher visibility"
        )
    independent = run.get("source") == "independent"
    if independent and (
        on_policy
        or run.get("provenance", {}).get("bc_only") is not True
        or run.get("teacher_visibility") not in {"recorded_public", "privileged"}
    ):
        raise ProtocolError(
            "Independent samples are supervised-only with a declared teacher visibility"
        )
    ascension = run.get("ascension")
    if (
        run.get("schema") != SCHEMA
        or type(ascension) is not int
        or not 0 <= ascension <= 10
    ):
        raise ProtocolError("Unsupported trajectory schema or ascension")
    if recorder_bc:
        if run.get("status") != "partial" or run.get("victory") is not None:
            raise ProtocolError(
                "Recorder Bootstrap decisions must not claim a complete outcome"
            )
    elif independent:
        if run.get("status") != "partial" or run.get("victory") is not None:
            raise ProtocolError(
                "Independent samples must not claim a complete outcome"
            )
    elif run.get("status") != "complete" or (
        type(run.get("victory")) is not bool
        # A segment of a run that stopped at an act (`main/play/groups.py`) has no outcome yet.
        and not (run.get("victory") is None and "segment" in run and (
            run.get("outcome") == "reached" or run["segment"].get("until_fight_end") and
            run.get("reward_version") in TWO_CHAIN_REWARD_VERSIONS and run.get("outcome") in ("practice_win", "practice_loss")))
    ):
        raise ProtocolError("Incomplete, erroneous or unresolved run")
    if run.get("character") not in CHARACTERS or not run.get("run_id"):
        raise ProtocolError("Missing character/run identity")
    if run.get("source") not in SOURCES:
        raise ProtocolError("Unknown trajectory source")
    sampled = run.get("source") == "rollout"
    if (on_policy and not sampled) or (sampled and run.get("sampling") != "full_distribution"):
        raise ProtocolError(
            "A sampled run is an autonomous full-distribution rollout"
        )
    if (
        not on_policy
        and run.get("source") == "demonstration"
        and run.get("teacher_visibility") != "public"
    ):
        raise ProtocolError("Teacher visibility has not been verified")
    seen = set()
    for macro in run.get("macros", []):
        if "steps" not in macro:
            # A fight of a sampled run: taught by the solver from its entry save, it
            # keeps how many decisions it held and how likely its play was, no frames.
            if not sampled or macro.get("fight") is None:
                raise ProtocolError("Only the fights of a sampled run keep no frames")
            branches, decisions = macro.get("branches"), macro.get("decisions")
            if type(branches) is not int or type(decisions) is not int or not 1 <= branches <= decisions:
                raise ProtocolError("A macro-action without frames needs its decision counts")
            _finite(macro, run.get("reward_version"))
            continue
        steps = macro["steps"]
        if not steps:
            raise ProtocolError("Empty macro")
        segment = segment_key(steps[0]["frame"])
        branches = 0
        for step in steps:
            frame = step["frame"]
            validate_frame(frame)
            phase = frame["public"]["phase"]
            if sampled and controller_for(phase, frame["legal"]["candidates"]) is not None:
                raise ProtocolError(
                    "Controller actions are environment steps, not policy samples"
                )
            if phase != macro["phase"]:
                raise ProtocolError("Macro phase disagrees with its decision frames")
            if frame["contract"].get("fixed_ascension") != ascension:
                raise ProtocolError("Frame ascension disagrees with run")
            if frame["contract"] != run["contract"]:
                raise ProtocolError("Mixed engine contracts")
            if segment_key(frame) != segment:
                raise ProtocolError("Macro crosses a reveal/reset boundary")
            decision = frame["routing"]["decision_id"]
            if decision in seen:
                raise ProtocolError("Repeated decision in a run")
            seen.add(decision)
            candidates = frame["legal"]["candidates"]
            if step["candidate_ref"] not in {c["candidate_ref"] for c in candidates}:
                raise ProtocolError("Label is not in the full legal candidate set")
            forced = len(candidates) == 1
            if step.get("forced") != forced:
                raise ProtocolError("Forced-step classification disagrees with engine")
            branches += not forced
        if not branches:
            raise ProtocolError("Forced-only macro must not be a training sample")
        if sampled:
            _finite(macro, run.get("reward_version"))
    if sampled:
        from main.env.public_history import require_history_version

        require_history_version(run.get("contract", {}).get("public_history_version"))
        if run.get("control_version") != CONTROL_VERSION:
            raise ProtocolError("Sampled runs require the current policy control version; collect new rollouts")
        version = run.get("reward_version")
        require_reward_version(version)
        if run.get("ledger", {}).get("version") != version:
            raise ProtocolError("Reward version mismatch between the trajectory and its ledger")
    return run


def macro_count(runs):
    """The policy macro-actions of runs in memory."""
    return sum(1 for run in runs for _ in policy_macros(run))


def group_weights(source_counts):
    """The weight of one macro-action of each (character, phase, source), from the
    macro-actions of each: every (character, phase) group weighs 1/G, and its
    macro-actions share that equally whatever their source."""
    groups = Counter()
    for (character, phase, _), n in source_counts.items():
        groups[character, phase] += n
    groups = {group: n for group, n in groups.items() if n}
    return {key: 1 / (len(groups) * groups[key[:2]]) for key, n in source_counts.items() if n}


def source_counts_of(runs):
    """Policy macro-actions per (character, phase, source) of runs in memory."""
    return Counter((r["character"], m["phase"], sample_source(r)) for r in runs for m in policy_macros(r))


class RunShards:
    """Imported runs kept as gzip shards and read a few shards at a time.

    The index holds one small row per run (identity, seed, character, macro counts
    by phase, source, shard), so splits and sample weights need no pass over the
    data. `directory` is one data directory or a list of them, read as one data
    set: the waves of the training's rounds. A row of a directory after the first remembers which it is
    (`root`); a shard is named by (root, file). The first directory's rows are kept
    as they are read, so the large one goes first: every feeder holds the index.
    """

    def __init__(self, directory, rows=None):
        if isinstance(directory, (str, os.PathLike)):
            directory = [directory]
        self.directories = [Path(d) for d in directory]
        if not self.directories:
            raise ValueError("A data set is at least one directory")
        if rows is None:
            rows = [dict(row, root=root) if root else row
                    for root, path in enumerate(self.directories) for row in read_index(path)]
        self.rows = [row for row in rows if row["phases"]]

    @property
    def directory(self):
        """The directory of a data set that is one directory."""
        if len(self.directories) != 1:
            raise ValueError("The data set spans several directories")
        return self.directories[0]

    @staticmethod
    def is_at(path):
        return (Path(path) / INDEX).is_file()

    def __len__(self):
        return len(self.rows)

    @property
    def counts(self):
        """Macros per (character, phase): the groups the sample weights are normalized by."""
        counts = Counter()
        for row in self.rows:
            for phase, macros in row["phases"].items():
                counts[row["character"], phase] += macros
        return counts

    @property
    def source_counts(self):
        """Macros per (character, phase, source): what the shares within a group are
        computed from."""
        counts = Counter()
        for row in self.rows:
            source = row_source(row)
            for phase, macros in row["phases"].items():
                counts[row["character"], phase, source] += macros
        return counts

    @property
    def weights(self):
        """The weight of a macro-action of every (character, phase, source) of this data."""
        return group_weights(self.source_counts)

    @property
    def macros(self):
        return sum(self.counts.values())

    @property
    def seeds(self):
        return {str(row["seed"]) for row in self.rows}

    @property
    def identities(self):
        return {row["run_id"] for row in self.rows}

    def metadata(self):
        from main.env.protocol import fingerprint

        known = {}
        for directory in self.directories:
            known.update(json.loads((directory / "summary.json").read_text())["contracts"])
        return {
            "training_engine_contracts": [known[key] for key in sorted({r["contract"] for r in self.rows})],
            "training_seeds": sorted(self.seeds),
            "training_seed_pool_hash": fingerprint(sorted((r["character"], str(r["seed"])) for r in self.rows)),
        }

    @staticmethod
    def _key(name):
        """A shard's key, (root, file); a bare file name is one of the first directory."""
        return (0, name) if isinstance(name, str) else tuple(name)

    def window_names(self, shards=8, shuffle=False):
        """The shards of every window, `shards` to a window, each as (root, file)."""
        names = sorted({(row.get("root", 0), row["shard"]) for row in self.rows})
        if shuffle:
            random.shuffle(names)
        return [names[start : start + shards] for start in range(0, len(names), shards)]

    def read(self, names, *, run_ids=None):
        """The validated runs of these shards that belong to this part of the data.
        Lines of other runs are skipped unparsed: a held-out part is a tenth of a shard."""
        return list(self.runs(names, run_ids=run_ids))

    def runs(self, names, *, run_ids=None):
        """`read` a run at a time: a reader that keeps only what it takes of each run
        holds one decoded run, not a shard of them."""
        names = [self._key(name) for name in names]
        # The files asked for of each directory: most of a million rows match none.
        selected = defaultdict(set)
        for root, name in names:
            selected[root].add(name)
        wanted = defaultdict(dict)
        for row in self.rows:
            root = row.get("root", 0)
            if row["shard"] in selected[root] and (run_ids is None or row["run_id"] in run_ids):
                wanted[root, row["shard"]][row["line"]] = row
        for key in names:
            found = 0
            root, name = key
            with gzip.open(self.directories[root] / name, "rb") as stream:
                for number, line in enumerate(stream):
                    if number in wanted[key]:
                        # A run is megabytes of frames: the loader's feeders decode every one.
                        run = orjson.loads(line)
                        row = wanted[key][number]
                        if run["run_id"] != row["run_id"]:
                            raise ProtocolError("Shard does not hold its runs in the order of the index")
                        validate_run(run)
                        if Counter(m["phase"] for m in policy_macros(run)) != row["phases"]:
                            raise ProtocolError("Policy index counts disagree with the shard: the round is damaged; play it again")
                        if sample_source(run) != row_source(row):
                            raise ProtocolError("Policy index source disagrees with the shard: the round is damaged; play it again")
                        found += 1
                        yield run
            if found != len(wanted[key]):
                raise ProtocolError("Shard is missing indexed runs: the round is damaged; play it again")

    def windows(self, shards=8, shuffle=False):
        """Lists of validated runs, each from `shards` shard files."""
        for names in self.window_names(shards, shuffle):
            yield self.read(names)


def extent(runs):
    """How much data `runs` is: its sample groups, policy macro-actions and seeds."""
    if isinstance(runs, RunShards):
        return {"groups": len(runs), "macros": runs.macros, "seeds": len(runs.seeds)}
    return {"groups": len(runs), "macros": macro_count(runs), "seeds": len({str(run["seed"]) for run in runs})}


@dataclass
class Sample:
    """A macro-action to learn from, with what the weighted NLL trainer and its reports
    need of it. `source` is the run's source (`sample_source`), kept for reports.
    `index` is its place among its run's macro-actions: with `run_id` it names the
    sample, which is how a sampled decision finds its advantage (`main/learn/grpo.py`).
    `macro` is None once a feeder has packed it: the fields after it travel on alone.
    `old_log_prob` is the log-probability a sampled macro-action was drawn with and
    `temperature` the temperature it was drawn at, which it records. `advantage` is
    what an update puts there (`main/learn/grpo.py`)."""

    macro: dict | None
    character: str
    run_id: str
    weight: float
    phase: str
    branches: int  # decisions of the macro-action that had a choice
    ascension: int | None
    source: str | None = None
    index: int | None = None
    old_log_prob: float | None = None
    temperature: float | None = None
    advantage: float | None = None
    fight: bool = False
    value_target: float | None = None
    aux_target: tuple[float, float] | None = None
    _lengths: tuple[tuple[int, int], ...] | None = field(
        default=None, repr=False, compare=False
    )


def _sample(run, macro, weight, source, index):
    branches = (len(macro["replay_steps"]) if "replay_steps" in macro else
                sum(is_policy_frame(step["frame"]) for step in macro["steps"]))
    return Sample(macro, run["character"], run["run_id"], weight, macro["phase"], branches,
                  run.get("ascension"), source, index, macro.get("old_log_prob"), macro.get("temperature"),
                  fight=macro.get("fight") is not None)


def cached_samples(run, weights):
    source = sample_source(run)
    return [_sample(run, macro, weights[run["character"], macro["phase"], source], source, index)
            for index, macro in enumerate(run["macros"]) if macro["replay_steps"]]


def samples(runs, *, weights=None, validated=False):
    """Weighted samples of the policy macro-actions of `runs`: every (character, phase)
    group weighs the same, shared equally within (`group_weights`).

    `weights` is the weight of a macro-action of every (character, phase, source) of
    the whole data set (`RunShards.weights`), when `runs` is only a window of it; the
    weights follow the whole set, not the window. `validated` is for runs just
    read by RunShards, which already checks every trajectory.
    """
    if weights is None:
        weights = group_weights(source_counts_of(runs))
    result = []
    for run in runs:
        if not validated:
            validate_run(run)
        source = sample_source(run)
        place = {id(macro): index for index, macro in enumerate(run["macros"])}
        for macro in policy_macros(run):
            result.append(_sample(run, macro, weights[run["character"], macro["phase"], source], source,
                                  place[id(macro)]))
    return result


def bucket_size(length, buckets):
    return next((b for b in buckets if b >= length), length)


def sample_lengths(item, observe=None):
    """(tokens, action slots) of every branching decision of a sample."""
    if "replay_steps" in item.macro:
        return tuple((obs.capacity_tokens, len(obs.slot_refs)) for obs, *_ in item.macro["replay_steps"])
    if observe is None:
        from main.encoding.representation import observation as observe

    lengths = []
    for step in item.macro["steps"]:
        if is_policy_frame(step["frame"]):
            obs = observe(step["frame"])
            lengths.append((obs.capacity_tokens, len(obs.slot_refs)))
    return tuple(lengths)


def sample_pad_size(item, config):
    """Return the token bucket for a sample, caching only input dimensions."""
    if item._lengths is None:
        item._lengths = sample_lengths(item)
    result = 0
    for tokens, _actions in item._lengths:
        result = max(result, bucket_size(tokens, config.token_buckets))
    return result


def batch_pad_size(batch, config):
    return max((sample_pad_size(item, config) for item in batch), default=0)


def microbatches(logical, config):
    """Capacity changes computation order only, never statistical sample weights.

    A replay holds one row per branching decision, so a sample costs as many rows
    as it has of them. A sample is never split: one that exceeds the budgets on
    its own forms a batch of its own. Samples are taken shortest first, so that
    where a logical batch must be split the short ones are not padded to the long.
    """
    result, batch, max_n, rows = [], [], 0, 0
    for item in sorted(logical, key=lambda item: sample_pad_size(item, config)):
        n = sample_pad_size(item, config)
        candidate_n = max(max_n, n)
        count = rows + len(item._lengths)
        if batch and (
            len(batch) + 1 > config.microbatch_size
            or count * candidate_n > config.token_budget
            or count * candidate_n**2 > config.pair_budget
            or (n > max_n and len(batch) >= 64)
        ):
            result.append(batch)
            batch, max_n, rows = [], 0, 0
        batch.append(item)
        max_n = max(max_n, n)
        rows += len(item._lengths)
    if batch:
        result.append(batch)
    return result
