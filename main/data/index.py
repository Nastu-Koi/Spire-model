"""Versioned policy counts over immutable shards of runs: the waves of the training's rounds."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from main.env.control import CONTROL_VERSION, policy_macros
from main.env.protocol import ProtocolError, fingerprint
from main.env.seeds import seed_group


INDEX = "index.jsonl.gz"
CONTRACTS = "contracts.json"
HEADER = dict(kind="policy_index", control_version=CONTROL_VERSION)
# What the index says of a sampled run beyond its identity: its policy, its
# iteration, its group and how it ended, for the advantages and the reports.
ROLLOUT_FIELDS = ("policy_version", "policy_digest", "iteration", "victory", "group", "outcome", "distributions")
# Level 6 packs runs within a few percent of level 9 in a third of the time.
COMPRESSION = 6


def sample_source(run):
    """What the trainer weighs a run's samples as: the run's source (demonstrations are
    `independent`, sampled runs `rollout`)."""
    return run.get("source")


def row_source(row):
    """The source of an index row. An index written before sources were recorded
    holds demonstrations, or a sampled round, which carries its policy fields."""
    source = row.get("source")
    if source is None:
        return "rollout" if "victory" in row else "independent"
    return source


def read_index(directory):
    path = Path(directory) / INDEX
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        if json.loads(next(stream, "null")) != HEADER:
            raise ProtocolError(f"Missing or stale policy index in {Path(directory)}: play the round again")
        rows = [json.loads(line) for line in stream if line.strip()]
    older = defaultdict(dict)
    for row in rows:
        # Older imports omit source; their seed is already a split group. Old
        # sampled rounds are distinguished by the outcome fields (`row_source`).
        if "split_group" not in row:
            row["split_group"] = seed_group(dict(row, source=row_source(row)))
        if row.get("source") == "evaluation" and "outcome" not in row:
            older[row["shard"]][row["line"]] = row
    for shard, missing in older.items():
        with gzip.open(Path(directory) / shard, "rt", encoding="utf-8") as source:
            for i, line in enumerate(source):
                row = missing.pop(i, None)
                if row is None:
                    continue
                run = json.loads(line)
                if run["run_id"] != row["run_id"]:
                    raise ProtocolError(f"Evaluation index disagrees with {shard} at line {i}")
                row.update({k: run.get(k) for k in ROLLOUT_FIELDS})
                if run.get("sampling") == "argmax":
                    row["sampling"] = "argmax"
        if missing:
            raise ProtocolError(f"Missing evaluation records in {shard}")
    return rows


def member(run):
    """A run as one line of a shard, as a gzip member of its own: a shard is the
    members of its runs one after another, which reads as one stream."""
    text = json.dumps(run, ensure_ascii=False, allow_nan=False) + "\n"
    return gzip.compress(text.encode("utf-8"), COMPRESSION)


def index_row(run, shard=None, line=None, phases=None):
    """The index's row of a run. `phases` is the count of its policy macro-actions by
    phase, counted here from its frames unless the caller counted them already. The
    shard and line are left out when the caller does not know them yet."""
    if phases is None:
        phases = Counter(m["phase"] for m in policy_macros(run))
    source = sample_source(run)
    row = dict(run_id=run["run_id"], seed=run["seed"], character=run["character"],
               ascension=run.get("ascension"), phases=dict(phases),
               contract=fingerprint(run["contract"]), source=source, split_group=seed_group(run))
    greedy_teacher = run.get("behavior") == "source" and run.get("sampling") == "argmax"
    if source in {"rollout", "evaluation"} or greedy_teacher:
        row.update({name: run.get(name) for name in ROLLOUT_FIELDS})
    if run.get("sampling") == "argmax":
        row["sampling"] = "argmax"
    if shard is not None:
        row.update(shard=shard, line=line)
    return row


class ShardWriter:
    """Accepted runs as gzip shards of bounded size, with one index row per run."""

    def __init__(self, directory, shard_samples, *, flush=False, resume=False):
        """With `flush`, every row reaches the index file as it is written: a round
        that is killed keeps the index of what it finished. An import of a million
        runs is better off buffering. With `resume`, a directory that holds an index
        already is gone on with: its rows stand, new runs go to new shards after its
        last (`rows` are the rows found; the caller recovers their contracts)."""
        if type(shard_samples) is not int or shard_samples < 1:
            raise ValueError("Shard size must be a positive number of samples")
        self.directory, self.limit = Path(directory), shard_samples
        self.rows, self.shards, self.contracts = [], [], {}
        self.flush = flush
        path = self.directory / INDEX
        append = resume and path.is_file()
        if append:
            self.rows = read_index(self.directory)
            self.shards = sorted({row["shard"] for row in self.rows if row.get("shard")})
            contracts_path = self.directory / CONTRACTS
            if contracts_path.is_file():
                self.contracts.update(json.loads(contracts_path.read_text(encoding="utf-8")))
            (self.directory / "accepted").mkdir(exist_ok=True)
        else:
            (self.directory / "accepted").mkdir()
        mode = "ab" if append else "xb"
        self.index = path.open(mode) if flush else gzip.open(path, mode)
        if not append:
            self._index_row(HEADER)
        self.stream, self.filled = None, 0
        self.line = 0

    def _index_row(self, row):
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        if self.flush:
            self.index.write(gzip.compress(line))
            self.index.flush()
        else:
            self.index.write(line)

    def write(self, member, row, samples, contract):
        """A run: its gzip member (or None for obs-cache-only waves), its index row
        without shard and line, how many samples (decision steps) it holds, and the
        engine contract it names."""
        if member is None:
            is_new = row["contract"] not in self.contracts
            self.contracts[row["contract"]] = contract
            if is_new:
                stage = self.directory / (CONTRACTS + ".tmp")
                stage.write_text(json.dumps(self.contracts, ensure_ascii=False), encoding="utf-8")
                stage.replace(self.directory / CONTRACTS)
            self._index_row(dict(row, shard=None, line=None))
            return
        if self.stream is None or self.filled >= self.limit:
            self.close_shard()
            number = len(self.shards)
            # A shard a cut-off writer opened and never indexed is left where it is.
            while (self.directory / f"accepted/{number:05}.jsonl.gz").exists():
                number += 1
            self.shards.append(f"accepted/{number:05}.jsonl.gz")
            self.stream = (self.directory / self.shards[-1]).open("xb")
        self.stream.write(member)
        self.filled += samples
        self.contracts[row["contract"]] = contract
        if self.flush:
            self.stream.flush()
        self._index_row(dict(row, shard=self.shards[-1], line=self.line))
        self.line += 1

    def close_shard(self):
        if self.stream is not None:
            self.stream.close()
        self.stream, self.filled = None, 0
        self.line = 0

    def close(self):
        self.close_shard()
        if not self.index.closed:
            self.index.close()
