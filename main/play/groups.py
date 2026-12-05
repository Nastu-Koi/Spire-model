"""A round's waves on disk: the jobs of a wave of whole runs, its writer and its summaries.

A round (`iterate.sample_runs`) is one wave of whole runs, `run`, each job a run of a
(character, seed) played to its end (`start_jobs`), named `<character>:<seed>:run-0`. The wave
is written as a data directory of its own (`run/`): shards and an index of the finished runs,
every frame kept but the greedy fights', their digest (`main/play/digests.py`), a
`summary.json`; with fight entries, the records of the runs' fights and their entry saves
(`main/play/fights.py`). A run that did not finish is counted and set aside under
`quarantine/`. A fight round's fight groups (`main/play/fight_groups.py`) are a wave of their
own, written by `WaveWriter` as well, beside a link to the outside round they picked from.

The round's summary keeps the names a round has always had on disk (`FORMAT`, kind
`act_groups`), so that a run of rounds goes on with the rounds it finished.
"""

import ctypes
import errno
import gzip
import json
import os
import queue
import shutil
import tempfile
import threading
from collections import Counter, defaultdict
from pathlib import Path

from main.data.index import CONTRACTS, HEADER, INDEX, ShardWriter, index_row, member, read_index
from main.data.obs_cache import (
    CACHE_DIR,
    CACHE_INDEX,
    ENTRY_CACHE_DIR,
    ENTRY_CACHE_INDEX,
    ObsCacheWriter,
    merge_obs_cache,
)
from main.data.shards import RunShards
from main.env.protocol import CHARACTERS
from main.play import digests
from main.play.fights import FILE as FIGHT_FILE, SAVES, FightWriter

FORMAT = "act-groups-v2"


def until(cut):
    """Where a job stops, as `rollout.RolloutRunner.run` takes it."""
    return dict(until_act=None if cut is None else cut[1])


def start_jobs(seeds, n, wave, stop, ascensions=None):
    """The jobs of a wave: each seed of each character `n` times, to the first decision of
    the act `stop` names (("act", k); an act no run reaches plays to the end, and makes the
    job a segment with an outcome of its own, `RolloutRunner.run`). `ascensions` (character
    → seed → ascension) gives every job of a seed its seed's ascension; without it the jobs
    are at the runner's."""
    jobs = []
    for character in CHARACTERS:
        for seed in seeds.get(character, []):
            group = f"{character}:{seed}:{wave}"
            level = {} if ascensions is None else dict(ascension=ascensions[character][str(seed)])
            for number in range(n):
                jobs.append((character, dict(seed=str(seed), run_id=f"{group}-{number}", group=group,
                                             **until(stop), **level), None))
    return jobs


def read_save(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


class WaveWriter:
    """The files of one wave: the shards and index of its finished segments, their
    digest (`digests`), the quarantine of the rest, and the counts of its summary;
    with `fight_entries`, the records and entry saves of their fights (`fights`)."""

    def __init__(self, directory, shard_samples=2000, *, resume=False, fight_entries=False, async_io=True):
        """With `resume`, the segments a cut-off wave finished stand (`done` names
        them) and the rest are written after them."""
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shards = ShardWriter(self.directory, shard_samples, flush=True, resume=resume)
        # Roll back an interrupted append before either auxiliary stream is read.
        self.pending = self.directory / ".pending-auxiliary.json"
        if resume and self.pending.exists():
            pending = json.loads(self.pending.read_text())
            if not self.shards.rows or self.shards.rows[-1]["run_id"] != pending["run_id"]:
                for name in (digests.FILE, digests.GAE_FILE, FIGHT_FILE, CACHE_INDEX, ENTRY_CACHE_INDEX):
                    if name in pending["offsets"] and (self.directory / name).exists():
                        with (self.directory / name).open("r+b") as stream:
                            stream.truncate(pending["offsets"][name])
            self.pending.unlink()
        self.digests = (self.directory / digests.FILE).open("ab" if resume else "wb")
        self.gae_scalars = (self.directory / digests.GAE_FILE).open("ab" if resume else "wb")
        self.obs_cache = ObsCacheWriter(self.directory, resume=resume)
        self.entry_cache = ObsCacheWriter(self.directory, resume=resume, subdir=ENTRY_CACHE_DIR, lazy=True)
        self.outcomes, self.failed, self.phases = Counter(), Counter(), Counter()
        self.groups = set()
        # Each ascension's finished segments and their outcomes.
        self.ascensions = defaultdict(Counter)
        self.written = self.stored_steps = 0
        # The segments whose decisions kept the distributions they were drawn from.
        self.recorded = 0
        self.done = {row["run_id"] for row in self.shards.rows}
        self.resumed = len(self.shards.rows)
        for row in self.shards.rows:
            self.outcomes[row["outcome"]] += 1
            self.phases.update(row["phases"])
            self.groups.add(row["group"])
            self.ascensions[row.get("ascension")][row["outcome"]] += 1
            self.written += 1
            self.recorded += bool(row.get("distributions"))
        # The contracts of the rows found, from one of their runs each.
        for row in self.shards.rows:
            if row["contract"] not in self.shards.contracts and row.get("shard") is not None:
                run = RunShards(self.directory, [row]).read([row["shard"]])[0]
                self.shards.contracts[row["contract"]] = run["contract"]
        self.fights = FightWriter(self.directory, self.done if resume else None) if fight_entries else None
        self._queue = queue.Queue() if async_io else None
        self._io_error = None
        self._io_thread = None
        if async_io:
            self._io_thread = threading.Thread(target=self._io_loop, name="wave-writer", daemon=True)
            self._io_thread.start()

    def _raise_if_failed(self):
        if self._io_error is not None:
            error = self._io_error
            self._io_error = None
            raise error

    def _write_task(self, task):
        kind = task[0]
        if kind == "quarantine":
            _, run_id, member = task
            directory = self.directory / "quarantine"
            directory.mkdir(exist_ok=True)
            (directory / (run_id.replace(":", "-") + ".json.gz")).write_bytes(member)
            return
        _, run_id, maps, member, row, stored_steps, contract, digest_bytes, gae_bytes, records, obs_cache, entry_cache = task
        if maps:
            directory = self.directory / "maps" / run_id.replace(":", "-")
            directory.mkdir(parents=True, exist_ok=True)
            for i, point in enumerate(maps):
                (directory / f"{i:03d}.json.gz").write_bytes(point)
        offsets = {}
        if digest_bytes is not None:
            offsets[digests.FILE] = self.digests.tell()
        if gae_bytes is not None:
            offsets[digests.GAE_FILE] = self.gae_scalars.tell()
        if self.fights is not None and records:
            offsets[FIGHT_FILE] = self.fights.stream.tell()
        if obs_cache is not None:
            offsets[CACHE_INDEX] = self.obs_cache.tell()
        if entry_cache is not None:
            offsets[ENTRY_CACHE_INDEX] = self.entry_cache.tell()
        if offsets:
            stage = self.pending.with_suffix(".tmp")
            stage.write_text(json.dumps(dict(run_id=run_id, offsets=offsets)))
            stage.replace(self.pending)
        if digest_bytes is not None:
            self.digests.write(digest_bytes)
            self.digests.flush()
        if gae_bytes is not None:
            self.gae_scalars.write(gae_bytes)
            self.gae_scalars.flush()
        if self.fights is not None and records is not None:
            self.fights.add(records)
        if obs_cache is not None:
            self.obs_cache.write(run_id, obs_cache)
        if entry_cache is not None:
            self.entry_cache.write(run_id, entry_cache)
        self.shards.write(member, row, stored_steps, contract)
        if offsets:
            self.pending.unlink()

    def _io_loop(self):
        while True:
            task = self._queue.get()
            if task is None:
                return
            if self._io_error is not None:
                continue
            try:
                self._write_task(task)
            except BaseException as error:
                self._io_error = error

    def add(self, run):
        """A segment as its sampling process handed it over (`sampling._handed`). Its
        fights' records are written once the segment is: a finished segment's only."""
        self._raise_if_failed()
        maps = run.pop("map_points", ())
        records = run.pop("fight_records", None)
        obs_cache = run.pop("obs_cache", None)
        entry_cache = run.pop("entry_cache", None)
        if run["status"] != "complete":
            task = ("quarantine", run["run_id"], run["member"])
            if self._queue is not None:
                self._queue.put(task)
            else:
                self._write_task(task)
            self.failed[run.get("error") or run["status"]] += 1
            return False
        row = index_row(run, phases=run["phases"])
        task = (
            "complete",
            run["run_id"],
            maps,
            run.get("member"),
            row,
            run["stored_steps"],
            run["contract"],
            run.get("digest"),
            run.get("gae_scalars"),
            records,
            obs_cache,
            entry_cache,
        )
        if self._queue is not None:
            self._queue.put(task)
        else:
            self._write_task(task)
        self.outcomes[run["outcome"]] += 1
        self.phases.update(run["phases"])
        self.groups.add(run["group"])
        self.ascensions[run.get("ascension")][run["outcome"]] += 1
        self.written += 1
        self.stored_steps += run["stored_steps"]
        self.recorded += bool(run.get("distributions"))
        return True

    def close_files(self):
        if self._io_thread is not None:
            self._queue.put(None)
            self._io_thread.join()
            self._io_thread = None
        try:
            self._raise_if_failed()
        finally:
            self.shards.close()
            self.digests.close()
            self.gae_scalars.close()
            self.obs_cache.close()
            self.entry_cache.close()
            if self.fights is not None:
                self.fights.close()

    def tally(self):
        """What a wave's summary counts of the segments it wrote."""
        return dict(written=self.written, resumed=self.resumed, groups=len(self.groups),
                    outcomes=dict(self.outcomes), failed=dict(self.failed), phases=dict(sorted(self.phases.items())),
                    distributions=self.recorded == self.written,
                    by_ascension={str(level): dict(written=sum(counts.values()), outcomes=dict(counts))
                                  for level, counts in sorted(self.ascensions.items(), key=lambda x: str(x[0]))},
                    stored_steps=self.stored_steps, shards=len(self.shards.shards), contracts=self.shards.contracts)

    def close(self, wave, stop, jobs, seconds, collector=None):
        """`stop` is where the wave's jobs stop (`start_jobs`); `collector` the collecting
        process's account of the wave (`Samplers.timing`), if any."""
        self.close_files()
        summary = dict(kind="act_groups_wave", format=FORMAT, wave=wave,
                       until_act=None if stop is None else stop[1],
                       until=None if stop is None else list(stop), segments=len(jobs),
                       **self.tally(), seconds=round(seconds, 1), collector=collector)
        if self.fights is not None:
            summary["fights"] = self.fights.summary()
        write_summary(self.directory, summary)
        return summary


def merge_rank_waves(directory, rank_dirs):
    """Publish the entire merged wave in one Linux rename exchange."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sources = [Path(path) for path in rank_dirs if Path(path).is_dir()]
    streams = {INDEX, digests.FILE, digests.GAE_FILE, FIGHT_FILE}
    with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".merge-") as tmp:
        stage = Path(tmp) / "wave"
        stage.mkdir()
        for old in directory.iterdir():
            if old in sources:
                continue
            dest = stage / old.name
            if old.name in (CACHE_DIR, ENTRY_CACHE_DIR) and old.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                for item in old.iterdir():
                    if item.name == "index.jsonl":
                        shutil.copyfile(item, dest / item.name)
                    elif item.is_file():
                        os.link(item, dest / item.name)
            elif old.is_dir():
                shutil.copytree(old, dest, copy_function=os.link)
            elif old.name in streams:
                shutil.copyfile(old, dest)
            else:
                os.link(old, dest)

        accepted = stage / "accepted"
        accepted.mkdir(exist_ok=True)
        number = 0
        if not (stage / INDEX).exists():
            (stage / INDEX).write_bytes(member(HEADER))
        merged_contracts = {}
        if (stage / CONTRACTS).is_file():
            merged_contracts.update(json.loads((stage / CONTRACTS).read_text(encoding="utf-8")))
        with (stage / INDEX).open("ab") as index:
            for source in sources:
                src_contracts = source / CONTRACTS
                if src_contracts.is_file():
                    merged_contracts.update(json.loads(src_contracts.read_text(encoding="utf-8")))
                shard_map = {}
                for shard in sorted((source / "accepted").glob("*.jsonl.gz")):
                    while (accepted / f"{number:05d}.jsonl.gz").exists():
                        number += 1
                    dest = accepted / f"{number:05d}.jsonl.gz"
                    os.link(shard, dest)
                    shard_map[str(shard.relative_to(source))] = str(dest.relative_to(stage))
                    number += 1
                if (source / INDEX).is_file():
                    for row in read_index(source):
                        mapped_shard = shard_map[row["shard"]] if row.get("shard") is not None else None
                        index.write(member(dict(row, shard=mapped_shard)))
                for name in (digests.FILE, digests.GAE_FILE, FIGHT_FILE):
                    path = source / name
                    if not path.is_file() or not path.stat().st_size:
                        continue
                    with path.open("rb") as src, (stage / name).open("ab") as dst:
                        if name == FIGHT_FILE:
                            # FightWriter embeds the writer directory in save/frame/entry-cache paths.
                            prefix = json.dumps(str(source / SAVES) + "/")[:-1].encode()
                            replacement = json.dumps(str(directory / SAVES) + "/")[:-1].encode()
                            ec_prefix = json.dumps(str(source / ENTRY_CACHE_DIR)).encode()
                            ec_replacement = json.dumps(str(directory / ENTRY_CACHE_DIR)).encode()
                            for line in src:
                                dst.write(line.replace(prefix, replacement).replace(ec_prefix, ec_replacement))
                        else:
                            shutil.copyfileobj(src, dst)
                for name in (SAVES, "maps", "quarantine"):
                    for path in (source / name).rglob("*"):
                        dest = stage / path.relative_to(source)
                        if path.is_dir():
                            dest.mkdir(parents=True, exist_ok=True)
                        else:
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.unlink(missing_ok=True)
                            os.link(path, dest)
        if merged_contracts:
            (stage / CONTRACTS).write_text(json.dumps(merged_contracts, ensure_ascii=False), encoding="utf-8")
        merge_obs_cache(stage, sources)
        merge_obs_cache(stage, sources, subdir=ENTRY_CACHE_DIR)
        # Both trees stay intact up to publication. The temporary directory then
        # owns the previous tree, including its completed .rank-* directories.
        libc = ctypes.CDLL(None, use_errno=True)
        rename = libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        if rename(-100, os.fsencode(stage), -100, os.fsencode(directory), 2):
            error = ctypes.get_errno()
            if error in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
                backup = Path(tmp) / "previous"
                os.replace(directory, backup)
                os.replace(stage, directory)
            else:
                raise OSError(error, os.strerror(error), directory)
    for source in sources:
        if source.parent != directory:
            shutil.rmtree(source)


def write_summary(directory, summary):
    path = Path(directory) / "summary.json"
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=1) + "\n", encoding="utf-8")
    stage.replace(path)


def wave_summary(directory):
    """The summary of a finished wave, or None."""
    path = Path(directory) / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    return summary if summary.get("kind") == "act_groups_wave" and summary.get("format") == FORMAT else None


def set_aside(directory):
    """Move a wave's directory under the round's `interrupted/`, out of the way of a
    second attempt."""
    directory = Path(directory)
    aside = directory.parent / "interrupted"
    aside.mkdir(exist_ok=True)
    number = 0
    while (aside / f"{directory.name}.{number}").exists():
        number += 1
    shutil.move(str(directory), str(aside / f"{directory.name}.{number}"))


def groups_summary(directory):
    """The summary of a finished round, or None."""
    path = Path(directory) / "summary.json"
    if not path.is_file():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    return summary if summary.get("kind") == "act_groups" and summary.get("format") == FORMAT else None


def group_rounds(directory):
    """The finished rounds under `directory` (`round-N/`), oldest iteration first."""
    found = []
    for path in Path(directory).glob("round-*"):
        summary = groups_summary(path) if path.is_dir() else None
        if summary and type(summary.get("iteration")) is int:
            found.append((summary["iteration"], path.name, path))
    return [path for _, _, path in sorted(found)]
