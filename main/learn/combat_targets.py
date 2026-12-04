"""Decision targets for the A10 privileged outside and combat critics."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import math
import os
import queue

import torch

from main.encoding.batch import collate
from main.env.engine import AlphaEngine
from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION, TWO_CHAIN_REWARD_VERSIONS, terminal_rewards
from main.env.value_boundaries import VALUE_TARGET_VERSION, entry_map, map_frame, value_target_version
from main.learn.loader import process_pool
from main.network.policy import observer
from main.play.rollout import precision_context


# The frames of one valuation are cut into chunks as if for this many workers (at most
# VALUE_MAP_BATCH each): the chunks are the forward passes, so their cut stays fixed
# whatever the number of processes that collate them.
VALUE_MAP_WORKERS = min(8, os.cpu_count() or 1)
VALUE_MAP_BATCH = 256
# Processes that collate the chunks, and engines that read the map saves: a map read
# waits mostly on its engine, so twice as many engines read in about half the time.
VALUE_COLLATE_WORKERS = min(16, os.cpu_count() or 1)
VALUE_READ_ENGINES = min(16, os.cpu_count() or 1)


def _collate_map_chunk(args):
    frames, vocabulary = args
    observe = observer(vocabulary)
    return collate([observe(f) for f in frames], vocabulary)


class FightTargets:
    """Combat boundary values from privileged map reads. `workers` engines read the map
    saves; they are started on the first read, or ahead of it by `start`."""

    def __init__(self, model, vocabulary, stack, *, engine_factory=None, workers=VALUE_READ_ENGINES):
        if model.config.reward_version not in TWO_CHAIN_REWARD_VERSIONS:
            raise ValueError("Combat resource differences require a compatible privileged outside critic")
        if type(workers) is not int or workers < 1:
            raise ValueError("Valuation workers must be a positive integer")
        self.model, self.vocabulary, self.stack = model, vocabulary, stack
        self.reward_version = model.config.reward_version
        self._read_error = None
        self.engine_factory = engine_factory or (lambda: AlphaEngine(privileged=True))
        self.workers = workers
        self.engines = []
        self._starting = None

    @property
    def engine(self):
        return self.engines[0] if self.engines else None

    def start(self):
        """Start the reading engines in the background, so that they are up by the first
        read (`gae._price` starts them before it decodes the waves)."""
        self._check_reader()
        if self._starting is not None or len(self.engines) >= self.workers:
            return
        starter = ThreadPoolExecutor(max_workers=1)
        self._starting = starter.submit(self._start_hosts, self.workers - len(self.engines))
        starter.shutdown(wait=False)
        # Unwound before the engines were taken: they end with the rest.
        self.stack.callback(self._abandon)

    def _start_hosts(self, missing):
        # Each worker enters its own context. On a partial startup failure,
        # join every worker before unwinding the successfully started hosts.
        with ExitStack() as starting:
            owners = [starting.enter_context(ExitStack()) for _ in range(missing)]
            with ThreadPoolExecutor(max_workers=missing) as pool:
                hosts = list(pool.map(lambda owner: owner.enter_context(self.engine_factory()), owners))
            return starting.pop_all(), hosts

    def _abandon(self):
        starting, self._starting = self._starting, None
        if starting is not None:
            try:
                owner, _ = starting.result()
            except BaseException:
                return
            owner.close()

    def _ensure_engines(self, count):
        starting, self._starting = self._starting, None
        if starting is not None:
            owner, hosts = starting.result()
            self.stack.enter_context(owner)
            self.engines.extend(hosts)
        missing = count - len(self.engines)
        if missing == 1:
            self.engines.append(self.stack.enter_context(self.engine_factory()))
        elif missing > 1:
            owner, hosts = self._start_hosts(missing)
            self.stack.enter_context(owner)
            self.engines.extend(hosts)
        return self.engines[:count]

    @torch.inference_mode()
    def map_values(self, frames):
        if not frames:
            return []
        if any(f.get("public", {}).get("phase") != "map" or not f.get("privileged") for f in frames):
            raise ValueError("Outside valuation requires privileged map frames")
        precision = "bf16" if self.model.device.type == "cuda" else "fp32"
        workers = min(VALUE_MAP_WORKERS, os.cpu_count() or 1)
        chunk_size = min(VALUE_MAP_BATCH, max(32, math.ceil(len(frames) / max(1, workers))))
        chunks = [(frames[i : i + chunk_size], self.vocabulary) for i in range(0, len(frames), chunk_size)]
        with ExitStack() as collating:
            if workers > 1 and len(chunks) > 1 and len(frames) > 32:
                pool = collating.enter_context(process_pool(min(VALUE_COLLATE_WORKERS, len(chunks))))
                # In order, each as soon as it is collated: the forward passes of the first
                # chunks run while the later ones are still being collated.
                packed = pool.map(_collate_map_chunk, chunks)
            else:
                packed = map(_collate_map_chunk, chunks)
            values = []
            for batch in packed:
                values.extend(self._chunk_values(batch, precision))
        return values

    def _chunk_values(self, batch, precision):
        if batch.in_combat.any():
            raise ValueError("Map valuation requires the outside head")
        batch = batch.to(self.model.device)
        with precision_context(self.model, precision):
            hidden = self.model.hidden(batch)
            states = hidden[:, 0]
        need_pub = getattr(self.model.config, "critic_version", 1) >= 2
        pub = hidden if need_pub else None
        pub_valid = self.model._public_valid(hidden, batch.lengths) if need_pub else None
        part = self.model.value_from_state(
            states.float(), batch.in_combat, private=None, public=pub, public_valid=pub_valid, any_combat=False
        ).tolist()
        low, high = (0., math.inf) if self.reward_version == DENSE_REWARD_VERSION else (-1., 1.)
        if not all(math.isfinite(value) and low <= value <= high for value in part):
            raise ValueError(f"Outside values must be finite and within the {self.reward_version} scale")
        return part

    def _check_reader(self):
        if self._read_error is not None:
            raise RuntimeError("Map reading engine failed during a previous read") from self._read_error

    @contextmanager
    def _reader(self):
        """Submit each part's map saves to the available engines, growing the pool on demand."""
        free = queue.Queue()
        available = 0

        def fetch(save):
            eng = free.get()
            try:
                self._check_reader()
                return map_frame(eng, save)
            except Exception as error:
                if self._read_error is None:
                    self._read_error = error
                raise
            finally:
                free.put(eng)

        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            def submit(saves, total_saves):
                nonlocal available
                self._ensure_engines(min(self.workers, total_saves))
                for engine in self.engines[available:]:
                    free.put(engine)
                available = len(self.engines)
                return [executor.submit(fetch, save) for save in saves]

            yield submit

    @torch.inference_mode()
    def score_many(self, records):
        return self.score_parts([records])

    @torch.inference_mode()
    def score_parts(self, parts):
        """`score_many` of the records of `parts`, one after another: the map saves of a part
        are read while the later parts are still coming (`gae._price` gives the waves' shards
        as they are decoded)."""
        results, jobs, reads = [], [], []
        with self._reader() as submit:
            for part in parts:
                saves = []
                for record in part:
                    index = len(results)
                    results.append(0.)
                    before, after = entry_map(record), record["context"]
                    if not record["died"] and not record["final"] and before == after:
                        continue
                    endpoints = (before,) if record["died"] or record["final"] else (before, after)
                    jobs.append((index, record, len(reads) + len(saves), len(endpoints)))
                    saves.extend(endpoints)
                if saves:
                    reads.extend(submit(saves, len(reads) + len(saves)))
            frames = [future.result() for future in reads]
        if not jobs:
            return results
        for _, _, offset, span in jobs:
            if span == 2 and frames[offset]["privileged"] != frames[offset + 1]["privileged"]:
                raise ValueError("Combat boundary valuations have different privileged backgrounds")
        values = self.map_values(frames)
        win, death = terminal_rewards(self.reward_version)
        for index, record, offset, span in jobs:
            endpoint = death if record["died"] else (win if record["final"] else values[offset + 1])
            delta = endpoint - values[offset]
            if not math.isfinite(delta):
                raise ValueError("Non-finite combat boundary valuation")
            results[index] = delta
        return results

    @torch.inference_mode()
    def score(self, record):
        return self.score_many([record])[0]


def warmup_targets(shards, model, vocabulary, *, combat):
    targets, groups = {}, {}
    reward_version = model.config.reward_version
    expected_target_version = value_target_version(reward_version)
    training = model.training
    model.eval()
    try:
        with ExitStack() as stack:
            scorer = FightTargets(model, vocabulary, stack) if combat else None
            for window in shards.windows(shards=1):
                pending_records = []
                pending_keys = []
                for run in window:
                    if (run.get("value_target_version") != expected_target_version or
                            run["reward_version"] != reward_version or run.get("victory") is None):
                        raise ValueError("Warmup requires complete native runs with matching combat boundaries")
                    if not combat:
                        if reward_version == DENSE_REWARD_VERSION:
                            remaining = 0.0
                            for i in range(len(run["macros"]) - 1, -1, -1):
                                macro = run["macros"][i]
                                remaining += float(macro["reward"])
                                if macro.get("fight") is None:
                                    targets[(run["run_id"], i)] = remaining
                        else:
                            outcome = 1. if run["victory"] else -1.
                            targets.update({(run["run_id"], i): outcome for i, macro in enumerate(run["macros"])
                                            if macro.get("fight") is None})
                        continue
                    slots = {}
                    for i, macro in enumerate(run["macros"]):
                        fight = macro.get("fight")
                        if fight is None:
                            continue
                        record = run["value_boundaries"][str(fight)]
                        if fight not in slots:
                            slots[fight] = len(pending_records)
                            pending_records.append(record)
                        key = (run["run_id"], i)
                        pending_keys.append((key, slots[fight]))
                        groups[key] = "final_boss" if record["final"] else "resource_difference"
                if pending_records:
                    scored = scorer.score_many(pending_records)
                    for key, slot in pending_keys:
                        targets[key] = scored[slot]
    finally:
        model.train(training)
    return targets, groups
