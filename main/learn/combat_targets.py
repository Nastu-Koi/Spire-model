"""Decision targets for the A10 privileged outside and combat critics."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack
import math
import os
import queue

import torch

from main.encoding.batch import collate
from main.env.engine import AlphaEngine
from main.env.rewards import DENSE_REWARD_VERSION, GAE_REWARD_VERSION, TWO_CHAIN_REWARD_VERSIONS, terminal_rewards
from main.env.value_boundaries import VALUE_TARGET_VERSION, entry_map, map_frame, value_target_version
from main.learn.loader import forkserver_context
from main.network.critic import pack_private
from main.network.policy import observer
from main.play.rollout import precision_context


VALUE_MAP_WORKERS = min(8, os.cpu_count() or 1)
VALUE_MAP_BATCH = 256


def _collate_map_chunk(args):
    frames, vocabulary = args
    observe = observer(vocabulary)
    return collate([observe(f) for f in frames], vocabulary), pack_private(frames)


class FightTargets:
    def __init__(self, model, vocabulary, stack, *, engine_factory=None, workers=VALUE_MAP_WORKERS):
        if model.config.reward_version not in TWO_CHAIN_REWARD_VERSIONS:
            raise ValueError("Combat resource differences require a compatible privileged outside critic")
        if type(workers) is not int or workers < 1:
            raise ValueError("Valuation workers must be a positive integer")
        self.model, self.vocabulary, self.stack = model, vocabulary, stack
        self.reward_version = model.config.reward_version
        self.observe = observer(vocabulary)
        self.engine_factory = engine_factory or (lambda: AlphaEngine(privileged=True))
        self.workers = workers
        self.engines = []

    @property
    def engine(self):
        return self.engines[0] if self.engines else None

    def _ensure_engines(self, count):
        missing = count - len(self.engines)
        if missing == 1:
            self.engines.append(self.stack.enter_context(self.engine_factory()))
        elif missing > 1:
            # Each worker enters its own context. On a partial startup failure,
            # join every worker before unwinding the successfully started hosts.
            with ExitStack() as starting:
                owners = [starting.enter_context(ExitStack()) for _ in range(missing)]
                with ThreadPoolExecutor(max_workers=missing) as pool:
                    hosts = list(pool.map(lambda owner: owner.enter_context(self.engine_factory()), owners))
                self.stack.enter_context(starting.pop_all())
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
        if workers > 1 and len(chunks) > 1 and len(frames) > 32:
            ctx = forkserver_context()
            with ProcessPoolExecutor(max_workers=min(workers, len(chunks)), mp_context=ctx) as pool:
                packed = list(pool.map(_collate_map_chunk, chunks))
        else:
            packed = [(collate([self.observe(f) for f in chunk], self.vocabulary), pack_private(chunk))
                      for chunk, _ in chunks]
        values = []
        for batch, private in packed:
            batch = batch.to(self.model.device)
            private = private.to(self.model.device)
            if batch.in_combat.any():
                raise ValueError("Map valuation requires the outside head")
            with precision_context(self.model, precision):
                hidden = self.model.hidden(batch)
                states = hidden[:, 0]
            public_valid = self.model._public_valid(hidden, batch.lengths)
            part = self.model.value_from_state(
                states.float(), batch.in_combat, private, public=hidden.float(), public_valid=public_valid
            ).tolist()
            low, high = (0., math.inf) if self.reward_version == DENSE_REWARD_VERSION else (-1., 1.)
            if not all(math.isfinite(value) and low <= value <= high for value in part):
                raise ValueError(f"Outside values must be finite and within the {self.reward_version} scale")
            values.extend(part)
        return values

    def _read_frames(self, saves):
        if not saves:
            return []
        count = min(self.workers, len(saves))
        engines = self._ensure_engines(count)
        if count == 1:
            return [map_frame(engines[0], save) for save in saves]
        pool = queue.Queue()
        for eng in engines:
            pool.put(eng)

        def fetch(save):
            eng = pool.get()
            try:
                return map_frame(eng, save)
            finally:
                pool.put(eng)

        with ThreadPoolExecutor(max_workers=count) as executor:
            return list(executor.map(fetch, saves))

    @torch.inference_mode()
    def score_many(self, records):
        results = [0.] * len(records)
        saves = []
        jobs = []
        for index, record in enumerate(records):
            before, after = entry_map(record), record["context"]
            if not record["died"] and not record["final"] and before == after:
                continue
            offset = len(saves)
            if record["died"] or record["final"]:
                saves.append(before)
                jobs.append((index, record, offset, 1))
            else:
                saves.extend((before, after))
                jobs.append((index, record, offset, 2))
        if not jobs:
            return results
        frames = self._read_frames(saves)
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
