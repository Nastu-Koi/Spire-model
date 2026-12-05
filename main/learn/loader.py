"""Replay batches prepared ahead of the GPU, in worker processes.

Workers are forked, so they share the samples with the process that holds them
without copying, and only build CPU tensors: the trainer's CUDA state is never
touched. A worker prepares one logical batch at a time: it parses every frame
once, splits the batch under the budgets and packs each part.

Feeder processes read the sharded windows, each with packers of its own, and hand
over packed batches: while a feeder decodes its next window, the packers of its last
ones (`PACKING_WINDOWS`) pack them, and those of the other feeders theirs. The samples a
feeder's last window leaves over, fewer than a logical batch, go to one remainder
process, which packs them together as soon as every feeder's are in. Only packed
batches enter the trainer.

Feeders are not forked from the trainer but from a server process that imported this
module and holds nothing else (multiprocessing's `forkserver`), their arguments
pickled. A process forked from the trainer allocates first into the free slots of
the trainer's partly used memory pools, and copies every page it writes there: the
more an iteration's transient objects (an advantage step's segments, a round's
tables) have fragmented the trainer's heap, the more each of some fifty feeders and
workers copied, iteration after iteration, whatever the heap's garbage collector was
told.

A feeder forks a window's packers while it still reads those of the window before,
and a thread's lock copied mid-operation into a child can never be released there, so
neither a feeder nor a packer holds a thread. Packed tensors therefore cross process
boundaries as named shared-memory files (torch's `file_system` strategy): the default
descriptor passing serves every descriptor from a background thread of the sending
process. Each packer writes its batches to a pipe of its own, read by its feeder, and
each feeder to its own, read by the trainer; a `multiprocessing.Queue` (a
`DataLoader`'s) would write from a thread. A packer pickles what it sends in full, and
its feeder passes the bytes on unread. The files are registered with one manager
process, the feeder server's (`feeder_server`).

A named shared file is unlinked when every process that holds its tensor has let go.
A producer that is ended (a pass that stops by its count of updates, as a round's does,
ends the feeders with one or two prefetched results per packer) never lets go: the
files of what it still held stay until this process exits, some gigabytes over a run,
whether nobody received them or the trainer did and has since let go. The consumer
that ended the producers removes their files once it holds none of them itself
(`_release_shared`): at the end of the stream, and again when the next one starts.
"""

import gc
import os
import random
import sys
import tempfile
import traceback
from collections import deque
from dataclasses import replace
from multiprocessing import forkserver
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

import torch
import torch.multiprocessing as multiprocessing
from torch.utils.data import DataLoader, Dataset, Subset

from main.data.obs_cache import ObsCacheReader, pack_cached_logical
from main.data.shards import batch_pad_size, microbatches, sample_lengths, samples
from main.network.policy import prepare_replay
from main.env.control import is_policy_frame
from main.env.processes import end, end_with
from main.encoding.representation import observation

def pack(logical, start, vocabulary, config, skip=None, *, first_only=False, cleaned=False, mutate=False):
    """The parts of one logical batch, each as (positions of its samples, Replay). The samples
    whose (run, index) is in `skip` are not packed: they come last as one part without a
    Replay, still members of the batch (`trainer.Learner.fit` passes over them)."""
    seen = {}
    if skip:
        dropped = [item for item in logical if (item.run_id, item.index) in skip]
        kept = [item for item in logical if (item.run_id, item.index) not in skip]
    else:
        dropped, kept = [], logical

    def observe(frame):
        # Lengths and tensors come from the same parse of a frame.
        if id(frame) not in seen:
            seen[id(frame)] = observation(frame, cleaned=cleaned, mutate=mutate, **vocabulary.reading)
        return seen[id(frame)]

    position = {id(item): start + index for index, item in enumerate(logical)}
    if first_only:
        first_samples = []
        for item in kept:
            first = next(step for step in item.macro["steps"] if is_policy_frame(step["frame"]))
            sample = replace(item, macro=dict(item.macro, steps=[first]), _lengths=None)
            position[id(sample)] = position[id(item)]
            first_samples.append(sample)
        kept = first_samples
    for item in kept:
        if item._lengths is None:
            item._lengths = sample_lengths(item, observe)
    parts = [
        (
            [position[id(item)] for item in micro],
            prepare_replay(
                vocabulary,
                [item.macro["steps"] for item in micro],
                pad_to=batch_pad_size(micro, config),
                observe=observe,
            ),
        )
        for micro in microbatches(kept, config)
    ]
    if dropped:
        parts.append(([position[id(item)] for item in dropped], None))
    return parts


class _Logicals(Dataset):
    def __init__(self, items, vocabulary, config, skip=None, *, first_only=False, cleaned=False, mutate=False):
        self.items, self.vocabulary, self.config, self.skip = items, vocabulary, config, skip
        self.first_only, self.cleaned, self.mutate = first_only, cleaned, mutate

    def __len__(self):
        return -(-len(self.items) // self.config.logical_batch_size)

    def __getitem__(self, index):
        start = index * self.config.logical_batch_size
        logical = self.items[start : start + self.config.logical_batch_size]
        return pack(logical, start, self.vocabulary, self.config, self.skip,
                    first_only=self.first_only, cleaned=self.cleaned, mutate=self.mutate)


class _CachedLogicals(Dataset):
    def __init__(self, items, runs_by_id, vocabulary, config, skip=None, *, first_only=False):
        self.items, self.runs_by_id = items, runs_by_id
        self.vocabulary, self.config, self.skip = vocabulary, config, skip
        self.first_only = first_only

    def __len__(self):
        return -(-len(self.items) // self.config.logical_batch_size)

    def __getitem__(self, index):
        start = index * self.config.logical_batch_size
        logical = self.items[start : start + self.config.logical_batch_size]
        return pack_cached_logical(logical, start, self.runs_by_id, self.vocabulary, self.config,
                                   self.skip, first_only=self.first_only)


def _share_by_name():
    """Tensors sent to another process are shared as named files, not descriptors."""
    if multiprocessing.get_sharing_strategy() != "file_system":
        multiprocessing.set_sharing_strategy("file_system")


def _same(value):
    return value


SHARED = "/dev/shm"
# Exact filenames still mapped by the trainer when their stream ended.
_PENDING_SHARED = set()


def _children():
    """The direct children of this process."""
    me = os.getpid()
    found = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat") as stream:
                stat = stream.read()
        except OSError:
            continue
        # After the command name in parentheses: state, parent, process group, session.
        fields = stat[stat.rindex(")") + 2:].split()
        if int(fields[1]) == me:
            found.add(int(entry))
    return found


def _release_shared(pids=()):
    """Unlink unread tensors of the ended producers. Keep any mapped file until the
    trainer releases its tensor, tracking its filename because a PID can be reused.
    Returns the number of files unlinked."""
    producers = {str(pid) for pid in pids}
    try:
        names = os.listdir(SHARED)
        with open("/proc/self/maps") as stream:
            mapped = {line.split()[-1] for line in stream if SHARED in line}
    except OSError:
        return 0
    removed = 0
    _PENDING_SHARED.intersection_update(names)
    for name in names:
        parts = name.split("_")
        if len(parts) >= 3 and parts[0] == "torch" and parts[1] in producers:
            _PENDING_SHARED.add(name)
    for name in _PENDING_SHARED.copy():
        path = os.path.join(SHARED, name)
        if path in mapped:
            continue
        try:
            os.unlink(path)
            removed += 1
        except FileNotFoundError:
            pass
        except OSError:
            continue
        _PENDING_SHARED.discard(name)
    return removed


# A logical batch packs in seconds. The workers of a window have been seen to sit idle
# with a result still owed and nothing left in any pipe: waiting longer than this for
# the next batch means it will not come.
STALL_SECONDS = 180


def _stream(dataset, workers, release=False):
    """The dataset's items in order, packed by `workers` processes. With `release` the
    consumer is this process: the shared files of results left unread when the
    workers end are removed. A feeder's packers are `_Packers`: the feeder passes their
    results on to the trainer, which releases what they left."""
    workers = min(workers, len(dataset))
    if not workers:
        for index in range(len(dataset)):
            yield dataset[index]
        return
    _share_by_name()
    if release:
        _release_shared()
    # A worker shares the samples only while it writes to none of them, and a garbage
    # collection writes to every object it visits: what exists now is set aside from
    # the collector, here and in the workers forked next. Nothing is collected first:
    # walking everything a window or a round holds takes over a second each time, and
    # what it would free is not what a worker reads. A heap frozen before (a caller's
    # own reasons) stays frozen.
    thawed = not gc.get_freeze_count()
    gc.freeze()
    done = 0
    try:
        while done < len(dataset):
            # Batches arrive in order, so the ones still owed are the rest of the range.
            iterator = iter(DataLoader(
                Subset(dataset, range(done, len(dataset))),
                batch_size=None,
                shuffle=False,
                num_workers=min(workers, len(dataset) - done),
                collate_fn=_same,
                multiprocessing_context="fork",
                timeout=STALL_SECONDS,
            ))
            try:
                for value in iterator:
                    done += 1
                    yield value
            except RuntimeError as error:
                if "timed out after" not in str(error):
                    raise
                print(f"Loader workers stalled at batch {done} of {len(dataset)}; packing the rest again",
                      file=sys.stderr, flush=True)
            finally:
                # Stop the workers as soon as the consumer leaves, including an early stop.
                packers = _children() if release else ()
                del iterator
                _release_shared(packers)
    finally:
        if thawed:
            gc.unfreeze()


def _report(vocabulary, parts):
    for _, prepared in parts:
        if prepared is not None:
            vocabulary.report(prepared.batch.unregistered)


def batches(items, vocabulary, config, skip=None, *, first_only=False, cleaned=False):
    """The logical batches of `items`, in order: each a list of (samples, Replay), one
    entry per part the budgets split it into; the samples `skip` names in a last entry
    without a Replay (`pack`)."""
    for parts in _stream(_Logicals(items, vocabulary, config, skip, first_only=first_only, cleaned=cleaned), config.loader_workers, release=True):
        _report(vocabulary, parts)
        yield [([items[index] for index in positions], prepared) for positions, prepared in parts]


# A feeder sends something every few seconds while it packs. Silence this long is
# checked against the feeder processes being alive.
FEEDER_SILENCE_SECONDS = 60

INLINE_MACROS = 256
INLINE_SHARDS = 2


def _send(connection, message):
    try:
        connection.send(message)
    except OSError:
        # The trainer has gone: there is nobody left to tell.
        pass


# Niceness the feeders (and the workers they fork) add to the trainer's.
FEEDER_NICE = 5


def _window_samples(shards, names, weights, include, exclude, combat=None):
    run_ids = {run_id for run_id, _ in include} if include is not None else None
    runs = shards.read(names, run_ids=run_ids) if run_ids is not None and hasattr(shards, "runs") else shards.read(names)
    items = samples(runs, weights=weights, validated=True)
    if combat is not None:
        items = [item for item in items if item.fight == combat]
    if include is not None:
        items = [item for item in items if (item.run_id, item.index) in include]
    if exclude:
        items = [item for item in items if (item.run_id, item.index) not in exclude]
    return items


# Windows whose packers a feeder keeps at work while it decodes its next one. With two, a
# feeder holds three windows at a time, about a gigabyte each in a PPO round; one instead
# of two cost a round 15 epoch 3 s more (37 s against 34) for 4 GB less at its peak.
PACKING_WINDOWS = 2

# Maximum packed logical batches kept in flight (in /dev/shm) by the cached feeder.
# Each 2,048-row logical batch uses ~180-220 MB of shared memory; capping at 16 bounds
# peak /dev/shm to ~3 GB while maintaining several seconds of GPU prefetch lookahead.
CACHED_INFLIGHT_BATCHES = 16

# How long a packer that has sent its last batch is given to exit.
EXIT_SECONDS = 10

# Bytes of the logical batch's index ahead of what a packer sends.
_INDEX = 8


def _pack_into(connection, dataset, indices, producers):
    """Packer process: the logical batches `indices` of `dataset`, each written to its own
    pipe as it is packed, behind its index (a failure behind -1). What the trainer reads of
    a sample fits in a few fields; its frames stay here. The message is pickled here, in
    full, so that the feeder passes it on without reading it."""
    try:
        # Register before creating shared tensors. This survives the packer's exit
        # even when the trainer stops without reading another message.
        (producers / str(os.getpid())).touch()
        for index in indices:
            message = ("batch", [
                ([replace(dataset.items[position], macro=None, _lengths=None) for position in positions], prepared)
                for positions, prepared in dataset[index]
            ])
            connection.send_bytes(index.to_bytes(_INDEX, "little", signed=True) + ForkingPickler.dumps(message))
    except BaseException:
        connection.send_bytes((-1).to_bytes(_INDEX, "little", signed=True) + traceback.format_exc().encode())
    finally:
        connection.close()


class _Packers:
    """The processes packing the logical batches of one window, forked from the process
    that holds its samples, one share of the batches each. They hold no thread and write
    to pipes of their own, so their parent may fork the next window's packers while
    these still work, and decode in the meantime: a `DataLoader`'s queues would write
    from threads of its own."""

    def __init__(self, dataset, workers, producers, indices=None):
        self.dataset, self.workers = dataset, workers
        self.producers = producers
        self.owed = set(range(len(dataset)) if indices is None else indices)
        self.processes = {}
        self._start()

    def _start(self):
        owed = sorted(self.owed)
        count = min(self.workers, len(owed))
        # A packer shares the samples only while it writes to none of them, and a garbage
        # collection writes to every object it visits: what exists now is set aside from
        # the collector, in this process and in the packers. Nothing is collected first:
        # walking a window takes over a second, and what it would free is not what a
        # packer reads. The samples hold no cycles, so what is dropped later is still freed.
        gc.freeze()
        context = multiprocessing.get_context("fork")
        for start in range(count):
            receiver, sender = context.Pipe(duplex=False)
            process = context.Process(target=_pack_into, args=(sender, self.dataset, owed[start::count], self.producers))
            process.start()
            sender.close()
            self.processes[receiver] = process

    def forward(self, connection, timeout=0.):
        """Pass on to `connection` what the packers have finished within `timeout` seconds
        (`None`: until one has). Returns whether any packer was heard from."""
        ready = wait(list(self.processes), timeout)
        for receiver in ready:
            try:
                message = receiver.recv_bytes()
            except EOFError:
                self.processes.pop(receiver).join()
                receiver.close()
                continue
            index = int.from_bytes(message[:_INDEX], "little", signed=True)
            if index < 0:
                raise RuntimeError("Loader packer failed:\n" + message[_INDEX:].decode())
            self.owed.discard(index)
            connection.send_bytes(message, _INDEX)
        return bool(ready)

    def drain(self, connection):
        """Pass on whatever is finished, without waiting."""
        while self.processes and self.forward(connection):
            pass

    def finish(self, connection):
        """Pass on every batch of the window; the packers have exited when it returns."""
        while self.owed:
            if not self.processes:
                raise RuntimeError("Loader packers exited without finishing")
            if not self.forward(connection, STALL_SECONDS):
                print(f"Loader packers stalled with {len(self.owed)} of {len(self.dataset)} batches owed; packing them again",
                      file=sys.stderr, flush=True)
                self.end()
                self._start()
        # A packer exits on its own after its last batch, and lets go of what it shared
        # first: killed, it would leave the files to the trainer to remove.
        self.end(EXIT_SECONDS)

    def end(self, grace=0):
        for receiver, process in self.processes.items():
            if grace:
                process.join(grace)
            if process.is_alive():
                process.kill()
            process.join()
            receiver.close()
        self.processes.clear()


def _feeder_process():
    """Set up a process the trainer started from the feeder server."""
    # It leads a process group with its packers, so that the trainer can end them
    # together when it stops early; a packer whose feeder is gone would otherwise wait
    # forever to finish writing a result to it. Its parent is the feeder server, which
    # exits when the trainer does (`_feeders`).
    server = os.getppid()
    _forget_server()
    os.setsid()
    end_with(server)
    # Forked from the server, not the trainer: the sharing strategy is set here.
    _share_by_name()
    # The parent's intra-op pool does not survive the fork; packing needs none.
    torch.set_num_threads(1)
    # The trainer's thread launches the kernels of every step; the feeders and their
    # packers yield to it, or dozens of them compete with it for the cores.
    os.nice(FEEDER_NICE)


def _feed(connection, remainder, producers, shards, windows, weights, vocabulary, config, shuffle, seed, skip=None, first_only=False, include=None, combat=None):
    """Feeder process: the packed logical batches of its windows, then its number,
    written to its own pipe; the samples of its last window that fill no logical batch
    (fewer than one) written to `remainder`, as soon as that window is read. It decodes
    a window while the packers of those before pack (`PACKING_WINDOWS`); what it sent
    stays mapped for the trainer by the shared files' own reference counts."""
    feeder, windows = windows
    packing = deque()
    packing_limit = 1 if config.loader_feeders > 4 else PACKING_WINDOWS
    emitted = False
    cleaned = hasattr(shards, "runs")
    try:
        _feeder_process()
        random.seed(seed)
        carry = []
        for number, names in enumerate(windows):
            loaded = _window_samples(shards, names, weights, include, skip if first_only else None, combat)
            items = carry + loaded
            del loaded
            # Forward batches completed during decode before deciding to coalesce.
            for packers in tuple(packing):
                packers.drain(connection)
                if not packers.owed:
                    packers.finish(connection)
                    packing.remove(packers)
            min_batch = 2 * config.logical_batch_size if (emitted and packing) else config.logical_batch_size
            if len(items) < min_batch and number < len(windows) - 1:
                carry = items
                continue
            if shuffle:
                random.shuffle(items)
            boundary = len(items) // config.logical_batch_size * config.logical_batch_size
            carry, items = items[boundary:], items[:boundary]
            if number == len(windows) - 1:
                remainder.send(carry)
                remainder.close()
                remainder = None
            while len(packing) >= packing_limit:
                packing[0].finish(connection)
                packing.popleft()
            if items:
                packing.append(_Packers(_Logicals(items, vocabulary, config, None if first_only else skip,
                                                  first_only=first_only, cleaned=cleaned, mutate=cleaned),
                                        config.loader_workers, producers))
                emitted = True
            del items
        while packing:
            packing[0].finish(connection)
            packing.popleft()
        if remainder is not None:
            remainder.send(carry)
    except BaseException:
        _send(connection, ("error", traceback.format_exc()))
    finally:
        for packers in packing:
            packers.end()
        if remainder is not None:
            remainder.close()
        _send(connection, ("done", feeder))
        connection.close()


def _pack_remainders(connection, remainders, producers, vocabulary, config, skip, first_only, cleaned, number):
    """Remainder process: the samples the feeders' last windows left over, packed
    together, in the feeders' order, as soon as every feeder has sent its own; written to
    its own pipe like a feeder's batches. The feeders still pack meanwhile. A batch's
    `unregistered` names those its packing process had not met before, so which batch
    lists a name depends on the process; the vocabulary's report is their union."""
    packers = None
    try:
        _feeder_process()
        waiting = dict(enumerate(remainders))
        carried = {}
        while waiting:
            for receiver in wait(list(waiting.values())):
                feeder = next(index for index, value in waiting.items() if value is receiver)
                try:
                    carried[feeder] = receiver.recv()
                except EOFError:
                    raise RuntimeError(f"Loader feeder {feeder} exited without its remainder") from None
                receiver.close()
                del waiting[feeder]
        items = [item for feeder in sorted(carried) for item in carried[feeder]]
        del carried
        if items:
            packers = _Packers(_Logicals(items, vocabulary, config, None if first_only else skip,
                                         first_only=first_only, cleaned=cleaned, mutate=cleaned), config.loader_workers, producers)
            packers.finish(connection)
    except BaseException:
        _send(connection, ("error", traceback.format_exc()))
    finally:
        if packers is not None:
            packers.end()
        _send(connection, ("done", number))
        connection.close()


def _feed_cached(connection, producers, directories, run_ids, weights, vocabulary, config, shuffle, seed, skip=None, first_only=False, include=None, combat=None, ack=None):
    """Single forkserver feeder that decodes compact `obs-cache/` blobs once and forks packers."""
    packers = None
    try:
        _feeder_process()
        random.seed(seed)
        reader = ObsCacheReader(directories)
        runs_by_id = {}
        for rid in run_ids:
            cached = reader.read_run(rid, vocabulary)
            if cached is None:
                _send(connection, ("fallback", None))
                return
            runs_by_id[rid] = cached
        exclude = skip if first_only else None
        items = []
        for rid in run_ids:
            items.extend(runs_by_id[rid].samples(
                weights, include=include, exclude=exclude, combat=combat, first_only=first_only,
            ))
        if shuffle:
            random.shuffle(items)
        if items:
            workers = min(max(config.loader_workers, 1), 8)
            dataset = _CachedLogicals(items, runs_by_id, vocabulary, config,
                                      None if first_only else skip, first_only=first_only)
            if ack is None:
                packers = _Packers(dataset, workers, producers)
                packers.finish(connection)
                packers = None
            else:
                total = len(dataset)
                limit = max(1, int(CACHED_INFLIGHT_BATCHES))
                chunk_size = max(1, min(workers, max(1, limit // 2)))
                credits = limit
                for start in range(0, total, chunk_size):
                    batch_indices = range(start, min(start + chunk_size, total))
                    need = len(batch_indices)
                    while credits < need:
                        try:
                            ack.recv_bytes()
                        except (EOFError, OSError):
                            return
                        credits += 1
                    credits -= need
                    packers = _Packers(dataset, min(workers, need), producers, indices=batch_indices)
                    packers.finish(connection)
                    packers = None
    except BaseException:
        _send(connection, ("error", traceback.format_exc()))
    finally:
        if packers is not None:
            packers.end()
        if ack is not None:
            ack.close()
        _send(connection, ("done", 0))
        connection.close()


def _stream_cached(shards, vocabulary, config, *, weights, shuffle, skip, first_only, include, combat, inline):
    """Try streaming logical batches from `obs-cache/`. Returns an iterator or None if unavailable."""
    directories = getattr(shards, "directories", None)
    rows = getattr(shards, "rows", None)
    if not directories or rows is None:
        return None
    if include is not None:
        run_ids = list(dict.fromkeys(run_id for run_id, _ in include))
    else:
        run_ids = list(dict.fromkeys(row["run_id"] for row in rows))
    if not run_ids:
        return None
    reader = ObsCacheReader(directories)
    if not reader.has_all(run_ids):
        return None
    first_run = reader.read_run(run_ids[0], vocabulary)
    if first_run is None:
        return None

    if inline or not config.loader_workers or len(run_ids) <= 2:
        runs_by_id = {run_ids[0]: first_run}
        for rid in run_ids[1:]:
            cached = reader.read_run(rid, vocabulary)
            if cached is None:
                return None
            runs_by_id[rid] = cached
        exclude = skip if first_only else None
        items = []
        for rid in run_ids:
            items.extend(runs_by_id[rid].samples(
                weights, include=include, exclude=exclude, combat=combat, first_only=first_only,
            ))
        if shuffle:
            random.shuffle(items)

        def _inline_iter():
            dataset = _CachedLogicals(items, runs_by_id, vocabulary, config,
                                      None if first_only else skip, first_only=first_only)
            for index in range(len(dataset)):
                parts = dataset[index]
                _report(vocabulary, parts)
                yield [([replace(items[pos], macro=None, _lengths=None) for pos in positions], prepared)
                       for positions, prepared in parts]

        return _inline_iter()

    def _mp_iter():
        _share_by_name()
        _release_shared()
        context = _feeders()
        registry = tempfile.TemporaryDirectory(prefix="spire-loader-")
        producers = Path(registry.name)
        receiver, sender = context.Pipe(duplex=False)
        ack_recv, ack_send = context.Pipe(duplex=False)
        process = None
        try:
            try:
                kwargs = {k: v for k, v in (("include", include), ("combat", combat)) if v is not None}
                kwargs["ack"] = ack_recv
                process = context.Process(
                    target=_feed_cached,
                    args=(sender, producers, directories, run_ids, weights, vocabulary, config,
                          shuffle, random.getrandbits(64), skip, first_only),
                    kwargs=kwargs,
                )
                process.start()
            finally:
                sender.close()
                ack_recv.close()
            short_batch = None
            while True:
                ready = wait([receiver], timeout=FEEDER_SILENCE_SECONDS)
                if not ready:
                    if not process.is_alive():
                        raise RuntimeError("Cached loader feeder exited without finishing")
                    continue
                try:
                    kind, value = receiver.recv()
                except EOFError:
                    raise RuntimeError("Cached loader feeder exited without finishing") from None
                if kind == "fallback":
                    return False
                if kind == "error":
                    raise RuntimeError("Loader feeder failed:\n" + value)
                if kind == "done":
                    break
                _report(vocabulary, value)
                if sum(len(items) for items, _ in value) < config.logical_batch_size:
                    short_batch = value
                    continue
                yield value
                value = None
                try:
                    ack_send.send_bytes(b"1")
                except OSError:
                    pass
            if short_batch is not None:
                yield short_batch
                short_batch = None
            return True
        finally:
            ack_send.close()
            receiver.close()
            if process is not None:
                end([process])
            try:
                if producers.exists():
                    _release_shared(entry.name for entry in producers.iterdir())
            finally:
                registry.cleanup()

    return _mp_iter()


def _forget_server():
    """Let go of a feeder server this process did not start. The server reads a pipe
    from the process that started it to the end, and exits there; every process it
    forks, and every process forked from the one that started it, is handed a copy of
    the writing end, which would keep the server, and the feeders that end with it,
    alive after the trainer."""
    server = forkserver._forkserver
    if server._forkserver_alive_fd is not None:
        os.close(server._forkserver_alive_fd)
    server._forkserver_alive_fd = server._forkserver_address = server._forkserver_pid = None


def _feeders(preload=()):
    """The context feeders are started in: forked from the feeder server, a process
    that imported this module and nothing of the trainer's (see the module's notes).
    The server starts with the first stream and exits when this process does: it
    reads to the end of a pipe only this process writes to (`_forget_server`), and a
    feeder ends with it (`end_with`). Preloading this module spares each feeder the
    imports; preloading `feeder_server` starts the one shared-memory manager of the
    server's feeders and packers."""
    server = forkserver._forkserver
    if server._forkserver_pid is not None:
        try:
            running = os.waitpid(server._forkserver_pid, os.WNOHANG)[0] == 0
        except ChildProcessError:
            # The server of a process this one was forked from: start one of its own.
            running = False
        if not running:
            _forget_server()
    context = multiprocessing.get_context("forkserver")
    # Never `__main__`, the default: `python -m main` runs its command at import.
    context.set_forkserver_preload([__name__, "main.learn.feeder_server", *preload])
    return context


def forkserver_context(*preload):
    """Return the shared forkserver context with the replay loader and shm manager preloaded."""
    return _feeders(preload)


def _one_thread():
    torch.set_num_threads(1)


def process_pool(workers):
    """A pool of `workers` processes forked from the shared server, each with one
    intra-op thread. A process forked from the server has one per core: a dozen
    workers copying tensors at once, each with its whole pool spinning, took seconds
    over what takes them milliseconds alone."""
    from concurrent.futures import ProcessPoolExecutor

    return ProcessPoolExecutor(max_workers=workers, mp_context=forkserver_context(), initializer=_one_thread)


def start_replay_server(*preload):
    """Start the shared server before a caller forks workers outside the loader."""
    _feeders(preload)
    forkserver.ensure_running()


def stream(shards, vocabulary, config, *, window_shards, shuffle, weights=None, skip=None, first_only=False, include=None, combat=None):
    """The logical batches of sharded runs, as `batches` yields them, with samples that
    carry no frames. `window_shards` sets the decode window size. With workers
    they are split between `loader_feeders` feeders: the samples of a feeder's shards
    are shuffled together when `shuffle`, and the batches of the feeders interleave.
    Sample weights are the whole data set's (`RunShards.weights`), not the window's.
    The samples whose (run, index) is in `skip` stay in their batches without being packed
    (`pack`): what a pass sees of them is that they were there."""
    if type(window_shards) is not int or window_shards < 1:
        raise ValueError("Window shard count must be positive")
    weights = shards.weights if weights is None else weights
    small = (
        shards.macros <= min(INLINE_MACROS, config.logical_batch_size)
        and len(shards.window_names(INLINE_SHARDS, False)) <= 1
    )
    cached_stream = _stream_cached(
        shards, vocabulary, config, weights=weights, shuffle=shuffle,
        skip=skip, first_only=first_only, include=include, combat=combat, inline=small,
    )
    if cached_stream is not None:
        completed = yield from cached_stream
        if completed is not False:
            return
    if small and config.loader_workers:
        windows = shards.window_names(max(1, window_shards // config.loader_feeders), shuffle)
        count = min(config.loader_feeders, len(windows))
        items = []
        for index in range(count):
            randomizer = random.Random(random.getrandbits(64))
            carry = []
            for names in windows[index::count]:
                loaded = _window_samples(shards, names, weights, include, skip if first_only else None, combat)
                carry += loaded
                if shuffle:
                    randomizer.shuffle(carry)
            items += carry
        for logical in batches(items, vocabulary, replace(config, loader_workers=0), None if first_only else skip,
                               first_only=first_only, cleaned=hasattr(shards, "runs")):
            yield [([replace(item, macro=None, _lengths=None) for item in part], prepared)
                   for part, prepared in logical]
        return
    if not config.loader_workers:
        carry = []
        cleaned = hasattr(shards, "runs")
        for names in shards.window_names(window_shards, shuffle):
            loaded = _window_samples(shards, names, weights, include, skip if first_only else None, combat)
            items = carry + loaded
            if shuffle:
                random.shuffle(items)
            boundary = len(items) // config.logical_batch_size * config.logical_batch_size
            carry, items = items[boundary:], items[:boundary]
            yield from batches(items, vocabulary, config, None if first_only else skip, first_only=first_only, cleaned=cleaned)
        yield from batches(carry, vocabulary, config, None if first_only else skip, first_only=first_only, cleaned=cleaned)
        return
    _share_by_name()
    _release_shared()
    context = _feeders()
    windows = shards.window_names(max(1, window_shards // config.loader_feeders), shuffle)
    count = min(config.loader_feeders, len(windows))
    # The feeders, then the process packing their remainders, each with the pipe it writes to.
    feeders, receivers = [], []

    def start(target, *args, **kwargs):
        # One pipe per process: a write blocks until the trainer reads, which bounds
        # what is in flight to a result per packer behind each.
        receiver, sender = context.Pipe(duplex=False)
        receivers.append(receiver)
        try:
            process = context.Process(target=target, args=(sender, *args), kwargs=kwargs)
            process.start()
        finally:
            sender.close()
        feeders.append(process)

    remainders = []
    registry = tempfile.TemporaryDirectory(prefix="spire-loader-")
    producers = Path(registry.name)
    try:
        remainders = [context.Pipe(duplex=False) for _ in range(count)]
        for index in range(count):
            start(_feed, remainders[index][1], producers, shards, (index, windows[index::count]), weights, vocabulary, config,
                  shuffle, random.getrandbits(64), skip, first_only,
                  **{k: v for k, v in (("include", include), ("combat", combat)) if v is not None})
            remainders[index][1].close()
        if count:
            start(_pack_remainders, [receiver for receiver, _ in remainders], producers, vocabulary, config, skip, first_only,
                  hasattr(shards, "runs"), count)
        for receiver, _ in remainders:
            receiver.close()
        active = dict(enumerate(receivers))
        short_batch = None
        while active:
            ready = wait(list(active.values()), timeout=FEEDER_SILENCE_SECONDS)
            if not ready:
                # A feeder that died without its last word would be waited for forever.
                dead = [index for index in active if not feeders[index].is_alive()]
                if dead:
                    raise RuntimeError(f"Loader feeder {dead[0]} exited without finishing")
                continue
            for receiver in ready:
                index = next(i for i, c in active.items() if c is receiver)
                try:
                    kind, value = receiver.recv()
                except EOFError:
                    raise RuntimeError(f"Loader feeder {index} exited without finishing") from None
                if kind == "error":
                    raise RuntimeError("Loader feeder failed:\n" + value)
                if kind == "done":
                    del active[index]
                    receiver.close()
                    continue
                _report(vocabulary, value)
                if index == count and sum(len(items) for items, _ in value) < config.logical_batch_size:
                    short_batch = value
                    continue
                yield value
        if short_batch is not None:
            yield short_batch
    finally:
        for receiver in receivers:
            receiver.close()
        for receiver, sender in remainders:
            receiver.close()
            sender.close()
        # The feeders and their packers go together; what they still had in flight is
        # released with them.
        end(feeders)
        try:
            _release_shared(entry.name for entry in producers.iterdir())
        finally:
            registry.cleanup()
