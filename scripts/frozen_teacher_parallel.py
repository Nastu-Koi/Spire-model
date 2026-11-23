"""Run a frozen teacher with parallel CPU encoding and batched GPU inference."""

import argparse
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import ExitStack
from functools import partial
from hashlib import file_digest
from itertools import count
import math
import multiprocessing
from multiprocessing.connection import wait
import os
from pathlib import Path
from queue import Empty, Full, Queue, SimpleQueue
import selectors
import signal
import subprocess
import sys
import threading
import time

import orjson

def packer(connection, vocabulary, index):
    from main.encoding.representation import observation
    from main.network.policy import prepare_decisions
    from main.play import wire

    observe = partial(observation, cleaned=True, **vocabulary.reading)
    sent = wire.Sent(index)
    with connection:
        while (command := connection.recv()) is not None:
            began = time.perf_counter()
            frames = [orjson.loads(frame) for frame in command]
            observations, prepared = prepare_decisions(
                vocabulary, frames, observe=observe, tensors=False
            )
            refs = []
            for frame, encoded in zip(frames, observations, strict=True):
                places = {ref: i for i, ref in enumerate(encoded.slot_refs)}
                refs.append(
                    {
                        c["candidate_ref"]: places[c["decoder_slot_ref"]]
                        for c in frame["legal"]["candidates"]
                    }
                )
            message = wire.pack(prepared, observations, sent)
            connection.send((message, refs, time.perf_counter() - began))


def close_packer(process, connection):
    try:
        if process.is_alive():
            connection.send(None)
            process.join(2)
    except (BrokenPipeError, EOFError, OSError):
        pass
    finally:
        if process.is_alive():
            process.terminate()
        process.join(2)
        connection.close()



class ParallelTeacher:
    def __init__(self, backup, name="all-fight", *, packers, chunk=8, wait_ms=4, device="cuda", graphs=False):
        backup = Path(backup).resolve()
        checkpoint = Path("models") / name
        manifest = orjson.loads((backup / "backup.json").read_bytes())["files"]
        for relative in (Path("serve.py"), checkpoint / "weights.pt", checkpoint / "manifest.json"):
            with (backup / relative).open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != manifest[relative.as_posix()]["sha256"]:
                    raise ValueError(f"Frozen teacher file digest changed: {relative}")
        self.timeout = 120
        self.requests = Queue(maxsize=512)
        self.lock = threading.Lock()
        self.pending = {}
        self.error = None
        self.counter = count()
        self.stats = [0, 0, 0.0, 0.0, 0.0]
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), str(backup), "--teacher", name,
             "--packers", str(packers), "--chunk", str(chunk),
             "--wait-ms", str(wait_ms), "--device", device] + (["--graphs"] if graphs else []),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True,
        )
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdout, selectors.EVENT_READ)
                if not selector.select(self.timeout):
                    raise TimeoutError("Parallel teacher did not initialize")
            if self.process.stdout.readline() != b'"ready"\n':
                raise RuntimeError("Parallel teacher failed to initialize")
        except BaseException:
            self.close()
            raise
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.writer.start()

    def submit(self, frames):
        done = Future()
        if not frames:
            done.set_result([])
            return done
        with self.lock:
            if self.error:
                done.set_exception(self.error)
                return done
            request = next(self.counter)
            self.pending[request] = done, frames, [None] * len(frames), time.monotonic()
        try:
            self.requests.put((request, frames), timeout=self.timeout)
        except Exception as exc:
            self._fail(exc)
        return done

    def score(self, frames):
        return self.submit(frames).result(timeout=self.timeout)

    def profile(self):
        with self.lock:
            return tuple(self.stats)

    def _fail(self, error):
        with self.lock:
            self.error = error
            pending, self.pending = self.pending, {}
        for done, _, _, _ in pending.values():
            done.set_exception(error)

    def _write(self):
        try:
            with self.process.stdin as stream:
                while (item := self.requests.get()) is not None:
                    request, frames = item
                    for index, frame in enumerate(frames):
                        meta = orjson.dumps([request, index, frame["routing"]["episode_id"]])
                        blob = frame.get("_public_blob")
                        stream.write(meta + b"\t" + (blob if blob is not None else orjson.dumps(frame)) + b"\n")
                    stream.flush()
        except Exception as exc:
            self._fail(exc)

    def _read(self):
        completed = []
        try:
            for line in self.process.stdout:
                began, service, coalescing, returned = orjson.loads(line)
                completed = []
                with self.lock:
                    self.stats[0] += 1
                    self.stats[1] += len(returned)
                    self.stats[2] += service
                    self.stats[3] += coalescing
                    for request, index, labels in returned:
                        done, frames, rows, enqueued = self.pending[request]
                        refs = {c["candidate_ref"] for c in frames[index]["legal"]["candidates"]}
                        if rows[index] is not None or set(labels) != refs:
                            raise ValueError("Parallel teacher response identity changed")
                        if not all(map(math.isfinite, labels.values())) or abs(
                            sum(math.exp(value) for value in labels.values()) - 1
                        ) > 1e-4:
                            raise ValueError("Parallel teacher distribution is invalid")
                        self.stats[4] += began - enqueued
                        rows[index] = labels
                        if all(row is not None for row in rows):
                            del self.pending[request]
                            completed.append((done, rows))
                for done, rows in completed:
                    done.set_result(rows)
            self._fail(RuntimeError("Parallel teacher exited"))
        except Exception as exc:
            for done, rows in completed:
                if not done.done():
                    done.set_result(rows)
            self._fail(exc)

    def close(self):
        writer = getattr(self, "writer", None)
        try:
            if writer and writer.is_alive():
                self.requests.put(None, timeout=2)
            elif not self.process.stdin.closed:
                self.process.stdin.close()
            self.process.wait(timeout=10)
        except (subprocess.TimeoutExpired, OSError, Full):
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        for thread in (writer, getattr(self, "reader", None)):
            if thread:
                thread.join(timeout=2)
        self.process.stdout.close()


def coordinate(connections, chunk, packed, released, depth):
    stdin = sys.stdin.fileno()
    queues = {connection: deque() for connection in connections}
    episodes, load = {}, Counter()
    active, waiting_gpu = {}, Counter()
    partial_line = b""
    try:
        while stdin is not None or active or any(waiting_gpu.values()) or any(queues.values()):
            while not released.empty():
                connection = released.get()
                waiting_gpu[connection] -= 1
            for connection, queue in queues.items():
                if queue and connection not in active and waiting_gpu[connection] < depth:
                    items = [queue.popleft() for _ in range(min(len(queue), chunk))]
                    connection.send([frame for _, _, frame in items])
                    active[connection] = [(job, index) for job, index, _ in items]
            watched = list(active)
            if stdin is not None:
                watched.append(stdin)
            for ready in wait(watched, timeout=0.001):
                if ready == stdin:
                    incoming = os.read(stdin, 262144)
                    if not incoming:
                        stdin = None
                        if partial_line:
                            raise ValueError("Truncated parallel teacher request")
                        continue
                    *lines, partial_line = (partial_line + incoming).split(b"\n")
                    for line in lines:
                        meta, blob = line.split(b"\t", 1)
                        job, index, episode = orjson.loads(meta)
                        if episode not in episodes:
                            assigned = min(connections, key=load.__getitem__)
                            episodes[episode] = assigned
                            load[assigned] += 1
                        queues[episodes[episode]].append((job, index, blob))
                else:
                    message, refs, _ = ready.recv()
                    waiting_gpu[ready] += 1
                    packed.put((ready, active.pop(ready), message, refs))
    except BaseException as exc:
        packed.put(exc)
    finally:
        packed.put(None)


def serve(model, wire, connections, chunk, wait_ms, depth):
    packed, released = Queue(), SimpleQueue()
    coordinator = threading.Thread(
        target=coordinate, args=(connections, chunk, packed, released, depth), daemon=True
    )
    tables = wire.tables(model, len(connections))
    stdout = sys.stdout.buffer
    stdout.write(b'"ready"\n')
    stdout.flush()
    coordinator.start()
    deferred = deque()
    while (first := (deferred.popleft() if deferred else packed.get())) is not None:
        if isinstance(first, BaseException):
            raise first
        start = time.monotonic()
        deadline = start + wait_ms / 1000
        entries = [first]
        seen = {first[0]}
        remaining = deque()
        while deferred and len(entries) < len(connections):
            item = deferred.popleft()
            if item[0] in seen:
                remaining.append(item)
            else:
                entries.append(item)
                seen.add(item[0])
        deferred.extendleft(reversed(remaining))
        while len(entries) < len(connections):
            try:
                item = packed.get(timeout=max(0, deadline - time.monotonic()))
            except Empty:
                break
            if isinstance(item, BaseException):
                raise item
            if item is None:
                raise RuntimeError("Parallel teacher coordinator closed during a batch")
            if item[0] in seen:
                # Wire row updates of one encoder must reach the GPU in FIFO order.
                deferred.append(item)
            else:
                entries.append(item)
                seen.add(item[0])
        messages, refs, keys = [], [], []
        for item in entries:
            if isinstance(item, BaseException):
                raise item
            if item is None:
                raise RuntimeError("Parallel teacher coordinator closed during a batch")
            connection, batch_keys, message, batch_refs = item
            keys.extend(batch_keys)
            messages.append(message)
            refs.extend(batch_refs)
            # A worker may encode the next chunk while CUDA scores this batch.
            # The GPU cannot consume two chunks from this worker in one batch.
            released.put(connection)
        began = time.monotonic()
        decisions, _ = wire.unpack(messages, tables)
        *_, output = model.choose(decisions, sample=False, temperature=1.0, distributions=True)
        returned = [
            (job, index, {key: row[slot] for key, slot in slots.items()})
            for (job, index), slots, row in zip(keys, refs, output.cpu().tolist(), strict=True)
        ]
        stdout.write(orjson.dumps((began, time.monotonic() - began, began - start, returned)) + b"\n")
        stdout.flush()
    coordinator.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backup", type=Path)
    parser.add_argument("--teacher", choices=("all-fight", "all-outside", "defect-best"), required=True)
    parser.add_argument("--packers", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=8)
    parser.add_argument("--wait-ms", type=float, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--graphs", action="store_true")
    args = parser.parse_args()
    if min(args.packers, args.chunk) < 1 or not math.isfinite(args.wait_ms) or args.wait_ms < 0:
        parser.error("packers and chunk must be positive with a finite nonnegative wait")
    source = (args.backup / "source").resolve()
    sys.path.insert(0, str(source))
    import torch
    import main as frozen
    from frozen_table_keys import install
    from main.encoding.fields import FieldRow
    from main.encoding.programs import Effect
    from main.network.checkpoint import load_model
    from main.play import wire

    if not Path(frozen.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Expected frozen teacher source")
    install(wire, Effect, FieldRow)
    torch.set_num_threads(1)
    model, vocabulary, _ = load_model(args.backup / "models" / args.teacher, "cpu")
    context = multiprocessing.get_context("fork")
    with ExitStack() as workers:
        connections = []
        for index in range(args.packers):
            parent, child = context.Pipe()
            process = context.Process(target=packer, args=(child, vocabulary, index))
            process.start()
            child.close()
            workers.callback(close_packer, process, parent)
            connections.append(parent)
        model = model.to(args.device).eval()
        if args.graphs:
            model.graphed(True)
        with torch.inference_mode():
            serve(model, wire, connections, args.chunk, args.wait_ms, 2 if args.teacher == "all-fight" else 1)


if __name__ == "__main__":
    main()
