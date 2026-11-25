"""Frozen public-frame teachers; no old model, vocabulary or tensors enter this process."""

import hashlib
import json
import math
from pathlib import Path
import selectors
import subprocess
import sys
import threading
import queue
import time
from concurrent.futures import Future

import orjson


def adapter_hash(transport):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    adapter = scripts / {
        "legacy": "frozen_teacher.py",
        "clean": "frozen_teacher_clean.py",
        "wire": "frozen_teacher_clean.py",
        "parallel": "frozen_teacher_parallel.py",
    }[transport]
    digest = hashlib.sha256(adapter.read_bytes())
    digest.update((scripts / "frozen_teacher_view.py").read_bytes())
    if transport == "wire":
        digest.update(b"\0wire\0")
        digest.update((scripts / "frozen_table_keys.py").read_bytes())
    if transport == "parallel":
        digest.update((scripts / "frozen_table_keys.py").read_bytes())
        digest.update(Path(__file__).with_name("distillation_workers.py").read_bytes())
    return digest.hexdigest()


class FrozenTeacher:
    def __init__(
        self,
        backup,
        name,
        timeout=120,
        device="cpu",
        *,
        cleaned_frames=False,
        batch_wait_ms=2.0,
        cache_tables=False,
    ):
        if not math.isfinite(batch_wait_ms) or not 0 <= batch_wait_ms <= 30:
            raise ValueError("Teacher batch wait must be between 0 and 30 ms")
        if cache_tables and not cleaned_frames:
            raise ValueError("Teacher table cache requires the clean transport")
        backup = Path(backup).resolve()
        self.timeout = timeout
        self.lock = threading.Lock()
        self.counter = 0
        self.cleaned_frames = cleaned_frames
        self.batch_wait = batch_wait_ms / 1000
        self._profile = [0, 0, 0.0, 0.0, 0.0]
        manifest = json.loads((backup / "backup.json").read_text())
        for relative in [
            "serve.py",
            f"models/{name}/weights.pt",
            f"models/{name}/manifest.json",
        ]:
            hasher = hashlib.sha256()
            with (backup / relative).open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    hasher.update(chunk)
            if hasher.hexdigest() != manifest["files"][relative]["sha256"]:
                raise ValueError("Frozen teacher file digest changed: " + relative)
        self.process = subprocess.Popen(
            [
                sys.executable,
                str(
                    Path(__file__).resolve().parents[2]
                    / "scripts"
                    / (
                        "frozen_teacher_clean.py"
                        if cleaned_frames
                        else "frozen_teacher.py"
                    )
                ),
                "--root",
                str(backup / "source"),
                "--checkpoint",
                str(backup / "models" / name),
                "--device",
                device,
            ]
            + (["--cache-tables"] if cache_tables else []),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=not cleaned_frames,
            bufsize=-1 if cleaned_frames else 1,
        )
        try:
            self.ready = self._read()
            if not self.ready.get("ready"):
                raise RuntimeError(self.ready)
        except BaseException:
            self.close()
            raise
        self.requests = queue.Queue(maxsize=512)
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        while True:
            first = self.requests.get()
            if first is None:
                return
            pending = [first]
            dequeued = time.monotonic()
            deadline = dequeued + self.batch_wait
            while len(pending) < 32:
                try:
                    item = self.requests.get(
                        timeout=max(0.0, deadline - time.monotonic())
                    )
                except queue.Empty:
                    break
                if item is None:
                    self.requests.put(None)
                    break
                pending.append(item)
            frames = [f for batch, _, _ in pending for f in batch]
            try:
                began = time.monotonic()
                rows = self._score(frames)
                self._profile[0] += 1
                self._profile[1] += len(frames)
                self._profile[2] += time.monotonic() - began
                self._profile[3] += began - dequeued
                self._profile[4] += sum(
                    (began - enqueued) * len(batch) for batch, _, enqueued in pending
                )
                offset = 0
                for batch, future, _ in pending:
                    future.set_result(rows[offset : offset + len(batch)])
                    offset += len(batch)
            except BaseException as exc:
                for _, future, _ in pending:
                    future.set_exception(exc)

    def submit(self, frames):
        future = Future()
        public_frames = [{k: v for k, v in frame.items() if k != "privileged"} if "privileged" in frame else frame
                         for frame in frames]
        self.requests.put((public_frames, future, time.monotonic()), timeout=self.timeout)
        return future

    def score(self, frames):
        return self.submit(frames).result(timeout=self.timeout)

    def profile(self):
        return tuple(self._profile)

    def _read(self):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.timeout):
                raise TimeoutError("Frozen teacher timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Frozen teacher exited ({self.process.poll()})")
        answer = orjson.loads(line) if self.cleaned_frames else json.loads(line)
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def _score(self, frames):
        with self.lock:
            self.counter += 1
            packet = dict(id=self.counter, frames=frames)
            payload = (
                orjson.dumps(packet) + b"\n"
                if self.cleaned_frames
                else json.dumps(packet, allow_nan=False) + "\n"
            )
            self.process.stdin.write(payload)
            self.process.stdin.flush()
            answer = self._read()
            if answer.get("id") != self.counter:
                raise RuntimeError("Teacher response identity changed")
        rows = answer["log_probs"]
        if len(rows) != len(frames):
            raise ValueError("Teacher response count mismatch")
        for frame, row in zip(frames, rows, strict=True):
            legal = {c["candidate_ref"] for c in frame["legal"]["candidates"]}
            if set(row) != legal or any(not math.isfinite(v) for v in row.values()):
                raise ValueError("Teacher candidate mismatch")
            if abs(sum(math.exp(v) for v in row.values()) - 1) > 1e-4:
                raise ValueError("Teacher distribution not normalized")
        return rows

    def close(self):
        if getattr(self, "thread", None) and self.thread.is_alive():
            self.requests.put(None)
            self.thread.join(timeout=5)
        if getattr(self, "process", None):
            if self.process.stdin and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=10)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Teachers:
    def __init__(self, backup):
        self.sources = {}
        self.identity = json.loads((Path(backup) / "backup.json").read_text())["files"]
        try:
            for name in ("defect-best", "all-outside", "all-fight"):
                self.sources[name] = FrozenTeacher(backup, name)
        except BaseException:
            self.close()
            raise

    def close(self):
        for source in self.sources.values():
            source.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def source(self, character, fight):
        if character.upper() == "FOOL":
            raise ValueError("Fool learns from the shared student and has no frozen teacher")
        return self.sources[
            (
                "defect-best"
                if character.upper() == "DEFECT"
                else "all-fight" if fight else "all-outside"
            )
        ]

    def score(self, character, frame, *, fight):
        return self.source(character, fight).score([{k: v for k, v in frame.items() if k != "privileged"}])[0]

    def defer(self, character, frame, *, fight):
        source = self.source(character, fight)
        waiting = source.submit([{k: v for k, v in frame.items() if k != "privileged"}])
        return lambda: waiting.result(timeout=source.timeout)[0]
