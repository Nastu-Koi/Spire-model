"""Frozen public-frame teachers; no old model, vocabulary or tensors enter this process."""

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


class FrozenTeacher:
    def __init__(self, backup, name, timeout=120, device="cpu"):
        backup = Path(backup).resolve()
        self.timeout = timeout
        self.lock = threading.Lock()
        self.counter = 0
        manifest = json.loads((backup / "backup.json").read_text())
        import hashlib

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
                str(Path(__file__).resolve().parents[2] / "scripts/frozen_teacher.py"),
                "--root",
                str(backup / "source"),
                "--checkpoint",
                str(backup / "models" / name),
                "--device",
                device,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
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
            deadline = time.monotonic() + 0.002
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
            frames = [f for batch, _ in pending for f in batch]
            try:
                rows = self._score(frames)
                offset = 0
                for batch, future in pending:
                    future.set_result(rows[offset : offset + len(batch)])
                    offset += len(batch)
            except BaseException as exc:
                for _, future in pending:
                    future.set_exception(exc)

    def score(self, frames):
        future = Future()
        self.requests.put((frames, future), timeout=self.timeout)
        return future.result(timeout=self.timeout)

    def _read(self):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.timeout):
                raise TimeoutError("Frozen teacher timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"Frozen teacher exited ({self.process.poll()})")
        answer = json.loads(line)
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def _score(self, frames):
        with self.lock:
            self.counter += 1
            self.process.stdin.write(
                json.dumps(dict(id=self.counter, frames=frames), allow_nan=False) + "\n"
            )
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
        return self.sources[
            (
                "defect-best"
                if character.upper() == "DEFECT"
                else "all-fight" if fight else "all-outside"
            )
        ]

    def score(self, character, frame, *, fight):
        return self.source(character, fight).score([frame])[0]
