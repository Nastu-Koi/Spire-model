"""One serial JSON-lines connection per engine process, with bounded I/O."""

import os
import queue
import struct
import subprocess
import tempfile
import threading
from pathlib import Path

import orjson

from main.env.clock import timed
from main.env.dotnet_runtime import runtime_command
from main.env.protocol import ALPHA_GAME, ProtocolError
from main.env.saves import fight_resume_command, resume_fields


# An engine process grows by a few megabytes with every run it plays.
RUNS_PER_PROCESS = 16
VALUE_MAPS_PER_PROCESS = 256
# The .NET runtime's own work beside the game's, which every engine of a round pays
# for on a machine whose cores the round fills: profile-guided recompilation and the
# background collector. Without them an engine takes about a fifth less CPU a step and
# plays the same states. The process's environment overrides them.
RUNTIME_SETTINGS = {"DOTNET_TieredPGO": "0", "DOTNET_gcConcurrent": "0"}


class CliEngine:
    """A headless engine process. A run it begins is dealt its acts as the game deals them
    (`act_selection` "game": each act drawn among its versions by the seed, for a profile
    that has unlocked and seen them all); with `act_selection` None, every act's first
    version, as the runs recorded before 2026-11-04 were dealt."""

    binary_frames = False

    def __init__(self, command=None, *, root=None, timeout=30.0, act_selection="game"):
        self.root = Path(
            root or Path(__file__).resolve().parents[3] / "Spire-teacher-frozen/sts2-cli"
        ).resolve()
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout
        self.act_selection = act_selection
        if command is None:
            dll = self.root / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"
            if not dll.exists():
                raise FileNotFoundError(
                    f"Build the engine first: dotnet build {self.root}/src/Sts2Headless"
                )
            command = runtime_command(dll)
        self.command = command
        self.lock = threading.Lock()
        self._start()

    def _start(self):
        """Begin a process and wait until it is ready."""
        self.stderr = tempfile.TemporaryFile(mode="w+t")
        self.proc = proc = subprocess.Popen(
            self.command,
            cwd=self.root,
            env=dict(RUNTIME_SETTINGS, **os.environ, STS2_GAME_DIR=str(self.root / ("build/alpha-game" if self.binary_frames else "lib"))),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=not self.binary_frames,
            bufsize=-1 if self.binary_frames else 1,
        )
        self.responses = responses = queue.Queue(maxsize=32)
        self.closed = False
        self.runs = 0
        self.value_reads = 0

        def reader():
            try:
                if self.binary_frames:
                    while (header := proc.stdout.read(4)) and len(header) == 4:
                        length, = struct.unpack("<I", header)
                        if not 0 < length <= 64 * 1024 * 1024:
                            break
                        payload = proc.stdout.read(length)
                        if len(payload) != length:
                            break
                        responses.put(payload)
                else:
                    for line in proc.stdout:
                        if line.lstrip().startswith("{"):
                            responses.put(line)
            finally:
                responses.put(None)

        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()
        try:
            if self._read().get("type") != "ready":
                raise ProtocolError("Engine did not send ready")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            # The engine's own time, its pipe's and its reader thread's (`clock`).
            with timed("engine"):
                line = self.responses.get(timeout=self.timeout)
        except queue.Empty:
            self.close()  # A timed-out stream cannot safely associate the next response.
            raise TimeoutError("Engine response timeout; connection closed") from None
        if line is None:
            raise ProtocolError(f"Engine exited ({self.proc.poll()}): {self.stderr_tail()[-2000:]}")
        try:
            with timed("engine_parse"):
                # Frames are tens of kilobytes; the engine's numbers fit 64 bits and are never NaN.
                return orjson.loads(line)
        except ValueError as exc:
            raise ProtocolError("Malformed engine JSON") from exc

    def send(self, command):
        with self.lock:
            if self.closed:
                raise ProtocolError("Engine connection is closed")
            data = orjson.dumps(command) + b"\n"
            self.proc.stdin.write(data if self.binary_frames else data.decode())
            self.proc.stdin.flush()
            return self._read()

    def reset(self, character, seed, ascension):
        """Begin a run. The process that played the run before begins this one too,
        without loading the game again; a new process does where there is none left,
        where it has played its share of runs, or where the run before cannot be
        ended (it stopped in a fight, or failed)."""
        command = {
            "cmd": "start_run",
            "character": character,
            "seed": str(seed),
            "ascension": ascension,
            "lang": "en",
            "decision_protocol": True,
        }
        if self.act_selection is not None:
            command["act_selection"] = self.act_selection
        if self.closed or self.proc.poll() is not None or self.runs >= RUNS_PER_PROCESS:
            self.close()
            self._start()
        response = self.send(command)
        if response.get("code") == "run_not_ended":
            self.close()
            self._start()
            response = self.send(command)
        self.runs += 1
        if response.get("type") == "error":
            raise ProtocolError(str(response))
        return (
            response
            if response.get("type") == "decision_frame"
            else self.send({"cmd": "advance_to_boundary"})
        )

    def resume(self, save):
        """Resume a run from a continue save written at a map decision
        (`saves.continue_save`): the same state, played on from the map, with the
        engine's `resume_save`. Returns the map decision's frame, as `reset` returns a
        run's first; the process is reused or replaced as `reset` does."""
        command = {"cmd": "resume_save", **resume_fields(save)}
        if self.closed or self.proc.poll() is not None or self.runs >= RUNS_PER_PROCESS:
            self.close()
            self._start()
        reply = self.send(command)
        if reply.get("code") == "run_not_ended":
            self.close()
            self._start()
            reply = self.send(command)
        self.runs += 1
        if reply.get("type") != "resume_installed":
            raise ProtocolError("resume_save: " + str(reply.get("message") or reply))
        return self.send({"cmd": "advance_to_boundary"})

    def resume_fight(self, row):
        """Resume a run at one of its fights from the save written at the fight's first
        decision (`saves.fight_resume_command`): the engine's `resume_fight` installs
        the save at the fight's map point and enters the encounter again. Returns the
        fight's first frame; the process is reused or replaced as `reset` does."""
        command = fight_resume_command(row)
        if self.closed or self.proc.poll() is not None or self.runs >= RUNS_PER_PROCESS:
            self.close()
            self._start()
        reply = self.send(command)
        if reply.get("code") == "run_not_ended":
            self.close()
            self._start()
            reply = self.send(command)
        self.runs += 1
        if reply.get("type") == "error":
            raise ProtocolError("resume_fight: " + str(reply.get("message") or reply))
        return reply if reply.get("type") == "decision_frame" else self.send({"cmd": "advance_to_boundary"})

    def reseed(self, seed):
        """Another future from the run's state now: every random stream of the run
        and its players starts anew from `seed` (an unsigned 64-bit integer); nothing
        public changes, so the frame in progress is still the one to answer. What the
        run rolled up front (the acts' encounters and events, the bosses, the map)
        stays."""
        reply = self.send({"cmd": "reseed", "seed": int(seed)})
        if reply.get("type") != "ok":
            raise ProtocolError("reseed: " + str(reply.get("message") or reply))
        return reply

    def stderr_tail(self, max_bytes=16384):
        """Return bounded native diagnostics before the temporary file closes."""
        try:
            fd = self.stderr.fileno()
            size = os.fstat(fd).st_size
            return os.pread(fd, max_bytes, max(0, size - max_bytes)).decode(
                "utf-8", errors="replace"
            )
        except (OSError, ValueError):
            return ""

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=3)
        self.proc.stdin.close()
        self.proc.stdout.close()
        if threading.current_thread() is not self.reader:
            self.reader.join(timeout=1)
        self.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

class AlphaEngine(CliEngine):
    """Pinned AlphaDefect native game process with length-prefixed public frames."""
    binary_frames = True

    def __init__(self, command=None, *, root=None, timeout=30.0, act_selection="game", privileged=False):
        self.privileged = privileged
        root = Path(root or Path(__file__).resolve().parents[2]).resolve()
        if act_selection != "game":
            raise ValueError("Alpha uses the native game's act selection")
        if command is None:
            dll = root / "alpha_host/bin/Release/net9.0/AlphaHost.dll"
            if not dll.is_file():
                raise FileNotFoundError("Build the v0.114.0 adapter with scripts/build_alpha_host.py")
            command = runtime_command(dll)
        super().__init__(command, root=root, timeout=timeout, act_selection=act_selection)

    def send(self, command):
        if command["cmd"] == "enable_value_boundaries":
            self.record_value_boundaries = True
        if command["cmd"] in {"start_run", "resume_save", "resume_fight"} and getattr(self, "record_value_boundaries", False):
            command = dict(command, value_boundaries=True)
        if self.privileged and command["cmd"] in {"start_run", "resume_save", "resume_fight"}:
            command = dict(command, privileged=True)
        reply = super().send(command)
        if "contract" in reply:
            game = reply["contract"].get("game_assembly_sha256")
            if game != ALPHA_GAME:
                raise ProtocolError(f"Expected v0.114.0 game {ALPHA_GAME}, received {game}")
        return reply

    def checkpoint(self):
        reply = self.send({"cmd": "checkpoint"})
        if reply.get("type") != "map_checkpoint":
            raise ProtocolError("Alpha checkpoint: " + str(reply))
        return reply["save"]

    def value_map(self, save):
        if (
            self.closed
            or self.proc.poll() is not None
            or self.runs >= RUNS_PER_PROCESS
            or self.value_reads >= VALUE_MAPS_PER_PROCESS
        ):
            self.close()
            self._start()
        self.value_reads += 1
        return self.send(dict(cmd="read_value_map", privileged=True, **resume_fields(save)))
