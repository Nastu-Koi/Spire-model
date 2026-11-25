"""Run complete distillation trajectories in CPU processes with shared inference."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import chain
import multiprocessing
import threading
from types import SimpleNamespace

import orjson
import torch

from main.env.engine import AlphaEngine
from main.env.protocol import ProtocolError
from main.learn.distillation import LabeledPolicy, StudentBatches
from main.network.policy import Choice
from main.play.rollout import RolloutRunner, numeric_backend
from main.play.sampling import _handed


def receive(pipe):
    if not pipe.poll(150):
        raise TimeoutError("Sampling process response timed out")
    return pipe.recv()


class RemotePolicy(LabeledPolicy):
    def __init__(self, pipe, character, student):
        super().__init__(None, None, self, character, student=student)
        self.pipe = pipe

    def request(self, kind, frame, sample=True, temperature=1.0):
        episode = frame["routing"]["episode_id"]
        refs = [candidate["candidate_ref"] for candidate in frame["legal"]["candidates"]]
        self.pipe.send((kind, (self.fight, sample, temperature, orjson.dumps({k: v for k, v in frame.items() if k != "privileged"}), episode, refs)))
        ok, result = receive(self.pipe)
        if not ok:
            raise ProtocolError(result)
        return result

    def score(self, character, frame, *, fight):
        return self.request("teacher", frame)

    def choose(self, frame, *, sample=True, temperature=1.0, **kwargs):
        candidates = frame["legal"]["candidates"]
        if len(candidates) == 1:
            return Choice(candidates[0]["candidate_ref"])
        if not self.student:
            return super().choose(frame, sample=sample, temperature=temperature, **kwargs)
        self.policy.advance(frame)
        return self.request("student", frame, sample, temperature)


def rollout_lane(pipe, settings, digest, vocabulary_hash, backend):
    model = SimpleNamespace(eval=lambda: None, device=torch.device(backend["device"]),
                            config=SimpleNamespace(backend=backend["attention"], encoder_precision=backend.get("encoder_precision", "inherit")))
    settings = dict(settings)
    private_value = settings.pop("private_value", False)
    runner = RolloutRunner(model, SimpleNamespace(digest=vocabulary_hash), **settings)
    runner._digest = digest
    engine = None
    try:
        while (job := receive(pipe)) is not None:
            character, seed, student, sample = job
            group = f"{character}:{seed}"
            run_id = f"{group}:run"
            if engine is None:
                try:
                    engine = AlphaEngine(privileged=private_value)
                except (OSError, ProtocolError) as exc:
                    run = dict(run_id=run_id, group=group, character=character, seed=seed,
                               iteration=runner.iteration, ascension=runner.ascension,
                               policy_digest=digest, status="error", error=f"engine_start: {exc}", macros=[])
            if engine is not None:
                run = runner.run(engine, character, seed, run_id=run_id, group=group,
                                 sample=sample, packed=True, until_act=4,
                                 _policy=RemotePolicy(pipe, character, student))
                if run["status"] != "complete":
                    run["engine_stderr"] = engine.stderr_tail()
                    engine.close()
                    engine = None
            run.setdefault("run_id", run_id)
            run.setdefault("outcome", None)
            run["numeric_backend"] = backend
            run["behavior"] = "student" if student else "source"
            pipe.send(("run", _handed(run, {"trajectory": False})))
    finally:
        if engine is not None:
            engine.close()


def guarded_rollout_lane(pipe, settings, digest, vocabulary_hash, backend):
    try:
        rollout_lane(pipe, settings, digest, vocabulary_hash, backend)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


def launch_lanes(pipes, settings, digest, vocabulary_hash, backend):
    torch.set_num_threads(1)
    with ThreadPoolExecutor(max_workers=len(pipes)) as pool:
        work = [pool.submit(guarded_rollout_lane, pipe, settings, digest, vocabulary_hash, backend) for pipe in pipes]
        for future in work:
            future.result()


def serve_lane(pipe, next_job, teachers, student_batches, write_run):
    try:
        while (job := next_job()) is not None:
            character = job[0]
            pipe.send(job)
            while True:
                kind, data = receive(pipe)
                if kind == "run":
                    write_run(data)
                    break
                if kind == "error":
                    raise RuntimeError(data)
                fight, sample, temperature, blob, episode, refs = data
                teacher_frame = {
                    "routing": {"episode_id": episode},
                    "legal": {"candidates": [{"candidate_ref": ref} for ref in refs]},
                    "_public_blob": blob,
                }
                try:
                    if kind == "teacher":
                        result = teachers.score(character, teacher_frame, fight=fight)
                    elif kind == "student":
                        ready = teachers.defer(character, teacher_frame, fight=fight)
                        try:
                            result = student_batches.choose(orjson.loads(blob), sample=sample, temperature=temperature)
                        finally:
                            target = ready()
                        result.teacher_log_probs = [target[ref] for ref in refs]
                    else:
                        raise ValueError(f"Unknown sampling request: {kind}")
                except Exception as exc:
                    pipe.send((False, f"{type(exc).__name__}: {exc}"))
                else:
                    pipe.send((True, result))
        pipe.send(None)
    finally:
        pipe.close()


def stop_process(process):
    process.join(5)
    if process.is_alive():
        process.terminate()
        process.join(5)
    if process.is_alive():
        process.kill()
        process.join()


def collect(learner, teachers, jobs, number, digest, workers, on_run, *, greedy_teacher=False, private_value=False):
    """Collect the unsampled jobs while the parent owns the durable shard writers."""
    jobs = iter(jobs)
    job_lock, write_lock = threading.Lock(), threading.Lock()

    def next_job():
        with job_lock:
            job = next(jobs, None)
            if job is None:
                return None
            character, seed, index = job
            student = number > 1 and index % 2 == 1
            return character, seed, student, student or not greedy_teacher

    def write_run(run):
        with write_lock:
            on_run(run, run["behavior"] == "student")

    settings = dict(
        private_value=private_value, value_boundaries=private_value, precision="fp32", version=learner.policy_version,
        ascension=learner.config.ascension, temperatures=learner.config.temperatures,
        iteration=number,
    )
    workers = max(1, workers)
    processes = min(48, workers)
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload(["main.play.rollout", "main.play.sampling"])
    backend = numeric_backend(learner.model)
    with ExitStack() as lanes:
        groups = []
        for group in range(processes):
            count = workers // processes + (group < workers % processes)
            parents, children = zip(*(context.Pipe() for _ in range(count)))
            process = context.Process(target=launch_lanes, args=(
                children, settings, digest, learner.vocabulary.digest, backend,
            ))
            try:
                process.start()
            finally:
                for child in children:
                    child.close()
            lanes.callback(stop_process, process)
            for parent in parents:
                lanes.callback(parent.close)
            groups.append(parents)
        with StudentBatches(learner.model, learner.vocabulary, limit=min(workers, 16),
                            cleaned_frames=True) as student_batches:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                active = [pool.submit(serve_lane, pipe, next_job, teachers, student_batches, write_run)
                          for pipe in chain.from_iterable(groups)]
                for future in active:
                    future.result()
