"""Rounds sampled by several processes around one GPU.

Between two passes of the network a decision costs milliseconds of Python: the
engine's reply is parsed, the journal written, the frame turned into tokens and the
tokens into tensors. In one process all of that shares an interpreter lock with the
thread that runs the network, and the lock, not the GPU or the engines, bounds the
round. Here the engines and that work live in sampling processes. The collecting
process keeps the model: it joins what the processes have packed since its last
pass, chooses for all of it in one pass and sends the choices back. What the entity
encoder makes of a token or program it keeps for the round (`wire`): a sampling process
sends the fields of each only once a round.

A pass takes about as long for one decision as for a hundred, and a decision waits
for the pass under way to end before its own begins. So a round is as fast as the
decisions each pass carries: every engine should be waiting for nothing but the
network, which is why a sampling process is best given a single engine.

Sampling processes are forked: they share the vocabulary with the collecting process
without copying, and never touch its CUDA state. What they pack crosses in the flat
form of `wire`, each decision with the temperature it is drawn at. They stay from round
to round with their engines: an engine process begins its next run without loading
the game again. Between rounds that something else needs the memory for, the engines
can end while the processes stay (`Samplers.rest`). Every run is written where it was played, or handed over compressed
for the wave's shards (`main/play/groups.py`) as it ends; nothing of a round stays in
memory for whatever learns from it.
"""

from collections import Counter, deque
from contextlib import nullcontext
from functools import partial
import gc
import multiprocessing
import os
import queue
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
from multiprocessing.connection import wait

import numpy as np
import torch

from main.network.critic import encode_private, pad_private
from main.network.model import SamplingGraphs
from main.network.policy import Choice, SessionPolicy, native_choice, native_logs, prepare_decisions
from main.env import clock
from main.env.processes import end, end_with, release_memory
from main.data.obs_cache import encode_run_cache
from main.encoding.representation import forget, observation
from main.play import digests
from main.play.fights import handed_records
from main.play.rollout import FULL_RUNS, RolloutRunner, packed_line, play, precision_context
from main.encoding.batch import on_device
from main.play.wire import Sent, SharedBank, pack, tables, unpack

_DEFAULT_UNPACK = unpack


def _pad_private_i32(rows):
    width = max(map(len, rows), default=0)
    if not width:
        return None
    result = np.zeros((len(rows), width, 4), dtype=np.int32)
    for i, row in enumerate(rows):
        if len(row):
            result[i, :len(row)] = row
    return result


def _width(entry):
    """A packed decision's expanded token capacity: the last header width (`wire.unpack`)."""
    return int(entry[1][0][-1])


# A sampling process says something whenever a decision or a run is ready. Silence
# this long is checked against the processes being alive.
SILENCE_SECONDS = 60
# While a pass runs on the GPU, how often the collecting process looks for decisions to
# prepare the next one from, and whether the pass is done.
POLL_SECONDS = 0.001
# Short batch-coalescing window so the fast fused collector packs ~16-20 decisions per pass.
INFER_WAIT_SECONDS = 0.002
INFER_TARGET_BATCH = 48
# What a round's decisions are counted under (`Samplers.channels`): the policy's network,
# which takes every decision, inside fights and outside them.
POLICY = "policy"


def bias_budget(config):
    """Maximum rows times sequence length squared for this network's sampling pass."""
    return 1.2e8 * 96 / max(96, config.layers * config.num_heads)


class _Waiting:
    """The decisions the engines of one sampling process wait for."""

    def __init__(self, connection, send, vocabulary, runner, sent, *, combat_frames=True, keep_obs=False):
        self.connection, self.send = connection, send
        self.vocabulary, self.runner = vocabulary, runner
        self.combat_frames = combat_frames
        self.keep_obs = keep_obs
        self._obs_by_job = {}
        self._priv_by_job = {}
        self._obs_lock = threading.Lock()
        self._observe = partial(_observe, **vocabulary.reading)
        # What this process has sent the collecting process's encoder tables this round.
        self.sent = sent
        self.requests = queue.Queue()

    def take_obs(self, job):
        if not self.keep_obs:
            return None, None
        with self._obs_lock:
            return self._obs_by_job.pop(job, None), self._priv_by_job.pop(job, None)

    def policy(self, job):
        """The policy of one run: `job` says whose decisions they are."""
        session = SessionPolicy(None, self.vocabulary, version=self.runner.version)
        requests = self.requests

        class Remote:
            def reset(self):
                session.reset()

            def choose(self, frame, *, sample=True, temperature=1.0, with_value=False):
                candidates = session.advance(frame)
                # A forced action needs no network, hence no trip to it.
                if len(candidates) == 1:
                    return Choice(candidates[0]["candidate_ref"])
                result = Future()
                with clock.timed("choice_wait"):
                    # Not sampling, the decision takes the most likely action, even in a
                    # round that samples the rest (`RolloutRunner.greedy_fights`).
                    requests.put((job, frame, temperature, not sample, with_value, result))
                    return result.result()

        return Remote()

    def _deliver(self, waiting, observations, chosen, drawn):
        laps = clock.Laps()
        for number, ((_, frame, _, greedy, with_value, result), obs, choice) in enumerate(
                zip(waiting, observations, chosen)):
            slot, log_prob, base = choice[:3]
            row = None if drawn is None else drawn[number]
            if greedy and row is not None:
                slot = int(row.argmax())
                log_prob = base = float(row[slot])
            indices, members = obs.candidate_layout(frame["legal"]["candidates"])
            distribution = None if (row is None or (greedy and not self.combat_frames)) else [
                round(v, 6) for v in native_logs(row, indices, members)]
            result.set_result(Choice(
                native_choice(members[int(slot)], row is not None and not greedy),
                log_prob, base_log_prob=base, log_probs=distribution,
                sampled_value=choice[3] if with_value else None))
        laps("answering")

    def serve(self):
        """Send the decisions that wait, if any, and deliver the choices when they come back."""
        try:
            waiting = [self.requests.get(timeout=0.01)]
        except queue.Empty:
            return
        while True:
            try:
                waiting.append(self.requests.get_nowait())
            except queue.Empty:
                break
        observations, messages = [], []
        laps = clock.Laps()
        for job, frame, temperature, _, with_value, _ in waiting:
            # Fields become tensors in `pack`, of what it sends alone.
            (obs,), decisions = prepare_decisions(self.vocabulary, [frame], observe=self._observe, tensors=False)
            laps("preparing")
            priv = encode_private(frame.get("privileged", ())) if with_value else None
            if self.keep_obs:
                dec_id = frame["routing"]["decision_id"]
                with self._obs_lock:
                    self._obs_by_job.setdefault(job, {})[dec_id] = obs
                    if priv is not None:
                        self._priv_by_job.setdefault(job, {})[dec_id] = priv
            observations.append(obs)
            messages.append((job, pack(decisions, [obs], self.sent), temperature, with_value, priv))
            laps("wire_packing")
        self.send(("decisions", messages))
        laps("sending")
        chosen, drawn = self.connection.recv()
        laps("collector_wait")
        self._deliver(waiting, observations, chosen, drawn)


def _observe(frame, **reading):
    # The frames a policy is asked about are `clean_frame`'s (`RolloutRunner.run`).
    with clock.timed("observation"):
        return observation(frame, cleaned=True, **reading)


def _without_frames(run):
    """A run as its sampling process hands it over: everything but its frames. Each
    macro-action says how many decisions it holds, as the fights of a sampled run do
    already."""
    handed = {key: value for key, value in run.items()
              if key not in ("macros", "environment_actions", "after", "value_boundaries", "bootstrap_frame")}
    handed["macros"] = [
        macro if "steps" not in macro else
        dict({key: value for key, value in macro.items() if key != "steps"},
             branches=sum(not step["forced"] for step in macro["steps"]), decisions=len(macro["steps"]))
        for macro in run["macros"]
    ]
    handed["distributions"] = recorded_distributions(run)
    return handed


def recorded_distributions(run):
    """Whether every decision of a run with a choice kept the distribution it was drawn
    from (`Choice.log_probs`): what an update needs to take them for its reference's."""
    return all("log_probs" in step for macro in run["macros"] if "steps" in macro
               for step in macro["steps"] if not step["forced"])


def _handed(run, layout, *, obs_by_decision=None, priv_by_decision=None, vocabulary=None):
    """What crosses to the collecting process of a run: its summary and, where the
    round keeps the run for training rather than in a file of its own, the run
    compressed as the line it makes in a shard, with what its index row counts."""
    # A segment's continue save goes to the collecting process beside the run, not in
    # the shard line it makes.
    maps = run.pop("map_points", None)
    save = run.pop("save", None)
    # So do its fights' records and entry saves (`fights`), the saves compressed here.
    records = run.pop("fight_records", None)
    handed = _without_frames(run)
    if save is not None:
        handed["save"] = save
    if maps is not None:
        handed["map_points"] = maps
    if records is not None:
        handed["fight_records"] = handed_records(records)
    if not layout["trajectory"]:
        need_cache = obs_by_decision is not None and vocabulary is not None and run.get("status") == "complete"
        step_meta = {} if need_cache else None
        handed.update(_shard_line(run, step_meta=step_meta))
        if need_cache:
            blob = encode_run_cache(
                run, obs_by_decision, vocabulary,
                step_meta=step_meta, priv_by_decision=priv_by_decision,
            )
            if blob is not None:
                handed["obs_cache"] = blob
    return handed


def _shard_line(run, *, step_meta=None):
    """A run, its frames still packed, as the line it makes in a shard, with what its
    index row counts and its line of the wave's digest (`digests`), taken from the
    frames the shard line builds anyway."""
    decisions, steps, unreadable = [], [], []
    current_round = None

    def digest(index, macro, frame):
        nonlocal current_round
        try:
            decisions.append(digests.decision(index, macro, frame))
            shown, drunk = digests.step_info(macro, frame)
            if shown is not None:
                current_round = shown
            steps.append([index, current_round, drunk])
        except ValueError as error:
            # A frame the advantages cannot read: they read the wave's shards and say so there.
            unreadable.append(error)

    line, phases = packed_line(run, digest, step_meta=step_meta)
    with_steps = steps if len(steps) == sum(bool(m.get("steps")) for m in run["macros"]) else None
    return dict(member=line, phases=phases,
                digest=None if unreadable else digests.line(run, decisions, steps=with_steps),
                gae_scalars=digests.gae_line(run),
                stored_steps=sum(len(macro["steps"]) for macro in run["macros"] if "steps" in macro))


def _sample(connection, inherited, collector, engine_factory, model, vocabulary, taken, count, process):
    """Sampling process number `process`: round after round, its `count` engines play
    the jobs they take, each engine one run after another."""
    status = 1
    sending = threading.Lock()
    engines = [None] * count

    def send(message):
        # Engine threads report their runs on the connection the decisions go out on.
        with sending:
            connection.send(message)

    try:
        # The process leads a group with its engines, so that the collecting process can
        # end them together when it stops early.
        os.setsid()
        end_with(collector)
        from main.learn.loader import _forget_server
        _forget_server()
        for other in inherited:
            other.close()
        # The parent's intra-op pool does not survive the fork; packing needs none.
        torch.set_num_threads(1)
        sent, sent_key = None, None
        shared_epoch, shared_tokens, shared_programs = 0, None, None
        while True:
            try:
                message = connection.recv()
            except EOFError:
                # The collecting process has no more rounds.
                break
            if message is None:
                # A rest (`Samplers.rest`): the engines end, the process stays.
                for slot, engine in enumerate(engines):
                    if engine is not None and hasattr(engine, "close"):
                        engine.close()
                    engines[slot] = None
                sent, sent_key = None, None
                shared_epoch, shared_tokens, shared_programs = 0, None, None
                forget()
                release_memory()
                send(("rested", None))
                continue
            settings, digest, tables_epoch, jobs, sample, layout, shared_payload = message
            if shared_payload is not None:
                shared_epoch, shared_tokens, shared_programs = shared_payload
            # Where this process's time goes in the round (`_Timing`).
            began = clock.totals()
            runner = RolloutRunner(model, vocabulary, **settings)
            # Hashed once by the collecting process, not here from weights that are
            # not this process's to read.
            runner._digest = digest
            # Reuse the encoder tables across waves that share the same policy weights, precision and table epoch.
            key = (digest, settings["precision"], tables_epoch, shared_epoch)
            if sent is None or sent_key != key:
                sent, sent_key = Sent(
                    process, shared_tokens=shared_tokens, shared_programs=shared_programs
                ), key
            waiting = _Waiting(connection, send, vocabulary, runner, sent,
                               combat_frames=layout.get("combat_frames", True),
                               keep_obs=not layout["trajectory"])
            finished = []

            def work(slot):
                while True:
                    with taken.get_lock():
                        index = taken.value
                        taken.value += 1
                    if index >= len(jobs):
                        return
                    obs_map = priv_map = None
                    try:
                        with clock.timed("playing"):
                            if engines[slot] is None:
                                engines[slot] = engine_factory()
                            run = play(engines[slot], runner, jobs[index], sample=sample,
                                       policy=waiting.policy(index), **layout)
                    finally:
                        obs_map, priv_map = waiting.take_obs(index)
                    with clock.timed("handing_over"):
                        handed = _handed(
                            run, layout, obs_by_decision=obs_map,
                            priv_by_decision=priv_map, vocabulary=vocabulary,
                        )
                    send(("run", (index, handed)))
                    finished.append(index)

            # No `with`: after a failure the engine threads wait for choices that will
            # not come, and the process must leave without them.
            short_segments = bool(jobs and isinstance(jobs[0][1], dict) and jobs[0][1].get("until_fight_end"))
            release_every = 8 if short_segments else 1
            since_release = 0
            pool = ThreadPoolExecutor(max_workers=count, thread_name_prefix="engine")
            working = [pool.submit(work, slot) for slot in range(count)]
            while working:
                waiting.serve()
                if finished:
                    # A run leaves its frames and what parsing cached of it: tens of
                    # megabytes that this process would otherwise keep, like every
                    # other sampling process, for as long as it lives.
                    since_release += len(finished)
                    finished.clear()
                    if since_release >= release_every:
                        since_release = 0
                        with clock.timed("releasing"):
                            forget()
                            release_memory()
                for future in [future for future in working if future.done()]:
                    future.result()
                    working.remove(future)
            pool.shutdown()
            # Nothing of the round is held between rounds.
            forget()
            release_memory()
            send(("done", clock.since(began)))
        status = 0
    except BaseException:
        try:
            send(("error", traceback.format_exc()))
        except OSError:
            # The collecting process has gone: there is nobody left to tell.
            pass
    finally:
        # The model this process inherited is not its own to release. Its engines end
        # with its process group.
        os._exit(status)


class _Pass:
    """A pass of the network on its way (`Samplers._launch`): the processes it answers, how
    many decisions it carries, its choices on their way to pinned host memory, and the event
    that says they are there (None: they are)."""

    def __init__(self, asked, count, host, event, sample, scalar_columns, backing=None):
        self.asked, self.count, self.host, self.event, self.sample = asked, count, host, event, sample
        self.scalar_columns = scalar_columns
        self.backing = backing

    def done(self):
        return self.event is None or self.event.query()


class _Timing:
    """The collecting process's account of one round, and the sampling processes'."""

    def __init__(self):
        self.started = time.monotonic()
        self.seconds = 0.0
        self.passes = self.decisions = 0
        self.waiting = self.unpacking = self.choosing = self.sending = 0.0
        # By `clock` name: the collecting process's own, and the sampling processes' summed.
        self.collecting, self.sampling = {}, {}

    def sampled(self, totals):
        """Add a sampling process's account of the round (`clock.since`)."""
        for name, (seconds, count) in totals.items():
            before = self.sampling.get(name, (0.0, 0))
            self.sampling[name] = (before[0] + seconds, before[1] + count)

    def _parts(self, totals):
        return {name: dict(seconds=round(seconds, 3), count=count,
                           ms_per_decision=round(1000 * seconds / self.decisions, 3) if self.decisions else None)
                for name, (seconds, count) in sorted(totals.items())}

    def report(self):
        accounted = self.waiting + self.unpacking + self.choosing + self.sending
        return dict(
            seconds=round(self.seconds, 3), passes=self.passes, decisions=self.decisions,
            decisions_per_pass=round(self.decisions / self.passes, 3) if self.passes else None,
            decisions_per_second=round(self.decisions / self.seconds, 3) if self.seconds else None,
            seconds_per_pass=round(self.seconds / self.passes, 6) if self.passes else None,
            waiting_seconds=round(self.waiting, 3), unpacking_seconds=round(self.unpacking, 3),
            choosing_seconds=round(self.choosing, 3), sending_seconds=round(self.sending, 3),
            other_seconds=round(max(self.seconds - accounted, 0.0), 3),
            collecting=self._parts(self.collecting), sampling=self._parts(self.sampling))


class Samplers:
    """Sampling processes holding `engines` engines between them, for the rounds of
    one model and vocabulary. `processes` of them, at most one per engine."""

    def __init__(self, engine_factory, model, vocabulary, *, engines, processes=None, bias_budget=None):
        processes = engines if processes is None else processes
        if type(engines) is not int or type(processes) is not int or min(engines, processes) < 1:
            raise ValueError("Sampling needs positive numbers of engines and processes")
        self.model, self.vocabulary = model, vocabulary
        self.engines = engines
        # The most rows × width² one pass may hold (`_answer`), or no bound.
        self.bias_budget = bias_budget
        # A round's decisions by the channel that took them, and how often a pass was split.
        self.channels, self.split = Counter(), Counter()
        # Where the collecting process's time went in the last round (`timing`).
        self._timing = _Timing()
        # The encoder's output for what the processes have sent, during a round (`wire`).
        self._tables = None
        self._tables_key = None
        self._tables_epoch = 0
        self._shared_bank = SharedBank()
        self._sent_shared_epoch = 0
        self._unpack_pool = None
        self._readback_pool = deque()
        processes = min(processes, engines)
        context = multiprocessing.get_context("fork")
        self.taken = context.Value("i", 0)
        self.samplers, self.connections = [], []
        # A collection in a sampling process would write to every object it inherits
        # and so copy it: what exists now is set aside from the collector.
        gc.collect()
        gc.freeze()
        try:
            for index in range(processes):
                ours, theirs = context.Pipe()
                process = context.Process(target=_sample, args=(
                    theirs, [*self.connections, ours], os.getpid(), engine_factory, model,
                    vocabulary, self.taken, engines // processes + (index < engines % processes), index))
                process.start()
                theirs.close()
                self.samplers.append(process)
                self.connections.append(ours)
        except BaseException:
            self.close()
            raise
        finally:
            gc.unfreeze()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def rest(self):
        """End the engines and keep the processes, until the next round starts the
        engines again. A process forked once, before anything is trained, can serve
        every round: one forked later inherits the trainer's heap, whose free gaps it
        fills page by page with copies of its own."""
        if not self.samplers:
            return
        self._tables = self._tables_key = None
        self._sent_shared_epoch = 0
        try:
            for connection in self.connections:
                connection.send(None)
            for index, connection in enumerate(self.connections):
                kind, value = connection.recv()
                if kind == "error":
                    raise RuntimeError("Sampling process failed:\n" + value)
                if kind != "rested":
                    raise RuntimeError(f"Sampling process {index} answered a rest with {kind}")
        except EOFError:
            self.close()
            raise RuntimeError("A sampling process exited while its engines were ending") from None
        except BaseException:
            self.close()
            raise

    def clear_tables(self):
        """Release cached device encoder tables between rounds while keeping engines warm."""
        self._tables = self._tables_key = None
        self._tables_epoch += 1

    def close(self):
        """End the processes and their engines."""
        if self._unpack_pool is not None:
            self._unpack_pool.shutdown(wait=True)
            self._unpack_pool = None
        self._tables = self._tables_key = None
        self._sent_shared_epoch = 0
        for connection in self.connections:
            connection.close()
        end(self.samplers)
        self.samplers, self.connections = [], []

    def collect(self, runner, jobs, *, sample=True, on_run=None, layout=None):
        """Play `jobs`, each written where and as `rollout.play` writes it under
        `layout` (`rollout.FULL_RUNS` unless told otherwise). Returns the runs without
        their frames, in the order of the jobs; `on_run(job index, run)` is told of
        each as it arrives. A failure ends the processes: there is no telling what
        their engines are in the middle of."""
        if runner.model is not self.model or runner.vocabulary is not self.vocabulary:
            raise ValueError("The round's model and vocabulary differ from the sampling processes'")
        if not self.samplers:
            raise RuntimeError("The sampling processes have ended")
        prev_threads = torch.get_num_threads()
        if prev_threads > 1:
            torch.set_num_threads(1)
        try:
            # AMP releases its cached linear weights on leaving the outermost
            # scope. A disabled outer scope keeps the copies for this round
            # while _launch enables BF16 only for individual passes.
            scope = nullcontext()
            if (runner.precision == "bf16" and self.model.device.type == "cuda"
                    and not torch.is_autocast_enabled("cuda")):
                scope = torch.autocast("cuda", enabled=False)
            with scope:
                return self._collect(runner, jobs, sample, on_run, FULL_RUNS if layout is None else dict(layout))
        except BaseException:
            self.close()
            raise
        finally:
            if prev_threads > 1:
                torch.set_num_threads(prev_threads)

    def _collect(self, runner, jobs, sample, on_run, layout):
        self.model.eval()
        if hasattr(self.model, "graphed"):
            self.model.graphed(min(self.engines, len(jobs)) <= SamplingGraphs.MAX_ROWS)
        self.taken.value = 0
        self.channels.clear()
        self.split.clear()
        # Reuse encoder tables across waves with the same policy digest, precision, table epoch and shared bank epoch.
        shared_epoch = self._shared_bank.epoch
        key = (runner.digest, runner.precision, self._tables_epoch, shared_epoch)
        if self._tables is None or self._tables_key != key:
            self._tables = tables(
                self.model, len(self.samplers),
                shared_bank=self._shared_bank if shared_epoch else None,
            )
            self._tables_key = key
        shared_payload = None
        if shared_epoch != self._sent_shared_epoch:
            shared_payload = self._shared_bank.payload()
            self._sent_shared_epoch = shared_epoch
        settings = {name: getattr(runner, name) for name in (
            "precision", "version", "max_steps", "max_fight_steps", "timeout", "ascension", "temperatures",
            "greedy_fights", "record_outside_values", "two_chain", "value_boundaries", "reward_version", "iteration")}
        for connection in self.connections:
            connection.send((settings, runner.digest, self._tables_epoch, jobs, sample, layout, shared_payload))
        active = dict(enumerate(self.connections))
        completed = 0
        summaries = [None] * len(jobs)
        timing = self._timing = _Timing()
        began = clock.totals()
        # Passes launched and not yet answered, oldest first: the next pass is prepared and
        # launched while the GPU still runs the one before (`_launch`, `_finish`).
        pending = deque()

        def settle():
            # Answer the passes the GPU is done with: their processes go on at once, also
            # in the middle of preparing the next pass (`_launch`).
            while pending and pending[0].done():
                self._finish(pending.popleft())

        while active or pending:
            settle()
            ready = []
            if active:
                waited = time.monotonic()
                connections = list(active.values())
                if pending:
                    # Take what becomes ready while the GPU works; answer the pass once it
                    # is done if nothing does.
                    ready = wait(connections, timeout=0)
                    while not ready and not pending[0].done():
                        ready = wait(connections, timeout=POLL_SECONDS)
                else:
                    ready = wait(connections, timeout=SILENCE_SECONDS)
                timing.waiting += time.monotonic() - waited
            if not ready and not pending:
                # A process that died without its last word would be waited for forever.
                dead = [index for index in active if not self.samplers[index].is_alive()]
                if dead:
                    raise RuntimeError(f"Sampling process {dead[0]} exited without finishing")
                continue
            asked = []
            seen_connections = set()
            single_engine = self.engines == len(self.samplers)

            def _drain(conns):
                nonlocal completed
                for connection in conns:
                    if connection in seen_connections:
                        continue
                    index = next((i for i, c in active.items() if c is connection), None)
                    if index is None:
                        continue
                    try:
                        # Connection was just reported ready by wait(): read first message
                        # directly without a redundant poll(). A single-engine worker blocks
                        # immediately after sending "decisions", so break without polling again.
                        first = True
                        while index in active and (first or connection.poll()):
                            first = False
                            kind, value = connection.recv()
                            if kind == "decisions":
                                asked.append((connection, value))
                                seen_connections.add(connection)
                                if single_engine:
                                    break
                            elif kind == "run":
                                job, run = value
                                completed += 1
                                if self._shared_bank.needs_more() and run.get("obs_cache"):
                                    self._shared_bank.harvest_obs_cache(run["obs_cache"], self.vocabulary)
                                if on_run:
                                    on_run(job, run)
                                # The shard line, obs-cache and fights' saves went to `on_run`'s
                                # writer; a round of thousands of segments is not held here whole.
                                summaries[job] = {
                                    key: v for key, v in run.items()
                                    if key not in ("member", "fight_records", "obs_cache")
                                }
                            elif kind == "error":
                                raise RuntimeError("Sampling process failed:\n" + value)
                            else:
                                # Done with the round, with where its time went.
                                timing.sampled(value)
                                del active[index]
                    except EOFError:
                        raise RuntimeError(f"Sampling process {index} exited without finishing") from None

            _drain(ready)
            if asked and INFER_WAIT_SECONDS > 0 and self.model.device.type == "cuda":
                target = min(INFER_TARGET_BATCH, self.engines)
                deadline = time.monotonic() + INFER_WAIT_SECONDS
                while sum(len(entries) for _, entries in asked) < target:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    others = [c for c in active.values() if c not in seen_connections]
                    if not others:
                        break
                    settle()
                    more = wait(others, timeout=remaining)
                    if not more:
                        break
                    _drain(more)
            if asked:
                self._answer(runner, asked, sample, pending)
            # Every pass but the one just launched is answered: by now the GPU has it done,
            # or is about to.
            while len(pending) > (1 if asked else 0):
                self._finish(pending.popleft())
        timing.seconds = time.monotonic() - timing.started
        timing.collecting = clock.since(began)
        return summaries

    @property
    def timing(self):
        """Where the collecting process's time went in the last round: how many passes
        of the network it made, the decisions they carried, and the seconds spent
        waiting for the sampling processes, unpacking their decisions, choosing (the
        pass and the copy of its choices back to the host) and sending the choices.
        `collecting` splits the passes by `clock` name (the host's time at each stage of
        the network, `network_*`, and the wait for its choices, `readback`); `sampling`
        is where the sampling processes' time went, summed over them, so that its
        milliseconds per decision are what each decision cost the process that played it
        (`docs/implementation/play.md`)."""
        return self._timing.report()

    def _answer(self, runner, asked, sample, pending):
        """Launch the passes that answer the processes asking, counting their decisions;
        appends them to `pending` for `_finish`. With a `bias_budget` they are answered in passes of at
        most that many rows × width², the widest last: a pass's relation biases are every
        global layer's [rows, heads, width, width] at once, and one state of some 600 tokens
        would widen every row of its pass. A process's decisions stay in one pass, since it
        waits for one answer."""
        self.channels[POLICY] += sum(len(entries) for _, entries in asked)
        if self.bias_budget is None:
            pending.append(self._launch(runner, asked, sample, pending))
            return
        passes, current, rows, widest = [], [], 0, 0
        for item in sorted(asked, key=lambda item: max(map(_width, item[1]), default=0)):
            wide = max(map(_width, item[1]), default=0)
            if current and (rows + len(item[1])) * max(widest, wide) ** 2 > self.bias_budget:
                passes.append(current)
                current, rows, widest = [], 0, 0
            current.append(item)
            rows, widest = rows + len(item[1]), max(widest, wide)
        passes.append(current)
        if len(passes) > 1:
            self.split["passes"] += 1
            self.split["widest"] = max(self.split["widest"], widest)
        for part in passes:
            pending.append(self._launch(runner, part, sample, pending))

    def _prepare(self, tagged, stream=None):
        with torch.cuda.stream(stream) if stream is not None else nullcontext():
            msgs = [entry[1] for entry in tagged]
            temps = [entry[2] for entry in tagged]
            unit_temp = all(t == 1.0 for t in temps)
            requested = [row for row, entry in enumerate(tagged) if entry[3]]
            all_values = bool(requested) and len(requested) == len(tagged)
            if unpack is _DEFAULT_UNPACK:
                extra = {}
                if not unit_temp:
                    extra["temperatures"] = np.asarray(temps, dtype=np.float32)
                if requested:
                    # Pad private for all rows whenever any row requests a value so even mixed
                    # multi-step passes (1 row without value) stay inside the fused Mega-Graph.
                    # Workers ignore choice[3] whenever with_value is False.
                    all_values = True
                    priv_rows = [entry[4] if entry[3] and entry[4] is not None else () for entry in tagged]
                    priv_np = _pad_private_i32(priv_rows)
                    if priv_np is not None:
                        extra["private"] = priv_np
                decisions, unregistered, moved = unpack(msgs, self._tables, extra=extra)
                temperatures = 1.0 if unit_temp else moved["temperatures"]
                value_rows = None
                private = moved.get("private")
                return decisions, unregistered, temperatures, requested, all_values, value_rows, private, True
            decisions, unregistered = unpack(msgs, self._tables)
            temperatures = 1.0 if unit_temp else torch.tensor(temps, dtype=torch.float32)
            value_rows = torch.tensor(requested) if requested else None
            private = pad_private([tagged[i][4] for i in requested])
            return decisions, unregistered, temperatures, requested, all_values, value_rows, private, False

    def _launch(self, runner, asked, sample, pending):
        """Launch one pass of the network for the decisions of several sampling processes:
        prepare its inputs while the main thread returns the previous pass to its processes."""
        timing = self._timing
        tagged = [entry for _, entries in asked for entry in entries]
        network = self.model
        started = time.monotonic()
        if pending and network.device.type == "cuda":
            if self._unpack_pool is None:
                self._unpack_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="unpack")
            # unpack enqueues device operations on the same stream as choose.
            stream = torch.cuda.current_stream(network.device)
            future = self._unpack_pool.submit(self._prepare, tagged, stream)
            while pending:
                if len(pending) > 1 or pending[0].done():
                    # _finish accounts for readback and sending itself.
                    timing.unpacking += time.monotonic() - started
                    self._finish(pending.popleft())
                    started = time.monotonic()
                elif future.done():
                    break
                else:
                    wait_futures([future], timeout=POLL_SECONDS)
            prepared = future.result()
        else:
            prepared = self._prepare(tagged)
        decisions, unregistered, temperatures, requested, all_values, value_rows, private, extras_on_dev = prepared
        self.vocabulary.report(unregistered)
        unpacked = time.monotonic()
        timing.unpacking += unpacked - started
        with torch.inference_mode(), precision_context(network, runner.precision):
            if not extras_on_dev:
                if isinstance(temperatures, torch.Tensor):
                    temperatures = on_device(temperatures, network.device)
                if requested and value_rows is not None:
                    value_rows = on_device(value_rows, network.device)
                if private is not None:
                    private = on_device(private, network.device)
            # Whether a value row is in combat, from the host's flags: asking the device would
            # make the host wait for the pass so far (one decision a message, so rows are entries).
            host_in_combat = decisions.batch.host_in_combat
            if requested and host_in_combat is not None:
                value_any_combat = bool(host_in_combat.any()) if all_values else bool(host_in_combat[requested].any())
            else:
                value_any_combat = None
            if hasattr(network, "choose_table"):
                table, scalar_cols = network.choose_table(
                    decisions, sample=sample, distributions=sample, temperature=temperatures,
                    value_rows=value_rows, value_private=private,
                    value_any_combat=value_any_combat, all_values=all_values,
                )
            else:
                chosen = network.choose(
                    decisions, sample=sample, distributions=sample, temperature=temperatures,
                    value_rows=value_rows if not all_values else (
                        value_rows if value_rows is not None else torch.arange(len(tagged), device=network.device)
                    ),
                    value_private=private, value_any_combat=value_any_combat,
                )
                columns = [column.float().unsqueeze(1) for column in chosen[:3]]
                if requested:
                    if all_values:
                        columns.append(chosen[-1].float().unsqueeze(1))
                    else:
                        values = chosen[1].new_zeros(len(tagged), dtype=torch.float32)
                        values.index_copy_(0, value_rows, chosen[-1].float())
                        columns.append(values.unsqueeze(1))
                table = torch.cat(columns + [chosen[3].float()] if sample else columns, dim=1)
                scalar_cols = len(columns)
            backing = None
            if table.is_cuda:
                r_rows, r_cols = table.shape
                numel = r_rows * r_cols
                table_c = table.contiguous()
                host_buf = event = None
                for i in range(len(self._readback_pool)):
                    cand, cand_ev = self._readback_pool[i]
                    if cand.numel() >= numel and cand.dtype == table_c.dtype:
                        del self._readback_pool[i]
                        host_buf, event = cand, cand_ev
                        break
                if host_buf is None:
                    cap = max(8192, 1 << (numel - 1).bit_length())
                    with torch.inference_mode(False):
                        host_buf = torch.empty((cap,), dtype=table_c.dtype, pin_memory=True)
                    event = torch.cuda.Event()
                # Contiguous 1D-viewed pinned host slice + contiguous source guarantees true
                # async cudaMemcpyAsync without implicit GPU synchronization.
                host = host_buf[:numel].view(r_rows, r_cols)
                host.copy_(table_c, non_blocking=True)
                event.record(torch.cuda.current_stream(table_c.device))
                backing = (host_buf, event)
            else:
                host, event = table, None
        timing.choosing += time.monotonic() - unpacked
        return _Pass(asked, len(tagged), host, event, sample, scalar_cols, backing=backing)

    def _finish(self, launched):
        """Answer the processes of a launched pass once its choices are on the host."""
        timing = self._timing
        waited = time.monotonic()
        with clock.timed("readback"):
            if launched.event is not None:
                launched.event.synchronize()
            table = launched.host.numpy()
        chose = time.monotonic()
        timing.choosing += chose - waited
        columns = launched.scalar_columns
        rows = table[:, :columns].tolist()
        drawn = table[:, columns:] if launched.sample else None
        start = 0
        for connection, entries in launched.asked:
            end = start + len(entries)
            connection.send((rows[start:end], None if drawn is None else drawn[start:end]))
            start = end
        if launched.backing is not None and len(self._readback_pool) < 8:
            self._readback_pool.append(launched.backing)
        timing.passes += 1
        timing.decisions += launched.count
        timing.sending += time.monotonic() - chose
