"""Student/teacher trajectory execution with independent T=1 teacher labels."""

from concurrent.futures import Future
from functools import partial
from queue import Empty, Queue
import threading
import time
import torch
from main.encoding.batch import TableBatch, collate
from main.encoding.representation import observation
from main.network.policy import SessionPolicy, Choice, native_choice, native_logs, prepare_decisions
from main.play import wire
from main.play.rollout import precision_context


class StudentBatches:
    def __init__(self, model, vocabulary, limit=16, delay=0.002, *, cleaned_frames=False):
        self.model, self.vocabulary = model, vocabulary
        self.limit, self.delay = limit, delay
        self.queue = Queue()
        self.sent = None
        self.tables = None
        self.observe = (
            partial(observation, cleaned=True, **vocabulary.reading)
            if cleaned_frames
            else None
        )

    def __enter__(self):
        self.worker = threading.Thread(target=self._serve)
        self.worker.start()
        return self

    def __exit__(self, *_):
        self.queue.put(None)
        self.worker.join()
        self.sent = self.tables = None

    def choose(self, frame, *, sample, temperature):
        future = Future()
        self.queue.put((frame, sample, temperature, future))
        return future.result()

    def _serve(self):
        while (first := self.queue.get()) is not None:
            pending = [first]
            deadline = time.monotonic() + self.delay
            while len(pending) < self.limit:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    pending.append(self.queue.get(timeout=remaining))
                except Empty:
                    break
            for sample in (True, False):
                group = [request for request in pending if request[1] == sample]
                if not group:
                    continue
                try:
                    results = self._choose(group, sample)
                except Exception as exc:
                    # A failed pack or forward may have registered only part of a batch.
                    self.sent = self.tables = None
                    for request in group:
                        request[-1].set_exception(exc)
                else:
                    for request, result in zip(group, results, strict=True):
                        request[-1].set_result(result)

    @torch.inference_mode()
    def _choose(self, group, sample):
        frames, _, temperatures, _ = zip(*group)
        observations, decisions = prepare_decisions(
            self.vocabulary, frames, observe=self.observe, tensors=False
        )
        partitions = 8
        batch = decisions.batch
        fits = (
            len(batch.tokens.rows) <= partitions * wire.TOKEN_ROWS // 2
            and sum(len(g.slots) for g in batch.programs) <= partitions * wire.PROGRAM_ROWS // 2
            and all(g.length < (1 << wire.BUCKETS) for g in batch.programs)
        )
        if fits:
            if self.tables is None:
                self.tables = wire.tables(self.model, partitions)
                self.sent = wire.Sent(0, partitions=partitions)
            message = wire.pack(decisions, observations, self.sent)
            decisions, _ = wire.unpack([message], self.tables)
        else:
            decisions.batch = collate(observations, self.vocabulary)
        if not isinstance(decisions.batch, TableBatch):
            batch = decisions.batch
            batch.host_rules = (
                batch.tokens.numbers.numpy()[..., 7].max(axis=-1, initial=0).astype("int64"),
                batch.token_programs.numpy(),
            )
            decisions = decisions.to(self.model.device, pin_host=False)
        with precision_context(self.model, "fp32"):
            slots, selected, base, logs = self.model.choose(
                decisions,
                sample=sample,
                temperature=temperatures,
                distributions=True,
            )
        rows = torch.cat(
            (slots[:, None], selected[:, None], base[:, None], logs), dim=1
        )
        choices = []
        for frame, obs, row in zip(
            frames, observations, rows.cpu().tolist(), strict=True
        ):
            indices, members = obs.candidate_layout(frame["legal"]["candidates"])
            slot, log_prob, base_prob, *distribution = row
            choices.append(Choice(
                native_choice(members[int(slot)], sample), log_prob=log_prob, base_log_prob=base_prob,
                log_probs=native_logs(distribution, indices, members) if sample else None))
        return choices


class LabeledPolicy:
    def __init__(
        self,
        model,
        vocabulary,
        teachers,
        character,
        *,
        student,
        lock=None,
        label_teacher=True,
        student_batches=None,
        overlap_teacher=False,
    ):
        if not student and not label_teacher:
            raise ValueError("Source behavior requires teacher distributions")
        self.policy = SessionPolicy(model, vocabulary)
        self.teachers = teachers
        self.character = character
        self.student = student
        self.label_teacher = label_teacher
        self.student_batches = student_batches
        self.overlap_teacher = overlap_teacher
        self.fight = False
        self.lock = lock or threading.Lock()

    def set_fight(self, fight):
        self.fight = fight

    def reset(self):
        self.policy.reset()

    def choose(self, frame, *, sample=True, temperature=1.0, **kwargs):
        candidates = frame["legal"]["candidates"]
        if len(candidates) == 1:
            return Choice(candidates[0]["candidate_ref"])
        if (
            self.student
            and self.student_batches is not None
            and self.label_teacher
            and self.overlap_teacher
        ):
            self.policy.advance(frame)
            waiting = self.teachers.defer(self.character, frame, fight=self.fight)
            try:
                result = self.student_batches.choose(
                    frame, sample=sample, temperature=temperature
                )
            finally:
                target = waiting()
            result.teacher_log_probs = [target[c["candidate_ref"]] for c in candidates]
            return result
        labels = None
        if self.label_teacher:
            target = self.teachers.score(self.character, frame, fight=self.fight)
            labels = [target[c["candidate_ref"]] for c in candidates]
        if self.student and self.student_batches is not None:
            self.policy.advance(frame)
            result = self.student_batches.choose(
                frame, sample=sample, temperature=temperature
            )
            result.teacher_log_probs = labels
            return result
        with self.lock:
            if self.student:
                with (
                    torch.inference_mode(),
                    precision_context(self.policy.model, "fp32"),
                ):
                    result = self.policy.choose(
                        frame, sample=sample, temperature=temperature
                    )
            else:
                self.policy.advance(frame)
                base = torch.tensor(labels, dtype=torch.float32)
                if not sample:
                    index = int(base.argmax())
                    return Choice(candidates[index]["candidate_ref"], log_prob=base.new_zeros(()),
                                  base_log_prob=base[index], teacher_log_probs=labels)
                distribution = torch.distributions.Categorical(
                    logits=base / temperature
                )
                index = int(distribution.sample())
                result = Choice(
                    candidates[index]["candidate_ref"],
                    log_prob=distribution.log_prob(torch.tensor(index)),
                    base_log_prob=base[index],
                    entropy=distribution.entropy(),
                    log_probs=distribution.logits.tolist(),
                )
        result.teacher_log_probs = labels
        return result
