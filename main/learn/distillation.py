"""Student/teacher trajectory execution with independent T=1 teacher labels."""

import threading
import torch
from main.network.policy import SessionPolicy, Choice
from main.play.rollout import precision_context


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
    ):
        if not student and not label_teacher:
            raise ValueError("Source behavior requires teacher distributions")
        self.policy = SessionPolicy(model, vocabulary)
        self.teachers = teachers
        self.character = character
        self.student = student
        self.label_teacher = label_teacher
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
        labels = None
        if self.label_teacher:
            target = self.teachers.score(self.character, frame, fight=self.fight)
            labels = [target[c["candidate_ref"]] for c in candidates]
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
                distribution = torch.distributions.Categorical(
                    logits=base / temperature
                )
                index = int(distribution.sample()) if sample else int(base.argmax())
                result = Choice(
                    candidates[index]["candidate_ref"],
                    log_prob=distribution.log_prob(torch.tensor(index)),
                    base_log_prob=base[index],
                    entropy=distribution.entropy(),
                    log_probs=distribution.logits.tolist(),
                )
        result.teacher_log_probs = labels
        return result
