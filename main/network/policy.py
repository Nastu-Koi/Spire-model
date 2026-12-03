"""The same stateless evaluator serves rollout, deployment and differentiable replay.

Every decision is scored from its own observation;
multi-select progress is part of that observation, so sessions only cache the
encoding of an unchanged frame and enforce fresh state versions.
"""

import math
import numpy as np
from dataclasses import dataclass
from functools import partial

import torch

from main.encoding.batch import Batch, Packed, collate
from main.env.protocol import ProtocolError, segment_key
from main.env.control import is_policy_frame
from main.encoding.representation import observation


@dataclass
class Choice:
    candidate_ref: str
    log_prob: torch.Tensor | None = None  # at the temperature it was drawn at
    entropy: torch.Tensor | None = None
    ranking: list[dict] | None = None
    base_log_prob: torch.Tensor | float | None = None  # at temperature 1
    # Every legal candidate's log-probability at the temperature it was drawn at, in the
    # frame's order: the distribution it was drawn from.
    log_probs: list[float] | None = None
    teacher_log_probs: list[float] | None = None
    sampled_value: float | None = None


class SessionPolicy:
    def __init__(self, model, vocabulary, *, version=0):
        self.model, self.vocabulary, self.version = model, vocabulary, version
        self.reset()

    def reset(self):
        self.segment = None
        self.cache_key = None
        self.encoded = None
        self.precision = None
        self.last_state_version = None

    def advance(self, frame):
        """Enter the next decision of the session; returns its legal candidates."""
        segment = segment_key(frame)
        if self.segment != segment:
            self.reset()
            self.segment = segment
        state_version = frame["routing"]["state_version"]
        if (
            self.last_state_version is not None
            and state_version <= self.last_state_version
        ):
            raise ProtocolError(
                "Decisions require a fresh state/prefix version after each action"
            )
        self.last_state_version = state_version
        return frame["legal"]["candidates"]

    def choose(
        self, frame, *, teacher=None, sample=True, top_k=0, pad_to=None, temperature=1.0,
        with_value=False,
    ):
        choice = choose_batch(
            [self],
            [frame],
            teachers=[teacher],
            sample=sample,
            top_k=top_k,
            pad_to=pad_to,
            temperature=temperature,
        )[0]
        if with_value and choice.log_prob is not None:
            with torch.no_grad():
                from main.network.critic import pack_private
                state = self.encoded.hidden[:1]
                private = pack_private([frame])
                phase = torch.tensor([self.encoded.observation.in_combat], device=state.device)
                choice.sampled_value = self.model.value_from_state(state, phase, private.to(state.device) if private is not None else None).item()
        return choice


def _precision(model):
    return (
        model.device.type,
        torch.is_autocast_enabled(model.device.type),
        str(torch.get_autocast_dtype(model.device.type)),
        model.config.backend,
        model.config.encoder_precision,
        model.config.split_phase_heads,
    )


def native_choice(members, sample):
    """The native copy executed for a group; stochastic draws are uniform within it."""
    i = int(torch.randint(len(members), ()).item()) if sample and len(members) > 1 else 0
    return members[i]["candidate_ref"]


def native_logs(logs, indices, members):
    if all(len(members[i]) == 1 for i in indices):
        return [float(logs[i]) for i in indices]
    return [float(logs[i]) - math.log(len(members[i])) for i in indices]


def group_logs(indices, values, width):
    row = [-math.inf] * width
    for i, value in zip(indices, values, strict=True):
        row[i] = value if row[i] == -math.inf else float(np.logaddexp(row[i], value))
    return row


def choose_batch(
    policies,
    frames,
    *,
    teachers=None,
    sample=True,
    top_k=0,
    pad_to=None,
    temperature=1.0,
):
    """Choose one action for each independent session with one model batch.

    Forced actions bypass the model. Probabilities are those of the scores
    divided by `temperature`.
    """
    policies, frames = list(policies), list(frames)
    if len(policies) != len(frames):
        raise ValueError("Policies and frames must have the same length")
    if len({id(policy) for policy in policies}) != len(policies):
        raise ValueError("A SessionPolicy may occur only once in a batch")
    teachers = [None] * len(policies) if teachers is None else list(teachers)
    if len(teachers) != len(policies):
        raise ValueError("Teachers and policies must have the same length")
    if not policies:
        return []
    model, vocabulary = policies[0].model, policies[0].vocabulary
    if any(
        policy.model is not model or policy.vocabulary is not vocabulary
        for policy in policies[1:]
    ):
        raise ValueError("A choice batch must share one model and vocabulary")

    results = [None] * len(policies)
    pending, observations, cache_keys, metadata = [], [], [], {}
    precision = _precision(model)
    for batch_index, (policy, frame, teacher) in enumerate(
        zip(policies, frames, teachers)
    ):
        candidates = policy.advance(frame)
        segment = policy.segment
        refs = {candidate["candidate_ref"]: candidate for candidate in candidates}
        if teacher is not None and teacher not in refs:
            raise ProtocolError("Recorded label is absent from the engine legal set")
        if len(candidates) == 1:
            results[batch_index] = Choice(candidates[0]["candidate_ref"])
            continue
        if policy.precision is not None and policy.precision != precision:
            raise ProtocolError("Cannot change numerical backend during a session")
        policy.precision = precision
        obs = observation(frame, **vocabulary.reading)
        cache_key = (segment, obs.digest, policy.version, vocabulary.digest, precision)
        if policy.cache_key != cache_key:
            pending.append(batch_index)
            observations.append(obs)
            cache_keys.append(cache_key)
        metadata[batch_index] = (candidates, teacher)

    if observations:
        encoded = model.encode(observations, vocabulary, pad_to=pad_to)
        for batch_index, item, cache_key in zip(pending, encoded, cache_keys):
            policies[batch_index].encoded = item
            policies[batch_index].cache_key = cache_key

    active = list(metadata)
    if not active:
        return results
    legal_sets, masks = [], []
    for batch_index in active:
        layout = policies[batch_index].encoded.observation.candidate_layout(metadata[batch_index][0])
        legal_sets.append(layout)
        masks.append(torch.tensor([bool(group) for group in layout[1]], device=model.device))
    outputs = model.decode_batch([policies[i].encoded for i in active], masks)
    for batch_index, (indices, members), output in zip(active, legal_sets, outputs):
        policy = policies[batch_index]
        candidates, teacher = metadata[batch_index]
        refs = {c["candidate_ref"]: i for c, i in zip(candidates, indices)}
        distribution = output.distribution(temperature)
        if teacher is not None:
            index = refs[teacher]
        elif not sample:
            index = int(output.logits.argmax())
        else:
            index = int(distribution.sample())
        ranking = None
        if top_k:
            ranked, _ = output.topk(top_k)
            ranking = [
                {
                    "candidate_ref": members[i][0]["candidate_ref"],
                    "probability": float(distribution.probs[i].detach()),
                }
                for i in ranked.tolist()
            ]
        index_tensor = torch.tensor(index, device=model.device)
        drawn = None
        if sample:
            # Each candidate's log-probability at the temperature, in the frame's order,
            # as a sampling process's choice carries it (`main/play/sampling.py`).
            logs = distribution.logits.detach().log_softmax(-1)
            drawn = native_logs(logs.tolist(), indices, members)
        results[batch_index] = Choice(
            teacher if teacher is not None else native_choice(members[index], sample),
            distribution.log_prob(index_tensor),
            distribution.entropy(),
            ranking,
            output.distribution(1.0).log_prob(index_tensor),
            log_probs=drawn,
        )
    return results


@dataclass
class Decisions(Packed):
    """Independent decisions packed for one sampling pass; built without the model."""

    batch: Batch
    masks: torch.Tensor  # [decisions, actions] legal slots


def observer(vocabulary):
    """The parse of a frame as a network of `vocabulary` reads it (`observation`)."""
    return partial(observation, **vocabulary.reading)


def prepare_decisions(vocabulary, frames, *, observe=None, tensors=True):
    """Pack one decision of each frame; returns their observations beside the pack.
    Every frame must offer a choice: a forced action has nothing to score.
    `observe` parses a frame, as `prepare_replay`'s does. Without `tensors` the batch's
    fields are left as rows (`collate`) for a sampling process's `wire.pack`."""
    observe = observe or observer(vocabulary)
    observations, masks = [], []
    for frame in frames:
        obs = observe(frame)
        _, members = obs.candidate_layout(frame["legal"]["candidates"])
        observations.append(obs)
        masks.append([bool(group) for group in members])
    width = max(map(len, masks))
    return observations, Decisions(
        collate(observations, vocabulary, tensors=tensors, keep_rule_items=True),
        torch.tensor([mask + [False] * (width - len(mask)) for mask in masks]),
    )


@dataclass
class Replay(Packed):
    """Macro-actions packed for one differentiable pass; built without the model."""

    batch: Batch
    masks: torch.Tensor  # [decisions, actions] legal slots
    labels: torch.Tensor  # [decisions] chosen slot
    owners: torch.Tensor  # [decisions] macro-action of each decision
    first: torch.Tensor  # [macros] first decision of each macro-action
    # [decisions, actions] the log-probabilities each decision was drawn with, −inf off
    # its legal slots, where every decision kept them (`Choice.log_probs`); else None.
    reference: torch.Tensor | None = None
    teacher_reference: torch.Tensor | None = None
    privileged: torch.Tensor | None = None


def prepare_replay(vocabulary, list_of_steps, *, pad_to=None, observe=None, privileged_rows=None):
    """Pack policy decisions; forced and controller steps carry no label.
    `observe` parses a frame: a caller that has parsed the frames passes its results.
    Where every decision kept the distribution it was drawn from, it is packed too."""
    observe = observe or observer(vocabulary)
    owners, observations, masks, labels, first, drawn = [], [], [], [], [], []
    from main.network.critic import encode_private, pad_private
    private = []
    teacher_rows = []
    for macro, steps in enumerate(list_of_steps):
        if steps and isinstance(steps[0], tuple):
            first.append(len(observations))
            row = privileged_rows[macro] if privileged_rows is not None else None
            private.append(row if row is not None else np.empty((0, 4), dtype=np.int64))
            teacher_rows = None
            for obs, mask, label, distribution in steps:
                owners.append(macro)
                observations.append(obs)
                masks.append(mask)
                labels.append(label)
                if drawn is not None and distribution is not None:
                    drawn.append(distribution)
                else:
                    drawn = None
            continue
        segment = None
        for step in steps:
            frame = step["frame"]
            current = segment_key(frame)
            if segment is None:
                segment = current
            elif segment != current:
                raise ProtocolError("Macro crosses a decoder reset/reveal boundary")
            candidates = frame["legal"]["candidates"]
            refs = {candidate["candidate_ref"]: candidate for candidate in candidates}
            if step["candidate_ref"] not in refs:
                raise ProtocolError(
                    "Recorded label is absent from the engine legal set"
                )
            if not is_policy_frame(frame):
                continue
            obs = observe(frame)
            indices, members = obs.candidate_layout(candidates)
            if len(first) == macro:
                first.append(len(observations))
                private.append(encode_private(frame.get("privileged", ())))
            owners.append(macro)
            observations.append(obs)
            masks.append([bool(group) for group in members])
            label = next(i for c, i in zip(candidates, indices) if c["candidate_ref"] == step["candidate_ref"])
            labels.append(label)
            if teacher_rows is not None and "teacher_log_probs" in step:
                teacher_rows.append(group_logs(indices, step["teacher_log_probs"], len(members)))
            else:
                teacher_rows = None
            if drawn is not None and "log_probs" in step:
                drawn.append(group_logs(indices, step["log_probs"], len(members)))
            else:
                drawn = None
        if len(first) == macro:
            raise ProtocolError(
                "Macros without policy decisions are not training samples"
            )
    width = max(map(len, masks))
    return Replay(
        collate(observations, vocabulary, pad_to, distinct=True),
        torch.tensor([mask + [False] * (width - len(mask)) for mask in masks]),
        torch.tensor(labels),
        torch.tensor(owners),
        torch.tensor(first),
        (
            None
            if drawn is None
            else torch.tensor([row + [-math.inf] * (width - len(row)) for row in drawn])
        ),
        (
            None
            if teacher_rows is None
            else torch.tensor(
                [row + [-math.inf] * (width - len(row)) for row in teacher_rows]
            )
        ),
        privileged=pad_private(private),
    )


def replay_batch(model, vocabulary, list_of_steps, *, pad_to=None):
    """Differentiably replay macro-actions; all decision steps form one batch.

    Returns (summed log-prob, summed entropy) per macro, the log-probability
    being the one the macro was sampled with at temperature 1.
    """
    prepared = prepare_replay(vocabulary, list_of_steps, pad_to=pad_to)
    return list(zip(*(x.unbind(0) for x in model.replay(prepared.to(model.device)))))


def replay(model, vocabulary, steps):
    return replay_batch(model, vocabulary, [steps])[0]
