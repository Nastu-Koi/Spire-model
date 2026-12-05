"""Observations packed into tensors on the CPU; the network consumes only these.

Packing needs the vocabulary but no weights, so it can run in data-loading
worker processes while the GPU is busy with the previous batch.
"""

from collections import deque
from dataclasses import dataclass, field as dataclass_field, fields
from threading import local

import numpy as np
import torch
from torch.nn import functional as F

from main.encoding.fields import field_tensors, row_digest
from main.encoding.vocabulary import REFERENCE_ROLES


class _HostPinnedRing(local):
    """Per-thread reusable flat pinned host staging buffers to avoid per-call cudaHostAlloc."""

    MAX_SLOTS = 128
    MAX_NUMEL = 2_097_152

    def __init__(self):
        self.slots = {}

    def to_device(self, tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
        numel = tensor.numel()
        if numel == 0 or numel > self.MAX_NUMEL or tensor.requires_grad:
            return tensor.pin_memory().to(device, non_blocking=True)
        dev_idx = device.index if device.index is not None else torch.cuda.current_device()
        key = (dev_idx, tensor.dtype)
        ring = self.slots.get(key)
        if ring is None:
            ring = self.slots[key] = deque()
        buf = event = None
        if ring and (len(ring) >= self.MAX_SLOTS or ring[0][1].query()):
            cand, cand_ev = ring.popleft()
            cand_ev.synchronize()
            if cand.numel() >= numel:
                buf, event = cand, cand_ev
        if buf is None:
            cap = max(numel, 4096)
            cap = 1 << (cap - 1).bit_length()
            with torch.inference_mode(False), torch.no_grad():
                buf = torch.empty((cap,), device="cpu", dtype=tensor.dtype, pin_memory=True)
            event = torch.cuda.Event()
        with torch.inference_mode(False), torch.no_grad():
            view = buf[:numel].view(tensor.shape)
            view.copy_(tensor)
            out = view.to(device, non_blocking=True)
        event.record(torch.cuda.current_stream(device))
        ring.append((buf, event))
        return out


_host_pinned = _HostPinnedRing()


def _move(value, device, *, pin_host=True):
    if isinstance(value, torch.Tensor):
        dev = torch.device(device)
        if pin_host and value.device.type == "cpu" and dev.type == "cuda" and not value.is_pinned():
            return _host_pinned.to_device(value, dev)
        return value.to(dev, non_blocking=True)
    if isinstance(value, list):
        return [_move(item, device, pin_host=pin_host) for item in value]
    if isinstance(value, Packed):
        return value.to(device, pin_host=pin_host)
    return value


def on_device(array, device):
    """A host array (numpy or tensor) on `device`, the copy queued rather than waited for
    (`_move`): the collecting process prepares a pass while the one before still runs."""
    return _move(torch.from_numpy(array) if isinstance(array, np.ndarray) else array, device)


def given(values, device, dtype=torch.float32):
    """A few host numbers as a tensor on `device`, queued rather than waited for."""
    return _move(torch.tensor(values, dtype=dtype), device)


class Packed:
    def to(self, device, *, pin_host=True):
        return type(self)(**{
            f.name: _move(getattr(self, f.name), device, pin_host=pin_host)
            for f in fields(self)
        })


@dataclass
class Fields(Packed):
    ids: torch.Tensor  # [rows, width] symbol indices
    kinds: torch.Tensor  # [rows, width] field-name indices
    numbers: torch.Tensor  # [rows, width, 4]
    mask: torch.Tensor  # [rows, width]

    @classmethod
    def pack(cls, rows, vocabulary):
        return cls(*field_tensors(rows, vocabulary))

    @classmethod
    def cat(cls, parts):
        """The rows of several `Fields` in one, each padded to the widest."""
        width = max(part.mask.shape[1] for part in parts)

        def padded(tensor):
            extra = width - tensor.shape[1]
            return F.pad(tensor, (0, 0) * (tensor.dim() - 2) + (0, extra)) if extra else tensor

        return cls(*(torch.cat([padded(getattr(part, name)) for part in parts])
                     for name in ("ids", "kinds", "numbers", "mask")))


@dataclass
class Rows:
    """Field rows not yet made tensors, and the width `Fields.pack` would give them. A
    sampling process sends the fields of only the rows new to the collecting process's
    tables (`main.play.wire`): it makes tensors of those alone (`fields`), at the width
    all the rows would have had, so that what it sends is the same."""

    rows: list
    width: int
    vocabulary: object

    @classmethod
    def of(cls, rows, vocabulary):
        return cls(rows, max(map(len, rows), default=1), vocabulary)

    def fields(self, keep):
        """`Fields` of the rows `keep` marks."""
        return Fields(*field_tensors([row for row, kept in zip(self.rows, keep) if kept], self.vocabulary,
                                     width=self.width))


@dataclass
class ProgramBucket:
    """CPU slots of same-length programs awaiting the sampling table lookup."""

    length: int
    slots: np.ndarray


@dataclass
class ProgramGroup(Packed):
    """Local programs padded to one length. The fields are those of the real nodes
    only: `nodes` says where each stands among the padded `programs * length` rows,
    so that the encoder computes nothing for the padding and scatters the nodes
    into place (`SharedEncoder.programs`)."""

    fields: Fields | None  # [nodes, width], or None when indexed via `field_index` into `batch.tokens`
    length: int
    lengths: torch.Tensor  # [programs] nodes per program
    edges: torch.Tensor  # [edges, 4]: program, source node, target node, relation
    binding_targets: torch.Tensor  # flat node row receiving an entity
    binding_sources: torch.Tensor  # flat token row of that entity
    binding_roles: torch.Tensor  # field-name index of the binding role
    slots: torch.Tensor  # [programs] row in the batch's program table
    nodes: torch.Tensor  # [nodes] row of each node in the padded [programs * length] layout
    # (local row, program-table slot) for the route memories read by v7.
    route_programs: tuple[tuple[int, int], ...] = ()
    # Optional [nodes] index into deduplicated `batch.tokens` rows (avoids duplicating program node Fields).
    field_index: torch.Tensor | None = None


def route_program_rows(slots, wanted, offset=0):
    return tuple((offset + row, int(slot)) for row, slot in enumerate(slots) if slot in wanted)


@dataclass
class Batch(Packed):
    tokens: Fields  # every token of every observation, concatenated
    lengths: torch.Tensor  # [observations] tokens per observation
    pad: int  # padded token length of the global sequence
    reference_targets: torch.Tensor
    reference_sources: torch.Tensor
    reference_roles: torch.Tensor
    programs: list[ProgramGroup | ProgramBucket]
    program_count: int
    token_programs: torch.Tensor  # [tokens] program row of each token
    relations: torch.Tensor  # [edges, 4]: observation, query token, key token, relation
    actions: torch.Tensor  # [observations, max actions] token index, 0 where padded
    unregistered: list[str]  # names met here which the vocabulary never registered
    # CPU decisions retain the effect and resolved bindings used to assign each slot.
    # Training batches do not carry these Python objects into loader workers' output.
    rule_items: tuple | None = dataclass_field(default=None, kw_only=True)
    # Where `tokens` holds each distinct row once (`collate(distinct=True)`): the row of
    # every token. None: one row per token.
    token_index: torch.Tensor | None = dataclass_field(default=None, kw_only=True)
    # `lengths` on the host (numpy), for what lays out a pass before the device has it;
    # None where nobody kept them.
    host_lengths: object = dataclass_field(default=None, kw_only=True)
    # Host (summary counts, program rows), in the order of the original tokens.
    host_rules: tuple | None = dataclass_field(default=None, kw_only=True)
    # [observations] boolean flag routing combat vs outside decision heads, plus host summary ("combat", "outside", "mixed").
    in_combat: torch.Tensor | None = dataclass_field(default=None, kw_only=True)
    phase_mode: str | None = dataclass_field(default=None, kw_only=True)
    # `in_combat` on the host (numpy), where the batch was laid out from host flags.
    host_in_combat: object = dataclass_field(default=None, kw_only=True)
    # Whether any `reference_sources` index points to a route-summary token (`slots != 0`).
    host_route_referenced: bool | None = dataclass_field(default=None, kw_only=True)


@dataclass
class TableBatch(Batch):
    """A sampling pass's batch whose entities and programs are rows of the collecting
    process's encoder tables (`main.play.wire`, `EncoderTables`). `tokens` holds the
    fields of the tokens new to the tables only; `token_rows` is the table row of every
    token's encoding and `new_token_rows` the row each new one goes to. `programs` holds
    the programs new to the tables: their `slots` and every `token_programs` entry are
    rows of the program table, their `binding_sources` rows of the token table.
    `program_count` is 0. The rest is a `Batch`'s."""

    token_rows: torch.Tensor  # [tokens]
    new_token_rows: torch.Tensor  # [new tokens]
    tables: object  # the EncoderTables the rows are of


def _long(values, width=None):
    tensor = torch.tensor(values, dtype=torch.long)
    return tensor if width is None else tensor.reshape(-1, width)


def program_items(observations):
    """The distinct programs of observations batched together, in the order a batch
    numbers them: each an (effect, bindings) pair whose bindings are (node, token row,
    role) with the token rows counted across the observations; and the program of
    every token."""
    # A program is shared by every token holding the same parsed program with
    # the same entity bindings: repeated cards, and the map behind a frontier
    # node across the decisions of a batch.
    index, items, token_programs, offset = {}, [], [], 0
    for obs in observations:
        for effect in obs.effects:
            bindings = []
            for node, ref, role in effect.bindings:
                if ref not in obs.refs:
                    raise ValueError("Unresolved effect-program entity reference")
                bindings.append((node, offset + obs.refs[ref], role))
            key = (id(effect), tuple(bindings))
            if key not in index:
                index[key] = len(items)
                items.append((effect, bindings))
            token_programs.append(index[key])
        offset += len(obs.tokens)
    return tuple(items), token_programs


def program_group(length, slots, items, vocabulary, *, wanted_routes=(), field_width=None):
    """Materialize only the specified slots, numbered locally in their original order."""
    rows, lengths, edges, nodes = [], [], [], []
    binding_targets, binding_sources, binding_roles = [], [], []
    for row, slot in enumerate(slots):
        effect, bindings = items[slot]
        rows.extend(effect.nodes)
        nodes.extend(row * length + node for node in range(len(effect.nodes)))
        lengths.append(len(effect.nodes))
        table = effect.edge_table(vocabulary)
        if len(table):
            edges.append(F.pad(table, (1, 0), value=row))
        for node, source, role in bindings:
            binding_targets.append(row * length + node)
            binding_sources.append(source)
            binding_roles.append(vocabulary.fields.encode("binding." + role))
    return ProgramGroup(
        Fields(*field_tensors(rows, vocabulary, width=field_width)),
        length, _long(lengths), torch.cat(edges) if edges else _long([], 4),
        _long(binding_targets), _long(binding_sources), _long(binding_roles),
        torch.as_tensor(slots, dtype=torch.long), _long(nodes),
        route_program_rows(slots, wanted_routes) if wanted_routes else (),
    )


def collate(observations, vocabulary, pad_to=None, *, tensors=True, distinct=False, keep_rule_items=False):
    """The batch of `observations`. Without `tensors`, token rows and program buckets await
    the send-side cache lookup. Only new table entries need tensors.

    With `distinct`, `tokens` holds each distinct field row once, by content
    (`row_digest`), and `token_index` the row of every token: the entities of a
    training microbatch repeat across its decisions (a fight's deck, relics and
    player, ten to twenty-four times over, ticket 66), and the entity encoder is the
    larger part of a pass. The encoder's output is the same function of the rows; a
    sampling pass has its own tables for this (`TableBatch`)."""
    field, relation = vocabulary.fields.encode, vocabulary.relations.encode
    tabled = (lambda rows: Fields.pack(rows, vocabulary)) if tensors else (lambda rows: Rows.of(rows, vocabulary))
    before = set(vocabulary.unregistered())
    offsets, token_rows = [], []
    for obs in observations:
        offsets.append(len(token_rows))
        token_rows.extend(obs.tokens)

    targets, sources, roles, relations = [], [], [], []
    for index, (obs, offset) in enumerate(zip(observations, offsets)):
        for query, key, role in obs.edges:
            relations.append((index, query, key, relation(role)))
            if role in REFERENCE_ROLES or (vocabulary.single_stack and role == "route_summary"):
                targets.append(offset + query)
                sources.append(offset + key)
                roles.append(field("reference." + role))

    # The v7 encoder sums each owner's references in this stable order. The
    # wire concatenates whole observations and preserves the target ordering.
    if vocabulary.single_stack and targets:
        references = sorted(zip(targets, sources, roles), key=lambda entry: entry[0])
        targets, sources, roles = zip(*references)

    items, token_programs = program_items(observations)
    host_rules, wanted_routes = None, set()
    if vocabulary.single_stack and tensors:
        route_slots = np.fromiter((next((int(f.number[0]) for f in row if f.name == "route_slot"), 0)
                                   for row in token_rows), dtype=np.int64)
        programs = np.asarray(token_programs, dtype=np.int64)
        host_rules = route_slots, programs
        wanted_routes = set(programs[route_slots != 0])

    # Programs of similar size share a group, so a long map program does not
    # pad every single-node program to its length.
    by_length = {}
    for slot, (effect, _) in enumerate(items):
        by_length.setdefault(1 << (len(effect.nodes) - 1).bit_length(), []).append(slot)
    groups = []
    for length, slots in sorted(by_length.items()):
        if tensors:
            groups.append(program_group(length, slots, items, vocabulary, wanted_routes=wanted_routes))
        else:
            groups.append(ProgramBucket(length, np.asarray(slots, dtype=np.int64)))

    width = max(len(obs.action_indices) for obs in observations)
    actions = [
        obs.action_indices + [0] * (width - len(obs.action_indices))
        for obs in observations
    ]
    token_index = None
    if distinct and tensors:
        place = {}
        index = [place.setdefault(row_digest(row), len(place)) for row in token_rows]
        if len(place) < len(token_rows):
            unique = [None] * len(place)
            for row, slot in zip(token_rows, index):
                if unique[slot] is None:
                    unique[slot] = row
            token_rows, token_index = unique, _long(index)
    return Batch(
        tabled(token_rows),
        _long([len(obs.tokens) for obs in observations]),
        max(max(len(obs.tokens) for obs in observations), pad_to or 0),
        _long(targets),
        _long(sources),
        _long(roles),
        groups,
        len(items),
        _long(token_programs),
        _long(relations, 4),
        _long(actions),
        sorted(set(vocabulary.unregistered()) - before),
        rule_items=items if keep_rule_items or not tensors else None,
        token_index=token_index,
        host_lengths=np.array([len(obs.tokens) for obs in observations], dtype=np.int64),
        host_rules=host_rules,
        in_combat=torch.tensor([bool(obs.in_combat) for obs in observations], dtype=torch.bool),
        phase_mode=(
            "combat"
            if observations and all(obs.in_combat for obs in observations)
            else "outside"
            if observations and not any(obs.in_combat for obs in observations)
            else "mixed"
        ),
    )
