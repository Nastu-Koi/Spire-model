"""Packed decisions as three flat arrays, to cross from sampling processes to the model.

A pack as the network reads it is some eighty padded tensors. The process that runs
the network is bound by its own interpreter: what it does for every tensor of every
message it receives is time between two passes. Here a pack travels without its
padding as a header, one array of integers and one of numbers, and the packs of any
number of processes are joined on the device by a fixed number of array operations.

Most of what a decision shows the encoder, a decision before it of the same run showed
already: the deck, the relics, the map. The collecting process keeps the entity
encoder's output for every token and program of a round in tables on the device
(`EncoderTables`), each sampling process owning a range of their rows. A sampling
process remembers what it has sent (`Sent`): a token or program travels with its
fields the first time and as its row after that. `unpack` gives a `TableBatch` whose
fields are those of the new tokens and programs, and whose rows say where every one is.
"""

from collections import deque
from threading import local

import numpy as np
import torch

from main.encoding.batch import (
    Fields,
    ProgramGroup,
    ProgramBucket,
    Rows,
    TableBatch,
    program_items,
    program_group,
    route_program_rows,
)
from main.encoding.fields import row_digest, NUMBER_WIDTH
from main.network.model import EncoderTables
from main.network.policy import Decisions

# Program groups of 1, 2, 4, ... nodes.
BUCKETS = 12
# The program groups `unpack` makes of these buckets: up to 64 nodes, and longer. The
# new programs of a pass are few: padding them to the longest of their group costs
# little, and every group fewer is a round of the encoder's loop fewer.
GROUPED = (tuple(range(7)), tuple(range(7, BUCKETS)))
# Integer fields of a pack, then those of each program group. A field of padded
# rows travels as the length of every row and the cells its mask keeps. "rows", "ids"
# and "kinds" are the fields of the pack's new tokens.
GLOBAL = (
    "rows",
    "ids",
    "kinds",
    "lengths",
    "reference_targets",
    "reference_sources",
    "reference_roles",
    "token_programs",
    "relation_observation",
    "relation_query",
    "relation_key",
    "relation_role",
    "actions",
    "legal",
    "token_rows",
    "new_token_rows",
    "in_combat",
)
GROUP = (
    "rows",
    "ids",
    "kinds",
    "lengths",
    "edge_program",
    "edge_source",
    "edge_target",
    "edge_relation",
    "binding_targets",
    "binding_sources",
    "binding_roles",
    "slots",
    "nodes",
)
INTEGERS = len(GLOBAL) + BUCKETS * len(GROUP)
NUMBERS = 1 + BUCKETS  # the numbers of the new tokens, then of each group's nodes
# What a pack counts: the rows that the indices of later packs move by.
TOKENS, OBSERVATIONS, GROUPS = 0, 1, 2
COUNTS = GROUPS + BUCKETS
# Header: the length of every field, the counts, then the widths the padding had:
# token fields, each group's node fields, actions, and the padded token length.
WIDTHS = 1 + BUCKETS + 2
HEADER = INTEGERS + NUMBERS + COUNTS + WIDTHS
# Rows of the encoder tables each sampling process owns: tokens and programs. A run
# shows some two thousand distinct tokens and four hundred distinct programs.
TOKEN_ROWS, PROGRAM_ROWS = 16384, 4096


def _group(bucket, name):
    return len(GLOBAL) + bucket * len(GROUP) + GROUP.index(name)


def _moves():
    """For every integer field, the count its values move by and how many times. Table
    rows (token rows, programs, a binding's entity) name the same row in every pack."""
    count, times = np.full(INTEGERS, -1), np.ones(INTEGERS, dtype=np.int64)
    for name, moved in (
        ("reference_targets", TOKENS),
        ("reference_sources", TOKENS),
        ("relation_observation", OBSERVATIONS),
    ):
        count[GLOBAL.index(name)] = moved
    for bucket in range(BUCKETS):
        count[_group(bucket, "edge_program")] = GROUPS + bucket
        # A binding names a node by its place among the padded nodes of the group, as
        # does the row of each node.
        for name in ("binding_targets", "nodes"):
            count[_group(bucket, name)] = GROUPS + bucket
            times[_group(bucket, name)] = 1 << bucket
    return count, times


MOVED_BY, MOVED_TIMES = _moves()
EMPTY = np.zeros(0, dtype=np.int32)


class _Rows:
    """The rows of one table a sampling process owns, by the digest of what they hold.
    They are filled half by half: when the half in use is full the process forgets it
    and fills the other, so that rows named by packs already sent keep what they hold
    while the collecting process reads them."""

    def __init__(self, first, count):
        self.first, self.half = first, count // 2
        self.side, self.rows = 0, {}

    def place(self, digests):
        """The row of every digest and whether its content must be sent."""
        if len(digests) > self.half:
            raise ValueError("A pack holds more than half a process's table rows")
        if len(self.rows) + len(digests) > self.half:
            self.side, self.rows = 1 - self.side, {}
        start = self.first + self.side * self.half
        rows, new = np.empty(len(digests), dtype=np.int64), np.zeros(
            len(digests), dtype=bool
        )
        for index, digest in enumerate(digests):
            row = self.rows.get(digest)
            if row is None:
                row = self.rows[digest] = start + len(self.rows)
                new[index] = True
            rows[index] = row
        return rows, new


class Sent:
    """What sampling process `process` has sent this round: the table row of every token
    and program content (`main.encoding.fields.row_digest`, `Effect.digest`). A round
    starts with nothing sent: its tables are new."""

    def __init__(self, process, *, partitions=1):
        self.tokens = _Rows(process * TOKEN_ROWS, partitions * TOKEN_ROWS)
        self.programs = _Rows(process * PROGRAM_ROWS, partitions * PROGRAM_ROWS)


def tables(model, processes):
    """The encoder tables of a round sampled by `processes` processes."""
    return EncoderTables(model, processes * TOKEN_ROWS, processes * PROGRAM_ROWS)


def pack(decisions, observations, sent):
    """(header, integers, numbers, unregistered names) of the decisions of `observations`
    (`prepare_decisions`), with the fields of only what `sent` has not sent. Fields
    left as rows (`prepare_decisions(tensors=False)`) are made tensors here, those sent
    alone."""
    batch = decisions.batch
    unregistered = set(batch.unregistered)
    deferred = isinstance(batch.tokens, Rows)
    if deferred:
        vocabulary = batch.tokens.vocabulary
        before = set(vocabulary.unregistered())
    integers, numbers = [EMPTY] * INTEGERS, [np.zeros(0, dtype=np.float32)] * NUMBERS
    counts, widths = np.zeros(COUNTS, dtype=np.int64), np.zeros(WIDTHS, dtype=np.int64)
    if decisions.masks.shape != batch.actions.shape:
        raise ValueError("The legal masks must cover the action slots")

    def rows(first, number, fields, keep):
        if isinstance(fields, Rows):
            fields, keep = fields.fields(keep), slice(None)
        mask = fields.mask.numpy()[keep]
        integers[first] = mask.sum(1)
        integers[first + 1] = fields.ids.numpy()[keep][mask]
        integers[first + 2] = fields.kinds.numpy()[keep][mask]
        numbers[number] = fields.numbers.numpy()[keep][mask].ravel()
        return mask.shape[1]

    digests = [row_digest(row) for obs in observations for row in obs.tokens]
    if len(digests) != int(batch.lengths.sum()):
        raise ValueError("The observations are not those of the decisions")
    token_rows, new_tokens = sent.tokens.place(digests)
    widths[0] = rows(0, 0, batch.tokens, new_tokens)
    # A bound program is told apart by the content of the entities it binds.
    items = batch.rule_items
    if items is None:
        # Also accept independently collated, fully materialized CPU decisions.
        items, _ = program_items(observations)
    program_rows, new_programs = sent.programs.place(
        [
            (
                effect.digest
                if not bindings
                else (
                    effect.digest,
                    tuple(
                        (node, digests[source], role) for node, source, role in bindings
                    ),
                )
            )
            for effect, bindings in items
        ]
    )

    relations = batch.relations.numpy()
    for name, values in (
        ("lengths", batch.lengths),
        ("reference_targets", batch.reference_targets),
        ("reference_sources", batch.reference_sources),
        ("reference_roles", batch.reference_roles),
        ("actions", batch.actions),
        ("legal", decisions.masks),
        (
            "in_combat",
            batch.in_combat
            if batch.in_combat is not None
            else torch.tensor([bool(obs.in_combat) for obs in observations], dtype=torch.bool),
        ),
    ):
        integers[GLOBAL.index(name)] = values.numpy().ravel()
    for column, name in enumerate(GLOBAL[8:12]):
        integers[GLOBAL.index(name)] = relations[:, column]
    integers[GLOBAL.index("token_programs")] = program_rows[
        batch.token_programs.numpy()
    ]
    integers[GLOBAL.index("token_rows")] = token_rows
    integers[GLOBAL.index("new_token_rows")] = token_rows[new_tokens]
    counts[[TOKENS, OBSERVATIONS]] = len(digests), len(batch.lengths)
    for group in batch.programs:
        bucket = group.length.bit_length() - 1
        if group.length != 1 << bucket or bucket >= BUCKETS:
            raise ValueError("Program group length is not a supported power of two")
        slots = np.asarray(group.slots)
        keep = new_programs[slots]
        if not keep.any():
            continue
        selected = slots[keep]
        if isinstance(group, ProgramBucket):
            # Preserve the original field padding even if its widest rule is cached.
            width = max(items[slot][0].field_width for slot in slots)
            group = program_group(group.length, selected, items, vocabulary, field_width=width)
            keep = None
        elif keep.all():
            keep = None

        lengths = group.lengths.numpy()
        nodes = group.nodes.numpy()
        edges = group.edges.numpy()
        targets = group.binding_targets.numpy()
        bound = kept_nodes = slice(None)
        if keep is not None:
            # An eager caller supplied a full group. Compact its original program
            # coordinates to the same layout as the miss-only materialization.
            renumber = np.cumsum(keep) - 1
            kept_nodes = keep[np.repeat(np.arange(len(slots)), lengths)]
            def placed(values):
                return renumber[values // group.length] * group.length + values % group.length

            nodes = placed(nodes[kept_nodes])
            edges = edges[keep[edges[:, 0]]]
            edges[:, 0] = renumber[edges[:, 0]]
            bound = keep[targets // group.length]
            targets = placed(targets[bound])
            lengths = lengths[keep]
        widths[1 + bucket] = rows(_group(bucket, "rows"), 1 + bucket, group.fields, kept_nodes)
        for column, name in enumerate(GROUP[4:8]):
            integers[_group(bucket, name)] = edges[:, column]
        integers[_group(bucket, "nodes")] = nodes
        integers[_group(bucket, "binding_targets")] = targets
        integers[_group(bucket, "binding_sources")] = token_rows[group.binding_sources.numpy()[bound]]
        integers[_group(bucket, "binding_roles")] = group.binding_roles.numpy()[bound]
        integers[_group(bucket, "lengths")] = lengths
        integers[_group(bucket, "slots")] = program_rows[selected]
        counts[GROUPS + bucket] = len(selected)
    widths[-2:] = batch.actions.shape[1], max(
        obs.capacity_tokens for obs in observations
    )
    header = np.concatenate(
        (
            [len(field) for field in integers],
            [len(field) for field in numbers],
            counts,
            widths,
        )
    )
    if deferred:
        # Names met in the fields made here, which `collate` did not see.
        unregistered |= set(vocabulary.unregistered()) - before
    return (
        header,
        np.concatenate(integers, dtype=np.int32, casting="unsafe"),
        np.concatenate(numbers),
        sorted(unregistered),
    )


def size(message):
    """How many decisions a packed message holds."""
    return int(message[0][INTEGERS + NUMBERS + OBSERVATIONS])


class _PinnedRing(local):
    """Each producer thread owns up to sixteen staging slots per device and row layout."""

    def __init__(self):
        self.slots = {}

    def copy(self, buffers, total, device):
        first = torch.from_numpy(buffers[0])
        index = device.index if device.index is not None else torch.cuda.current_device()
        key = (index, first.dtype, first.shape[1:])
        slots = self.slots.get(key)
        if slots is None:
            slots = self.slots[key] = deque()
        capacity = 0
        if slots and (len(slots) == 16 or slots[0][1].query()):
            tensor, event = slots.popleft()
            event.synchronize()
            capacity = len(tensor)
        if capacity < total:
            tensor = torch.empty(
                (max(total, capacity * 2), *first.shape[1:]),
                device="cpu", dtype=first.dtype, pin_memory=True,
            )
            event = torch.cuda.Event()
        view = tensor[:total]
        host = view.numpy()
        start = 0
        for array in buffers:
            end = start + len(array)
            host[start:end] = array
            start = end
        out = view.to(device, non_blocking=True)
        event.record(torch.cuda.current_stream(device))
        slots.append((tensor, event))
        return out


_pinned = _PinnedRing()


def _stage(buffers, total, device):
    if device.type == "cuda" and total:
        return _pinned.copy(buffers, total, device)
    array = buffers[0] if len(buffers) == 1 or not total else np.concatenate(buffers)
    return torch.from_numpy(array).to(device)


def _joined(buffers, lengths, device, moves=None):
    """Group message buffers by field, optionally adding each field's index offset."""
    device = torch.device(device)
    bounds = np.empty(lengths.shape[1] + 1, dtype=np.int64)
    bounds[0] = 0
    np.cumsum(lengths.sum(0), out=bounds[1:])
    total = int(bounds[-1])
    buffer = _stage(buffers, total, device)
    if len(buffers) > 1 and total:
        by_field = lengths.T.ravel()
        nz = by_field > 0
        repeats = by_field[nz]
        source = (np.cumsum(lengths) - lengths.ravel()).reshape(lengths.shape)
        shift = source.T.ravel()[nz] - (np.cumsum(repeats) - repeats)
        moves_nz = moves.T.ravel()[nz] if moves is not None else None
        moved = moves_nz is not None and moves_nz.any()
        metadata = np.stack((repeats, shift, moves_nz) if moved else (repeats, shift))
        # Stage flat so different nonzero bucket counts can reuse the same slots.
        meta = _stage((metadata.ravel(),), metadata.size, device).view(metadata.shape)
        index = torch.arange(total, device=device) + torch.repeat_interleave(
            meta[1], meta[0], output_size=total
        )
        buffer = buffer[index]
        if moved:
            buffer = buffer.long() + torch.repeat_interleave(meta[2], meta[0], output_size=total)
    return (buffer.long() if moves is not None else buffer), bounds


def _host_field(messages, headers, index, offsets=None):
    """Read one integer field from each message directly into its final host dtype."""
    counts = headers[:, index]
    total = int(counts.sum())
    if not total:
        return np.empty(0, dtype=np.int64)
    starts = offsets[:, index] if offsets is not None else headers[:, :index].sum(1)
    if len(messages) == 1:
        return messages[0][1][starts[0] : starts[0] + total].astype(np.int64)
    result = np.empty(total, dtype=np.int64)
    pos = 0
    for message, start, count in zip(messages, starts, counts):
        result[pos : pos + count] = message[1][start : start + count]
        pos += count
    return result


def _host_rules(messages, headers, tables, offsets):
    token_rows = _host_field(messages, headers, GLOBAL.index("token_rows"), offsets)
    new_rows = _host_field(messages, headers, GLOBAL.index("new_token_rows"), offsets)
    if len(new_rows):
        counts = np.zeros(len(new_rows), dtype=np.int64)
        pos = 0
        for message, header in zip(messages, headers):
            # Token row sizes are the first integer field of each message.
            sizes = message[1][: header[0]]
            end = pos + len(sizes)
            nonempty = sizes > 0
            if nonempty.any():
                numeric = message[2][: header[INTEGERS]].reshape(-1, NUMBER_WIDTH)[:, 7]
                starts = sizes.cumsum() - sizes
                counts[pos:end][nonempty] = np.maximum.reduceat(numeric, starts[nonempty])
            pos = end
        tables.host_counts[new_rows] = counts
    programs = _host_field(messages, headers, GLOBAL.index("token_programs"), offsets)
    return tables.host_counts[token_rows], programs


def _mask(rows, width):
    """Which cells of rows padded to `width` hold one of their `rows` values."""
    return torch.arange(width, device=rows.device).unsqueeze(0) < rows.unsqueeze(1)


def _padded(mask, cells, *, shape=()):
    """The padded tensor whose `mask` cells are `cells`, in order."""
    place = mask.view(*mask.shape, *(1,) * len(shape))
    return cells.new_zeros((*mask.shape, *shape)).masked_scatter_(place, cells)


def unpack(messages, tables):
    """The decisions of `pack`ed messages on the device of `tables` (`tables`), in their
    order, and the names they met which the vocabulary never registered."""
    device = tables.tokens.device
    headers = np.stack([message[0] for message in messages])
    int_offsets = np.empty((len(messages), INTEGERS), dtype=np.int64)
    int_offsets[:, 0] = 0
    np.cumsum(headers[:, :INTEGERS - 1], axis=1, out=int_offsets[:, 1:])
    counts = headers[:, INTEGERS + NUMBERS :][:, :COUNTS]
    widths = headers[:, -WIDTHS:].max(0)
    starts = np.cumsum(counts, 0) - counts
    moves = np.where(MOVED_BY >= 0, starts[:, np.maximum(MOVED_BY, 0)] * MOVED_TIMES, 0)
    integers, bounds = _joined(
        [m[1] for m in messages], headers[:, :INTEGERS], device, moves
    )
    numbers, number_bounds = _joined(
        [m[2] for m in messages], headers[:, INTEGERS : INTEGERS + NUMBERS], device
    )

    def field(index):
        return integers[bounds[index] : bounds[index + 1]]

    tokens = _mask(field(0), int(widths[0]))
    groups = []
    # A one-node v7 rule uses the shared MLP only, regardless of its neighbours.
    single_stack = hasattr(tables, "program_vectors")
    buckets_by_size = ((0,), tuple(range(1, 7)), GROUPED[1]) if single_stack else GROUPED
    host_rules = _host_rules(messages, headers, tables, int_offsets)
    wanted_routes = set(host_rules[1][host_rules[0] != 0]) if single_stack else set()
    for buckets in buckets_by_size:
        present = [bucket for bucket in buckets if counts[:, GROUPS + bucket].any()]
        if not present:
            continue
        length = 1 << present[-1]
        def bucket_numbers(bucket):
            return numbers[number_bounds[1 + bucket] : number_bounds[2 + bucket]]

        if len(present) == 1:
            bucket = present[0]
            first = (0,)

            def together(name):
                return field(_group(bucket, name))

            # The bucket already uses the group's padded node coordinates.
            placed = together
            node_numbers = bucket_numbers(bucket)
            edge_program = together("edge_program")
        else:
            first = np.cumsum(
                [0] + [int(counts[:, GROUPS + bucket].sum()) for bucket in present[:-1]]
            )

            def together(name):
                return torch.cat([field(_group(bucket, name)) for bucket in present])

            def placed(name):
                return torch.cat(
                    [
                        (value // (1 << bucket) + start) * length + value % (1 << bucket)
                        for bucket, start in zip(present, first)
                        for value in [field(_group(bucket, name))]
                    ]
                )

            node_numbers = torch.cat([bucket_numbers(bucket) for bucket in present])
            edge_program = torch.cat([
                field(_group(bucket, "edge_program")) + start
                for bucket, start in zip(present, first)
            ])

        mask = _mask(
            together("rows"), int(max(widths[1 + bucket] for bucket in present))
        )
        groups.append(
            ProgramGroup(
                Fields(
                    _padded(mask, together("ids")),
                    _padded(mask, together("kinds")),
                    _padded(mask, node_numbers, shape=(NUMBER_WIDTH,)),
                    mask,
                ),
                length,
                together("lengths"),
                torch.stack(
                    [edge_program, *(together(name) for name in GROUP[5:8])],
                    dim=1,
                ),
                placed("binding_targets"),
                together("binding_sources"),
                together("binding_roles"),
                together("slots"),
                placed("nodes"),
                # Same bucket/message order as together("slots"), with absolute
                # table slots and local rows of the new, regrouped programs.
                tuple(pair for bucket, start in zip(present, first)
                      for pair in route_program_rows(_host_field(messages, headers, _group(bucket, "slots"), int_offsets),
                                                     wanted_routes, int(start))) if wanted_routes else (),
            )
        )
    # Every message padded its actions to a width of its own.
    action_widths = np.repeat(headers[:, -2], counts[:, OBSERVATIONS])
    slots = _mask(_stage((action_widths,), len(action_widths), device), int(widths[-2]))
    host_in_combat = _host_field(messages, headers, GLOBAL.index("in_combat"), int_offsets)
    phase_mode = (
        "combat"
        if len(host_in_combat) and bool(host_in_combat.all())
        else "outside"
        if len(host_in_combat) and not bool(host_in_combat.any())
        else "mixed"
    )
    batch = TableBatch(
        Fields(
            _padded(tokens, field(1)),
            _padded(tokens, field(2)),
            _padded(tokens, numbers[: number_bounds[1]], shape=(NUMBER_WIDTH,)),
            tokens,
        ),
        field(GLOBAL.index("lengths")),
        int(widths[-1]),
        field(GLOBAL.index("reference_targets")),
        field(GLOBAL.index("reference_sources")),
        field(GLOBAL.index("reference_roles")),
        groups,
        0,
        field(GLOBAL.index("token_programs")),
        torch.stack([field(GLOBAL.index(name)) for name in GLOBAL[8:12]], dim=1),
        _padded(slots, field(GLOBAL.index("actions"))),
        [],
        field(GLOBAL.index("token_rows")),
        field(GLOBAL.index("new_token_rows")),
        tables,
        host_lengths=_host_field(messages, headers, GLOBAL.index("lengths"), int_offsets),
        host_rules=host_rules,
        in_combat=field(GLOBAL.index("in_combat")).bool(),
        phase_mode=phase_mode,
        host_in_combat=host_in_combat.astype(bool),
    )
    legal = _padded(slots, field(GLOBAL.index("legal")).bool())
    return Decisions(batch, legal), sorted(
        {name for message in messages for name in message[3]}
    )
