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
    while the collecting process reads them. Optional `shared` holds read-only prefix
    rows pre-encoded once by the collector for all processes."""

    def __init__(self, first, count, *, shared=None):
        self.first, self.half = first, count // 2
        self.side, self.rows = 0, {}
        self.shared = shared or {}

    def place(self, digests):
        """The row of every digest and whether its content must be sent."""
        if len(digests) > self.half:
            raise ValueError("A pack holds more than half a process's table rows")
        shared = self.shared
        private = self.rows
        if shared:
            misses = sum(1 for d in digests if d not in shared and d not in private)
        else:
            misses = len(digests)
        if len(private) + misses > self.half:
            self.side, self.rows = 1 - self.side, {}
            private = self.rows
        start = self.first + self.side * self.half
        rows, new = np.empty(len(digests), dtype=np.int64), np.zeros(
            len(digests), dtype=bool
        )
        for index, digest in enumerate(digests):
            row = shared.get(digest)
            if row is not None:
                rows[index] = row
                continue
            row = private.get(digest)
            if row is None:
                row = private[digest] = start + len(private)
                new[index] = True
            rows[index] = row
        return rows, new


class SharedBank:
    """Cross-process read-only prefix cache of frequent static tokens and unbound
    non-route programs harvested from completed runs' obs-cache blobs.

    Stores raw integer/float field definitions (weight-independent) and re-encodes
    them into `EncoderTables[:n_tok / :n_prog]` in one batched GPU forward whenever
    the model weights change."""

    def __init__(self, *, max_tokens=32768, max_programs=6144, max_runs=65):
        self.max_tokens = int(max_tokens)
        self.max_programs = int(max_programs)
        self.max_runs = int(max_runs)
        self.token_map: dict[bytes, int] = {}
        self.tokens: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
        self.program_map: dict[bytes, int] = {}
        self.programs: list[tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]] = []
        self.runs_harvested = 0
        self.epoch = 0

    def needs_more(self) -> bool:
        return self.runs_harvested < self.max_runs and (
            len(self.tokens) < self.max_tokens or len(self.programs) < self.max_programs
        )

    def harvest_obs_cache(self, blob: bytes | None, vocabulary) -> bool:
        if not blob or not self.needs_more() or not getattr(vocabulary, "single_stack", False):
            return False
        from main.data.obs_cache import decode_run_cache

        cr = decode_run_cache(blob, vocabulary)
        if cr is None:
            return False
        arr = cr.arrays
        r_off = arr["row_offsets"]
        r_ids = arr["row_ids"]
        r_kinds = arr["row_kinds"]
        r_nums = arr["row_numbers"]
        r_slots = arr["row_route_slots"]
        tok_pids = arr["token_prog_ids"]
        tok_rids = arr["token_row_ids"]
        s_off = arr["step_token_offsets"]
        b_off = arr["step_binding_offsets"]
        binds = arr["bindings"]

        excluded_progs: set[int] = set()
        n_steps = len(s_off) - 1
        for s in range(n_steps):
            t0, t1 = int(s_off[s]), int(s_off[s + 1])
            b0, b1 = int(b_off[s]), int(b_off[s + 1])
            pids = tok_pids[t0:t1]
            rs = r_slots[tok_rids[t0:t1]]
            if rs.any():
                for idx in np.flatnonzero(rs):
                    excluded_progs.add(int(pids[idx]))
            if b1 > b0:
                for tok_local in binds[b0:b1, 0]:
                    excluded_progs.add(int(pids[int(tok_local)]))

        changed = False
        if len(self.tokens) < self.max_tokens:
            for rid, dig in enumerate(cr.row_digest_bytes):
                if dig in self.token_map:
                    continue
                a, b = int(r_off[rid]), int(r_off[rid + 1])
                if b <= a:
                    continue
                self.token_map[dig] = len(self.tokens)
                self.tokens.append((
                    r_ids[a:b].copy(),
                    r_kinds[a:b].copy(),
                    r_nums[a:b].copy(),
                    int(r_slots[rid]),
                ))
                changed = True
                if len(self.tokens) >= self.max_tokens:
                    break

        if len(self.programs) < self.max_programs:
            p_noff = arr["prog_node_offsets"]
            p_nrows = arr["prog_node_rows"]
            p_eoff = arr["prog_edge_offsets"]
            p_edges = arr["prog_edges"]
            for pid, pdig in enumerate(cr.prog_digest_bytes):
                if pid in excluded_progs or pdig in self.program_map:
                    continue
                n0, n1 = int(p_noff[pid]), int(p_noff[pid + 1])
                n_nodes = n1 - n0
                if n_nodes <= 0 or n_nodes > 64:
                    continue
                node_rows = []
                ok = True
                for nr in p_nrows[n0:n1]:
                    a, b = int(r_off[int(nr)]), int(r_off[int(nr) + 1])
                    if b <= a:
                        ok = False
                        break
                    node_rows.append((r_ids[a:b].copy(), r_kinds[a:b].copy(), r_nums[a:b].copy()))
                if not ok:
                    continue
                e0, e1 = int(p_eoff[pid]), int(p_eoff[pid + 1])
                edges = p_edges[e0:e1].copy() if e1 > e0 else np.zeros((0, 3), dtype=np.int32)
                self.program_map[pdig] = len(self.programs)
                self.programs.append((node_rows, edges))
                changed = True
                if len(self.programs) >= self.max_programs:
                    break

        self.runs_harvested += 1
        if changed:
            self.epoch += 1
        return changed

    @staticmethod
    def _pack_fields(rows_list, device):
        n = len(rows_list)
        widths = [len(r[0]) for r in rows_list]
        w = max(widths)
        ids = np.zeros((n, w), dtype=np.int64)
        kinds = np.zeros((n, w), dtype=np.int64)
        nums = np.zeros((n, w, NUMBER_WIDTH), dtype=np.float32)
        mask = np.zeros((n, w), dtype=bool)
        for i, (r_id, r_k, r_n) in enumerate(rows_list):
            L = len(r_id)
            ids[i, :L] = r_id
            kinds[i, :L] = r_k
            nums[i, :L] = r_n
            mask[i, :L] = True
        return Fields(
            torch.from_numpy(ids).to(device=device),
            torch.from_numpy(kinds).to(device=device),
            torch.from_numpy(nums).to(device=device),
            torch.from_numpy(mask).to(device=device),
        )

    def encode_into(self, model, tbl):
        if not model.encoder.single_stack or (not self.tokens and not self.programs):
            return
        dev = tbl.tokens.device
        enc = model.encoder
        with torch.inference_mode(), torch.autocast(device_type=dev.type, enabled=False):
            # 1. Pre-encode shared tokens in chunks
            if self.tokens:
                chunk = 4096
                for start in range(0, len(self.tokens), chunk):
                    part = self.tokens[start:start + chunk]
                    flds = self._pack_fields([(r[0], r[1], r[2]) for r in part], dev)
                    vecs = enc._call_fields(flds).to(tbl.tokens.dtype)
                    tbl.tokens[start:start + len(part)].copy_(vecs)
                tbl.host_counts[:len(self.tokens)] = np.fromiter(
                    (r[3] for r in self.tokens), dtype=np.int64, count=len(self.tokens)
                )

            # 2. Pre-encode shared unbound non-route programs in length buckets (1, 2..64)
            if self.programs:
                by_group = {1: [], 64: []}
                for slot, (node_rows, edges) in enumerate(self.programs):
                    n_nodes = len(node_rows)
                    if n_nodes == 1:
                        by_group[1].append((slot, node_rows, edges))
                    else:
                        by_group[64].append((slot, node_rows, edges))
                empty_i = torch.zeros(0, dtype=torch.long, device=dev)
                for cap, items in by_group.items():
                    if not items:
                        continue
                    max_n = max(len(nr) for _, nr, _ in items)
                    length = 1 if cap == 1 else (1 << (max_n - 1).bit_length())
                    # Process in chunks to keep peak VRAM small
                    pchunk = 1024 if length <= 16 else 512
                    for start in range(0, len(items), pchunk):
                        sub = items[start:start + pchunk]
                        flat_nodes = []
                        node_pos = []
                        lengths_l = []
                        slots_l = []
                        edges_l = []
                        for local_i, (slot, nr, ed) in enumerate(sub):
                            slots_l.append(slot)
                            lengths_l.append(len(nr))
                            base_pos = local_i * length
                            for j, nrow in enumerate(nr):
                                flat_nodes.append(nrow)
                                node_pos.append(base_pos + j)
                            if len(ed):
                                e_arr = np.empty((len(ed), 4), dtype=np.int64)
                                e_arr[:, 0] = local_i
                                e_arr[:, 1:] = ed
                                edges_l.append(e_arr)
                        flds = self._pack_fields(flat_nodes, dev)
                        e_np = np.concatenate(edges_l, axis=0) if edges_l else np.zeros((0, 4), dtype=np.int64)
                        grp = ProgramGroup(
                            flds,
                            length,
                            torch.tensor(lengths_l, dtype=torch.long, device=dev),
                            torch.from_numpy(e_np).to(device=dev),
                            empty_i,
                            empty_i,
                            empty_i,
                            torch.tensor(slots_l, dtype=torch.long, device=dev),
                            torch.tensor(node_pos, dtype=torch.long, device=dev),
                            (),
                        )
                        node_vecs = enc._call_fields(grp.fields)
                        nodes, mask = enc.program_nodes(grp, node_vecs, tbl.tokens)
                        node_weights = grp.fields.numbers[..., 7].amax(-1).float()
                        weights = node_weights.new_zeros(mask.numel()).index_copy_(0, grp.nodes, node_weights).view_as(mask)
                        total = weights.sum(1, keepdim=True)
                        weights = torch.where((total - 1).abs() < 1e-5, weights, mask / grp.lengths[:, None])
                        pooled = (nodes * weights.unsqueeze(-1)).sum(1)
                        tbl.program_vectors.index_copy_(0, grp.slots, pooled.to(tbl.program_vectors.dtype))

    def payload(self):
        return (self.epoch, dict(self.token_map), dict(self.program_map))


class Sent:
    """What sampling process `process` has sent this round: the table row of every token
    and program content (`main.encoding.fields.row_digest`, `Effect.digest`, or shared
    obs-cache 16-byte blake2b digests when `shared_tokens`/`shared_programs` are set).
    A round starts with nothing sent: its tables are new."""

    def __init__(self, process, *, partitions=1, shared_tokens=None, shared_programs=None):
        tok_off = len(shared_tokens) if shared_tokens else 0
        prog_off = len(shared_programs) if shared_programs else 0
        self.tokens = _Rows(tok_off + process * TOKEN_ROWS, partitions * TOKEN_ROWS, shared=shared_tokens)
        self.programs = _Rows(prog_off + process * PROGRAM_ROWS, partitions * PROGRAM_ROWS, shared=shared_programs)
        self.use_encoded_digests = bool(shared_tokens or shared_programs)


def tables(model, processes, *, shared_bank=None):
    """The encoder tables of a round sampled by `processes` processes."""
    n_tok = len(shared_bank.tokens) if shared_bank is not None else 0
    n_prog = len(shared_bank.programs) if shared_bank is not None else 0
    tbl = EncoderTables(model, n_tok + processes * TOKEN_ROWS, n_prog + processes * PROGRAM_ROWS)
    if shared_bank is not None and (n_tok or n_prog):
        shared_bank.encode_into(model, tbl)
    return tbl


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

    if sent.use_encoded_digests and deferred:
        from main.data.obs_cache import encoded_effect_digest, encoded_row_digest

        tok_info = [encoded_row_digest(row, vocabulary) for obs in observations for row in obs.tokens]
        digests = [d for d, _ in tok_info]
        if len(digests) != int(batch.lengths.sum()):
            raise ValueError("The observations are not those of the decisions")
        token_rows, new_tokens = sent.tokens.place(digests)
        widths[0] = rows(0, 0, batch.tokens, new_tokens)
        items = batch.rule_items
        if items is None:
            items, _ = program_items(observations)
        # Never allow route programs or bound programs to hit the unbound non-route shared table.
        tp_np = batch.token_programs.numpy()
        route_prog_slots = {int(tp_np[i]) for i, (_, rslot) in enumerate(tok_info) if rslot}
        prog_keys = []
        for slot_i, (effect, bindings) in enumerate(items):
            edig = encoded_effect_digest(effect, vocabulary)
            if bindings:
                prog_keys.append((
                    "b",
                    edig,
                    tuple((node, digests[source], role) for node, source, role in bindings),
                ))
            elif slot_i in route_prog_slots:
                prog_keys.append(("r", edig))
            else:
                prog_keys.append(edig)
        program_rows, new_programs = sent.programs.place(prog_keys)
    else:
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
            with torch.inference_mode(False):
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


_EMPTY_I64 = np.empty(0, dtype=np.int64)
_EMPTY_F32 = np.empty(0, dtype=np.float32)
_EMPTY_BOOL = np.empty(0, dtype=bool)
_G_INDEX = {name: i for i, name in enumerate(GLOBAL)}
_GRP_INDEX = {(b, name): _group(b, name) for b in range(BUCKETS) for name in GROUP}


def _pad_fields_cpu(row_lens, width, ids, kinds, nums):
    """Pad variable-length field rows into dense NumPy arrays on the CPU."""
    n = len(row_lens)
    mask = np.arange(width, dtype=np.int64)[None, :] < row_lens[:, None]
    out_ids = np.zeros((n, width), dtype=np.int64)
    out_kinds = np.zeros((n, width), dtype=np.int64)
    out_nums = np.zeros((n, width, NUMBER_WIDTH), dtype=np.float32)
    if len(ids):
        out_ids[mask] = ids
        out_kinds[mask] = kinds
        out_nums[mask] = nums.reshape(-1, NUMBER_WIDTH)
    return out_ids, out_kinds, out_nums, mask


class _H2DBundle:
    """Pack all tensors of an unpacked pass into one contiguous buffer per dtype
    so GPU unpack performs at most 3-4 async H2D copies and zero CUDA kernels."""

    _TORCH_DTYPES = {
        np.int64: torch.int64,
        np.int32: torch.int32,
        np.float32: torch.float32,
        bool: torch.bool,
    }

    def __init__(self, device):
        self.device = torch.device(device)
        self._bufs = {np.int64: [], np.int32: [], np.float32: [], bool: []}
        self._pos = {np.int64: 0, np.int32: 0, np.float32: 0, bool: 0}
        self._tensors = None

    def add(self, arr: np.ndarray, key):
        flat = arr.ravel()
        start = self._pos[key]
        end = start + flat.size
        if flat.size:
            self._bufs[key].append(flat)
            self._pos[key] = end
        return (key, start, end, arr.shape)

    def commit(self):
        self._tensors = {}
        for key, bufs in self._bufs.items():
            total = self._pos[key]
            if not total:
                self._tensors[key] = torch.empty(0, dtype=self._TORCH_DTYPES[key], device=self.device)
            else:
                self._tensors[key] = _stage(bufs, total, self.device)

    def get(self, handle):
        key, start, end, shape = handle
        return self._tensors[key][start:end].view(shape)


def unpack(messages, tables, *, extra=None):
    """The decisions of `pack`ed messages on the device of `tables` (`tables`), in their
    order, and the names they met which the vocabulary never registered.

    When `extra` is given (a dict of optional numpy arrays: `temperatures` float32,
    `private` int32, `value_rows` int64), they are staged inside the same H2D bundle
    and returned as a third dict element `(decisions, unregistered, moved_extra)`."""
    device = tables.tokens.device
    m_count = len(messages)
    headers = np.stack([message[0] for message in messages])
    int_lengths = headers[:, :INTEGERS]
    num_lengths = headers[:, INTEGERS : INTEGERS + NUMBERS]
    int_offsets = np.empty((m_count, INTEGERS), dtype=np.int64)
    int_offsets[:, 0] = 0
    np.cumsum(int_lengths[:, :-1], axis=1, out=int_offsets[:, 1:])
    num_offsets = np.empty((m_count, NUMBERS), dtype=np.int64)
    num_offsets[:, 0] = 0
    np.cumsum(num_lengths[:, :-1], axis=1, out=num_offsets[:, 1:])
    counts = headers[:, INTEGERS + NUMBERS : INTEGERS + NUMBERS + COUNTS]
    widths = headers[:, -WIDTHS:].max(0)
    starts = np.cumsum(counts, axis=0) - counts
    moves = np.where(MOVED_BY >= 0, starts[:, np.maximum(MOVED_BY, 0)] * MOVED_TIMES, 0)
    int_totals = int_lengths.sum(axis=0)
    num_totals = num_lengths.sum(axis=0)
    int_bufs = [m[1] for m in messages]
    num_bufs = [m[2] for m in messages]

    def get_int(col):
        total = int(int_totals[col])
        if not total:
            return _EMPTY_I64
        if m_count == 1:
            s = int(int_offsets[0, col])
            arr = int_bufs[0][s : s + total].astype(np.int64)
            mv = int(moves[0, col])
            if mv:
                arr += mv
            return arr
        lens = int_lengths[:, col]
        nz = np.flatnonzero(lens)
        if len(nz) == 1:
            i = int(nz[0])
            s = int(int_offsets[i, col])
            arr = int_bufs[i][s : s + total].astype(np.int64)
            mv = int(moves[i, col])
            if mv:
                arr += mv
            return arr
        out = np.empty(total, dtype=np.int64)
        pos = 0
        offs = int_offsets[:, col]
        mvs = moves[:, col]
        for i in nz:
            ii = int(i)
            ln = int(lens[ii])
            s = int(offs[ii])
            out[pos : pos + ln] = int_bufs[ii][s : s + ln]
            mv = int(mvs[ii])
            if mv:
                out[pos : pos + ln] += mv
            pos += ln
        return out

    def get_num(col):
        total = int(num_totals[col])
        if not total:
            return _EMPTY_F32
        if m_count == 1:
            s = int(num_offsets[0, col])
            return num_bufs[0][s : s + total]
        lens = num_lengths[:, col]
        nz = np.flatnonzero(lens)
        if len(nz) == 1:
            i = int(nz[0])
            s = int(num_offsets[i, col])
            return num_bufs[i][s : s + total]
        out = np.empty(total, dtype=np.float32)
        pos = 0
        offs = num_offsets[:, col]
        for i in nz:
            ii = int(i)
            ln = int(lens[ii])
            s = int(offs[ii])
            out[pos : pos + ln] = num_bufs[ii][s : s + ln]
            pos += ln
        return out

    single_stack = hasattr(tables, "program_vectors")
    buckets_by_size = ((0,), tuple(range(1, 7)), GROUPED[1]) if single_stack else GROUPED
    active_groups = [
        [bucket for bucket in buckets if counts[:, GROUPS + bucket].any()]
        for buckets in buckets_by_size
    ]
    active_groups = [p for p in active_groups if p]

    # When both new tokens and new programs exist in single_stack, pad their Fields to
    # the same width on CPU so SharedEncoder's Fields.cat avoids per-pass GPU F.pad calls.
    tok_rows_len = get_int(_G_INDEX["rows"])
    tok_w = int(widths[0])
    if single_stack and len(tok_rows_len) and active_groups:
        common_w = max(tok_w, *(int(widths[1 + b]) for pres in active_groups for b in pres))
        tok_w = common_w
    else:
        common_w = None

    bundle = _H2DBundle(device)
    tok_ids, tok_kinds, tok_nums, tok_mask = _pad_fields_cpu(
        tok_rows_len,
        tok_w,
        get_int(_G_INDEX["ids"]),
        get_int(_G_INDEX["kinds"]),
        get_num(0),
    )
    h_tok_ids = bundle.add(tok_ids, np.int64)
    h_tok_kinds = bundle.add(tok_kinds, np.int64)
    h_tok_nums = bundle.add(tok_nums, np.float32)
    h_tok_mask = bundle.add(tok_mask, bool)

    lengths_np = get_int(_G_INDEX["lengths"])
    ref_targets_np = get_int(_G_INDEX["reference_targets"])
    ref_sources_np = get_int(_G_INDEX["reference_sources"])
    ref_roles_np = get_int(_G_INDEX["reference_roles"])
    token_programs_np = get_int(_G_INDEX["token_programs"])
    token_rows_np = get_int(_G_INDEX["token_rows"])
    new_token_rows_np = get_int(_G_INDEX["new_token_rows"])
    in_combat_np = get_int(_G_INDEX["in_combat"]).astype(bool)

    if len(new_token_rows_np):
        rcounts = np.zeros(len(new_token_rows_np), dtype=np.int64)
        pos = 0
        for message, header in zip(messages, headers):
            sizes = message[1][: header[0]]
            end = pos + len(sizes)
            nonempty = sizes > 0
            if nonempty.any():
                numeric = message[2][: header[INTEGERS]].reshape(-1, NUMBER_WIDTH)[:, 7]
                rstarts = sizes.cumsum() - sizes
                rcounts[pos:end][nonempty] = np.maximum.reduceat(numeric, rstarts[nonempty])
            pos = end
        tables.host_counts[new_token_rows_np] = rcounts
    host_rules = (tables.host_counts[token_rows_np], token_programs_np)

    wanted_routes = set(host_rules[1][host_rules[0] != 0]) if single_stack else set()
    host_route_referenced = (
        bool(host_rules[0][ref_sources_np].any()) if (single_stack and len(ref_sources_np)) else False
    )

    group_specs = []
    for present in active_groups:
        length = 1 << present[-1]
        if len(present) == 1:
            b = present[0]
            first = (0,)
            g_rows = get_int(_GRP_INDEX[(b, "rows")])
            g_ids = get_int(_GRP_INDEX[(b, "ids")])
            g_kinds = get_int(_GRP_INDEX[(b, "kinds")])
            g_nums = get_num(1 + b)
            g_lengths = get_int(_GRP_INDEX[(b, "lengths")])
            g_ep = get_int(_GRP_INDEX[(b, "edge_program")])
            g_es = get_int(_GRP_INDEX[(b, "edge_source")])
            g_et = get_int(_GRP_INDEX[(b, "edge_target")])
            g_er = get_int(_GRP_INDEX[(b, "edge_relation")])
            g_bt = get_int(_GRP_INDEX[(b, "binding_targets")])
            g_bs = get_int(_GRP_INDEX[(b, "binding_sources")])
            g_br = get_int(_GRP_INDEX[(b, "binding_roles")])
            g_slots = get_int(_GRP_INDEX[(b, "slots")])
            g_nodes = get_int(_GRP_INDEX[(b, "nodes")])
            route_pairs = route_program_rows(g_slots, wanted_routes, 0) if wanted_routes else ()
        else:
            first = np.cumsum([0] + [int(counts[:, GROUPS + b].sum()) for b in present[:-1]])
            g_rows = np.concatenate([get_int(_GRP_INDEX[(b, "rows")]) for b in present])
            g_ids = np.concatenate([get_int(_GRP_INDEX[(b, "ids")]) for b in present])
            g_kinds = np.concatenate([get_int(_GRP_INDEX[(b, "kinds")]) for b in present])
            g_nums = np.concatenate([get_num(1 + b) for b in present])
            g_lengths = np.concatenate([get_int(_GRP_INDEX[(b, "lengths")]) for b in present])
            g_ep = np.concatenate([get_int(_GRP_INDEX[(b, "edge_program")]) + int(st) for b, st in zip(present, first)])
            g_es = np.concatenate([get_int(_GRP_INDEX[(b, "edge_source")]) for b in present])
            g_et = np.concatenate([get_int(_GRP_INDEX[(b, "edge_target")]) for b in present])
            g_er = np.concatenate([get_int(_GRP_INDEX[(b, "edge_relation")]) for b in present])
            g_bt = np.concatenate([
                (v // (1 << b) + int(st)) * length + v % (1 << b)
                for b, st in zip(present, first)
                for v in (get_int(_GRP_INDEX[(b, "binding_targets")]),)
            ])
            g_bs = np.concatenate([get_int(_GRP_INDEX[(b, "binding_sources")]) for b in present])
            g_br = np.concatenate([get_int(_GRP_INDEX[(b, "binding_roles")]) for b in present])
            slot_parts = [get_int(_GRP_INDEX[(b, "slots")]) for b in present]
            g_slots = np.concatenate(slot_parts)
            g_nodes = np.concatenate([
                (v // (1 << b) + int(st)) * length + v % (1 << b)
                for b, st in zip(present, first)
                for v in (get_int(_GRP_INDEX[(b, "nodes")]),)
            ])
            route_pairs = (
                tuple(
                    pair
                    for sp, st in zip(slot_parts, first)
                    for pair in route_program_rows(sp, wanted_routes, int(st))
                )
                if wanted_routes
                else ()
            )

        g_w = common_w if common_w is not None else int(max(widths[1 + b] for b in present))
        p_ids, p_kinds, p_nums, p_mask = _pad_fields_cpu(g_rows, g_w, g_ids, g_kinds, g_nums)
        g_edges = (
            np.stack((g_ep, g_es, g_et, g_er), axis=1)
            if len(g_ep)
            else np.empty((0, 4), dtype=np.int64)
        )
        group_specs.append((
            bundle.add(p_ids, np.int64),
            bundle.add(p_kinds, np.int64),
            bundle.add(p_nums, np.float32),
            bundle.add(p_mask, bool),
            length,
            bundle.add(g_lengths, np.int64),
            bundle.add(g_edges, np.int64),
            bundle.add(g_bt, np.int64),
            bundle.add(g_bs, np.int64),
            bundle.add(g_br, np.int64),
            bundle.add(g_slots, np.int64),
            bundle.add(g_nodes, np.int64),
            route_pairs,
        ))

    r_obs = get_int(_G_INDEX["relation_observation"])
    relations_np = (
        np.stack(
            (r_obs, get_int(_G_INDEX["relation_query"]), get_int(_G_INDEX["relation_key"]), get_int(_G_INDEX["relation_role"])),
            axis=1,
        )
        if len(r_obs)
        else np.empty((0, 4), dtype=np.int64)
    )
    action_widths = np.repeat(headers[:, -2], counts[:, OBSERVATIONS])
    max_act = int(widths[-2])
    act_mask = np.arange(max_act, dtype=np.int64)[None, :] < action_widths[:, None]
    actions_np = np.zeros((len(action_widths), max_act), dtype=np.int64)
    legal_np = np.zeros((len(action_widths), max_act), dtype=bool)
    raw_actions = get_int(_G_INDEX["actions"])
    raw_legal = get_int(_G_INDEX["legal"])
    if len(raw_actions):
        actions_np[act_mask] = raw_actions
        legal_np[act_mask] = raw_legal.astype(bool)

    h_lengths = bundle.add(lengths_np, np.int64)
    h_ref_t = bundle.add(ref_targets_np, np.int64)
    h_ref_s = bundle.add(ref_sources_np, np.int64)
    h_ref_r = bundle.add(ref_roles_np, np.int64)
    h_tok_progs = bundle.add(token_programs_np, np.int64)
    h_rels = bundle.add(relations_np, np.int64)
    h_actions = bundle.add(actions_np, np.int64)
    h_tok_rows = bundle.add(token_rows_np, np.int64)
    h_new_rows = bundle.add(new_token_rows_np, np.int64)
    h_in_combat = bundle.add(in_combat_np, bool)
    h_legal = bundle.add(legal_np, bool)

    extra_handles = {}
    if extra:
        for ek, earr in extra.items():
            if earr is not None:
                dt = earr.dtype.type
                key_dt = bool if dt is np.bool_ else dt
                extra_handles[ek] = bundle.add(earr, key_dt)

    bundle.commit()

    groups = [
        ProgramGroup(
            Fields(bundle.get(hi), bundle.get(hk), bundle.get(hn), bundle.get(hm)),
            length,
            bundle.get(h_len),
            bundle.get(h_edg),
            bundle.get(h_bt),
            bundle.get(h_bs),
            bundle.get(h_br),
            bundle.get(h_sl),
            bundle.get(h_nd),
            route_pairs,
        )
        for (hi, hk, hn, hm, length, h_len, h_edg, h_bt, h_bs, h_br, h_sl, h_nd, route_pairs) in group_specs
    ]
    phase_mode = (
        "combat"
        if len(in_combat_np) and bool(in_combat_np.all())
        else "outside"
        if len(in_combat_np) and not bool(in_combat_np.any())
        else "mixed"
    )
    batch = TableBatch(
        Fields(bundle.get(h_tok_ids), bundle.get(h_tok_kinds), bundle.get(h_tok_nums), bundle.get(h_tok_mask)),
        bundle.get(h_lengths),
        int(widths[-1]),
        bundle.get(h_ref_t),
        bundle.get(h_ref_s),
        bundle.get(h_ref_r),
        groups,
        0,
        bundle.get(h_tok_progs),
        bundle.get(h_rels),
        bundle.get(h_actions),
        [],
        bundle.get(h_tok_rows),
        bundle.get(h_new_rows),
        tables,
        host_lengths=lengths_np,
        host_rules=host_rules,
        in_combat=bundle.get(h_in_combat),
        phase_mode=phase_mode,
        host_in_combat=in_combat_np,
        host_route_referenced=host_route_referenced,
    )
    decisions = Decisions(batch, bundle.get(h_legal))
    unreg = sorted({name for message in messages for name in message[3]})
    if extra is not None:
        return decisions, unreg, {ek: bundle.get(eh) for ek, eh in extra_handles.items()}
    return decisions, unreg
