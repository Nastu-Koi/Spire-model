"""Compact per-run deduplicated flat binary observation cache for fast PPO Epoch 1 replay.

Sampling workers already parse every policy frame into an `Observation`. Encoding
the run's unique token rows, unique effect programs, per-step indices, legal masks,
labels, recorded distributions, and privileged rows into a zlib-1 compressed flat
array blob avoids re-running `gunzip + orjson + observation() + field_tensors()` in
Epoch 1 while staying ~25-50x smaller than pickled Python object graphs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import orjson
import torch

from main.data.index import sample_source
from main.data.shards import Sample, batch_pad_size, microbatches
from main.encoding.batch import Batch, Fields, ProgramGroup, route_program_rows
from main.encoding.fields import FieldRow, NUMBER_WIDTH, _encode_row, row_digest
from main.encoding.vocabulary import REFERENCE_ROLES
from main.env.control import is_policy_frame
from main.env.protocol import ProtocolError, segment_key
from main.network.critic import encode_private, pad_private
from main.network.policy import Replay, group_logs

CACHE_DIR = "obs-cache"
CACHE_INDEX = "obs-cache/index.jsonl"
ENTRY_CACHE_DIR = "entry-cache"
ENTRY_CACHE_INDEX = "entry-cache/index.jsonl"
CACHE_MAGIC = b"SPOC1"
_HEADER_STRUCT = struct.Struct("<5sI")
_BLOB_ROLL_BYTES = 64 * 1024 * 1024


def _digest_row(ids: np.ndarray, kinds: np.ndarray, nums: np.ndarray) -> bytes:
    clean_nums = np.where(nums == 0.0, 0.0, nums)
    h = hashlib.blake2b(digest_size=16)
    h.update(ids.tobytes())
    h.update(kinds.tobytes())
    h.update(clean_nums.tobytes())
    return h.digest()


def _encode_field_row(row, vocabulary):
    if type(row) is FieldRow:
        cache = getattr(row, "_encoded", None)
        if cache is None:
            cache = {}
            row._encoded = cache
        entry = cache.get(vocabulary.digest)
        if entry is None:
            entry = _encode_row(row, vocabulary)
            cache[vocabulary.digest] = entry
        return entry
    return _encode_row(row, vocabulary)


def encoded_row_digest(row, vocabulary) -> tuple[bytes, int]:
    """Cached 16-byte blake2b digest and route_slot matching obs-cache's row_digest_bytes."""
    if type(row) is FieldRow:
        cache = getattr(row, "_encoded", None)
        if cache is None:
            cache = {}
            row._encoded = cache
        dkey = (vocabulary.digest, "dig")
        hit = cache.get(dkey)
        if hit is not None:
            return hit
    ids, kinds, nums, _, _ = _encode_field_row(row, vocabulary)
    ids32 = np.asarray(ids, dtype=np.int32)
    kinds16 = np.asarray(kinds, dtype=np.int16)
    nums32 = np.asarray(nums, dtype=np.float32).reshape(-1, NUMBER_WIDTH)
    digest = _digest_row(ids32, kinds16, nums32)
    route_slot = 0
    if vocabulary.single_stack:
        for f in row:
            if f.name == "route_slot":
                route_slot = int(f.number[0])
                break
    result = (digest, route_slot)
    if type(row) is FieldRow:
        cache[dkey] = result
    return result


def encoded_effect_digest(effect, vocabulary) -> bytes:
    """Cached 16-byte blake2b digest matching obs-cache's prog_digest_bytes."""
    cache = getattr(effect, "_enc_digest", None)
    if cache is None:
        cache = {}
        effect._enc_digest = cache
    hit = cache.get(vocabulary.digest)
    if hit is not None:
        return hit
    edge_tbl = effect.edge_table(vocabulary).numpy().astype(np.int32, copy=False).reshape(-1, 3)
    h = hashlib.blake2b(digest_size=16)
    for node in effect.nodes:
        h.update(encoded_row_digest(node, vocabulary)[0])
    h.update(edge_tbl.tobytes())
    digest = h.digest()
    cache[vocabulary.digest] = digest
    return digest


def encode_run_cache(
    run: dict,
    obs_by_decision: dict,
    vocabulary,
    *,
    step_meta: dict[int, tuple] | None = None,
    priv_by_decision: dict[int, np.ndarray] | None = None,
) -> bytes | None:
    """Encode a completed run's already-parsed observations into a compact zlib-1 blob.

    Returns None if any policy frame's observation is missing from `obs_by_decision`.
    """
    macros = run.get("macros") or ()
    single_stack = bool(vocabulary.single_stack)
    rel_encode = vocabulary.relations.encode
    fld_encode = vocabulary.fields.encode
    before_unreg = set(vocabulary.unregistered())

    row_by_id: dict[int, int] = {}
    row_index: dict[bytes, int] = {}
    row_ids_list: list[np.ndarray] = []
    row_kinds_list: list[np.ndarray] = []
    row_nums_list: list[np.ndarray] = []
    row_offsets = [0]
    row_digests: list[bytes] = []
    row_route_slots: list[int] = []
    unregistered: set[str] = set()

    def intern_row(row) -> int:
        rid = id(row)
        slot = row_by_id.get(rid)
        if slot is not None:
            return slot
        ids, kinds, nums, unk_s, unk_f = _encode_field_row(row, vocabulary)
        if unk_s:
            unregistered.update(unk_s)
        if unk_f:
            unregistered.update(unk_f)
        digest, route_slot = encoded_row_digest(row, vocabulary)
        slot = row_index.get(digest)
        if slot is not None:
            row_by_id[rid] = slot
            return slot
        ids32 = np.asarray(ids, dtype=np.int32)
        kinds16 = np.asarray(kinds, dtype=np.int16)
        nums32 = np.asarray(nums, dtype=np.float32).reshape(-1, NUMBER_WIDTH)
        slot = len(row_index)
        row_index[digest] = slot
        row_by_id[rid] = slot
        row_ids_list.append(ids32)
        row_kinds_list.append(kinds16)
        row_nums_list.append(nums32)
        row_offsets.append(row_offsets[-1] + len(ids32))
        row_digests.append(digest)
        row_route_slots.append(route_slot)
        return slot

    prog_index: dict[int, int] = {}
    prog_node_offsets = [0]
    prog_node_rows: list[int] = []
    prog_edge_offsets = [0]
    prog_edges_list: list[np.ndarray] = []
    prog_digests: list[bytes] = []

    def intern_effect(effect) -> int:
        eid = id(effect)
        slot = prog_index.get(eid)
        if slot is not None:
            return slot
        node_ids = [intern_row(node) for node in effect.nodes]
        edge_tbl = effect.edge_table(vocabulary).numpy().astype(np.int32, copy=False).reshape(-1, 3)
        h = hashlib.blake2b(digest_size=16)
        for nid in node_ids:
            h.update(row_digests[nid])
        h.update(edge_tbl.tobytes())
        slot = len(prog_index)
        prog_index[eid] = slot
        prog_node_rows.extend(node_ids)
        prog_node_offsets.append(len(prog_node_rows))
        prog_edges_list.append(edge_tbl)
        prog_edge_offsets.append(prog_edge_offsets[-1] + len(edge_tbl))
        prog_digests.append(h.digest())
        return slot

    macro_indices: list[int] = []
    macro_step_offsets = [0]
    macro_phases: list[str] = []
    macro_fight: list[bool] = []
    macro_old_lp: list[float] = []
    macro_temp: list[float] = []
    priv_offsets = [0]
    priv_rows_list: list[np.ndarray] = []

    step_n_tokens: list[int] = []
    step_cap_tokens: list[int] = []
    step_in_combat: list[bool] = []
    step_labels: list[int] = []
    step_token_offsets = [0]
    token_row_ids: list[int] = []
    token_prog_ids: list[int] = []
    step_binding_offsets = [0]
    bindings_list: list[tuple[int, int, int, int]] = []
    step_edge_offsets = [0]
    edges_list: list[tuple[int, int, int, int]] = []
    step_action_offsets = [0]
    actions_list: list[int] = []
    masks_list: list[bool] = []
    drawn_list: list[float] | None = []
    teacher_list: list[float] | None = []

    for macro_idx, macro in enumerate(macros):
        if "steps" not in macro:
            continue
        steps = macro["steps"]
        if not steps:
            continue
        segment = None
        first_frame = None
        first_raw_frame = None
        first_decision_id = None
        step_count = 0
        for step in steps:
            raw_frame = step["frame"]
            meta_hit = step_meta.get(id(raw_frame)) if (step_meta is not None and isinstance(raw_frame, (bytes, bytearray, memoryview))) else None
            if meta_hit is not None:
                current, candidates, decision_id, is_pol = meta_hit
                frame = None
            else:
                frame = orjson.loads(zlib.decompress(raw_frame)) if isinstance(raw_frame, (bytes, bytearray, memoryview)) else raw_frame
                current = segment_key(frame)
                candidates = frame["legal"]["candidates"]
                is_pol = is_policy_frame(frame)
                decision_id = frame["routing"]["decision_id"] if is_pol else None
            if segment is None:
                segment = current
            elif segment != current:
                raise ProtocolError("Macro crosses a decoder reset/reveal boundary")
            if not any(c["candidate_ref"] == step["candidate_ref"] for c in candidates):
                raise ProtocolError("Recorded label is absent from the engine legal set")
            if not is_pol:
                continue
            obs = obs_by_decision.get(decision_id)
            if obs is None:
                return None
            if first_decision_id is None:
                first_frame = frame
                first_raw_frame = raw_frame
                first_decision_id = decision_id
            indices, members = obs.candidate_layout(candidates)
            label = next(i for c, i in zip(candidates, indices) if c["candidate_ref"] == step["candidate_ref"])
            step_n_tokens.append(len(obs.tokens))
            step_cap_tokens.append(obs.capacity_tokens)
            step_in_combat.append(bool(obs.in_combat))
            step_labels.append(label)

            for tok_local, (row, effect) in enumerate(zip(obs.tokens, obs.effects)):
                token_row_ids.append(intern_row(row))
                token_prog_ids.append(intern_effect(effect))
                for node, ref, role in effect.bindings:
                    if ref not in obs.refs:
                        raise ValueError("Unresolved effect-program entity reference")
                    bindings_list.append((tok_local, node, obs.refs[ref], fld_encode("binding." + role)))
            step_token_offsets.append(len(token_row_ids))
            step_binding_offsets.append(len(bindings_list))

            for query, key, role in obs.edges:
                rel_id = rel_encode(role)
                if role in REFERENCE_ROLES or (single_stack and role == "route_summary"):
                    ref_fid = fld_encode("reference." + role)
                else:
                    ref_fid = -1
                edges_list.append((query, key, rel_id, ref_fid))
            step_edge_offsets.append(len(edges_list))

            actions_list.extend(obs.action_indices)
            masks_list.extend(bool(group) for group in members)
            if drawn_list is not None:
                if "log_probs" in step:
                    drawn_list.extend(group_logs(indices, step["log_probs"], len(members)))
                else:
                    drawn_list = None
            if teacher_list is not None:
                if "teacher_log_probs" in step:
                    teacher_list.extend(group_logs(indices, step["teacher_log_probs"], len(members)))
                else:
                    teacher_list = None
            step_action_offsets.append(len(actions_list))
            step_count += 1

        if step_count == 0:
            continue
        macro_indices.append(macro_idx)
        macro_step_offsets.append(len(step_n_tokens))
        macro_phases.append(str(macro.get("phase") or ""))
        macro_fight.append(macro.get("fight") is not None)
        olp = macro.get("old_log_prob")
        macro_old_lp.append(math.nan if olp is None else float(olp))
        tmp = macro.get("temperature")
        macro_temp.append(math.nan if tmp is None else float(tmp))
        cached_priv = priv_by_decision.get(first_decision_id) if priv_by_decision is not None else None
        if cached_priv is not None:
            priv = cached_priv.astype(np.int32, copy=False)
        else:
            if first_frame is None:
                first_frame = orjson.loads(zlib.decompress(first_raw_frame))
            priv = encode_private(first_frame.get("privileged", ())).astype(np.int32, copy=False)
        priv_rows_list.append(priv)
        priv_offsets.append(priv_offsets[-1] + len(priv))

    unregistered |= set(vocabulary.unregistered()) - before_unreg

    arrays: dict[str, np.ndarray] = {
        "row_offsets": np.asarray(row_offsets, dtype=np.int32),
        "row_ids": np.concatenate(row_ids_list) if row_ids_list else np.empty(0, dtype=np.int32),
        "row_kinds": np.concatenate(row_kinds_list) if row_kinds_list else np.empty(0, dtype=np.int16),
        "row_numbers": np.concatenate(row_nums_list, axis=0) if row_nums_list else np.empty((0, NUMBER_WIDTH), dtype=np.float32),
        "row_digests": np.frombuffer(b"".join(row_digests), dtype=np.uint8).reshape(-1, 16) if row_digests else np.empty((0, 16), dtype=np.uint8),
        "row_route_slots": np.asarray(row_route_slots, dtype=np.int16),
        "prog_node_offsets": np.asarray(prog_node_offsets, dtype=np.int32),
        "prog_node_rows": np.asarray(prog_node_rows, dtype=np.int32),
        "prog_edge_offsets": np.asarray(prog_edge_offsets, dtype=np.int32),
        "prog_edges": np.concatenate(prog_edges_list, axis=0) if prog_edges_list else np.empty((0, 3), dtype=np.int32),
        "prog_digests": np.frombuffer(b"".join(prog_digests), dtype=np.uint8).reshape(-1, 16) if prog_digests else np.empty((0, 16), dtype=np.uint8),
        "macro_indices": np.asarray(macro_indices, dtype=np.int32),
        "macro_step_offsets": np.asarray(macro_step_offsets, dtype=np.int32),
        "macro_fight": np.asarray(macro_fight, dtype=np.bool_),
        "macro_old_lp": np.asarray(macro_old_lp, dtype=np.float64),
        "macro_temp": np.asarray(macro_temp, dtype=np.float64),
        "priv_offsets": np.asarray(priv_offsets, dtype=np.int32),
        "priv_rows": np.concatenate(priv_rows_list, axis=0) if priv_rows_list else np.empty((0, 4), dtype=np.int32),
        "step_n_tokens": np.asarray(step_n_tokens, dtype=np.int16),
        "step_cap_tokens": np.asarray(step_cap_tokens, dtype=np.int16),
        "step_in_combat": np.asarray(step_in_combat, dtype=np.bool_),
        "step_labels": np.asarray(step_labels, dtype=np.int16),
        "step_token_offsets": np.asarray(step_token_offsets, dtype=np.int32),
        "token_row_ids": np.asarray(token_row_ids, dtype=np.int32),
        "token_prog_ids": np.asarray(token_prog_ids, dtype=np.int32),
        "step_binding_offsets": np.asarray(step_binding_offsets, dtype=np.int32),
        "bindings": np.asarray(bindings_list, dtype=np.int32).reshape(-1, 4) if bindings_list else np.empty((0, 4), dtype=np.int32),
        "step_edge_offsets": np.asarray(step_edge_offsets, dtype=np.int32),
        "edges": np.asarray(edges_list, dtype=np.int32).reshape(-1, 4) if edges_list else np.empty((0, 4), dtype=np.int32),
        "step_action_offsets": np.asarray(step_action_offsets, dtype=np.int32),
        "actions": np.asarray(actions_list, dtype=np.int16),
        "masks": np.asarray(masks_list, dtype=np.bool_),
    }
    if drawn_list is not None:
        arrays["drawn"] = np.asarray(drawn_list, dtype=np.float32)
    if teacher_list is not None:
        arrays["teacher"] = np.asarray(teacher_list, dtype=np.float32)

    layout = []
    chunks = []
    offset = 0
    for name, arr in arrays.items():
        contig = np.ascontiguousarray(arr)
        raw = contig.tobytes()
        # Keep 8-byte alignment for zero-copy numpy views.
        pad = (-offset) & 7
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        layout.append((name, str(contig.dtype), list(contig.shape), offset, len(raw)))
        chunks.append(raw)
        offset += len(raw)

    meta = json.dumps({
        "vocab": vocabulary.digest,
        "single_stack": single_stack,
        "run_id": run.get("run_id"),
        "character": run.get("character"),
        "ascension": run.get("ascension"),
        "source": sample_source(run),
        "macro_phases": macro_phases,
        "unregistered": sorted(unregistered),
        "arrays": layout,
    }, separators=(",", ":")).encode("utf-8")
    payload = _HEADER_STRUCT.pack(CACHE_MAGIC, len(meta)) + meta + b"".join(chunks)
    return zlib.compress(payload, level=1)


@dataclass
class CachedRun:
    """Zero-copy numpy views over one decoded run's flat observation cache."""

    run_id: str | None
    character: str | None
    ascension: int | None
    source: str | None
    macro_phases: list[str]
    unregistered: list[str]
    single_stack: bool
    macro_pos: dict[int, int]
    arrays: dict[str, np.ndarray]
    row_digest_bytes: list[bytes]
    prog_digest_bytes: list[bytes]
    _buf: bytes

    def macro_lengths(self, macro_idx: int, *, first_only: bool = False) -> tuple[tuple[int, int], ...]:
        pos = self.macro_pos[macro_idx]
        s0 = int(self.arrays["macro_step_offsets"][pos])
        s1 = int(self.arrays["macro_step_offsets"][pos + 1])
        if first_only:
            s1 = min(s0 + 1, s1)
        caps = self.arrays["step_cap_tokens"]
        aoff = self.arrays["step_action_offsets"]
        return tuple((int(caps[s]), int(aoff[s + 1] - aoff[s])) for s in range(s0, s1))

    def samples(self, weights, *, include=None, exclude=None, combat=None, first_only=False) -> list[Sample]:
        arr = self.arrays
        m_indices = arr["macro_indices"].tolist()
        m_offs = arr["macro_step_offsets"].tolist()
        m_fight = arr["macro_fight"].tolist()
        m_olp = arr["macro_old_lp"].tolist()
        m_tmp = arr["macro_temp"].tolist()
        out = []
        for pos, midx in enumerate(m_indices):
            fight = bool(m_fight[pos])
            if combat is not None and fight != combat:
                continue
            key = (self.run_id, midx)
            if include is not None and key not in include:
                continue
            if exclude and key in exclude:
                continue
            phase = self.macro_phases[pos]
            branches = m_offs[pos + 1] - m_offs[pos]
            olp = None if math.isnan(m_olp[pos]) else m_olp[pos]
            tmp = None if math.isnan(m_tmp[pos]) else m_tmp[pos]
            item = Sample(
                None,
                self.character,
                self.run_id,
                weights[self.character, phase, self.source],
                phase,
                branches,
                self.ascension,
                self.source,
                midx,
                olp,
                tmp,
                fight=fight,
            )
            item._lengths = self.macro_lengths(midx, first_only=first_only)
            out.append(item)
        return out


def decode_run_cache(blob: bytes, vocabulary) -> CachedRun | None:
    """Decompress and decode a cached run blob, returning None on contract mismatch."""
    try:
        raw = zlib.decompress(blob)
    except zlib.error:
        return None
    if len(raw) < _HEADER_STRUCT.size:
        return None
    magic, meta_len = _HEADER_STRUCT.unpack_from(raw, 0)
    if magic != CACHE_MAGIC or len(raw) < _HEADER_STRUCT.size + meta_len:
        return None
    meta = json.loads(raw[_HEADER_STRUCT.size : _HEADER_STRUCT.size + meta_len])
    if meta.get("vocab") != vocabulary.digest or bool(meta.get("single_stack")) != bool(vocabulary.single_stack):
        return None
    base = _HEADER_STRUCT.size + meta_len
    arrays = {}
    for name, dtype_str, shape, off, nbytes in meta["arrays"]:
        arr = np.frombuffer(raw, dtype=np.dtype(dtype_str), count=int(np.prod(shape)), offset=base + off)
        arrays[name] = arr.reshape(shape)
    macro_indices = arrays["macro_indices"]
    macro_pos = {int(midx): pos for pos, midx in enumerate(macro_indices.tolist())}
    row_digest_bytes = [bytes(row) for row in arrays["row_digests"]]
    prog_digest_bytes = [bytes(row) for row in arrays["prog_digests"]]
    return CachedRun(
        run_id=meta.get("run_id"),
        character=meta.get("character"),
        ascension=meta.get("ascension"),
        source=meta.get("source"),
        macro_phases=meta.get("macro_phases", []),
        unregistered=meta.get("unregistered", []),
        single_stack=bool(meta.get("single_stack")),
        macro_pos=macro_pos,
        arrays=arrays,
        row_digest_bytes=row_digest_bytes,
        prog_digest_bytes=prog_digest_bytes,
        _buf=raw,
    )


def _pack_fields_from_refs(refs: list[tuple[CachedRun, int]], width: int | None = None) -> Fields:
    n = len(refs)
    if width is None:
        width = 1
        for run, rid in refs:
            ro = run.arrays["row_offsets"]
            m = int(ro[rid + 1] - ro[rid])
            if m > width:
                width = m
    ids = np.zeros((n, width), dtype=np.int64)
    kinds = np.zeros((n, width), dtype=np.int64)
    numbers = np.zeros((n, width, NUMBER_WIDTH), dtype=np.float32)
    mask = np.zeros((n, width), dtype=bool)
    for i, (run, rid) in enumerate(refs):
        ro = run.arrays["row_offsets"]
        a, b = int(ro[rid]), int(ro[rid + 1])
        m = b - a
        if m:
            ids[i, :m] = run.arrays["row_ids"][a:b]
            kinds[i, :m] = run.arrays["row_kinds"][a:b]
            numbers[i, :m] = run.arrays["row_numbers"][a:b]
            mask[i, :m] = True
    return Fields(
        torch.from_numpy(ids),
        torch.from_numpy(kinds),
        torch.from_numpy(numbers),
        torch.from_numpy(mask),
    )


def pack_cached_replay(macros_spec: list[tuple[CachedRun, int]], vocabulary, *, pad_to: int | None = None, first_only: bool = False) -> Replay:
    """Assemble a bit-exact `Replay` microbatch directly from decoded `CachedRun`s."""
    single_stack = bool(vocabulary.single_stack)
    unregistered: set[str] = set()

    owners: list[int] = []
    first: list[int] = []
    step_lengths: list[int] = []
    in_combat_list: list[bool] = []
    labels_list: list[int] = []
    priv_rows: list[np.ndarray] = []

    all_token_refs: list[tuple[CachedRun, int]] = []
    all_route_slots: list[int] = []

    ref_targets: list[int] = []
    ref_sources: list[int] = []
    ref_roles: list[int] = []
    rel_chunks: list[np.ndarray] = []

    prog_map: dict[tuple[bytes, tuple], int] = {}
    prog_specs: list[tuple[CachedRun, int, tuple[tuple[int, int, int], ...]]] = []
    token_programs: list[int] = []

    action_slices: list[np.ndarray] = []
    mask_slices: list[np.ndarray] = []
    drawn_slices: list[np.ndarray] | None = []
    teacher_slices: list[np.ndarray] | None = []

    obs_index = 0
    token_offset = 0

    for macro_out_idx, (run, macro_idx) in enumerate(macros_spec):
        if run.unregistered:
            unregistered.update(run.unregistered)
        pos = run.macro_pos[macro_idx]
        arr = run.arrays
        s0 = int(arr["macro_step_offsets"][pos])
        s1 = int(arr["macro_step_offsets"][pos + 1])
        if first_only:
            s1 = min(s0 + 1, s1)
        if s0 == s1:
            raise ProtocolError("Macros without policy decisions are not training samples")

        p0 = int(arr["priv_offsets"][pos])
        p1 = int(arr["priv_offsets"][pos + 1])
        priv_rows.append(arr["priv_rows"][p0:p1].astype(np.int64, copy=False))
        first.append(obs_index)

        has_drawn = "drawn" in arr
        has_teacher = "teacher" in arr
        if not has_drawn:
            drawn_slices = None
        if not has_teacher:
            teacher_slices = None

        step_n_tokens = arr["step_n_tokens"]
        step_in_combat = arr["step_in_combat"]
        step_labels = arr["step_labels"]
        step_tok_off = arr["step_token_offsets"]
        tok_rids = arr["token_row_ids"]
        tok_pids = arr["token_prog_ids"]
        step_bind_off = arr["step_binding_offsets"]
        binds = arr["bindings"]
        step_edge_off = arr["step_edge_offsets"]
        edges = arr["edges"]
        step_act_off = arr["step_action_offsets"]
        acts = arr["actions"]
        msks = arr["masks"]
        rslots = arr["row_route_slots"]
        pdigs = run.prog_digest_bytes

        for s in range(s0, s1):
            n_tok = int(step_n_tokens[s])
            owners.append(macro_out_idx)
            step_lengths.append(n_tok)
            in_combat_list.append(bool(step_in_combat[s]))
            labels_list.append(int(step_labels[s]))

            t0, t1 = int(step_tok_off[s]), int(step_tok_off[s + 1])
            s_rids = tok_rids[t0:t1].tolist()
            s_pids = tok_pids[t0:t1].tolist()
            for rid in s_rids:
                all_token_refs.append((run, rid))
                if single_stack:
                    all_route_slots.append(int(rslots[rid]))

            b0, b1 = int(step_bind_off[s]), int(step_bind_off[s + 1])
            by_tok: dict[int, list[tuple[int, int, int]]] | None = None
            if b1 > b0:
                by_tok = {}
                for tok_local, node, ref_tok, role_fid in binds[b0:b1].tolist():
                    by_tok.setdefault(tok_local, []).append((node, token_offset + ref_tok, role_fid))

            for tok_local, pid in enumerate(s_pids):
                tok_binds = tuple(by_tok[tok_local]) if by_tok is not None and tok_local in by_tok else ()
                pkey = (pdigs[pid], tok_binds)
                pslot = prog_map.get(pkey)
                if pslot is None:
                    pslot = len(prog_specs)
                    prog_map[pkey] = pslot
                    prog_specs.append((run, pid, tok_binds))
                token_programs.append(pslot)

            e0, e1 = int(step_edge_off[s]), int(step_edge_off[s + 1])
            if e1 > e0:
                se = edges[e0:e1]
                rel = np.empty((len(se), 4), dtype=np.int64)
                rel[:, 0] = obs_index
                rel[:, 1] = se[:, 0]
                rel[:, 2] = se[:, 1]
                rel[:, 3] = se[:, 2]
                rel_chunks.append(rel)
                ref_mask = se[:, 3] >= 0
                if ref_mask.any():
                    re_sub = se[ref_mask]
                    ref_targets.extend((re_sub[:, 0].astype(np.int64) + token_offset).tolist())
                    ref_sources.extend((re_sub[:, 1].astype(np.int64) + token_offset).tolist())
                    ref_roles.extend(re_sub[:, 3].astype(np.int64).tolist())

            a0, a1 = int(step_act_off[s]), int(step_act_off[s + 1])
            action_slices.append(acts[a0:a1])
            mask_slices.append(msks[a0:a1])
            if drawn_slices is not None:
                drawn_slices.append(arr["drawn"][a0:a1])
            if teacher_slices is not None:
                teacher_slices.append(arr["teacher"][a0:a1])

            obs_index += 1
            token_offset += n_tok

    if single_stack and ref_targets:
        refs_sorted = sorted(zip(ref_targets, ref_sources, ref_roles), key=lambda entry: entry[0])
        ref_targets, ref_sources, ref_roles = (list(c) for c in zip(*refs_sorted))

    host_rules = None
    wanted_routes: set[int] = set()
    host_route_referenced = None
    if single_stack:
        route_arr = np.asarray(all_route_slots, dtype=np.int64)
        prog_arr = np.asarray(token_programs, dtype=np.int64)
        host_rules = (route_arr, prog_arr)
        wanted_routes = set(prog_arr[route_arr != 0].tolist())
        host_route_referenced = (
            bool(np.any(route_arr[ref_sources])) if (ref_sources and wanted_routes) else False
        )

    # Distinct token + program-node row deduplication across the microbatch.
    place: dict[bytes, int] = {}
    unique_refs: list[tuple[CachedRun, int]] = []
    tok_idx_list: list[int] = []
    for run, rid in all_token_refs:
        dig = run.row_digest_bytes[rid]
        slot = place.get(dig)
        if slot is None:
            slot = len(unique_refs)
            place[dig] = slot
            unique_refs.append((run, rid))
        tok_idx_list.append(slot)

    by_length: dict[int, list[int]] = {}
    for slot, (run, pid, _) in enumerate(prog_specs):
        pno = run.arrays["prog_node_offsets"]
        n_nodes = int(pno[pid + 1] - pno[pid])
        by_length.setdefault(1 << (n_nodes - 1).bit_length(), []).append(slot)

    groups: list[ProgramGroup] = []
    for length, slots in sorted(by_length.items()):
        p_refs: list[tuple[CachedRun, int]] = []
        p_field_idx: list[int] = []
        p_lengths: list[int] = []
        p_nodes: list[int] = []
        p_edges_chunks: list[np.ndarray] = []
        b_targets: list[int] = []
        b_sources: list[int] = []
        b_roles: list[int] = []
        for local_row, slot in enumerate(slots):
            run, pid, tok_binds = prog_specs[slot]
            arr = run.arrays
            n0, n1 = int(arr["prog_node_offsets"][pid]), int(arr["prog_node_offsets"][pid + 1])
            n_nodes = n1 - n0
            if single_stack:
                rdigs = run.row_digest_bytes
                for nr in arr["prog_node_rows"][n0:n1].tolist():
                    dig = rdigs[nr]
                    fslot = place.get(dig)
                    if fslot is None:
                        fslot = len(unique_refs)
                        place[dig] = fslot
                        unique_refs.append((run, nr))
                    p_field_idx.append(fslot)
            else:
                for nr in arr["prog_node_rows"][n0:n1].tolist():
                    p_refs.append((run, nr))
            p_nodes.extend(local_row * length + j for j in range(n_nodes))
            p_lengths.append(n_nodes)
            e0, e1 = int(arr["prog_edge_offsets"][pid]), int(arr["prog_edge_offsets"][pid + 1])
            if e1 > e0:
                pe = arr["prog_edges"][e0:e1]
                padded = np.empty((len(pe), 4), dtype=np.int64)
                padded[:, 0] = local_row
                padded[:, 1:] = pe
                p_edges_chunks.append(padded)
            for node, source, role_fid in tok_binds:
                b_targets.append(local_row * length + node)
                b_sources.append(source)
                b_roles.append(role_fid)
        edges_tensor = (
            torch.from_numpy(np.concatenate(p_edges_chunks, axis=0))
            if p_edges_chunks
            else torch.empty((0, 4), dtype=torch.long)
        )
        groups.append(
            ProgramGroup(
                None if single_stack else _pack_fields_from_refs(p_refs),
                length,
                torch.tensor(p_lengths, dtype=torch.long),
                edges_tensor,
                torch.tensor(b_targets, dtype=torch.long),
                torch.tensor(b_sources, dtype=torch.long),
                torch.tensor(b_roles, dtype=torch.long),
                torch.as_tensor(slots, dtype=torch.long),
                torch.tensor(p_nodes, dtype=torch.long),
                route_program_rows(slots, wanted_routes) if wanted_routes else (),
                field_index=torch.tensor(p_field_idx, dtype=torch.long) if single_stack else None,
            )
        )

    if single_stack or len(unique_refs) < len(all_token_refs):
        token_fields = _pack_fields_from_refs(unique_refs)
        token_index = torch.tensor(tok_idx_list, dtype=torch.long)
    else:
        token_fields = _pack_fields_from_refs(all_token_refs)
        token_index = None

    action_width = max((len(a) for a in action_slices), default=0)
    actions_np = np.zeros((obs_index, action_width), dtype=np.int64)
    masks_np = np.zeros((obs_index, action_width), dtype=bool)
    for i, (a, m) in enumerate(zip(action_slices, mask_slices)):
        w = len(a)
        if w:
            actions_np[i, :w] = a
            masks_np[i, :w] = m

    drawn_tensor = None
    if drawn_slices is not None:
        drawn_np = np.full((obs_index, action_width), -math.inf, dtype=np.float32)
        for i, d in enumerate(drawn_slices):
            drawn_np[i, : len(d)] = d
        drawn_tensor = torch.from_numpy(drawn_np)

    teacher_tensor = None
    if teacher_slices is not None:
        teacher_np = np.full((obs_index, action_width), -math.inf, dtype=np.float32)
        for i, t in enumerate(teacher_slices):
            teacher_np[i, : len(t)] = t
        teacher_tensor = torch.from_numpy(teacher_np)

    relations_tensor = (
        torch.from_numpy(np.concatenate(rel_chunks, axis=0))
        if rel_chunks
        else torch.empty((0, 4), dtype=torch.long)
    )
    host_lengths = np.asarray(step_lengths, dtype=np.int64)
    in_combat_tensor = torch.tensor(in_combat_list, dtype=torch.bool)
    phase_mode = (
        "combat"
        if in_combat_list and all(in_combat_list)
        else "outside"
        if in_combat_list and not any(in_combat_list)
        else "mixed"
    )
    unreg_sorted = sorted(unregistered)
    if unreg_sorted:
        vocabulary.report(unreg_sorted)

    batch = Batch(
        token_fields,
        torch.tensor(step_lengths, dtype=torch.long),
        max(max(step_lengths), pad_to or 0),
        torch.tensor(ref_targets, dtype=torch.long),
        torch.tensor(ref_sources, dtype=torch.long),
        torch.tensor(ref_roles, dtype=torch.long),
        groups,
        len(prog_specs),
        torch.tensor(token_programs, dtype=torch.long),
        relations_tensor,
        torch.from_numpy(actions_np),
        unreg_sorted,
        rule_items=None,
        token_index=token_index,
        host_lengths=host_lengths,
        host_rules=host_rules,
        in_combat=in_combat_tensor,
        phase_mode=phase_mode,
        host_route_referenced=host_route_referenced,
    )
    return Replay(
        batch,
        torch.from_numpy(masks_np),
        torch.tensor(labels_list, dtype=torch.long),
        torch.tensor(owners, dtype=torch.long),
        torch.tensor(first, dtype=torch.long),
        drawn_tensor,
        teacher_tensor,
        privileged=pad_private(priv_rows),
    )


def pack_cached_logical(logical: list[Sample], start: int, runs_by_id: dict[str, CachedRun], vocabulary, config, skip=None, *, first_only: bool = False):
    """Pack one logical batch of cached `Sample`s into `[(positions, Replay | None), ...]`."""
    if skip:
        dropped = [item for item in logical if (item.run_id, item.index) in skip]
        kept = [item for item in logical if (item.run_id, item.index) not in skip]
    else:
        dropped, kept = [], logical
    position = {id(item): start + index for index, item in enumerate(logical)}
    for item in kept:
        if item._lengths is None:
            item._lengths = runs_by_id[item.run_id].macro_lengths(item.index, first_only=first_only)
    parts = [
        (
            [position[id(item)] for item in micro],
            pack_cached_replay(
                [(runs_by_id[item.run_id], item.index) for item in micro],
                vocabulary,
                pad_to=batch_pad_size(micro, config),
                first_only=first_only,
            ),
        )
        for micro in microbatches(kept, config)
    ]
    if dropped:
        parts.append(([position[id(item)] for item in dropped], None))
    return parts


def pack_cached_batch(items: list[tuple[CachedRun, int]], vocabulary, *, pad_to: int | None = None) -> Batch:
    """Assemble a bit-exact public `Batch` directly from decoded `CachedRun` step entries."""
    return pack_cached_replay(items, vocabulary, pad_to=pad_to, first_only=True).batch


class ObsCacheWriter:
    """Append-only binary sidecar writer aligned with `WaveWriter`."""

    def __init__(self, directory, *, resume: bool = False, subdir: str = CACHE_DIR, lazy: bool = False):
        self.directory = Path(directory)
        self.subdir = subdir
        self.cache_dir = self.directory / subdir
        self.index_path = self.cache_dir / "index.jsonl"
        self._resume = resume
        self.index = None
        self._bin_num = 0
        self._bin_name: str | None = None
        self._bin_stream = None
        self._bin_size = 0
        if not lazy or (resume and self.index_path.is_file()):
            self._open_index()

    def _open_index(self):
        if self.index is not None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index = self.index_path.open("ab" if self._resume else "wb")
        if self._resume:
            existing = sorted(self.cache_dir.glob("*.bin"))
            if existing:
                self._bin_num = int(existing[-1].stem) + 1

    def tell(self) -> int:
        return 0 if self.index is None else self.index.tell()

    def _ensure_bin(self):
        self._open_index()
        if self._bin_stream is None or self._bin_size >= _BLOB_ROLL_BYTES:
            if self._bin_stream is not None:
                self._bin_stream.close()
            while (self.cache_dir / f"{self._bin_num:05d}.bin").exists():
                self._bin_num += 1
            self._bin_name = f"{self._bin_num:05d}.bin"
            self._bin_stream = (self.cache_dir / self._bin_name).open("xb")
            self._bin_size = 0
            self._bin_num += 1

    def write(self, run_id: str, blob: bytes):
        self._ensure_bin()
        offset = self._bin_size
        self._bin_stream.write(blob)
        self._bin_stream.flush()
        self._bin_size += len(blob)
        entry = (json.dumps({"run_id": run_id, "file": self._bin_name, "offset": offset, "length": len(blob)},
                            separators=(",", ":")) + "\n").encode("utf-8")
        self.index.write(entry)
        self.index.flush()

    def close(self):
        if self._bin_stream is not None:
            self._bin_stream.close()
            self._bin_stream = None
        if self.index is not None and not self.index.closed:
            self.index.close()


class ObsCacheReader:
    """Random-access reader over one or more wave directories' `obs-cache/` (or `entry-cache/`) sidecars."""

    def __init__(self, directories, *, subdir: str = CACHE_DIR):
        if isinstance(directories, (str, os.PathLike)):
            directories = [directories]
        self.subdir = subdir
        self.entries: dict[str, tuple[Path, int, int]] = {}
        self.entries_by_dir: dict[Path, dict[str, tuple[Path, int, int]]] = {}
        for d in directories:
            dpath = Path(d)
            cache_dir = dpath / subdir
            idx_path = cache_dir / "index.jsonl"
            if not idx_path.is_file() or idx_path.stat().st_size == 0:
                continue
            by_dir = self.entries_by_dir.setdefault(cache_dir.resolve(), {})
            with idx_path.open("rb") as stream:
                for line in stream:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    loc = (cache_dir / row["file"], int(row["offset"]), int(row["length"]))
                    self.entries[row["run_id"]] = loc
                    by_dir[row["run_id"]] = loc

    def has_all(self, run_ids) -> bool:
        return all(rid in self.entries for rid in run_ids)

    def read_run(self, run_id: str, vocabulary, *, cache_dir: str | os.PathLike | None = None) -> CachedRun | None:
        if cache_dir is not None:
            loc = self.entries_by_dir.get(Path(cache_dir).resolve(), {}).get(run_id)
        else:
            loc = self.entries.get(run_id)
        if loc is None:
            return None
        path, offset, length = loc
        if not path.is_file():
            return None
        with path.open("rb") as stream:
            stream.seek(offset)
            blob = stream.read(length)
        if len(blob) != length:
            return None
        return decode_run_cache(blob, vocabulary)


def merge_obs_cache(stage_dir: Path, rank_dirs: list[Path], *, subdir: str = CACHE_DIR):
    """Merge per-rank `obs-cache/` (or `entry-cache/`) sidecars into `stage_dir / subdir` using hard links."""
    stage_cache = stage_dir / subdir
    existing_bins = sorted(stage_cache.glob("*.bin")) if stage_cache.is_dir() else []
    next_num = (int(existing_bins[-1].stem) + 1) if existing_bins else 0
    stage_index = stage_cache / "index.jsonl"

    for source in rank_dirs:
        src_cache = source / subdir
        src_index = src_cache / "index.jsonl"
        if not src_index.is_file() or src_index.stat().st_size == 0:
            continue
        stage_cache.mkdir(parents=True, exist_ok=True)
        file_map: dict[str, str] = {}
        for bin_path in sorted(src_cache.glob("*.bin")):
            while (stage_cache / f"{next_num:05d}.bin").exists():
                next_num += 1
            new_name = f"{next_num:05d}.bin"
            os.link(bin_path, stage_cache / new_name)
            file_map[bin_path.name] = new_name
            next_num += 1
        with src_index.open("rb") as src, stage_index.open("ab") as dst:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                row["file"] = file_map[row["file"]]
                dst.write((json.dumps(row, separators=(",", ":")) + "\n").encode("utf-8"))
