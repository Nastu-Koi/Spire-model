"""The fields of an entity as the network reads them: a symbol under a field name,
numbers with their known/applicable flags (`fields_of`, `scalar_field`), the rows of an
entity cached by content (`entity_fields`) with a digest of that content (`row_digest`),
and rows packed into tensors (`field_tensors`)."""

import math
from functools import lru_cache
from dataclasses import dataclass
from itertools import chain

import numpy as np

from main.env.protocol import ProtocolError
from main.encoding.frames import CARD_PLAY_COUNTERS, COMBAT_COUNTERS, REFERENCE_FIELDS, RELIC_FLASH_COUNTERS, TARGET_HIT_COUNTERS


@dataclass(slots=True)
class Field:
    name: str
    symbol: str
    # (value, known, applicable, is_numeric); the model derives its own scales.
    number: tuple[float, float, float, float]


_SKIP_FIELDS = frozenset(
    REFERENCE_FIELDS
    | {
        "decoder_slot_ref",
        "candidate_ref",
        "semantic_program",
        "program",
        "cards",
        "known_masks",
        "applicable_masks",
        # Names an option displays, bound for its rule text; the variable itself is the token.
        "named",
    }
)


def fields_of(value, prefix=""):
    fields = []
    if type(value) is dict or isinstance(value, dict):
        known = value.get("known_masks")
        applicable = value.get("applicable_masks")
        has_masks = bool(known or applicable)
        for key in sorted(value):
            if key in _SKIP_FIELDS:
                continue
            item = value[key]
            name = f"{prefix}.{key}" if prefix else key
            if has_masks:
                if known and known.get(key) is False:
                    item = {"known": False, "applicable": applicable.get(key, True) if applicable else True}
                if applicable and applicable.get(key) is False:
                    item = {"known": False, "applicable": False}
            t = type(item)
            if t is dict:
                if (
                    "value" in item
                    or item.get("known") is False
                    or item.get("applicable") is False
                ):
                    fields.append(
                        scalar_field(
                            name,
                            item.get("value"),
                            item.get("known", True),
                            item.get("applicable", True),
                        )
                    )
                else:
                    fields.extend(fields_of(item, name))
            elif t is list or isinstance(item, (dict, list)):
                fields.extend(fields_of(item, name))
            else:
                fields.append(scalar_field(name, item))
        if has_masks:
            missing = (set(known) if known else set()) | (set(applicable) if applicable else set())
            missing -= value.keys()
            if missing:
                k_dict = known or {}
                a_dict = applicable or {}
                for key in sorted(missing):
                    # Unknown references must differ from roles which do not apply.
                    name = f"{prefix}.{key}" if prefix else key
                    fields.append(
                        scalar_field(
                            name,
                            True if k_dict.get(key) else None,
                            k_dict.get(key, False),
                            a_dict.get(key, True),
                        )
                    )
    elif type(value) is list or isinstance(value, list):
        for item in value:
            # Unordered repeated fields retain multiplicity, no index embedding.
            if type(item) is dict or type(item) is list or isinstance(item, (dict, list)):
                fields.extend(fields_of(item, prefix))
            else:
                fields.append(scalar_field(prefix, item))
    return fields or [scalar_field(prefix or "empty", None)]


_CANONICAL_CONTENT_ID = None


def _get_canonical_content_id():
    global _CANONICAL_CONTENT_ID
    if _CANONICAL_CONTENT_ID is None:
        from main.encoding.rules import canonical_content_id
        _CANONICAL_CONTENT_ID = canonical_content_id
    return _CANONICAL_CONTENT_ID


def scalar_field(name, value, known=True, applicable=True):
    if not (known and value is not None and applicable):
        return Field(name, "<unknown>", (0, 0, float(applicable), 0))
    t = type(value)
    if t is str:
        if name == "content_id":
            value = _get_canonical_content_id()(value)
        symbol_name = "mechanism" if (name == "enchantment.mechanism" or name == "affliction.mechanism") else name
        return Field(name, f"{symbol_name}={value}", (0, 1, 1, 0))
    if t is int:
        return Field(name, name + "=<number>", (value, 1, 1, 1))
    if t is float:
        if not math.isfinite(value):
            raise ProtocolError("Non-finite public number")
        return Field(name, name + "=<number>", (value, 1, 1, 1))
    if t is bool:
        symbol_name = "mechanism" if (name == "enchantment.mechanism" or name == "affliction.mechanism") else name
        return Field(name, f"{symbol_name}={value}", (0, 1, 1, 0))
    if name == "content_id" and isinstance(value, str):
        value = _get_canonical_content_id()(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(value):
            raise ProtocolError("Non-finite public number")
        return Field(name, name + "=<number>", (value, 1, 1, 1))
    # An attached enchantment or affliction shares the mechanism embedding;
    # the field-name embedding identifies which part of the card owns it.
    symbol_name = "mechanism" if name in ("enchantment.mechanism", "affliction.mechanism") else name
    return Field(name, f"{symbol_name}={value}", (0, 1, 1, 0))


class FieldRow(list):
    """The fields of one entity (`entity_fields`), with the digest of their content kept
    beside them (`row_digest`): a row is shared by every frame of a run that shows the
    entity, so its digest is taken once."""

    __slots__ = ("digest", "_encoded")


class ContentKey:
    """Cache identity: fast hashing with exact equality on collisions."""

    __slots__ = ("_content", "_hash")

    def __init__(self, content):
        self._content = content
        self._hash = hash(content)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        if not isinstance(other, ContentKey):
            return NotImplemented
        return self._content == other._content

    def __reduce__(self):
        return (ContentKey, (self._content,))


def content_digest(rows):
    """The names, symbols and numbers actually read by the network."""
    return ContentKey(
        tuple(tuple((f.name, f.symbol, tuple(f.number)) for f in row) for row in rows)
    )


def row_digest(row):
    """`content_digest` of one row; taken once for a `FieldRow`."""
    digest = getattr(row, "digest", None)
    if digest is None:
        digest = content_digest([row])
        if isinstance(row, FieldRow):
            row.digest = digest
    return digest


_FIELD_ROWS = {}


_FIELD_ROWS_LIMIT = 16384


def entity_key(entity):
    """Snapshot ordered JSON fields, retaining scalar types and signed zero."""
    items = tuple(entity.items())
    try:
        hash(items)
    except TypeError:
        return repr(entity)
    types = tuple(map(type, entity.values()))
    if float in types:
        items = tuple((k, v.hex() if type(v) is float else v) for k, v in items)
    return items, types


_ENTITY_KEY_SKIP = frozenset(_SKIP_FIELDS - {"known_masks", "applicable_masks"})


def _fields_cache_key(entity):
    """Canonical cache key over only the fields read by `fields_of`, ignoring
    reference handles, programs, and child card lists so identical entities
    (e.g. duplicate cards with distinct `ref`) share one cached `FieldRow`."""
    skip = _ENTITY_KEY_SKIP
    pairs = [(k, v) for k, v in entity.items() if k not in skip]
    items = tuple(pairs)
    try:
        hash(items)
    except TypeError:
        return repr(items)
    types = tuple([type(v) for _, v in pairs])
    if float in types:
        items = tuple([(k, v.hex() if type(v) is float else v) for k, v in pairs])
    return items, types


def entity_fields(entity):
    """Share read-only field rows across frames with the same entity content."""
    key = _fields_cache_key(entity)
    rows = _FIELD_ROWS.get(key)
    if rows is None:
        rows = FieldRow(fields_of(entity))
        if len(_FIELD_ROWS) >= _FIELD_ROWS_LIMIT:
            _FIELD_ROWS.pop(next(iter(_FIELD_ROWS)))
        _FIELD_ROWS[key] = rows
    return rows


NUMBER_WIDTH = 8

STABLE_FIELDS = frozenset(
    {
        "entity_type",
        "content_id",
        "character",
        "card_type",
        "rarity",
        "target_type",
        "rule_kind",
        "component_kind",
        "mechanism",
    }
)
COUNT_FIELDS = frozenset(
    {
        *COMBAT_COUNTERS,
        *CARD_PLAY_COUNTERS,
        *TARGET_HIT_COUNTERS,
        *RELIC_FLASH_COUNTERS,
        "counter",
        "cost",
        "base_cost",
        "energy",
        "hits",
        "stacks",
        "count",
        "copies",
        "charges",
        "remaining",
        "quantity",
        "slot",
        "position",
        "summary_count",
    }
)


def attributes(field):
    return _attributes(field.name, field.number)


@lru_cache(maxsize=32768)
def _attributes(path, number):
    name = path.rsplit(".", 1)[-1]
    family = (
        2
        if "probability" in name or "ratio" in name
        else 1 if name in COUNT_FIELDS else 0
    )
    return (
        *number,
        float(name in STABLE_FIELDS),
        float(family),
        float(name == "entity_type"),
        number[0] if name in ("summary_count", "route_slot", "move_probability") and number[1] else 0.0,
    )


NUMBER_WIDTH = 8


def _encode_row(row, vocabulary):
    m = len(row)
    sym_lookup = vocabulary.lookup
    fld_lookup = vocabulary.fields.lookup
    ids = np.empty(m, dtype=np.int64)
    kinds = np.empty(m, dtype=np.int64)
    nums = np.empty((m, NUMBER_WIDTH), dtype=np.float32)
    unk_syms = None
    unk_flds = None
    for j, f in enumerate(row):
        sid = sym_lookup.get(f.symbol)
        if sid is None:
            sid = vocabulary.encode(f.symbol)
            if unk_syms is None:
                unk_syms = []
            unk_syms.append("symbol:" + f.symbol)
        ids[j] = sid
        kid = fld_lookup.get(f.name)
        if kid is None:
            kid = vocabulary.fields.encode(f.name)
            if unk_flds is None:
                unk_flds = []
            unk_flds.append(f.name)
        kinds[j] = kid
        nums[j] = _attributes(f.name, f.number)
    return ids, kinds, nums, tuple(unk_syms) if unk_syms else (), tuple(unk_flds) if unk_flds else ()


def field_tensors(rows, vocabulary, width=None):
    """Pack field rows into (symbol ids, field-name ids, numbers, mask) on the CPU,
    padded to `width` (the longest row's, unless told)."""
    import torch

    n = len(rows)
    if width is None:
        width = max(map(len, rows), default=1)
    ids = np.zeros((n, width), dtype=np.int64)
    kinds = np.zeros((n, width), dtype=np.int64)
    numbers = np.zeros((n, width, NUMBER_WIDTH), dtype=np.float32)
    mask = np.zeros((n, width), dtype=bool)
    vdigest = vocabulary.digest
    unk_sym_set = vocabulary._unknown_symbols
    fld_encode = vocabulary.fields.encode
    for i, row in enumerate(rows):
        m = len(row)
        if not m:
            continue
        if type(row) is FieldRow:
            cache = getattr(row, "_encoded", None)
            if cache is None:
                cache = {}
                row._encoded = cache
            entry = cache.get(vdigest)
            if entry is None:
                entry = _encode_row(row, vocabulary)
                cache[vdigest] = entry
            else:
                if entry[3]:
                    unk_sym_set.update(entry[3])
                if entry[4]:
                    for name in entry[4]:
                        fld_encode(name)
            r_ids, r_kinds, r_nums = entry[0], entry[1], entry[2]
        else:
            r_ids, r_kinds, r_nums, _, _ = _encode_row(row, vocabulary)
        ids[i, :m] = r_ids
        kinds[i, :m] = r_kinds
        numbers[i, :m] = r_nums
        mask[i, :m] = True
    return torch.from_numpy(ids), torch.from_numpy(kinds), torch.from_numpy(numbers), torch.from_numpy(mask)


def forget():
    """Drop the cached field rows."""
    _FIELD_ROWS.clear()
