"""Typed public fields, local programs and reference-only entity handles: a decision
frame as an `Observation` (`observation`).

Packing indices never become features. Piles remain full unordered multisets.
Symbols are a frozen, checkpointed vocabulary (`vocabulary.py`); unknown content is
explicit. The act map is compressed (`maps.py`): only the current node and its
frontier stay entities, and each frontier node carries the map reachable from it as a
local program. The field whitelists and the cleaning are `frames.py`, the field
encoding `fields.py`, the local programs `programs.py`."""

from dataclasses import dataclass, field

from main.env.protocol import ProtocolError, fingerprint
from main.encoding.fields import Field, entity_fields, fields_of
from main.encoding.frames import clean_entity, clean_public
from main.encoding.maps import compress_map
from main.encoding.programs import Effect, entity_program

ENCODING_VERSION = "public-encoding-v6"


@dataclass
class Observation:
    tokens: list[list[Field]]
    effects: list[Effect]
    refs: dict[str, int]
    action_indices: list[int]
    slot_refs: list[str]
    edges: list[tuple[int, int, str]]
    context: dict
    # (entities, edges, map keys): the content the digest is taken over.
    _source: tuple = field(default=None, repr=False, compare=False)
    _digest: str | None = field(default=None, repr=False, compare=False)

    @property
    def capacity_tokens(self):
        return len(self.tokens) + sum(
            int(f.number[0])
            for row in self.tokens
            for f in row
            if f.name == "summary_count" and f.number[1]
        )

    @property
    def digest(self):
        """Content key of the observation, for the session cache of an unchanged
        frame; computed when first asked, as training never asks."""
        if self._digest is None:
            entities, edges, map_keys = self._source
            # Dynamic prefix/mask never contaminates cached Transformer input.
            self._digest = fingerprint(
                {"entities": entities, "edges": edges, "map": map_keys}
            )
        return self._digest


def forget():
    """Drop what parsing has cached of entities, programs, maps and rule text.

    The caches pay within a run, whose frames repeat its entities and its maps. A
    process that parses one run after another needs nothing of the run before; kept,
    the caches grow to their limits in every such process."""
    from main.encoding import fields, maps, programs, rules, entities

    for module in (fields, programs, maps, rules, entities):
        module.forget()


def _bind_displayed_variables(entities, by_ref):
    """Render an option's text with the public numbers linked to that option."""
    for item in entities:
        if item.get("entity_type") != "displayed_variable":
            continue
        owner = by_ref.get(item.get("owner_ref"))
        if (
            owner is None
            or owner.get("known") is False
            or owner.get("revealed") is False
        ):
            continue
        if isinstance(item.get("names"), str) and isinstance(
            item.get("content_id"), str
        ):
            owner.setdefault("named", {})[item["content_id"]] = item["names"]
            continue
        fields = {f.name: f for f in fields_of(item)}
        name, amount = fields.get("content_id"), fields.get("amount")
        if name is None or not name.number[1] or amount is None:
            continue
        value, known, applicable, numeric = amount.number
        owner.setdefault("stats", {})[item["content_id"]] = {
            "value": value,
            "known": bool(known and numeric),
            "applicable": bool(applicable and item.get("applicable", True)),
        }


def _writable(public):
    """A cleaned public state, copied as far as an observation writes to it: the entity
    lists, every entity, and the displayed values an entity gathers (`named`, `stats`,
    `_bind_displayed_variables`). The rest is read only and stays shared."""

    def entity(item):
        copy = dict(item)
        for key in ("named", "stats"):
            if isinstance(copy.get(key), dict):
                copy[key] = dict(copy[key])
        return copy

    return dict(
        public,
        entities=[entity(item) for item in public.get("entities", [])],
        memory=[entity(item) for item in public.get("memory", [])],
    )


def _merge_cards(entities, effects, edges, action_start):
    """Merge the cards that read alike (structure version 4, ADR 0006): the cards of one
    zone whose fields, program and relations to every entity but the candidates are the
    same become one token with a `copies` field. A hand card carries its position, so
    the hand never merges; a selected card is marked, so it leaves its group. The
    candidates stay one per engine candidate: one that names a merged copy names its
    token, and those of the copies score alike, as they already did, the encoding
    having no positions. Returns (entities, effects, edges, moved), `moved` the new
    index of every old one; a merged copy moves onto the first of its group."""
    rows = [entity_fields(item) for item in entities]
    neighbours = [[] for _ in entities]
    for query, key, role in edges:
        if query < action_start and key < action_start:
            neighbours[query].append((0, role, entities[key].get("ref") or key))
            neighbours[key].append((1, role, entities[query].get("ref") or query))
    groups, first = {}, {}
    for index in range(action_start):
        if entities[index].get("entity_type") != "card":
            continue
        effect = effects[index]
        key = (
            tuple((f.name, f.symbol, tuple(f.number)) for f in rows[index]),
            id(effect),
            tuple(effect.bindings),
            tuple(sorted(map(repr, neighbours[index]))),
        )
        groups.setdefault(key, []).append(index)
    representative = list(range(len(entities)))
    counts = {}
    for members in groups.values():
        if len(members) > 1:
            counts[members[0]] = len(members)
            for index in members[1:]:
                representative[index] = members[0]
    if not counts:
        return entities, effects, edges, list(range(len(entities)))
    kept = [index for index in range(len(entities)) if representative[index] == index]
    place = {old: new for new, old in enumerate(kept)}
    moved = [place[representative[index]] for index in range(len(representative))]
    entities = [
        dict(entities[i], copies=counts[i]) if i in counts else entities[i]
        for i in kept
    ]
    effects = [effects[i] for i in kept]
    # The copies' edges are their representative's: each pair keeps one edge of a role.
    merged, seen = [], set()
    for query, key, role in edges:
        edge = (moved[query], moved[key], role)
        if edge not in seen:
            seen.add(edge)
            merged.append(edge)
    return entities, effects, merged, moved


def observation(
    frame,
    *,
    cleaned=False,
    merge_cards=True,
    monster_behavior=True,
    complex_threshold=32,
    complex_summaries=4,
):
    """The observation of a frame. A frame that `clean_frame` returned (`cleaned`) is
    not cleaned again: cleaning changes nothing of it (it is idempotent), and a
    sampling process would clean every frame twice. `merge_cards` merges the cards
    that read alike (`_merge_cards`), as structure version 4 reads frames."""
    public = _writable(frame["public"]) if cleaned else clean_public(frame["public"])
    from main.env.public_history import HISTORY_KINDS, unknown_memory

    if not any(e.get("entity_type") in HISTORY_KINDS for e in public["memory"]):
        # Old BC summaries/recordings have no public prefix. Keep those samples,
        # but explicitly mask history instead of assigning a new-run prior.
        public["memory"].extend(unknown_memory(public["entities"]))
    context = public.get("selection_context") or {}
    # Selection progress lives in the input: the global token carries
    # bounds and counts, selected entities are marked (with their order when it
    # matters). No decoder state survives between decisions.
    progress = {k: v for k, v in context.items() if k != "selected_refs"}
    entities = [dict(progress, entity_type="global", phase=public["phase"])]
    entities += public["entities"] + public["memory"]
    selected = context.get("selected_refs", [])
    order_known = (context.get("known_masks") or {}).get("order_matters", True)
    ordered = bool(context.get("order_matters")) and order_known
    by_ref = {item.get("ref"): item for item in entities if item.get("ref")}
    _bind_displayed_variables(entities, by_ref)
    for index, ref in enumerate(selected):
        if ref not in by_ref:
            raise ProtocolError("Selected reference is not a public entity")
        by_ref[ref]["selected"] = True
        if ordered:
            by_ref[ref]["selected_order"] = index + 1
    if public.get("event_context"):
        entities.append(dict(public["event_context"], entity_type="event_context"))
    # Bundle contents stay separate entities, linked to their containing bundle.
    for item in list(entities):
        for i, card in enumerate(item.pop("cards", [])):
            ref = f"bundle-child:{len(entities)}:{i}"
            entities.append(dict(card, ref=ref, owner_ref=item["ref"]))
    bank = public.get("decoder_bank") or [
        c if cleaned else clean_entity(c, action=True)
        for c in frame["legal"]["candidates"]
    ]
    entities += [dict(c, entity_type="action") for c in bank]
    effects = [entity_program(x) for x in entities]
    entities, effects, relations, map_keys = compress_map(
        entities, effects, public["relations"], selected
    )
    action_start = len(entities) - len(bank)
    refs = {}
    for i, item in enumerate(entities):
        ref = item.get("ref")
        if ref:
            if ref in refs:
                raise ProtocolError("Duplicate public entity reference")
            refs[ref] = i
    edges = []
    for i, item in enumerate(entities):
        for role in ("source", "target", "option", "owner"):
            bindings = item.get(role + "_refs", [])
            if item.get(role + "_ref"):
                bindings = bindings + [item[role + "_ref"]]
            for ref in bindings:
                if ref not in refs:
                    raise ProtocolError(f"Unresolved public {role} reference")
                edges += [(i, refs[ref], role), (refs[ref], i, "reverse_" + role)]
    for edge in relations:
        if edge.get("source") not in refs or edge.get("target") not in refs:
            raise ProtocolError("Unresolved relation")
        source, target = refs[edge["source"]], refs[edge["target"]]
        edges += [
            (source, target, edge["role"]),
            (target, source, "reverse_" + edge["role"]),
        ]
    if merge_cards:
        entities, effects, edges, moved = _merge_cards(
            entities, effects, edges, action_start
        )
        # Every copy's reference names its group's token.
        refs = {ref: moved[index] for ref, index in refs.items()}
        action_start = next(
            (
                i
                for i, item in enumerate(entities)
                if item.get("entity_type") == "action"
            ),
            len(entities),
        )
    from main.encoding.entities import enrich

    old_count = len(entities)
    entities, effects = enrich(
        entities,
        effects,
        action_start,
        aliases=refs,
        complex_threshold=complex_threshold,
        complex_summaries=complex_summaries,
    )
    for i, item in enumerate(entities):
        if item.get("ref"):
            refs.setdefault(item["ref"], i)
    for i in range(old_count, len(entities)):
        owner = refs[entities[i]["owner_ref"]]
        edges.extend(((i, owner, "owner"), (owner, i, "reverse_owner")))
    return Observation(
        [entity_fields(x) for x in entities],
        effects,
        refs,
        [i for i, item in enumerate(entities) if item.get("entity_type") == "action"],
        [c["decoder_slot_ref"] for c in bank],
        edges,
        context,
        (entities, edges, map_keys),
    )
