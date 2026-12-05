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
from main.encoding import mechanisms, operations
from main.encoding.entities import number
from main.encoding.fields import Field, entity_fields, fields_of, row_digest
from main.encoding.frames import clean_entity, clean_public
from main.encoding.maps import compress_map
from main.encoding.programs import REFERENCE_KEYS, Effect, effect_tree, entity_program, referenced_entities, shared_power_rule


def encoding_version(architecture):
    return f"public-encoding-v{architecture}"


COMBAT_CARD_ZONES = {"hand", "draw_pile", "discard_pile", "exhaust_pile", "play"}


@dataclass
class Observation:
    tokens: list[list[Field]]
    effects: list[Effect]
    refs: dict[str, int]
    action_indices: list[int]
    slot_refs: list[str]
    edges: list[tuple[int, int, str]]
    context: dict
    # Public entities, edges, map keys and optional reviewed catalog identity.
    _source: tuple = field(default=None, repr=False, compare=False)
    _digest: str | None = field(default=None, repr=False, compare=False)

    slot_aliases: dict = field(default_factory=dict, repr=False)
    in_combat: bool = False
    _capacity_tokens: int | None = field(default=None, repr=False, compare=False)

    def candidate_layout(self, candidates):
        """Map the legal native choices to model slots after equivalent picks merge."""
        place = {slot: i for i, slot in enumerate(self.slot_refs)}
        indices, members = [], [[] for _ in self.slot_refs]
        for candidate in candidates:
            slot = candidate["decoder_slot_ref"]
            key = self.slot_aliases.get(slot, slot)
            if key not in place:
                raise ProtocolError("Unrepresented legal candidate")
            i = place[key]
            indices.append(i)
            members[i].append(candidate)
        return indices, members

    @property
    def capacity_tokens(self):
        cap = self._capacity_tokens
        if cap is None:
            extra = 0
            for row in self.tokens:
                for f in row:
                    if f.name == "summary_count" and f.number[1]:
                        extra += int(f.number[0])
            cap = self._capacity_tokens = len(self.tokens) + extra
        return cap

    @property
    def digest(self):
        """Content key of the observation, for the session cache of an unchanged
        frame; computed when first asked, as training never asks."""
        if self._digest is None:
            entities, edges, map_keys, catalog = self._source
            # Dynamic prefix/mask never contaminates cached Transformer input.
            self._digest = fingerprint(
                {"entities": entities, "edges": edges, "map": map_keys,
                 **({"slot_aliases": self.slot_aliases} if self.slot_aliases else {}),
                 **({"mechanism_catalog": catalog} if catalog else {})}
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


def _owned_history(public):
    """Publish scoped probabilities once on the player and draw bounds on their card."""
    owners = {e["ref"]: e for e in public["entities"] if e.get("ref")}
    player = next((e for e in public["entities"] if e.get("entity_type") == "player"), None)
    residual = []
    for fact in public["memory"]:
        kind = fact.get("entity_type")
        if not fact.get("ref") and kind == "history_probability" and player is not None:
            name = fact["content_id"] + "." + fact["scope"]
            player[name] = fact.get("probability", {"known": False})
        elif (not fact.get("ref") and kind == "history_rule" and player is not None
              and fact.get("content_id") == "question_previous_shop"):
            player["question_previous_shop"] = fact.get("enabled", {"known": False})
        elif (kind == "known_draw_position" and not fact.get("ref") and fact.get("known")
              and (card := owners.get(fact.get("owner_ref"))) is not None):
            for key in ("min_position", "max_position"):
                card[key] = fact.get(key, fact.get("position"))
        else:
            residual.append(fact)
    public["memory"] = residual


def _merge_cards(entities, effects, edges, action_start, *, protect=False):
    """Merge the cards that read alike (structure version 4, ADR 0006): the cards of one
    zone whose fields, program and relations to every entity but the candidates are the
    same become one token with a `copies` field. A hand card carries its position, so
    the hand never merges; a selected card is marked, so it leaves its group. The
    candidates stay one per engine candidate: one that names a merged copy names its
    token, and those of the copies score alike, as they already did, the encoding
    having no positions. Returns (entities, effects, edges, moved), `moved` the new
    index of every old one; a merged copy moves onto the first of its group."""
    neighbours = [[] for _ in entities]
    for query, key, role in edges:
        if query < action_start and key < action_start:
            neighbours[query].append((0, role, entities[key].get("ref") or key))
            neighbours[key].append((1, role, entities[query].get("ref") or query))
    protected = {ref for effect in effects[:action_start] for _, ref, _ in effect.bindings} if protect else set()
    groups = {}
    for index in range(action_start):
        if (entities[index].get("entity_type") != "card" or (protect and
                (entities[index].get("zone") == "hand" or entities[index].get("ref") in protected))):
            continue
        effect = effects[index]
        row = entity_fields(entities[index])
        key = (
            row_digest(row),
            id(effect),
            tuple(effect.bindings),
            tuple(sorted((d, role, isinstance(target, int), target) for d, role, target in neighbours[index])),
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
        return entities, effects, edges, representative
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


def _group_picks(entities, effects, edges, refs, action_start, bank):
    """Group SELECT_ONE only when its complete public action and card agree."""
    representatives, aliases = {}, {}
    # An optional field absent from every copy describes the same public state.
    # An explicit unknown mask cannot establish that the copies are interchangeable.
    def uncertain(value):
        if isinstance(value, dict):
            return (value.get("known") is False or value.get("growth_scope") == "unknown"
                    or False in (value.get("known_masks") or {}).values()
                    or any(uncertain(child) for child in value.values() if isinstance(child, (list, dict))))
        return isinstance(value, list) and any(uncertain(child) for child in value)
    keep_bank, keep = [], list(range(action_start))
    grouped = {}
    neighbours = {}
    for query, key, role in edges:
        if query >= action_start:
            neighbours.setdefault(query, []).append((role, key))

    def nested_references(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.endswith("_refs") or key.endswith("_ref") and key not in ("candidate_ref", "decoder_slot_ref"):
                    ids = item if isinstance(item, list) else [item]
                    yield (key, tuple(refs.get(ref, ref) for ref in ids))
                elif isinstance(item, (dict, list)):
                    yield from nested_references(item)
        elif isinstance(value, list):
            for child in value:
                yield from nested_references(child)

    for i, candidate in enumerate(bank, action_start):
        slot = candidate["decoder_slot_ref"]
        card_refs = list(referenced_entities(candidate, effects[i]))
        targets = tuple(refs[ref] for ref in card_refs)
        if (candidate.get("verb") == "SELECT_ONE" and targets and len(set(targets)) == 1
                and entities[targets[0]].get("entity_type") == "card"
                and entities[targets[0]].get("zone") != "hand"
                and entities[targets[0]].get("content_id")
                and entities[targets[0]].get("copies", 1) > 1 and not uncertain(entities[targets[0]])):
            key = (targets, tuple((f.name, f.symbol, f.number) for f in entity_fields(entities[i])),
                   tuple(sorted(neighbours.get(i, ()))), tuple(nested_references(candidate)), effects[i].digest,
                   tuple((node, refs[ref], role) for node, ref, role in effects[i].bindings))
            previous = grouped.get(key)
            if previous is not None:
                aliases[slot] = bank[previous - action_start]["decoder_slot_ref"]
                representatives[i] = previous
                continue
            grouped[key] = i
        keep.append(i)
        keep_bank.append(candidate)
    if not aliases:
        return entities, effects, edges, refs, bank, aliases
    places = {old: new for new, old in enumerate(keep)}
    places.update({old: places[rep] for old, rep in representatives.items()})
    return ([entities[i] for i in keep], [effects[i] for i in keep],
            list(dict.fromkeys((places[a], places[b], role) for a, b, role in edges)),
            {key: places[i] for key, i in refs.items()}, keep_bank, aliases)


def _combat_card_view(entities, relations, selected):
    """Remove the permanent deck listing. Retain an individually referenced card,
    for example if the decision explicitly offers it or a public rule binds it."""
    deck = set()
    for i, entity in enumerate(entities):
        if entity.get("zone") == "deck":
            if entity.get("entity_type") == "card":
                deck.add(i)
            elif entity.get("entity_type") == "pile_summary":
                # Pael's Strike reads the permanent deck size. The remaining
                # individual card tokens can no longer be counted to recover it.
                size = number(entity, "count")
                entity["pile_count"] = size if size is not None else {"known": False}
    if not deck:
        return entities
    deck_by_ref = {entities[i]["ref"]: i for i in deck if entities[i].get("ref")}
    pending = set(selected)
    for edge in relations:
        pending.update((edge["source"], edge["target"]))
    def references(item):
        raw = item.get("semantic_program") or item.get("program")
        # Only structured native effects can name an additional concrete card.
        effect = effect_tree(raw if raw and raw.get("op") != "OPAQUE_RULE" else None)
        return referenced_entities(item, effect)

    for i, entity in enumerate(entities):
        if i not in deck:
            pending.update(references(entity))
    while pending:
        i = deck_by_ref.pop(pending.pop(), None)
        if i is not None:
            deck.remove(i)
            pending.update(references(entities[i]))
    return [e for i, e in enumerate(entities) if i not in deck]


def observation(
    frame,
    *,
    cleaned=False,
    mutate: bool = False,
    merge_cards=True,
    monster_behavior=True,
    complex_threshold=32,
    complex_summaries=4,
    shared_effects=operations.VERSION,
    combat_piles_only=True,
    single_stack=False,
):
    """The observation of a frame. A frame that `clean_frame` returned (`cleaned`) is
    not cleaned again: cleaning changes nothing of it (it is idempotent), and a
    sampling process would clean every frame twice. With `mutate=True`, encoding
    may enrich entity dictionaries of a freshly cleaned frame in place. `merge_cards` merges the cards
    that read alike (`_merge_cards`), as structure version 4 reads frames."""
    from main.encoding.behavior import ALPHA_GAMES, V113_GAME
    game = frame.get("contract", {}).get("game_assembly_sha256")
    alpha = game if game == V113_GAME else game in ALPHA_GAMES
    public = frame["public"]
    if cleaned and mutate:
        public = dict(public, entities=list(public.get("entities", [])), memory=list(public.get("memory", [])))
    elif cleaned:
        public = _writable(public)
    else:
        public = clean_public(public, alpha=alpha)
    from main.env.public_history import HISTORY_KINDS, unknown_memory

    if not any(e.get("entity_type") in HISTORY_KINDS for e in public["memory"]):
        # Old BC summaries/recordings have no public prefix. Keep those samples,
        # but explicitly mask history instead of assigning a new-run prior.
        public["memory"].extend(unknown_memory(public["entities"]))
    if single_stack:
        _owned_history(public)
    context = public.get("selection_context") or {}
    # Selection progress lives in the input: the global token carries
    # bounds and counts, selected entities are marked (with their order when it
    # matters). No decoder state survives between decisions.
    progress = {k: v for k, v in context.items() if k != "selected_refs"}
    entities = [dict(progress, entity_type="global", phase=public["phase"])]
    entities += public["entities"] + public["memory"]
    if alpha:
        entities[0]["episode_mode"] = frame.get("episode_mode", "run")
    intent_programs = {}
    game_hash = frame.get("contract", {}).get("game_assembly_sha256")
    revision = game if alpha else None
    if single_stack:
        from main.encoding.behavior import horizon_entities
        entities, intent_programs = horizon_entities(entities, revision)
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
        c if cleaned else clean_entity(c, action=True, alpha=alpha)
        for c in frame["legal"]["candidates"]
    ]
    if alpha and single_stack and public["phase"] in {"combat", "card_select"}:
        from main.encoding.turn_preview import compute
        end_turn, bank = compute(public, bank, revision=revision)
        entities[0].update(end_turn)
    if single_stack:
        bank = operations.deck_entry_previews(entities, public["relations"], bank)
    verified = shared_effects >= 3 and game_hash in mechanisms.catalog()["assemblies"]
    entities += [dict(c, entity_type="action") for c in bank]
    text_version = min(shared_effects, 2)
    # Selection phases occur both in and out of combat. Both adapters publish
    # combat pile summaries even when all of those piles are empty.
    in_combat = public["phase"] == "combat" or any(
        e.get("entity_type") in {"card", "pile_summary"} and e.get("zone") in COMBAT_CARD_ZONES
        for e in public["entities"]
    )
    if single_stack:
        entities[0]["in_combat"] = in_combat
    if combat_piles_only and in_combat:
        entities = _combat_card_view(entities, public["relations"], selected)
    effects = [
        intent_programs.get(id(x)) or entity_program(x, compact=single_stack, alpha=alpha, shared_effects=shared_effects if verified and x.get("entity_type") in mechanisms.MODELS else text_version)
        for x in entities
    ]
    if single_stack and verified:
        shared = {}
        edges = []
        applications = mechanisms.catalog()["applications"]
        for index, obj in enumerate(entities[:len(entities) - len(bank)]):
            kind, content = obj.get("entity_type"), mechanisms.visible_id(obj)
            power = applications.get(content, {}).get("power") if kind == "card" else content if kind == "power" else None
            if not power:
                continue
            rule = shared.setdefault(power, dict(entity_type="power_rule", ref="encoding-rule:" + power,
                                                 content_id=power))
            raw_program = obj.get("semantic_program") or obj.get("program")
            if kind == "power" and (not raw_program or raw_program.get("op") == "OPAQUE_RULE"):
                effects[index] = effect_tree(None)
            ref = obj.setdefault("ref", "encoding-power:" + str(len(edges)))
            edges.append(dict(source=ref, target=rule["ref"], role="uses_power_rule"))
        insert = len(entities) - len(bank)
        rules = list(shared.values())
        entities[insert:insert] = rules
        effects[insert:insert] = [shared_power_rule(rule["content_id"]) for rule in rules]
        public["relations"] = list(public["relations"]) + edges
    entities, effects, relations, map_keys = compress_map(
        entities, effects, public["relations"], selected, summary=single_stack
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
        for role, many, one in REFERENCE_KEYS:
            bindings = item.get(many, ())
            if ref := item.get(one):
                bindings = (*bindings, ref)
            for ref in bindings:
                if ref not in refs:
                    raise ProtocolError(f"Unresolved public {role} reference")
                edges += [(i, refs[ref], role), (refs[ref], i, "reverse_" + role)]
    for source, card in mechanisms.card_family_matches(entities):
        edges.extend(((source, card, "matches_card_family"), (card, source, "reverse_matches_card_family")))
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
            entities, effects, edges, action_start, protect=single_stack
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
    aliases = {}
    if single_stack and not in_combat and any(c.get("verb") == "SELECT_ONE" for c in bank):
        entities, effects, edges, refs, bank, aliases = _group_picks(
            entities, effects, edges, refs, action_start, bank)
    from main.encoding.entities import enrich

    old_count = len(entities)
    entities, effects = enrich(
        entities,
        effects,
        action_start,
        aliases=refs,
        revision=revision,
        single_stack=single_stack,
        complex_threshold=complex_threshold,
        complex_summaries=complex_summaries,
        copy=False,
    )
    for i, item in enumerate(entities):
        if item.get("ref"):
            refs.setdefault(item["ref"], i)
    for i in range(old_count, len(entities)):
        owner = refs[entities[i]["owner_ref"]]
        edges.extend(((i, owner, "owner"), (owner, i, "reverse_owner")))
        for role in ("source", "target"):
            for ref in entities[i].get(role + "_refs", ()):
                edges.extend(((i, refs[ref], role), (refs[ref], i, "reverse_" + role)))
    if single_stack:
        # Route slots belong to a single frontier node. Link its movement candidate
        # directly to each slot rather than routing via unrelated branches.
        route_slots = {}
        for i in range(old_count, len(entities)):
            if entities[i]["entity_type"] == "route_summary":
                route_slots.setdefault(refs[entities[i]["owner_ref"]], []).append(i)
        route_links = [(action, slot, "route_summary")
                       for action, node, role in edges
                       if entities[action]["entity_type"] == "action" and role in ("source", "target", "option")
                       for slot in route_slots.get(node, ())]
        edges.extend(route_links)
        edges.extend((slot, action, "reverse_route_summary") for action, slot, _ in route_links)
    if verified:
        for entity in entities:
            mechanisms.add_labels(entity)
    return Observation(
        [entity_fields(x) for x in entities],
        effects,
        refs,
        [i for i, item in enumerate(entities) if item.get("entity_type") == "action"],
        [c["decoder_slot_ref"] for c in bank],
        edges,
        context,
        (entities, edges, map_keys, mechanisms.digest() if verified else None),
        slot_aliases=aliases,
        in_combat=bool(in_combat),
    )
