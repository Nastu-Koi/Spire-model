"""Lossless object boundaries, exact public derivatives and independent rule channels."""

from collections import Counter
from main.encoding.fields import scalar_field
from main.encoding.programs import effect_tree

DERIVED = {
    "hp_ratio",
    "missing_hp",
    "pile_count",
    "energy_margin",
    "gold_margin",
    "node_count",
    "summary_count",
}


def number(entity, name):
    if (
        entity.get("known") is False
        or entity.get("known_masks", {}).get(name) is False
        or entity.get("applicable_masks", {}).get(name) is False
    ):
        return None
    value = entity.get(name)
    if isinstance(value, dict):
        if value.get("known") is False or value.get("applicable") is False:
            return None
        value = value.get("value")
    return (
        value
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


_RULE_CHANNELS = {}

# Counts relevant to the next eligible play at a decision. A threshold of None
# uses the power's stacks. The icon's own display counter stays separate.
_TURN_POWER_PROGRESS = {
    "POWER.JUGGLING_POWER": (("attacks_played_this_turn",), 3),
    "POWER.NOSTALGIA_POWER": (("attacks_played_this_turn", "skills_played_this_turn"), None),
    "POWER.ECHO_FORM_POWER": (("play_series_this_turn",), None),
    "POWER.PHANTOM_BLADES_POWER": (("shivs_finished_this_turn",), 1),
    "POWER.LETHALITY_POWER": (("attacks_played_this_turn",), 1),
    "POWER.SMOGGY_POWER": (("skills_played_this_turn",), 1),
    "POWER.RINGING_POWER": (("cards_played_this_turn",), 1),
    "POWER.ITERATION_POWER": (("status_cards_drawn_this_turn",), 1),
    "POWER.CHAINS_OF_BINDING_POWER": (("cards_bound_this_turn",), None),
    "POWER.UNMOVABLE_POWER": (("card_block_gains_this_turn",), None),
    "POWER.PALE_BLUE_DOT_POWER": (("cards_finished_this_turn",), 5),
}


def _counter_progress(entity, player):
    rule = _TURN_POWER_PROGRESS.get(entity.get("content_id"))
    if rule and player and entity.get("owner_ref") == player.get("ref"):
        keys, threshold = rule
        counts = [number(player, key) for key in keys]
        progress = sum(counts) if None not in counts else None
        if threshold is None:
            threshold = number(entity, "stacks")
        entity["count"] = progress if progress is not None else {"known": False}
        entity["remaining"] = (
            max(0, threshold - progress)
            if threshold is not None and progress is not None else {"known": False}
        )
    elif entity.get("content_id") == "POWER.FERAL_POWER":
        remaining = number(entity, "counter")
        entity["remaining"] = remaining if remaining is not None else {"known": False}
    elif entity.get("content_id") == "RELIC.METRONOME" and number(player, "round") is not None:
        threshold = number(entity.get("stats", {}), "OrbCount")
        progress = number(entity, "counter")
        # In combat its icon hides the counter only after this fight's trigger.
        if entity.get("counter_visible") is False:
            entity["remaining"] = 0
        elif threshold is not None and progress is not None:
            entity["remaining"] = max(0, threshold - progress)
        else:
            entity["remaining"] = {"known": False}


def channel_program(program, kind, threshold, summaries):
    key = (id(program), kind, threshold, summaries)
    cached = _RULE_CHANNELS.get(key)
    if cached is not None:
        return cached[1:]
    complex_ = (
        kind in {"monster", "map"}
        or len(program.nodes) > threshold
        or any(
            any(
                word in f.symbol.lower()
                for word in ("condition", "branch", "then", "else", "case")
            )
            for row in program.nodes
            for f in row
        )
    )
    from main.encoding.programs import Effect

    marker = scalar_field("rule_kind", kind)
    nodes = [list(row) + [marker] for row in program.nodes]
    output = Effect(nodes, list(program.edges), list(program.bindings))
    if len(_RULE_CHANNELS) >= 4096:
        _RULE_CHANNELS.pop(next(iter(_RULE_CHANNELS)))
    # Retaining program prevents id reuse while this entry is cached.
    _RULE_CHANNELS[key] = (program, output, summaries if complex_ else 1)
    return output, summaries if complex_ else 1


def forget():
    _RULE_CHANNELS.clear()


_SKIP_COMPONENT_KEYS = frozenset(
    {"semantic_program", "program", "known_masks", "applicable_masks"}
)


def _extract_components(container, owner_entity, entity_index, additions, added_effects, empty, prefix=""):
    to_modify = None
    for key, value in container.items():
        t = type(value)
        if t is not dict and t is not list:
            continue
        if key in _SKIP_COMPONENT_KEYS or key.endswith("_refs"):
            continue
        if t is dict:
            if "value" not in value and value.get("known") is not False:
                if to_modify is None:
                    to_modify = []
                to_modify.append((key, True, value))
        elif value:
            for x in value:
                if type(x) is dict or isinstance(x, dict):
                    if to_modify is None:
                        to_modify = []
                    to_modify.append((key, False, value))
                    break
    if not to_modify:
        return
    for key, is_dict, value in to_modify:
        path = f"{prefix}.{key}" if prefix else key
        if is_dict:
            copied = dict(value)
            container[key] = copied
            _extract_components(copied, owner_entity, entity_index, additions, added_effects, empty, path)
        else:
            scalars = [x for x in value if not isinstance(x, dict)]
            if scalars:
                container[key] = scalars
            else:
                container.pop(key)
            owner = owner_entity.setdefault("ref", f"encoding-owner:{entity_index}")
            for child in value:
                if isinstance(child, dict):
                    child = dict(child)
                    if "entity_type" in child:
                        child["component_type"] = child.pop("entity_type")
                    child.update(
                        entity_type="entity_component",
                        component_kind=path,
                        owner_ref=owner,
                        ref=f"encoding-child:{len(additions)}",
                    )
                    additions.append(child)
                    added_effects.append(empty)
                    _extract_components(child, owner_entity, entity_index, additions, added_effects, empty, path)


def enrich(
    entities,
    effects,
    action_start,
    aliases=None,
    revision=None,
    complex_threshold=32,
    complex_summaries=4,
    single_stack=False,
    copy=True,
):
    from main.encoding import behavior

    entities = [dict(e) for e in entities] if copy else list(entities)
    empty = effect_tree(None)
    counts = Counter()
    for e in entities:
        if e.get("entity_type") == "card":
            counts[e.get("zone")] += number(e, "copies") or 1
    players = [e for e in entities if e.get("entity_type") == "player"]
    player = players[0] if len(players) == 1 else {}
    by_ref = {ref: entities[i] for ref, i in (aliases or {}).items()}
    by_ref.update({e.get("ref"): e for e in entities if e.get("ref")})
    additions, added_effects = [], []
    # Explicit references route data only and never become model features.
    for i, e in enumerate(entities):
        hp, maximum = number(e, "hp"), number(e, "max_hp")
        if "hp" in e or "max_hp" in e:
            good = hp is not None and maximum is not None and maximum > 0
            e["hp_ratio"] = hp / maximum if good else {"known": False}
            e["missing_hp"] = maximum - hp if good else {"known": False}
        if e.get("entity_type") == "pile_summary" and "pile_count" not in e:
            e["pile_count"] = counts[e.get("zone")]
        if e.get("entity_type") in ("power", "relic"):
            _counter_progress(e, player)
        if single_stack and e.get("content_id") == "RELIC.WINGED_BOOTS":
            e["remaining"] = 0 if e.get("counter_visible") is False else number(e, "counter")
        if e.get("entity_type") == "action":
            targets = [
                by_ref.get(ref, {})
                for role in ("source", "target", "option")
                for ref in (
                    [e[role + "_ref"]]
                    if e.get(role + "_ref")
                    else e.get(role + "_refs", [])
                )
            ]
            card = next((t for t in targets if t.get("entity_type") == "card"), {})
            cost, energy = number(card, "cost"), number(player, "energy")
            e["energy_margin"] = (
                energy - cost
                if (
                    cost is not None
                    and energy is not None
                    and cost >= 0
                    and not card.get("x_cost")
                )
                else {"known": False}
            )
            item = next((t for t in targets if number(t, "price") is not None), {})
            price, gold = number(item, "price"), number(player, "gold")
            e["gold_margin"] = (
                gold - price
                if price is not None and gold is not None
                else {"known": False}
            )

        _extract_components(e, e, i, additions, added_effects, empty)
        program = effects[i]
        own_program = e.get("semantic_program") or e.get("program")
        channel = (
            "effect"
            if own_program and own_program.get("op") != "OPAQUE_RULE"
            else "text"
        )
        if single_stack:
            if e.get("entity_type") == "map_node" and program is not empty:
                effects[i] = empty
                for slot in range(complex_summaries):
                    additions.append(dict(entity_type="route_summary", owner_ref=e["ref"],
                                          ref=f"encoding-route:{i}:{slot}", route_slot=slot + 1,
                                          source_refs=[player["ref"]] if player.get("ref") else []))
                    added_effects.append(program)
            continue
        channels = []
        if program is not empty:
            channels.append(
                ("map" if e.get("entity_type") == "map_node" else channel, program)
            )
        if e.get("entity_type") == "enemy":
            channels.append(
                (
                    "monster",
                    behavior.program(
                        e.get("content_id") if e.get("known") is not False else None, revision
                    ),
                )
            )
        if channels:
            owner = e.setdefault("ref", f"encoding-owner:{i}")
            effects[i] = empty
            for kind, program in channels:
                program, n = channel_program(
                    program, kind, complex_threshold, complex_summaries
                )
                nodes = program.nodes
                additions.append(
                    dict(
                        entity_type="rule_channel",
                        rule_kind=kind,
                        owner_ref=owner,
                        ref=f"encoding-rule:{len(additions)}",
                        node_count=len(nodes),
                        summary_count=n,
                    )
                )
                added_effects.append(program)
    for item in entities:
        item.pop("intent_history", None)
        item.pop("history_from_start", None)
        item.pop("intent_origin_slot", None)
        item.pop("replaced_intent", None)
    return entities + additions, effects + added_effects
