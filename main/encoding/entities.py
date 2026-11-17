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


def enrich(
    entities,
    effects,
    action_start,
    aliases=None,
    complex_threshold=32,
    complex_summaries=4,
):
    from main.encoding import behavior

    entities = [dict(e) for e in entities]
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
        if e.get("entity_type") == "pile_summary":
            e["pile_count"] = counts[e.get("zone")]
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

        def components(container, prefix=""):
            for key, value in list(container.items()):
                path = f"{prefix}.{key}" if prefix else key
                if key in {
                    "semantic_program",
                    "program",
                    "known_masks",
                    "applicable_masks",
                } or key.endswith("_refs"):
                    continue
                if (
                    isinstance(value, dict)
                    and "value" not in value
                    and value.get("known") is not False
                ):
                    container[key] = dict(value)
                    components(container[key], path)
                elif isinstance(value, list) and any(
                    isinstance(x, dict) for x in value
                ):
                    scalars = [x for x in value if not isinstance(x, dict)]
                    if scalars:
                        container[key] = scalars
                    else:
                        container.pop(key)
                    owner = e.setdefault("ref", f"encoding-owner:{i}")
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
                            components(child, path)

        components(e)
        program = effects[i]
        own_program = e.get("semantic_program") or e.get("program")
        channel = (
            "effect"
            if own_program and own_program.get("op") != "OPAQUE_RULE"
            else "text"
        )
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
                        e.get("content_id") if e.get("known") is not False else None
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
    return entities + additions, effects + added_effects
