"""The act map compressed to the current node and the map frontier; each frontier
node carries the map reachable from it as a local program (`compress_map`,
`map_relations`)."""

import orjson
from functools import lru_cache

from main.env.protocol import ProtocolError
from main.encoding.fields import FieldRow, entity_key, fields_of
from main.encoding.programs import Effect, referenced_entities


MAP_DYNAMIC_FIELDS = {"ref", "current", "visited", "selectable"}


def compress_map(entities, effects, relations, selected, *, summary=False):
    """Keep the current map node and its frontier; fold the rest into programs.

    The frontier is every successor of the current node (the entry nodes when
    no node is current) plus any map node another entity still refers to. Each
    frontier node receives the map reachable from it as its local program, so
    nodes which can no longer be reached, and the path already taken, leave
    the observation. While the player may ignore paths (``free_travel``), every
    node of the next floor is a successor.
    """
    nodes = {
        x["ref"]: x
        for x in entities
        if x.get("entity_type") == "map_node" and x.get("ref")
    }
    if not nodes:
        return entities, effects, relations, {}
    links = []
    referenced = set(selected)
    for edge in relations:
        source, target = edge.get("source"), edge.get("target")
        if edge.get("role") == "map_edge" and source in nodes and target in nodes:
            links.append((source, target))
        else:
            referenced.update((source, target))
    for item, effect in zip(entities, effects):
        if item.get("entity_type") == "map_node":
            continue
        referenced.update(referenced_entities(item, effect))
    free = any(x.get("free_travel") is True for x in entities)
    boots = next((e for e in entities if e.get("content_id") == "RELIC.WINGED_BOOTS"
                  and e.get("owner_ref") == "player"), None)
    budget = None
    if summary and free and boots and not any(e.get("unlimited_travel") is True for e in entities):
        # In an old recording with a missing counter, only the current off-path step is certain.
        budget = boots["counter"] if type(boots.get("counter")) is int else 1
    markers = frozenset()
    if summary:
        markers = frozenset(e["content_id"] for e in entities if e.get("owner_ref") == "player"
                            and (e.get("entity_type") == "relic" or e.get("zone") == "deck")
                            and e.get("content_id") in _MARKER_CONTENT)
    referenced = frozenset(referenced.intersection(nodes))
    cache_key = (summary, free, budget, markers, tuple(map(entity_key, nodes.values())),
                 tuple(links), referenced)
    plan = _MAP_PLANS.get(cache_key)
    if plan is None:
        plan = _map_plan(nodes, links, referenced, free, budget, markers, summary)
        if len(_MAP_PLANS) >= 256:
            _MAP_PLANS.pop(next(iter(_MAP_PLANS)))
        _MAP_PLANS[cache_key] = plan
    keep, keys = plan
    program = _route_program if summary else _map_program
    kept_entities, kept_effects = [], []
    for item, effect in zip(entities, effects):
        if item.get("entity_type") == "map_node":
            ref = item.get("ref")
            if ref not in keep:
                continue
            if summary and item.get("quest_marker") is True and item is nodes[ref]:
                item = _marked_node(item, markers)
            if ref in keys:
                effect = program(keys[ref])
        kept_entities.append(item)
        kept_effects.append(effect)
    kept_relations = [
        edge
        for edge in relations
        if not (
            edge.get("role") == "map_edge"
            and edge.get("source") in nodes
            and edge.get("target") in nodes
            and not (edge["source"] in keep and edge["target"] in keep)
        )
    ]
    return kept_entities, kept_effects, kept_relations, keys.copy()


_MARKER_SOURCE = {"Treasure": "CARD.SPOILS_MAP", "Elite": "RELIC.FUR_COAT", "Monster": "RELIC.FUR_COAT"}
_MARKER_CONTENT = frozenset(_MARKER_SOURCE.values())
_MAP_PLANS = {}


def _marked_node(node, markers):
    source = _MARKER_SOURCE.get(node.get("content_id"))
    return dict(node, marker_source=source if source in markers else {"known": False})


def _map_plan(nodes, links, referenced, free, budget, markers, summary):
    forward = {ref: [] for ref in nodes}
    entered = set()
    for source, target in links:
        forward[source].append(target)
        entered.add(target)
    if summary:
        nodes = {ref: _marked_node(node, markers) if node.get("quest_marker") is True else node
                 for ref, node in nodes.items()}
    if free:
        floors = {}
        for ref, x in nodes.items():
            floors.setdefault(x.get("floor"), []).append(ref)
        steps = {
            ref: sorted(set(forward[ref]) | set(floors.get(x["floor"] + 1, ())))
            if type(x.get("floor")) is int
            else forward[ref]
            for ref, x in nodes.items()
        }
    else:
        steps = forward
    current = [ref for ref, x in nodes.items() if x.get("current") is True]
    frontier = (
        {target for ref in current for target in steps[ref]}
        if current
        else set(nodes) - entered
    )
    keep = set(current) | frontier | referenced
    def remaining(ref):
        if budget is None:
            return None
        used = bool(current) and all(ref not in forward[c] for c in current)
        return max(0, budget - int(used))

    keys = {
        ref: _map_key(ref, nodes, forward, steps, remaining(ref), summary=summary)
        for ref in sorted(keep - set(current))
    }
    return keep, keys


def _map_key(root, nodes, forward, steps, budget=None, *, summary=False):
    """Canonical description of the map reachable from root; root is node 0.

    ``forward`` holds the drawn paths and ``steps`` the moves actually allowed,
    which also include every next-floor node during free travel.
    """
    cost = {root: 0}
    stack = [root]
    while stack:
        source = stack.pop()
        for target in steps[source]:
            spent = cost[source] + (target not in forward[source])
            if (budget is None or spent <= budget) and (target not in cost or spent < cost[target]):
                cost[target] = spent
                stack.append(target)
    reachable = cost.keys()
    order = [root] + sorted(reachable - {root})
    index = {ref: i for i, ref in enumerate(order)}
    static = [
        {k: v for k, v in nodes[ref].items() if k not in MAP_DYNAMIC_FIELDS}
        for ref in order
    ]
    links = sorted(
        (index[ref], index[target])
        for ref in order
        for target in forward[ref]
        if target in index
    )
    free = sorted(
        (index[ref], index[target])
        for ref in order
        for target in steps[ref]
        if target not in forward[ref] and target in cost and (budget is None or cost[ref] < budget)
    )
    return orjson.dumps(
        [static, links, free, budget] if summary else [static, links, free],
        option=orjson.OPT_SORT_KEYS,
    ).decode()


@lru_cache(maxsize=4096)
def _map_program(encoded):
    """The reachable map as a program: a map is fixed for an act, so this is cached."""
    static, links, free = orjson.loads(encoded)
    effect = Effect()
    base = static[0].get("floor")
    for node in static:
        floor = node.get("floor")
        if all(type(x) in (int, float) for x in (base, floor)):
            # Distance ahead of the frontier node, in floors.
            node = dict(node, depth=floor - base)
        effect.nodes.append(FieldRow(fields_of(node)))
    effect.edges.extend(
        map_relations(len(static), [tuple(x) for x in links], [tuple(x) for x in free])
    )
    return effect


@lru_cache(maxsize=4096)
def _route_program(encoded):
    """Count distinct rooms by depth and public type, link only actual path orders."""
    rooms, links, free, budget = orjson.loads(encoded)
    root_floor = rooms[0].get("floor", 0)
    groups, totals, index = {}, [], []
    for room in rooms:
        data = {k: v for k, v in room.items() if k not in {"floor", "row", "col", "x", "y"}}
        data["depth"] = room.get("floor", root_floor) - root_floor
        key = orjson.dumps(data, option=orjson.OPT_SORT_KEYS)
        if key not in groups:
            groups[key] = len(totals)
            totals.append([data, 0])
        group = groups[key]
        totals[group][1] += 1
        index.append(group)
    direct = [set() for _ in rooms]
    flight = [set() for _ in rooms]
    for source, target in links:
        direct[source].add(target)
    for source, target in free:
        flight[source].add(target)
    # A suffix must fit the charges left on reaching its first room. Counting
    # independently reachable rooms as connected would invent impossible routes.
    def distances(source, allowance):
        costs, stack = {source: 0}, [source]
        while stack:
            node = stack.pop()
            for target in direct[node] | flight[node]:
                spent = costs[node] + (target in flight[node])
                if (allowance is None or spent <= allowance) and spent < costs.get(target, float("inf")):
                    costs[target] = spent
                    stack.append(target)
        return costs

    first = distances(0, budget)
    edges = {(group, group, "map_self") for group in index}
    for i, cost in first.items():
        for j in distances(i, None if budget is None else budget - cost):
            if i == j:
                continue
            if j in direct[i]:
                roles = "map_forward_direct", "map_reverse_direct"
            elif j in flight[i] and (budget is None or cost < budget):
                roles = "map_free_direct", "map_free_reverse"
            else:
                roles = "map_forward_indirect", "map_reverse_indirect"
            edges.add((index[i], index[j], roles[0]))
            edges.add((index[j], index[i], roles[1]))
    return Effect(nodes=[FieldRow(fields_of(dict(data, count=count))) for data, count in totals], edges=sorted(edges))


def map_relations(count, links, free=()):
    """Classify every ordered node pair of a map by reachability along its paths.

    ``free`` pairs are single moves which no path provides; they are labelled
    as such instead of unreachable.
    """
    direct, free = set(links), set(free)
    adjacency = {i: [j for a, j in links if a == i] for i in range(count)}
    reachable = {}

    def reach(i, stack):
        if i in stack:
            raise ProtocolError("Map must be a DAG")
        if i not in reachable:
            reachable[i] = set()
            for j in adjacency[i]:
                reachable[i].add(j)
                reachable[i].update(reach(j, stack | {i}))
        return reachable[i]

    for i in range(count):
        reach(i, set())
    result = []
    for i in range(count):
        for j in range(count):
            role = (
                "self"
                if i == j
                else "forward_direct"
                if (i, j) in direct
                else "reverse_direct"
                if (j, i) in direct
                else "forward_indirect"
                if j in reachable[i]
                else "reverse_indirect"
                if i in reachable[j]
                else "free_direct"
                if (i, j) in free
                else "free_reverse"
                if (j, i) in free
                else "unreachable"
            )
            result.append((i, j, "map_" + role))
    return result


def forget():
    """Drop the cached map programs."""
    _MAP_PLANS.clear()
    _map_program.cache_clear()
    _route_program.cache_clear()
