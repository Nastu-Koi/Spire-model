"""The local program of an entity: the engine's effect program or the rule text,
parsed into typed nodes and edges (`Effect`, `effect_tree`, `entity_program`) and
cached by content."""

import orjson
from dataclasses import dataclass, field
from functools import cached_property, lru_cache

from main.encoding import operations
from main.encoding.fields import ContentKey, Field, FieldRow, content_digest, fields_of


@dataclass
class Effect:
    """A local program: field rows, relations between them and entity bindings."""

    nodes: list[list[Field]] = field(default_factory=list)
    edges: list[tuple[int, int, str]] = field(default_factory=list)
    bindings: list[tuple[int, str, str]] = field(default_factory=list)
    _tables: dict = field(default_factory=dict, repr=False, compare=False)
    _digest: ContentKey | None = field(default=None, repr=False, compare=False)

    @property
    def digest(self):
        """A cache key for the program's content, its nodes' fields and its edges,
        taken once (`content_digest`). Bindings name entities of a frame rather than
        content: a bound program is told apart by what it binds (`main.play.wire`)."""
        if self._digest is None:
            self._digest = ContentKey((content_digest(self.nodes), tuple(self.edges)))
        return self._digest

    @cached_property
    def field_width(self):
        return max(map(len, self.nodes), default=1)

    def edge_table(self, vocabulary):
        """Rows of (source, target, relation index), built once per vocabulary."""
        table = self._tables.get(vocabulary.digest)
        if table is None:
            import torch

            encode = vocabulary.relations.encode
            table = torch.tensor(
                [(i, j, encode(role)) for i, j, role in self.edges], dtype=torch.long
            ).reshape(-1, 3)
            self._tables[vocabulary.digest] = table
        return table


def effect_tree(program):
    """Return a bounded cached parse tree; callers treat Effect as immutable."""
    if not program:
        return _EMPTY_EFFECT
    encoded = orjson.dumps(program, option=orjson.OPT_SORT_KEYS)
    return _effect_tree_cached(encoded)


@lru_cache(maxsize=8192)
def _effect_tree_cached(encoded):
    program = orjson.loads(encoded)
    effect = Effect()

    def visit(obj, path, parent=None, scope=None):
        scope = dict(scope or {})
        if isinstance(obj, list):
            for i, child in enumerate(obj):
                # Order belongs to the effect program, never to entity packing.
                visit(child, f"{path}[{i}]", parent, scope)
            return
        if not isinstance(obj, dict):
            obj = {"value": obj}
        index = len(effect.nodes)
        own = {
            k: v
            for k, v in obj.items()
            if not isinstance(v, (dict, list))
            and k not in {"ref", "bind"}
            and not (k == "name" and obj.get("kind") == "variable")
        }
        if obj.get("kind") == "variable":
            # Variable names are resolved as program-local identities, not vocab tokens.
            own["variable"] = True
        own["program_role"] = path
        effect.nodes.append(FieldRow(fields_of(own)))
        if parent is not None:
            effect.edges.append((parent, index, "program_child"))
            effect.edges.append((index, parent, "program_parent"))
        if obj.get("kind") == "entity" and obj.get("ref"):
            effect.bindings.append((index, obj["ref"], path.split(".")[-1]))
        if obj.get("bind"):
            scope[obj["bind"]] = index
        if obj.get("kind") == "variable" and obj.get("name"):
            binder = scope.get(obj["name"])
            if binder is not None:
                effect.edges.extend(
                    [
                        (binder, index, "binds_variable"),
                        (index, binder, "variable_from"),
                    ]
                )
            else:
                variables.setdefault(obj["name"], []).append(index)
        for key, child in obj.items():
            if key == "refs" and obj.get("kind") == "set":
                for ref in child:
                    effect.bindings.append((index, ref, "set_member"))
                continue
            if isinstance(child, (dict, list)):
                visit(child, key, index, scope)

    variables = {}
    if program:
        visit(program, "root")
    else:
        visit({"kind": "unknown", "known": False}, "root")
    for refs in variables.values():
        for i in refs:
            for j in refs:
                effect.edges.append((i, j, "same_variable"))
    return effect


_EMPTY_EFFECT = _effect_tree_cached(b"null")


def entity_program(entity, *, shared_effects=operations.VERSION, compact=False, alpha=False):
    """The engine's program, or the public rule text where the engine has none."""
    program = entity.get("semantic_program") or entity.get("program")
    if not program and not entity.get("page_key") and entity.get("content_id") is None:
        return _EMPTY_EFFECT
    if not program or program.get("op") == "OPAQUE_RULE":
        from main.encoding import rules

        text = rules.program(entity, shared_effects=shared_effects, compact=compact, alpha=alpha)
        if text is not None:
            return text
    return effect_tree(program)


@lru_cache(maxsize=1024)
def shared_power_rule(content):
    """A version-checked power's public formula, independent of holder and stacks."""
    from main.encoding import rules

    effect = rules.program({"entity_type": "power_rule", "content_id": content},
                           shared_effects=operations.VERSION)
    if effect is None:
        return effect_tree(None)
    nodes = [list(row) for row in effect.nodes]
    edges = list(effect.edges)
    for i, row in enumerate(nodes):
        if any(f.symbol.lower() == "variable=amount" for f in row):
            row.extend(fields_of({"amount_source": "stacks"}))
            if i and any(f.name == "amount" for f in nodes[i - 1]):
                edges.append((i - 1, i, "binds_variable"))
    return Effect(nodes, edges, list(effect.bindings))


REFERENCE_KEYS = tuple((role, role + "_refs", role + "_ref") for role in ("source", "target", "option", "owner"))
_REFERENCE_NAMES = frozenset(name for _, many, one in REFERENCE_KEYS for name in (many, one))


def referenced_entities(entity, effect):
    """Public entities named by this row's typed references or local program."""
    if _REFERENCE_NAMES.isdisjoint(entity):
        return tuple(ref for _, ref, _ in effect.bindings) if effect.bindings else ()
    refs = []
    for _, many, one in REFERENCE_KEYS:
        if many in entity:
            refs.extend(entity[many])
        if ref := entity.get(one):
            refs.append(ref)
    if effect.bindings:
        refs.extend(ref for _, ref, _ in effect.bindings)
    return refs


def forget():
    """Drop the cached effect trees."""
    _effect_tree_cached.cache_clear()
