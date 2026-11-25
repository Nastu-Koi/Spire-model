"""Extract static move graphs from an ILSpy export of the installed game.

Never runs a monster or evaluates a branch/delegate. Unknown expressions remain
symbolic rules; their truth values and the live AI state are never exported.
Usage: python scripts/export_monster_behaviors.py DECOMPILED_ROOT GAME_DLL OUTPUT
"""

import argparse
import hashlib
import json
import re
from pathlib import Path


def block(source, start):
    """Balanced C# delimiters, ignoring quoted strings (including escaped quotes)."""
    opening = source[start]
    closing = {"(": ")", "{": "}"}[opening]
    depth = 0
    quoted = False
    escape = False
    for i in range(start, len(source)):
        c = source[i]
        if quoted:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                quoted = False
            continue
        if c == '"':
            quoted = True
        elif c == opening:
            depth += 1
        elif c == closing:
            depth -= 1
            if depth == 0:
                return source[start + 1 : i], i + 1
    raise ValueError("Unbalanced source")


def arguments(text):
    parts = []
    level = 0
    start = 0
    quoted = False
    escape = False
    for i, c in enumerate(text):
        if quoted:
            if escape:
                escape = False
            elif c == "\\":
                escape = True
            elif c == '"':
                quoted = False
        elif c == '"':
            quoted = True
        elif c in "([{<":
            level += 1
        elif c in ")]}>":
            level -= 1
        elif c == "," and level == 0:
            parts.append(text[start:i].strip())
            start = i + 1
    return parts + [text[start:].strip()]


def extract(source):
    found = re.search(r"GenerateMoveStateMachine\(\)\s*\{", source)
    if found is None:
        return dict(coverage="unknown", states=[], edges=[], initial=[])
    body, _ = block(source, found.end() - 1)
    # Property formulas are definitions, never values read from a live monster.
    formulas = {
        m[1]: re.sub(r"\s+", " ", m[2]).strip()
        for m in re.finditer(
            r"(?:private|public|protected)\s+(?:override\s+)?(?:int|decimal|float|bool)\s+(\w+)\s*=>\s*([^;]+);",
            source,
        )
    }
    states = []
    aliases = {}
    constructors = []
    for match in re.finditer(
        r"new (MoveState|RandomBranchState|ConditionalBranchState)\(", body
    ):
        args, end = block(body, match.end() - 1)
        args = arguments(args)
        if not args or not re.fullmatch(r'"[\w]+"', args[0]):
            continue
        name = args[0][1:-1]
        kind = {
            "MoveState": "move",
            "RandomBranchState": "random",
            "ConditionalBranchState": "conditional",
        }[match[1]]
        line = body[body.rfind(";", 0, match.start()) + 1 : match.start()]
        variables = re.findall(r"(?<![.\w])(\w+)\s*=(?!=)", line)
        for variable in variables:
            aliases[variable] = name
        state = dict(id=name, kind=kind, intents=[], rules=[])
        if kind == "move":
            for intent in re.finditer(r"new (\w+Intent)\(", ",".join(args[2:])):
                state["intents"].append(intent[1].removesuffix("Intent"))
            for argument in args[2:]:
                state["rules"].append(re.sub(r"\s+", " ", argument))
            if len(args) > 1 and re.fullmatch(r"\w+", args[1]):
                method = re.search(
                    r"\b" + re.escape(args[1]) + r"\([^;{}]*\)\s*\{", source
                )
                if method:
                    action, _ = block(source, method.end() - 1)
                    # Mechanical effects only. No animation/audio/dialogue paths.
                    for effect in re.finditer(
                        r"(DamageCmd\.Attack|PowerCmd\.Apply<\w+>|CreatureCmd\.(?:GainBlock|Heal|LoseHp)|CardPileCmd\.\w+|MonsterCmd\.\w+)\(",
                        action,
                    ):
                        values, _ = block(action, effect.end() - 1)
                        state["rules"].append(
                            effect[1] + "(" + re.sub(r"\s+", " ", values) + ")"
                        )
        states.append(state)
        constructors.append((match.start(), end, name))
    edges = []
    # Each assignment in a nested constructor refers to that new state.
    for start, end, name in constructors:
        prefix = body[body.rfind(";", 0, start) + 1 : start]
        for owner in re.findall(r"(\w+)\.FollowUpState\s*=", prefix):
            if owner in aliases:
                edges.append(
                    dict(source=aliases[owner], target=name, kind="fixed", rule="")
                )
    for statement in body.split(";"):
        owners = re.findall(r"(\w+)\.FollowUpState(?:Id)?\s*=", statement)
        if not owners or "new " in statement:
            continue
        target = re.search(r'(\w+|"[\w]+")\)*\s*$', statement)
        if not target:
            continue
        name = aliases.get(target[1], target[1].strip('"'))
        if name not in {s["id"] for s in states}:
            continue
        for owner in owners:
            if owner in aliases:
                edges.append(
                    dict(source=aliases[owner], target=name, kind="fixed", rule="")
                )
    for m in re.finditer(r"(\w+)\.(AddBranch|AddState)\(", body):
        args, _ = block(body, m.end() - 1)
        args = arguments(args)
        if m[1] in aliases and args[0] in aliases:
            edges.append(
                dict(
                    source=aliases[m[1]],
                    target=aliases[args[0]],
                    kind="random" if m[2] == "AddBranch" else "conditional",
                    rule=" ".join(args[1:]),
                    order=len(edges),
                )
            )
    initial = []
    for m in re.finditer(r"return new MonsterMoveStateMachine\(", body):
        args, _ = block(body, m.end() - 1)
        args = arguments(args)
        initial.extend(
            aliases[name]
            for name in re.findall(r"\b\w+\b", args[-1])
            if name in aliases
        )
    # This is a graph of declared rules, not an executable forecast. Other hooks
    # may force transitions; never label the graph complete or assign a live phase.
    return dict(
        coverage="partial" if states else "unknown",
        states=states,
        edges=edges,
        initial=sorted(set(initial)),
        formulas=formulas,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, help="Emit a version delta against this full catalog")
    args = parser.parse_args()
    root, dll, out = args.source, args.assembly, args.output
    monsters = {}
    sources = {
        p.stem: p.read_text()
        for p in (root / "MegaCrit.Sts2.Core.Models.Monsters").glob("*.cs")
    }

    def inherited(name, seen=()):
        if name in seen:
            raise ValueError("Cyclic monster inheritance")
        source = sources[name]
        if "GenerateMoveStateMachine()" not in source:
            parent = re.search(r"\bclass\s+" + name + r"\s*:\s*(\w+)", source)
            if parent and parent[1] in sources:
                return inherited(parent[1], seen + (name,)) + "\n" + source
        return source

    for name in sorted(sources):
        key = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).upper()
        monsters["MONSTER." + key] = extract(inherited(name))
    result = dict(
        format="monster-behavior-rules-v1",
        game_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
        monsters=monsters,
    )
    if args.base:
        base = json.loads(args.base.read_bytes())
        if base["format"] != "monster-behavior-rules-v1":
            raise ValueError("A delta requires a full base catalog")
        result = dict(format="monster-behavior-delta-v1", base=base["game_sha256"], game_sha256=result["game_sha256"],
                      removed=sorted(base["monsters"].keys() - monsters.keys()),
                      monsters={k:v for k,v in monsters.items() if v != base["monsters"].get(k)})
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                monsters=len(monsters),
                with_graph=sum(bool(m["states"]) for m in monsters.values()),
            )
        )
    )


if __name__ == "__main__":
    main()
