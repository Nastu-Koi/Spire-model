"""Versioned monster rules and forecasts conditioned on publicly displayed moves."""
import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from main.env.protocol import ALPHA_GAME, V113_GAME
from main.encoding.fields import fields_of
from main.encoding.programs import Effect

CATALOG = Path(__file__).with_name('monster_behaviors.json')
V113_RULES = CATALOG.with_name("monster_behaviors_v113.json")
ALPHA_RULES = CATALOG.with_name("monster_behaviors_v114.json")
ALPHA_DLL = Path(__file__).resolve().parents[2] / "build/alpha-game/sts2.dll"
ALPHA_GAMES = {V113_GAME, ALPHA_GAME}
RELATIONS = ('behavior_contains', 'behavior_within', 'behavior_fixed',
             'behavior_random', 'behavior_conditional', 'behavior_initial',
             'behavior_rule', 'behavior_next', 'behavior_previous')
KINDS = ('behavior', 'behavior_move', 'behavior_random', 'behavior_conditional',
         'behavior_rule', 'behavior_unknown', 'behavior_partial')
WORDS = re.compile(r'[A-Za-z_][A-Za-z_0-9]*|\d+(?:\.\d+)?|[^\w\s]')


@lru_cache(maxsize=3)
def catalog(revision=None):
    value=json.loads(CATALOG.read_text())
    if value['format']!='monster-behavior-rules-v1':
        raise ValueError('Unknown monster behavior catalog')
    if revision in ALPHA_GAMES:
        if revision == ALPHA_GAME:
            if hashlib.sha256(ALPHA_DLL.read_bytes()).hexdigest() != ALPHA_GAME:
                raise ValueError('Monster behavior catalog does not match the installed alpha game')
        delta = json.loads((ALPHA_RULES if revision == ALPHA_GAME else V113_RULES).read_text())
        if delta["base"] != value["game_sha256"] or delta["game_sha256"] != revision:
            raise ValueError("Monster rule revision mismatch")
        return {k: v for k, v in (value["monsters"] | delta["monsters"]).items() if k not in delta["removed"]}
    return value['monsters']


def digest():
    return hashlib.sha256(CATALOG.read_bytes()).hexdigest()


def forecast_digest(*, alpha=False):
    """Version the v7 public inference semantics independently of the v6 graph exporter."""
    if alpha:
        version = b"public-current-and-future-v114:" + bytes.fromhex(digest()) + ALPHA_RULES.read_bytes()
        return hashlib.sha256(version).hexdigest()
    return hashlib.sha256(("public-move-forecast-v1:" + digest()).encode()).hexdigest()


def _tokens(text):
    # State identifiers stay graph-local; rule words share semantics across monsters.
    text=re.sub(r'(?<=[a-z0-9])(?=[A-Z])',' ',text).replace('_',' ')
    return WORDS.findall(text.lower())


def _texts(entry):
    for state in entry.get('states',[]):
        yield state['id']
        yield from state['intents']
        yield from state['rules']
    for edge in entry.get('edges',[]):
        yield edge['rule']
    for key,value in entry.get('formulas',{}).items():
        yield key+' = '+value


def symbols():
    result={'kind='+kind for kind in KINDS}
    result|={'number=<number>', 'known=True','known=False'}
    for entry in (*catalog().values(), *catalog(ALPHA_GAME).values()):
        for text in _texts(entry):
            result.update('word='+w for w in _tokens(text) if not w[0].isdigit())
    for monster, entry in catalog(ALPHA_GAME).items():
        result.add("kind=stun_source")
        result.add(f"content_id=MOVE:{monster.removeprefix('MONSTER.')}.STUNNED")
        result.update("content_id=MOVE:" + monster.removeprefix("MONSTER.") + "." + state["id"]
                      for state in entry["states"] if state["kind"] == "move")
    return result


@lru_cache(maxsize=256)
def program(content_id, revision=None):
    entry=catalog(revision).get(content_id,dict(coverage='unknown',states=[],edges=[],initial=[]))
    effect=Effect(nodes=[fields_of(dict(kind='behavior',known=entry['coverage']!='unknown'))])
    effect.nodes.append(fields_of(dict(kind='behavior_'+entry['coverage'])))
    effect.edges.extend([(0,1,'behavior_contains'),(1,0,'behavior_within')])
    states={}
    def text(parent,value):
        previous=None
        for word in _tokens(value):
            node=fields_of({'number':float(word)} if word[0].isdigit() else {'word':word})
            i=len(effect.nodes);effect.nodes.append(node)
            effect.edges.extend([(parent,i,'behavior_rule'),(i,parent,'behavior_within')])
            if previous is not None:
                effect.edges.extend([(previous,i,'behavior_next'),(i,previous,'behavior_previous')])
            previous=i
    for state in entry['states']:
        i=len(effect.nodes);states[state['id']]=i
        effect.nodes.append(fields_of(dict(kind='behavior_'+state['kind'])))
        effect.edges.extend([(0,i,'behavior_contains'),(i,0,'behavior_within')])
        text(i,state['id']+' '+' '.join(state['intents']+state['rules']))
    for edge in entry['edges']:
        source,target=states.get(edge['source']),states.get(edge['target'])
        if source is None or target is None:
            raise ValueError('Unresolved static behavior edge')
        effect.edges.append((source,target,'behavior_'+edge['kind']))
        if edge['rule']:
            i=len(effect.nodes);effect.nodes.append(fields_of(dict(kind='behavior_rule', position=edge.get('order', 0))))
            effect.edges.extend([(source,i,'behavior_rule'),(i,target,'behavior_'+edge['kind'])])
            text(i,edge['rule'])
    # Multiple initial possibilities are not resolved from a private spawn flag.
    for initial in entry['initial']:
        if initial in states:effect.edges.append((0,states[initial],'behavior_initial'))
    for name,formula in entry.get('formulas',{}).items():
        text(0,name+' = '+formula)
    return effect


# Initial expressions which the v6 text exporter could not resolve (ternary
# locals and the first arm of switch expressions). Keep its checkpointed table
# immutable. These names come from GenerateMoveStateMachine in the pinned DLL.
_INITIAL = {
    "CHOMPER": ("CLAMP_MOVE", "SCREECH_MOVE"),
    "INKLET": ("JAB_MOVE", "WHIRLWIND_MOVE"),
    "KIN_FOLLOWER": ("QUICK_SLASH_MOVE", "POWER_DANCE_MOVE"),
    "WRIGGLER": ("SPAWNED_MOVE", "INIT_MOVE"),
    "CORPSE_SLUG": ("WHIP_SLAP_MOVE", "GLOMP_MOVE", "GOOP_MOVE"),
    "TWO_TAILED_RAT": ("SCRATCH_MOVE", "DISEASE_BITE_MOVE", "SCREECH_MOVE", "RAND"),
    "SCROLL_OF_BITING": ("CHOMP", "CHEW", "MORE_TEETH"),
}
# These powers can replace an announced move with CreatureCmd.Stun and a
# specific follow-up. Whistle can stun the same enemies and resume their
# originally displayed move; if the source is ambiguous, keep both outcomes.
_STUN_FOLLOWUPS = {
    "LAGAVULIN_MATRIARCH": "SLASH_MOVE", "SLUMBERING_BEETLE": "ROLL_OUT_MOVE",
    "TUNNELER": "BITE_MOVE", "TERROR_EEL": "TERROR_MOVE",
    "CEREMONIAL_BEAST": "BEAST_CRY_MOVE",
}
_RANDOM = re.compile(
    r"(?:(\d+) )?(?:MoveRepeatType\.(CannotRepeat|CanRepeatForever|UseOnlyOnce)|(\d+))"
    r"(?: (?:\(\) => )?(\d+(?:\.\d+)?)f)?"
)
_UNKNOWN_BRANCH = "?"


@dataclass(frozen=True)
class Position:
    move: str
    recent: tuple = ()
    used_once: frozenset = frozenset()
    from_start: bool = False
    completed: int = 0


def _constant(value, formulas, deadly):
    value = formulas.get(value, value)
    asc = re.fullmatch(r"AscensionHelper.GetValueIfAscension\(AscensionLevel.DeadlyEnemies, (\d+), (\d+)\)", value)
    if asc and (deadly is not None or asc[1] == asc[2]):
        return int(asc[1] if deadly else asc[2])
    return int(value) if re.fullmatch(r"[0-9]+", value) else None


def _attack_info(state, formulas, deadly):
    icons = []
    hits = None
    for expr in (part for rule in state["rules"] for part in re.split(r", (?=new \w+Intent\()", rule)):
        match = re.fullmatch(r"new (\w+)Intent\((.*)\)", expr)
        if not match:
            continue
        kind, args = match.groups()
        if kind in ("SingleAttack", "MultiAttack", "DeathBlow"):
            hits = _constant(args.rsplit(",", 1)[-1].strip(), formulas, deadly) if kind == "MultiAttack" else 1
            kind = "DeathBlow" if kind == "DeathBlow" else "Attack"
        elif kind == "Debuff" and "true" in args:
            kind = "DebuffStrong"
        elif kind == "Status":
            kind = "StatusCard"
        icons.append(kind)
    return tuple(sorted(icons)), hits


class MoveGraph:
    def __init__(self, content, entry, deadly=None):
        self.name = content.removeprefix("MONSTER.")
        formulas = entry.get("formulas", {})
        if self.name == "BYRDONIS":
            formulas = dict(formulas, PeckRepeat="3")
        self.moves = {s["id"]: _attack_info(s, formulas, deadly)
                      for s in entry.get("states", ()) if s["kind"] == "move"}
        self.count_moves, self.threshold = {
            "TEST_SUBJECT": (("RESPAWN_MOVE",), 2),
            "KNOWLEDGE_DEMON": (("CURSE_OF_KNOWLEDGE_MOVE",), 3),
            "TWO_TAILED_RAT": (("SCRATCH_MOVE", "DISEASE_BITE_MOVE", "SCREECH_MOVE"), 2),
        }.get(self.name, ((), 0))
        self.edges = {s["id"]: [] for s in entry.get("states", ())}
        self.once = set()
        self.lookback = 1
        self.initial = _INITIAL.get(self.name, tuple(entry.get("initial", ())))
        if self.name.startswith("DECIMILLIPEDE_SEGMENT"):
            self.initial = ("WRITHE_MOVE", "BULK_MOVE", "CONSTRICT_MOVE")
        for edge in entry.get("edges", ()):
            if (self.name == "INKLET" and edge["kind"] == "fixed" and edge["source"] != "JAB_MOVE"
                    and edge["target"] == "RAND"):
                # Subsequent explicit assignments overwrite these constructor defaults.
                continue
            target, rule = edge["target"], edge["rule"]
            if edge["kind"] == "random":
                match = _RANDOM.fullmatch(rule)
                # Even if a target's weight depends on the live state, its
                # repeat constraint and cooldown are still known.
                if match is None:
                    match = _RANDOM.fullmatch(rule.split(" () => ")[0])
                    weight = None
                else:
                    weight = float(match[4] or 1)
                if match is None:
                    raise ValueError(f"Unknown random rule {rule!r} for {content}")
                cooldown = int(match[1] or 0)
                repeat = int(match[3] or 0) if match[2] != "CannotRepeat" else 1
                once = match[2] == "UseOnlyOnce"
                if once:
                    self.once.add(target)
                self.lookback = max(self.lookback, cooldown, repeat)
                rule = (cooldown, repeat, once, weight)
            self.edges[edge["source"]].append((target, edge["kind"], rule))

    def record(self, position, move):
        return Position(move, (*position.recent, move)[-self.lookback:],
                        position.used_once | ({move} if move in self.once else set()), position.from_start,
                        self.after_move(position))

    def after_move(self, position):
        return min(self.threshold, position.completed + (position.move in self.count_moves))

    def matches(self, name, icons):
        expected, hits = self.moves[name]
        if tuple(sorted(i.split(":")[0] for i in icons)) != expected:
            return False
        for icon in icons:
            if ":" in icon and hits is not None and icon != f"{icon.split(':')[0]}:{hits}":
                return False
        return True

    def advance(self, state, place, slot, seen=frozenset()):
        if state in seen:
            return {_UNKNOWN_BRANCH: None}
        edges = self.edges.get(state, ())
        options = []
        for target, kind, rule in edges:
            weight = 1.0
            if kind == "conditional":
                condition = rule.removeprefix("() => ")
                truth = None
                if condition in ("true", "false"):
                    truth = condition == "true"
                slot_test = re.fullmatch(r'base.Creature.SlotName == "(\w+)"', condition)
                if slot_test and slot:
                    truth = slot == slot_test[1]
                if condition.startswith(("Respawns ", "_curseOfKnowledgeCounter ")):
                    count = self.after_move(place)
                    if place.from_start or count >= self.threshold:
                        truth = count < self.threshold if "<" in condition else count >= self.threshold
                if truth is False:
                    continue
                weight = 1.0 if truth else None
            elif kind == "random":
                cooldown, repeat, once, weight = rule
                suffix = place.recent
                if self.name == "TWO_TAILED_RAT" and (
                    place.from_start and self.after_move(place) < self.threshold
                    or "CALL_FOR_BACKUP_MOVE" in place.used_once
                ):
                    # The first two ordinary moves unlock the summon. After
                    # its single use, all remaining branch weights share a factor.
                    weight = 0 if once else 1
                if (cooldown and target in suffix[-cooldown:]) or (once and target in place.used_once):
                    continue
                if repeat and len(suffix) >= repeat and all(m == target for m in suffix[-repeat:]):
                    continue
                if not place.from_start and (
                    once or len(suffix) < cooldown or len(suffix) < repeat and all(m == target for m in suffix)
                ):
                    weight = None
            if weight != 0:
                nested = {target: 1.0} if target in self.moves else self.advance(target, place, slot, seen | {state})
                options.append((nested, weight))
            if kind == "conditional" and truth is True:
                break
        if not options:
            return {_UNKNOWN_BRANCH: None}
        if len(options) == 1:
            return options[0][0]
        total = sum(w for _, w in options) if all(w is not None for _, w in options) else None
        result = {}
        for moves, weight in options:
            for move, chance in moves.items():
                _add(result, move, None if total is None or chance is None else weight * chance / total)
        return _normalize(result)

    def next(self, place, slot):
        if place.move.startswith("resume:"):
            return {place.move.removeprefix("resume:"): 1.0}
        if place.move == _UNKNOWN_BRANCH:
            return {_UNKNOWN_BRANCH: None}
        return self.advance(place.move, place, slot)


def _add(table, key, chance):
    old = table.get(key, 0.0)
    table[key] = old + chance if old is not None and chance is not None else None


def _normalize(table):
    if len(table) == 1 and _UNKNOWN_BRANCH not in table:
        return dict.fromkeys(table, 1.0)
    if any(p is None for p in table.values()):
        return dict.fromkeys(table)
    total = sum(table.values())
    return {k: p / total for k, p in table.items()} if total else {}


@lru_cache(maxsize=512)
def _move_graph(content, deadly=None, revision=None):
    return MoveGraph(content, catalog(revision).get(content, {}), deadly)


def _candidates(graph, places, icons, slot, *, resync=True):
    found = {}
    for place, prior in places.items():
        if place.move:
            moves = graph.next(place, slot)
        elif place.from_start and graph.initial:
            moves = {}
            for initial in graph.initial:
                choices = {initial: 1.0} if initial in graph.moves else graph.advance(initial, place, slot)
                for move, chance in choices.items():
                    _add(moves, move, chance if len(graph.initial) == 1 else None)
        else:
            moves = dict.fromkeys(graph.moves)
        for move, chance in moves.items():
            if move in graph.moves and graph.matches(move, icons):
                _add(found, graph.record(place, move), prior * chance if prior is not None and chance is not None else None)
    if not found and resync:
        # Forced transitions and incomplete old histories: synchronize to the
        # displayed move without claiming to know its former random-branch log.
        for move in graph.moves:
            if graph.matches(move, icons):
                found[graph.record(Position(""), move)] = None
    return _normalize(found)


def _after_interrupt(graph, places, icons, slot, stun_sources=()):
    replacements = [m for m in graph.moves if graph.matches(m, icons)]
    result = {}
    for place in places or (Position(""),):
        for move in (() if stun_sources else replacements):
            # SetMoveImmediate does not append to the native random state log.
            result[Position(move, place.recent, place.used_once, place.from_start, place.completed)] = None
        is_revival = icons == ("Heal",) and graph.name in ("EYE_WITH_TEETH", "PARAFRIGHT")
        if icons == ("Stun",) or is_revival:
            # A dynamic STUNNED node routes directly to the old move when a
            # whistle interrupts it. Some powers choose another successor.
            follow = set(place.recent[-1:]) or set(graph.moves)
            if not stun_sources and not is_revival and (name := _STUN_FOLLOWUPS.get(graph.name)):
                follow.add(name)
            if graph.name == "THIEVING_HOPPER":
                follow.update(graph.next(place, slot))
            if "POWER.SHRIEK_POWER" in stun_sources:
                if len(stun_sources) == 1:
                    follow.clear()
                follow.add("TERROR_MOVE")
            for move in follow:
                if move in graph.moves:
                    result[Position("resume:" + move, place.recent, place.used_once, place.from_start, place.completed)] = None
    return _normalize(result)


@lru_cache(maxsize=2048)
def forecast(content, observed, from_start, slot=None, deadly=None, tracked_changes=True, *, revision=None, current=False, stun_sources=()):
    """Return two distributions over complete moves from the public icon history.

    Each turn consists of one or more displayed icons. A '>' in the history
    separates successive displays during one turn, rather than advancing time.
    Recent state keys retain only the suffix and once-used flags consulted by
    the native random branches; ambiguous paths can merge without a search cap.
    """
    graph = _move_graph(content or "", deadly, revision)
    places = {Position("", from_start=from_start): 1.0}
    for turn_index, turn in enumerate(observed):
        sources = stun_sources if turn_index + 1 == len(observed) else ()
        displays = [part.split(",") for part in turn.split(">")] if isinstance(turn, str) else [turn]
        first = tuple(filter(None, displays[0]))
        if not first:
            places = {}
            continue
        if (first == ("Stun",) or first == ("Heal",) and graph.name in ("EYE_WITH_TEETH", "PARAFRIGHT")) and len(displays) == 1:
            # Old recordings can show a stun without the interrupted display.
            # Consider naturally scheduled stun moves and a potential override.
            natural = _candidates(graph, places, first, slot, resync=False)
            if from_start and tracked_changes and natural and not sources:
                places = natural
            else:
                incoming = _next_positions(graph, places, slot)
                if not incoming:
                    incoming = {graph.record(Position(""), m): None for m in graph.moves}
                places = _normalize({**({} if sources else natural), **_after_interrupt(graph, incoming, first, slot, sources)})
        else:
            places = _candidates(graph, places, first, slot)
        for index, new_icons in enumerate(displays[1:], start=1):
            places = _after_interrupt(graph, places, tuple(filter(None, new_icons)), slot,
                                      sources if index == len(displays) - 1 else ())
    results = []
    for horizon in (range(3) if current else (1, 2)):
        if horizon:
            places = _next_positions(graph, places, slot)
        totals = {}
        for place, chance in places.items():
            _add(totals, place.move, chance)
        if horizon == 0 and observed and catalog(revision).get(content, {}).get("coverage") != "complete":
            # Partial graphs can omit transitions. Visible icons still rule moves out,
            # while a transition missing from the extractor cannot prove impossibility.
            last = observed[-1]
            icons = tuple(last.rsplit(">", 1)[-1].split(",")) if isinstance(last, str) else tuple(last)
            matches = {move for move in graph.moves if graph.matches(move, icons)}
            if matches - totals.keys():
                totals = dict.fromkeys(totals.keys() | matches)
        if horizon == 0 and revision in ALPHA_GAMES and observed:
            display = observed[-1]
            icons = display.rsplit(">", 1)[-1].split(",") if isinstance(display, str) else list(display)
            if icons == ["Stun"]:
                # CreatureCmd.Stun creates a runtime STUNNED state. A monster's own
                # scripted Stun intent can share its icon with that interruption.
                totals = {key: probability for key, probability in totals.items() if not key.startswith("resume:")}
                totals = ({"STUNNED": 1.0} if stun_sources else
                          dict.fromkeys(totals.keys() | {"STUNNED"}))
        rows = []
        for move, chance in sorted(_normalize(totals).items()):
            if move == _UNKNOWN_BRANCH:
                rows.append(fields_of({"intent": "Unknown", "move_probability": None}))
                continue
            # Forced stun/revival is the current display; its stored suffix names
            # the move to resume after the interrupt, never a current attack.
            if move.startswith("resume:"):
                rows.append(fields_of({"intent": "Stun", "move_probability": chance}))
                continue
            if move == "STUNNED" and move not in graph.moves:
                rows.append(fields_of({"intent": "Stun", "content_id": f"MOVE:{graph.name}.STUNNED",
                                       "move_probability": chance}))
                continue
            icons, hits = graph.moves[move]
            row = {"intent": icons and list(icons) or ["Unknown"], "attempt": _tokens(move),
                   "move_probability": chance, "hits": hits, "damage": None}
            if revision in ALPHA_GAMES:
                row["content_id"] = f"MOVE:{graph.name}.{move}"
            rows.append(fields_of(row))
        results.append(Effect(nodes=rows or [fields_of({"intent": "Unknown", "move_probability": None})]))
    return tuple(results)


def _next_positions(graph, places, slot):
    reached = {}
    for place, prior in places.items():
        if not place.move:
            continue
        for move, chance in graph.next(place, slot).items():
            _add(reached, graph.record(place, move), None if prior is None or chance is None else prior * chance)
    return _normalize(reached)


def _visible(row, key):
    if (row.get("known_masks") or {}).get(key) is False or (row.get("applicable_masks") or {}).get(key) is False:
        return None
    value = row.get(key)
    if isinstance(value, dict):
        return value.get("value") if value.get("known", True) and value.get("applicable", True) else None
    return value


def _icon(row):
    icon, hits = _visible(row, "intent"), _visible(row, "hits")
    if not isinstance(icon, str):
        return "Unknown"
    return f"{icon}:{hits}" if icon in ("Attack", "DeathBlow") and type(hits) is int else icon


def horizon_entities(entities, revision=None):
    """Replace the two adapters' anonymous intent records with three owned tokens."""
    now, prior = {}, {}
    foes = [e for e in entities if e.get("entity_type") == "enemy" and e.get("ref")]
    if not foes:
        return entities, {}
    owners = {e["ref"] for e in foes}
    player = next((e for e in entities if e.get("entity_type") == "player"), {})
    ascension = _visible(player, "ascension")
    deadly = ascension >= 9 if type(ascension) is int else None
    output = []
    for entity in entities:
        kind, owner = entity.get("entity_type"), entity.get("owner_ref")
        if kind in ("intent", "previous_intent") and owner in owners:
            (now if kind == "intent" else prior).setdefault(owner, []).append(entity)
            if not entity.get("ref"):
                continue
        output.append(entity)
    programs = {}
    for enemy in foes:
        ref = enemy["ref"]
        current = now.get(ref, ())
        previous = prior.get(ref, ())
        prefix = next((row for row in previous if "history_from_start" in row or "intent_history" in row), {})
        history_value = _visible(prefix, "intent_history")
        past = tuple(history_value) if isinstance(history_value, (list, tuple)) and all(isinstance(turn, str) for turn in history_value) else ()
        if not past and any(r.get("intent") for r in previous):
            past = (",".join(_icon(r) for r in previous if r.get("intent")),)
        turn = ",".join(_icon(r) for r in current)
        replaced = next((x for r in previous if isinstance(x := _visible(r, "replaced_intent"), str) and x), None)
        history = (*past, f"{replaced}>{turn}" if replaced else turn)
        start = (_visible(prefix, "history_from_start") is True if prefix
                 else any(r.get("known") and r.get("applicable") is False for r in previous))
        slot = next((x for r in previous if isinstance(x := _visible(r, "intent_origin_slot"), str)), None)
        current_values = [{k: r[k] for k in ("intent", "hits", "damage", "total_damage", "known_masks", "applicable_masks") if k in r}
                          for r in current]
        memory = Effect(nodes=[fields_of(r) for r in current_values] or [fields_of({"intent": "Unknown"})])
        content = _visible(enemy, "content_id")
        sources = tuple(next((row["stun_sources"] for row in previous if row.get("stun_sources")), ()))
        future = forecast(content if isinstance(content, str) else None, history, start, slot, deadly,
                          tracked_changes=bool(prefix), revision=revision, current=revision in ALPHA_GAMES, stun_sources=sources)
        if revision in ALPHA_GAMES:
            possible, *future = future
            triggers = [fields_of({"content_id": source, "kind": "stun_source"}) for source in sources]
            memory = Effect(nodes=[*memory.nodes, *possible.nodes, *triggers])
        for i, effect in enumerate((memory, *future)):
            known = any(f.name == "intent" and f.number[1] and f.symbol != "intent=Unknown"
                        for row in effect.nodes for f in row)
            entity = dict(entity_type="intent_summary", owner_ref=ref, horizon=i,
                          effect_coverage=("partial" if i else "complete") if known else "unknown")
            if i == 0:
                # Observation.digest also keys cached full-frame logits. These
                # public rule inputs only participate in its key; fields_of
                # excludes program payloads from the entity embedding.
                entity["semantic_program"] = dict(op="OPAQUE_RULE", observed=current_values, history=history,
                                                  start=start, slot=slot, tracked_changes=bool(prefix))
                if sources:
                    entity["semantic_program"]["stun_sources"] = sources
            programs[id(entity)] = effect
            output.append(entity)
    return output, programs
