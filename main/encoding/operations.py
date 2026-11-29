"""Shared operations in rendered public rules. Indices refer to the original word
nodes, so modifiers and unsupported clauses retain their text and order."""

import re

from main.encoding import mechanisms
from main.encoding.fields import fields_of

VERSION = 3

# Match a verb and its object, never a pile name or a damage/block modifier.
# @ stands for one numeric token (a literal or the value of a public variable).
_SUBJECT = r"(?:(?:you|he|it|osty|the enemy|all players|another player|other players|the target) )?"
_NEGATION = r"(?:(?P<negative>cannot|can't|may not|can no longer|no longer|do not) )?"
_AMOUNT = r"(?P<amount>@|an?|one)"
_CARD_OBJECT = (
    r"(?:(?P<amount>@|an?|one|this) (?:additional |ethereal |non attack )?"
    r"(?:cards?|skills?|attacks?|status)|(?P<rest>your hand|any number of cards|"
    r"that many(?: cards)?|all cards|cards until|additional cards|any more cards))"
)


def _phrase(verb, obj):
    return re.compile(_SUBJECT + _NEGATION + rf"(?P<verb>{verb}) " + obj + r"(?= |$)")


_DAMAGE_OBJECT = r"(?:" + _AMOUNT + r" )?(?:unblocked )?(?:attack )?damage"
_PHRASES = (
    ("DRAW", _phrase("draws?", _CARD_OBJECT)),
    ("DISCARD", _phrase("discards?", _CARD_OBJECT)),
    ("DAMAGE", _phrase("deals?", _DAMAGE_OBJECT)),
    ("BLOCK", _phrase("gains?", r"(?:another )?(?:" + _AMOUNT + r" )?block")),
    ("BLOCK", _phrase("gives?", r"another player (?:" + _AMOUNT + r" )?block")),
    ("BLOCK", _phrase("gains?", r"(?P<rest>half that much) block")),
    ("SHOOT_ARROW", re.compile(_SUBJECT + _NEGATION + r"(?P<verb>shoots?) (?P<amount>an?|one|@) arrows?(?= |$)")),
    ("DISLODGE_ARROW", re.compile(_SUBJECT + _NEGATION + r"(?P<verb>dislodges?)(?: (?P<amount>an?|one|@) arrows?)?(?= |$)")),
)
# Quantified and passive event predicates only occur inside a guard. The
# amount here counts observed cards, independently of the resulting effect.
_CARD_EVENT = _AMOUNT + r" cards? (?:is |are |you )?"
_PREDICATES = _PHRASES + (
    ("DRAW", re.compile(_CARD_EVENT + r"(?P<verb>drawn|draw)\b")),
    ("DISCARD", re.compile(_CARD_EVENT + r"(?P<verb>discarded|discard)\b")),
    ("DAMAGE", re.compile(r"(?:an attack|attacks|their attacks) (?P<verb>deals?) " + _DAMAGE_OBJECT + r"\b")),
    ("SHOOT_ARROW", re.compile(_SUBJECT + _NEGATION + r"(?P<verb>shoots?)(?: an? arrows?)?(?= |$)")),
)
# These paraphrases specify the recipient, the amount formula, or a prohibition.
# Whole-clause matches keep "double your Block gain" and single-card Retain distinct.
_PARAPHRASES = (
    ("DAMAGE", re.compile(r"(?:(?P<recipient>you|they) )?(?P<verb>take) " + _DAMAGE_OBJECT + r"(?= |$)")),
    ("BLOCK", re.compile(r"(?P<verb>double) your block$")),
    ("DISCARD", re.compile(r"(?P<verb>retain) your hand(?= (?:this turn|for (?:the next )?@ turns?|on the first turn of combat)$)")),
)
# Amount-bearing resource clauses are enabled individually by the content's review.
# Unit matching distinguishes HP from maximum HP and from an ordinary damage request.
_RESOURCES = {
    "GAIN_ENERGY": ("gain", "energy"), "LOSE_ENERGY": ("lose", "energy"),
    "GAIN_STARS": ("gain", "star"), "LOSE_STARS": ("lose", "star"),
    "HEAL_HP": ("heal", "hp"), "LOSE_HP": ("lose", "hp"),
    "GAIN_MAX_HP": ("gain", "max hp"), "LOSE_MAX_HP": ("lose", "max hp"),
    "GAIN_GOLD": ("gain", "gold"), "LOSE_GOLD": ("lose", "gold"),
}
_RESOURCE_PHRASES = tuple(
    (op, re.compile(rf"(?:you )?(?P<verb>{verb}) " + _AMOUNT + rf" {unit}(?= |$)"))
    for op, (verb, unit) in _RESOURCES.items()
)
RESOURCE_SYMBOLS = {"op=" + op for op in _RESOURCES}
_TIMES = {
    "next turn": "next_turn",
    "at the start of your next turn": "next_turn_start",
    "at the start of your turn": "turn_start",
    "at the end of your turn": "turn_end",
    "this turn": "this_turn",
}
_QUANTITIES = {
    "your hand": "hand", "any number of cards": "chosen", "that many": "previous_count",
    "that many cards": "previous_count", "all cards": "all_matching", "cards until": "until",
    "half that much": "half_previous",
}
FIELDS = {"op", "amount", "timing", "mode", "conditional", "negated", "quantity", "hits", "duration", "target_type"}
RELATIONS = ("effect_trigger", "effect_condition", "effect_modifier", "effect_until")
SYMBOLS = (
    {"op=" + op for op, _ in _PHRASES}
    | {"timing=" + t for t in (*_TIMES.values(), "resolution", "event", "scheduled")}
    | {"mode=" + m for m in ("apply", "trigger", "condition", "prohibit", "modify_hits")}
    | {"quantity=" + q for q in (*_QUANTITIES.values(), "per", "equal_to")}
    | {"amount=<number>", "hits=<number>", "hits=X", "duration=<number>", "conditional=True", "negated=True"}
    | {"target_type=" + t for t in ("AllEnemies", "RandomEnemy")}
)
PARAPHRASE_SYMBOLS = {"target_type=Self", "target_type=TriggerTarget", "quantity=current_block", "quantity_timing=resolution"}


def _guard(text):
    """Classify a leading, comma-delimited guard or a trailing qualifier."""
    if text.startswith(("if ", "unless ")) or text == "otherwise":
        return "effect_condition", None
    if text in _TIMES:
        return "effect_trigger", _TIMES[text]
    if text.startswith(("whenever ", "when ", "after ", "the first time ", "every ", "for every ")):
        return "effect_trigger", "event"
    if text.startswith(("at the start of ", "at the end of ")):
        return "effect_trigger", "scheduled"
    return None


def _trailing_guard(words, start, end):
    for i in range(start + 1, end):
        if words[i] not in ("if", "unless", "when", "whenever", "after", "at", "next", "this"):
            continue
        text = " ".join(words[i:end])
        # In "for each attack played this turn", the time limits the count.
        if text == "this turn" and not set(words[start:i]).intersection(("cannot", "not", "can't", "longer")):
            continue
        guard = _guard(text)
        if guard:
            return i, [(i, end, *guard)]
    return end, []


class _Description:
    def __init__(self, effect, tokens, offset, version, accepted):
        self.effect = effect
        self.tokens = tokens
        self.offset = offset
        self.version = version
        self.accepted = accepted
        extra = _PARAPHRASES if version >= 2 else ()
        resources = tuple((op, pattern) for op, pattern in _RESOURCE_PHRASES
                          if "operation." + op.lower() in accepted) if accepted else ()
        self.actions = _PHRASES + extra + resources
        self.predicates = _PREDICATES + tuple(pair for pair in extra if pair[0] == "DAMAGE")
        self.words = [
            token[1] if token[0] == "word" else "~" if isinstance(token[-1], str) else "@"
            for token in tokens
        ]

    def number(self, index):
        value = self.tokens[index][-1]
        return value if type(value) in (int, float) else None

    def emit(self, start, end, guards, mode, previous_damage=None):
        words, offset = self.words, self.offset
        phrase = " ".join(words[start:end])
        for op, pattern in (self.predicates if mode in ("trigger", "condition") else self.actions):
            match = pattern.match(phrase)
            if match:
                break
        else:
            # A sentence such as "If the enemy is Vulnerable, hits twice" changes
            # the preceding attack. It does not execute another damage operation.
            if previous_damage is None or phrase not in ("hits twice", "hits @ time", "hits @ times"):
                return
            fields = {"op": "DAMAGE", "mode": "modify_hits",
                      "hits": 2 if phrase == "hits twice" else self.number(start + 1)}
            self.attach(offset + start, fields, guards)
            self.effect.edges.append((previous_damage, offset + start, "effect_modifier"))
            return
        verb = start + phrase.count(" ", 0, match.start("verb"))
        node = {"op": op, "mode": mode}
        if match.groupdict().get("negative"):
            if mode == "apply":
                node["mode"] = "prohibit"
            else:
                node["negated"] = True
        amount = match.groupdict().get("amount")
        if amount == "@":
            node["amount"] = self.number(start + phrase.count(" ", 0, match.start("amount")))
        elif amount:
            node["amount"] = 1
        rest = match.groupdict().get("rest")
        if rest in _QUANTITIES:
            node["quantity"] = _QUANTITIES[rest]
        tail = phrase[match.end():].strip()
        if "for each " in tail:
            node["quantity"] = "per"
        elif tail.startswith("equal to "):
            node["quantity"] = "equal_to"
        if tail.endswith(("for @ turn", "for @ turns")):
            node["duration"] = self.number(end - 2)
        if self.version >= 2:
            verb_word = match["verb"]
            if verb_word == "take":
                if match["recipient"] == "they":
                    if not any(words[left:right][-3:] == ["to", "an", "enemy"] for left, right, _, _ in guards):
                        return
                    node["target_type"] = "TriggerTarget"
                else:
                    node["target_type"] = "Self"
            if verb_word == "double" or (op == "BLOCK" and tail == "equal to your current block"):
                node["quantity"] = "current_block"
                if verb_word == "double" or any(time == "next_turn" for _, _, _, time in guards):
                    node["quantity_timing"] = "resolution"
            if verb_word == "retain":
                if tail == "on the first turn of combat":
                    guards = [*guards, (start + 3, end, "effect_condition", None)]
                node.update(mode="prohibit", quantity="hand", timing="turn_end",
                            duration=self.number(end - 2) if tail.startswith("for ") else 1)
        if op == "DAMAGE":
            if "to all enemies" in tail:
                node["target_type"] = "AllEnemies"
            elif "to a random enemy" in tail:
                node["target_type"] = "RandomEnemy"
            if "twice" in tail.split():
                node["hits"] = 2
            elif tail.endswith(("@ time", "@ times")):
                node["hits"] = self.number(end - 2)
            elif tail.endswith("x times"):
                node["hits"] = "X"
        anchor = offset + verb
        self.attach(anchor, node, guards)
        tail_start = start + len(match.group().split())
        role = "effect_until" if rest == "cards until" else "effect_modifier"
        self.effect.edges.extend((anchor, offset + i, role) for i in range(tail_start, end))
        if role == "effect_until":
            self.emit(tail_start, end, [], "condition")
        if op == "DAMAGE" and node["mode"] == "apply":
            return anchor

    def attach(self, anchor, node, guards):
        offset = self.offset
        if any(role == "effect_condition" for _, _, role, _ in guards):
            node["conditional"] = True
        if node["mode"] not in ("condition", "trigger"):
            node.setdefault("timing", next((time for _, _, _, time in reversed(guards) if time), "resolution"))
        if self.accepted:
            mechanisms.clause_label(node, self.accepted)
        self.effect.nodes[anchor].extend(fields_of(node))
        # An op attends directly to its governing clauses. The ordinary text edges
        # keep the complete sentence, including subject, duration, target and order.
        for left, right, role, _ in guards:
            self.effect.edges.extend((anchor, offset + i, role) for i in range(left, right))

    def predicate(self, start, end, role):
        for prefix in ("the first time", "for every", "every", "whenever", "when", "after", "if", "unless"):
            parts = prefix.split()
            if self.words[start:start + len(parts)] == parts:
                self.emit(start + len(parts), end, [], "condition" if role == "effect_condition" else "trigger")
                break

    def sentence(self, start, end, previous_damage):
        words = self.words
        guards = []
        # Peel any nested prefixes, e.g. "At the end of your turn, if ..., deal ...".
        while "," in words[start:end]:
            comma = words.index(",", start, end)
            prefix = " ".join(words[start:comma])
            guard = _guard(prefix)
            if guard is None:
                break
            role, time = guard
            # In "whenever you draw a card", DRAW is an observed event.
            self.predicate(start, comma, role)
            guards.append((start, comma, role, time))
            start = comma + 1

        # Coordinated consequences share the preceding guards. Do not carry them
        # into the next sentence or the attached enchantment's description.
        damage = None
        while start < end:
            if words[start] in ("then", "and"):
                start += 1
                continue
            if words[start:start + 4] == ["shoot", "an", "arrow", "to"]:
                self.emit(start, start + 3, guards, "apply", previous_damage)
                guards = [*guards, (start, start + 3, "effect_condition", None)]
                start += 4
                continue
            stop = next((i for i in range(start, end) if words[i] in (",", "and")), end)
            if (stop < end and words[stop] == "," and words[stop + 1:stop + 2] not in (["then"], ["and"])
                    and not any(pattern.match(" ".join(words[start:stop])) for _, pattern in self.actions)):
                # A comma following an unrecognized prefix may introduce its
                # consequence. Leave the whole clause in the text representation.
                return
            suffix, trailing = _trailing_guard(words, start, stop)
            for left, right, role, _ in trailing:
                self.predicate(left, right, role)
            anchor = self.emit(start, suffix, guards + trailing, "apply", previous_damage)
            if anchor is not None:
                damage = anchor
            start = stop + 1
        return damage


def annotate(effect, tokens, offset, version=VERSION, accepted=()):
    """Add canonical fields to matched verb nodes of one description."""
    description = _Description(effect, tokens, offset, version, accepted)
    start = 0
    previous_damage = None
    for i, word in enumerate([*description.words, "."]):
        if word == ".":
            if start < i:
                previous_damage = description.sentence(start, i, previous_damage)
            start = i + 1


# Event options use imperative sentences, sometimes with a displayed content
# variable. Keep each step attached to its own sentence and its bound values.
EVENT_VERBS = {"remove": "REMOVE_CARD", "transform": "TRANSFORM_CARD", "upgrade": "UPGRADE_CARD",
               "downgrade": "DOWNGRADE_CARD", "enchant": "ENCHANT_CARD", "duplicate": "COPY_CARD",
               "add": "OBTAIN_CARD"}


def _displayed_amount(tokens):
    if not tokens:
        return None
    kind, value = tokens[0][0], tokens[0][-1]
    if kind == "word":
        return 1 if value in ("a", "an", "one", "the") else None
    return value if type(value) in (int, float) else None


def _named(tokens):
    # Only the adapter can resolve a dynamic name to a game content ID.
    return next((t[-1] for t in tokens if t[0] == "variable" and isinstance(t[-1], str)), None)


def _event_step(tokens, after_fight, titles):
    words = [t[1] if t[0] == "word" else "@" for t in tokens]
    verb = words[0]
    anchor = 0
    choose = verb == "choose"
    if choose and "to" in words:
        anchor = words.index("to") + 1
        if anchor >= len(words):
            return
        verb = words[anchor]
    count_at = 1 if choose else anchor + 1
    amount = _displayed_amount(tokens[count_at:])
    named = _named(tokens)
    if named is None:
        item = tokens[count_at:]
        if verb == "add" and ("word", "to") in item:
            item = item[:item.index(("word", "to"))]
        elif verb == "transform" and ("word", "into") in item:
            item = item[item.index(("word", "into")) + 1:]
        elif verb == "enchant" and ("word", "with") in item:
            item = item[item.index(("word", "with")) + 1:]
        named = titles.get(tuple(item))
        if not named and item and item[0] in (("word", "the"), ("word", "a"), ("word", "an")):
            named = titles.get(tuple(item[1:]))
    common = {"timing": "after_victory" if after_fight else "resolution", "role": "benefit"}
    op = EVENT_VERBS.get(verb)
    if op:
        if verb == "add" and "deck" not in words:
            return
        if verb == "duplicate" and "deck" not in words:
            return
        if verb in ("transform", "remove", "upgrade", "enchant", "downgrade") and not set(words).intersection(
            ("card", "cards", "deck", "strike", "defend", "strikes", "defends", "attack", "skill", "power", "them")
        ):
            return
        if verb == "add":
            data = dict(source="reward", destination="deck", selection="player" if choose else "rule")
            if amount is None and not choose and count_at < len(tokens) and named and (
                tokens[count_at][0] == "word" or tokens[count_at][-1] == named
            ):
                amount = 1
            if choose and "of" in words:
                data["offered_count"] = _displayed_amount(tokens[words.index("of") + 1:])
            if "random" in words:
                data["reveal"] = "after_choice"
        else:
            data = dict(source="deck", destination="removed" if verb == "remove" else "deck",
                        selection="random" if "random" in words else "all" if "all" in words or
                        verb == "duplicate" and "deck" in words else "player")
        data["quantity"] = "all" if data["selection"] == "all" else "count"
        if verb == "transform":
            data["reveal"] = "offered" if "into" in words else "after_choice"
        if verb == "enchant":
            for token in tokens:
                if token[0] == "variable" and token[1].lower().endswith("amount"):
                    data["enchantment_amount"] = token[-1]
        if verb == "upgrade" and words[anchor + 1:] == ["them"]:
            data.update(selection="rule", quantity="previous_result")
        if named:
            data["content_id"] = named
        return anchor, dict(common, op=op, amount=amount, **data)
    if verb == "trade" and "for" in words:
        return anchor, dict(common, op="TRADE_RELIC", reveal="offered")
    if verb == "fight":
        return anchor, dict(common, op="ENTER_COMBAT", hp=_displayed_amount(tokens[words.index("hp") - 1:]) if "hp" in words and "dummy" in words else None)
    if verb == "take" and "damage" in words:
        return anchor, dict(common, op="DAMAGE", target_type="Self", amount=amount, role="cost")
    if verb in ("pay", "lose", "gain", "obtain", "heal", "spend") and any(r in words for r in ("gold", "hp")):
        unit = "GOLD" if "gold" in words else "MAX_HP" if "max" in words else "HP"
        cost = verb in ("pay", "lose", "spend")
        op = ("LOSE" if cost else "HEAL" if verb == "heal" else "GAIN") + "_" + unit
        return anchor, dict(common, op=op, amount=amount, role="cost" if cost else "benefit",
                            quantity="all" if "all" in words or "full" in words else "count")
    if verb in ("obtain", "procure", "receive", "gain", "choose", "lose"):
        matches = {"relic": "RELIC", "relics": "RELIC", "potion": "POTION", "potions": "POTION",
                   "card": "CARD", "cards": "CARD", "power": "CARD", "reward": "REWARD", "rewards": "REWARD"}
        kind = next((matches[w] for w in reversed(words) if w in matches), None)
        if not kind and named and named.split(".")[0] in ("POTION", "RELIC", "CARD"):
            kind = named.split(".")[0]
        if kind:
            cost = verb == "lose"
            op = ("LOSE_" if cost else "OBTAIN_") + kind
            data = dict(common, op=op, amount=amount if amount is not None else (1 if named else None),
                        role="cost" if cost else "benefit", reveal="offered" if named else "after_choice",
                        selection="player" if choose else "rule")
            if named:
                data["content_id"] = named
            if choose and "of" in words:
                data["offered_count"] = _displayed_amount(tokens[words.index("of") + 1:])
            if "after" in words and "combats" in words:
                data.update(timing="after_combats", count=_displayed_amount(tokens[words.index("after") + 1:]))
            return anchor, data
    # This option shows the target by name before the decision; the position of
    # the grammatical subject distinguishes it from a new player selection.
    if words[-5:] == ["is", "removed", "from", "your", "deck"] and tokens[0][0] == "variable":
        return 2, dict(common, op="REMOVE_CARD", source="deck", destination="removed", amount=1,
                       content_id=named, selection="rule", reveal="offered")


def event_steps(effect, tokens, offset, content, titles):
    # Custom-card rider text describes the future created card. The rider is
    # carried by the card, not executed on the player when this option is chosen.
    if content.startswith("TINKER_TIME.pages.CHOOSE_RIDER."):
        return
    start, after_fight = 0, False
    for end in range(len(tokens) + 1):
        if end < len(tokens) and tokens[end] not in (("word", "."), ("word", ",")):
            continue
        while start < end and tokens[start] in (("word", "then"), ("word", "and")):
            start += 1
        if start < end:
            step = _event_step(tokens[start:end], after_fight, titles)
            if step:
                anchor, fields = step
                node = offset + start + anchor
                if content.startswith("COLORFUL_PHILOSOPHERS.pages.INITIAL.options.") and fields["op"] == "OBTAIN_CARD":
                    # This event opens a series of ordinary card rewards.
                    fields.update(op="OBTAIN_REWARD", selection="player", reveal="after_choice")
                effect.nodes[node].extend(fields_of(fields))
                if fields["op"] == "TRADE_RELIC":
                    role = "trade_cost"
                    for i in range(start, end):
                        if tokens[i] == ("word", "for"):
                            role = "trade_benefit"
                        elif tokens[i][0] == "variable":
                            effect.edges.append((node, offset + i, role))
                after_fight |= fields["op"] == "ENTER_COMBAT"
        start = end + 1


def deck_entry_previews(entities, relations, bank):
    """Preview the public on-entry hooks of owned relics on card takes and purchases.

    These are the rule's nominal amounts. The engine applies caps, and publishes
    the resulting HP, gold and counters after the player commits.
    """
    owned = {e.get("content_id"): e for e in entities if e.get("entity_type") == "relic"
             and e.get("owner_ref") == "player" and e.get("known") is not False}
    bind = {"RELIC.BING_BONG", "RELIC.LUCKY_FYSH", "RELIC.DARKSTONE_PERIAPT", "RELIC.BOOK_OF_FIVE_RINGS"}
    if not owned.keys() & bind:
        return bank
    by_ref = {e["ref"]: e for e in entities if e.get("ref")}
    offered = {r["source"]: by_ref[r["target"]] for r in relations if r["role"] == "offers"
               and r["target"] in by_ref and by_ref[r["target"]].get("entity_type") == "card"}
    def stat(relic, name):
        value = (relic.get("stats") or {}).get(name)
        if (relic.get("known_masks") or {}).get("stats") is False:
            return None
        return value if type(value) in (int, float) else None

    result = []
    for action in bank:
        previews = []
        if action.get("verb") in ("TAKE_CARD_REWARD", "BUY_ITEM"):
            refs = action.get("source_refs", ())
            card = by_ref.get(refs[0]) if len(refs) == 1 else None
            if card and card.get("entity_type") == "shop_item":
                card = offered.get(refs[0])
            if card and card.get("entity_type") == "card" and card.get("known") is not False:
                added = 2 if "RELIC.BING_BONG" in owned else 1
                for content in sorted(owned.keys() & bind):
                    relic = owned[content]
                    repeats = added
                    if content == "RELIC.BING_BONG":
                        op, amount, repeats = "COPY_CARD", 1, 1
                    elif content == "RELIC.LUCKY_FYSH":
                        op, amount = "GAIN_GOLD", stat(relic, "Gold")
                    elif content == "RELIC.DARKSTONE_PERIAPT":
                        if card.get("card_type") != "Curse":
                            continue
                        op, amount = "GAIN_MAX_HP", stat(relic, "MaxHp")
                    else:
                        counter, threshold = relic.get("counter"), stat(relic, "Cards")
                        if type(counter) is not int or not threshold or threshold <= 0:
                            continue
                        repeats = (counter % int(threshold) + added) // int(threshold)
                        if not repeats:
                            continue
                        op, amount = "HEAL_HP", stat(relic, "Heal")
                    previews.append(dict(content_id=content, operation=op, timing="on_deck_entry",
                                         amount=amount, count=repeats, target_refs=[card["ref"]]))
        result.append(dict(action, public_previews=[*action.get("public_previews", ()), *previews]) if previews else action)
    return result
