"""The frozen name tables of a checkpoint (`Table`, `Vocabulary`): field symbols,
field names and relation roles, registered from the engine's catalog and the
representation's own enumerations (`names_from_frames`)."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

from main.env.protocol import fingerprint
from main.encoding import mechanisms, operations
from main.encoding.fields import fields_of
from main.encoding.frames import BINDING_ROLES, CONTAINERS, ENTITY_FIELDS
from main.encoding.representation import observation


@lru_cache(maxsize=1)
def native_catalog_symbols():
    catalog = json.loads(Path(__file__).with_name("native_catalog_symbols.json").read_text())
    if catalog["version"] != 1:
        raise ValueError("Unsupported native vocabulary catalog")
    return frozenset(catalog["symbols"])


class Table:
    """Indices for a frozen set of names; row 0 is padding.

    Registered names receive exact, collision-free rows. A name which was not
    registered when the table was frozen hashes into the spare rows, so it
    stays distinguishable from the registered ones and is recorded in
    ``unregistered`` instead of silently sharing a row with one of them.
    """

    def __init__(self, names, capacity, *, ordered=False):
        self.names = tuple(names) if ordered else tuple(sorted(set(names)))
        if len(set(self.names)) != len(self.names):
            raise ValueError("Duplicate frozen name")
        self.capacity = capacity
        self.spare = capacity - 1 - len(self.names)
        if self.spare < 1:
            raise ValueError(
                "Name table exceeds configured capacity; increase capacity explicitly"
            )
        self.lookup = {name: i + 1 for i, name in enumerate(self.names)}
        self.unregistered = {}

    def encode(self, name):
        index = self.lookup.get(name)
        if index is None:
            index = self.unregistered.get(name)
            if index is None:
                digest = hashlib.blake2s(name.encode(), digest_size=4).digest()
                index = 1 + len(self.names) + int.from_bytes(digest, "big") % self.spare
                self.unregistered[name] = index
        return index


REFERENCE_ROLES = ("source", "target", "option", "owner")


# Roles of the relations the engine publishes between entities.
ENGINE_RELATIONS = ("map_edge", "offers", "known_draw_before", "matches_card_family")


MAP_RELATIONS = (
    "self",
    "forward_direct",
    "reverse_direct",
    "forward_indirect",
    "reverse_indirect",
    "free_direct",
    "free_reverse",
    "unreachable",
)


PROGRAM_RELATIONS = (
    "program_child",
    "program_parent",
    "binds_variable",
    "variable_from",
    "same_variable",
)


def merges_cards(config):
    """Whether a network of this `ModelConfig` reads frames with the cards that read
    alike merged: structure version 4 does (ADR 0006)."""
    return config.architecture_version >= 4


class Vocabulary:
    """Frozen, checkpointed tables: field symbols, field names and relation roles."""

    def __init__(
        self,
        symbols=None,
        capacity=16384,
        *,
        fields=(),
        relations=(),
        field_capacity=512,
        relation_capacity=128,
        ordered=False,
        merge_cards=True,
        monster_behavior=True,
        complex_threshold=32,
        complex_summaries=4,
        shared_effects=operations.VERSION,
        combat_piles_only=True,
        single_stack=False,
    ):
        self.single_stack = single_stack
        self.complex_threshold = complex_threshold
        self.complex_summaries = complex_summaries
        if shared_effects not in (0, 1, 2, operations.VERSION):
            raise ValueError(f"Unknown shared effects version: {shared_effects}")
        # A boolean in an older manifest denotes reader 0 or 1.
        self.shared_effects = int(shared_effects)
        self.combat_piles_only = combat_piles_only
        if not monster_behavior:
            raise ValueError("Version 6 always includes monster behavior")
        self.symbols = (
            tuple(symbols)
            if ordered
            else tuple(
                ["<pad>", "<unknown>"]
                + sorted(set(symbols or []) - {"<pad>", "<unknown>"})
            )
        )
        if self.symbols[:2] != ("<pad>", "<unknown>") or len(set(self.symbols)) != len(
            self.symbols
        ):
            raise ValueError("Invalid frozen symbol table")
        if len(self.symbols) > capacity:
            raise ValueError(
                "Vocabulary exceeds configured capacity; increase capacity explicitly"
            )
        self.capacity = capacity
        self.lookup = {s: i for i, s in enumerate(self.symbols)}
        self.fields = Table(fields, field_capacity, ordered=ordered)
        self.relations = Table(relations, relation_capacity, ordered=ordered)
        self._reported = set()
        self._unknown_symbols = set()
        # Frames are read with the cards that read alike merged (structure version 4,
        # `observation`); a vocabulary that reads them so is told apart by its digest.
        self.merge_cards = merge_cards
        self.monster_behavior = monster_behavior
        from main.encoding import behavior

        self._digest = fingerprint(
            [
                self.symbols,
                self.fields.names,
                field_capacity,
                self.relations.names,
                relation_capacity,
                complex_threshold,
                complex_summaries,
            ]
            + (["merge_cards"] if merge_cards else [])
            + (["monster_behavior", behavior.digest()] if monster_behavior else [])
            + ([f"shared-effects-v{self.shared_effects}"] if shared_effects else [])
            + ([mechanisms.digest()] if self.shared_effects >= 3 else [])
            + (["combat_piles_only"] if combat_piles_only else [])
            + (["single_stack_v7", behavior.forecast_digest()] if single_stack else [])
        )

    @property
    def reading(self):
        return dict(
            merge_cards=self.merge_cards,
            monster_behavior=self.monster_behavior,
            complex_threshold=self.complex_threshold,
            complex_summaries=self.complex_summaries,
            shared_effects=self.shared_effects,
            combat_piles_only=self.combat_piles_only,
            single_stack=self.single_stack,
        )

    @classmethod
    def from_frames(cls, frames, config):
        symbols, fields, relations = names_from_frames(
            frames, alpha_rules=config.asymmetric_value,
            merge_cards=merges_cards(config),
            monster_behavior=config.monster_behavior,
            single_stack=config.architecture_version >= 7,
            complex_threshold=config.complex_threshold,
            complex_summaries=config.complex_summaries,
        )
        return cls(
            symbols,
            config.vocabulary_size,
            fields=fields,
            relations=relations,
            field_capacity=config.field_size,
            relation_capacity=config.relation_size,
            merge_cards=merges_cards(config),
            monster_behavior=config.monster_behavior,
            single_stack=config.architecture_version >= 7,
            complex_threshold=config.complex_threshold,
            complex_summaries=config.complex_summaries,
        )

    @classmethod
    def from_state(cls, state, config, *, allow_catalog_mismatch=False):
        if (not allow_catalog_mismatch and state.get("shared_effects", 0) >= 3
                and state.get("mechanism_catalog_sha256") != mechanisms.digest()):
            raise ValueError("Checkpoint reviewed mechanism catalog changed")
        return cls(
            state["symbols"],
            config.vocabulary_size,
            fields=state["fields"],
            relations=state["relations"],
            field_capacity=config.field_size,
            relation_capacity=config.relation_size,
            ordered=True,
            shared_effects=state.get("shared_effects", False),
            combat_piles_only=state.get("combat_piles_only", False),
            merge_cards=merges_cards(config),
            monster_behavior=config.monster_behavior,
            single_stack=config.architecture_version >= 7,
            complex_threshold=config.complex_threshold,
            complex_summaries=config.complex_summaries,
        )

    def expanded(self, *, native=True, shared_effects=operations.VERSION, combat_piles_only=True, alpha_rules=False):
        """Add current public schema symbols in spare rows, preserving every old ID."""
        reading = dict(self.reading, shared_effects=shared_effects, combat_piles_only=combat_piles_only)
        required, schema_fields, schema_relations = names_from_frames((), native=native, alpha_rules=alpha_rules, **reading)
        fields = list(self.fields.names)
        relations = list(self.relations.names)
        if shared_effects:
            required_fields = operations.FIELDS | ({"quantity_timing"} if shared_effects >= 2 else set())
            if shared_effects >= 3:
                required_fields |= mechanisms.FIELDS
            fields.extend(sorted(required_fields - self.fields.lookup.keys()))
            relations.extend(sorted(set(operations.RELATIONS) - self.relations.lookup.keys()))
        if self.single_stack:
            fields.extend(sorted(schema_fields - set(fields)))
            relations.extend(sorted(schema_relations - set(relations)))
        return Vocabulary(
            list(self.symbols) + sorted(required - self.lookup.keys()),
            self.capacity,
            fields=fields,
            relations=relations,
            field_capacity=self.fields.capacity,
            relation_capacity=self.relations.capacity,
            ordered=True,
            **reading,
        )

    def state(self):
        return {
            "symbols": list(self.symbols),
            "fields": list(self.fields.names),
            "relations": list(self.relations.names),
            "shared_effects": self.shared_effects,
            "combat_piles_only": self.combat_piles_only,
            **({"mechanism_catalog_sha256": mechanisms.digest()} if self.shared_effects >= 3 else {}),
        }

    def encode(self, symbol):
        result = self.lookup.get(symbol)
        if result is None:
            self._unknown_symbols.add("symbol:" + symbol)
            return 1
        return result

    def unregistered(self):
        """Missing symbols (prefixed symbol:), field names and relation roles."""
        return sorted(
            self._reported
            | self._unknown_symbols
            | self.fields.unregistered.keys()
            | self.relations.unregistered.keys()
        )

    def report(self, names):
        """Record unregistered names met in another process."""
        self._reported.update(names)

    @property
    def digest(self):
        return self._digest


def names_from_frames(
    frames,
    *,
    merge_cards=True,
    monster_behavior=True,
    complex_threshold=32,
    complex_summaries=4,
    native=True,
    alpha_rules=False,
    shared_effects=operations.VERSION,
    combat_piles_only=True,
    single_stack=False,
):
    """Field symbols, field names and relation roles to freeze into a vocabulary."""
    # Schema categories are public constants. Initializing from only a Neow
    # snapshot must not collapse combat/map/shop phases to the same unknown ID.
    categories = {
        "relic_status": "Normal Active Disabled",
        "hp_display": "Normal InfiniteWithNumbers InfiniteWithoutNumbers",
        "phase": "combat map event rest_site shop treasure rewards card_reward card_select bundle_select crystal_sphere",
        "entity_type": "global action player card pile_summary enemy summon intent previous_intent history_probability history_rule known_draw_position orb_slots orb power relic potion map_node displayed_variable event event_option rest_option shop_item reward reward_alternative bundle event_state tool board_cell event_context",
        "zone": "deck hand draw_pile discard_pile exhaust_pile play selection reward treasure shop",
        "operation": "unknown transform exhaust remove enchant discard upgrade copy obtain",
        "source": "unknown hand deck draw_pile discard_pile exhaust_pile",
        "destination": "unknown hand deck draw_pile discard_pile exhaust_pile removed",
        "mode": "buffered sequential Small Big",
        "episode_mode": "run practice",
        "effect_coverage": "opaque partial complete unknown",
        "character": "IRONCLAD SILENT DEFECT REGENT NECROBINDER FOOL Ironclad Silent Defect Regent Necrobinder Fool",
        "card_family": "None Strike Defend",
        "melodies": "None Wah Cho Ki",
        "card_type": "None Attack Skill Power Status Curse Quest",
        "rarity": "None Basic Common Uncommon Rare Ancient Special Token Event Status Curse Quest",
        "target_type": "None Self AnyEnemy AllEnemies RandomEnemy AnyPlayer AnyAlly AllAllies TargetedNoCreature Osty",
        "intent": "Attack Buff Debuff DebuffStrong Defend Escape Heal Hidden Sleep StatusCard CardDebuff DeathBlow Stun Summon Unknown",
        "content_id": "Small Big CrystalSphereGold CrystalSphereRelic CrystalSpherePotion CrystalSphereCurse CrystalSphereCardReward empty CRYSTAL_SPHERE potion_drop question_room question_previous_shop",
        "rider_effect": "None Violence Sapping Choking Energized Wisdom Chaos Expertise Curious Improvement",
        "op": "OPAQUE_RULE REVEAL",
        "shape": "cell square",
    }
    categories["entity_type"] += " rule_channel entity_component"
    categories["rule_kind"] = "effect text map monster"
    categories["component_kind"] = " ".join(sorted(CONTAINERS))
    from main.env.public_history import PROBABILITY_SCOPES

    categories["scope"] = " ".join((*PROBABILITY_SCOPES, "history_course_this_turn", "history_course_last_player_turn"))
    symbols = {
        f"{name}={value}"
        for name, values in categories.items()
        for value in values.split()
    }
    for name in [
        "known",
        "applicable",
        "x_cost",
        "upgraded",
        "exhausted",
        "used",
        "current",
        "visited",
        "selectable",
        "complete",
        "revealed",
        "order_known",
        "enabled",
        "sold_out",
        "can_finish",
        "can_skip",
        "can_cancel",
        "order_matters",
        "repetition_allowed",
        "selected",
    ]:
        symbols.update({f"{name}=True", f"{name}=False"})
    # Selection progress on the global token and selected entities.
    for name in [
        "selected_order",
        "min_total",
        "max_total",
        "selected_count",
        "remaining_required",
    ]:
        symbols.add(f"{name}=<number>")
    from main.encoding import rules

    symbols |= rules.symbols()
    if alpha_rules:
        symbols |= rules.symbols(True)
        symbols.add("operation=move")
    if native:
        symbols.update(native_catalog_symbols())
    # The alternatives of a card reward have no model of their own; the reward
    # screen's text table names them.
    symbols.update("content_id=" + name for name in rules.reward_alternatives())
    from main.encoding.entities import DERIVED

    categories_extra = {
        "entity_type": "rule_channel entity_component",
        "rule_kind": "monster map effect text",
    }
    for name, values in categories_extra.items():
        symbols.update(f"{name}={v}" for v in values.split())
    symbols.update(f"{name}=<number>" for name in DERIVED)
    entity_fields = ENTITY_FIELDS if alpha_rules else ENTITY_FIELDS - {"enchantment_block", "resolving_post_play", "remaining_auto_plays"}
    fields = (
        set(DERIVED)
        | {"rule_kind", "component_kind"}
        | entity_fields
        | CONTAINERS
        | {"empty", "selected", "selected_order"}
    )
    if merge_cards:
        # The cards a merged token stands for (structure version 4); registered only
        # where frames are read so, leaving every other table as it was.
        fields.add("copies")
        symbols.add("copies=<number>")
    from main.encoding.entities import DERIVED

    fields.update(DERIVED | {"rule_kind", "component_kind"})
    for name in DERIVED:
        symbols.add(name + "=<number>")
    from main.encoding.turn_preview import FIELDS as TURN_FIELDS
    # Preserve legacy table construction. New direct-effect features belong to the A10 student.
    fields.update(name for name in TURN_FIELDS if single_stack or name not in {"block_gained", "hp_healed", "cards_generated"})
    if single_stack:
        flags = {"target_killed", "pending_discard"}
        symbols.update(f"{name}=<number>" for name in TURN_FIELDS if name not in flags)
        symbols.update(f"{name}={value}" for name in flags for value in (True, False))
    fields.update(rules.TEXT_FIELDS)
    if native:
        fields.update(("verb", "keywords"))
    if monster_behavior:
        from main.encoding import behavior

        symbols.update(behavior.symbols())

    # Every public field may be a number or a flag, whichever frames were seen.
    for name in entity_fields:
        symbols.update((f"{name}=<number>", f"{name}=True", f"{name}=False"))
    # Values a description displays are exported under the same name in `stats`.
    for name in rules.displayed() | (rules.displayed(True) | {"MaxHpLoss"} if alpha_rules else set()) | {"passive", "evoke"}:
        fields.add("stats." + name)
        symbols.add(f"stats.{name}=<number>")
        # Event/rest options export these as owned displayed_variable entities.
        symbols.add(f"content_id={name}")
    # The reveal program of a Crystal Sphere tool.
    for name in ("shape", "radius", "clip_to_board"):
        fields.add(name)
        symbols.update((f"{name}=<number>", f"{name}=True", f"{name}=False"))
    fields.update("reference." + role for role in REFERENCE_ROLES)
    fields.update("binding." + role for role in BINDING_ROLES)
    relations = {"map_" + role for role in MAP_RELATIONS} | set(PROGRAM_RELATIONS)
    relations.update(rules.TEXT_RELATIONS)
    if shared_effects:
        symbols.update(operations.SYMBOLS)
        fields.update(operations.FIELDS)
        relations.update(operations.RELATIONS)
    if shared_effects >= 2:
        symbols.update(operations.PARAPHRASE_SYMBOLS)
        fields.add("quantity_timing")
    if shared_effects >= 3:
        symbols.update(mechanisms.symbols())
        symbols.update(operations.RESOURCE_SYMBOLS)
        fields.update(mechanisms.FIELDS)
    for role in REFERENCE_ROLES + ENGINE_RELATIONS:
        relations.update((role, "reverse_" + role))
    if monster_behavior:
        relations.update(behavior.RELATIONS)
    if single_stack:
        symbols.update({"entity_type=route_summary", "route_slot=<number>", "in_combat=True", "in_combat=False"})
        # Smith previews live on their card. Freeze the preview field namespace
        # even when the first frame used to construct the vocabulary is not a campfire.
        card_variables = {v for key in rules._tables()["cards"] if key.endswith(".description")
                          for v in rules.variables("CARD." + key[:-12])}
        upgraded_numbers = {"after_upgrade.cost", "after_upgrade.star_cost"} | {
            "after_upgrade.stats." + name for name in card_variables}
        fields.update(upgraded_numbers | {"after_upgrade.card_type", "after_upgrade.keywords", "after_upgrade.melodies", "after_upgrade.card_family", "trigger"})
        symbols.update(name + "=<number>" for name in upgraded_numbers)
        symbols.update("after_upgrade." + name for name in tuple(symbols) if name.startswith(("keywords=", "card_type=", "melodies=", "card_family=")))
        relations.update({"route_summary", "reverse_route_summary", "uses_power_rule", "reverse_uses_power_rule"})
        for scope in PROBABILITY_SCOPES:
            name = ("question_room" if ":" in scope else "potion_drop") + "." + scope
            fields.add(name)
            symbols.add(name + "=<number>")
        symbols.add("entity_type=pending_enchantment")
        fields.add("question_previous_shop")
        symbols.update(("operation=COPY_CARD", "operation=GAIN_GOLD", "operation=GAIN_MAX_HP",
                        "operation=HEAL_HP", "timing=on_deck_entry"))
        symbols.update(("op=TRADE_RELIC", "op=ENTER_COMBAT", "selection=all", "timing=after_victory",
                        "timing=after_combats", "source=reward", "quantity=previous_result",
                        "offered_count=<number>", "hp=<number>"))
        symbols.update(f"op={verb}_{kind}" for verb in ("OBTAIN", "LOSE") for kind in ("POTION", "RELIC", "CARD", "REWARD"))
        fields.update(("timing", "offered_count", "turn_limit"))
        symbols.add("turn_limit=<number>")
        fields.add("remaining_count")
        symbols.update(("remaining_count=<number>", "trigger=elite_victory", "trigger=combat_end",
                        "op=REPLACE_RELIC", "reveal=after_trigger"))
        relations.update(("trade_cost", "trade_benefit"))
        symbols.update(("marker_source=CARD.SPOILS_MAP", "marker_source=RELIC.FUR_COAT"))
        symbols.update(("question_previous_shop=True", "question_previous_shop=False"))
        symbols.update("op=" + op for op in operations.EVENT_VERBS.values())
        symbols.update(("selection=player", "selection=random", "selection=rule", "role=cost", "role=benefit",
                        "reveal=offered", "reveal=after_choice", "quantity=all", "quantity=count",
                        "scope=before_block", "hit_scope=guaranteed", "hit_scope=if_hit", "facing=Left", "facing=Right",
                        "growth_scope=combat", "growth_scope=run", "growth_scope=unknown"))
        symbols.update(("enchantment_status=Normal", "enchantment_status=Disabled",
                        "scope=energy", "scope=stars", "mode=Absolute", "mode=Relative",
                        "valid_until=EndOfCombat", "valid_until=EndOfTurn", "valid_until=WhenPlayed",
                        "valid_until=EndOfTurn, WhenPlayed"))
        fields.update(("selection", "role", "reveal", "amount_source"))
        symbols.add("amount_source=stacks")
        symbols.update({"entity_type=intent_summary", "entity_type=power_rule", "horizon=<number>", "move_probability=<number>"})
        fields.update({"reference.route_summary", "route_slot", "in_combat", "horizon", "move_probability", "attempt", "min_position",
                       "max_position", "draw_order"})
        for entry in behavior.catalog().values():
            for state in entry["states"]:
                symbols.update("attempt=" + word for word in behavior._tokens(state["id"]))
    for frame in frames:
        obs = observation(
            frame,
            merge_cards=merge_cards,
            monster_behavior=monster_behavior,
            complex_threshold=complex_threshold,
            complex_summaries=complex_summaries,
            shared_effects=shared_effects,
            combat_piles_only=combat_piles_only,
            single_stack=single_stack,
        )
        rows = (
            obs.tokens
            + [n for e in obs.effects for n in e.nodes]
            + [fields_of(obs.context)]
        )
        for row in rows:
            symbols.update(f.symbol for f in row)
            fields.update(f.name for f in row)
        relations.update(role for _, _, role in obs.edges)
        for effect in obs.effects:
            relations.update(role for _, _, role in effect.edges)
            fields.update("binding." + role for _, _, role in effect.bindings)
    # A card names its enchantment or affliction, and a boss node of the map its
    # encounter, by the content id of that model.
    for symbol in list(symbols):
        for kind in ("enchantment", "affliction", "encounter"):
            if symbol.startswith(f"content_id={kind.upper()}."):
                symbols.add(kind + symbol[len("content_id") :])
        # An option names a card, relic, potion or enchantment it gives, takes or applies.
        if symbol.startswith(
            (
                "content_id=CARD.",
                "content_id=RELIC.",
                "content_id=POTION.",
                "content_id=ENCHANTMENT.",
            )
        ):
            symbols.add("names" + symbol[len("content_id") :])
    return symbols, fields, relations
