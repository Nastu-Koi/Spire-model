"""The public fields of a decision frame: the whitelists of entity fields, stats,
references and program fields, and the cleaning that lets only them through to the
model (`clean_frame`, `clean_public`, `clean_entity`)."""

from copy import deepcopy


ENTITY_FIELDS = {
    "entity_type",
    "content_id",
    "zone",
    "character",
    "phase",
    "act",
    "floor",
    "hp",
    "max_hp",
    "block",
    "gold",
    "energy",
    "max_energy",
    "stars",
    "turn",
    "round",
    "lost_hp_this_turn",
    "cost",
    "base_cost",
    "star_cost",
    "base_star_cost",
    "x_cost",
    "upgraded",
    "upgrade_level",
    "card_type",
    "rarity",
    "enchantment",
    "affliction",
    "stacks",
    "count",
    "capacity",
    "slot",
    "position",
    "min_position",
    "max_position",
    "draw_order",
    "unlimited_travel", "marker_source", "heal", "intent_history", "history_from_start", "intent_origin_slot", "stun_sources", "replaced_intent", "page_key", "travel_cost", "hit_scope", "facing", "growth_scope", "enchantment_status", "replay_count", "remaining_replays", "reduce_only",
    "known",
    "applicable",
    "exhausted",
    "used",
    "remaining",
    "charges",
    "target_type",
    "intent",
    "damage",
    "hits",
    "total_damage",
    "current",
    "visited",
    "selectable",
    "complete",
    "revealed",
    "operation",
    "destination",
    "scope",
    "effect_coverage",
    "quantity",
    "max_slots",
    "order_known",
    "valid_until",
    "event_type",
    "stage",
    "mode",
    "min_total",
    "max_total",
    "selected_count",
    "remaining_required",
    "remaining_steps",
    "can_finish",
    "can_skip",
    "can_cancel",
    "order_matters",
    "repetition_allowed",
}


ENTITY_FIELDS.update(
    [
        "x",
        "y",
        "col",
        "row",
        "price",
        "sold_out",
        "rarity",
        "enchantment_amount",
        "affliction_amount",
        "visibility",
        "remaining_uses",
        "step_index",
        "elapsed_turns",
        "trigger_period",
        "remaining_turns",
        "incoming_damage",
        "nominal_block_margin",
        "energy_margin",
        "gold_margin",
        "stars_margin",
    ]
)


ENTITY_FIELDS.update(
    ["enabled", "base_star_cost", "current_star_cost", "source", "amount"]
)


ENTITY_FIELDS.update(["rider_effect", "retain", "stars_x", "exhaust_on_next_play"])


ENTITY_FIELDS.update(["counter", "free_travel", "ascension", "encounter", "hp_display", "quest_marker"])
MISSING_PLAY_TYPES = ("needs_attack", "needs_skill", "needs_power")
ENTITY_FIELDS.update(MISSING_PLAY_TYPES)

COMBAT_COUNTERS = (
    "cards_played_this_turn", "attacks_played_this_turn", "skills_played_this_turn",
    "powers_played_this_turn", "cards_finished_this_turn", "cards_drawn_this_turn",
    "cards_discarded_this_turn", "cards_exhausted_this_turn", "energy_spent_this_turn",
    "orbs_channeled_this_combat",
    "melody_wah_this_turn", "melody_cho_this_turn", "melody_ki_this_turn",
    "available_arrows", "arrow_capacity",
    "play_series_this_turn", "attacks_finished_this_turn", "skills_finished_this_turn",
    "shivs_finished_this_turn", "manual_plays_finished_this_turn", "extra_draws_this_turn",
    "stars_gained_this_turn", "osty_attacks_this_turn", "doom_applications_this_turn",
    "cards_finished_this_combat", "ethereal_cards_finished_this_combat",
    "status_cards_drawn_this_turn", "cards_bound_this_turn", "card_block_gains_this_turn",
    "lightning_channeled_this_combat", "cards_generated_this_combat", "cards_drawn_this_combat",
    "cards_exhausted_this_combat", "hp_loss_events_this_combat", "unblocked_hits_last_player_turn",
)
PUBLIC_COMBAT_COUNTERS = (*COMBAT_COUNTERS, "unblocked_hits_this_turn", "player_turn_number")
ENTITY_FIELDS.update(PUBLIC_COMBAT_COUNTERS)
CARD_PLAY_COUNTERS = ("instance_plays_this_turn", "instance_plays_last_player_turn")
TARGET_HIT_COUNTERS = ("hits_from_player_this_turn", "hits_from_allies_this_turn")
RELIC_FLASH_COUNTERS = ("flashes_this_combat", "flashes_this_round")
ENTITY_FIELDS.update((*CARD_PLAY_COUNTERS, *TARGET_HIT_COUNTERS, *RELIC_FLASH_COUNTERS, "counter_visible", "relic_status"))


ENTITY_FIELDS.add("probability")


# The content a displayed variable shows by name (an option's card, relic, potion, enchantment).
ENTITY_FIELDS.update(("names", "melodies", "card_family", "displayed_block", "turn_end_in_hand"))
ENTITY_FIELDS.update(("enchantment_block", "resolving_post_play", "remaining_auto_plays"))


CONTAINERS = {
    "stats",
    "keywords",
    "modifiers",
    "powers",
    "intents",
    "public_previews",
    "public_costs",
    "known_masks",
    "applicable_masks",
    "after_upgrade",
    "saved_card",
    "fields",
    "properties",
    "numeric",
}


STAT_FIELDS = {
    "damage",
    "block",
    "draw",
    "cards",
    "energy",
    "stars",
    "hp",
    "maxhp",
    "heal",
    "strength",
    "dexterity",
    "vulnerable",
    "weak",
    "frail",
    "poison",
    "exhaust",
    "discard",
    "summon",
    "repeat",
    "times",
    "amount",
    "count",
    "turns",
    "cost",
    "max_select",
    "min_select",
}


STAT_FIELDS.update({"passive", "evoke"})


# Native card DynamicVars use these public display names, rather than the
# shorter aliases above. Preserve health costs and status magnitudes too.
STAT_FIELDS.update(
    {
        "hploss",
        "strengthpower",
        "dexteritypower",
        "weakpower",
        "vulnerablepower",
        "calculationbase",
    }
)


# Mad Science declares all of these public parameters on every variant. The
# separate rider_effect and card_type identify which ones the card uses.
STAT_FIELDS.update(
    [
        "sappingweak",
        "sappingvulnerable",
        "violencehits",
        "chokingdamage",
        "energizedenergy",
        "wisdomcards",
        "expertisestrength",
        "expertisedexterity",
        "curiousreduction",
    ]
)


REFERENCE_FIELDS = {
    "ref",
    "source_ref",
    "owner_ref",
    "source_refs",
    "target_refs",
    "option_refs",
    "selected_refs",
}


ACTION_FIELDS = (
    ENTITY_FIELDS
    | CONTAINERS
    | REFERENCE_FIELDS
    | {"verb", "decoder_slot_ref", "candidate_ref", "semantic_program", "program"}
)


PROGRAM_FIELDS = {
    "kind",
    "op",
    "args",
    "bindings",
    "role",
    "timing",
    "reason",
    "children",
    "steps",
    "body",
    "condition",
    "then",
    "else",
    "cases",
    "repeat",
    "probability",
    "count",
    "amount",
    "value",
    "known",
    "applicable",
    "unit",
    "content_id",
    "object_kind",
    "field",
    "read_at",
    "domain",
    "distribution",
    "alternatives",
    "weights",
    "min",
    "max",
    "ordered",
    "order_matters",
    "replacement",
    "options",
    "choice",
    "trigger",
    "duration",
    "left",
    "right",
    "operand",
    "recipient",
    "subject",
    "actor",
    "source",
    "target",
    "destination",
    "cost",
    "consequence",
    "selector",
    "scope",
    "name",
    "entity",
    "ref",
    "program",
    "on_use_program",
    "definition_id",
}


PROGRAM_FIELDS.update(
    [
        "acquisition_method",
        "bind",
        "board",
        "bound_roles",
        "cancelable",
        "cause",
        "center",
        "clip_to_board",
        "collection",
        "completion",
        "completion_rules",
        "context",
        "context_ref",
        "continuation",
        "controller",
        "coverage",
        "damage_flags",
        "decision_kind",
        "definition_ref",
        "delta",
        "enchantment",
        "evaluate_at",
        "event",
        "filters",
        "generator",
        "groups",
        "identity",
        "insufficient_rule",
        "iteration",
        "limit",
        "mode",
        "operation",
        "owner",
        "per_event",
        "predicate",
        "prospective_effect",
        "public_generator_rule",
        "public_preview",
        "public_rule",
        "radius",
        "rarity",
        "requested_count",
        "resource",
        "result_identity",
        "reveal_at",
        "reveal_semantics_ref",
        "selected_member",
        "selected_refs",
        "selection_effect_ref",
        "shape",
        "stacks",
        "target_type",
        "times",
        "usage",
        "uses_cost",
        "refs",
    ]
)


BINDING_ROLES = {
    "actor",
    "recipient",
    "subject",
    "source",
    "target",
    "owner",
    "destination",
    "option",
    "payer",
    "beneficiary",
    "card",
    "potion",
    "relic",
    "enemy",
    "player",
    "self",
    "other",
}


def _program(value):
    if isinstance(value, list):
        return [_program(x) for x in value]
    if not isinstance(value, dict):
        return value
    result = {
        k: _program(v)
        for k, v in value.items()
        if k in PROGRAM_FIELDS or k in BINDING_ROLES
    }
    if result.get("known") is False:
        result = {
            k: v
            for k, v in result.items()
            if k in {"kind", "known", "applicable", "unit"}
        }
    return result


def mask_hidden_health(entity):
    # Older captures saved the giant's transition sentinel before hp_display existed.
    if (entity.get("content_id") == "MONSTER.WATERFALL_GIANT"
            and not entity.get("hp_display") and entity.get("max_hp") == 999999999):
        entity["hp_display"] = "InfiniteWithoutNumbers"
    if entity.get("hp_display") == "InfiniteWithoutNumbers":
        entity["hp"] = entity["max_hp"] = None


def clean_entity(value, *, action=False, alpha=False):
    from main.encoding import rules

    allowed = (
        ACTION_FIELDS
        if action
        else ENTITY_FIELDS
        | CONTAINERS
        | REFERENCE_FIELDS
        | {"semantic_program", "program", "cards"}
    )
    result = {}
    for key, item in value.items():
        if key not in allowed:
            continue
        if key in {"semantic_program", "program"}:
            result[key] = _program(item)
        elif key == "cards":
            result[key] = [clean_entity(x, alpha=alpha) for x in item]
        elif key == "stats":
            # A value the content's own description displays is public with it.
            displayed = rules.variables(value.get("content_id"), alpha)
            if alpha and value.get("content_id") == "RELIC.BEATING_REMNANT":
                displayed = displayed | {"MaxHpLoss"}
            stats = {
                k: _public_value(v)
                for k, v in item.items()
                if k.lower().replace("_", "") in STAT_FIELDS or k in displayed
            }
            if stats:
                result[key] = stats
        elif key == "after_upgrade" and isinstance(item, dict):
            preview = clean_entity({"content_id": value.get("content_id"), **item}, alpha=alpha)
            if "content_id" not in item:
                preview.pop("content_id")
            result[key] = preview
        elif key in CONTAINERS and isinstance(item, dict):
            result[key] = {
                k: _public_value(v)
                for k, v in item.items()
                if k in ENTITY_FIELDS or k.lower() in STAT_FIELDS or k in BINDING_ROLES
                or (key in {"known_masks", "applicable_masks"} and k == "stats")
            }
        elif key in CONTAINERS and isinstance(item, list):
            result[key] = [clean_entity(x) if isinstance(x, dict) else x for x in item]
        else:
            result[key] = _public_value(item)
    if result.get("entity_type") in ("enemy", "summon"):
        mask_hidden_health(result)
    if result.get("zone") in {"draw_pile", "discard_pile", "exhaust_pile"}:
        # Publicly revealed order has a separate relation, never a raw array index.
        for key in ("position", "slot", "row", "col"):
            result.pop(key, None)
    if result.get("revealed") is False or result.get("known") is False:
        public_shape = {
            "ref",
            "entity_type",
            "zone",
            "x",
            "y",
            "row",
            "col",
            "position",
            "count",
            "capacity",
            "known",
            "applicable",
            "revealed",
        }
        if result.get("entity_type") == "previous_intent":
            public_shape.update(("owner_ref", "intent_origin_slot", "stun_sources", "replaced_intent", "intent_history", "history_from_start"))
        result = {k: v for k, v in result.items() if k in public_shape}
    return result


def _public_value(item):
    if isinstance(item, dict):
        # Numeric fields may carry known/applicable masks alongside their value.
        return {
            k: _public_value(v)
            for k, v in item.items()
            if k in ENTITY_FIELDS | {"value", "unit"}
        }
    if isinstance(item, list):
        return [_public_value(x) for x in item]
    return item


def clean_public(public, *, alpha=False):
    result = {
        "phase": public.get("phase", "unknown"),
        "entities": [clean_entity(x, alpha=alpha) for x in public.get("entities", [])],
        "memory": [clean_entity(x, alpha=alpha) for x in public.get("memory", [])],
        "relations": [
            {k: v for k, v in x.items() if k in {"source", "target", "role"}}
            for x in public.get("relations", [])
        ],
    }
    for key in ("selection_context", "event_context"):
        if public.get(key):
            result[key] = clean_entity(public[key], alpha=alpha)
    if public.get("decoder_bank") is not None:
        result["decoder_bank"] = [
            clean_entity(x, action=True, alpha=alpha) for x in public["decoder_bank"]
        ]
    return result


def clean_frame(frame):
    """Retain replay/routing metadata, but only whitelisted model input fields."""
    # The public state and the candidates, most of a frame, are built anew below: only
    # the rest is copied, in the frame's order.
    result = {key: value if key in ("public", "legal") else deepcopy(value) for key, value in frame.items()}
    from main.encoding.behavior import ALPHA_GAMES, V113_GAME
    game = frame.get("contract", {}).get("game_assembly_sha256")
    alpha = game if game == V113_GAME else game in ALPHA_GAMES
    result["public"] = clean_public(frame["public"], alpha=alpha)
    # Public candidate semantics are cleaned by the same representation path.
    result["legal"] = {
        "candidates": [
            clean_public({"decoder_bank": [c]}, alpha=alpha)["decoder_bank"][0]
            for c in frame["legal"]["candidates"]
        ]
    }
    return result
