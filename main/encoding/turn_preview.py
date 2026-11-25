"""End the current turn using only the public entities common to Steam and Alpha."""
from collections import defaultdict
from heapq import heappop, heappush
from itertools import permutations
import json
from math import factorial, fsum
from pathlib import Path
from typing import NamedTuple

from main.encoding.entities import number
from main.encoding.behavior import ALPHA_GAME, V113_GAME

ENDING = ("end_hp", "end_hp_loss", "end_block_before_attacks", "end_hp_min", "end_hp_max", "end_hp_mean")
DIRECT = ("remaining_energy", "cards_drawn", "target_killed", "pending_discard", "block_gained", "hp_healed", "cards_generated")
FIELDS = ENDING + DIRECT
_DERIVED = frozenset(FIELDS)
MAX_BRANCHES = 256
# These relics have either already applied their effects or act outside this horizon.
INERT_RELICS = {"BURNING_BLOOD", "RING_OF_THE_SNAKE", "CRACKED_CORE", "STRIKE_DUMMY", "GHOST_SEED",
                "LEAD_PAPERWEIGHT", "ANCHOR", "BAG_OF_PREPARATION", "VAJRA", "DIVINE_RIGHT",
                "BOUND_PHYLACTERY", "WUPPY", "THUMBSCREW", "GOLDEN_PEARL", "SONG_BOW",
                "BLOOD_VIAL", "BOOMING_CONCH", "HORN_CLEAT", "ICE_CREAM", "SILVER_CRUCIBLE", "MINIATURE_CANNON",
                "WINGED_BOOTS", "PEN_NIB", "PETRIFIED_TOAD", "DARKSTONE_PERIAPT", "FERTILIZER"}
_CATALOG = json.loads(Path(__file__).with_name("turn_effects_v114.json").read_text())
RELICS = INERT_RELICS | set(_CATALOG["quiet_relics"]) | {
    "ORICHALCUM", "TUNGSTEN_ROD", "MEAT_ON_THE_BONE", "BLACK_BLOOD",
    "GOLD_PLATED_CABLES", "BONE_FLUTE", "STONE_CALENDAR", "FAKE_ORICHALCUM", "RIPPLE_BASIN", "CLOAK_CLASP",
    "OBSIDIAN_VICE", "SCREAMING_FLAGON", "PARRYING_SHIELD", "CHARONS_ASHES",
    "BEATING_REMNANT", "DEMON_TONGUE", "FIDDLE", "PAELS_EYE",
}
UNKNOWN_VICTORY = set(_CATALOG["victory_callbacks"]) - {"CHOSEN_CHEESE", "BURNING_BLOOD", "BLACK_BLOOD", "MEAT_ON_THE_BONE"}
INERT_POWERS = {"STRENGTH_POWER", "DEXTERITY_POWER", "FRAIL_POWER", "WEAK_POWER", "VULNERABLE_POWER",
                "FASTEN_POWER", "RAVENOUS_POWER", "SHRIEK_POWER", "VIGOR_POWER", "FOCUS_POWER",
                "ENERGY_NEXT_TURN_POWER", "RETAIN_HAND_POWER", "RITUAL_POWER", "AIM_POWER", "STRETCH_POWER", "SHRINK_POWER",
                "PARRY_POWER", "SWORD_SAGE_POWER", "CLARITY_POWER"}
TEMP_FOCUS = {"HOTFIX_POWER": 1, "FOCUSED_STRIKE_POWER": 1, "SYNCHRONIZE_POWER": 1, "HYPERBEAM_FOCUS_DOWN_POWER": -1}
PLAYER_POWERS = INERT_POWERS | TEMP_FOCUS.keys() | {"CONSUMING_SHADOW_POWER", "THUNDER_POWER",
                                                     "NO_DRAW_POWER", "EXTRA_TURN_POWER", "DOOM_POWER",
                                                     "RAGE_POWER", "AFTERIMAGE_POWER", "SIMPLETON_POWER", "STAMPEDE_POWER",
                                                     "CRIMSON_MANTLE_POWER", "INFERNO_POWER", "FEEL_NO_PAIN_POWER",
                                                     "JUGGERNAUT_POWER", "SHADOWMELD_POWER", "UNMOVABLE_POWER",
                                                     "THORNS_POWER", "FLAME_BARRIER_POWER", "REFLECT_POWER", "NECRO_MASTERY_POWER"} | {"PLATING_POWER", "BUFFER_POWER", "INTANGIBLE_POWER", "CONSTRICT_POWER",
                                "HAILSTORM_POWER", "ACCELERANT_POWER", "THE_BOMB_POWER",
                                "DISINTEGRATION_POWER", "DEMISE_POWER", "LETHALITY_POWER", "VIOLENT_CHORD_POWER", "YAH_POWER"}
FOE_POWERS = INERT_POWERS | {"PLATING_POWER", "SLIPPERY_POWER", "THORNS_POWER", "IMPALED_POWER",
                              "ARTIFACT_POWER", "SKITTISH_POWER", "HARDENED_SHELL_POWER", "INTANGIBLE_POWER",
                              "PIERCING_WAIL_POWER", "DOOM_POWER", "OBLIVION_POWER", "SLOW_POWER", "POISON_POWER", "PLOW_POWER", "BURROWED_POWER"}
# Incoming HP effects for these monsters are carried by their displayed attack intents.
DIRECT_ENEMIES = {"SEAPUNK", "TOADPOLE", "CORPSE_SLUG", "TERROR_EEL", "BOWLBUG_NECTAR", "SLUDGE_SPINNER",
                  "FROG_KNIGHT", "DAMP_CULTIST", "INKLET", "FUZZY_WURM_CRAWLER", "SHRINKER_BEETLE",
                  "LEAF_SLIME_S", "LEAF_SLIME_M", "TWIG_SLIME_S", "SLITHERING_STRANGLER",
                  "HAUNTED_SHIP", "CUBEX_CONSTRUCT", "PHANTASMAL_GARDENER", "NIBBIT", "TWIG_SLIME_M", "WRIGGLER",
                  "SNAPPING_JAXFRUIT", "TWO_TAILED_RAT", "SEWER_CLAM", "FLYCONID", "SKULKING_COLONY",
                  "TUNNELER", "CEREMONIAL_BEAST", "BYGONE_EFFIGY"}
# In v0.113.1 these displayed moves affect only their caster, future turns, or
# the player's card effects. None changes another enemy's incoming hit this turn.
GROUP_MOVES = {
    "TWO_TAILED_RAT": frozenset({"Debuff"}),               # Screech applies Frail.
    "CORPSE_SLUG": frozenset({"Debuff"}),                   # Goop applies Frail.
    "TOADPOLE": frozenset({"Buff"}),                       # Spiken grants Thorns.
    "PHANTASMAL_GARDENER": frozenset({"Buff"}),             # Enlarge grants self Strength.
    "WRIGGLER": frozenset({"Buff", "StatusCard"}),          # Self Strength and Infection in discard.
    "SLITHERING_STRANGLER": frozenset({"Debuff"}),          # The new Constrict starts next turn.
    "SNAPPING_JAXFRUIT": frozenset({"Attack", "Buff"}),     # Strength is applied after its attack.
    "SHRINKER_BEETLE": frozenset({"DebuffStrong"}),         # Shrink applies to cards.
    "CALCIFIED_CULTIST": frozenset({"Buff"}),
    "DAMP_CULTIST": frozenset({"Buff"}),                    # Incantation grants self Ritual.
    "MYTE": frozenset({"Attack", "Buff"}),                  # Suck grants self Strength after damage.
    "SPINY_TOAD": frozenset({"Buff"}),                      # Protruding Spikes grants Thorns.
    "SCROLL_OF_BITING": frozenset({"Buff"}),
    "EXOSKELETON": frozenset({"Buff"}),
    "FLAIL_KNIGHT": frozenset({"Buff"}),                    # Each buffs only its own Strength.
    "SPECTRAL_KNIGHT": frozenset({"Debuff"}),               # Hex changes card keywords.
    "MAGI_KNIGHT": frozenset({"Debuff"}),                   # Dampen modifies the player's cards.
    "ROCKET": frozenset({"Buff"}),                         # Charge Up grants self Strength.
    "CRUSHER": frozenset({"Buff"}),                        # Adapt grants self Strength.
    "NIBBIT": frozenset({"Buff"}),
    "BOWLBUG_NECTAR": frozenset({"Buff"}),
    "TURRET_OPERATOR": frozenset({"Buff"}),
    "LIVING_SHIELD": frozenset({"Attack", "Buff"}),
    "THE_LOST": frozenset({"Debuff", "Buff"}),
    "THE_FORGOTTEN": frozenset({"Debuff", "Defend", "Buff"}),
    "ENTOMANCER": frozenset({"Buff"}),
    "DEVOTED_SCULPTOR": frozenset({"Buff"}),
}
SEGMENTS = {"DECIMILLIPEDE_SEGMENT_" + part for part in ("FRONT", "MIDDLE", "BACK")}


def group_hits_unchanged(monster, icons):
    if monster in SEGMENTS:
        # Bulk strengthens its caster after attacking. Constrict applies Weak after attacking.
        return icons in ({"Attack", "Buff"}, {"Attack", "Debuff"})
    return icons == GROUP_MOVES.get(monster)


# State-only rules: these classifications do not grant a card or potion a new direct forecast.
TURN_ONLY_POWERS = {
    "WELL_LAID_PLANS_POWER", "ARCHERY_POWER", "SUMMON_NEXT_TURN_POWER", "CHO_BARBS_POWER",
    "DRAW_CARDS_NEXT_TURN_POWER", "FLEX_POTION_POWER", "SPEED_POTION_POWER",
    "AUTOMATION_POWER", "ORBIT_POWER", "THE_GAMBIT_POWER", "TAINTED_POWER", "BARRICADE_POWER", "BLUR_POWER",
    "MIND_ROT_POWER", "WASTE_AWAY_POWER", "GOD_BYRD_POWER",
}
ON_PLAY_POWERS = {"SPIRIT_OF_ASH_POWER", "SONG_PATH_POWER", "DUPLICATION_POWER", "STORM_POWER",
                  "MOTIF_POWER", "ITERATION_POWER", "QUIETUS_POWER", "CHAINS_OF_BINDING_POWER", "DAMPEN_POWER",
                  "HEX_POWER", "ENCORE_POWER", "SLOTH_POWER", "KI_VERSE_POWER", "SURROUNDED_POWER",
                  "VEILPIERCER_POWER", "ENVENOM_POWER", "PILLAR_OF_CREATION_POWER"}
NEXT_BLOCK = {"TORIC_TOUGHNESS_POWER", "BLOCK_NEXT_TURN_POWER", "SELF_FORMING_CLAY_POWER", "COOLANT_POWER"}
TURN_ONLY_RELICS = {"VEXING_PUZZLEBOX", "MUMMIFIED_HAND", "BAG_OF_MARBLES", "RED_MASK", "BELLOWS",
                    "FESTIVE_POPPER", "JEWELED_MASK", "LASTING_CANDY", "GOLDEN_COMPASS", "ART_OF_WAR",
                    "VENERABLE_TEA_SET", "NUNCHAKU", "POCKETWATCH", "INFUSED_CORE", "FORGOTTEN_SOUL",
                    "JOSS_PAPER", "EMOTION_CHIP", "CAPTAINS_WHEEL", "SELF_FORMING_CLAY", "SAI", "STURDY_CLAMP",
                    "PAPER_KRANE", "VELVET_CHOKER", "LUCKY_FYSH", "RAINBOW_RING", "TOOLBOX", "HAPPY_FLOWER",
                    "REPTILE_TRINKET", "BIG_MUSHROOM", "TUNING_FORK", "CROSSBOW"}
REPLACING_FOES = {"SURPRISE_POWER", "INFESTED_POWER", "ADAPTABLE_POWER", "STOCK_POWER", "REATTACH_POWER"}
FOE_ON_PLAY = {"ENRAGE_POWER", "WITHERING_PRESENCE_POWER", "VITAL_SPARK_POWER", "PERSONAL_HIVE_POWER"}
TURN_FOE_POWERS = REPLACING_FOES | FOE_ON_PLAY | {"THIEVERY_POWER", "MINION_POWER", "BUFFER_POWER", "TERRITORIAL_POWER", "CRUSH_UNDER_POWER",
                                                 "DISLIKE_YOU_POWER", "ASLEEP_POWER", "IMBALANCED_POWER",
                                                 "HARD_TO_KILL_POWER", "PAPER_CUTS_POWER", "SANDPIT_POWER",
                                                 "CRAB_RAGE_POWER", "BACK_ATTACK_RIGHT_POWER", "BACK_ATTACK_LEFT_POWER",
                                                 "RAMPART_POWER", "FLUTTER_POWER", "SWIPE_POWER", "ESCAPE_ARTIST_POWER",
                                                 "POSSESS_STRENGTH_POWER", "POSSESS_SPEED_POWER"}
TURN_ENEMIES = DIRECT_ENEMIES | SEGMENTS | {"GREMLIN_MERC", "BYRDONIS", "PHROG_PARASITE", "CALCIFIED_CULTIST", "LAGAVULIN_MATRIARCH",
                                "BOWLBUG_ROCK", "BOWLBUG_EGG", "MYTE", "SPINY_TOAD", "SOUL_NEXUS",
                                "AXEBOT", "AEONGLASS", "TEST_SUBJECT", "KNOWLEDGE_DEMON", "SCROLL_OF_BITING",
                                "EXOSKELETON", "INFESTED_PRISM", "FLAIL_KNIGHT", "SPECTRAL_KNIGHT", "MAGI_KNIGHT",
                                "THE_INSATIABLE", "CRUSHER", "ROCKET", "TURRET_OPERATOR", "LIVING_SHIELD", "THIEVING_HOPPER",
                                "QUEEN", "TORCH_HEAD_AMALGAM", "THE_LOST", "THE_FORGOTTEN", "ENTOMANCER", "DEVOTED_SCULPTOR"}
TURN_POWERS = {"HIDDEN_ROOTS_POWER"} | PLAYER_POWERS | TURN_ONLY_POWERS | ON_PLAY_POWERS | NEXT_BLOCK | {"LOOP_POWER", "LIGHTNING_ROD_POWER"}
TURN_RELICS = RELICS | TURN_ONLY_RELICS
TURN_FOE = FOE_POWERS | TURN_FOE_POWERS

CHARACTERS = ("IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL")
ATTACKS = {"STRIKE_" + c for c in CHARACTERS} | {
    "WHISTLE", "TWIN_STRIKE", "BLUDGEON", "BACKSTAB", "MIND_BLAST", "BASH", "WAH_TOUCH", "WAH_HAMMER",
    "WAH_SWEEP", "WAH_SYMPHONY", "WAH_BLAST", "WAH_KI", "KI_WHIP", "DAGGER_SPRAY",
    "IRON_WAVE", "DASH", "WAH_CHO", "WAH_CHO_KI", "ROCKET_PUNCH", "POMMEL_STRIKE", "FOOLISH_SHOT",
    "SWEEPING_BEAM", "FLASH_OF_STEEL", "SOVEREIGN_BLADE"}
BLOCK = {"DEFEND_" + c for c in CHARACTERS} | {"IRON_WAVE", "DASH", "WAH_CHO", "WAH_CHO_KI",
                                             "CHO_LIMBS", "SHRUG_IT_OFF", "BACKFLIP", "SURVIVOR", "HOLOGRAM", "ENTRENCH", "ESCAPE_PLAN",
                                             "SOVEREIGN_BLADE"}
DRAW = {"POMMEL_STRIKE", "SHRUG_IT_OFF", "BACKFLIP", "ROCKET_PUNCH", "WAH_CHO_KI", "SWEEPING_BEAM", "FLASH_OF_STEEL"}
CARD_STEPS = _CATALOG["simple_cards"]
ATTACKS.update(name for name, steps in CARD_STEPS.items() if "attack" in steps)
BLOCK.update(name for name, steps in CARD_STEPS.items() if "block" in steps)
DRAW.update(name for name, steps in CARD_STEPS.items() if "draw" in steps)
SIMPLE = ATTACKS | BLOCK | set(CARD_STEPS) | {"KI_REST", "ZAP", "DUALCAST", "BECKON", "TOXIC", "THE_HANGED_MAN"}
# A newly drawn card from this group cannot change this turn merely by entering the hand.
_EXTRA_QUIET = {"ASCENDERS_BANE", "ZAP", "DUALCAST", "NEUTRALIZE", "SURVIVOR", "SWEEPING_BEAM", "FLASH_OF_STEEL", "SOVEREIGN_BLADE"}
QUIET_DRAW = set(_CATALOG["quiet_in_pile"]) | _EXTRA_QUIET
HAND_DAMAGE = {"BURN", "DECAY", "WITHER", "INFECTION", "TOXIC"}
HAND_HP_LOSS = {"BAD_LUCK", "BECKON"}
QUIET_DISCARD = QUIET_DRAW | HAND_DAMAGE | HAND_HP_LOSS | {"REGRET", "WOUND", "DAZED"}
ESCAPE_DRAWS = QUIET_DISCARD | {"I_AM_INVINCIBLE"}
QUIET_LATE_DRAW = QUIET_DRAW | set(_CATALOG["quiet_after_hand_flush"]) | {"VOID", "KINGLY_KICK", "KINGLY_PUNCH"}
_V113_CATALOG = json.loads(Path(__file__).with_name("turn_effects_v113.json").read_text())
QUIET_DRAW_V113 = _EXTRA_QUIET | set(_V113_CATALOG["quiet_in_pile"])
QUIET_LATE_V113 = QUIET_DRAW_V113 | set(_V113_CATALOG["quiet_after_hand_flush"]) | {"VOID", "KINGLY_KICK", "KINGLY_PUNCH"}
QUIET_DISCARD_V113 = QUIET_DRAW_V113 | HAND_DAMAGE | HAND_HP_LOSS | {"REGRET", "WOUND", "DAZED"}
ESCAPE_DRAWS_V113 = QUIET_DISCARD_V113 | {"I_AM_INVINCIBLE"}

# These items cannot change an automatic powered attack's damage, repeat count or play permission.
HOWL_RELICS = set(_CATALOG["quiet_relics"]) | {"BURNING_BLOOD", "BLACK_BLOOD", "MEAT_ON_THE_BONE",
    "CRACKED_CORE", "VAJRA", "STRIKE_DUMMY", "ANCHOR", "TUNGSTEN_ROD", "BEATING_REMNANT", "DEMON_TONGUE",
    "ORICHALCUM", "FAKE_ORICHALCUM", "PARRYING_SHIELD", "OBSIDIAN_VICE", "GOLD_PLATED_CABLES",
    "BONE_FLUTE", "STONE_CALENDAR", "CLOAK_CLASP", "RIPPLE_BASIN", "SCREAMING_FLAGON", "CHARONS_ASHES", "FIDDLE", "PAELS_EYE",
    "TUNING_FORK", "TOOLBOX", "HAPPY_FLOWER", "CROSSBOW", "BIG_MUSHROOM", "REPTILE_TRINKET"}
AUTO_ATTACKS = {"STRIKE_" + c for c in CHARACTERS} | {"TWIN_STRIKE", "BLUDGEON", "CLEAVE", "BACKSTAB", "DAGGER_SPRAY"}
AUTO_BLOCKS = {"DEFEND_" + c for c in CHARACTERS} | {"LEAP", "IMPERVIOUS", "DEFLECT", "FINESSE"}
AUTO_ATTACKS |= {"POMMEL_STRIKE", "SWEEPING_BEAM", "FLASH_OF_STEEL"}
AUTO_BLOCKS |= {"BACKFLIP", "SHRUG_IT_OFF", "ESCAPE_PLAN", "SURVIVOR", "HOLOGRAM", "CLOAK_AND_DAGGER", "I_AM_INVINCIBLE"}
SHIV_GENERATORS = {"CLOAK_AND_DAGGER", "BLADE_DANCE"}
AUTO_DRAW_ONLY = {name for name, steps in CARD_STEPS.items() if steps == ["draw"]}
AUTO_ATTACKS.update(name for name in _CATALOG["automatic_cards"] if "attack" in CARD_STEPS[name])
AUTO_BLOCKS.update(name for name in _CATALOG["automatic_cards"] if "block" in CARD_STEPS[name])
AUTO_UTILITY = AUTO_DRAW_ONLY | {name for name in _CATALOG["automatic_cards"] if CARD_STEPS[name] == ["energy"]}
AUTO_CARDS = AUTO_ATTACKS | AUTO_BLOCKS | SHIV_GENERATORS | AUTO_UTILITY | {"SHIV"}
SIMPLE.update(SHIV_GENERATORS | {"SIMPLETON", "STAMPEDE"})
BLOCK.add("CLOAK_AND_DAGGER")
PASSIVE_ENCHANTMENTS = {"ENCHANTMENT." + name for name in (
    "SHARP", "INSTINCT", "NIMBLE", "STEADY", "ROYALLY_APPROVED", "SOULS_POWER", "CLONE", "TEZCATARAS_EMBER")}
PLAY_ENCHANTMENTS = {"ENCHANTMENT.ADROIT", "ENCHANTMENT.SWIFT"}


class UnknownTurn(Exception):
    """A reachable branch needs a value the public snapshot does not provide."""


def required(value):
    if value is None:
        raise UnknownTurn
    return value


class Vitals(NamedTuple):
    hp: int
    max_hp: int | None
    block: int
    wuppy: int
    osty: int
    buffer: int
    fairies: int
    loss_left: float
    tongue_ready: bool
    chip_ready: bool | None
    clay_ready: bool


def local(row):
    return (row.get("content_id") or "").partition(".")[2]


def regular(card, *, end_in_hand=False):
    enchantment = card.get("enchantment")
    return (not enchantment or isinstance(enchantment, str) and
            (enchantment in PASSIVE_ENCHANTMENTS or enchantment in PLAY_ENCHANTMENTS)) and not (
        (card.get("affliction") and not (end_in_hand and card["affliction"] in {"AFFLICTION.HEXED", "AFFLICTION.TAINTED"}))
        or card.get("replay_count") or card.get("rider_effect"))


def swift_draws(card):
    if card.get("enchantment") != "ENCHANTMENT.SWIFT" or card.get("enchantment_status") == "Disabled":
        return 0
    if card.get("enchantment_status") == "Normal":
        return number(card, "enchantment_amount")
    return None


def stat(row, key):
    return number(row.get("stats") or {}, key)


def incoming(intent):
    """Return individual visible hits. A total alone cannot price Buffer or Tungsten Rod."""
    icon = intent.get("intent")
    if icon in {"Attack", "DeathBlow"}:
        hit, count, total = (number(intent, k) for k in ("damage", "hits", "total_damage"))
        if hit is not None and isinstance(count, int) and count >= 1 and total in (None, hit * count):
            return (hit,) * count
        if total is not None and count == 1:
            return (total,)
        return None
    if icon in {"Defend", "Buff", "Debuff", "DebuffStrong", "Stun", "Sleep", "StatusCard"}:
        return ()
    return None


def possible_top_cards(draw, memory, *, prefix=()):
    """Find feasible tops after a sequence of already feasible draws."""
    if memory is None:  # A fresh shuffle invalidates every earlier position constraint.
        return [c for c in draw if c not in prefix]
    facts = {f.get("owner_ref"): f for f in memory if f.get("entity_type") == "known_draw_position" and f.get("known")}
    consumed = {card["ref"]: i for i, card in enumerate(prefix)}
    intervals = []
    remaining = []
    for card in draw:
        fact = facts.get(card["ref"], card)
        exact = number(fact, "position") if fact is not card else None
        lo, hi = number(fact, "min_position"), number(fact, "max_position")
        lo = lo if lo is not None else exact if exact is not None else 0
        hi = hi if hi is not None else exact if exact is not None else len(draw) - 1
        if not (isinstance(lo, int) and isinstance(hi, int) and 0 <= lo <= hi < len(draw)):
            return []
        if card["ref"] in consumed:
            if not lo <= consumed[card["ref"]] <= hi:
                return []
            continue
        lo, hi = max(0, lo - len(prefix)), hi - len(prefix)
        if hi < lo:
            return []
        remaining.append(card)
        intervals.append((lo, hi))
    if all(window == (0, len(remaining) - 1) for window in intervals):
        return remaining
    feasible = {}
    for candidate, window in enumerate(intervals):
        if window[0] or window in feasible:
            continue
        others = sorted(intervals[:candidate] + intervals[candidate + 1:])
        deadlines = []
        index = 0
        for position in range(1, len(remaining)):
            while index < len(others) and others[index][0] <= position:
                heappush(deadlines, others[index][1])
                index += 1
            if not deadlines or heappop(deadlines) < position:
                feasible[window] = False
                break
        else:
            feasible[window] = True
    return [c for c, window in zip(remaining, intervals) if feasible.get(window)]


class PreviewPiles(NamedTuple):
    hand: tuple
    draw: tuple
    discard: tuple
    memory: tuple | None
    prefix: tuple = ()
    quiet_draw_count: int = 0
    # At the first shuffle the old draw pile has been fully consumed. Its public
    # simulated order (including the sampled tops) fixes its listener order.
    first_depleted: tuple | None = None

    def remove_from_hand(self, card):
        return self._replace(hand=tuple(c for c in self.hand if c is not card))

    def finish_play(self, card):
        if not card or card.get("card_type") == "Power" or card.get("exhaust_on_next_play") or "Exhaust" in (card.get("keywords") or ()):
            return self
        if card.get("enchantment") == "ENCHANTMENT.SWIFT":
            card = dict(card, enchantment_status="Disabled")
        return self._replace(discard=(*self.discard, card))

    def draw_options(self, count, allowed=ESCAPE_DRAWS):
        """Enumerate without replacement, reshuffling only when another draw is requested."""
        if not count or len(self.hand) >= 10:
            yield self, (), 1.0
            return
        piles = self
        if len(self.prefix) == len(self.draw):
            if not self.discard:
                yield self, (), 1.0
                return
            depleted = self.first_depleted if self.first_depleted is not None else tuple(c["ref"] for c in self.prefix)
            piles = self._replace(draw=self.discard, discard=(), memory=None, prefix=(), first_depleted=depleted)
        tops = possible_top_cards(piles.draw, piles.memory, prefix=piles.prefix)
        if not tops:
            raise UnknownTurn
        for top in tops:
            if not regular(top) or local(top) not in allowed:
                raise UnknownTurn
            child = piles._replace(hand=(*piles.hand, top), prefix=(*piles.prefix, top))
            for final, later, weight in child.draw_options(count-1, allowed):
                yield final, (top, *later), weight / len(tops)


def compute(public, bank, *, revision=ALPHA_GAME):
    """Return one end-turn forecast for the public state and direct effects for its legal actions."""
    escape_draws = ESCAPE_DRAWS_V113 if revision == V113_GAME else ESCAPE_DRAWS
    quiet_draw = QUIET_DRAW_V113 if revision == V113_GAME else QUIET_DRAW
    quiet_late_draw = QUIET_LATE_V113 if revision == V113_GAME else QUIET_LATE_DRAW
    quiet_discard_names = QUIET_DISCARD_V113 if revision == V113_GAME else QUIET_DISCARD
    # Archived decoder banks can contain derived fields from an older encoder.
    bank = [{k: v for k, v in a.items() if k not in _DERIVED} if not _DERIVED.isdisjoint(a) else a for a in bank]
    by_type = defaultdict(list)
    for row in public["entities"]:
        by_type[row.get("entity_type")].append(row)
    if not by_type["player"] or not by_type["enemy"]:
        return {}, bank
    player = by_type["player"][0]
    enemies = {e["ref"]: e for e in by_type["enemy"] if number(e, "hp") != 0}
    powers = defaultdict(dict)
    power_rows = defaultdict(dict)
    for p in by_type["power"]:
        powers[p.get("owner_ref")][local(p)] = number(p, "stacks")
        power_rows[p.get("owner_ref")][local(p)] = p
    own = powers[player["ref"]]
    own_rows = [p for p in by_type["power"] if p.get("owner_ref") == player["ref"]]
    relics = {local(r): r for r in by_type["relic"] if r.get("owner_ref") == player["ref"]
              and r.get("relic_status") != "Disabled" and not r.get("is_melted")}
    hand = {c["ref"]: c for c in by_type["card"] if c.get("zone") == "hand"}
    # These veto additional draws on the player's turn. The resolving card has left the hand.
    can_draw_on_play = "NO_DRAW_POWER" not in own and "FIDDLE" not in relics
    selection = public.get("selection_context") or {}
    selecting = public.get("phase") == "card_select"
    active_card = None
    discard_pile = {c["ref"]: c for c in by_type["card"] if c.get("zone") == "discard_pile"}
    if selecting:
        active = [c for c in by_type["card"] if c.get("zone") == "play"]
        if len(active) != 1 or not regular(active[0]) or (selection.get("min_total"), selection.get("max_total")) != (1, 1):
            return {}, bank
        active_card = active[0]
        context = selection.get("operation"), selection.get("source"), selection.get("destination")
        if local(active_card) == "SURVIVOR" and context[:2] == ("discard", "hand"):
            choices = hand
        elif local(active_card) == "HOLOGRAM" and context == ("move", "discard_pile", "hand"):
            choices = discard_pile
        else:
            return {}, bank
    pool = [c for c in by_type["card"] if c.get("zone") in {"draw_pile", "discard_pile"}]
    hp, block, energy = (number(player, k) for k in ("hp", "block", "energy"))
    def visible_hp(ref):
        display = enemies[ref].get("hp_display", "Normal")
        return display == "Normal" or display == "InfiniteWithNumbers" and "HARDENED_SHELL_POWER" in powers[ref]

    def foe_state(ref):
        foe = enemies[ref]
        shell = power_rows[ref].get("HARDENED_SHELL_POWER")
        cap = number(shell, "counter") if shell else float("inf")
        return [number(foe, "hp"), number(foe, "block"), powers[ref].get("SLIPPERY_POWER", 0),
                cap, powers[ref].get("INTANGIBLE_POWER", 0), powers[ref].get("STOCK_POWER", 0),
                powers[ref].get("BUFFER_POWER", 0)]

    healthy = (hp is not None and block is not None and relics.keys() <= TURN_RELICS and own.keys() <= TURN_POWERS
               and all(n is not None for n in own.values())
               and all(powers[r].keys() <= TURN_FOE and all(n is not None for n in powers[r].values())
                       and visible_hp(r)
                       for r, e in enemies.items()))
    guards = {"MONSTER.OSTY": 0, "MONSTER.WUPPY": 0}
    for pet in by_type["summon"]:
        name = pet.get("content_id")
        if name == "MONSTER.BYRDINE_MONSTER" and not powers[pet["ref"]]:
            continue  # Cosmetic companion. God Byrd's damage comes from the player's power.
        n = number(pet, "hp")
        expected = {"MONSTER.OSTY": "DIE_FOR_YOU_POWER", "MONSTER.WUPPY": "WUPPYS_LOYALTY_POWER"}.get(name)
        if expected is None or n is None or (n > 0 and set(powers[pet["ref"]]) != {expected}):
            healthy = False
        else:
            guards[name] += n
    icons = defaultdict(set)
    hits = defaultdict(list)
    for intent in by_type["intent"]:
        owner = intent.get("owner_ref")
        if owner not in enemies:
            continue
        icons[owner].add(intent.get("intent"))
        shown = incoming(intent)
        if intent.get("intent") == "CardDebuff" and local(enemies[owner]) in {"THIEVING_HOPPER", "QUEEN"}:
            # Theft affects cards in the draw/discard piles after the hand's end effects.
            shown = ()
        if shown is None:
            # Older frames with only totals still support linear block and HP arithmetic.
            total = number(intent, "total_damage")
            if intent.get("intent") in {"Attack", "DeathBlow"} and total is not None and not (
                    own.get("BUFFER_POWER") or own.get("INTANGIBLE_POWER") or "TUNGSTEN_ROD" in relics):
                shown = (total,)
            else:
                healthy = False
                continue
        hits[owner].extend(shown)
    healthy &= enemies.keys() <= hits.keys()
    healthy &= all(local(e) in TURN_ENEMIES or
                   sorted(icons[r]) == _CATALOG["displayed_attack_moves"].get(local(e))
                   for r, e in enemies.items())
    if any(number(e, "hp") == 0 and powers[e["ref"]].keys() & REPLACING_FOES for e in by_type["enemy"]):
        healthy = False
    draw_pile = [c for c in pool if c.get("zone") == "draw_pile"]
    hand_cards = tuple(hand.values())
    hand_order_known = all(isinstance(number(c, "position"), int) for c in hand_cards)
    if hand_order_known:
        hand_cards = tuple(sorted(hand_cards, key=lambda c: c["position"]))
    piles_now = PreviewPiles(hand_cards, tuple(draw_pile), tuple(discard_pile.values()), tuple(public.get("memory", ())))
    howls = [c for c in by_type["card"] if c.get("zone") == "exhaust_pile" and local(c) == "HOWL_FROM_BEYOND"]
    auto_powers = [p for p in own_rows if local(p) in {"SIMPLETON_POWER", "STAMPEDE_POWER"}]
    curse_caster = None
    for ref, shown in icons.items():
        if local(enemies[ref]) == "QUEEN" and shown & {"Buff", "Debuff"}:
            # The native Queen encounter places the Amalgam first. Strength or
            # Vulnerable applied after its attack cannot increase that attack.
            pos = number(enemies[ref], "position")
            if not all(r == ref or pos is not None and number(e, "position") is not None
                       and e["position"] < pos for r, e in enemies.items()):
                healthy = False
            continue
        if local(enemies[ref]) == "KNOWLEDGE_DEMON" and shown == {"Debuff"}:
            curse_caster = ref
        if (len(enemies) > 1 and shown & {"Buff", "Debuff", "DebuffStrong"}
                and not group_hits_unchanged(local(enemies[ref]), shown)):
            healthy = False

    def defenses_known(ref):
        # A start-of-turn attack needs the enemy's HP and block after it acted.
        shown = icons[ref]
        name = local(enemies[ref])
        return ("PLATING_POWER" not in powers[ref] and not (name == "THE_FORGOTTEN" and "Defend" in shown) and
                not (name == "TURRET_OPERATOR" and any("RAMPART_POWER" in powers[r] for r in enemies)) and
                (shown <= {"Attack", "DeathBlow", "Stun", "Sleep"} or group_hits_unchanged(name, shown)
                 or name in {"SLUDGE_SPINNER", "BYGONE_EFFIGY", "QUEEN", "AXEBOT"}))

    # A new card may trigger draw/play callbacks before the hand self-damage step.
    on_play_hooks = (own.keys() & ON_PLAY_POWERS or "RAINBOW_RING" in relics
                     or any(powers[r].keys() & (FOE_ON_PLAY | {"FLUTTER_POWER"}) for r in enemies))
    if on_play_hooks and (active_card or auto_powers or howls or
                                       any(local(c) == "I_AM_INVINCIBLE" for c in draw_pile)):
        healthy = False
    if "CROSSBOW" in relics and own.keys() >= {"PILLAR_OF_CREATION_POWER", "JUGGERNAUT_POWER"}:
        healthy = False
    # Next-turn block is gained after enemy hits but can still attack via Juggernaut.
    player_turn = number(player, "player_turn_number")
    if (own.get("JUGGERNAUT_POWER") and relics.keys() & {"HORN_CLEAT", "CAPTAINS_WHEEL"}
            and player_turn is None and number(player, "round") in {None, 1, 2}):
        healthy = False
    if own.get("JUGGERNAUT_POWER") and ("SAI" in relics or own.get("COOLANT_POWER")) and (
            own.keys() & {"LIGHTNING_ROD_POWER", "INFERNO_POWER", "CRIMSON_MANTLE_POWER", "LOOP_POWER"}
            or "EMOTION_CHIP" in relics):
        # Native turn setup runs alongside AfterSideTurnStart. A competing kill needs exact hook order.
        healthy = False

    def victory(vit, limit):
        result = dict.fromkeys(ENDING)
        if not healthy or vit <= 0 or UNKNOWN_VICTORY.intersection(relics):
            return result
        # AfterCombatEnd increases both maximum and current HP before either victory hook.
        if "CHOSEN_CHEESE" in relics:
            gain = stat(relics["CHOSEN_CHEESE"], "MaxHp")
            if gain is None or limit is None:
                return result
            limit += gain
            vit = min(limit, vit + gain)
        # Meat on the Bone tests the HP threshold in AfterCombatVictoryEarly.
        for name in ("MEAT_ON_THE_BONE", "BURNING_BLOOD", "BLACK_BLOOD"):
            if name not in relics:
                continue
            heal = stat(relics[name], "Heal")
            if limit is None or heal is None:
                return result
            if name == "MEAT_ON_THE_BONE":
                threshold = stat(relics[name], "HpThreshold")
                if threshold is None:
                    return result
                if vit > limit * threshold // 100:
                    continue
            vit = min(limit, vit + heal)
        result.update(end_hp=vit, end_hp_loss=hp-vit, end_hp_min=vit, end_hp_max=vit, end_hp_mean=vit)
        return result

    enemy_refs = tuple(enemies)
    if len(enemies) > 1 and all(isinstance(number(foe, "position"), int) for foe in enemies.values()):
        enemy_refs = tuple(sorted(enemies, key=lambda ref: enemies[ref]["position"]))
    primary = tuple(i for i, ref in enumerate(enemy_refs) if "MINION_POWER" not in powers[ref]
                    or powers[ref].keys() & {"INFESTED_POWER", "ADAPTABLE_POWER", "STOCK_POWER"})

    def battle_over(states):
        return all(states[i][0] == 0 for i in primary)
    limit = number(player, "max_hp")
    rod = stat(relics["TUNGSTEN_ROD"], "HpLossReduction") if "TUNGSTEN_ROD" in relics else 0
    remnant = relics.get("BEATING_REMNANT")
    loss_left = number(remnant, "remaining") if remnant else float("inf")
    loss_cap = stat(remnant, "MaxHpLoss") if remnant else float("inf")
    tongue = relics.get("DEMON_TONGUE")
    tongue_ready = number(tongue, "remaining") if tongue else 0
    chip = relics.get("EMOTION_CHIP")
    # A positive public damage record proves activation. Older public histories do
    # not distinguish every zero-damage, non-fully-blocked hit counted by the chip.
    chip_ready = False
    if chip:
        count = number(player, "unblocked_hits_this_turn")
        chip_ready = bool(count) if count is not None else None
        if player.get("lost_hp_this_turn") or chip.get("relic_status") == "Active":
            chip_ready = True
    healthy &= None not in (loss_left, loss_cap, tongue_ready)
    # Native modifiers at the same hook run in acquired relic order.
    rod_first = next((name for name in relics if name in {"TUNGSTEN_ROD", "BEATING_REMNANT"}), None) != "BEATING_REMNANT"

    def hurt(vitals, damage, *, bypass=False, attack=False, next_turn=False, previous_turn=True):
        vit, max_hp, shield, wuppy, osty, buffer, fairies, allowance, ready, armed, clay_ready = vitals
        if own.get("INTANGIBLE_POWER", 0) > int(next_turn):
            damage = min(damage, 1)
        if attack:
            absorbed = min(damage, wuppy)
            wuppy -= absorbed
            damage -= absorbed
        if not bypass:
            absorbed = min(damage, shield)
            shield -= absorbed
            damage -= absorbed
        if attack:
            absorbed = min(damage, osty)
            osty -= absorbed
            damage -= absorbed
        damage = (min(allowance, max(0, damage - required(rod))) if rod_first
                  else max(0, min(allowance, damage) - required(rod)))
        if damage and buffer:
            buffer -= 1
            damage = 0
        vit = max(0, vit - damage)
        if vit and damage:
            allowance -= damage
            if ready and not attack:
                vit += damage
                ready = False
        elif not vit and fairies:
            vit = max(1, required(max_hp) * 3 // 10)
            fairies -= 1
        if chip and previous_turn and (damage or bypass or not vitals.block or vitals.osty > osty):
            armed = True
        if previous_turn and damage and "SELF_FORMING_CLAY" in relics:
            clay_ready = True
        return Vitals(vit, max_hp, shield, wuppy, osty, buffer, fairies, allowance, ready, armed, clay_ready), damage

    orbs = by_type["orb"]
    if len(orbs) > 1 and all(isinstance(number(orb, "position"), int) for orb in orbs):
        orbs = sorted(orbs, key=lambda orb: orb["position"])

    def events(draws, kept, automatic, top_plays):
        # Each draw/automatic-play branch starts with the same public queue.
        queue = list(orbs)
        multiplier = 2 ** own.get("SHADOWMELD_POWER", 0)
        juggernaut = own.get("JUGGERNAUT_POWER", 0)

        def gain_displayed(amount):
            if amount > 0:
                yield "gain_block", amount
                if juggernaut:
                    yield "random_enemy", juggernaut

        def gain(raw):
            yield from gain_displayed(required(raw) * multiplier)

        joss = relics.get("JOSS_PAPER")
        exhausted = number(joss, "counter") if joss else None
        joss_threshold = stat(joss, "ExhaustAmount") if joss else None
        ethereal_count = 0

        def exhaust(card, *, ethereal=False):
            nonlocal exhausted, ethereal_count
            # Hexed only grants Ethereal. The native keyword is already public.
            if not regular(card, end_in_hand=True) or local(card) not in quiet_discard_names:
                yield "unknown", None
            if joss:
                if ethereal:
                    ethereal_count += 1
                elif exhausted is None or joss_threshold is None or exhausted + 1 >= joss_threshold:
                    # A mid-resolution threshold draw can change later hand effects.
                    yield "unknown", None
                else:
                    exhausted += 1
            yield from gain(own.get("FEEL_NO_PAIN_POWER", 0))
            for name, relic in relics.items():
                if name == "CHARONS_ASHES":
                    yield "all_enemies", stat(relic, "Damage")
                elif name == "FORGOTTEN_SOUL":
                    yield "random_enemy", stat(relic, "Damage")

        fork = relics.get("TUNING_FORK")
        skills = number(fork, "counter") if fork else None

        def after_play(card, implied_type=None):
            nonlocal starts_empty, skills
            if any("OBLIVION_POWER" in powers[r] for r in enemies):
                # The originating player of this Doom-on-play effect is not exported.
                raise UnknownTurn
            if card.get("enchantment") == "ENCHANTMENT.ADROIT":
                if card is active_card and own.keys() & {"STRETCH_POWER", "UNMOVABLE_POWER"}:
                    raise UnknownTurn
                shield = required(number(card, "enchantment_block"))
                yield from gain_displayed(shield)
                starts_empty &= not shield
            card_type = card.get("card_type") or implied_type
            for row in own_rows:
                name = local(row)
                if name == "AFTERIMAGE_POWER" or (name == "RAGE_POWER" and card_type == "Attack"):
                    yield from gain(number(row, "stacks"))
                    starts_empty &= not number(row, "stacks")
            if fork and card_type == "Skill":
                threshold = required(stat(fork, "Cards"))
                if not 0 <= required(skills) < threshold:
                    raise UnknownTurn
                skills += 1
                if skills == threshold:
                    skills = 0
                    shield = required(stat(fork, "Block"))
                    yield from gain(shield)
                    starts_empty &= not shield

        starts_empty = block == 0
        resolved = active_card
        if resolved:
            yield from after_play(resolved)
        if resolved and ("Exhaust" in (resolved.get("keywords") or ()) or resolved.get("exhaust_on_next_play")):
            yield from exhaust(resolved)
            starts_empty &= not own.get("FEEL_NO_PAIN_POWER")
            if local(resolved) == "HOWL_FROM_BEYOND":
                yield "unknown", None
        auto_attacked = False
        for card, shield in automatic:
            if (not regular(card) or card.get("exhaust_on_next_play") or card.get("x_cost")
                    or not relics.keys() <= HOWL_RELICS
                    or own.keys() & {"VIGOR_POWER", "LETHALITY_POWER", "VIOLENT_CHORD_POWER", "UNMOVABLE_POWER", "STRETCH_POWER", "SHRINK_POWER"}):
                yield "unknown", None
            if (local(card) in AUTO_ATTACKS or local(card) == "SHIV") and card.get("target_type") in {"AnyEnemy", "AllEnemies"}:
                if any(powers[r].keys() & {"SKITTISH_POWER", "THORNS_POWER", "SLOW_POWER", "IMPALED_POWER"} for r in enemies):
                    yield "unknown", None
                previews = {p["target_refs"][0]: p for p in card.get("public_previews", [])
                            if len(p.get("target_refs", [])) == 1 and p.get("hit_scope") == "guaranteed"}
                if local(card) == "SHIV" and not card.get("enchantment") and not previews:
                    damage = max(0, required(stat(card, "Damage")) + own.get("STRENGTH_POWER", 0))
                    weak = power_rows[player["ref"]].get("WEAK_POWER")
                    if weak:
                        damage *= required(stat(weak, "DamageDecrease"))
                    attacks = []
                    for ref in enemy_refs:
                        vulnerable = power_rows[ref].get("VULNERABLE_POWER")
                        factor = required(stat(vulnerable, "DamageIncrease")) if vulnerable else 1
                        attacks.append((int(damage * factor), 1))
                elif enemies.keys() <= previews.keys():
                    attacks = [(required(number(previews[r], "damage")), required(number(previews[r], "hits"))) for r in enemy_refs]
                else:
                    yield "unknown", None
                    return
                yield ("auto_one" if card["target_type"] == "AnyEnemy" else "auto_all", attacks)
                auto_attacked = True
            elif local(card) in AUTO_BLOCKS:
                if shield:
                    yield from gain_displayed(shield)
                    starts_empty = False
            elif local(card) not in SHIV_GENERATORS and local(card) not in AUTO_UTILITY:
                yield "unknown", None
            yield from after_play(card)
            if "Exhaust" in (card.get("keywords") or ()):
                yield from exhaust(card)
                starts_empty &= not own.get("FEEL_NO_PAIN_POWER")
        # Native post-play listeners visit player powers, then draw pile, then exhaust pile.
        for inv in top_plays:
            if (not regular(inv) or inv.get("exhaust_on_next_play") or "Exhaust" in (inv.get("keywords") or ())
                    or not relics.keys() <= HOWL_RELICS or own.keys() & {"UNMOVABLE_POWER", "STRETCH_POWER"}):
                yield "unknown", None
            shield = required(number(inv, "displayed_block"))
            if shield:
                yield from gain_displayed(shield)
                starts_empty = False
            yield from after_play(inv, "Skill")
        for howl in howls:
            if (not regular(howl) or howl.get("enchantment") or howl.get("exhaust_on_next_play") or "Exhaust" in (howl.get("keywords") or ())
                    or not relics.keys() <= HOWL_RELICS or own.keys() & {"VIGOR_POWER", "LETHALITY_POWER", "SHRINK_POWER"}
                    or any(powers[r].keys() & {"SKITTISH_POWER", "THORNS_POWER", "SLOW_POWER", "IMPALED_POWER"} for r in enemies)):
                yield "unknown", None
            damage = max(0, required(stat(howl, "Damage")) + own.get("STRENGTH_POWER", 0))
            weak = power_rows[player["ref"]].get("WEAK_POWER")
            if weak:
                damage *= required(stat(weak, "DamageDecrease"))
            damage_by_foe = []
            for ref in enemy_refs:
                vulnerable = power_rows[ref].get("VULNERABLE_POWER")
                multiplier_for_foe = required(stat(vulnerable, "DamageIncrease")) if vulnerable else 1
                damage_by_foe.append(int(damage * multiplier_for_foe))
            yield "howl", damage_by_foe
            yield from after_play(howl, "Attack")
        yield from gain(own.get("PLATING_POWER", 0))
        eye = relics.get("PAELS_EYE")
        if eye and eye.get("relic_status") not in {"Normal", "Active"}:
            yield "unknown", None
        eye_active = eye and eye.get("relic_status") == "Active"
        if eye_active:
            for card in kept:
                yield from exhaust(card)
            kept = []
        count = len(kept) + draws
        for row in own_rows:
            if local(row) == "HAILSTORM_POWER":
                threshold = stat(row, "FrostOrbs")
                if sum(local(orb) == "FROST_ORB" for orb in queue) >= (1 if threshold is None else threshold):
                    yield "all_enemies", number(row, "stacks")
            elif local(row) == "THE_BOMB_POWER" and number(row, "stacks") <= 1:
                yield "all_enemies", stat(row, "Damage")
        for name, relic in relics.items():
            if name in {"ORICHALCUM", "FAKE_ORICHALCUM"} and starts_empty:
                yield from gain(stat(relic, "Block"))
            elif name == "CLOAK_CLASP" and count:
                yield from gain(count * required(stat(relic, "Block")))
            elif name == "RIPPLE_BASIN":
                status = relic.get("relic_status")
                if status not in {"Active", "Normal"}:
                    yield "unknown", None
                elif status == "Active" and not (howls or auto_attacked):
                    yield from gain(stat(relic, "Block"))
            elif name == "STONE_CALENDAR":
                status = relic.get("relic_status")
                if status == "Active":
                    yield "all_enemies", stat(relic, "Damage")
                elif status != "Normal":
                    yield "unknown", None
            elif name == "SCREAMING_FLAGON" and not count:
                yield "all_enemies", stat(relic, "Damage")
            elif name == "OBSIDIAN_VICE" and count:
                yield "random_enemy", count * required(stat(relic, "Damage"))
        focus = own.get("FOCUS_POWER", 0)
        for index, orb in enumerate(queue):
            name, amount = local(orb), stat(orb, "passive")
            if name in {"DARK_ORB", "PLASMA_ORB"}:
                continue
            repeats = 2 if index == 0 and "GOLD_PLATED_CABLES" in relics else 1
            for _ in range(repeats):
                if name == "FROST_ORB":
                    yield from gain(amount)
                else:
                    yield name, amount
                if name == "GLASS_ORB" and amount:
                    amount = max(0, focus, amount - 1)

        for card in kept:
            if card.get("turn_end_in_hand") is False and "Ethereal" in (card.get("keywords") or ()):
                yield from exhaust(card, ethereal=True)
        for card in kept:
            if card.get("turn_end_in_hand") is False:
                continue
            if regular(card, end_in_hand=True) and local(card) in HAND_DAMAGE:
                yield "hurt", stat(card, "Damage")
            elif regular(card, end_in_hand=True) and local(card) in HAND_HP_LOSS:
                yield "lose_hp", stat(card, "HpLoss")
            elif regular(card, end_in_hand=True) and local(card) == "REGRET":
                yield "lose_hp", count
            else:
                yield "unknown", None
            if "Ethereal" in (card.get("keywords") or ()):
                yield from exhaust(card, ethereal=True)
        late_focus = focus

        def lightning(base):
            bonus = required(stat(relics["INFUSED_CORE"], "ExtraDamage")) if "INFUSED_CORE" in relics else 0
            return max(0, base + late_focus + bonus)

        def glass_passive(orb):
            passive = required(stat(orb, "passive"))
            if passive:
                repeats = 2 if orb is orbs[0] and "GOLD_PLATED_CABLES" in relics else 1
                used = repeats if focus > 0 else min(repeats, passive)
                return max(0, max(0, passive - focus - used) + late_focus)
            if late_focus > focus and focus < 0:
                raise UnknownTurn
            return max(0, late_focus) if focus == 0 else 0

        def evoke(orb):
            kind = local(orb)
            if kind == "LIGHTNING_ORB":
                yield "lightning_evoke", lightning(8)
            elif kind == "FROST_ORB":
                yield from gain(max(0, 5 + late_focus))
            elif kind == "GLASS_ORB":
                yield kind, 2 * glass_passive(orb)
            elif kind == "DARK_ORB":
                repeats = 2 if orb is orbs[0] and "GOLD_PLATED_CABLES" in relics else 1
                yield kind, required(stat(orb, "evoke")) + repeats * required(stat(orb, "passive"))
            elif kind != "PLASMA_ORB":
                raise UnknownTurn

        for row in own_rows:
            name, stacks = local(row), number(row, "stacks")
            if name in TEMP_FOCUS:
                late_focus -= TEMP_FOCUS[name] * stacks
            elif name == "SHADOWMELD_POWER":
                multiplier = 1
            elif name == "CONSUMING_SHADOW_POWER":
                for _ in range(min(stacks, len(queue))):
                    yield from evoke(queue.pop())
            elif name in {"DEMISE_POWER", "CONSTRICT_POWER"}:
                yield "lose_hp" if name == "DEMISE_POWER" else "constrict", stacks
            elif name == "DOOM_POWER":
                yield "player_doom", stacks
        if "PARRYING_SHIELD" in relics:
            yield "parry", relics["PARRYING_SHIELD"]
        if joss and ethereal_count and (exhausted is None or joss_threshold is None or exhausted + ethereal_count >= joss_threshold):
            # Joss Paper batches Ethereal exhausts after the hand has been
            # flushed. A held effect on the drawn card cannot run retroactively.
            if any(local(c) not in quiet_late_draw or c.get("enchantment") == "ENCHANTMENT.SLITHER"
                   for c in (*kept, *pool)):
                yield "unknown", None
        if own.get("DISINTEGRATION_POWER"):
            yield "hurt", own["DISINTEGRATION_POWER"]
        skip_enemies = eye_active or own.get("EXTRA_TURN_POWER")
        yield "extra_turn" if skip_enemies else "enemy_turn", 0
        # Next-turn block matters for HP only when it triggers Juggernaut.
        if juggernaut:
            for row in own_rows:
                name = local(row)
                if name in {"BLOCK_NEXT_TURN_POWER", "SELF_FORMING_CLAY_POWER", "TORIC_TOUGHNESS_POWER"}:
                    amount = stat(row, "Block") if name == "TORIC_TOUGHNESS_POWER" else number(row, "stacks")
                    if required(amount) > 0:
                        yield "check_enemy_defenses", 0
                        yield "random_enemy", juggernaut
            if "SELF_FORMING_CLAY" in relics and not own.get("SELF_FORMING_CLAY_POWER"):
                yield "clay_retaliation", juggernaut
            for relic, active_turn in (("HORN_CLEAT", 2), ("CAPTAINS_WHEEL", 3)):
                if relic in relics and player_turn == active_turn - 1 and required(stat(relics[relic], "Block")) > 0:
                    yield "check_enemy_defenses", 0
                    yield "random_enemy", juggernaut
        if own.get("LIGHTNING_ROD_POWER"):
            slots = by_type["orb_slots"]
            capacity = required(number(slots[0], "capacity")) if len(slots) == 1 else None
            if capacity is None or len(queue) > capacity:
                raise UnknownTurn
            if not capacity and not player.get("character"):
                raise UnknownTurn
            if capacity or player.get("character", "").upper() != "DEFECT":
                if queue and len(queue) == capacity:
                    yield "check_enemy_defenses", 0
                    yield from evoke(queue.pop(0))
                queue.append(dict(content_id="ORB.LIGHTNING_ORB"))
        glass_after_loop = None
        for row in own_rows:
            name = local(row)
            if name in {"INFERNO_POWER", "CRIMSON_MANTLE_POWER"}:
                yield "next_turn_hp_loss", stat(row, "SelfDamage")
                if name == "CRIMSON_MANTLE_POWER" and juggernaut:
                    yield "check_enemy_defenses", 0
                    yield "random_enemy", juggernaut
            elif name == "LOOP_POWER" and queue:
                front = queue[0]
                kind = local(front)
                repeats = own[name]
                if repeats > 256:
                    raise UnknownTurn
                if kind in {"LIGHTNING_ORB", "GLASS_ORB"} or kind == "FROST_ORB" and juggernaut:
                    yield "check_enemy_defenses", 0
                if kind == "GLASS_ORB":
                    amount = glass_passive(front)
                for _ in range(repeats):
                    # Loop calls Passive directly, without the cable's extra trigger.
                    if kind == "GLASS_ORB":
                        yield kind, amount
                        if amount:
                            amount = max(0, late_focus, amount - 1)
                    elif kind == "LIGHTNING_ORB":
                        yield kind, lightning(3)
                    elif kind == "FROST_ORB":
                        yield from gain(max(0, 2 + late_focus))
                    elif kind not in {"DARK_ORB", "PLASMA_ORB"}:
                        raise UnknownTurn
                if kind == "GLASS_ORB":
                    glass_after_loop = amount
            elif name == "GOD_BYRD_POWER":
                yield "check_enemy_defenses", 0
                yield "all_enemies", number(row, "stacks")
        if juggernaut and ("SAI" in relics or own.get("COOLANT_POWER") and queue):
            yield "check_enemy_defenses", 0
            if own.get("COOLANT_POWER") and queue:
                yield "random_enemy", juggernaut
            if "SAI" in relics and required(stat(relics["SAI"], "Block")) > 0:
                yield "random_enemy", juggernaut
        if chip and queue:
            pulses = []
            for i, orb in enumerate(queue):
                kind = local(orb)
                if kind == "LIGHTNING_ORB":
                    damage = lightning(3)
                elif kind == "GLASS_ORB":
                    damage = glass_after_loop if i == 0 and glass_after_loop is not None else glass_passive(orb)
                elif kind == "FROST_ORB":
                    damage = juggernaut if 2 + late_focus > 0 else 0
                    kind = "random_enemy"
                elif kind in {"DARK_ORB", "PLASMA_ORB"}:
                    continue
                else:
                    raise UnknownTurn
                for _ in range(2 if i == 0 and "GOLD_PLATED_CABLES" in relics else 1):
                    if damage:
                        pulses.append((kind, damage))
                        if kind == "GLASS_ORB":
                            damage = max(0, late_focus, damage - 1)
            if pulses:
                yield "chip_damage_bound", sum(damage for _, damage in pulses)
                for pulse in pulses:
                    yield "chip_pulse", pulse

    ascension = number(player, "ascension")

    def replaced(ref, state):
        return state[5] != powers[ref].get("STOCK_POWER", 0)

    def kill_enemy(ref, state, stopped):
        stock = state[5]
        check_enemy_death(ref)
        stopped.add(ref)
        stopped.update(r for r in enemies if "RAVENOUS_POWER" in powers[r])
        if stock:
            # Stock creates a distinct monster. Debuffs, block and the interrupted
            # move belong to the dead instance. The replacement starts with Boot Up.
            base_hp = 80 if required(ascension) >= 8 else 70
            state[:] = [base_hp + (3 - stock) * 10, 0, 0, float("inf"), 0, stock - 1, 0]
        else:
            state[0] = 0

    def hit_enemy(ref, state, amount, stopped, *, bypass=False):
        before_block = state[1]
        effects = {} if replaced(ref, state) else powers[ref]
        dealt = hit_foe(state, min(amount, effects.get("HARD_TO_KILL_POWER", amount)), bypass=bypass)
        if state[0] == 0:
            kill_enemy(ref, state, stopped)
        elif dealt and "ASLEEP_POWER" in effects:
            # Damage wakes the Matriarch and removes its Plating before its move.
            stopped.add(ref)
        elif (dealt and any(state[0] <= effects.get(key, -1) for key in ("SHRIEK_POWER", "PLOW_POWER"))
              or before_block and not state[1] and "BURROWED_POWER" in effects):
            stopped.add(ref)

    def check_enemy_death(ref):
        if ((local(enemies[ref]) == "MAGI_KNIGHT" and "DAMPEN_POWER" in own) or
                (local(enemies[ref]) == "SPECTRAL_KNIGHT" and "HEX_POWER" in own) or
                (auto_powers or howls) and powers[ref].keys() & {"POSSESS_STRENGTH_POWER", "POSSESS_SPEED_POWER"} or
                powers[ref].keys() & (REPLACING_FOES - {"STOCK_POWER"}) or
                "STOCK_POWER" in powers[ref] and local(enemies[ref]) != "AXEBOT" or len(enemies) > 1 and
                (own.get("SURROUNDED_POWER") or any("CRAB_RAGE_POWER" in powers[r] for r in enemies if r != ref))):
            # Spawns, changes of facing, and Crab Rage can invalidate the displayed follow-up hits.
            raise UnknownTurn

    def enemy_damage(states, stopped, name, amount):
        if any(None in state for state in states):
            raise UnknownTurn
        living = [i for i, state in enumerate(states) if state[0] > 0]
        if name in {"LIGHTNING_ORB", "random_enemy", "lightning_evoke", "auto_one"}:
            targets = [(i,) for i in living]
        elif name == "DARK_ORB":
            weakest = min(states[i][0] for i in living)
            tied = [i for i in living if states[i][0] == weakest]
            if len(tied) > 1 and any(number(enemies[enemy_refs[i]], "position") is None for i in tied):
                raise UnknownTurn
            targets = [(min(tied, key=lambda i: enemies[enemy_refs[i]].get("position", 0)),)]
        elif name in {"GLASS_ORB", "all_enemies", "howl", "auto_all"}:
            targets = [living]
        else:
            raise UnknownTurn
        for group in targets:
            changed, skipped = list(states), set(stopped)
            for i in group:
                ref, foe = enemy_refs[i], list(states[i])
                generation = foe[5]
                if name == "howl" and replaced(ref, foe) and "VULNERABLE_POWER" in powers[ref]:
                    raise UnknownTurn
                if name in {"auto_one", "auto_all"}:
                    if replaced(ref, foe) and powers[ref].keys() - {"STOCK_POWER", "STRENGTH_POWER"}:
                        # Per-target card damage was displayed for the previous body.
                        raise UnknownTurn
                    damage, hits = amount[i]
                    for _ in range(hits):
                        hit_enemy(ref, foe, damage, skipped)
                        if foe[0] == 0 or foe[5] != generation:
                            break
                else:
                    hit_enemy(ref, foe, amount[i] if name == "howl" else amount, skipped)
                if foe[0] and foe[5] == generation and name == "lightning_evoke" and own.get("THUNDER_POWER"):
                    hit_enemy(ref, foe, own["THUNDER_POWER"], skipped)
                changed[i] = tuple(foe)
            yield tuple(changed), frozenset(skipped), 1 / len(targets)

    def enemy_turn(states, stopped, vitals):
        changed, stopped = [list(s) for s in states], set(stopped)
        initial_stocks = [s[5] for s in states]
        gambit = bool(own.get("THE_GAMBIT_POWER"))

        def react(i, amount, *, bypass=False):
            foe = changed[i]
            if foe[0] == 0:
                return
            if None in foe:
                raise UnknownTurn
            hit_enemy(enemy_refs[i], foe, amount, stopped, bypass=bypass)

        for i, ref in enumerate(enemy_refs):
            foe = changed[i]
            if foe[0] == 0 or replaced(ref, foe):
                continue
            if "BURROWED_POWER" not in powers[ref] or (ref in stopped and foe[1] == 0):
                foe[1] = 0
            foe[3] = powers[ref].get("HARDENED_SHELL_POWER", float("inf"))
            poison = powers[ref].get("POISON_POWER", 0)
            for n in range(min(poison, 1 + own.get("ACCELERANT_POWER", 0))):
                react(i, poison-n, bypass=True)
                if foe[5] != initial_stocks[i]:
                    break
        if not battle_over(changed) and any(s[0] and powers[r].get("SANDPIT_POWER") == 1 for r, s in zip(enemy_refs, changed)):
            # Native checks the countdown after poison, before attacks, and forces death past Fairy.
            return tuple(map(tuple, changed)), frozenset(stopped), vitals._replace(hp=0), False
        for i, ref in enumerate(enemy_refs):
            if battle_over(changed):
                break
            foe = changed[i]
            if local(enemies[ref]) == "QUEEN" and icons[ref] == {"Defend", "Buff"} and foe[0]:
                # If the Amalgam died this move immediately becomes Enrage.
                if any(s[0] and local(enemies[r]) == "TORCH_HEAD_AMALGAM" for s, r in zip(changed, enemy_refs)):
                    foe[1] += 20
                continue
            if foe[0] and local(enemies[ref]) == "AXEBOT" and foe[5] == initial_stocks[i] and (
                    replaced(ref, foe) or icons[ref] == {"Defend", "Buff"}):
                foe[1] += 15 if required(ascension) >= 9 else 10
                continue
            if ref in stopped:
                continue
            if ref == curse_caster and changed[i][0] and vitals.hp:
                # The curse awaits input inside TakeTurn, before enemy-side end hooks.
                return tuple(map(tuple, changed)), frozenset(stopped), vitals, True
            for damage in hits[ref]:
                if not vitals.hp or changed[i][0] == 0 or changed[i][5] != initial_stocks[i]:
                    break
                if own.get("THORNS_POWER"):
                    react(i, own["THORNS_POWER"])
                previous = vitals
                vitals, dealt = hurt(vitals, damage, attack=True)
                cuts = powers[ref].get("PAPER_CUTS_POWER", 0)
                if dealt and (cuts or gambit) and vitals.fairies != previous.fairies:
                    # The hit itself was lethal. Its death and after-damage callbacks interleave.
                    raise UnknownTurn
                if dealt and cuts and vitals.hp:
                    new_max = required(vitals.max_hp) - cuts
                    if vitals.hp > new_max:
                        if own.get("INFERNO_POWER"):
                            raise UnknownTurn
                        vitals, _ = hurt(vitals, vitals.hp - new_max, bypass=True)
                    vitals = vitals._replace(hp=min(vitals.hp, max(1, new_max)), max_hp=max(1, new_max))
                if dealt and gambit and vitals.hp:
                    gambit = False
                    vitals = instant_death(vitals)
                if not vitals.hp:
                    break
                osty_lost = previous.osty - vitals.osty
                if osty_lost and own.get("NECRO_MASTERY_POWER"):
                    for j in range(len(changed)):
                        react(j, osty_lost * own["NECRO_MASTERY_POWER"], bypass=True)
                for row in own_rows:
                    if changed[i][5] != initial_stocks[i]:
                        break
                    name = local(row)
                    if name == "REFLECT_POWER" and previous.block > vitals.block:
                        react(i, previous.block - vitals.block)
                    elif name == "FLAME_BARRIER_POWER":
                        react(i, number(row, "stacks"))
        for i, ref in enumerate(enemy_refs):
            foe = changed[i]
            if foe[0] == 0 or replaced(ref, foe):
                continue
            doom = powers[ref].get("DOOM_POWER", 0)
            if doom and required(foe[0]) <= doom:
                kill_enemy(ref, foe, stopped)
                if replaced(ref, foe):
                    continue
            # At the next player's start, shell and intangible have crossed one more boundary.
            foe[3] = powers[ref].get("HARDENED_SHELL_POWER", float("inf"))
            foe[4] = max(0, foe[4] - 1)
        return tuple(map(tuple, changed)), frozenset(stopped), vitals._replace(loss_left=loss_cap, tongue_ready=bool(tongue)), False

    def generate_shivs(card, piles):
        count = required(stat(card, "Cards"))
        # Native generated cards overflow to the discard pile when the hand is full.
        present = {c["ref"] for c in (*piles.hand, *piles.draw, *piles.discard)}
        for i in range(count):
            ref = ("generated_shiv", card["ref"], i)
            while ref in present:
                ref = (*ref, 0)
            present.add(ref)
            shiv = dict(ref=ref, content_id="CARD.SHIV", card_type="Attack", target_type="AnyEnemy",
                        cost=0, keywords=["Exhaust"], turn_end_in_hand=False, stats={"Damage": 4})
            if len(piles.hand) < 10:
                piles = piles._replace(hand=(*piles.hand, shiv))
            else:
                piles = piles._replace(discard=(*piles.discard, shiv))
        return piles

    def card_pile_results(card, piles, shield, *, selected=None, top_callback=False):
        name = local(card)
        if name in {"SURVIVOR", "HOLOGRAM"}:
            options = piles.hand if name == "SURVIVOR" else piles.discard
            choice = selected or (options[0] if len(options) == 1 else None)
            if choice is not None:
                if name == "SURVIVOR":
                    if not quiet_discard(choice, quiet_discard_names):
                        raise UnknownTurn
                    piles = piles.remove_from_hand(choice)._replace(discard=(*piles.discard, choice))
                elif len(piles.hand) < 10:
                    piles = piles._replace(hand=(*piles.hand, choice), discard=tuple(c for c in piles.discard if c is not choice))
        if name in SHIV_GENERATORS:
            piles = generate_shivs(card, piles)
        requested = 0
        if can_draw_on_play and len(piles.hand) < 10 and (len(piles.draw) > len(piles.prefix) or piles.discard):
            requested = required(swift_draws(card))
            if name in DRAW:
                requested += required(stat(card, "Cards"))
            elif name == "ESCAPE_PLAN":
                requested += 1
        if requested and not top_callback and not auto_powers and name != "ESCAPE_PLAN":
            remaining = [c for c in piles.draw if c not in piles.prefix] + list(piles.discard)
            if all(regular(c) and local(c) in quiet_draw and not c.get("turn_end_in_hand")
                   and "Ethereal" not in (c.get("keywords") or ()) for c in remaining):
                count = min(requested, 10-len(piles.hand), len(remaining))
                yield piles.finish_play(card)._replace(quiet_draw_count=count), shield, count, 1.0
                return
        for final, drawn, weight in piles.draw_options(requested, escape_draws):
            block_gained = shield
            if name == "ESCAPE_PLAN":
                block_gained = 0
                if drawn:
                    drawn_type = required(drawn[0].get("card_type"))
                    if drawn_type == "Skill":
                        block_gained = required(number(card, "displayed_block"))
            yield final.finish_play(card), block_gained, len(drawn), weight

    def automatic_plays(piles, powers_left, order=(), weight=1.0):
        if not powers_left or not piles.hand:
            yield piles, order, weight
            return
        if len(order) >= MAX_BRANCHES:
            raise UnknownTurn
        power = powers_left[0]
        eligible = [c for c in piles.hand if "Unplayable" not in (c.get("keywords") or ())
                    and (power == "SIMPLETON_POWER" or c.get("card_type") == "Attack")]
        if power == "SIMPLETON_POWER" and eligible:
            costs = [(999999999 if c.get("x_cost") else required(number(c, "cost")), c) for c in eligible]
            lowest = min(cost for cost, _ in costs)
            eligible = [c for cost, c in costs if cost == lowest]
        if not eligible:
            yield from automatic_plays(piles, tuple(p for p in powers_left if p != power), order, weight)
            return
        groups = defaultdict(list)
        for c in eligible:
            if local(c) not in AUTO_CARDS or not regular(c):
                raise UnknownTurn
            key = (local(c), c.get("upgrade_level"), c.get("displayed_block"), c.get("cost"), c.get("x_cost"),
                   str(c.get("stats")), str(c.get("public_previews")), tuple(c.get("keywords") or ()),
                   c.get("exhaust_on_next_play"), c.get("enchantment"), c.get("enchantment_block"), swift_draws(c))
            # For Invincible even identical copies occupy separate listener slots.
            groups[(key, c["ref"] if local(c) == "I_AM_INVINCIBLE" else None)].append(c)
        for copies in groups.values():
            c = copies[0]
            shield = required(number(c, "displayed_block")) if local(c) in AUTO_BLOCKS and local(c) != "ESCAPE_PLAN" else 0
            for final, shield, _, chance in card_pile_results(c, piles.remove_from_hand(c), shield):
                yield from automatic_plays(final, powers_left[1:], (*order, (c, shield)), weight * len(copies) / len(eligible) * chance)

    def shuffled_callbacks(initial, piles, previous):
        """Native captures hand, draw, then discard listeners before the automatic powers."""
        def listeners(pile):
            return tuple(c["ref"] for c in pile if local(c) == "I_AM_INVINCIBLE")

        in_draw = set(listeners(initial.draw)) - set(listeners(initial.prefix))
        original_hand = listeners(initial.hand)
        if previous is None and not hand_order_known and len(set(original_hand) & set(listeners(piles.draw))) > 1:
            raise UnknownTurn
        known = (*original_hand, *(ref for ref in piles.first_depleted if ref in in_draw))
        if previous is not None:
            known = known[known.index(previous) + 1:]
        reachable = (set(listeners(piles.draw)) - set(listeners(piles.prefix))) | set(listeners(piles.discard))
        discard = tuple(ref for ref in listeners(initial.discard) if ref in reachable)
        if len(discard) > 5:  # Six distinct listeners already exceed the 256-outcome budget.
            raise UnknownTurn
        probability = 1 / factorial(len(discard))
        # Only the multiset of the original discard is public. Under the same
        # equal-feasible-order convention as unknown tops each order is equally likely.
        for suffix in permutations(discard):
            yield (*known, *suffix), probability

    def invincible_sequences(initial, piles, order=(), weight=1.0, callbacks=None):
        remaining = [c for c in piles.draw if local(c) == "I_AM_INVINCIBLE" and c not in piles.prefix
                     and (callbacks is None or c["ref"] in callbacks)]
        if not remaining:
            yield piles, order, weight
            return
        if piles.first_depleted is not None and callbacks is None:
            # Once a shuffle decouples the current tops from listener order,
            # a callback which already missed its turn cannot fire later.
            for pending, chance in shuffled_callbacks(initial, piles, order[-1]["ref"] if order else None):
                yield from invincible_sequences(initial, piles, order, weight * chance, pending)
            return
        if len(order) >= MAX_BRANCHES:
            raise UnknownTurn
        tops = possible_top_cards(piles.draw, piles.memory, prefix=piles.prefix)
        if not tops:
            raise UnknownTurn
        triggers = [c for c in tops if local(c) == "I_AM_INVINCIBLE" and (callbacks is None or c["ref"] in callbacks)]
        if len(triggers) < len(tops):
            yield piles, order, weight * (len(tops) - len(triggers)) / len(tops)
        for c in triggers:
            if not regular(c):
                raise UnknownTurn
            # Native moves this instance into play before its enchantment draws.
            off_top = piles._replace(prefix=(*piles.prefix, c))
            for final, _, _, chance in card_pile_results(c, off_top, 0, top_callback=True):
                new_order = (*order, c)
                probability = weight * chance / len(tops)
                pending = None if callbacks is None else callbacks[callbacks.index(c["ref"]) + 1:]
                yield from invincible_sequences(initial, final, new_order, probability, pending)

    def ending(piles):
        if not healthy:
            return dict.fromkeys(ENDING)
        stacks = {local(row): own[local(row)] for row in auto_powers}
        if sum(stacks.values()) > 256:
            return dict.fromkeys(ENDING)
        powers_left = tuple(name for name, amount in stacks.items() for _ in range(amount))
        if active_card and powers_left:
            phase = active_card.get("resolving_post_play")
            if phase is None:
                return dict.fromkeys(ENDING)
            if phase:
                if sum(local(c) == "I_AM_INVINCIBLE" for c in (*piles.hand, *piles.draw, *piles.discard)) > 1:
                    # A selection during an already-running automatic power lacks
                    # the original pile membership of the captured card listeners.
                    return dict.fromkeys(ENDING)
                remaining = number(active_card, "remaining_auto_plays")
                if remaining is None and len(powers_left) == 1:
                    remaining = 0
                if not isinstance(remaining, int) or not 0 <= remaining < len(powers_left):
                    return dict.fromkeys(ENDING)
                powers_left = powers_left[len(powers_left)-remaining:]
        outcomes = []
        try:
            piles = piles._replace(first_depleted=None)
            for final, order, chance in automatic_plays(piles, powers_left):
                for final_piles, top, weight in invincible_sequences(piles, final):
                    if len(outcomes) >= MAX_BRANCHES:
                        raise UnknownTurn
                    result = settle(final_piles.quiet_draw_count, final_piles.hand, order, top)
                    if result["end_hp_mean"] is None:
                        raise UnknownTurn
                    outcomes.append((chance * weight, result))
        except UnknownTurn:
            return dict.fromkeys(ENDING)
        return combine_endings(outcomes)

    def instant_death(vitals):
        if vitals.fairies:
            return vitals._replace(hp=max(1, required(vitals.max_hp) * 3 // 10), fairies=vitals.fairies - 1)
        return vitals._replace(hp=0)

    def settlement_events(draws, kept, automatic, top_plays):
        stream = events(draws, kept, automatic, top_plays)
        if len(enemies) < 2 or not (orbs or "FORGOTTEN_SOUL" in relics or own.get("JUGGERNAUT_POWER")):
            return stream
        # If even concentrating every possible pulse and retaliation on one foe
        # cannot kill or interrupt it, who received the pulses cannot affect HP.
        # Keep the ordinary path for reactive powers, target choices, or side effects.
        inert = {"STRENGTH_POWER", "WEAK_POWER", "VULNERABLE_POWER", "ARTIFACT_POWER"}
        if (any(powers[r].keys() - inert for r in enemies)
                or own.keys() & {"INFERNO_POWER", "NECRO_MASTERY_POWER"}):
            return stream
        try:
            sequence = list(stream)
        except UnknownTurn:
            # An earlier victory or death may make a later unknown event unreachable.
            return events(draws, kept, automatic, top_plays)
        pulses = {"random_enemy", "LIGHTNING_ORB", "GLASS_ORB", "all_enemies"}
        quiet = {"enemy_turn", "extra_turn", "gain_block", "hurt", "lose_hp", "player_doom",
                 "next_turn_hp_loss", "PLASMA_ORB", "chip_damage_bound", "check_enemy_defenses"}
        maximum = 0
        for name, amount in sequence:
            if name == "chip_pulse":
                name, amount = amount
            if name in pulses and amount is not None:
                maximum += amount
            elif name not in quiet:
                return sequence
        retaliation = own.get("THORNS_POWER", 0) + own.get("FLAME_BARRIER_POWER", 0)
        for ref, damages in hits.items():
            bound = maximum + retaliation * len(damages)
            if own.get("REFLECT_POWER"):
                bound += sum(damages)
            if required(number(enemies[ref], "hp")) <= bound:
                return sequence
        ignored = pulses | {"chip_pulse", "chip_damage_bound", "check_enemy_defenses"}
        return (event for event in sequence if event[0] not in ignored)

    def settle(draws, kept, automatic, top_plays):
        def fixed_hp(vit, before):
            return dict(end_hp=vit, end_hp_loss=hp-vit, end_block_before_attacks=before,
                        end_hp_min=vit, end_hp_max=vit, end_hp_mean=vit)

        states = tuple(tuple(foe_state(r)) for r in enemy_refs)
        fairies = sum(local(p) == "FAIRY_IN_A_BOTTLE" for p in by_type["potion"])
        vitals = Vitals(hp, limit, block, guards["MONSTER.WUPPY"], guards["MONSTER.OSTY"],
                        own.get("BUFFER_POWER", 0), fairies, loss_left, bool(tongue_ready), chip_ready, False)
        branches = {(states, frozenset(), vitals, None): 1.0}
        results = []
        try:
            for event, payload in settlement_events(draws, kept, automatic, top_plays):
                following = defaultdict(float)
                for branch, weight in branches.items():
                    states, stopped, vitals, before = branch
                    if not vitals.hp or battle_over(states):
                        following[branch] += weight
                        continue
                    name, amount = event, required(payload)
                    if name == "chip_pulse":
                        if not vitals.chip_ready:
                            following[branch] += weight
                            continue
                        name, amount = amount
                    elif name == "clay_retaliation":
                        if not vitals.clay_ready:
                            following[branch] += weight
                            continue
                        if before is not None and any(st[0] and not defenses_known(ref) for ref, st in zip(enemy_refs, states)):
                            raise UnknownTurn
                        name = "random_enemy"
                    effect = name
                    if name == "gain_block":
                        vitals = vitals._replace(block=vitals.block + amount)
                    elif name == "check_enemy_defenses":
                        if before is not None and any(st[0] and not defenses_known(ref) for ref, st in zip(enemy_refs, states)):
                            raise UnknownTurn
                    elif name == "chip_damage_bound":
                        if all(st[0] == 0 or required(st[0]) > amount for st in states):
                            vitals = vitals._replace(chip_ready=False)
                        elif vitals.chip_ready is None or (vitals.chip_ready and before is not None and
                                any(st[0] and not defenses_known(ref) for ref, st in zip(enemy_refs, states))):
                            raise UnknownTurn
                    elif name == "player_doom":
                        if vitals.hp <= amount:
                            vitals = instant_death(vitals)
                    elif name == "enemy_turn":
                        before = vitals.block
                        states, stopped, vitals, awaiting_curse = enemy_turn(states, stopped, vitals)
                        if awaiting_curse:
                            results.append((weight, fixed_hp(vitals.hp, before)))
                            continue
                    elif name == "extra_turn":
                        # A new player turn resets shell and the player's damage allowance.
                        # The enemy keeps its block, poison, Doom and Intangible.
                        states = tuple((*s[:3], powers[r].get("HARDENED_SHELL_POWER", float("inf")), *s[4:])
                                       for s, r in zip(states, enemy_refs))
                        vitals = vitals._replace(loss_left=loss_cap, tongue_ready=bool(tongue))
                    elif name != "PLASMA_ORB":
                        if name in {"hurt", "constrict", "lose_hp", "next_turn_hp_loss"}:
                            if name == "constrict" and any(s[0] == 0 for s in states):
                                appliers = [i for i, ref in enumerate(enemy_refs)
                                            if local(enemies[ref]) == "SLITHERING_STRANGLER"]
                                if len(appliers) != 1:
                                    raise UnknownTurn
                                if states[appliers[0]][0] == 0:
                                    following[branch] += weight
                                    continue
                            enemy_acted = name == "next_turn_hp_loss" and before is not None
                            vitals, dealt = hurt(vitals, amount, bypass=name in {"lose_hp", "next_turn_hp_loss"},
                                                 next_turn=enemy_acted, previous_turn=name != "next_turn_hp_loss")
                            if not dealt or not vitals.hp or not own.get("INFERNO_POWER"):
                                following[states, stopped, vitals, before] += weight
                                continue
                            if enemy_acted and any(st[0] and not defenses_known(ref) for ref, st in zip(enemy_refs, states)):
                                raise UnknownTurn
                            effect, amount = "all_enemies", own["INFERNO_POWER"]
                        elif name == "parry":
                            if vitals.block < required(stat(amount, "Block")):
                                following[branch] += weight
                                continue
                            effect, amount = "random_enemy", required(stat(amount, "Damage"))
                        for changed, skipped, prob in enemy_damage(states, stopped, effect, amount):
                            following[changed, skipped, vitals, before] += weight * prob
                        continue
                    following[states, stopped, vitals, before] += weight
                if len(following) > MAX_BRANCHES:
                    raise UnknownTurn
                branches = following
                if all(not v.hp or battle_over(st) for st, _, v, _ in branches):
                    break
        except UnknownTurn:
            return dict.fromkeys(ENDING)
        for (states, _, vitals, before), weight in branches.items():
            vit = vitals.hp
            result = victory(vit, vitals.max_hp) if vit and battle_over(states) else fixed_hp(vit, before)
            results.append((weight, result))
        return combine_endings(results)

    def combine_endings(results):
        if len(results) == 1:
            return results[0][1]
        if any(result["end_hp_mean"] is None for _, result in results):
            return dict.fromkeys(ENDING)
        blocks = {result["end_block_before_attacks"] for _, result in results}
        low, high = min(r["end_hp_min"] for _, r in results), max(r["end_hp_max"] for _, r in results)
        # Equal outcomes have an exact mean even when the probabilities are repeating fractions.
        mean = low if low == high else fsum(w * r["end_hp_mean"] for w, r in results) / fsum(w for w, _ in results)
        return dict(end_hp=low if low == high else None, end_hp_loss=hp-low if low == high else None,
                    end_block_before_attacks=blocks.pop() if len(blocks) == 1 else None,
                    end_hp_min=low, end_hp_max=high, end_hp_mean=mean)

    def current_selection():
        refs = selection.get("selected_refs") or []
        if len(refs) > 1 or refs and refs[0] not in choices:
            return dict.fromkeys(ENDING)
        selected = choices.get(refs[0]) if refs else None
        outcomes = []
        try:
            for piles, _, _, weight in card_pile_results(active_card, piles_now, 0, selected=selected):
                if len(outcomes) >= MAX_BRANCHES:
                    raise UnknownTurn
                outcomes.append((weight, ending(piles)))
        except UnknownTurn:
            return dict.fromkeys(ENDING)
        return combine_endings(outcomes)

    def direct_draw(card, resolving):
        name = local(card)
        size = len(hand) if resolving else len(hand) - 1
        available = len(pool)
        if name == "SURVIVOR" and size:
            size -= 1
            available += 1
        elif name == "HOLOGRAM" and discard_pile and size < 10:
            size += 1
            available -= 1
        if name in SHIV_GENERATORS:
            generated = stat(card, "Cards")
            if generated is None:
                return None
            available += max(0, size + generated - 10)
            size += generated
        sadness = sum(local(c) == "SADNESS" for c in hand.values()) if name == "OPTIMISM" else 0
        size -= sadness
        if not can_draw_on_play or size >= 10 or not available:
            return 0
        count = stat(card, "Cards") if name in DRAW else int(name == "ESCAPE_PLAN")
        if name == "TRICK_SHOT":
            arrows = number(player, "available_arrows")
            count = None if arrows is None else stat(card, "Cards") if arrows else 0
        elif name == "OPTIMISM":
            if sadness and ("CHARONS_ASHES" in relics or "JUGGERNAUT_POWER" in own or
                           any(not regular(c) for c in hand.values() if local(c) == "SADNESS")):
                return None
            count = sadness
        swift = swift_draws(card)
        return None if count is None or swift is None else min(count + swift, 10-size, available)

    def plasma_energy(name):
        if name not in {"ZAP", "DUALCAST"} or not orbs or local(orbs[0]) != "PLASMA_ORB":
            return 0
        if name == "ZAP":
            slots = by_type["orb_slots"]
            capacity = number(slots[0], "capacity") if len(slots) == 1 else None
            if capacity is None or capacity < len(orbs):
                return None
            if capacity != len(orbs):
                return 0
        gain = stat(orbs[0], "evoke")
        return None if gain is None else gain * (2 if name == "DUALCAST" else 1)

    def after_card(card, action):
        result = {}
        name = local(card)
        current_card = revision == ALPHA_GAME and name in {"TWIN_SHOT", "TRICK_SHOT", "OPTIMISM"}
        if (name not in SIMPLE and not current_card) or not regular(card) or not relics.keys() <= RELICS or not own.keys() <= PLAYER_POWERS:
            return result
        cost = number(card, "cost")
        if cost is not None and energy is not None and not card.get("x_cost"):
            result["remaining_energy"] = max(0, energy-cost)
        if card.get("x_cost") and energy is not None:
            # The attack may receive bonus X, but only the energy actually available is spent.
            result["remaining_energy"] = 0 if not card.get("modifiers") else None
        if result.get("remaining_energy") is not None and "energy" in CARD_STEPS.get(name, ()):
            gain = stat(card, "Energy")
            result["remaining_energy"] = None if gain is None else result["remaining_energy"] + gain
        if name in {"ZAP", "DUALCAST"} and result.get("remaining_energy") is not None:
            gain = plasma_energy(name)
            result["remaining_energy"] = None if gain is None else result["remaining_energy"] + gain
        awaiting_choice = name == "SURVIVOR" and len(hand) > 2 or name == "HOLOGRAM" and len(discard_pile) > 1
        result["cards_drawn"] = 0 if awaiting_choice else direct_draw(card, resolving=False)
        if name == "SURVIVOR":
            result["pending_discard"] = awaiting_choice
        if name in SHIV_GENERATORS:
            result["cards_generated"] = stat(card, "Cards")
        if name in BLOCK or card.get("enchantment") == "ENCHANTMENT.ADROIT":
            shield = number(card, "displayed_block") if name in BLOCK else 0
            if name == "CHO_LIMBS" and shield is not None:
                shield *= 2
            if name == "ESCAPE_PLAN":
                if result["cards_drawn"] == 0:
                    shield = 0
                else:
                    tops = possible_top_cards(draw_pile, piles_now.memory) if draw_pile else discard_pile.values()
                    types = {c.get("card_type") for c in tops}
                    if not types or None in types or "Skill" in types and len(types) > 1:
                        shield = None
                    elif "Skill" not in types:
                        shield = 0
            if card.get("enchantment") == "ENCHANTMENT.ADROIT" and not awaiting_choice:
                extra = number(card, "enchantment_block")
                shield = shield + extra if shield is not None and extra is not None else None
            result["block_gained"] = shield
        if name in ATTACKS or name in {"TWIN_SHOT", "TRICK_SHOT"}:
            result["target_killed"] = None
            previews = action.get("public_previews") or []
            # A lethal hit can finish combat before a draw printed after the attack.
            draws = result["cards_drawn"]
            if draws and (len(enemies) == 1 or card.get("target_type") != "AnyEnemy"):
                result["cards_drawn"] = None
            if not previews:
                return result
            killed = {}
            for p in previews:
                refs = p.get("target_refs", ())
                if len(refs) != 1 or refs[0] not in enemies or p.get("hit_scope") != "guaranteed":
                    return result
                ref = refs[0]
                n, damage = number(p, "hits"), number(p, "damage")
                foe = enemies[ref]
                state = foe_state(ref)
                if (local(foe) not in DIRECT_ENEMIES or not visible_hp(ref) or None in state or not isinstance(n, int)
                    or damage is None or not powers[ref].keys() <= FOE_POWERS or "THORNS_POWER" in powers[ref]):
                    return result
                for _ in range(n):
                    hit_foe(state, damage)
                    if state[0] == 0:
                        break
                killed[ref] = state[0] == 0
                if own.get("YAH_POWER") and "IMPALED_POWER" in powers[ref]:
                    result["remaining_energy"] = None
            if len(killed) == 1:
                result["target_killed"] = next(iter(killed.values()))
            result["cards_drawn"] = 0 if killed.keys() == enemies.keys() and all(killed.values()) else draws
        return result

    def after_potion(potion, action):
        result = {}
        name = local(potion)
        if not relics.keys() <= RELICS or not own.keys() <= PLAYER_POWERS:
            return result
        gain = 0
        if name in {"BLOCK_POTION", "FORTIFIER"}:
            extra = stat(potion, "Block")
            if name == "FORTIFIER":
                extra = None if block is None else 2 * block
            multiplier = own.get("SHADOWMELD_POWER", 0)
            if extra is not None and multiplier is not None:
                result["block_gained"] = extra * 2 ** multiplier
        elif name == "ENERGY_POTION":
            gain = stat(potion, "Energy")
        elif name in {"BLOOD_POTION", "AMBERGRIS"}:
            limit, percent = number(player, "max_hp"), stat(potion, "HealPercent")
            if limit is None or percent is None or hp is None:
                return result
            result["hp_healed"] = min(limit - hp, int(limit * percent / 100))
        elif name in {"FIRE_POTION", "POTION_SHAPED_ROCK", "EXPLOSIVE_AMPOULE"}:
            targets = list(enemies) if name == "EXPLOSIVE_AMPOULE" else action.get("target_refs", [])
            damage = stat(potion, "Damage")
            if damage is None or not targets or not set(targets) <= enemies.keys():
                return result
            if len(targets) == 1:
                ref = targets[0]
                foe = foe_state(ref)
                if (None not in foe and visible_hp(ref) and local(enemies[ref]) in DIRECT_ENEMIES
                        and powers[ref].keys() <= FOE_POWERS):
                    hit_foe(foe, damage)
                    result["target_killed"] = foe[0] == 0
        else:
            return result
        result["cards_drawn"] = 0
        result["remaining_energy"] = energy + gain if energy is not None and gain is not None else None
        return result

    now = current_selection() if selecting else ending(piles_now)
    belt = {p["ref"]: p for p in by_type["potion"] if "ref" in p}
    actions = []
    for action in bank:
        verb = action.get("verb")
        refs = action.get("source_refs") or []
        source = refs[0] if len(refs) == 1 else None
        if verb == "PLAY_CARD" and source in hand:
            effects = after_card(hand[source], action)
        elif verb == "USE_POTION" and source in belt:
            effects = after_potion(belt[source], action)
        elif selecting and verb == "FINISH_SELECTION" and (len(selection.get("selected_refs") or []) == 1 or len(choices) == 1):
            # SELECT_ONE only buffers the choice. Confirmation resumes the card's callbacks.
            effects = dict(remaining_energy=energy, cards_drawn=direct_draw(active_card, resolving=True))
            if active_card.get("enchantment") == "ENCHANTMENT.ADROIT":
                effects["block_gained"] = number(active_card, "enchantment_block")
        else:
            effects = {}
        actions.append(dict(action, **effects) if effects else action)
    return now, actions


def quiet_discard(card, names=QUIET_DISCARD):
    return local(card) in names and regular(card) and "Sly" not in (card.get("keywords") or [])


def hit_foe(state, amount, *, bypass=False):
    """Apply intangible, block, hardened shell and slippery to a single native hit."""
    if state[4]:
        amount = min(amount, 1)
    absorbed = 0 if bypass else min(amount, state[1])
    state[1] -= absorbed
    dealt = min(amount - absorbed, state[3])
    if dealt and state[6]:
        state[6] -= 1
        return 0
    if dealt and state[2]:
        dealt = min(dealt, 1)
        state[2] -= 1
    state[3] -= dealt
    state[0] = max(0, state[0] - dealt)
    return dealt
