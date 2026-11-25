"""Export version-pinned public rule classifications from decompiled game models."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from collections import defaultdict

from main.encoding.behavior import ALPHA_GAMES
from scripts.export_monster_behaviors import arguments, block

METHOD = re.compile(r"^\s*(?:public|protected|internal) override (?:async )?[^\n=;{}]+?\s+(\w+)\(", re.M)
INACTIVE = {
    "AfterObtained", "BeforeCombatStart", "AfterCombatEnd", "AfterCombatVictory", "AfterCombatVictoryEarly",
    "AfterRoomEntered", "BeforeRoomEntered", "AfterCloned", "AfterActEntered", "IsAllowedInternal",
    "TryModifyCardRewardOptionsLate", "TryModifyRestSiteOptions", "TryModifyRewards",
    "ModifyExtraRestSiteHealText", "ModifyMerchantCardCreationResults", "TryModifyCardBeingAddedToDeck",
    "ModifyMerchantPrice", "AfterModifyingCardRewardOptions", "TryModifyRestSiteHealRewards", "AfterRestSiteHeal",
    "ModifyUnknownMapPointRoomTypes", "IsAllowedAtNeow", "AfterModifyingRewards", "ModifyCardRewardCreationOptions",
    "TryModifyCardRewardAlternatives", "ModifyMaxEnergy", "ShouldRefillMerchantEntry",
}

# ilspy's method indentation delimits OnPlay, including nested callbacks. Every
# statement must match before a card can use the straight-line turn evaluator.
ON_PLAY = re.compile(r"override async Task OnPlay\([^\n]+\)\n\t\{\n(.*?)\n\t\}", re.S)
SIMPLE_ATTACK = re.compile(
    r"await DamageCmd\.Attack\(base\.DynamicVars\.(?:CalculatedDamage|Damage\.BaseValue)\)"
    r"(?=[^;]*\.FromCard\(this, cardPlay\))(?=[^;]*\.Targeting(?:\(cardPlay.Target\)|AllOpponents\(base.CombatState\)))"
    r"(?:\.(?:FromCard|Targeting|TargetingAllOpponents|WithHitCount|WithHitFx|WithAttackerAnim|WithHitVfxSpawnedAtBase|OnlyPlayAnimOnce)"
    r"\([^;{}]*?\))+\s*\.Execute\(choiceContext\)"
)
SIMPLE_OPERATIONS = {
    "block": "await CreatureCmd.GainBlock(base.Owner.Creature, base.DynamicVars.Block, cardPlay)",
    "draw": "await CardPileCmd.Draw(choiceContext, base.DynamicVars.Cards.BaseValue, base.Owner)",
    "energy": "await PlayerCmd.GainEnergy(base.DynamicVars.Energy.BaseValue, base.Owner)",
    "stun": "await CreatureCmd.Stun(cardPlay.Target)",
}


def displayed_attack_moves(root):
    """Certify whole public icon groups without consulting a live monster's move ID."""
    catalog = {}
    cosmetic = {"GenerateMoveStateMachine", "GenerateAnimator", "ShouldShowMoveInBestiary",
                "SetupSkins", "BeforeAnimPlayedInCompendium", "PlayDeathVfx"}
    for path in sorted((root / "MegaCrit.Sts2.Core.Models.Monsters").glob("*.cs")):
        src = path.read_text()
        if not re.search(r"class \w+ : MonsterModel\b", src) or set(METHOD.findall(src)) - cosmetic:
            continue
        constants = set(re.findall(r"\bconst int (\w+) = \d+;", src))
        constants.update(re.findall(
            r"\bint (\w+) => (?:\d+|AscensionHelper.GetValueIfAscension\(AscensionLevel\.\w+, \d+, \d+\));", src))
        groups = defaultdict(list)
        for ctor in re.finditer(r"new MoveState\(", src):
            args = arguments(block(src, ctor.end() - 1)[0])
            if len(args) < 3:
                break
            intents = [re.fullmatch(r"new (\w+)Intent\((.*)\)", arg, re.S) for arg in args[2:]]
            if not all(intents):
                break
            icons = [i[1] for i in intents]
            attacks = [i for i in intents if i[1] in {"SingleAttack", "MultiAttack"}]
            signature = tuple(sorted("Attack" if icon in {"SingleAttack", "MultiAttack"} else icon for icon in icons))
            certain = False
            method = re.search(r"\bTask " + re.escape(args[1]) + r"\([^)]*\)\s*\{", src)
            if method and len(attacks) == 1 and len(intents) == 1:
                body = block(src, method.end() - 1)[0]
                commands = [re.sub(r"\s+", " ", step.strip()).replace(" .", ".")
                            for step in body.strip().rstrip(";").split(";")]
                # Restrict to a single attack command with the same publicly
                # displayed damage and repeats, plus optional animation/sound.
                combat = [step for step in commands if not re.fullmatch(
                    r'(?:await CreatureCmd.TriggerAnim\(base.Creature, [^;{}]+|SfxCmd.Play\("[^"]+")\)', step)]
                values = arguments(attacks[0][2])
                if len(combat) == 1 and all(v.isdigit() or v in constants for v in values):
                    attack = combat[0]
                    certain = (attack.startswith("await DamageCmd.Attack(" + values[0] + ").")
                               and ".FromMonster(this)" in attack and attack.endswith(".Execute(null)")
                               and (len(values) == 1 and ".WithHitCount(" not in attack or
                                    len(values) == 2 and ".WithHitCount(" + values[1] + ")" in attack)
                               and set(re.findall(r"\.(\w+)\(", attack)) <=
                               {"Attack", "WithHitCount", "FromMonster", "WithAttackerAnim", "WithAttackerFx",
                                "WithHitFx", "WithWaitBeforeHit", "OnlyPlayAnimOnce", "Execute"})
            groups[signature].append(certain)
        else:
            if groups.get(("Attack",)) and all(groups["Attack",]):
                catalog[re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", path.stem).upper()] = ["Attack"]
    return catalog


def card_rules(root):
    straight, single, quiet, automatic, late_draw = {}, [], [], [], []
    for path in sorted((root / "MegaCrit.Sts2.Core.Models.Cards").glob("*.cs")):
        src = path.read_text()
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", path.stem).upper()
        if not re.search(r"\bclass " + path.stem + r" : CardModel\b", src):
            continue
        callbacks = set(METHOD.findall(src)) - {"OnPlay", "OnUpgrade", "AfterDowngraded"}
        if not callbacks and not any(x in src for x in ("HasTurnEndInHandEffect", "CardKeyword.Sly")):
            quiet.append(name)
        elif callbacks.isdisjoint({"AfterCardDrawn", "AfterShuffle", "AfterCardChangedPiles",
                                   "AfterPreventingDraw", "ModifyShuffleOrder", "ShouldDraw"}):
            late_draw.append(name)
        body = ON_PLAY.search(src)
        if not body:
            continue
        body = body[1]
        # A single unconditional native command can have independent on-play
        # effects. Its displayed hit count applies only to that direct attack.
        first = body.partition("\n\t\tawait DamageCmd.Attack(")
        if body.startswith("\t\tawait DamageCmd.Attack("):
            first = ("", "DamageCmd.Attack(", body)
        if (first[1] and body.count("DamageCmd.Attack(") == 1 and ".WithHitCount(" not in body
                and "return" not in first[0] and "goto " not in body and ".Execute(choiceContext)" in body
                and "TargetingRandom" not in body):
            single.append(name)
        if callbacks:
            continue
        steps = []
        for step in body.strip().rstrip(";").split(";"):
            step = re.sub(r"\s+", " ", step.strip()).replace(" .", ".")
            if (step == 'ArgumentNullException.ThrowIfNull(cardPlay.Target, "cardPlay.Target")'
                    or re.fullmatch(r"await CreatureCmd.TriggerAnim\(base.Owner.Creature, [^{};]+\)", step)
                    or re.fullmatch(r'SfxCmd.Play\("[^"]+"\)', step)):
                continue
            op = next((k for k, v in SIMPLE_OPERATIONS.items() if step == v), None)
            if SIMPLE_ATTACK.fullmatch(step):
                op = "attack"
            if op is None:
                break
            steps.append(op)
        else:
            if steps and len(steps) == len(set(steps)) and "stun" not in steps[:-1]:
                straight[name] = steps
                # After an earlier automatic play, a snapshot's hand-dependent
                # damage or repeat count could already be stale. Admit fixed
                # base damage and fixed native hit counts only.
                stable_attack = (steps in (["attack"], ["attack", "draw"])
                                 and "Attack(base.DynamicVars.Damage.BaseValue)" in body
                                 and (".WithHitCount(" not in body or
                                      ".WithHitCount(base.DynamicVars.HitCount.IntValue)" in body))
                if (stable_attack or steps in (["block"], ["block", "draw"], ["draw"], ["energy"])) and not any(
                        tag in src for tag in ("IsPlayable", "CanPlay", "CardTag.Shoot", "CardTag.OstyAttack", "CostsX")):
                    automatic.append(name)
    return dict(single_attack=sorted(single), simple_cards=straight, quiet_in_pile=sorted(quiet),
                automatic_cards=sorted(automatic), quiet_after_hand_flush=sorted(late_draw))


def export(root, dll):
    revision = hashlib.sha256(dll.read_bytes()).hexdigest()
    if revision not in ALPHA_GAMES:
        raise ValueError("The preview catalog requires the a verified game assembly")
    relics = []
    for path in sorted((root / "MegaCrit.Sts2.Core.Models.Relics").glob("*.cs")):
        source = path.read_text()
        # Derived model classes can inherit additional gameplay hooks.
        if re.search(r"\bclass " + path.stem + r" : RelicModel\b", source) and set(METHOD.findall(source)) <= INACTIVE:
            relics.append(re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", path.stem).upper())
    if not relics or "GOLDEN_PEARL" not in relics or "TUNGSTEN_ROD" in relics:
        raise ValueError("Relic source tree or method signatures changed")
    # The first reward decision also observes end-of-combat callbacks. Only
    # audited callbacks that preserve HP and the other victory listeners are quiet there.
    checked = {"FISHING_ROD", "PUMPKIN_CANDLE", "WAR_HAMMER", "WONGOS_MYSTERY_TICKET"}
    ending_hooks = {"AfterCombatEnd", "AfterCombatVictory", "AfterCombatVictoryEarly"}
    active_at_victory = []
    for path in sorted((root / "MegaCrit.Sts2.Core.Models.Relics").glob("*.cs")):
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", path.stem).upper()
        if name in relics and name not in checked and ending_hooks.intersection(METHOD.findall(path.read_text())):
            active_at_victory.append(name)
    return dict(assembly=revision, quiet_relics=sorted(relics), victory_callbacks=sorted(active_at_victory),
                displayed_attack_moves=displayed_attack_moves(root), **card_rules(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.source, args.assembly), indent=2) + "\n")
