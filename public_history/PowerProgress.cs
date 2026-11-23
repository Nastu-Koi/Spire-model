using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands.Builders;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Afflictions;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.ValueProps;

namespace Spire.PublicHistory;

public static partial class NativeHistory
{
    // Entries start at application or at a witnessed reset. Attaching mid-turn
    // does not supply the missing prefix of an instance's counter.
    private sealed class TurnProgress { public int Count; }
    private static readonly ConditionalWeakTable<PowerModel, TurnProgress> Progress = new();

    private static void SetProgress(PowerModel power, int count)
    {
        lock (Gate) Progress.GetOrCreateValue(power).Count = count;
    }

    private static void ProgressApplied(PowerModel __instance, decimal amount)
    {
        if (amount != 0 && __instance is (ChainsOfBindingPower or PaleBlueDotPower or
            DarkEmbracePower or HellraiserPower or SkittishPower))
            SetProgress(__instance, 0);
    }

    private static void OwnerTurnEnded(PowerModel __instance, IEnumerable<Creature> participants)
    {
        if (participants.Contains(__instance.Owner)) SetProgress(__instance, 0);
    }

    private static void BoundPlayed(ChainsOfBindingPower __instance, CardPlay cardPlay)
    {
        var card = cardPlay.Card;
        if (!card.IsDupe && card.Owner.Creature == __instance.Owner && card.Affliction is Bound)
            SetProgress(__instance, 1);
    }

    private static void PaleBlueDotPlayed(PaleBlueDotPower __instance, CardPlay cardPlay)
    {
        if (cardPlay.Player == __instance.Owner.Player && __instance.DisplayAmount == 0)
            SetProgress(__instance, 1);
    }

    private static void EtherealExhausted(DarkEmbracePower __instance, CardModel card, bool causedByEthereal)
    {
        if (!causedByEthereal || card.Owner.Creature != __instance.Owner) return;
        lock (Gate)
            if (Progress.TryGetValue(__instance, out var progress)) progress.Count++;
    }

    private static void StrikeDrawn(HellraiserPower __instance, CardModel card)
    {
        if (card.Owner.Creature != __instance.Owner || !card.Tags.Contains(CardTag.Strike)) return;
        if (__instance.Owner.CombatState!.HittableEnemies.All(c => c.HpDisplay.IsInfinite()))
        {
            lock (Gate)
                if (Progress.TryGetValue(__instance, out var progress))
                    progress.Count = Math.Min(9, progress.Count + 1);
        }
        else SetProgress(__instance, 0);
    }

    private static void SkittishHit(SkittishPower __instance, AttackCommand command)
    {
        if (!command.DamageProps.HasFlag(ValueProp.Move) || command.ModelSource is not CardModel) return;
        var first = command.Results.SelectMany(hits => hits).FirstOrDefault(hit => hit.Receiver == __instance.Owner);
        if (first is { UnblockedDamage: not 0 }) SetProgress(__instance, 1);
    }

    private static void SkittishSideEnded(SkittishPower __instance, CombatSide side)
    {
        if (side != __instance.Owner.Side) SetProgress(__instance, 0);
    }

    public static Dictionary<string, object>? PowerProgress(PowerModel power)
    {
        lock (Gate)
        {
            if (power is SurroundedPower surround) return new() { ["facing"] = surround.Facing.ToString() };
            if (power is NightmarePower nightmare)
                return new() { ["saved_card"] = Nightmares.TryGetValue(nightmare, out var card)
                    ? (object)new[] { card } : new { known = false } };
            if (!Progress.TryGetValue(power, out var progress)) return null;
            return power switch
            {
                DarkEmbracePower => new() { ["count"] = progress.Count },
                HellraiserPower => new() { ["remaining"] = 9 - progress.Count },
                _ => new() { ["used"] = progress.Count != 0 }
            };
        }
    }
}
