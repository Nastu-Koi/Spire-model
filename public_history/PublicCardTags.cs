using System;
using System.Collections.Generic;
using System.Collections;
using System.Linq;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;

namespace Spire.PublicHistory;

public static class PublicCardTags
{
    // Read tags from the loaded game. The archived v0.111 adapter also compiles this file.
    private static readonly string[] Names = { "Wah", "Cho", "Ki" };
    private static readonly CardTag[] Tags = Names.Where(s => Enum.TryParse<CardTag>(s, out _))
        .Select(Enum.Parse<CardTag>).ToArray();
    private static readonly string[][] Labels = Enumerable.Range(0, 8)
        .Select(mask => mask == 0 ? new[] { "None" } :
            Names.Where((_, i) => (mask & (1 << i)) != 0).ToArray()).ToArray();

    public static string[] Families(CardModel card)
    {
        bool strike = card.Tags.Contains(CardTag.Strike);
        bool defend = card.Tags.Contains(CardTag.Defend);
        return (strike, defend) switch
        {
            (true, true) => new[] { "Strike", "Defend" },
            (true, false) => new[] { "Strike" },
            (false, true) => new[] { "Defend" },
            _ => new[] { "None" },
        };
    }

    // v0.114 registers melodies at the start of a play, including during a pending card choice.
    public static readonly bool UsesV114Rules = Tags.Length == Names.Length &&
        typeof(Player).Assembly.GetType("MegaCrit.Sts2.Core.Commands.MelodyCmd")?.GetMethod("MelodyCardsPlayedThisTurn") == null;

    public static bool Supported => Tags.Length == Names.Length;

    private static CardTag? FindTag(string name) => Enum.TryParse<CardTag>(name, out var tag) ? tag : null;
    private static readonly CardTag? Shoot = FindTag("Shoot");
    public static bool CannotShoot(CardModel card) =>
        Shoot is { } tag && card.Tags.Contains(tag) && ArrowsAvailable(card.Owner) == 0;

    // The arrow rack is visible on the combat HUD. Archived game assemblies predate it.
    private static readonly System.Reflection.PropertyInfo? Available = typeof(PlayerCombatState).GetProperty("AvailableArrowCount");
    private static readonly System.Reflection.PropertyInfo? Slots = typeof(PlayerCombatState).GetProperty("Arrows");

    public static int? ArrowsAvailable(Player player) => Available?.GetValue(player.PlayerCombatState) as int?;

    public static void WriteArrows(Dictionary<string, int> counts, Player player)
    {
        if (player.PlayerCombatState == null || Slots?.GetValue(player.PlayerCombatState) is not ICollection arrows ||
            (arrows.Count == 0 && player.Character.Id.Entry != "FOOL")) return;
        counts["arrow_capacity"] = arrows.Count;
        if (ArrowsAvailable(player) is int available) counts["available_arrows"] = available;
    }

    public static int Mask(CardModel card)
    {
        int mask = 0;
        for (int i = 0; i < Tags.Length; i++)
            if (card.Tags.Contains(Tags[i])) mask |= 1 << i;
        return mask;
    }

    public static string[]? OnCard(CardModel card) => Supported ? Labels[Mask(card)] : null;

    public static void WriteTurn(Dictionary<string, int> counts, int mask)
    {
        if (!Supported) return;
        counts["melody_wah_this_turn"] = mask & 1;
        counts["melody_cho_this_turn"] = (mask >> 1) & 1;
        counts["melody_ki_this_turn"] = (mask >> 2) & 1;
    }
}
