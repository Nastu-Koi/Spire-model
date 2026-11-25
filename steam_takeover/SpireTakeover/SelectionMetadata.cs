using System;
using System.Linq;
using System.Reflection;
using System.Text.Json.Serialization;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;

namespace SpireTakeover;

// Use the training selector's public vocabulary. Unrecognized prompts stay
// unknown; neither candidate order nor an internal card identity implies an effect.
internal sealed record SelectionMetadata(
    [property: JsonPropertyName("operation")] string Operation = "unknown",
    [property: JsonPropertyName("source")] string Source = "unknown",
    [property: JsonPropertyName("destination")] string Destination = "unknown",
    [property: JsonPropertyName("enchantment")] string? Enchantment = null,
    [property: JsonPropertyName("enchantment_amount")] int? EnchantmentAmount = null)
{
    [JsonPropertyName("known_masks")]
    public object KnownMasks => new
    {
        operation = Operation != "unknown",
        source = Source != "unknown",
        destination = Destination != "unknown",
        order_matters = false
    };

    internal static SelectionMetadata From(MethodBase method, object[] args, SelectionMetadata? previous = null)
    {
        var prefs = args.OfType<CardSelectorPrefs>().Select(p => (CardSelectorPrefs?)p).FirstOrDefault();
        var pile = args.OfType<CardPile>().FirstOrDefault();
        var metadata = Derive(method.Name, prefs, pile?.Type, previous);
        if (metadata.Operation != "enchant" || args.OfType<EnchantmentModel>().FirstOrDefault() is not { } enchantment)
            return metadata;
        var index = Array.FindIndex(method.GetParameters(), p => p.Name == "amount" && p.ParameterType == typeof(int));
        return metadata with { Enchantment = enchantment.Id.ToString(), EnchantmentAmount = index >= 0 ? (int)args[index] : null };
    }

    internal static SelectionMetadata Derive(string method, CardSelectorPrefs? prefs = null,
        PileType? pile = null, SelectionMetadata? previous = null)
        => FromPrompt(method, prefs?.Prompt?.LocEntryKey, pile, previous);

    internal static SelectionMetadata FromPrompt(string method, string? prompt, PileType? pile = null,
        SelectionMetadata? previous = null)
    {
        previous ??= new();
        if (prompt == "HOLOGRAM.selectionScreenPrompt")
            return new("move", "discard_pile", "hand");
        var operation = prompt switch
        {
            "TO_TRANSFORM" => "transform",
            "TO_EXHAUST" => "exhaust",
            "TO_REMOVE" => "remove",
            "TO_ENCHANT" => "enchant",
            "TO_DISCARD" => "discard",
            "TO_UPGRADE" or "CHOOSE_CARD_UPGRADE_HEADER" => "upgrade",
            _ => method switch
            {
                "FromHandForDiscard" => "discard",
                "FromHandForUpgrade" or "FromDeckForUpgrade" => "upgrade",
                "FromDeckForRemoval" => "remove",
                "FromDeckForTransformation" => "transform",
                "FromDeckForEnchantment" => "enchant",
                _ => previous.Operation
            }
        };
        var source = pile.HasValue ? PileSource(pile.Value)
            : method.Contains("FromHand", StringComparison.Ordinal) ? "hand"
            : method.Contains("FromDeck", StringComparison.Ordinal) ? "deck" : previous.Source;
        var destination = operation switch
        {
            "discard" => "discard_pile",
            "exhaust" => "exhaust_pile",
            "upgrade" or "enchant" or "transform" => source,
            "remove" => "removed",
            _ => "unknown"
        };
        return new(operation, source, destination, operation == "enchant" ? previous?.Enchantment : null,
            operation == "enchant" ? previous?.EnchantmentAmount : null);
    }

    private static string PileSource(PileType pile) => pile switch
    {
        PileType.Hand => "hand",
        PileType.Deck => "deck",
        PileType.Draw => "draw_pile",
        PileType.Discard => "discard_pile",
        PileType.Exhaust => "exhaust_pile",
        _ => "unknown"
    };
}
