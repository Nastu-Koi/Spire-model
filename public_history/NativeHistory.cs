using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Threading;
using HarmonyLib;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Hooks;
using GameCombatHistory = MegaCrit.Sts2.Core.Combat.History.CombatHistory;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Odds;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Spire.PublicHistory;

// Hooks observe public rule inputs and results. In particular they do not read
// AbstractOdds.CurrentValue, private AI moves, insertion indices or RNG state.
public static partial class NativeHistory
{
    private sealed class RunHistory
    {
        public readonly OddsHistory Odds;
        public bool? PreviousPointHadShop;
        public RunHistory(RunState run, bool fresh)
        {
            Odds = new(fresh, run.CurrentActIndex, run.UnlockState.NumberOfRuns == 0,
                run.Modifiers.Any(m => m.Id.Entry == "DEADLY_EVENTS"));
            PreviousPointHadShop = fresh ? false : null;
        }
    }
    private sealed class CombatHistory
    {
        public CombatHistory() { }
        public bool ObservedStart;
        public readonly PublicStunHistory Stuns = new();
        public readonly HashSet<CardModel> CreatedGrowthCards = new();
        public readonly HashSet<CardModel> AmbiguousGrowthCards = new();
        public readonly Dictionary<RelicModel, (int Total, int Round, int ThisRound)> Flashes = new();
        public readonly Dictionary<Creature, List<string>> IntentHistory = new();
        public readonly Dictionary<Creature, string> ReplacedDisplays = new();
        public readonly Dictionary<Creature, List<string>> PendingDisplays = new();
        public readonly HashSet<Creature> ObservedSpawns = new();
        public Dictionary<Creature, List<Dictionary<string, object?>>> Previous = new();
        public Dictionary<Creature, List<Dictionary<string, object?>>>? Pending;
    }
    private sealed record AddScope(CardPile Pile, Placement Position);
    private sealed class VoidFormTurn { public int? Used; }
    private static readonly ConditionalWeakTable<VoidFormPower, VoidFormTurn> VoidForms = new();
    private static readonly object Gate = new();
    private static readonly ConditionalWeakTable<RunState, RunHistory> Runs = new();
    private static readonly ConditionalWeakTable<CombatState, CombatHistory> Combats = new();
    private static readonly ConditionalWeakTable<CardPile, DrawKnowledge<CardModel>> Draws = new();
    private static readonly AsyncLocal<AddScope?> Adding = new();
    private static readonly AsyncLocal<bool> Shuffling = new();
    private sealed class PostPlayTrigger
    {
        public required PowerModel Power;
        public int Used;
        public CardModel? Card;
    }
    private static readonly ConditionalWeakTable<Player, PostPlayTrigger> PostPlayTriggers = new();
    private static bool _installed;

    public static void Install(Harmony harmony)
    {
        if (_installed) return;
        void Patch(Type type, string name, string? prefix = null, string? postfix = null, Type[]? args = null)
        {
            var method = AccessTools.Method(type, name, args) ?? throw new MissingMethodException(type.FullName, name);
            harmony.Patch(method, prefix == null ? null : new HarmonyMethod(typeof(NativeHistory), prefix),
                postfix == null ? null : new HarmonyMethod(typeof(NativeHistory), postfix));
        }
        foreach (string name in new[] { "SetUpNewSingleplayer", "SetUpNewMultiplayer", "SetUpTest" })
            Patch(typeof(RunManager), name, prefix: nameof(FreshRun));
        foreach (string name in new[] { "SetUpSavedSingleplayer", "SetUpSavedMultiplayer" })
            Patch(typeof(RunManager), name, prefix: nameof(LoadedRun));
        Patch(typeof(RunManager), "SetActInternal", prefix: nameof(EnterAct));
        Patch(typeof(RunState), "AppendToMapPointHistory", postfix: nameof(PointEntered));
        Patch(typeof(RunState), "PushRoom", postfix: nameof(RoomEntered));
        Patch(typeof(PotionRewardOdds), "Roll", postfix: nameof(PotionRolled));
        Patch(typeof(UnknownMapPointOdds), "Roll", postfix: nameof(QuestionRolled));
        Patch(typeof(CardPileCmd), "Add", nameof(BeginAdd), nameof(EndAdd),
            new[] { typeof(IEnumerable<CardModel>), typeof(CardPile), typeof(CardPilePosition),
                typeof(AbstractModel), typeof(bool), typeof(bool) });
        Patch(typeof(CardPileCmd), "Shuffle", nameof(BeginShuffle), nameof(EndShuffle));
        Patch(typeof(CardPile), "AddInternal", postfix: nameof(CardAdded));
        Patch(typeof(CardPile), "RemoveInternal", prefix: nameof(CardRemoving));
        Patch(typeof(GameCombatHistory), "CardGenerated", postfix: nameof(GrowthCardCreated));
        if (PublicCardTags.Supported)
        {
            foreach (var name in new[] { "SimpletonPower", "StampedePower" })
                Patch(typeof(PowerModel).Assembly.GetType("MegaCrit.Sts2.Core.Models.Powers." + name, true)!,
                    "AfterAutoPostPlayPhaseEntered", prefix: nameof(PostPlayPowerStarted));
            Patch(typeof(CardCmd), "AutoPlay", prefix: nameof(ObserveAutomaticPlay));
        }
        Patch(typeof(RelicModel), "Flash", postfix: nameof(RelicFlashed), args: new[] { typeof(IEnumerable<Creature>) });
        Patch(typeof(RelicModel), "AfterObtained", postfix: nameof(RingObtained));
        Patch(typeof(NightmarePower), "SetSelectedCard", postfix: nameof(NightmareSelected));
        Patch(typeof(RainbowRing), "BeforeSideTurnStart", prefix: nameof(RingTurnStarted));
        Patch(typeof(RainbowRing), "AfterCombatEnd", postfix: nameof(RingObtained));
        Patch(typeof(RainbowRing), "AfterCardPlayed", prefix: nameof(RingCardPlayed));
        Patch(typeof(VoidFormPower), "BeforeApplied", postfix: nameof(VoidFormApplied));
        Patch(typeof(VoidFormPower), "BeforePowerAmountChanged", postfix: nameof(VoidFormChanged));
        Patch(typeof(VoidFormPower), "BeforeSideTurnStart", postfix: nameof(VoidFormTurnStarted));
        Patch(typeof(VoidFormPower), "AfterCardPlayed", postfix: nameof(VoidFormCardPlayed));
        Patch(typeof(PowerModel), "ApplyInternal", postfix: nameof(ProgressApplied));
        Patch(typeof(ChainsOfBindingPower), "BeforeCardPlayed", prefix: nameof(BoundPlayed));
        Patch(typeof(ChainsOfBindingPower), "BeforeSideTurnEnd", prefix: nameof(OwnerTurnEnded));
        Patch(typeof(PaleBlueDotPower), "AfterCardPlayed", prefix: nameof(PaleBlueDotPlayed));
        Patch(typeof(PaleBlueDotPower), "AfterSideTurnEnd", prefix: nameof(OwnerTurnEnded));
        Patch(typeof(DarkEmbracePower), "AfterCardExhausted", prefix: nameof(EtherealExhausted));
        Patch(typeof(DarkEmbracePower), "AfterSideTurnEnd", prefix: nameof(OwnerTurnEnded));
        Patch(typeof(HellraiserPower), "AfterCardDrawnEarly", prefix: nameof(StrikeDrawn));
        Patch(typeof(HellraiserPower), "AfterSideTurnEnd", prefix: nameof(OwnerTurnEnded));
        Patch(typeof(SkittishPower), "AfterAttack", prefix: nameof(SkittishHit));
        Patch(typeof(SkittishPower), "AfterSideTurnEnd", prefix: nameof(SkittishSideEnded));
        foreach (string name in new[] { "RandomizeOrderInternal", "MoveToTopInternal", "MoveToBottomInternal" })
            Patch(typeof(CardPile), name, postfix: nameof(PileRandomized));
        CombatManager.Instance.CombatSetUp += CombatStarted;
        Patch(typeof(MonsterModel), "SetMoveImmediate", nameof(BeforeIntentChange), nameof(AfterIntentChange));
        Patch(typeof(MonsterModel), "RollMove", postfix: nameof(IntentRolled));
        Patch(typeof(CombatManager), "AddCreature", postfix: nameof(CreatureAdded));
        Patch(typeof(MonsterModel), "PerformMove", prefix: nameof(EnemyActing));
        CombatManager.Instance.TurnStarted += TurnStarted;
        CombatManager.Instance.TurnEnded += TurnEnded;
        _installed = true;
    }

    private static RunHistory Track(RunState run) => Runs.GetValue(run, r => new(r, false));
    private static void FreshRun(RunState state) { lock (Gate) { Runs.Remove(state); Runs.Add(state, new(state, true)); } }
    private static void LoadedRun(RunState state) { lock (Gate) { Runs.Remove(state); Runs.Add(state, new(state, false)); } }

    /// The run's public history as it stands, written beside a save of this moment so
    /// that the run going on from that save in another process knows what this one
    /// observed (Restore). Unknowns stay null.
    public static Dictionary<string, object?> Snapshot(RunState run)
    {
        lock (Gate)
        {
            var history = Track(run);
            var odds = history.Odds.Snapshot();
            return new()
            {
                ["version"] = OddsHistory.Version, ["act"] = odds.Act, ["potion"] = odds.Potion,
                ["rooms"] = odds.Rooms.ToDictionary(p => p.Key, p => (object?)p.Value),
                ["tutorial_rolls"] = odds.TutorialRolls, ["observed_tutorial_rolls"] = odds.ObservedTutorialRolls,
                ["previous_point_had_shop"] = history.PreviousPointHadShop,
            };
        }
    }

    /// A run loaded from a save goes on with the public history its own run had
    /// observed when the save was written (Snapshot), in place of an unknown prefix.
    /// What it installs was observed, not read from the save's odds.
    public static void Restore(RunState run, JsonElement snapshot)
    {
        if (snapshot.ValueKind != JsonValueKind.Object)
            throw new InvalidOperationException("A public history snapshot is an object");
        string? version = snapshot.TryGetProperty("version", out var v) ? v.GetString() : null;
        if (version != OddsHistory.Version)
            throw new InvalidOperationException($"Public history snapshot {version}, engine {OddsHistory.Version}");
        static JsonElement Field(JsonElement o, string name) => o.TryGetProperty(name, out var e) ? e
            : throw new InvalidOperationException("A public history snapshot lacks " + name);
        static float? Single(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : e.GetSingle();
        static int? Integer(JsonElement e) => e.ValueKind == JsonValueKind.Null ? null : e.GetInt32();
        var rooms = Field(snapshot, "rooms").EnumerateObject().ToDictionary(p => p.Name, p => Single(p.Value));
        var odds = new OddsSnapshot(Field(snapshot, "act").GetInt32(), Single(Field(snapshot, "potion")), rooms,
            Integer(Field(snapshot, "tutorial_rolls")), Field(snapshot, "observed_tutorial_rolls").GetInt32());
        var shop = Field(snapshot, "previous_point_had_shop");
        lock (Gate)
        {
            var history = Track(run);
            history.Odds.Restore(odds);
            history.PreviousPointHadShop = shop.ValueKind == JsonValueKind.Null ? null : shop.GetBoolean();
        }
    }
    private static void EnterAct(RunManager __instance, int actIndex)
    { lock (Gate) { if (__instance.DebugOnlyGetState() is RunState run) Track(run).Odds.EnterAct(actIndex); } }
    private static void PointEntered(RunState __instance, RoomType initialRoomType)
    { lock (Gate) Track(__instance).PreviousPointHadShop = initialRoomType == RoomType.Shop; }
    private static void RoomEntered(RunState __instance, AbstractRoom room)
    {
        // Includes an event's nested merchant. Reading the hidden history of a
        // loaded save would incorrectly turn an unobserved previous room into fact.
        if (room.RoomType == RoomType.Shop) lock (Gate) Track(__instance).PreviousPointHadShop = true;
    }

    private static bool HasRelic(Player p, string id) => p.Relics.Any(r => r.Id.Entry == id);
    private static bool ForcedPotion(Player p, RoomType type) => HasRelic(p, "WHITE_BEAST_STATUE")
        && type is RoomType.Monster or RoomType.Elite or RoomType.Boss;
    private static void PotionRolled(Player player, RoomType roomType, bool __result)
    {
        lock (Gate)
            if (player.RunState is RunState run && run.Players.Count == 1)
                Track(run).Odds.PotionGenerated(__result, ForcedPotion(player, roomType));
    }

    private static HashSet<string> Eligible(RunState run, IEnumerable<RoomType> blacklist)
    {
        var eligible = OddsHistory.RoomTypes.Except(blacklist.Select(t => t.ToString())).ToHashSet();
        if (run.Players.Any(p => HasRelic(p, "JUZU_BRACELET"))) eligible.Remove("Monster");
        // The golden path is displayed on the map. Its public layout identifies
        // the active effect without consulting GoldenCompass.GoldenPathAct.
        bool goldenMap = run.Map?.GetType().Name == "GoldenPathActMap"
            && run.Players.Any(p => HasRelic(p, "GOLDEN_COMPASS"));
        bool lantern = run.CurrentActIndex == 2 && run.Players.Any(p => p.Deck.Cards.Any(c => c.Id.Entry == "LANTERN_KEY"));
        if (goldenMap || lantern) return new() { "Event" };
        return eligible;
    }
    private static void QuestionRolled(IEnumerable<RoomType> blacklist, IRunState runState, RoomType __result)
    {
        lock (Gate)
            if (runState is RunState run)
                Track(run).Odds.QuestionRoomGenerated(__result.ToString(), Eligible(run, blacklist));
    }

    private static void BeginAdd(CardPile newPile, CardPilePosition position, out AddScope? __state)
    {
        __state = Adding.Value;
        Adding.Value = new(newPile, Shuffling.Value ? Placement.Unknown : position switch
        { CardPilePosition.Top => Placement.Top, CardPilePosition.Bottom => Placement.Bottom, _ => Placement.Unknown });
    }
    private static void EndAdd(AddScope? __state) => Adding.Value = __state;
    private static void BeginShuffle(Player player, out bool __state)
    {
        __state = Shuffling.Value;
        Shuffling.Value = true;
        if (player.PlayerCombatState is { } pcs) PileRandomized(pcs.DrawPile);
    }
    private static void EndShuffle(bool __state) => Shuffling.Value = __state;
    // AsyncLocal scopes flow through the original Tasks, including paused card
    // selections. Postfix restores the caller immediately; no synchronous wait.
    private static void CardAdded(CardPile __instance, CardModel card)
    {
        if (__instance.Type != PileType.Draw) return;
        lock (Gate)
            Draws.GetOrCreateValue(__instance).Added(card,
                Adding.Value is { } scope && ReferenceEquals(scope.Pile, __instance) ? scope.Position : Placement.Unknown,
                __instance.Cards.Count - 1);
    }
    private static void CardRemoving(CardPile __instance, CardModel card)
    {
        if (__instance.Type != PileType.Draw || !__instance.Cards.Contains(card)) return;
        lock (Gate)
        {
            RememberGrowthAmbiguity(card, __instance);
            Draws.GetOrCreateValue(__instance).Removed(card, __instance.Cards.Count);
        }
    }
    private static bool CanGrowPermanently(CardModel card) =>
        card is TheScythe or GeneticAlgorithm || card.Id.Entry == "SHOW_OFF";

    private static void GrowthCardCreated(ICombatState combatState, CardModel card)
    {
        if (!CanGrowPermanently(card) || combatState is not CombatState state) return;
        lock (Gate) Combats.GetOrCreateValue(state).CreatedGrowthCards.Add(card);
    }

    private static bool SameGrowthFace(CardModel a, CardModel b) =>
        a.GetType() == b.GetType() && a.CurrentUpgradeLevel == b.CurrentUpgradeLevel &&
        a.Enchantment?.Id == b.Enchantment?.Id && a.Enchantment?.Amount == b.Enchantment?.Amount &&
        a.Enchantment?.Status == b.Enchantment?.Status && a.GetEnchantedReplayCount() == b.GetEnchantedReplayCount() &&
        a.ShouldRetainThisTurn == b.ShouldRetainThisTurn && a.ExhaustOnNextPlay == b.ExhaustOnNextPlay &&
        a.Keywords.SetEquals(b.Keywords) && (CostModifiersOf(a) ?? Array.Empty<object>()).SequenceEqual(CostModifiersOf(b) ?? Array.Empty<object>()) &&
        a.Affliction?.Id == b.Affliction?.Id && a.Affliction?.Amount == b.Affliction?.Amount &&
        a.EnergyCost.GetWithModifiers(CostModifiers.All) == b.EnergyCost.GetWithModifiers(CostModifiers.All) &&
        a.DynamicVars.Values.Select(v => (v.Name, v.BaseValue)).SequenceEqual(b.DynamicVars.Values.Select(v => (v.Name, v.BaseValue)));

    private static void RememberGrowthAmbiguity(CardModel card, CardPile pile)
    {
        if (!CanGrowPermanently(card) || card.CombatState is not CombatState state ||
            !Combats.TryGetValue(state, out var history)) return;
        // Compare identities only through the visible multiset and public order. An exact
        // placement or a known order between both copies keeps them distinguishable.
        var bounds = Draws.GetOrCreateValue(pile).KnownRanges(pile.Cards.Count)
            .ToDictionary(x => x.Card, x => (x.Min, x.Max));
        bool located = bounds.TryGetValue(card, out var here);
        if (located && here.Min == here.Max) return;
        foreach (var other in pile.Cards)
        {
            if (ReferenceEquals(other, card) || !SameGrowthFace(card, other)) continue;
            if (bounds.TryGetValue(other, out var there) && (located || there.Min == there.Max)) continue;
            if (history.ObservedStart && !history.AmbiguousGrowthCards.Contains(card) &&
                !history.AmbiguousGrowthCards.Contains(other) &&
                history.CreatedGrowthCards.Contains(card) == history.CreatedGrowthCards.Contains(other)) continue;
            history.AmbiguousGrowthCards.Add(card);
            history.AmbiguousGrowthCards.Add(other);
        }
    }

    public static string? GrowthScope(CardModel card)
    {
        if (card is Rampage or Claw or Maul or TheBall or KinglyPunch or Thrash or SovereignBlade) return "combat";
        if (!CanGrowPermanently(card)) return null;
        if (card.CombatState is not CombatState state) return "run";
        if (!card.Owner.Deck.Cards.Any(c => c.GetType() == card.GetType())) return "combat";
        lock (Gate)
        {
            if (!Combats.TryGetValue(state, out var history)) return "unknown";
            if (card.Pile is { Type: PileType.Draw } pile) RememberGrowthAmbiguity(card, pile);
            if (history.AmbiguousGrowthCards.Contains(card)) return "unknown";
            if (history.CreatedGrowthCards.Contains(card)) return "combat";
            return history.ObservedStart ? "run" : "unknown";
        }
    }

    private static void PileRandomized(CardPile __instance)
    {
        if (__instance.Type == PileType.Draw)
            lock (Gate) Draws.GetOrCreateValue(__instance).Invalidate(__instance.Cards.Count);
    }

    private static void CombatStarted(CombatState state)
    {
        lock (Gate) { Combats.Remove(state); Combats.Add(state, new() { ObservedStart = true }); }
    }
    // Flash() forwards to Flash(targets). Observe only the latter so each visible
    // notification is counted once, regardless of which overload the relic uses.
    private static void RelicFlashed(RelicModel __instance)
    {
        if (__instance.Owner?.Creature.CombatState is not CombatState state) return;
        lock (Gate)
        {
            if (!Combats.TryGetValue(state, out var history)) return;
            history.Flashes.TryGetValue(__instance, out var last);
            history.Flashes[__instance] = (last.Total + 1, state.RoundNumber,
                last.Round == state.RoundNumber ? last.ThisRound + 1 : 1);
        }
    }

    public static Dictionary<string, int>? RelicFlashes(ICombatState? combat, RelicModel relic)
    {
        if (combat is not CombatState state || !CombatManager.Instance.IsInProgress) return null;
        lock (Gate)
        {
            if (!Combats.TryGetValue(state, out var history) || !history.ObservedStart) return null;
            history.Flashes.TryGetValue(relic, out var last);
            return new() { ["flashes_this_combat"] = last.Total,
                ["flashes_this_round"] = last.Round == state.RoundNumber ? last.ThisRound : 0 };
        }
    }
    private static readonly ConditionalWeakTable<RainbowRing, HashSet<CardType>> RingPlays = new();

    private static void RingObtained(RelicModel __instance)
    {
        if (__instance is RainbowRing ring)
            lock (Gate) RingPlays.GetOrCreateValue(ring).Clear();
    }

    private static void RingTurnStarted(RainbowRing __instance, IReadOnlyList<Creature> participants)
    {
        if (participants.Contains(__instance.Owner.Creature)) RingObtained(__instance);
    }

    private static void RingCardPlayed(RainbowRing __instance, CardPlay cardPlay)
    {
        if (cardPlay.Player != __instance.Owner || !CombatManager.Instance.IsInProgress) return;
        if (cardPlay.Card.Type is CardType.Attack or CardType.Skill or CardType.Power)
            lock (Gate)
                if (RingPlays.TryGetValue(__instance, out var played)) played.Add(cardPlay.Card.Type);
    }

    public static Dictionary<string, bool>? MissingPlayTypes(RelicModel relic)
    {
        if (relic is not RainbowRing ring || !CombatManager.Instance.IsInProgress) return null;
        lock (Gate)
        {
            if (!RingPlays.TryGetValue(ring, out var played)) return null;
            return new() { ["needs_attack"] = !played.Contains(CardType.Attack),
                ["needs_skill"] = !played.Contains(CardType.Skill), ["needs_power"] = !played.Contains(CardType.Power) };
        }
    }

    // Its free plays become available on the owner's turn start. Applying or
    // changing this power mid-turn disables the discount until the next start.
    private static void VoidFormApplied(VoidFormPower __instance)
    { lock (Gate) VoidForms.GetOrCreateValue(__instance).Used = null; }
    private static void VoidFormChanged(VoidFormPower __instance, PowerModel power)
    { if (power == __instance) VoidFormApplied(__instance); }
    private static void VoidFormTurnStarted(VoidFormPower __instance, IReadOnlyList<Creature> participants)
    {
        if (participants.Contains(__instance.Owner))
            lock (Gate) VoidForms.GetOrCreateValue(__instance).Used = 0;
    }
    private static void VoidFormCardPlayed(VoidFormPower __instance, CardPlay cardPlay)
    {
        if (cardPlay.Player.Creature != __instance.Owner || cardPlay.IsAutoPlay || !cardPlay.IsLastInSeries) return;
        lock (Gate)
            if (VoidForms.TryGetValue(__instance, out var turn) && turn.Used.HasValue) turn.Used++;
    }
    public static int? RemainingFreePlays(PowerModel power)
    {
        lock (Gate)
            return power is VoidFormPower form && VoidForms.TryGetValue(form, out var turn)
                ? turn.Used is int used ? Math.Max(0, form.Amount - used) : 0
                : null;
    }

    private static readonly FieldInfo LocalCosts = AccessTools.Field(typeof(CardEnergyCost), "_localModifiers");
    private static readonly FieldInfo StarCosts = AccessTools.Field(typeof(CardModel), "_temporaryStarCosts");
    private static readonly FieldInfo PowerData = AccessTools.Field(typeof(PowerModel), "_internalData");
    private static readonly FieldInfo NightmareSelection = AccessTools.Field(
        typeof(NightmarePower).GetNestedType("Data", BindingFlags.NonPublic)!, "selectedCard");
    private static readonly ConditionalWeakTable<NightmarePower, Dictionary<string, object>> Nightmares = new();

    public static object[]? CostModifiersOf(CardModel card)
    {
        if (!card.EnergyCost.HasLocalModifiers && card.TemporaryStarCost == null) return null;
        var result = new List<object>();
        var energy = (List<LocalCostModifier>)LocalCosts.GetValue(card.EnergyCost)!;
        foreach (var mod in energy)
            result.Add(new { scope = "energy", amount = mod.Amount, mode = mod.Type.ToString(),
                valid_until = mod.Expiration.ToString(), reduce_only = mod.IsReduceOnly, step_index = result.Count });
        var stars = (List<TemporaryCardCost>)StarCosts.GetValue(card)!;
        foreach (var mod in stars)
        {
            var end = mod.ClearsWhenTurnEnds ? LocalCostModifierExpiration.EndOfTurn : LocalCostModifierExpiration.EndOfCombat;
            if (mod.ClearsWhenCardIsPlayed) end |= LocalCostModifierExpiration.WhenPlayed;
            result.Add(new { scope = "stars", amount = mod.Cost, mode = "Absolute",
                valid_until = end.ToString(), reduce_only = false, step_index = result.Count });
        }
        return result.ToArray();
    }

    private static void NightmareSelected(NightmarePower __instance)
    {
        // The public choice has just been committed. Snapshot the actual affliction-cleared
        // clone, rather than looking at the selected hand card again on subsequent frames.
        var card = (CardModel)NightmareSelection.GetValue(PowerData.GetValue(__instance))!;
        lock (Gate)
        {
            var captured = new Dictionary<string, object>();
            captured["entity_type"] = "card";
            captured["content_id"] = card.Id.ToString();
            captured["card_type"] = card.Type.ToString();
            captured["rarity"] = card.Rarity.ToString();
            captured["target_type"] = card.TargetType.ToString();
            captured["upgrade_level"] = card.CurrentUpgradeLevel;
            captured["upgraded"] = card.IsUpgraded;
            captured["cost"] = card.EnergyCost.GetWithModifiers(CostModifiers.Local);
            captured["x_cost"] = card.EnergyCost.CostsX;
            captured["star_cost"] = card.CurrentStarCost;
            captured["base_star_cost"] = card.BaseStarCost;
            captured["stars_x"] = card.HasStarCostX;
            captured["keywords"] = card.Keywords.Select(k => k.ToString()).Order().ToArray();
            captured["retain"] = card.ShouldRetainThisTurn;
            captured["exhaust_on_next_play"] = card.ExhaustOnNextPlay;
            captured["stats"] = card.DynamicVars.Values.ToDictionary(v => v.Name, v => v.BaseValue);
            if (card is MadScience mad) captured["rider_effect"] = mad.TinkerTimeRider.ToString();
            if (CanGrowPermanently(card) || GrowthScope(card) == "combat") captured["growth_scope"] = "combat";
            if (card.GetEnchantedReplayCount() is > 0 and var replays) captured["replay_count"] = replays;
            if (card.Enchantment is { } enchant)
            {
                captured["enchantment"] = enchant.Id.ToString();
                captured["enchantment_amount"] = enchant.Amount;
                captured["enchantment_status"] = enchant.Status.ToString();
            }
            if (CostModifiersOf(card) is { } modifiers) captured["modifiers"] = modifiers;
            Nightmares.Remove(__instance);
            Nightmares.Add(__instance, captured);
        }
    }

    public static bool NeedsAutomaticPilePreview(CardModel card)
    {
        if (!PublicCardTags.Supported || card.IsCanonical) return false;
        var id = card.Id.Entry;
        if (!(id.StartsWith("DEFEND_", StringComparison.Ordinal) || id.StartsWith("STRIKE_", StringComparison.Ordinal)
            || id is "LEAP" or "DEFLECT" or "FINESSE" or "IMPERVIOUS" or "BACKFLIP" or "SHRUG_IT_OFF"
                or "ESCAPE_PLAN" or "SURVIVOR" or "HOLOGRAM" or "CLOAK_AND_DAGGER" or "SHIV" or "TWIN_STRIKE"
                or "BLUDGEON" or "CLEAVE" or "BACKSTAB" or "DAGGER_SPRAY" or "POMMEL_STRIKE" or "SWEEPING_BEAM" or "FLASH_OF_STEEL"
            || AutomaticCards.Value.Contains(id)))
            return false;
        return card.Pile?.Type is (PileType.Draw or PileType.Discard) && card.Owner.PlayerCombatState != null
            && card.Owner.Creature.Powers.Any(p => p.Id.Entry is "SIMPLETON_POWER" or "STAMPEDE_POWER");
    }

    // The native per-application block, including Fasten and Dexterity.
    public static decimal? DisplayedBlock(CardModel card, bool automaticPile = false)
    {
        if (card is MadScience && card.Type != CardType.Skill) return null;
        if ((automaticPile || PublicCardTags.Supported && card.Id.Entry == "I_AM_INVINCIBLE" && card.Pile?.Type is (PileType.Draw or PileType.Discard))
            && card.DynamicVars.ContainsKey("Block")
            && card.CombatState != null)
        {
            var value = card.DynamicVars.Block;
            return decimal.Truncate(Hook.ModifyBlock(card.CombatState, card.Owner.Creature, value.BaseValue,
                value.Props, card, null, out _));
        }
        if (PublicCardTags.Supported && card.Id.Entry == "ENTRENCH" && card.CombatState != null)
        {
            var owner = card.Owner.Creature;
            var props = MegaCrit.Sts2.Core.ValueProps.ValueProp.Unpowered | MegaCrit.Sts2.Core.ValueProps.ValueProp.Move;
            return decimal.Truncate(Hook.ModifyBlock(card.CombatState, owner, owner.Block, props, card, null, out _));
        }
        if (!card.DynamicVars.ContainsKey("Block") && !card.DynamicVars.ContainsKey("CalculatedBlock"))
            return null;
        if (PublicCardTags.Supported && card.Id.Entry == "BONE_SHARDS" && card.Owner.IsOstyMissing) return 0;
        var vars = card.DynamicVars.Clone(card);
        card.UpdateDynamicVarPreview(CardPreviewMode.Normal, null, vars);
        decimal displayed = vars.TryGetValue("CalculatedBlock", out var calc) ? calc.PreviewValue : vars.Block.PreviewValue;
        return decimal.Truncate(displayed);
    }

    private static void PostPlayPowerStarted(PowerModel __instance, Player player)
    {
        if (__instance.Owner.Player != player) return;
        PostPlayTriggers.Remove(player);
        PostPlayTriggers.Add(player, new PostPlayTrigger { Power = __instance });
    }

    private static void ObserveAutomaticPlay(PlayerChoiceContext choiceContext, CardModel card)
    {
        if (!PostPlayTriggers.TryGetValue(card.Owner, out var trigger)) return;
        trigger.Card = null;
        if (choiceContext.LastInvolvedModel != trigger.Power) return;
        trigger.Used++;
        trigger.Card = card;
    }

    public static int? RemainingAutomaticPlays(CardModel card)
    {
        if (!PublicCardTags.Supported || card.Pile?.Type != PileType.Play
            || card.Owner.PlayerCombatState?.Phase.ToString() != "AutoPostPlay"
            || !PostPlayTriggers.TryGetValue(card.Owner, out var trigger) || trigger.Card != card) return null;
        int? remaining = null;
        foreach (var power in card.Owner.Creature.Powers)
        {
            if (power == trigger.Power) remaining = Math.Max(0, power.Amount - trigger.Used);
            else if (remaining.HasValue && power.Id.Entry is ("SIMPLETON_POWER" or "STAMPEDE_POWER"))
                remaining += power.Amount;
        }
        return remaining;
    }

    public static decimal? AdroitBlock(CardModel card)
    {
        if (!PublicCardTags.Supported || card.Enchantment?.Id.Entry != "ADROIT" || card.CombatState == null)
            return null;
        var block = card.Enchantment.DynamicVars.Block;
        return Math.Max(0m, decimal.Truncate(Hook.ModifyBlock(card.CombatState, card.Owner.Creature,
            block.BaseValue, block.Props, card, null, out _)));
    }

    private static readonly Lazy<HashSet<string>> SingleAttacks = new(() => ReadTurnCatalog("single_attack"));
    private static readonly Lazy<HashSet<string>> AutomaticCards = new(() => ReadTurnCatalog("automatic_cards"));
    private static HashSet<string> ReadTurnCatalog(string group)
    {
        using var stream = typeof(NativeHistory).Assembly.GetManifestResourceStream(PublicCardTags.UsesV114Rules ? "Spire.TurnEffects.V114" : "Spire.TurnEffects.V113");
        if (stream == null) return new HashSet<string>(); // Archived adapter.
        using var catalog = JsonDocument.Parse(stream);
        return catalog.RootElement.GetProperty(group).EnumerateArray()
            .Select(item => item.GetString()!).ToHashSet(StringComparer.Ordinal);
    }

    public static Dictionary<string, object?>? AttackPreview(CardModel card, Creature target, bool automaticPile = false)
    {
        if (card.Type != CardType.Attack || !target.IsHittable || target.Side == card.Owner.Creature.Side) return null;
        var vars = card.DynamicVars.Clone(card);
        if (automaticPile)
        {
            foreach (var variable in vars.Values)
                variable.UpdateCardPreview(card, CardPreviewMode.MultiCreatureTargeting, target, true);
        }
        else card.UpdateDynamicVarPreview(CardPreviewMode.MultiCreatureTargeting, target, vars);
        var damage = vars.Values.FirstOrDefault(v => v.Name.Equals("CalculatedDamage", StringComparison.OrdinalIgnoreCase))
            ?? vars.Values.FirstOrDefault(v => v.Name.Equals("Damage", StringComparison.OrdinalIgnoreCase));
        if (damage == null && vars.TryGetValue("OstyDamage", out var ostyDamage))
            damage = ostyDamage;
        if (damage == null) return null;
        int displayedDamage = (int)damage.PreviewValue;
        // A displayed Repeat/CalculatedHits variable and explicit native hit-count rules can
        // be previewed. Other attacks may branch, scale with hand contents or issue multiple
        // commands. Preserve their visible per-hit value and leave the count unknown.
        decimal? hits = card switch
        {
            Dismantle => target.HasPower<VulnerablePower>() ? 2 : 1,
            DaggerSpray or TwinStrike or RipAndTear or Maul or Uproar or AstralPulse or Refract or Thrash => 2,
            Whirlwind or Volley => Hook.ModifyXValue(card.CombatState!, card, card.EnergyCost.GetAmountToSpend()),
            Stardust => Hook.ModifyXValue(card.CombatState!, card, card.Owner.PlayerCombatState!.Stars),
            Spite when !vars.TryGetValue("Repeat", out _) => null,
            Spite => CombatManager.Instance.History.Entries.OfType<DamageReceivedEntry>().Any(e =>
                e.HappenedThisTurn(card.CombatState) && e.Receiver == card.Owner.Creature && e.Result.UnblockedDamage > 0)
                ? vars.Repeat.IntValue : 1,
            Ricochet or SevenStars or Conflagration or CelestialMight or SovereignBlade or GunkUp or FightMe or
                Exterminate or SwordBoomerang or Peck => vars.TryGetValue("Repeat", out var repeat) ? repeat.IntValue : null,
            StrikeIronclad or StrikeSilent or StrikeDefect or StrikeRegent or StrikeNecrobinder or Bash or Headbutt or
                IceLance or HeirloomHammer or Shiv or SweepingGaze or Rampage or TheScythe or Claw or KinglyPunch => 1,
            _ => vars.TryGetValue("CalculatedHits", out var calculatedHits) ? calculatedHits.PreviewValue : null
        };
        if (PublicCardTags.Supported && card.CombatState is { } combat)
        {
            // HitCountVar is already adjusted by the native preview hook (including Thumbscrew).
            if (vars.TryGetValue("HitCount", out var count))
                hits = card switch
                {
                    Dismantle when !target.HasPower<VulnerablePower>() => 1,
                    Spite when !CombatManager.Instance.History.Entries.OfType<DamageReceivedEntry>().Any(e =>
                        e.HappenedThisTurn(combat) && e.Receiver == card.Owner.Creature && e.Result.UnblockedDamage > 0) => 1,
                    _ => count.PreviewValue
                };
            else
            {
                if (SingleAttacks.Value.Contains(card.Id.Entry)) hits = 1;
                switch (card.Id.Entry)
                {
                    case "WAH_BLAST":
                        bool melody = PublicCardTags.UsesV114Rules ? CombatManager.Instance.History.CardPlaysStarted.Any(e =>
                            e.CardPlay.Player == card.Owner && e.HappenedThisTurn(combat) &&
                            (PublicCardTags.Mask(e.CardPlay.Card) & 6) != 0) : CombatManager.Instance.History.CardPlaysFinished.Any(e =>
                            e.CardPlay.Card.Owner == card.Owner && e.HappenedThisTurn(combat) &&
                            (PublicCardTags.Mask(e.CardPlay.Card) & 6) != 0);
                        hits = melody ? 2 : 1;
                        break;
                    case "REPEAT_SHOT": case "SKEWER": case "ERADICATE":
                        hits = Hook.ModifyXValue(combat, card, card.EnergyCost.GetAmountToSpend());
                        break;
                    case "HEAVENLY_DRILL":
                        int x = Hook.ModifyXValue(combat, card, card.EnergyCost.GetAmountToSpend());
                        hits = x >= vars.Energy.IntValue ? 2 * x : x;
                        break;
                    case "FOOLISH_SHOT": case "TRICK_SHOT":
                        hits = PublicCardTags.ArrowsAvailable(card.Owner) switch { 0 => 0, > 0 => 1, _ => null };
                        break;
                    case "STRIKE_FOOL": case "WHISTLE": case "WAH_TOUCH": case "WAH_HAMMER":
                    case "WAH_SWEEP": case "WAH_SYMPHONY": case "WAH_CHO": case "WAH_CHO_KI":
                    case "KI_WHIP": case "KI_HOP": case "POMMEL_STRIKE": case "DASH":
                    case "NAIL": case "IRON_WAVE": case "BLUDGEON": case "BACKSTAB": case "ROCKET_PUNCH":
                    case "MIND_BLAST": case "ULTIMATE_STRIKE": case "BALL_LIGHTNING": case "COLD_SNAP":
                        hits = 1;
                        break;
                }
                if (hits is > 1 && !vars.ContainsKey("CalculatedHits"))
                    hits = Hook.ModifyAttackHitCount(combat, DamageCmd.Attack(0m).FromCard(card, null), (int)hits.Value);
            }
            if (card is MadScience mad && mad.TinkerTimeRider.ToString() == "Violence"
                    && vars.TryGetValue("ViolenceHits", out var violence))
                hits = violence.PreviewValue;
            if (PublicCardTags.CannotShoot(card) || card.Tags.Contains(CardTag.OstyAttack) && card.Owner.IsOstyMissing
                    || card.Id.Entry == "NAIL" && !target.Powers.Any(p => p.Id.Entry == "IMPALED_POWER")
                    || card.Id.Entry == "PACTS_END" && PileType.Exhaust.GetPile(card.Owner).Cards.Count < vars.Cards.IntValue)
            {
                hits = 0;
                displayedDamage = 0;
            }
        }
        return new() { ["damage"] = displayedDamage, ["hits"] = hits,
            ["scope"] = "before_block", ["hit_scope"] = card.TargetType == TargetType.RandomEnemy ? "if_hit" : "guaranteed" };
    }

    public static Dictionary<string, object?>? UpgradePreview(CardModel card)
    {
        if (!card.IsUpgradable) return null;
        // The smith UI upgrades a copy. Do not register the preview in the live run.
        var clone = (CardModel)card.ClonePreservingMutability();
        clone.UpgradeInternal();
        clone.FinalizeUpgradeInternal();
        var fields = new Dictionary<string, object?> { ["cost"] = clone.EnergyCost.GetWithModifiers(CostModifiers.Local),
            ["star_cost"] = clone.CurrentStarCost, ["card_type"] = clone.Type.ToString(),
            ["keywords"] = clone.Keywords.Select(k => k.ToString()).Order().ToArray(),
            ["stats"] = clone.DynamicVars.Values.ToDictionary(v => v.Name, v => v.BaseValue) };
        fields["card_family"] = PublicCardTags.Families(clone);
        if (PublicCardTags.OnCard(clone) is { } melodies) fields["melodies"] = melodies;
        return fields;
    }

    // A change of intention is observable within a player turn. Only record
    // replaced icons (and displayed attack repeats), never the move identity
    // or a privately chosen follow-up.
    private static string IconDisplay(MonsterModel monster) => string.Join(",",
        monster.NextMove.Intents.Select(i => i is AttackIntent attack
            ? $"{i.IntentType}:{attack.Repeats}" : i.IntentType.ToString()));

    private static void BeforeIntentChange(MonsterModel __instance, out string __state) =>
        __state = IconDisplay(__instance);

    private static void AfterIntentChange(MonsterModel __instance, string __state)
    {
        if (string.IsNullOrEmpty(__state) || __instance.CombatState is not CombatState combat ||
            IconDisplay(__instance) == __state) return;
        lock (Gate)
        {
            var history = Combats.GetOrCreateValue(combat);
            var replaced = history.ReplacedDisplays;
            var creature = __instance.Creature;
            replaced[creature] = replaced.TryGetValue(creature, out var older) ? $"{older}>{__state}" : __state;
        }
    }

    private static void IntentRolled(MonsterModel __instance)
    {
        if (__instance.CombatState is CombatState combat)
            lock (Gate) Combats.GetOrCreateValue(combat).ReplacedDisplays.Remove(__instance.Creature);
    }

    private static void CreatureAdded(Creature creature)
    {
        if (creature.IsEnemy && creature.CombatState is CombatState state)
            lock (Gate) Combats.GetOrCreateValue(state).ObservedSpawns.Add(creature);
    }

    private static void TurnStarted(CombatState state)
    {
        if (state.CurrentSide == CombatSide.Enemy)
            lock (Gate) Combats.GetOrCreateValue(state).Pending = new();
    }

    private static void EnemyActing(MonsterModel __instance)
    {
        if (__instance.CombatState is not CombatState state) return;
        lock (Gate)
        {
            var history = Combats.GetOrCreateValue(state);
            var creature = __instance.Creature;
            var current = IconDisplay(__instance);
            if (!history.PendingDisplays.TryGetValue(creature, out var turns))
                history.PendingDisplays[creature] = turns = new();
            turns.Add(history.ReplacedDisplays.TryGetValue(creature, out var replaced) ? $"{replaced}>{current}" : current);
            (history.Pending ??= new())[creature] = VisibleIntents(creature, state);
        }
    }

    private static void TurnEnded(CombatState state)
    {
        lock (Gate)
        {
            var history = Combats.GetOrCreateValue(state);
            if (state.CurrentSide == CombatSide.Player && history.Pending is { } pending)
            {
                history.Previous = pending;
                foreach (var (creature, displays) in history.PendingDisplays)
                {
                    if (!history.IntentHistory.TryGetValue(creature, out var turns))
                        history.IntentHistory[creature] = turns = new();
                    turns.AddRange(displays);
                }
                history.PendingDisplays.Clear();
                history.Pending = null;
            }
        }
    }
    private static List<Dictionary<string, object?>> VisibleIntents(Creature creature, CombatState state)
    {
        var result = new List<Dictionary<string, object?>>();
        foreach (var intent in creature.Monster?.NextMove?.Intents ?? [])
        {
            var row = new Dictionary<string, object?> { ["intent"] = intent.IntentType.ToString() };
            if (intent is AttackIntent attack)
            {
                var targets = state.PlayerCreatures.ToList();
                row["damage"] = attack.GetSingleDamage(targets, creature);
                row["hits"] = attack.Repeats;
                row["total_damage"] = attack.GetTotalDamage(targets, creature);
            }
            result.Add(row);
        }
        return result;
    }

    public static List<Dictionary<string, object?>> Capture(RunState run, Func<object, string?> reference,
        PublicCombatCounters? counters = null)
    {
        lock (Gate)
        {
            var memory = new List<Dictionary<string, object?>>();
            var history = Track(run);
            var player = run.Players[0];
            memory.Add(new() { ["entity_type"] = "history_rule", ["content_id"] = "question_previous_shop",
                ["enabled"] = new { value = history.PreviousPointHadShop, known = history.PreviousPointHadShop.HasValue, applicable = true } });
            foreach (var type in new[] { RoomType.Monster, RoomType.Elite, RoomType.Boss, RoomType.Event })
                memory.Add(Probability("potion_drop", type.ToString(),
                    history.Odds.PotionProbability(type == RoomType.Elite, ForcedPotion(player, type))));
            // Shop eligibility depends on the chosen node's children and the
            // previous room. Export both conditional distributions, never pretend
            // that a single unconditional distribution applies to every branch.
            foreach (bool blocked in new[] { false, true })
                foreach (var pair in history.Odds.RoomProbabilities(Eligible(run, blocked ? new[] { RoomType.Shop } : Array.Empty<RoomType>())))
                    memory.Add(Probability("question_room", (blocked ? "shop_blocked:" : "shop_allowed:") + pair.Key, pair.Value));
            var combat = player.Creature.CombatState as CombatState;
            if (!CombatManager.Instance.IsInProgress || combat == null) return memory;
            if (counters != null && HasRelic(player, "HISTORY_COURSE"))
            {
                memory.Add(LastAttack("history_course_this_turn", counters.LastAttackThisTurn));
                memory.Add(LastAttack("history_course_last_player_turn", counters.LastAttackLastPlayerTurn));
            }
            var previous = Combats.GetOrCreateValue(combat);
            if (PublicCardTags.Supported) previous.Stuns.Observe(combat);
            foreach (var enemy in combat.Enemies)
            {
                string? owner = reference(enemy);
                if (owner == null) continue;
                bool fromStart = previous.ObservedStart || previous.ObservedSpawns.Contains(enemy);
                if (previous.Previous.TryGetValue(enemy, out var intents) && intents.Count > 0)
                {
                    foreach (var intent in intents)
                        memory.Add(new(intent) { ["entity_type"] = "previous_intent", ["owner_ref"] = owner,
                            ["known"] = true, ["applicable"] = true });
                }
                else
                    memory.Add(new() { ["entity_type"] = "previous_intent", ["owner_ref"] = owner,
                        ["known"] = fromStart || previous.Previous.ContainsKey(enemy),
                        ["applicable"] = !fromStart && !previous.Previous.ContainsKey(enemy) });
                if (previous.IntentHistory.TryGetValue(enemy, out var turns))
                    memory[^1]["intent_history"] = turns.ToArray();
                memory[^1]["history_from_start"] = fromStart;
                previous.Stuns.Write(enemy, memory[^1]);
                if (previous.ReplacedDisplays.TryGetValue(enemy, out var replaced))
                    memory[^1]["replaced_intent"] = replaced;
                // These encounter layouts display distinct stable room positions.
                // They remain identifiable after another enemy leaves an earlier slot.
                if (enemy.SlotName is "first" or "second" or "third" or "fourth"
                    or "wriggler1" or "wriggler2" or "wriggler3" or "wriggler4")
                    memory[^1]["intent_origin_slot"] = enemy.SlotName;
            }
            if (player.PlayerCombatState is { } pcs)
            {
                int order = 0;
                foreach (var (card, min, max) in Draws.GetOrCreateValue(pcs.DrawPile).KnownRanges(pcs.DrawPile.Cards.Count))
                {
                    if (reference(card) is not string owner) continue;
                    var fact = new Dictionary<string, object?> { ["entity_type"] = "known_draw_position",
                        ["owner_ref"] = owner, ["min_position"] = min, ["max_position"] = max,
                        ["draw_order"] = order++, ["known"] = true };
                    if (min == max) fact["position"] = min;
                    memory.Add(fact);
                }
            }
            return memory;
        }
    }

    private static Dictionary<string, object?> LastAttack(string scope, CardModel? card)
    {
        var row = new Dictionary<string, object?> { ["entity_type"] = "history_rule",
            ["scope"] = scope, ["known"] = true, ["applicable"] = card != null };
        if (card != null)
        {
            row["content_id"] = card.Id.ToString();
            row["upgrade_level"] = card.CurrentUpgradeLevel;
            row["enchantment"] = card.Enchantment?.Id.ToString();
            row["enchantment_amount"] = card.Enchantment?.Amount;
            row["affliction"] = card.Affliction?.Id.ToString();
            row["affliction_amount"] = card.Affliction?.Amount;
        }
        return row;
    }

    private static Dictionary<string, object?> Probability(string kind, string scope, float? value) => new()
    {
        ["entity_type"] = "history_probability", ["content_id"] = kind, ["scope"] = scope,
        ["probability"] = new { value, known = value.HasValue, applicable = true },
    };
}
