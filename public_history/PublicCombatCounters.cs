using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Afflictions;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Orbs;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.ValueProps;

namespace Spire.PublicHistory;

public sealed class PublicCombatCounters
{
    public Dictionary<string, int> PlayerCounts { get; private set; } = null!;
    private readonly Dictionary<Creature, (int Own, int Allied)> _targetHits = new();
    private readonly Dictionary<CardModel, (int Current, int Previous)> _instancePlays = new();
    public Dictionary<CardModel, CardPlay> Resolving { get; } = new();
    public CardModel? LastAttackThisTurn { get; private set; }
    public CardModel? LastAttackLastPlayerTurn { get; private set; }
    public bool LostHpThisTurn { get; private set; }
    private int _nonlethalHpLostThisTurn;

    // Both relic callbacks see surviving damage events from the current player turn.
    public int? RelicAllowance(RelicModel relic)
    {
        if (!PublicCardTags.Supported) return null;
        return relic.Id.Entry switch
        {
            "BEATING_REMNANT" => System.Math.Max(0, (int)relic.DynamicVars["MaxHpLoss"].BaseValue - _nonlethalHpLostThisTurn),
            "DEMON_TONGUE" => _nonlethalHpLostThisTurn == 0 ? 1 : 0,
            _ => null
        };
    }

    public Dictionary<string, int> TargetHits(Creature target)
    {
        _targetHits.TryGetValue(target, out var hits);
        return new() { ["hits_from_player_this_turn"] = hits.Own, ["hits_from_allies_this_turn"] = hits.Allied };
    }

    // Called for combat piles only: permanent deck cards are separate instances.
    public Dictionary<string, int>? InstancePlays(CardModel card)
    {
        if (card is not (Fetch or Bolas or ThrummingHatchet)) return null;
        _instancePlays.TryGetValue(card, out var plays);
        var counts = new Dictionary<string, int> { ["instance_plays_this_turn"] = plays.Current };
        if (card is Bolas or ThrummingHatchet) counts["instance_plays_last_player_turn"] = plays.Previous;
        return counts;
    }

    // Use the same start-of-play log as Nostalgia and Juggling's on-acquire rule.
    // It includes auto-plays and repeated plays and survives acquiring a new power.
    public static PublicCombatCounters? Read(Player player)
    {
        var combat = player.Creature.CombatState;
        if (combat == null || !CombatManager.Instance.IsInProgress) return null;
        var counters = new PublicCombatCounters();
        var osty = player.Osty;
        bool historyCourse = player.Relics.Any(r => r is HistoryCourse);
        int plays = 0, attacks = 0, skills = 0, powers = 0, finished = 0;
        int series = 0, finishedAttacks = 0, finishedSkills = 0, finishedShivs = 0, manualFinished = 0;
        int drawn = 0, extraDraws = 0, discarded = 0, exhausted = 0, energy = 0, stars = 0, orbs = 0;
        int finishedCombat = 0, etherealCombat = 0, ostyAttacks = 0, doomApplications = 0;
        int statusDraws = 0, boundCards = 0, blocksFromCards = 0, lightning = 0, generatedCombat = 0;
        int melodyMask = 0;
        var blockPlays = new HashSet<CardPlay>();
        int drawnCombat = 0, exhaustedCombat = 0, hpLossesCombat = 0, unblockedLastTurn = 0, unblockedThisTurn = 0;
        foreach (var entry in CombatManager.Instance.History.Entries)
        {
            bool thisTurn = entry.HappenedThisTurn(combat);
            // Same boundary as MelodyCmd.PlayedThisTurn, including replays and automatic plays.
            if (thisTurn && PublicCardTags.UsesV114Rules && entry is CardPlayStartedEntry melodyStart && melodyStart.CardPlay.Player == player)
                melodyMask |= PublicCardTags.Mask(melodyStart.CardPlay.Card);
            if (thisTurn && !PublicCardTags.UsesV114Rules && entry is CardPlayFinishedEntry melody && melody.CardPlay.Player == player)
                melodyMask |= PublicCardTags.Mask(melody.CardPlay.Card);
            if (entry is CardPlayStartedEntry started) counters.Resolving[started.CardPlay.Card] = started.CardPlay;
            else if (entry is CardPlayFinishedEntry ended) counters.Resolving.Remove(ended.CardPlay.Card);
            if (entry is CardGeneratedEntry created && created.Creator == player) generatedCombat++;
            if (entry is CardExhaustedEntry) exhaustedCombat++;
            if (thisTurn && entry is BlockGainedEntry block && block.CardPlay?.Player == player
                && block.Props.IsCardOrMonsterMove() && (!PublicCardTags.UsesV114Rules || blockPlays.Add(block.CardPlay))) blocksFromCards++;
            if (thisTurn && entry is DamageReceivedEntry hit && hit.Dealer is { } dealer
                && dealer.Side == player.Creature.Side && hit.Result.Props.IsPoweredAttack())
            {
                counters._targetHits.TryGetValue(hit.Receiver, out var hits);
                if (dealer == player.Creature) hits.Own++;
                else hits.Allied++;
                counters._targetHits[hit.Receiver] = hits;
            }
            if (entry is CreatureAttackedEntry && entry.Actor == osty && thisTurn)
                ostyAttacks++;
            if (entry is PowerReceivedEntry received && received.Applier == player.Creature
                && received.Power is MegaCrit.Sts2.Core.Models.Powers.DoomPower && thisTurn)
                doomApplications++;
            if (entry.Actor != player.Creature) continue;
            if (entry is OrbChanneledEntry channel)
            {
                orbs++;
                if (channel.Orb is LightningOrb) lightning++;
            }
            if (entry is CardDrawnEntry) drawnCombat++;
            if (entry is DamageReceivedEntry damage)
            {
                if (damage.Result.UnblockedDamage > 0)
                {
                    hpLossesCombat++;
                    if (thisTurn)
                    {
                        counters.LostHpThisTurn = true;
                        if (!damage.Result.WasTargetKilled) counters._nonlethalHpLostThisTurn += damage.Result.UnblockedDamage;
                    }
                }
                if (!damage.Result.WasFullyBlocked && entry.HappenedLastPlayerTurn(player)) unblockedLastTurn++;
                if (!damage.Result.WasFullyBlocked && thisTurn) unblockedThisTurn++;
            }
            if (entry is CardPlayFinishedEntry resolved)
            {
                finishedCombat++;
                if (resolved.WasEthereal) etherealCombat++;
                if (historyCourse && resolved.CardPlay.Card is { Type: CardType.Attack, IsDupe: false } attack)
                {
                    if (thisTurn) counters.LastAttackThisTurn = attack;
                    if (entry.HappenedLastPlayerTurn(player)) counters.LastAttackLastPlayerTurn = attack;
                }
                if (resolved.CardPlay.Card is Fetch or Bolas or ThrummingHatchet)
                {
                    var card = resolved.CardPlay.Card;
                    counters._instancePlays.TryGetValue(card, out var playsByInstance);
                    if (thisTurn) playsByInstance.Current++;
                    if (entry.HappenedLastPlayerTurn(player)) playsByInstance.Previous++;
                    counters._instancePlays[card] = playsByInstance;
                }
            }
            if (!thisTurn) continue;
            switch (entry)
            {
                case CardPlayStartedEntry play:
                    plays++;
                    if (play.CardPlay.IsFirstInSeries) series++;
                    switch (play.CardPlay.Card.Type)
                    {
                        case CardType.Attack: attacks++; break;
                        case CardType.Skill: skills++; break;
                        case CardType.Power: powers++; break;
                    }
                    break;
                case CardPlayFinishedEntry end:
                    finished++;
                    if (!end.CardPlay.IsAutoPlay) manualFinished++;
                    if (end.CardPlay.Card.Type == CardType.Attack) finishedAttacks++;
                    if (end.CardPlay.Card.Type == CardType.Skill) finishedSkills++;
                    if (end.CardPlay.Card.Tags.Contains(CardTag.Shiv)) finishedShivs++;
                    break;
                case CardDrawnEntry draw:
                    drawn++;
                    if (draw.Card.Type == CardType.Status) statusDraws++;
                    if (!draw.FromHandDraw) extraDraws++;
                    break;
                case CardAfflictedEntry afflicted when afflicted.Affliction is Bound: boundCards++; break;
                case CardDiscardedEntry: discarded++; break;
                case CardExhaustedEntry: exhausted++; break;
                case EnergySpentEntry spent: energy += spent.Amount; break;
                case StarsModifiedEntry changed when changed.Amount > 0: stars += changed.Amount; break;
            }
        }
        counters.PlayerCounts = new()
        {
            ["cards_played_this_turn"] = plays, ["attacks_played_this_turn"] = attacks,
            ["skills_played_this_turn"] = skills, ["powers_played_this_turn"] = powers,
            ["cards_finished_this_turn"] = finished, ["cards_drawn_this_turn"] = drawn,
            ["cards_discarded_this_turn"] = discarded, ["cards_exhausted_this_turn"] = exhausted,
            ["energy_spent_this_turn"] = energy, ["orbs_channeled_this_combat"] = orbs,
            ["play_series_this_turn"] = series, ["attacks_finished_this_turn"] = finishedAttacks,
            ["skills_finished_this_turn"] = finishedSkills, ["shivs_finished_this_turn"] = finishedShivs,
            ["manual_plays_finished_this_turn"] = manualFinished, ["extra_draws_this_turn"] = extraDraws,
            ["stars_gained_this_turn"] = stars, ["osty_attacks_this_turn"] = ostyAttacks,
            ["doom_applications_this_turn"] = doomApplications, ["cards_finished_this_combat"] = finishedCombat,
            ["ethereal_cards_finished_this_combat"] = etherealCombat,
            ["status_cards_drawn_this_turn"] = statusDraws, ["cards_bound_this_turn"] = boundCards,
            ["card_block_gains_this_turn"] = blocksFromCards, ["lightning_channeled_this_combat"] = lightning,
            ["cards_generated_this_combat"] = generatedCombat, ["cards_drawn_this_combat"] = drawnCombat,
            ["cards_exhausted_this_combat"] = exhaustedCombat, ["hp_loss_events_this_combat"] = hpLossesCombat,
            ["unblocked_hits_last_player_turn"] = unblockedLastTurn,
            ["unblocked_hits_this_turn"] = unblockedThisTurn,
            ["player_turn_number"] = player.PlayerCombatState!.TurnNumber,
        };
        PublicCardTags.WriteTurn(counters.PlayerCounts, melodyMask);
        PublicCardTags.WriteArrows(counters.PlayerCounts, player);
        return counters;
    }
}
