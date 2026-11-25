using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Entities.Creatures;

namespace Spire.PublicHistory;

// Attribute an observed change using the card played, public damage, deaths and
// displayed powers. Creature refs can be renumbered when an enemy dies.
internal sealed class PublicStunHistory
{
    private readonly Dictionary<Creature, int> _shriek = new();
    private readonly Dictionary<Creature, string[]> _causes = new();
    private int _entries, _round;

    public void Observe(CombatState state)
    {
        var entries = CombatManager.Instance.History.Entries;
        int count = entries.Count();
        bool sameTurn = _round == state.RoundNumber && count >= _entries;
        if (!sameTurn) _causes.Clear();
        var recent = entries.Skip(sameTurn ? _entries : count).ToArray();
        foreach (var enemy in state.Enemies)
        {
            var powers = enemy.Powers;
            var threshold = powers.FirstOrDefault(p => p.Id.Entry == "SHRIEK_POWER");
            if (enemy.Monster?.NextMove?.Intents.Any(i => i.IntentType.ToString() == "Stun") == true)
            {
                var inputs = new List<string>();
                if (recent.OfType<CardPlayFinishedEntry>().Any(e => e.CardPlay.Target == enemy && e.CardPlay.Card.Id.Entry == "WHISTLE"))
                    inputs.Add("CARD.WHISTLE");
                var damage = recent.OfType<DamageReceivedEntry>();
                if (threshold == null && _shriek.TryGetValue(enemy, out int old) && enemy.CurrentHp <= old &&
                    damage.Any(e => e.Receiver == enemy && e.Result.UnblockedDamage > 0))
                    inputs.Add("POWER.SHRIEK_POWER");
                if (powers.Any(p => p.Id.Entry == "RAVENOUS_POWER") &&
                    damage.Any(e => e.Receiver != enemy && e.Receiver.Side == enemy.Side && e.Receiver.IsDead && e.Result.WasTargetKilled))
                    inputs.Add("POWER.RAVENOUS_POWER");
                if (inputs.Count > 0) _causes[enemy] = inputs.ToArray();
            }
            else _causes.Remove(enemy);
            if (threshold != null) _shriek[enemy] = threshold.Amount;
            else _shriek.Remove(enemy);
        }
        _entries = count;
        _round = state.RoundNumber;
    }

    public void Write(Creature enemy, Dictionary<string, object?> row)
    {
        if (_causes.TryGetValue(enemy, out var causes)) row["stun_sources"] = causes;
    }
}
