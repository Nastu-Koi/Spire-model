using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

public partial class RunSimulator
{
    private bool _collectPrivate;

    // The training-only forecast uses Alpha's copy of the monster-AI RNG stream.
    private static object CriticState(RunState state)
    {
        var rows = new List<object>();
        void Add(string kind, string symbol, int order, int act)
            => rows.Add(new { kind, symbol, order, act });
        var player = state.Players[0];
        if (CombatManager.Instance.IsInProgress)
        {
            var pile = player.PlayerCombatState!.DrawPile.Cards;
            for (int i = 0; i < pile.Count; i++) Add("draw", pile[i].Id.ToString(), i, 0);
            var combat = player.Creature.CombatState!;
            var enemies = combat.Enemies;
            var next = Observation.CriticNextRolls(combat);
            for (int i = 0; i < enemies.Count; i++)
                if (enemies[i].Monster is { NextMove: { } selected } monster)
                {
                    Add("selected_move", Vocab.Move(monster, selected.StateId), i, 0);
                    if (selected.StateId == "STUNNED" && selected.FollowUpStateId is { } resume)
                        Add("stun_followup", Vocab.Move(monster, resume), i, 0);
                    else if (next != null && next.TryGetValue(monster, out var projected))
                        Add("next_roll", Vocab.Move(monster, projected), i, 0);
                }
        }
        for (int a = state.CurrentActIndex; a < state.Acts.Count; a++)
        {
            int offset = a - state.CurrentActIndex;
            var room = state.Acts[a].GetRoomsDebug();
            void Remaining<T>(string kind, List<T> values, int visited) where T : AbstractModel
            {
                for (int i = visited; i < values.Count; i++)
                    Add(kind, values[i].Id.ToString(), i - visited, offset);
            }
            Remaining("normal", room.normalEncounters, room.normalEncountersVisited);
            Remaining("elite", room.eliteEncounters, room.eliteEncountersVisited);
            Remaining("event", room.events, room.eventsVisited);
            Add("boss", room.Boss.Id.ToString(), 0, offset);
            if (room.SecondBoss != null) Add("boss", room.SecondBoss.Id.ToString(), 1, offset);
            if (offset > 0 && room.HasAncient) Add("ancient", room.Ancient.Id.ToString(), 0, offset);
        }
        return rows;
    }
}

public sealed partial class Observation
{
    internal static Dictionary<MonsterModel, string>? CriticNextRolls(ICombatState combat)
        => SimulateNextRolls(combat);
}
