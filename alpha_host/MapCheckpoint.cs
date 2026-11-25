using System.Text.Json;
using System.Text.Json.Nodes;
using HarmonyLib;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Runs;

namespace Sts2Headless;

public sealed partial class RunSession
{
    internal static RunSession LoadMap(SerializableRun save, int floor) => Begin(async () =>
    {
        var state = RunState.FromSerializable(save);
        var manager = RunManager.Instance;
        await manager.SetUpSavedSingleplayer(state, save);
        // Native saved single-player setup enables disk persistence even for headless play.
        typeof(RunManager).GetProperty(nameof(manager.ShouldSave))!.SetValue(manager, false);
        manager.Launch();
        state.Map = new SavedActMap(save.Acts[save.CurrentActIndex].SavedMap!);
        state.ActFloor = floor;
        manager.ActionExecutor.Unpause();
    }, combatOnly: false);
}

public partial class RunSimulator
{
    private JsonObject? _entryMap;
    private string? _initialization;
    private bool _valueBoundaries;
    private JsonObject? _beforeCombat;
    private static RunSimulator? _valueHost;
    private ulong? _practiceSeed;

    internal void InstallValueBoundaries()
    {
        _valueHost = this;
        var harmony = new Harmony("spire.alpha.value-boundary");
        harmony.Patch(AccessTools.Method(typeof(Hook), nameof(Hook.BeforeCombatStart)),
            prefix: new HarmonyMethod(typeof(RunSimulator), nameof(BeforeCombatResources)));
        harmony.Patch(AccessTools.Method(typeof(RunManager), nameof(RunManager.EnterRoom)),
            prefix: new HarmonyMethod(typeof(RunSimulator), nameof(ReseedPracticeRoom)));
    }

    private static void ReseedPracticeRoom(AbstractRoom room)
    {
        if (_valueHost is not { _practiceSeed: ulong seed } host || room is not CombatRoom) return;
        host._practiceSeed = null;
        if (!Equals(host.Reseed(seed)["type"], "ok"))
            throw new InvalidOperationException("Could not reseed practice run");
    }

    private static void BeforeCombatResources(IRunState runState)
    {
        if (_valueHost is { _valueBoundaries: true } host && ReferenceEquals(host._runState, runState))
            host._beforeCombat = host.MapSave();
    }

    internal object EnableValueBoundaries()
    {
        _valueBoundaries = true;
        _beforeCombat = null;
        return new { type = "ok" };
    }

    internal object FightValueBoundary(bool died)
    {
        if (!_valueBoundaries || _beforeCombat == null) throw new InvalidOperationException("Missing fight entry resources");
        var entry = _beforeCombat;
        var context = died ? entry : MapSave();
        _beforeCombat = null;
        return new { type = "fight_value_boundary", context, entry_player = entry["players"]![0] };
    }

    private JsonObject MapSave(MapPoint? travel = null)
    {
        var state = _runState!;
        var save = JsonNode.Parse(SaveManager.ToJson(RunManager.Instance.ToSave(null)))!.AsObject();
        save["spire_alpha"] = JsonSerializer.SerializeToNode(new
        {
            version = 1, game = GameHash, floor = state.ActFloor,
            col = (int?)travel?.coord.col, row = (int?)travel?.coord.row,
        });
        save["spire_public_history"] = JsonSerializer.SerializeToNode(Spire.PublicHistory.NativeHistory.Snapshot(state));
        return save;
    }

    public Dictionary<string, object?> Checkpoint()
    {
        var decision = _session!.GetDecision();
        var save = decision.Kind == DecisionKind.Map ? MapSave() :
            _runState!.CurrentRoom is CombatRoom { ParentEventId: null } ? _entryMap : null;
        if (save == null) throw new InvalidOperationException("A map or native map fight is required for a checkpoint");
        return new() { ["type"] = "map_checkpoint", ["save"] = save };
    }

    public Dictionary<string, object?> Resume(JsonElement request, bool fight, bool valueOnly = false)
    {
        var json = request.GetProperty("save");
        var meta = json.GetProperty("spire_alpha");
        if (meta.GetProperty("version").GetInt32() != 1 || meta.GetProperty("game").GetString() != GameHash)
            throw new ArgumentException("Incompatible Alpha map checkpoint");
        var read = SaveManager.FromJson<SerializableRun>(json.GetRawText());
        if (!read.Success || read.SaveData == null) throw new ArgumentException("Invalid native run save");
        Reset();
        _collectPrivate = request.TryGetProperty("privileged", out var z) && z.GetBoolean();
        _valueBoundaries = request.TryGetProperty("value_boundaries", out var bounds) && bounds.GetBoolean();
        _session = RunSession.LoadMap(read.SaveData, meta.GetProperty("floor").GetInt32());
        _protocolAscension = read.SaveData.Ascension;
        _initialization = fight ? "fight-resume-v1" : "act-resume-v1";
        if (request.TryGetProperty("public_history", out var hist))
            Spire.PublicHistory.NativeHistory.Restore(_runState!, hist);
        RegisterProtocolMilestones();
        var d = _session.GetDecision();
        if (valueOnly)
        {
            if (!_collectPrivate) throw new ArgumentException("Map value reads require the training critic");
            if (d.Kind == DecisionKind.Map) return AdvanceToBoundary();
            if (d.Kind != DecisionKind.Stuck || _runState!.CurrentMapPoint?.PointType != MapPointType.Boss)
                throw new InvalidOperationException("Expected a native map boundary for the critic");
            // A completed act boss has no further selectable node in this act.
            var snapshot = BuildPublicSnapshot();
            return new() { ["type"] = "value_map", ["contract"] = CurrentProtocolContract,
                ["public"] = new { phase = "map", entities = snapshot.Entities, relations = snapshot.Relations, memory = snapshot.Memory },
                ["legal"] = new { candidates = Array.Empty<object>() }, ["privileged"] = CriticState(_runState) };
        }
        if (d.Kind != DecisionKind.Map) throw new InvalidOperationException("Restored boundary is not the map");
        if (!fight) return new() { ["type"] = "resume_installed", ["initialization"] = _initialization };
        int col = meta.GetProperty("col").GetInt32(), row = meta.GetProperty("row").GetInt32();
        var move = d.Choices.Select((ch,i) => (ch,i)).Single(x => x.ch.A is MapPoint p && p.coord.col == col && p.coord.row == row);
        _entryMap = MapSave((MapPoint)move.ch.A!);
        // Resolve the saved question-mark room on its original RNG, then reroll combat
        // before its first room hook, formation and opening shuffle.
        _practiceSeed = request.TryGetProperty("fresh_seed", out var fresh) ? fresh.GetUInt64() : null;
        try
        {
            _session.Choose(d, move.i);
            if (_practiceSeed.HasValue) throw new InvalidOperationException("Practice did not enter a combat room");
        }
        finally { _practiceSeed = null; }
        if (_runState!.CurrentRoom is not CombatRoom room || room.Encounter.Id.ToString() != request.GetProperty("encounter").GetString())
            throw new InvalidOperationException("Checkpoint entered a different encounter");
        return AdvanceToBoundary();
    }
}
