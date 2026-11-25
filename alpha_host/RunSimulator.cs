using System.Security.Cryptography;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Rewards;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

public partial class RunSimulator
{
    private RunSession? _session;
    private RunState? _runState => _session == null ? null : RunSession.State;
    private bool _protocolEnabled => _session != null;
    private string? _protocolFailure;
    private string _episodeId = "";
    private int _protocolAscension;
    private long _decisionSequence, _selectionBaseVersion;
    private readonly DecisionGate _decisionGate = new();
    private PendingCardChoice? _selection;

    private static readonly string GameHash = FileHash(typeof(RunState));
    private static readonly string AdapterHash = FileHash(typeof(RunSimulator));
    private static string FileHash(Type type)
    {
        using var stream = File.OpenRead(type.Assembly.Location);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }
    private Dictionary<string, object?> CurrentProtocolContract => new()
    {
        ["adapter_version"] = "alpha-native-v1", ["observation_schema"] = "public-state-v7",
        ["initialization"] = _initialization, ["action_schema"] = "candidate-v0", ["training_ready"] = _session != null,
        ["public_history_version"] = Spire.PublicHistory.OddsHistory.Version, ["fixed_ascension"] = _protocolAscension,
        ["game_assembly_sha256"] = GameHash, ["adapter_assembly_sha256"] = AdapterHash,
        ["debug_mutations_allowed"] = false, ["selection_cancel"] = "combat-or-dead-end-v1",
    };
    private static void EnsureModelDbInitialized() => Bootstrap.Init();
    private static string PublicTemplate(MegaCrit.Sts2.Core.Localization.LocString text) => text.Exists() ? text.GetRawText() : "";
    private static Dictionary<string, object?> Error(string message) => new() { ["type"] = "error", ["message"] = message };
    private static Dictionary<string, object?> ErrorWithTrace(string context, Exception ex) => Error(context + ": " + ex.Message);
    private static void Log(string message) => Console.Error.WriteLine(message);
    private Dictionary<string, object?> ProtocolError(string code) => new()
    {
        ["type"] = "decision_frame", ["contract"] = CurrentProtocolContract, ["boundary"] = "error",
        ["error"] = new { code }, ["events"] = Array.Empty<object>()
    };

    private void Reset()
    {
        if (_session != null)
        {
            UnregisterProtocolMilestones();
            _session.Dispose();
        }
        _decisionGate.Invalidate();
        _protocolEvents.Clear();
        _protocolEncounterIds.Clear();
        _protocolWon.Clear();
        _protocolLoss = _protocolVictory = _protocolPlayerDied = false;
        _protocolFailure = null;
        _selection = null;
        _episodeId = Guid.NewGuid().ToString("N");
        _entryMap = null;
        _beforeCombat = null;
        _initialization = null;
    }

    public Dictionary<string, object?> Start(JsonElement request)
    {
        Reset();
        _collectPrivate = request.TryGetProperty("privileged", out var z) && z.GetBoolean();
        _valueBoundaries = request.TryGetProperty("value_boundaries", out var bounds) && bounds.GetBoolean();
        _protocolAscension = request.GetProperty("ascension").GetInt32();
        _session = RunSession.Start(request.GetProperty("character").GetString()!.ToUpperInvariant(),
            _protocolAscension, request.GetProperty("seed").GetString()!);
        RegisterProtocolMilestones();
        return AdvanceToBoundary();
    }

    public Dictionary<string, object?> AdvanceToBoundary()
    {
        if (_protocolFailure != null) return ProtocolError(_protocolFailure);
        if (_decisionGate.Frame is { } cached) return cached;
        var run = _session ?? throw new InvalidOperationException("No active run");
        var decision = run.GetDecision();
        if (decision.Kind == DecisionKind.Stuck)
        {
            Log(GodotShim.LastErrorFull);
            return ProtocolError(decision.Context);
        }
        if (decision.Kind == DecisionKind.GameOver || _protocolVictory || _protocolLoss || _protocolPlayerDied)
            return WithProtocolEvents(new()
            {
                ["type"] = "decision_frame", ["contract"] = CurrentProtocolContract, ["boundary"] = "terminal",
                ["routing"] = new { episode_id = _episodeId, state_version = _decisionGate.StateVersion },
                ["public"] = new { phase = "terminal", outcome = new {
                    victory = run.IsVictory || _protocolVictory,
                    hp = _runState!.Players[0].Creature.CurrentHp, max_hp = _runState.Players[0].Creature.MaxHp } },
                ["legal"] = new { candidates = Array.Empty<object>() }, ["events"] = Array.Empty<object>(),
            });
        var frame = Project(run, decision);
        if (_collectPrivate) frame["privileged"] = CriticState(_runState!);
        return WithProtocolEvents(frame);
    }

    private Dictionary<string, object?> Project(RunSession run, Decision decision)
    {
        string phase = decision.Kind switch
        {
            DecisionKind.RestSite => "rest_site", DecisionKind.CardReward => "card_reward",
            DecisionKind.CardSelect => "card_select", DecisionKind.Minigame => "crystal_sphere",
            DecisionKind.Bundle => "bundle_select", _ => decision.Kind.ToString().ToLowerInvariant(),
        };
        var snapshot = BuildPublicSnapshot();
        var bindings = new List<CandidateBinding>();
        var pending = decision.Kind == DecisionKind.CardSelect ? run.Selecting : null;
        object? context = null, bank = null;
        string? selectionId = null;
        long? revision = null;
        if (pending != null)
        {
            if (!ReferenceEquals(_selection, pending)) _selectionBaseVersion = _decisionGate.StateVersion;
            _selection = pending;
            selectionId = $"{_episodeId}:select:{_selectionBaseVersion}";
            revision = _decisionGate.StateVersion - _selectionBaseVersion;
            var options = pending.Options.Select((card,i) => (card,i)).OrderBy(p =>
                JsonSerializer.Serialize(PublicSelectionCard(p.card)), StringComparer.Ordinal).ToList();
            var refs = options.ToDictionary(p => p.i, p => snapshot.AddCard(p.card, "selection"));
            int max = Math.Min(pending.Max, refs.Count), min = Math.Min(pending.Min, max);
            var selected = run.SelectedIndices;
            bool cancel = decision.Choices.Any(c => c.Kind == ActionKind.Leave);
            var meta = SpireTakeover.SelectionMetadata.FromPrompt(pending.Info?.Method ?? "", pending.Info?.PromptKey);
            context = new { mode = "buffered", source = meta.Source, operation = meta.Operation, destination = meta.Destination,
                known_masks = meta.KnownMasks, order_matters = true,
                min_total = min, max_total = max, selected_count = selected.Count, selected_refs = selected.Select(i => refs[i]),
                remaining_required = Math.Max(0, min - selected.Count), repetition_allowed = false, can_skip = false,
                can_finish = decision.Choices.Any(c => c.Kind == ActionKind.ConfirmSelection), can_cancel = cancel };
            bank = refs.Values.Select(r => Candidate("SELECT_ONE", r, r)).Append(Candidate("FINISH_SELECTION", "stop"))
                .Concat(pending.Cancelable ? new[] { Candidate("CANCEL", "cancel") } : []).ToArray();
        }
        if (FakeScreens.CrystalSphere is { IsFinished: false } grid && phase == "crystal_sphere")
        {
            snapshot.Entities.Add(new() { ["entity_type"] = "event_state", ["content_id"] = "CRYSTAL_SPHERE", ["remaining_steps"] = grid.DivinationCount });
            foreach (var tool in new[] { "Small", "Big" })
                snapshot.Entities.Add(new() { ["ref"] = "tool:" + tool, ["entity_type"] = "tool", ["content_id"] = tool });
            foreach (var cell in grid.cells)
            {
                var row = new Dictionary<string, object?> { ["ref"] = $"cell:{cell.X}:{cell.Y}", ["entity_type"] = "board_cell",
                    ["x"] = cell.X, ["y"] = cell.Y, ["revealed"] = !cell.IsHidden, ["known"] = !cell.IsHidden };
                if (!cell.IsHidden) row["content_id"] = cell.Item?.GetType().Name ?? "empty";
                snapshot.Entities.Add(row);
            }
        }
        if (decision.Kind == DecisionKind.Event && RunManager.Instance.EventSynchronizer.GetLocalEvent() is { } ev)
        {
            snapshot.Entities.Add(new() { ["ref"] = "current_event", ["entity_type"] = "event", ["content_id"] = ev.Id.ToString(),
                ["page_key"] = ev.Description?.LocEntryKey.Replace(".description", "") });
            AddDisplayedVariables(snapshot, "current_event", ev.Description);
        }
        for (int i = 0; i < decision.Choices.Count; i++)
        {
            int index = i;
            var ch = decision.Choices[index];
            void Choose()
            {
                if (ch.Kind == ActionKind.MapMove) _entryMap = MapSave((MapPoint)ch.A!);
                run.Choose(decision, index);
            }
            Dictionary<string, object?> Row(string type, string reference, string? content)
            {
                var row = new Dictionary<string, object?> { ["entity_type"] = type, ["ref"] = reference, ["content_id"] = content,
                    ["semantic_program"] = OpaqueProgram(content ?? type) };
                snapshot.Entities.Add(row);
                return row;
            }
            string? source = null, target = ch.B is Creature foe ? snapshot.Creatures[foe] : null;
            string verb, slot;
            switch (ch.Kind)
            {
                case ActionKind.PlayCard:
                    source = snapshot.Cards[(CardModel)ch.A!]; verb = "PLAY_CARD"; slot = $"play:{source}:{target ?? "none"}"; break;
                case ActionKind.EndTurn: verb = "END_TURN"; slot = "end_turn"; break;
                case ActionKind.MapMove:
                    source = snapshot.Map[((MapPoint)ch.A!).coord]; verb = "MOVE_TO_NODE"; slot = "move:" + source; break;
                case ActionKind.DiscardPotion: case ActionKind.UsePotion:
                    source = snapshot.Potions[(PotionModel)ch.A!]; verb = ch.Kind == ActionKind.UsePotion ? "USE_POTION" : "DISCARD_POTION";
                    slot = ch.Kind == ActionKind.UsePotion ? $"use:{source}:{target ?? "none"}" : "discard:" + source; break;
                case ActionKind.EventOption:
                    var option = (EventOption)ch.A!;
                    source = $"option:{index}"; Row("event_option", source, option.TextKey)["enabled"] = true;
                    if (option.Relic is { } shown)
                        snapshot.Entities.Add(new() { ["entity_type"] = "relic", ["owner_ref"] = source,
                            ["zone"] = "reward", ["content_id"] = shown.Id.ToString() });
                    var local = RunManager.Instance.EventSynchronizer.GetLocalEvent();
                    if (option.Description != null) local.DynamicVars.AddTo(option.Description);
                    if (option.Title != null) local.DynamicVars.AddTo(option.Title);
                    AddDisplayedVariables(snapshot, source, option.Title, option.Description);
                    verb = "CHOOSE_EVENT_OPTION"; slot = "event:" + source; break;
                case ActionKind.RestOption:
                    source = $"rest:{index}"; Row("rest_option", source, ch.Label); verb = "CHOOSE_REST_OPTION"; slot = source; break;
                case ActionKind.TakeReward:
                    var reward = (Reward)ch.A!;
                    source = $"reward:{RewardsFlow.Pending!.Set.Rewards.ToList().IndexOf(reward)}";
                    var row = Row("reward", source, reward switch { RelicReward r => r.Relic?.Id.ToString(),
                        PotionReward p => p.Potion?.Id.ToString(), _ => reward.GetType().Name });
                    if (reward is GoldReward gold) row["gold"] = gold.Amount;
                    if (reward is CardReward cards)
                    {
                        void Pick(Func<Choice, bool> matches)
                        {
                            Choose();
                            var menu = run.GetDecision();
                            if (menu.Kind != DecisionKind.CardReward) throw new InvalidOperationException("Card reward did not open");
                            var pick = menu.Choices.Select((c,j) => (c,j)).Single(p => matches(p.c));
                            run.Choose(menu, pick.j);
                        }
                        foreach (var card in cards.Cards)
                        {
                            var r = snapshot.AddCard(card, "reward");
                            snapshot.Relations.Add(new { source, target = r, role = "offers" });
                            bindings.Add(new(Candidate("TAKE_CARD_REWARD", $"take:{source}:{r}", r), () => true,
                                () => Pick(c => c.Kind == ActionKind.PickCardReward && ReferenceEquals(c.A, card))));
                        }
                        foreach (var alt in CardRewardAlternative.Generate(cards))
                        {
                            if (alt.AfterSelected == PostAlternateCardRewardAction.EndSelectionAndDoNotCompleteReward) continue;
                            var r = $"{source}:alternative:{alt.OptionId}";
                            Row("reward_alternative", r, alt.OptionId);
                            snapshot.Relations.Add(new { source, target = r, role = "offers" });
                            bindings.Add(new(Candidate("CHOOSE_REWARD_ALTERNATIVE", r, r), () => true,
                                () => Pick(c => c.Kind == ActionKind.CardRewardAlt && c.Key == Vocab.Alt(alt.OptionId))));
                        }
                        continue;
                    }
                    verb = "TAKE_REWARD"; slot = "take:" + source; break;
                case ActionKind.PickCardReward:
                    source = snapshot.AddCard((CardModel)ch.A!, "reward"); verb = "TAKE_CARD_REWARD"; slot = "take:" + source; break;
                case ActionKind.CardRewardAlt:
                    source = $"reward:alternative:{ch.Label}"; Row("reward_alternative", source, ch.Label);
                    verb = "CHOOSE_REWARD_ALTERNATIVE"; slot = source; break;
                case ActionKind.SelectCard:
                    source = snapshot.Cards[(CardModel)ch.A!]; verb = "SELECT_ONE"; slot = source; break;
                case ActionKind.ConfirmSelection: verb = "FINISH_SELECTION"; slot = "stop"; break;
                case ActionKind.PickBundle:
                    source = $"bundle:{(int)ch.F0}";
                    Row("bundle", source, "bundle")["cards"] = FakeScreens.Bundle!.Bundles[(int)ch.F0].Select(PublicSelectionCard).ToArray();
                    verb = "SELECT_BUNDLE"; slot = source; break;
                case ActionKind.Buy:
                    source = $"shop:{index}";
                    Row("shop_item", source, (ch.A as AbstractModel)?.Id.ToString() ?? ch.A!.GetType().Name)["price"] = ch.F0;
                    if (ch.A is CardModel offered)
                        snapshot.Relations.Add(new { source, target = snapshot.AddCard(offered, "shop"), role = "offers" });
                    verb = "BUY_ITEM"; slot = "buy:" + source; break;
                case ActionKind.None when ch.Label == "OPEN_CHEST": verb = "OPEN_CHEST"; slot = "open"; break;
                case ActionKind.PickRelic:
                    source = $"treasure:{index}"; Row("relic", source, ((RelicModel)ch.A!).Id.ToString())["zone"] = "treasure";
                    verb = "TAKE_TREASURE_RELIC"; slot = "take:" + source; break;
                case ActionKind.Leave when pending != null: verb = "CANCEL"; slot = "cancel"; break;
                case ActionKind.Leave when decision.Kind == DecisionKind.Rewards: verb = "LEAVE_REWARDS"; slot = "leave_rewards"; break;
                case ActionKind.SkipRelic: case ActionKind.Leave: verb = "LEAVE_ROOM"; slot = "leave"; break;
                case ActionKind.MinigameCell:
                    var tool = ch.F2 == 0 ? "Small" : "Big";
                    source = "tool:" + tool; target = $"cell:{(int)ch.F0}:{(int)ch.F1}";
                    verb = "DIVINE_CELL"; slot = $"{tool}:{target}"; break;
                default: throw new InvalidOperationException($"Unmapped {decision.Kind}/{ch.Kind}");
            }
            var candidate = Candidate(verb, slot, source, target);
            if (ch.Kind == ActionKind.PlayCard && ch.A is CardModel { Type: CardType.Attack } attack)
            {
                var previews = new List<Dictionary<string, object?>>();
                foreach (var (enemy, enemyRef) in snapshot.Creatures)
                    if (enemy.Side != attack.Owner.Creature.Side && (target == null || enemyRef == target)
                        && snapshot.HandAttacks.TryGetValue((attack, enemy), out var handPreview))
                    {
                        var preview = new Dictionary<string, object?>(handPreview);
                        if (attack.TargetType == MegaCrit.Sts2.Core.Entities.Cards.TargetType.RandomEnemy &&
                            preview.Remove("hits", out var randomHits) && randomHits != null)
                            candidate["hits"] = randomHits;
                        previews.Add(preview);
                    }
                candidate["public_previews"] = previews;
            }
            bindings.Add(new(candidate, () => true, Choose));
        }
        return PublishDecision(phase, snapshot.Entities, bindings, context, bank, selectionId, revision, snapshot.Relations, snapshot.Memory);
    }
}
