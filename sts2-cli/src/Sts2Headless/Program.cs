using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2Headless;

class Program
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false,
    };

    /// <summary>
    /// Locate the directory containing sts2.dll: STS2_LIB env, walk up from BaseDirectory, then BaseDirectory/lib.
    /// </summary>
    private static string ResolveLibDirectory()
    {
        var envLib = Environment.GetEnvironmentVariable("STS2_LIB");
        if (!string.IsNullOrWhiteSpace(envLib))
        {
            var p = Path.GetFullPath(envLib.Trim());
            if (Directory.Exists(p) && File.Exists(Path.Combine(p, "sts2.dll")))
                return p;
        }

        var dir = AppContext.BaseDirectory;
        for (var depth = 0; depth < 16 && !string.IsNullOrEmpty(dir); depth++)
        {
            var candidate = Path.Combine(dir, "lib");
            if (Directory.Exists(candidate) && File.Exists(Path.Combine(candidate, "sts2.dll")))
                return Path.GetFullPath(candidate);
            dir = Directory.GetParent(dir)?.FullName ?? "";
        }

        return Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "lib"));
    }

    static void Main(string[] args)
    {
        // Prevent unhandled exceptions from crashing the process
        AppDomain.CurrentDomain.UnhandledException += (_, e) =>
        {
            Console.Error.WriteLine($"[FATAL] Unhandled: {e.ExceptionObject}");
        };
        TaskScheduler.UnobservedTaskException += (_, e) =>
        {
            Console.Error.WriteLine($"[WARN] Unobserved task exception: {e.Exception}");
            e.SetObserved();
        };

        var libDir = ResolveLibDirectory();

        AssemblyLoadContext.Default.Resolving += (ctx, name) =>
        {
            var path = Path.Combine(libDir, name.Name + ".dll");
            if (File.Exists(path))
                return ctx.LoadFromAssemblyPath(Path.GetFullPath(path));

            // Also check game directory (via STS2_GAME_DIR env var)
            var gameDir = Environment.GetEnvironmentVariable("STS2_GAME_DIR") ?? "";
            if (!string.IsNullOrEmpty(gameDir))
            {
                path = Path.Combine(gameDir, name.Name + ".dll");
                if (File.Exists(path))
                    return ctx.LoadFromAssemblyPath(path);
            }

            return null;
        };

        var sim = new RunSimulator();
        WriteLine(new Dictionary<string, object?> { ["type"] = "ready", ["version"] = "0.2.0" });

        string? line;
        while ((line = Console.ReadLine()) != null)
        {
            line = line.Trim();
            if (string.IsNullOrEmpty(line)) continue;

            Dictionary<string, object?>? result;
            try
            {
                var cmd = JsonSerializer.Deserialize<JsonElement>(line);
                result = HandleCommand(ref sim, cmd);
            }
            catch (JsonException ex)
            {
                result = new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"Invalid JSON: {ex.Message}" };
            }
            catch (Exception ex)
            {
                result = new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"{ex.GetType().Name}: {ex.Message}", ["stack_trace"] = ex.ToString() };
            }

            if (result != null)
            {
                WriteLine(result);
                if (result.TryGetValue("type", out var resultTypeObj) &&
                    string.Equals(resultTypeObj as string, "quit_result", StringComparison.Ordinal))
                {
                    break;
                }
            }
        }
    }

    static Dictionary<string, object?>? HandleCommand(ref RunSimulator sim, JsonElement cmd)
    {
        var cmdType = cmd.GetProperty("cmd").GetString() ?? "";
        if (cmdType is "start_run" or "load_save" or "enter_anchor" or "resume_save" or "resume_fight" && sim.HasBegun)
        {
            // One simulator drives one run. The next run of this process gets a new
            // simulator once the old run has ended.
            if (sim.EndRun() is { } reason)
                return new() { ["type"] = "error", ["code"] = "run_not_ended",
                    ["message"] = "The run in progress cannot be ended: " + reason };
            sim = new RunSimulator();
        }
        if (cmdType is "start_run" or "load_save" or "action" or "set_player" or "enter_room"
            or "set_draw_order" or "quit" or "enter_anchor" or "resume_save" or "resume_fight")
            sim.InvalidateDecisionProtocol();
        switch (cmdType)
        {
            case "advance_to_boundary":
                return sim.AdvanceToBoundary();

            case "execute_candidate":
                if (!cmd.TryGetProperty("decision_id", out var decisionId) || decisionId.ValueKind != JsonValueKind.String
                    || !cmd.TryGetProperty("state_version", out var stateVersion) || stateVersion.ValueKind != JsonValueKind.Number
                    || !stateVersion.TryGetInt64(out var version)
                    || !cmd.TryGetProperty("candidate_ref", out var candidateRef) || candidateRef.ValueKind != JsonValueKind.String)
                    return new() { ["type"] = "error", ["code"] = "invalid_candidate_request" };
                long? revision = null;
                if (cmd.TryGetProperty("selection_revision", out var rev) && rev.ValueKind != JsonValueKind.Null)
                {
                    if (rev.ValueKind != JsonValueKind.Number || !rev.TryGetInt64(out var value))
                        return new() { ["type"] = "error", ["code"] = "invalid_candidate_request" };
                    revision = value;
                }
                return sim.ExecuteCandidate(decisionId.GetString()!, version, candidateRef.GetString()!, revision);

            case "start_run":
                return sim.StartRun(
                    cmd.TryGetProperty("character", out var ch) ? ch.GetString() ?? "Ironclad" : "Ironclad",
                    cmd.TryGetProperty("ascension", out var asc) ? asc.GetInt32() : 0,
                    cmd.TryGetProperty("seed", out var s) ? s.GetString() : null,
                    cmd.TryGetProperty("lang", out var lang) ? lang.GetString() ?? "en" : "en",
                    cmd.TryGetProperty("decision_protocol", out var protocol) && protocol.ValueKind == JsonValueKind.True,
                    cmd.TryGetProperty("acts", out var acts) ? acts.EnumerateArray().Select(x => x.GetString()!).ToArray() : null,
                    cmd.TryGetProperty("act_selection", out var selection) && selection.GetString() == "game"
                );

            case "action":
            {
                var action = cmd.GetProperty("action").GetString() ?? "";
                Dictionary<string, object?>? actionArgs = null;
                if (cmd.TryGetProperty("args", out var argsElem))
                {
                    actionArgs = new Dictionary<string, object?>();
                    foreach (var prop in argsElem.EnumerateObject())
                    {
                        actionArgs[prop.Name] = prop.Value.ValueKind switch
                        {
                            JsonValueKind.Number => prop.Value.GetInt32(),
                            JsonValueKind.String => prop.Value.GetString(),
                            JsonValueKind.True => true,
                            JsonValueKind.False => false,
                            _ => prop.Value.ToString(),
                        };
                    }
                }
                return sim.ExecuteAction(action, actionArgs);
            }

            case "load_save":
            {
                var savePath = cmd.TryGetProperty("path", out var sp) ? sp.GetString() : null;
                var saveJson = cmd.TryGetProperty("json", out var sj) ? sj.GetString() : null;
                if (saveJson == null && savePath != null)
                {
                    if (!File.Exists(savePath))
                        return new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"Save file not found: {savePath}" };
                    saveJson = File.ReadAllText(savePath);
                }
                if (saveJson == null)
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = "Provide 'path' or 'json' for load_save" };
                var loadLang = cmd.TryGetProperty("lang", out var le) ? (le.GetString() ?? "en") : "en";
                return sim.LoadSave(saveJson, loadLang,
                    cmd.TryGetProperty("diagnostic_protocol", out var dpl) && dpl.ValueKind == JsonValueKind.True);
            }
            case "enter_anchor":
                return sim.EnterAnchor(cmd);
            case "resume_save":
                return sim.ResumeSave(cmd);
            case "resume_fight":
                return sim.ResumeFight(cmd);
            case "anchor_room":
                return sim.AnchorRoom(cmd);
            case "anchor_state":
                return sim.AnchorState();
            case "content_info":
                return sim.ContentInfo(cmd);
            case "anchor_event":
                return sim.AnchorEvent();
            case "get_map":
                return sim.GetFullMap();
            case "public_catalog":
                return sim.PublicCatalog();

            case "set_player":
            {
                var args = new Dictionary<string, JsonElement>();
                foreach (var prop in cmd.EnumerateObject())
                    if (prop.Name != "cmd") args[prop.Name] = prop.Value;
                return sim.SetPlayer(args);
            }

            case "enter_room":
            {
                var roomType = cmd.TryGetProperty("type", out var rt) ? rt.GetString() ?? "" : "";
                var encounter = cmd.TryGetProperty("encounter", out var enc) ? enc.GetString() : null;
                var eventId = cmd.TryGetProperty("event", out var ev) ? ev.GetString() : null;
                return sim.EnterRoom(roomType, encounter, eventId,
                    cmd.TryGetProperty("decision_protocol", out var dp) && dp.ValueKind == JsonValueKind.True);
            }

            case "set_draw_order":
            {
                var cards = new List<string>();
                if (cmd.TryGetProperty("cards", out var cardsArr))
                    foreach (var c in cardsArr.EnumerateArray())
                        cards.Add(c.GetString() ?? "");
                return sim.SetDrawOrder(cards);
            }

            case "reseed":
            {
                if (!cmd.TryGetProperty("seed", out var seedValue) || !seedValue.TryGetUInt64(out var seed))
                    return new Dictionary<string, object?> { ["type"] = "error", ["message"] = "reseed needs an unsigned seed" };
                return sim.Reseed(seed);
            }

            case "write_continue_save":
            {
                var outputPath = cmd.TryGetProperty("path", out var op) ? op.GetString() : null;
                return sim.SaveCheckpoint(outputPath);
            }

            case "quit":
            {
                var outputPath = cmd.TryGetProperty("path", out var op) ? op.GetString() : null;
                if (!string.IsNullOrEmpty(outputPath))
                {
                    var saveResult = sim.SaveCheckpoint(outputPath);
                    bool saveOk = saveResult.TryGetValue("success", out var sObj) && sObj is bool b && b;
                    if (!saveOk)
                    {
                        // Save failed — do NOT clean up so the caller can retry with a different path.
                        return new Dictionary<string, object?>
                        {
                            ["type"] = "save_error",
                            ["save"] = saveResult,
                        };
                    }
                    sim.CleanUp();
                    return new Dictionary<string, object?>
                    {
                        ["type"] = "quit_result",
                        ["success"] = true,
                        ["save"] = saveResult,
                    };
                }
                sim.CleanUp();
                return new Dictionary<string, object?>
                {
                    ["type"] = "quit_result",
                    ["success"] = true,
                    ["save"] = null,
                };
            }

            default:
                return new Dictionary<string, object?> { ["type"] = "error", ["message"] = $"Unknown command: {cmdType}" };
        }
    }

    private static readonly Stream Stdout = Console.OpenStandardOutput();
    private static readonly MemoryStream Line = new();
    private static readonly byte[] NewLine = System.Text.Encoding.UTF8.GetBytes(Environment.NewLine);

    static void WriteLine(Dictionary<string, object?> data)
    {
        // Decision frames are tens of kilobytes. Send the serializer's UTF-8 as one
        // write instead of transcoding through a UTF-16 string and Console's encoder.
        Line.SetLength(0);
        JsonSerializer.Serialize(Line, data, JsonOpts);
        Line.Write(NewLine);
        // Console.Out synchronizes on itself; share its lock so no other stdout
        // writer can land inside a frame.
        lock (Console.Out)
        {
            Stdout.Write(Line.GetBuffer(), 0, (int)Line.Length);
            Stdout.Flush();
        }
    }
}
