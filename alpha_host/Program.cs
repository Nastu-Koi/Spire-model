using System.Runtime.CompilerServices;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;

Stream output = Console.OpenStandardOutput();
Console.SetOut(Console.Error);
GameAssemblies.Register();
Host.Serve(output);

internal static class Host
{
    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static void Serve(Stream stream)
    {
        Bootstrap.Init();
        Spire.PublicHistory.NativeHistory.Install(new Harmony("spire.alpha.history"));
        RewardsFlow.AutoGold = RewardsFlow.AutoRelics = false;
        Observation.FormatOverride = Observation.FormatAll;
        using var writer = new BinaryWriter(stream);
        void Send(object response)
        {
            var payload = JsonSerializer.SerializeToUtf8Bytes(response);
            writer.Write(payload.Length);
            writer.Write(payload);
            writer.Flush();
        }
        var adapter = new RunSimulator();
        adapter.InstallValueBoundaries();
        Send(new { type = "ready" });
        while (Console.ReadLine() is { } line)
        {
            try
            {
                using var doc = JsonDocument.Parse(line);
                var request = doc.RootElement;
                Send(request.GetProperty("cmd").GetString() switch
                {
                    "checkpoint" => adapter.Checkpoint(),
                    "enable_value_boundaries" => adapter.EnableValueBoundaries(),
                    "fight_value_boundary" => adapter.FightValueBoundary(request.GetProperty("died").GetBoolean()),
                    "read_value_map" => adapter.Resume(request, fight: false, valueOnly: true),
                    "resume_save" => adapter.Resume(request, fight: false),
                    "resume_fight" => adapter.Resume(request, fight: true),
                    "reseed" => adapter.Reseed(request.GetProperty("seed").GetUInt64()),
                    "start_run" => adapter.Start(request),
                    "advance_to_boundary" => adapter.AdvanceToBoundary(),
                    "public_catalog" => adapter.PublicCatalog(),
                    "execute_candidate" => adapter.ExecuteCandidate(request.GetProperty("decision_id").GetString()!,
                        request.GetProperty("state_version").GetInt64(), request.GetProperty("candidate_ref").GetString()!,
                        request.TryGetProperty("selection_revision", out var rev) ? rev.GetInt64() : null),
                    _ => throw new ArgumentException("Unsupported Alpha command: " + request.GetProperty("cmd")),
                });
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine(ex);
                Send(new { type = "error", message = ex.GetBaseException().Message });
            }
        }
    }
}
