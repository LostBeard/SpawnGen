using System.Collections.Concurrent;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Pairing;
using SpawnGen.Hive;

namespace SpawnGen.Server;

/// <summary>
/// The owner device's pairing over HTTP (the Studio's "Add a device", when this server is the hive owner: ServerOptions.HiveOwnerFolder):
/// <list type="bullet">
/// <item><c>POST /hive/pair</c> (optional <c>?minutes=</c>): issues an invite and listens for the device that scans it; answers its id and the
/// invite (hex, for a QR code or to paste).</item>
/// <item><c>GET /hive/pair/{id}</c>: <c>waiting</c>, <c>confirm</c> (with the device's 6-digit code and label: compare it with the device),
/// <c>paired</c> or <c>failed</c> (with why).</item>
/// <item><c>POST /hive/pair/{id}/confirm?match=true|false</c>: the owner's answer.</item>
/// </list>
/// On success the owner folder keeps the new registry and, when this server is itself a member, its running membership takes it at once.
/// </summary>
public sealed class HivePairings(ServerOptions options, IServiceProvider services, ILogger<HivePairings> log)
{
    sealed class Pairing
    {
        public required string Invite { get; init; }
        public string State = "waiting";
        public string? Code, Label, Detail;
        public TaskCompletionSource<bool>? Answer;
    }

    readonly ConcurrentDictionary<string, Pairing> _pairings = new();

    public static void Map(WebApplication app)
    {
        // what the Studio's Hive panel shows: is this server the hive's owner (it can add devices), is it a member, and with whom
        app.MapGet("/hive/status", (HivePairings p) => Results.Json(p.Status()));
        app.MapPost("/hive/pair", async (HivePairings p, double? minutes) => await p.StartAsync(minutes ?? 5) is { } started
            ? Results.Json(new { id = started.Id, invite = started.Invite })
            : Results.Json(new { error = "This server is not a hive owner (set SpawnGen:HiveOwnerFolder; create a hive with 'hive init')." }, statusCode: 409));
        app.MapGet("/hive/pair/{id}", (HivePairings p, string id) => p._pairings.TryGetValue(id, out var x)
            ? Results.Json(new { state = x.State, code = x.Code, label = x.Label, detail = x.Detail })
            : Results.NotFound());
        app.MapPost("/hive/pair/{id}/confirm", (HivePairings p, string id, bool match) =>
        {
            if (!p._pairings.TryGetValue(id, out var x) || x.Answer is null) return Results.NotFound();
            x.Answer.TrySetResult(match);
            return Results.Ok();
        });
    }

    object Status()
    {
        var member = services.GetService<HiveService>()?.Member;
        return new
        {
            owner = !string.IsNullOrWhiteSpace(options.HiveOwnerFolder) && File.Exists(Path.Combine(options.HiveOwnerFolder, "registry.bin")),
            member = member is not null,
            device = member?.DeviceId,
            sessions = member?.Sessions ?? 0,
        };
    }

    async Task<(string Id, string Invite)?> StartAsync(double minutes)
    {
        if (string.IsNullOrWhiteSpace(options.HiveOwnerFolder) || !File.Exists(Path.Combine(options.HiveOwnerFolder, "registry.bin"))) return null;
        var crypto = new DotNetCrypto();
        var id = Guid.NewGuid().ToString("N");
        var shown = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        Pairing? pairing = null;
        var run = HivePairing.HostAsync(crypto, options.HiveOwnerFolder, TimeSpan.FromMinutes(Math.Clamp(minutes, 0.5, 30)),
            invite => { shown.TrySetResult(Convert.ToHexString(invite.ToBytes()).ToLowerInvariant()); return Task.CompletedTask; },
            async prompt =>
            {
                var answer = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                pairing!.Code = prompt.ShortCode;
                pairing.Label = prompt.Label;
                pairing.Answer = answer;
                pairing.State = "confirm";
                return await answer.Task;
            });
        // the invite is shown before anything else can happen; a failure before that ends the request
        if (await Task.WhenAny(shown.Task, run) != shown.Task) { await run; return null; }
        pairing = new Pairing { Invite = shown.Task.Result };
        _pairings[id] = pairing;
        _ = FinishAsync(pairing, run);
        return (id, pairing.Invite);
    }

    async Task FinishAsync(Pairing pairing, Task<PairingResult> run)
    {
        try
        {
            var result = await run;
            pairing.Detail = result.Succeeded ? null : $"{result.Outcome}: {result.Detail}";
            if (result.Succeeded && services.GetService<HiveService>()?.Member is { } member)
                await member.AcceptRegistryAsync(await File.ReadAllBytesAsync(Path.Combine(options.HiveOwnerFolder!, "registry.bin")));
            pairing.State = result.Succeeded ? "paired" : "failed";
        }
        catch (Exception e)
        {
            log.LogWarning("[hive] pairing: {Message}", e.Message);
            pairing.Detail = e.Message;
            pairing.State = "failed";
        }
    }
}
