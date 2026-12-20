using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.UI.Dispatching;

namespace StarLight;

/// The agent process and the line protocol to it. One JSON object per line each way.
public sealed class Agent
{
    private readonly DispatcherQueue _ui;
    private Process? _process;
    private bool _stopping;

    public event Action<JsonObject>? Event;

    public Agent(DispatcherQueue ui) => _ui = ui;

    /// How to start the agent: STARLIGHT_AGENT if set, else the copy beside the app,
    /// else `starlight-agent` on the PATH.
    private static (string file, string arguments) Command()
    {
        var line = Environment.GetEnvironmentVariable("STARLIGHT_AGENT");
        if (!string.IsNullOrWhiteSpace(line))
        {
            var parts = line.Split(' ', 2);
            return (parts[0], parts.Length > 1 ? parts[1] : "");
        }
        var bundled = Path.Combine(AppContext.BaseDirectory, "agent", "starlight-agent.exe");
        return (System.IO.File.Exists(bundled) ? bundled : "starlight-agent", "");
    }

    public void Start()
    {
        var (file, arguments) = Command();
        var info = new ProcessStartInfo(file, arguments)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardInputEncoding = new UTF8Encoding(false),
        };
        info.Environment["PYTHONUNBUFFERED"] = "1";
        info.Environment["PYTHONIOENCODING"] = "utf-8";
        try
        {
            _process = Process.Start(info);
        }
        catch (Exception error)
        {
            Raise(new JsonObject
            {
                ["event"] = "error", ["kind"] = "agent",
                ["text"] = $"The StarLight agent could not be started: {error.Message}",
            });
            return;
        }
        if (_process is null) return;
        _process.EnableRaisingEvents = true;
        _process.Exited += (_, _) => Ended();
        _process.OutputDataReceived += (_, e) =>
        {
            if (string.IsNullOrWhiteSpace(e.Data)) return;
            try
            {
                if (JsonNode.Parse(e.Data) is JsonObject message) Raise(message);
            }
            catch (JsonException) { /* not ours */ }
        };
        _process.BeginOutputReadLine();
        Send(new JsonObject { ["op"] = "hello", ["version"] = 1 });
    }

    private void Raise(JsonObject message) => _ui.TryEnqueue(() => Event?.Invoke(message));

    private void Ended()
    {
        if (_stopping) return;
        // It should never exit by itself. Say so, then bring it back.
        Raise(new JsonObject { ["event"] = "state", ["connection"] = "connecting", ["mode"] = "" });
        Task.Delay(2000).ContinueWith(_ =>
        {
            if (_stopping) return;
            _ui.TryEnqueue(() =>
            {
                Start();
                Event?.Invoke(new JsonObject { ["event"] = "agent_restarted" });
            });
        });
    }

    public void Send(JsonObject request)
    {
        try
        {
            _process?.StandardInput.WriteLine(request.ToJsonString());
            _process?.StandardInput.Flush();
        }
        catch (Exception) { /* the agent went away; Ended() brings it back */ }
    }

    public void Stop()
    {
        _stopping = true;
        Send(new JsonObject { ["op"] = "quit" });
        try
        {
            if (_process is { HasExited: false } && !_process.WaitForExit(3000)) _process.Kill();
        }
        catch (Exception) { }
    }
}
