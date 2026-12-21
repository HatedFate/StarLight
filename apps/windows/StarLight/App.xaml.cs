using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Xaml;

namespace StarLight;

/// Wires the text box, the settings window and the agent together. All behaviour
/// (connecting, reconnecting, resuming) lives in the agent; this only shows it.
public partial class App : Application
{
    private Agent? _agent;
    private PromptWindow? _prompt;
    private SettingsWindow? _settingsWindow;
    private AgentSettings _settings = Store.LoadSettings();
    private string _token = Store.LoadToken();
    private string _connection = "off", _mode = "";

    private static readonly string[] Busy = { "ready", "generating", "checking", "waiting", "verifying" };

    public App() => InitializeComponent();

    protected override void OnLaunched(LaunchActivatedEventArgs args)
    {
        _prompt = new PromptWindow();
        _prompt.Submitted += Submit;
        _prompt.Escaped += Escape;
        _prompt.SettingsRequested += ShowSettings;
        _prompt.StopRequested += Stop;
        _prompt.QuitRequested += Quit;

        _agent = new Agent(DispatcherQueue.GetForCurrentThread());
        _agent.Event += Handle;
        _agent.Start();
        Connect();
        _prompt.ShowBox();                           // launching counts as the first click
    }

    private void Connect()
    {
        Store.Save(_settings);
        _agent?.Send(new JsonObject
        {
            ["op"] = "start",
            ["settings"] = JsonSerializer.SerializeToNode(_settings),
            ["token"] = _token,
        });
    }

    private void Submit(string text)
    {
        _prompt!.SetDot("busy");
        _prompt.SetReply("");                        // the dot shows it is working
        _agent?.Send(new JsonObject { ["op"] = "say", ["text"] = text, ["history"] = _settings.History });
    }

    private void Escape()
    {
        if (Busy.Contains(_mode)) Stop();
        else _prompt!.ClearText();
    }

    private void Stop()
    {
        _agent?.Send(new JsonObject { ["op"] = "stop" });
        _prompt!.SetReply("");
    }

    private void Quit()
    {
        _agent?.Stop();
        _prompt?.Dispose();
        Exit();
    }

    private void ShowSettings()
    {
        if (_settingsWindow is null)
        {
            _settingsWindow = new SettingsWindow(_settings, _token);
            _settingsWindow.Saved += (settings, token) =>
            {
                _settings = settings;
                _token = token;
                Store.SaveToken(token);
                Connect();
            };
            _settingsWindow.CheckRequested += (settings, token) => _agent?.Send(new JsonObject
            {
                ["op"] = "check",
                ["settings"] = JsonSerializer.SerializeToNode(settings),
                ["token"] = token,
            });
            _settingsWindow.Closed += (_, _) => _settingsWindow = null;
        }
        _settingsWindow.Activate();
    }

    private static string Text(JsonObject message, string key) =>
        message[key]?.GetValue<string>() ?? "";

    private void Handle(JsonObject message)
    {
        var text = Text(message, "text");
        switch (Text(message, "event"))
        {
            case "state":
                _connection = Text(message, "connection");
                _mode = Text(message, "mode");
                UpdateDot();
                break;
            case "notice":
                Notice(Text(message, "kind"), text, Text(message, "reason"), Text(message, "hint"));
                break;
            case "error":
                Failure(Text(message, "kind"), text);
                break;
            case "log":
                _settingsWindow?.AppendLog(Text(message, "line"));
                break;
            case "check":
                _settingsWindow?.ShowCheck(text);
                break;
            case "agent_restarted":
                Connect();
                break;
        }
    }

    private void UpdateDot()
    {
        if (_connection != "connected") _prompt!.SetDot(_connection == "connecting" ? "connecting" : "off");
        else if (_mode == "paused") _prompt!.SetDot("attention");
        else _prompt!.SetDot(Busy.Contains(_mode) ? "busy" : "ready");
    }

    private void Notice(string kind, string text, string reason, string hint)
    {
        switch (kind)
        {
            case "say":
            case "undo":
            case "direct":
                _prompt!.SetReply(text);
                break;
            case "done":
                _prompt!.SetReply(text.Length == 0 ? "Done." : $"Done. {text}");
                break;
            case "dry_run":
                _prompt!.SetReply($"I would: {text}\nPreview only. Turn on real input in Settings "
                                  + "to have me do it.", "Settings", ShowSettings);
                break;
            case "paused":
                switch (reason)
                {
                    case "dry_run":
                    case "stop":
                        break;
                    case "takeover":                  // the dot says it; it resumes by itself
                        break;
                    case "needs_approval":
                        _prompt!.SetReply("This action needs your approval.", "Approve",
                            () => _agent?.Send(new JsonObject { ["op"] = "approve" }));
                        break;
                    case "disconnected":              // the dot says it; it reconnects by itself
                        break;
                    default:
                        _prompt!.SetReply(hint.Length == 0
                            ? $"Paused: {reason}. Tell me what to do next." : hint);
                        break;
                }
                break;
        }
    }

    private void Failure(string kind, string text)
    {
        _prompt!.SetDot("attention");
        switch (kind)
        {
            case "unauthorized":
                _prompt.SetReply("The server did not accept the token.", "Settings", ShowSettings);
                break;
            case "settings":
                _prompt.SetReply(text, "Settings", ShowSettings);
                break;
            case "agent":
            case "version":
            case "permission":
                _prompt.SetReply(text);
                break;
            default:                                  // a passing failure: it retries by itself
                break;
        }
    }
}
