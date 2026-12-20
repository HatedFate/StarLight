using System.Text.Json;
using System.Text.Json.Serialization;
using Windows.Security.Credentials;

namespace StarLight;

/// What the agent needs to open a session. Names match the Python side
/// (starlight.app.session.Settings). The token is kept apart, in Credential Manager.
public sealed class AgentSettings
{
    [JsonPropertyName("source")] public string Source { get; set; } = "server";
    [JsonPropertyName("server")] public string Server { get; set; } = "ws://127.0.0.1:8700";
    [JsonPropertyName("endpoint")] public string Endpoint { get; set; } = "http://127.0.0.1:8000";
    [JsonPropertyName("model")] public string Model { get; set; } = "";
    [JsonPropertyName("provider")] public string Provider { get; set; } = "gpt";
    [JsonPropertyName("key_env")] public string KeyEnv { get; set; } = "";
    [JsonPropertyName("host")] public string Host { get; set; } = "";
    [JsonPropertyName("commands")] public string Commands { get; set; } = "all";
    [JsonPropertyName("coordinates")] public string Coordinates { get; set; } = "norm1000";
    [JsonPropertyName("execute")] public bool Execute { get; set; }
    [JsonPropertyName("history")] public bool History { get; set; }
}

public static class Store
{
    private const string Resource = "StarLight";
    private const string User = "token";

    private static string Folder => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "StarLight");

    private static string File => Path.Combine(Folder, "shell-settings.json");

    public static AgentSettings LoadSettings()
    {
        try
        {
            var settings = JsonSerializer.Deserialize<AgentSettings>(System.IO.File.ReadAllText(File))
                           ?? new AgentSettings();
            settings.Execute = false;                 // never start armed
            return settings;
        }
        catch (Exception)
        {
            return new AgentSettings();
        }
    }

    public static void Save(AgentSettings settings)
    {
        try
        {
            Directory.CreateDirectory(Folder);
            System.IO.File.WriteAllText(File, JsonSerializer.Serialize(settings));
        }
        catch (Exception) { /* settings are a convenience only */ }
    }

    /// The token: the environment first (for development), then Credential Manager.
    public static string LoadToken()
    {
        var fromEnvironment = Environment.GetEnvironmentVariable("STARLIGHT_TOKEN");
        if (!string.IsNullOrEmpty(fromEnvironment)) return fromEnvironment;
        try
        {
            var credential = new PasswordVault().Retrieve(Resource, User);
            credential.RetrievePassword();
            return credential.Password;
        }
        catch (Exception)
        {
            return "";
        }
    }

    public static void SaveToken(string token)
    {
        var vault = new PasswordVault();
        try { vault.Remove(vault.Retrieve(Resource, User)); } catch (Exception) { }
        if (!string.IsNullOrEmpty(token)) vault.Add(new PasswordCredential(Resource, User, token));
    }
}
