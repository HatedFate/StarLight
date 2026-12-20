using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;

namespace StarLight;

public sealed partial class SettingsWindow : Window
{
    private readonly AgentSettings _settings;

    public event Action<AgentSettings, string>? Saved, CheckRequested;

    public SettingsWindow(AgentSettings settings, string token)
    {
        InitializeComponent();
        _settings = settings;
        Select(Source, settings.Source);
        Select(Provider, settings.Provider);
        Select(Coordinates, settings.Coordinates);
        Select(Commands, settings.Commands);
        Server.Text = settings.Server;
        Endpoint.Text = settings.Endpoint;
        Model.Text = settings.Model;
        Host.Text = settings.Host;
        Token.Password = token;
        Execute.IsOn = settings.Execute;
        History.IsOn = settings.History;
        ShowRows();
    }

    private static void Select(ComboBox box, string tag)
    {
        foreach (var item in box.Items.OfType<ComboBoxItem>())
        {
            if ((string)item.Tag == tag) box.SelectedItem = item;
        }
        if (box.SelectedItem is null && box.Items.Count > 0) box.SelectedIndex = 0;
    }

    private static string Tag(ComboBox box) => (box.SelectedItem as ComboBoxItem)?.Tag as string ?? "";

    private void OnSourceChanged(object sender, SelectionChangedEventArgs e) => ShowRows();

    /// Only the fields that apply to the chosen place are shown.
    private void ShowRows()
    {
        if (Server is null) return;                  // still loading
        var source = Tag(Source);
        Visibility When(bool shown) => shown ? Visibility.Visible : Visibility.Collapsed;
        Server.Visibility = When(source == "server");
        Endpoint.Visibility = When(source == "endpoint");
        Provider.Visibility = When(source == "provider");
        Model.Visibility = When(source != "server");
        Host.Visibility = When(source == "launch");
        Token.Visibility = When(source != "launch");
        Coordinates.Visibility = When(source != "server");
    }

    private AgentSettings Read()
    {
        _settings.Source = Tag(Source);
        _settings.Provider = Tag(Provider);
        _settings.Coordinates = Tag(Coordinates);
        _settings.Commands = Tag(Commands);
        _settings.Server = Server.Text.Trim();
        _settings.Endpoint = Endpoint.Text.Trim();
        _settings.Model = Model.Text.Trim();
        _settings.Host = Host.Text.Trim();
        _settings.Execute = Execute.IsOn;
        _settings.History = History.IsOn;
        return _settings;
    }

    private void OnSave(object sender, RoutedEventArgs e) => Saved?.Invoke(Read(), Token.Password);

    private void OnCheck(object sender, RoutedEventArgs e)
    {
        CheckResult.Text = "Checking\u2026";
        CheckRequested?.Invoke(Read(), Token.Password);
    }

    public void ShowCheck(string text) => CheckResult.Text = text;

    public void AppendLog(string line)
    {
        Log.Text += line + "\n";
        if (Log.Text.Length > 20000) Log.Text = Log.Text[^15000..];
    }
}
