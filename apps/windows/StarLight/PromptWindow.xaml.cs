using Microsoft.UI;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Input;
using Microsoft.UI.Xaml.Media;
using Windows.Graphics;
using Windows.System;
using Windows.UI;

namespace StarLight;

/// The text box: a borderless, always-on-top window with the system acrylic backdrop,
/// and replies underneath. It is excluded from screen capture, so the model never
/// sees it.
public sealed partial class PromptWindow : Window, IDisposable
{
    private const int WidthDip = 480, BarDip = 40, HotKeyId = 1;
    private readonly IntPtr _hwnd;
    private readonly Native.SubclassProc _proc;       // kept alive for the window's lifetime
    private IntPtr _previous;                         // the window that had the keyboard
    private Action? _action;
    private bool _open;

    public event Action<string>? Submitted;
    public event Action? Escaped, SettingsRequested, StopRequested, QuitRequested;

    public PromptWindow()
    {
        InitializeComponent();
        _hwnd = WinRT.Interop.WindowNative.GetWindowHandle(this);
        if (AppWindow.Presenter is OverlappedPresenter presenter)
        {
            presenter.IsAlwaysOnTop = true;
            presenter.IsResizable = false;
            presenter.IsMaximizable = false;
            presenter.IsMinimizable = false;
            presenter.SetBorderAndTitleBar(false, false);
        }
        AppWindow.IsShownInSwitchers = false;
        Native.RoundCorners(_hwnd);
        Native.SetWindowDisplayAffinity(_hwnd, Native.WDA_EXCLUDEFROMCAPTURE);

        _proc = WindowProc;
        Native.SetWindowSubclass(_hwnd, _proc, IntPtr.Zero, IntPtr.Zero);
        Native.RegisterHotKey(_hwnd, HotKeyId,
            Native.MOD_CONTROL | Native.MOD_ALT | Native.MOD_NOREPEAT, Native.VK_SPACE);
        Native.AddTrayIcon(_hwnd, Path.Combine(AppContext.BaseDirectory, "Assets", "starlight.ico"));
        Root.SizeChanged += (_, _) => Fit();
        Closed += (_, _) => Dispose();
    }

    private IntPtr WindowProc(IntPtr hwnd, uint message, IntPtr wParam, IntPtr lParam,
                              IntPtr id, IntPtr data)
    {
        if (message == Native.WM_HOTKEY && wParam.ToInt32() == HotKeyId)
        {
            Toggle();
            return IntPtr.Zero;
        }
        if (message == Native.WM_APP_TRAY)
        {
            var mouse = lParam.ToInt32() & 0xFFFF;
            if (mouse == Native.WM_LBUTTONUP) Toggle();
            else if (mouse == Native.WM_RBUTTONUP) SettingsRequested?.Invoke();
            return IntPtr.Zero;
        }
        return Native.DefSubclassProc(hwnd, message, wParam, lParam);
    }

    // ---- showing and hiding --------------------------------------------------
    public void Toggle()
    {
        if (_open) HideBox();
        else ShowBox();
    }

    public void ShowBox()
    {
        _open = true;
        var foreground = Native.GetForegroundWindow();
        if (foreground != _hwnd) _previous = foreground;
        Fit();
        AppWindow.Show();
        Native.SetForegroundWindow(_hwnd);
        Input.Focus(FocusState.Programmatic);
    }

    public void HideBox()
    {
        _open = false;
        AppWindow.Hide();
        HandBack();
    }

    /// Windows cannot type into a window without activating it, so give the keyboard
    /// back to the app the user was in before the agent acts.
    private void HandBack()
    {
        if (_previous != IntPtr.Zero) Native.SetForegroundWindow(_previous);
    }

    /// Centred, in the upper part of the screen, sized to the bar plus any reply.
    private void Fit()
    {
        var scale = Root.XamlRoot?.RasterizationScale ?? 1.0;
        var area = DisplayArea.GetFromWindowId(AppWindow.Id, DisplayAreaFallback.Primary).WorkArea;
        var reply = ReplyArea.Visibility == Visibility.Visible ? ReplyArea.ActualHeight : 0;
        var width = (int)(WidthDip * scale);
        var height = (int)((BarDip + reply) * scale);
        AppWindow.MoveAndResize(new RectInt32(
            area.X + (area.Width - width) / 2, area.Y + (int)(area.Height * 0.22), width, height));
    }

    // ---- content ----------------------------------------------------------------
    public void SetDot(string state)
    {
        Color colour = state switch
        {
            "ready" => Colors.LimeGreen,
            "busy" => Colors.DodgerBlue,
            "attention" => Colors.OrangeRed,
            "connecting" => Colors.Orange,
            _ => Colors.Gray,
        };
        Dot.Fill = new SolidColorBrush(colour);
    }

    public void SetReply(string text, string? button = null, Action? action = null)
    {
        Reply.Text = text;
        ReplyArea.Visibility = text.Length == 0 ? Visibility.Collapsed : Visibility.Visible;
        _action = action;
        Action.Content = button ?? "";
        Action.Visibility = button is null ? Visibility.Collapsed : Visibility.Visible;
        ReplyArea.UpdateLayout();
        Fit();
    }

    public void ClearText() => Input.Text = "";

    private void OnKeyDown(object sender, KeyRoutedEventArgs e)
    {
        if (e.Key == VirtualKey.Enter)
        {
            var typed = Input.Text.Trim();
            if (typed.Length > 0)
            {
                Input.Text = "";
                HandBack();
                Submitted?.Invoke(typed);
            }
            e.Handled = true;
        }
        else if (e.Key == VirtualKey.Escape)
        {
            Escaped?.Invoke();                       // stops a task; never closes the box
            e.Handled = true;
        }
    }

    private void OnAction(object sender, RoutedEventArgs e) => _action?.Invoke();
    private void OnStop(object sender, RoutedEventArgs e) => StopRequested?.Invoke();
    private void OnSettings(object sender, RoutedEventArgs e) => SettingsRequested?.Invoke();
    private void OnQuit(object sender, RoutedEventArgs e) => QuitRequested?.Invoke();

    public void Dispose()
    {
        Native.UnregisterHotKey(_hwnd, HotKeyId);
        Native.RemoveTrayIcon(_hwnd);
    }
}
