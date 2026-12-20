import AppKit
import SwiftUI

final class SettingsModel: ObservableObject {
    @Published var settings = Store.loadSettings()
    @Published var token = Store.loadToken()
    @Published var connection = "off"
    @Published var checkResult = ""
    @Published var log: [String] = []
    @Published var canSeeScreen = false
    @Published var canControl = false
    var onConnect: (() -> Void)?
    var onCheck: (() -> Void)?

    func append(_ line: String) {
        log.append(line)
        if log.count > 500 { log.removeFirst(log.count - 500) }
    }

    func refreshPermissions() {
        canSeeScreen = CGPreflightScreenCaptureAccess()
        canControl = CGPreflightPostEventAccess()
    }

    func save() {
        Store.save(settings)
        Store.saveToken(token)
        onConnect?()
    }
}

enum Permissions {
    static func openPrivacy(_ pane: String) {
        let address = "x-apple.systempreferences:com.apple.preference.security?\(pane)"
        if let url = URL(string: address) { NSWorkspace.shared.open(url) }
    }
}

struct SettingsView: View {
    @ObservedObject var model: SettingsModel

    var body: some View {
        TabView {
            connection.tabItem { Label("Connection", systemImage: "network") }
            control.tabItem { Label("Control", systemImage: "cursorarrow.click") }
            log.tabItem { Label("Log", systemImage: "text.alignleft") }
        }
        .frame(width: 520, height: 420)
        .padding(12)
    }

    private var connection: some View {
        Form {
            Picker("Runs on", selection: $model.settings.source) {
                Text("StarLight server (stateful)").tag("server")
                Text("Model server that is running").tag("endpoint")
                Text("Hosted API").tag("provider")
                Text("Launch vLLM / SGLang").tag("launch")
            }
            switch model.settings.source {
            case "server":
                TextField("StarLight server", text: $model.settings.server)
                SecureField("Server token", text: $model.token)
            case "endpoint":
                TextField("Server address", text: $model.settings.endpoint)
                TextField("Model", text: $model.settings.model)
                SecureField("API key (optional)", text: $model.token)
            case "provider":
                Picker("Provider", selection: $model.settings.provider) {
                    Text("GPT").tag("gpt")
                    Text("Claude").tag("claude")
                    Text("Gemini").tag("gemini")
                }
                TextField("Model", text: $model.settings.model)
                SecureField("API key", text: $model.token)
            default:
                TextField("Model to serve", text: $model.settings.model)
                TextField("Launch on (ssh)", text: $model.settings.host)
            }
            if model.settings.source != "server" {
                Picker("Coordinates", selection: $model.settings.coordinates) {
                    Text("Pixels").tag("pixel")
                    Text("0 to 1000 grid").tag("norm1000")
                }
            }
            HStack {
                Button("Check Connection") { model.onCheck?() }
                Spacer()
                Text(statusText).foregroundStyle(.secondary)
                Button("Save and Connect") { model.save() }.keyboardShortcut(.defaultAction)
            }
            if !model.checkResult.isEmpty {
                Text(model.checkResult).font(.system(.caption, design: .monospaced))
                    .textSelection(.enabled)
            }
            Text("The token is stored in your Keychain.").font(.caption)
                .foregroundStyle(.secondary)
        }
        .formStyle(.grouped)
    }

    private var statusText: String {
        switch model.connection {
        case "connected": return "Connected"
        case "connecting": return "Connecting\u{2026}"
        default: return "Not connected"
        }
    }

    private var control: some View {
        Form {
            Section("What StarLight may do") {
                Picker("Commands", selection: $model.settings.commands) {
                    Text("Click only").tag("basic")
                    Text("Pointer and keyboard").tag("all")
                }
                Toggle("Send real mouse and keyboard input", isOn: $model.settings.execute)
                    .onChange(of: model.settings.execute) { _ in model.save() }   // at once
                Text("Off: StarLight only shows what it would do. On: it acts. Touching "
                     + "the mouse or keyboard pauses it, and it carries on when you stop.")
                    .font(.caption).foregroundStyle(.secondary)
                Toggle("Attach earlier screens to each task", isOn: $model.settings.history)
            }
            Section("Permissions") {
                permission("See the screen", granted: model.canSeeScreen,
                           pane: "Privacy_ScreenCapture") { CGRequestScreenCaptureAccess() }
                permission("Control the mouse and keyboard", granted: model.canControl,
                           pane: "Privacy_Accessibility") { CGRequestPostEventAccess() }
                Text("After granting a permission, quit and reopen StarLight.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            HStack {
                Spacer()
                Button("Save and Connect") { model.save() }
            }
        }
        .formStyle(.grouped)
        .onAppear { model.refreshPermissions() }
    }

    private func permission(_ title: String, granted: Bool, pane: String,
                            request: @escaping () -> Bool) -> some View {
        HStack {
            Image(systemName: granted ? "checkmark.circle.fill" : "exclamationmark.circle.fill")
                .foregroundStyle(granted ? .green : .orange)
            Text(title)
            Spacer()
            if !granted {
                Button("Allow\u{2026}") {
                    _ = request()
                    Permissions.openPrivacy(pane)
                }
            } else {
                Text("Allowed").foregroundStyle(.secondary)
            }
        }
    }

    private var log: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 2) {
                    ForEach(Array(model.log.enumerated()), id: \.offset) { index, line in
                        Text(line).font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled).id(index)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(8)
            }
            .onChange(of: model.log.count) { count in
                proxy.scrollTo(count - 1, anchor: .bottom)
            }
        }
    }
}
