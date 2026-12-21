import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    private let agent = Agent()
    private let panel = PromptPanel()
    private let model = SettingsModel()
    private var settingsWindow: NSWindow?
    private var statusItem: NSStatusItem?
    private var hotKey: HotKey?
    private var open = false                    // the text box: toggled only by the user
    private let launched = Date()
    private var connection = "off"
    private var mode = ""
    private weak var previousApp: NSRunningApplication?

    // ---- launch -------------------------------------------------------------
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.applicationIconImage = Assets.logo
        buildMenus()
        panel.onSubmit = { [weak self] text in self?.submit(text) }
        panel.onEscape = { [weak self] in self?.escape() }
        panel.onStop = { [weak self] in self?.stop() }
        panel.onMenu = { [weak self] view in self?.popUpMenu(from: view) }
        panel.onMoved = { Store.panelTopLeft = $0 }
        panel.place(at: Store.panelTopLeft)

        hotKey = HotKey { [weak self] in self?.toggle() }
        NSWorkspace.shared.notificationCenter.addObserver(
            self, selector: #selector(appActivated(_:)),
            name: NSWorkspace.didActivateApplicationNotification, object: nil)

        model.onConnect = { [weak self] in self?.connect() }
        model.onCheck = { [weak self] in self?.check() }
        agent.onEvent = { [weak self] event in self?.handle(event) }
        agent.start()
        connect()
        show()                                  // launching counts as the first click
        if CommandLine.arguments.contains("--ui-test") { startTestHook() }
    }

    /// A click on the Dock icon: show the text box, or hide it if it is showing.
    func applicationShouldHandleReopen(_ sender: NSApplication,
                                       hasVisibleWindows flag: Bool) -> Bool {
        // macOS can send one of these as part of starting up. Launching already shows the
        // box, so a "click" in the first moments must not immediately hide it again.
        if Date().timeIntervalSince(launched) > 1.5 { toggle() }
        return false
    }

    func applicationWillTerminate(_ notification: Notification) { agent.stop() }

    @objc private func appActivated(_ note: Notification) {
        let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication
        if let app, app.processIdentifier != ProcessInfo.processInfo.processIdentifier {
            previousApp = app
        }
    }

    // ---- the text box ---------------------------------------------------------
    func toggle() { open ? hide() : show() }

    func show() {
        open = true
        panel.open()
    }

    func hide() {
        open = false
        panel.orderOut(nil)
        handBack()
    }

    /// Give the screen back to the app the user was in, so the agent acts on it and
    /// not on StarLight.
    private func handBack() {
        if NSApp.isActive, let previousApp, !previousApp.isTerminated {
            previousApp.activate()
        }
    }

    private func submit(_ text: String) {
        handBack()
        panel.setDot(.busy)
        panel.setReply(nil)                    // the dot shows it is working
        agent.send(["op": "say", "text": text, "history": model.settings.history])
    }

    private func escape() {
        if ["ready", "generating", "checking", "waiting", "verifying"].contains(mode) {
            stop()
        } else {
            panel.text = ""
        }
    }

    @objc private func stop() {
        agent.send(["op": "stop"])
        panel.setReply(nil)
    }

    @objc private func undoLast() { submit("undo") }

    @objc private func approve() { agent.send(["op": "approve"]) }

    // ---- the agent ---------------------------------------------------------------
    private func connect() {
        Store.save(model.settings)
        agent.send(["op": "start", "settings": model.settings.asDictionary(),
                    "token": model.token])
    }

    private func check() {
        model.checkResult = "Checking\u{2026}"
        agent.send(["op": "check", "settings": model.settings.asDictionary(),
                    "token": model.token])
    }

    /// Everything the agent reports also goes to ~/Library/Logs/StarLight/app.log.
    private lazy var logFile: FileHandle? = {
        let folder = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Logs/StarLight")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let file = folder.appendingPathComponent("app.log")
        if (try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0) ?? 0 > 2_000_000 {
            try? FileManager.default.removeItem(at: file)
        }
        if !FileManager.default.fileExists(atPath: file.path) {
            FileManager.default.createFile(atPath: file.path, contents: nil)
        }
        let handle = try? FileHandle(forWritingTo: file)
        handle?.seekToEndOfFile()
        return handle
    }()

    private func record(_ event: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: event, options: [.sortedKeys]),
              let line = String(data: data, encoding: .utf8) else { return }
        let stamp = ISO8601DateFormatter().string(from: Date())
        logFile?.write(Data("\(stamp) \(line)\n".utf8))
    }

    private func handle(_ event: [String: Any]) {
        record(event)
        let text = event["text"] as? String ?? ""
        switch event["event"] as? String {
        case "state":
            connection = event["connection"] as? String ?? "off"
            mode = event["mode"] as? String ?? ""
            model.connection = connection
            updateDot()
        case "notice":
            notice(kind: event["kind"] as? String ?? "", text: text,
                   reason: event["reason"] as? String ?? "",
                   hint: event["hint"] as? String ?? "")
        case "error":
            failure(kind: event["kind"] as? String ?? "other", text: text)
        case "log":
            model.append(event["line"] as? String ?? "")
        case "check":
            model.checkResult = text
        case "agent_restarted":
            connect()
        default:
            break
        }
    }

    private func updateDot() {
        if connection != "connected" {
            panel.setDot(connection == "connecting" ? .connecting : .off)
        } else if mode == "paused" {
            panel.setDot(.attention)
        } else if ["ready", "generating", "checking", "waiting", "verifying"].contains(mode) {
            panel.setDot(.busy)
        } else {
            panel.setDot(.ready)
        }
    }

    private func notice(kind: String, text: String, reason: String, hint: String) {
        switch kind {
        case "say", "undo", "direct":
            panel.setReply(text)
        case "done":
            panel.setReply(text.isEmpty ? "Done." : "Done. \(text)")
        case "dry_run":
            panel.setReply("I would: \(text)\nPreview only. Turn on real input in Settings "
                           + "to have me do it.",
                           buttons: [("Settings", { [weak self] in self?.showSettings() })])
        case "paused":
            switch reason {
            case "dry_run", "stop":
                break
            case "takeover":
                break                           // the red dot says it; it resumes by itself
            case "needs_approval":
                panel.setReply("This action needs your approval.",
                               buttons: [("Approve", { [weak self] in self?.approve() })])
            case "disconnected":
                break                           // the orange dot says it; it reconnects by itself
            default:
                panel.setReply(hint.isEmpty ? "Paused: \(reason). Tell me what to do next."
                               : hint.prefix(1).uppercased() + hint.dropFirst())
            }
        default:
            break
        }
    }

    private func failure(kind: String, text: String) {
        panel.setDot(.attention)
        switch kind {
        case "unauthorized":
            panel.setReply("The server did not accept the token.",
                           buttons: [("Settings", { [weak self] in self?.showSettings() })])
        case "permission":
            // The agent's wording is written for a terminal; here the app is StarLight.
            let screen = text.lowercased().contains("screen")
            panel.setReply(screen
                ? "StarLight needs permission to see the screen. Allow StarLight under "
                  + "System Settings \u{203A} Privacy & Security \u{203A} Screen & System "
                  + "Audio Recording, then quit and reopen StarLight."
                : "StarLight needs permission to control the mouse and keyboard. Allow "
                  + "StarLight under System Settings \u{203A} Privacy & Security \u{203A} "
                  + "Accessibility, then quit and reopen StarLight.",
                buttons: [("Open System Settings", {
                    Permissions.openPrivacy(screen ? "Privacy_ScreenCapture"
                                            : "Privacy_Accessibility")
                })])
        case "settings":
            panel.setReply(text, buttons: [("Settings", { [weak self] in
                self?.showSettings() })])
        case "agent", "version":
            panel.setReply(text)
        default:
            break                               // a passing failure: it retries by itself
        }
    }

    // ---- menus ---------------------------------------------------------------------
    private func commandMenu() -> NSMenu {
        let menu = NSMenu()
        menu.addItem(withTitle: "Show or Hide the Text Box", action: #selector(toggleFromMenu),
                     keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Stop", action: #selector(stop), keyEquivalent: "")
        menu.addItem(withTitle: "Undo Last Action", action: #selector(undoLast), keyEquivalent: "")
        menu.addItem(withTitle: "Approve the Waiting Action", action: #selector(approve),
                     keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Settings\u{2026}", action: #selector(showSettings),
                     keyEquivalent: ",")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Quit StarLight", action: #selector(NSApplication.terminate(_:)),
                     keyEquivalent: "q")
        for item in menu.items where item.action != #selector(NSApplication.terminate(_:)) {
            item.target = self
        }
        return menu
    }

    private func popUpMenu(from view: NSView) {
        commandMenu().popUp(positioning: nil, at: NSPoint(x: 0, y: view.bounds.height + 6),
                            in: view)
    }

    @objc private func toggleFromMenu() { toggle() }

    private func buildMenus() {
        // The standard Edit menu, so cut, copy and paste work in the text box.
        let main = NSMenu()
        let appItem = NSMenuItem()
        appItem.submenu = commandMenu()
        main.addItem(appItem)
        let editItem = NSMenuItem()
        let edit = NSMenu(title: "Edit")
        edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        edit.addItem(.separator())
        edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)),
                     keyEquivalent: "a")
        editItem.submenu = edit
        main.addItem(editItem)
        NSApp.mainMenu = main

        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let icon = Assets.logo.copy() as? NSImage
        icon?.size = NSSize(width: 18, height: 18)
        item.button?.image = icon
        item.menu = commandMenu()
        statusItem = item
    }

    @objc func showSettings() {
        if settingsWindow == nil {
            let window = NSWindow(contentViewController: NSHostingController(
                rootView: SettingsView(model: model)))
            window.title = "StarLight Settings"
            window.styleMask = [.titled, .closable, .miniaturizable]
            window.isReleasedWhenClosed = false
            // Above the floating text box, which would otherwise cover it.
            window.level = NSWindow.Level(rawValue: NSWindow.Level.floating.rawValue + 1)
            window.center()
            settingsWindow = window
        }
        model.refreshPermissions()
        NSApp.activate(ignoringOtherApps: true)
        settingsWindow?.makeKeyAndOrderFront(nil)
    }

    // ---- driving the interface without a person (used when testing) --------------------
    private func startTestHook() {
        Thread.detachNewThread { [weak self] in
            while let line = readLine() {
                let parts = line.split(separator: " ", maxSplits: 1).map(String.init)
                DispatchQueue.main.async {
                    guard let self else { return }
                    switch parts.first {
                    case "toggle": self.toggle()
                    case "type": self.panel.text = parts.count > 1 ? parts[1] : ""
                    case "say": self.submit(parts.count > 1 ? parts[1] : "")
                    case "settings": self.showSettings()
                    case "reply":
                        print("REPLY \(self.panel.replyText.replacingOccurrences(of: "\n", with: " | "))")
                        fflush(stdout)
                    case "state":
                        print("STATE open=\(self.open) visible=\(self.panel.isVisible) "
                              + "key=\(self.panel.isKeyWindow) active=\(NSApp.isActive) "
                              + "connection=\(self.connection) mode=\(self.mode) "
                              + "hotkey=\(self.hotKey?.registered ?? false) "
                              + "frame=\(Int(self.panel.frame.minX)),\(Int(self.panel.frame.minY)),"
                              + "\(Int(self.panel.frame.width))x\(Int(self.panel.frame.height))")
                        fflush(stdout)
                    case "quit": NSApp.terminate(nil)
                    default: break
                    }
                }
            }
        }
    }
}
