import AppKit

/// The text box: a small borderless floating bar in the style of the system search
/// bar. Nothing is shown under it except what the model says and what needs an answer.
///
/// It takes the keyboard without making StarLight the active app, so the app being
/// controlled stays in front, and it is excluded from screen capture, so the model
/// never sees it.
final class PromptPanel: NSPanel, NSTextFieldDelegate {
    static let width: CGFloat = 480
    static let barHeight: CGFloat = 40

    var onSubmit: ((String) -> Void)?
    var onEscape: (() -> Void)?
    var onStop: (() -> Void)?
    var onMenu: ((NSView) -> Void)?
    var onMoved: ((CGPoint) -> Void)?

    private let effect = NSVisualEffectView()
    private let field = NSTextField()
    private let dot = NSView()
    private let stopButton = NSButton()         // takes the dot's place while a task runs
    private let reply = NSTextField(wrappingLabelWithString: "")
    private let buttons = NSStackView()
    private let separator = NSBox()
    private var topLeft = CGPoint.zero
    private var actions: [() -> Void] = []

    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { false }

    init() {
        super.init(contentRect: NSRect(x: 0, y: 0, width: Self.width, height: Self.barHeight),
                   styleMask: [.borderless, .nonactivatingPanel], backing: .buffered,
                   defer: false)
        isFloatingPanel = true
        level = .floating
        hidesOnDeactivate = false
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        isMovableByWindowBackground = true
        // Not in screenshots, so the model never sees its own text box. (A developer can
        // set STARLIGHT_SHOW_IN_CAPTURE to photograph the interface.)
        if ProcessInfo.processInfo.environment["STARLIGHT_SHOW_IN_CAPTURE"] == nil {
            sharingType = .none
        }
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        animationBehavior = .utilityWindow

        effect.material = .popover             // the system's own blurred surface
        effect.blendingMode = .behindWindow
        effect.state = .active
        effect.wantsLayer = true
        effect.layer?.cornerRadius = 13
        effect.layer?.cornerCurve = .continuous
        effect.layer?.masksToBounds = true
        contentView = effect
        build()
    }

    private func build() {
        field.isBordered = false
        field.drawsBackground = false
        field.focusRingType = .none
        field.font = .systemFont(ofSize: 16, weight: .regular)
        field.placeholderString = "Ask StarLight to do something"
        field.lineBreakMode = .byTruncatingHead
        field.cell?.usesSingleLineMode = true
        field.delegate = self

        dot.wantsLayer = true
        dot.layer?.cornerRadius = 4
        setDot(.connecting)

        stopButton.image = NSImage(systemSymbolName: "stop.circle.fill",
                                   accessibilityDescription: "Stop")
        stopButton.symbolConfiguration = .init(pointSize: 16, weight: .regular)
        stopButton.isBordered = false
        stopButton.contentTintColor = .systemRed
        stopButton.toolTip = "Stop and take over (Esc)"
        stopButton.target = self
        stopButton.action = #selector(pressStop)
        stopButton.isHidden = true

        let more = NSButton(title: "\u{22EF}", target: self, action: #selector(showMenu(_:)))
        more.isBordered = false
        more.font = .systemFont(ofSize: 14)
        more.contentTintColor = .secondaryLabelColor

        separator.boxType = .separator
        reply.font = .systemFont(ofSize: 13)
        reply.textColor = .labelColor
        reply.isSelectable = true
        reply.maximumNumberOfLines = 12
        reply.preferredMaxLayoutWidth = Self.width - 32
        buttons.orientation = .horizontal
        buttons.spacing = 8

        for view in [field, dot, stopButton, more, separator, reply, buttons] as [NSView] {
            view.translatesAutoresizingMaskIntoConstraints = false
            effect.addSubview(view)
        }
        let bar = Self.barHeight
        NSLayoutConstraint.activate([
            field.leadingAnchor.constraint(equalTo: effect.leadingAnchor, constant: 14),
            field.centerYAnchor.constraint(equalTo: effect.topAnchor, constant: bar / 2),
            field.trailingAnchor.constraint(equalTo: dot.leadingAnchor, constant: -14),
            dot.widthAnchor.constraint(equalToConstant: 8),
            dot.heightAnchor.constraint(equalToConstant: 8),
            dot.centerYAnchor.constraint(equalTo: field.centerYAnchor),
            dot.trailingAnchor.constraint(equalTo: more.leadingAnchor, constant: -8),
            stopButton.centerXAnchor.constraint(equalTo: dot.centerXAnchor),
            stopButton.centerYAnchor.constraint(equalTo: dot.centerYAnchor),
            more.trailingAnchor.constraint(equalTo: effect.trailingAnchor, constant: -9),
            more.centerYAnchor.constraint(equalTo: field.centerYAnchor),
            separator.topAnchor.constraint(equalTo: effect.topAnchor, constant: bar),
            separator.leadingAnchor.constraint(equalTo: effect.leadingAnchor),
            separator.trailingAnchor.constraint(equalTo: effect.trailingAnchor),
            reply.topAnchor.constraint(equalTo: separator.bottomAnchor, constant: 10),
            reply.leadingAnchor.constraint(equalTo: effect.leadingAnchor, constant: 16),
            reply.trailingAnchor.constraint(equalTo: effect.trailingAnchor, constant: -16),
            buttons.topAnchor.constraint(equalTo: reply.bottomAnchor, constant: 9),
            buttons.trailingAnchor.constraint(equalTo: effect.trailingAnchor, constant: -14),
        ])
        setReply(nil)
    }

    // ---- showing and placing ---------------------------------------------
    /// Centred in the upper part of the screen, like the system search bar, unless
    /// the user has moved it.
    func place(at saved: CGPoint?) {
        guard let screen = NSScreen.main?.visibleFrame else { return }
        topLeft = saved ?? CGPoint(x: screen.midX - Self.width / 2,
                                   y: screen.maxY - screen.height * 0.22)
        resize()
    }

    private func resize() {
        var height = Self.barHeight
        if !reply.isHidden {
            let text = reply.sizeThatFits(NSSize(width: Self.width - 32, height: 4000)).height
            height += 10 + text + 13
            if !buttons.isHidden { height += buttons.fittingSize.height + 9 + 3 }
        }
        setFrame(NSRect(x: topLeft.x, y: topLeft.y - height, width: Self.width, height: height),
                 display: true, animate: false)
        invalidateShadow()
    }

    func open() {
        resize()
        makeKeyAndOrderFront(nil)
        makeFirstResponder(field)
    }

    override func mouseUp(with event: NSEvent) {
        super.mouseUp(with: event)
        let moved = CGPoint(x: frame.minX, y: frame.maxY)
        if moved != topLeft {
            topLeft = moved
            onMoved?(moved)
        }
    }

    // ---- content -----------------------------------------------------------
    enum Dot { case off, connecting, ready, busy, attention }

    func setDot(_ state: Dot) {
        let colour: NSColor
        switch state {
        case .off: colour = .tertiaryLabelColor
        case .connecting: colour = .systemOrange
        case .ready: colour = .systemGreen
        case .busy: colour = .systemBlue
        case .attention: colour = .systemRed
        }
        dot.layer?.backgroundColor = colour.cgColor
        dot.isHidden = state == .busy
        stopButton.isHidden = state != .busy
    }

    /// Show text under the bar, with optional buttons. nil hides the reply area.
    func setReply(_ text: String?, buttons titles: [(String, () -> Void)] = []) {
        let visible = !(text ?? "").isEmpty
        reply.stringValue = text ?? ""
        reply.isHidden = !visible
        separator.isHidden = !visible
        buttons.arrangedSubviews.forEach { $0.removeFromSuperview() }
        actions = titles.map { $0.1 }
        for (index, entry) in titles.enumerated() {
            let button = NSButton(title: entry.0, target: self, action: #selector(press(_:)))
            button.bezelStyle = .rounded
            button.controlSize = .small
            button.tag = index
            buttons.addArrangedSubview(button)
        }
        buttons.isHidden = !visible || titles.isEmpty
        resize()
    }

    var replyText: String { reply.stringValue }
    var text: String {
        get { field.stringValue }
        set { field.stringValue = newValue }
    }

    @objc private func press(_ sender: NSButton) {
        if actions.indices.contains(sender.tag) { actions[sender.tag]() }
    }

    @objc private func pressStop() { onStop?() }

    @objc private func showMenu(_ sender: NSButton) { onMenu?(sender) }

    // ---- keys ---------------------------------------------------------------
    func control(_ control: NSControl, textView: NSTextView,
                 doCommandBy selector: Selector) -> Bool {
        if selector == #selector(NSResponder.insertNewline(_:)) {
            let typed = field.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
            if !typed.isEmpty {
                field.stringValue = ""
                onSubmit?(typed)
            }
            return true
        }
        if selector == #selector(NSResponder.cancelOperation(_:)) {
            onEscape?()                         // stops a task; never closes the box
            return true
        }
        return false
    }
}

enum Assets {
    /// The logo: from the app bundle, else from the source tree during development.
    static let logo: NSImage = {
        var candidates: [URL] = []
        if let resources = Bundle.main.resourceURL {
            candidates.append(resources.appendingPathComponent("logo_256.png"))
        }
        if let folder = ProcessInfo.processInfo.environment["STARLIGHT_ASSETS"] {
            candidates.append(URL(fileURLWithPath: folder).appendingPathComponent("logo_256.png"))
        }
        let source = URL(fileURLWithPath: #filePath)        // .../apps/macos/Sources/StarLight/
        candidates.append(source.deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("src/starlight/app/assets/logo_256.png"))
        for url in candidates {
            if let image = NSImage(contentsOf: url) { return image }
        }
        return NSImage(size: NSSize(width: 64, height: 64))
    }()
}
