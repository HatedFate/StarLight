import Foundation

/// The agent process and the line protocol to it. One JSON object per line each way.
final class Agent {
    var onEvent: (([String: Any]) -> Void)?
    private var process: Process?
    private var input: FileHandle?
    private var buffer = Data()
    private var stopping = false
    private(set) var problem: String?

    /// How to start the agent: an explicit command (development), else the copy inside
    /// the app bundle.
    private func command() -> (URL, [String])? {
        if let line = ProcessInfo.processInfo.environment["STARLIGHT_AGENT"], !line.isEmpty {
            let parts = line.split(separator: " ").map(String.init)
            return (URL(fileURLWithPath: parts[0]), Array(parts.dropFirst()))
        }
        if let bundled = Bundle.main.resourceURL?
            .appendingPathComponent("agent/starlight-agent"),
           FileManager.default.isExecutableFile(atPath: bundled.path) {
            return (bundled, [])
        }
        return nil
    }

    func start() {
        guard let (executable, arguments) = command() else {
            problem = "The StarLight agent was not found inside the app."
            DispatchQueue.main.async {
                self.onEvent?(["event": "error", "kind": "agent", "text": self.problem ?? ""])
            }
            return
        }
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        var environment = ProcessInfo.processInfo.environment
        environment["PYTHONUNBUFFERED"] = "1"
        process.environment = environment
        let toAgent = Pipe(), fromAgent = Pipe()
        process.standardInput = toAgent
        process.standardOutput = fromAgent
        process.standardError = FileHandle.nullDevice
        fromAgent.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else { return }
            DispatchQueue.main.async { self?.receive(data) }
        }
        process.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async { self?.ended() }
        }
        do {
            try process.run()
        } catch {
            problem = "The StarLight agent could not be started: \(error.localizedDescription)"
            onEvent?(["event": "error", "kind": "agent", "text": problem ?? ""])
            return
        }
        self.process = process
        self.input = toAgent.fileHandleForWriting
        self.buffer = Data()
        send(["op": "hello", "version": 1])
    }

    private func receive(_ data: Data) {
        buffer.append(data)
        while let newline = buffer.firstIndex(of: 0x0A) {
            let line = buffer.subdata(in: buffer.startIndex..<newline)
            buffer.removeSubrange(buffer.startIndex...newline)
            guard !line.isEmpty,
                  let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any]
            else { continue }
            onEvent?(object)
        }
    }

    private func ended() {
        process = nil
        input = nil
        guard !stopping else { return }
        // It should never exit by itself. Say so, then bring it back.
        onEvent?(["event": "state", "connection": "connecting", "mode": "", "reason": ""])
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, !self.stopping else { return }
            self.start()
            self.onEvent?(["event": "agent_restarted"])
        }
    }

    func send(_ request: [String: Any]) {
        guard let input,
              var data = try? JSONSerialization.data(withJSONObject: request) else { return }
        data.append(0x0A)
        try? input.write(contentsOf: data)
    }

    func stop() {
        stopping = true
        send(["op": "quit"])
        let process = self.process
        DispatchQueue.global().asyncAfter(deadline: .now() + 3) {
            if process?.isRunning == true { process?.terminate() }
        }
    }
}
