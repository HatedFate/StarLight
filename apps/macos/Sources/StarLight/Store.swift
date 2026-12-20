import Foundation
import Security

/// What the agent needs to know to open a session. The names match the Python side
/// (starlight.app.session.Settings); the token is kept apart, in the Keychain.
struct AgentSettings: Codable, Equatable {
    var source = "server"                      // server, endpoint, provider or launch
    var server = "ws://127.0.0.1:8700"
    var endpoint = "http://127.0.0.1:8000"
    var model = ""
    var provider = "gpt"
    var key_env = ""
    var host = ""
    var commands = "all"
    var coordinates = "norm1000"
    var execute = false                        // false is a dry run: proposals only
    var history = false

    func asDictionary() -> [String: Any] {
        guard let data = try? JSONEncoder().encode(self),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return [:] }
        return object
    }
}

enum Store {
    private static let settingsKey = "agentSettings"
    private static let service = "tech.starlight.app"
    private static let account = "token"

    static func loadSettings() -> AgentSettings {
        guard let data = UserDefaults.standard.data(forKey: settingsKey),
              var settings = try? JSONDecoder().decode(AgentSettings.self, from: data)
        else { return AgentSettings() }
        settings.execute = false               // never start armed
        return settings
    }

    static func save(_ settings: AgentSettings) {
        if let data = try? JSONEncoder().encode(settings) {
            UserDefaults.standard.set(data, forKey: settingsKey)
        }
    }

    /// The token: the environment first (for development), then the Keychain.
    static func loadToken() -> String {
        if let fromEnvironment = ProcessInfo.processInfo.environment["STARLIGHT_TOKEN"],
           !fromEnvironment.isEmpty {
            return fromEnvironment
        }
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service, kSecAttrAccount as String: account,
            kSecReturnData as String: true, kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var item: CFTypeRef?
        guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess,
              let data = item as? Data else { return "" }
        return String(data: data, encoding: .utf8) ?? ""
    }

    static func saveToken(_ token: String) {
        let match: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service, kSecAttrAccount as String: account,
        ]
        SecItemDelete(match as CFDictionary)
        guard !token.isEmpty else { return }
        var item = match
        item[kSecValueData as String] = Data(token.utf8)
        SecItemAdd(item as CFDictionary, nil)
    }

    /// Where the user left the text box (its top-left corner), if they moved it.
    static var panelTopLeft: CGPoint? {
        get {
            guard let pair = UserDefaults.standard.array(forKey: "panelTopLeft") as? [Double],
                  pair.count == 2 else { return nil }
            return CGPoint(x: pair[0], y: pair[1])
        }
        set {
            if let point = newValue {
                UserDefaults.standard.set([Double(point.x), Double(point.y)],
                                          forKey: "panelTopLeft")
            } else {
                UserDefaults.standard.removeObject(forKey: "panelTopLeft")
            }
        }
    }
}
