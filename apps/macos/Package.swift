// swift-tools-version:5.9
import PackageDescription

// The macOS shell: interface only. The agent itself is the Python process it starts
// (see src/starlight/app/service.py and docs/UI_PLAN.md).
let package = Package(
    name: "StarLight",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(name: "StarLight", path: "Sources/StarLight")
    ]
)
