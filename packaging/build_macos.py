"""Build StarLight.app for macOS: the native Swift shell with the Python agent inside.

    pip install ".[bundle,remote]"
    python packaging/build_macos.py

Needs the Swift toolchain (Xcode or the Command Line Tools). Output: dist/StarLight.app.
The app is signed ad hoc, which is enough to run it on this Mac. Giving it to other
people needs a Developer ID signature and notarisation.
"""
from __future__ import annotations

import plistlib
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "macos"
APP = ROOT / "dist" / "StarLight.app"
ASSETS = ROOT / "src" / "starlight" / "app" / "assets"
BUNDLE_ID = "tech.starlight.app"


def run(*argv: str, cwd: Path = ROOT) -> None:
    print("+", " ".join(str(a) for a in argv), flush=True)
    subprocess.run([str(a) for a in argv], cwd=cwd, check=True)


def icns(png: bytes) -> bytes:
    """A macOS .icns holding one 256x256 PNG."""
    body = b"ic08" + struct.pack(">I", 8 + len(png)) + png
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def version() -> str:
    for line in (ROOT / "src" / "starlight" / "__init__.py").read_text().splitlines():
        if line.startswith("__version__"):
            return line.split('"')[1]
    return "0.0.0"


def main() -> int:
    if sys.platform != "darwin":
        print("this builds the macOS app and must run on macOS", file=sys.stderr)
        return 2
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print('PyInstaller is not installed: pip install ".[bundle,remote]"', file=sys.stderr)
        return 2

    # 1. The shell.
    run("swift", "build", "-c", "release", cwd=ROOT / "apps" / "macos")
    shell = ROOT / "apps" / "macos" / ".build" / "release" / "StarLight"

    # 2. The agent, as a self-contained folder.
    run(sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--console",
        "--name", "starlight-agent", "--paths", ROOT / "src",
        "--distpath", WORK / "agent", "--workpath", WORK / "work", "--specpath", WORK,
        "--collect-submodules", "starlight", "--collect-submodules", "websockets",
        "--hidden-import", "PIL.Image", ROOT / "packaging" / "starlight_agent.py")

    # 3. The bundle.
    if APP.exists():
        shutil.rmtree(APP)
    contents = APP / "Contents"
    (contents / "MacOS").mkdir(parents=True)
    (contents / "Resources").mkdir()
    shutil.copy2(shell, contents / "MacOS" / "StarLight")
    shutil.copytree(WORK / "agent" / "starlight-agent", contents / "Resources" / "agent",
                    symlinks=True)
    shutil.copy2(ASSETS / "logo_256.png", contents / "Resources" / "logo_256.png")
    (contents / "Resources" / "starlight.icns").write_bytes(
        icns((ASSETS / "logo_256.png").read_bytes()))
    with open(contents / "Info.plist", "wb") as handle:
        plistlib.dump({
            "CFBundleName": "StarLight", "CFBundleDisplayName": "StarLight",
            "CFBundleIdentifier": BUNDLE_ID, "CFBundleExecutable": "StarLight",
            "CFBundleIconFile": "starlight", "CFBundlePackageType": "APPL",
            "CFBundleShortVersionString": version(), "CFBundleVersion": version(),
            "LSMinimumSystemVersion": "13.0", "NSHighResolutionCapable": True,
            "NSMicrophoneUsageDescription":
                "StarLight listens when you choose to dictate a task.",
            "NSSpeechRecognitionUsageDescription":
                "StarLight turns what you say into the task text.",
        }, handle)

    # 4. Sign, so macOS keeps the permissions you grant attached to this app.
    #    A fixed identity keeps them across rebuilds; an ad-hoc signature changes with
    #    every build, and macOS then silently ignores the grants it still shows as on.
    keychain = Path.home() / "Library/Application Support/StarLight/signing.keychain-db"
    if keychain.exists():
        subprocess.run(["security", "unlock-keychain", "-p", "starlight", str(keychain)],
                       check=True)
        run("codesign", "--force", "--deep", "--keychain", keychain,
            "--sign", "StarLight Dev", APP)
    else:
        run("codesign", "--force", "--deep", "--sign", "-", APP)
    print(f"built {APP}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
