"""Build a double-clickable StarLight app for the OS this runs on.

    pip install ".[bundle]"
    python packaging/build_app.py

Output goes to dist/:
    macOS    StarLight.app
    Windows  StarLight/StarLight.exe
    Linux    StarLight/StarLight, plus starlight.desktop for the application menu

A bundle can only be built on the OS it is for. The icon is a blank placeholder
for now; replace `blank_icon_png()` (or the files it writes) with real artwork.
"""
from __future__ import annotations

import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "bundle"
NAME = "StarLight"
BUNDLE_ID = "tech.starlight.app"


def blank_icon_png(size: int = 256) -> bytes:
    """A plain white square."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    row = b"\x00" + b"\xff" * (size * 4)                    # filter byte, then opaque white RGBA
    header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(row * size, 9)) + chunk(b"IEND", b""))


def ico(png: bytes) -> bytes:
    """A Windows .ico holding one 256x256 PNG."""
    return (struct.pack("<HHH", 0, 1, 1)
            + struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(png), 22) + png)


def icns(png: bytes) -> bytes:
    """A macOS .icns holding one 256x256 PNG."""
    body = b"ic08" + struct.pack(">I", 8 + len(png)) + png
    return b"icns" + struct.pack(">I", 8 + len(body)) + body


def write_icons() -> dict[str, Path]:
    WORK.mkdir(parents=True, exist_ok=True)
    png = blank_icon_png()
    paths = {"png": WORK / "starlight.png", "ico": WORK / "starlight.ico",
             "icns": WORK / "starlight.icns"}
    paths["png"].write_bytes(png)
    paths["ico"].write_bytes(ico(png))
    paths["icns"].write_bytes(icns(png))
    return paths


def desktop_entry(executable: Path, icon: Path) -> str:
    return ("[Desktop Entry]\nType=Application\nName=StarLight\n"
            "Comment=Desktop agent that executes one validated command per model request\n"
            f"Exec={executable}\nIcon={icon}\nTerminal=false\nCategories=Utility;\n")


def command(icons: dict[str, Path]) -> list[str]:
    argv = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--windowed",
            "--name", NAME, "--paths", str(ROOT / "src"),
            "--distpath", str(ROOT / "dist"), "--workpath", str(WORK / "work"),
            "--specpath", str(WORK),
            # Adapters and the simulator are imported on demand; collect them all so the
            # bundle on each OS carries its own.
            "--collect-submodules", "starlight"]
    if sys.platform == "darwin":
        argv += ["--icon", str(icons["icns"]), "--osx-bundle-identifier", BUNDLE_ID]
    elif sys.platform == "win32":
        argv += ["--icon", str(icons["ico"])]
    return argv + [str(ROOT / "packaging" / "starlight_app.py")]


def main() -> int:
    icons = write_icons()
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print('PyInstaller is not installed: pip install ".[bundle]"', file=sys.stderr)
        return 2
    code = subprocess.run(command(icons), cwd=ROOT).returncode
    if code != 0:
        return code
    dist = ROOT / "dist"
    if sys.platform == "darwin":
        print(f"built {dist / (NAME + '.app')}")
    elif sys.platform == "win32":
        print(f"built {dist / NAME / (NAME + '.exe')}")
    else:
        icon = dist / NAME / "starlight.png"
        icon.write_bytes(icons["png"].read_bytes())
        entry = dist / "starlight.desktop"
        entry.write_text(desktop_entry(dist / NAME / NAME, icon), encoding="utf-8")
        print(f"built {dist / NAME / NAME}\n"
              f"to add it to the application menu: cp {entry} ~/.local/share/applications/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
