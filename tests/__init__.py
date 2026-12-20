"""Test package. Puts src/ on sys.path so the suite runs without installing the project."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# The app saves its fields when a session starts. Tests must never write to the real
# user's settings, so they get a throwaway file.
import os as _os
import tempfile as _tempfile

_os.environ["STARLIGHT_SETTINGS"] = _os.path.join(_tempfile.mkdtemp(prefix="starlight-test-"),
                                                  "settings.json")
