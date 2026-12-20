"""Voice input for the task box. Typing stays the default; the microphone button turns
speech into text that lands in the box, where it can be read and edited before sending.

Three ways to get there, tried in this order:

1. A command you configure (`voice_command` in the settings): any program that listens
   and prints the transcript, for example a whisper.cpp or Vosk script. Works on every
   OS and is the only route on Linux, which has no system dictation.
2. macOS: the system's own Dictation, started for the focused text field through the
   standard AppKit action `startDictation:`. Siri itself has no API an app can call to
   get a transcript; Dictation is the system speech-to-text that an app can reach.
3. Windows: voice typing, opened with its shortcut (Windows key + H).

Routes 2 and 3 are run by the OS: the app never touches the microphone or the audio,
and the words arrive exactly as typed text would.
"""
from __future__ import annotations

import ctypes
import shlex
import subprocess
import sys
import threading
from typing import Callable

LINUX_HINT = ("Linux has no system dictation. Set voice_command in the settings file to a "
              "program that listens and prints what it heard.")


class Voice:
    """One voice route. `inserts_itself` is True when the OS types the words into the
    focused field; otherwise on_text(text) delivers them."""

    name = "none"
    inserts_itself = True

    def unavailable(self) -> str | None:
        """Why this route cannot be used here, in words for the user. None if it can."""
        return None

    def start(self) -> None: ...
    def stop(self) -> None: ...


class NoVoice(Voice):
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def unavailable(self) -> str | None:
        return self.reason


class MacDictation(Voice):
    """System Dictation. Must be called on the main (window) thread."""

    name = "macOS Dictation"

    def __init__(self) -> None:
        self._app = None
        try:
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            self._objc = objc
            self._app = self._send(ctypes.c_void_p, objc.objc_getClass(b"NSApplication"),
                                   b"sharedApplication")
        except (OSError, AttributeError):
            self._app = None

    def _send(self, restype, target, selector: bytes, *args, argtypes=()):
        function = ctypes.cast(self._objc.objc_msgSend, ctypes.CFUNCTYPE(
            restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes))
        return function(target, self._objc.sel_registerName(selector), *args)

    def _responds(self, selector: bytes) -> bool:
        return bool(self._app) and bool(self._send(
            ctypes.c_bool, self._app, b"respondsToSelector:",
            self._objc.sel_registerName(selector), argtypes=(ctypes.c_void_p,)))

    def unavailable(self) -> str | None:
        if not self._responds(b"startDictation:"):
            return "This macOS version does not let an app start Dictation."
        return None

    def start(self) -> None:
        self._send(None, self._app, b"startDictation:", None, argtypes=(ctypes.c_void_p,))

    def stop(self) -> None:
        if self._responds(b"stopDictation:"):
            self._send(None, self._app, b"stopDictation:", None, argtypes=(ctypes.c_void_p,))


class WindowsVoiceTyping(Voice):
    """Voice typing, toggled with its own shortcut. NOT TESTED (written on macOS)."""

    name = "Windows voice typing"

    def _shortcut(self) -> None:
        from ..act.adapters.windows import tap_chord
        tap_chord("cmd", "h")                         # the Windows key + H

    def start(self) -> None:
        self._shortcut()

    def stop(self) -> None:
        self._shortcut()                  # the same shortcut closes the voice typing bar


class CommandVoice(Voice):
    """Runs a configured program while the button is down and uses what it printed.

    Pressing the button starts it. Pressing again asks it to finish (terminate signal;
    a recorder should then transcribe and print). A program that stops by itself after
    silence needs no second press."""

    name = "voice command"
    inserts_itself = False

    def __init__(self, command: str, on_text: Callable[[str], None],
                 on_done: Callable[[str | None], None]) -> None:
        """on_text and on_done are called from a worker thread. on_done gets an error
        message, or None on success."""
        self.argv = shlex.split(command, posix=sys.platform != "win32")
        self._on_text, self._on_done = on_text, on_done
        self._process: subprocess.Popen | None = None

    def unavailable(self) -> str | None:
        return None if self.argv else "voice_command is empty."

    def start(self) -> None:
        if self._process is not None and self._process.poll() is None:
            return
        try:
            self._process = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL,
                                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as error:
            self._on_done(f"could not run the voice command: {error}")
            return
        threading.Thread(target=self._wait, args=(self._process,), daemon=True,
                         name="starlight-voice").start()

    def _wait(self, process: subprocess.Popen) -> None:
        out, err = process.communicate()
        text = " ".join(out.decode("utf-8", "replace").split())
        if text:
            self._on_text(text)
            self._on_done(None)
        elif process.returncode not in (0, None) and err.strip():
            self._on_done("voice command failed: "
                          + " ".join(err.decode("utf-8", "replace").split())[-200:])
        else:
            self._on_done("nothing was heard")

    def stop(self) -> None:
        process = self._process
        if process is not None and process.poll() is None:
            process.terminate()


def make_voice(command: str, on_text: Callable[[str], None],
               on_done: Callable[[str | None], None]) -> Voice:
    """The voice route for this machine and these settings."""
    if command.strip():
        return CommandVoice(command, on_text, on_done)
    if sys.platform == "darwin":
        return MacDictation()
    if sys.platform == "win32":
        return WindowsVoiceTyping()
    return NoVoice(LINUX_HINT)
