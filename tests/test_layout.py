"""The package layout is a contract: lower layers never import higher ones.

    core                    records, config, grammar, clock, metrics; no I/O
    capture, act, providers what the screen shows, what the OS can do, what the model says
    safety                  the gate
    brain                   the session controller and prompt builder
    runtime, check          one running session
    server, client          the two halves of a remote session; they share only
                            core and protocol and never import each other
    options, bootstrap, notices, serve   choosing and starting what a session needs
    cli, app                the command line, and what the native shells (apps/) sit on

If this test fails, move the code, not the rule.
"""
import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
RANK = {"core": 0, "protocol": 1, "server": 5, "client": 5, "capture": 1, "act": 1, "providers": 1, "safety": 2, "brain": 3,
        "runtime": 4, "check": 4, "serve": 5, "options": 5, "bootstrap": 5,
        "notices": 5, "cli": 6, "app": 6, "__main__": 7, "__init__": 7}


def imports(path: Path, package: str):
    """Absolute dotted names this module imports from inside `package`."""
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    here = parts[:-1]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = here[:len(here) - (node.level - 1)]
                name = ".".join(base + ([node.module] if node.module else []))
            else:
                name = node.module or ""
            yield name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name


class LayoutTests(unittest.TestCase):
    def test_layers_only_import_downwards(self):
        problems = []
        for path in sorted((SRC / "starlight").rglob("*.py")):
            top = path.relative_to(SRC / "starlight").parts[0].removesuffix(".py")
            self.assertIn(top, RANK, f"{path}: give this module a layer in RANK")
            for name in imports(path, "starlight"):
                parts = name.split(".")
                if parts[0] != "starlight" or len(parts) < 2:
                    continue
                target = parts[1]
                if RANK.get(target, 0) > RANK[top]:
                    problems.append(f"{path.relative_to(SRC)} imports {name}")
        self.assertEqual(problems, [])

    def test_client_and_server_never_import_each_other(self):
        for side, other in (("client", "server"), ("server", "client")):
            for path in sorted((SRC / "starlight" / side).rglob("*.py")):
                for name in imports(path, "starlight"):
                    self.assertFalse(name.startswith(f"starlight.{other}"),
                                     f"{side}/{path.name} imports {name}")
        for path in sorted((SRC / "starlight" / "protocol").rglob("*.py")):
            for name in imports(path, "starlight"):
                if name.startswith("starlight."):
                    self.assertTrue(name.startswith(("starlight.core", "starlight.protocol")),
                                    f"protocol/{path.name} imports {name}")

    def test_the_product_has_no_simulation(self):
        """Fakes live in tests/sim. Nothing that ships may be, import or offer one."""
        for path in sorted((SRC / "starlight").rglob("*.py")):
            rel = path.relative_to(SRC).as_posix()
            self.assertNotIn("sim", path.relative_to(SRC / "starlight").parts, rel)
            text = path.read_text(encoding="utf-8").lower()
            for word in ("simulat", "scriptedmodel", "oraclepolicy"):
                self.assertNotIn(word, text, f"{rel} mentions {word!r}")
            for name in imports(path, "starlight"):
                self.assertFalse(name.split(".")[0] == "tests" or ".sim" in name,
                                 f"{rel} imports {name}")

    def test_core_stands_alone(self):
        for path in sorted((SRC / "starlight" / "core").rglob("*.py")):
            for name in imports(path, "starlight"):
                if name.startswith("starlight."):
                    self.assertTrue(name.startswith("starlight.core"), f"{path.name}: {name}")

    def test_only_the_adapters_touch_the_os_and_nothing_draws_an_interface(self):
        """Interfaces are the native shells in apps/. The Python package has none."""
        for path in sorted((SRC / "starlight").rglob("*.py")):
            rel = path.relative_to(SRC / "starlight").as_posix()
            used = {name.split(".")[0] for name in imports(path, "starlight")}
            self.assertFalse(used & {"tkinter", "gi", "PyQt6", "PySide6"},
                             f"{rel} imports a GUI toolkit")
            if not rel.startswith("act/adapters"):
                self.assertNotIn("ctypes", used, f"{rel} imports ctypes")


if __name__ == "__main__":
    unittest.main()
