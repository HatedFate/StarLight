"""Start script for the bundled app (PyInstaller needs a plain script, not a module)."""
import sys

from starlight.app.__main__ import main

sys.exit(main())
