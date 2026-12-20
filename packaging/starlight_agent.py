"""Start script for the bundled agent process (PyInstaller needs a plain script)."""
import sys

from starlight.app.service import main

sys.exit(main())
