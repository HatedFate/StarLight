"""`python -m starlight` runs the command line. See cli.py."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
