"""Entry point for running the GUI as a module.

Usage:
    python -m l16processor.gui
"""

import sys

from l16processor.gui.app import main

if __name__ == "__main__":
    sys.exit(main())
