"""Entry point for running the L16 Processor as a module.

Usage:
    python -m l16processor [args]          # Run CLI
    python -m l16processor --gui           # Run GUI
    python -m l16processor.gui             # Run GUI directly
"""

import sys


def main() -> int:
    """Main entry point.

    Returns:
        Exit code
    """
    # Check for --gui flag
    if "--gui" in sys.argv:
        sys.argv.remove("--gui")
        from l16processor.gui import main as gui_main
        return gui_main()

    # Otherwise run CLI
    from l16processor.cli import main as cli_main
    return cli_main()


if __name__ == "__main__":
    sys.exit(main())
