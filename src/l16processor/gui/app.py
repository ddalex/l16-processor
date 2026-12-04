"""Qt application entry point and main setup.

This module provides the main Qt application setup, configuration,
and theming for the L16 Processor GUI.

Usage:
    from l16processor.gui.app import L16ProcessorApp

    app = L16ProcessorApp()
    app.run()
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from l16processor.core.logging import get_logger

if TYPE_CHECKING:
    from PySide6.QtWidgets import QApplication

logger = get_logger(__name__)


# Application metadata
APP_NAME = "L16 Processor"
APP_VERSION = "0.1.0"
APP_ORGANIZATION = "Light L16 Archive"


def get_qt_app() -> QApplication:
    """Get or create the Qt application instance.

    Returns:
        QApplication instance
    """
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        app.setOrganizationName(APP_ORGANIZATION)

    return app


def apply_dark_theme(app: QApplication) -> None:
    """Apply dark theme to the application.

    Args:
        app: Qt application instance
    """
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QColor, QPalette

    # Create dark palette
    palette = QPalette()

    # Base colors
    dark_bg = QColor(30, 30, 30)
    light_bg = QColor(45, 45, 45)
    lighter_bg = QColor(60, 60, 60)
    text_color = QColor(220, 220, 220)
    dim_text = QColor(150, 150, 150)
    accent = QColor(0, 120, 215)
    highlight = QColor(0, 100, 180)

    # Window backgrounds
    palette.setColor(QPalette.ColorRole.Window, dark_bg)
    palette.setColor(QPalette.ColorRole.WindowText, text_color)

    # Widget backgrounds
    palette.setColor(QPalette.ColorRole.Base, light_bg)
    palette.setColor(QPalette.ColorRole.AlternateBase, lighter_bg)

    # Text
    palette.setColor(QPalette.ColorRole.Text, text_color)
    palette.setColor(QPalette.ColorRole.PlaceholderText, dim_text)

    # Buttons
    palette.setColor(QPalette.ColorRole.Button, light_bg)
    palette.setColor(QPalette.ColorRole.ButtonText, text_color)

    # Highlights
    palette.setColor(QPalette.ColorRole.Highlight, accent)
    palette.setColor(QPalette.ColorRole.HighlightedText, Qt.GlobalColor.white)

    # Tooltips
    palette.setColor(QPalette.ColorRole.ToolTipBase, lighter_bg)
    palette.setColor(QPalette.ColorRole.ToolTipText, text_color)

    # Links
    palette.setColor(QPalette.ColorRole.Link, accent)
    palette.setColor(QPalette.ColorRole.LinkVisited, QColor(180, 0, 180))

    # Disabled state
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, dim_text)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, dim_text)
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, dim_text)

    app.setPalette(palette)

    # Apply stylesheet for additional customization
    app.setStyleSheet("""
        QToolTip {
            background-color: #3c3c3c;
            color: #ffffff;
            border: 1px solid #5c5c5c;
            padding: 4px;
        }

        QMenuBar {
            background-color: #2d2d2d;
        }

        QMenuBar::item:selected {
            background-color: #3d3d3d;
        }

        QMenu {
            background-color: #2d2d2d;
            border: 1px solid #3d3d3d;
        }

        QMenu::item:selected {
            background-color: #0078d7;
        }

        QScrollBar:vertical {
            background-color: #2d2d2d;
            width: 12px;
        }

        QScrollBar::handle:vertical {
            background-color: #5c5c5c;
            min-height: 20px;
            border-radius: 6px;
        }

        QScrollBar::handle:vertical:hover {
            background-color: #7c7c7c;
        }

        QSlider::groove:horizontal {
            height: 4px;
            background: #3c3c3c;
            border-radius: 2px;
        }

        QSlider::handle:horizontal {
            background: #0078d7;
            width: 16px;
            margin: -6px 0;
            border-radius: 8px;
        }

        QSlider::handle:horizontal:hover {
            background: #0088f7;
        }

        QPushButton {
            background-color: #3c3c3c;
            border: 1px solid #5c5c5c;
            border-radius: 4px;
            padding: 6px 12px;
        }

        QPushButton:hover {
            background-color: #4c4c4c;
        }

        QPushButton:pressed {
            background-color: #2c2c2c;
        }

        QPushButton:disabled {
            background-color: #2c2c2c;
            color: #6c6c6c;
        }

        QComboBox {
            background-color: #3c3c3c;
            border: 1px solid #5c5c5c;
            border-radius: 4px;
            padding: 4px 8px;
        }

        QComboBox:hover {
            border-color: #0078d7;
        }

        QLineEdit {
            background-color: #3c3c3c;
            border: 1px solid #5c5c5c;
            border-radius: 4px;
            padding: 4px 8px;
        }

        QLineEdit:focus {
            border-color: #0078d7;
        }

        QGroupBox {
            border: 1px solid #3c3c3c;
            border-radius: 4px;
            margin-top: 8px;
            padding-top: 8px;
        }

        QGroupBox::title {
            subcontrol-origin: margin;
            left: 8px;
            padding: 0 4px;
        }

        QTabWidget::pane {
            border: 1px solid #3c3c3c;
        }

        QTabBar::tab {
            background-color: #2d2d2d;
            border: 1px solid #3c3c3c;
            padding: 8px 16px;
        }

        QTabBar::tab:selected {
            background-color: #3c3c3c;
            border-bottom-color: #3c3c3c;
        }

        QProgressBar {
            border: 1px solid #3c3c3c;
            border-radius: 4px;
            text-align: center;
        }

        QProgressBar::chunk {
            background-color: #0078d7;
            border-radius: 3px;
        }
    """)


class L16ProcessorApp:
    """Main L16 Processor application.

    Manages the Qt application lifecycle and main window.
    """

    def __init__(self) -> None:
        """Initialize the application."""
        self._app: QApplication | None = None
        self._main_window = None

    def setup(self) -> None:
        """Set up the application."""
        from l16processor.gui.window import MainWindow

        # Create Qt application
        self._app = get_qt_app()

        # Apply theme
        apply_dark_theme(self._app)

        # Create main window
        self._main_window = MainWindow()

        logger.info("Application setup complete")

    def run(self) -> int:
        """Run the application.

        Returns:
            Exit code
        """
        if self._app is None:
            self.setup()

        if self._main_window is not None:
            self._main_window.show()

        logger.info("Starting application")
        return self._app.exec()

    def quit(self) -> None:
        """Quit the application."""
        if self._app is not None:
            self._app.quit()


def main() -> int:
    """Main entry point.

    Returns:
        Exit code
    """
    app = L16ProcessorApp()
    return app.run()


if __name__ == "__main__":
    sys.exit(main())
