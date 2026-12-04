"""Main window implementation.

This module provides the main window with menu bar, toolbar,
status bar, and central widget layout.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QSplitter,
    QToolBar,
    QWidget,
)

from l16processor.core.logging import get_logger
from l16processor.gui.canvas import ImageCanvas
from l16processor.gui.controls import ControlPanel

if TYPE_CHECKING:
    from l16processor.lri import LRIFile

logger = get_logger(__name__)


class MainWindow(QMainWindow):
    """Main application window.

    Provides the complete GUI with menu, toolbar, image canvas,
    control panel, and status bar.

    Signals:
        file_opened: Emitted when an LRI file is opened
        processing_started: Emitted when processing begins
        processing_finished: Emitted when processing completes
    """

    file_opened = Signal(Path)
    processing_started = Signal()
    processing_finished = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the main window.

        Args:
            parent: Parent widget
        """
        super().__init__(parent)

        self._current_file: Path | None = None
        self._lri: LRIFile | None = None

        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_status_bar()
        self._connect_signals()

        self.setWindowTitle("L16 Processor")
        self.resize(1400, 900)

    def _setup_ui(self) -> None:
        """Set up the user interface layout."""
        # Central widget with splitter
        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Create splitter for canvas and controls
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(self._splitter)

        # Image canvas (main area)
        self._canvas = ImageCanvas()
        self._splitter.addWidget(self._canvas)

        # Control panel (right side)
        self._controls = ControlPanel()
        self._splitter.addWidget(self._controls)

        # Set splitter sizes (70% canvas, 30% controls)
        self._splitter.setSizes([980, 420])

    def _setup_menu(self) -> None:
        """Set up the menu bar."""
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")

        self._action_open = QAction("&Open LRI...", self)
        self._action_open.setShortcut(QKeySequence.StandardKey.Open)
        self._action_open.triggered.connect(self._on_open_file)
        file_menu.addAction(self._action_open)

        self._action_open_recent = file_menu.addMenu("Open &Recent")

        file_menu.addSeparator()

        self._action_export = QAction("&Export...", self)
        self._action_export.setShortcut(QKeySequence("Ctrl+E"))
        self._action_export.setEnabled(False)
        self._action_export.triggered.connect(self._on_export)
        file_menu.addAction(self._action_export)

        self._action_export_depth = QAction("Export &Depth Map...", self)
        self._action_export_depth.setEnabled(False)
        self._action_export_depth.triggered.connect(self._on_export_depth)
        file_menu.addAction(self._action_export_depth)

        file_menu.addSeparator()

        self._action_quit = QAction("&Quit", self)
        self._action_quit.setShortcut(QKeySequence.StandardKey.Quit)
        self._action_quit.triggered.connect(self.close)
        file_menu.addAction(self._action_quit)

        # Edit menu
        edit_menu = menubar.addMenu("&Edit")

        self._action_undo = QAction("&Undo", self)
        self._action_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self._action_undo.setEnabled(False)
        edit_menu.addAction(self._action_undo)

        self._action_redo = QAction("&Redo", self)
        self._action_redo.setShortcut(QKeySequence.StandardKey.Redo)
        self._action_redo.setEnabled(False)
        edit_menu.addAction(self._action_redo)

        edit_menu.addSeparator()

        self._action_preferences = QAction("&Preferences...", self)
        self._action_preferences.setShortcut(QKeySequence.StandardKey.Preferences)
        self._action_preferences.triggered.connect(self._on_preferences)
        edit_menu.addAction(self._action_preferences)

        # View menu
        view_menu = menubar.addMenu("&View")

        self._action_zoom_in = QAction("Zoom &In", self)
        self._action_zoom_in.setShortcut(QKeySequence.StandardKey.ZoomIn)
        self._action_zoom_in.triggered.connect(self._canvas.zoom_in)
        view_menu.addAction(self._action_zoom_in)

        self._action_zoom_out = QAction("Zoom &Out", self)
        self._action_zoom_out.setShortcut(QKeySequence.StandardKey.ZoomOut)
        self._action_zoom_out.triggered.connect(self._canvas.zoom_out)
        view_menu.addAction(self._action_zoom_out)

        self._action_fit = QAction("&Fit to Window", self)
        self._action_fit.setShortcut(QKeySequence("Ctrl+0"))
        self._action_fit.triggered.connect(self._canvas.fit_to_window)
        view_menu.addAction(self._action_fit)

        self._action_actual = QAction("&Actual Size", self)
        self._action_actual.setShortcut(QKeySequence("Ctrl+1"))
        self._action_actual.triggered.connect(self._canvas.actual_size)
        view_menu.addAction(self._action_actual)

        view_menu.addSeparator()

        self._action_show_depth = QAction("Show &Depth Map", self)
        self._action_show_depth.setCheckable(True)
        self._action_show_depth.setShortcut(QKeySequence("D"))
        self._action_show_depth.triggered.connect(self._on_toggle_depth)
        view_menu.addAction(self._action_show_depth)

        self._action_show_grid = QAction("Show &Grid", self)
        self._action_show_grid.setCheckable(True)
        self._action_show_grid.setShortcut(QKeySequence("G"))
        view_menu.addAction(self._action_show_grid)

        # Process menu
        process_menu = menubar.addMenu("&Process")

        self._action_process = QAction("&Process Image", self)
        self._action_process.setShortcut(QKeySequence("Ctrl+P"))
        self._action_process.setEnabled(False)
        self._action_process.triggered.connect(self._on_process)
        process_menu.addAction(self._action_process)

        self._action_preview = QAction("Generate &Preview", self)
        self._action_preview.setShortcut(QKeySequence("Ctrl+Shift+P"))
        self._action_preview.setEnabled(False)
        self._action_preview.triggered.connect(self._on_preview)
        process_menu.addAction(self._action_preview)

        process_menu.addSeparator()

        self._action_cancel = QAction("&Cancel", self)
        self._action_cancel.setShortcut(QKeySequence.StandardKey.Cancel)
        self._action_cancel.setEnabled(False)
        self._action_cancel.triggered.connect(self._on_cancel)
        process_menu.addAction(self._action_cancel)

        # Help menu
        help_menu = menubar.addMenu("&Help")

        self._action_about = QAction("&About", self)
        self._action_about.triggered.connect(self._on_about)
        help_menu.addAction(self._action_about)

    def _setup_toolbar(self) -> None:
        """Set up the toolbar."""
        toolbar = QToolBar("Main Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        toolbar.addAction(self._action_open)
        toolbar.addAction(self._action_export)
        toolbar.addSeparator()
        toolbar.addAction(self._action_zoom_in)
        toolbar.addAction(self._action_zoom_out)
        toolbar.addAction(self._action_fit)
        toolbar.addSeparator()
        toolbar.addAction(self._action_process)

    def _setup_status_bar(self) -> None:
        """Set up the status bar."""
        status = self.statusBar()

        # File info label
        self._status_file = QLabel("No file loaded")
        status.addWidget(self._status_file, 1)

        # Zoom label
        self._status_zoom = QLabel("100%")
        status.addPermanentWidget(self._status_zoom)

        # Progress bar (hidden by default)
        self._progress = QProgressBar()
        self._progress.setMaximumWidth(200)
        self._progress.setVisible(False)
        status.addPermanentWidget(self._progress)

    def _connect_signals(self) -> None:
        """Connect internal signals."""
        # Canvas signals
        self._canvas.zoom_changed.connect(self._on_zoom_changed)

        # Control signals
        self._controls.settings_changed.connect(self._on_settings_changed)
        self._controls.process_requested.connect(self._on_process)

    @Slot()
    def _on_open_file(self) -> None:
        """Handle file open action."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open LRI File",
            "",
            "LRI Files (*.lri);;All Files (*)",
        )

        if file_path:
            self.open_file(Path(file_path))

    def open_file(self, path: Path) -> None:
        """Open an LRI file.

        Args:
            path: Path to the LRI file
        """
        from l16processor.lri import LRIFile

        try:
            logger.info(f"Opening file: {path}")

            self._lri = LRIFile(path)
            self._current_file = path

            # Update UI
            self._status_file.setText(f"{path.name}")
            self._action_export.setEnabled(True)
            self._action_export_depth.setEnabled(True)
            self._action_process.setEnabled(True)
            self._action_preview.setEnabled(True)

            # Load preview
            self._load_preview()

            self.file_opened.emit(path)
            logger.info(f"Opened file with {self._lri.sensor_count} sensors")

        except Exception as e:
            logger.error(f"Failed to open file: {e}")
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.critical(self, "Error", f"Failed to open file:\n{e}")

    def _load_preview(self) -> None:
        """Load a preview of the current LRI file."""
        if self._lri is None:
            return

        # TODO: Generate actual preview from LRI
        # For now, just update the canvas with placeholder
        pass

    @Slot()
    def _on_export(self) -> None:
        """Handle export action."""
        from l16processor.gui.dialogs import ExportDialog

        if self._current_file is None:
            return

        dialog = ExportDialog(self._current_file, self)
        if dialog.exec():
            settings = dialog.get_settings()
            self._export_image(settings)

    def _export_image(self, settings: dict) -> None:
        """Export the processed image.

        Args:
            settings: Export settings from dialog
        """
        # TODO: Implement actual export
        logger.info(f"Exporting with settings: {settings}")

    @Slot()
    def _on_export_depth(self) -> None:
        """Handle depth map export action."""
        if self._current_file is None:
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Depth Map",
            str(self._current_file.with_suffix(".depth.png")),
            "PNG Files (*.png);;TIFF Files (*.tiff *.tif);;All Files (*)",
        )

        if file_path:
            # TODO: Export actual depth map
            logger.info(f"Exporting depth map to: {file_path}")

    @Slot()
    def _on_process(self) -> None:
        """Handle process action."""
        if self._lri is None:
            return

        self.processing_started.emit()
        self._progress.setVisible(True)
        self._action_cancel.setEnabled(True)

        # TODO: Run actual processing pipeline
        logger.info("Starting processing")

    @Slot()
    def _on_preview(self) -> None:
        """Handle preview generation action."""
        if self._lri is None:
            return

        # TODO: Generate preview
        logger.info("Generating preview")

    @Slot()
    def _on_cancel(self) -> None:
        """Handle cancel action."""
        # TODO: Cancel processing
        logger.info("Cancelling processing")
        self._progress.setVisible(False)
        self._action_cancel.setEnabled(False)

    @Slot()
    def _on_preferences(self) -> None:
        """Handle preferences action."""
        from l16processor.gui.dialogs import SettingsDialog

        dialog = SettingsDialog(self)
        dialog.exec()

    @Slot()
    def _on_about(self) -> None:
        """Handle about action."""
        from PySide6.QtWidgets import QMessageBox

        QMessageBox.about(
            self,
            "About L16 Processor",
            "<h2>L16 Processor</h2>"
            "<p>Version 0.1.0</p>"
            "<p>A desktop application for reprocessing Light L16 "
            "camera images using modern neural networks.</p>"
            "<p>Part of the Light L16 Archive project.</p>",
        )

    @Slot(bool)
    def _on_toggle_depth(self, checked: bool) -> None:
        """Handle depth map toggle.

        Args:
            checked: Whether depth map should be shown
        """
        self._canvas.set_show_depth(checked)

    @Slot(float)
    def _on_zoom_changed(self, zoom: float) -> None:
        """Handle zoom change from canvas.

        Args:
            zoom: New zoom level (1.0 = 100%)
        """
        self._status_zoom.setText(f"{int(zoom * 100)}%")

    @Slot()
    def _on_settings_changed(self) -> None:
        """Handle settings change from control panel."""
        # Trigger preview update
        self._on_preview()

    def set_progress(self, value: int, maximum: int = 100) -> None:
        """Set progress bar value.

        Args:
            value: Current progress value
            maximum: Maximum progress value
        """
        self._progress.setMaximum(maximum)
        self._progress.setValue(value)

    def finish_processing(self) -> None:
        """Called when processing is complete."""
        self._progress.setVisible(False)
        self._action_cancel.setEnabled(False)
        self.processing_finished.emit()

    @property
    def canvas(self) -> ImageCanvas:
        """Get the image canvas."""
        return self._canvas

    @property
    def controls(self) -> ControlPanel:
        """Get the control panel."""
        return self._controls

    @property
    def current_file(self) -> Path | None:
        """Get the currently open file."""
        return self._current_file
