"""Dialog windows for the L16 Processor GUI.

This module provides dialogs for file operations, settings,
progress display, and export options.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


class ExportDialog(QDialog):
    """Dialog for exporting processed images."""

    def __init__(
        self,
        source_file: Path,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the export dialog.

        Args:
            source_file: Source LRI file path
            parent: Parent widget
        """
        super().__init__(parent)

        self._source = source_file
        self._output_path = source_file.with_suffix(".tiff")

        self.setWindowTitle("Export Image")
        self.setMinimumWidth(500)

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)

        # Output path
        path_group = QGroupBox("Output")
        path_layout = QFormLayout(path_group)

        path_row = QHBoxLayout()
        self._path_edit = QLineEdit(str(self._output_path))
        path_row.addWidget(self._path_edit, 1)

        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._on_browse)
        path_row.addWidget(browse_btn)

        path_layout.addRow("Save to:", path_row)
        layout.addWidget(path_group)

        # Format options
        format_group = QGroupBox("Format")
        format_layout = QFormLayout(format_group)

        self._format_combo = QComboBox()
        self._format_combo.addItem("TIFF (16-bit)", "tiff")
        self._format_combo.addItem("JPEG", "jpeg")
        self._format_combo.addItem("PNG", "png")
        self._format_combo.currentIndexChanged.connect(self._on_format_changed)
        format_layout.addRow("Format:", self._format_combo)

        self._quality_spin = QSpinBox()
        self._quality_spin.setRange(1, 100)
        self._quality_spin.setValue(95)
        self._quality_spin.setEnabled(False)
        format_layout.addRow("Quality:", self._quality_spin)

        self._compression_combo = QComboBox()
        self._compression_combo.addItem("LZW", "lzw")
        self._compression_combo.addItem("ZIP", "zip")
        self._compression_combo.addItem("None", "none")
        format_layout.addRow("Compression:", self._compression_combo)

        layout.addWidget(format_group)

        # Additional exports
        extras_group = QGroupBox("Additional Exports")
        extras_layout = QVBoxLayout(extras_group)

        self._export_depth = QCheckBox("Export depth map")
        extras_layout.addWidget(self._export_depth)

        self._export_all_sensors = QCheckBox("Export all sensor images")
        extras_layout.addWidget(self._export_all_sensors)

        self._embed_metadata = QCheckBox("Embed EXIF metadata")
        self._embed_metadata.setChecked(True)
        extras_layout.addWidget(self._embed_metadata)

        layout.addWidget(extras_group)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @Slot()
    def _on_browse(self) -> None:
        """Handle browse button click."""
        fmt = self._format_combo.currentData()
        ext_filter = {
            "tiff": "TIFF Files (*.tiff *.tif)",
            "jpeg": "JPEG Files (*.jpg *.jpeg)",
            "png": "PNG Files (*.png)",
        }.get(fmt, "All Files (*)")

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            str(self._output_path),
            ext_filter,
        )

        if path:
            self._output_path = Path(path)
            self._path_edit.setText(path)

    @Slot(int)
    def _on_format_changed(self, index: int) -> None:
        """Handle format change."""
        fmt = self._format_combo.currentData()
        self._quality_spin.setEnabled(fmt == "jpeg")
        self._compression_combo.setEnabled(fmt == "tiff")

        # Update path extension
        ext = {
            "tiff": ".tiff",
            "jpeg": ".jpg",
            "png": ".png",
        }.get(fmt, ".tiff")

        self._output_path = self._output_path.with_suffix(ext)
        self._path_edit.setText(str(self._output_path))

    def get_settings(self) -> dict:
        """Get export settings.

        Returns:
            Dictionary with export settings
        """
        return {
            "output_path": Path(self._path_edit.text()),
            "format": self._format_combo.currentData(),
            "quality": self._quality_spin.value(),
            "compression": self._compression_combo.currentData(),
            "export_depth": self._export_depth.isChecked(),
            "export_all_sensors": self._export_all_sensors.isChecked(),
            "embed_metadata": self._embed_metadata.isChecked(),
        }


class SettingsDialog(QDialog):
    """Application settings dialog."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the settings dialog."""
        super().__init__(parent)

        self.setWindowTitle("Preferences")
        self.setMinimumSize(600, 400)

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)

        # Tabs for different settings categories
        tabs = QTabWidget()
        layout.addWidget(tabs)

        # General tab
        general = QWidget()
        general_layout = QFormLayout(general)

        self._cache_path = QLineEdit()
        self._cache_path.setPlaceholderText("~/.cache/l16processor")
        cache_row = QHBoxLayout()
        cache_row.addWidget(self._cache_path, 1)
        cache_browse = QPushButton("Browse...")
        cache_browse.clicked.connect(self._on_browse_cache)
        cache_row.addWidget(cache_browse)
        general_layout.addRow("Cache directory:", cache_row)

        self._max_cache = QSpinBox()
        self._max_cache.setRange(1, 100)
        self._max_cache.setValue(10)
        self._max_cache.setSuffix(" GB")
        general_layout.addRow("Max cache size:", self._max_cache)

        self._preview_size = QSpinBox()
        self._preview_size.setRange(256, 2048)
        self._preview_size.setValue(1024)
        self._preview_size.setSuffix(" px")
        general_layout.addRow("Preview size:", self._preview_size)

        tabs.addTab(general, "General")

        # Processing tab
        processing = QWidget()
        proc_layout = QFormLayout(processing)

        self._device_combo = QComboBox()
        self._device_combo.addItem("Auto (GPU if available)", "auto")
        self._device_combo.addItem("CPU only", "cpu")
        self._device_combo.addItem("GPU (CUDA)", "cuda")
        proc_layout.addRow("Device:", self._device_combo)

        self._batch_size = QSpinBox()
        self._batch_size.setRange(1, 16)
        self._batch_size.setValue(1)
        proc_layout.addRow("Batch size:", self._batch_size)

        self._fp16 = QCheckBox("Use half precision (FP16)")
        self._fp16.setChecked(True)
        proc_layout.addRow("", self._fp16)

        self._trt = QCheckBox("Use TensorRT acceleration")
        proc_layout.addRow("", self._trt)

        tabs.addTab(processing, "Processing")

        # Models tab
        models = QWidget()
        models_layout = QFormLayout(models)

        self._depth_model = QComboBox()
        self._depth_model.addItem("Depth Anything V2 (Base)", "depth-anything-v2-base")
        self._depth_model.addItem("Depth Anything V2 (Small)", "depth-anything-v2-small")
        self._depth_model.addItem("MiDaS v3.1", "midas-v3.1")
        models_layout.addRow("Depth model:", self._depth_model)

        self._sr_model = QComboBox()
        self._sr_model.addItem("Real-ESRGAN x2", "realesrgan-x2")
        self._sr_model.addItem("Real-ESRGAN x4", "realesrgan-x4")
        models_layout.addRow("Super-res model:", self._sr_model)

        download_btn = QPushButton("Download All Models")
        download_btn.clicked.connect(self._on_download_models)
        models_layout.addRow("", download_btn)

        tabs.addTab(models, "Models")

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Apply
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(
            self._apply_settings
        )
        layout.addWidget(buttons)

    @Slot()
    def _on_browse_cache(self) -> None:
        """Handle cache directory browse."""
        path = QFileDialog.getExistingDirectory(
            self,
            "Select Cache Directory",
            self._cache_path.text(),
        )
        if path:
            self._cache_path.setText(path)

    @Slot()
    def _on_download_models(self) -> None:
        """Handle model download request."""
        # TODO: Implement model download dialog
        logger.info("Model download requested")

    @Slot()
    def _apply_settings(self) -> None:
        """Apply settings without closing dialog."""
        # TODO: Apply settings to config
        logger.info("Settings applied")


class ProgressDialog(QDialog):
    """Dialog showing processing progress."""

    cancelled = Signal()

    def __init__(
        self,
        title: str = "Processing",
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the progress dialog.

        Args:
            title: Dialog title
            parent: Parent widget
        """
        super().__init__(parent)

        self.setWindowTitle(title)
        self.setMinimumWidth(400)
        self.setModal(True)

        # Prevent closing via X button during processing
        self.setWindowFlags(
            self.windowFlags() & ~Qt.WindowType.WindowCloseButtonHint
        )

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)

        # Status label
        self._status = QLabel("Initializing...")
        layout.addWidget(self._status)

        # Progress bar
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        layout.addWidget(self._progress)

        # Stage progress
        self._stage_label = QLabel("Stage: -")
        self._stage_label.setStyleSheet("color: #888;")
        layout.addWidget(self._stage_label)

        # Log output
        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(150)
        self._log.setStyleSheet("font-family: monospace; font-size: 11px;")
        layout.addWidget(self._log)

        # Cancel button
        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self._on_cancel)
        layout.addWidget(self._cancel_btn, alignment=Qt.AlignmentFlag.AlignRight)

    def set_status(self, status: str) -> None:
        """Set the status message.

        Args:
            status: Status message
        """
        self._status.setText(status)

    def set_progress(self, value: int, maximum: int = 100) -> None:
        """Set progress value.

        Args:
            value: Current progress
            maximum: Maximum value
        """
        self._progress.setMaximum(maximum)
        self._progress.setValue(value)

    def set_stage(self, stage: str, current: int, total: int) -> None:
        """Set current processing stage.

        Args:
            stage: Stage name
            current: Current stage number
            total: Total stages
        """
        self._stage_label.setText(f"Stage {current}/{total}: {stage}")

    def log(self, message: str) -> None:
        """Add a log message.

        Args:
            message: Log message
        """
        self._log.append(message)
        # Scroll to bottom
        scrollbar = self._log.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def finish(self, success: bool = True) -> None:
        """Mark processing as finished.

        Args:
            success: Whether processing was successful
        """
        if success:
            self._status.setText("Complete!")
            self._progress.setValue(self._progress.maximum())
        else:
            self._status.setText("Failed")

        self._cancel_btn.setText("Close")
        self._cancel_btn.clicked.disconnect()
        self._cancel_btn.clicked.connect(self.accept)

        # Allow closing
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowCloseButtonHint)

    @Slot()
    def _on_cancel(self) -> None:
        """Handle cancel button click."""
        self._status.setText("Cancelling...")
        self._cancel_btn.setEnabled(False)
        self.cancelled.emit()


class SensorViewerDialog(QDialog):
    """Dialog for viewing individual sensor images."""

    def __init__(
        self,
        sensor_count: int,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the sensor viewer.

        Args:
            sensor_count: Number of sensors
            parent: Parent widget
        """
        super().__init__(parent)

        self.setWindowTitle("Sensor Viewer")
        self.setMinimumSize(800, 600)

        self._sensor_count = sensor_count
        self._current_sensor = 0

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)

        # Image display area
        from l16processor.gui.canvas import ImageCanvas

        self._canvas = ImageCanvas()
        layout.addWidget(self._canvas, 1)

        # Navigation
        nav_layout = QHBoxLayout()

        self._prev_btn = QPushButton("← Previous")
        self._prev_btn.clicked.connect(self._on_prev)
        nav_layout.addWidget(self._prev_btn)

        self._sensor_label = QLabel("Sensor 1 / 16")
        self._sensor_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav_layout.addWidget(self._sensor_label, 1)

        self._next_btn = QPushButton("Next →")
        self._next_btn.clicked.connect(self._on_next)
        nav_layout.addWidget(self._next_btn)

        layout.addLayout(nav_layout)

        # Sensor info
        self._info = QLabel()
        self._info.setStyleSheet("color: #888;")
        layout.addWidget(self._info)

        # Update initial state
        self._update_navigation()

    @Slot()
    def _on_prev(self) -> None:
        """Go to previous sensor."""
        if self._current_sensor > 0:
            self._current_sensor -= 1
            self._update_navigation()

    @Slot()
    def _on_next(self) -> None:
        """Go to next sensor."""
        if self._current_sensor < self._sensor_count - 1:
            self._current_sensor += 1
            self._update_navigation()

    def _update_navigation(self) -> None:
        """Update navigation state."""
        self._prev_btn.setEnabled(self._current_sensor > 0)
        self._next_btn.setEnabled(self._current_sensor < self._sensor_count - 1)
        self._sensor_label.setText(
            f"Sensor {self._current_sensor + 1} / {self._sensor_count}"
        )

    def set_sensor_image(self, index: int, image, info: str = "") -> None:
        """Set the image for a sensor.

        Args:
            index: Sensor index
            image: Image to display
            info: Additional info text
        """
        if index == self._current_sensor:
            self._canvas.set_image(image)
            self._info.setText(info)


class AboutDialog(QDialog):
    """About dialog with application information."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the about dialog."""
        super().__init__(parent)

        self.setWindowTitle("About L16 Processor")
        self.setFixedSize(400, 300)

        self._setup_ui()

    def _setup_ui(self) -> None:
        """Set up the dialog UI."""
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        # Title
        title = QLabel("<h1>L16 Processor</h1>")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        # Version
        version = QLabel("Version 0.1.0")
        version.setAlignment(Qt.AlignmentFlag.AlignCenter)
        version.setStyleSheet("color: #888;")
        layout.addWidget(version)

        # Description
        desc = QLabel(
            "A desktop application for reprocessing Light L16 camera images "
            "using modern neural networks for depth estimation, multi-view "
            "fusion, and computational bokeh."
        )
        desc.setWordWrap(True)
        desc.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(desc)

        # Links
        links = QLabel(
            '<a href="https://github.com/your-repo">GitHub</a> • '
            '<a href="https://light.co">Light.co Archive</a>'
        )
        links.setOpenExternalLinks(True)
        links.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(links)

        layout.addStretch()

        # Close button
        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignCenter)
