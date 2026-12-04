"""Control panel widgets for adjusting processing parameters.

This module provides sliders, selectors, and other controls for
adjusting focus, aperture, bokeh shape, and other parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from l16processor.core.logging import get_logger

logger = get_logger(__name__)


class ApertureShape(Enum):
    """Aperture shape options for bokeh."""

    CIRCULAR = "circular"
    HEXAGONAL = "hexagonal"
    OCTAGONAL = "octagonal"
    STAR = "star"


class ToneMapOperator(Enum):
    """Tone mapping operator options."""

    REINHARD = "reinhard"
    ACES = "aces"
    FILMIC = "filmic"
    LINEAR = "linear"


@dataclass
class ProcessingSettings:
    """Container for all processing settings."""

    # Focus
    focus_distance: float = 2.0  # meters
    auto_focus: bool = True

    # Aperture
    aperture: float = 2.8  # f-stop
    aperture_shape: ApertureShape = ApertureShape.CIRCULAR

    # Bokeh
    bokeh_intensity: float = 1.0
    bokeh_threshold: float = 0.8  # for specular highlights

    # Depth
    depth_quality: str = "balanced"  # fast, balanced, quality
    use_stereo_depth: bool = True

    # HDR
    enable_hdr: bool = True
    tonemap_operator: ToneMapOperator = ToneMapOperator.ACES
    exposure_compensation: float = 0.0

    # Super-resolution
    enable_superres: bool = False
    superres_scale: int = 2  # 2x or 4x

    # Output
    output_format: str = "tiff"
    output_quality: int = 95  # for JPEG


class LabeledSlider(QWidget):
    """Slider with label and value display."""

    value_changed = Signal(float)

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        default: float,
        decimals: int = 1,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the slider.

        Args:
            label: Label text
            min_val: Minimum value
            max_val: Maximum value
            default: Default value
            decimals: Number of decimal places
            parent: Parent widget
        """
        super().__init__(parent)

        self._min = min_val
        self._max = max_val
        self._decimals = decimals
        self._scale = 10**decimals

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # Header with label and value
        header = QHBoxLayout()
        self._label = QLabel(label)
        header.addWidget(self._label)
        header.addStretch()
        self._value_label = QLabel(f"{default:.{decimals}f}")
        header.addWidget(self._value_label)
        layout.addLayout(header)

        # Slider
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(int(min_val * self._scale))
        self._slider.setMaximum(int(max_val * self._scale))
        self._slider.setValue(int(default * self._scale))
        self._slider.valueChanged.connect(self._on_slider_changed)
        layout.addWidget(self._slider)

    @Slot(int)
    def _on_slider_changed(self, value: int) -> None:
        """Handle slider value change."""
        real_value = value / self._scale
        self._value_label.setText(f"{real_value:.{self._decimals}f}")
        self.value_changed.emit(real_value)

    def value(self) -> float:
        """Get the current value."""
        return self._slider.value() / self._scale

    def set_value(self, value: float) -> None:
        """Set the slider value."""
        self._slider.setValue(int(value * self._scale))


class FocusControl(QGroupBox):
    """Focus distance control with auto-focus option."""

    focus_changed = Signal(float)
    auto_focus_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the focus control."""
        super().__init__("Focus", parent)

        layout = QVBoxLayout(self)

        # Auto-focus toggle
        auto_layout = QHBoxLayout()
        self._auto_check = QPushButton("Auto Focus")
        self._auto_check.setCheckable(True)
        self._auto_check.setChecked(True)
        self._auto_check.toggled.connect(self._on_auto_changed)
        auto_layout.addWidget(self._auto_check)
        auto_layout.addStretch()
        layout.addLayout(auto_layout)

        # Focus distance slider
        self._slider = LabeledSlider("Distance (m)", 0.2, 20.0, 2.0, decimals=1)
        self._slider.value_changed.connect(self._on_focus_changed)
        self._slider.setEnabled(False)  # Disabled when auto-focus is on
        layout.addWidget(self._slider)

        # Focus mode hint
        self._hint = QLabel("Right-click on image to set focus point")
        self._hint.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(self._hint)

    @Slot(bool)
    def _on_auto_changed(self, checked: bool) -> None:
        """Handle auto-focus toggle."""
        self._slider.setEnabled(not checked)
        self.auto_focus_changed.emit(checked)

    @Slot(float)
    def _on_focus_changed(self, value: float) -> None:
        """Handle focus distance change."""
        self.focus_changed.emit(value)

    def get_focus_distance(self) -> float:
        """Get the focus distance."""
        return self._slider.value()

    def is_auto_focus(self) -> bool:
        """Check if auto-focus is enabled."""
        return self._auto_check.isChecked()


class ApertureControl(QGroupBox):
    """Aperture control with shape selection."""

    aperture_changed = Signal(float)
    shape_changed = Signal(str)

    # Common f-stops
    FSTOPS = [1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0]

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the aperture control."""
        super().__init__("Aperture", parent)

        layout = QVBoxLayout(self)

        # Aperture slider
        self._slider = LabeledSlider("f-stop", 1.4, 16.0, 2.8, decimals=1)
        self._slider.value_changed.connect(self._on_aperture_changed)
        layout.addWidget(self._slider)

        # Shape selector
        shape_layout = QHBoxLayout()
        shape_layout.addWidget(QLabel("Bokeh Shape:"))

        self._shape_combo = QComboBox()
        for shape in ApertureShape:
            self._shape_combo.addItem(shape.value.capitalize(), shape.value)
        self._shape_combo.currentIndexChanged.connect(self._on_shape_changed)
        shape_layout.addWidget(self._shape_combo, 1)
        layout.addLayout(shape_layout)

    @Slot(float)
    def _on_aperture_changed(self, value: float) -> None:
        """Handle aperture change."""
        self.aperture_changed.emit(value)

    @Slot(int)
    def _on_shape_changed(self, index: int) -> None:
        """Handle shape change."""
        shape = self._shape_combo.currentData()
        self.shape_changed.emit(shape)

    def get_aperture(self) -> float:
        """Get the aperture value."""
        return self._slider.value()

    def get_shape(self) -> str:
        """Get the aperture shape."""
        return self._shape_combo.currentData()


class DepthControl(QGroupBox):
    """Depth estimation quality control."""

    settings_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the depth control."""
        super().__init__("Depth Estimation", parent)

        layout = QVBoxLayout(self)

        # Quality selector
        quality_layout = QHBoxLayout()
        quality_layout.addWidget(QLabel("Quality:"))

        self._quality_group = QButtonGroup(self)
        for i, (label, value) in enumerate([
            ("Fast", "fast"),
            ("Balanced", "balanced"),
            ("Quality", "quality"),
        ]):
            radio = QRadioButton(label)
            radio.setProperty("value", value)
            if value == "balanced":
                radio.setChecked(True)
            self._quality_group.addButton(radio, i)
            quality_layout.addWidget(radio)

        self._quality_group.buttonClicked.connect(self._on_changed)
        layout.addLayout(quality_layout)

        # Stereo depth option
        self._stereo_check = QPushButton("Use Stereo Depth")
        self._stereo_check.setCheckable(True)
        self._stereo_check.setChecked(True)
        self._stereo_check.toggled.connect(self._on_changed)
        layout.addWidget(self._stereo_check)

    @Slot()
    def _on_changed(self) -> None:
        """Handle settings change."""
        self.settings_changed.emit()

    def get_quality(self) -> str:
        """Get the quality setting."""
        button = self._quality_group.checkedButton()
        if button:
            return button.property("value")
        return "balanced"

    def use_stereo(self) -> bool:
        """Check if stereo depth is enabled."""
        return self._stereo_check.isChecked()


class HDRControl(QGroupBox):
    """HDR and tone mapping control."""

    settings_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the HDR control."""
        super().__init__("HDR / Tone Mapping", parent)

        layout = QVBoxLayout(self)

        # Enable HDR
        self._enable_check = QPushButton("Enable HDR Merge")
        self._enable_check.setCheckable(True)
        self._enable_check.setChecked(True)
        self._enable_check.toggled.connect(self._on_changed)
        layout.addWidget(self._enable_check)

        # Tone mapping operator
        tm_layout = QHBoxLayout()
        tm_layout.addWidget(QLabel("Tone Map:"))

        self._tonemap_combo = QComboBox()
        for op in ToneMapOperator:
            self._tonemap_combo.addItem(op.value.upper(), op.value)
        self._tonemap_combo.setCurrentIndex(1)  # ACES
        self._tonemap_combo.currentIndexChanged.connect(self._on_changed)
        tm_layout.addWidget(self._tonemap_combo, 1)
        layout.addLayout(tm_layout)

        # Exposure compensation
        self._exposure = LabeledSlider("Exposure", -3.0, 3.0, 0.0, decimals=1)
        self._exposure.value_changed.connect(self._on_changed)
        layout.addWidget(self._exposure)

    @Slot()
    def _on_changed(self) -> None:
        """Handle settings change."""
        self.settings_changed.emit()

    def is_enabled(self) -> bool:
        """Check if HDR is enabled."""
        return self._enable_check.isChecked()

    def get_tonemap_operator(self) -> str:
        """Get the tone mapping operator."""
        return self._tonemap_combo.currentData()

    def get_exposure(self) -> float:
        """Get the exposure compensation."""
        return self._exposure.value()


class SuperResControl(QGroupBox):
    """Super-resolution control."""

    settings_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the super-resolution control."""
        super().__init__("Super-Resolution", parent)

        layout = QVBoxLayout(self)

        # Enable toggle
        self._enable_check = QPushButton("Enable Super-Resolution")
        self._enable_check.setCheckable(True)
        self._enable_check.setChecked(False)
        self._enable_check.toggled.connect(self._on_changed)
        layout.addWidget(self._enable_check)

        # Scale selector
        scale_layout = QHBoxLayout()
        scale_layout.addWidget(QLabel("Scale:"))

        self._scale_combo = QComboBox()
        self._scale_combo.addItem("2x", 2)
        self._scale_combo.addItem("4x", 4)
        self._scale_combo.currentIndexChanged.connect(self._on_changed)
        self._scale_combo.setEnabled(False)
        scale_layout.addWidget(self._scale_combo, 1)
        layout.addLayout(scale_layout)

        # Connect enable to scale combo
        self._enable_check.toggled.connect(self._scale_combo.setEnabled)

    @Slot()
    def _on_changed(self) -> None:
        """Handle settings change."""
        self.settings_changed.emit()

    def is_enabled(self) -> bool:
        """Check if super-resolution is enabled."""
        return self._enable_check.isChecked()

    def get_scale(self) -> int:
        """Get the scale factor."""
        return self._scale_combo.currentData()


class OutputControl(QGroupBox):
    """Output format and quality control."""

    settings_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the output control."""
        super().__init__("Output", parent)

        layout = QVBoxLayout(self)

        # Format selector
        format_layout = QHBoxLayout()
        format_layout.addWidget(QLabel("Format:"))

        self._format_combo = QComboBox()
        self._format_combo.addItem("TIFF (16-bit)", "tiff")
        self._format_combo.addItem("JPEG", "jpeg")
        self._format_combo.addItem("PNG", "png")
        self._format_combo.currentIndexChanged.connect(self._on_format_changed)
        format_layout.addWidget(self._format_combo, 1)
        layout.addLayout(format_layout)

        # Quality slider (for JPEG)
        self._quality = LabeledSlider("Quality", 1, 100, 95, decimals=0)
        self._quality.value_changed.connect(self._on_changed)
        self._quality.setVisible(False)  # Hidden for TIFF
        layout.addWidget(self._quality)

    @Slot(int)
    def _on_format_changed(self, index: int) -> None:
        """Handle format change."""
        fmt = self._format_combo.currentData()
        self._quality.setVisible(fmt == "jpeg")
        self.settings_changed.emit()

    @Slot()
    def _on_changed(self) -> None:
        """Handle settings change."""
        self.settings_changed.emit()

    def get_format(self) -> str:
        """Get the output format."""
        return self._format_combo.currentData()

    def get_quality(self) -> int:
        """Get the JPEG quality."""
        return int(self._quality.value())


class ControlPanel(QScrollArea):
    """Scrollable panel containing all processing controls."""

    settings_changed = Signal()
    process_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the control panel."""
        super().__init__(parent)

        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumWidth(300)

        # Container widget
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(8)

        # Add controls
        self._focus = FocusControl()
        self._focus.focus_changed.connect(self._on_settings_changed)
        self._focus.auto_focus_changed.connect(self._on_settings_changed)
        layout.addWidget(self._focus)

        self._aperture = ApertureControl()
        self._aperture.aperture_changed.connect(self._on_settings_changed)
        self._aperture.shape_changed.connect(self._on_settings_changed)
        layout.addWidget(self._aperture)

        self._depth = DepthControl()
        self._depth.settings_changed.connect(self._on_settings_changed)
        layout.addWidget(self._depth)

        self._hdr = HDRControl()
        self._hdr.settings_changed.connect(self._on_settings_changed)
        layout.addWidget(self._hdr)

        self._superres = SuperResControl()
        self._superres.settings_changed.connect(self._on_settings_changed)
        layout.addWidget(self._superres)

        self._output = OutputControl()
        self._output.settings_changed.connect(self._on_settings_changed)
        layout.addWidget(self._output)

        # Spacer
        layout.addStretch()

        # Process button
        self._process_btn = QPushButton("Process Image")
        self._process_btn.setMinimumHeight(40)
        self._process_btn.setStyleSheet("""
            QPushButton {
                background-color: #0078d7;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #0088f7;
            }
            QPushButton:pressed {
                background-color: #0068c7;
            }
        """)
        self._process_btn.clicked.connect(self.process_requested)
        layout.addWidget(self._process_btn)

        self.setWidget(container)

    @Slot()
    def _on_settings_changed(self) -> None:
        """Handle any settings change."""
        self.settings_changed.emit()

    def get_settings(self) -> ProcessingSettings:
        """Get all processing settings.

        Returns:
            ProcessingSettings with current values
        """
        return ProcessingSettings(
            focus_distance=self._focus.get_focus_distance(),
            auto_focus=self._focus.is_auto_focus(),
            aperture=self._aperture.get_aperture(),
            aperture_shape=ApertureShape(self._aperture.get_shape()),
            depth_quality=self._depth.get_quality(),
            use_stereo_depth=self._depth.use_stereo(),
            enable_hdr=self._hdr.is_enabled(),
            tonemap_operator=ToneMapOperator(self._hdr.get_tonemap_operator()),
            exposure_compensation=self._hdr.get_exposure(),
            enable_superres=self._superres.is_enabled(),
            superres_scale=self._superres.get_scale(),
            output_format=self._output.get_format(),
            output_quality=self._output.get_quality(),
        )

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable all controls.

        Args:
            enabled: Whether controls should be enabled
        """
        self._focus.setEnabled(enabled)
        self._aperture.setEnabled(enabled)
        self._depth.setEnabled(enabled)
        self._hdr.setEnabled(enabled)
        self._superres.setEnabled(enabled)
        self._output.setEnabled(enabled)
        self._process_btn.setEnabled(enabled)
