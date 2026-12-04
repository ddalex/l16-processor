"""Qt/PySide6 graphical user interface.

This module provides the complete GUI for the L16 Processor application,
built with PySide6 (Qt6).

Usage:
    from l16processor.gui import main

    # Start the application
    main()

Or from command line:
    python -m l16processor.gui
"""

from l16processor.gui.app import L16ProcessorApp, main
from l16processor.gui.canvas import ImageCanvas
from l16processor.gui.controls import (
    ApertureControl,
    ApertureShape,
    ControlPanel,
    DepthControl,
    FocusControl,
    HDRControl,
    LabeledSlider,
    OutputControl,
    ProcessingSettings,
    SuperResControl,
    ToneMapOperator,
)
from l16processor.gui.dialogs import (
    AboutDialog,
    ExportDialog,
    ProgressDialog,
    SensorViewerDialog,
    SettingsDialog,
)
from l16processor.gui.preview import (
    AsyncPreviewManager,
    PreviewGenerator,
    PreviewRequest,
    PreviewResult,
)
from l16processor.gui.window import MainWindow

__all__ = [
    # App
    "L16ProcessorApp",
    "main",
    # Window
    "MainWindow",
    # Canvas
    "ImageCanvas",
    # Controls
    "ControlPanel",
    "ProcessingSettings",
    "LabeledSlider",
    "FocusControl",
    "ApertureControl",
    "DepthControl",
    "HDRControl",
    "SuperResControl",
    "OutputControl",
    "ApertureShape",
    "ToneMapOperator",
    # Dialogs
    "ExportDialog",
    "SettingsDialog",
    "ProgressDialog",
    "SensorViewerDialog",
    "AboutDialog",
    # Preview
    "PreviewGenerator",
    "AsyncPreviewManager",
    "PreviewRequest",
    "PreviewResult",
]
