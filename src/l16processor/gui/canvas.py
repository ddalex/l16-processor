"""Image canvas widget for displaying and interacting with images.

This module provides an OpenGL-accelerated canvas for displaying
images with pan, zoom, and overlay support.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal, Slot
from PySide6.QtGui import (
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget

from l16processor.core.logging import get_logger

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = get_logger(__name__)


class ImageCanvas(QWidget):
    """Widget for displaying images with pan and zoom.

    Supports:
    - Mouse wheel zoom
    - Click and drag pan
    - Depth map overlay
    - Focus point selection

    Signals:
        zoom_changed: Emitted when zoom level changes
        focus_point_changed: Emitted when user clicks to set focus point
        region_selected: Emitted when user selects a region
    """

    zoom_changed = Signal(float)
    focus_point_changed = Signal(QPointF)
    region_selected = Signal(QRectF)

    # Zoom limits
    MIN_ZOOM = 0.1
    MAX_ZOOM = 10.0
    ZOOM_STEP = 1.15

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the canvas.

        Args:
            parent: Parent widget
        """
        super().__init__(parent)

        self._image: QImage | None = None
        self._depth_image: QImage | None = None
        self._show_depth = False
        self._depth_opacity = 0.5

        # Transform state
        self._zoom = 1.0
        self._pan = QPointF(0, 0)

        # Interaction state
        self._panning = False
        self._last_mouse_pos = QPoint()
        self._selecting = False
        self._selection_start = QPointF()
        self._selection_rect = QRectF()

        # Focus point
        self._focus_point: QPointF | None = None
        self._show_focus_indicator = True

        # Appearance
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Background color
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(self.backgroundRole(), Qt.GlobalColor.black)
        self.setPalette(palette)

    def set_image(self, image: NDArray[np.uint8] | QImage | None) -> None:
        """Set the image to display.

        Args:
            image: Image as numpy array (H, W, 3) or QImage
        """
        if image is None:
            self._image = None
        elif isinstance(image, QImage):
            self._image = image
        else:
            self._image = self._array_to_qimage(image)

        self.update()

    def set_depth_map(self, depth: NDArray[np.float32] | None) -> None:
        """Set the depth map overlay.

        Args:
            depth: Depth map as numpy array (H, W), values 0-1
        """
        if depth is None:
            self._depth_image = None
        else:
            # Convert depth to colormap
            colored = self._depth_to_colormap(depth)
            self._depth_image = self._array_to_qimage(colored)

        if self._show_depth:
            self.update()

    def _array_to_qimage(self, array: NDArray[np.uint8]) -> QImage:
        """Convert numpy array to QImage.

        Args:
            array: Image array (H, W, 3) or (H, W, 4) in RGB(A) format

        Returns:
            QImage
        """
        if array.ndim == 2:
            # Grayscale
            h, w = array.shape
            return QImage(array.data, w, h, w, QImage.Format.Format_Grayscale8)

        h, w, c = array.shape

        if c == 3:
            # RGB - need to convert to RGBA for QImage
            rgba = np.zeros((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = array
            rgba[:, :, 3] = 255
            array = rgba
            c = 4

        if c == 4:
            # Ensure contiguous
            array = np.ascontiguousarray(array)
            return QImage(array.data, w, h, w * 4, QImage.Format.Format_RGBA8888)

        raise ValueError(f"Unsupported array shape: {array.shape}")

    def _depth_to_colormap(self, depth: NDArray[np.float32]) -> NDArray[np.uint8]:
        """Convert depth map to colored visualization.

        Args:
            depth: Depth map (H, W), values 0-1

        Returns:
            Colored depth visualization (H, W, 3)
        """
        # Normalize to 0-1
        d_min, d_max = depth.min(), depth.max()
        if d_max > d_min:
            normalized = (depth - d_min) / (d_max - d_min)
        else:
            normalized = np.zeros_like(depth)

        # Apply turbo colormap (approximation)
        # Near: red, Far: blue
        h, w = depth.shape
        colored = np.zeros((h, w, 3), dtype=np.uint8)

        # Simple gradient: blue (far) -> red (near)
        colored[:, :, 0] = (normalized * 255).astype(np.uint8)  # Red
        colored[:, :, 2] = ((1 - normalized) * 255).astype(np.uint8)  # Blue

        return colored

    def set_show_depth(self, show: bool) -> None:
        """Set whether to show depth map overlay.

        Args:
            show: Whether to show depth
        """
        self._show_depth = show
        self.update()

    def set_depth_opacity(self, opacity: float) -> None:
        """Set depth overlay opacity.

        Args:
            opacity: Opacity from 0 to 1
        """
        self._depth_opacity = max(0.0, min(1.0, opacity))
        if self._show_depth:
            self.update()

    @Slot()
    def zoom_in(self) -> None:
        """Zoom in by one step."""
        self.set_zoom(self._zoom * self.ZOOM_STEP)

    @Slot()
    def zoom_out(self) -> None:
        """Zoom out by one step."""
        self.set_zoom(self._zoom / self.ZOOM_STEP)

    @Slot()
    def fit_to_window(self) -> None:
        """Fit the image to the window."""
        if self._image is None:
            return

        # Calculate zoom to fit
        canvas_w, canvas_h = self.width(), self.height()
        image_w, image_h = self._image.width(), self._image.height()

        zoom_x = canvas_w / image_w
        zoom_y = canvas_h / image_h
        self._zoom = min(zoom_x, zoom_y) * 0.95  # Leave small margin

        # Center the image
        self._pan = QPointF(0, 0)

        self.zoom_changed.emit(self._zoom)
        self.update()

    @Slot()
    def actual_size(self) -> None:
        """Show image at actual size (100%)."""
        self.set_zoom(1.0)
        self._pan = QPointF(0, 0)
        self.update()

    def set_zoom(self, zoom: float) -> None:
        """Set the zoom level.

        Args:
            zoom: Zoom level (1.0 = 100%)
        """
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, zoom))
        if new_zoom != self._zoom:
            self._zoom = new_zoom
            self.zoom_changed.emit(self._zoom)
            self.update()

    def paintEvent(self, event) -> None:
        """Paint the canvas."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Draw image if available
        if self._image is not None:
            # Calculate centered position
            canvas_center = QPointF(self.width() / 2, self.height() / 2)
            image_w = self._image.width() * self._zoom
            image_h = self._image.height() * self._zoom

            x = canvas_center.x() - image_w / 2 + self._pan.x()
            y = canvas_center.y() - image_h / 2 + self._pan.y()

            target = QRectF(x, y, image_w, image_h)
            source = QRectF(0, 0, self._image.width(), self._image.height())

            painter.drawImage(target, self._image, source)

            # Draw depth overlay
            if self._show_depth and self._depth_image is not None:
                painter.setOpacity(self._depth_opacity)
                painter.drawImage(target, self._depth_image, source)
                painter.setOpacity(1.0)

            # Draw focus indicator
            if self._focus_point is not None and self._show_focus_indicator:
                self._draw_focus_indicator(painter, target)

        # Draw selection rectangle
        if self._selecting:
            pen = QPen(Qt.GlobalColor.white, 1, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(self._selection_rect)

        painter.end()

    def _draw_focus_indicator(self, painter: QPainter, image_rect: QRectF) -> None:
        """Draw the focus point indicator.

        Args:
            painter: QPainter instance
            image_rect: Rectangle where image is drawn
        """
        if self._focus_point is None:
            return

        # Convert focus point (0-1 normalized) to screen coordinates
        x = image_rect.x() + self._focus_point.x() * image_rect.width()
        y = image_rect.y() + self._focus_point.y() * image_rect.height()

        # Draw crosshair
        pen = QPen(Qt.GlobalColor.yellow, 2)
        painter.setPen(pen)

        size = 20
        painter.drawLine(QPointF(x - size, y), QPointF(x + size, y))
        painter.drawLine(QPointF(x, y - size), QPointF(x, y + size))

        # Draw circle
        painter.drawEllipse(QPointF(x, y), size, size)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Handle mouse press."""
        if event.button() == Qt.MouseButton.LeftButton:
            if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                # Start selection
                self._selecting = True
                self._selection_start = event.position()
                self._selection_rect = QRectF(self._selection_start, self._selection_start)
            else:
                # Start panning
                self._panning = True
                self._last_mouse_pos = event.pos()

        elif event.button() == Qt.MouseButton.RightButton:
            # Set focus point
            self._set_focus_from_mouse(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Handle mouse move."""
        if self._panning:
            delta = event.pos() - self._last_mouse_pos
            self._pan += QPointF(delta.x(), delta.y())
            self._last_mouse_pos = event.pos()
            self.update()

        elif self._selecting:
            self._selection_rect = QRectF(
                self._selection_start,
                event.position(),
            ).normalized()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Handle mouse release."""
        if event.button() == Qt.MouseButton.LeftButton:
            if self._selecting:
                self._selecting = False
                if self._selection_rect.width() > 5 and self._selection_rect.height() > 5:
                    # Convert to image coordinates
                    image_rect = self._get_image_rect()
                    if image_rect is not None:
                        normalized = self._screen_to_image_rect(
                            self._selection_rect, image_rect
                        )
                        self.region_selected.emit(normalized)
                self._selection_rect = QRectF()
                self.update()
            else:
                self._panning = False

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Handle mouse wheel for zooming."""
        delta = event.angleDelta().y()

        if delta > 0:
            factor = self.ZOOM_STEP
        else:
            factor = 1.0 / self.ZOOM_STEP

        # Zoom toward mouse position
        mouse_pos = event.position()
        canvas_center = QPointF(self.width() / 2, self.height() / 2)

        # Vector from center to mouse
        offset = mouse_pos - canvas_center - self._pan

        old_zoom = self._zoom
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self._zoom * factor))

        if new_zoom != old_zoom:
            # Adjust pan to zoom toward mouse
            zoom_ratio = new_zoom / old_zoom
            self._pan -= offset * (zoom_ratio - 1)
            self._zoom = new_zoom

            self.zoom_changed.emit(self._zoom)
            self.update()

    def keyPressEvent(self, event) -> None:
        """Handle key press."""
        if event.key() == Qt.Key.Key_Plus or event.key() == Qt.Key.Key_Equal:
            self.zoom_in()
        elif event.key() == Qt.Key.Key_Minus:
            self.zoom_out()
        elif event.key() == Qt.Key.Key_0:
            self.fit_to_window()
        elif event.key() == Qt.Key.Key_1:
            self.actual_size()
        else:
            super().keyPressEvent(event)

    def _get_image_rect(self) -> QRectF | None:
        """Get the current image rectangle in screen coordinates."""
        if self._image is None:
            return None

        canvas_center = QPointF(self.width() / 2, self.height() / 2)
        image_w = self._image.width() * self._zoom
        image_h = self._image.height() * self._zoom

        x = canvas_center.x() - image_w / 2 + self._pan.x()
        y = canvas_center.y() - image_h / 2 + self._pan.y()

        return QRectF(x, y, image_w, image_h)

    def _set_focus_from_mouse(self, pos: QPointF) -> None:
        """Set focus point from mouse position.

        Args:
            pos: Mouse position in screen coordinates
        """
        image_rect = self._get_image_rect()
        if image_rect is None:
            return

        # Check if click is within image
        if not image_rect.contains(pos):
            return

        # Convert to normalized coordinates (0-1)
        x = (pos.x() - image_rect.x()) / image_rect.width()
        y = (pos.y() - image_rect.y()) / image_rect.height()

        self._focus_point = QPointF(x, y)
        self.focus_point_changed.emit(self._focus_point)
        self.update()

    def _screen_to_image_rect(
        self, screen_rect: QRectF, image_rect: QRectF
    ) -> QRectF:
        """Convert screen rectangle to normalized image coordinates.

        Args:
            screen_rect: Rectangle in screen coordinates
            image_rect: Image rectangle in screen coordinates

        Returns:
            Normalized rectangle (0-1 range)
        """
        x = (screen_rect.x() - image_rect.x()) / image_rect.width()
        y = (screen_rect.y() - image_rect.y()) / image_rect.height()
        w = screen_rect.width() / image_rect.width()
        h = screen_rect.height() / image_rect.height()

        return QRectF(x, y, w, h)

    def set_focus_point(self, point: QPointF | None) -> None:
        """Set the focus point.

        Args:
            point: Focus point in normalized coordinates (0-1), or None to clear
        """
        self._focus_point = point
        self.update()

    def get_focus_point(self) -> QPointF | None:
        """Get the current focus point.

        Returns:
            Focus point in normalized coordinates, or None
        """
        return self._focus_point

    @property
    def zoom(self) -> float:
        """Get the current zoom level."""
        return self._zoom
