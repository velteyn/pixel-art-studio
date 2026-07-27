from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QScrollArea, QVBoxLayout, QWidget

from pixel_studio.gui.palette import BG_MID, BORDER_LIGHT, TEXT_DIM


class PreviewWidget(QWidget):
    image_changed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = QLabel("No image")
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setMinimumSize(256, 256)
        self._label.setStyleSheet(
            f"background: {BG_MID}; border: 1px solid {BORDER_LIGHT}; color: {TEXT_DIM};"
        )

        scroll = QScrollArea()
        scroll.setWidget(self._label)
        scroll.setWidgetResizable(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

        self._pixmap: QPixmap | None = None

    def set_image(self, qimage: QImage | None = None) -> None:
        if qimage is None or qimage.isNull():
            self.clear()
            return
        self._pixmap = QPixmap.fromImage(qimage)
        self._update_display()
        self.image_changed.emit()

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pixmap = pixmap
        self._update_display()
        self.image_changed.emit()

    def clear(self) -> None:
        self._pixmap = None
        self._label.clear()
        self._label.setText("No image")

    def _update_display(self) -> None:
        if self._pixmap is None:
            return
        label_size = self._label.size()
        scaled = self._pixmap.scaled(
            label_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_display()
