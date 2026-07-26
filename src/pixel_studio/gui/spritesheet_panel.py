from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pixel_studio.gui.error_handler import show_error, show_warning
from pixel_studio.gui.preview_widget import PreviewWidget


class SpriteSheetPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._frames: list = []
        self._output_dir = Path("output/spritesheets")

        layout = QVBoxLayout(self)

        params_group = QGroupBox("Sprite Sheet Settings")
        params_layout = QFormLayout()

        self._columns_spin = QSpinBox()
        self._columns_spin.setRange(1, 32)
        self._columns_spin.setValue(5)
        params_layout.addRow("Columns:", self._columns_spin)

        self._cell_size_spin = QSpinBox()
        self._cell_size_spin.setRange(32, 512)
        self._cell_size_spin.setValue(256)
        self._cell_size_spin.setSingleStep(32)
        params_layout.addRow("Cell Size:", self._cell_size_spin)

        self._fps_spin = QSpinBox()
        self._fps_spin.setRange(1, 60)
        self._fps_spin.setValue(10)
        params_layout.addRow("FPS:", self._fps_spin)

        self._action_combo = QComboBox()
        self._action_combo.addItems([
            "idle", "walk", "run", "attack", "hurt", "jump", "death", "shoot", "slash",
        ])
        params_layout.addRow("Action:", self._action_combo)

        self._direction_combo = QComboBox()
        self._direction_combo.addItems(["s", "n", "e", "w"])
        params_layout.addRow("Direction:", self._direction_combo)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        btn_layout = QHBoxLayout()
        self._pack_btn = QPushButton("Pack Sprite Sheet")
        self._pack_btn.clicked.connect(self._on_pack)
        btn_layout.addWidget(self._pack_btn)

        self._export_btn = QPushButton("Export")
        self._export_btn.clicked.connect(self._on_export)
        self._export_btn.setEnabled(False)
        btn_layout.addWidget(self._export_btn)

        layout.addLayout(btn_layout)

        self._preview = PreviewWidget()
        self._preview.setMinimumHeight(300)
        layout.addWidget(self._preview)

        self._sheet_info = QLabel("")
        layout.addWidget(self._sheet_info)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

    def set_frames(self, frames: list) -> None:
        self._frames = frames
        self._status_label.setText(f"{len(frames)} frames loaded")

    def _on_pack(self) -> None:
        if not self._frames:
            show_warning(self, "Input", "No frames to pack — generate and align frames first")
            return

        from pixel_studio.pipeline.spritesheet import pack_spritesheet

        action = self._action_combo.currentText()
        direction = self._direction_combo.currentText()
        columns = self._columns_spin.value()
        cell_size = self._cell_size_spin.value()
        fps = self._fps_spin.value()

        self._pack_btn.setEnabled(False)
        self._status_label.setText("Packing sprite sheet...")

        self._output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._output_dir / action / direction / "spritesheet.png"

        try:
            pack_spritesheet(
                self._frames, output_path,
                columns=columns, cell_size=cell_size, fps=fps,
                action_name=action, direction=direction,
            )

            from pixel_studio.pipeline.spritesheet import create_preview_gif
            gif_path = output_path.parent / "preview.gif"
            create_preview_gif(self._frames, gif_path, fps=fps)

            from PIL import Image as PILImage
            import numpy as np
            self._packed_sheet = PILImage.open(output_path)
            arr = np.array(self._packed_sheet)
            qimg = QImage(arr.tobytes(), arr.shape[1], arr.shape[0], QImage.Format.Format_RGBA8888)
            self._preview.set_image(qimg)

            w = columns * cell_size
            rows = (len(self._frames) + columns - 1) // columns
            h = rows * cell_size
            self._sheet_info.setText(
                f"Sheet: {w}x{h} | {columns}x{rows} cells | {cell_size}px | {len(self._frames)} frames"
            )
            self._export_btn.setEnabled(True)
            self._status_label.setText(f"Saved: {output_path}")

        except Exception as e:
            self._status_label.setText(f"Error: {e}")
            show_error(self, "Sprite Sheet Pack Failed", str(e))
        finally:
            self._pack_btn.setEnabled(True)

    def _on_export(self) -> None:
        self._status_label.setText("Export complete")
