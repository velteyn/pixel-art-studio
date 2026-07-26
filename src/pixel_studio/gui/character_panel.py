from __future__ import annotations

import asyncio
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from pixel_studio.api.base import BackEnd
from pixel_studio.gui.error_handler import show_error, show_warning
from pixel_studio.gui.preview_widget import PreviewWidget


class GenerateWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, coro):
        super().__init__()
        self._coro = coro

    def run(self):
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            result = loop.run_until_complete(self._coro)
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            loop.close()


class CharacterPanel(QWidget):
    character_generated = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backend: BackEnd | None = None
        self._output_dir = Path("output/characters")
        self._anchor_image = None

        layout = QVBoxLayout(self)

        desc_group = QGroupBox("Character Description")
        desc_layout = QVBoxLayout()
        self._desc_input = QTextEdit()
        self._desc_input.setPlaceholderText(
            "Describe your character:\n\n"
            "Example: A knight in shining silver armor with a blue cape, "
            "brown boots, and a round shield. Short brown hair, determined expression."
        )
        self._desc_input.setMaximumHeight(120)
        desc_layout.addWidget(self._desc_input)
        desc_group.setLayout(desc_layout)
        layout.addWidget(desc_group)

        models_group = QGroupBox("Models")
        models_layout = QFormLayout()

        self._checkpoint_combo = QComboBox()
        self._checkpoint_combo.setMinimumWidth(250)
        models_layout.addRow("Checkpoint:", self._checkpoint_combo)

        self._loras_list = QListWidget()
        self._loras_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self._loras_list.setMaximumHeight(80)
        models_layout.addRow("LoRAs:", self._loras_list)

        self._refresh_btn = QPushButton("Refresh Models")
        self._refresh_btn.clicked.connect(self._on_refresh_models)
        models_layout.addRow(self._refresh_btn)

        models_group.setLayout(models_layout)
        layout.addWidget(models_group)

        params_group = QGroupBox("Parameters")
        params_layout = QFormLayout()

        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(-1, 999999999)
        self._seed_spin.setValue(-1)
        self._seed_spin.setSpecialValueText("Random")
        params_layout.addRow("Seed:", self._seed_spin)

        self._steps_spin = QSpinBox()
        self._steps_spin.setRange(1, 100)
        self._steps_spin.setValue(30)
        params_layout.addRow("Steps:", self._steps_spin)

        self._cfg_spin = QSpinBox()
        self._cfg_spin.setRange(1, 30)
        self._cfg_spin.setValue(7)
        params_layout.addRow("CFG Scale:", self._cfg_spin)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        btn_layout = QHBoxLayout()
        self._generate_btn = QPushButton("Generate Anchor")
        self._generate_btn.clicked.connect(self._on_generate)
        btn_layout.addWidget(self._generate_btn)

        self._snap_btn = QPushButton("Pixel Snap")
        self._snap_btn.clicked.connect(self._on_snap)
        self._snap_btn.setEnabled(False)
        btn_layout.addWidget(self._snap_btn)

        self._generate_dirs_btn = QPushButton("Generate Directions")
        self._generate_dirs_btn.clicked.connect(self._on_generate_directions)
        self._generate_dirs_btn.setEnabled(False)
        btn_layout.addWidget(self._generate_dirs_btn)

        layout.addLayout(btn_layout)

        preview_layout = QHBoxLayout()
        self._raw_preview = PreviewWidget()
        self._raw_preview.setMinimumHeight(200)
        self._snapped_preview = PreviewWidget()
        self._snapped_preview.setMinimumHeight(200)

        raw_col = QVBoxLayout()
        raw_col.addWidget(QLabel("Raw"))
        raw_col.addWidget(self._raw_preview)

        snapped_col = QVBoxLayout()
        snapped_col.addWidget(QLabel("Snapped"))
        snapped_col.addWidget(self._snapped_preview)

        preview_layout.addLayout(raw_col)
        preview_layout.addLayout(snapped_col)
        layout.addLayout(preview_layout)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

    def set_backend(self, backend: BackEnd) -> None:
        self._backend = backend

    def _on_refresh_models(self) -> None:
        if not self._backend:
            show_warning(self, "Settings", "Connect to a backend first")
            return

        self._refresh_btn.setEnabled(False)
        self._status_label.setText("Loading models...")

        from pixel_studio.api.base import BackEnd as BackEndType
        coro = self._refresh_models()

        worker = GenerateWorker(coro)
        worker.finished.connect(self._on_models_refreshed)
        worker.error.connect(self._on_refresh_error)
        worker.start()

    async def _refresh_models(self) -> None:
        checkpoints = await self._backend.list_checkpoints()
        loras = await self._backend.list_loras()
        return checkpoints, loras

    def _on_models_refreshed(self, result) -> None:
        checkpoints, loras = result
        self._checkpoint_combo.clear()
        for cp in checkpoints:
            self._checkpoint_combo.addItem(cp.name, cp.filename)

        self._loras_list.clear()
        for lora in loras:
            self._loras_list.addItem(lora.name)

        self._refresh_btn.setEnabled(True)
        self._status_label.setText(f"Loaded {len(checkpoints)} checkpoints, {len(loras)} LoRAs")

    def _on_refresh_error(self, msg: str) -> None:
        self._refresh_btn.setEnabled(True)
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Model Loading Failed", msg)

    def _on_generate(self) -> None:
        if not self._backend:
            show_warning(self, "Settings", "Connect to a backend first")
            return

        desc = self._desc_input.toPlainText().strip()
        if not desc:
            show_warning(self, "Input", "Enter a character description")
            return

        self._set_generate_buttons_enabled(False)
        self._status_label.setText("Generating anchor...")

        from pixel_studio.pipeline.character_gen import generate_anchor

        checkpoint = self._checkpoint_combo.currentData()
        selected_loras = [(item.text(), 0.8) for item in self._loras_list.selectedItems()]
        seed = self._seed_spin.value()

        coro = generate_anchor(
            self._backend, desc, self._output_dir,
            checkpoint=checkpoint, loras=selected_loras, seed=seed,
        )

        worker = GenerateWorker(coro)
        worker.finished.connect(self._on_anchor_generated)
        worker.error.connect(self._on_error)
        worker.start()

    def _on_anchor_generated(self, image) -> None:
        self._anchor_image = image
        self._snap_btn.setEnabled(True)
        self._status_label.setText("Anchor generated")

        qimg = QImage(image.tobytes("raw", "RGBA"), image.width, image.height, QImage.Format.Format_RGBA8888)
        self._raw_preview.set_image(qimg)

    def _on_snap(self) -> None:
        if self._anchor_image is None:
            show_warning(self, "Input", "Generate an anchor first")
            return

        self._snap_btn.setEnabled(False)
        self._generate_dirs_btn.setEnabled(False)
        self._status_label.setText("Pixel snapping...")

        from pixel_studio.pipeline.pixel_snap import pixel_snap_image

        try:
            snapped = pixel_snap_image(self._anchor_image)
        except Exception as e:
            self._snap_btn.setEnabled(True)
            self._status_label.setText(f"Error: {e}")
            show_error(self, "Pixel Snap Failed", str(e))
            return

        self._snapped_image = snapped
        self._snap_btn.setEnabled(True)
        self._generate_dirs_btn.setEnabled(True)
        self._status_label.setText("Pixel snapped")

        qimg = QImage(snapped.tobytes("raw", "RGBA"), snapped.width, snapped.height, QImage.Format.Format_RGBA8888)
        self._snapped_preview.set_image(qimg)

    def _on_generate_directions(self) -> None:
        if not self._backend:
            show_warning(self, "Settings", "Connect to a backend first")
            return

        if not hasattr(self, "_snapped_image"):
            show_warning(self, "Input", "Generate and pixel-snap an anchor first")
            return

        self._generate_dirs_btn.setEnabled(False)
        self._set_generate_buttons_enabled(False)
        self._status_label.setText("Generating directions...")

        from pixel_studio.pipeline.direction_gen import generate_directions

        checkpoint = self._checkpoint_combo.currentData()
        selected_loras = [(item.text(), 0.8) for item in self._loras_list.selectedItems()]
        seed = self._seed_spin.value()

        coro = generate_directions(
            self._backend, self._snapped_image, self._output_dir / "directions",
            checkpoint=checkpoint, loras=selected_loras, seed=seed,
        )

        worker = GenerateWorker(coro)
        worker.finished.connect(self._on_directions_generated)
        worker.error.connect(self._on_error)
        worker.start()

    def _on_directions_generated(self, directions: dict) -> None:
        self._generate_dirs_btn.setEnabled(True)
        self._status_label.setText(f"Generated {len(directions)} directions")
        self.character_generated.emit(self._snapped_image)

    def _set_generate_buttons_enabled(self, enabled: bool) -> None:
        self._generate_btn.setEnabled(enabled)
        self._snap_btn.setEnabled(enabled and self._anchor_image is not None)
        self._generate_dirs_btn.setEnabled(enabled and hasattr(self, "_snapped_image"))

    def _on_error(self, msg: str) -> None:
        self._generate_btn.setEnabled(True)
        self._snap_btn.setEnabled(self._anchor_image is not None)
        self._generate_dirs_btn.setEnabled(hasattr(self, "_snapped_image"))
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Generation Failed", msg)
