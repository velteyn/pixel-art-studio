from __future__ import annotations

import logging
import threading
from pathlib import Path

from PIL import Image
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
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

from pixel_studio.gui.error_handler import show_error, show_warning
from pixel_studio.gui.image_utils import pil_to_qimage
from pixel_studio.gui.lora_selector import LoraSelector
from pixel_studio.gui.preview_widget import PreviewWidget

log = logging.getLogger(__name__)


class GenerateWorker(QThread):
    """Run an async function in a dedicated thread with its own event loop.

    Each worker creates a fresh backend client and connects it inside its
    own event loop, so there is no cross-thread httpx state sharing.
    """
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        backend_type: str,
        backend_url: str,
        coro_fn,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()
        self._backend_type = backend_type
        self._backend_url = backend_url
        self._coro_fn = coro_fn
        self._args = args
        self._kwargs = kwargs
        log.debug("[GenerateWorker.__init__] created  QThread id=%s  fn=%s",
                  id(self), coro_fn.__name__ if hasattr(coro_fn, '__name__') else str(coro_fn))

    def run(self) -> None:
        import asyncio
        from pixel_studio.api.webui_client import WebUIClient
        from pixel_studio.api.comfyui_client import ComfyUIClient

        log.debug("[GenerateWorker.run] START  thread=%s  QThread id=%s  fn=%s",
                  threading.current_thread().name, id(self),
                  self._coro_fn.__name__ if hasattr(self._coro_fn, '__name__') else str(self._coro_fn))
        loop = asyncio.new_event_loop()
        log.debug("[GenerateWorker.run] event loop created  id=%s", id(loop))
        try:
            backend = WebUIClient() if self._backend_type == "sd-webui" else ComfyUIClient()
            log.debug("[GenerateWorker.run] backend=%s created", type(backend).__name__)

            log.debug("[GenerateWorker.run] calling backend.connect(%s)", self._backend_url)
            loop.run_until_complete(backend.connect(self._backend_url))
            log.debug("[GenerateWorker.run] backend.connect DONE")

            log.debug("[GenerateWorker.run] calling coro_fn(backend, ...)")
            result = loop.run_until_complete(
                self._coro_fn(backend, *self._args, **self._kwargs)
            )
            log.debug("[GenerateWorker.run] coro_fn DONE  result type=%s", type(result).__name__)
            self.finished.emit(result)
            log.debug("[GenerateWorker.run] finished signal emitted")
        except Exception as e:
            log.debug("[GenerateWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.error.emit(str(e))
            log.debug("[GenerateWorker.run] error signal emitted")
        finally:
            log.debug("[GenerateWorker.run] closing event loop  id=%s", id(loop))
            loop.close()
            log.debug("[GenerateWorker.run] END  QThread id=%s", id(self))


class SnapWorker(QThread):
    """Pixelize/snap an image in a background thread so the GUI stays responsive.

    ``method`` selects the routine:
    - ``"pixelize"`` (default): smart alpha-aware pixelize — background
      cleanup, scale detection, palette from opaque cells, binary alpha.
    - ``"pitch"``: classic pitch-based pixel snap (``pixel_snap_image``).
    """
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, image, k_colors: int = 32, method: str = "pixelize"):
        super().__init__()
        self._image = image
        self._k_colors = k_colors
        self._method = "pitch" if method == "pitch" else "pixelize"

    def run(self):
        log.debug("[SnapWorker.run] START  thread=%s  k_colors=%d  method=%s",
                  threading.current_thread().name, self._k_colors, self._method)
        try:
            if self._method == "pitch":
                from pixel_studio.pipeline.pixel_snap import pixel_snap_image
                result = pixel_snap_image(self._image, k_colors=self._k_colors)
            else:
                from pixel_studio.pipeline.image_pixelize import (
                    has_hard_grid,
                    pixelize_image,
                    remove_background,
                )
                cleaned = remove_background(self._image)
                already_pixel_art = has_hard_grid(cleaned.convert("RGB"))
                native, _scale = pixelize_image(
                    cleaned, colors=self._k_colors,
                    dither=not already_pixel_art,
                )
                result = native.resize(self._image.size, Image.NEAREST)
            log.debug("[SnapWorker.run] DONE  result type=%s", type(result).__name__)
            self.finished.emit(result)
        except Exception as e:
            log.debug("[SnapWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.error.emit(str(e))
        log.debug("[SnapWorker.run] END")


class CharacterPanel(QWidget):
    character_generated = pyqtSignal(object)
    preview_ready = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backend_type: str = "sd-webui"
        self._backend_url: str = ""
        self._controlnet_available: bool = False
        self._output_dir = Path("output/characters")
        self._anchor_image = None
        self._snap_method: str = "pixelize"
        self._workers: list[GenerateWorker] = []

        root_layout = QHBoxLayout(self)
        layout = QVBoxLayout()
        root_layout.addLayout(layout, 1)
        preview_column = QVBoxLayout()
        root_layout.addLayout(preview_column)

        desc_group = QGroupBox("Character Description")
        desc_layout = QVBoxLayout()
        self._desc_input = QTextEdit()
        self._desc_input.setPlaceholderText(
            "Describe your character:\n\n"
            "Example: A knight in shining silver armor with a blue cape, "
            "brown boots, and a round shield. Short brown hair, determined expression."
        )
        self._desc_input.setMaximumHeight(90)
        desc_layout.addWidget(self._desc_input)

        held_row = QHBoxLayout()
        self._held_item_check = QCheckBox("Held item / weapon:")
        self._held_item_check.setChecked(False)
        self._held_item_check.setToolTip(
            "Unchecked: empty hands — held weapons/props are forbidden and weapon "
            "mentions in the description are ignored.\n"
            "Checked: allow the item below and include it in the anchor prompt."
        )
        self._held_item_check.toggled.connect(self._on_held_item_toggled)
        held_row.addWidget(self._held_item_check)
        self._held_item_edit = QLineEdit()
        self._held_item_edit.setPlaceholderText("e.g. m16 rifle")
        self._held_item_edit.setEnabled(False)
        held_row.addWidget(self._held_item_edit)
        desc_layout.addLayout(held_row)

        desc_group.setLayout(desc_layout)
        layout.addWidget(desc_group)

        models_group = QGroupBox("Models")
        models_layout = QFormLayout()

        self._checkpoint_combo = QComboBox()
        self._checkpoint_combo.setMinimumWidth(250)
        models_layout.addRow("Checkpoint:", self._checkpoint_combo)

        self._lora_selector = LoraSelector()
        self._loras_list = self._lora_selector.list_widget  # backwards-compatible alias
        lora_label = QLabel("LoRAs:")
        lora_label.setToolTip("Ctrl/Shift-click the list to select multiple LoRAs (applied at weight 1.0).")
        models_layout.addRow(lora_label, self._lora_selector)

        self._refresh_btn = QPushButton("Refresh Models")
        self._refresh_btn.clicked.connect(self._on_refresh_models)
        models_layout.addRow(self._refresh_btn)

        models_group.setLayout(models_layout)
        layout.addWidget(models_group)

        params_group = QGroupBox("Parameters")
        params_grid = QGridLayout()

        # Row 0: Seed | Steps
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(-1, 999999999)
        self._seed_spin.setValue(-1)
        self._seed_spin.setMaximumWidth(110)
        self._seed_spin.setSpecialValueText("Random")
        self._seed_spin.setToolTip("RNG seed. -1 = random each generation.")
        params_grid.addWidget(QLabel("Seed:"), 0, 0)
        params_grid.addWidget(self._seed_spin, 0, 1)

        self._steps_spin = QSpinBox()
        self._steps_spin.setRange(1, 150)
        self._steps_spin.setValue(25)
        self._steps_spin.setMaximumWidth(80)
        self._steps_spin.setToolTip("Sampling steps. Higher = slower but more refined.")
        params_grid.addWidget(QLabel("Steps:"), 0, 2)
        params_grid.addWidget(self._steps_spin, 0, 3)

        self._cfg_spin = QSpinBox()
        self._cfg_spin.setRange(1, 30)
        self._cfg_spin.setValue(7)
        self._cfg_spin.setMaximumWidth(80)
        self._cfg_spin.setToolTip("CFG scale. Higher = closer to prompt.")
        params_grid.addWidget(QLabel("CFG:"), 0, 4)
        params_grid.addWidget(self._cfg_spin, 0, 5)

        # Row 1: Sampler | Clip | Colors
        self._sampler_combo = QComboBox()
        self._sampler_combo.addItems(["euler", "dpmpp_2m", "ddim", "dpmpp_sde", "uni_pc"])
        self._sampler_combo.setCurrentText("dpmpp_2m")
        self._sampler_combo.setMaximumWidth(110)
        self._sampler_combo.setToolTip("Sampler algorithm (Inzaniak workflow uses dpmpp_2m + karras).")
        params_grid.addWidget(QLabel("Sampler:"), 1, 0)
        params_grid.addWidget(self._sampler_combo, 1, 1)

        self._clip_skip_spin = QSpinBox()
        self._clip_skip_spin.setRange(1, 5)
        self._clip_skip_spin.setValue(1)
        self._clip_skip_spin.setMaximumWidth(80)
        self._clip_skip_spin.setToolTip("Skip last N CLIP layers. Higher = more abstract.")
        params_grid.addWidget(QLabel("Clip:"), 1, 2)
        params_grid.addWidget(self._clip_skip_spin, 1, 3)

        self._colors_spin = QSpinBox()
        self._colors_spin.setRange(2, 256)
        self._colors_spin.setValue(16)
        self._colors_spin.setMaximumWidth(80)
        self._colors_spin.setToolTip(
            "Target palette size for pixel snap quantization (Inzaniak uses 16)."
        )
        params_grid.addWidget(QLabel("Colors:"), 1, 4)
        params_grid.addWidget(self._colors_spin, 1, 5)

        # Row 2: Denoise | Width | Height
        self._denoise_spin = QDoubleSpinBox()
        self._denoise_spin.setRange(0.10, 1.00)
        self._denoise_spin.setValue(0.80)
        self._denoise_spin.setSingleStep(0.05)
        self._denoise_spin.setDecimals(2)
        self._denoise_spin.setMaximumWidth(80)
        self._denoise_spin.setToolTip(
            "Back-view redraw strength for directions. Side profiles automatically use "
            "a higher strength (0.95) so the pose really turns."
        )
        params_grid.addWidget(QLabel("Denoise:"), 2, 0)
        params_grid.addWidget(self._denoise_spin, 2, 1)

        self._width_spin = QSpinBox()
        self._width_spin.setRange(64, 2048)
        self._width_spin.setValue(384)
        self._width_spin.setSingleStep(64)
        self._width_spin.setMaximumWidth(80)
        self._width_spin.setToolTip(
            "First-pass width in pixels. Inzaniak workflow uses 384x768 portrait "
            "for a full-body standing character (upscaled 2.5x in the detail pass)."
        )
        params_grid.addWidget(QLabel("Width:"), 2, 2)
        params_grid.addWidget(self._width_spin, 2, 3)

        self._height_spin = QSpinBox()
        self._height_spin.setRange(64, 2048)
        self._height_spin.setValue(768)
        self._height_spin.setSingleStep(64)
        self._height_spin.setMaximumWidth(80)
        self._height_spin.setToolTip(
            "First-pass height in pixels. Inzaniak workflow uses 384x768 portrait "
            "for a full-body standing character (upscaled 2.5x in the detail pass)."
        )
        params_grid.addWidget(QLabel("Height:"), 2, 4)
        params_grid.addWidget(self._height_spin, 2, 5)

        params_group.setLayout(params_grid)
        layout.addWidget(params_group)

        btn_layout = QGridLayout()
        self._upload_btn = QPushButton("Upload Image")
        self._upload_btn.clicked.connect(self._on_upload_image)
        btn_layout.addWidget(self._upload_btn, 0, 0)

        self._generate_btn = QPushButton("Generate Anchor")
        self._generate_btn.clicked.connect(self._on_generate)
        btn_layout.addWidget(self._generate_btn, 0, 1)

        self._snap_btn = QPushButton("Pixelize Anchor")
        self._snap_btn.clicked.connect(self._on_snap)
        self._snap_btn.setEnabled(False)
        btn_layout.addWidget(self._snap_btn, 1, 0)

        self._generate_dirs_btn = QPushButton("Generate Directions")
        self._generate_dirs_btn.clicked.connect(self._on_generate_directions)
        self._generate_dirs_btn.setEnabled(False)
        btn_layout.addWidget(self._generate_dirs_btn, 1, 1)

        layout.addLayout(btn_layout)

        preview_group = QGroupBox("Anchor Previews")
        preview_layout = QHBoxLayout()
        self._raw_preview = PreviewWidget()
        self._raw_preview.setMinimumSize(150, 240)
        self._snapped_preview = PreviewWidget()
        self._snapped_preview.setMinimumSize(150, 240)

        raw_col = QVBoxLayout()
        raw_col.addWidget(QLabel("Raw"))
        raw_col.addWidget(self._raw_preview)

        snapped_col = QVBoxLayout()
        snapped_col.addWidget(QLabel("Snapped"))
        snapped_col.addWidget(self._snapped_preview)

        preview_layout.addLayout(raw_col)
        preview_layout.addLayout(snapped_col)
        preview_group.setLayout(preview_layout)
        preview_column.addWidget(preview_group)

        dirs_group = QGroupBox("Directions (South is the Snapped Anchor)")
        dirs_layout = QHBoxLayout()
        self._dir_previews: dict[str, PreviewWidget] = {}
        for direction in ("south", "north", "east", "west"):
            col = QVBoxLayout()
            col.addWidget(QLabel(direction.capitalize()))
            pw = PreviewWidget()
            pw.setMinimumSize(70, 130)
            col.addWidget(pw)
            dirs_layout.addLayout(col)
            self._dir_previews[direction] = pw
        dirs_group.setLayout(dirs_layout)
        preview_column.addWidget(dirs_group)
        preview_column.addStretch()

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)
        layout.addStretch()

    def set_backend(self, backend_type: str, backend_url: str) -> None:
        self._backend_type = backend_type
        self._backend_url = backend_url

    def set_controlnet_available(self, available: bool) -> None:
        self._controlnet_available = available

    def _on_held_item_toggled(self, checked: bool) -> None:
        self._held_item_edit.setEnabled(checked)
        if checked:
            self._held_item_edit.setFocus()

    def _held_item_value(self) -> str | None:
        if not self._held_item_check.isChecked():
            return None
        item = self._held_item_edit.text().strip()
        return item or None

    def set_snap_method(self, method: str) -> None:
        self._snap_method = "pitch" if method == "pitch" else "pixelize"
        label = "Classic Pitch Snap" if self._snap_method == "pitch" else "Smart Pixelize"
        self._snap_btn.setToolTip(f"Pixelize anchor using {label}")

    def _on_upload_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Upload Character Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;All Files (*)",
        )
        if not path:
            return

        image = Image.open(path).convert("RGBA")
        self._anchor_image = image

        output_path = self._output_dir / "uploaded-anchor.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)

        qimg = pil_to_qimage(image)
        self._raw_preview.set_image(qimg)

        if hasattr(self, "_snapped_image"):
            del self._snapped_image
        self._snapped_preview.clear()
        for pw in self._dir_previews.values():
            pw.clear()

        self._snap_btn.setEnabled(True)
        self._generate_dirs_btn.setEnabled(False)
        self._status_label.setText(f"Loaded image: {path}")
        self.preview_ready.emit(self._raw_preview)

    def _track_worker(self, worker: GenerateWorker) -> None:
        log.debug("[CharacterPanel._track_worker] tracking QThread id=%s  (total=%d)",
                  id(worker), len(self._workers) + 1)
        self._workers.append(worker)
        worker.finished.connect(lambda _: self._cleanup_worker(worker))
        worker.error.connect(lambda _: self._cleanup_worker(worker))

    def _cleanup_worker(self, worker: GenerateWorker) -> None:
        log.debug("[CharacterPanel._cleanup_worker] cleaning QThread id=%s  (total before=%d)",
                  id(worker), len(self._workers))
        # The worker emits its custom finished/error signal from inside run()
        # before the thread returns — wait for the QThread to stop before
        # dropping the last reference (avoids "QThread destroyed while running").
        try:
            if worker.isRunning():
                worker.wait(2000)
        except RuntimeError:
            pass
        try:
            self._workers.remove(worker)
        except ValueError:
            pass
        log.debug("[CharacterPanel._cleanup_worker] done  (total after=%d)", len(self._workers))

    def _on_refresh_models(self) -> None:
        log.debug("[CharacterPanel._on_refresh_models] CALLED  backend_type=%s  backend_url=%s",
                  self._backend_type, self._backend_url)
        if not self._backend_url:
            show_warning(self, "Settings", "Connect to a backend first")
            return

        self._refresh_btn.setEnabled(False)
        self._status_label.setText("Loading models...")

        log.debug("[CharacterPanel._on_refresh_models] creating GenerateWorker for _refresh_models")
        worker = GenerateWorker(self._backend_type, self._backend_url, _refresh_models)
        worker.finished.connect(self._on_models_refreshed)
        worker.error.connect(self._on_refresh_error)
        self._track_worker(worker)
        log.debug("[CharacterPanel._on_refresh_models] starting worker")
        worker.start()
        log.debug("[CharacterPanel._on_refresh_models] worker started, returning")

    def _on_models_refreshed(self, result) -> None:
        log.debug("[CharacterPanel._on_models_refreshed] CALLED  result type=%s", type(result).__name__)
        checkpoints, loras = result
        log.debug("[CharacterPanel._on_models_refreshed] checkpoints=%d  loras=%d", len(checkpoints), len(loras))
        self._checkpoint_combo.clear()
        for cp in checkpoints:
            self._checkpoint_combo.addItem(cp.name, cp.name)

        self._lora_selector.set_loras([lora.name for lora in loras])

        self._refresh_btn.setEnabled(True)
        self._status_label.setText(f"Loaded {len(checkpoints)} checkpoints, {len(loras)} LoRAs")
        log.debug("[CharacterPanel._on_models_refreshed] DONE")

    def _on_refresh_error(self, msg: str) -> None:
        log.debug("[CharacterPanel._on_refresh_error] msg=%s", msg)
        self._refresh_btn.setEnabled(True)
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Model Loading Failed", msg)

    def _on_generate(self) -> None:
        if not self._backend_url:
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
        selected_loras = self._lora_selector.selected_loras()

        worker = GenerateWorker(
            self._backend_type, self._backend_url,
            generate_anchor, desc, self._output_dir,
            checkpoint=checkpoint,
            loras=selected_loras,
            seed=self._seed_spin.value(),
            steps=self._steps_spin.value(),
            cfg_scale=float(self._cfg_spin.value()),
            sampler=self._sampler_combo.currentText(),
            clip_skip=self._clip_skip_spin.value(),
            width=self._width_spin.value(),
            height=self._height_spin.value(),
            held_item=self._held_item_value(),
        )
        worker.finished.connect(self._on_anchor_generated)
        worker.error.connect(self._on_error)
        self._track_worker(worker)
        worker.start()

    def _on_anchor_generated(self, image) -> None:
        self._anchor_image = image
        self._generate_btn.setEnabled(True)
        self._snap_btn.setEnabled(True)
        self._generate_dirs_btn.setEnabled(False)
        self._status_label.setText("Anchor generated")

        qimg = pil_to_qimage(image)
        self._raw_preview.set_image(qimg)

        # A new raw anchor invalidates any previous pixelized/direction previews.
        if hasattr(self, "_snapped_image"):
            del self._snapped_image
        self._snapped_preview.clear()
        for pw in self._dir_previews.values():
            pw.clear()

        self.preview_ready.emit(self._raw_preview)

    def _on_snap(self) -> None:
        if self._anchor_image is None:
            show_warning(self, "Input", "Generate an anchor first")
            return

        self._snap_btn.setEnabled(False)
        self._generate_dirs_btn.setEnabled(False)
        self._status_label.setText("Pixelizing... (this may take a moment)")

        worker = SnapWorker(
            self._anchor_image, k_colors=self._colors_spin.value(),
            method=self._snap_method,
        )
        worker.finished.connect(self._on_snap_done)
        worker.error.connect(self._on_snap_error)
        self._track_worker(worker)
        worker.start()

    def _on_generate_directions(self) -> None:
        if not self._backend_url:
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
        selected_loras = self._lora_selector.selected_loras()

        worker = GenerateWorker(
            self._backend_type, self._backend_url,
            generate_directions, self._snapped_image, self._output_dir / "directions",
            checkpoint=checkpoint,
            loras=selected_loras,
            seed=self._seed_spin.value(),
            strength=self._denoise_spin.value(),
            steps=self._steps_spin.value(),
            cfg_scale=float(self._cfg_spin.value()),
            sampler=self._sampler_combo.currentText(),
            clip_skip=self._clip_skip_spin.value(),
            controlnet_available=self._controlnet_available,
            description=self._desc_input.toPlainText().strip(),
            held_item=self._held_item_value(),
        )
        worker.finished.connect(self._on_directions_generated)
        worker.error.connect(self._on_error)
        self._track_worker(worker)
        worker.start()

    def _on_directions_generated(self, directions: dict) -> None:
        self._generate_dirs_btn.setEnabled(True)
        self._status_label.setText(f"Generated {len(directions)} directions")

        for direction, img in directions.items():
            if direction in self._dir_previews:
                qimg = pil_to_qimage(img)
                self._dir_previews[direction].set_image(qimg)

        self.character_generated.emit(self._snapped_image)

    def _set_generate_buttons_enabled(self, enabled: bool) -> None:
        self._generate_btn.setEnabled(enabled)
        self._snap_btn.setEnabled(enabled and self._anchor_image is not None)
        self._generate_dirs_btn.setEnabled(enabled and hasattr(self, "_snapped_image"))

    def _on_error(self, msg: str) -> None:
        self._generate_btn.setEnabled(True)
        self._snap_btn.setEnabled(self._anchor_image is not None)
        self._generate_dirs_btn.setEnabled(hasattr(self, "_snapped_image"))
        hint = ""
        if "no image generated" in msg.lower():
            hint = "\n\nHint: Try increasing Steps or changing Sampler."
        elif "timed out" in msg.lower() or "timeout" in msg.lower():
            hint = f"\n\nHint: Try reducing Steps ({self._steps_spin.value()} → {max(5, self._steps_spin.value() - 10)}) or reducing Width×Height."
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Generation Failed", msg + hint)

    def _on_snap_done(self, snapped) -> None:
        log.debug("[CharacterPanel._on_snap_done] CALLED")
        self._snapped_image = snapped
        self._snap_btn.setEnabled(True)
        self._generate_dirs_btn.setEnabled(True)

        output_path = self._output_dir / "south-anchor-snapped.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        snapped.save(output_path)
        log.debug("[CharacterPanel._on_snap_done] saved snapped anchor to %s", output_path)

        self._status_label.setText(f"Pixelized - saved to {output_path}")

        qimg = pil_to_qimage(snapped)
        self._snapped_preview.set_image(qimg)

        if "south" in self._dir_previews:
            self._dir_previews["south"].set_image(qimg)
        self.preview_ready.emit(self._snapped_preview)

    def _on_snap_error(self, msg: str) -> None:
        log.debug("[CharacterPanel._on_snap_error] msg=%s", msg)
        self._snap_btn.setEnabled(True)
        hint = ""
        if "allocate" in msg.lower() or "memory" in msg.lower() or "oom" in msg.lower():
            current = self._colors_spin.value()
            hint = f"\n\nHint: Try reducing Colors ({current} → {max(2, current // 2)}) or reducing image dimensions."
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Pixel Snap Failed", msg + hint)


# ── Module-level async functions (not methods) ──────────────────────────
# These are passed to GenerateWorker and run in a worker thread with
# a fresh backend client, so they must NOT reference any Qt widgets.

async def _refresh_models(backend):
    checkpoints = await backend.list_checkpoints()
    loras = await backend.list_loras()
    return checkpoints, loras
