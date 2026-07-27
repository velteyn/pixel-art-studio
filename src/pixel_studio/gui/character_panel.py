from __future__ import annotations

import logging
import threading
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

from pixel_studio.gui.error_handler import show_error, show_warning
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


class CharacterPanel(QWidget):
    character_generated = pyqtSignal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backend_type: str = "sd-webui"
        self._backend_url: str = ""
        self._output_dir = Path("output/characters")
        self._anchor_image = None
        self._workers: list[GenerateWorker] = []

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

    def set_backend(self, backend_type: str, backend_url: str) -> None:
        self._backend_type = backend_type
        self._backend_url = backend_url

    def _track_worker(self, worker: GenerateWorker) -> None:
        log.debug("[CharacterPanel._track_worker] tracking QThread id=%s  (total=%d)",
                  id(worker), len(self._workers) + 1)
        self._workers.append(worker)
        worker.finished.connect(lambda _: self._cleanup_worker(worker))
        worker.error.connect(lambda _: self._cleanup_worker(worker))

    def _cleanup_worker(self, worker: GenerateWorker) -> None:
        log.debug("[CharacterPanel._cleanup_worker] cleaning QThread id=%s  (total before=%d)",
                  id(worker), len(self._workers))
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
            self._checkpoint_combo.addItem(cp.name, cp.filename)

        self._loras_list.clear()
        for lora in loras:
            self._loras_list.addItem(lora.name)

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
        selected_loras = [(item.text(), 0.8) for item in self._loras_list.selectedItems()]
        seed = self._seed_spin.value()

        worker = GenerateWorker(
            self._backend_type, self._backend_url,
            generate_anchor, desc, self._output_dir,
            checkpoint=checkpoint, loras=selected_loras, seed=seed,
        )
        worker.finished.connect(self._on_anchor_generated)
        worker.error.connect(self._on_error)
        self._track_worker(worker)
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
        selected_loras = [(item.text(), 0.8) for item in self._loras_list.selectedItems()]
        seed = self._seed_spin.value()

        worker = GenerateWorker(
            self._backend_type, self._backend_url,
            generate_directions, self._snapped_image, self._output_dir / "directions",
            checkpoint=checkpoint, loras=selected_loras, seed=seed,
        )
        worker.finished.connect(self._on_directions_generated)
        worker.error.connect(self._on_error)
        self._track_worker(worker)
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


# ── Module-level async functions (not methods) ──────────────────────────
# These are passed to GenerateWorker and run in a worker thread with
# a fresh backend client, so they must NOT reference any Qt widgets.

async def _refresh_models(backend):
    checkpoints = await backend.list_checkpoints()
    loras = await backend.list_loras()
    return checkpoints, loras
