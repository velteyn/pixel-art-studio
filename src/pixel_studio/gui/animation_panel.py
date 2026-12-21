from __future__ import annotations

import logging
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from pixel_studio.gui.error_handler import show_error, show_warning
from pixel_studio.gui.image_utils import pil_to_qimage
from pixel_studio.gui.preview_widget import PreviewWidget
from pixel_studio.pipeline.pose_asset_library import PoseRegistry
from pixel_studio.pipeline.pose_gen import POSE_PRESETS

log = logging.getLogger(__name__)


class SnapAllWorker(QThread):
    """Pixelize all recovered frames in a background thread.

    ``method`` selects the routine: ``"pixelize"`` (smart alpha-aware
    pixelize, default) or ``"pitch"`` (classic pitch-based pixel snap).
    """
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, recovered_frames, output_dir, k_colors: int = 32, method: str = "pixelize"):
        super().__init__()
        self._recovered_frames = recovered_frames
        self._output_dir = output_dir
        self._k_colors = k_colors
        self._method = "pitch" if method == "pitch" else "pixelize"

    def run(self):
        log.debug("[SnapAllWorker.run] START  thread=%s  k_colors=%d  method=%s",
                  threading.current_thread().name, self._k_colors, self._method)
        try:
            from PIL import Image
            if self._method == "pitch":
                from pixel_studio.pipeline.pixel_snap import pixel_snap_image
            else:
                from pixel_studio.pipeline.image_pixelize import (
                    has_hard_grid,
                    pixelize_image,
                    remove_background,
                )

            result = {}
            for action, frames in self._recovered_frames.items():
                snapped_frames = []
                for i, frame in enumerate(frames):
                    log.debug("[SnapAllWorker.run] pixelizing %s frame %d", action, i)
                    if self._method == "pitch":
                        snapped = pixel_snap_image(
                            frame, k_colors=self._k_colors, target_size=(256, 256)
                        )
                    else:
                        cleaned = remove_background(frame)
                        already_pixel_art = has_hard_grid(cleaned.convert("RGB"))
                        native, _scale = pixelize_image(
                            cleaned, colors=self._k_colors,
                            dither=not already_pixel_art,
                        )
                        snapped = native.resize((256, 256), Image.NEAREST)
                    out_dir = self._output_dir / action / "snapped"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    snapped.save(out_dir / f"{action}_snapped_{i:03d}.png")
                    snapped_frames.append(snapped)
                result[action] = snapped_frames
            log.debug("[SnapAllWorker.run] DONE")
            self.finished.emit(result)
        except Exception as e:
            log.debug("[SnapAllWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.error.emit(str(e))
        log.debug("[SnapAllWorker.run] END")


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


class AnimationPanel(QWidget):
    frames_ready = pyqtSignal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backend_type: str = "sd-webui"
        self._backend_url: str = ""
        self._controlnet_available: bool = False
        self._pose_registry: PoseRegistry | None = None
        self._anchor_image = None
        self._output_dir = Path("output/animations")
        self._pose_boards: dict = {}
        self._recovered_frames: dict[str, list] = {}
        self._aligned_frames: dict[str, list] = {}
        self._snap_method: str = "pixelize"
        self._workers: list[GenerateWorker] = []

        layout = QVBoxLayout(self)

        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout()

        self._actions_list = QListWidget()
        self._actions_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        for action, preset in POSE_PRESETS.items():
            self._actions_list.addItem(f"{action} ({preset['frames']} frames)")
        self._actions_list.setMaximumHeight(150)
        actions_layout.addWidget(self._actions_list)

        actions_group.setLayout(actions_layout)
        layout.addWidget(actions_group)

        params_group = QGroupBox("Parameters")
        params_grid = QGridLayout()

        # Row 0: Seed | Steps | CFG
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(-1, 999999999)
        self._seed_spin.setValue(-1)
        self._seed_spin.setSpecialValueText("Random")
        self._seed_spin.setToolTip("RNG seed. -1 = random each generation.")
        params_grid.addWidget(QLabel("Seed:"), 0, 0)
        params_grid.addWidget(self._seed_spin, 0, 1)

        self._steps_spin = QSpinBox()
        self._steps_spin.setRange(1, 150)
        self._steps_spin.setValue(30)
        self._steps_spin.setToolTip("Sampling steps. Higher = slower but more refined.")
        params_grid.addWidget(QLabel("Steps:"), 0, 2)
        params_grid.addWidget(self._steps_spin, 0, 3)

        self._cfg_spin = QSpinBox()
        self._cfg_spin.setRange(1, 30)
        self._cfg_spin.setValue(7)
        self._cfg_spin.setToolTip("CFG scale. Higher = closer to prompt.")
        params_grid.addWidget(QLabel("CFG:"), 0, 4)
        params_grid.addWidget(self._cfg_spin, 0, 5)

        # Row 1: Sampler | Clip Skip | Colors
        self._sampler_combo = QComboBox()
        self._sampler_combo.addItems(["euler", "dpmpp_2m", "ddim", "dpmpp_sde", "uni_pc"])
        self._sampler_combo.setToolTip("Sampler algorithm.")
        params_grid.addWidget(QLabel("Sampler:"), 1, 0)
        params_grid.addWidget(self._sampler_combo, 1, 1)

        self._clip_skip_spin = QSpinBox()
        self._clip_skip_spin.setRange(1, 5)
        self._clip_skip_spin.setValue(1)
        self._clip_skip_spin.setToolTip("Skip last N CLIP layers. Higher = more abstract.")
        params_grid.addWidget(QLabel("Clip Skip:"), 1, 2)
        params_grid.addWidget(self._clip_skip_spin, 1, 3)

        self._colors_spin = QSpinBox()
        self._colors_spin.setRange(2, 256)
        self._colors_spin.setValue(32)
        self._colors_spin.setToolTip("Target palette size for pixel snap quantization.")
        params_grid.addWidget(QLabel("Colors:"), 1, 4)
        params_grid.addWidget(self._colors_spin, 1, 5)

        # Row 2: Denoise | Width | Height
        self._denoise_spin = QDoubleSpinBox()
        self._denoise_spin.setRange(0.10, 1.00)
        self._denoise_spin.setValue(0.70)
        self._denoise_spin.setSingleStep(0.05)
        self._denoise_spin.setDecimals(2)
        self._denoise_spin.setToolTip("Denoise strength for img2img (pose boards).")
        params_grid.addWidget(QLabel("Denoise:"), 2, 0)
        params_grid.addWidget(self._denoise_spin, 2, 1)

        self._width_spin = QSpinBox()
        self._width_spin.setRange(64, 2048)
        self._width_spin.setValue(2048)
        self._width_spin.setSingleStep(64)
        self._width_spin.setToolTip("Pose board width in pixels.")
        params_grid.addWidget(QLabel("Width:"), 2, 2)
        params_grid.addWidget(self._width_spin, 2, 3)

        self._height_spin = QSpinBox()
        self._height_spin.setRange(64, 2048)
        self._height_spin.setValue(1536)
        self._height_spin.setSingleStep(64)
        self._height_spin.setToolTip("Pose board height in pixels.")
        params_grid.addWidget(QLabel("Height:"), 2, 4)
        params_grid.addWidget(self._height_spin, 2, 5)

        params_group.setLayout(params_grid)
        layout.addWidget(params_group)

        btn_layout = QHBoxLayout()
        self._generate_btn = QPushButton("Generate Pose Boards")
        self._generate_btn.clicked.connect(self._on_generate)
        btn_layout.addWidget(self._generate_btn)

        self._recover_btn = QPushButton("Recover Frames")
        self._recover_btn.clicked.connect(self._on_recover)
        self._recover_btn.setEnabled(False)
        btn_layout.addWidget(self._recover_btn)

        self._snap_btn = QPushButton("Pixelize All Frames")
        self._snap_btn.clicked.connect(self._on_snap_all)
        self._snap_btn.setEnabled(False)
        btn_layout.addWidget(self._snap_btn)

        self._align_btn = QPushButton("Align Frames")
        self._align_btn.clicked.connect(self._on_align)
        self._align_btn.setEnabled(False)
        btn_layout.addWidget(self._align_btn)

        layout.addLayout(btn_layout)

        self._preview = PreviewWidget()
        self._preview.setMinimumHeight(300)
        layout.addWidget(self._preview)

        self._frame_list = QListWidget()
        self._frame_list.setMaximumHeight(100)
        self._frame_list.currentRowChanged.connect(self._on_frame_selected)
        layout.addWidget(self._frame_list)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

    def set_backend(self, backend_type: str, backend_url: str) -> None:
        self._backend_type = backend_type
        self._backend_url = backend_url
        self._pose_registry = PoseRegistry("poses")

    def set_controlnet_available(self, available: bool) -> None:
        self._controlnet_available = available

    def set_snap_method(self, method: str) -> None:
        self._snap_method = "pitch" if method == "pitch" else "pixelize"
        label = "Classic Pitch Snap" if self._snap_method == "pitch" else "Smart Pixelize"
        self._snap_btn.setToolTip(f"Pixelize all frames using {label}")

    def set_anchor(self, anchor_image) -> None:
        self._anchor_image = anchor_image

    def _track_worker(self, worker: GenerateWorker) -> None:
        log.debug("[AnimationPanel._track_worker] tracking QThread id=%s  (total=%d)",
                  id(worker), len(self._workers) + 1)
        self._workers.append(worker)
        worker.finished.connect(lambda _: self._cleanup_worker(worker))
        worker.error.connect(lambda _: self._cleanup_worker(worker))

    def _cleanup_worker(self, worker: GenerateWorker) -> None:
        log.debug("[AnimationPanel._cleanup_worker] cleaning QThread id=%s  (total before=%d)",
                  id(worker), len(self._workers))
        # Wait for the QThread to actually stop before dropping the reference.
        try:
            if worker.isRunning():
                worker.wait(2000)
        except RuntimeError:
            pass
        try:
            self._workers.remove(worker)
        except ValueError:
            pass
        log.debug("[AnimationPanel._cleanup_worker] done  (total after=%d)", len(self._workers))

    def _set_action_buttons_enabled(self, gen: bool, recover: bool, snap: bool, align: bool) -> None:
        self._generate_btn.setEnabled(gen)
        self._recover_btn.setEnabled(recover)
        self._snap_btn.setEnabled(snap)
        self._align_btn.setEnabled(align)

    def _on_generate(self) -> None:
        if not self._backend_url:
            show_warning(self, "Settings", "Connect to a backend first")
            return

        if self._anchor_image is None:
            show_warning(self, "Input", "Generate a character anchor first")
            return

        selected = self._actions_list.selectedItems()
        if not selected:
            show_warning(self, "Input", "Select at least one action")
            return

        actions = [item.text().split(" (")[0] for item in selected]

        openpose_frames = None
        depth_frames = None
        if self._pose_registry is not None:
            for action in actions:
                if self._pose_registry.has_action(action):
                    op_frames = self._pose_registry.get_frame_paths(action, "openpose")
                    dp_frames = self._pose_registry.get_frame_paths(action, "depth")
                    if len(op_frames) > 0 and len(dp_frames) > 0:
                        openpose_frames = op_frames
                        depth_frames = dp_frames
                        break

        self._set_action_buttons_enabled(False, False, False, False)
        self._status_label.setText("Generating pose boards...")

        from pixel_studio.pipeline.pose_gen import generate_pose_boards

        worker = GenerateWorker(
            self._backend_type, self._backend_url,
            generate_pose_boards, self._anchor_image, self._output_dir,
            actions=actions,
            seed=self._seed_spin.value(),
            strength=self._denoise_spin.value(),
            steps=self._steps_spin.value(),
            cfg_scale=float(self._cfg_spin.value()),
            sampler=self._sampler_combo.currentText(),
            clip_skip=self._clip_skip_spin.value(),
            canvas_w=self._width_spin.value(),
            canvas_h=self._height_spin.value(),
            controlnet_available=self._controlnet_available,
            openpose_frames=openpose_frames,
            depth_frames=depth_frames,
        )
        worker.finished.connect(self._on_boards_generated)
        worker.error.connect(self._on_error)
        self._track_worker(worker)
        worker.start()

    def _on_boards_generated(self, boards: dict) -> None:
        self._pose_boards = boards
        self._set_action_buttons_enabled(True, True, False, False)
        self._status_label.setText(f"Generated {len(boards)} pose boards")

        self._preview_board(list(boards.keys())[0])

    def _on_recover(self) -> None:
        if not self._pose_boards:
            show_warning(self, "Input", "Generate pose boards first")
            return

        self._set_action_buttons_enabled(False, False, False, False)
        self._status_label.setText("Recovering frames...")

        from pixel_studio.pipeline.frame_recovery import recover_frames
        from pixel_studio.pipeline.pose_gen import POSE_PRESETS

        for action, board in self._pose_boards.items():
            n = POSE_PRESETS.get(action, {}).get("frames", 8)
            out_dir = self._output_dir / action / "frames"
            frames = recover_frames(board, out_dir, action_name=action, expected_frames=n)
            self._recovered_frames[action] = frames

        self._set_action_buttons_enabled(True, True, True, False)
        self._status_label.setText("Frames recovered")

        self._frame_list.clear()
        for action, frames in self._recovered_frames.items():
            for i, f in enumerate(frames):
                self._frame_list.addItem(f"{action}_frame_{i:03d}")

    def _on_snap_all(self) -> None:
        if not self._recovered_frames:
            show_warning(self, "Input", "Recover frames first")
            return

        self._set_action_buttons_enabled(False, False, False, False)
        self._status_label.setText("Pixelizing all frames... (this may take a moment)")

        worker = SnapAllWorker(
            self._recovered_frames, self._output_dir,
            k_colors=self._colors_spin.value(), method=self._snap_method,
        )
        worker.finished.connect(self._on_snap_all_done)
        worker.error.connect(self._on_snap_all_error)
        self._track_worker(worker)
        worker.start()

    def _on_snap_all_done(self, snapped: dict) -> None:
        log.debug("[AnimationPanel._on_snap_all_done] CALLED")
        self._recovered_frames = snapped
        self._set_action_buttons_enabled(True, True, True, True)
        self._status_label.setText("All frames pixelized")

    def _on_snap_all_error(self, msg: str) -> None:
        log.debug("[AnimationPanel._on_snap_all_error] msg=%s", msg)
        self._set_action_buttons_enabled(True, True, True, False)
        hint = ""
        if "allocate" in msg.lower() or "memory" in msg.lower() or "oom" in msg.lower():
            current = self._colors_spin.value()
            hint = f"\n\nHint: Try reducing Colors ({current} → {max(2, current // 2)}) or reducing image dimensions."
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Pixelize Failed", msg + hint)

    def _on_align(self) -> None:
        if not self._recovered_frames:
            show_warning(self, "Input", "Snap frames first")
            return

        self._set_action_buttons_enabled(False, False, False, False)
        self._status_label.setText("Aligning frames...")

        from pixel_studio.pipeline.frame_align import align_frames

        for action, frames in self._recovered_frames.items():
            out_dir = self._output_dir / action / "aligned"
            aligned = align_frames(frames, out_dir, action_name=action)
            self._aligned_frames[action] = aligned

        self._set_action_buttons_enabled(True, True, True, True)
        self._status_label.setText("Frames aligned")
        self.frames_ready.emit(list(self._aligned_frames.values())[0] if self._aligned_frames else [])

        self._frame_list.clear()
        for action, frames in self._aligned_frames.items():
            for i, f in enumerate(frames):
                self._frame_list.addItem(f"{action}_aligned_{i:03d}")

    def _on_frame_selected(self, row: int) -> None:
        if row < 0:
            return

        item = self._frame_list.item(row)
        if not item:
            return

        text = item.text()
        for action, frames in self._aligned_frames.items():
            for i, frame in enumerate(frames):
                if text == f"{action}_aligned_{i:03d}":
                    qimg = pil_to_qimage(frame)
                    self._preview.set_image(qimg)
                    return

    def _preview_board(self, action: str) -> None:
        if action in self._pose_boards:
            board = self._pose_boards[action]
            qimg = pil_to_qimage(board)
            self._preview.set_image(qimg)

    def _on_error(self, msg: str) -> None:
        self._set_action_buttons_enabled(True, bool(self._pose_boards), bool(self._recovered_frames), bool(self._recovered_frames))
        hint = ""
        if "no image generated" in msg.lower():
            hint = "\n\nHint: Try increasing Steps or changing Sampler."
        elif "timed out" in msg.lower() or "timeout" in msg.lower():
            hint = f"\n\nHint: Try reducing Steps ({self._steps_spin.value()} → {max(5, self._steps_spin.value() - 10)}) or reducing Width×Height."
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Generation Failed", msg + hint)
