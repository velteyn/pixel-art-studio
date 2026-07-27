from __future__ import annotations

import logging
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QFormLayout,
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
from pixel_studio.gui.preview_widget import PreviewWidget
from pixel_studio.pipeline.pose_gen import POSE_PRESETS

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


class AnimationPanel(QWidget):
    frames_ready = pyqtSignal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._backend_type: str = "sd-webui"
        self._backend_url: str = ""
        self._anchor_image = None
        self._output_dir = Path("output/animations")
        self._pose_boards: dict = {}
        self._recovered_frames: dict[str, list] = {}
        self._aligned_frames: dict[str, list] = {}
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
        params_layout = QFormLayout()

        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(-1, 999999999)
        self._seed_spin.setValue(-1)
        self._seed_spin.setSpecialValueText("Random")
        params_layout.addRow("Seed:", self._seed_spin)

        self._strength_slider = QSlider(Qt.Orientation.Horizontal)
        self._strength_slider.setRange(10, 100)
        self._strength_slider.setValue(70)
        self._strength_label = QLabel("0.70")
        self._strength_slider.valueChanged.connect(
            lambda v: self._strength_label.setText(f"{v/100:.2f}")
        )
        str_layout = QHBoxLayout()
        str_layout.addWidget(self._strength_slider)
        str_layout.addWidget(self._strength_label)
        params_layout.addRow("Denoise Strength:", str_layout)

        params_group.setLayout(params_layout)
        layout.addWidget(params_group)

        btn_layout = QHBoxLayout()
        self._generate_btn = QPushButton("Generate Pose Boards")
        self._generate_btn.clicked.connect(self._on_generate)
        btn_layout.addWidget(self._generate_btn)

        self._recover_btn = QPushButton("Recover Frames")
        self._recover_btn.clicked.connect(self._on_recover)
        self._recover_btn.setEnabled(False)
        btn_layout.addWidget(self._recover_btn)

        self._snap_btn = QPushButton("Snap All Frames")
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

        self._set_action_buttons_enabled(False, False, False, False)
        self._status_label.setText("Generating pose boards...")

        from pixel_studio.pipeline.pose_gen import generate_pose_boards

        seed = self._seed_spin.value()

        worker = GenerateWorker(
            self._backend_type, self._backend_url,
            generate_pose_boards, self._anchor_image, self._output_dir,
            actions=actions, seed=seed,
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
        self._status_label.setText("Pixel snapping all frames...")

        from pixel_studio.pipeline.pixel_snap import pixel_snap_image

        for action, frames in self._recovered_frames.items():
            snapped_frames = []
            for i, frame in enumerate(frames):
                snapped = pixel_snap_image(frame, target_size=(256, 256))
                out_dir = self._output_dir / action / "snapped"
                out_dir.mkdir(parents=True, exist_ok=True)
                snapped.save(out_dir / f"{action}_snapped_{i:03d}.png")
                snapped_frames.append(snapped)
            self._recovered_frames[action] = snapped_frames

        self._set_action_buttons_enabled(True, True, True, True)
        self._status_label.setText("All frames snapped")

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
                    qimg = QImage(
                        frame.tobytes("raw", "RGBA"),
                        frame.width, frame.height,
                        QImage.Format.Format_RGBA8888,
                    )
                    self._preview.set_image(qimg)
                    return

    def _preview_board(self, action: str) -> None:
        if action in self._pose_boards:
            board = self._pose_boards[action]
            qimg = QImage(
                board.tobytes("raw", "RGBA"),
                board.width, board.height,
                QImage.Format.Format_RGBA8888,
            )
            self._preview.set_image(qimg)

    def _on_error(self, msg: str) -> None:
        self._set_action_buttons_enabled(True, bool(self._pose_boards), bool(self._recovered_frames), bool(self._recovered_frames))
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Generation Failed", msg)
