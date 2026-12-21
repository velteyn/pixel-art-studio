"""Import Poses dialog — one-time tool to slice sprite sheets into individual frames."""
from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from pixel_studio.gui.error_handler import show_error, show_warning
from pixel_studio.gui.image_utils import pil_to_qimage
from pixel_studio.gui.preview_widget import PreviewWidget

log = logging.getLogger(__name__)

POSES_DIR = Path("poses")


def _find_paired_files(directory: Path) -> list[tuple[Path, Path | None]]:
    openpose_suffixes = ("OpenPose", "openpose", "OP", "op")
    depth_suffixes = ("Depth", "depth", "DP", "dp")

    all_pngs = list(directory.glob("*.png"))
    if not all_pngs:
        return []

    op_files = []
    dp_files = []
    for p in all_pngs:
        name_lower = p.stem.lower()
        if any(s.lower() in name_lower for s in openpose_suffixes):
            op_files.append(p)
        elif any(s.lower() in name_lower for s in depth_suffixes):
            dp_files.append(p)

    if op_files:
        paired = []
        for op in op_files:
            op_name = op.stem.lower()
            matched_dp = None
            for dp in dp_files:
                dp_name = dp.stem.lower()
                op_core = op_name
                for s in openpose_suffixes:
                    op_core = op_core.replace(s.lower(), "")
                dp_core = dp_name
                for s in depth_suffixes:
                    dp_core = dp_core.replace(s.lower(), "")
                if op_core.strip("_- ") == dp_core.strip("_- "):
                    matched_dp = dp
                    break
            paired.append((op, matched_dp))
        return paired

    return [(p, None) for p in all_pngs]


class DetectWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, op_path: str, dp_path: str, min_size: int):
        super().__init__()
        self._op_path = op_path
        self._dp_path = dp_path
        self._min_size = min_size

    def run(self):
        log.debug("[DetectWorker.run] START  thread=%s", threading.current_thread().name)
        try:
            from pixel_studio.pipeline.pose_splitter import split_sprite_sheet_from_path

            op_frames = split_sprite_sheet_from_path(self._op_path, min_size=self._min_size)
            dp_frames = split_sprite_sheet_from_path(self._dp_path, min_size=self._min_size) if self._dp_path else []

            self.finished.emit((op_frames, dp_frames))
        except Exception as e:
            log.debug("[DetectWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.error.emit(str(e))
        log.debug("[DetectWorker.run] END")


class AnimWorkshopDetectWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, directory: str):
        super().__init__()
        self._directory = directory

    def run(self):
        log.debug("[AnimWorkshopDetectWorker.run] START  thread=%s", threading.current_thread().name)
        try:
            paired = _find_paired_files(Path(self._directory))
            results = []
            for op_path, dp_path in paired:
                op_name = op_path.stem
                results.append({
                    "name": op_name,
                    "openpose": op_path,
                    "depth": dp_path,
                })
            self.finished.emit(results)
        except Exception as e:
            log.debug("[AnimWorkshopDetectWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.error.emit(str(e))
        log.debug("[AnimWorkshopDetectWorker.run] END")


class ImportPosesDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Poses")
        self.setMinimumSize(800, 600)
        self._op_frames: list = []
        self._dp_frames: list = []
        self._worker: DetectWorker | None = None
        self._aw_worker: AnimWorkshopDetectWorker | None = None
        self._aw_results: list = []

        layout = QVBoxLayout(self)

        mode_group = QGroupBox("Import Mode")
        mode_layout = QHBoxLayout()
        mode_layout.addWidget(QLabel("Mode:"))
        self._mode_combo = QComboBox()
        self._mode_combo.addItems(["Sprite Sheet (manual)", "anim_workshop directory"])
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_layout.addWidget(self._mode_combo)
        mode_layout.addStretch()
        mode_group.setLayout(mode_layout)
        layout.addWidget(mode_group)

        self._sprite_sheet_widget = QWidget()
        ss_layout = QVBoxLayout(self._sprite_sheet_widget)
        ss_layout.setContentsMargins(0, 0, 0, 0)

        files_group = QGroupBox("Sprite Sheets")
        files_layout = QVBoxLayout()

        op_row = QHBoxLayout()
        op_row.addWidget(QLabel("OpenPose:"))
        self._op_path_edit = QLineEdit()
        self._op_path_edit.setPlaceholderText("Path to OpenPose sprite sheet PNG...")
        op_row.addWidget(self._op_path_edit)
        self._op_browse_btn = QPushButton("Browse")
        self._op_browse_btn.clicked.connect(self._browse_openpose)
        op_row.addWidget(self._op_browse_btn)
        files_layout.addLayout(op_row)

        dp_row = QHBoxLayout()
        dp_row.addWidget(QLabel("Depth:"))
        self._dp_path_edit = QLineEdit()
        self._dp_path_edit.setPlaceholderText("Path to Depth sprite sheet PNG (optional)...")
        dp_row.addWidget(self._dp_path_edit)
        self._dp_browse_btn = QPushButton("Browse")
        self._dp_browse_btn.clicked.connect(self._browse_depth)
        dp_row.addWidget(self._dp_browse_btn)
        files_layout.addLayout(dp_row)

        files_group.setLayout(files_layout)
        ss_layout.addWidget(files_group)

        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("Min component size:"))
        self._min_size_spin = QSpinBox()
        self._min_size_spin.setRange(5, 200)
        self._min_size_spin.setValue(10)
        self._min_size_spin.setToolTip("Ignore content blobs smaller than this (px)")
        settings_row.addWidget(self._min_size_spin)
        settings_row.addStretch()
        settings_row.addWidget(QLabel("Output folder name:"))
        self._folder_name_edit = QLineEdit("my_pose")
        self._folder_name_edit.setMinimumWidth(200)
        settings_row.addWidget(self._folder_name_edit)
        ss_layout.addLayout(settings_row)

        btn_row = QHBoxLayout()
        self._detect_btn = QPushButton("Detect Poses")
        self._detect_btn.clicked.connect(self._on_detect)
        btn_row.addWidget(self._detect_btn)

        self._import_btn = QPushButton("Import")
        self._import_btn.setEnabled(False)
        self._import_btn.clicked.connect(self._on_import)
        btn_row.addWidget(self._import_btn)
        ss_layout.addLayout(btn_row)

        self._anim_workshop_widget = QWidget()
        aw_layout = QVBoxLayout(self._anim_workshop_widget)
        aw_layout.setContentsMargins(0, 0, 0, 0)

        aw_files_group = QGroupBox("anim_workshop Directory")
        aw_files_layout = QHBoxLayout()
        aw_files_layout.addWidget(QLabel("Directory:"))
        self._aw_path_edit = QLineEdit()
        self._aw_path_edit.setPlaceholderText("Path to poses/ControlnetReferences/ directory...")
        aw_files_layout.addWidget(self._aw_path_edit)
        self._aw_browse_btn = QPushButton("Browse")
        self._aw_browse_btn.clicked.connect(self._browse_anim_workshop)
        aw_files_layout.addWidget(self._aw_browse_btn)
        aw_files_group.setLayout(aw_files_layout)
        aw_layout.addWidget(aw_files_group)

        aw_btn_row = QHBoxLayout()
        self._aw_detect_btn = QPushButton("Scan Directory")
        self._aw_detect_btn.clicked.connect(self._on_aw_detect)
        aw_btn_row.addWidget(self._aw_detect_btn)
        self._aw_import_btn = QPushButton("Import All")
        self._aw_import_btn.setEnabled(False)
        self._aw_import_btn.clicked.connect(self._on_aw_import)
        aw_btn_row.addWidget(self._aw_import_btn)
        aw_layout.addLayout(aw_btn_row)

        self._stacked_widget = QWidget()
        self._stacked_layout = QVBoxLayout(self._stacked_widget)
        self._stacked_layout.setContentsMargins(0, 0, 0, 0)
        self._stacked_layout.addWidget(self._sprite_sheet_widget)
        self._stacked_layout.addWidget(self._anim_workshop_widget)
        layout.addWidget(self._stacked_widget)

        preview_group = QGroupBox("Preview")
        preview_layout = QVBoxLayout()
        self._preview_area = QScrollArea()
        self._preview_widget = QWidget()
        self._preview_layout = QHBoxLayout(self._preview_widget)
        self._preview_layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._preview_area.setWidget(self._preview_widget)
        self._preview_area.setWidgetResizable(True)
        self._preview_area.setMinimumHeight(250)
        preview_layout.addWidget(self._preview_area)
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

        self._on_mode_changed(0)

    def _on_mode_changed(self, index: int) -> None:
        self._sprite_sheet_widget.setVisible(index == 0)
        self._anim_workshop_widget.setVisible(index == 1)
        self._import_btn.setEnabled(False)
        self._aw_import_btn.setEnabled(False)
        self._clear_preview()

    def _browse_openpose(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "OpenPose Sprite Sheet", "", "PNG Images (*.png);;All Files (*)"
        )
        if path:
            self._op_path_edit.setText(path)

    def _browse_depth(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Depth Sprite Sheet", "", "PNG Images (*.png);;All Files (*)"
        )
        if path:
            self._dp_path_edit.setText(path)

    def _browse_anim_workshop(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "anim_workshop Poses Directory", "",
        )
        if directory:
            self._aw_path_edit.setText(directory)

    def _on_detect(self) -> None:
        op_path = self._op_path_edit.text().strip()
        if not op_path:
            show_warning(self, "Input", "Select an OpenPose sprite sheet")
            return

        if not Path(op_path).is_file():
            show_warning(self, "Input", f"File not found: {op_path}")
            return

        dp_path = self._dp_path_edit.text().strip()
        if dp_path and not Path(dp_path).is_file():
            show_warning(self, "Input", f"Depth file not found: {dp_path}")
            return

        self._detect_btn.setEnabled(False)
        self._import_btn.setEnabled(False)
        self._status_label.setText("Detecting poses...")

        self._worker = DetectWorker(op_path, dp_path, self._min_size_spin.value())
        self._worker.finished.connect(self._on_detect_done)
        self._worker.error.connect(self._on_detect_error)
        self._worker.start()

    def _wait_worker(self, attr: str) -> None:
        worker = getattr(self, attr, None)
        if worker is not None:
            try:
                if worker.isRunning():
                    worker.wait(3000)
            except RuntimeError:
                pass
        setattr(self, attr, None)

    def done(self, result: int) -> None:
        # Wait for any running worker before the dialog can be destroyed.
        self._wait_worker("_worker")
        self._wait_worker("_aw_worker")
        super().done(result)

    def _on_detect_done(self, result) -> None:
        self._wait_worker("_worker")
        op_frames, dp_frames = result
        self._op_frames = op_frames
        self._dp_frames = dp_frames

        self._clear_preview()

        for i, frame in enumerate(op_frames):
            self._add_preview_image(frame, f"OP {i + 1}")

        self._detect_btn.setEnabled(True)
        self._import_btn.setEnabled(len(op_frames) > 0)
        self._status_label.setText(f"Detected {len(op_frames)} poses" +
                                   (f" + {len(dp_frames)} depth frames" if dp_frames else ""))

    def _on_detect_error(self, msg: str) -> None:
        self._wait_worker("_worker")
        self._detect_btn.setEnabled(True)
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Detection Failed", msg)

    def _on_aw_detect(self) -> None:
        directory = self._aw_path_edit.text().strip()
        if not directory:
            show_warning(self, "Input", "Select an anim_workshop poses directory")
            return

        if not Path(directory).is_dir():
            show_warning(self, "Input", f"Directory not found: {directory}")
            return

        self._aw_detect_btn.setEnabled(False)
        self._aw_import_btn.setEnabled(False)
        self._status_label.setText("Scanning directory...")

        self._aw_worker = AnimWorkshopDetectWorker(directory)
        self._aw_worker.finished.connect(self._on_aw_detect_done)
        self._aw_worker.error.connect(self._on_aw_detect_error)
        self._aw_worker.start()

    def _on_aw_detect_done(self, results: list) -> None:
        self._wait_worker("_aw_worker")
        self._aw_results = results

        self._clear_preview()

        for item in results:
            name = item["name"]
            op_path = item["openpose"]
            dp_path = item.get("depth")
            label = name
            if dp_path:
                label += " (+depth)"
            self._add_preview_file(op_path, label)

        self._aw_detect_btn.setEnabled(True)
        self._aw_import_btn.setEnabled(len(results) > 0)
        self._status_label.setText(f"Found {len(results)} sprite sheets")

    def _on_aw_detect_error(self, msg: str) -> None:
        self._wait_worker("_aw_worker")
        self._aw_detect_btn.setEnabled(True)
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Scan Failed", msg)

    def _on_import(self) -> None:
        folder_name = self._folder_name_edit.text().strip()
        if not folder_name:
            show_warning(self, "Input", "Enter an output folder name")
            return

        output_dir = POSES_DIR / folder_name
        if output_dir.exists():
            reply = QMessageBox.question(
                self, "Overwrite?",
                f"Folder '{output_dir}' already exists. Overwrite?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return

        self._import_btn.setEnabled(False)
        self._status_label.setText("Importing...")

        try:
            op_dir = output_dir / "openpose"
            dp_dir = output_dir / "depth"
            op_dir.mkdir(parents=True, exist_ok=True)
            if self._dp_frames:
                dp_dir.mkdir(parents=True, exist_ok=True)

            for i, frame in enumerate(self._op_frames):
                frame.save(op_dir / f"frame_{i + 1:04d}.png")

            for i, frame in enumerate(self._dp_frames):
                frame.save(dp_dir / f"frame_{i + 1:04d}.png")

            self._status_label.setText(f"Imported {len(self._op_frames)} frames to {output_dir}")
            self._import_btn.setEnabled(True)
            QMessageBox.information(
                self, "Import Complete",
                f"Imported {len(self._op_frames)} frames to:\n{output_dir}",
            )
        except Exception as e:
            self._import_btn.setEnabled(True)
            self._status_label.setText(f"Error: {e}")
            show_error(self, "Import Failed", str(e))

    def _on_aw_import(self) -> None:
        if not self._aw_results:
            return

        output_base = POSES_DIR
        output_base.mkdir(parents=True, exist_ok=True)

        self._aw_import_btn.setEnabled(False)
        self._status_label.setText("Importing from anim_workshop...")

        imported_count = 0
        errors = []

        for item in self._aw_results:
            name = item["name"]
            op_path = item["openpose"]
            dp_path = item.get("depth")

            action_dir = output_base / name
            op_dir = action_dir / "openpose"
            dp_dir = action_dir / "depth"
            op_dir.mkdir(parents=True, exist_ok=True)

            try:
                shutil.copy2(op_path, op_dir / "frame_0001.png")
                imported_count += 1

                if dp_path and dp_path.is_file():
                    dp_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dp_path, dp_dir / "frame_0001.png")
            except Exception as e:
                errors.append(f"{name}: {e}")

        self._aw_import_btn.setEnabled(True)

        if errors:
            error_msg = "\n".join(errors[:10])
            self._status_label.setText(f"Imported {imported_count} files, {len(errors)} errors")
            show_error(self, "Import Errors", f"Some files failed to import:\n{error_msg}")
        else:
            self._status_label.setText(f"Imported {imported_count} files to {output_base}")
            QMessageBox.information(
                self, "Import Complete",
                f"Imported {imported_count} pose files to:\n{output_base}",
            )

    def _clear_preview(self) -> None:
        while self._preview_layout.count():
            item = self._preview_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _add_preview_image(self, frame, label: str) -> None:
        from PyQt6.QtWidgets import QFrame

        container = QFrame()
        container.setFrameShape(QFrame.Shape.StyledPanel)
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(4, 4, 4, 4)

        pw = PreviewWidget()
        pw.setMinimumSize(120, 160)
        pw.setMaximumSize(200, 300)

        qimg = pil_to_qimage(frame)
        pw.set_image(qimg)

        lbl = QLabel(label)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        container_layout.addWidget(pw)
        container_layout.addWidget(lbl)

        self._preview_layout.addWidget(container)

    def _add_preview_file(self, path: Path, label: str) -> None:
        from PyQt6.QtWidgets import QFrame

        container = QFrame()
        container.setFrameShape(QFrame.Shape.StyledPanel)
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(4, 4, 4, 4)

        pw = PreviewWidget()
        pw.setMinimumSize(120, 160)
        pw.setMaximumSize(200, 300)

        try:
            img = Image.open(path)
            pw.set_image(pil_to_qimage(img))
        except Exception:
            lbl_placeholder = QLabel("No preview")
            container_layout.addWidget(lbl_placeholder)

        lbl = QLabel(label)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        container_layout.addWidget(pw)
        container_layout.addWidget(lbl)

        self._preview_layout.addWidget(container)
