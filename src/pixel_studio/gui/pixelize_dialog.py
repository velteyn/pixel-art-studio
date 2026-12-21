"""Pixelize AI Image dialog — detect atom scale and convert blurry AI images to pixel art."""
from __future__ import annotations

import logging
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from pixel_studio.gui.error_handler import show_error, show_warning
from pixel_studio.gui.image_utils import pil_to_qimage
from pixel_studio.gui.preview_widget import PreviewWidget

log = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/pixelized")

_RES_AUTO = -1
_RES_CUSTOM = 0


def _pil_to_qimage(image) -> QImage:
    return pil_to_qimage(image)


class DetectScaleWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self, image_path: str, colors: int):
        super().__init__()
        self._image_path = image_path
        self._colors = colors

    def run(self):
        log.debug("[DetectScaleWorker.run] START  thread=%s", threading.current_thread().name)
        try:
            from PIL import Image
            from pixel_studio.pipeline.image_pixelize import detect_pixel_scale

            image = Image.open(self._image_path).convert("RGB")
            scale, rows = detect_pixel_scale(image, colors=self._colors)
            self.finished.emit((scale, rows))
        except Exception as e:
            log.debug("[DetectScaleWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.error.emit(str(e))
        log.debug("[DetectScaleWorker.run] END")


class PixelizeWorker(QThread):
    finished = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(
        self,
        image_path: str,
        scale: int,
        colors: int,
        clean_background: bool,
        dither: bool = True,
        flag: bool = False,
        target_size: tuple[int, int] | None = None,
        upscale: int = 1,
        majority: bool = False,
    ):
        super().__init__()
        self._image_path = image_path
        self._scale = scale  # <= 0 means auto-detect
        self._colors = colors  # <= 0 means auto palette estimate
        self._clean_background = clean_background
        self._dither = dither
        self._flag = flag
        self._target_size = target_size
        self._upscale = upscale
        self._majority = majority
        self._resolved_colors: int | None = None

    def run(self):
        log.debug("[PixelizeWorker.run] START  thread=%s", threading.current_thread().name)
        try:
            from PIL import Image
            from pixel_studio.pipeline.image_pixelize import (
                DEFAULT_FLAG_THRESHOLD,
                clean_background,
                convert_to_pixel_art,
                estimate_palette_size,
                pixelize_image,
                remove_background,
            )

            image = Image.open(self._image_path).convert("RGBA")
            if self._clean_background:
                image = remove_background(image)
            flag_threshold = DEFAULT_FLAG_THRESHOLD if self._flag else None
            colors = self._colors
            if colors <= 0:
                colors = estimate_palette_size(image, max_colors=32)
            self._resolved_colors = colors
            downscale_mode = "majority" if self._majority else "average"

            if self._target_size is not None:
                native = convert_to_pixel_art(
                    image,
                    colors=colors,
                    target_size=self._target_size,
                    dither=self._dither,
                    flag_threshold=flag_threshold,
                    upscale=self._upscale,
                    downscale_mode=downscale_mode,
                )
                native_w = self._target_size[0]
                scale = max(1, int(round(image.width / max(1, native_w))))
            elif self._scale <= 0:
                native, scale = pixelize_image(
                    image,
                    colors=colors,
                    scale=None,
                    dither=self._dither,
                    flag_threshold=flag_threshold,
                    upscale=self._upscale,
                    downscale_mode=downscale_mode,
                )
            else:
                scale = self._scale
                native = convert_to_pixel_art(
                    image,
                    scale,
                    colors=colors,
                    dither=self._dither,
                    flag_threshold=flag_threshold,
                    upscale=self._upscale,
                    downscale_mode=downscale_mode,
                )
            if self._clean_background:
                native = clean_background(native)
            self.finished.emit((native, scale))
        except Exception as e:
            log.debug("[PixelizeWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.error.emit(str(e))
        log.debug("[PixelizeWorker.run] END")


class PixelizeDialog(QDialog):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Pixelize AI Image")
        self.setMinimumSize(860, 700)

        self._detect_worker: DetectScaleWorker | None = None
        self._pixelize_worker: PixelizeWorker | None = None
        self._source_image = None
        self._result_image = None
        self._updating_aspect = False

        layout = QVBoxLayout(self)

        input_group = QGroupBox("Input Image")
        input_layout = QHBoxLayout()
        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Path to blurred / AI-generated image...")
        input_layout.addWidget(self._path_edit)
        self._browse_btn = QPushButton("Browse")
        self._browse_btn.clicked.connect(self._browse)
        input_layout.addWidget(self._browse_btn)
        input_group.setLayout(input_layout)
        layout.addWidget(input_group)

        settings_group = QGroupBox("Pixelize Settings")
        settings_layout = QVBoxLayout()

        settings_row1 = QHBoxLayout()
        settings_row1.addWidget(QLabel("Resolution:"))
        self._resolution_combo = QComboBox()
        self._resolution_combo.setMinimumWidth(300)
        self._resolution_combo.setToolTip(
            "Pick an ideal resolution (perfect square pixels) or a custom size."
        )
        self._resolution_combo.currentIndexChanged.connect(self._on_resolution_changed)
        settings_row1.addWidget(self._resolution_combo)

        settings_row1.addWidget(QLabel("Colors:"))
        self._colors_spin = QSpinBox()
        self._colors_spin.setRange(0, 256)
        self._colors_spin.setValue(32)
        self._colors_spin.setSpecialValueText("Auto")
        self._colors_spin.setToolTip(
            "Palette size (2-256). Set to 0 = Auto: estimate palette size "
            "(max 32) from the image."
        )
        settings_row1.addWidget(self._colors_spin)

        self._clean_bg_check = QCheckBox("Clean background")
        self._clean_bg_check.setChecked(True)
        self._clean_bg_check.setToolTip("Make pixels matching the border background color transparent.")
        settings_row1.addWidget(self._clean_bg_check)
        settings_row1.addStretch()
        settings_layout.addLayout(settings_row1)

        settings_row2 = QHBoxLayout()
        settings_row2.addWidget(QLabel("Custom size:"))
        self._target_w_spin = QSpinBox()
        self._target_w_spin.setRange(1, 8192)
        self._target_w_spin.setValue(128)
        self._target_w_spin.setToolTip("Output width in pixels")
        self._target_w_spin.valueChanged.connect(self._on_target_w_changed)
        settings_row2.addWidget(self._target_w_spin)
        settings_row2.addWidget(QLabel("x"))

        self._target_h_spin = QSpinBox()
        self._target_h_spin.setRange(1, 8192)
        self._target_h_spin.setValue(55)
        self._target_h_spin.setToolTip("Output height in pixels")
        self._target_h_spin.valueChanged.connect(self._on_target_h_changed)
        settings_row2.addWidget(self._target_h_spin)

        self._lock_aspect_check = QCheckBox("Keep aspect ratio")
        self._lock_aspect_check.setChecked(True)
        settings_row2.addWidget(self._lock_aspect_check)

        self._resolution_hint = QLabel("")
        settings_row2.addWidget(self._resolution_hint)

        settings_row2.addStretch()
        settings_layout.addLayout(settings_row2)

        settings_row3 = QHBoxLayout()
        settings_row3.addWidget(QLabel("Upscale:"))
        self._upscale_spin = QSpinBox()
        self._upscale_spin.setRange(1, 16)
        self._upscale_spin.setValue(1)
        self._upscale_spin.setToolTip("Export each pixel as an N×N square block (nearest-neighbor upscale).")
        settings_row3.addWidget(self._upscale_spin)
        settings_row3.addWidget(QLabel("x"))

        self._dither_check = QCheckBox("Dither midtones (Bayer)")
        self._dither_check.setChecked(True)
        self._dither_check.setToolTip("Represent in-between colors by ordered dithering between the two nearest palette colors.")
        settings_row3.addWidget(self._dither_check)

        self._flag_check = QCheckBox("Flag ambiguous pixels (fuchsia)")
        self._flag_check.setChecked(False)
        self._flag_check.setToolTip("Paint pixels with high palette error in fuchsia so you can fix them manually in Pixelorama.")
        self._flag_check.setStyleSheet("font-weight: bold;")
        settings_row3.addWidget(self._flag_check)

        self._majority_check = QCheckBox("Majority downscale (hard pixel art)")
        self._majority_check.setChecked(False)
        self._majority_check.setToolTip(
            "Use per-cell majority color instead of averaging — preserves crisp "
            "original colors on genuine/resized/JPEG pixel art."
        )
        settings_row3.addWidget(self._majority_check)
        settings_row3.addStretch()
        settings_layout.addLayout(settings_row3)

        settings_group.setLayout(settings_layout)
        layout.addWidget(settings_group)

        btn_row = QHBoxLayout()
        self._detect_btn = QPushButton("Detect Scale")
        self._detect_btn.clicked.connect(self._on_detect)
        btn_row.addWidget(self._detect_btn)

        self._convert_btn = QPushButton("Convert")
        self._convert_btn.clicked.connect(self._on_convert)
        btn_row.addWidget(self._convert_btn)

        self._save_btn = QPushButton("Save Result...")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(self._save_btn)
        layout.addLayout(btn_row)

        preview_group = QGroupBox("Preview")
        preview_layout = QHBoxLayout()
        self._source_preview = PreviewWidget()
        self._source_preview.setMinimumHeight(260)
        self._result_preview = PreviewWidget()
        self._result_preview.setMinimumHeight(260)

        left_col = QVBoxLayout()
        left_col.addWidget(QLabel("Source"))
        left_col.addWidget(self._source_preview)

        right_col = QVBoxLayout()
        right_col.addWidget(QLabel("Pixel Art"))
        right_col.addWidget(self._result_preview)

        preview_layout.addLayout(left_col)
        preview_layout.addLayout(right_col)
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)

        self._status_label = QLabel("")
        layout.addWidget(self._status_label)

        self._populate_resolution_combo()

    def _source_image_or_none(self):
        if self._source_image is not None:
            return self._source_image
        path = self._path_edit.text().strip()
        if path and Path(path).is_file():
            try:
                from PIL import Image
                return Image.open(path).convert("RGBA")
            except Exception:
                return None
        return None

    def _detect_colors(self) -> int:
        value = self._colors_spin.value()
        return value if value >= 2 else 32

    def _populate_resolution_combo(self) -> None:
        current = self._resolution_combo.currentData()
        self._resolution_combo.blockSignals(True)
        self._resolution_combo.clear()
        self._resolution_combo.addItem("Auto-detect (best scale)", _RES_AUTO)
        src = self._source_size()
        if src:
            from pixel_studio.pipeline.image_pixelize import ideal_resolutions
            fidelities: dict[int, float] = {}
            src_img = self._source_image_or_none()
            if src_img is not None:
                try:
                    from pixel_studio.pipeline.image_pixelize import detect_pixel_scale
                    _s, rows = detect_pixel_scale(
                        src_img,
                        colors=self._detect_colors(),
                        min_scale=2,
                        max_scale=16,
                    )
                    fidelities = {r["scale"]: r["correlation"] for r in rows}
                except Exception:
                    fidelities = {}
            for scale, dw, dh in ideal_resolutions(src[0], src[1]):
                if scale in fidelities:
                    label = (
                        f"Scale {scale}x -> {dw}x{dh} px "
                        f"({fidelities[scale] * 100:.0f}% fidelity)"
                    )
                else:
                    label = f"Scale {scale}x -> {dw}x{dh} px"
                self._resolution_combo.addItem(label, scale)
        self._resolution_combo.addItem("Custom (W x H)...", _RES_CUSTOM)
        idx = self._resolution_combo.findData(current if current is not None else _RES_AUTO)
        self._resolution_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._resolution_combo.blockSignals(False)
        self._update_resolution_controls()

    def _update_resolution_controls(self) -> None:
        custom = self._resolution_combo.currentData() == _RES_CUSTOM
        self._target_w_spin.setEnabled(custom)
        self._target_h_spin.setEnabled(custom)
        self._lock_aspect_check.setEnabled(custom)
        self._update_resolution_hint()

    def _update_resolution_hint(self) -> None:
        data = self._resolution_combo.currentData()
        if data == _RES_CUSTOM:
            src = self._source_size()
            if not src:
                self._resolution_hint.setText("Custom size")
                return
            tw, th = self._target_w_spin.value(), self._target_h_spin.value()
            sx = src[0] / max(1, tw)
            sy = src[1] / max(1, th)
            near_int = abs(sx - round(sx)) <= 0.02 and abs(sy - round(sy)) <= 0.02
            if near_int and round(sx) == round(sy) and round(sx) >= 1:
                self._resolution_hint.setText(f"Perfect squares: {round(sx)}x{round(sx)} px atom")
            else:
                self._resolution_hint.setText(
                    f"Warning: non-integer scale ({sx:.2f}x{sy:.2f}) - pixels will be uneven rectangles"
                )
        elif data == _RES_AUTO:
            self._resolution_hint.setText("Auto-detects the best atom scale")
        elif data is not None:
            self._resolution_hint.setText(f"Perfect squares: {data}x{data} px atom")

    def _source_size(self) -> tuple[int, int] | None:
        if self._source_image is not None:
            return self._source_image.width, self._source_image.height
        path = self._path_edit.text().strip()
        if path and Path(path).is_file():
            try:
                from PIL import Image
                with Image.open(path) as img:
                    return img.width, img.height
            except Exception:
                return None
        return None

    def _on_resolution_changed(self, index: int) -> None:
        self._update_resolution_controls()

    def _activate_custom_resolution(self) -> None:
        if self._resolution_combo.currentData() != _RES_CUSTOM:
            idx = self._resolution_combo.findData(_RES_CUSTOM)
            if idx >= 0:
                self._updating_aspect = True
                self._resolution_combo.setCurrentIndex(idx)
                self._updating_aspect = False

    def _on_target_w_changed(self, value: int) -> None:
        if self._updating_aspect:
            return
        self._activate_custom_resolution()
        if self._lock_aspect_check.isChecked():
            size = self._source_size()
            if size and size[0] > 0:
                new_h = max(1, round(value * size[1] / size[0]))
                self._updating_aspect = True
                self._target_h_spin.setValue(new_h)
                self._updating_aspect = False
        self._update_resolution_hint()

    def _on_target_h_changed(self, value: int) -> None:
        if self._updating_aspect:
            return
        self._activate_custom_resolution()
        if self._lock_aspect_check.isChecked():
            size = self._source_size()
            if size and size[1] > 0:
                new_w = max(1, round(value * size[0] / size[1]))
                self._updating_aspect = True
                self._target_w_spin.setValue(new_w)
                self._updating_aspect = False
        self._update_resolution_hint()

    def _browse(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;All Files (*)",
        )
        if path:
            self._path_edit.setText(path)
            self._load_source(path)

    def _load_source(self, path: str) -> None:
        try:
            from PIL import Image
            self._source_image = Image.open(path).convert("RGBA")
            self._source_preview.set_image(_pil_to_qimage(self._source_image))
            self._result_image = None
            self._result_preview.clear()
            self._save_btn.setEnabled(False)
            self._status_label.setText(f"Loaded {Path(path).name} ({self._source_image.width}x{self._source_image.height})")
            self._populate_resolution_combo()
        except Exception as e:
            self._status_label.setText(f"Error: {e}")
            show_error(self, "Load Failed", str(e))

    def _current_path(self) -> str | None:
        path = self._path_edit.text().strip()
        if not path:
            show_warning(self, "Input", "Select an image first")
            return None
        if not Path(path).is_file():
            show_warning(self, "Input", f"File not found: {path}")
            return None
        return path

    def _on_detect(self) -> None:
        path = self._current_path()
        if not path:
            return
        self._detect_btn.setEnabled(False)
        self._convert_btn.setEnabled(False)
        self._status_label.setText("Detecting scale...")

        self._detect_worker = DetectScaleWorker(path, self._detect_colors())
        self._detect_worker.finished.connect(self._on_detect_done)
        self._detect_worker.error.connect(self._on_detect_error)
        self._detect_worker.start()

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
        # Wait for running workers before the dialog can be destroyed.
        self._wait_worker("_detect_worker")
        self._wait_worker("_pixelize_worker")
        super().done(result)

    def _on_detect_done(self, result) -> None:
        self._wait_worker("_detect_worker")
        scale, rows = result
        self._detect_btn.setEnabled(True)
        self._convert_btn.setEnabled(True)
        idx = self._resolution_combo.findData(scale)
        if idx >= 0:
            self._resolution_combo.setCurrentIndex(idx)
        else:
            src = self._source_size()
            if src:
                self._select_custom_size(max(1, src[0] // scale), max(1, src[1] // scale))
        size = next((r["size"] for r in rows if r["scale"] == scale), None)
        size_text = f" -> {size[0]}x{size[1]}" if size else ""
        self._status_label.setText(f"Detected atom scale: {scale}{size_text}")

    def _select_custom_size(self, width: int, height: int) -> None:
        self._updating_aspect = True
        self._target_w_spin.setValue(width)
        self._target_h_spin.setValue(height)
        self._updating_aspect = False
        idx = self._resolution_combo.findData(_RES_CUSTOM)
        if idx >= 0:
            self._resolution_combo.setCurrentIndex(idx)

    def _on_detect_error(self, msg: str) -> None:
        self._wait_worker("_detect_worker")
        self._detect_btn.setEnabled(True)
        self._convert_btn.setEnabled(True)
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Scale Detection Failed", msg)

    def _on_convert(self) -> None:
        path = self._current_path()
        if not path:
            return

        self._convert_btn.setEnabled(False)
        self._detect_btn.setEnabled(False)
        self._save_btn.setEnabled(False)
        self._status_label.setText("Converting...")

        data = self._resolution_combo.currentData()
        target_size = None
        scale_arg: int
        if data == _RES_CUSTOM:
            target_size = (self._target_w_spin.value(), self._target_h_spin.value())
            scale_arg = 0
        elif data == _RES_AUTO or data is None:
            scale_arg = -1
        else:
            scale_arg = int(data)

        self._pixelize_worker = PixelizeWorker(
            path, scale_arg, self._colors_spin.value(), self._clean_bg_check.isChecked(),
            dither=self._dither_check.isChecked(), flag=self._flag_check.isChecked(),
            target_size=target_size, upscale=self._upscale_spin.value(),
            majority=self._majority_check.isChecked(),
        )
        self._pixelize_worker.finished.connect(self._on_convert_done)
        self._pixelize_worker.error.connect(self._on_convert_error)
        self._pixelize_worker.start()

    def _on_convert_done(self, result) -> None:
        worker = self._pixelize_worker
        used_colors = getattr(worker, "_resolved_colors", None)
        auto_palette = self._colors_spin.value() <= 0
        self._wait_worker("_pixelize_worker")
        native_image, scale = result
        self._result_image = native_image
        self._result_preview.set_image(_pil_to_qimage(native_image))
        self._convert_btn.setEnabled(True)
        self._detect_btn.setEnabled(True)
        self._save_btn.setEnabled(True)
        upscale = self._upscale_spin.value()
        upscale_note = f" (x{upscale} upscale)" if upscale > 1 else ""
        if self._resolution_combo.currentData() == _RES_CUSTOM:
            status = f"Converted: {native_image.width}x{native_image.height} px{upscale_note}"
        else:
            status = f"Converted: scale {scale} -> {native_image.width}x{native_image.height} px{upscale_note}"
        if auto_palette and used_colors is not None:
            status += f" - auto palette: {used_colors} colors"
        if self._flag_check.isChecked():
            import numpy as np
            arr = np.asarray(native_image.convert("RGBA"))
            flagged = int(
                (
                    (arr[:, :, 0] == 255)
                    & (arr[:, :, 1] == 0)
                    & (arr[:, :, 2] == 255)
                    & (arr[:, :, 3] == 255)
                ).sum()
            )
            if upscale > 1:
                flagged = flagged // (upscale * upscale)
            status += f" — {flagged} ambiguous px flagged fuchsia"
        self._status_label.setText(status)

    def _on_convert_error(self, msg: str) -> None:
        self._wait_worker("_pixelize_worker")
        self._convert_btn.setEnabled(True)
        self._detect_btn.setEnabled(True)
        self._status_label.setText(f"Error: {msg}")
        show_error(self, "Conversion Failed", msg)

    def _on_save(self) -> None:
        if self._result_image is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Pixel Art", "", "PNG Images (*.png);;All Files (*)"
        )
        if not path:
            return
        try:
            self._result_image.save(path)
            self._status_label.setText(f"Saved to {path}")
        except Exception as e:
            self._status_label.setText(f"Error: {e}")
            show_error(self, "Save Failed", str(e))
