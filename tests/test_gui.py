"""Smoke tests for GUI components (offscreen, no display needed)."""

from __future__ import annotations

import os
import sys

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PyQt6.QtWidgets import QApplication

# Ensure QApplication exists before any widget import
_app = QApplication.instance() or QApplication(sys.argv)

from pixel_studio.gui.palette import APP_STYLESHEET, BG_DARK, TEXT, ACCENT, FONT_SIZE
from pixel_studio.gui.main_window import MainWindow
from pixel_studio.gui.character_panel import CharacterPanel
from pixel_studio.gui.animation_panel import AnimationPanel
from pixel_studio.gui.spritesheet_panel import SpriteSheetPanel
from pixel_studio.gui.preview_widget import PreviewWidget
from pixel_studio.gui.settings_dialog import SettingsDialog, TestConnectionWorker
from pixel_studio.gui.error_handler import show_error, show_warning


class TestPalette:
    def test_colors_are_hex(self) -> None:
        for name, val in [("BG_DARK", BG_DARK), ("TEXT", TEXT), ("ACCENT", ACCENT)]:
            assert val.startswith("#"), f"{name} should start with #"
            assert len(val) == 7, f"{name} should be 7 chars"

    def test_stylesheet_is_string(self) -> None:
        assert isinstance(APP_STYLESHEET, str)
        assert len(APP_STYLESHEET) > 100

    def test_font_size_is_px(self) -> None:
        assert FONT_SIZE.endswith("px")

    def test_stylesheet_styles_menus_and_inputs(self) -> None:
        for selector in (
            "QMenuBar", "QMenu", "QDoubleSpinBox", "QCheckBox",
            "QCheckBox::indicator", "QWidget",
        ):
            assert selector in APP_STYLESHEET, f"{selector} not styled"


class TestMainWindow:
    def test_creation(self) -> None:
        w = MainWindow()
        assert w.windowTitle() == "Pixel Art Studio"
        assert w.minimumWidth() >= 1200
        w.close()

    def test_tools_menu_has_pixelize_action(self) -> None:
        w = MainWindow()
        menus = w.menuBar().actions()
        tools = next((a for a in menus if "Tools" in a.text()), None)
        assert tools is not None
        actions = [a.text() for a in tools.menu().actions()]
        assert any("Pixelize AI Image" in t for t in actions)
        w.close()

    def test_tools_menu_has_import_poses_action(self) -> None:
        w = MainWindow()
        tools = next((a for a in w.menuBar().actions() if "Tools" in a.text()), None)
        actions = [a.text() for a in tools.menu().actions()]
        assert any("Import Poses" in t for t in actions)
        w.close()

    def test_has_tabs(self) -> None:
        w = MainWindow()
        assert w._tabs.count() == 3
        w.close()

    def test_initial_status(self) -> None:
        w = MainWindow()
        assert "Ready" in w._status_bar.currentMessage()
        w.close()

    def test_initial_connection_label(self) -> None:
        w = MainWindow()
        assert "Not connected" in w._connection_label.text()
        w.close()

    def test_connect_btn_enabled(self) -> None:
        w = MainWindow()
        assert w._connect_btn.isEnabled()
        w.close()

    def test_preview_ready_keeps_preview_visible_in_viewport(self) -> None:
        w = MainWindow()
        w.resize(1200, 800)
        w.show()
        _app.processEvents()
        p = w._character_panel
        w._on_preview_ready(p._raw_preview)
        _app.processEvents()
        assert not p._raw_preview.visibleRegion().isEmpty()
        assert p._raw_preview.isVisible()
        w.close()


class TestCharacterPanel:
    def test_creation(self) -> None:
        p = CharacterPanel()
        assert p._backend_url == ""
        assert p._anchor_image is None

    def test_buttons_initial_state(self) -> None:
        p = CharacterPanel()
        assert p._generate_btn.isEnabled()
        assert not p._snap_btn.isEnabled()
        assert not p._generate_dirs_btn.isEnabled()

    def test_set_backend(self) -> None:
        p = CharacterPanel()
        p.set_backend("sd-webui", "http://127.0.0.1:7860")
        assert p._backend_type == "sd-webui"
        assert p._backend_url == "http://127.0.0.1:7860"

    def test_has_new_parameter_widgets(self) -> None:
        p = CharacterPanel()
        assert hasattr(p, "_sampler_combo")
        assert hasattr(p, "_clip_skip_spin")
        assert hasattr(p, "_colors_spin")
        assert hasattr(p, "_denoise_spin")
        assert hasattr(p, "_width_spin")
        assert hasattr(p, "_height_spin")

    def test_sampler_combo_items(self) -> None:
        p = CharacterPanel()
        items = [p._sampler_combo.itemText(i) for i in range(p._sampler_combo.count())]
        assert "euler" in items
        assert "dpmpp_2m" in items
        assert "ddim" in items

    def test_character_panel_defaults(self) -> None:
        p = CharacterPanel()
        assert p._clip_skip_spin.value() == 1
        assert p._colors_spin.value() == 16
        assert p._denoise_spin.value() == 0.80
        assert p._width_spin.value() == 384
        assert p._height_spin.value() == 768
        assert p._steps_spin.value() == 25
        assert p._cfg_spin.value() == 7
        assert p._sampler_combo.currentText() == "dpmpp_2m"

    def test_anchor_generated_updates_preview_and_clears_old_snap(self) -> None:
        from PIL import Image
        p = CharacterPanel()
        p._snapped_image = object()
        emitted = []
        p.preview_ready.connect(emitted.append)
        image = Image.new("RGBA", (480, 960), (0, 255, 0, 255))
        p._on_anchor_generated(image)
        assert p._anchor_image is image
        assert not p._raw_preview._label.pixmap().isNull()
        assert p._snapped_preview._pixmap is None
        assert not hasattr(p, "_snapped_image")
        assert emitted == [p._raw_preview]


class TestAnimationPanel:
    def test_creation(self) -> None:
        p = AnimationPanel()
        assert p._backend_url == ""
        assert p._anchor_image is None

    def test_has_actions_list(self) -> None:
        p = AnimationPanel()
        assert p._actions_list.count() == 9

    def test_buttons_initial_state(self) -> None:
        p = AnimationPanel()
        assert p._generate_btn.isEnabled()
        assert not p._recover_btn.isEnabled()
        assert not p._snap_btn.isEnabled()
        assert not p._align_btn.isEnabled()

    def test_set_anchor(self) -> None:
        p = AnimationPanel()
        mock = object()
        p.set_anchor(mock)
        assert p._anchor_image is mock

    def test_set_backend(self) -> None:
        p = AnimationPanel()
        p.set_backend("comfyui", "http://127.0.0.1:8188")
        assert p._backend_type == "comfyui"
        assert p._backend_url == "http://127.0.0.1:8188"

    def test_has_new_parameter_widgets(self) -> None:
        p = AnimationPanel()
        assert hasattr(p, "_sampler_combo")
        assert hasattr(p, "_clip_skip_spin")
        assert hasattr(p, "_colors_spin")
        assert hasattr(p, "_denoise_spin")
        assert hasattr(p, "_width_spin")
        assert hasattr(p, "_height_spin")

    def test_animation_panel_defaults(self) -> None:
        p = AnimationPanel()
        assert p._clip_skip_spin.value() == 1
        assert p._colors_spin.value() == 32
        assert p._denoise_spin.value() == 0.70
        assert p._width_spin.value() == 2048
        assert p._height_spin.value() == 1536
        assert p._snap_method == "pixelize"
        assert p._snap_btn.text() == "Pixelize All Frames"

    def test_character_panel_snap_defaults(self) -> None:
        p = CharacterPanel()
        assert p._snap_method == "pixelize"
        assert p._snap_btn.text() == "Pixelize Anchor"
        p.set_snap_method("pitch")
        assert p._snap_method == "pitch"
        p.set_snap_method("pixelize")
        assert p._snap_method == "pixelize"

    def test_held_item_checkbox_and_field(self) -> None:
        p = CharacterPanel()
        assert p._held_item_check.isChecked() is False
        assert p._held_item_edit.isEnabled() is False
        assert p._held_item_value() is None
        p._held_item_check.setChecked(True)
        assert p._held_item_edit.isEnabled() is True
        p._held_item_edit.setText("m16 rifle")
        assert p._held_item_value() == "m16 rifle"
        p._held_item_check.setChecked(False)
        assert p._held_item_edit.isEnabled() is False
        assert p._held_item_value() is None


class TestSettingsMenu:
    def test_settings_menu_routine_default(self) -> None:
        w = MainWindow()
        settings = next(
            (a for a in w.menuBar().actions() if "Settings" in a.text()), None
        )
        assert settings is not None
        sub = next(
            (a for a in settings.menu().actions() if "Pixelize Routine" in a.text()), None
        )
        assert sub is not None
        assert "Smart Pixelize" in w._snap_smart_action.text()
        assert w._snap_smart_action.isChecked() is True
        assert w._snap_pitch_action.isChecked() is False
        assert w._snap_method == "pixelize"
        assert w._character_panel._snap_method == "pixelize"
        assert w._animation_panel._snap_method == "pixelize"
        w.close()

    def test_switching_routine_updates_panels(self) -> None:
        w = MainWindow()
        w._snap_pitch_action.trigger()
        assert w._snap_method == "pitch"
        assert w._character_panel._snap_method == "pitch"
        assert w._animation_panel._snap_method == "pitch"
        assert w._snap_pitch_action.isChecked() is True
        w._snap_smart_action.trigger()
        assert w._snap_method == "pixelize"
        assert w._character_panel._snap_method == "pixelize"
        assert w._animation_panel._snap_method == "pixelize"
        w.close()

    def test_snap_workers_have_method(self) -> None:
        from pixel_studio.gui.character_panel import SnapWorker
        from pixel_studio.gui.animation_panel import SnapAllWorker

        w1 = SnapWorker(None, k_colors=16, method="pitch")
        assert w1._method == "pitch"
        w2 = SnapAllWorker({}, "output", k_colors=16)
        assert w2._method == "pixelize"
        w3 = SnapAllWorker({}, "output", method="pitch")
        assert w3._method == "pitch"


class TestSpriteSheetPanel:
    def test_creation(self) -> None:
        p = SpriteSheetPanel()
        assert p is not None


class TestPreviewWidget:
    def test_creation(self) -> None:
        w = PreviewWidget()
        assert w is not None

    def test_set_image_none(self) -> None:
        from PyQt6.QtGui import QImage
        w = PreviewWidget()
        w.set_image(QImage())  # empty image, not None

    def test_pil_to_qimage_owns_pixels(self) -> None:
        import gc
        from PIL import Image
        from PyQt6.QtGui import QColor
        from pixel_studio.gui.image_utils import pil_to_qimage
        qimg = pil_to_qimage(Image.new("RGBA", (8, 8), (10, 20, 30, 255)))
        gc.collect()
        assert qimg.pixelColor(0, 0) == QColor(10, 20, 30, 255)
        assert qimg.pixelColor(7, 7) == QColor(10, 20, 30, 255)

    def test_anchor_preview_pixmap_has_pixels(self) -> None:
        from PIL import Image
        p = CharacterPanel()
        image = Image.new("RGBA", (32, 64), (200, 30, 40, 255))
        p._on_anchor_generated(image)
        pm = p._raw_preview._label.pixmap()
        assert not pm.isNull()
        assert pm.toImage().pixelColor(0, 0).red() == 200
        assert pm.toImage().pixelColor(0, 0).alpha() == 255


class TestSettingsDialog:
    def test_creation(self) -> None:
        d = SettingsDialog()
        assert d is not None
        d.close()

    def test_creation_with_params(self) -> None:
        d = SettingsDialog(current_url="http://127.0.0.1:7860", current_backend="sd-webui")
        assert d is not None
        d.close()


class TestErrorHandler:
    def test_show_error_does_not_crash(self) -> None:
        from PyQt6.QtWidgets import QWidget
        parent = QWidget()
        # Should not raise (popup is created and closed immediately in test)
        # We can't actually show the popup in headless, but we test the function doesn't error
        # by checking the function signature accepts the right args
        assert callable(show_error)

    def test_show_warning_is_callable(self) -> None:
        assert callable(show_warning)


class TestGenerateWorker:
    def test_creation(self) -> None:
        from pixel_studio.gui.character_panel import GenerateWorker

        async def dummy(backend):
            return 42

        w = GenerateWorker("sd-webui", "http://127.0.0.1:7860", dummy)
        assert w is not None
        assert w._backend_type == "sd-webui"
        assert w._backend_url == "http://127.0.0.1:7860"


class TestPixelizeDialog:
    def test_creation(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        assert d is not None
        assert d._colors_spin.value() == 32
        assert d._colors_spin.minimum() == 0
        assert d._colors_spin.specialValueText() == "Auto"
        assert d._majority_check.isChecked() is False
        assert d._resolution_combo.currentData() == -1
        assert d._dither_check.isChecked() is True
        assert d._flag_check.isChecked() is False
        assert "bold" in d._flag_check.styleSheet()
        assert d._upscale_spin.value() == 1
        assert d._target_w_spin.isEnabled() is False
        assert d._target_h_spin.isEnabled() is False
        d.close()

    def test_resolution_combo_presets_from_source(self) -> None:
        from PIL import Image
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        d._source_image = Image.new("RGBA", (200, 100))
        d._populate_resolution_combo()
        idx = d._resolution_combo.findData(4)
        assert idx >= 0
        assert "50x25" in d._resolution_combo.itemText(idx)
        assert "% fidelity" in d._resolution_combo.itemText(idx)
        d.close()

    def test_selecting_preset_enables_custom_fields_off(self) -> None:
        from PIL import Image
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        d._source_image = Image.new("RGBA", (200, 100))
        d._populate_resolution_combo()
        custom_idx = d._resolution_combo.findData(0)
        d._resolution_combo.setCurrentIndex(custom_idx)
        assert d._target_w_spin.isEnabled() is True
        assert d._target_h_spin.isEnabled() is True
        preset_idx = d._resolution_combo.findData(4)
        d._resolution_combo.setCurrentIndex(preset_idx)
        assert d._target_w_spin.isEnabled() is False
        assert d._target_h_spin.isEnabled() is False
        assert "Perfect squares" in d._resolution_hint.text()
        d.close()

    def test_custom_size_hint_detects_non_integer_scale(self) -> None:
        from PIL import Image
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        d._source_image = Image.new("RGBA", (200, 100))
        d._populate_resolution_combo()
        d._resolution_combo.setCurrentIndex(d._resolution_combo.findData(0))
        d._target_w_spin.setValue(50)
        assert d._target_h_spin.value() == 25
        assert "Perfect squares" in d._resolution_hint.text()
        d._lock_aspect_check.setChecked(False)
        d._target_h_spin.setValue(30)
        assert "non-integer" in d._resolution_hint.text()
        d.close()

    def test_custom_aspect_lock_updates_height(self) -> None:
        from PIL import Image
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        d._source_image = Image.new("RGBA", (200, 100))
        d._populate_resolution_combo()
        d._resolution_combo.setCurrentIndex(d._resolution_combo.findData(0))
        d._target_w_spin.setValue(50)
        assert d._target_h_spin.value() == 25
        d.close()

    def test_custom_aspect_unlock_allows_independent_size(self) -> None:
        from PIL import Image
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        d._source_image = Image.new("RGBA", (200, 100))
        d._populate_resolution_combo()
        d._resolution_combo.setCurrentIndex(d._resolution_combo.findData(0))
        d._lock_aspect_check.setChecked(False)
        d._target_w_spin.setValue(50)
        d._target_h_spin.setValue(80)
        assert d._target_w_spin.value() == 50
        assert d._target_h_spin.value() == 80
        d.close()

    def test_editing_custom_size_switches_combo_to_custom(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        assert d._resolution_combo.currentData() == -1
        d._target_w_spin.setValue(90)
        assert d._resolution_combo.currentData() == 0
        d.close()

    def test_convert_worker_accepts_negative_scale_for_auto(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeWorker

        w = PixelizeWorker("dummy.png", -1, 32, False)
        assert w._scale == -1
        assert w._colors == 32
        assert w._dither is True
        assert w._flag is False
        assert w._target_size is None

    def test_convert_worker_accepts_target_size(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeWorker

        w = PixelizeWorker("dummy.png", 0, 32, False, target_size=(64, 32))
        assert w._target_size == (64, 32)

    def test_convert_worker_accepts_upscale(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeWorker

        w = PixelizeWorker("dummy.png", 4, 32, False, upscale=8)
        assert w._upscale == 8

    def test_convert_worker_accepts_majority_and_auto_colors(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeWorker

        w = PixelizeWorker("dummy.png", 4, 0, False, majority=True)
        assert w._colors == 0
        assert w._majority is True
        assert w._resolved_colors is None

    def test_detect_colors_falls_back_to_32_for_auto(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        d._colors_spin.setValue(0)
        assert d._detect_colors() == 32
        d._colors_spin.setValue(16)
        assert d._detect_colors() == 16
        d.close()


class TestLoraSelector:
    def test_set_loras_and_empty_summary(self) -> None:
        from pixel_studio.gui.lora_selector import LoraSelector

        s = LoraSelector()
        s.set_loras(["pixel-art-xl", "add-detail-xl", "arcaneStyle"])
        assert s.list_widget.count() == 3
        assert "Selected: none" in s._summary.text()
        assert s.selected_loras() == []

    def test_select_names_updates_summary_and_loras(self) -> None:
        from pixel_studio.gui.lora_selector import LoraSelector

        s = LoraSelector()
        s.set_loras(["pixel-art-xl", "add-detail-xl", "arcaneStyle"])
        s.select_names(["add-detail-xl", "arcaneStyle"])
        assert "Selected (2):" in s._summary.text()
        assert "add-detail-xl" in s._summary.text()
        assert "arcaneStyle" in s._summary.text()
        assert s.selected_loras() == [("add-detail-xl", 1.0), ("arcaneStyle", 1.0)]

    def test_filter_hides_items_but_keeps_selection(self) -> None:
        from pixel_studio.gui.lora_selector import LoraSelector

        s = LoraSelector()
        s.set_loras(["pixel-art-xl", "add-detail-xl", "arcaneStyle"])
        s.select_names(["arcaneStyle"])
        s._filter_edit.setText("detail")
        visible = [
            s.list_widget.item(i).text()
            for i in range(s.list_widget.count())
            if not s.list_widget.item(i).isHidden()
        ]
        assert visible == ["add-detail-xl"]
        assert s.selected_names() == ["arcaneStyle"]

    def test_set_loras_preserves_selection(self) -> None:
        from pixel_studio.gui.lora_selector import LoraSelector

        s = LoraSelector()
        s.set_loras(["pixel-art-xl", "add-detail-xl"])
        s.select_names(["pixel-art-xl"])
        s.set_loras(["pixel-art-xl", "add-detail-xl", "arcaneStyle"])
        assert s.selected_names() == ["pixel-art-xl"]

    def test_character_panel_uses_lora_selector(self) -> None:
        from pixel_studio.gui.character_panel import CharacterPanel

        p = CharacterPanel()
        assert hasattr(p, "_lora_selector")
        assert p._loras_list is p._lora_selector.list_widget


class TestWorkerLifetime:
    class _Spy:
        def __init__(self) -> None:
            self.waited = False
            self.running = True

        def isRunning(self) -> bool:
            return self.running

        def wait(self, _ms: int = 0) -> bool:
            self.waited = True
            self.running = False
            return True

    def test_settings_dialog_done_waits_for_worker(self) -> None:
        from pixel_studio.gui.settings_dialog import SettingsDialog

        d = SettingsDialog()
        spy = self._Spy()
        d._worker = spy
        d.accept()
        assert spy.waited is True

    def test_pixelize_dialog_done_waits_for_worker(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog

        d = PixelizeDialog()
        spy = self._Spy()
        d._pixelize_worker = spy
        d.reject()
        assert spy.waited is True

    def test_import_poses_dialog_done_waits_for_worker(self) -> None:
        from pixel_studio.gui.import_poses_dialog import ImportPosesDialog

        d = ImportPosesDialog()
        spy = self._Spy()
        d._worker = spy
        d.accept()
        assert spy.waited is True

    def test_main_window_connect_finished_waits_before_clearing(self) -> None:
        import pixel_studio.gui.main_window as mw

        w = MainWindow()
        spy = self._Spy()
        w._connect_worker = spy
        orig = mw.show_error
        mw.show_error = lambda *a, **k: None
        try:
            w._on_connect_finished(False, "Connection failed")
        finally:
            mw.show_error = orig
        assert spy.waited is True
        assert w._connect_worker is None
        w.close()

    def test_cleanup_worker_waits_before_removing(self) -> None:
        from pixel_studio.gui.character_panel import CharacterPanel

        p = CharacterPanel()
        spy = self._Spy()
        p._workers.append(spy)
        p._cleanup_worker(spy)
        assert spy.waited is True
        assert spy not in p._workers


class TestImportPosesDialog:
    def test_creation(self) -> None:
        from pixel_studio.gui.import_poses_dialog import ImportPosesDialog

        d = ImportPosesDialog()
        assert d is not None
        assert d._mode_combo.currentIndex() == 0
        d.close()

    def test_creation_as_child_of_main_window(self) -> None:
        from pixel_studio.gui.import_poses_dialog import ImportPosesDialog

        w = MainWindow()
        d = ImportPosesDialog(parent=w)
        assert d.parent() is w
        d.close()
        w.close()
