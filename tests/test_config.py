"""Tests for pixel_studio.config."""

from __future__ import annotations

import json
from pathlib import Path

from pixel_studio.config import AppConfig


class TestAppConfigDefaults:
    def test_defaults(self) -> None:
        cfg = AppConfig()
        assert cfg.backend_type == "sd-webui"
        assert cfg.backend_url == "http://127.0.0.1:7860"
        assert cfg.output_dir == "output"
        assert cfg.default_steps == 30
        assert cfg.default_cfg == 7.0
        assert cfg.default_seed == -1
        assert cfg.pixel_snap_k_colors == 256
        assert cfg.cell_size == 256
        assert cfg.sprite_columns == 5
        assert cfg.sprite_fps == 10

    def test_dataclass_fields_match(self) -> None:
        cfg = AppConfig()
        expected_fields = {
            "backend_type", "backend_url", "output_dir",
            "default_checkpoint", "default_loras", "default_steps",
            "default_cfg", "default_seed", "pixel_snap_k_colors",
            "cell_size", "sprite_columns", "sprite_fps",
        }
        assert set(cfg.__dataclass_fields__.keys()) == expected_fields


class TestAppConfigSaveLoad:
    def test_save_and_load(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        cfg = AppConfig(backend_type="comfyui", default_steps=50)
        cfg.save(path)

        loaded = AppConfig.load(path)
        assert loaded.backend_type == "comfyui"
        assert loaded.default_steps == 50

    def test_save_creates_valid_json(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        cfg = AppConfig()
        cfg.save(path)

        with open(path) as f:
            data = json.load(f)
        assert "backend_type" in data
        assert "backend_url" in data

    def test_load_missing_file_returns_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "nonexistent.json"
        cfg = AppConfig.load(path)
        assert cfg == AppConfig()

    def test_load_corrupted_file_returns_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.json"
        path.write_text("{invalid json!!!")
        cfg = AppConfig.load(path)
        assert cfg == AppConfig()

    def test_load_partial_config_uses_defaults(self, tmp_path: Path) -> None:
        path = tmp_path / "partial.json"
        path.write_text(json.dumps({"backend_type": "comfyui"}))
        cfg = AppConfig.load(path)
        assert cfg.backend_type == "comfyui"
        assert cfg.default_steps == 30  # default preserved

    def test_save_load_roundtrip_custom_values(self, tmp_path: Path) -> None:
        path = tmp_path / "config.json"
        cfg = AppConfig(
            backend_url="http://192.168.1.100:8188",
            default_loras=["lora_a", "lora_b"],
            pixel_snap_k_colors=128,
        )
        cfg.save(path)
        loaded = AppConfig.load(path)
        assert loaded.backend_url == "http://192.168.1.100:8188"
        assert loaded.default_loras == ["lora_a", "lora_b"]
        assert loaded.pixel_snap_k_colors == 128

    def test_default_config_path(self) -> None:
        from pixel_studio import config as cfg_module
        assert cfg_module.CONFIG_PATH.name == "pixel_studio_config.json"
