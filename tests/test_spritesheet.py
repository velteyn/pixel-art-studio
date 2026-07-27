"""Tests for pixel_studio.pipeline.spritesheet."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixel_studio.pipeline.spritesheet import create_preview_gif, pack_spritesheet


class TestPackSpritesheet:
    def test_output_file_created(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet(sample_frames, out)
        assert out.exists()

    def test_manifest_created(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet(sample_frames, out)
        manifest_path = tmp_path / "manifest.json"
        assert manifest_path.exists()

    def test_manifest_valid_json(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet(sample_frames, out)
        with open(tmp_path / "manifest.json") as f:
            data = json.load(f)
        assert "version" in data
        assert "frames" in data
        assert "frameWidth" in data
        assert "frameHeight" in data

    def test_manifest_frame_count(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet(sample_frames, out)
        with open(tmp_path / "manifest.json") as f:
            data = json.load(f)
        assert data["frames"] == len(sample_frames)

    def test_manifest_metadata(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet(sample_frames, out, fps=15, action_name="walk", direction="e")
        with open(tmp_path / "manifest.json") as f:
            data = json.load(f)
        assert data["fps"] == 15
        assert data["action"] == "walk"
        assert data["direction"] == "e"

    def test_sheet_dimensions(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet(sample_frames, out, columns=4, cell_size=256)
        sheet = Image.open(out)
        # 8 frames, 4 cols -> 2 rows -> 512 high
        assert sheet.size[0] == 4 * 256
        assert sheet.size[1] == 2 * 256

    def test_single_frame(self, tmp_path: Path) -> None:
        frame = Image.new("RGBA", (256, 256), (255, 0, 0, 255))
        out = tmp_path / "sheet.png"
        pack_spritesheet([frame], out)
        assert out.exists()
        with open(tmp_path / "manifest.json") as f:
            data = json.load(f)
        assert data["frames"] == 1
        assert data["rows"] == 1

    def test_empty_frames(self, tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet([], out)
        assert out.exists()
        assert (tmp_path / "manifest.json").exists()
        with open(tmp_path / "manifest.json") as f:
            data = json.load(f)
        assert data["frames"] == 0

    def test_resizes_uneven_frames(self, tmp_path: Path) -> None:
        small = Image.new("RGBA", (128, 128), (255, 0, 0, 255))
        large = Image.new("RGBA", (512, 512), (0, 255, 0, 255))
        out = tmp_path / "sheet.png"
        pack_spritesheet([small, large], out, cell_size=256)
        sheet = Image.open(out)
        assert sheet.size[1] == 256  # 1 row

    def test_custom_anchor(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "sheet.png"
        pack_spritesheet(sample_frames, out, anchor=(100, 200))
        with open(tmp_path / "manifest.json") as f:
            data = json.load(f)
        assert data["anchor"] == {"x": 100, "y": 200}


class TestCreatePreviewGif:
    def test_creates_gif_file(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "preview.gif"
        result = create_preview_gif(sample_frames, out)
        assert result.exists()
        assert out.suffix == ".gif"

    def test_empty_frames_returns_empty_path(self, tmp_path: Path) -> None:
        out = tmp_path / "preview.gif"
        result = create_preview_gif([], out)
        assert result == out
        assert not out.exists()

    def test_single_frame_gif(self, tmp_path: Path) -> None:
        frame = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
        out = tmp_path / "preview.gif"
        create_preview_gif([frame], out)
        assert out.exists()

    def test_gif_is_valid(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "preview.gif"
        create_preview_gif(sample_frames, out, fps=10)
        gif = Image.open(out)
        assert gif.format == "GIF"
        assert gif.is_animated
        assert gif.n_frames == len(sample_frames)

    def test_custom_fps(self, sample_frames: list[Image.Image], tmp_path: Path) -> None:
        out = tmp_path / "preview.gif"
        result = create_preview_gif(sample_frames, out, fps=20)
        assert result.exists()
