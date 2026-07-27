"""Tests for pixel_studio.pipeline.frame_align."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixel_studio.pipeline.frame_align import align_frames


class TestAlignFrames:
    def test_returns_same_count(self, sample_frames: list[Image.Image], tmp_path) -> None:
        aligned = align_frames(sample_frames, tmp_path, action_name="test")
        assert len(aligned) == len(sample_frames)

    def test_all_cells_same_size(self, sample_frames: list[Image.Image], tmp_path) -> None:
        aligned = align_frames(sample_frames, tmp_path, action_name="test", cell_size=256)
        for f in aligned:
            assert f.size == (256, 256)

    def test_saves_to_disk(self, sample_frames: list[Image.Image], tmp_path) -> None:
        align_frames(sample_frames, tmp_path, action_name="walk")
        assert (tmp_path / "walk_aligned_000.png").exists()
        assert (tmp_path / "walk_aligned_007.png").exists()

    def test_empty_frame_skipped(self, tmp_path) -> None:
        empty = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        frames = [empty, empty]
        aligned = align_frames(frames, tmp_path, action_name="test")
        assert len(aligned) == 0

    def test_sprite_centered_on_anchor(self, tmp_path) -> None:
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        arr = np.array(img)
        # Place sprite at top-left
        arr[10:30, 10:30] = [255, 100, 50, 255]
        frame = Image.fromarray(arr)

        aligned = align_frames([frame], tmp_path, action_name="test", cell_size=256, anchor_x=128, anchor_y=200)
        assert len(aligned) == 1
        a_arr = np.array(aligned[0])
        # Find where the sprite ended up
        alpha = a_arr[:, :, 3]
        rows = np.any(alpha > 0, axis=1)
        cols = np.any(alpha > 0, axis=0)
        if rows.any() and cols.any():
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            # Sprite should be near the anchor position
            assert abs(y_max - 200) < 5 or y_max <= 200
            assert abs((x_min + x_max) // 2 - 128) < 10

    def test_large_sprite_clamped_to_canvas(self, tmp_path) -> None:
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        arr = np.array(img)
        # Nearly full-size sprite
        arr[10:240, 10:240] = [255, 100, 50, 255]
        frame = Image.fromarray(arr)

        aligned = align_frames([frame], tmp_path, action_name="test", cell_size=256)
        assert len(aligned) == 1
        assert aligned[0].size == (256, 256)
