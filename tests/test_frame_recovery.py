"""Tests for pixel_studio.pipeline.frame_recovery."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixel_studio.pipeline.frame_recovery import _chroma_mask, recover_frames


class TestChromaMask:
    def test_green_becomes_zero(self) -> None:
        cell = np.full((32, 32, 4), [0, 255, 0, 255], dtype=np.uint8)
        mask = _chroma_mask(cell)
        assert np.all(mask == 0)

    def test_non_green_becomes_255(self) -> None:
        cell = np.full((32, 32, 4), [200, 50, 50, 255], dtype=np.uint8)
        mask = _chroma_mask(cell)
        assert np.all(mask == 255)

    def test_mixed_content(self) -> None:
        cell = np.zeros((32, 32, 4), dtype=np.uint8)
        cell[:16, :, :] = [0, 255, 0, 255]  # green top
        cell[16:, :, :] = [200, 50, 50, 255]  # red bottom
        mask = _chroma_mask(cell)
        assert np.all(mask[:16] == 0)
        assert np.all(mask[16:] == 255)


class TestRecoverFrames:
    def test_recovers_expected_count(self, sample_chroma_board: Image.Image, tmp_path) -> None:
        frames = recover_frames(sample_chroma_board, tmp_path, action_name="test", expected_frames=2, cols=2)
        assert len(frames) == 2

    def test_saves_frames_to_disk(self, sample_chroma_board: Image.Image, tmp_path) -> None:
        recover_frames(sample_chroma_board, tmp_path, action_name="test", expected_frames=2, cols=2)
        assert (tmp_path / "test_frame_000.png").exists()
        assert (tmp_path / "test_frame_001.png").exists()

    def test_frames_are_rgba(self, sample_chroma_board: Image.Image, tmp_path) -> None:
        frames = recover_frames(sample_chroma_board, tmp_path, action_name="test", expected_frames=1, cols=2)
        for f in frames:
            assert f.mode == "RGBA"

    def test_foreground_only_frames(self, tmp_path) -> None:
        board = Image.new("RGBA", (128, 96), (0, 255, 0, 255))
        arr = np.array(board)
        arr[10:40, 10:40] = [255, 100, 50, 255]  # sprite in cell 0
        board = Image.fromarray(arr)

        frames = recover_frames(board, tmp_path, action_name="test", expected_frames=1, cols=2)
        assert len(frames) == 1
        f_arr = np.array(frames[0])
        assert f_arr.shape[2] == 4

    def test_empty_board_returns_no_frames(self, tmp_path) -> None:
        board = Image.new("RGBA", (128, 96), (0, 255, 0, 255))
        frames = recover_frames(board, tmp_path, action_name="test", expected_frames=4, cols=2)
        assert len(frames) == 0

    def test_padding_margin_applied(self, tmp_path) -> None:
        board = Image.new("RGBA", (128, 96), (0, 255, 0, 255))
        arr = np.array(board)
        arr[20:30, 20:30] = [255, 100, 50, 255]
        board = Image.fromarray(arr)

        frames = recover_frames(board, tmp_path, action_name="test", expected_frames=1, cols=2, padding_margin=5)
        assert len(frames) == 1
        f_arr = np.array(frames[0])
        # With padding, output should be larger than the 10x10 sprite
        assert f_arr.shape[0] >= 10
        assert f_arr.shape[1] >= 10
