"""Integration tests for the full pipeline flow."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixel_studio.pipeline.pixel_snap import pixel_snap_image
from pixel_studio.pipeline.frame_recovery import recover_frames
from pixel_studio.pipeline.frame_align import align_frames
from pixel_studio.pipeline.spritesheet import pack_spritesheet, create_preview_gif


@pytest.fixture
def synthetic_pose_board() -> Image.Image:
    """Create a synthetic 2048x1536 pose board with 4x3 grid of simple sprites."""
    board = Image.new("RGBA", (2048, 1536), (0, 255, 0, 255))
    arr = np.array(board)
    cols, rows = 4, 3
    cw, ch = 2048 // cols, 1536 // rows
    for idx in range(8):
        r, c = divmod(idx, cols)
        y1, x1 = r * ch + 50, c * cw + 50
        y2, x2 = y1 + 100, x1 + 80
        arr[y1:y2, x1:x2] = [
            150 + idx * 10, 80 + idx * 5, 40, 255
        ]
    return Image.fromarray(arr, "RGBA")


class TestFullPipeline:
    def test_pixel_snap_preserves_structure(self) -> None:
        img = Image.new("RGBA", (256, 256), (0, 255, 0, 255))
        arr = np.array(img)
        arr[64:192, 64:192] = [200, 100, 50, 255]
        img = Image.fromarray(arr, "RGBA")
        snapped = pixel_snap_image(img, k_colors=16, target_size=(256, 256))
        assert snapped.mode == "RGBA"
        assert snapped.size == (256, 256)

    def test_frame_recovery_from_board(self, synthetic_pose_board, tmp_path) -> None:
        frames = recover_frames(
            synthetic_pose_board, tmp_path / "frames",
            action_name="test", expected_frames=8, cols=4,
        )
        assert len(frames) == 8
        for f in frames:
            assert f.mode == "RGBA"

    def test_frame_alignment(self, synthetic_pose_board, tmp_path) -> None:
        frames = recover_frames(
            synthetic_pose_board, tmp_path / "frames",
            action_name="test", expected_frames=8, cols=4,
        )
        aligned = align_frames(frames, tmp_path / "aligned", action_name="test")
        assert len(aligned) == 8
        for f in aligned:
            assert f.size == (256, 256)

    def test_spritesheet_from_aligned(self, synthetic_pose_board, tmp_path) -> None:
        frames = recover_frames(
            synthetic_pose_board, tmp_path / "frames",
            action_name="test", expected_frames=8, cols=4,
        )
        aligned = align_frames(frames, tmp_path / "aligned", action_name="test")
        out = tmp_path / "sheet.png"
        pack_spritesheet(aligned, out, action_name="test", fps=10)
        assert out.exists()

    def test_gif_from_aligned(self, synthetic_pose_board, tmp_path) -> None:
        frames = recover_frames(
            synthetic_pose_board, tmp_path / "frames",
            action_name="test", expected_frames=8, cols=4,
        )
        aligned = align_frames(frames, tmp_path / "aligned", action_name="test")
        out = tmp_path / "preview.gif"
        create_preview_gif(aligned, out, fps=10)
        assert out.exists()

    def test_end_to_end(self, synthetic_pose_board, tmp_path) -> None:
        """Full pipeline: board -> recover -> snap -> align -> sheet + gif."""
        frames = recover_frames(
            synthetic_pose_board, tmp_path / "recovered",
            action_name="idle", expected_frames=8, cols=4,
        )
        snapped = [
            pixel_snap_image(f, k_colors=16, target_size=(256, 256))
            for f in frames
        ]
        aligned = align_frames(snapped, tmp_path / "aligned", action_name="idle")
        sheet_out = tmp_path / "spritesheet.png"
        pack_spritesheet(aligned, sheet_out, action_name="idle", fps=10)
        gif_out = tmp_path / "preview.gif"
        create_preview_gif(aligned, gif_out, fps=10)

        assert sheet_out.exists()
        assert gif_out.exists()

        import json
        with open(tmp_path / "manifest.json") as f:
            manifest = json.load(f)
        assert manifest["frames"] == len(aligned)
        assert manifest["action"] == "idle"
