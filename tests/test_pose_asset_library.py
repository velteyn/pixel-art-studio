"""Tests for pixel_studio.pipeline.pose_asset_library."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from pixel_studio.pipeline.pose_asset_library import (
    PoseRegistry,
    generate_placeholder,
    generate_placeholders_for_action,
)


@pytest.fixture
def poses_dir(tmp_path: Path) -> Path:
    root = tmp_path / "poses"
    root.mkdir()

    idle = root / "idle"
    idle.mkdir()
    op_idle = idle / "openpose"
    op_idle.mkdir()
    dp_idle = idle / "depth"
    dp_idle.mkdir()
    for i in range(5):
        Image.new("RGBA", (64, 64), (255, 0, 0, 255)).save(op_idle / f"frame_{i:04d}.png")
        Image.new("RGBA", (64, 64), (0, 255, 0, 255)).save(dp_idle / f"frame_{i:04d}.png")

    walk = root / "walk"
    walk.mkdir()
    op_walk = walk / "openpose"
    op_walk.mkdir()
    for i in range(3):
        Image.new("RGBA", (64, 64), (0, 0, 255, 255)).save(op_walk / f"frame_{i:04d}.png")

    run = root / "run"
    run.mkdir()
    dp_run = run / "depth"
    dp_run.mkdir()
    for i in range(8):
        Image.new("RGBA", (64, 64), (255, 255, 0, 255)).save(dp_run / f"frame_{i:04d}.png")

    return root


class TestPoseRegistry:
    def test_get_available_actions(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        actions = reg.get_available_actions()
        names = [a.action for a in actions]
        assert "idle" in names
        assert "walk" in names
        assert "run" in names

    def test_action_counts(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        actions = reg.get_available_actions()
        idle = next(a for a in actions if a.action == "idle")
        assert idle.openpose_count == 5
        assert idle.depth_count == 5

    def test_walk_only_openpose(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        actions = reg.get_available_actions()
        walk = next(a for a in actions if a.action == "walk")
        assert walk.openpose_count == 3
        assert walk.depth_count == 0

    def test_run_only_depth(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        actions = reg.get_available_actions()
        run = next(a for a in actions if a.action == "run")
        assert run.openpose_count == 0
        assert run.depth_count == 8

    def test_get_frame_paths(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        paths = reg.get_frame_paths("idle", "openpose")
        assert len(paths) == 5
        assert all(p.suffix == ".png" for p in paths)

    def test_get_frame_paths_empty(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        paths = reg.get_frame_paths("idle", "skeleton")
        assert len(paths) == 0

    def test_get_frame_paths_nonexistent_action(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        paths = reg.get_frame_paths("nonexistent", "openpose")
        assert len(paths) == 0

    def test_has_action(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        assert reg.has_action("idle") is True
        assert reg.has_action("nonexistent") is False

    def test_get_frame_count(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        assert reg.get_frame_count("idle", "openpose") == 5
        assert reg.get_frame_count("walk", "openpose") == 3
        assert reg.get_frame_count("run", "depth") == 8
        assert reg.get_frame_count("nonexistent", "openpose") == 0

    def test_root_property(self, poses_dir: Path) -> None:
        reg = PoseRegistry(poses_dir)
        assert reg.root == poses_dir

    def test_empty_directory(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty_poses"
        empty.mkdir()
        reg = PoseRegistry(empty)
        assert reg.get_available_actions() == []


class TestPlaceholder:
    def test_returns_rgba_image(self) -> None:
        img = generate_placeholder("idle", 0)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGBA"
        assert img.size == (512, 512)

    def test_custom_size(self) -> None:
        img = generate_placeholder("walk", 2, width=256, height=256)
        assert img.size == (256, 256)

    def test_different_frames_different_content(self) -> None:
        img1 = generate_placeholder("idle", 0)
        img2 = generate_placeholder("idle", 1)
        assert list(img1.getdata()) != list(img2.getdata())

    def test_different_actions_different_content(self) -> None:
        img1 = generate_placeholder("idle", 0)
        img2 = generate_placeholder("walk", 0)
        assert list(img1.getdata()) != list(img2.getdata())


class TestGeneratePlaceholdersForAction:
    def test_returns_correct_count(self) -> None:
        frames = generate_placeholders_for_action("idle", 5)
        assert len(frames) == 5
        assert all(isinstance(f, Image.Image) for f in frames)

    def test_zero_frames(self) -> None:
        frames = generate_placeholders_for_action("idle", 0)
        assert len(frames) == 0

    def test_all_same_size(self) -> None:
        frames = generate_placeholders_for_action("run", 8, width=128, height=128)
        assert all(f.size == (128, 128) for f in frames)
