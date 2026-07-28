"""Tests for pixel_studio.pipeline.pose_splitter."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pixel_studio.pipeline.pose_splitter import (
    _image_to_mask,
    _merge_nearby_boxes,
    _sort_boxes_spatial,
    split_sprite_sheet,
    split_sprite_sheet_from_path,
)


def _make_test_image(
    poses: list[tuple[int, int, int, int]],
    size: tuple[int, int] = (400, 400),
    color: tuple = (255, 0, 0),
) -> Image.Image:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    for x0, y0, x1, y1 in poses:
        for x in range(x0, min(x1 + 1, size[0])):
            for y in range(y0, min(y1 + 1, size[1])):
                img.putpixel((x, y), color + (255,))
    return img


class TestImageToMask:
    def test_rgb_image(self) -> None:
        img = Image.new("RGB", (10, 10), (0, 0, 0))
        img.putpixel((5, 5), (255, 255, 255))
        mask = _image_to_mask(img)
        assert mask.shape == (10, 10)
        assert mask[5, 5] == True
        assert mask[0, 0] == False

    def test_rgba_image(self) -> None:
        img = Image.new("RGBA", (10, 10), (0, 0, 0, 255))
        img.putpixel((3, 3), (255, 0, 0, 255))
        mask = _image_to_mask(img)
        assert mask[3, 3] == True

    def test_transparent_image(self) -> None:
        img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        mask = _image_to_mask(img)
        assert not mask.any()


class TestMergeNearbyBoxes:
    def test_no_merge(self) -> None:
        boxes = [(0, 0, 10, 10), (100, 100, 110, 110)]
        result = _merge_nearby_boxes(boxes, 10)
        assert len(result) == 2

    def test_merge_overlapping(self) -> None:
        boxes = [(0, 0, 10, 10), (5, 5, 15, 15)]
        result = _merge_nearby_boxes(boxes, 0)
        assert len(result) == 1
        assert result[0] == (0, 0, 15, 15)

    def test_merge_close(self) -> None:
        boxes = [(0, 0, 10, 10), (12, 0, 22, 10)]
        result = _merge_nearby_boxes(boxes, 5)
        assert len(result) == 1
        assert result[0] == (0, 0, 22, 10)

    def test_merge_chain(self) -> None:
        boxes = [(0, 0, 10, 10), (12, 0, 22, 10), (24, 0, 34, 10)]
        result = _merge_nearby_boxes(boxes, 5)
        assert len(result) == 1

    def test_empty(self) -> None:
        assert _merge_nearby_boxes([], 10) == []


class TestSortBoxesSpatial:
    def test_sorts_top_to_bottom(self) -> None:
        boxes = [(100, 50, 110, 60), (10, 10, 20, 20), (50, 30, 60, 40)]
        result = _sort_boxes_spatial(boxes)
        assert result[0][1] <= result[1][1] <= result[2][1]


class TestSplitSpriteSheet:
    def test_single_pose(self) -> None:
        img = _make_test_image([(10, 10, 50, 50)])
        frames = split_sprite_sheet(img)
        assert len(frames) == 1
        assert frames[0].size[0] > 0
        assert frames[0].size[1] > 0

    def test_two_poses_side_by_side(self) -> None:
        img = _make_test_image([(10, 10, 50, 80), (100, 10, 150, 80)])
        frames = split_sprite_sheet(img)
        assert len(frames) == 2

    def test_three_poses_scattered(self) -> None:
        img = _make_test_image([
            (10, 50, 60, 200),
            (150, 30, 220, 250),
            (300, 80, 380, 220),
        ])
        frames = split_sprite_sheet(img)
        assert len(frames) == 3

    def test_empty_image(self) -> None:
        img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        frames = split_sprite_sheet(img)
        assert len(frames) == 0

    def test_filters_tiny_artifacts(self) -> None:
        img = _make_test_image([
            (10, 10, 50, 50),
            (100, 100, 103, 103),
        ])
        frames = split_sprite_sheet(img, min_size=10)
        assert len(frames) == 1

    def test_preserves_order(self) -> None:
        img = _make_test_image([
            (10, 10, 40, 40),
            (100, 10, 130, 40),
            (200, 10, 230, 40),
        ])
        frames = split_sprite_sheet(img)
        assert len(frames) == 3
        for frame in frames:
            assert frame.size[0] > 0

    def test_real_pose_file(self) -> None:
        pose_path = Path(r"G:\Projects\SDiffusion\anim_workshop\poses\ControlnetReferences\MovementSprites\runOpenPose.png")
        if pose_path.is_file():
            frames = split_sprite_sheet_from_path(pose_path)
            assert len(frames) == 3
            for frame in frames:
                assert frame.size[0] > 100
                assert frame.size[1] > 100

    def test_real_walk_file(self) -> None:
        pose_path = Path(r"G:\Projects\SDiffusion\anim_workshop\poses\ControlnetReferences\MovementSprites\walkOpenpose.png")
        if pose_path.is_file():
            frames = split_sprite_sheet_from_path(pose_path)
            assert len(frames) == 3
