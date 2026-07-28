"""Robust sprite sheet splitter using connected component analysis.

Splits a sprite sheet image into individual frames by detecting distinct
content blobs (poses) regardless of their layout on the canvas.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import label

logger = logging.getLogger(__name__)

MIN_COMPONENT_SIZE = 10
MERGE_DISTANCE = 20


def _image_to_mask(image: Image.Image) -> np.ndarray:
    arr = np.array(image)
    if arr.ndim == 2:
        return arr > 10
    if arr.ndim == 3 and arr.shape[2] == 4:
        r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
        return (a > 10) & ((r > 10) | (g > 10) | (b > 10))
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    return (r > 10) | (g > 10) | (b > 10)


def _merge_nearby_boxes(boxes: list[tuple[int, int, int, int]], distance: int) -> list[tuple[int, int, int, int]]:
    if not boxes:
        return boxes

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        new_merged = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x0, y0, x1, y1 = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                jx0, jy0, jx1, jy1 = merged[j]
                if (x0 - distance <= jx1 and jx0 - distance <= x1 and
                        y0 - distance <= jy1 and jy0 - distance <= y1):
                    x0, y0 = min(x0, jx0), min(y0, jy0)
                    x1, y1 = max(x1, jx1), max(y1, jy1)
                    used[j] = True
                    changed = True
            new_merged.append((x0, y0, x1, y1))
            used[i] = True
        merged = new_merged
    return merged


def _merge_column_aligned_boxes(
    boxes: list[tuple[int, int, int, int]],
    vertical_gap: int = 250,
    x_overlap_ratio: float = 0.3,
) -> list[tuple[int, int, int, int]]:
    """Merge boxes that overlap on the X-axis and are vertically close.

    This handles OpenPose skeletons where upper/lower body parts are
    separated by a large vertical gap but aligned horizontally.
    """
    if not boxes:
        return boxes

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        new_merged = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            x0, y0, x1, y1 = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                jx0, jy0, jx1, jy1 = merged[j]

                overlap_x0 = max(x0, jx0)
                overlap_x1 = min(x1, jx1)
                overlap_w = max(0, overlap_x1 - overlap_x0 + 1)
                min_w = min(x1 - x0 + 1, jx1 - jx0 + 1)

                if min_w > 0 and overlap_w / min_w >= x_overlap_ratio:
                    gap_y0 = max(y0, jy0)
                    gap_y1 = min(y1, jy1)
                    if gap_y1 >= gap_y0:
                        vertical_dist = 0
                    else:
                        vertical_dist = gap_y0 - gap_y1 - 1

                    if vertical_dist <= vertical_gap:
                        x0, y0 = min(x0, jx0), min(y0, jy0)
                        x1, y1 = max(x1, jx1), max(y1, jy1)
                        used[j] = True
                        changed = True

            new_merged.append((x0, y0, x1, y1))
            used[i] = True
        merged = new_merged
    return merged


def _sort_boxes_spatial(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    return sorted(boxes, key=lambda b: (b[1], b[0]))


def split_sprite_sheet(
    image: Image.Image,
    min_size: int = MIN_COMPONENT_SIZE,
    merge_distance: int = MERGE_DISTANCE,
    vertical_gap: int = 250,
) -> list[Image.Image]:
    mask = _image_to_mask(image)
    labeled, n_components = label(mask.astype(np.int32))
    logger.info("Found %d connected components", n_components)

    boxes = []
    for comp_id in range(1, n_components + 1):
        ys, xs = np.where(labeled == comp_id)
        x0, y0, x1, int_y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        w, h = x1 - x0 + 1, int_y1 - y0 + 1
        if w >= min_size and h >= min_size:
            boxes.append((x0, y0, x1, int_y1))

    logger.info("Kept %d components after size filter (min=%d)", len(boxes), min_size)

    boxes = _merge_column_aligned_boxes(boxes, vertical_gap=vertical_gap)
    logger.info("After column-aware merging: %d components", len(boxes))

    boxes = _sort_boxes_spatial(boxes)

    frames = []
    for x0, y0, x1, y1 in boxes:
        frame = image.crop((x0, y0, x1 + 1, y1 + 1))
        frames.append(frame)

    return frames


def split_sprite_sheet_from_path(
    path: str | Path,
    min_size: int = MIN_COMPONENT_SIZE,
    merge_distance: int = MERGE_DISTANCE,
    vertical_gap: int = 250,
) -> list[Image.Image]:
    image = Image.open(path)
    return split_sprite_sheet(image, min_size=min_size, merge_distance=merge_distance, vertical_gap=vertical_gap)


def split_pose_pair(
    openpose_path: str | Path,
    depth_path: str | Path,
    output_dir: str | Path,
    prefix: str = "frame",
    min_size: int = MIN_COMPONENT_SIZE,
    merge_distance: int = MERGE_DISTANCE,
) -> tuple[list[Path], list[Path]]:
    output_dir = Path(output_dir)
    op_dir = output_dir / "openpose"
    dp_dir = output_dir / "depth"
    op_dir.mkdir(parents=True, exist_ok=True)
    dp_dir.mkdir(parents=True, exist_ok=True)

    op_frames = split_sprite_sheet_from_path(openpose_path, min_size, merge_distance)
    dp_frames = split_sprite_sheet_from_path(depth_path, min_size, merge_distance)

    n = min(len(op_frames), len(dp_frames))
    op_paths: list[Path] = []
    dp_paths: list[Path] = []

    for i in range(n):
        op_name = f"{prefix}_{i + 1:04d}.png"
        dp_name = f"{prefix}_{i + 1:04d}.png"
        op_path = op_dir / op_name
        dp_path = dp_dir / dp_name
        op_frames[i].save(op_path)
        dp_frames[i].save(dp_path)
        op_paths.append(op_path)
        dp_paths.append(dp_path)

    return op_paths, dp_paths
