from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def align_frames(
    frames: list[Image.Image],
    output_dir: str | Path,
    action_name: str = "action",
    cell_size: int = 256,
    anchor_x: int = 128,
    anchor_y: int = 255,
) -> list[Image.Image]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    aligned: list[Image.Image] = []

    for idx, frame in enumerate(frames):
        arr = np.array(frame.convert("RGBA"))
        alpha = arr[:, :, 3]

        rows = np.any(alpha > 0, axis=1)
        cols = np.any(alpha > 0, axis=0)

        if not rows.any():
            logger.warning("Empty frame %d in %s, skipping", idx, action_name)
            continue

        y_min, y_max = np.where(rows)[0][[0, -1]]
        x_min, x_max = np.where(cols)[0][[0, -1]]

        sprite_h = y_max - y_min + 1
        sprite_w = x_max - x_min + 1

        sprite = arr[y_min:y_max + 1, x_min:x_max + 1]

        canvas = np.zeros((cell_size, cell_size, 4), dtype=np.uint8)

        foot_y = anchor_y
        top_y = foot_y - sprite_h
        left_x = anchor_x - sprite_w // 2

        if top_y < 0:
            top_y = 0
            foot_y = sprite_h
        if left_x < 0:
            left_x = 0
        if left_x + sprite_w > cell_size:
            left_x = cell_size - sprite_w

        paste_y = top_y
        paste_x = left_x

        end_y = min(paste_y + sprite_h, cell_size)
        end_x = min(paste_x + sprite_w, cell_size)
        copy_h = end_y - paste_y
        copy_w = end_x - paste_x

        canvas[paste_y:end_y, paste_x:end_x] = sprite[:copy_h, :copy_w]

        aligned_frame = Image.fromarray(canvas)
        frame_path = output_dir / f"{action_name}_aligned_{idx:03d}.png"
        aligned_frame.save(frame_path)
        aligned.append(aligned_frame)

    logger.info("Aligned %d frames for %s", len(aligned), action_name)
    return aligned
