from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

CHROMA_THRESHOLD = 60
CHROMA_COLOR = np.array([0, 255, 0])


def recover_frames(
    pose_board: Image.Image,
    output_dir: str | Path,
    action_name: str = "action",
    expected_frames: int = 8,
    cols: int = 4,
    padding_margin: int = 10,
) -> list[Image.Image]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    board = np.array(pose_board.convert("RGBA"))
    h, w = board.shape[:2]
    cell_w = w // cols
    cell_h = h // (h // cell_w) if cell_w > 0 else h

    frames: list[Image.Image] = []

    for idx in range(expected_frames):
        row = idx // cols
        col = idx % cols
        x1 = col * cell_w
        y1 = row * cell_h
        x2 = min(x1 + cell_w, w)
        y2 = min(y1 + cell_h, h)

        cell = board[y1:y2, x1:x2]
        mask = _chroma_mask(cell)

        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            logger.warning("No foreground in frame %d of %s", idx, action_name)
            continue

        fx1, fy1 = max(xs.min() - padding_margin, 0), max(ys.min() - padding_margin, 0)
        fx2, fy2 = min(xs.max() + padding_margin, cell_w), min(ys.max() + padding_margin, cell_h)

        fg_crop = cell[fy1:fy2, fx1:fx2]
        frame = Image.fromarray(fg_crop)

        frame_path = output_dir / f"{action_name}_frame_{idx:03d}.png"
        frame.save(frame_path)
        frames.append(frame)

    logger.info("Recovered %d frames for %s", len(frames), action_name)
    return frames


def _chroma_mask(cell: np.ndarray) -> np.ndarray:
    rgb = cell[:, :, :3].astype(np.int16)
    diff = np.abs(rgb - CHROMA_COLOR).max(axis=2)
    mask = np.where(diff > CHROMA_THRESHOLD, 255, 0).astype(np.uint8)
    return mask
