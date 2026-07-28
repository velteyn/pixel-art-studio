from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

FRAME_FILE_PATTERN = "frame_*.png"
OPENPOSE_DIR = "openpose"
DEPTH_DIR = "depth"


class ActionAvailability(NamedTuple):
    action: str
    openpose_count: int
    depth_count: int


class PoseRegistry:
    def __init__(self, poses_root: str | Path) -> None:
        self._root = Path(poses_root)

    @property
    def root(self) -> Path:
        return self._root

    def get_available_actions(self) -> list[ActionAvailability]:
        if not self._root.is_dir():
            return []

        actions = []
        for action_dir in sorted(self._root.iterdir()):
            if not action_dir.is_dir():
                continue
            op_count = self._count_frames(action_dir / OPENPOSE_DIR)
            dp_count = self._count_frames(action_dir / DEPTH_DIR)
            if op_count > 0 or dp_count > 0:
                actions.append(ActionAvailability(
                    action=action_dir.name,
                    openpose_count=op_count,
                    depth_count=dp_count,
                ))
        return actions

    def get_frame_paths(self, action: str, frame_type: str = "openpose") -> list[Path]:
        frame_dir = self._root / action / frame_type
        if not frame_dir.is_dir():
            return []
        return sorted(frame_dir.glob(FRAME_FILE_PATTERN))

    def has_action(self, action: str) -> bool:
        action_dir = self._root / action
        return action_dir.is_dir()

    def get_frame_count(self, action: str, frame_type: str = "openpose") -> int:
        return self._count_frames(self._root / action / frame_type)

    def _count_frames(self, directory: Path) -> int:
        if not directory.is_dir():
            return 0
        return len(list(directory.glob(FRAME_FILE_PATTERN)))


def generate_placeholder(action: str, frame_index: int, width: int = 512, height: int = 512) -> Image.Image:
    img = Image.new("RGBA", (width, height), (50, 50, 50, 255))
    draw = ImageDraw.Draw(img)

    border_size = 4
    draw.rectangle(
        [border_size, border_size, width - border_size - 1, height - border_size - 1],
        outline=(100, 100, 100, 255),
        width=border_size,
    )

    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()

    text = f"{action}"
    sub_text = f"Frame {frame_index + 1}"
    placeholder_text = "[PLACEHOLDER]"

    bbox_text = draw.textbbox((0, 0), text, font=font)
    tw = bbox_text[2] - bbox_text[0]

    bbox_sub = draw.textbbox((0, 0), sub_text, font=font)
    sw = bbox_sub[2] - bbox_sub[0]

    bbox_ph = draw.textbbox((0, 0), placeholder_text, font=font)
    pw = bbox_ph[2] - bbox_ph[0]

    cx = width // 2
    cy = height // 2

    draw.text((cx - tw // 2, cy - 40), text, fill=(200, 200, 200, 255), font=font)
    draw.text((cx - sw // 2, cy - 10), sub_text, fill=(180, 180, 180, 255), font=font)
    draw.text((cx - pw // 2, cy + 20), placeholder_text, fill=(255, 200, 50, 255), font=font)

    return img


def generate_placeholders_for_action(
    action: str,
    frame_count: int,
    width: int = 512,
    height: int = 512,
) -> list[Image.Image]:
    return [generate_placeholder(action, i, width, height) for i in range(frame_count)]
