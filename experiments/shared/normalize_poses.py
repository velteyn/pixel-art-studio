"""Normalize pose reference images for ControlNet.

OpenPose ControlNet expects bright white skeleton lines on pure black.
Depth ControlNet expects full-range grayscale (near=light, far=dark).
PoseMy.Art exports are faint-gray-on-near-black, so we boost contrast.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image, ImageOps

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

WALK_DIR = Path("poses/walk")


def normalize_openpose(src: Path, dst: Path) -> None:
    img = Image.open(src).convert("L")
    # Auto-contrast, then hard threshold: anything above dark -> white
    img = ImageOps.autocontrast(img)
    img = img.point(lambda p: 255 if p > 40 else 0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)


def normalize_depth(src: Path, dst: Path) -> None:
    img = Image.open(src).convert("L")
    # PoseMy.Art depth: lighter = closer already? Their exports were dark
    # (mean 11). We want: character (near) = white, background (far) = black.
    # Threshold dark background to pure black, keep/boost the character light.
    img = img.point(lambda p: 0 if p < 15 else p)
    img = ImageOps.autocontrast(img)
    # Now character should be bright, background black. No invert.
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst)


def main() -> None:
    for src_dir, dst_dir, fn in [
        ("openpose", "openpose_norm", normalize_openpose),
        ("depth", "depth_norm", normalize_depth),
    ]:
        src_root = WALK_DIR / src_dir
        dst_root = WALK_DIR / dst_dir
        frames = sorted(src_root.glob("frame_*.png"))
        for f in frames:
            fn(f, dst_root / f.name)
            logger.info("%s -> %s", f, dst_root / f.name)


if __name__ == "__main__":
    main()
