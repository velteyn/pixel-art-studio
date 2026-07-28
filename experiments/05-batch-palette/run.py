"""05 — Batch Palette Quantization

Tests whether quantizing all frames together (batch) produces
more consistent colors than quantizing each frame individually.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image

from experiments.shared.pixel_snap import quantize_palette

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("experiments/05-batch-palette/results")
SOURCE_DIR = Path("experiments/04-pixelate-last-pipeline/results/pixel-last")

N_FRAMES = 8
N_COLORS = 32


async def run() -> None:
    per_frame_dir = OUTPUT_DIR / "per-frame"
    batch_dir = OUTPUT_DIR / "batch"
    per_frame_dir.mkdir(parents=True, exist_ok=True)
    batch_dir.mkdir(parents=True, exist_ok=True)

    # Load frames (use the pre-quantization hi-res frames)
    frames: list[Image.Image] = []
    for i in range(N_FRAMES):
        path = SOURCE_DIR / f"02-frame-hr-{i+1:02d}.png"
        if path.exists():
            frames.append(Image.open(path).convert("RGBA"))
        else:
            logger.warning("Missing frame: %s", path)

    if not frames:
        logger.error("No source frames found in %s", SOURCE_DIR)
        return

    # ── Per-frame quantization ──
    logger.info("Quantizing per-frame...")
    for i, frame in enumerate(frames):
        q = quantize_palette(frame, num_colors=N_COLORS, dither=False)
        q.save(per_frame_dir / f"frame-{i+1:02d}.png")

    # ── Batch quantization ──
    logger.info("Quantizing as batch...")
    total_w = sum(f.width for f in frames)
    max_h = max(f.height for f in frames)
    combined = Image.new("RGBA", (total_w, max_h), (0, 0, 0, 0))
    x = 0
    for f in frames:
        combined.paste(f, (x, 0))
        x += f.width

    q_combined = quantize_palette(combined, num_colors=N_COLORS, dither=False)
    x = 0
    for i, f in enumerate(frames):
        frame = q_combined.crop((x, 0, x + f.width, f.height))
        frame.save(batch_dir / f"frame-{i+1:02d}.png")
        x += f.width

    # ── Extract palettes for comparison ──
    logger.info("Comparing palette diversity...")
    for mode, src_dir in [("per-frame", per_frame_dir), ("batch", batch_dir)]:
        all_colors = set()
        for p in sorted(src_dir.glob("frame_*.png")):
            img = Image.open(p).convert("RGB")
            colors = img.getcolors()
            if colors:
                all_colors.update(c for _, c in colors)
        logger.info("  %s: %d unique colors across all frames", mode, len(all_colors))

    logger.info("Done — compare %s vs %s", per_frame_dir, batch_dir)


if __name__ == "__main__":
    import asyncio
    asyncio.run(run())
