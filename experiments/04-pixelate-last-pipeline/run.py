"""04 — Pixelate-Last Pipeline (End-to-End)

Tests the full pipeline both ways: pixel-first (current) vs
pixel-last (proposed). Generates walk frames using both approaches
and saves intermediate results for comparison.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

from PIL import Image

from experiments.shared.client import WebUIClient
from experiments.shared.controlnet_builders import build_openpose_unit, build_depth_unit, build_reference_unit
from experiments.shared.pixel_snap import apply_mixel_fix

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

POSE_OPENPOSE_DIR = Path("poses/walk/openpose")
POSE_DEPTH_DIR = Path("poses/walk/depth")
OUTPUT_DIR = Path("experiments/04-pixelate-last-pipeline/results")

DESCRIPTION = "a knight in silver armor with a blue cape"

CHARACTER_PROMPT = (
    "1person, solo, {desc}, "
    "facing forward, centered on a 1024x1024 square canvas with generous margin, "
    "{style} on #00FF00 chroma green flat opaque background"
)
POSITIVE = (
    "intended use: a reusable walking animation spritesheet for a top-down 2D game. "
    "Same already-approved sprite character, keep this as the same character, not a redesign. "
    "Create 8 readable walk cycle poses. Frame 1 is contact pose, frame 8 completes the cycle. "
    "Consistent stride length, arms swinging naturally. "
    "{style} on #00FF00 chroma green background."
)
NEGATIVE = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, complex background, shadow, multiple characters, "
    "frame bleeding, extra limbs, extra heads"
)

SEED = 42
N_FRAMES = 8


def _image_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


async def run() -> None:
    pixel_first_dir = OUTPUT_DIR / "pixel-first"
    pixel_last_dir = OUTPUT_DIR / "pixel-last"
    pixel_first_dir.mkdir(parents=True, exist_ok=True)
    pixel_last_dir.mkdir(parents=True, exist_ok=True)

    op_paths = sorted(POSE_OPENPOSE_DIR.glob("frame_*.png"))[:N_FRAMES]
    dp_paths = sorted(POSE_DEPTH_DIR.glob("frame_*.png"))[:N_FRAMES]

    if not op_paths:
        logger.error("No OpenPose frames in %s", POSE_OPENPOSE_DIR)

    async with WebUIClient() as client:
        ok = await client.check_connection()
        if not ok:
            logger.error("Cannot connect to SD WebUI")
            return

        # ── Pixel-first: current pipeline ──
        logger.info("=== Pixel-First Pipeline ===")
        await client.switch_checkpoint("aziibpixelmix_v10")

        pixel_style = "polished 16-bit JRPG pixel art, crisp chunky pixels, dark outline clusters, big pixel clusters"
        anchor = await client.txt2img(
            prompt=CHARACTER_PROMPT.format(desc=DESCRIPTION, style=pixel_style),
            negative_prompt=NEGATIVE,
            width=1024, height=1024, seed=SEED,
        )
        if anchor:
            anchor.save(pixel_first_dir / "01-anchor.png")

            # Generate walk frames with triple-ControlNet
            ref_b64 = _image_to_b64(anchor)
            for i in range(N_FRAMES):
                op_b64 = _image_to_b64(Image.open(op_paths[i]).convert("RGBA")) if i < len(op_paths) else None
                dp_b64 = _image_to_b64(Image.open(dp_paths[i]).convert("RGBA")) if i < len(dp_paths) else None
                ref_for_frame = ref_b64 if i > 0 else None

                units = []
                if op_b64:
                    units.append(build_openpose_unit(op_b64))
                if dp_b64:
                    units.append(build_depth_unit(dp_b64))
                if ref_for_frame:
                    units.append(build_reference_unit(ref_for_frame))

                frame = await client.txt2img(
                    prompt=POSITIVE.format(style=pixel_style),
                    negative_prompt=NEGATIVE,
                    width=1024, height=1024,
                    seed=SEED + i,
                    controlnet=units if units else None,
                )
                if frame:
                    frame.save(pixel_first_dir / f"02-frame-{i+1:02d}.png")
                    snapped = apply_mixel_fix(frame, num_colors=32, dither=False, pixel_snap=True, grid_size=8)
                    snapped.save(pixel_first_dir / f"03-snapped-{i+1:02d}.png")

        # ── Pixel-last: proposed pipeline ──
        logger.info("=== Pixel-Last Pipeline ===")
        await client.switch_checkpoint("Juggernaut_X_RunDiffusion")

        realistic_style = "high detail, sharp focus, clean edges, full illustration quality"
        anchor_hr = await client.txt2img(
            prompt=CHARACTER_PROMPT.format(desc=DESCRIPTION, style=realistic_style),
            negative_prompt=NEGATIVE,
            width=1024, height=1024, seed=SEED,
        )
        if anchor_hr:
            anchor_hr.save(pixel_last_dir / "01-anchor-hr.png")

            ref_b64 = _image_to_b64(anchor_hr)
            for i in range(N_FRAMES):
                op_b64 = _image_to_b64(Image.open(op_paths[i]).convert("RGBA")) if i < len(op_paths) else None
                dp_b64 = _image_to_b64(Image.open(dp_paths[i]).convert("RGBA")) if i < len(dp_paths) else None
                ref_for_frame = ref_b64 if i > 0 else None

                units = []
                if op_b64:
                    units.append(build_openpose_unit(op_b64))
                if dp_b64:
                    units.append(build_depth_unit(dp_b64))
                if ref_for_frame:
                    units.append(build_reference_unit(ref_for_frame))

                frame = await client.txt2img(
                    prompt=POSITIVE.format(style="full illustration, sharp focus, consistent character"),
                    negative_prompt=NEGATIVE,
                    width=1024, height=1024,
                    seed=SEED + i,
                    controlnet=units if units else None,
                )
                if frame:
                    frame.save(pixel_last_dir / f"02-frame-hr-{i+1:02d}.png")
                    # Pixelate everything at the very end
                    snapped = apply_mixel_fix(frame, num_colors=32, dither=False, pixel_snap=True, grid_size=8)
                    snapped.save(pixel_last_dir / f"03-pixelated-{i+1:02d}.png")

    logger.info("Done — compare %s vs %s", pixel_first_dir, pixel_last_dir)


if __name__ == "__main__":
    import asyncio
    asyncio.run(run())
