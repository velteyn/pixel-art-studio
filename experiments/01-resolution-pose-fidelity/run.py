"""01 — Resolution & Pose Fidelity

Tests whether higher resolution improves ControlNet pose adherence.
Generates the same character with the same OpenPose frame at
4 resolutions and saves the results for visual comparison.
"""

from __future__ import annotations

import logging
from pathlib import Path

from experiments.shared.client import WebUIClient
from experiments.shared.controlnet_builders import build_openpose_unit

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

POSE_PATH = Path("poses/walk/openpose/frame_0001.png")
PROMPT = (
    "1person, solo, a young man in a simple tunic and trousers, "
    "empty hands, no weapon, "
    "facing forward, standing on solid flat lime green background, "
    "plain empty background, no scenery, no effects, "
    "polished 16-bit JRPG pixel art, crisp chunky pixels, dark outline clusters"
)
NEGATIVE = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, complex background, shadow, multiple characters, "
    "electricity, lightning, magic, glow, energy, sparkles, aura, "
    "background pattern, texture, gradient, scenery, landscape, props, "
    "weapon, sword, shield, dagger, spear, axe, bow, gun, item, object in hands, holding"
)
OUTPUT_DIR = Path("experiments/01-resolution-pose-fidelity/results")

RESOLUTIONS = [
    ("512", 512, 512),
    ("768", 768, 768),
    ("1024", 1024, 1024),
    ("1280", 1280, 1280),
]

CHECKPOINT = "aziibpixelmix_v10"
SEED = 42


async def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not POSE_PATH.exists():
        logger.error("OpenPose frame not found: %s", POSE_PATH)
        return

    op_b64 = POSE_PATH.read_bytes()
    import base64
    op_b64_str = base64.b64encode(op_b64).decode()

    async with WebUIClient() as client:
        ok = await client.check_connection()
        if not ok:
            logger.error("Cannot connect to SD WebUI")
            return

        await client.switch_checkpoint(CHECKPOINT)
        logger.info("Switched to checkpoint: %s", CHECKPOINT)

        for label, w, h in RESOLUTIONS:
            logger.info("Generating at %s...", label)
            units = [build_openpose_unit(op_b64_str)]
            img = await client.txt2img(
                prompt=PROMPT,
                negative_prompt=NEGATIVE,
                width=w,
                height=h,
                seed=SEED,
                controlnet=units,
            )
            if img:
                path = OUTPUT_DIR / f"{label}.png"
                img.save(path)
                logger.info("Saved: %s", path)
            else:
                logger.warning("No image returned for %s", label)

    logger.info("Done — compare results in %s", OUTPUT_DIR)


if __name__ == "__main__":
    import asyncio
    asyncio.run(run())
