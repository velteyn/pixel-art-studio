"""06 — Realistic Model + Strong Pose ControlNet

Tests whether Juggernaut (clean hands) can be forced to follow the
OpenPose skeleton by raising the OpenPose weight and adding a Depth
unit. Sweeps several weight combos in one run.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path

from experiments.shared.client import WebUIClient
from experiments.shared.controlnet_builders import build_openpose_unit, build_depth_unit

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

OPENPOSE_PATH = Path("poses/walk/openpose_norm/frame_0001.png")
DEPTH_PATH = Path("poses/walk/depth_norm/frame_0001.png")
OUTPUT_DIR = Path("experiments/06-realistic-strong-pose/results")

PROMPT = (
    "1person, solo, a young man in a simple tunic and trousers, "
    "empty hands, no weapon, "
    "facing forward, standing on solid flat lime green background, "
    "plain empty background, no scenery, no effects"
)
NEGATIVE = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, complex background, shadow, multiple characters, "
    "weapon, sword, shield, dagger, spear, axe, bow, gun, item, object in hands, holding"
)

CHECKPOINT = "liberty_main"
SEED = 42

# (label, openpose_weight, include_depth, depth_weight)
COMBOS = [
    ("op1.0", 1.0, False, 0.0),
    ("op1.0+depth0.4", 1.0, True, 0.4),
    ("op1.2+depth0.4", 1.2, True, 0.4),
]


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


async def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not OPENPOSE_PATH.exists():
        logger.error("OpenPose frame missing: %s", OPENPOSE_PATH)
        return

    op_b64 = _b64(OPENPOSE_PATH)
    dp_b64 = _b64(DEPTH_PATH) if DEPTH_PATH.exists() else None

    async with WebUIClient() as client:
        ok = await client.check_connection()
        if not ok:
            logger.error("Cannot connect to SD WebUI")
            return

        await client.switch_checkpoint(CHECKPOINT)
        logger.info("Checkpoint: %s", CHECKPOINT)

        for label, op_w, use_depth, dp_w in COMBOS:
            logger.info("Combo: %s", label)
            units = [build_openpose_unit(op_b64, weight=op_w)]
            if use_depth and dp_b64:
                units.append(build_depth_unit(dp_b64, weight=dp_w))

            img = await client.txt2img(
                prompt=PROMPT,
                negative_prompt=NEGATIVE,
                width=1024,
                height=1024,
                seed=SEED,
                controlnet=units,
            )
            if img:
                path = OUTPUT_DIR / f"{label}.png"
                img.save(path)
                logger.info("Saved: %s", path)
            else:
                logger.warning("No image for %s", label)

    logger.info("Done")


if __name__ == "__main__":
    import asyncio
    asyncio.run(run())
