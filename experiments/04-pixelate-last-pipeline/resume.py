"""Resume pixel-last pipeline: finish frames 5-8."""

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

POSE_OPENPOSE_DIR = Path("poses/walk/openpose_norm")
POSE_DEPTH_DIR = Path("poses/walk/depth_norm")
OUTPUT_DIR = Path("experiments/04-pixelate-last-pipeline/results/pixel-last")

DESCRIPTION = "a young man in a simple tunic and trousers"
NEGATIVE = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, complex background, shadow, multiple characters, "
    "electricity, lightning, magic, glow, energy, sparkles, aura, "
    "background pattern, texture, gradient, scenery, landscape, props, "
    "weapon, sword, shield, dagger, spear, axe, bow, gun, item, object in hands, holding, "
    "frame bleeding, extra limbs, extra heads, extra feet, extra legs"
)
HR_PROMPT = (
    f"1person, solo, {DESCRIPTION}, empty hands, no weapon, "
    "facing forward, standing on solid flat lime green background, "
    "plain empty background, no scenery, no effects, "
    "high detail, sharp focus, clean edges, full body"
)

SEED = 42
START = 5  # 1-indexed, resume at frame 5


def _image_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


async def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    op_paths = sorted(POSE_OPENPOSE_DIR.glob("frame_*.png"))
    dp_paths = sorted(POSE_DEPTH_DIR.glob("frame_*.png"))

    anchor_path = OUTPUT_DIR / "01-anchor-hr.png"
    if not anchor_path.exists():
        logger.error("Anchor missing, cannot resume")
        return

    ref_b64 = _image_to_b64(Image.open(anchor_path).convert("RGBA"))

    async with WebUIClient() as client:
        ok = await client.check_connection()
        if not ok:
            logger.error("Cannot connect")
            return

        await client.switch_checkpoint("liberty_main")

        for i in range(START - 1, 8):
            op_b64 = _image_to_b64(Image.open(op_paths[i]).convert("RGBA"))
            dp_b64 = _image_to_b64(Image.open(dp_paths[i]).convert("RGBA"))
            ref_for_frame = ref_b64 if i > 0 else None

            units = [build_openpose_unit(op_b64), build_depth_unit(dp_b64)]
            if ref_for_frame:
                units.append(build_reference_unit(ref_for_frame))

            frame = await client.txt2img(
                prompt=HR_PROMPT,
                negative_prompt=NEGATIVE,
                width=1024, height=1024,
                seed=SEED + i,
                controlnet=units,
            )
            if frame:
                frame.save(OUTPUT_DIR / f"02-frame-hr-{i+1:02d}.png")
                snapped = apply_mixel_fix(frame, num_colors=32, dither=False, pixel_snap=True, grid_size=8)
                snapped.save(OUTPUT_DIR / f"03-pixelated-{i+1:02d}.png")
                logger.info("Frame %d done", i + 1)

    logger.info("Done")


if __name__ == "__main__":
    import asyncio
    asyncio.run(run())
