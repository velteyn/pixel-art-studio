"""03 — ControlNet Input Sizing

Tests whether uniform ControlNet input sizing prevents proportion drift.
Compares native-sized vs uniformly-resized OpenPose frames.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path

from PIL import Image

from experiments.shared.client import WebUIClient
from experiments.shared.controlnet_builders import build_openpose_unit

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

POSE_DIR = Path("poses/walk/openpose")
PROMPT = (
    "1person, solo, a knight in silver armor with a blue cape, "
    "facing forward, standing on #00FF00 chroma green background"
)
NEGATIVE = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, complex background, shadow, multiple characters"
)
OUTPUT_DIR = Path("experiments/03-controlnet-sizing/results")

CANVAS_SIZE = 1024
SEED = 42


def _resize_to_canvas(image: Image.Image, canvas_size: int) -> Image.Image:
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (128, 128, 128, 255))
    w, h = image.size
    scale = min(canvas_size / w, canvas_size / h) * 0.8
    new_w, new_h = int(w * scale), int(h * scale)
    resized = image.resize((new_w, new_h), Image.LANCZOS)
    x = (canvas_size - new_w) // 2
    y = (canvas_size - new_h) // 2
    canvas.paste(resized, (x, y), resized if resized.mode == "RGBA" else None)
    return canvas


def _image_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _b64_to_image(data: str) -> Image.Image:
    buf = io.BytesIO(base64.b64decode(data))
    return Image.open(buf)


async def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(POSE_DIR.glob("frame_*.png"))[:4]
    if not frame_paths:
        logger.error("No pose frames found in %s", POSE_DIR)
        return

    native_dir = OUTPUT_DIR / "native"
    uniform_dir = OUTPUT_DIR / "uniform"
    native_dir.mkdir(exist_ok=True)
    uniform_dir.mkdir(exist_ok=True)

    async with WebUIClient() as client:
        ok = await client.check_connection()
        if not ok:
            logger.error("Cannot connect to SD WebUI")
            return

        for mode_name, frames_dir, resize_fn in [
            ("native", native_dir, lambda img: img),
            ("uniform", uniform_dir, lambda img: _resize_to_canvas(img, CANVAS_SIZE)),
        ]:
            logger.info("Testing mode: %s", mode_name)
            for i, fp in enumerate(frame_paths):
                pose_img = Image.open(fp).convert("RGBA")
                processed = resize_fn(pose_img)
                b64 = _image_to_b64(processed)
                units = [build_openpose_unit(b64)]

                img = await client.txt2img(
                    prompt=PROMPT,
                    negative_prompt=NEGATIVE,
                    width=CANVAS_SIZE,
                    height=CANVAS_SIZE,
                    seed=SEED + i,
                    controlnet=units,
                )
                if img:
                    path = frames_dir / f"frame_{i+1:04d}.png"
                    img.save(path)
                    logger.info("Saved: %s", path)
                else:
                    logger.warning("No image for frame %d in %s mode", i + 1, mode_name)

    logger.info("Done — compare %s vs %s", native_dir, uniform_dir)


if __name__ == "__main__":
    import asyncio
    asyncio.run(run())
