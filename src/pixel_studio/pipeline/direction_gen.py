from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from pixel_studio.pipeline.controlnet_engine import (
    build_openpose_unit,
    build_reference_unit,
    process_reference_image,
)

if TYPE_CHECKING:
    from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)

DIRECTION_PROMPTS = {
    "east": "facing right/east, side view",
    "west": "facing left/west, side view",
    "north": "facing away/north, back view",
}

NEGATIVE_PROMPT = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, high resolution, complex background, shadow, "
    "multiple characters, two characters, group, crowd, companion, pet, "
    "cropped, blurry, noisy, extra limbs, extra heads, "
    "split image, collage, sprite sheet, side by side, "
    "different outfit, different clothes, different accessories, different armor, "
    "different weapon, different hair, redesigned, reimagined, variant"
)


async def generate_directions(
    backend: BackEnd,
    anchor_image: Image.Image,
    output_dir: str | Path,
    checkpoint: str | None = None,
    loras: list[tuple[str, float]] | None = None,
    seed: int = -1,
    strength: float = 0.45,
    steps: int = 30,
    cfg_scale: float = 7.0,
    sampler: str = "euler",
    clip_skip: int = 1,
    controlnet_available: bool = False,
    weight_openpose: float = 1.0,
    weight_reference: float = 0.8,
    openpose_frames: dict[str, list[Path]] | None = None,
    depth_frames: dict[str, list[Path]] | None = None,
) -> dict[str, Image.Image]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_b64 = process_reference_image(anchor_image) if controlnet_available else None

    results: dict[str, Image.Image] = {}

    for direction, direction_desc in DIRECTION_PROMPTS.items():
        prompt = (
            f"1person, solo, intended use: directional anchor sprite for a top-down 2D game.\n\n"
            f"This image MUST be the SAME CHARACTER as the input image. "
            f"Preserve the EXACT same clothing, armor, hair, colors, accessories, and proportions. "
            f"Do NOT change, add, or remove any outfit elements.\n\n"
            f"Create EXACTLY ONE full-body {direction_desc} character anchor "
            f"on a 1024x1024 square canvas. SOLO character only, no other figures.\n\n"
            f"Style: polished 16-bit JRPG pixel art, crisp chunky pixels, "
            f"readable silhouette, dark outline clusters, limited 8-12 color palette.\n\n"
            f"Background: exact #00FF00 chroma green, flat opaque, no transparency, no scenery.\n\n"
            f"Restrictive constraints: simple 16-bit era pixel art, low fidelity, "
            f"chunky readable silhouette, big pixel clusters, no ornate trim."
        )

        controlnet_units = []

        if controlnet_available:
            if openpose_frames and direction in openpose_frames and openpose_frames[direction]:
                op_path = openpose_frames[direction][0]
                import base64 as b64_mod
                with open(op_path, "rb") as f:
                    op_b64 = b64_mod.b64encode(f.read()).decode()
                controlnet_units.append(build_openpose_unit(op_b64, weight=weight_openpose))

            if depth_frames and direction in depth_frames and depth_frames[direction]:
                dp_path = depth_frames[direction][0]
                import base64 as b64_mod
                with open(dp_path, "rb") as f:
                    dp_b64 = b64_mod.b64encode(f.read()).decode()
                from pixel_studio.pipeline.controlnet_engine import build_depth_unit
                controlnet_units.append(build_depth_unit(dp_b64, weight=0.4))

            if ref_b64 and weight_reference > 0:
                controlnet_units.append(build_reference_unit(ref_b64, weight=weight_reference))

        img2img_kwargs = dict(
            prompt=prompt,
            image=anchor_image,
            negative_prompt=NEGATIVE_PROMPT,
            checkpoint=checkpoint,
            strength=strength,
            width=1024,
            height=1024,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            loras=loras,
            sampler_name=sampler,
            clip_skip=clip_skip,
        )
        if controlnet_units:
            img2img_kwargs["controlnet"] = controlnet_units

        result = await backend.img2img(**img2img_kwargs)

        if result.images:
            img = result.images[0]
            path = output_dir / f"{direction}-anchor-raw.png"
            img.save(path)
            results[direction] = img
            logger.info("Generated %s anchor: %s", direction, path)

    return results
