from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)

DIRECTION_PROMPTS = {
    "east": "facing right/east, side view, same character identity",
    "west": "facing left/west, side view, same character identity",
    "north": "facing away/north, back view, same character identity",
}

NEGATIVE_PROMPT = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, high resolution, complex background, shadow, "
    "multiple characters, cropped, blurry, noisy"
)


async def generate_directions(
    backend: BackEnd,
    anchor_image: Image.Image,
    output_dir: str | Path,
    checkpoint: str | None = None,
    loras: list[tuple[str, float]] | None = None,
    seed: int = -1,
) -> dict[str, Image.Image]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Image.Image] = {}

    for direction, direction_desc in DIRECTION_PROMPTS.items():
        prompt = (
            f"Intended use: directional anchor sprite for a top-down 2D game.\n\n"
            f"Image 1 role: identity reference from the snapped south anchor.\n"
            f"Preserve the exact approved anchor sprite identity.\n\n"
            f"Create one full-body {direction_desc} character anchor "
            f"on a 1024x1024 square canvas.\n\n"
            f"Style: polished 16-bit JRPG pixel art, crisp chunky pixels, "
            f"readable silhouette, dark outline clusters, limited 8-12 color palette.\n\n"
            f"Background: exact #00FF00 chroma green, flat opaque, no transparency.\n\n"
            f"Restrictive constraints: simple 16-bit era pixel art, low fidelity, "
            f"chunky readable silhouette, big pixel clusters, no ornate trim."
        )

        result = await backend.img2img(
            prompt=prompt,
            image=anchor_image,
            negative_prompt=NEGATIVE_PROMPT,
            strength=0.65,
            width=1024,
            height=1024,
            steps=30,
            cfg_scale=7.0,
            seed=seed,
            loras=loras,
        )

        if result.images:
            img = result.images[0]
            path = output_dir / f"{direction}-anchor-raw.png"
            img.save(path)
            results[direction] = img
            logger.info("Generated %s anchor: %s", direction, path)

    return results
