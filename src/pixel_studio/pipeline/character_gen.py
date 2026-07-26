from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)

SOUTH_ANCHOR_PROMPT = """\
Intended use: create a lower-fidelity production sprite anchor for a top-down 2D game.

Create one full-body south-facing / front-facing character anchor on a 1024x1024 square canvas.

Style target:
- polished 16-bit / early 32-bit JRPG character sprite style
- lower fidelity than the reference
- simpler shapes and fewer fine details
- crisp chunky pixel art
- readable silhouette
- dark outline clusters
- designed to fit cleanly inside future 256x256 animation cells

Composition:
- exactly one full-body character
- facing screen/front/south
- centered
- full body visible
- generous margin on all sides
- neutral upright pose
- no held weapons (effects live in attack sheets only)

Background:
- exact #00FF00 chroma green, flat opaque
- no transparency
- no shadow under character

Character identity:
- {character_description}

Restrictive constraints (the prompt-discipline lever):
- deliberately simple 16-bit era pixel art
- low fidelity
- chunky readable silhouette
- compact body proportions
- large simple head
- limited 8-12 color palette
- big pixel clusters
- no ornate trim
- no tiny accessories
- no jewelry
"""

NEGATIVE_PROMPT = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, high resolution, complex background, shadow, "
    "multiple characters, cropped, blurry, noisy"
)


async def generate_anchor(
    backend: BackEnd,
    character_description: str,
    output_dir: str | Path,
    checkpoint: str | None = None,
    loras: list[tuple[str, float]] | None = None,
    seed: int = -1,
    width: int = 1024,
    height: int = 1024,
) -> Image.Image:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompt = SOUTH_ANCHOR_PROMPT.replace("{character_description}", character_description)

    result = await backend.txt2img(
        prompt=prompt,
        negative_prompt=NEGATIVE_PROMPT,
        checkpoint=checkpoint,
        width=width,
        height=height,
        steps=30,
        cfg_scale=7.0,
        seed=seed,
        loras=loras,
    )

    if not result.images:
        raise RuntimeError("No image generated")

    image = result.images[0]
    output_path = output_dir / "south-anchor-raw.png"
    image.save(output_path)
    logger.info("Saved raw anchor to %s", output_path)

    return image
