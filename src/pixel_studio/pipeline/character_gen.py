from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)

SOUTH_ANCHOR_PROMPT = """\
1person, solo, intended use: create a lower-fidelity production sprite anchor for a top-down 2D game.

Create EXACTLY ONE full-body south-facing / front-facing character anchor on a 1024x1024 square canvas. SOLO character only. No other figures, no companions, no crowd, no background characters.

Style target:
- polished 16-bit / early 32-bit JRPG character sprite style
- lower fidelity than the reference
- simpler shapes and fewer fine details
- crisp chunky pixel art
- readable silhouette
- dark outline clusters
- designed to fit cleanly inside future 256x256 animation cells

Composition — VERY IMPORTANT:
- exactly ONE single character only, nothing else in the image
- SOLO figure, centered in the frame
- facing screen/front/south
- full body visible from head to feet
- generous margin on all sides (character occupies roughly 60-70% of canvas height)
- neutral upright standing pose
- no held weapons (effects live in attack sheets only)
- no other people, no pets, no objects except the character

Background:
- exact #00FF00 chroma green, flat opaque
- no transparency
- no shadow under character
- no ground texture, no scenery, just flat green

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
    "multiple characters, two characters, group, crowd, companion, pet, "
    "twins, duplicates, double, cloned, mirror, reflection, "
    "cropped, blurry, noisy, extra limbs, extra heads, "
    "split image, collage, grid of characters, turnarounds, "
    "multiple poses, sprite sheet, side by side"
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
    steps: int = 30,
    cfg_scale: float = 9.0,
    sampler: str = "euler",
    clip_skip: int = 1,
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
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        loras=loras,
        sampler_name=sampler,
        clip_skip=clip_skip,
    )

    if not result.images:
        raise RuntimeError("No image generated")

    image = result.images[0]
    output_path = output_dir / "south-anchor-raw.png"
    image.save(output_path)
    logger.info("Saved raw anchor to %s", output_path)

    return image
