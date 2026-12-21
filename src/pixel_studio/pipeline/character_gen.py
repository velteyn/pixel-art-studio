from __future__ import annotations

import logging
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)

SOUTH_ANCHOR_PROMPT = """\
{subject_tags}, {canvas_size} full-body front-facing 2D game sprite of {character_description}, centered, head to feet, generous margin, standing, {equipment_rule}. Flat solid green background, #00FF00, no shadow, no scenery.
"""

NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, blurry, photorealistic, 3d, soft edges, "
    "text, watermark, complex background, shadow, scenery, "
    "multiple characters, 2girls, 2boys, group, duo, couple, "
    "extra limbs, cropped, sprite sheet, collage"
)

_FEMALE_KEYWORDS = (
    "woman", "women", "girl", "female", "lady", "princess", "queen",
    "sister", "mother", "daughter", "heroine", "witch", "nun", "maid",
    "she", "her", "hers",
)


def _subject_tags(description: str) -> str:
    """Pick Danbooru-style single-character tags matching the description.

    The anime/pixel checkpoints respond far better to ``1boy``/``1girl``
    tags than to generic "solo" wording; without them multi-character
    scenes are common. Defaults to male when no female keyword is present.
    """
    lowered = f" {description.lower()} "
    for word in _FEMALE_KEYWORDS:
        if f" {word} " in lowered or f" {word}," in lowered or f" {word}." in lowered or f" {word}s " in lowered:
            return "1girl, solo, female focus"
    return "1boy, solo, male focus"


def _equipment_rule(held_item: str | None) -> str:
    """Composition rule for held items/weapons (opt-in via GUI checkbox)."""
    item = (held_item or "").strip()
    if item:
        return f"holding {item} naturally in hand"
    return "empty hands, bare hands, arms at sides"


def _negative_prompt(held_item: str | None) -> str:
    """Negative prompt with extra empty-hands terms when no item is opted in.

    Kept within the SD1.5 77-token CLIP window so key negatives are not
    truncated.
    """
    if (held_item or "").strip():
        return NEGATIVE_PROMPT
    return (
        "lowres, bad anatomy, bad hands, blurry, weapon, gun, rifle, sword, "
        "shield, staff, prop, holding object, photorealistic, 3d, text, "
        "watermark, complex background, shadow, scenery, multiple characters, "
        "2girls, 2boys, group, duo, couple, extra limbs, cropped, sprite sheet, collage"
    )


_HELD_ITEM_WORDS = (
    r"weapon|weapons|gun|guns|rifle|rifles|m16|pistol|shotgun|sword|swords|"
    r"shield|shields|axe|staff|wand|bow|spear|knife|dagger|prop|props|"
    r"lantern|torch"
)

# "vietnam war soldier with m16 rifle" -> "vietnam war soldier"
_HELD_WITH_RE = re.compile(
    rf"(?i)\b(?:with|holding|carrying|wielding|armed\s+with|equipped\s+with)\b"
    rf"[^,.;]*?\b(?:{_HELD_ITEM_WORDS})\b[^,.;]*",
)
# ", and a round shield" -> ""
_COORD_ITEM_RE = re.compile(
    rf"(?i)(?:,\s*|\s+)(?:and|or)\s+(?:[\w'-]+\s+){{0,3}}"
    rf"(?:{_HELD_ITEM_WORDS})\b[^,.;]*",
)


def _strip_held_item_mentions(description: str) -> str:
    """Drop held-item phrases from the description when the toggle is off.

    The model follows the character description even when the composition
    rule says "no held weapons", so ``soldier with m16 rifle`` would still
    draw a rifle with the held-item checkbox unchecked. Ignore those phrases
    so the unchecked toggle truly means empty hands.
    """
    if not description:
        return description
    cleaned = _HELD_WITH_RE.sub("", description)
    cleaned = _COORD_ITEM_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+([,.;])", r"\1", cleaned)
    cleaned = re.sub(r"([,;])\s*([,;])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,;")
    return cleaned or description


async def generate_anchor(
    backend: BackEnd,
    character_description: str,
    output_dir: str | Path,
    checkpoint: str | None = None,
    loras: list[tuple[str, float]] | None = None,
    seed: int = -1,
    width: int = 384,
    height: int = 768,
    steps: int = 25,
    cfg_scale: float = 7.0,
    sampler: str = "dpmpp_2m",
    clip_skip: int = 1,
    held_item: str | None = None,
    detail_pass: bool = True,
    detail_strength: float = 0.5,
    detail_upscale: float = 2.5,
    final_upscale: float = 1.25,
) -> Image.Image:
    """Generate a south-facing anchor.

    Mirrors the Inzaniak pixel-art workflow: concise prompt (fits the SD1.5
    77-token window), portrait 384x768 first pass, 2.5x Lanczos upscale +
    img2img detail pass at denoise 0.5, then shrink to 480x960 (1.25x) so the
    4px pixel grid lands on an integer native resolution (120x240).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_description = character_description
    if not (held_item or "").strip():
        base_description = _strip_held_item_mentions(character_description)

    prompt = SOUTH_ANCHOR_PROMPT.replace(
        "{character_description}", base_description
    ).replace(
        "{subject_tags}", _subject_tags(base_description)
    ).replace(
        "{equipment_rule}", _equipment_rule(held_item)
    ).replace(
        "{canvas_size}", f"{width}x{height}"
    )
    negative = _negative_prompt(held_item)

    actual_seed = seed if seed >= 0 else random.SystemRandom().randint(0, 0xFFFFFFFF)

    result = await backend.txt2img(
        prompt=prompt,
        negative_prompt=negative,
        checkpoint=checkpoint,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=actual_seed,
        loras=loras,
        sampler_name=sampler,
        clip_skip=clip_skip,
        scheduler="karras",
    )

    if not result.images:
        raise RuntimeError("No image generated")
    image = result.images[0]

    if detail_pass:
        up_w = max(1, int(round(image.width * detail_upscale)))
        up_h = max(1, int(round(image.height * detail_upscale)))
        upscaled = image.resize((up_w, up_h), Image.LANCZOS)
        detail = await backend.img2img(
            prompt=prompt,
            image=upscaled,
            negative_prompt=negative,
            checkpoint=checkpoint,
            strength=detail_strength,
            width=up_w,
            height=up_h,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=actual_seed,
            loras=loras,
            sampler_name=sampler,
            clip_skip=clip_skip,
            scheduler="karras",
        )
        if detail.images:
            image = detail.images[0]
            final_w = max(1, int(round(width * final_upscale)))
            final_h = max(1, int(round(height * final_upscale)))
            if image.size != (final_w, final_h):
                image = image.resize((final_w, final_h), Image.LANCZOS)

    output_path = output_dir / "south-anchor-raw.png"
    image.save(output_path)
    logger.info("Saved raw anchor to %s", output_path)

    return image
