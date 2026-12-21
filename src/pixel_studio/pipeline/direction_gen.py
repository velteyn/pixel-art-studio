from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from pixel_studio.pipeline.character_gen import (
    _equipment_rule,
    _negative_prompt,
    _strip_held_item_mentions,
    _subject_tags,
)
from pixel_studio.pipeline.controlnet_engine import (
    build_openpose_unit,
    build_reference_unit,
    process_reference_image,
)

if TYPE_CHECKING:
    from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)

DIRECTION_PROMPTS = {
    "east": "facing right, from side, side view, profile",
    "west": "facing left, from side, side view, profile",
    "north": "facing away, from behind, back view, seen from back",
}

# The side profile is generated once with neutral side tags; the opposite
# direction is a horizontal mirror. This guarantees east and west really face
# opposite ways (SD1.5 often ignores left/right wording).
SIDE_POSE_TAGS = "from side, side view, profile"

NEGATIVE_PROMPT = (
    "lowres, bad anatomy, bad hands, blurry, photorealistic, 3d, text, "
    "watermark, complex background, shadow, scenery, multiple characters, "
    "2girls, 2boys, group, duo, couple, extra limbs, cropped, sprite sheet, collage"
)


def _composite_on_green(image: Image.Image) -> Image.Image:
    """Flatten a transparent anchor onto chroma green before img2img.

    Transparent PNG pixels become black in VAEEncode, which made the model
    paint black backgrounds and hurt side/back view generation.
    """
    rgba = image.convert("RGBA")
    bg = Image.new("RGBA", rgba.size, (0, 255, 0, 255))
    bg.alpha_composite(rgba)
    return bg.convert("RGB")


def _faces_left(image: Image.Image) -> bool:
    """Heuristic: is the visible face on the left half of the side profile?"""
    arr = np.asarray(image.convert("RGB"), dtype=np.int32)
    h, w = arr.shape[:2]
    top = arr[: max(1, int(h * 0.40))]
    r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
    skin = (r > 120) & (r > g + 15) & (g > b + 5) & (r > b + 30)
    ys, xs = np.where(skin)
    if len(xs) == 0:
        return True
    return float(xs.mean()) < w / 2.0


def build_direction_prompt(
    pose_tags: str,
    direction: str,
    description: str = "",
    held_item: str | None = None,
) -> str:
    """Concise direction prompt that fits SD1.5's 77-token CLIP window."""
    base_description = description.strip()
    if not (held_item or "").strip():
        base_description = _strip_held_item_mentions(base_description)
    subject_tags = _subject_tags(base_description or "character")
    desc = base_description or "a game character"
    return (
        f"{subject_tags}, {pose_tags}, full-body 2D game sprite of {desc}, "
        f"centered, head to feet, standing, {_equipment_rule(held_item)}. "
        f"Flat solid green background, #00FF00, no shadow, no scenery."
    )


async def generate_directions(
    backend: BackEnd,
    anchor_image: Image.Image,
    output_dir: str | Path,
    checkpoint: str | None = None,
    loras: list[tuple[str, float]] | None = None,
    seed: int = -1,
    strength: float = 0.8,
    side_strength: float = 0.95,
    steps: int = 25,
    cfg_scale: float = 7.0,
    sampler: str = "dpmpp_2m",
    clip_skip: int = 1,
    controlnet_available: bool = False,
    weight_openpose: float = 1.0,
    weight_reference: float = 0.8,
    openpose_frames: dict[str, list[Path]] | None = None,
    depth_frames: dict[str, list[Path]] | None = None,
    description: str = "",
    held_item: str | None = None,
) -> dict[str, Image.Image]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    anchor_w, anchor_h = anchor_image.size
    anchor_rgb = _composite_on_green(anchor_image)
    ref_b64 = process_reference_image(anchor_rgb) if controlnet_available else None
    negative = _negative_prompt(held_item)

    def _controlnet_for(key: str) -> list[dict]:
        units = []
        if not controlnet_available:
            return units
        if openpose_frames and key in openpose_frames and openpose_frames[key]:
            import base64 as b64_mod
            with open(openpose_frames[key][0], "rb") as f:
                op_b64 = b64_mod.b64encode(f.read()).decode()
            units.append(build_openpose_unit(op_b64, weight=weight_openpose))
        if depth_frames and key in depth_frames and depth_frames[key]:
            import base64 as b64_mod
            from pixel_studio.pipeline.controlnet_engine import build_depth_unit
            with open(depth_frames[key][0], "rb") as f:
                dp_b64 = b64_mod.b64encode(f.read()).decode()
            units.append(build_depth_unit(dp_b64, weight=0.4))
        if ref_b64 and weight_reference > 0:
            units.append(build_reference_unit(ref_b64, weight=weight_reference))
        return units

    results: dict[str, Image.Image] = {}

    # 1) Side profile (heavy img2img redraw so the pose actually rotates),
    #    then mirror horizontally for the opposite direction.
    side_prompt = build_direction_prompt(
        SIDE_POSE_TAGS, "east", description=description, held_item=held_item,
    )
    side_kwargs = dict(
        prompt=side_prompt,
        image=anchor_rgb,
        negative_prompt=negative,
        checkpoint=checkpoint,
        strength=side_strength,
        width=anchor_w,
        height=anchor_h,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        loras=loras,
        sampler_name=sampler,
        clip_skip=clip_skip,
        scheduler="karras",
    )
    side_units = _controlnet_for("east")
    if side_units:
        side_kwargs["controlnet"] = side_units
    side_result = await backend.img2img(**side_kwargs)

    north_prompt = build_direction_prompt(
        DIRECTION_PROMPTS["north"], "north",
        description=description, held_item=held_item,
    )
    north_kwargs = dict(
        prompt=north_prompt,
        image=anchor_rgb,
        negative_prompt=negative,
        checkpoint=checkpoint,
        strength=strength,
        width=anchor_w,
        height=anchor_h,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        loras=loras,
        sampler_name=sampler,
        clip_skip=clip_skip,
        scheduler="karras",
    )
    north_units = _controlnet_for("north")
    if north_units:
        north_kwargs["controlnet"] = north_units
    north_result = await backend.img2img(**north_kwargs)

    if side_result.images:
        side_img = side_result.images[0]
        flipped = side_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if _faces_left(side_img):
            west_img, east_img = side_img, flipped
        else:
            east_img, west_img = side_img, flipped
        results["east"] = east_img
        results["west"] = west_img

    if north_result.images:
        results["north"] = north_result.images[0]

    for direction, img in results.items():
        path = output_dir / f"{direction}-anchor-raw.png"
        img.save(path)
        logger.info("Generated %s anchor: %s", direction, path)

    return results
