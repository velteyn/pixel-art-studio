from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)

POSE_PRESETS = {
    "idle": {
        "frames": 10,
        "description": "idle breathing animation",
        "prompt_block": (
            "Create ten readable idle poses that feel like a coherent, short game animation. "
            "Frame 1 is the ready stance and frame 10 returns to it. "
            "Subtle breathing motion, slight weight shift."
        ),
    },
    "walk": {
        "frames": 8,
        "description": "walking animation",
        "prompt_block": (
            "Create eight readable walk cycle poses that feel like a coherent, short game animation. "
            "Frame 1 is the contact pose, frame 8 completes the cycle. "
            "Consistent stride length, arms swinging naturally."
        ),
    },
    "run": {
        "frames": 8,
        "description": "running animation",
        "prompt_block": (
            "Create eight readable running poses that feel like a coherent, short game animation. "
            "Frame 1 is the contact pose, frame 8 completes the cycle. "
            "Dynamic forward lean, legs extended, arms pumping."
        ),
    },
    "attack": {
        "frames": 8,
        "description": "attack/slash animation",
        "prompt_block": (
            "Create eight readable attack poses that feel like a coherent, short game animation. "
            "Frame 1 is the ready stance and frame 8 returns to it. "
            "Wind-up, strike, recoil, recovery sequence."
        ),
    },
    "hurt": {
        "frames": 6,
        "description": "getting hit animation",
        "prompt_block": (
            "Create six readable hurt/damage poses that feel like a coherent, short game animation. "
            "Frame 1 is impact, frame 6 is recovery to neutral. "
            "Recoil backward, pained expression, loss of balance."
        ),
    },
    "jump": {
        "frames": 6,
        "description": "jumping animation",
        "prompt_block": (
            "Create six readable jump poses that feel like a coherent, short game animation. "
            "Frame 1 is crouch anticipation, frame 3 is apex, frame 6 is landing. "
            "Squash and stretch, clear arc."
        ),
    },
    "death": {
        "frames": 10,
        "description": "death/fall animation",
        "prompt_block": (
            "Create ten readable death/fall poses that feel like a coherent, short game animation. "
            "Frame 1 is the hit, frame 10 is collapsed on ground. "
            "Dramatic collapse, weapon dropping, body falling."
        ),
    },
    "shoot": {
        "frames": 6,
        "description": "shooting/ranged attack animation",
        "prompt_block": (
            "Create six readable shooting poses that feel like a coherent, short game animation. "
            "Frame 1 is aiming, frame 3 is firing, frame 6 is follow-through. "
            "Recoil from weapon, stable stance."
        ),
    },
    "slash": {
        "frames": 8,
        "description": "melee slash animation",
        "prompt_block": (
            "Create eight readable slash poses that feel like a coherent, short game animation. "
            "Frame 1 is wind-up, frame 4 is maximum extension, frame 8 is recovery. "
            "Wide sweeping arc, follow-through momentum."
        ),
    },
}

NEGATIVE_PROMPT = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, complex background, shadow, multiple characters, "
    "two characters, group, crowd, companion, pet, "
    "cropped, blurry, noisy, frame bleeding, extra limbs, extra heads"
)


async def generate_pose_boards(
    backend: BackEnd,
    anchor_image: Image.Image,
    output_dir: str | Path,
    actions: list[str] | None = None,
    checkpoint: str | None = None,
    loras: list[tuple[str, float]] | None = None,
    seed: int = -1,
    strength: float = 0.70,
    steps: int = 30,
    cfg_scale: float = 7.0,
    sampler: str = "euler",
    clip_skip: int = 1,
    canvas_w: int = 2048,
    canvas_h: int = 1536,
) -> dict[str, Image.Image]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if actions is None:
        actions = list(POSE_PRESETS.keys())

    results: dict[str, Image.Image] = {}
    cols = 4
    rows = 3

    for action in actions:
        if action not in POSE_PRESETS:
            logger.warning("Unknown action: %s, skipping", action)
            continue

        preset = POSE_PRESETS[action]
        n = preset["frames"]

        prompt = (
            f"Intended use: a reusable {preset['description']} spritesheet for a top-down 2D game.\n\n"
            f"Image 1 role: identity anchor. Preserve the exact approved anchor sprite identity.\n\n"
            f"Subject:\n"
            f"- Same already-approved sprite character.\n"
            f"- Keep this as the same character, not a redesign.\n\n"
            f"Primary request: create a {n}-frame {preset['description']} sequence on a "
            f"{canvas_w}x{canvas_h} pose board. Place the animation frames in the first "
            f"{n} cells of an implied {cols} column x {rows} row grid, reading left to right, "
            f"top to bottom.\n\n"
            f"{preset['prompt_block']}\n\n"
            f"Look and rendering:\n"
            f"- High-resolution pixelated sprite art.\n"
            f"- Crisp chunky sprite edges.\n"
            f"- Preserve visible pixel structure.\n"
            f"- No painterly rendering, no airbrushing, no soft gradients.\n"
            f"- Keep the sprite large and centered in each frame area.\n\n"
            f"Composition and background constraints:\n"
            f"- Background must be exact #00FF00 chroma green throughout.\n"
            f"- Each frame should be visually centered inside its implied cell.\n"
            f"- No drift between frames.\n"
            f"- No turn between frames."
        )

        result = await backend.img2img(
            prompt=prompt,
            image=anchor_image,
            negative_prompt=NEGATIVE_PROMPT,
            strength=strength,
            width=canvas_w,
            height=canvas_h,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            loras=loras,
            sampler_name=sampler,
            clip_skip=clip_skip,
        )

        if result.images:
            img = result.images[0]
            path = output_dir / f"{action}-poseboard-raw.png"
            img.save(path)
            results[action] = img
            logger.info("Generated %s pose board: %s", action, path)

    return results
