from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

from pixel_studio.pipeline.controlnet_engine import (
    build_depth_unit,
    build_openpose_unit,
    build_reference_unit,
    process_reference_image,
)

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


def _build_frame_controlnet_units(
    openpose_b64: str | None,
    depth_b64: str | None,
    reference_b64: str | None,
    weight_openpose: float = 1.0,
    weight_depth: float = 0.4,
    weight_reference: float = 0.8,
) -> list[dict]:
    units = []
    if openpose_b64:
        units.append(build_openpose_unit(openpose_b64, weight=weight_openpose))
    if depth_b64:
        units.append(build_depth_unit(depth_b64, weight=weight_depth))
    if reference_b64 and weight_reference > 0:
        units.append(build_reference_unit(reference_b64, weight=weight_reference))
    return units


def _build_board_prompt(action: str, preset: dict, n: int, cols: int, rows: int, canvas_w: int, canvas_h: int) -> str:
    return (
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
    controlnet_available: bool = False,
    weight_openpose: float = 1.0,
    weight_depth: float = 0.4,
    weight_reference: float = 0.8,
    openpose_frames: list[Path] | None = None,
    depth_frames: list[Path] | None = None,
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
        prompt = _build_board_prompt(action, preset, n, cols, rows, canvas_w, canvas_h)

        use_controlnet = (
            controlnet_available
            and openpose_frames is not None
            and depth_frames is not None
            and len(openpose_frames) > 0
            and len(depth_frames) > 0
        )

        if use_controlnet:
            import base64 as b64_mod

            openpose_b64s = []
            for p in openpose_frames[:n]:
                with open(p, "rb") as f:
                    openpose_b64s.append(b64_mod.b64encode(f.read()).decode())
            depth_b64s = []
            for p in depth_frames[:n]:
                with open(p, "rb") as f:
                    depth_b64s.append(b64_mod.b64encode(f.read()).decode())

            reference_b64 = process_reference_image(anchor_image)

            frame_results: list[Image.Image] = []
            for i in range(n):
                op_b64 = openpose_b64s[i] if i < len(openpose_b64s) else openpose_b64s[-1]
                dp_b64 = depth_b64s[i] if i < len(depth_b64s) else depth_b64s[-1]

                ref_for_frame = reference_b64 if i > 0 else None
                units = _build_frame_controlnet_units(
                    op_b64, dp_b64, ref_for_frame,
                    weight_openpose, weight_depth, weight_reference,
                )

                frame_result = await backend.txt2img(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    checkpoint=checkpoint,
                    width=canvas_w,
                    height=canvas_h,
                    steps=steps,
                    cfg_scale=cfg_scale,
                    seed=seed + i if seed >= 0 else seed,
                    loras=loras,
                    controlnet=units if units else None,
                    sampler_name=sampler,
                    clip_skip=clip_skip,
                )

                if frame_result.images:
                    frame_img = frame_result.images[0]
                    frame_path = output_dir / f"{action}-frame-{i:02d}-raw.png"
                    frame_img.save(frame_path)
                    frame_results.append(frame_img)

            if frame_results:
                board = _assemble_board(frame_results, n, cols, canvas_w, canvas_h)
                board_path = output_dir / f"{action}-poseboard-raw.png"
                board.save(board_path)
                results[action] = board
                logger.info("Generated %s pose board (ControlNet, %d frames): %s", action, len(frame_results), board_path)
        else:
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


def _assemble_board(
    frames: list[Image.Image],
    n: int,
    cols: int,
    canvas_w: int,
    canvas_h: int,
) -> Image.Image:
    cell_w = canvas_w // cols
    cell_h = canvas_h // (canvas_h // cell_w) if cell_w > 0 else canvas_h
    cell_w = canvas_w // cols
    cell_h = cell_w

    board = Image.new("RGBA", (canvas_w, canvas_h), (0, 255, 0, 255))
    for i, frame in enumerate(frames[:n]):
        row = i // cols
        col = i % cols
        x = col * cell_w
        y = row * cell_h
        resized = frame.resize((cell_w, cell_h), Image.LANCZOS)
        board.paste(resized, (x, y))
    return board
