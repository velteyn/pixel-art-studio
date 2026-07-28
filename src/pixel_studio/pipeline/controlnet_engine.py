from __future__ import annotations

import base64
import io
import logging
from typing import Any

from PIL import Image

from pixel_studio.api.base import BackEnd

logger = logging.getLogger(__name__)


def build_openpose_unit(image_b64: str, weight: float = 1.0) -> dict[str, Any]:
    return {
        "enabled": True,
        "input_image": image_b64,
        "module": "none",
        "model": "control_v11p_sd15_openpose",
        "weight": weight,
        "resize_mode": "Resize and Fill",
        "control_mode": "Balanced",
    }


def build_depth_unit(image_b64: str, weight: float = 0.4) -> dict[str, Any]:
    return {
        "enabled": True,
        "input_image": image_b64,
        "module": "none",
        "model": "control_v11f1p_sd15_depth",
        "weight": weight,
        "resize_mode": "Resize and Fill",
        "control_mode": "Balanced",
    }


def build_reference_unit(image_b64: str, weight: float = 0.8) -> dict[str, Any]:
    return {
        "enabled": True,
        "input_image": image_b64,
        "module": "reference_adain+attn",
        "model": "None",
        "weight": weight,
        "resize_mode": "Resize and Fill",
        "control_mode": "Balanced",
    }


def _remove_bg_simple(img: Image.Image, threshold: int = 25) -> Image.Image:
    img = img.convert("RGBA")
    pix = img.load()
    w, h = img.size

    border = []
    for x in range(0, w, 4):
        border.append(pix[x, 0][:3])
        border.append(pix[x, h - 1][:3])
    for y in range(0, h, 4):
        border.append(pix[0, y][:3])
        border.append(pix[w - 1, y][:3])

    if not border:
        return img

    bg = tuple(sum(c[i] for c in border) // len(border) for i in range(3))
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out_pix = out.load()
    for y in range(h):
        for x in range(w):
            c = pix[x, y][:3]
            if sum(abs(c[i] - bg[i]) for i in range(3)) > threshold:
                out_pix[x, y] = (*c, 255)
    return out


def process_reference_image(image: Image.Image) -> str:
    nobg = _remove_bg_simple(image)
    bbox = nobg.getbbox()
    if bbox:
        nobg = nobg.crop(bbox)

    w_c, h_c = nobg.size
    scale = min(480 / w_c, 480 / h_c) if w_c > 0 and h_c > 0 else 1
    new_w, new_h = int(w_c * scale), int(h_c * scale)
    upscaled = nobg.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGBA", (512, 512), (128, 128, 128, 255))
    canvas.paste(upscaled, ((512 - new_w) // 2, (512 - new_h) // 2), upscaled)

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


async def generate_with_controlnet(
    backend: BackEnd,
    prompt: str,
    negative_prompt: str = "",
    controlnet_units: list[dict[str, Any]] | None = None,
    checkpoint: str | None = None,
    loras: list[tuple[str, float]] | None = None,
    seed: int = -1,
    steps: int = 30,
    cfg_scale: float = 7.0,
    width: int = 512,
    height: int = 512,
    sampler_name: str = "euler",
    clip_skip: int = 1,
) -> Any:
    if controlnet_units:
        return await backend.txt2img(
            prompt=prompt,
            negative_prompt=negative_prompt,
            checkpoint=checkpoint,
            width=width,
            height=height,
            steps=steps,
            cfg_scale=cfg_scale,
            seed=seed,
            loras=loras,
            controlnet=controlnet_units,
            sampler_name=sampler_name,
            clip_skip=clip_skip,
        )
    return await backend.txt2img(
        prompt=prompt,
        negative_prompt=negative_prompt,
        checkpoint=checkpoint,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        loras=loras,
        sampler_name=sampler_name,
        clip_skip=clip_skip,
    )


async def check_controlnet_availability(
    backend: BackEnd,
    required_models: list[str] | None = None,
) -> dict[str, Any]:
    models = await backend.list_controlnet_models()
    available_names = [m.name for m in models]
    modules = await backend.list_controlnet_modules()

    result = {
        "available": len(available_names) > 0,
        "models": available_names,
        "modules": modules,
        "missing": [],
    }

    if required_models:
        for model in required_models:
            matched = any(model in name for name in available_names)
            if not matched:
                result["missing"].append(model)

    if result["missing"]:
        logger.warning(
            "ControlNet models missing: %s (available: %s)",
            result["missing"], available_names,
        )

    return result
