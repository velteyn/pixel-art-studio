from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def quantize_palette(
    image: Image.Image,
    num_colors: int = 32,
    dither: bool = False,
) -> Image.Image:
    img = image.convert("RGBA")
    rgb = img.convert("RGB")

    if dither:
        quantized = rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
    else:
        quantized = rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

    result = quantized.convert("RGBA")
    result.putalpha(img.split()[3])
    return result


def pixel_snap_simple(
    image: Image.Image,
    grid_size: int = 8,
) -> Image.Image:
    img = image.convert("RGBA")
    w, h = img.size

    small_w = max(1, w // grid_size)
    small_h = max(1, h // grid_size)

    small = img.resize((small_w, small_h), Image.NEAREST)
    return small.resize((w, h), Image.NEAREST)


async def apply_pixelart_extension(
    image_b64: str,
    backend_url: str,
    color_count: int = 32,
    dithering: bool = False,
    pixel_perfect: bool = True,
) -> str | None:
    import httpx

    try:
        async with httpx.AsyncClient(base_url=backend_url, timeout=30.0) as client:
            r = await client.post(
                "/sdapi/v1/img2img",
                json={
                    "init_images": [image_b64],
                    "prompt": "",
                    "negative_prompt": "",
                    "steps": 1,
                    "denoising_strength": 0.0,
                    "alwayson_scripts": {
                        "pixelart": {
                            "args": {
                                "enable": True,
                                "color_count": color_count,
                                "dithering": dithering,
                                "pixel_perfect": pixel_perfect,
                            }
                        }
                    },
                },
            )
            r.raise_for_status()
            data = r.json()
            images = data.get("images", [])
            if images:
                return images[0]
    except Exception as e:
        logger.warning("Pixel art extension call failed: %s", e)
    return None


async def detect_pixelart_extension(backend_url: str) -> bool:
    import httpx

    try:
        async with httpx.AsyncClient(base_url=backend_url, timeout=10.0) as client:
            r = await client.get("/sdapi/v1/extensions")
            r.raise_for_status()
            extensions = r.json()
            for ext in extensions:
                name = ext.get("name", "") if isinstance(ext, dict) else str(ext)
                if "pixelart" in name.lower():
                    return True
    except Exception:
        pass
    return False


def apply_mixel_fix(
    image: Image.Image,
    num_colors: int = 32,
    dither: bool = False,
    pixel_snap: bool = True,
    grid_size: int = 8,
) -> Image.Image:
    result = quantize_palette(image, num_colors=num_colors, dither=dither)
    if pixel_snap:
        result = pixel_snap_simple(result, grid_size=grid_size)
    return result
