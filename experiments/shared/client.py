"""Minimal WebUI API client for experiment scripts.

Isolated from the main codebase so experiments don't break when
the main BackEnd interface changes.
"""

from __future__ import annotations

import base64
import io
import json
import logging
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:7860"
TIMEOUT = 120.0


class WebUIClient:
    def __init__(self, base_url: str = DEFAULT_URL) -> None:
        self._base_url = base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> WebUIClient:
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=TIMEOUT)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    async def check_connection(self) -> bool:
        try:
            r = await self._client.get("/sdapi/v1/sd-models", timeout=5.0)
            return r.is_success
        except Exception:
            return False

    async def list_checkpoints(self) -> list[dict]:
        r = await self._client.get("/sdapi/v1/sd-models")
        r.raise_for_status()
        return r.json()

    async def switch_checkpoint(self, title: str) -> None:
        await self._client.post("/sdapi/v1/options", json={"sd_model_checkpoint": title})

    async def txt2img(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 30,
        cfg_scale: float = 7.0,
        seed: int = -1,
        sampler_name: str = "euler",
        controlnet: list[dict] | None = None,
    ) -> Image.Image | None:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "sampler_name": sampler_name,
        }
        if controlnet:
            payload["alwayson_scripts"] = {"controlnet": {"args": controlnet}}
        r = await self._client.post("/sdapi/v1/txt2img", json=payload)
        r.raise_for_status()
        data = r.json()
        images = data.get("images", [])
        if not images:
            return None
        return _b64_to_image(images[0])

    async def img2img(
        self,
        prompt: str,
        image: Image.Image,
        negative_prompt: str = "",
        strength: float = 0.45,
        width: int = 1024,
        height: int = 1024,
        steps: int = 30,
        cfg_scale: float = 7.0,
        seed: int = -1,
        sampler_name: str = "euler",
        controlnet: list[dict] | None = None,
    ) -> Image.Image | None:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "init_images": [_image_to_b64(image)],
            "denoising_strength": strength,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "sampler_name": sampler_name,
        }
        if controlnet:
            payload["alwayson_scripts"] = {"controlnet": {"args": controlnet}}
        r = await self._client.post("/sdapi/v1/img2img", json=payload)
        r.raise_for_status()
        data = r.json()
        images = data.get("images", [])
        if not images:
            return None
        return _b64_to_image(images[0])


def _image_to_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _b64_to_image(data: str) -> Image.Image:
    buf = io.BytesIO(base64.b64decode(data))
    return Image.open(buf)
