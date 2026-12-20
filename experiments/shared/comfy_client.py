"""Minimal ComfyUI API client + workflow builders for experiment scripts.

Isolated from the main codebase so experiments don't break when the
ComfyUI backend implementation changes.
"""

from __future__ import annotations

import asyncio
import io
import logging
import random
import uuid
from typing import Any

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:8188"
TIMEOUT = 60.0


class ComfyClient:
    def __init__(self, base_url: str = DEFAULT_URL) -> None:
        self._base_url = base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> ComfyClient:
        self._client = httpx.AsyncClient(base_url=self._base_url, timeout=TIMEOUT)
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._client:
            await self._client.aclose()

    async def is_ready(self) -> bool:
        try:
            r = await self._client.get("/system_stats", timeout=5.0)
            return r.is_success
        except Exception:
            return False

    async def list_models(self, folder: str) -> list[Any]:
        r = await self._client.get(f"/models/{folder}")
        r.raise_for_status()
        return list(r.json())

    async def upload_image(self, image: Image.Image, name: str = "input.png") -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        files = {"image": (name, buf, "image/png")}
        data = {"subfolder": "", "type": "input", "overwrite": "true"}
        r = await self._client.post("/upload/image", files=files, data=data)
        r.raise_for_status()
        return r.json().get("name", name)

    async def run_workflow(self, workflow: dict, timeout: float = 300.0) -> list[Image.Image]:
        prompt_id = str(uuid.uuid4())
        r = await self._client.post(
            "/prompt", json={"prompt": workflow, "client_id": prompt_id}
        )
        r.raise_for_status()
        pid = r.json().get("prompt_id", prompt_id)

        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        while loop.time() < deadline:
            await asyncio.sleep(0.5)
            hr = await self._client.get(f"/history/{pid}")
            if hr.status_code == 200 and pid in hr.json():
                hist = hr.json()[pid]
                images: list[Image.Image] = []
                for node_out in hist.get("outputs", {}).values():
                    for info in node_out.get("images", []):
                        params = {
                            "filename": info["filename"],
                            "subfolder": info.get("subfolder", ""),
                            "type": info.get("type", "output"),
                        }
                        ir = await self._client.get("/view", params=params)
                        images.append(Image.open(io.BytesIO(ir.content)).convert("RGBA"))
                return images
        raise TimeoutError(f"ComfyUI workflow {pid} timed out after {timeout}s")


def _seed_value(seed: int) -> int:
    return seed if seed >= 0 else random.randint(0, 2**31 - 1)


def _add_common(
    nodes: dict,
    prompt: str,
    negative_prompt: str,
    checkpoint: str,
    steps: int,
    cfg_scale: float,
    seed: int,
    sampler_name: str,
    loras: list[tuple[str, float]] | None,
) -> tuple[list, list]:
    """Add checkpoint/loras/text-encode nodes, return (model_ref, clip_ref)."""
    nodes["4"] = {
        "inputs": {"ckpt_name": checkpoint},
        "class_type": "CheckpointLoaderSimple",
    }
    model_ref: list = ["4", 0]
    clip_ref: list = ["4", 1]
    for idx, (lora_name, strength) in enumerate(loras or [], start=1):
        node_id = f"12{idx}"
        nodes[node_id] = {
            "inputs": {
                "lora_name": lora_name,
                "strength_model": strength,
                "strength_clip": strength,
                "model": model_ref,
                "clip": clip_ref,
            },
            "class_type": "LoraLoader",
        }
        model_ref = [node_id, 0]
        clip_ref = [node_id, 1]

    nodes["6"] = {
        "inputs": {"text": prompt, "clip": clip_ref},
        "class_type": "CLIPTextEncode",
    }
    nodes["7"] = {
        "inputs": {"text": negative_prompt, "clip": clip_ref},
        "class_type": "CLIPTextEncode",
    }
    return model_ref, clip_ref


def _tail(
    nodes: dict,
    image_ref: list,
    vae_ref: list,
    prompt: str,
    negative_prompt: str,
    model_ref: list,
    seed: int,
    steps: int,
    cfg_scale: float,
    sampler_name: str,
    denoise: float,
    pixelartify: dict | None = None,
    save_prefix: str = "experiment",
) -> None:
    nodes["3"] = {
        "inputs": {
            "seed": _seed_value(seed),
            "steps": steps,
            "cfg": cfg_scale,
            "sampler_name": sampler_name,
            "scheduler": "normal",
            "denoise": denoise,
            "model": model_ref,
            "positive": ["6", 0],
            "negative": ["7", 0],
            "latent_image": ["5", 0],
        },
        "class_type": "KSampler",
    }
    nodes["8"] = {
        "inputs": {"samples": ["3", 0], "vae": vae_ref},
        "class_type": "VAEDecode",
    }
    last_ref = ["8", 0]
    if pixelartify:
        nodes["13"] = {
            "inputs": {
                "image": last_ref,
                "downscale": pixelartify.get("downscale", 4),
                "colors": pixelartify.get("colors", 32),
                "dither": pixelartify.get("dither", "none"),
            },
            "class_type": "PixelArtify",
        }
        last_ref = ["13", 0]
    nodes["9"] = {
        "inputs": {"filename_prefix": save_prefix, "images": last_ref},
        "class_type": "SaveImage",
    }


def build_txt2img_workflow(
    prompt: str,
    negative_prompt: str = "",
    checkpoint: str = "",
    width: int = 512,
    height: int = 512,
    steps: int = 30,
    cfg_scale: float = 7.0,
    seed: int = 42,
    sampler_name: str = "euler",
    loras: list[tuple[str, float]] | None = None,
    pixelartify: dict | None = None,
    save_prefix: str = "experiment",
) -> dict:
    nodes: dict = {}
    model_ref, _clip_ref = _add_common(
        nodes, prompt, negative_prompt, checkpoint, steps, cfg_scale, seed, sampler_name, loras
    )
    nodes["5"] = {
        "inputs": {"width": width, "height": height, "batch_size": 1},
        "class_type": "EmptyLatentImage",
    }
    _tail(
        nodes, ["8", 0], ["4", 2], prompt, negative_prompt, model_ref,
        seed, steps, cfg_scale, sampler_name, 1.0, pixelartify, save_prefix,
    )
    return nodes


def build_img2img_workflow(
    prompt: str,
    image_name: str,
    negative_prompt: str = "",
    checkpoint: str = "",
    steps: int = 30,
    cfg_scale: float = 7.0,
    seed: int = 42,
    strength: float = 0.45,
    sampler_name: str = "euler",
    loras: list[tuple[str, float]] | None = None,
    pixelartify: dict | None = None,
    save_prefix: str = "experiment",
) -> dict:
    nodes: dict = {}
    model_ref, _clip_ref = _add_common(
        nodes, prompt, negative_prompt, checkpoint, steps, cfg_scale, seed, sampler_name, loras
    )
    nodes["1"] = {"inputs": {"image": image_name}, "class_type": "LoadImage"}
    nodes["5"] = {
        "inputs": {"pixels": ["1", 0], "vae": ["4", 2]},
        "class_type": "VAEEncode",
    }
    _tail(
        nodes, ["8", 0], ["4", 2], prompt, negative_prompt, model_ref,
        seed, steps, cfg_scale, sampler_name, strength, pixelartify, save_prefix,
    )
    return nodes
