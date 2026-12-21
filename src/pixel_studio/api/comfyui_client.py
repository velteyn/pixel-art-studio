from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import random
import uuid
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from pixel_studio.api.base import BackEnd, ControlNetInfo, ImageResult, ModelInfo
from pixel_studio.api.exceptions import BackendError, ConnectionError as BackendConnectionError, TimeoutError as BackendTimeoutError

logger = logging.getLogger(__name__)


def _resolve_seed(seed: int) -> int:
    """Turn the WebUI ``-1`` random sentinel into a fresh ComfyUI seed.

    ComfyUI's KSampler has no random sentinel: passing 0 every time makes
    "Random" generate the exact same image on every click.
    """
    if seed >= 0:
        return int(seed)
    return random.SystemRandom().randint(0, 0xFFFFFFFF)


MODELS_DIR_MAP = {
    "checkpoints": "checkpoints",
    "vae": "vae",
    "loras": "loras",
    "controlnet": "controlnet",
    "clip": "clip",
    "text_encoders": "text_encoders",
}


class ComfyUIClient(BackEnd):
    name = "comfyui"

    def __init__(self) -> None:
        self._url: str = ""
        self._client: httpx.AsyncClient | None = None
        self._ws_url: str = ""

    async def connect(self, url: str) -> None:
        self._url = url.rstrip("/")
        self._client = httpx.AsyncClient(base_url=self._url, timeout=120.0)
        ws_host = self._url.replace("http://", "ws://").replace("https://", "wss://")
        self._ws_url = f"{ws_host}/ws"

    async def is_connected(self) -> bool:
        if not self._client:
            return False
        try:
            r = await self._client.get("/system_stats", timeout=5.0)
            return r.status_code == 200
        except httpx.ConnectError:
            return False
        except httpx.TimeoutException:
            return False

    async def list_checkpoints(self) -> list[ModelInfo]:
        return await self._list_models("checkpoints")

    async def list_vaes(self) -> list[ModelInfo]:
        return await self._list_models("vae")

    async def list_loras(self) -> list[ModelInfo]:
        return await self._list_models("loras")

    async def list_controlnet_models(self) -> list[ControlNetInfo]:
        models = await self._list_models("controlnet")
        return [ControlNetInfo(name=m.name) for m in models]

    async def list_controlnet_modules(self) -> list[str]:
        return []

    async def switch_checkpoint(self, name: str) -> None:
        pass

    async def _list_models(self, folder: str) -> list[ModelInfo]:
        try:
            r = await self._client.get(f"/models/{folder}")
            r.raise_for_status()
            data = r.json()
            return [
                ModelInfo(name=m.get("name", m) if isinstance(m, dict) else str(m),
                          filename=m.get("filename", m) if isinstance(m, dict) else str(m))
                for m in data
            ]
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"Request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e

    async def upload_image(self, image: Image.Image, name: str = "input.png") -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        buf.seek(0)
        files = {"image": (name, buf, "image/png")}
        data = {"subfolder": "", "type": "input", "overwrite": "true"}
        try:
            r = await self._client.post("/upload/image", files=files, data=data)
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"Image upload timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error during upload: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e
        return r.json().get("name", name)

    async def _prepare_controlnet(
        self, controlnet: list[dict[str, Any]] | None
    ) -> list[dict[str, Any]]:
        """Upload ControlNet guide images and map units to ComfyUI nodes.

        WebUI-style unit dicts (``image`` base64, ``model``, ``module``,
        ``weight``) are converted to ``LoadImage`` uploads +
        ``ControlNetLoader`` filenames. Reference ControlNet
        (``reference_adain+attn``) has no ComfyUI core equivalent and is
        skipped (OpenPose/Depth still apply).
        """
        prepared: list[dict[str, Any]] = []
        for idx, unit in enumerate(controlnet or []):
            if not unit.get("enabled", True):
                continue
            module = str(unit.get("module", "") or "")
            model = str(unit.get("model", "") or "")
            if module.startswith("reference") or model in ("", "None", "none"):
                logger.info(
                    "[ComfyUIClient] skipping ControlNet unit module=%s model=%s "
                    "(not available on ComfyUI)",
                    module, model,
                )
                continue
            b64 = unit.get("image") or unit.get("input_image")
            if not b64:
                continue
            try:
                raw = base64.b64decode(b64)
                guide = Image.open(io.BytesIO(raw)).convert("RGB")
            except Exception as e:
                logger.warning("[ComfyUIClient] could not decode ControlNet image: %s", e)
                continue
            cnet_name = (
                model
                if model.endswith((".pth", ".safetensors", ".ckpt"))
                else model + ".pth"
            )
            name = f"pixel_studio_cn_{idx}_{uuid.uuid4().hex[:8]}.png"
            uploaded = await self.upload_image(guide, name=name)
            prepared.append({
                "image_name": uploaded,
                "control_net_name": cnet_name,
                "strength": float(unit.get("weight", 1.0)),
            })
        return prepared

    def _add_model_text_nodes(
        self, nodes: dict, prompt: str, negative_prompt: str,
        checkpoint: str | None, loras: list[tuple[str, float]] | None,
        clip_skip: int,
    ) -> list:
        """Add Checkpoint/LoRA/CLIP-skip/text-encode nodes; return model ref."""
        nodes["4"] = {
            "inputs": {"ckpt_name": checkpoint or ""},
            "class_type": "CheckpointLoaderSimple",
        }
        model_ref: list = ["4", 0]
        clip_ref: list = ["4", 1]
        for i, (lora_name, strength) in enumerate(loras or [], start=20):
            node_id = str(i)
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

        if clip_skip > 1:
            nodes["11"] = {
                "inputs": {"stop_at_clip_layer": -clip_skip, "clip": clip_ref},
                "class_type": "CLIPSetLastLayer",
            }
            clip_ref = ["11", 0]

        nodes["6"] = {
            "inputs": {"text": prompt, "clip": clip_ref},
            "class_type": "CLIPTextEncode",
        }
        nodes["7"] = {
            "inputs": {"text": negative_prompt, "clip": clip_ref},
            "class_type": "CLIPTextEncode",
        }
        return model_ref

    def _add_controlnet_nodes(
        self, nodes: dict, controlnet: list[dict[str, Any]] | None
    ) -> tuple[list, list]:
        """Add LoadImage + ControlNetLoader + ControlNetApplyAdvanced chain."""
        positive_ref: list = ["6", 0]
        negative_ref: list = ["7", 0]
        for i, unit in enumerate(controlnet or []):
            if not unit.get("image_name") or not unit.get("control_net_name"):
                continue
            load_id = str(30 + i)
            loader_id = str(40 + i)
            apply_id = str(50 + i)
            nodes[load_id] = {
                "inputs": {"image": unit["image_name"]},
                "class_type": "LoadImage",
            }
            nodes[loader_id] = {
                "inputs": {"control_net_name": unit["control_net_name"]},
                "class_type": "ControlNetLoader",
            }
            nodes[apply_id] = {
                "inputs": {
                    "positive": positive_ref,
                    "negative": negative_ref,
                    "control_net": [loader_id, 0],
                    "image": [load_id, 0],
                    "strength": float(unit.get("strength", 1.0)),
                    "start_percent": 0.0,
                    "end_percent": 1.0,
                },
                "class_type": "ControlNetApplyAdvanced",
            }
            positive_ref = [apply_id, 0]
            negative_ref = [apply_id, 1]
        return positive_ref, negative_ref

    async def txt2img(
        self,
        prompt: str,
        negative_prompt: str = "",
        checkpoint: str | None = None,
        width: int = 1024,
        height: int = 1024,
        steps: int = 30,
        cfg_scale: float = 7.0,
        seed: int = -1,
        batch_size: int = 1,
        loras: list[tuple[str, float]] | None = None,
        controlnet: list[dict[str, Any]] | None = None,
        sampler_name: str = "euler",
        clip_skip: int = 1,
        scheduler: str = "normal",
    ) -> ImageResult:
        prepared = await self._prepare_controlnet(controlnet)
        workflow = self._build_txt2img_workflow(
            prompt, negative_prompt, checkpoint, width, height,
            steps, cfg_scale, seed, batch_size, loras, prepared,
            sampler_name=sampler_name, clip_skip=clip_skip, scheduler=scheduler,
        )
        return await self._run_workflow(workflow)

    async def img2img(
        self,
        prompt: str,
        image: Image.Image,
        negative_prompt: str = "",
        checkpoint: str | None = None,
        strength: float = 0.75,
        width: int = 1024,
        height: int = 1024,
        steps: int = 30,
        cfg_scale: float = 7.0,
        seed: int = -1,
        loras: list[tuple[str, float]] | None = None,
        controlnet: list[dict[str, Any]] | None = None,
        sampler_name: str = "euler",
        clip_skip: int = 1,
        scheduler: str = "normal",
    ) -> ImageResult:
        uploaded = await self.upload_image(image)
        prepared = await self._prepare_controlnet(controlnet)
        workflow = self._build_img2img_workflow(
            prompt, negative_prompt, uploaded, strength,
            width, height, steps, cfg_scale, seed, loras,
            checkpoint=checkpoint,
            sampler_name=sampler_name, clip_skip=clip_skip,
            controlnet=prepared, scheduler=scheduler,
        )
        return await self._run_workflow(workflow)

    def _build_txt2img_workflow(
        self, prompt, negative_prompt, checkpoint, width, height,
        steps, cfg_scale, seed, batch_size, loras, controlnet,
        sampler_name="euler", clip_skip=1, scheduler="normal",
    ) -> dict:
        nodes: dict = {}
        model_ref = self._add_model_text_nodes(
            nodes, prompt, negative_prompt, checkpoint, loras, clip_skip
        )
        positive_ref, negative_ref = self._add_controlnet_nodes(nodes, controlnet)

        nodes["3"] = {
            "inputs": {
                "seed": _resolve_seed(seed),
                "steps": steps,
                "cfg": cfg_scale,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": 1.0,
                "model": model_ref,
                "positive": positive_ref,
                "negative": negative_ref,
                "latent_image": ["5", 0],
            },
            "class_type": "KSampler",
        }
        nodes["5"] = {
            "inputs": {"width": width, "height": height, "batch_size": batch_size},
            "class_type": "EmptyLatentImage",
        }
        nodes["8"] = {
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
            "class_type": "VAEDecode",
        }
        nodes["9"] = {
            "inputs": {"filename_prefix": "pixel_studio", "images": ["8", 0]},
            "class_type": "SaveImage",
        }
        return nodes

    def _build_img2img_workflow(
        self, prompt, negative_prompt, image_name, strength,
        width, height, steps, cfg_scale, seed, loras,
        checkpoint=None, sampler_name="euler", clip_skip=1,
        controlnet=None, scheduler="normal",
    ) -> dict:
        nodes: dict = {}
        model_ref = self._add_model_text_nodes(
            nodes, prompt, negative_prompt, checkpoint, loras, clip_skip
        )
        positive_ref, negative_ref = self._add_controlnet_nodes(nodes, controlnet)

        nodes["1"] = {
            "inputs": {"image": image_name},
            "class_type": "LoadImage",
        }
        nodes["10"] = {
            "inputs": {"pixels": ["1", 0], "vae": ["4", 2]},
            "class_type": "VAEEncode",
        }
        nodes["3"] = {
            "inputs": {
                "seed": _resolve_seed(seed),
                "steps": steps,
                "cfg": cfg_scale,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "denoise": strength,
                "model": model_ref,
                "positive": positive_ref,
                "negative": negative_ref,
                "latent_image": ["10", 0],
            },
            "class_type": "KSampler",
        }
        nodes["8"] = {
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
            "class_type": "VAEDecode",
        }
        nodes["9"] = {
            "inputs": {"filename_prefix": "pixel_studio", "images": ["8", 0]},
            "class_type": "SaveImage",
        }
        return nodes

    async def _run_workflow(self, workflow: dict) -> ImageResult:
        prompt_id = str(uuid.uuid4())
        payload = {"prompt": workflow, "client_id": prompt_id}
        try:
            r = await self._client.post("/prompt", json=payload)
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"Workflow submission timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e

        data = r.json()
        real_prompt_id = data.get("prompt_id", prompt_id)

        for _ in range(300):
            await asyncio.sleep(0.5)
            try:
                r = await self._client.get(f"/history/{real_prompt_id}")
                if r.status_code == 200:
                    history = r.json()
                    if real_prompt_id in history:
                        outputs = history[real_prompt_id].get("outputs", {})
                        images = []
                        for node_out in outputs.values():
                            if "images" in node_out:
                                for img_info in node_out["images"]:
                                    fname = img_info.get("filename", "")
                                    subfolder = img_info.get("subfolder", "")
                                    img_type = img_info.get("type", "output")
                                    params = {"filename": fname, "subfolder": subfolder, "type": img_type}
                                    ir = await self._client.get("/view", params=params)
                                    img = Image.open(io.BytesIO(ir.content))
                                    images.append(img)
                        return ImageResult(images=images)
            except Exception:
                continue

        raise BackendTimeoutError("Workflow timed out after 150 seconds")
