from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from PIL import Image

from pixel_studio.api.base import BackEnd, ControlNetInfo, ImageResult, ModelInfo
from pixel_studio.api.exceptions import BackendError, ConnectionError as BackendConnectionError, TimeoutError as BackendTimeoutError

logger = logging.getLogger(__name__)


class WebUIClient(BackEnd):
    name = "sd-webui"

    def __init__(self) -> None:
        self._url: str = ""
        self._client: httpx.AsyncClient | None = None
        logger.debug("[WebUIClient.__init__] created  id=%s", id(self))

    async def connect(self, url: str) -> None:
        self._url = url.rstrip("/")
        logger.debug("[WebUIClient.connect] url=%s  creating httpx.AsyncClient  id=%s", self._url, id(self))
        self._client = httpx.AsyncClient(base_url=self._url, timeout=120.0)
        logger.debug("[WebUIClient.connect] httpx.AsyncClient created  id=%s", id(self._client))

    async def is_connected(self) -> bool:
        logger.debug("[WebUIClient.is_connected] client=%s", id(self._client) if self._client else "None")
        if not self._client:
            return False
        try:
            logger.debug("[WebUIClient.is_connected] GET /sdapi/v1/options")
            r = await self._client.get("/sdapi/v1/options", timeout=5.0)
            logger.debug("[WebUIClient.is_connected] status=%d", r.status_code)
            return r.status_code == 200
        except httpx.ConnectError as e:
            logger.debug("[WebUIClient.is_connected] ConnectError: %s", e)
            return False
        except httpx.TimeoutException as e:
            logger.debug("[WebUIClient.is_connected] TimeoutException: %s", e)
            return False

    async def list_checkpoints(self) -> list[ModelInfo]:
        logger.debug("[WebUIClient.list_checkpoints] GET /sdapi/v1/sd-models")
        try:
            r = await self._client.get("/sdapi/v1/sd-models")
            logger.debug("[WebUIClient.list_checkpoints] status=%d", r.status_code)
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"Request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e
        models = [
            ModelInfo(name=m["title"], filename=m["filename"])
            for m in r.json()
        ]
        logger.debug("[WebUIClient.list_checkpoints] returning %d models", len(models))
        return models

    async def list_vaes(self) -> list[ModelInfo]:
        logger.debug("[WebUIClient.list_vaes] GET /sdapi/v1/sd-vae")
        try:
            r = await self._client.get("/sdapi/v1/sd-vae")
            logger.debug("[WebUIClient.list_vaes] status=%d", r.status_code)
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"Request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e
        data = r.json()
        items = data if isinstance(data, list) else data.get("result", [])
        return [
            ModelInfo(name=v.get("model_name", v.get("name", "")), filename=v.get("filename", ""))
            for v in items
        ]

    async def list_loras(self) -> list[ModelInfo]:
        logger.debug("[WebUIClient.list_loras] GET /sdapi/v1/loras")
        try:
            r = await self._client.get("/sdapi/v1/loras")
            logger.debug("[WebUIClient.list_loras] status=%d", r.status_code)
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"Request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e
        loras = [
            ModelInfo(name=l.get("name", ""), filename=l.get("filename", ""))
            for l in r.json()
        ]
        logger.debug("[WebUIClient.list_loras] returning %d loras", len(loras))
        return loras

    async def list_controlnet_models(self) -> list[ControlNetInfo]:
        try:
            r = await self._client.get("/controlnet/model_list")
            r.raise_for_status()
            data = r.json()
            return [ControlNetInfo(name=m) for m in data.get("model_list", [])]
        except Exception:
            return []

    async def list_controlnet_modules(self) -> list[str]:
        try:
            r = await self._client.get("/controlnet/module_list")
            r.raise_for_status()
            data = r.json()
            return data.get("module_list", [])
        except Exception:
            return []

    async def switch_checkpoint(self, name: str) -> None:
        try:
            r = await self._client.post("/sdapi/v1/options", json={"sd_model_checkpoint": name})
            r.raise_for_status()
        except httpx.HTTPStatusError as e:
            raise BackendError(
                f"Failed to switch checkpoint: {e.response.status_code} {e.response.text}",
                status_code=e.response.status_code,
            ) from e

        # Verify the switch actually took effect (WebUI sometimes returns 200 on error)
        try:
            r = await self._client.get("/sdapi/v1/options", timeout=10.0)
            r.raise_for_status()
            current = r.json().get("sd_model_checkpoint", "")
            if current != name:
                raise BackendError(
                    f"Checkpoint switch failed: requested '{name}' but WebUI loaded '{current}'. "
                    f"Check that '{name}' is installed in the Stable-diffusion models folder."
                )
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot verify checkpoint switch: {e}") from e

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
        if checkpoint:
            await self.switch_checkpoint(checkpoint)

        full_prompt = prompt
        if loras:
            lora_tags = " ".join(f"<lora:{name}:{weight}>" for name, weight in loras)
            full_prompt = f"{prompt} {lora_tags}"

        payload: dict[str, Any] = {
            "prompt": full_prompt,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "batch_size": batch_size,
            "sampler_name": sampler_name,
        }

        if clip_skip > 1:
            payload["override_settings"] = {"CLIP_stop_at_last_layers": clip_skip}

        if controlnet:
            payload["alwayson_scripts"] = {
                "controlnet": {
                    "args": controlnet
                }
            }

        try:
            r = await self._client.post("/sdapi/v1/txt2img", json=payload)
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"txt2img request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error during txt2img: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e

        data = r.json()

        images = [
            self.base64_to_image(img_b64)
            for img_b64 in data.get("images", [])
        ]
        info = {}
        if "info" in data:
            info = json.loads(data["info"]) if isinstance(data["info"], str) else data["info"]

        return ImageResult(images=images, info=info)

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
        if checkpoint:
            await self.switch_checkpoint(checkpoint)

        full_prompt = prompt
        if loras:
            lora_tags = " ".join(f"<lora:{name}:{weight}>" for name, weight in loras)
            full_prompt = f"{prompt} {lora_tags}"

        payload = {
            "prompt": full_prompt,
            "negative_prompt": negative_prompt,
            "init_images": [self.image_to_base64(image)],
            "denoising_strength": strength,
            "width": width,
            "height": height,
            "steps": steps,
            "cfg_scale": cfg_scale,
            "seed": seed,
            "sampler_name": sampler_name,
        }

        if clip_skip > 1:
            payload["override_settings"] = {"CLIP_stop_at_last_layers": clip_skip}

        if controlnet:
            payload["alwayson_scripts"] = {
                "controlnet": {
                    "args": controlnet
                }
            }

        try:
            r = await self._client.post("/sdapi/v1/img2img", json=payload)
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise BackendConnectionError(f"Cannot connect to backend at {self._url}: {e}") from e
        except httpx.TimeoutException as e:
            raise BackendTimeoutError(f"img2img request timed out: {e}") from e
        except httpx.HTTPStatusError as e:
            raise BackendError(f"Backend error during img2img: {e.response.status_code} {e.response.text}", status_code=e.response.status_code) from e

        data = r.json()

        images = [
            self.base64_to_image(img_b64)
            for img_b64 in data.get("images", [])
        ]
        return ImageResult(images=images)
