from __future__ import annotations

import base64
import io
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image


@dataclass
class ImageResult:
    images: list[Image.Image]
    info: dict = field(default_factory=dict)


@dataclass
class ModelInfo:
    name: str
    filename: str


@dataclass
class ControlNetInfo:
    name: str


class BackEnd(ABC):
    name: str = "base"

    @abstractmethod
    async def connect(self, url: str) -> None: ...

    @abstractmethod
    async def is_connected(self) -> bool: ...

    @abstractmethod
    async def list_checkpoints(self) -> list[ModelInfo]: ...

    @abstractmethod
    async def list_vaes(self) -> list[ModelInfo]: ...

    @abstractmethod
    async def list_loras(self) -> list[ModelInfo]: ...

    @abstractmethod
    async def list_controlnet_models(self) -> list[ControlNetInfo]: ...

    @abstractmethod
    async def list_controlnet_modules(self) -> list[str]: ...

    @abstractmethod
    async def switch_checkpoint(self, name: str) -> None: ...

    @abstractmethod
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
        controlnet: list[dict] | None = None,
        sampler_name: str = "euler",
        clip_skip: int = 1,
        scheduler: str = "normal",
    ) -> ImageResult: ...

    @abstractmethod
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
        controlnet: list[dict] | None = None,
        sampler_name: str = "euler",
        clip_skip: int = 1,
        scheduler: str = "normal",
    ) -> ImageResult: ...

    @staticmethod
    def image_to_base64(image: Image.Image) -> str:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def base64_to_image(data: str) -> Image.Image:
        return Image.open(io.BytesIO(base64.b64decode(data)))

    @staticmethod
    def load_image(path: str | Path) -> Image.Image:
        return Image.open(path).convert("RGBA")
