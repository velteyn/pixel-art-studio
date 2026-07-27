"""Shared fixtures for Pixel Art Studio tests."""

from __future__ import annotations

import asyncio
import sys
import os
from pathlib import Path
from typing import Generator
from unittest.mock import AsyncMock, MagicMock

import pytest
from PIL import Image

# Ensure src is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def sample_image_64x64() -> Image.Image:
    """64x64 RGBA test image with colored quadrants."""
    img = Image.new("RGBA", (64, 64), (0, 255, 0, 255))
    arr = __import__("numpy").array(img)
    arr[:32, :32] = [255, 0, 0, 255]   # red top-left
    arr[:32, 32:] = [0, 0, 255, 255]   # blue top-right
    arr[32:, :32] = [255, 255, 0, 255] # yellow bottom-left
    return Image.fromarray(arr, "RGBA")


@pytest.fixture
def sample_image_256x256() -> Image.Image:
    """256x256 RGBA image with a sprite-like figure on green background."""
    img = Image.new("RGBA", (256, 256), (0, 255, 0, 255))
    arr = __import__("numpy").array(img)
    # Simple rectangle sprite in center
    arr[64:192, 80:176] = [100, 60, 30, 255]  # brown body
    arr[64:96, 96:160] = [200, 150, 120, 255]  # skin head
    return Image.fromarray(arr, "RGBA")


@pytest.fixture
def sample_chroma_board() -> Image.Image:
    """128x96 pose board with 4 cells (2x2), green background, small sprites."""
    img = Image.new("RGBA", (128, 96), (0, 255, 0, 255))
    arr = __import__("numpy").array(img)
    # Cell 0 (top-left)
    arr[10:50, 10:50] = [200, 50, 50, 255]
    # Cell 1 (top-right) - must be far from green to pass chroma threshold
    arr[10:50, 70:110] = [50, 50, 200, 255]
    return Image.fromarray(arr, "RGBA")


@pytest.fixture
def tmp_output(tmp_path: Path) -> Path:
    """Temporary output directory."""
    d = tmp_path / "output"
    d.mkdir()
    return d


@pytest.fixture
def mock_backend() -> AsyncMock:
    """Mock BackEnd with common methods."""
    from pixel_studio.api.base import ImageResult, ModelInfo
    backend = AsyncMock()
    backend.name = "mock-backend"
    backend.is_connected.return_value = True
    backend.list_checkpoints.return_value = [
        ModelInfo(name="test_model", filename="test_model.safetensors")
    ]
    backend.list_loras.return_value = [
        ModelInfo(name="test_lora", filename="test_lora.safetensors")
    ]
    backend.list_vaes.return_value = []
    backend.list_controlnet_models.return_value = []
    backend.list_controlnet_modules.return_value = []
    result_img = Image.new("RGBA", (1024, 1024), (0, 255, 0, 255))
    backend.txt2img.return_value = ImageResult(images=[result_img], info={"seed": 42})
    backend.img2img.return_value = ImageResult(images=[result_img], info={"seed": 42})
    return backend


@pytest.fixture
def sample_frames() -> list[Image.Image]:
    """List of 8 small aligned frames for spritesheet tests."""
    frames = []
    for i in range(8):
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        arr = __import__("numpy").array(img)
        # Small sprite at slightly different positions to test alignment
        y_off = i * 2
        arr[100 + y_off:180 + y_off, 96:160] = [200, 100, 50, 255]
        frames.append(Image.fromarray(arr, "RGBA"))
    return frames
