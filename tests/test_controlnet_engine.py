"""Tests for pixel_studio.pipeline.controlnet_engine."""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image

from pixel_studio.api.base import ControlNetInfo
from pixel_studio.pipeline.controlnet_engine import (
    build_depth_unit,
    build_openpose_unit,
    build_reference_unit,
    check_controlnet_availability,
    generate_with_controlnet,
    process_reference_image,
)


def _make_test_image(w: int = 64, h: int = 64, color: tuple = (255, 0, 0, 255)) -> Image.Image:
    return Image.new("RGBA", (w, h), color)


def _b64_image(img: Image.Image) -> str:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class TestBuildUnits:
    def test_build_openpose_unit_defaults(self) -> None:
        b64 = _b64_image(_make_test_image())
        unit = build_openpose_unit(b64)
        assert unit["module"] == "none"
        assert unit["model"] == "control_v11p_sd15_openpose"
        assert unit["weight"] == 1.0
        assert unit["input_image"] == b64
        assert unit["enabled"] is True
        assert unit["resize_mode"] == "Resize and Fill"
        assert unit["control_mode"] == "Balanced"

    def test_build_openpose_unit_custom_weight(self) -> None:
        b64 = _b64_image(_make_test_image())
        unit = build_openpose_unit(b64, weight=0.75)
        assert unit["weight"] == 0.75

    def test_build_depth_unit_defaults(self) -> None:
        b64 = _b64_image(_make_test_image())
        unit = build_depth_unit(b64)
        assert unit["module"] == "none"
        assert unit["model"] == "control_v11f1p_sd15_depth"
        assert unit["weight"] == 0.4
        assert unit["input_image"] == b64

    def test_build_depth_unit_custom_weight(self) -> None:
        b64 = _b64_image(_make_test_image())
        unit = build_depth_unit(b64, weight=0.6)
        assert unit["weight"] == 0.6

    def test_build_reference_unit_defaults(self) -> None:
        b64 = _b64_image(_make_test_image())
        unit = build_reference_unit(b64)
        assert unit["module"] == "reference_adain+attn"
        assert unit["model"] == "None"
        assert unit["weight"] == 0.8
        assert unit["input_image"] == b64

    def test_build_reference_unit_custom_weight(self) -> None:
        b64 = _b64_image(_make_test_image())
        unit = build_reference_unit(b64, weight=0.5)
        assert unit["weight"] == 0.5


class TestProcessReferenceImage:
    def test_returns_base64_string(self) -> None:
        img = _make_test_image(200, 200, (100, 50, 200, 255))
        result = process_reference_image(img)
        assert isinstance(result, str)
        decoded = base64.b64decode(result)
        assert len(decoded) > 0

    def test_decodes_to_valid_png(self) -> None:
        img = _make_test_image(200, 200, (100, 50, 200, 255))
        b64 = process_reference_image(img)
        decoded = base64.b64decode(b64)
        result_img = Image.open(__import__("io").BytesIO(decoded))
        assert result_img.size == (512, 512)
        assert result_img.mode == "RGBA"

    def test_centers_character(self) -> None:
        img = _make_test_image(100, 50, (255, 128, 0, 255))
        b64 = process_reference_image(img)
        decoded = base64.b64decode(b64)
        result_img = Image.open(__import__("io").BytesIO(decoded))
        assert result_img.size == (512, 512)

    def test_handles_transparent_image(self) -> None:
        img = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        img.paste(_make_test_image(50, 50, (255, 0, 0, 255)), (75, 75))
        b64 = process_reference_image(img)
        decoded = base64.b64decode(b64)
        result_img = Image.open(__import__("io").BytesIO(decoded))
        assert result_img.size == (512, 512)

    def test_output_is_512x512(self) -> None:
        for size in [(64, 64), (256, 128), (1024, 1024)]:
            img = _make_test_image(*size, (128, 128, 128, 255))
            b64 = process_reference_image(img)
            decoded = base64.b64decode(b64)
            result_img = Image.open(__import__("io").BytesIO(decoded))
            assert result_img.size == (512, 512)


class TestGenerateWithControlNet:
    @pytest.mark.asyncio
    async def test_with_controlnet_units(self) -> None:
        backend = MagicMock()
        backend.txt2img = AsyncMock(return_value="result")
        units = [{"module": "openpose_full", "model": "control_v11p_sd15_openpose", "weight": 1.0}]
        result = await generate_with_controlnet(
            backend, prompt="test", negative_prompt="bad",
            controlnet_units=units, checkpoint="model.ckpt",
            seed=42, steps=20, cfg_scale=7.0,
        )
        backend.txt2img.assert_called_once()
        call_kwargs = backend.txt2img.call_args[1]
        assert call_kwargs["controlnet"] == units
        assert call_kwargs["checkpoint"] == "model.ckpt"
        assert call_kwargs["seed"] == 42

    @pytest.mark.asyncio
    async def test_without_controlnet_units(self) -> None:
        backend = MagicMock()
        backend.txt2img = AsyncMock(return_value="result")
        result = await generate_with_controlnet(
            backend, prompt="test", controlnet_units=None,
        )
        backend.txt2img.assert_called_once()
        call_kwargs = backend.txt2img.call_args[1]
        assert "controlnet" not in call_kwargs


class TestCheckControlNetAvailability:
    @pytest.mark.asyncio
    async def test_all_models_available(self) -> None:
        backend = MagicMock()
        backend.list_controlnet_models = AsyncMock(return_value=[
            ControlNetInfo(name="control_v11p_sd15_openpose.pth"),
            ControlNetInfo(name="control_v11f1p_sd15_depth.pth"),
        ])
        backend.list_controlnet_modules = AsyncMock(return_value=["openpose_full", "depth_midas"])
        result = await check_controlnet_availability(
            backend, required_models=["control_v11p_sd15_openpose", "control_v11f1p_sd15_depth"],
        )
        assert result["available"] is True
        assert len(result["missing"]) == 0
        assert "openpose_full" in result["modules"]

    @pytest.mark.asyncio
    async def test_some_models_missing(self) -> None:
        backend = MagicMock()
        backend.list_controlnet_models = AsyncMock(return_value=[
            ControlNetInfo(name="control_v11p_sd15_openpose.pth"),
        ])
        backend.list_controlnet_modules = AsyncMock(return_value=[])
        result = await check_controlnet_availability(
            backend, required_models=["control_v11p_sd15_openpose", "control_v11f1p_sd15_depth"],
        )
        assert result["available"] is True
        assert "control_v11f1p_sd15_depth" in result["missing"]

    @pytest.mark.asyncio
    async def test_no_controlnet_installed(self) -> None:
        backend = MagicMock()
        backend.list_controlnet_models = AsyncMock(return_value=[])
        backend.list_controlnet_modules = AsyncMock(return_value=[])
        result = await check_controlnet_availability(backend)
        assert result["available"] is False
        assert len(result["models"]) == 0

    @pytest.mark.asyncio
    async def test_no_required_models_check(self) -> None:
        backend = MagicMock()
        backend.list_controlnet_models = AsyncMock(return_value=[
            ControlNetInfo(name="control_v11p_sd15_openpose.pth"),
        ])
        backend.list_controlnet_modules = AsyncMock(return_value=["openpose_full"])
        result = await check_controlnet_availability(backend)
        assert result["available"] is True
        assert len(result["missing"]) == 0
