"""Tests for pixel_studio.api.base."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from pixel_studio.api.base import BackEnd, ControlNetInfo, ImageResult, ModelInfo


class TestImageDataclasses:
    def test_image_result_default(self) -> None:
        r = ImageResult(images=[])
        assert r.images == []
        assert r.info == {}

    def test_image_result_with_info(self) -> None:
        r = ImageResult(images=[], info={"seed": 42})
        assert r.info["seed"] == 42

    def test_model_info(self) -> None:
        m = ModelInfo(name="test", filename="test.safetensors")
        assert m.name == "test"
        assert m.filename == "test.safetensors"

    def test_controlnet_info(self) -> None:
        c = ControlNetInfo(name="canny")
        assert c.name == "canny"


class TestBackEnd:
    def test_cannot_instantiate(self) -> None:
        with pytest.raises(TypeError):
            BackEnd()

    def test_subclass_must_implement_all(self) -> None:
        class Incomplete(BackEnd):
            pass

        with pytest.raises(TypeError):
            Incomplete()

    def test_image_to_base64(self) -> None:
        img = Image.new("RGBA", (16, 16), (255, 0, 0, 255))
        b64 = BackEnd.image_to_base64(img)
        assert isinstance(b64, str)
        assert len(b64) > 0

    def test_base64_to_image(self) -> None:
        original = Image.new("RGBA", (16, 16), (0, 255, 0, 255))
        b64 = BackEnd.image_to_base64(original)
        restored = BackEnd.base64_to_image(b64)
        assert restored.size == (16, 16)
        assert restored.getpixel((0, 0))[:3] == (0, 255, 0)

    def test_roundtrip_base64(self) -> None:
        original = Image.new("RGBA", (32, 32), (100, 50, 30, 255))
        b64 = BackEnd.image_to_base64(original)
        restored = BackEnd.base64_to_image(b64)
        assert list(original.getdata()) == list(restored.getdata())

    def test_load_image(self, sample_image_64x64, tmp_path) -> None:
        path = tmp_path / "test.png"
        sample_image_64x64.save(path)
        loaded = BackEnd.load_image(path)
        assert loaded.mode == "RGBA"
        assert loaded.size == (64, 64)
