"""Tests for pixel_studio.pipeline.character_gen."""

from __future__ import annotations

import pytest
from PIL import Image

from pixel_studio.pipeline.character_gen import (
    NEGATIVE_PROMPT,
    SOUTH_ANCHOR_PROMPT,
    generate_anchor,
)


class TestPromptTemplates:
    def test_south_anchor_prompt_has_placeholders(self) -> None:
        assert "{character_description}" in SOUTH_ANCHOR_PROMPT

    def test_south_anchor_prompt_substitutes(self) -> None:
        filled = SOUTH_ANCHOR_PROMPT.replace("{character_description}", "a brave knight")
        assert "a brave knight" in filled
        assert "{character_description}" not in filled

    def test_negative_prompt_exists(self) -> None:
        assert len(NEGATIVE_PROMPT) > 0

    def test_south_anchor_mentions_1024(self) -> None:
        assert "1024" in SOUTH_ANCHOR_PROMPT

    def test_south_anchor_mentions_chroma_green(self) -> None:
        assert "#00FF00" in SOUTH_ANCHOR_PROMPT


class TestGenerateAnchor:
    @pytest.mark.asyncio
    async def test_returns_image(self, mock_backend, tmp_path) -> None:
        result = await generate_anchor(
            mock_backend, "a knight in silver armor", tmp_path,
        )
        assert isinstance(result, Image.Image)

    @pytest.mark.asyncio
    async def test_saves_raw_anchor(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "a knight", tmp_path,
        )
        assert (tmp_path / "south-anchor-raw.png").exists()

    @pytest.mark.asyncio
    async def test_calls_txt2img(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "a wizard", tmp_path,
        )
        mock_backend.txt2img.assert_called_once()

    @pytest.mark.asyncio
    async def test_passes_loras(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "a warrior", tmp_path,
            loras=[("pixel_lora", 0.8)],
        )
        call_kwargs = mock_backend.txt2img.call_args
        assert call_kwargs[1]["loras"] == [("pixel_lora", 0.8)]

    @pytest.mark.asyncio
    async def test_passes_seed(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "a mage", tmp_path, seed=42,
        )
        call_kwargs = mock_backend.txt2img.call_args
        assert call_kwargs[1]["seed"] == 42

    @pytest.mark.asyncio
    async def test_passes_steps_and_cfg(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "a mage", tmp_path, steps=50, cfg_scale=12.0,
        )
        call_kwargs = mock_backend.txt2img.call_args
        assert call_kwargs[1]["steps"] == 50
        assert call_kwargs[1]["cfg_scale"] == 12.0

    @pytest.mark.asyncio
    async def test_passes_sampler_and_clip_skip(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "a mage", tmp_path, sampler="dpmpp_2m", clip_skip=2,
        )
        call_kwargs = mock_backend.txt2img.call_args
        assert call_kwargs[1]["sampler_name"] == "dpmpp_2m"
        assert call_kwargs[1]["clip_skip"] == 2

    @pytest.mark.asyncio
    async def test_passes_width_and_height(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "a mage", tmp_path, width=512, height=768,
        )
        call_kwargs = mock_backend.txt2img.call_args
        assert call_kwargs[1]["width"] == 512
        assert call_kwargs[1]["height"] == 768

    @pytest.mark.asyncio
    async def test_no_images_raises(self, mock_backend, tmp_path) -> None:
        from pixel_studio.api.base import ImageResult
        mock_backend.txt2img.return_value = ImageResult(images=[])
        with pytest.raises(RuntimeError, match="No image generated"):
            await generate_anchor(
                mock_backend, "a thief", tmp_path,
            )
