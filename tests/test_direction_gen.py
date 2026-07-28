"""Tests for pixel_studio.pipeline.direction_gen."""

from __future__ import annotations

import pytest
from PIL import Image

from pixel_studio.pipeline.direction_gen import DIRECTION_PROMPTS, generate_directions


class TestDirectionPrompts:
    def test_three_directions(self) -> None:
        assert len(DIRECTION_PROMPTS) == 3

    def test_expected_directions(self) -> None:
        assert set(DIRECTION_PROMPTS.keys()) == {"east", "west", "north"}

    def test_all_prompts_nonempty(self) -> None:
        for direction, desc in DIRECTION_PROMPTS.items():
            assert len(desc) > 0


class TestGenerateDirections:
    @pytest.mark.asyncio
    async def test_generates_all_directions(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        assert set(result.keys()) == {"east", "west", "north"}

    @pytest.mark.asyncio
    async def test_saves_to_disk(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        assert (tmp_path / "east-anchor-raw.png").exists()
        assert (tmp_path / "west-anchor-raw.png").exists()
        assert (tmp_path / "north-anchor-raw.png").exists()

    @pytest.mark.asyncio
    async def test_calls_img2img_three_times(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        assert mock_backend.img2img.call_count == 3

    @pytest.mark.asyncio
    async def test_returns_images(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        for direction, img in result.items():
            assert isinstance(img, Image.Image)

    @pytest.mark.asyncio
    async def test_passes_loras_and_seed(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            loras=[("my_lora", 0.7)],
            seed=99,
        )
        for call in mock_backend.img2img.call_args_list:
            assert call[1]["seed"] == 99
            assert call[1]["loras"] == [("my_lora", 0.7)]

    @pytest.mark.asyncio
    async def test_custom_strength(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            strength=0.80,
        )
        for call in mock_backend.img2img.call_args_list:
            assert call[1]["strength"] == 0.80

    @pytest.mark.asyncio
    async def test_custom_sampler_and_clip_skip(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            sampler="ddim", clip_skip=3,
        )
        for call in mock_backend.img2img.call_args_list:
            assert call[1]["sampler_name"] == "ddim"
            assert call[1]["clip_skip"] == 3

    @pytest.mark.asyncio
    async def test_no_controlnet_when_disabled(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            controlnet_available=False,
        )
        for call in mock_backend.img2img.call_args_list:
            assert "controlnet" not in call[1]

    @pytest.mark.asyncio
    async def test_controlnet_when_enabled(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            controlnet_available=True, weight_reference=0.8,
        )
        for call in mock_backend.img2img.call_args_list:
            assert "controlnet" in call[1]
            units = call[1]["controlnet"]
            assert len(units) == 1
            assert units[0]["module"] == "reference_adain+attn"
            assert units[0]["model"] == "None"
            assert units[0]["weight"] == 0.8

    @pytest.mark.asyncio
    async def test_controlnet_zero_weight_disables(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            controlnet_available=True, weight_reference=0.0,
        )
        for call in mock_backend.img2img.call_args_list:
            assert "controlnet" not in call[1]
