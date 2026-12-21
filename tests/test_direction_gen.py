"""Tests for pixel_studio.pipeline.direction_gen."""

from __future__ import annotations

import pytest
from PIL import Image

from pixel_studio.pipeline.direction_gen import (
    DIRECTION_PROMPTS,
    build_direction_prompt,
    generate_directions,
)


class TestDirectionPrompts:
    def test_three_directions(self) -> None:
        assert len(DIRECTION_PROMPTS) == 3

    def test_expected_directions(self) -> None:
        assert set(DIRECTION_PROMPTS.keys()) == {"east", "west", "north"}

    def test_all_prompts_nonempty(self) -> None:
        for direction, desc in DIRECTION_PROMPTS.items():
            assert len(desc) > 0

    def test_prompt_is_concise_and_has_description(self) -> None:
        prompt = build_direction_prompt(
            DIRECTION_PROMPTS["north"], "north",
            description="vietnam war soldier",
        )
        assert "vietnam war soldier" in prompt
        assert "from behind" in prompt
        assert "back view" in prompt
        assert len(prompt.split()) < 55
        assert "#00FF00" in prompt

    def test_prompt_strips_unchecked_weapon(self) -> None:
        prompt = build_direction_prompt(
            DIRECTION_PROMPTS["north"], "north",
            description="vietnam war soldier with m16 rifle",
        )
        assert "m16 rifle" not in prompt
        assert "empty hands" in prompt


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
    async def test_calls_img2img_twice_side_and_back(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        assert mock_backend.img2img.call_count == 2

    @pytest.mark.asyncio
    async def test_returns_images(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        for direction, img in result.items():
            assert isinstance(img, Image.Image)

    @pytest.mark.asyncio
    async def test_side_is_mirrored_for_opposite_direction(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        from pixel_studio.api.base import ImageResult

        side = Image.new("RGBA", (32, 32), (0, 255, 0, 255))
        side_arr = side.load()
        # Skin patch on the left half -> profile faces left (west).
        for x in range(4, 10):
            for y in range(4, 10):
                side_arr[x, y] = (220, 170, 140, 255)
        north = Image.new("RGBA", (32, 32), (0, 0, 255, 255))
        mock_backend.img2img.side_effect = [
            ImageResult(images=[side]),
            ImageResult(images=[north]),
        ]
        result = await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        west_px = result["west"].getpixel((6, 6))
        east_px = result["east"].getpixel((25, 6))
        assert west_px[:3] == (220, 170, 140)
        assert east_px[:3] == (220, 170, 140)
        assert result["north"].getpixel((5, 5))[:3] == (0, 0, 255)

    @pytest.mark.asyncio
    async def test_anchor_is_composited_on_green_for_img2img(self, mock_backend, tmp_path) -> None:
        transparent = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        await generate_directions(
            mock_backend, transparent, tmp_path,
        )
        for call in mock_backend.img2img.call_args_list:
            inp = call[1]["image"]
            assert inp.mode == "RGB"
            assert inp.getpixel((0, 0)) == (0, 255, 0)

    @pytest.mark.asyncio
    async def test_passes_instructions_and_negative(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            description="vietnam war soldier with m16 rifle",
            held_item=None,
        )
        prompts = [call[1]["prompt"] for call in mock_backend.img2img.call_args_list]
        assert any("from side" in p for p in prompts)
        assert any("from behind" in p for p in prompts)
        for p in prompts:
            assert "vietnam war soldier" in p
            assert "m16 rifle" not in p
        for call in mock_backend.img2img.call_args_list:
            assert "weapon" in call[1]["negative_prompt"]
            assert call[1]["scheduler"] == "karras"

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
    async def test_strengths_side_and_back(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            strength=0.80,
        )
        strengths = [c[1]["strength"] for c in mock_backend.img2img.call_args_list]
        assert strengths == [0.95, 0.80]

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
    async def test_uses_anchor_size_in_params(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        for call in mock_backend.img2img.call_args_list:
            assert call[1]["width"] == 256
            assert call[1]["height"] == 256

    @pytest.mark.asyncio
    async def test_defaults_to_cfg7(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
        )
        for call in mock_backend.img2img.call_args_list:
            assert call[1]["cfg_scale"] == 7.0

    @pytest.mark.asyncio
    async def test_controlnet_zero_weight_disables(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_directions(
            mock_backend, sample_image_256x256, tmp_path,
            controlnet_available=True, weight_reference=0.0,
        )
        for call in mock_backend.img2img.call_args_list:
            assert "controlnet" not in call[1]
