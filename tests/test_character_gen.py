"""Tests for pixel_studio.pipeline.character_gen."""

from __future__ import annotations

import pytest
from PIL import Image

from pixel_studio.pipeline.character_gen import (
    NEGATIVE_PROMPT,
    SOUTH_ANCHOR_PROMPT,
    _equipment_rule,
    _negative_prompt,
    _strip_held_item_mentions,
    _subject_tags,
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

    def test_south_anchor_mentions_canvas_size(self) -> None:
        assert "{canvas_size}" in SOUTH_ANCHOR_PROMPT

    def test_south_anchor_mentions_chroma_green(self) -> None:
        assert "#00FF00" in SOUTH_ANCHOR_PROMPT

    def test_subject_tags_defaults_to_male(self) -> None:
        tags = _subject_tags("a brave knight in silver armor")
        assert "1boy" in tags
        assert "solo" in tags

    def test_subject_tags_detects_female(self) -> None:
        tags = _subject_tags("a female warrior with a bow")
        assert "1girl" in tags
        assert "solo" in tags

    @pytest.mark.asyncio
    async def test_generate_anchor_fills_subject_tags(self, mock_backend, tmp_path) -> None:
        await generate_anchor(mock_backend, "a wizard", tmp_path)
        prompt = mock_backend.txt2img.call_args[1]["prompt"]
        assert "{subject_tags}" not in prompt
        assert "1boy" in prompt
        assert "a wizard" in prompt

    def test_equipment_rule_default_disallows_weapons(self) -> None:
        rule = _equipment_rule(None)
        assert "empty hands" in rule
        assert "bare hands" in rule

    def test_negative_prompt_empty_hands_added_when_unchecked(self) -> None:
        neg = _negative_prompt(None)
        assert "holding object" in neg
        assert "weapon" in neg
        assert "rifle" in neg

    def test_negative_prompt_no_extra_weapon_terms_when_held(self) -> None:
        neg = _negative_prompt("m16 rifle")
        assert "holding object" not in neg
        assert neg == NEGATIVE_PROMPT

    @pytest.mark.asyncio
    async def test_generate_anchor_unchecked_passes_empty_hands_negative(self, mock_backend, tmp_path) -> None:
        await generate_anchor(
            mock_backend, "vietnam war soldier with m16 rifle", tmp_path,
        )
        neg = mock_backend.txt2img.call_args[1]["negative_prompt"]
        assert "holding object" in neg
        prompt = mock_backend.txt2img.call_args[1]["prompt"]
        assert "empty hands" in prompt
        assert "vietnam war soldier" in prompt
        assert "m16 rifle" not in prompt

    def test_strip_held_item_mentions(self) -> None:
        assert _strip_held_item_mentions("vietnam war soldier with m16 rifle") == "vietnam war soldier"
        assert _strip_held_item_mentions("a female warrior with a bow") == "a female warrior"
        knight = "a knight in silver armor with a blue cape, brown boots, and a round shield"
        assert "shield" not in _strip_held_item_mentions(knight)
        assert "blue cape" in _strip_held_item_mentions(knight)

    def test_strip_held_item_mentions_leaves_plain_description(self) -> None:
        assert _strip_held_item_mentions("a knight in silver armor with a blue cape") == (
            "a knight in silver armor with a blue cape"
        )

    def test_equipment_rule_with_held_item(self) -> None:
        rule = _equipment_rule("m16 rifle")
        assert "holding m16 rifle" in rule
        assert "no held weapons" not in rule

    @pytest.mark.asyncio
    async def test_generate_anchor_with_held_item(self, mock_backend, tmp_path) -> None:
        await generate_anchor(mock_backend, "a soldier", tmp_path, held_item="m16 rifle")
        prompt = mock_backend.txt2img.call_args[1]["prompt"]
        assert "holding m16 rifle naturally" in prompt
        assert "no held weapons" not in prompt
        assert "{equipment_rule}" not in prompt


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
        assert "512x768" in call_kwargs[1]["prompt"]
        assert "{canvas_size}" not in call_kwargs[1]["prompt"]

    @pytest.mark.asyncio
    async def test_defaults_match_inzaniak_workflow(self, mock_backend, tmp_path) -> None:
        await generate_anchor(mock_backend, "a mage", tmp_path)
        call_kwargs = mock_backend.txt2img.call_args[1]
        assert call_kwargs["width"] == 384
        assert call_kwargs["height"] == 768
        assert call_kwargs["steps"] == 25
        assert call_kwargs["cfg_scale"] == 7.0
        assert call_kwargs["sampler_name"] == "dpmpp_2m"
        assert call_kwargs["scheduler"] == "karras"
        assert "384x768" in call_kwargs["prompt"]
        assert mock_backend.img2img.call_count == 1
        detail = mock_backend.img2img.call_args[1]
        assert detail["strength"] == 0.5
        assert detail["width"] == 2560   # mock first pass 1024 * 2.5
        assert detail["height"] == 2560
        assert detail["seed"] == call_kwargs["seed"]

    @pytest.mark.asyncio
    async def test_detail_pass_can_be_disabled(self, mock_backend, tmp_path) -> None:
        await generate_anchor(mock_backend, "a mage", tmp_path, detail_pass=False)
        assert mock_backend.txt2img.call_count == 1
        assert mock_backend.img2img.call_count == 0

    @pytest.mark.asyncio
    async def test_random_seed_resolved_once_for_both_passes(self, mock_backend, tmp_path) -> None:
        await generate_anchor(mock_backend, "a mage", tmp_path, seed=-1)
        first = mock_backend.txt2img.call_args[1]["seed"]
        second = mock_backend.img2img.call_args[1]["seed"]
        assert 0 <= first <= 0xFFFFFFFF
        assert first == second

    @pytest.mark.asyncio
    async def test_no_images_raises(self, mock_backend, tmp_path) -> None:
        from pixel_studio.api.base import ImageResult
        mock_backend.txt2img.return_value = ImageResult(images=[])
        with pytest.raises(RuntimeError, match="No image generated"):
            await generate_anchor(
                mock_backend, "a thief", tmp_path,
            )
