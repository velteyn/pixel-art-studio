"""Tests for pixel_studio.pipeline.pose_gen."""

from __future__ import annotations

import pytest
from PIL import Image

from pixel_studio.pipeline.pose_gen import POSE_PRESETS, generate_pose_boards


class TestPosePresets:
    def test_nine_actions_defined(self) -> None:
        assert len(POSE_PRESETS) == 9

    def test_all_actions_have_frames(self) -> None:
        for action, preset in POSE_PRESETS.items():
            assert "frames" in preset, f"{action} missing 'frames'"
            assert isinstance(preset["frames"], int)
            assert preset["frames"] > 0

    def test_all_actions_have_description(self) -> None:
        for action, preset in POSE_PRESETS.items():
            assert "description" in preset
            assert len(preset["description"]) > 0

    def test_all_actions_have_prompt_block(self) -> None:
        for action, preset in POSE_PRESETS.items():
            assert "prompt_block" in preset
            assert len(preset["prompt_block"]) > 50

    def test_expected_actions(self) -> None:
        expected = {"idle", "walk", "run", "attack", "hurt", "jump", "death", "shoot", "slash"}
        assert set(POSE_PRESETS.keys()) == expected

    def test_idle_has_10_frames(self) -> None:
        assert POSE_PRESETS["idle"]["frames"] == 10

    def test_death_has_10_frames(self) -> None:
        assert POSE_PRESETS["death"]["frames"] == 10

    def test_walk_and_run_have_8_frames(self) -> None:
        assert POSE_PRESETS["walk"]["frames"] == 8
        assert POSE_PRESETS["run"]["frames"] == 8

    def test_hurt_and_jump_and_shoot_have_6_frames(self) -> None:
        assert POSE_PRESETS["hurt"]["frames"] == 6
        assert POSE_PRESETS["jump"]["frames"] == 6
        assert POSE_PRESETS["shoot"]["frames"] == 6


class TestGeneratePoseBoards:
    @pytest.mark.asyncio
    async def test_generates_selected_actions(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle", "walk"],
        )
        assert "idle" in result
        assert "walk" in result
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_generates_all_actions_by_default(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
        )
        assert len(result) == 9

    @pytest.mark.asyncio
    async def test_saves_boards_to_disk(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"],
        )
        assert (tmp_path / "idle-poseboard-raw.png").exists()

    @pytest.mark.asyncio
    async def test_skips_unknown_actions(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle", "nonexistent_action"],
        )
        assert "idle" in result
        assert "nonexistent_action" not in result

    @pytest.mark.asyncio
    async def test_calls_img2img(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"],
        )
        mock_backend.img2img.assert_called_once()

    @pytest.mark.asyncio
    async def test_returns_images(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        result = await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["shoot"],
        )
        img = result["shoot"]
        assert isinstance(img, Image.Image)
        assert img.mode == "RGBA"

    @pytest.mark.asyncio
    async def test_custom_strength(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"], strength=0.85,
        )
        call_kwargs = mock_backend.img2img.call_args
        assert call_kwargs[1]["strength"] == 0.85

    @pytest.mark.asyncio
    async def test_custom_canvas_size(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"], canvas_w=1024, canvas_h=1024,
        )
        call_kwargs = mock_backend.img2img.call_args
        assert call_kwargs[1]["width"] == 1024
        assert call_kwargs[1]["height"] == 1024

    @pytest.mark.asyncio
    async def test_custom_sampler_and_clip_skip(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"], sampler="dpmpp_sde", clip_skip=2,
        )
        call_kwargs = mock_backend.img2img.call_args
        assert call_kwargs[1]["sampler_name"] == "dpmpp_sde"
        assert call_kwargs[1]["clip_skip"] == 2
