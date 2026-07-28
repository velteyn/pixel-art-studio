"""Tests for pixel_studio.pipeline.pose_gen."""

from __future__ import annotations

import pytest
from PIL import Image

from pixel_studio.pipeline.pose_gen import POSE_PRESETS, generate_pose_boards, _build_frame_controlnet_units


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


class TestBuildFrameControlNetUnits:
    def test_openpose_and_depth_only(self) -> None:
        units = _build_frame_controlnet_units("op_b64", "dp_b64", None)
        assert len(units) == 2
        assert units[0]["module"] == "none"
        assert units[0]["model"] == "control_v11p_sd15_openpose"
        assert units[1]["model"] == "control_v11f1p_sd15_depth"

    def test_all_three_units(self) -> None:
        units = _build_frame_controlnet_units("op_b64", "dp_b64", "ref_b64")
        assert len(units) == 3
        assert units[2]["module"] == "reference_adain+attn"
        assert units[2]["model"] == "None"

    def test_reference_zero_weight_skips(self) -> None:
        units = _build_frame_controlnet_units("op_b64", "dp_b64", "ref_b64", weight_reference=0.0)
        assert len(units) == 2

    def test_custom_weights(self) -> None:
        units = _build_frame_controlnet_units("op_b64", "dp_b64", "ref_b64", weight_openpose=0.7, weight_depth=0.3, weight_reference=0.5)
        assert units[0]["weight"] == 0.7
        assert units[1]["weight"] == 0.3
        assert units[2]["weight"] == 0.5

    def test_no_units_when_all_none(self) -> None:
        units = _build_frame_controlnet_units(None, None, None)
        assert len(units) == 0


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

    @pytest.mark.asyncio
    async def test_controlnet_fallback_when_no_frames(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"],
            controlnet_available=True,
            weight_openpose=1.0,
            weight_depth=0.4,
            weight_reference=0.8,
        )
        mock_backend.img2img.assert_called_once()

    @pytest.mark.asyncio
    async def test_controlnet_with_frames_uses_txt2img(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        from pathlib import Path
        import numpy as np

        op_dir = tmp_path / "openpose"
        dp_dir = tmp_path / "depth"
        op_dir.mkdir()
        dp_dir.mkdir()

        for i in range(3):
            img = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
            arr = np.array(img)
            arr[100:400, 150:350] = [255, 128, 0, 255]
            Image.fromarray(arr, "RGBA").save(op_dir / f"frame_{i:04d}.png")
            Image.fromarray(arr, "RGBA").save(dp_dir / f"frame_{i:04d}.png")

        op_frames = sorted(op_dir.glob("*.png"))
        dp_frames = sorted(dp_dir.glob("*.png"))

        await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"],
            controlnet_available=True,
            weight_openpose=1.0,
            weight_depth=0.4,
            weight_reference=0.8,
            openpose_frames=op_frames,
            depth_frames=dp_frames,
        )
        assert mock_backend.txt2img.call_count == 10
        mock_backend.img2img.assert_not_called()

    @pytest.mark.asyncio
    async def test_controlnet_frame1_no_reference(self, mock_backend, sample_image_256x256, tmp_path) -> None:
        from pathlib import Path
        import numpy as np

        op_dir = tmp_path / "openpose"
        dp_dir = tmp_path / "depth"
        op_dir.mkdir()
        dp_dir.mkdir()

        for i in range(3):
            img = Image.new("RGBA", (512, 512), (0, 0, 0, 255))
            arr = np.array(img)
            arr[100:400, 150:350] = [255, 128, 0, 255]
            Image.fromarray(arr, "RGBA").save(op_dir / f"frame_{i:04d}.png")
            Image.fromarray(arr, "RGBA").save(dp_dir / f"frame_{i:04d}.png")

        op_frames = sorted(op_dir.glob("*.png"))
        dp_frames = sorted(dp_dir.glob("*.png"))

        await generate_pose_boards(
            mock_backend, sample_image_256x256, tmp_path,
            actions=["idle"],
            controlnet_available=True,
            openpose_frames=op_frames,
            depth_frames=dp_frames,
        )

        first_call = mock_backend.txt2img.call_args_list[0]
        first_units = first_call[1].get("controlnet", [])
        assert len(first_units) == 2
        assert all(u["module"] != "reference_adain+attn" for u in first_units)

        second_call = mock_backend.txt2img.call_args_list[1]
        second_units = second_call[1].get("controlnet", [])
        assert len(second_units) == 3
        assert any(u["module"] == "reference_adain+attn" for u in second_units)
