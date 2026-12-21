"""Tests for pixel_studio.api.comfyui_client with mocked HTTP."""

from __future__ import annotations

import base64
from unittest.mock import AsyncMock, MagicMock, patch
import io

import httpx
import pytest
from PIL import Image

from pixel_studio.api.base import ImageResult, ModelInfo
from pixel_studio.api.exceptions import BackendError, ConnectionError, TimeoutError
from pixel_studio.api.comfyui_client import ComfyUIClient


def _mock_response(status_code=200, json_data=None, content=b""):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_data or {}
    resp.content = content
    resp.text = str(json_data)
    resp.raise_for_status = MagicMock()
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            message=f"HTTP {status_code}",
            request=MagicMock(),
            response=resp,
        )
    return resp


@pytest.fixture
def client() -> ComfyUIClient:
    return ComfyUIClient()


class TestComfyUIConnect:
    @pytest.mark.asyncio
    async def test_connect_sets_url(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        assert client._url == "http://127.0.0.1:8188"
        assert client._client is not None

    @pytest.mark.asyncio
    async def test_connect_builds_ws_url(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        assert client._ws_url == "ws://127.0.0.1:8188/ws"

    @pytest.mark.asyncio
    async def test_connect_strips_trailing_slash(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188/")
        assert client._url == "http://127.0.0.1:8188"

    @pytest.mark.asyncio
    async def test_not_connected_before_connect(self, client: ComfyUIClient) -> None:
        assert await client.is_connected() is False

    @pytest.mark.asyncio
    async def test_is_connected_success(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200)
            assert await client.is_connected() is True

    @pytest.mark.asyncio
    async def test_is_connected_failure(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.side_effect = httpx.ConnectError("refused")
            assert await client.is_connected() is False


class TestComfyUIListModels:
    @pytest.mark.asyncio
    async def test_list_checkpoints(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, [
                {"name": "model_a.safetensors", "filename": "model_a.safetensors"},
            ])
            result = await client.list_checkpoints()
            assert len(result) == 1
            assert result[0].name == "model_a.safetensors"

    @pytest.mark.asyncio
    async def test_list_loras(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, ["lora_a.safetensors"])
            result = await client.list_loras()
            assert len(result) == 1
            assert result[0].name == "lora_a.safetensors"

    @pytest.mark.asyncio
    async def test_list_controlnet_models(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, [
                {"name": "canny.pth", "filename": "canny.pth"},
            ])
            result = await client.list_controlnet_models()
            assert len(result) == 1
            assert result[0].name == "canny.pth"

    @pytest.mark.asyncio
    async def test_list_controlnet_modules_empty(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        result = await client.list_controlnet_modules()
        assert result == []

    @pytest.mark.asyncio
    async def test_list_checkpoints_connection_error(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.side_effect = httpx.ConnectError("refused")
            with pytest.raises(ConnectionError):
                await client.list_checkpoints()


class TestComfyUIWorkflow:
    def test_build_txt2img_workflow_structure(self, client: ComfyUIClient) -> None:
        wf = client._build_txt2img_workflow(
            "test prompt", "bad", None, 512, 512, 20, 7.0, 42, 1, None, None,
        )
        assert "3" in wf  # KSampler
        assert "4" in wf  # CheckpointLoader
        assert "5" in wf  # EmptyLatentImage
        assert "6" in wf  # CLIP positive
        assert "7" in wf  # CLIP negative
        assert "8" in wf  # VAEDecode
        assert "9" in wf  # SaveImage
        assert wf["3"]["class_type"] == "KSampler"
        assert wf["3"]["inputs"]["steps"] == 20
        assert wf["3"]["inputs"]["cfg"] == 7.0
        assert wf["3"]["inputs"]["seed"] == 42
        assert wf["5"]["inputs"]["width"] == 512
        assert wf["6"]["inputs"]["text"] == "test prompt"

    def test_build_txt2img_workflow_with_sampler(self, client: ComfyUIClient) -> None:
        wf = client._build_txt2img_workflow(
            "prompt", "", None, 512, 512, 20, 7.0, 42, 1, None, None,
            sampler_name="dpmpp_2m",
        )
        assert wf["3"]["inputs"]["sampler_name"] == "dpmpp_2m"

    def test_build_txt2img_workflow_with_clip_skip(self, client: ComfyUIClient) -> None:
        wf = client._build_txt2img_workflow(
            "prompt", "", None, 512, 512, 20, 7.0, 42, 1, None, None,
            clip_skip=3,
        )
        assert "11" in wf
        assert wf["11"]["class_type"] == "CLIPSetLastLayer"
        assert wf["11"]["inputs"]["stop_at_clip_layer"] == -3
        assert wf["6"]["inputs"]["clip"] == ["11", 0]
        assert wf["7"]["inputs"]["clip"] == ["11", 0]

    def test_build_txt2img_workflow_no_clip_skip_when_1(self, client: ComfyUIClient) -> None:
        wf = client._build_txt2img_workflow(
            "prompt", "", None, 512, 512, 20, 7.0, 42, 1, None, None,
            clip_skip=1,
        )
        assert "11" not in wf
        assert wf["6"]["inputs"]["clip"] == ["4", 1]
        assert wf["7"]["inputs"]["clip"] == ["4", 1]

    def test_build_img2img_workflow_structure(self, client: ComfyUIClient) -> None:
        wf = client._build_img2img_workflow(
            "prompt", "neg", "uploaded.png", 0.65, 512, 512, 25, 7.0, -1, None,
        )
        assert "1" in wf   # LoadImage
        assert "3" in wf   # KSampler
        assert "10" in wf  # VAEEncode
        assert wf["1"]["inputs"]["image"] == "uploaded.png"
        assert wf["3"]["inputs"]["denoise"] == 0.65

    def test_build_img2img_workflow_with_sampler(self, client: ComfyUIClient) -> None:
        wf = client._build_img2img_workflow(
            "prompt", "neg", "img.png", 0.7, 512, 512, 20, 7.0, 42, None,
            sampler_name="ddim",
        )
        assert wf["3"]["inputs"]["sampler_name"] == "ddim"

    def test_build_img2img_workflow_with_clip_skip(self, client: ComfyUIClient) -> None:
        wf = client._build_img2img_workflow(
            "prompt", "neg", "img.png", 0.7, 512, 512, 20, 7.0, 42, None,
            clip_skip=2,
        )
        assert "11" in wf
        assert wf["11"]["class_type"] == "CLIPSetLastLayer"
        assert wf["11"]["inputs"]["stop_at_clip_layer"] == -2

    def test_txt2img_seed_random_is_fresh_each_call(self, client: ComfyUIClient) -> None:
        wf_a = client._build_txt2img_workflow(
            "prompt", "", None, 512, 512, 20, 7.0, -1, 1, None, None,
        )
        wf_b = client._build_txt2img_workflow(
            "prompt", "", None, 512, 512, 20, 7.0, -1, 1, None, None,
        )
        seed_a = wf_a["3"]["inputs"]["seed"]
        seed_b = wf_b["3"]["inputs"]["seed"]
        assert 0 <= seed_a <= 0xFFFFFFFF
        assert 0 <= seed_b <= 0xFFFFFFFF
        assert seed_a != seed_b

    def test_img2img_seed_random_is_fresh_each_call(self, client: ComfyUIClient) -> None:
        wf_a = client._build_img2img_workflow(
            "prompt", "neg", "img.png", 0.7, 512, 512, 20, 7.0, -1, None,
        )
        wf_b = client._build_img2img_workflow(
            "prompt", "neg", "img.png", 0.7, 512, 512, 20, 7.0, -1, None,
        )
        assert wf_a["3"]["inputs"]["seed"] != wf_b["3"]["inputs"]["seed"]

    def test_build_txt2img_workflow_with_loras(self, client: ComfyUIClient) -> None:
        wf = client._build_txt2img_workflow(
            "prompt", "neg", None, 512, 512, 20, 7.0, 42, 1,
            [("a.safetensors", 0.8), ("b.safetensors", 0.5)], None,
        )
        assert wf["20"]["class_type"] == "LoraLoader"
        assert wf["20"]["inputs"]["lora_name"] == "a.safetensors"
        assert wf["20"]["inputs"]["model"] == ["4", 0]
        assert wf["21"]["inputs"]["model"] == ["20", 0]
        assert wf["21"]["inputs"]["clip"] == ["20", 1]
        assert wf["3"]["inputs"]["model"] == ["21", 0]
        assert wf["6"]["inputs"]["clip"] == ["21", 1]
        assert wf["7"]["inputs"]["clip"] == ["21", 1]

    def test_build_txt2img_workflow_with_controlnet(self, client: ComfyUIClient) -> None:
        cn = [
            {"image_name": "g1.png", "control_net_name": "control_v11p_sd15_openpose.pth", "strength": 1.0},
            {"image_name": "g2.png", "control_net_name": "control_v11f1p_sd15_depth.pth", "strength": 0.4},
        ]
        wf = client._build_txt2img_workflow(
            "prompt", "neg", None, 512, 512, 20, 7.0, 42, 1, None, cn,
        )
        assert wf["30"]["class_type"] == "LoadImage"
        assert wf["30"]["inputs"]["image"] == "g1.png"
        assert wf["40"]["class_type"] == "ControlNetLoader"
        assert wf["40"]["inputs"]["control_net_name"] == "control_v11p_sd15_openpose.pth"
        assert wf["50"]["class_type"] == "ControlNetApplyAdvanced"
        assert wf["50"]["inputs"]["positive"] == ["6", 0]
        assert wf["50"]["inputs"]["negative"] == ["7", 0]
        assert wf["50"]["inputs"]["strength"] == 1.0
        assert wf["51"]["inputs"]["positive"] == ["50", 0]
        assert wf["51"]["inputs"]["negative"] == ["50", 1]
        assert wf["51"]["inputs"]["strength"] == 0.4
        assert wf["3"]["inputs"]["positive"] == ["51", 0]
        assert wf["3"]["inputs"]["negative"] == ["51", 1]

    def test_build_txt2img_workflow_loras_and_controlnet_combined(
        self, client: ComfyUIClient
    ) -> None:
        cn = [{"image_name": "g1.png", "control_net_name": "control_v11p_sd15_openpose.pth", "strength": 1.0}]
        wf = client._build_txt2img_workflow(
            "prompt", "neg", None, 512, 512, 20, 7.0, 42, 1,
            [("a.safetensors", 0.8)], cn, clip_skip=2,
        )
        assert wf["11"]["inputs"]["clip"] == ["20", 1]
        assert wf["6"]["inputs"]["clip"] == ["11", 0]
        assert wf["50"]["inputs"]["positive"] == ["6", 0]
        assert wf["3"]["inputs"]["model"] == ["20", 0]
        assert wf["3"]["inputs"]["positive"] == ["50", 0]

    def test_build_img2img_workflow_with_controlnet(self, client: ComfyUIClient) -> None:
        cn = [{"image_name": "g1.png", "control_net_name": "control_v11p_sd15_openpose.pth", "strength": 1.0}]
        wf = client._build_img2img_workflow(
            "prompt", "neg", "init.png", 0.45, 512, 512, 20, 7.0, 42, None,
            controlnet=cn,
        )
        assert "50" in wf
        assert wf["50"]["class_type"] == "ControlNetApplyAdvanced"
        assert wf["3"]["inputs"]["positive"] == ["50", 0]
        assert wf["3"]["inputs"]["latent_image"] == ["10", 0]


class TestComfyUIControlNetAndLoras:
    @pytest.mark.asyncio
    async def test_prepare_controlnet_uploads_and_maps_names(
        self, client: ComfyUIClient
    ) -> None:
        await client.connect("http://127.0.0.1:8188")
        img = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        units = [
            {"enabled": True, "image": b64, "module": "none",
             "model": "control_v11p_sd15_openpose", "weight": 1.0},
            {"enabled": True, "image": b64, "module": "reference_adain+attn",
             "model": "None", "weight": 0.8},
            {"enabled": False, "image": b64, "module": "none",
             "model": "control_v11f1p_sd15_depth", "weight": 0.4},
            {"enabled": True, "image": b64, "module": "none",
             "model": "control_v11f1p_sd15_depth.pth", "weight": 0.4},
        ]
        with patch.object(client, "upload_image", new_callable=AsyncMock) as mock_up:
            mock_up.return_value = "uploaded.png"
            prepared = await client._prepare_controlnet(units)
        assert len(prepared) == 2
        assert prepared[0]["control_net_name"] == "control_v11p_sd15_openpose.pth"
        assert prepared[0]["image_name"] == "uploaded.png"
        assert prepared[0]["strength"] == 1.0
        assert prepared[1]["control_net_name"] == "control_v11f1p_sd15_depth.pth"
        assert mock_up.await_count == 2

    @pytest.mark.asyncio
    async def test_txt2img_injects_loras_and_controlnet_into_workflow(
        self, client: ComfyUIClient
    ) -> None:
        await client.connect("http://127.0.0.1:8188")
        img = Image.new("RGBA", (8, 8), (255, 0, 0, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        units = [
            {"enabled": True, "image": b64, "module": "none",
             "model": "control_v11p_sd15_openpose", "weight": 1.0},
            {"enabled": True, "image": b64, "module": "reference_adain+attn",
             "model": "None", "weight": 0.8},
        ]
        with patch.object(client, "upload_image", new_callable=AsyncMock) as mock_up, \
             patch.object(client, "_run_workflow", new_callable=AsyncMock) as mock_run:
            mock_up.return_value = "cn.png"
            mock_run.return_value = ImageResult(images=[])
            await client.txt2img(
                "prompt", "neg", checkpoint="aziibpixelmix_v10.safetensors",
                loras=[("pixel-art.safetensors", 0.8)], controlnet=units,
            )
            wf = mock_run.call_args[0][0]
        assert wf["20"]["class_type"] == "LoraLoader"
        assert wf["50"]["class_type"] == "ControlNetApplyAdvanced"
        assert wf["3"]["inputs"]["model"] == ["20", 0]
        assert wf["3"]["inputs"]["positive"] == ["50", 0]
        assert mock_up.await_count == 1  # reference unit is skipped (not uploaded)


class TestComfyUIRunWorkflow:
    @pytest.mark.asyncio
    async def test_run_workflow_submits_and_polls(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post, \
             patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            # submit
            mock_post.return_value = _mock_response(200, {"prompt_id": "test-id"})
            # poll - first call returns empty, second returns result
            empty_history = {}
            full_history = {
                "test-id": {
                    "outputs": {
                        "9": {
                            "images": [
                                {"filename": "output.png", "subfolder": "", "type": "output"}
                            ]
                        }
                    }
                }
            }
            mock_get.side_effect = [
                _mock_response(200, empty_history),
                _mock_response(200, full_history),
                _mock_response(200, None, img_bytes),
            ]
            result = await client._run_workflow({"3": {"class_type": "KSampler"}})
            assert len(result.images) == 1

    @pytest.mark.asyncio
    async def test_run_workflow_connection_error(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.side_effect = httpx.ConnectError("refused")
            with pytest.raises(ConnectionError):
                await client._run_workflow({})

    @pytest.mark.asyncio
    async def test_run_workflow_timeout(self, client: ComfyUIClient) -> None:
        await client.connect("http://127.0.0.1:8188")
        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post, \
             patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_post.return_value = _mock_response(200, {"prompt_id": "test-id"})
            mock_get.return_value = _mock_response(200, {})
            with patch("pixel_studio.api.comfyui_client.asyncio.sleep", new_callable=AsyncMock):
                with pytest.raises(TimeoutError):
                    await client._run_workflow({})
