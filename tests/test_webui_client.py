"""Tests for pixel_studio.api.webui_client with mocked HTTP."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from PIL import Image

from pixel_studio.api.base import BackEnd, ImageResult, ModelInfo
from pixel_studio.api.exceptions import BackendError, ConnectionError, TimeoutError
from pixel_studio.api.webui_client import WebUIClient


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
def client() -> WebUIClient:
    return WebUIClient()


class TestWebUIConnect:
    @pytest.mark.asyncio
    async def test_connect_sets_url(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        assert client._url == "http://127.0.0.1:7860"
        assert client._client is not None

    @pytest.mark.asyncio
    async def test_connect_strips_trailing_slash(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860/")
        assert client._url == "http://127.0.0.1:7860"

    @pytest.mark.asyncio
    async def test_not_connected_before_connect(self, client: WebUIClient) -> None:
        assert await client.is_connected() is False

    @pytest.mark.asyncio
    async def test_is_connected_success(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200)
            assert await client.is_connected() is True

    @pytest.mark.asyncio
    async def test_is_connected_failure(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.side_effect = httpx.ConnectError("refused")
            assert await client.is_connected() is False


class TestWebUIListModels:
    @pytest.mark.asyncio
    async def test_list_checkpoints(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, [
                {"title": "model_a", "filename": "model_a.safetensors"},
                {"title": "model_b", "filename": "model_b.safetensors"},
            ])
            result = await client.list_checkpoints()
            assert len(result) == 2
            assert result[0].name == "model_a"

    @pytest.mark.asyncio
    async def test_list_loras(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(200, [
                {"name": "lora_a", "filename": "lora_a.safetensors"},
            ])
            result = await client.list_loras()
            assert len(result) == 1
            assert result[0].name == "lora_a"

    @pytest.mark.asyncio
    async def test_list_checkpoints_connection_error(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.side_effect = httpx.ConnectError("refused")
            with pytest.raises(ConnectionError):
                await client.list_checkpoints()

    @pytest.mark.asyncio
    async def test_list_checkpoints_timeout(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.side_effect = httpx.TimeoutException("timed out")
            with pytest.raises(TimeoutError):
                await client.list_checkpoints()

    @pytest.mark.asyncio
    async def test_list_checkpoints_http_error(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "get", new_callable=AsyncMock) as mock_get:
            mock_get.return_value = _mock_response(500, "Internal Server Error")
            with pytest.raises(BackendError):
                await client.list_checkpoints()


class TestWebUITxt2Img:
    @pytest.mark.asyncio
    async def test_basic_txt2img(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
        b64 = BackEnd.image_to_base64(img)
        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = _mock_response(200, {"images": [b64], "info": "{}"})
            result = await client.txt2img(prompt="test prompt")
            assert len(result.images) == 1

    @pytest.mark.asyncio
    async def test_txt2img_with_loras(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
        b64 = BackEnd.image_to_base64(img)
        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = _mock_response(200, {"images": [b64]})
            await client.txt2img(prompt="test", loras=[("my_lora", 0.8)])
            call_payload = mock_post.call_args[1]["json"]
            assert "<lora:my_lora:0.8>" in call_payload["prompt"]

    @pytest.mark.asyncio
    async def test_txt2img_connection_error(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.side_effect = httpx.ConnectError("refused")
            with pytest.raises(ConnectionError):
                await client.txt2img(prompt="test")

    @pytest.mark.asyncio
    async def test_txt2img_switches_checkpoint(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
        b64 = BackEnd.image_to_base64(img)
        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = _mock_response(200, {"images": [b64]})
            await client.txt2img(prompt="test", checkpoint="new_model.safetensors")
            # switch_checkpoint calls post to /sdapi/v1/options, then txt2img
            assert mock_post.call_count >= 2


class TestWebUIImg2Img:
    @pytest.mark.asyncio
    async def test_basic_img2img(self, client: WebUIClient) -> None:
        await client.connect("http://127.0.0.1:7860")
        input_img = Image.new("RGBA", (64, 64), (255, 0, 0, 255))
        output_img = Image.new("RGBA", (64, 64), (0, 255, 0, 255))
        b64 = BackEnd.image_to_base64(output_img)
        with patch.object(client._client, "post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = _mock_response(200, {"images": [b64]})
            result = await client.img2img(prompt="test", image=input_img)
            assert len(result.images) == 1
            call_payload = mock_post.call_args[1]["json"]
            assert "init_images" in call_payload
            assert call_payload["denoising_strength"] == 0.75
