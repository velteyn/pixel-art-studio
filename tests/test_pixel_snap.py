"""Tests for pixel_studio.pipeline.pixel_snap."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from pixel_studio.pipeline.pixel_snap import (
    _apply_chroma,
    _edge_gradient_1d,
    _estimate_pitch,
    _kmeans_quantize,
    _snap_image_pure_python,
    pixel_snap_image,
)


class TestKMeansQuantize:
    def test_reduces_colors(self) -> None:
        arr = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
        result = _kmeans_quantize(arr, k=8)
        assert result.shape == arr.shape
        unique_colors = len(np.unique(result.reshape(-1, 3), axis=0))
        assert unique_colors <= 16  # approximate due to convergence

    def test_preserves_shape(self) -> None:
        arr = np.zeros((32, 48, 3), dtype=np.uint8)
        result = _kmeans_quantize(arr, k=4)
        assert result.shape == (32, 48, 3)

    def test_single_color_input(self) -> None:
        arr = np.full((16, 16, 3), 128, dtype=np.uint8)
        result = _kmeans_quantize(arr, k=4)
        unique = np.unique(result.reshape(-1, 3), axis=0)
        assert len(unique) == 1

    def test_k_larger_than_colors(self) -> None:
        arr = np.zeros((8, 8, 3), dtype=np.uint8)
        arr[:4, :] = [255, 0, 0]
        arr[4:, :] = [0, 255, 0]
        result = _kmeans_quantize(arr, k=100)
        unique = np.unique(result.reshape(-1, 3), axis=0)
        assert len(unique) <= 100


class TestEdgeGradient1d:
    def test_uniform_image_zero_gradient(self) -> None:
        arr = np.full((32, 32, 3), 100, dtype=np.uint8)
        grad = _edge_gradient_1d(arr, axis=1)
        assert np.all(grad == 0)

    def test_step_edge_detected(self) -> None:
        arr = np.zeros((32, 32, 3), dtype=np.uint8)
        arr[:, 16:, :] = 255
        grad = _edge_gradient_1d(arr, axis=1)
        assert grad[15] > 0  # edge at column 15-16

    def test_axis0_returns_correct_length(self) -> None:
        arr = np.zeros((48, 32, 3), dtype=np.uint8)
        grad = _edge_gradient_1d(arr, axis=0)
        assert len(grad) == 47  # np.diff reduces by 1

    def test_axis1_returns_correct_length(self) -> None:
        arr = np.zeros((32, 48, 3), dtype=np.uint8)
        grad = _edge_gradient_1d(arr, axis=1)
        assert len(grad) == 47  # np.diff reduces by 1


class TestEstimatePitch:
    def test_flat_gradient_returns_fallback(self) -> None:
        grad = np.zeros(256)
        pitch = _estimate_pitch(grad)
        assert pitch >= 1

    def test_uniform_peaks(self) -> None:
        grad = np.zeros(256)
        # Place peaks at regular intervals of 16
        for i in range(0, 256, 16):
            grad[i] = 100
        pitch = _estimate_pitch(grad)
        assert 14 <= pitch <= 18  # approximately 16

    def test_small_gradient(self) -> None:
        grad = np.zeros(10)
        pitch = _estimate_pitch(grad)
        assert pitch >= 1


class TestApplyChroma:
    def test_transparency_becomes_green(self) -> None:
        img = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        result = _apply_chroma(img)
        arr = np.array(result)
        transparent_mask = np.all(arr[:, :, :3] == [0, 255, 0], axis=2)
        assert np.all(transparent_mask)
        assert np.all(arr[:, :, 3] == 255)

    def test_opaque_pixels_unchanged(self) -> None:
        img = Image.new("RGBA", (16, 16), (128, 64, 32, 255))
        result = _apply_chroma(img)
        arr = np.array(result)
        assert np.all(arr[:, :, 0] == 128)
        assert np.all(arr[:, :, 1] == 64)
        assert np.all(arr[:, :, 2] == 32)

    def test_custom_chroma_color(self) -> None:
        img = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        result = _apply_chroma(img, color=(255, 0, 0))
        arr = np.array(result)
        assert np.all(arr[:, :, 0] == 255)
        assert np.all(arr[:, :, 1] == 0)
        assert np.all(arr[:, :, 2] == 0)


class TestSnapImagePurePython:
    def test_returns_rgba(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 255, 0, 255))
        result = _snap_image_pure_python(img, k_colors=8, target_size=None)
        assert result.mode == "RGBA"

    def test_target_size_applied(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 255, 0, 255))
        result = _snap_image_pure_python(img, k_colors=8, target_size=(32, 32))
        assert result.size == (32, 32)

    def test_no_target_size_preserves_native(self) -> None:
        img = Image.new("RGBA", (64, 64), (100, 50, 30, 255))
        result = _snap_image_pure_python(img, k_colors=8, target_size=None)
        w, h = result.size
        assert w <= 64
        assert h <= 64
        assert w >= 1
        assert h >= 1

    def test_solid_color_becomes_single_pixel(self) -> None:
        img = Image.new("RGBA", (64, 64), (200, 100, 50, 255))
        result = _snap_image_pure_python(img, k_colors=8, target_size=None)
        arr = np.array(result)
        unique = len(np.unique(arr.reshape(-1, 4), axis=0))
        assert unique == 1

    def test_pixel_snap_image_wrapper(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 255, 0, 255))
        result = pixel_snap_image(img, k_colors=8, target_size=(128, 128))
        assert result.size == (128, 128)


class TestPixelSnapFull:
    def test_full_pipeline(self, tmp_path) -> None:
        from pixel_studio.pipeline.pixel_snap import pixel_snap
        img = Image.new("RGBA", (64, 64), (200, 100, 50, 255))
        input_path = tmp_path / "test_input.png"
        img.save(input_path)

        result = pixel_snap(input_path, tmp_path / "out", k_colors=8)
        assert "native" in result
        assert "snapped" in result
        assert "chroma" in result
        assert result["native"].mode == "RGBA"
        assert result["snapped"].size == (1024, 1024)
        assert result["chroma"].mode == "RGBA"
        assert (tmp_path / "out" / "test_input-native.png").exists()
        assert (tmp_path / "out" / "test_input-snapped.png").exists()
        assert (tmp_path / "out" / "test_input-snapped-chroma.png").exists()
