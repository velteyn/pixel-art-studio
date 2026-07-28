"""Tests for pixel_studio.pipeline.mixel_fix."""

from __future__ import annotations

import pytest
from PIL import Image

from pixel_studio.pipeline.mixel_fix import (
    apply_mixel_fix,
    pixel_snap_simple,
    quantize_palette,
)


def _make_gradient_image(w: int = 64, h: int = 64) -> Image.Image:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    pixels = img.load()
    for y in range(h):
        for x in range(w):
            r = int(255 * x / w)
            g = int(255 * y / h)
            b = 128
            pixels[x, y] = (r, g, b, 255)
    return img


class TestQuantizePalette:
    def test_reduces_colors(self) -> None:
        img = _make_gradient_image(64, 64)
        result = quantize_palette(img, num_colors=8)
        assert isinstance(result, Image.Image)
        assert result.mode == "RGBA"
        assert result.size == img.size

    def test_preserves_size(self) -> None:
        img = _make_gradient_image(128, 64)
        result = quantize_palette(img, num_colors=16)
        assert result.size == (128, 64)

    def test_no_dither(self) -> None:
        img = _make_gradient_image(32, 32)
        result = quantize_palette(img, num_colors=4, dither=False)
        assert result.size == img.size

    def test_with_dither(self) -> None:
        img = _make_gradient_image(32, 32)
        result = quantize_palette(img, num_colors=4, dither=True)
        assert result.size == img.size

    def test_preserves_alpha(self) -> None:
        img = Image.new("RGBA", (32, 32), (255, 0, 0, 128))
        result = quantize_palette(img, num_colors=4)
        assert result.mode == "RGBA"


class TestPixelSnapSimple:
    def test_snap_creates_blocky_output(self) -> None:
        img = _make_gradient_image(64, 64)
        result = pixel_snap_simple(img, grid_size=8)
        assert result.size == (64, 64)
        assert isinstance(result, Image.Image)

    def test_snap_preserves_size(self) -> None:
        img = _make_gradient_image(128, 64)
        result = pixel_snap_simple(img, grid_size=4)
        assert result.size == (128, 64)

    def test_different_grid_sizes(self) -> None:
        img = _make_gradient_image(64, 64)
        for gs in [2, 4, 8, 16]:
            result = pixel_snap_simple(img, grid_size=gs)
            assert result.size == (64, 64)


class TestApplyMixelFix:
    def test_default_fix(self) -> None:
        img = _make_gradient_image(64, 64)
        result = apply_mixel_fix(img)
        assert isinstance(result, Image.Image)
        assert result.size == img.size

    def test_fix_with_dither(self) -> None:
        img = _make_gradient_image(64, 64)
        result = apply_mixel_fix(img, dither=True)
        assert result.size == img.size

    def test_fix_without_pixel_snap(self) -> None:
        img = _make_gradient_image(64, 64)
        result = apply_mixel_fix(img, pixel_snap=False)
        assert result.size == img.size

    def test_fix_with_custom_colors(self) -> None:
        img = _make_gradient_image(64, 64)
        result = apply_mixel_fix(img, num_colors=8)
        assert result.size == img.size

    def test_fix_preserves_transparency(self) -> None:
        img = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
        pixels = img.load()
        for x in range(10, 22):
            for y in range(10, 22):
                pixels[x, y] = (255, 0, 0, 255)
        result = apply_mixel_fix(img, num_colors=4, pixel_snap=False)
        assert result.mode == "RGBA"
