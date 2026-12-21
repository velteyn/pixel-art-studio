"""Tests for pixel_studio.pipeline.image_pixelize."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageFilter

from pixel_studio.pipeline.image_pixelize import (
    _map_cells_to_palette,
    clean_background,
    convert_to_pixel_art,
    detect_pixel_pitch,
    detect_pixel_scale,
    estimate_background_color,
    estimate_palette_size,
    estimate_pixel_pitch,
    grid_periodicity_scores,
    has_hard_grid,
    ideal_resolutions,
    pixelize_image,
    remove_background,
)


def _small_pixel_art(size: int = 16, colors: int = 4) -> Image.Image:
    """Create a tiny blocky pixel-art image with crisp edges."""
    rng = np.random.RandomState(7)
    palette = np.array([
        [20, 20, 20],
        [230, 30, 30],
        [240, 240, 240],
        [30, 90, 220],
    ], dtype=np.uint8)[:colors]
    idx = rng.randint(0, len(palette), (size, size))
    arr = palette[idx]
    return Image.fromarray(arr, "RGB")


def _upscaled_pixel_art(scale: int = 4, size: int = 16) -> Image.Image:
    small = _small_pixel_art(size=size)
    return small.resize((size * scale, size * scale), Image.NEAREST)


def _smooth_gradient(width: int = 96, height: int = 96) -> Image.Image:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            arr[y, x] = (int(255 * x / width), int(255 * y / height), 128)
    return Image.fromarray(arr, "RGB")


class TestGridPeriodicity:
    def test_returns_scores_for_all_scales(self) -> None:
        img = _smooth_gradient(64, 64)
        scores = grid_periodicity_scores(img, max_scale=8)
        assert set(scores.keys()) == set(range(2, 9))
        assert all(isinstance(v, float) for v in scores.values())

    def test_smooth_image_has_no_hard_grid(self) -> None:
        img = _smooth_gradient(96, 96)
        assert has_hard_grid(img) is False

    def test_upscaled_pixel_art_has_hard_grid(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        assert has_hard_grid(img) is True


class TestDetectPixelScale:
    def test_detects_upscaled_scale(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        scale, rows = detect_pixel_scale(img, colors=4, min_scale=2, max_scale=8, threshold=0.85)
        assert scale == 4
        assert len(rows) > 0

    def test_plateau_rejects_harmonic_multiple(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        scale, rows = detect_pixel_scale(img, colors=4, min_scale=2, max_scale=16)
        assert scale == 4

    def test_rows_have_expected_fields(self) -> None:
        img = _upscaled_pixel_art(scale=3)
        _scale, rows = detect_pixel_scale(img, colors=4, min_scale=2, max_scale=8)
        for row in rows:
            assert "scale" in row
            assert "size" in row
            assert "correlation" in row
            assert "rmse" in row
            assert row["size"] == (img.width // row["scale"], img.height // row["scale"])

    def test_falls_back_to_best_correlation_when_below_threshold(self) -> None:
        img = _smooth_gradient(96, 96)
        scale, rows = detect_pixel_scale(img, colors=16, min_scale=2, max_scale=6, threshold=2.0)
        assert scale >= 2
        assert rows
        best_row = max(rows, key=lambda r: r["correlation"])
        assert scale == best_row["scale"]

    def test_constant_image_does_not_crash(self) -> None:
        img = Image.new("RGB", (128, 128), (128, 128, 128))
        scale, rows = detect_pixel_scale(img, colors=8, min_scale=2, max_scale=8)
        assert scale >= 2
        assert len(rows) == 7


class TestConvertToPixelArt:
    def test_output_size_divides_by_scale(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        result = convert_to_pixel_art(img, scale=4, colors=16)
        assert result.size == (img.width // 4, img.height // 4)

    def test_returns_rgba(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        result = convert_to_pixel_art(img, scale=4, colors=16)
        assert result.mode == "RGBA"

    def test_limits_palette(self) -> None:
        img = _smooth_gradient(120, 120)
        result = convert_to_pixel_art(img, scale=4, colors=8)
        arr = np.asarray(result.convert("RGB"))
        unique = np.unique(arr.reshape(-1, 3), axis=0)
        assert len(unique) <= 8

    def test_scale_one_preserves_size(self) -> None:
        img = _smooth_gradient(32, 32)
        result = convert_to_pixel_art(img, scale=1, colors=8)
        assert result.size == (32, 32)

    def test_invalid_scale_raises(self) -> None:
        img = _smooth_gradient(32, 32)
        with pytest.raises(ValueError):
            convert_to_pixel_art(img, scale=0)

    def test_invalid_colors_raises(self) -> None:
        img = _smooth_gradient(32, 32)
        with pytest.raises(ValueError):
            convert_to_pixel_art(img, scale=2, colors=1)

    def test_alpha_is_binary_no_semi_transparent_pixels(self) -> None:
        img = Image.new("RGBA", (64, 64), (200, 30, 30, 255))
        arr = np.array(img)
        # right half anti-aliased: half-opaque pixels
        arr[:32, 32:] = [200, 30, 30, 128]
        arr[:16, 48:] = [200, 30, 30, 60]
        img = Image.fromarray(arr, "RGBA")
        out = np.asarray(convert_to_pixel_art(img, scale=4, colors=8))
        assert set(np.unique(out[:, :, 3]).tolist()) <= {0, 255}
        # cells with <50% coverage become transparent; 50%+ become opaque
        assert out[0, 0, 3] == 255           # fully opaque region
        assert out[0, -1, 3] == 0            # mostly transparent region
        assert out[-1, 0, 3] == 255

    def test_transparent_pixels_do_not_pollute_palette(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 255, 0, 0))
        arr = np.array(img)
        arr[24:40, 24:40] = [200, 30, 30, 255]
        img = Image.fromarray(arr, "RGBA")
        out = np.asarray(convert_to_pixel_art(img, scale=4, colors=4))
        opaque_colors = np.unique(out[out[:, :, 3] == 255][:, :3], axis=0)
        assert len(opaque_colors) <= 4
        assert (0, 255, 0) not in [tuple(c) for c in opaque_colors.tolist()]

    def test_opaque_pixels_get_average_of_opaque_only(self) -> None:
        img = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        arr = np.array(img)
        arr[:4, :4] = [100, 100, 100, 255]   # cell (0,0): all opaque
        arr[4:, :4] = [200, 0, 0, 255]       # cell (1,0): all opaque
        arr[:4, 4:] = [10, 20, 30, 0]        # cell (0,1): all transparent
        img = Image.fromarray(arr, "RGBA")
        out = np.asarray(convert_to_pixel_art(img, scale=4, colors=4))
        assert out[0, 0, 3] == 255 and out[0, 0, 0] == 100
        assert out[1, 0, 3] == 255 and out[1, 0, 0] == 200
        assert out[0, 1, 3] == 0


class TestDitherAndFlagging:
    def test_map_cells_dither_uses_only_palette_colors(self) -> None:
        palette = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.float32)
        colors = np.array([[[0, 0, 0]], [[64, 64, 64]], [[128, 128, 128]], [[192, 192, 192]]], dtype=np.float32)
        # 4 cells in a row
        cell_colors = colors.reshape(1, 4, 3)
        opaque = np.ones((1, 4), dtype=bool)
        mapped = _map_cells_to_palette(cell_colors, opaque, palette, dither=True)
        uniq = {tuple(c) for c in mapped.tolist()}
        assert uniq <= {(0, 0, 0), (255, 255, 255)}

    def test_map_cells_dither_midgray_mixes_black_white(self) -> None:
        palette = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.float32)
        cell_colors = np.full((4, 4, 3), 128, dtype=np.float32)
        opaque = np.ones((4, 4), dtype=bool)
        mapped = _map_cells_to_palette(cell_colors, opaque, palette, dither=True)
        vals = set(mapped[:, 0].tolist())
        assert vals == {0, 255}

    def test_flag_paints_fuchsia_beyond_threshold(self) -> None:
        palette = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.float32)
        cell_colors = np.full((4, 4, 3), 128, dtype=np.float32)
        opaque = np.ones((4, 4), dtype=bool)
        mapped = _map_cells_to_palette(cell_colors, opaque, palette, flag_threshold=5.0)
        assert (mapped == np.array([255, 0, 255])).all(axis=1).sum() > 0

    def test_flag_threshold_not_triggered_when_exact(self) -> None:
        palette = np.array([[0, 0, 0], [255, 255, 255]], dtype=np.float32)
        cell_colors = np.full((2, 2, 3), 0, dtype=np.float32)
        opaque = np.ones((2, 2), dtype=bool)
        mapped = _map_cells_to_palette(cell_colors, opaque, palette, flag_threshold=1.0)
        assert not (mapped == np.array([255, 0, 255])).all(axis=1).any()

    def test_convert_to_pixel_art_dither_kwarg(self) -> None:
        img = _smooth_gradient(64, 64)
        out = convert_to_pixel_art(img, scale=4, colors=4, dither=True)
        assert out.size == (16, 16)
        out2 = convert_to_pixel_art(img, scale=4, colors=2, flag_threshold=1.0)
        arr = np.asarray(out2)
        flagged = (
            (arr[:, :, 0] == 255)
            & (arr[:, :, 1] == 0)
            & (arr[:, :, 2] == 255)
            & (arr[:, :, 3] == 255)
        )
        assert flagged.any()


class TestIdealResolutions:
    def test_returns_scale_and_sizes(self) -> None:
        res = ideal_resolutions(200, 100, max_scale=6, min_size=16)
        assert (4, 50, 25) in res
        assert all(dw == 200 // s and dh == 100 // s for s, dw, dh in res)

    def test_min_size_filter(self) -> None:
        res = ideal_resolutions(100, 40, max_scale=8, min_size=16)
        assert all(dh >= 16 and dw >= 16 for _, dw, dh in res)
        assert all(s <= 8 for s, _, _ in res)


class TestTargetResolution:
    def test_exact_target_size(self) -> None:
        img = _smooth_gradient(120, 120)
        result = convert_to_pixel_art(img, colors=8, target_size=(37, 23))
        assert result.size == (37, 23)
        assert result.mode == "RGBA"

    def test_target_size_limits_palette(self) -> None:
        img = _smooth_gradient(120, 120)
        result = convert_to_pixel_art(img, colors=8, target_size=(40, 40))
        arr = np.asarray(result.convert("RGB"))
        assert len(np.unique(arr.reshape(-1, 3), axis=0)) <= 8

    def test_target_size_alpha_is_binary(self) -> None:
        img = Image.new("RGBA", (80, 40), (200, 30, 30, 255))
        arr = np.array(img)
        arr[:, 40:] = [200, 30, 30, 120]  # semi-transparent half
        img = Image.fromarray(arr, "RGBA")
        out = np.asarray(convert_to_pixel_art(img, colors=4, target_size=(20, 10)))
        assert out.shape[:2] == (10, 20)
        assert set(np.unique(out[:, :, 3]).tolist()) <= {0, 255}
        assert out[5, 2, 3] == 255   # opaque side
        assert out[5, 17, 3] == 0    # transparent side

    def test_target_size_invalid_raises(self) -> None:
        img = _smooth_gradient(32, 32)
        with pytest.raises(ValueError):
            convert_to_pixel_art(img, target_size=(0, 10))
        with pytest.raises(ValueError):
            convert_to_pixel_art(img, target_size=(10, -1))

    def test_target_size_takes_precedence_over_scale(self) -> None:
        img = _smooth_gradient(64, 64)
        result = convert_to_pixel_art(img, scale=99, colors=8, target_size=(10, 10))
        assert result.size == (10, 10)

    def test_pixelize_image_target_size(self) -> None:
        img = _smooth_gradient(200, 100)
        result, eff_scale = pixelize_image(img, colors=8, target_size=(50, 25))
        assert result.size == (50, 25)
        assert eff_scale == 4


class TestUpscale:
    def test_upscale_multiplies_output_size(self) -> None:
        img = _smooth_gradient(120, 120)
        result = convert_to_pixel_art(img, scale=4, colors=8, upscale=4)
        assert result.size == ((120 // 4) * 4, (120 // 4) * 4)

    def test_upscale_blocks_are_uniform_squares(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        native = convert_to_pixel_art(img, scale=4, colors=4)
        up = convert_to_pixel_art(img, scale=4, colors=4, upscale=4)
        assert up.size == (native.width * 4, native.height * 4)
        # each native pixel becomes a 4x4 block
        up_arr = np.asarray(up)
        nat_arr = np.asarray(native)
        for y in range(0, min(8, native.height)):
            for x in range(0, min(8, native.width)):
                block = up_arr[y*4:(y+1)*4, x*4:(x+1)*4]
                assert np.array_equal(block, np.broadcast_to(nat_arr[y, x], (4, 4, 4)))

    def test_upscale_default_is_one(self) -> None:
        img = _smooth_gradient(32, 32)
        assert convert_to_pixel_art(img, scale=2, colors=8).size == (16, 16)

    def test_upscale_with_target_size(self) -> None:
        img = _smooth_gradient(200, 100)
        result = convert_to_pixel_art(img, colors=8, target_size=(50, 25), upscale=8)
        assert result.size == (400, 200)

    def test_upscale_via_pixelize_image(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        result, scale = pixelize_image(img, colors=4, min_scale=2, max_scale=8, upscale=4)
        assert scale == 4
        assert result.size == ((img.width // 4) * 4, (img.height // 4) * 4)

    def test_invalid_upscale_raises(self) -> None:
        img = _smooth_gradient(32, 32)
        with pytest.raises(ValueError):
            convert_to_pixel_art(img, scale=2, colors=8, upscale=0)


class TestPixelizeImage:
    def test_auto_detect_returns_image_and_scale(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        result, scale = pixelize_image(img, colors=4, min_scale=2, max_scale=8)
        assert scale == 4
        assert result.size == (img.width // 4, img.height // 4)

    def test_explicit_scale_skips_detection(self) -> None:
        img = _smooth_gradient(64, 64)
        result, scale = pixelize_image(img, colors=8, scale=8)
        assert scale == 8
        assert result.size == (8, 8)


class TestBackgroundCleanup:
    def test_estimate_background_color_reads_border(self) -> None:
        img = Image.new("RGBA", (64, 64), (140, 138, 130, 255))
        arr = np.array(img)
        arr[20:44, 20:44] = [220, 30, 30, 255]
        img = Image.fromarray(arr, "RGBA")
        bg = estimate_background_color(img)
        assert bg == (140, 138, 130)

    def test_clean_background_makes_bg_transparent(self) -> None:
        img = Image.new("RGBA", (64, 64), (140, 138, 130, 255))
        arr = np.array(img)
        arr[20:44, 20:44] = [220, 30, 30, 255]
        img = Image.fromarray(arr, "RGBA")

        result = clean_background(img, tolerance=20)
        out = np.array(result)
        assert out[0, 0, 3] == 0
        assert out[32, 32, 3] == 255
        assert tuple(out[32, 32, :3]) == (220, 30, 30)

    def test_clean_background_flat_mode_keeps_opaque(self) -> None:
        img = Image.new("RGBA", (64, 64), (140, 138, 130, 255))
        arr = np.array(img)
        arr[20:44, 20:44] = [220, 30, 30, 255]
        img = Image.fromarray(arr, "RGBA")

        result = clean_background(img, tolerance=20, make_transparent=False)
        out = np.array(result)
        assert out[0, 0, 3] == 255
        assert tuple(out[0, 0, :3]) == (140, 138, 130)

    def test_clean_background_keeps_interior_gray_not_connected_to_border(self) -> None:
        img = Image.new("RGBA", (64, 64), (140, 138, 130, 255))
        arr = np.array(img)
        arr[16:48, 16:48] = [220, 30, 30, 255]
        arr[28:36, 28:36] = [140, 138, 130, 255]   # gray patch inside the red body
        img = Image.fromarray(arr, "RGBA")

        result = clean_background(img, tolerance=20)
        out = np.array(result)
        assert out[0, 0, 3] == 0            # border background removed
        assert out[32, 32, 3] == 255        # interior gray patch preserved (no hole)

    def test_clean_background_unchanged_when_border_is_transparent(self) -> None:
        img = Image.new("RGBA", (64, 64), (140, 138, 130, 0))
        arr = np.array(img)
        arr[20:44, 20:44] = [220, 30, 30, 255]
        img = Image.fromarray(arr, "RGBA")

        result = clean_background(img, tolerance=20)
        assert np.array_equal(np.asarray(result), np.asarray(img))

    def test_clean_background_chroma_removes_enclosed_pockets(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 250, 10, 255))
        arr = np.array(img)
        arr[12:52, 12:52] = [220, 30, 30, 255]
        arr[24:40, 24:40] = [0, 250, 10, 255]   # enclosed lime pocket inside body
        img = Image.fromarray(arr, "RGBA")

        result = clean_background(img, tolerance=20)
        out = np.array(result)
        assert out[0, 0, 3] == 0
        assert out[32, 32, 3] == 0      # enclosed pocket cleared (chroma key)


class TestRemoveBackground:
    def test_removes_opaque_gray_border_background(self) -> None:
        img = Image.new("RGBA", (64, 64), (140, 138, 130, 255))
        arr = np.array(img)
        arr[16:48, 16:48] = [220, 30, 30, 255]
        arr[28:36, 28:36] = [140, 138, 130, 255]   # interior gray patch
        img = Image.fromarray(arr, "RGBA")

        result = remove_background(img, tolerance=20)
        out = np.array(result)
        assert out[0, 0, 3] == 0            # border bg transparent
        assert out[32, 32, 3] == 255        # interior neutral gray kept

    def test_chroma_background_removes_enclosed_pockets(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 250, 10, 255))
        arr = np.array(img)
        arr[12:52, 12:52] = [220, 30, 30, 255]
        arr[24:40, 24:40] = [0, 250, 10, 255]
        img = Image.fromarray(arr, "RGBA")

        result = remove_background(img, tolerance=20)
        out = np.array(result)
        assert out[0, 0, 3] == 0
        assert out[32, 32, 3] == 0
        assert out[16, 16, 3] == 255

    def test_no_opaque_border_returns_unchanged(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        arr = np.array(img)
        arr[20:44, 20:44] = [220, 30, 30, 255]
        img = Image.fromarray(arr, "RGBA")

        result = remove_background(img)
        assert np.array_equal(np.asarray(result), np.asarray(img))

    def test_dark_green_bg_does_not_erode_green_character_fringe(self) -> None:
        img = Image.new("RGBA", (32, 32), (36, 134, 30, 255))
        arr = np.array(img)
        arr[10:22, 10:22] = [60, 180, 25, 255]   # greenish character facing dark green bg
        arr[15, 15] = [220, 30, 30, 255]
        img = Image.fromarray(arr, "RGBA")

        result = remove_background(img, tolerance=20)
        out = np.array(result)
        assert out[0, 0, 3] == 0        # dark green background removed
        assert out[10, 10, 3] == 255     # character edge NOT fringe-eroded
        assert out[15, 15, 3] == 255

    def test_border_connected_shadow_removed_on_saturated_bg(self) -> None:
        img = Image.new("RGBA", (40, 40), (23, 124, 7, 255))
        arr = np.array(img)
        arr[8:32, 8:32] = [80, 60, 40, 255]       # character body
        arr[16:24, 12:18] = [53, 116, 0, 255]     # greenish uniform detail
        arr[32:36, 8:32] = [0, 74, 8, 255]        # dark green ground shadow
        img = Image.fromarray(arr, "RGBA")

        result = remove_background(img, tolerance=30)
        out = np.array(result)
        assert out[34, 20, 3] == 0        # ground shadow removed
        assert out[5, 5, 3] == 0          # background removed
        assert out[20, 20, 3] == 255      # body kept
        assert out[20, 15, 3] == 255      # green uniform detail kept

    def test_enclosed_bg_pockets_removed_for_saturated_dark_bg(self) -> None:
        img = Image.new("RGBA", (40, 40), (30, 126, 19, 255))
        arr = np.array(img)
        arr[8:32, 8:32] = [80, 60, 40, 255]      # character body
        arr[16:24, 16:24] = [30, 126, 19, 255]   # enclosed background pocket
        img = Image.fromarray(arr, "RGBA")

        result = remove_background(img, tolerance=30)
        out = np.array(result)
        assert out[0, 0, 3] == 0         # outer background removed
        assert out[20, 20, 3] == 0       # enclosed pocket removed
        assert out[10, 10, 3] == 255     # character preserved

    def test_chroma_fringe_pixels_are_removed(self) -> None:
        img = Image.new("RGBA", (32, 32), (0, 250, 10, 255))
        arr = np.array(img)
        arr[10:22, 10:22] = [100, 50, 30, 255]
        arr[10, 10] = [40, 140, 20, 255]   # greenish fringe corner (adjacent to bg)
        arr[15, 15] = [60, 180, 25, 255]   # greenish pixel deep inside (not adjacent)
        img = Image.fromarray(arr, "RGBA")

        result = remove_background(img, tolerance=20)
        out = np.array(result)
        assert out[10, 10, 3] == 0    # fringe blend removed
        assert out[11, 11, 3] == 255  # solid character pixel kept
        assert out[15, 15, 3] == 255  # interior pixel not adjacent to bg kept

    def test_chroma_bg_coverage_does_not_pollute_palette(self) -> None:
        img = Image.new("RGBA", (64, 64), (0, 250, 10, 255))
        arr = np.array(img)
        arr[16:48, 16:48] = [220, 30, 30, 255]
        arr[24:36, 24:36] = [240, 240, 240, 255]
        img = Image.fromarray(arr, "RGBA")
        cleaned = remove_background(img)
        out = np.asarray(convert_to_pixel_art(cleaned, scale=4, colors=4))
        opaque = out[out[:, :, 3] == 255][:, :3]
        assert not ((opaque[:, 1] > 200) & (opaque[:, 0] < 30) & (opaque[:, 2] < 30)).any()


class TestPixelPitchAndMajority:
    def test_estimate_pixel_pitch_uniform(self) -> None:
        img = _upscaled_pixel_art(scale=4)
        assert estimate_pixel_pitch(img) == (4.0, 4.0)

    def test_estimate_pixel_pitch_anisotropic(self) -> None:
        small = _small_pixel_art(size=16, colors=4)
        stretched = small.resize((16 * 4, 16 * 6), Image.NEAREST)
        assert estimate_pixel_pitch(stretched) == (4.0, 6.0)

    def test_detect_pixel_pitch_anisotropic(self) -> None:
        small = _small_pixel_art(size=16, colors=4)
        stretched = small.resize((16 * 4, 16 * 6), Image.NEAREST)
        grid = detect_pixel_pitch(stretched, colors=4)
        assert grid is not None
        assert grid["pitch_x"] == 4.0
        assert grid["pitch_y"] == 6.0
        assert grid["size"] == (16, 16)
        assert grid["correlation"] >= 0.92

    def test_blurred_pseudo_pixel_art_has_no_fast_grid(self) -> None:
        img = _upscaled_pixel_art(scale=4).filter(ImageFilter.GaussianBlur(4))
        assert estimate_pixel_pitch(img) is None
        assert detect_pixel_pitch(img, colors=4, threshold=0.99) is None

    def test_smooth_gradient_rejected_by_pitch_detector(self) -> None:
        img = _smooth_gradient(96, 96)
        assert detect_pixel_pitch(img, colors=16) is None

    def test_pixelize_image_auto_handles_stretched_grid(self) -> None:
        small = _small_pixel_art(size=16, colors=4)
        stretched = small.resize((16 * 4, 16 * 6), Image.NEAREST)
        native, scale = pixelize_image(stretched, colors=4)
        assert native.size == (16, 16)
        assert scale == 5  # average of 4px and 6px pitch

    def test_majority_downscale_preserves_dominant_color(self) -> None:
        img = Image.new("RGB", (16, 16), (200, 50, 50))
        arr = np.array(img)
        # Noise pixel in each 4x4 cell; averaging would darken, majority keeps base.
        arr[0, 0] = [0, 0, 0]
        arr[4, 4] = [255, 255, 255]
        arr[8, 8] = [0, 255, 0]
        arr[12, 12] = [0, 0, 255]
        img = Image.fromarray(arr, "RGB")
        out = convert_to_pixel_art(img, scale=4, colors=4, downscale_mode="majority")
        assert out.size == (4, 4)
        assert out.getpixel((0, 0))[:3] == (200, 50, 50)
        assert out.getpixel((1, 1))[:3] == (200, 50, 50)
        assert out.getpixel((3, 3))[:3] == (200, 50, 50)

    def test_majority_downscale_invalid_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            convert_to_pixel_art(_small_pixel_art(), scale=4, downscale_mode="nearest")

    def test_estimate_palette_size_exact_for_few_colors(self) -> None:
        img = _small_pixel_art(size=16, colors=4)
        assert estimate_palette_size(img, max_colors=32) == 4

    def test_estimate_palette_size_bounded_for_smooth_image(self) -> None:
        img = _smooth_gradient(96, 96)
        k = estimate_palette_size(img, max_colors=32)
        assert 2 <= k <= 32
