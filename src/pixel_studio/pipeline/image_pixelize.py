"""Convert blurred / AI-generated pseudo pixel-art images into real pixel art.

Unlike :mod:`pixel_snap` (which assumes a hard pixel grid exists), this
module handles images that are *pixel-art-like* but soft / blurred and
have no exact hidden grid (typical Stable Diffusion output).

Pipeline:
1. :func:`grid_periodicity_scores` — check for a hard nearest-neighbor grid.
2. :func:`detect_pixel_scale` — reconstruction sweep over candidate scales:
   BOX downscale -> palette quantize -> NEAREST upscale -> correlation with
   the source luminance. Picks the largest scale whose correlation stays
   above ``threshold`` (chunkiest pixels that still preserve the artwork).
3. :func:`convert_to_pixel_art` — alpha-aware downsample to the atom grid,
   palette built from fully-visible (opaque) cells only, optional Bayer
   dithering for in-between tones, optional fuchsia flagging of ambiguous
   cells. Always binary alpha (0 or 255) — no semi-transparent pixels.
4. :func:`clean_background` — optional background cleanup: only
   border-connected background areas are removed (no interior holes);
   skipped when the border is already transparent.

Grid pitch detection and elbow palette-size estimation are adapted from
Astropulse/pixeldetector (MIT License, Copyright (c) 2023 Astropulse):
https://github.com/Astropulse/pixeldetector
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation
from scipy.ndimage import label as nd_label
from scipy.signal import find_peaks

logger = logging.getLogger(__name__)

DEFAULT_COLORS = 32
DEFAULT_MIN_SCALE = 2
DEFAULT_MAX_SCALE = 16
# Detail-preserving default: pick the chunkiest scale that still keeps at
# least ~92% correlation with the source (0.85 was too coarse for blurred
# AI pseudo-pixel art — e.g. it picked 4x on prova 3 when 2x retains more).
DEFAULT_CORRELATION_THRESHOLD = 0.92
# Candidate scales whose correlation is within this tolerance of the best
# correlation form the "high-fidelity plateau"; the largest of them wins.
# Without it, harmonic multiples (e.g. 16x on an 8px-grid pixel-art source)
# can sneak over the absolute threshold and blur real pixels away.
DEFAULT_PLATEAU_TOLERANCE = 0.005
HARD_GRID_THRESHOLD = 0.05
DEFAULT_BG_TOLERANCE = 30
DEFAULT_ALPHA_THRESHOLD = 0.5
DEFAULT_FLAG_THRESHOLD = 40.0
DEFAULT_FLAG_COLOR = (255, 0, 255)

# 4x4 Bayer matrix normalized to [0, 1)
_BAYER_4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
)


def _quantize_rgb(image: Image.Image, colors: int) -> Image.Image:
    return (
        image.convert("RGB")
        .quantize(
            colors=colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
        .convert("RGB")
    )


def grid_periodicity_scores(image: Image.Image, max_scale: int = DEFAULT_MAX_SCALE) -> dict[int, float]:
    """Return an edge-periodicity score for each candidate scale.

    Real pixel art upscaled with nearest-neighbor concentrates edge energy on
    periodic grid lines, giving a clear peak. Blurred AI pseudo pixel art
    gives flat, near-zero scores for all scales.
    """
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    edge_x = np.abs(np.diff(gray, axis=1)).sum(axis=0).astype(np.float64)
    edge_x = edge_x / (edge_x.max() + 1e-9)

    scores: dict[int, float] = {}
    for scale in range(2, max_scale + 1):
        folded = np.zeros(scale, dtype=np.float64)
        idx = np.arange(len(edge_x)) % scale
        np.add.at(folded, idx, edge_x)
        scores[scale] = float(folded.var() / (folded.mean() ** 2 + 1e-12))
    return scores


def has_hard_grid(image: Image.Image, max_scale: int = DEFAULT_MAX_SCALE) -> bool:
    """True when the image contains a detectable periodic pixel grid."""
    scores = grid_periodicity_scores(image, max_scale=max_scale)
    return bool(scores) and max(scores.values()) >= HARD_GRID_THRESHOLD


def detect_pixel_scale(
    image: Image.Image,
    colors: int = DEFAULT_COLORS,
    min_scale: int = DEFAULT_MIN_SCALE,
    max_scale: int = DEFAULT_MAX_SCALE,
    threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    plateau_tolerance: float = DEFAULT_PLATEAU_TOLERANCE,
) -> tuple[int, list[dict[str, Any]]]:
    """Estimate the most plausible pixel atom size.

    Returns ``(best_scale, rows)`` where each row is
    ``{"scale", "size", "correlation", "rmse"}``.
    """
    img = image.convert("RGB")
    width, height = img.size
    gray_orig = np.asarray(img.convert("L"), dtype=np.float32).ravel()
    orig_arr = np.asarray(img, dtype=np.float32)
    orig_std = float(gray_orig.std())

    rows: list[dict[str, Any]] = []
    for scale in range(min_scale, max_scale + 1):
        dw, dh = width // scale, height // scale
        if dw < 16 or dh < 16:
            continue

        small = img.resize((dw, dh), Image.BOX)
        quantized = _quantize_rgb(small, colors)
        up = quantized.resize((width, height), Image.NEAREST)

        g = np.asarray(up.convert("L"), dtype=np.float32).ravel()
        if orig_std > 0 and float(g.std()) > 0:
            corr = float(np.corrcoef(gray_orig, g)[0, 1])
        else:
            corr = 1.0
        rmse = float(np.sqrt(((np.asarray(up, dtype=np.float32) - orig_arr) ** 2).mean()))
        rows.append({"scale": scale, "size": (dw, dh), "correlation": corr, "rmse": rmse})

    if not rows:
        return min_scale, rows

    max_corr = max(r["correlation"] for r in rows)
    if max_corr >= threshold:
        cutoff = max(threshold, max_corr - plateau_tolerance)
        candidates = [r for r in rows if r["correlation"] >= cutoff]
        best = max(candidates, key=lambda r: r["scale"])
    else:
        best = max(rows, key=lambda r: r["correlation"])
    return int(best["scale"]), rows


def _pitch_from_peaks(peaks: np.ndarray) -> float | None:
    """Median spacing of edge-sum peaks, or None if the spacing is irregular."""
    if len(peaks) < 3:
        return None
    spacings = np.diff(peaks).astype(np.float64)
    median = float(np.median(spacings))
    if not np.isfinite(median) or median <= 0:
        return None
    # Reject noisy pseudo-pixel art where peaks are scattered irregularly.
    tolerance = max(1.0, median * 0.35)
    regular = float(np.mean(np.abs(spacings - median) <= tolerance))
    if regular < 0.6:
        return None
    return median


def estimate_pixel_pitch(image: Image.Image) -> tuple[float, float] | None:
    """Estimate source-pixel pitch independently on X and Y from edge peaks.

    Adapted from Astropulse/pixeldetector's ``pixel_detect`` (MIT License).
    Returns ``(pitch_x, pitch_y)`` in source pixels, or ``None`` when the image
    has no regular hard grid (e.g. blurred AI pseudo-pixel art). Handles
    anisotropic / stretched pixel art where X and Y pitches differ.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]
    if width < 8 or height < 8:
        return None
    hdiff = np.sqrt(((rgb[:, :-1, :] - rgb[:, 1:, :]) ** 2).sum(axis=2))
    vdiff = np.sqrt(((rgb[:-1, :, :] - rgb[1:, :, :]) ** 2).sum(axis=2))
    hsum = hdiff.sum(axis=0)
    vsum = vdiff.sum(axis=1)
    hpeaks, _ = find_peaks(hsum, distance=1, height=0.0)
    vpeaks, _ = find_peaks(vsum, distance=1, height=0.0)
    px = _pitch_from_peaks(hpeaks)
    py = _pitch_from_peaks(vpeaks)
    if px is None or py is None:
        return None
    return px, py


def detect_pixel_pitch(
    image: Image.Image,
    colors: int = DEFAULT_COLORS,
    threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    min_pitch: float = 1.0,
    max_pitch: float = float(DEFAULT_MAX_SCALE),
    min_size: int = 16,
) -> dict[str, Any] | None:
    """Fast anisotropic grid candidate validated by reconstruction correlation.

    Uses :func:`estimate_pixel_pitch` to propose a grid, then checks that BOX
    downscale → palette quantize → NEAREST upscale reconstructs the source at
    least ``threshold``. Returns a dict with ``pitch_x``, ``pitch_y``,
    ``size=(w,h)`` and ``correlation``, or ``None`` to fall back to the robust
    correlation sweep (:func:`detect_pixel_scale`).
    """
    pitch = estimate_pixel_pitch(image)
    if pitch is None:
        return None
    if not has_hard_grid(image):
        return None
    pitch_x, pitch_y = pitch
    if not (min_pitch <= pitch_x <= max_pitch and min_pitch <= pitch_y <= max_pitch):
        return None
    width, height = image.size
    dw = max(1, int(round(width / pitch_x)))
    dh = max(1, int(round(height / pitch_y)))
    if dw < min_size or dh < min_size:
        return None

    rgb = image.convert("RGB")
    gray_orig = np.asarray(rgb.convert("L"), dtype=np.float32).ravel()
    small = rgb.resize((dw, dh), Image.BOX)
    up = _quantize_rgb(small, colors).resize((width, height), Image.NEAREST)
    g = np.asarray(up.convert("L"), dtype=np.float32).ravel()
    if gray_orig.std() > 0 and g.std() > 0:
        corr = float(np.corrcoef(gray_orig, g)[0, 1])
    else:
        corr = 1.0
    if corr < threshold:
        return None
    return {
        "pitch_x": float(pitch_x),
        "pitch_y": float(pitch_y),
        "size": (dw, dh),
        "correlation": corr,
    }


def estimate_palette_size(
    image: Image.Image,
    max_colors: int = 32,
    min_colors: int = 2,
    sample_limit: int = 16384,
) -> int:
    """Estimate a good palette size for the image.

    Inspired by Astropulse/pixeldetector's ``determine_best_k`` (MIT License):
    palette-art images with few unique colors get their exact color count;
    otherwise the k-means distortion curve is evaluated on a deterministic
    subsample and the smallest k reaching <=1% of k=1 distortion is returned
    (capped at ``max_colors``).
    """
    max_colors = max(2, int(max_colors))
    min_colors = max(2, min(int(min_colors), max_colors))
    arr_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8).reshape(-1, 3)
    unique_count = len(np.unique(arr_u8, axis=0))
    if unique_count <= max_colors:
        return max(min_colors, unique_count)

    arr = arr_u8.astype(np.float32)
    if len(arr) > sample_limit:
        step = max(1, len(arr) // sample_limit)
        arr = arr[::step][:sample_limit]
    if len(arr) == 0:
        return min_colors
    sample = Image.fromarray(arr.reshape(1, -1, 3).astype(np.uint8), "RGB")

    distortions: list[float] = []
    for k in range(1, max_colors + 1):
        q = sample.quantize(
            colors=k, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
        )
        palette = np.asarray(q.getpalette()[: k * 3], dtype=np.float32).reshape(-1, 3)
        idx = np.asarray(q, dtype=np.int32).reshape(-1)
        assigned = palette[idx]
        distortions.append(float(((arr - assigned) ** 2).sum()))
    d = np.asarray(distortions, dtype=np.float64)
    if d[0] <= 0:
        return min_colors
    rel = d / d[0]
    candidates = np.nonzero(rel <= 0.01)[0]
    if len(candidates) == 0:
        return max_colors
    best_k = int(candidates[0]) + 1
    return max(min_colors, min(best_k, max_colors))


def _cell_stats(
    image: Image.Image,
    scale: int,
    alpha_threshold: float = DEFAULT_ALPHA_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-aware block downsample.

    Returns ``(cell_colors, opaque)``:
    - ``cell_colors``: float32 array ``(dh, dw, 3)`` — average of the opaque
      (alpha >= 128) pixels in each cell. Transparent pixels' RGB (often a
      flat background color) are never mixed in.
    - ``opaque``: bool array ``(dh, dw)`` — True when the opaque pixel
      coverage of the cell is >= ``alpha_threshold``. Alpha is binarized,
      so no semi-transparent pixels are ever produced.
    """
    arr = np.asarray(image.convert("RGBA"), dtype=np.float32)
    height, width = arr.shape[:2]
    s = max(1, int(scale))
    dw, dh = max(1, width // s), max(1, height // s)
    cropped = arr[: dh * s, : dw * s]
    blocks = cropped.reshape(dh, s, dw, s, 4)

    alpha = blocks[..., 3]
    opaque_px = alpha >= 128
    coverage = opaque_px.mean(axis=(1, 3))
    opaque = coverage >= alpha_threshold

    weights = opaque_px[..., None].astype(np.float32)
    rgb = blocks[..., :3]
    counts = weights.sum(axis=(1, 3))
    colors_sum = (rgb * weights).sum(axis=(1, 3))
    cell_colors = colors_sum / np.maximum(counts, 1.0)
    return cell_colors.astype(np.float32), opaque


def _cell_stats_target(
    image: Image.Image,
    target_size: tuple[int, int],
    alpha_threshold: float = DEFAULT_ALPHA_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Alpha-aware downsample to an arbitrary target resolution.

    Uses area (BOX) resampling on binary-opacity coverage and premultiplied
    RGB, so any output pixel size works (not just integer scales).
    Returns ``(cell_colors, opaque)`` shaped ``(th, tw, 3)`` / ``(th, tw)``.
    """
    tw, th = int(target_size[0]), int(target_size[1])
    if tw < 1 or th < 1:
        raise ValueError(f"target_size must be positive, got {target_size}")

    arr = np.asarray(image.convert("RGBA"), dtype=np.float32)
    alpha = arr[:, :, 3]
    opaque_px = (alpha >= 128).astype(np.float32)
    rgb = arr[:, :, :3]

    def resize_f(channel: np.ndarray) -> np.ndarray:
        return np.asarray(
            Image.fromarray(channel, mode="F").resize((tw, th), Image.Resampling.BOX),
            dtype=np.float32,
        )

    coverage = resize_f(opaque_px)
    opaque = coverage >= alpha_threshold
    colors_sum = np.stack(
        [resize_f(rgb[:, :, c] * opaque_px) for c in range(3)], axis=-1
    )
    cell_colors = colors_sum / np.maximum(coverage, 1e-6)[..., None]
    return cell_colors.astype(np.float32), opaque


def _cell_stats_majority(
    image: Image.Image,
    scale: int,
    alpha_threshold: float = DEFAULT_ALPHA_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized majority-color block downsample for hard pixel grids.

    Replaces the per-tile Python k-means loop from Astropulse/pixeldetector
    (MIT) with a globally quantized 256-color palette + per-cell mode vote.
    Preserves dominant original colors instead of averaging edge/JPEG noise.
    """
    arr = np.asarray(image.convert("RGBA"))
    height, width = arr.shape[:2]
    s = max(1, int(scale))
    dh, dw = max(1, height // s), max(1, width // s)
    cropped = arr[: dh * s, : dw * s]
    rgb = Image.fromarray(cropped[:, :, :3], "RGB")
    quantized = rgb.quantize(
        colors=256,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    idx = np.asarray(quantized, dtype=np.int32)
    palette_raw = quantized.getpalette() or []
    palette = np.asarray(palette_raw, dtype=np.float32).reshape(-1, 3)
    if palette.shape[0] < 256:
        palette = np.vstack(
            [palette, np.zeros((256 - palette.shape[0], 3), dtype=np.float32)]
        )

    n = s * s
    idx_blocks = idx.reshape(dh, s, dw, s).transpose(0, 2, 1, 3).reshape(dh, dw, n)
    opaque_px = cropped[:, :, 3] >= 128
    op_blocks = opaque_px.reshape(dh, s, dw, s).transpose(0, 2, 1, 3).reshape(dh, dw, n)
    coverage = op_blocks.mean(axis=-1)
    opaque = coverage >= alpha_threshold

    sentinel = 256
    vals = np.where(op_blocks, idx_blocks, sentinel).reshape(-1, n)
    counts = np.zeros((vals.shape[0], 257), dtype=np.uint16)
    rows = np.repeat(np.arange(vals.shape[0]), n)
    np.add.at(counts, (rows, vals.ravel()), 1)
    counts[:, sentinel] = 0
    mode_idx = counts.argmax(axis=1)
    cell_colors = palette[np.clip(mode_idx, 0, 255)].reshape(dh, dw, 3)
    return cell_colors.astype(np.float32), opaque


def _palette_from_opaque_cells(cell_colors: np.ndarray, opaque: np.ndarray, colors: int) -> np.ndarray:
    """Build the palette from opaque cell colors only (median-cut)."""
    flat = np.clip(cell_colors[opaque], 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    quantized = Image.fromarray(flat, "RGB").quantize(
        colors=colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    )
    palette = quantized.getpalette()
    n = len(palette) // 3
    pal = np.array(palette[: n * 3], dtype=np.float32).reshape(-1, 3)
    return pal


def _map_cells_to_palette(
    cell_colors: np.ndarray,
    opaque: np.ndarray,
    palette: np.ndarray,
    *,
    dither: bool = False,
    flag_threshold: float | None = None,
    flag_color: tuple[int, int, int] = DEFAULT_FLAG_COLOR,
) -> np.ndarray:
    """Map opaque cell colors to palette, returning an ``(N, 3)`` uint8 array.

    - ``dither=True``: ordered 4x4 Bayer dithering between the two nearest
      palette colors for colors lying between palette entries (pixel-art
      shading instead of extra palette shades).
    - ``flag_threshold``: colors whose nearest-palette RGB residual is >=
      this value are painted ``flag_color`` (fuchsia by default) so the
      artist can spot and fix them manually.
    """
    flat = cell_colors[opaque]
    if len(flat) == 0:
        return np.zeros((0, 3), dtype=np.uint8)

    dists = ((flat[:, None, :] - palette[None, :, :]) ** 2).sum(-1)
    nearest = dists.argmin(1)
    chosen = palette[nearest].astype(np.float32)

    if dither:
        second_dists = dists.copy()
        rows = np.arange(len(flat))
        second_dists[rows, nearest] = np.inf
        second = second_dists.argmin(1)

        p1 = palette[nearest]
        p2 = palette[second]
        vec = p2 - p1
        denom = (vec * vec).sum(1)
        t = np.zeros(len(flat), dtype=np.float32)
        nz = denom > 1e-6
        if nz.any():
            t[nz] = ((flat[nz] - p1[nz]) * vec[nz]).sum(1) / denom[nz]
        t = np.clip(t, 0.0, 1.0)

        ys, xs = np.nonzero(opaque)
        threshold = _BAYER_4[ys % 4, xs % 4]
        chosen = np.where((t > threshold)[:, None], p2, p1)

    if flag_threshold is not None:
        residual = np.sqrt(dists[np.arange(len(flat)), nearest])
        flagged = residual >= flag_threshold
        if flagged.any():
            chosen = chosen.copy()
            chosen[flagged] = np.array(flag_color, dtype=np.float32)

    return np.clip(chosen, 0, 255).astype(np.uint8)


def convert_to_pixel_art(
    image: Image.Image,
    scale: int = 1,
    colors: int = DEFAULT_COLORS,
    *,
    target_size: tuple[int, int] | None = None,
    alpha_threshold: float = DEFAULT_ALPHA_THRESHOLD,
    dither: bool = False,
    flag_threshold: float | None = None,
    flag_color: tuple[int, int, int] = DEFAULT_FLAG_COLOR,
    upscale: int = 1,
    downscale_mode: str = "average",
) -> Image.Image:
    """Downsample the image to the pixel grid and quantize its palette.

    Two sizing modes:
    - ``scale``: integer atom size → output is ``width // scale`` × ``height // scale``.
    - ``target_size=(w, h)``: exact output resolution in pixels (any size,
      BOX/area resampling); takes precedence over ``scale``.

    ``upscale`` (default 1) then enlarges the result by that integer factor
    with NEAREST resampling — each pixel becomes a uniform ``upscale``×``upscale``
    square block, for a larger canvas without changing the pixel art.

    Returns a native-resolution RGBA image with binary alpha (0 or 255) and
    at most ``colors`` unique RGB values (plus ``flag_color`` when
    ``flag_threshold`` is set).
    """
    if colors < 2:
        raise ValueError(f"colors must be >= 2, got {colors}")
    if upscale < 1:
        raise ValueError(f"upscale must be >= 1, got {upscale}")
    if downscale_mode not in ("average", "majority"):
        raise ValueError(f"downscale_mode must be 'average' or 'majority', got {downscale_mode!r}")

    img = image.convert("RGBA")
    width, height = img.size

    if target_size is not None:
        dw, dh = int(target_size[0]), int(target_size[1])
        if dw < 1 or dh < 1:
            raise ValueError(f"target_size must be positive, got {target_size}")
        cell_colors, opaque = _cell_stats_target(img, (dw, dh), alpha_threshold=alpha_threshold)
    else:
        if scale < 1:
            raise ValueError(f"scale must be >= 1, got {scale}")
        dw, dh = max(1, width // scale), max(1, height // scale)
        if downscale_mode == "majority" and scale >= 2:
            cell_colors, opaque = _cell_stats_majority(img, scale, alpha_threshold=alpha_threshold)
        else:
            cell_colors, opaque = _cell_stats(img, scale, alpha_threshold=alpha_threshold)

    result = np.zeros((dh, dw, 4), dtype=np.uint8)
    if not opaque.any():
        out = Image.fromarray(result, "RGBA")
    else:
        palette = _palette_from_opaque_cells(cell_colors, opaque, colors)
        mapped = _map_cells_to_palette(
            cell_colors, opaque, palette,
            dither=dither, flag_threshold=flag_threshold, flag_color=flag_color,
        )
        result[opaque, :3] = mapped
        result[opaque, 3] = 255
        out = Image.fromarray(result, "RGBA")

    if upscale > 1:
        out = out.resize((dw * upscale, dh * upscale), Image.NEAREST)
    return out


def pixelize_image(
    image: Image.Image,
    colors: int = DEFAULT_COLORS,
    scale: int | None = None,
    min_scale: int = DEFAULT_MIN_SCALE,
    max_scale: int = DEFAULT_MAX_SCALE,
    threshold: float = DEFAULT_CORRELATION_THRESHOLD,
    plateau_tolerance: float = DEFAULT_PLATEAU_TOLERANCE,
    target_size: tuple[int, int] | None = None,
    **convert_kwargs: Any,
) -> tuple[Image.Image, int]:
    """Detect the atom scale (if not given) and convert to pixel art.

    When ``target_size=(w, h)`` is provided, conversion goes directly to that
    exact output resolution (scale detection is skipped). Returns
    ``(pixel_art_image, effective_scale)``.
    """
    if target_size is not None:
        output = convert_to_pixel_art(
            image, colors=colors, target_size=target_size, **convert_kwargs
        )
        effective = max(1, int(round(image.width / max(1, output.width))))
        return output, effective
    if scale is None:
        # Fast path: edge-peak pitch (handles anisotropic/stretched grids);
        # validated by reconstruction correlation, else fall back to the sweep.
        fast = detect_pixel_pitch(
            image, colors=colors, threshold=threshold,
            max_pitch=float(max_scale),
        )
        if fast is not None:
            native = convert_to_pixel_art(
                image, colors=colors, target_size=fast["size"], **convert_kwargs
            )
            effective = max(1, int(round((fast["pitch_x"] + fast["pitch_y"]) / 2.0)))
            return native, effective
        scale, _rows = detect_pixel_scale(
            image, colors=colors, min_scale=min_scale, max_scale=max_scale,
            threshold=threshold, plateau_tolerance=plateau_tolerance,
        )
    return convert_to_pixel_art(image, scale, colors=colors, **convert_kwargs), int(scale)


def ideal_resolutions(
    width: int,
    height: int,
    max_scale: int = DEFAULT_MAX_SCALE,
    min_size: int = 16,
) -> list[tuple[int, int, int]]:
    """Return perfect-square atom scales for a source image size.

    Each entry is ``(scale, out_width, out_height)`` where output pixels are
    uniform ``scale``×``scale`` source-pixel blocks (any fractional remainder
    at the right/bottom edge is cropped).
    """
    results: list[tuple[int, int, int]] = []
    for scale in range(2, max_scale + 1):
        dw, dh = width // scale, height // scale
        if dw < min_size or dh < min_size:
            continue
        results.append((scale, dw, dh))
    return results


def _border_pixels(arr: np.ndarray) -> np.ndarray:
    """Return RGBA border pixels flattened to ``(N, 4)``."""
    return np.concatenate(
        [
            arr[0, :, :],
            arr[-1, :, :],
            arr[:, 0, :],
            arr[:, -1, :],
        ],
        axis=0,
    )


def _border_is_transparent(arr: np.ndarray) -> bool:
    border = _border_pixels(arr)
    return bool((border[:, 3] < 128).mean() >= 0.5)


def _is_chroma_bg(bg: np.ndarray | tuple[int, int, int]) -> bool:
    """True chroma-key background (e.g. lime #00FF00): bright AND saturated.

    Ordinary dark green/olive backgrounds (e.g. a green-uniformed soldier on
    a dark green background) are NOT chroma keys — treating them globally
    would erase the character's own similarly-colored pixels.
    """
    hi, lo = int(max(bg)), int(min(bg))
    return hi >= 200 and (hi - lo) >= 80


def _is_bright_chroma_bg(bg: np.ndarray | tuple[int, int, int]) -> bool:
    """Bright chroma key (e.g. lime #00FF00) where hue-fringe erosion is safe."""
    return _is_chroma_bg(bg)


ENCLOSED_BG_TOLERANCE = 8


def _is_saturated_bg(bg: np.ndarray | tuple[int, int, int]) -> bool:
    """Colored background (green/blue/etc., not neutral gray)."""
    return int(max(bg) - min(bg)) >= 40


def _border_connected(mask: np.ndarray) -> np.ndarray:
    labeled, _n = nd_label(mask)
    border_labels = set(
        np.concatenate(
            [labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]]
        ).tolist()
    )
    border_labels.discard(0)
    if not border_labels:
        return np.zeros_like(mask, dtype=bool)
    return np.isin(labeled, list(border_labels))


SHADOW_BAND_FRACTION = 0.75


def _shadow_like_mask(arr: np.ndarray, bg: np.ndarray | tuple[int, int, int]) -> np.ndarray:
    """Pixels that look like a darkened shadow of the background color.

    Restricted to the bottom band in :func:`_background_mask` so a
    green-clad character cannot be flooded through its own dark-green pixels.
    """
    rgb = arr[:, :, :3].astype(np.int32)
    bg_arr = np.asarray(bg, dtype=np.int32)
    dominant = int(np.argmax(bg_arr))
    others = [c for c in range(3) if c != dominant]

    hue_dominant = (
        (rgb[:, :, dominant] > rgb[:, :, others[0]])
        & (rgb[:, :, dominant] > rgb[:, :, others[1]])
    )
    not_brighter = np.all(rgb <= bg_arr[None, None, :] + 12, axis=2)
    darker = rgb.sum(axis=2) <= int(bg_arr.sum()) - 10
    visible = rgb[:, :, dominant] >= 40
    return hue_dominant & not_brighter & darker & visible


def _background_mask(
    arr: np.ndarray,
    bg: np.ndarray,
    tolerance: int,
    include_enclosed: bool,
) -> np.ndarray:
    diff = np.abs(arr[:, :, :3].astype(np.int32) - bg).max(axis=2)
    near = diff <= tolerance
    if include_enclosed:
        return near

    mask = _border_connected(near)

    if _is_saturated_bg(bg):
        # Shadow mat under the feet: only in the bottom band, and only when
        # border-connected through background-like pixels, so the character
        # cannot be flooded through similarly-colored green clothes.
        band_start = int(arr.shape[0] * SHADOW_BAND_FRACTION)
        shadow = np.zeros(near.shape, dtype=bool)
        shadow[band_start:] = _shadow_like_mask(arr[band_start:], bg)
        mask = mask | _border_connected(near | shadow)

        # Clear *enclosed* pockets of the exact background color (gaps
        # between cape/arm/legs). Use a strict tolerance so similarly-colored
        # character pixels (e.g. green uniform) are never touched.
        strict = diff <= min(tolerance, ENCLOSED_BG_TOLERANCE)
        labeled, n = nd_label(strict)
        border_labels = set(
            np.concatenate(
                [labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]]
            ).tolist()
        )
        enclosed_labels = set(range(1, n + 1)) - border_labels
        if enclosed_labels:
            mask = mask | np.isin(labeled, list(enclosed_labels))
    return mask


def _chroma_fringe_mask(
    arr: np.ndarray,
    bg: np.ndarray,
    fg_mask: np.ndarray,
    iterations: int = 3,
) -> np.ndarray:
    """Anti-aliased fringe pixels next to a chroma background.

    Pixels adjacent to the background that still lean toward the background's
    dominant hue (e.g. green-tinted edge blends) are background smoothness,
    not character pixels. Grows the background mask up to ``iterations`` rings
    into such pixels only.
    """
    dominant = int(np.argmax(bg))
    others = [c for c in range(3) if c != dominant]
    rgb = arr[:, :, :3].astype(np.int32)
    hue_like = (
        rgb[:, :, dominant] - np.maximum(rgb[:, :, others[0]], rgb[:, :, others[1]])
    ) > 10

    fringe = np.zeros_like(fg_mask)
    cur_bg = ~fg_mask
    cur_fg = fg_mask.copy()
    for _ in range(iterations):
        ring = binary_dilation(cur_bg, iterations=1) & cur_fg & hue_like
        if not ring.any():
            break
        fringe |= ring
        cur_bg = cur_bg | ring
        cur_fg = cur_fg & ~ring
    return fringe


def estimate_background_color(image: Image.Image) -> tuple[int, int, int]:
    """Estimate the background RGB color from the image border pixels."""
    arr = np.asarray(image.convert("RGBA"), dtype=np.int32)
    border = _border_pixels(arr)
    opaque_border = border[border[:, 3] >= 128]
    sample = opaque_border if len(opaque_border) else border
    median = np.median(sample[:, :3], axis=0)
    return int(median[0]), int(median[1]), int(median[2])


def remove_background(
    image: Image.Image,
    tolerance: int = DEFAULT_BG_TOLERANCE,
) -> Image.Image:
    """Make a uniform/chroma background transparent on the source image.

    Background color is estimated from opaque border pixels. If there are no
    opaque border pixels (image already has a transparent background), the
    image is returned unchanged.

    For a **saturated chroma background** (e.g. lime green #00FF00), enclosed
    pockets of the same color *inside* the character silhouette are removed
    too (they are background gaps, not character parts). For a neutral/gray
    background only border-connected regions are removed, so gray parts of
    the character are preserved.

    Run this *before* palette quantization so background colors don't take
    palette slots (then `convert_to_pixel_art` sees only the character).
    """
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba).copy()
    border = _border_pixels(arr)
    opaque_border = border[border[:, 3] >= 128]
    if len(opaque_border) == 0:
        return rgba

    bg = np.median(opaque_border[:, :3], axis=0).astype(np.int32)
    chroma = _is_chroma_bg(bg)
    mask = _background_mask(arr, bg, tolerance, include_enclosed=chroma)
    if _is_bright_chroma_bg(bg):
        fg = (arr[:, :, 3] >= 128) & ~mask
        mask = mask | _chroma_fringe_mask(arr, bg, fg)
    if not mask.any():
        return rgba
    arr[mask, 3] = 0
    return Image.fromarray(arr, "RGBA")


def clean_background(
    image: Image.Image,
    tolerance: int = DEFAULT_BG_TOLERANCE,
    make_transparent: bool = True,
) -> Image.Image:
    """Flatten near-background pixels (removes quantized background noise).

    Unlike a plain color-distance threshold, only near-background pixels
    *connected to the image border* are treated as background — gray pixels
    inside the character (which can match the background color) are never
    erased, so no holes appear. Exception: for a saturated chroma background
    (e.g. lime green), enclosed pockets of the background color are also
    cleared.

    If the border is already mostly transparent (the image already has an
    alpha background), the image is returned unchanged.
    """
    rgba = image.convert("RGBA")
    arr = np.asarray(rgba).copy()
    if _border_is_transparent(arr):
        return rgba

    bg = np.array(estimate_background_color(rgba), dtype=np.int32)
    include_enclosed = _is_chroma_bg(bg)
    bg_mask = _background_mask(arr, bg, tolerance, include_enclosed=include_enclosed)
    if _is_bright_chroma_bg(bg):
        fg = (arr[:, :, 3] >= 128) & ~bg_mask
        bg_mask = bg_mask | _chroma_fringe_mask(arr, bg, fg)
    if not bg_mask.any():
        return rgba

    if make_transparent:
        arr[bg_mask, 3] = 0
    else:
        arr[bg_mask, :3] = bg.astype(np.uint8)
    return Image.fromarray(arr, "RGBA")
