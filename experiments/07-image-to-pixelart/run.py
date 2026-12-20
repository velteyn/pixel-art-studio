"""07 — Image → Real Pixel Art (scale detection + conversion)

Given an arbitrary (possibly blurred / AI-generated) image, detect the
most plausible pixel "atom" size, then convert the image to real pixel
art by downsampling to that grid, quantizing the palette, and
(optionally) nearest-neighbor upscaling for preview.

Run:
    python experiments/07-image-to-pixelart/run.py <image> [--scale N] [--colors 32]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_IMAGE = Path(r"C:\Users\Edoardo\Downloads\prova 3.png")
OUT_DIR = Path(__file__).parent / "results"

MIN_SCALE = 2
MAX_SCALE = 16
PALETTE_COLORS = 32
# Reconstruction correlation threshold used to pick the largest (chunkiest)
# scale that still preserves the source artwork.
CORRELATION_THRESHOLD = 0.85


def _lum(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.float32)


def _quantize(small: Image.Image, colors: int) -> Image.Image:
    return small.quantize(
        colors=colors,
        method=Image.Quantize.MEDIANCUT,
        dither=Image.Dither.NONE,
    ).convert("RGB")


def _grid_periodicity_score(image: Image.Image, max_scale: int = 16) -> dict[int, float]:
    """Look for a hard pixel grid (nearest-neighbor upscaled pixel art).

    For true pixel art, edge energy concentrates on periodic lines spaced by
    the atom size. Returns a "var ratio" score per candidate scale; values
    near 0 mean no periodic grid was found (typical for AI-generated /
    blurred pseudo pixel art).
    """
    gray = _lum(image)
    ex = np.abs(np.diff(gray, axis=1)).sum(axis=0).astype(np.float64)
    ex = ex / (ex.max() + 1e-9)
    scores: dict[int, float] = {}
    for s in range(2, max_scale + 1):
        folded = np.zeros(s)
        idx = np.arange(len(ex)) % s
        np.add.at(folded, idx, ex)
        scores[s] = float(folded.var() / (folded.mean() ** 2 + 1e-12))
    return scores


def detect_scale(
    image: Image.Image,
    colors: int = PALETTE_COLORS,
    min_scale: int = MIN_SCALE,
    max_scale: int = MAX_SCALE,
    threshold: float = CORRELATION_THRESHOLD,
) -> tuple[int, list[dict]]:
    """Estimate the best pixel atom size via a reconstruction-quality sweep.

    For each candidate scale s: downscale (BOX) -> quantize palette ->
    upscale (NEAREST) and measure luminance correlation with the original.
    We then pick the *largest* scale (chunkiest pixels) whose correlation
    stays above ``threshold``.
    """
    img = image.convert("RGB")
    w, h = img.size
    gray_o = _lum(img).ravel()

    rows: list[dict] = []
    for s in range(min_scale, max_scale + 1):
        dw, dh = w // s, h // s
        if dw < 16 or dh < 16:
            continue
        small = img.resize((dw, dh), Image.BOX)
        q = _quantize(small, colors)
        up = q.resize((w, h), Image.NEAREST)
        g = _lum(up).ravel()
        corr = float(np.corrcoef(gray_o, g)[0, 1])
        rmse = float(np.sqrt(((np.asarray(up, dtype=np.float32) - np.asarray(img, dtype=np.float32)) ** 2).mean()))
        rows.append({"scale": s, "size": (dw, dh), "corr": corr, "rmse": rmse})

    if not rows:
        return min_scale, rows

    candidates = [r for r in rows if r["corr"] >= threshold]
    if candidates:
        best = max(candidates, key=lambda r: r["scale"])
    else:
        best = max(rows, key=lambda r: r["corr"])
    return int(best["scale"]), rows


def convert_to_pixel_art(image: Image.Image, scale: int, colors: int = PALETTE_COLORS) -> Image.Image:
    """Downsample to the atom grid (BOX), quantize palette, return native pixels."""
    img = image.convert("RGB")
    w, h = img.size
    dw, dh = max(1, w // scale), max(1, h // scale)
    small = img.resize((dw, dh), Image.BOX)
    return _quantize(small, colors)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert an image to real pixel art.")
    parser.add_argument("image", nargs="?", default=str(DEFAULT_IMAGE), help="input image path")
    parser.add_argument("--scale", type=int, default=None, help="override detected atom scale")
    parser.add_argument("--colors", type=int, default=PALETTE_COLORS, help="palette size")
    parser.add_argument("--preview", type=int, default=4, help="preview upscale factor (nearest)")
    args = parser.parse_args()

    src = Path(args.image)
    img = Image.open(src).convert("RGB")
    logger.info("Loaded %s (%dx%d)", src, img.width, img.height)

    periodicity = _grid_periodicity_score(img)
    best_period = max(periodicity, key=periodicity.get)
    logger.info(
        "Grid periodicity: best candidate scale=%d score=%.4f (<0.05 => no hard grid, image is blurred/pseudo pixel art)",
        best_period, periodicity[best_period],
    )

    if args.scale is not None:
        scale = args.scale
        logger.info("Using manual scale=%d", scale)
    else:
        scale, rows = detect_scale(img, colors=args.colors)
        logger.info("Scale sweep (scale | size | corr | rmse):")
        for r in rows:
            mark = " <== chosen" if r["scale"] == scale else ""
            logger.info("  %2d | %4dx%-4d | %.4f | %6.2f%s", r["scale"], r["size"][0], r["size"][1], r["corr"], r["rmse"], mark)
        logger.info("Detected best atom scale: %d", scale)

    native = convert_to_pixel_art(img, scale, colors=args.colors)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = src.stem.replace(" ", "_")
    native_path = OUT_DIR / f"{stem}-s{scale}-native.png"
    native.save(native_path)
    preview_path = OUT_DIR / f"{stem}-s{scale}-preview.png"
    native.resize((native.width * args.preview, native.height * args.preview), Image.NEAREST).save(preview_path)

    logger.info("Saved native pixel art: %s (%dx%d)", native_path, native.width, native.height)
    logger.info("Saved preview (x%d): %s", args.preview, preview_path)


if __name__ == "__main__":
    main()
