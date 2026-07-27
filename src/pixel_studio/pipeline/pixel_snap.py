from __future__ import annotations

import io
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

SNAPPER_BIN = shutil.which("spritefusion-pixel-snapper")


def pixel_snap(
    input_path: str | Path,
    output_dir: str | Path,
    k_colors: int = 32,
    target_size: tuple[int, int] = (1024, 1024),
) -> dict[str, Image.Image]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stem = input_path.stem

    if SNAPPER_BIN:
        snapped = _snap_via_cli(input_path, output_dir, k_colors)
    else:
        snapped = _snap_pure_python(input_path, k_colors)

    native_path = output_dir / f"{stem}-native.png"
    snapped.save(native_path)

    upsampled = snapped.resize(target_size, Image.NEAREST)
    upsampled_path = output_dir / f"{stem}-snapped.png"
    upsampled.save(upsampled_path)

    chroma = _apply_chroma(upsampled)
    chroma_path = output_dir / f"{stem}-snapped-chroma.png"
    chroma.save(chroma_path)

    return {
        "native": snapped,
        "snapped": upsampled,
        "chroma": chroma,
    }


def pixel_snap_image(
    image: Image.Image,
    k_colors: int = 32,
    target_size: tuple[int, int] = (1024, 1024),
) -> Image.Image:
    if SNAPPER_BIN:
        return _snap_image_via_cli(image, k_colors, target_size)
    return _snap_image_pure_python(image, k_colors, target_size)


def _snap_via_cli(input_path: Path, output_dir: Path, k_colors: int) -> Image.Image:
    out_file = output_dir / f"{input_path.stem}-cli-native.png"
    cmd = [SNAPPER_BIN, str(input_path), str(out_file), str(k_colors)]
    subprocess.run(cmd, check=True, capture_output=True)
    return Image.open(out_file).convert("RGBA")


def _snap_image_via_cli(
    image: Image.Image, k_colors: int, target_size: tuple[int, int]
) -> Image.Image:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    buf.seek(0)

    tmp_in = Path("_tmp_snap_in.png")
    tmp_out = Path("_tmp_snap_out.png")
    tmp_in.write_bytes(buf.read())

    cmd = [SNAPPER_BIN, str(tmp_in), str(tmp_out), str(k_colors)]
    subprocess.run(cmd, check=True, capture_output=True)

    snapped = Image.open(tmp_out).convert("RGBA")
    tmp_in.unlink(missing_ok=True)
    tmp_out.unlink(missing_ok=True)

    return snapped.resize(target_size, Image.NEAREST)


def _snap_pure_python(input_path: Path, k_colors: int) -> Image.Image:
    image = Image.open(input_path).convert("RGBA")
    return _snap_image_pure_python(image, k_colors, target_size=None)


def _snap_image_pure_python(
    image: Image.Image, k_colors: int, target_size: tuple[int, int] | None = None
) -> Image.Image:
    arr = np.array(image.convert("RGB"))
    h, w, _ = arr.shape

    quantized = _kmeans_quantize(arr, k_colors)

    grad_x = _edge_gradient_1d(quantized, axis=1)
    grad_y = _edge_gradient_1d(quantized, axis=0)

    pitch_x = _estimate_pitch(grad_x)
    pitch_y = _estimate_pitch(grad_y)

    pitch_x = max(pitch_x, 1)
    pitch_y = max(pitch_y, 1)

    out_w = w // pitch_x
    out_h = h // pitch_y
    out_w = max(out_w, 1)
    out_h = max(out_h, 1)

    result = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    for oy in range(out_h):
        for ox in range(out_w):
            sy = oy * pitch_y
            sx = ox * pitch_x
            ey = min(sy + pitch_y, h)
            ex = min(sx + pitch_x, w)
            cell = quantized[sy:ey, sx:ex]
            pixels = cell.reshape(-1, 3)

            colors, counts = np.unique(pixels, axis=0, return_counts=True)
            majority = colors[np.argmax(counts)]
            result[oy, ox] = majority

    snapped = Image.fromarray(result, "RGB").convert("RGBA")

    if target_size:
        snapped = snapped.resize(target_size, Image.NEAREST)

    return snapped


def _kmeans_quantize(arr: np.ndarray, k: int) -> np.ndarray:
    h, w, c = arr.shape
    flat = arr.reshape(-1, 3).astype(np.float32)

    n_samples = min(len(flat), 10000)
    indices = np.random.choice(len(flat), n_samples, replace=False)
    samples = flat[indices]

    rng = np.random.RandomState(42)
    centroids = samples[rng.choice(n_samples, min(k, n_samples), replace=False)].copy()

    for _ in range(10):
        labels = _assign_labels(flat, centroids)

        new_centroids = np.zeros_like(centroids)
        for i in range(len(centroids)):
            mask = labels == i
            if mask.any():
                new_centroids[i] = flat[mask].mean(axis=0)
            else:
                new_centroids[i] = centroids[i]
        centroids = new_centroids

    labels = _assign_labels(flat, centroids)
    result = centroids[labels].astype(np.uint8)
    return result.reshape(h, w, 3)


def _assign_labels(flat: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    dists = np.zeros((len(flat), len(centroids)), dtype=np.float32)
    for i, c in enumerate(centroids):
        diff = flat - c
        dists[:, i] = np.sqrt(np.sum(diff * diff, axis=1))
    return dists.argmin(axis=1)


def _edge_gradient_1d(arr: np.ndarray, axis: int) -> np.ndarray:
    gray = np.mean(arr.astype(np.float32), axis=2)
    grad = np.abs(np.diff(gray, axis=axis))
    if axis == 0:
        return grad.mean(axis=1)
    return grad.mean(axis=0)


def _estimate_pitch(grad: np.ndarray) -> int:
    threshold = np.mean(grad) + np.std(grad)
    peaks = np.where(grad > threshold)[0]
    if len(peaks) < 2:
        return max(1, len(grad) // 32)

    diffs = np.diff(peaks)
    if len(diffs) == 0:
        return max(1, len(grad) // 32)

    pitch = int(np.median(diffs))
    return max(1, pitch)


def _apply_chroma(image: Image.Image, color: tuple[int, int, int] = (0, 255, 0)) -> Image.Image:
    arr = np.array(image)
    alpha = arr[:, :, 3]
    mask = alpha < 128
    arr[mask, 0] = color[0]
    arr[mask, 1] = color[1]
    arr[mask, 2] = color[2]
    arr[mask, 3] = 255
    return Image.fromarray(arr)
