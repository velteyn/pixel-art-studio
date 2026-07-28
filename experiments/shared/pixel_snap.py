"""Pixel snap functions for experiment scripts.

Self-contained copy so experiments don't depend on main pipeline code.
"""

from __future__ import annotations

from PIL import Image


def quantize_palette(image: Image.Image, num_colors: int = 32, dither: bool = False) -> Image.Image:
    img = image.convert("RGBA")
    rgb = img.convert("RGB")
    method = Image.Dither.FLOYDSTEINBERG if dither else Image.Dither.NONE
    quantized = rgb.quantize(colors=num_colors, method=Image.Quantize.MEDIANCUT, dither=method)
    result = quantized.convert("RGBA")
    result.putalpha(img.split()[3])
    return result


def pixel_snap_simple(image: Image.Image, grid_size: int = 8) -> Image.Image:
    img = image.convert("RGBA")
    w, h = img.size
    small_w = max(1, w // grid_size)
    small_h = max(1, h // grid_size)
    small = img.resize((small_w, small_h), Image.NEAREST)
    return small.resize((w, h), Image.NEAREST)


def apply_mixel_fix(
    image: Image.Image,
    num_colors: int = 32,
    dither: bool = False,
    pixel_snap: bool = True,
    grid_size: int = 8,
) -> Image.Image:
    result = quantize_palette(image, num_colors=num_colors, dither=dither)
    if pixel_snap:
        result = pixel_snap_simple(result, grid_size=grid_size)
    return result


def pixel_snap_image(image: Image.Image, k_colors: int = 32, target_size: tuple[int, int] = (1024, 1024)) -> Image.Image:
    import numpy as np
    from scipy.cluster.vq import kmeans, vq

    img = image.convert("RGBA")
    arr = np.array(img)
    pixels = arr[:, :, :3].reshape(-1, 3).astype(np.float32)

    if len(pixels) < k_colors:
        k = max(1, len(pixels))
    else:
        k = k_colors

    centroids, _ = kmeans(pixels, k, iter=20)
    labels, _ = vq(pixels, centroids)
    quantized = centroids[labels].astype(np.uint8).reshape(arr.shape[0], arr.shape[1], 3)

    gray = np.mean(quantized, axis=2)
    grad_x = np.abs(np.diff(gray, axis=1))
    grad_y = np.abs(np.diff(gray, axis=0))

    def estimate_pitch(grad: np.ndarray) -> int:
        peaks = []
        for i in range(grad.shape[0]):
            if i > 0 and i < grad.shape[0] - 1:
                if grad[i] > grad[i - 1] and grad[i] > grad[i + 1] and grad[i] > 20:
                    peaks.append(i)
        if len(peaks) < 2:
            return max(1, grad.shape[0] // 32)
        spacings = np.diff(peaks)
        return int(np.median(spacings)) if len(spacings) > 0 else max(1, grad.shape[0] // 32)

    pitch_x = estimate_pitch(np.mean(grad_x, axis=0))
    pitch_y = estimate_pitch(np.mean(grad_y, axis=1))

    h, w = arr.shape[:2]
    cols = max(1, w // pitch_x)
    rows = max(1, h // pitch_y)

    out = Image.new("RGBA", target_size, (0, 0, 0, 0))
    out_arr = np.array(out)
    for row in range(rows):
        for col in range(cols):
            y0 = row * pitch_y
            y1 = min(y0 + pitch_y, h)
            x0 = col * pitch_x
            x1 = min(x0 + pitch_x, w)
            cell = quantized[y0:y1, x0:x1]
            if cell.size == 0:
                continue
            majority = np.median(np.median(cell, axis=0), axis=0).astype(np.uint8)
            alpha_cell = arr[y0:y1, x0:x1, 3]
            alpha_majority = 255 if np.mean(alpha_cell) > 127 else 0

            ty = row * target_size[1] // rows
            tx = col * target_size[0] // cols
            if ty < target_size[1] and tx < target_size[0]:
                out_arr[ty, tx] = (*majority, alpha_majority)

    return Image.fromarray(out_arr)
