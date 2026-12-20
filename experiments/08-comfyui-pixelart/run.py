"""08 — ComfyUI Pixel Art Fidelity experiments.

Tests whether ComfyUI + pixel-art checkpoint can generate truly crisp,
grid-aligned pixel art (see README.md for hypotheses A/B/C).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from experiments.shared.comfy_client import ComfyClient, build_img2img_workflow, build_txt2img_workflow
from pixel_studio.pipeline.image_pixelize import (
    convert_to_pixel_art,
    detect_pixel_scale,
    grid_periodicity_scores,
    has_hard_grid,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).parent / "results"
CHECKPOINT = "aziibpixelmix_v10.safetensors"
PROMPT = (
    "1person, solo, a young man in a simple tunic and trousers, "
    "empty hands, no weapon, "
    "facing forward, standing on solid flat lime green background, "
    "plain empty background, no scenery, no effects, "
    "polished 16-bit JRPG pixel art, crisp chunky pixels, dark outline clusters"
)
NEGATIVE = (
    "photorealistic, 3d render, smooth gradients, soft edges, anti-aliasing, "
    "detailed texture, complex background, shadow, multiple characters, "
    "electricity, lightning, magic, glow, energy, sparkles, aura, "
    "weapon, sword, shield, dagger, spear, axe, bow, gun, item, object in hands, holding"
)
SEED = 42


def edge_transition_width(gray: np.ndarray) -> float:
    """Median 50%-crossing width of strong edges in pixels (1-2 = crisp)."""
    h, w = gray.shape
    widths = []
    for y in range(4, h - 4, 2):
        row = gray[y]
        for x in range(6, w - 6):
            if abs(row[x + 1] - row[x]) < 15:
                continue
            seg = row[x - 6 : x + 7]
            lo, hi = float(seg.min()), float(seg.max())
            if hi - lo < 60:
                continue
            mid = (hi + lo) / 2.0
            left = x - 6
            right = left + len(seg) - 1
            cross = np.where((seg[:-1] - mid) * (seg[1:] - mid) <= 0)[0]
            if len(cross) >= 2:
                widths.append(int(cross[-1] - cross[0]) or 1)
            elif len(cross) == 1:
                widths.append(1)
    if not widths:
        return 0.0
    return float(np.median(widths))


def analyze(img: Image.Image) -> dict:
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    gray = arr.mean(axis=2)

    n = rgb.width * rgb.height
    unique = len(np.unique(np.asarray(rgb).reshape(-1, 3), axis=0))
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_ratio = float(((gx > 30).sum() + (gy > 30).sum()) / max(1, 2 * n))

    per = grid_periodicity_scores(rgb)
    try:
        _s, rows = detect_pixel_scale(rgb, colors=32, min_scale=2, max_scale=8)
        corrs = {r["scale"]: round(r["correlation"], 3) for r in rows}
    except Exception:
        corrs = {}

    return {
        "size": list(rgb.size),
        "unique_colors": unique,
        "edge_ratio": round(edge_ratio, 4),
        "mean_grad": round(float(gx.mean() + gy.mean()), 2),
        "blur_width_px": round(edge_transition_width(gray), 2),
        "hard_grid": bool(has_hard_grid(rgb)),
        "periodicity_max": round(max(per.values()), 4) if per else 0.0,
        "scale2_corr": corrs.get(2),
        "scale4_corr": corrs.get(4),
    }


def save_result(img: Image.Image, name: str, upscale_to: int = 512) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img.save(OUT_DIR / f"{name}.png")
    if max(img.size) < upscale_to:
        factor = max(1, upscale_to // max(img.size))
        prev = img.resize((img.width * factor, img.height * factor), Image.NEAREST)
        prev.save(OUT_DIR / f"{name}_preview.png")


async def exp_native(client: ComfyClient, metrics: dict) -> None:
    logger.info("=== A: native resolution txt2img ===")
    for size in (128, 256, 512):
        logger.info("Generating %dx%d ...", size, size)
        wf = build_txt2img_workflow(
            PROMPT, NEGATIVE, CHECKPOINT, width=size, height=size,
            steps=30, cfg_scale=7.0, seed=SEED, save_prefix=f"native_{size}",
        )
        imgs = await client.run_workflow(wf)
        if not imgs:
            logger.warning("no image for %d", size)
            continue
        img = imgs[0]
        save_result(img, f"native_{size}")
        metrics[f"native_{size}"] = analyze(img)
        logger.info("  metrics: %s", metrics[f"native_{size}"])


async def exp_pixelartify(client: ComfyClient, metrics: dict) -> None:
    logger.info("=== B: PixelArtify node ===")
    for dither in ("none", "floyd-steinberg"):
        name = f"pixelartify_512_{dither.replace('-', '_')}"
        logger.info("Generating %s ...", name)
        wf = build_txt2img_workflow(
            PROMPT, NEGATIVE, CHECKPOINT, width=512, height=512,
            steps=30, cfg_scale=7.0, seed=SEED,
            pixelartify={"downscale": 4, "colors": 32, "dither": dither},
            save_prefix=name,
        )
        imgs = await client.run_workflow(wf)
        if not imgs:
            continue
        img = imgs[0]
        save_result(img, name)
        metrics[name] = analyze(img)
        logger.info("  metrics: %s", metrics[name])

    # Compare: generate the same 512 image WITHOUT PixelArtify, then our python pixelize
    logger.info("Generating raw 512 for python pixelize comparison ...")
    wf = build_txt2img_workflow(
        PROMPT, NEGATIVE, CHECKPOINT, width=512, height=512,
        steps=30, cfg_scale=7.0, seed=SEED, save_prefix="raw_512",
    )
    imgs = await client.run_workflow(wf)
    if imgs:
        raw = imgs[0]
        save_result(raw, "raw_512")
        metrics["raw_512"] = analyze(raw)
        for scale in (2, 4):
            out = convert_to_pixel_art(raw, scale, colors=32, dither=True)
            name = f"python_pixelize_512_s{scale}"
            save_result(out, name)
            metrics[name] = analyze(out)


async def exp_img2img(client: ComfyClient, metrics: dict) -> None:
    logger.info("=== C: low-res img2img refinement ===")
    wf = build_txt2img_workflow(
        PROMPT, NEGATIVE, CHECKPOINT, width=512, height=512,
        steps=30, cfg_scale=7.0, seed=SEED, save_prefix="base_512_for_img2img",
    )
    imgs = await client.run_workflow(wf)
    if not imgs:
        return
    base = imgs[0]
    save_result(base, "base_512_img2img")
    metrics["base_512_img2img"] = analyze(base)

    init_small = base.resize((128, 128), Image.BOX)
    save_result(init_small, "img2img_init_128")
    uploaded = await client.upload_image(init_small, name="exp08_init_128.png")

    for strength in (0.35, 0.5):
        name = f"img2img_128_strength_{str(strength).replace('.', '')}"
        logger.info("img2img %s ...", name)
        wf2 = build_img2img_workflow(
            PROMPT, uploaded, NEGATIVE, CHECKPOINT,
            steps=30, cfg_scale=7.0, seed=SEED, strength=strength,
            save_prefix=name,
        )
        out = await client.run_workflow(wf2)
        if not out:
            continue
        img = out[0]
        save_result(img, name)
        metrics[name] = analyze(img)
        logger.info("  metrics: %s", metrics[name])


async def main_async(exp: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics: dict = {}
    metrics_path = OUT_DIR / "metrics.json"
    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    async with ComfyClient() as client:
        if not await client.is_ready():
            logger.error("ComfyUI is not reachable at %s", client._base_url)
            return
        ckpts = await client.list_models("checkpoints")
        logger.info("ComfyUI checkpoints: %s", ckpts)
        if exp in ("native", "all"):
            await exp_native(client, metrics)
        if exp in ("pixelartify", "all"):
            await exp_pixelartify(client, metrics)
        if exp in ("img2img", "all"):
            await exp_img2img(client, metrics)

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("metrics saved to %s", metrics_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="all", choices=["all", "native", "pixelartify", "img2img"])
    args = parser.parse_args()
    asyncio.run(main_async(args.exp))
