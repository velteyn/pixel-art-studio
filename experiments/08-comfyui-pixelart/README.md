# 08 — ComfyUI Pixel Art Fidelity

## Problem

Post-processing a blurred Gemini "fake pixel art" image can never recover a
true pixel grid (see exp 07 / `prova 3.png`: no periodicity in its spectrum).
The real fix is generation-side: make the generator produce genuinely
grid-aligned, crisp pixel art so details are not lost later.

## Hypotheses tested

| # | Experiment | Hypothesis |
|---|-----------|-----------|
| A | Native-resolution generation (`native`) | Generating directly at low resolution (128/256/512) with the pixel checkpoint gives crisp pixel art with sharp 1-px edges (no blur) |
| B | PixelArtify node (`pixelartify`) | The `comfyui-sprite-tools` PixelArtify node (NEAREST downscale + palette quantize + NEAREST upscale) inside the ComfyUI graph gives cleaner pixel output than post-processing in Python |
| C | Low-res img2img refinement (`img2img`) | Generate 512 (good anatomy), downscale to 128 (BOX), then img2img at 128×128 low denoise (0.35 / 0.5) re-renders it at native pixel resolution without blur |

## Model

- Checkpoint: `aziibpixelmix_v10.safetensors` (SD1.5 pixel-art)
- Prompt: young man tunic/trousers, empty hands, flat lime green bg (same as exp 01/02)
- Seed: 42, steps 30, cfg 7, sampler euler

## Metrics (per result)

- `size` — image dimensions
- `unique_colors` — number of distinct RGB values
- `edge_ratio` — fraction of adjacent-pixel luminance differences > 30 (higher = crisper, less blur)
- `mean_grad` — mean absolute neighbor gradient (sharpness proxy)
- `blur_width_px` — median 50% edge transition width in pixels (lower = crisper; 1-2 px = true pixel art, 10+ px = blurred fake pixels)
- `hard_grid` / `periodicity_max` — from `image_pixelize` grid detector
- `scale2_corr` / `scale4_corr` — reconstruction correlation at 2×/4× downscale from `detect_pixel_scale`

## Running

Requires ComfyUI running on `http://127.0.0.1:8188` with the shared webui
models (`extra_model_paths.yaml` already configured).

```powershell
$env:PYTHONPATH = "G:\Projects\SDiffusion\pixel-art-studio"
.venv\Scripts\python.exe experiments\08-comfyui-pixelart\run.py --exp all
```

Individual experiments: `--exp native|pixelartify|img2img`.

Outputs go to `experiments/08-comfyui-pixelart/results/` with
`metrics.json` summary.

## Findings (seed 42, aziibpixelmix_v10, ComfyUI 0.43 → updated to 3c786618)

| Result | Size | Colors | Edge ratio | Mean grad | Blur width | Hard grid | Periodicity |
|---|---|---|---|---|---|---|---|
| native 128 | 128×128 | 2862 | 0.037 | 8.1 | 1 px | yes | 1.64 |
| native 256 | 256×256 | 10514 | 0.035 | 8.1 | 1 px | yes | 1.49 |
| native 512 | 512×512 | 35637 | 0.020 | 4.6 | 1 px | yes | 2.45 |
| PixelArtify 512 (d=4, c=32, none) | 512×512 | 27 | 0.017 | 4.0 | 1 px | yes | 6.62 |
| Python pixelize 512, scale 4 | 128×128 | 32 | 0.066 | 16.0 | 3 px | yes | 0.78 |
| img2img 128 (strength 0.35) | 128×128 | 6640 | 0.055 | 11.2 | 1 px | yes | 0.99 |

Conclusions:
- **A wins:** native-resolution generation with the pixel-art checkpoint produces
  crisp, grid-aligned pixel art directly (blur width 1 px, hard grid). 256×256 is
  the sweet spot for detail vs. pose; 128×128 loses anatomy, 512×512 is crisp
  with ~4 px chunky blocks but took longer.
- **B confirms:** ComfyUI `PixelArtify` (downscale 4 → 128, 27 colors) is
  functionally the same as our Python `convert_to_pixel_art` (32 colors, 128×128).
  Useful as an in-graph alternative, no quality advantage over the Python pass.
- **C fails:** low-res img2img at strength 0.35/0.5 destroys the character
  (re-sampling at 128 loses structure). Not a viable path.
- Practical implication: generate anchor/poses directly at native pixel
  resolution (e.g. 256) with the pixel checkpoint instead of generating large
  and snapping; use PixelArtify/pixelize only as an optional palette/dither pass.
