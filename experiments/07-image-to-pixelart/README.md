# 07 — Image → Real Pixel Art

## Problem

Given an arbitrary image (e.g. an AI-generated "pixel-ish" sheet that is
actually blurred, 1493x640, no true pixel grid), detect the most probable
pixel cell ("atom square") size and convert the image into real pixel art.

## Findings from `prova 3.png`

- Image is 1493x640, 5 frames of Ryu on a tiger.
- No periodic grid exists: gradient-grid folding scores are all ~0.002
  (a real nearest-neighbor-upscaled sprite sheet would show a clear peak).
- Edge transition width (10-90%) is ~13–17 px — the artwork was generated
  as soft/blurred pseudo pixel art; there is no exact hidden atom.
- Therefore atom detection is an *estimate*: sweep candidate scales,
  downscale (BOX) → quantize palette → upscale (NEAREST), measure
  luminance correlation with the original, pick the largest scale whose
  correlation stays above 0.85.
- Scale sweep results for `prova 3.png`:

  | scale | native size | corr   | rmse  |
  |-------|-------------|--------|-------|
  | 2     | 746x320     | 0.9375 | 12.57 |
  | 3     | 497x213     | 0.8930 | 15.77 |
  | 4     | 373x160     | 0.8540 | 18.05 |
  | 5     | 298x128     | 0.8123 | 20.18 |
  | 6     | 248x106     | 0.7882 | 21.19 |
  | 8     | 186x80      | 0.7354 | 23.33 |

  Chosen: **scale 4** (largest scale with corr >= 0.85 → 373x160 native).
  Visually scale 4–5 both look like proper chunky pixel art; 6+ loses
  the tiger stripes and Ryu's face.

## Pipeline

1. `detect_scale(image)` — correlation sweep over candidate scales.
2. `convert_to_pixel_art(image, scale, colors=32)` — BOX downsample to
   the grid, palette quantization (MEDIANCUT, no dither), native pixels.
3. Save `<name>-s{scale}-native.png` and a NEAREST x4 preview.

## Usage

```bash
python experiments/07-image-to-pixelart/run.py "C:\Users\Edoardo\Downloads\prova 3.png"
python experiments/07-image-to-pixelart/run.py <image> --scale 5 --colors 24
```

## Production implementation

This experiment graduated into the main program:
- Pipeline: `src/pixel_studio/pipeline/image_pixelize.py`
  (`grid_periodicity_scores`, `has_hard_grid`, `detect_pixel_scale`,
  `convert_to_pixel_art`, `pixelize_image`, `clean_background`)
- GUI: **Tools → Pixelize AI Image...** (`src/pixel_studio/gui/pixelize_dialog.py`)
