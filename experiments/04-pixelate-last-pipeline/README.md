# 04 — Pixelate-Last Pipeline (End-to-End)

## Hypothesis

Generating the full animation pipeline at high resolution (1024+) with a realistic model, then pixelating everything in one final pass, produces more consistent frame-to-frame results than generating each frame as pixel art from the start.

## Pipeline Comparison

| Step | Current (pixel-first) | Proposed (pixel-last) |
|------|----------------------|----------------------|
| 1 | txt2img → pixel art anchor | txt2img → hi-res anchor (full detail) |
| 2 | Pixel snap anchor | Generate directions (img2img, hi-res) |
| 3 | Generate directions (img2img, already snapped) | Generate poses (triple-ControlNet, hi-res) |
| 4 | Generate poses (triple-ControlNet, pixel grid fights pose) | Pixelate EVERYTHING (one pass, uniform palette) |
| 5 | Recover → snap per-frame → align | Recover → align → pixel snap batch |

## Variables

| Variable | Values |
|----------|--------|
| Pipeline mode | `pixel-first` (current), `pixel-last` (proposed) |
| Checkpoint | `Juggernaut_X_RunDiffusion` for pixel-last, `aziibpixelmix_v10` for pixel-first |
| Action | `walk` (8 frames, fixed) |
| Resolution | 1024 (fixed) |

## Protocol

1. **Pixel-first**: Run the exact current pipeline on a character description → 8 walk frames
2. **Pixel-last**: Same description → hi-res anchor (no pixel constraint) → directions → walk poses at 1024 → **then** pixel snap + quantize everything
3. Compare: pose adherence, frame-to-frame consistency, final pixel art quality

## Evaluation

| Criterion | How to Judge |
|-----------|-------------|
| Pose adherence | Which pipeline follows OpenPose skeletons more closely? |
| Frame consistency | Do frames look like the same character doing different poses? |
| Pixel quality | After pixelation, does pixel-last still look like pixel art? |
| Mixels | Which pipeline produces fewer mixels after final snap? |

## Links

- Spec: `animation-pipeline` — entire pose generation
- Spec: `pixel-snap` + `mixel-fix` — final pixelation pass
- Spec: `direction-generation` — directional variants
