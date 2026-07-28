# 05 — Batch Palette Quantization

## Hypothesis

Quantizing all frames of an animation **together as one combined sheet** produces a more consistent color palette across frames than quantizing each frame individually. Individual quantization can produce slightly different color mappings per frame, causing visible palette shifts during animation.

## Variables

| Variable | Values |
|----------|--------|
| Quantization mode | `per-frame`, `batch` |
| Frames | 8 walk frames from exp 04 (fixed) |
| Color count | 32 (fixed) |
| Dither | Off (fixed) |

## Protocol

1. Take the 8 aligned walk frames (pre-quantization) from a single pipeline run
2. **Per-frame**: Quantize each frame to 32 colors independently
3. **Batch**: Concatenate all 8 frames into a single wide image, quantize to 32 colors, then split back
4. Compare: do colors shift between frames in either mode?

## Evaluation

| Criterion | How to Judge |
|-----------|-------------|
| Color drift | Do identical colors in different frames have different index mappings? |
| Visual difference | In an animation loop, do colors flicker in per-frame mode? |
| Quality | Does batch mode lose detail compared to per-frame? |

## Links

- Spec: `mixel-fix` — `quantize_palette()` function
- Spec: `spritesheet-export` — final sprite sheet with manifest
