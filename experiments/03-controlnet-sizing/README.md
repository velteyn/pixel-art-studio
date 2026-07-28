# 03 — ControlNet Input Sizing

## Hypothesis

When OpenPose and Depth control images have mismatched sizes relative to each other or to the target canvas, SD produces proportion drift — the character's limbs or body scale changes unpredictably between frames. **Uniform sizing** prevents this.

## Variables

| Variable | Values |
|----------|--------|
| OpenPose size | Native (varied), Forced-uniform (same as canvas) |
| Target canvas | 1024x1024 (fixed) |
| Checkpoint | Best from exp 02 |
| Frames | `poses/walk/openpose/` frames 1-4 |

## Protocol

1. **A**: Generate 4 walk frames with native-size OpenPose inputs
2. **B**: Generate 4 walk frames with OpenPose inputs resized to uniform 1024x1024 (centered on gray canvas)
3. Compare frame-to-frame consistency between A and B

## Evaluation

| Criterion | How to Judge |
|-----------|-------------|
| Proportion drift | Do character dimensions change between frames? |
| Limb consistency | Are arm/leg lengths stable across frames? |
| Sizing approach | Which gives more predictable results? |

## Links

- Spec: `animation-pipeline` — per-frame ControlNet unit construction
- Relevant: `controlnet_engine.py` -> `process_reference_image()` approach applied to pose frames
