# 02 — Checkpoint Comparison

## Hypothesis

A non-pixel checkpoint (e.g., `Juggernaut_X_RunDiffusion`) follows ControlNet poses more accurately than a pixel-art checkpoint (`aziibpixelmix_v10`) because it has richer texture information for the ControlNet to latch onto. The pixel checkpoint's baked-in pixel grid competes with the pose signal.

## Variables

| Variable | Values |
|----------|--------|
| Checkpoint | `aziibpixelmix_v10`, `Juggernaut_X_RunDiffusion` |
| Resolution | 1024 (fixed, based on exp 01) |
| Prompt | Same character description (fixed) |
| OpenPose | Same frame 1 (fixed) |
| Seed | Fixed per checkpoint |

## Protocol

1. Switch to `aziibpixelmix_v10`, generate with OpenPose ControlNet
2. Switch to `Juggernaut_X_RunDiffusion`, generate with same OpenPose + same prompt
3. Compare: which one follows the skeleton more precisely?

## Evaluation

| Criterion | How to Judge |
|-----------|-------------|
| Pose accuracy | Does the skeleton match? Are limbs in the right position? |
| Identity | Does the character look like the same person in both styles? |
| Pixel-art convertibility | If using the non-pixel result, can we pixelate it convincingly? |

## Links

- Spec: `animation-pipeline` — checkpoint configuration
- Spec: `mixel-fix` — pixelating non-pixel results back to pixel art
