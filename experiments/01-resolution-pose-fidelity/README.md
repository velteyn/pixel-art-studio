# 01 — Resolution & Pose Fidelity

## Hypothesis

Higher generation resolution improves ControlNet's ability to follow OpenPose skeletons. At low resolutions (512x512), the spatial signal from ControlNet is compressed and loses detail, causing SD to deviate from the posed skeleton.

## Variables

| Variable | Values |
|----------|--------|
| Resolution | 512, 768, 1024, 1280 |
| Checkpoint | `aziibpixelmix_v10` (fixed) |
| Prompt | Same character description (fixed) |
| OpenPose | Same frame 1 of `poses/walk/openpose/` (fixed) |
| Seed | Fixed per resolution (same seed across all 4) |

## Protocol

1. Switch to `aziibpixelmix_v10` checkpoint
2. For each resolution (512, 768, 1024, 1280):
   - Generate a txt2img with the OpenPose ControlNet unit + prompt
   - Save result as `results/{resolution}.png`
3. Visually compare pose adherence: does the skeleton match the OpenPose guide?

## Evaluation

| Criterion | How to Judge |
|-----------|-------------|
| Skeleton match | Overlay OpenPose on result in GIMP — do joints align? |
| Detail loss | Below what resolution do limbs blur/fuse? |
| Consistency | Do repeated runs give similar pose quality? |

## Links

- Spec: `animation-pipeline` — triple-ControlNet per-frame generation
- Files: `results/` directory for output images
