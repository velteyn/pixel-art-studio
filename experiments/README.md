# Experiments — Pipeline Hypothesis Testing

Isolate and test specific hypotheses about the generation pipeline before committing changes to the main codebase. Each experiment is a standalone script with a documented protocol.

## How to Run

```powershell
# Activate venv first
.venv\Scripts\activate

# Run a single experiment
python experiments/01-resolution-pose-fidelity/run.py

# Run all experiments sequentially
powershell -File experiments/run_all.ps1
```

## Experiment Index

| # | Experiment | Hypothesis | Tests Spec |
|---|------------|------------|------------|
| 01 | Resolution & Pose Fidelity | Higher resolution improves ControlNet pose adherence | `animation-pipeline` — triple-ControlNet |
| 02 | Checkpoint Comparison | Non-pixel checkpoint gives better pose following than pixel-art checkpoint | `animation-pipeline` — prompt/checkpoint config |
| 03 | ControlNet Input Sizing | Uniform ControlNet canvas sizes prevent proportion drift across frames | `animation-pipeline` — ControlNet units |
| 04 | Pixelate-Last Pipeline | Generating hi-res → pixelating at end gives more consistent results | `animation-pipeline` + `pixel-snap` + `mixel-fix` |
| 05 | Batch Palette | One global palette for all frames looks more consistent than per-frame | `mixel-fix` — palette quantization |
| 06 | Realistic + Strong Pose | SD1.5 realistic checkpoint + OpenPose/Depth weights can follow poses | `animation-pipeline` — ControlNet units |
| 07 | Image → Pixel Art | Detect the pixel atom scale of a blurred image and convert to real pixel art | `pixel-snap` + `mixel-fix` |
| 08 | ComfyUI Pixel Art Fidelity | Native low-res generation / PixelArtify node / low-res img2img produce crisper, grid-aligned pixel art | `animation-pipeline` + `pixel-snap` |

## Dependencies

- SD WebUI running at `http://127.0.0.1:7860`
- ControlNet models installed: `control_v11p_sd15_openpose`, `control_v11f1p_sd15_depth`
- Checkpoints: `aziibpixelmix_v10` (pixel), `Juggernaut_X_RunDiffusion` (realistic)
- Active venv with: httpx, Pillow, numpy
