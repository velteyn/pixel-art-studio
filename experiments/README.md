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

## Dependencies

- SD WebUI running at `http://127.0.0.1:7860`
- ControlNet models installed: `control_v11p_sd15_openpose`, `control_v11f1p_sd15_depth`
- Checkpoints: `aziibpixelmix_v10` (pixel), `Juggernaut_X_RunDiffusion` (realistic)
- Active venv with: httpx, Pillow, numpy
