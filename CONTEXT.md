# CONTEXT.md — Pixel Art Studio Project

## Project Goal

Create a GUI-based Python application that generates pixel art game characters and animates them with standard poses (run, walk, die, shoot, get hit, slash, jump) using AI, with all processing running locally via Stable Diffusion WebUI or ComfyUI REST APIs.

---

## Research Phase

### Video Transcripts Analyzed

Two video transcripts were found in `G:\Projects\SDiffusion\video-transcripts`:

1. **"30 How to use comfyUI to make pixel art assets for my game"** — Describes using ComfyUI to batch-generate pixel art sprites for games. Animation frames were still hand-drawn in Aseprite. AI was used for static asset generation.

2. **"Genera, rielabora e anima personaggi 3D in pochi secondi"** (Italian) — Describes a ComfyUI workflow using Trellis2 (image→3D mesh), UniRig (auto-rigging), and HY-Motion (text→animation) to generate, rig, and animate 3D characters from a single image with text prompts like "a person performing a back handspring".

3. **`PixelArtistry_Rig_AnimWorkflow.json`** — The actual ComfyUI workflow JSON for the 3D pipeline (Trellis2 + UniRig + HY-Motion).

### Key Discovery: Two Approaches

| Approach | Input | Output | Animation Method |
|----------|-------|--------|------------------|
| **3D Hybrid** | Single image | Animated 3D FBX → rendered 2D frames → pixel art | HY-Motion text prompts |
| **2D AI + Pixel Snapper** | Text prompts | AI-generated sprites → pixel-snapped → sprite sheets | AI image generation per pose |

### Third Discovery: ai-pixel-snapped-game-sprites-main

Found in `G:\Projects\SDiffusion\ai-pixel-snapped-game-sprites-main/` — a complete open-source project describing an 8-step pipeline:

1. Generate south anchor (1024×1024, chroma green, restrictive prompt)
2. Pixel snap (recover native grid, fix mixels)
3. Generate directional anchors (NSEW from snapped south)
4. Generate action pose boards (idle, attack, hurt, jump, death)
5. Frame recovery (chroma-key extraction, NOT grid cropping)
6. Per-frame pixel snap
7. Frame alignment (foot-baseline anchoring)
8. Runtime normalization (1280×512 sheet, 5×2 cells of 256×256)

**Three problems this fixes:**
- **Mixels** — AI generates fake pixels (thick/blurry), not real pixel art
- **Frame bleeding** — naive grid crops chop sprite parts that crossed cell boundaries
- **Frame drift** — character bobs/slides in-game because feet aren't anchored

---

## Existing Tools in G:\Projects\SDiffusion

| Tool | Purpose | Status |
|------|---------|--------|
| `ComfyUI/` | ComfyUI with `extra_model_paths.yaml` pointing to webui models | Configured |
| `ComfyUI_windows_portable_nvidia/` | Portable ComfyUI (no model sharing configured) | Not linked |
| `ComfyDesktop/` | ComfyUI Desktop app | Installed |
| `stable-diffusion-webui/` | A1111 WebUI with models | Active |
| `ai-pixel-snapped-game-sprites-main/` | Reference project + prompts | Reference only |
| `video-transcripts/` | Video transcript research | Reference only |

### Models Available (shared from webui)

- **Checkpoints:** `aziibpixelmix_v10.safetensors` (pixel art SD1.5), `Juggernaut_X_RunDiffusion.safetensors`, others
- **LoRAs:** `pixel-art-xl-v1.1.safetensors`, `add-detail-xl.safetensors`, others
- **ControlNet:** `control_v11p_sd15_openpose.pth`, `control_v11f1p_sd15_depth.pth`, canny, lineart
- **VAE:** available via webui
- **Upscalers:** ESRGAN, RealESRGAN, SwinIR

### Model Sharing (ComfyUI → WebUI)

`ComfyUI/extra_model_paths.yaml` already configured:
```yaml
a1111:
     base_path: G:\Projects\SDiffusion\stable-diffusion-webui/
     checkpoints: models/Stable-diffusion
     vae: models/VAE
     loras: models/Lora
     controlnet: models/ControlNet
     embeddings: embeddings
```

### HY-Motion Models (3D pipeline, separate download required)

- `HY-Motion-1.0/latest.ckpt` or `HY-Motion-1.0-Lite/latest.ckpt` → `ComfyUI/models/hymotion/`
- `clip-vit-large-patch14.safetensors` → `ComfyUI/models/text_encoders/`
- `Qwen3-8B-Q8_0.gguf` → `ComfyUI/models/text_encoders/`
- These are unique to the 3D animation workflow and cannot be shared from webui.

---

## APIs Available

### SD WebUI REST API (primary backend)

| Endpoint | Purpose |
|----------|---------|
| `GET /sdapi/v1/sd-models` | List checkpoints |
| `GET /sdapi/v1/sd-vae` | List VAEs |
| `GET /sdapi/v1/loras` | List LoRAs |
| `POST /sdapi/v1/options` | Switch checkpoint/VAE |
| `POST /sdapi/v1/txt2img` | Text-to-image generation |
| `POST /sdapi/v1/img2img` | Image-to-image generation |
| `GET /controlnet/model_list` | List ControlNet models |
| `GET /controlnet/module_list` | List ControlNet preprocessors |

**LoRA loading:** Via prompt syntax `<lora:name:weight>` — no separate API call needed.

### ComfyUI REST API (alternative backend)

| Endpoint | Purpose |
|----------|---------|
| `GET /models/{folder}` | List models in folder |
| `POST /upload/image` | Upload image to input |
| `POST /prompt` | Queue workflow |
| `GET /history/{prompt_id}` | Get workflow results |
| `GET /view?filename=...` | Download output image |
| `GET /system_stats` | Check connection |

---

## Pixel Snapper

### What it does
Fixes AI-generated "mixels" (fake pixels) by recovering the underlying native pixel grid. The algorithm:
1. K-means quantize palette to k_colors clusters
2. Compute 1D edge-gradient profiles along x and y axes
3. Estimate cell pitch as median spacing between gradient peaks
4. Walk along each axis, placing cuts at local edge peaks
5. Resample — one output pixel per recovered cell (majority color)

### Implementation options
| Option | Status |
|--------|--------|
| `pip install pixel-snapper` (Python binding) | Not available for Python 3.14 |
| `cargo install spritefusion-pixel-snapper` (Rust CLI) | Requires Rust (not installed) |
| ComfyUI node: `ComfyUI-SpriteFusion-PixelSnapper` | Available but adds dependency |
| **Pure Python implementation** | ✅ Implemented in `pixel_snap.py` |

### Prompt templates (from ai-pixel-snapped)
8 prompt templates covering the full pipeline, stored in `ai-pixel-snapped-game-sprites-main/prompts/`. Key constraints:
- Always generate at 1024×1024 (large enough for pixel snap to work)
- Always use `#00FF00` chroma green background
- Use restrictive prompts (8-12 colors, chunky, low fidelity) — not detail-heavy
- Pass SNAPPED anchor downstream, never raw generated images
- Never grid-crop pose boards — use foreground component recovery instead

---

## Implementation: pixel-art-studio

### Location
`G:\Projects\SDiffusion\pixel-art-studio`

### Stack
- Python 3.14 (`C:\PYTHON314`)
- PyQt6 (GUI)
- httpx (REST API client)
- Pillow + numpy (image processing, pixel snap)
- OpenSpec (project scaffolding)

### Architecture

```
src/pixel_studio/
├── main.py                  # Entry point (python -m pixel_studio.main)
├── config.py                # Settings persistence (JSON)
├── api/
│   ├── base.py              # Abstract BackEnd interface
│   ├── webui_client.py      # SD WebUI REST API client
│   └── comfyui_client.py    # ComfyUI REST API client
├── pipeline/
│   ├── pixel_snap.py        # Pure Python pixel snap (K-means + edge gradient)
│   ├── character_gen.py     # South anchor generation (prompt template)
│   ├── direction_gen.py     # NSEW directional variants (img2img)
│   ├── pose_gen.py          # Pose board generation (9 actions)
│   ├── frame_recovery.py    # Chroma-key frame extraction
│   ├── frame_align.py       # Foot-baseline anchoring
│   └── spritesheet.py       # Sheet packing + manifest.json + GIF preview
└── gui/
    ├── main_window.py       # Main window with 3 tabs
    ├── character_panel.py   # Tab 1: Character Creator
    ├── animation_panel.py   # Tab 2: Animation Studio
    ├── spritesheet_panel.py # Tab 3: Sprite Sheet Builder
    ├── preview_widget.py    # Image preview canvas
    └── settings_dialog.py   # Backend connection settings
```

### Pipeline Flow

```
1. Character Creator Tab
   Text description → SD API (txt2img) → Raw anchor image
   → Pixel Snap → Snapped anchor
   → SD API (img2img × 3) → NSEW directional anchors

2. Animation Studio Tab
   Snapped anchor + selected actions → SD API (img2img × N)
   → Pose boards (2048×1536 each)
   → Frame recovery (chroma-key extraction)
   → Per-frame pixel snap
   → Frame alignment (foot-baseline anchoring)

3. Sprite Sheet Builder Tab
   Aligned frames → Pack into spritesheet (5×2 grid, 256×256 cells)
   → Export: spritesheet.png + manifest.json + preview.gif
```

### Pose Presets

| Action | Frames | Description |
|--------|--------|-------------|
| idle | 10 | Breathing, weight shift |
| walk | 8 | Walk cycle |
| run | 8 | Running cycle |
| attack | 8 | Slash/strike sequence |
| hurt | 6 | Damage recoil |
| jump | 6 | Crouch → apex → land |
| death | 10 | Collapse sequence |
| shoot | 6 | Ranged attack |
| slash | 8 | Wide melee arc |

### Running

```bash
# First time
install.bat

# Every time
run.bat
```

Or manually:
```bash
G:\Projects\SDiffusion\pixel-art-studio\.venv\Scripts\python.exe -m pixel_studio.main
```

---

## Decision Log

| Decision | Choice | Reason |
|----------|--------|--------|
| Primary approach | 2D AI + Pixel Snapper | Simpler, no 3D mesh artifacts, matches game-ready sprite workflow |
| Backend support | Both SD WebUI + ComfyUI | Flexibility, user already has both installed |
| GUI framework | PyQt6 | Rich widget set, good for image-heavy apps |
| Pixel snap | Pure Python fallback | pixel-snapper package not available for Python 3.14, Rust not installed |
| Model sharing | extra_model_paths.yaml | Already configured, avoids duplicate downloads |
| LoRA loading | Prompt syntax for SD WebUI | Native support, no extra API calls |
| Project scaffold | OpenSpec | User requested |
| Entry point | `python -m pixel_studio.main` | Works with editable install |

---

## Known Issues / TODO

1. **Settings dialog async test** — `_test_connection` is async but connected to a sync Qt signal. Needs `QThread` wrapper or `asyncqt` integration.
2. **Character panel refresh** — `_refresh_models` is async, needs same treatment.
3. **No walk cycle via video generation** — The ai-pixel-snapped project notes that walk cycles work better with image-to-video (WAN 2.0 / SeedDance). Current implementation generates walk as still frames.
4. **Checker grid images** — Copied from ai-pixel-snapped but not yet integrated into the pipeline code (used as reference for prompt templates).
5. **Output directory** — Default `output/` relative to CWD, should be configurable via settings.

---

## Cost Summary

| Item | Cost |
|------|------|
| ComfyUI | Free |
| SD WebUI (A1111) | Free |
| PyQt6 | Free |
| httpx | Free |
| Pillow | Free |
| numpy | Free |
| Pixel Snapper | Free (pure Python impl) |
| **Total software** | **$0** |
| Hardware requirement | NVIDIA GPU ≥10GB VRAM |
