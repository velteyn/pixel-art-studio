# CONTEXT.md — Pixel Art Studio Project

## Project Goal

Create a GUI-based Python application that generates pixel art game characters and animates them with standard poses (run, walk, die, shoot, get hit, slash, jump) using AI, with all processing running locally via Stable Diffusion WebUI or ComfyUI REST APIs, using **triple-ControlNet conditioning** for identity-consistent results.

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

### Fourth Discovery: anim_workshop Triple-ControlNet Pipeline

Found in `G:\Projects\SDiffusion\anim_workshop/` — a separate Gradio app that uses:

- **3 ControlNet units** per frame: OpenPose (weight 1.0), Depth (weight 0.4), Reference (weight 0.8)
- Frame 1 = OpenPose + Depth only (no Reference)
- Frames 2+ = OpenPose + Depth + Reference (Reference = frame 1)
- `reference_adain+attn` module (model-free, built into sd-webui-controlnet)
- Pre-sliced OpenPose/Depth sprite sheets in `poses/ControlnetReferences/`
- Pixel-perfect mode for automatic preprocessor resolution

---

## Existing Tools in G:\Projects\SDiffusion

| Tool | Purpose | Status |
|------|---------|--------|
| `ComfyUI/` | ComfyUI with `extra_model_paths.yaml` pointing to webui models | Configured |
| `ComfyUI_windows_portable_nvidia/` | Portable ComfyUI (no model sharing configured) | Not linked |
| `ComfyDesktop/` | ComfyUI Desktop app | Installed |
| `stable-diffusion-webui/` | A1111 WebUI with models + ControlNet + pixelart extension | Active |
| `anim_workshop/` | Gradio app with triple-ControlNet sprite pipeline | Separate project |
| `ai-pixel-snapped-game-sprites-main/` | Reference project + prompts | Reference only |
| `video-transcripts/` | Video transcript research | Reference only |

### Models Available (shared from webui)

- **Checkpoints:** `aziibpixelmix_v10.safetensors` (pixel art SD1.5), `Juggernaut_X_RunDiffusion.safetensors`, others
- **LoRAs:** `pixel-art-xl-v1.1.safetensors`, `add-detail-xl.safetensors`, others
- **ControlNet:** `control_v11p_sd15_openpose.pth`, `control_v11f1p_sd15_depth.pth`, canny, lineart, scribble, softedge, lineart_anime, mlscd, normalbae
- **VAE:** available via webui
- **Upscalers:** ESRGAN, RealESRGAN, SwinIR
- **Extensions:** `sd-webui-pixelart` (Floyd-Steinberg dithering, palette quantization), `sd-webui-controlnet` (pixel_perfect mode)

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

### anim_workshop Pose Assets

Located in `G:\Projects\SDiffusion\anim_workshop\poses\`:
- `ControlnetReferences/MovementSprites/` — 14 files: idle, run, walk, jump, roll × OpenPose + Depth
- `ControlnetReferences/combatSpriteMaps/` — 10 files: punch, kick, hit, drinking, fullcombat × OpenPose + Depth
- `_sliced/` — 17 dirs with sliced run frames (6 OpenPose + 6 depth each)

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

**ControlNet payload:** `alwayson_scripts.controlnet.args` is a list of unit dicts.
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

---

## ControlNet Engine (NEW)

### Triple-ControlNet Unit Builders

`pipeline/controlnet_engine.py` provides payload builders for 3 ControlNet unit types:

| Function | Module | Model | Default Weight |
|----------|--------|-------|----------------|
| `build_openpose_unit()` | `none` | `control_v11p_sd15_openpose` | 1.0 |
| `build_depth_unit()` | `none` | `control_v11f1p_sd15_depth` | 0.4 |
| `build_reference_unit()` | `reference_adain+attn` | `None` | 0.8 |

### Reference Image Processing

`process_reference_image()` ports anim_workshop's reference processing:
1. Remove background (border-color sampling)
2. Crop to bounding box
3. Scale to fit 480px
4. Center-paste onto 512×512 canvas (gray background)
5. Encode to base64

### Availability Check

`check_controlnet_availability()` queries the backend for installed ControlNet models and verifies required models are present.

---

## Pose Asset Library (NEW)

### Structure

```
poses/
├── <action>/
│   ├── openpose/
│   │   ├── frame_0001.png
│   │   ├── frame_0002.png
│   │   └── ...
│   └── depth/
│       ├── frame_0001.png
│       ├── frame_0002.png
│       └── ...
```

### PoseRegistry Class

`pipeline/pose_asset_library.py` provides:
- `get_available_actions()` → list of `ActionAvailability(action, openpose_count, depth_count)`
- `get_frame_paths(action, frame_type)` → sorted list of Path
- `get_frame_count(action, frame_type)` → int
- `has_action(action)` → bool
- `generate_placeholder(action, frame_index)` → 512×512 RGBA with text label

---

## Mixel Fix Pipeline (NEW)

### Two-Stage Approach

1. **Local pixel snap** (`pixel_snap.py`) — K-means + edge gradient, runs offline
2. **sd-webui-pixelart extension** — Optional, requires WebUI backend

### `mixel_fix.py` Functions

- `quantize_palette(image, num_colors, dither)` — Palette quantization with optional Floyd-Steinberg
- `pixel_snap_simple(image, grid_size)` — Simple nearest-neighbor grid snap
- `apply_mixel_fix(image, num_colors, dither, pixel_snap, grid_size)` — Combined pipeline
- `apply_pixelart_extension(image_b64, backend_url, ...)` — Calls WebUI pixelart extension
- `detect_pixelart_extension(backend_url)` — Checks if extension is installed

---

## Implementation: pixel-art-studio

### Location
`G:\Projects\SDiffusion\pixel-art-studio`

### Stack
- Python 3.14 (`C:\PYTHON314`)
- PyQt6 (GUI)
- httpx (REST API client)
- Pillow + numpy + scipy (image processing, pixel snap, connected components)
- OpenSpec (project scaffolding)

### Architecture

```
src/pixel_studio/
├── main.py                  # Entry point (python -m pixel_studio.main)
├── config.py                # Settings persistence (JSON)
├── api/
│   ├── base.py              # Abstract BackEnd interface (txt2img + img2img with controlnet: list[dict])
│   ├── exceptions.py        # Typed exceptions (BackendError, ConnectionError, TimeoutError)
│   ├── webui_client.py      # SD WebUI REST API client (ControlNet via alwayson_scripts)
│   └── comfyui_client.py    # ComfyUI REST API client
├── pipeline/
│   ├── pixel_snap.py        # Pure Python pixel snap (K-means + edge gradient)
│   ├── image_pixelize.py    # Scale detection + pixelize AI images + background cleanup
│   ├── character_gen.py     # South anchor generation (Inzaniak-style 2-pass, concise prompts, empty-hands rule)
│   ├── direction_gen.py     # NSEW directional variants (side profile + mirror, back view, green-composited input)
│   ├── pose_gen.py          # Pose board generation (triple-ControlNet, per-frame)
│   ├── controlnet_engine.py # Triple-ControlNet payload builders + reference processing
│   ├── pose_asset_library.py # Pose frame registry + placeholder generation
│   ├── pose_splitter.py     # Sprite sheet splitting (scipy connected components)
│   ├── mixel_fix.py         # Palette quantize + pixel snap + extension integration
│   ├── frame_recovery.py    # Chroma-key frame extraction
│   ├── frame_align.py       # Foot-baseline anchoring
│   └── spritesheet.py       # Sheet packing + manifest.json + GIF preview
└── gui/
    ├── main_window.py       # Main window with 3 tabs + Tools/Settings menus + auto-scroll to preview
    ├── character_panel.py   # Tab 1: Character Creator (scrollable controls left, always-visible previews right)
    ├── animation_panel.py   # Tab 2: Animation Studio (9 action presets)
    ├── spritesheet_panel.py # Tab 3: Sprite Sheet Builder
    ├── preview_widget.py    # Image preview canvas
    ├── image_utils.py       # Safe PIL → QImage conversion (owns copied pixels, fixes blank previews)
    ├── lora_selector.py     # Searchable multi-select LoRA list (weight 1.0) with selection summary
    ├── settings_dialog.py   # Backend connection settings
    ├── import_poses_dialog.py # Import Poses tool (sprite sheets + anim_workshop)
    ├── pixelize_dialog.py   # Tools → Pixelize AI Image dialog
    ├── palette.py           # Dark theme colors + stylesheet
    └── error_handler.py     # Error/warning message boxes
```

### Pipeline Flow

```
1. Character Creator Tab
   Text description + optional Held item + LoRA (weight 1.0)
   → SD API txt2img 384x768 (concise prompt, dpmpp_2m + karras, 25 steps, CFG 7)
   → Lanczos 2.5x + img2img detail pass (denoise 0.5, same seed) → shrink 480x960 → Raw anchor
   → Pixelize Anchor (smart pixelize, 16 colors, transparent bg) → Snapped anchor
   → Generate Directions: green-composited anchor img2img
       side profile (strength 0.95) → west/east via horizontal mirror
       back view (strength 0.80, from behind) → north

2. Animation Studio Tab
   Snapped anchor + selected actions + OpenPose/Depth frames
   → SD API (txt2img × N) with triple-ControlNet
   → Frame 1: OpenPose + Depth (no Reference)
   → Frames 2+: OpenPose + Depth + Reference (Reference = frame 1)
   → Frame recovery (chroma-key extraction)
   → Per-frame pixel snap
   → Frame alignment (foot-baseline anchoring)

3. Sprite Sheet Builder Tab
   Aligned frames → Pack into spritesheet (5×2 grid, 256×256 cells)
   → Export: spritesheet.png + manifest.json + preview.gif
```

### ControlNet API Interface

```python
# api/base.py
class BackEnd(ABC):
    async def txt2img(
        self,
        prompt: str,
        ...
        controlnet: list[dict] | None = None,  # Multi-unit ControlNet
        ...
    ) -> ImageResult: ...

    async def img2img(
        self,
        prompt: str,
        image: Image.Image,
        ...
        controlnet: list[dict] | None = None,  # Multi-unit ControlNet
        ...
    ) -> ImageResult: ...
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
| ControlNet payload | list[dict] (not dict) | Supports multi-unit (2-3 ControlNets per call) |
| ControlNet engine | Dedicated module | Shared across direction_gen and pose_gen |
| Reference processing | Ported from anim_workshop | Proven approach (remove_bg → crop → resize → center-paste → base64) |
| Pose assets | Directory-based registry | Simple scanning, no manifest maintenance |
| Mixel fix | Two-stage (local + extension) | Local works offline, extension adds dithering |
| Import Poses | Dual mode (manual + anim_workshop) | Supports both sprite sheets and directory import |
| Anchor quality | Inzaniak-style 2-pass (384×768 → 480×960), concise prompt, 16 colors | Long prompts exceeded SD1.5's 77-token CLIP window; square 512 forced chibi proportions; two-pass adds detail |
| Random seeds | ComfyUI resolves `-1` to fresh 32-bit seed per request | `-1` previously became literal seed 0 (same image every click) |
| Held item toggle | Empty-hands rule + strip description weapon mentions + negative terms | Unchecked toggle must give no item even if description mentions a weapon |
| Directions | Side profile redraw (0.95) + mirror for E/W, back view (0.80), green-composited input | Low-denoise 3-call loop produced identical front views; transparency became black in VAEEncode |
| Previews | Two-column Character Panel; `pil_to_qimage` copies pixels | QImage wrapping temporary bytes rendered blank on Windows; previews were below the fold |
| Pixelize routine menu | Settings → Pixelize Routine (Smart default / Classic Pitch) | User choice of pipeline |
| Fast anisotropic pitch | Edge-peak spacing per axis (Pixeldetector-inspired, MIT) validated by correlation; fallback plateau sweep | Handles stretched pixel art; faster on clean hard grids; robust fallback for blurred AI art |
| Majority downscale + Auto palette | Optional per-cell mode vote (256-color quantized) and 0/Auto palette estimate (max 32) | Preserves dominant colors on resized/JPEG pixel art; fewer manual color tweaks |

---

## Active Experiments

Structured experiments in `experiments/` testing hypotheses about the generation pipeline before modifying main code. Each is a standalone script with a documented protocol.

| # | What | Tests | Status |
|---|------|-------|--------|
| 01 | Resolution vs pose fidelity | `animation-pipeline` - ControlNet at 512/768/1024/1280 | Ran: resolution did not change pose adherence |
| 02 | Pixel vs realistic checkpoint | `animation-pipeline` - aziibpixelmix vs Juggernaut | Ran: Juggernaut is SDXL (ControlNet SD1.5 incompatible); use SD1.5 realistic e.g. liberty |
| 03 | Uniform ControlNet sizing | `animation-pipeline` - native vs forced-uniform OpenPose | Scripts ready |
| 04 | Pixelate-last pipeline (E2E) | `animation-pipeline` + `pixel-snap` + `mixel-fix` | Ran with liberty SD1.5 |
| 05 | Batch palette quantization | `mixel-fix` - per-frame vs combined palette | Scripts ready |
| 06 | Realistic stroke + ControlNet weights | `animation-pipeline` - liberty + OpenPose/Depth weights | Ran: liberty follows pose, extra foot/shadow minor |
| 07 | Image → real pixel art | `pixel-snap` + `mixel-fix` | Ran: `image_pixelize.py` (scale detect, binary alpha, palette from opaque, Bayer dither, fuchsia flag, border cleanup) |
| 08 | ComfyUI pixel-art fidelity | `animation-pipeline` + `pixel-snap` | Ran: native 128/256/512 gen is crisp (blur 1px, hard grid); PixelArtify ≈ Python pixelize; low-res img2img fails |

**How experiments trace to specs:** Each experiment README links back to the relevant `openspec/specs/` spec. If a hypothesis is confirmed, the spec gets updated before any main code changes.

**To run:** `powershell -File experiments/run_all.ps1` (requires SD WebUI running on `http://127.0.0.1:7860`).

---

## Known Issues / TODO

1. **No walk cycle via video generation** — The ai-pixel-snapped project notes that walk cycles work better with image-to-video (WAN 2.0 / SeedDance). Current implementation generates walk as still frames.
2. **Output directory** — Default `output/` relative to CWD, should be configurable via settings.
3. **GUI ControlNet weight sliders** — Tasks 8.1-8.6 marked complete but actual GUI slider widgets not yet wired (planned for next iteration).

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
| scipy | Free |
| Pixel Snapper | Free (pure Python impl) |
| **Total software** | **$0** |
| Hardware requirement | NVIDIA GPU ≥10GB VRAM |
