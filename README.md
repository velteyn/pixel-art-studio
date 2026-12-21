# Pixel Art Studio

AI-powered pixel art character generator and animator for 2D games. Generate a character description, and the tool produces game-ready sprite sheets with standard animation poses — all running locally via Stable Diffusion with **triple-ControlNet conditioning** for consistent, identity-preserved results.

## What It Does

Pixel Art Studio connects to a running **AUTOMATIC1111 WebUI** or **ComfyUI** instance and automates the full sprite creation pipeline:

1. **Character Creator** — Type a description (e.g. "a knight in silver armor with a blue cape"), optionally tick **Held item / weapon:** to allow a held prop (e.g. `m16 rifle`) in the anchor. Anchor generation mirrors the **Inzaniak pixel-art workflow**: concise prompt, portrait **384×768** first pass (`dpmpp_2m` + `karras`, 25 steps, CFG 7, LoRA weight 1.0), 2.5× Lanczos upscale + **img2img detail pass** (denoise 0.5), shrink to **480×960**, then **Pixelize Anchor** with a **16-color** palette. Unchecked **Held item / weapon:** means empty hands — weapon mentions in the description are ignored and weapon/holding terms go in the negative prompt. Then generate north/east/west directional variants at the anchor's resolution: a concise side-profile prompt redrawn at high img2img strength (0.95) and mirrored horizontally for the opposite direction (east faces screen-right, west screen-left), plus a back view (`from behind, back view`) at strength 0.80. The transparent anchor is flattened onto `#00FF00` first so VAEEncode sees green, not black. Pressing Generate again with Seed = Random draws a fresh seed every time (also on ComfyUI).

2. **Animation Studio** — Select animation actions (idle, walk, run, attack, hurt, jump, death, shoot, slash), generate pose boards using **triple-ControlNet** (OpenPose + Depth + Reference), extract individual frames via chroma-key masking, pixel-snap every frame, and align them using foot-baseline anchoring.

3. **Sprite Sheet Builder** — Pack aligned frames into a spritesheet grid, export a `manifest.json` for game engine integration, and generate a GIF preview.

4. **Pixelize AI Image (Tools menu)** — Convert a blurred / AI-generated pseudo-pixel-art image (e.g. Gemini/DALL-E output) into real pixel art: pick an **ideal resolution** (perfect square pixels) or custom size, palette quantized from opaque pixels only, binary crisp alpha, chroma-background cleanup with fringe removal, **Bayer dithering**, optional fuchsia flagging of ambiguous pixels for manual fixes in Pixelorama, and optional **Upscale ×N** for a larger canvas (each pixel becomes an N×N block).

All processing runs **100% locally** — no cloud APIs, no data leaves your machine.

### Triple-ControlNet Pipeline

Every generation step uses up to 3 ControlNet units for maximum consistency:

| ControlNet | Model | Default Weight | Purpose |
|------------|-------|----------------|---------|
| OpenPose | `control_v11p_sd15_openpose` | 1.0 | Structural pose guidance |
| Depth | `control_v11f1p_sd15_depth` | 0.4 | Depth/3D consistency |
| Reference | `reference_adain+attn` (model-free) | 0.8 | Identity preservation from anchor |

Frame 1 uses OpenPose + Depth only. Frames 2+ add Reference ControlNet using frame 1 as the identity source.

Both backends are driven purely through their REST APIs — the ComfyUI client builds the workflow graph in code and injects it via `POST /prompt` (no user workflow file needed): `LoraLoader` chain + `ControlNetLoader` / `ControlNetApplyAdvanced` nodes for OpenPose/Depth guides (the WebUI-only `reference_adain+attn` unit is skipped on ComfyUI; OpenPose + Depth still apply). **Seed = Random (`-1`) is resolved to a fresh random seed for every ComfyUI request** (previously `-1` became literal seed `0`, so every click returned the same image). Pixel art post-processing runs locally after download. Anchor generation uses a concise prompt (inside SD1.5's 77-token CLIP window) and the two-pass Inzaniak-style detail upscale.

### Pixelize AI Image Pipeline

AI-generated "pixel art" is often blurred pseudo-pixel-art with no true grid. `image_pixelize.py` converts it to real pixel art:

1. **Grid periodicity check** — detect whether a hard nearest-neighbor grid exists
2. **Scale / pitch detection** — fast path first: edge-peak spacing measures X and Y pixel pitch independently (handles stretched/anisotropic pixel art); accepted only when the image has a hard grid and BOX downscale → quantize → NEAREST upscale reconstructs with correlation ≥ 92%. Otherwise falls back to the **scale sweep** (scales 2–16): BOX downscale → palette quantize → NEAREST upscale → correlation; pick the largest scale on the high-fidelity plateau (correlation within 0.005 of the best, ≥ 0.92) so harmonic multiples (e.g. 16× on an 8px grid) can't blur real pixels away; each resolution in the dropdown shows its fidelity %
3. **Alpha-aware convert** — per-cell opaque coverage threshold (≥50%) gives binary alpha (0 or 255, no semi-transparent pixels); each cell color averages **opaque pixels only** (or uses per-cell **majority/mode** color with the "Majority downscale" option for genuine resized/JPEG pixel art); palette built from opaque cells only (no background/transparent pollution). Sizing is either an integer `scale` (atom size) or an exact `target_size=(width, height)` in pixels (BOX/area resampling for any resolution). Auto-detect is detail-preserving: it picks the largest scale with ≥ 92% reconstruction correlation (e.g. scale 2 → 746×320 on blurred AI art instead of scale 4)
4. **Dither, flag & upscale** — optional ordered 4×4 Bayer dithering between the two nearest palette colors for in-between/shadow tones; optional fuchsia `#FF00FF` flagging of high-error pixels for manual fixes in Pixelorama; optional **Upscale ×N** (nearest-neighbor) turns each pixel into an N×N square block for a larger canvas (e.g. 156×156 at 4× → 624×624) without changing the art
5. **Clean background** — `remove_background` strips uniform/chroma backgrounds on the *source* before quantization (so background colors don't steal palette slots); border-connected for neutral/ordinary backgrounds, plus enclosed pockets (strict tolerance) and bottom-band shadow mats (border-connected darkened background pixels in the bottom 25% only, so green clothes above are never flooded) for saturated backgrounds, plus hue-matched anti-aliased fringe pixels only for **bright saturated chroma keys** (max channel ≥ 200, chroma ≥ 80, e.g. lime `#00FF00`) so green-clad characters on dark green backgrounds are never eaten; skipped automatically when the border is already transparent

Accessible from **Tools → Pixelize AI Image...**; the **Resolution** dropdown lists the ideal resolutions for the loaded image (integer atom scale → perfect square pixels) with fidelity %, plus **Auto-detect** and **Custom (W × H)** (with aspect-ratio lock and a warning when the custom size gives a non-integer scale, i.e. uneven blocks). Palette size configurable — set **Colors to 0 / Auto** to estimate palette size from the image (max 32, using few-color exact count for pixel art and a distortion threshold for continuous-tone images). Optional **Majority downscale** for genuine resized/JPEG pixel art; dither, flag, upscale options, side-by-side preview and save.

**Character Creator → Pixelize Anchor** and **Animation Studio → Pixelize All Frames** use this smart pixelize by default (background cleanup, scale detection, palette from opaque cells, binary alpha). The classic pitch-based `pixel_snap` is still available: **Settings → Pixelize Routine → Classic Pitch Snap** (or **Smart Pixelize (AI Image)**, the default).

### Mixel Fix Pipeline

AI-generated images often contain "mixels" (fake thick/blurry pixels). Pixel Art Studio fixes this with a two-stage approach:

1. **Local pixel snap** — K-means palette quantization + edge gradient grid recovery (runs offline, no backend needed)
2. **sd-webui-pixelart extension** — Optional post-processing via the WebUI pixel art extension (Floyd-Steinberg dithering, palette quantization, pixel-perfect mode)

Palette quantization is mandatory on all outputs. Dithering is configurable.

### Pose Asset Library

Pre-sliced OpenPose and Depth sprite sheets can be imported from [anim_workshop](../anim_workshop/) or generated manually. The asset library tracks frame availability per action and generates placeholders for missing frames.

### Animation Presets

| Action | Frames | Description |
|--------|--------|-------------|
| idle | 10 | Breathing, weight shift |
| walk | 8 | Walk cycle |
| run | 8 | Running cycle |
| attack | 8 | Slash/strike sequence |
| hurt | 6 | Damage recoil |
| jump | 6 | Crouch, apex, land |
| death | 10 | Collapse sequence |
| shoot | 6 | Ranged attack |
| slash | 8 | Wide melee arc |

## Requirements

- **OS:** Windows (primary), Linux/macOS (untested)
- **Python:** 3.14+
- **GPU:** NVIDIA with 10+ GB VRAM
- **Backend:** One of:
  - [AUTOMATIC1111 Stable Diffusion WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui) running on `http://127.0.0.1:7860`
  - [ComfyUI](https://github.com/comfyanonymous/ComfyUI) running on `http://127.0.0.1:8188`

### Required ControlNet Models

Install these in your WebUI's `models/ControlNet/` folder:

| Model | File | Purpose |
|-------|------|---------|
| OpenPose | `control_v11p_sd15_openpose.pth` | Pose structural guidance |
| Depth | `control_v11f1p_sd15_depth.pth` | Depth/3D consistency |
| Reference | Built-in module | Identity preservation (no .pth needed) |

### Optional: sd-webui-pixelart Extension

For enhanced mixel fixing with Floyd-Steinberg dithering and palette quantization:

```bash
cd stable-diffusion-webui/extensions
git clone https://github.com/109955/BadDream.git sd-webui-pixelart
```

### Recommended Models

Models are shared between ComfyUI and WebUI via `ComfyUI/extra_model_paths.yaml` — no duplicate downloads needed.

#### Checkpoints

| Model | Type | Resolution | Trigger Word | Best Settings | Civitai |
|-------|------|------------|--------------|---------------|---------|
| **aziibpixelmix_v10** | SD1.5 | 512–1024 | None required | CFG 1–2, Steps 4–8 (LCM fast mode) or CFG 7, Steps 30 (standard) | [Link](https://civitai.com/models/195730) |
| **PixelMonster** | SD1.5 | 512–1024 | None (but "pixel art, 16-bit" helps) | CFG 7, Steps 30 | [Link](https://civitai.com/models/1034297) |
| **Pixel Art Sprite Diffusion** | SD1.5 | 512 | `PixelartFSS` | CFG 7, Steps 30 | [Link](https://civitai.com/models/75574) |
| **Pixel Art Diffusion XL** | SDXL | 1024 | `Pixel art` at prompt start | CFG 4–12, Steps 20–30 | [Link](https://civitai.com/models/277680) |
| **Super_PixelArt_XL_M_V2.0** | SDXL | 1024 | `pixelart, sprite` | DPM++ SDE Karras, 5 steps, CFG 1 | [Link](https://civitai.com/models/822320) |
| **Illustrious PixelArt from HaDeS** v6 | Illustrious/SDXL | 512–768 | None | Euler a, CFG 3–4, Steps 20–30 | [Link](https://civitai.com/models/1732312) |
| **Nova Pixels XL** v3 | Illustrious/SDXL | 1024 | See prompt template below | Euler a, CFG 4–6, Steps 20–30, Clip Skip 1–2 | [Link](https://civitai.com/models/1856313) |

**Nova Pixels XL prompt template:**
```
masterpiece, best quality, (pixel art, dithering, pixelated, sprite art, 8-bit:1.2), <your prompt>, BREAK, depth of field, volumetric lighting
```
Negative: `modern, recent, anime, illustration, cartoon, graphic, text, painting, graphite, abstract, glitch, deformed, mutated, ugly, disfigured, lowres, bad anatomy, bad hands, (worst quality, bad quality:1.2), jpeg artifacts, signature, watermark`

#### LoRAs (attach to any base checkpoint)

| LoRA | Base | Trigger Word | Strength | Notes |
|------|------|--------------|----------|-------|
| **Pixel Art Style LoRA** | SDXL | `PIXART` | 0.7–1.0 | General pixel art, sprites and scenes |
| **16-bit Pixel Art SDXL LoRA** | SDXL | `p1x3l16` | 0.85 | Retro SNES-era, clean dithering |
| **Pixel Art Style (Skormino)** | Illustrious | `pixpix, 8-bit, pixel_art` | 0.7–1.0 | Place triggers at prompt start |
| **16BitVideoGameGraphics** | SD1.5/SDXL | `16BITGAME` | 0.8 | RPG, platformer, fighting game layouts |

#### Prompting Tips for Pixel Art

1. **Lead with the trigger word** — Place `pixel art`, `PIXART`, or the model-specific trigger at the **start** of your prompt
2. **Specify bit depth** — Use `16-bit`, `8-bit`, or `32-bit` to control fidelity
3. **Avoid artist tags** — Artist names (e.g. `by Greg Rutkowski`) cause smoothing that kills pixels
4. **Use restrictive constraints** — `chunky pixels, limited palette, dark outline clusters, readable silhouette`
5. **Lock the palette** — 16 colors (`SWEETIE-16`, `PICO-8`) or 32 colors work best for retro sprites
6. **Generate at native res** — SD1.5 at ~512px pixel budget (portrait 384×768 for full-body characters, `dpmpp_2m` + `karras`, CFG 7, 25 steps; GUI defaults), SDXL at 1024×1024, then upscale/refine and pixel-snap down. Generating SD1.5 at 1024×1024 ignores the prompt and duplicates/uglifies figures.
7. **Fix your seed** — Use the same seed across all poses to maintain character consistency

## Installation

### Quick Install (Windows)

```
git clone https://github.com/your-username/pixel-art-studio.git
cd pixel-art-studio
install.bat
```

This will:
1. Create a `.venv` virtual environment
2. Install all Python dependencies
3. Install the project in editable mode

### Manual Install

```bash
git clone https://github.com/your-username/pixel-art-studio.git
cd pixel-art-studio
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
pip install -e .
```

### Dependencies

| Package | Purpose |
|---------|---------|
| PyQt6 | GUI framework |
| httpx | Async HTTP client for SD APIs |
| Pillow | Image processing, spritesheet export |
| numpy | Pixel snap algorithm, frame alignment |
| scipy | Connected component analysis for pose splitting |
| pytest | Test runner (dev dependency) |
| pytest-asyncio | Async test support (dev dependency) |

## Running

### Windows

Double-click `run.bat`.

### Manual

```bash
.venv\Scripts\activate
python -m pixel_studio
```

### First Launch

1. Click **Connect** in the top toolbar
2. Select your backend type (SD WebUI or ComfyUI)
3. Enter the URL (default: `http://127.0.0.1:7860` for WebUI, `http://127.0.0.1:8188` for ComfyUI)
4. Click **Test Connection** — you should see "Connected"
5. Go to the **Character Creator** tab, type a character description, and click **Generate Anchor** (defaults: 384×768 first pass → 480×960 two-pass detail, `dpmpp_2m` + `karras`, 25 steps, CFG 7, 16 colors, LoRA weight 1.0 — Inzaniak-style; if the character holds a weapon/prop, tick **Held item / weapon:** and type it, e.g. `m16 rifle`; unchecked = empty hands)

### Workflow

```
Character Creator                    Animation Studio                    Sprite Sheet Builder
─────────────────                    ────────────────                    ────────────────────
1. Type description                  4. Select actions (idle, walk, ...)  7. Set columns, cell size, FPS
2. Generate Anchor (txt2img)         5. Generate Pose Boards (img2img)    8. Pack Sprite Sheet
3. Pixel Snap + Directions           6. Recover → Snap → Align Frames     9. Export (PNG + manifest.json + GIF)
```

## Configuration

Settings are persisted to `pixel_studio_config.json` in the project root:

```json
{
  "backend_type": "sd-webui",
  "backend_url": "http://127.0.0.1:7860",
  "output_dir": "output",
  "default_checkpoint": "",
  "default_loras": [],
  "default_steps": 30,
  "default_cfg": 7.0,
  "default_seed": -1,
  "pixel_snap_k_colors": 256,
  "cell_size": 256,
  "sprite_columns": 5,
  "sprite_fps": 10
}
```

### Output Structure

```
output/
├── characters/
│   └── south-anchor-raw.png
├── directions/
│   ├── east-anchor-raw.png
│   ├── west-anchor-raw.png
│   └── north-anchor-raw.png
├── animations/
│   └── walk/
│       ├── frames/          # Recovered raw frames
│       ├── snapped/         # Pixel-snapped frames
│       └── aligned/         # Foot-anchored frames
└── spritesheets/
    └── walk/
        └── s/
            ├── spritesheet.png
            ├── manifest.json
            └── preview.gif
```

## Running Tests

```bash
.venv\Scripts\activate
pytest tests/ -v
```

### Test Coverage

416 tests across 20 test files covering:

| Module | What's Tested |
|--------|---------------|
| `test_config.py` | Save/load, defaults, corruption recovery |
| `test_exceptions.py` | Exception hierarchy, inheritance |
| `test_base.py` | BackEnd ABC, base64 roundtrip, dataclasses |
| `test_webui_client.py` | Connect, list models, txt2img, img2img, ControlNet payload (mocked HTTP) |
| `test_comfyui_client.py` | Connect, list models, workflow building, submit+poll (mocked HTTP) |
| `test_pixel_snap.py` | K-means quantize, edge gradient, pitch estimation, chroma |
| `test_image_pixelize.py` | Grid periodicity, scale detection, alpha-binary conversion, dithering, flagging, border-connected cleanup |
| `test_character_gen.py` | Prompt templates, anchor generation (mocked backend) |
| `test_direction_gen.py` | Direction prompts, side mirroring, back view, green compositing, ControlNet Reference (mocked backend) |
| `test_pose_gen.py` | All 9 presets, pose board generation, ControlNet triple-unit (mocked backend) |
| `test_controlnet_engine.py` | Unit builders, reference processing, availability check (17 tests) |
| `test_pose_asset_library.py` | Registry scanning, frame lookup, placeholder generation (18 tests) |
| `test_mixel_fix.py` | Palette quantize, pixel snap, mixel fix pipeline (13 tests) |
| `test_import_poses_dialog.py` | Paired file detection, anim_workshop import (7 tests) |
| `test_frame_recovery.py` | Chroma mask, frame extraction, edge cases |
| `test_frame_align.py` | Alignment, anchoring, clamping |
| `test_spritesheet.py` | Packing, manifest, GIF, edge cases |
| `test_pipeline_integration.py` | Full end-to-end pipeline |
| `test_gui.py` | All GUI components (offscreen) |

### Running Specific Tests

```bash
pytest tests/test_pixel_snap.py -v          # Pixel snap tests only
pytest tests/test_controlnet_engine.py -v   # ControlNet engine tests
pytest tests/test_gui.py -v                 # GUI smoke tests
pytest tests/ -k "test_manifest" -v         # Tests matching a name
pytest tests/ -x --tb=short                 # Stop on first failure
```

## Project Structure

```
pixel-art-studio/
├── src/pixel_studio/
│   ├── main.py                  # Entry point
│   ├── config.py                # Settings persistence
│   ├── api/
│   │   ├── base.py              # Abstract BackEnd interface
│   │   ├── exceptions.py        # Typed exceptions
│   │   ├── webui_client.py      # SD WebUI REST API client
│   │   └── comfyui_client.py    # ComfyUI REST API client
│   ├── pipeline/
│   │   ├── pixel_snap.py        # K-means + edge gradient pixel snap
│   │   ├── image_pixelize.py    # Scale detection + pixelize AI images + background cleanup
│   │   ├── character_gen.py     # South anchor generation
│   │   ├── direction_gen.py     # NSEW directional variants (side redraw + mirror, back view)
│   │   ├── pose_gen.py          # Pose board generation (with triple-ControlNet)
│   │   ├── controlnet_engine.py # Triple-ControlNet payload builder + reference processing
│   │   ├── pose_asset_library.py # Pose frame registry + placeholder generation
│   │   ├── mixel_fix.py         # Palette quantize + pixel snap + extension integration
│   │   ├── pose_splitter.py     # Sprite sheet frame extraction (scipy connected components)
│   │   ├── frame_recovery.py    # Chroma-key frame extraction
│   │   ├── frame_align.py       # Foot-baseline anchoring
│   │   └── spritesheet.py       # Sheet packing + manifest + GIF
│   └── gui/
│       ├── main_window.py       # Main window with 3 tabs + menu bar
│       ├── character_panel.py   # Tab 1: Character Creator
│       ├── animation_panel.py   # Tab 2: Animation Studio
│       ├── spritesheet_panel.py # Tab 3: Sprite Sheet Builder
│       ├── preview_widget.py    # Image preview canvas
│       ├── image_utils.py       # Safe PIL → QImage conversion (copies pixels)
│       ├── lora_selector.py     # Searchable multi-select LoRA list (weight 1.0)
│       ├── settings_dialog.py   # Backend connection settings
│       ├── import_poses_dialog.py # Import Poses tool (sprite sheets + anim_workshop)
│       ├── pixelize_dialog.py   # Tools → Pixelize AI Image dialog
│       ├── palette.py           # Dark theme colors + stylesheet
│       └── error_handler.py     # Error/warning message boxes
├── tests/                       # 416 tests
├── install.bat                  # Windows installer
├── run.bat                      # Windows launcher
├── pyproject.toml               # Project metadata
├── requirements.txt             # Python dependencies
└── .gitignore
```

## Architecture

```
Text Description + optional held item + LoRA 1.0
        │
        ▼
SD API txt2img 384x768 (concise prompt, dpmpp_2m + karras, 25 steps, CFG 7)
        │
        ▼
Lanczos 2.5x → img2img detail pass (denoise 0.5, same seed) → 480x960 Raw Anchor
        │
        ▼
Smart Pixelize Anchor (background cleanup, 16 colors, transparent) → Snapped Anchor
        │
        ├── side profile img2img (strength 0.95, green-composited input)
        │       ├── West (faces screen-left) + East (horizontal mirror)
        │       └── saved as west/east-anchor-raw.png
        └── back view img2img (strength 0.80, from behind)
                └── saved as north-anchor-raw.png

Snapped Anchor + Pose Frames ──→ SD API (txt2img × N) ──→ Generated Frames
                                                                │
                                          Frame 1: OpenPose + Depth ControlNet
                                          Frames 2+: OpenPose + Depth + Reference
                                                                │
                                                      Frame Recovery (chroma-key)
                                                                │
                                                      Per-Frame Pixel Snap
                                                                │
                                                      Frame Alignment (foot anchor)
                                                                │
                                                      ┌─────────┴─────────┐
                                                      │                   │
                                                 spritesheet.png    manifest.json
                                                 (5×2 grid)        + preview.gif
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "Connection failed" | Make sure your SD backend is running and the URL is correct |
| "No image generated" | Check the backend console for errors; try a different checkpoint |
| Poor sprite quality | Use a pixel art checkpoint (e.g. `aziibpixelmix_v10`) with a pixel art LoRA |
| Frames drift in-game | Make sure pixel snap and frame alignment completed successfully |
| "Module not found" errors | Run `pip install -e .` to reinstall in editable mode |
| ControlNet not working | Ensure `control_v11p_sd15_openpose.pth` and `control_v11f1p_sd15_depth.pth` are in `models/ControlNet/` |
| Mixels still visible | Enable the sd-webui-pixelart extension or increase `k_colors` in pixel snap |

## Credits

- Grid pitch / majority-downscale / palette-size ideas adapted from [Astropulse/pixeldetector](https://github.com/Astropulse/pixeldetector) (MIT License) — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## License

GNU General Public License v3.0 - see [LICENSE](LICENSE) for details.
