# Pixel Art Studio

AI-powered pixel art character generator and animator for 2D games. Generate a character description, and the tool produces game-ready sprite sheets with standard animation poses — all running locally against your own Stable Diffusion backend.

## What It Does

Pixel Art Studio connects to a running **AUTOMATIC1111 WebUI** or **ComfyUI** instance and automates the full sprite creation pipeline:

1. **Character Creator** — Type a description (e.g. "a knight in silver armor with a blue cape"), generate a front-facing anchor sprite, pixel-snap it to fix AI artifacts, then generate north/east/west directional variants.

2. **Animation Studio** — Select animation actions (idle, walk, run, attack, hurt, jump, death, shoot, slash), generate pose boards for each, extract individual frames via chroma-key masking, pixel-snap every frame, and align them using foot-baseline anchoring.

3. **Sprite Sheet Builder** — Pack aligned frames into a spritesheet grid, export a `manifest.json` for game engine integration, and generate a GIF preview.

All processing runs **100% locally** — no cloud APIs, no data leaves your machine.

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

### Recommended Models

- **Checkpoint:** `aziibpixelmix_v10.safetensors` (pixel art SD1.5) or any SD1.5/SDXL model
- **LoRA:** `pixel-art-xl-v1.1.safetensors` (optional, for better pixel art output)
- **ControlNet:** Not required but supported (openpose, depth, canny, lineart)

Models are shared between ComfyUI and WebUI via `ComfyUI/extra_model_paths.yaml` — no duplicate downloads needed.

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
5. Go to the **Character Creator** tab, type a character description, and click **Generate Anchor**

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

175 tests across 14 test files covering:

| Module | What's Tested |
|--------|---------------|
| `test_config.py` | Save/load, defaults, corruption recovery |
| `test_exceptions.py` | Exception hierarchy, inheritance |
| `test_base.py` | BackEnd ABC, base64 roundtrip, dataclasses |
| `test_webui_client.py` | Connect, list models, txt2img, img2img (mocked HTTP) |
| `test_comfyui_client.py` | Connect, list models, workflow building, submit+poll (mocked HTTP) |
| `test_pixel_snap.py` | K-means quantize, edge gradient, pitch estimation, chroma |
| `test_character_gen.py` | Prompt templates, anchor generation (mocked backend) |
| `test_direction_gen.py` | Direction prompts, generation (mocked backend) |
| `test_pose_gen.py` | All 9 presets, pose board generation (mocked backend) |
| `test_frame_recovery.py` | Chroma mask, frame extraction, edge cases |
| `test_frame_align.py` | Alignment, anchoring, clamping |
| `test_spritesheet.py` | Packing, manifest, GIF, edge cases |
| `test_pipeline_integration.py` | Full end-to-end pipeline |
| `test_gui.py` | All GUI components (offscreen) |

### Running Specific Tests

```bash
pytest tests/test_pixel_snap.py -v          # Pixel snap tests only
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
│   │   ├── character_gen.py     # South anchor generation
│   │   ├── direction_gen.py     # NSEW directional variants
│   │   ├── pose_gen.py          # Pose board generation
│   │   ├── frame_recovery.py    # Chroma-key frame extraction
│   │   ├── frame_align.py       # Foot-baseline anchoring
│   │   └── spritesheet.py       # Sheet packing + manifest + GIF
│   └── gui/
│       ├── main_window.py       # Main window with 3 tabs
│       ├── character_panel.py   # Tab 1: Character Creator
│       ├── animation_panel.py   # Tab 2: Animation Studio
│       ├── spritesheet_panel.py # Tab 3: Sprite Sheet Builder
│       ├── preview_widget.py    # Image preview canvas
│       ├── settings_dialog.py   # Backend connection settings
│       ├── palette.py           # Dark theme colors + stylesheet
│       └── error_handler.py     # Error/warning message boxes
├── tests/                       # 175 tests
├── install.bat                  # Windows installer
├── run.bat                      # Windows launcher
├── pyproject.toml               # Project metadata
├── requirements.txt             # Python dependencies
└── .gitignore
```

## Architecture

```
Text Description ──→ SD API (txt2img) ──→ Raw Anchor Image
                                               │
                                          Pixel Snap (K-means + edge gradient)
                                               │
                                          Snapped Anchor
                                               │
                                    ┌──────────┼──────────┐
                                    │          │          │
                                 East       West       North
                              (img2img)   (img2img)   (img2img)

Snapped Anchor ──→ SD API (img2img × N) ──→ Pose Boards (2048×1536)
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

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE) for details.
