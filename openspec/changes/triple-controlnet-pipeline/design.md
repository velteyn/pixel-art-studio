## Context

The pixel-art-studio project generates pixel art character sprites and animation frames using SD WebUI/ComfyUI backends. Currently:

- **Direction generation** (`direction_gen.py`) uses blind img2img — no structural guidance, relying on the model to rotate the character. Results are inconsistent.
- **Animation generation** (`pose_gen.py`) generates pose boards as flat img2img images — no per-frame structural conditioning, leading to frame drift.
- **anim_workshop** (separate Gradio app) has a proven triple-ControlNet pipeline (OpenPose + Depth + Reference) that produces consistent, structurally constrained character animation. It works but is isolated.
- The `sd-webui-pixelart` extension is installed in the WebUI but unused by pixel_studio.
- Pose reference assets (sprite sheets) are scattered in `anim_workshop/poses/ControlnetReferences/` and not part of pixel_studio.
- `img2img` in the API clients has no ControlNet support — only `txt2img` does.

The goal is to bring the proven anim_workshop approach into pixel_studio, bundle the pose assets, and integrate the pixelart extension for mixel correction.

## Goals / Non-Goals

**Goals:**
- Port the triple-ControlNet generation engine from anim_workshop to pixel_studio
- Support ControlNet on both txt2img and img2img
- Bundle pose sprite sheets as first-class assets with an importer tool
- Track pose availability per action and generate placeholders for missing frames
- Integrate sd-webui-pixelart extension as optional mixel fix
- Ensure palette quantization is mandatory on all outputs
- All generated poses reference the snapped anchor for identity consistency

**Non-Goals:**
- Porting the 3D animation pipeline (Trellis2 + UniRig + HY-Motion) — that's a separate effort
- Building a custom ControlNet model — we use the existing sd15 models
- Supporting SDXL ControlNet models (thibaud_xl_openpose, diffusers_xl_*) — the pixel art checkpoint is sd1.5
- Replacing the existing pixel_snap implementation — it stays as the primary mixel fix
- Modifying the anim_workshop project — it remains a standalone tool

## Decisions

### D1: ControlNet payload as list[dict] (not dict)

**Decision:** Change the `controlnet` parameter type from `dict | None` to `list[dict] | None` on both `txt2img` and `img2img`.

**Rationale:** The anim_workshop sends 2-3 ControlNet units per call as a list. A single dict can't represent multiple units. The A1111 API expects `alwayson_scripts.controlnet.args` to be a list.

**Alternatives considered:**
- Keep `dict | None` and wrap in a list internally — rejected because it conflates single-unit and multi-unit usage
- Use a `ControlNetUnit` dataclass — adds complexity without benefit since the payload is just dicts

### D2: New module `pipeline/controlnet_engine.py`

**Decision:** Create a dedicated engine module that builds ControlNet payloads, processes reference images, and provides high-level functions like `generate_with_controlnet()`.

**Rationale:** The ControlNet logic is shared across direction_gen, pose_gen, and future uses. Centralizing it avoids duplication and makes the payload structure testable.

**Structure:**
```python
# pipeline/controlnet_engine.py
def build_openpose_unit(image_b64: str, weight: float = 1.0) -> dict
def build_depth_unit(image_b64: str, weight: float = 0.4) -> dict
def build_reference_unit(image_b64: str, weight: float = 0.8) -> dict
def process_reference_image(image: Image.Image) -> str  # returns base64
async def generate_with_controlnet(
    backend, prompt, negative_prompt, controlnet_units: list[dict],
    checkpoint, loras, seed, steps, cfg_scale, ...
) -> ImageResult
```

### D3: Pose asset library as `poses/<action>/` directories

**Decision:** Store pose assets in `poses/<action>/openpose/` and `poses/<action>/depth/` with `frame_NNNN.png` naming.

**Rationale:** Matches the anim_workshop sliced output structure. The importer already produces this layout. Directory scanning makes the registry trivial — just check which directories exist and have frames.

**Alternatives considered:**
- Single JSON manifest file — rejected because it requires manual maintenance
- Database — overkill for a local desktop app

### D4: Placeholder frames for missing poses

**Decision:** Generate 512x512 RGBA placeholder images with text labels when frames are missing.

**Rationale:** Allows the pipeline to run end-to-end even with incomplete assets. The user can see exactly what's missing and replace placeholders manually. The placeholder is clearly labeled so it won't be mistaken for real output.

### D5: pixel_snap remains primary, sd-webui-pixelart is optional

**Decision:** Keep `pixel_snap.py` (edge-gradient grid recovery) as the primary mixel fix. Offer the sd-webui-pixelart extension as an alternative for users who prefer its approach.

**Rationale:** pixel_snap is local (no backend needed), already implemented, and handles the grid recovery problem that the extension doesn't. The extension offers palette quantization and dithering which are complementary. Both can coexist.

### D6: Reference image processing ported from anim_workshop

**Decision:** Port the reference image processing logic from anim_workshop's `generator.py` (remove_bg → crop → resize → center-paste → base64 encode).

**Rationale:** This is a proven approach that works well with the reference_adain+attn module. The center-paste onto a 512x512 canvas ensures consistent input dimensions for the Reference ControlNet.

## Risks / Trade-offs

**[Risk] ControlNet models may not be installed** → Mitigation: Check for models at connection time, fall back to pure img2img with a warning. The spec requires graceful fallback.

**[Risk] Reference ControlNet (reference_adain+attn) may not be available on all backends** → Mitigation: ComfyUI doesn't have this module. Fall back to OpenPose + Depth only on ComfyUI.

**[Risk] Bundled pose assets increase repo size** → Mitigation: Sprite sheets are small (1024x1024 PNGs, ~100KB each). Total for 10 actions × 2 (openpose+depth) = ~2MB. Acceptable.

**[Risk] Placeholder frames may confuse users** → Mitigation: Clear text labels on placeholders, status bar warnings, and the action list shows frame counts.

**[Trade-off] List vs dict for ControlNet parameter** → Using list is more flexible but breaks backward compatibility with any code passing a single dict. Mitigated by the fact that the current `controlnet` parameter is only used in one place (txt2img in webui_client.py) and can be updated.

## Migration Plan

1. Update `base.py` abstract interface: change `controlnet: dict | None` to `controlnet: list[dict] | None` on both txt2img and img2img
2. Update `webui_client.py` and `comfyui_client.py` to accept list of ControlNet units
3. Create `pipeline/controlnet_engine.py` with payload builders and high-level generation function
4. Create `pipeline/pose_asset_library.py` with registry and placeholder generation
5. Create `pipeline/mixel_fix.py` with sd-webui-pixelart integration
6. Update `direction_gen.py` and `pose_gen.py` to use the new engine
7. Bundle pose assets in `poses/` directory
8. Enhance `import_poses_dialog.py` with anim_workshop directory support
9. Update GUI panels with ControlNet weight controls

## Open Questions

- Should the ControlNet weights be exposed in the GUI parameter grid, or kept as internal defaults?
- Should the importer auto-detect anim_workshop installation path, or require the user to browse to it?
- Should we support custom user-provided palettes via Lospec palette images (the sd-webui-pixelart extension supports this)?
