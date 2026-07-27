## Context

Pixel Art Studio generates pixel art characters via SD WebUI/ComfyUI APIs. The pipeline has several stages (anchor gen → pixel snap → directions → poses → frame recovery → alignment), each with configurable parameters. Currently, most parameters are hardcoded:

| Parameter | Hardcoded value | Location |
|-----------|----------------|----------|
| k_colors | 32 | pixel_snap.py |
| sampler | "euler" | comfyui_client.py |
| clip_skip | not set (default 1) | both clients |
| denoise (directions) | 0.65 | direction_gen.py |
| denoise (poses) | 0.70 | pose_gen.py |
| anchor width/height | 1024×1024 | character_gen.py |
| pose board size | 2048×1536 | pose_gen.py |

Users who get OOM errors, bad color quantization, or wrong denoise levels have no way to fix it without editing source code.

## Goals / Non-Goals

**Goals:**
- Expose 9 parameters in a 3×3 grid on both panels.
- All pipeline functions accept parameters via kwargs with backward-compatible defaults.
- Contextual error hints tell users which parameter to adjust.
- Layout is compact enough to fit in the existing panel height without scrolling.

**Non-Goals:**
- Advanced sampler configuration (steps scheduler, CFG schedule) — too complex for this iteration.
- Per-action parameter overrides — all actions share the same parameters.
- Parameter presets / profiles — save for a later change.
- Changing the BackEnd abstract interface.

## Decisions

### 1. 3×3 Grid Layout

Use `QGridLayout` with 3 rows × 3 columns inside the existing Parameters `QGroupBox`:

```
Row 1 (Generation):   Seed | Steps | CFG Scale
Row 2 (Model/Snap):   Sampler | Clip Skip | Colors
Row 3 (Output):       Denoise | Width | Height
```

**Rationale**: Grouping by concern (generation → model/snap → output) makes the panel scannable. The 3×3 grid uses horizontal space efficiently and fits in a ~150px tall group box.

**Alternatives considered:**
- Tabbed parameters (too many clicks to find a setting)
- Collapsible sections (adds complexity, hides important params)
- Single column (wastes horizontal space, requires scrolling)

### 2. Parameter Names and Ranges

| Widget | Label | Type | Range | Default | Step |
|--------|-------|------|-------|---------|------|
| Seed | Seed | QSpinBox | -1 to 999999999 | -1 (Random) | 1 |
| Steps | Steps | QSpinBox | 1 to 150 | 30 | 1 |
| CFG Scale | CFG | QSpinBox | 1 to 30 | 7 | 1 |
| Sampler | Sampler | QComboBox | euler, dpmpp_2m, ddim, dpmpp_sde, uni_pc | euler | — |
| Clip Skip | Clip Skip | QSpinBox | 1 to 5 | 1 | 1 |
| Colors | Colors | QSpinBox | 2 to 256 | 32 | 1 |
| Denoise | Denoise | QDoubleSpinBox | 0.10 to 1.00 | 0.70 | 0.05 |
| Width | Width | QSpinBox | 64 to 2048 | 1024 | 64 |
| Height | Height | QSpinBox | 64 to 2048 | 1024 | 64 |

**Panel-specific defaults:**
- Character Panel: Width=1024, Height=1024, Denoise=0.65 (for directions)
- Animation Panel: Width=2048, Height=1536, Denoise=0.70 (for poses)

### 3. Parameter Threading

All pipeline functions will accept `**kwargs` for new parameters with backward-compatible defaults:

```python
async def generate_anchor(
    backend, character_description, output_dir,
    checkpoint=None, loras=None, seed=-1,
    width=1024, height=1024, steps=30, cfg_scale=7.0,
    sampler="euler", clip_skip=1,  # NEW
):
```

```python
def pixel_snap_image(
    image, k_colors=32,  # was hardcoded, now explicit param
    target_size=(1024, 1024),
):
```

The GUI panels pass their widget values through to these functions. No signature changes to `BackEnd` abstract interface — sampler and clip_skip are passed in the `txt2img`/`img2img` payload dicts.

### 4. Contextual Error Hints

When `pixel_snap_image` raises OOM, the error handler shows:

```
Pixel Snap Failed — Unable to allocate memory for k_colors=32

Hint: Try reducing Colors (32 → 16) or reducing image dimensions.
```

Implementation: catch specific errors in `_on_snap_error` / `_on_snap_all_error` and append parameter-specific hints based on the error type:

| Error pattern | Hint |
|---------------|------|
| OOM / allocation | "Try reducing Colors (currently {k} → try {k//2})" |
| "No image generated" | "Try increasing Steps or changing Sampler" |
| Timeout | "Try reducing Steps or image Width×Height" |

### 5. Sampler Integration

- **WebUI**: Pass `"sampler_name"` in the txt2img/img2img payload dict. WebUI accepts: `euler`, `dpmpp_2m`, `ddim`, `dpmpp_sde`, `uni_pc`, etc.
- **ComfyUI**: Pass `"sampler_name"` in the KSampler node's `sampler_name` field. Same sampler names work.

Both clients already accept arbitrary payload dicts — sampler is just a new key.

### 6. Clip Skip Integration

- **WebUI**: Pass `"override_settings": {"CLIP_stop_at_last_layers": clip_skip}` in the payload.
- **ComfyUI**: Add a `"CLIPSetLastLayer"` node wired between the checkpoint loader's CLIP output and the text encoder.

## Risks / Trade-offs

| Risk | Mitigation |
|------|------------|
| Too many parameters overwhelm new users | Sensible defaults match current hardcoded values; all widgets have tooltips |
| Sampler names differ between backends | Use the intersection of supported names; both WebUI and ComfyUI share the common set |
| Clip skip node adds ComfyUI workflow complexity | Only add the node when clip_skip > 1; skip it otherwise |
| Error hints may not cover all failure modes | Fall back to generic error message; hints are best-effort |
