# pipeline-config

## Purpose

Thread user-configurable parameters through the pipeline functions instead of using hardcoded values. All changes are backward-compatible — existing callers that don't pass new kwargs get the same defaults.

## Requirements

### character_gen.py

`generate_anchor` SHALL accept additional kwargs:

```python
async def generate_anchor(
    backend, character_description, output_dir,
    checkpoint=None, loras=None, seed=-1,
    width=1024, height=1024,
    steps=30, cfg_scale=7.0,         # NEW
    sampler="euler", clip_skip=1,     # NEW
):
```

- `steps` and `cfg_scale` SHALL be passed to `backend.txt2img()`.
- `sampler` SHALL be passed in the txt2img payload as `"sampler_name"`.
- `clip_skip` SHALL be passed via `"override_settings": {"CLIP_stop_at_last_layers": clip_skip}` (WebUI) or a CLIPSetLastLayer node (ComfyUI).

### direction_gen.py

`generate_directions` SHALL accept additional kwargs:

```python
async def generate_directions(
    backend, anchor_image, output_dir,
    checkpoint=None, loras=None, seed=-1,
    strength=0.65,                    # NEW (was hardcoded)
    steps=30, cfg_scale=7.0,         # NEW
    sampler="euler", clip_skip=1,     # NEW
):
```

- `strength` SHALL replace the hardcoded `0.65`.
- All new params forwarded to `backend.img2img()`.

### pose_gen.py

`generate_pose_boards` SHALL accept additional kwargs:

```python
async def generate_pose_boards(
    backend, anchor_image, output_dir,
    actions=None, checkpoint=None, loras=None, seed=-1,
    strength=0.70,                    # NEW (was hardcoded)
    steps=30, cfg_scale=7.0,         # NEW
    sampler="euler", clip_skip=1,     # NEW
    canvas_w=2048, canvas_h=1536,     # NEW (was hardcoded)
):
```

- `strength` SHALL replace the hardcoded `0.70`.
- `canvas_w` and `canvas_h` SHALL replace the hardcoded `2048×1536`.
- All new params forwarded to `backend.img2img()`.

### pixel_snap.py

`pixel_snap_image` SHALL accept `k_colors` as an explicit parameter (already does, but default changes from implicit to documented):

```python
def pixel_snap_image(
    image, k_colors=32,
    target_size=(1024, 1024),
):
```

No signature change needed — already correct. Just ensure it's called with the user's value.

### WebUI Client

`txt2img` and `img2img` SHALL forward `sampler` and `clip_skip`:

- Add `sampler_name` to payload dict when provided.
- Add `override_settings.CLIP_stop_at_last_layers` to payload when `clip_skip > 1`.

### ComfyUI Client

`_build_txt2img_workflow` and `_build_img2img_workflow` SHALL:
- Use the provided `sampler_name` in the KSampler node instead of hardcoded `"euler"`.
- When `clip_skip > 1`, insert a `CLIPSetLastLayer` node between checkpoint CLIP output and text encoder.

### GUI Panel Threading

Both `CharacterPanel._on_generate` and `AnimationPanel._on_generate` SHALL read all 9 parameter widgets and pass them to the pipeline functions.

`CharacterPanel._on_snap` and `AnimationPanel._on_snap_all` SHALL pass the Colors widget value to `pixel_snap_image()`.

## Error Hints

When pipeline operations fail, error messages SHALL include contextual hints:

| Error context | Hint template |
|---------------|---------------|
| OOM in pixel_snap | "Try reducing Colors (currently {k} → try {k//2})" |
| OOM in generation | "Try reducing Width/Height or Steps" |
| "No image generated" | "Try increasing Steps or changing Sampler" |
| Timeout | "Try reducing Steps or image dimensions" |

Hints are appended to the error message string, not shown as separate dialogs.
