## Why

Key generation and pixel-snap parameters are either hidden behind hardcoded values or missing entirely. The current Parameters panel only shows 3 fields (Seed, Steps, CFG Scale) in a vertical list, wasting screen space. Meanwhile, critical parameters like pixel-sart color count (`k_colors=32`), sampler, clip skip, denoise strength, and image dimensions are inaccessible — users hit OOM errors or bad output with no way to adjust the cause. A compact 3×3 grid layout exposes all 9 key parameters on one row, and contextual error hints guide users to the right parameter when something fails.

## What Changes

- Reorganize both Character Panel and Animation Panel parameters into a 3×3 grid layout (3 rows × 3 columns).
- Expose 6 new user-configurable parameters: Sampler, Clip Skip, Colors (k_colors), Denoise Strength, Width, Height.
- Thread all new parameters through the pipeline (generate_anchor, generate_directions, generate_pose_boards, pixel_snap_image).
- Add contextual error hints — when pixel snap or generation fails, show which parameter to adjust and a suggested value.
- Replace hardcoded values (`k_colors=32`, `sampler="euler"`, `strength=0.65/0.70`, `width=1024`, `height=1024`) with user-controlled defaults.

## Capabilities

### New Capabilities
- `parameter-grid`: 3×3 parameter grid layout for both panels, with tooltips explaining each parameter and sensible defaults
- `pipeline-config`: All pipeline functions accept parameters via kwargs instead of hardcoded values, with validation and error hints

### Modified Capabilities
- `error-handling`: Extend error messages with contextual hints ("Try reducing Colors (currently 32 → try 16)") when failures are parameter-related

## Impact

- **Code**: `character_panel.py`, `animation_panel.py` (UI layout), `character_gen.py`, `direction_gen.py`, `pose_gen.py`, `pixel_snap.py` (parameter threading), `error_handler.py` (hint display)
- **No new dependencies** — only reorganizing existing widgets and threading existing parameters
- **Risk**: Low — additive parameter exposure; defaults match current hardcoded values so existing behavior is preserved
