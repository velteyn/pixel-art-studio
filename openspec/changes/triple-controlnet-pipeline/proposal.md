## Why

The current direction generation uses blind img2img — it relies entirely on the model to rotate the character, producing inconsistent results. The animation pipeline generates pose boards as flat images with no structural guidance, leading to frame-to-frame drift and mixels. Meanwhile, the anim_workshop project already has a working triple-ControlNet pipeline (OpenPose + Depth + Reference) that produces consistent, structurally constrained character poses — but it's a separate Gradio app with no integration into pixel_studio. The pose reference assets (sprite sheets for run, walk, idle, jump, roll, combat actions) are scattered across the anim_workshop directory and need to be imported into pixel_studio as first-class assets. Additionally, the `sd-webui-pixelart` extension is installed but unused — it provides a post-processing pipeline (downscale → quantize → upscale) that can fix mixels as a complementary step to pixel_snap.

## What Changes

- **Triple-ControlNet generation**: Both direction generation and animation frame generation will use OpenPose + Depth + Reference ControlNet (when available), matching the proven anim_workshop approach. Frame 1 uses OpenPose + Depth only; frames 2+ add Reference ControlNet (reference_adain+attn) for identity preservation.
- **Pose asset library**: Premade pose sprite sheets (run, walk, idle, jump, roll, punch, kick, hit, drinking, fullcombat) will be bundled with the project. The existing importer tool (`Import Poses`) will be enhanced to also import from the anim_workshop `poses/ControlnetReferences/` directory.
- **Missing pose placeholders**: The pipeline will track which poses are available for each action. When a pose is missing, a placeholder frame will be generated (blank or text-labeled) instead of failing — the user can manually create it later.
- **Anchor-referenced generation**: All poses will reference the first-created anchor image (the snapped south-facing character) via Reference ControlNet, ensuring character identity consistency across all directions and animations.
- **Mixel fix via sd-webui-pixelart**: The `sd-webui-pixelart` extension's post-processing will be integrated as an optional step after generation, offering palette quantization and pixel-art-aware downscale/upscale as an alternative or complement to pixel_snap.
- **ControlNet on img2img**: The `img2img` method will support ControlNet payloads (currently only `txt2img` does), enabling direction generation with OpenPose conditioning.
- **Palette is mandatory**: All generated outputs will go through palette quantization (either via pixel_snap or the sd-webui-pixelart extension) — no raw AI output is used directly.

## Capabilities

### New Capabilities
- `controlnet-pipeline`: Triple-ControlNet generation engine — OpenPose + Depth + Reference conditioning for both txt2img and img2img, with per-unit weight control, pixel_perfect mode, and reference image processing.
- `pose-asset-library`: Bundled pose sprite sheets, asset registry (tracks available/missing poses per action), placeholder generation for missing poses, and enhanced importer that can pull from anim_workshop's reference directory.
- `mixel-fix`: Post-generation pixel-art correction pipeline integrating the sd-webui-pixelart extension's palette quantization, optional dithering, and pixel_snap's edge-gradient grid recovery.

### Modified Capabilities
- `backend-api`: img2img method gains ControlNet support (list of ControlNet units), matching the existing txt2img ControlNet capability.

## Impact

- **Code**: `api/base.py`, `api/webui_client.py`, `api/comfyui_client.py` (ControlNet on img2img), `pipeline/direction_gen.py` (triple-ControlNet), `pipeline/pose_gen.py` (triple-ControlNet), new `pipeline/controlnet_engine.py`, new `pipeline/pose_asset_library.py`, new `pipeline/mixel_fix.py`.
- **GUI**: `gui/import_poses_dialog.py` (enhanced importer), `gui/character_panel.py` (ControlNet settings), `gui/animation_panel.py` (ControlNet settings).
- **Dependencies**: scipy already added. No new dependencies required.
- **Assets**: `poses/` directory will contain bundled sprite sheets organized by action (run/, walk/, idle/, etc.) with openpose/ and depth/ subfolders.
- **Models**: Requires `control_v11p_sd15_openpose.pth` and `control_v11f1p_sd15_depth.pth` (already installed in the SD WebUI models directory). The `reference_adain+attn` module is model-free (built into sd-webui-controlnet extension).
