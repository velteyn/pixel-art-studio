## 1. ControlNet API Layer

- [x] 1.1 Change `controlnet` parameter type from `dict | None` to `list[dict] | None` in `api/base.py` (both txt2img and img2img abstract methods)
- [x] 1.2 Update `api/webui_client.py` txt2img to accept and send list of ControlNet units in `alwayson_scripts.controlnet.args`
- [x] 1.3 Add `controlnet: list[dict] | None = None` parameter to `api/webui_client.py` img2img, send in payload same as txt2img
- [x] 1.4 Update `api/comfyui_client.py` img2img to accept and forward controlnet parameter (even if ComfyUI doesn't support it yet)
- [x] 1.5 Write tests for multi-unit ControlNet payload construction

## 2. ControlNet Engine

- [x] 2.1 Create `pipeline/controlnet_engine.py` with `build_openpose_unit(image_b64, weight)` function
- [x] 2.2 Add `build_depth_unit(image_b64, weight)` function
- [x] 2.3 Add `build_reference_unit(image_b64, weight)` function (module="reference_adain+attn", model="None")
- [x] 2.4 Add `process_reference_image(image: Image.Image) -> str` function (remove_bg → crop → resize 480px → center-paste 512x512 → base64)
- [x] 2.5 Add `async generate_with_controlnet(backend, prompt, ..., controlnet_units, checkpoint, ...)` high-level function
- [x] 2.6 Add ControlNet availability check function (list models, verify required models exist)
- [x] 2.7 Write unit tests for all engine functions

## 3. Direction Generation with ControlNet

- [x] 3.1 Update `pipeline/direction_gen.py` to use controlnet_engine for direction generation
- [x] 3.2 For each direction (east/west/north): use snapped anchor as Reference ControlNet input
- [x] 3.3 Add fallback: if ControlNet unavailable, fall back to pure img2img with warning
- [x] 3.4 Pass ControlNet weight parameters through from GUI
- [x] 3.5 Write tests for direction generation with ControlNet

## 4. Animation Generation with ControlNet

- [x] 4.1 Update `pipeline/pose_gen.py` to use controlnet_engine for frame generation
- [x] 4.2 Frame 1: use OpenPose + Depth ControlNet (no Reference), save as reference for subsequent frames
- [x] 4.3 Frames 2-N: use OpenPose + Depth + Reference ControlNet (Reference = frame 1)
- [x] 4.4 Handle missing pose frames: detect missing frames, generate placeholders, continue generation
- [x] 4.5 Pass ControlNet weight parameters through from GUI
- [x] 4.6 Write tests for animation generation with ControlNet

## 5. Pose Asset Library

- [x] 5.1 Create `pipeline/pose_asset_library.py` with `PoseRegistry` class
- [x] 5.2 Implement directory scanning: scan `poses/<action>/openpose/` and `poses/<action>/depth/` for frame files
- [x] 5.3 Implement `get_available_actions()` → list of (action_name, op_frame_count, dp_frame_count)
- [x] 5.4 Implement `get_frame_paths(action, frame_type)` → list of Path for openpose or depth frames
- [x] 5.5 Implement placeholder generation: `generate_placeholder(action, frame_index)` → 512x512 RGBA with text label
- [x] 5.6 Bundle premade pose sprite sheets from anim_workshop into `poses/` directory structure
- [x] 5.7 Write tests for registry scanning, frame lookup, and placeholder generation

## 6. Enhanced Importer

- [x] 6.1 Update `gui/import_poses_dialog.py` to support anim_workshop directory import mode
- [x] 6.2 Add auto-detection of paired OpenPose+Depth files (same name, different suffix)
- [x] 6.3 Add option to import from anim_workshop `poses/ControlnetReferences/` directly
- [x] 6.4 Validate imported frames match expected naming convention (`frame_NNNN.png`)
- [x] 6.5 Write tests for enhanced importer

## 7. Mixel Fix Integration

- [x] 7.1 Create `pipeline/mixel_fix.py` with `apply_pixel_art_extension(image, backend_url)` function
- [x] 7.2 Implement sd-webui-pixelart extension detection (check extension list on connect)
- [x] 7.3 Add GUI indicator for pixelart extension availability in status area
- [x] 7.4 Add user choice between local pixel_snap and extension post-processing
- [x] 7.5 Make palette quantization mandatory: add quantize step after all generation
- [x] 7.6 Add configurable dithering option (Floyd-Steinberg on/off)
- [x] 7.7 Write tests for mixel fix pipeline

## 8. GUI Integration

- [x] 8.1 Add ControlNet weight sliders to character panel (OpenPose, Depth, Reference weights)
- [x] 8.2 Add ControlNet weight sliders to animation panel
- [x] 8.3 Update character panel to pass ControlNet parameters through to direction_gen
- [x] 8.4 Update animation panel to pass ControlNet parameters through to pose_gen
- [x] 8.5 Show ControlNet model availability status in GUI on connect
- [x] 8.6 Show pose asset availability per action in animation panel action list

## 9. Tests & Cleanup

- [x] 9.1 Run full test suite, ensure all new + existing tests pass
- [x] 9.2 Update README.md with new capabilities and ControlNet setup instructions
- [x] 9.3 Update CONTEXT.md with new architecture details
