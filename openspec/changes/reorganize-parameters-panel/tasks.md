## 1. GUI Layout — Character Panel

- [x] 1.1 Replace `QFormLayout` Parameters group with `QGridLayout` (3×3)
- [x] 1.2 Add Sampler QComboBox (euler, dpmpp_2m, ddim, dpmpp_sde, uni_pc)
- [x] 1.3 Add Clip Skip QSpinBox (1–5, default 1)
- [x] 1.4 Add Colors QSpinBox (2–256, default 32) — exposed k_colors
- [x] 1.5 Add Denoise QDoubleSpinBox (0.10–1.00, default 0.65)
- [x] 1.6 Add Width QSpinBox (64–2048, default 1024)
- [x] 1.7 Add Height QSpinBox (64–2048, default 1024)
- [x] 1.8 Add tooltips to all 9 parameter widgets

## 2. GUI Layout — Animation Panel

- [x] 2.1 Replace `QFormLayout` Parameters group with `QGridLayout` (3×3)
- [x] 2.2 Add Sampler, Clip Skip, Colors, Width, Height widgets (same as character panel)
- [x] 2.3 Set Animation-specific defaults: Width=2048, Height=1536, Denoise=0.70
- [x] 2.4 Add tooltips to all 9 parameter widgets

## 3. Pipeline — character_gen.py

- [x] 3.1 Add `steps`, `cfg_scale`, `sampler`, `clip_skip` kwargs to `generate_anchor`
- [x] 3.2 Forward `steps`, `cfg_scale` to `backend.txt2img()`
- [x] 3.3 Forward `sampler` as `sampler_name` in txt2img payload
- [x] 3.4 Forward `clip_skip` in txt2img payload

## 4. Pipeline — direction_gen.py

- [x] 4.1 Add `strength`, `steps`, `cfg_scale`, `sampler`, `clip_skip` kwargs to `generate_directions`
- [x] 4.2 Replace hardcoded `strength=0.65` with parameter
- [x] 4.3 Forward all new params to `backend.img2img()`

## 5. Pipeline — pose_gen.py

- [x] 5.1 Add `strength`, `steps`, `cfg_scale`, `sampler`, `clip_skip`, `canvas_w`, `canvas_h` kwargs
- [x] 5.2 Replace hardcoded `strength=0.70` and `canvas_w=2048, canvas_h=1536` with parameters
- [x] 5.3 Forward all new params to `backend.img2img()`

## 6. API Clients

- [x] 6.1 `webui_client.py` — add `sampler_name` to txt2img/img2img payload when provided
- [x] 6.2 `webui_client.py` — add `override_settings.CLIP_stop_at_last_layers` when clip_skip > 1
- [x] 6.3 `comfyui_client.py` — use `sampler_name` parameter in KSampler node instead of hardcoded "euler"
- [x] 6.4 `comfyui_client.py` — add CLIPSetLastLayer node when clip_skip > 1

## 7. GUI Panel — Parameter Threading

- [x] 7.1 `CharacterPanel._on_generate` — read all 9 widgets, pass to `generate_anchor`
- [x] 7.2 `CharacterPanel._on_generate_directions` — read all widgets, pass to `generate_directions`
- [x] 7.3 `AnimationPanel._on_generate` — read all 9 widgets, pass to `generate_pose_boards`
- [x] 7.4 `CharacterPanel._on_snap` / `SnapWorker` — pass Colors widget value to `pixel_snap_image`
- [x] 7.5 `AnimationPanel._on_snap_all` / `SnapAllWorker` — pass Colors widget value to `pixel_snap_image`

## 8. Error Hints

- [x] 8.1 Add hint logic to `_on_snap_error` / `_on_snap_all_error` for OOM errors (suggest reducing Colors)
- [x] 8.2 Add hint logic to `_on_error` for "No image generated" (suggest Steps/Sampler)
- [x] 8.3 Add hint logic for timeout errors (suggest reducing Steps/dimensions)

## 9. Tests

- [x] 9.1 Update `test_character_gen.py` — test new kwargs are passed through
- [x] 9.2 Update `test_direction_gen.py` — test strength param replaces hardcoded value
- [x] 9.3 Update `test_pose_gen.py` — test strength and canvas size params
- [x] 9.4 Update `test_gui.py` — test new widgets exist on both panels
- [x] 9.5 Update `test_webui_client.py` — test sampler and clip_skip in payload
- [x] 9.6 Update `test_comfyui_client.py` — test sampler in workflow and clip_skip node
