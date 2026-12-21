## MODIFIED Requirements

### Requirement: South-facing anchor generation
The system SHALL generate a single south-facing (front-facing) pixel art character anchor using a concise Inzaniak-style pipeline: first-pass `txt2img` on a portrait canvas (default `384x768`), followed by a detail pass — 2.5× Lanczos upscale → `img2img` at denoise 0.5 with the same seed/prompt — then shrink to 1.25× the requested size (default `480x960`) so the final pixel grid lands on an integer native resolution (`120x240`). The prompt SHALL stay concise enough to fit SD1.5's 77-token CLIP window.

#### Scenario: Generate anchor from description
- **WHEN** the user provides a character description and triggers anchor generation
- **THEN** the system SHALL call `txt2img` with the south anchor prompt template, substituting the character description and canvas size
- **AND** SHALL resolve `seed = -1` to one random 32-bit seed used for both passes
- **AND** SHALL call `img2img` on a `2.5×` Lanczos upscale of the first pass (`strength = 0.5`, same prompt/negative/seed/loras)
- **AND** SHALL save the final resized image as `south-anchor-raw.png` in `output/characters/`
- **AND** SHALL return the generated `PIL.Image.Image`

#### Scenario: Empty description rejected
- **WHEN** the user triggers generation with an empty character description
- **THEN** the system SHALL show a warning and not proceed with generation

### Requirement: Prompt template structure
The south anchor prompt SHALL be concise and instruct the model to produce:
- Exactly one full-body character using Danbooru-style subject tags (`1boy, solo, male focus` by default; `1girl, solo, female focus` when the description contains a female keyword)
- A full-body front-facing 2D game sprite of the character, centered, head to feet, generous margin, standing, sized by `{canvas_size}` (default `384x768`)
- Flat solid green background, `#00FF00`, no shadow, no scenery
- Equipment rule: when `held_item` is given, `holding <held_item> naturally in hand`; otherwise `empty hands, bare hands, arms at sides`
- No chunky pixel-art style modifiers (the pixel checkpoint + LoRA already handle style; long style paragraphs dilute prompt adherence and get truncated by CLIP)

#### Scenario: Prompt includes character description
- **WHEN** a character description is provided
- **THEN** the prompt SHALL interpolate the description into the character identity section
- **AND** SHALL select `1boy`/`1girl` subject tags from the description
- **AND** SHALL fill the `{equipment_rule}` placeholder via `_equipment_rule(held_item)`
- **AND** SHALL fill `{canvas_size}` with `{width}x{height}` (e.g. `384x768`)

#### Scenario: Inzaniak-style GUI defaults
- **WHEN** the Character Creator panel is opened
- **THEN** Width/Height SHALL default to `384`/`768` (portrait 1:2), Steps `25`, CFG `7`, sampler `dpmpp_2m`, colors `16`
- **AND** LoRA selections SHALL apply at weight `1.0`
- **AND** ComfyUI KSampler SHALL use scheduler `karras`
- **AND** higher resolutions (e.g. `1024x1024`) SHALL remain possible via the spin boxes but are not the default because they weaken prompt adherence and cause duplicate/ugly figures

#### Scenario: Held item opt-in (Character Description checkbox)
- **WHEN** the GUI "Held item / weapon:" checkbox is unchecked (default)
- **THEN** the text field SHALL be disabled and `generate_anchor(..., held_item=None)` SHALL use the empty-hands rule
- **AND** held-weapon mentions in the character description (e.g. `with m16 rifle`, `, and a round shield`) SHALL be stripped so they cannot make the model draw an item
- **WHEN** the checkbox is checked and text entered (e.g. `m16 rifle`)
- **THEN** the text field SHALL be enabled and the prompt SHALL include `holding m16 rifle naturally in hand`

### Requirement: Negative prompt
The system SHALL use a concise negative prompt (within CLIP's 77-token window) that excludes: lowres, bad anatomy, bad hands, blurry, photorealistic, 3D, soft edges, text, watermark, complex background, shadow, scenery, multiple characters, 2girls, 2boys, group, duo, couple, extra limbs, cropped, sprite sheet, collage. When no held item is opted in, the negative prompt SHALL additionally include weapon, gun, rifle, sword, shield, staff, prop, and holding object near the start so it is not truncated.

#### Scenario: Negative prompt applied
- **WHEN** anchor generation is triggered
- **THEN** the negative prompt SHALL be passed to the backend alongside the positive prompt

### Requirement: Configurable generation parameters
`generate_anchor` SHALL accept `checkpoint`, `loras`, `seed`, `width`, `height`, `steps`, `cfg_scale`, `sampler`, `clip_skip`, `held_item`, `detail_pass`, `detail_strength`, `detail_upscale`, and `final_upscale` kwargs with defaults (width/height default 384×768, steps 25, CFG 7.0, sampler `dpmpp_2m`, detail pass enabled at denoise 0.5 with 2.5× upscale and 1.25× final size).

#### Scenario: Custom parameters passed through
- **WHEN** generation is triggered with custom steps, CFG, sampler, or clip_skip values
- **THEN** those values SHALL be forwarded to the backend's `txt2img` and detail-pass `img2img` calls

### Requirement: Directional variants (east / west / north)
`generate_directions` SHALL produce genuinely different facing directions from the snapped anchor using concise prompts (under the CLIP token window) that include the character description/equipment rule. The transparent anchor SHALL be flattened onto `#00FF00` green before `img2img` so VAEEncode does not see black. A side profile SHALL be generated once with neutral "from side, side view, profile" tags at strength 0.95 (or `side_strength`), then mirror-flipped horizontally to produce the opposite direction; the visible-face side determines west (screen-left) vs east (screen-right). A back view SHALL be generated with "facing away, from behind, back view, seen from back" at the GUI denoise strength (default 0.80), CFG 7, `dpmpp_2m` + `karras`, LoRA weight 1.0. Results SHALL be saved as `output/characters/directions/{east,west,north}-anchor-raw.png` and shown in the direction previews.

#### Scenario: Generate three directions
- **WHEN** the user clicks Generate Directions with a snapped anchor and description
- **THEN** `generate_directions` SHALL make two `img2img` calls (side profile + back view)
- **AND** SHALL return east (facing screen-right), west (facing screen-left, mirror of side), and north (back view)
- **AND** SHALL pass description, held-item rule, and empty-hands negative terms consistently with anchor generation

#### Scenario: Unchecked held item in direction prompt
- **WHEN** the description mentions a weapon but Held item is unchecked
- **THEN** direction prompts SHALL strip that weapon mention and use empty-hands negatives
