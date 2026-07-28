## MODIFIED Requirements

### Requirement: Directional variant generation
The system SHALL generate directional variants (east, west, north) of a south-facing anchor using `img2img` with configurable strength (default 0.45).

#### Scenario: Generate all three directions
- **WHEN** `generate_directions(backend, anchor_image, output_dir)` is called
- **THEN** the system SHALL produce three images: `east-anchor-raw.png`, `west-anchor-raw.png`, `north-anchor-raw.png`
- **AND** each image SHALL use the south anchor as the `img2img` source

### Requirement: Direction prompts
Each direction variant SHALL use a prompt that specifies the target facing direction and preserves character identity from the anchor.

#### Scenario: East-facing prompt
- **WHEN** generating the east variant
- **THEN** the prompt SHALL include "facing right/east, side view"

#### Scenario: West-facing prompt
- **WHEN** generating the west variant
- **THEN** the prompt SHALL include "facing left/west, side view"

#### Scenario: North-facing prompt
- **WHEN** generating the north variant
- **THEN** the prompt SHALL include "facing away/north, back view"

### Requirement: Reference ControlNet for identity preservation
When ControlNet is available, direction generation SHALL use a Reference ControlNet unit (reference_adain+attn) built from the processed anchor to preserve character identity across directional variants.

#### Scenario: Reference unit applied
- **WHEN** `controlnet_available=True` and direction generation runs
- **THEN** each direction SHALL include a Reference ControlNet unit with the snapped anchor as reference image
- **AND** the reference unit SHALL use weight 0.8

#### Scenario: Fallback when ControlNet unavailable
- **WHEN** `controlnet_available=False`
- **THEN** direction generation SHALL proceed with img2img only (no ControlNet units)

### Requirement: Direction output format
All directional outputs SHALL be saved as PNG files on `#00FF00` chroma green background, matching the anchor's style constraints.

#### Scenario: Direction output matches style
- **WHEN** a directional variant is generated
- **THEN** the output SHALL be a PNG with chroma green background and pixel art style matching the anchor

### Requirement: Configurable generation parameters
`generate_directions` SHALL accept `checkpoint`, `loras`, `seed`, `strength`, `steps`, `cfg_scale`, `sampler`, `clip_skip`, `controlnet_available`, `weight_openpose`, `weight_reference`, `openpose_frames`, and `depth_frames` kwargs with defaults.
