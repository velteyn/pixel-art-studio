## ADDED Requirements

### Requirement: Triple-ControlNet generation engine
The system SHALL provide a ControlNet engine that supports up to three simultaneous ControlNet units: OpenPose, Depth, and Reference (reference_adain+attn). Each unit SHALL have configurable weight, and the engine SHALL work with both txt2img and img2img backends.

#### Scenario: Generate frame 1 with OpenPose + Depth
- **WHEN** the system generates the first frame of an animation sequence
- **THEN** it SHALL use exactly 2 ControlNet units: OpenPose (weight 1.0) and Depth (weight 0.4)
- **AND** it SHALL NOT use Reference ControlNet on frame 1

#### Scenario: Generate frames 2-N with triple ControlNet
- **WHEN** the system generates frames 2 through N of an animation sequence
- **THEN** it SHALL use 3 ControlNet units: OpenPose (weight 1.0), Depth (weight 0.4), and Reference (weight 0.8)
- **AND** the Reference unit SHALL use module "reference_adain+attn" with model "None"

#### Scenario: Reference image processing
- **WHEN** a reference image is provided for the Reference ControlNet
- **THEN** the system SHALL remove its background, crop to bounding box, resize to fit within 480px, and center-paste onto a 512x512 canvas
- **AND** encode the result as base64 PNG for the ControlNet payload

#### Scenario: Direction generation with ControlNet
- **WHEN** the system generates directional anchors (east/west/north)
- **THEN** it SHALL use the snapped anchor as the Reference ControlNet input
- **AND** use the appropriate OpenPose pose for the target direction if available
- **AND** fall back to img2img-only (no ControlNet) if no directional pose is available

### Requirement: ControlNet payload structure
The system SHALL construct ControlNet payloads matching the A1111 sd-webui-controlnet extension format. Each ControlNet unit SHALL be a dict with keys: enabled, input_image (base64), module, model, weight, resize_mode, control_mode.

#### Scenario: Reference ControlNet uses model "None"
- **WHEN** the Reference ControlNet unit is included in a payload
- **THEN** the "model" field SHALL be the string "None" (not null, not empty)
- **AND** the "module" field SHALL be "reference_adain+attn"

#### Scenario: OpenPose ControlNet uses standard model
- **WHEN** the OpenPose ControlNet unit is included
- **THEN** the "model" field SHALL be "control_v11p_sd15_openpose"
- **AND** the "module" field SHALL be "none"

#### Scenario: Depth ControlNet uses standard model
- **WHEN** the Depth ControlNet unit is included
- **THEN** the "model" field SHALL be "control_v11f1p_sd15_depth"
- **AND** the "module" field SHALL be "none"

### Requirement: Anchor-referenced generation
All generated poses (directions and animation frames) SHALL reference the first-created anchor image (the snapped south-facing character) via Reference ControlNet, ensuring character identity consistency across all outputs.

#### Scenario: Directions use snapped anchor as reference
- **WHEN** generating directional anchors
- **THEN** the snapped south anchor image SHALL be used as the Reference ControlNet input_image
- **AND** the generated directions SHALL visually preserve the character's clothing, armor, hair, and colors

#### Scenario: Animation frames reference the anchor
- **WHEN** generating animation frames
- **THEN** frame 1 SHALL be pixel-snapped and saved as the reference image
- **AND** frames 2-N SHALL use frame 1 as the Reference ControlNet input_image

### Requirement: Graceful fallback when ControlNet unavailable
If the backend does not support ControlNet or the required ControlNet models are not installed, the system SHALL fall back to pure img2img/txt2img generation with a warning status message.

#### Scenario: ControlNet models not installed
- **WHEN** the backend is connected but OpenPose or Depth ControlNet models are not found
- **THEN** the system SHALL display a warning: "ControlNet models not found, falling back to img2img"
- **AND** generation SHALL proceed without ControlNet conditioning

#### Scenario: Backend does not support ControlNet
- **WHEN** the ComfyUI backend is used (which has no ControlNet extension)
- **THEN** the system SHALL fall back to pure txt2img/img2img generation
- **AND** the status label SHALL indicate "ControlNet not available for this backend"
