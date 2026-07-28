## ADDED Requirements

### Requirement: ControlNet unit builders
The system SHALL provide builder functions that return ControlNet unit dicts for three unit types: OpenPose, Depth, and Reference.

#### Scenario: Build OpenPose unit
- **WHEN** `build_openpose_unit(image_b64, weight=1.0)` is called
- **THEN** the returned dict SHALL have `module: "none"`, `model: "control_v11p_sd15_openpose"`, and the given `weight` and `input_image`

#### Scenario: Build Depth unit
- **WHEN** `build_depth_unit(image_b64, weight=0.4)` is called
- **THEN** the returned dict SHALL have `module: "none"`, `model: "control_v11f1p_sd15_depth"`, and the given `weight` and `input_image`

#### Scenario: Build Reference unit
- **WHEN** `build_reference_unit(image_b64, weight=0.8)` is called
- **THEN** the returned dict SHALL have `module: "reference_adain+attn"`, `model: "None"`, and the given `weight` and `input_image`

#### Scenario: All units share standard fields
- **WHEN** any unit dict is built
- **THEN** it SHALL include `enabled: True`, `resize_mode: "Resize and Fill"`, and `control_mode: "Balanced"`

### Requirement: Reference image processing
The system SHALL process a source image into a properly formatted reference image for ControlNet.

#### Scenario: Process reference image
- **WHEN** `process_reference_image(image)` is called
- **THEN** it SHALL remove background via border-color sampling and threshold
- **AND** crop to bounding box of the foreground
- **AND** scale to fit within 480px max dimension (preserving aspect ratio)
- **AND** center-paste onto a 512x512 gray (128,128,128) RGBA canvas
- **AND** return the result as a base64-encoded PNG string

### Requirement: ControlNet generation wrapper
The system SHALL provide a unified `generate_with_controlnet()` function that delegates to the backend's `txt2img` with controlnet units.

#### Scenario: Generation with units
- **WHEN** `generate_with_controlnet(backend, prompt, controlnet_units=[...])` is called
- **THEN** it SHALL call `backend.txt2img()` with the given units as the `controlnet` parameter
- **AND** SHALL pass through checkpoint, loras, seed, steps, cfg, dimensions, sampler, and clip_skip

#### Scenario: Generation without units
- **WHEN** `generate_with_controlnet(backend, prompt, controlnet_units=None)` is called
- **THEN** it SHALL call `backend.txt2img()` without any controlnet parameter

### Requirement: ControlNet availability check
The system SHALL check whether the backend has ControlNet models installed and report available models and any missing required models.

#### Scenario: Check availability
- **WHEN** `check_controlnet_availability(backend)` is called
- **THEN** it SHALL return a dict with keys `available` (bool), `models` (list[str]), `modules` (list[str]), and `missing` (list[str])

#### Scenario: Required models verified
- **WHEN** `check_controlnet_availability(backend, required_models=["openpose"])` is called
- **THEN** the `missing` list SHALL contain any required model names not found in the available model names (matched via substring)
- **AND** a warning SHALL be logged if any required models are missing
