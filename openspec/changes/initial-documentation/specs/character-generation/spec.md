## ADDED Requirements

### Requirement: South-facing anchor generation
The system SHALL generate a single south-facing (front-facing) pixel art character anchor via `txt2img` using a curated prompt that produces a 16-bit JRPG-style sprite on a 1024x1024 canvas with `#00FF00` chroma green background.

#### Scenario: Generate anchor from description
- **WHEN** the user provides a character description and triggers anchor generation
- **THEN** the system SHALL call `txt2img` with the south anchor prompt template, substituting the character description
- **AND** SHALL save the result as `south-anchor-raw.png` in the output directory
- **AND** SHALL return the generated `PIL.Image.Image`

#### Scenario: Empty description rejected
- **WHEN** the user triggers generation with an empty character description
- **THEN** the system SHALL show a warning and not proceed with generation

### Requirement: Prompt template structure
The south anchor prompt SHALL instruct the model to produce:
- Exactly one full-body character facing south/front
- Centered on a 1024x1024 canvas with generous margin
- Polished 16-bit JRPG pixel art style with chunky pixels
- `#00FF00` chroma green flat opaque background
- No held weapons, no shadow, no transparency

#### Scenario: Prompt includes character description
- **WHEN** a character description is provided
- **THEN** the prompt SHALL interpolate the description into the character identity section

### Requirement: Negative prompt
The system SHALL use a negative prompt that excludes: photorealistic, 3D render, smooth gradients, soft edges, anti-aliasing, detailed texture, high resolution, complex background, shadow, multiple characters, cropped, blurry, noisy.

#### Scenario: Negative prompt applied
- **WHEN** anchor generation is triggered
- **THEN** the negative prompt SHALL be passed to the backend alongside the positive prompt
