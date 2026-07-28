## MODIFIED Requirements

### Requirement: South-facing anchor generation
The system SHALL generate a single south-facing (front-facing) pixel art character anchor via `txt2img` using a curated prompt that produces a 16-bit JRPG-style sprite on a 1024x1024 canvas with `#00FF00` chroma green background.

#### Scenario: Generate anchor from description
- **WHEN** the user provides a character description and triggers anchor generation
- **THEN** the system SHALL call `txt2img` with the south anchor prompt template, substituting the character description
- **AND** SHALL save the result as `south-anchor-raw.png` in `output/characters/`
- **AND** SHALL return the generated `PIL.Image.Image`

#### Scenario: Empty description rejected
- **WHEN** the user triggers generation with an empty character description
- **THEN** the system SHALL show a warning and not proceed with generation

### Requirement: Prompt template structure
The south anchor prompt SHALL instruct the model to produce:
- Exactly one full-body character (prompt begins with `1person, solo,` counting token)
- Facing south/front, centered on a 1024x1024 canvas with generous margin
- Polished 16-bit JRPG pixel art style with chunky pixels and dark outline clusters
- `#00FF00` chroma green flat opaque background
- No held weapons, no shadow, no transparency, no scenery
- Limited 8-12 color palette, big pixel clusters, no ornate trim

#### Scenario: Prompt includes character description
- **WHEN** a character description is provided
- **THEN** the prompt SHALL interpolate the description into the character identity section

### Requirement: Negative prompt
The system SHALL use a negative prompt that excludes: photorealistic, 3D render, smooth gradients, soft edges, anti-aliasing, detailed texture, high resolution, complex background, shadow, multiple characters, twins, duplicates, double, cloned, mirror, reflection, cropped, blurry, noisy, extra limbs, extra heads, split image, collage, grid of characters, turnarounds, multiple poses, sprite sheet.

#### Scenario: Negative prompt applied
- **WHEN** anchor generation is triggered
- **THEN** the negative prompt SHALL be passed to the backend alongside the positive prompt

### Requirement: Configurable generation parameters
`generate_anchor` SHALL accept `checkpoint`, `loras`, `seed`, `width`, `height`, `steps`, `cfg_scale`, `sampler`, and `clip_skip` kwargs with defaults (CFG default 9.0, others SD defaults).

#### Scenario: Custom parameters passed through
- **WHEN** generation is triggered with custom steps, CFG, sampler, or clip_skip values
- **THEN** those values SHALL be forwarded to the backend's `txt2img` call
