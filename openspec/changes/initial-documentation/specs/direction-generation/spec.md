## ADDED Requirements

### Requirement: Directional variant generation
The system SHALL generate directional variants (east, west, north) of a south-facing anchor using `img2img` with strength 0.65.

#### Scenario: Generate all three directions
- **WHEN** `generate_directions(backend, anchor_image, output_dir)` is called
- **THEN** the system SHALL produce three images: `east-anchor-raw.png`, `west-anchor-raw.png`, `north-anchor-raw.png`
- **AND** each image SHALL use the south anchor as the `img2img` source

### Requirement: Direction prompts
Each direction variant SHALL use a prompt that specifies the target facing direction and preserves character identity from the anchor.

#### Scenario: East-facing prompt
- **WHEN** generating the east variant
- **THEN** the prompt SHALL include "facing right/east, side view, same character identity"

#### Scenario: West-facing prompt
- **WHEN** generating the west variant
- **THEN** the prompt SHALL include "facing left/west, side view, same character identity"

#### Scenario: North-facing prompt
- **WHEN** generating the north variant
- **THEN** the prompt SHALL include "facing away/north, back view, same character identity"

### Requirement: Direction output format
All directional outputs SHALL be saved as PNG files on `#00FF00` chroma green background, matching the anchor's style constraints (16-bit JRPG pixel art, chunky pixels, no weapons, no shadow).

#### Scenario: Direction output matches style
- **WHEN** a directional variant is generated
- **THEN** the output SHALL be a PNG with chroma green background and pixel art style matching the anchor
