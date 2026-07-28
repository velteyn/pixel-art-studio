## MODIFIED Requirements

### Requirement: Sprite sheet packing
The system SHALL pack aligned frames into a grid sprite sheet with configurable columns (default 5), cell size (default 256px), and padding (default 0px).

#### Scenario: Pack frames into sheet
- **WHEN** `pack_spritesheet(frames, output_path, columns=5, cell_size=256)` is called
- **THEN** the output SHALL be a PNG image of size `(columns * cell_size) × (rows * cell_size)` where `rows = ceil(len(frames) / columns)`
- **AND** frames SHALL be placed left-to-right, top-to-bottom

### Requirement: JSON manifest
Each sprite sheet SHALL include a `manifest.json` file in the same directory containing:

```json
{
  "version": 1,
  "action": "<action_name>",
  "direction": "<direction>",
  "spritesheet": "<filename>.png",
  "frameWidth": 256,
  "frameHeight": 256,
  "columns": 5,
  "rows": 2,
  "frames": 8,
  "fps": 10,
  "anchor": { "x": 128, "y": 255 }
}
```

#### Scenario: Manifest created on pack
- **WHEN** a sprite sheet is packed
- **THEN** a `manifest.json` SHALL be written to the same directory as the sheet
- **AND** the manifest SHALL include version, action, direction, dimensions, frame count, fps, and anchor point

### Requirement: Preview GIF
The system SHALL create an animated GIF preview of the sprite sheet at the specified FPS.

#### Scenario: GIF generated on pack
- **WHEN** `pack_spritesheet` completes successfully
- **THEN** a `preview.gif` SHALL be created in the same directory as the sheet
- **AND** the GIF SHALL loop infinitely at the specified FPS

### Requirement: Output directory structure
Sprite sheets SHALL be organized as `output/spritesheets/{action}/{direction}/spritesheet.png` with the manifest and GIF alongside.

#### Scenario: Directory structure
- **WHEN** a sprite sheet is packed for action "walk" direction "s"
- **THEN** the output path SHALL be `output/spritesheets/walk/s/spritesheet.png`
- **AND** `manifest.json` and `preview.gif` SHALL be in the same directory
