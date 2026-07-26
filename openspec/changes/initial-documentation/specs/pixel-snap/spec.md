## ADDED Requirements

### Requirement: Pixel snap produces limited palette image
The pixel snap pipeline SHALL quantize a full-color AI-generated image down to at most `k_colors` (default 256) unique colors using k-means clustering.

#### Scenario: Quantization reduces colors
- **WHEN** `pixel_snap_image(image, k_colors=256)` is called on a 1024x1024 RGBA image
- **THEN** the output SHALL contain at most 256 unique RGB colors
- **AND** the output dimensions SHALL match `target_size` (default 1024x1024)

### Requirement: Pitch-based grid detection
The pixel snap pipeline SHALL estimate the pixel grid pitch by computing edge gradients along each axis and finding the median distance between gradient peaks.

#### Scenario: Pitch estimation succeeds
- **WHEN** the input image has a discernible pixel grid structure
- **THEN** the system SHALL detect the grid pitch and downsample the image by that factor
- **AND** each output pixel SHALL be the majority color of its source grid cell

#### Scenario: Pitch estimation fallback
- **WHEN** fewer than 2 edge gradient peaks are detected on an axis
- **THEN** the system SHALL fall back to `max(1, dimension // 32)` as the pitch for that axis

### Requirement: Optional CLI snapper
If the `spritefusion-pixel-snapper` binary is available on `PATH`, the system SHALL use it instead of the pure Python implementation.

#### Scenario: CLI snapper available
- **WHEN** `spritefusion-pixel-snapper` is found on `PATH`
- **THEN** the system SHALL shell out to the CLI tool for pixel snapping

#### Scenario: CLI snapper unavailable
- **WHEN** `spritefusion-pixel-snapper` is NOT on `PATH`
- **THEN** the system SHALL use the pure Python k-means implementation

### Requirement: Chroma key background replacement
After snapping, the system SHALL replace all transparent (alpha < 128) pixels with flat `#00FF00` chroma green.

#### Scenario: Transparent pixels become green
- **WHEN** the snapped image contains pixels with alpha < 128
- **THEN** those pixels SHALL be set to `(0, 255, 2555, 255)` in the chroma output

### Requirement: Multi-output snap pipeline
The `pixel_snap` function SHALL produce three outputs: `native` (snapped at original scale), `snapped` (upsampled to target size via nearest-neighbor), and `chroma` (snapped with green background replacement).

#### Scenario: All three outputs produced
- **WHEN** `pixel_snap(input_path, output_dir)` is called
- **THEN** the output directory SHALL contain `{stem}-native.png`, `{stem}-snapped.png`, and `{stem}-snapped-chroma.png`
