## MODIFIED Requirements

### Requirement: Pixel snap produces limited palette image
The pixel snap pipeline SHALL quantize a full-color AI-generated image down to at most `k_colors` (default 32) unique colors using k-means clustering.

#### Scenario: Quantization reduces colors
- **WHEN** `pixel_snap_image(image, k_colors=32)` is called on an RGBA image
- **THEN** the output SHALL contain at most 32 unique RGB colors
- **AND** the output SHALL be an RGBA `PIL.Image.Image` at `target_size` (default 1024x1024)

### Requirement: Pitch-based grid detection
The pixel snap pipeline SHALL estimate the pixel grid pitch by computing edge gradients along each axis and finding the median distance between gradient peaks.

#### Scenario: Pitch estimation succeeds
- **WHEN** the input image has a discernible pixel grid structure
- **THEN** the system SHALL detect the grid pitch and downsample the image by that factor
- **AND** each output pixel SHALL be the majority color of its source grid cell

#### Scenario: Pitch estimation fallback
- **WHEN** fewer than 2 edge gradient peaks are detected on an axis
- **THEN** the system SHALL fall back to `max(1, dimension // 32)` as the pitch for that axis

### Requirement: Pure Python implementation
The pixel snap SHALL use a pure Python implementation (k-means via scipy, edge gradient via numpy) with no external CLI dependency.

#### Scenario: No external binary required
- **WHEN** `pixel_snap_image()` is called
- **THEN** it SHALL use only Python libraries (PIL, numpy, scipy) — no shell-out, no CLI binary

### Requirement: Batch snap via background thread
`SnapWorker` and `SnapAllWorker` QThread subclasses SHALL run pixel snap in the background so the GUI stays responsive.

#### Scenario: GUI responsive during snap
- **WHEN** the user clicks "Pixel Snap" or "Snap All Frames"
- **THEN** a worker thread SHALL perform the computation
- **AND** the GUI SHALL remain responsive with button states and status bar updates
