## ADDED Requirements

### Requirement: Grid periodicity detection
The system SHALL detect whether an image contains a hard nearest-neighbor pixel grid by folding the edge-energy profile at each candidate scale and measuring phase variance.

#### Scenario: Blurred pseudo pixel art
- **WHEN** `has_hard_grid(image)` is called on a soft/blurred AI image with no exact hidden grid
- **THEN** it SHALL return `False` (scores are flat and below 0.05)

#### Scenario: True upscaled pixel art
- **WHEN** `has_hard_grid(image)` is called on nearest-neighbor upscaled pixel art
- **THEN** it SHALL return `True`

### Requirement: Pixel atom scale detection
The system SHALL estimate the most plausible pixel atom size via a reconstruction sweep over candidate scales (default 2–16): BOX downscale → palette quantize → NEAREST upscale → luminance correlation with the source. It SHALL pick the largest scale on the high-fidelity plateau (correlation within `plateau_tolerance` default 0.005 of the maximum, and at least `threshold` default 0.92 — prevents harmonic multiples like 16× on an 8px grid), falling back to the best-correlation scale when max correlation is below threshold.

#### Scenario: Harmonic multiple rejected
- **WHEN** an image with an 8px pixel grid has high correlation at both scale 8 and 16 (16 slightly lower)
- **THEN** the plateau rule SHALL select scale 8, not the largest scale merely above the absolute threshold

#### Scenario: Auto-detect scale
- **WHEN** `detect_pixel_scale(image, colors=32, min_scale=2, max_scale=16, threshold=0.92)` is called
- **THEN** it SHALL return `(best_scale, rows)` where each row has `scale`, `size`, `correlation`, `rmse`
- **AND** scales whose downscaled dimension would be below 16 px SHALL be skipped

### Requirement: Convert to pixel art (alpha-aware)
The system SHALL convert any image to native-resolution pixel art at a given atom scale. Per `scale`×`scale` cell: opacity coverage = fraction of source pixels with alpha ≥ 128; the cell is opaque when coverage ≥ `alpha_threshold` (default 0.5), giving **binary alpha only** (0 or 255 — no semi-transparent/faint pixels). The cell color SHALL average only the opaque source pixels (never mixing transparent pixels' RGB). The palette SHALL be built from opaque cells only via median-cut quantization, so transparent background pixels never pollute the palette.

#### Scenario: Convert with explicit scale
- **WHEN** `convert_to_pixel_art(image, scale, colors=32)` is called
- **THEN** the output SHALL be an RGBA `PIL.Image.Image` of size `(width // scale, height // scale)` with alpha values in `{0, 255}`
- **AND** opaque pixels SHALL use at most `colors` unique RGB values

#### Scenario: Semi-transparent source pixels
- **WHEN** the source has anti-aliased/semi-transparent alpha edges
- **THEN** cells below the coverage threshold SHALL be fully transparent and cells at/above it SHALL be fully opaque — no faint semi-transparent pixels remain

#### Scenario: Dithering midtones
- **WHEN** `convert_to_pixel_art(..., dither=True)` is called
- **THEN** in-between colors SHALL be represented by ordered 4×4 Bayer dithering choosing between the two nearest palette colors (instead of adding extra palette entries for shadows)

#### Scenario: Flagging ambiguous pixels
- **WHEN** `convert_to_pixel_art(..., flag_threshold=40.0)` is called
- **THEN** opaque cells whose nearest-palette RGB residual is ≥ `flag_threshold` SHALL be painted fuchsia `(255, 0, 255)` for manual fixing in Pixelorama

#### Scenario: Invalid arguments
- **WHEN** `scale < 1` or `colors < 2`
- **THEN** a `ValueError` SHALL be raised

#### Scenario: One-shot pixelize
- **WHEN** `pixelize_image(image, colors=32, scale=None, ...)` is called
- **THEN** it SHALL auto-detect the scale when `scale is None` and return `(pixel_art_image, used_scale)`

#### Scenario: Integer upscale for larger canvas
- **WHEN** `convert_to_pixel_art(..., upscale=N)` is called (N ≥ 1)
- **THEN** the result SHALL be enlarged by N with NEAREST resampling so each output pixel becomes a uniform N×N square block (e.g. 156×156 at upscale=4 → 624×624)
- **AND** `upscale < 1` SHALL raise `ValueError`
- **AND** the Pixelize dialog SHALL provide an "Upscale: [N] x" spin box (1–16, default 1)

### Requirement: Background cleanup (border-connected)
The system SHALL optionally clean the background after pixelization by estimating the background color from the border (median of opaque border pixels) and removing only near-background pixels **connected to the image border** (via connected-component labeling), never interior pixels that happen to match the background color. If the border is already mostly transparent, cleanup SHALL be a no-op.

#### Scenario: Transparent background without holes
- **WHEN** `clean_background(image, tolerance=30, make_transparent=True)` is called on a sprite with a solid background
- **THEN** border-connected near-background pixels SHALL have alpha set to 0
- **AND** interior pixels matching the background color SHALL stay opaque (no holes in the character)

#### Scenario: Flat background
- **WHEN** `clean_background(image, tolerance=30, make_transparent=False)` is called
- **THEN** border-connected near-background pixels SHALL be snapped to the flat background color and remain opaque

#### Scenario: Already transparent background
- **WHEN** the image border is already mostly transparent (alpha < 128)
- **THEN** `clean_background` SHALL return the image unchanged

#### Scenario: Saturated background removes enclosed pockets and bottom shadow mat
- **WHEN** the estimated background is a saturated color (max−min channel ≥ 40, e.g. dark/olive green)
- **THEN** near-background components not connected to the border (enclosed pockets inside the silhouette) SHALL be removed too, using a strict tolerance (≤ 8) so similarly-colored character pixels are not touched
- **AND** darkened background pixels in the bottom 25% band that are border-connected through background-like pixels SHALL be removed as a ground shadow mat (flood restricted to that band so green clothes above cannot be flooded)
- **AND** neutral/gray backgrounds SHALL keep only border-connected removal (interior matching pixels preserved)
- **AND** hue-matched anti-aliased fringe erosion SHALL only run for **bright** chroma keys (max channel ≥ 200, chroma ≥ 80, e.g. lime `#00FF00`), so green-uniformed characters on dark green backgrounds are preserved

### Requirement: Pixelize routine selection (Settings menu)
The menu bar SHALL provide a **Settings** menu with **Pixelize Routine** radio actions: **Smart Pixelize (AI Image)** (default, uses `image_pixelize` — background cleanup, scale detection, palette from opaque cells, binary alpha) and **Classic Pitch Snap** (uses the original `pixel_snap_image` pitch-based snap, which SHALL remain available). Character Creator's button SHALL be labeled "Pixelize Anchor"; Animation Studio's SHALL be labeled "Pixelize All Frames". Selecting a routine SHALL propagate to both panels. Smart mode SHALL preserve canvas sizes (anchor: source size; animation frames: 256×256).

#### Scenario: Default routine
- **WHEN** `MainWindow()` is created
- **THEN** "Smart Pixelize (AI Image)" SHALL be checked and both panels' snap method SHALL be `pixelize`

#### Scenario: Switch to classic
- **WHEN** the user selects "Classic Pitch Snap"
- **THEN** `SnapWorker`/`SnapAllWorker` SHALL call `pixel_snap_image` for subsequent pixelize actions

### Requirement: Source background removal
The system SHALL provide `remove_background(image, tolerance=30)` to clear a uniform/chroma background on the **source** image before palette quantization. It estimates the background color from opaque border pixels; if there are no opaque border pixels (already transparent background) the image is returned unchanged. Saturated backgrounds remove enclosed background pockets and the border-connected bottom-band shadow mat; bright chroma keys also erode hue-matched fringe; the GUI worker SHALL call `remove_background` before `convert_to_pixel_art` when "Clean background" is enabled so background colors don't consume palette slots.

#### Scenario: Chroma source cleaned before palette
- **WHEN** the source has an opaque lime-green background and `remove_background` runs before `convert_to_pixel_art`
- **THEN** the resulting palette SHALL contain no bright-green background colors and the full `colors` budget SHALL be available for the character
- **AND** no green speckles remain inside the sprite silhouette

### Requirement: Target resolution conversion
The system SHALL support converting to an exact output resolution via `target_size=(width, height)` in `convert_to_pixel_art` and `pixelize_image` (taking precedence over `scale`). Downsampling SHALL use area (BOX) resampling on binary-opacity coverage and premultiplied RGB so arbitrary non-integer resolutions work, with the same palette/dither/flag/binary-alpha behavior. Non-positive target dimensions SHALL raise `ValueError`.

#### Scenario: Exact target size
- **WHEN** `convert_to_pixel_art(image, colors=32, target_size=(128, 55))` is called
- **THEN** the output SHALL be exactly 128×55 RGBA pixels with binary alpha and at most `colors` unique RGB values

#### Scenario: Target size with pixelize_image
- **WHEN** `pixelize_image(image, target_size=(50, 25))` is called
- **THEN** scale detection SHALL be skipped and it SHALL return `(image, effective_scale)` with the image at 50×25

### Requirement: Ideal resolution list
The system SHALL provide `ideal_resolutions(width, height, max_scale=16, min_size=16)` returning `(scale, out_width, out_height)` tuples for each integer atom scale where the output is at least `min_size` in both dimensions. Output pixels are uniform `scale`×`scale` source-pixel blocks (fractional remainder cropped).

### Requirement: Pixelize AI Image dialog
The GUI SHALL expose the feature from the Tools menu ("Pixelize AI Image...") opening `PixelizeDialog` with input browsing, a Resolution dropdown (Auto-detect, the ideal resolutions for the loaded image, and Custom (W × H) with width/height spin boxes + aspect-ratio lock), palette size, background cleanup option, dither option, flag option, a resolution hint label, source/pixel-art previews, and save Result. Detection and conversion SHALL run in QThread workers.

#### Scenario: Dialog defaults
- **WHEN** `PixelizeDialog()` is created
- **THEN** the Resolution combo SHALL default to Auto-detect, custom width/height SHALL be disabled, colors SHALL default to 32, background cleanup SHALL be enabled, dithering SHALL be enabled, and fuchsia flagging SHALL be disabled

#### Scenario: Ideal resolution presets
- **WHEN** a source image is loaded
- **THEN** the Resolution combo SHALL be populated with "Scale s -> WxH px (N% fidelity)" entries from `ideal_resolutions`, where fidelity is the reconstruction correlation from `detect_pixel_scale`
- **AND** selecting a preset SHALL disable the custom width/height fields and show "Perfect squares: sxs px atom"

#### Scenario: Custom resolution warning
- **WHEN** Custom is selected and width/height produce a non-integer source-to-output ratio (or unequal X/Y ratios)
- **THEN** the hint SHALL warn "non-integer scale (...) - pixels will be uneven rectangles"
- **AND** with "Keep aspect ratio" checked, editing width updates height from the source aspect ratio (and vice versa)

#### Scenario: Detect Scale selects preset
- **WHEN** "Detect Scale" completes with scale `s`
- **THEN** the Resolution combo SHALL select the matching preset entry (or switch to Custom at `W//s`×`H//s` if no preset exists)
