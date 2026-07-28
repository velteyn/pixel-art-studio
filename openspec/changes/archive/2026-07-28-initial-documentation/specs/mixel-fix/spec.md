## ADDED Requirements

### Requirement: Palette quantization
The system SHALL quantize an RGBA image to a limited color palette using Pillow's built-in median-cut algorithm, with optional Floyd-Steinberg dithering.

#### Scenario: Quantize with dithering
- **WHEN** `quantize_palette(image, num_colors=32, dither=True)` is called
- **THEN** the output SHALL be an RGBA image with at most `num_colors` unique RGB colors
- **AND** it SHALL preserve the alpha channel from the original image

#### Scenario: Quantize without dithering
- **WHEN** `quantize_palette(image, num_colors=32, dither=False)` is called
- **THEN** the output SHALL use `Dither.NONE` for solid color blocks

### Requirement: Simple pixel snap
The system SHALL provide a fast nearest-neighbor grid snap for quick pixel grid regularization.

#### Scenario: Apply pixel snap
- **WHEN** `pixel_snap_simple(image, grid_size=8)` is called
- **THEN** it SHALL downscale the image by `grid_size` using `NEAREST` interpolation
- **AND** upscale back to original dimensions using `NEAREST`
- **AND** return the resulting blocky RGBA image

### Requirement: Combined mixel fix pipeline
The system SHALL provide a combined pipeline that applies quantization and optionally pixel snap in sequence.

#### Scenario: Apply full mixel fix
- **WHEN** `apply_mixel_fix(image, num_colors=32, dither=False, pixel_snap=True, grid_size=8)` is called
- **THEN** it SHALL quantize the palette first, then apply pixel snap
- **AND** return the processed RGBA image

### Requirement: WebUI pixelart extension integration
The system SHALL optionally delegate fix operations to the sd-webui-pixelart extension via img2img API when available.

#### Scenario: Apply extension fix
- **WHEN** `apply_pixelart_extension(image_b64, backend_url, color_count=32, dithering=False, pixel_perfect=True)` is called
- **THEN** it SHALL call the WebUI `/sdapi/v1/img2img` with `denoising_strength=0.0` and a pixelart extension script
- **AND** return the processed image as a base64 string, or `None` on failure

#### Scenario: Detect extension
- **WHEN** `detect_pixelart_extension(backend_url)` is called
- **THEN** it SHALL query `/sdapi/v1/extensions` and return `True` if any extension name contains "pixelart" (case-insensitive)
- **AND** return `False` on any connection error or if not found
