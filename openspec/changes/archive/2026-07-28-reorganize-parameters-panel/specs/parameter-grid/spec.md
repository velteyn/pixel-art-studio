# parameter-grid

## Purpose

Provide a compact 3×3 grid layout for generation and pixel-snap parameters on both the Character Panel and Animation Panel.

## Requirements

### Layout

1. Parameters group box SHALL use a `QGridLayout` with 3 rows × 3 columns.
2. Layout order:
   - Row 1: Seed, Steps, CFG Scale
   - Row 2: Sampler, Clip Skip, Colors
   - Row 3: Denoise, Width, Height
3. Each widget SHALL have a descriptive tooltip explaining what it does and its effect on output.

### Widgets

| Slot | Widget Type | Label | Range | Default (Character) | Default (Animation) |
|------|-------------|-------|-------|---------------------|---------------------|
| [0,0] | QSpinBox | Seed | -1..999999999 | -1 | -1 |
| [0,1] | QSpinBox | Steps | 1..150 | 30 | 30 |
| [0,2] | QSpinBox | CFG | 1..30 | 7 | 7 |
| [1,0] | QComboBox | Sampler | euler, dpmpp_2m, ddim, dpmpp_sde, uni_pc | euler | euler |
| [1,1] | QSpinBox | Clip Skip | 1..5 | 1 | 1 |
| [1,2] | QSpinBox | Colors | 2..256 | 32 | 32 |
| [2,0] | QDoubleSpinBox | Denoise | 0.10..1.00 | 0.65 | 0.70 |
| [2,1] | QSpinBox | Width | 64..2048 | 1024 | 2048 |
| [2,2] | QSpinBox | Height | 64..2048 | 1024 | 1536 |

### Seed Widget

- Value -1 SHALL display as "Random" via `setSpecialValueText`.
- Range: -1 (random) to 999,999,999.

### Sampler Widget

- Dropdown with fixed items: `euler`, `dpmpp_2m`, `ddim`, `dpmpp_sde`, `uni_pc`.
- Default: `euler`.

### Denoise Widget

- `QDoubleSpinBox` with 2 decimal places.
- Display format: `0.70`.

### Tooltips

Each widget SHALL have a tooltip:
- Seed: "Random seed for reproducibility. -1 = random each time."
- Steps: "Diffusion steps. Higher = better quality but slower. 20-40 is typical."
- CFG: "Classifier-free guidance scale. Higher = follows prompt more strictly. 5-10 is typical."
- Sampler: "Diffusion sampler algorithm. euler is fast, dpmpp_2m is higher quality."
- Clip Skip: "Skip last N CLIP layers. Many anime/pixel-art models need 2."
- Colors: "Number of colors for pixel-snap quantization. 8-16 for simple sprites, 32-64 for detailed."
- Denoise: "How much to deviate from input image. Lower = closer to original."
- Width: "Output image width in pixels."
- Height: "Output image height in pixels."
