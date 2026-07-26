## Why

The pixel-art-studio project has grown organically with no formal specification, architecture docs, or capability boundaries. New contributors (and future AI agents) have no single source of truth for what the system does, how it's structured, or what each module is responsible for. This makes onboarding slow and increases the risk of regressions during refactoring.

## What Changes

- Create capability specs for every major subsystem: backend API, character generation, pixel snapping, animation pipeline, spritesheet export, GUI layout, and configuration.
- Document the data flow from user input through to exported sprite sheet.
- Define the contract for the `BackEnd` abstraction so new SD backends can be added safely.
- Capture the 9 action presets and their frame counts as a stable reference.
- Establish the output format contract (PNG + JSON manifest + GIF preview).

## Capabilities

### New Capabilities
- `backend-api`: Abstract BackEnd interface, WebUI client, ComfyUI client — connection, model listing, txt2img, img2img
- `character-generation`: Text-to-image anchor generation with curated prompts for south-facing pixel art sprites
- `pixel-snap`: K-means color quantization and pitch-based grid snapping to convert AI output to crisp pixel art
- `direction-generation`: img2img-based directional variant generation (east/west/north) from a south anchor
- `animation-pipeline`: Pose board generation, chroma-key frame recovery, frame alignment — the full action animation workflow
- `spritesheet-export`: Grid packing, JSON manifest generation, GIF preview creation
- `gui-layout`: PyQt6 main window, tab navigation, panel responsibilities, signal wiring
- `configuration`: AppConfig dataclass, JSON persistence, runtime settings

### Modified Capabilities
_(none — this is initial documentation of an existing codebase)_

## Impact

- **Code**: All modules under `src/pixel_studio/` are documented; no code changes.
- **Docs**: New files under `openspec/specs/` — one spec per capability.
- **Dependencies**: None changed.
- **Risk**: Zero — this is purely additive documentation.
