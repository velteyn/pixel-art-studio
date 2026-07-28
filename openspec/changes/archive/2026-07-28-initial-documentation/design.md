## Context

Pixel Art Studio is a PyQt6 desktop application that orchestrates Stable Diffusion backends to generate pixel art character sprites and animations for 2D games. The codebase is organized into three layers — API clients, processing pipeline, and GUI — connected via a `BackEnd` abstract interface and Qt signals. The project currently has zero formal documentation.

## Goals / Non-Goals

**Goals:**
- Create a machine-readable specification for every module so future changes have a contract to validate against.
- Document the `BackEnd` abstraction so third-party backend integrations can be added without guessing.
- Capture the pixel-snap algorithm's assumptions and failure modes.
- Record the output format contract (PNG + manifest.json + GIF) for downstream tooling.
- Provide a single entry point for new contributors to understand the system.

**Non-Goals:**
- Refactoring or restructuring the code — this is documentation only.
- Writing unit tests — that's a separate change.
- Documenting third-party SD backend APIs (WebUI, ComfyUI) — we document our client contract, not theirs.
- Adding new features or capabilities.

## Decisions

### 1. One spec per module, named by capability

Each major module gets its own spec (`backend-api`, `pixel-snap`, etc.) rather than one monolithic spec. This keeps specs focused and testable, and aligns with OpenSpec's delta model — when a module changes, only its spec needs updating.

**Alternatives considered:** Single monolithic spec (too coarse), one spec per file (too fine — pipeline modules are tightly coupled).

### 2. Specs focus on behavior, not implementation

Scenarios describe _what_ the system does (e.g., "pixel snap produces an image with ≤256 colors"), not _how_ (e.g., "k-means with 10 iterations"). This keeps specs valid across refactors.

**Exception:** The pixel-snap algorithm has inherent behavioral constraints tied to its approach (pitch estimation, k-means quantization). These are documented as requirements because they define observable output characteristics.

### 3. Output format as a first-class spec

The sprite sheet output contract (PNG grid + JSON manifest + preview GIF) is critical for game engine integration. Making it a spec means changes to the manifest schema or grid layout will be flagged.

### 4. Presets are specification, not config

The 9 action presets (idle, walk, run, etc.) and their frame counts are baked into the spec because they define the system's feature set. Changing a preset's frame count is a behavioral change that should go through a proposal.

## Risks / Trade-offs

| Risk | Mitigation |
|------|------------|
| Specs drift from code as code evolves | Specs live in the same repo; PR review should check both |
| Over-specifying the pixel-snap algorithm makes refactoring hard | Keep scenarios at the output level (color count, grid alignment) not the implementation level |
| Prompt templates are fragile and version-specific | Document prompts as current state, not permanent contracts — they will change |
| Missing a capability during initial documentation | The proposal lists 8 capabilities; validate against the module tree before finalizing |
