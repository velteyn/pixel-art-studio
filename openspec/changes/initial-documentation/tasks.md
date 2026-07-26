## 1. Proposal & Design

- [x] 1.1 Create proposal.md with motivation, changes, capabilities, and impact
- [x] 1.2 Create design.md with context, goals, decisions, and risks

## 2. Capability Specs

- [x] 2.1 Create `specs/backend-api/spec.md` — BackEnd abstraction, WebUI client, ComfyUI client
- [x] 2.2 Create `specs/character-generation/spec.md` — anchor generation, prompt templates, negative prompt
- [x] 2.3 Create `specs/pixel-snap/spec.md` — quantization, pitch detection, CLI fallback, chroma
- [x] 2.4 Create `specs/direction-generation/spec.md` — directional variants from anchor
- [x] 2.5 Create `specs/animation-pipeline/spec.md` — pose boards, frame recovery, alignment, presets
- [x] 2.6 Create `specs/spritesheet-export/spec.md` — packing, manifest, GIF, directory structure
- [x] 2.7 Create `specs/gui-layout/spec.md` — main window, tabs, connection flow, panel workflows
- [x] 2.8 Create `specs/configuration/spec.md` — AppConfig, JSON persistence, defaults

## 3. Finalization

- [ ] 3.1 Validate all specs against codebase for accuracy
- [ ] 3.2 Review prompt templates match actual code
- [ ] 3.3 Verify frame counts in animation-pipeline spec match POSE_PRESETS
- [ ] 3.4 Confirm output directory paths match pipeline code
