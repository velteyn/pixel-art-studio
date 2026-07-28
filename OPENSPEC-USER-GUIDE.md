# OpenSpec User Guide

## What is OpenSpec?

OpenSpec is a lightweight spec-driven development workflow. Each feature or change gets its own set of planning artifacts (proposal, design, specs, tasks) under `openspec/changes/<name>/`. Once implemented, delta specs are promoted to `openspec/specs/` — the permanent "main" specs that describe the project.

## The Lifecycle

```
explore → propose → apply → (update*) → sync → archive
```

| Step | Command | What it does |
|------|---------|-------------|
| **Explore** | `/os explore` | Thinking partner. No artifacts. Use when you're unsure what you want or need to investigate a problem. |
| **Propose** | `/os propose` | Describe what you want to build → generates proposal, design, specs, tasks in one shot. Starts a new change. |
| **Apply** | `/os apply` | Loads an existing change's tasks and guides implementation. |
| **Update** | `/os update` | Revises plan/specs during implementation without archiving. Use when requirements shift mid-work. |
| **Sync** | `/os sync` | Promotes a change's delta specs to main `openspec/specs/`. Makes specs permanent. |
| **Archive** | `/os archive` | Final step. Closes the change so it no longer shows as active. |

## When to Use Each

**Not sure what to build?** → `/os explore`

**You know exactly what you want** → `/os propose`

You get:
- `proposal.md` — high-level summary
- `design.md` — architecture decisions
- `specs/<name>/spec.md` — detailed requirements (delta specs)
- `tasks.md` — checklist of implementation tasks

**Ready to implement a proposed change?** → `/os apply`

Opens the change's tasks and starts implementation mode.

**Need to change direction mid-implementation?** → `/os update`

Keeps all artifacts coherent as you revise.

**Change is fully implemented?** → First `/os sync`, then `/os archive`

Sync copies delta specs into main specs. Archive marks the change complete.

## Directory Structure

```
openspec/
├── config.yaml
├── specs/                      # Main specs (permanent)
│   ├── gui-layout/spec.md
│   ├── backend-api/spec.md
│   └── ...
└── changes/                    # Active changes
    └── <change-name>/
        ├── .openspec.yaml
        ├── proposal.md
        ├── design.md
        ├── tasks.md
        └── specs/              # Delta specs (to be synced)
            └── <name>/spec.md
```

## Notes

- Always sync before archiving — otherwise the specs remain trapped in the change.
- Multiple changes can be active at once (e.g., one being implemented, another being proposed).
- Main specs at `openspec/specs/` accumulate over time as changes are synced.
