## ADDED Requirements

### Requirement: Main window structure
The main window SHALL contain a toolbar (connect button, connection status, open output folder button) and a `QTabWidget` with three tabs: "Character Creator", "Animation Studio", and "Sprite Sheet Builder".

#### Scenario: Window layout
- **WHEN** the application starts
- **THEN** the main window SHALL display the toolbar at the top and the tab widget filling the remaining space
- **AND** the "Character Creator" tab SHALL be selected by default

### Requirement: Tab navigation via signals
Completing work in one tab SHALL automatically switch to the next tab.

#### Scenario: Character generated switches to Animation
- **WHEN** the Character Creator finishes anchor generation and direction generation
- **THEN** the active tab SHALL switch to "Animation Studio"

#### Scenario: Frames ready switches to Spritesheet
- **WHEN** the Animation Studio finishes frame alignment
- **THEN** the active tab SHALL switch to "Sprite Sheet Builder"

### Requirement: Backend connection flow
The Connect button SHALL open a `SettingsDialog` where the user selects backend type (sd-webui or comfyui) and enters a URL. On confirmation, the system SHALL instantiate the appropriate client, connect, and propagate the backend to all panels.

#### Scenario: Successful connection
- **WHEN** the user enters a valid URL and clicks OK
- **THEN** the connection label SHALL show "Connected: {type} @ {url}"
- **AND** both CharacterPanel and AnimationPanel SHALL receive the backend reference

#### Scenario: Connection failure
- **WHEN** the connection attempt fails
- **THEN** the connection label SHALL show the error message
- **AND** the backend reference SHALL remain `None`

### Requirement: Character panel workflow
The Character Panel SHALL provide: a text input for character description, checkpoint/LoRA selection, seed/steps/CFG controls, and buttons for "Generate Anchor", "Pixel Snap", and "Generate Directions" — executed in sequence.

#### Scenario: Generate button disabled during generation
- **WHEN** generation is in progress
- **THEN** the "Generate Anchor" button SHALL be disabled
- **AND** the status label SHALL show "Generating anchor..."

### Requirement: Animation panel workflow
The Animation Panel SHALL provide: an action selection list (multi-select), seed and denoise strength controls, and buttons for "Generate Pose Boards", "Recover Frames", "Snap All Frames", and "Align Frames" — executed in sequence.

#### Scenario: Action presets listed
- **WHEN** the Animation Panel loads
- **THEN** the action list SHALL show all 9 presets with their frame counts

### Requirement: Spritesheet panel workflow
The Sprite Sheet Panel SHALL provide: columns, cell size, FPS, action, and direction controls, with "Pack Sprite Sheet" and "Export" buttons. It SHALL display a preview of the packed sheet and sheet info (dimensions, cell count).

#### Scenario: Pack with preview
- **WHEN** the user clicks "Pack Sprite Sheet"
- **THEN** the preview widget SHALL display the packed sheet
- **AND** the sheet info label SHALL show "Sheet: {w}x{h} | {cols}x{rows} cells | {cell}px | {n} frames"

### Requirement: Async worker pattern
Long-running operations (generation, recovery, snapping) SHALL run in `QThread`-based `GenerateWorker` instances that emit `finished` and `error` signals.

#### Scenario: UI remains responsive during generation
- **WHEN** a generation operation is in progress
- **THEN** the main event loop SHALL remain responsive (buttons show disabled state, status updates)
