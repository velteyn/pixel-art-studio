## MODIFIED Requirements

### Requirement: Main window structure
The main window SHALL contain a toolbar (connect button, connection status, open output folder button) and a `QTabWidget` with three tabs: "Character Creator", "Animation Studio", and "Sprite Sheet Builder". All content SHALL be wrapped in a `QScrollArea` so the entire GUI scrolls as one unit instead of internal panels stretching.

#### Scenario: Window layout
- **WHEN** the application starts
- **THEN** the main window SHALL display the toolbar at the top and the tab widget filling the remaining space within a QScrollArea
- **AND** the "Character Creator" tab SHALL be selected by default

#### Scenario: Scrollbar on overflow
- **WHEN** the window content exceeds the available viewport height
- **THEN** a single vertical scrollbar SHALL appear, scrolling the entire toolbar + tabs content

### Requirement: Upload Image button
The Character Panel SHALL provide an "Upload Image" button that lets the user load their own artwork as the anchor, bypassing AI generation.

#### Scenario: Upload replaces anchor
- **WHEN** the user clicks "Upload Image" and selects a PNG/JPG file
- **THEN** the image SHALL be loaded as the anchor and displayed in the Raw preview
- **AND** the Pixel Snap button SHALL be enabled
- **AND** the pipeline continues identically from there (snap → directions → animations)

### Requirement: Tab navigation via signals
Completing work in one tab SHALL automatically switch to the next tab.

#### Scenario: Character generated switches to Animation
- **WHEN** the Character Creator finishes anchor generation and direction generation
- **THEN** the active tab SHALL switch to "Animation Studio"

#### Scenario: Frames ready switches to Spritesheet
- **WHEN** the Animation Studio finishes frame alignment
- **THEN** the active tab SHALL switch to "Sprite Sheet Builder"

### Requirement: Backend connection flow
The Connect button SHALL open a `SettingsDialog` where the user selects backend type (sd-webui or comfyui) and enters a URL. On confirmation, the system SHALL instantiate the appropriate client, connect with a 5-second timeout, and propagate the backend to all panels. The system SHALL also check ControlNet availability on connect.

#### Scenario: Successful connection
- **WHEN** the user enters a valid URL and clicks OK
- **THEN** the connection label SHALL show "Connected: {type} @ {url}"
- **AND** both CharacterPanel and AnimationPanel SHALL receive the backend reference
- **AND** ControlNet availability SHALL be checked via a background worker

#### Scenario: Connection failure
- **WHEN** the connection attempt fails or times out
- **THEN** a critical error popup SHALL appear with the error reason
- **AND** the connection label SHALL show "Connection failed"

### Requirement: Character panel workflow
The Character Panel SHALL provide: a text input for character description, checkpoint/LoRA selection, a 3×3 parameters grid (Seed, Steps, CFG, Sampler, Clip Skip, Colors, Denoise, Width, Height), and buttons for "Upload Image", "Generate Anchor", "Pixel Snap", and "Generate Directions" — executed in sequence.

#### Scenario: Generate button disabled during generation
- **WHEN** generation is in progress
- **THEN** the action buttons SHALL be disabled
- **AND** the status label SHALL show "Generating anchor..."

### Requirement: Animation panel workflow
The Animation Panel SHALL provide: an action selection list (multi-select), a 3×3 parameters grid, and buttons for "Generate Pose Boards", "Recover Frames", "Snap All Frames", and "Align Frames" — executed in sequence. It SHALL auto-load available pose frames from the `PoseRegistry` when available.

#### Scenario: Action presets listed
- **WHEN** the Animation Panel loads
- **THEN** the action list SHALL show all 9 presets with their frame counts

#### Scenario: Pose frames loaded from registry
- **WHEN** the backend connects and a `PoseRegistry` is instantiated
- **THEN** the generator SHALL check the registry for available OpenPose/depth frames
- **AND** SHALL pass them to `generate_pose_boards` when generating

### Requirement: Spritesheet panel workflow
The Sprite Sheet Panel SHALL provide: columns, cell size, FPS, action, and direction controls, with "Pack Sprite Sheet" and "Export" buttons. It SHALL display a preview of the packed sheet and sheet info.

#### Scenario: Pack with preview
- **WHEN** the user clicks "Pack Sprite Sheet"
- **THEN** the preview widget SHALL display the packed sheet
- **AND** the sheet info label SHALL show "Sheet: {w}x{h} | {cols}x{rows} cells | {cell}px | {n} frames"

### Requirement: Async worker pattern
Long-running operations SHALL run in `QThread`-based worker instances that emit `finished` and `error` signals.

#### Scenario: UI remains responsive during generation
- **WHEN** a generation operation is in progress
- **THEN** the main event loop SHALL remain responsive (buttons show disabled state, status updates)
