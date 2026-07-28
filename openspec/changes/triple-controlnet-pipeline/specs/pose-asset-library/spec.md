## ADDED Requirements

### Requirement: Bundled pose sprite sheets
The project SHALL ship with premade pose sprite sheets for standard animation actions. Each action SHALL have matching OpenPose and Depth sprite sheets organized in a `poses/<action>/` directory structure.

#### Scenario: Standard movement poses available
- **WHEN** the project is installed
- **THEN** the following actions SHALL have bundled pose assets: run, walk, idle, jump, roll
- **AND** each action directory SHALL contain `openpose/` and `depth/` subdirectories with individual frame PNGs

#### Scenario: Standard combat poses available
- **WHEN** the project is installed
- **THEN** the following actions SHALL have bundled pose assets: punch, kick, hit, drinking, fullcombat
- **AND** each action directory SHALL contain `openpose/` and `depth/` subdirectories with individual frame PNGs

### Requirement: Pose asset registry
The system SHALL maintain a registry of available poses that tracks which actions have valid OpenPose and Depth frames, and which are missing or incomplete.

#### Scenario: Registry lists available poses
- **WHEN** the user opens the Animation Studio tab
- **THEN** the system SHALL scan the `poses/` directory and populate the action list with available poses
- **AND** each action SHALL show the number of available frames

#### Scenario: Registry detects missing poses
- **WHEN** an action directory exists but has no frames in `openpose/` or `depth/`
- **THEN** the registry SHALL mark that action as "incomplete"
- **AND** the UI SHALL indicate which frames are missing

### Requirement: Placeholder generation for missing poses
When a pose is missing for a selected action, the system SHALL generate a placeholder frame instead of failing. The placeholder SHALL be a clearly labeled blank frame that the user can replace manually.

#### Scenario: Missing OpenPose frame generates placeholder
- **WHEN** the system needs an OpenPose frame for action X but the frame file does not exist
- **THEN** the system SHALL generate a 512x512 RGBA image with a transparent background
- **AND** the image SHALL contain text: "PLACEHOLDER: Missing frame N for action X"
- **AND** the status label SHALL warn: "Missing pose frame N for action X — generated placeholder"

#### Scenario: All frames missing generates all placeholders
- **WHEN** an action has no pose frames at all
- **THEN** the system SHALL generate placeholder frames for all expected frames
- **AND** the animation generation SHALL proceed with placeholders
- **AND** the user SHALL be notified that manual frame creation is needed

### Requirement: Enhanced importer from anim_workshop
The Import Poses dialog SHALL support importing directly from the anim_workshop `poses/ControlnetReferences/` directory, detecting paired OpenPose+Depth sprite sheets and splitting them into individual frames.

#### Scenario: Import from anim_workshop directory
- **WHEN** the user selects an anim_workshop sprite sheet file
- **THEN** the importer SHALL automatically detect the paired depth file (same name pattern)
- **AND** split both into individual frames using the pose_splitter algorithm
- **AND** save to `poses/<user-specified-name>/openpose/` and `poses/<user-specified-name>/depth/`

#### Scenario: Import standalone sprite sheet
- **WHEN** the user selects a single sprite sheet file without a matching depth file
- **THEN** the importer SHALL split only the OpenPose sheet
- **AND** the depth directory SHALL be left empty (placeholder mode)

### Requirement: Pose frame naming convention
All imported pose frames SHALL follow the naming convention `frame_NNNN.png` (4-digit zero-padded) within their action directory. Frames SHALL be sorted left-to-right, top-to-bottom from the source sprite sheet.

#### Scenario: Sequential frame numbering
- **WHEN** a sprite sheet with 6 poses is imported as "run"
- **THEN** the files SHALL be named `frame_0001.png` through `frame_0006.png`
- **AND** the ordering SHALL match the left-to-right, top-to-bottom position in the source image
