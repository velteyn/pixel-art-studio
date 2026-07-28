# GUI Layout

## Purpose

Defines the visual structure, widget arrangement, and user interaction patterns for all panels and dialogs in the application.

## Requirements

### Requirement: Status bar shows operation progress
The status bar SHALL display a message for every user-triggered operation, updated at operation start, completion, and failure.

#### Scenario: All operations have status messages
- **WHEN** the user clicks any action button (Generate, Refresh, Snap, Align, Pack, Connect, etc.)
- **THEN** the status bar SHALL immediately show a message describing the in-progress operation

### Requirement: All buttons manage state during operations
Every action button in every panel SHALL disable itself when its operation starts and re-enable when it finishes.

#### Scenario: Character panel button states
- **WHEN** "Generate Anchor" is clicked
- **THEN** "Generate Anchor", "Pixel Snap", and "Generate Directions" SHALL all be disabled
- **AND** upon completion or error, the appropriate buttons SHALL be re-enabled

#### Scenario: Animation panel button states
- **WHEN** "Generate Pose Boards" is clicked
- **THEN** all four action buttons SHALL be disabled
- **AND** upon completion, "Recover Frames" SHALL be enabled and others remain disabled until their turn

### Requirement: Backend connection flow
The Connect button SHALL open a SettingsDialog where the user selects backend type and enters a URL. On confirmation, the system SHALL instantiate the appropriate client, attempt connection with a 5-second timeout, and propagate the backend to all panels. On failure, a critical error popup SHALL be shown.

#### Scenario: Successful connection
- **WHEN** the user enters a valid URL and clicks OK
- **THEN** the connection label SHALL show "Connected: {type} @ {url}"
- **AND** both CharacterPanel and AnimationPanel SHALL receive the backend reference
- **AND** the status bar SHALL show "Connected"

#### Scenario: Connection failure
- **WHEN** the connection attempt fails or times out after 5 seconds
- **THEN** a critical message box SHALL appear with the error reason
- **AND** the connection label SHALL show "Connection failed"
- **AND** the backend reference SHALL remain `None`

#### Scenario: Connection timeout
- **WHEN** the backend does not respond within 5 seconds during connection
- **THEN** the connection SHALL be treated as a failure with a timeout message
