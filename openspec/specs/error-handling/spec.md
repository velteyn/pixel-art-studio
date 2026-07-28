# Error Handling

## Purpose

Defines how the application reports errors, validates pre-conditions, manages button states, and provides user feedback through status messages and dialog boxes.

## Requirements

### Requirement: Error popup on async failure
When any async operation (generation, connection, model loading, snapping, alignment, export) fails, the system SHALL display a `QMessageBox.critical` with a human-readable error message and the operation name.

#### Scenario: Backend off during model refresh
- **WHEN** the user clicks "Refresh Models" and the backend is unreachable
- **THEN** a critical message box SHALL appear with a message like "Connection failed: could not reach backend at {url}"
- **AND** the status label SHALL show the error message

#### Scenario: Backend off during generation
- **WHEN** the user clicks "Generate Anchor" and the backend connection has been lost
- **THEN** a critical message box SHALL appear explaining the connection failure
- **AND** the "Generate Anchor" button SHALL be re-enabled

#### Scenario: Generation timeout
- **WHEN** a generation operation does not complete within 120 seconds
- **THEN** a critical message box SHALL appear with "Generation timed out after 120 seconds"
- **AND** the worker SHALL be stopped and buttons re-enabled

### Requirement: Pre-condition validation
Every user-triggered operation SHALL validate its pre-conditions before starting and show a `QMessageBox.warning` if they are not met.

#### Scenario: No backend connected
- **WHEN** the user triggers any generation or model-loading operation without a connected backend
- **THEN** a warning message box SHALL appear with "Connect to a backend first"
- **AND** no network request SHALL be made

#### Scenario: No anchor image for directions
- **WHEN** the user clicks "Generate Directions" without a generated anchor
- **THEN** a warning message box SHALL appear with "Generate a character anchor first"
- **AND** no generation SHALL occur

#### Scenario: No frames for snap all
- **WHEN** the user clicks "Snap All Frames" without recovered frames
- **THEN** a warning message box SHALL appear with "Recover frames first"
- **AND** no snapping SHALL occur

#### Scenario: No frames for alignment
- **WHEN** the user clicks "Align Frames" without snapped frames
- **THEN** a warning message box SHALL appear with "Snap frames first"
- **AND** no alignment SHALL occur

#### Scenario: No frames for sprite sheet
- **WHEN** the user clicks "Pack Sprite Sheet" without loaded frames
- **THEN** a warning message box SHALL appear with "No frames to pack"
- **AND** no packing SHALL occur

### Requirement: Status bar feedback
Every user-facing operation SHALL update the status bar with a descriptive message indicating what is happening.

#### Scenario: Progress messages
- **WHEN** a generation, snapping, alignment, or export operation is in progress
- **THEN** the status bar SHALL show a message like "Generating anchor...", "Pixel snapping...", "Aligning frames...", or "Packing sprite sheet..."

#### Scenario: Completion message
- **WHEN** an operation completes successfully
- **THEN** the status bar SHALL show a success message like "Anchor generated", "8 frames aligned", or "Saved: {path}"

#### Scenario: Error message persists
- **WHEN** an operation fails
- **THEN** the status bar SHALL show the error message until the next operation starts

### Requirement: Button state management
All action buttons SHALL be disabled while their associated operation is in progress and re-enabled when the operation completes (success or failure).

#### Scenario: Double-click prevention
- **WHEN** the user clicks a button while its operation is running
- **THEN** the click SHALL have no effect (button is disabled)

#### Scenario: Re-enable on error
- **WHEN** an operation fails with an error
- **THEN** ALL buttons that were disabled for that operation SHALL be re-enabled

### Requirement: Typed API exceptions
The API clients SHALL raise specific exceptions instead of silently returning empty results on failure.

#### Scenario: Connection refused
- **WHEN** the backend URL is unreachable
- **THEN** the client SHALL raise a `ConnectionError` with the URL and reason

#### Scenario: HTTP error response
- **WHEN** the backend returns a non-200 status code
- **THEN** the client SHALL raise a `BackendError` with the status code and response body

#### Scenario: Timeout
- **WHEN** a backend request does not respond within the timeout period
- **THEN** the client SHALL raise a `TimeoutError` with the operation name
