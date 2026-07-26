## Why

Clicking "Refresh Models" when Stable Diffusion is off produces no response — no error popup, no status message, nothing. The user has no idea what happened. This same problem affects every async operation across the app: generation, connection, recovery, snapping, alignment, and export. Without consistent error feedback, the application feels broken and users cannot troubleshoot basic issues like a powered-off backend.

## What Changes

- Add a centralized error handler that catches exceptions from all async operations and displays a `QMessageBox.critical` with a human-readable message.
- Add pre-condition checks before every operation (backend connected, images loaded, directories writable) with clear warning popups when conditions aren't met.
- Replace silent `except Exception: pass` blocks in API clients with typed exceptions that propagate to the GUI layer.
- Add timeout handling for backend connection attempts (5s) and generation operations (configurable, default 120s).
- Add status bar messages for every user-facing operation (connecting, generating, snapping, etc.) so the user always knows what's happening.
- Make all buttons correctly disable/enable around operations to prevent double-submission.

## Capabilities

### New Capabilities
- `error-handling`: System-wide error catching, user-facing error popups, pre-condition validation, timeout handling, and status feedback

### Modified Capabilities
- `gui-layout`: Add status bar message requirements for all operations, button state management during async work
- `backend-api`: Replace silent error swallowing with typed exceptions that bubble up to the GUI

## Impact

- **Code**: All files under `gui/` (panels, dialogs, main window) and `api/` (both clients)
- **New file**: Likely a small `gui/error_handler.py` or utility module for the centralized popup logic
- **Dependencies**: None added
- **Risk**: Low — purely additive error paths; no behavioral changes to core pipeline
