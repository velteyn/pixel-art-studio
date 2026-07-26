## Context

Pixel Art Studio's GUI panels call async pipeline and API functions via `GenerateWorker(QThread)`. Currently, errors in those coroutines either:
- Get swallowed by bare `except Exception: pass` in the API clients
- Crash silently in the QThread with no signal emitted
- Show up only as uncaught exceptions in the log file

The result: clicking buttons when the backend is down, models are missing, or images aren't loaded produces zero user feedback. The application appears frozen or broken.

## Goals / Non-Goals

**Goals:**
- Every user-facing operation SHALL show a status message while running and a result or error when done.
- Every async failure SHALL produce a `QMessageBox.critical` with a human-readable message.
- Every button-triggered operation SHALL validate pre-conditions before starting and warn the user if they're not met.
- API clients SHALL raise typed exceptions instead of silently returning empty results.
- Connection attempts SHALL time out after 5 seconds with a clear error.

**Non-Goals:**
- Structured logging or error analytics — that's observability, not UX.
- Retry logic or auto-reconnection — the user can retry manually.
- Error recovery in the pipeline itself — we surface errors, not hide them.
- Changing the `BackEnd` abstract interface signature.

## Decisions

### 1. Centralized `show_error` helper

A single utility function `show_error(parent, title, message)` wraps `QMessageBox.critical`. Every panel calls this on failure. This avoids scattering QMessageBox imports and constructor calls across 6+ files.

**Alternatives considered:**
- Signal-based error reporting (overkill — QMessageBox is already synchronous and fine for this)
- Status-bar-only errors (too easy to miss for critical failures)

### 2. Typed exceptions in API layer

Replace `except Exception: return []` with specific exceptions:
- `ConnectionError` — backend unreachable or refused
- `TimeoutError` — operation took too long
- `BackendError` — backend returned an error response

These propagate to the GUI layer where `GenerateWorker.error` signal or a try/except displays them.

**Alternatives considered:**
- Result objects with error fields (adds complexity without benefit at this scale)
- Generic `RuntimeError` (loses the ability to show different messages for connection vs. generation failures)

### 3. Pre-condition checks at panel level

Each button handler checks its own pre-conditions before spawning a worker:
- Backend connected? → `QMessageBox.warning` "Connect to a backend first"
- Image loaded? → `QMessageBox.warning` "Generate an anchor first"
- Models loaded? → `QMessageBox.warning` "Refresh models first"

This is simpler than a centralized validator and keeps each panel self-documenting.

### 4. Button state management

Each panel tracks which buttons should be disabled during operations. The existing pattern (disable on click, re-enable on finish/error) is correct but incomplete — we need to ensure EVERY button follows this pattern, including Refresh Models, Snap All, Align, etc.

### 5. Connection timeout

Use `httpx` timeout parameter (already set to 120s for generation) but add a shorter 5s timeout specifically for `is_connected()` checks. A dead backend shouldn't make the user wait 2 minutes.

## Risks / Trade-offs

| Risk | Mitigation |
|------|------------|
| QMessageBox blocks the event loop during display | Acceptable — errors are infrequent and the user needs to acknowledge them |
| Typed exceptions may miss edge cases | Fall back to catching `Exception` at the panel level with a generic message |
| Too many popups annoys users | Only show popups for actual errors; use status bar for progress/info messages |
| Worker thread exceptions are hard to catch | Use the existing `error` signal pattern — all workers must emit it on failure |
