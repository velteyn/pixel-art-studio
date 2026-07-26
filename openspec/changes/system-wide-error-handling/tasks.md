## 1. Error Handling Infrastructure

- [x] 1.1 Create `src/pixel_studio/gui/error_handler.py` with `show_error(parent, title, message)` and `show_warning(parent, title, message)` helpers wrapping QMessageBox
- [x] 1.2 Define typed exceptions in `src/pixel_studio/api/exceptions.py`: `ConnectionError`, `TimeoutError`, `BackendError`

## 2. API Client Hardening

- [x] 2.1 Update `webui_client.py` — replace silent `except` blocks with typed exception raises for connection, timeout, and HTTP errors
- [x] 2.2 Update `comfyui_client.py` — replace silent `except` blocks with typed exception raises; add timeout exception for workflow polling
- [x] 2.3 Add 5-second connection timeout to `is_connected()` in both clients

## 3. Character Panel Error Handling

- [x] 3.1 Add pre-condition check to `_on_generate` — verify backend connected before generation
- [x] 3.2 Add pre-condition check to `_on_snap` — verify anchor image exists before snapping
- [x] 3.3 Add pre-condition check to `_on_generate_directions` — verify backend connected and snapped image exists
- [x] 3.4 Add pre-condition check to `_refresh_models` — verify backend connected before model listing
- [x] 3.5 Update `GenerateWorker.error` handler to call `show_error` and update status label
- [x] 3.6 Ensure all buttons disable during operations and re-enable on completion/error

## 4. Animation Panel Error Handling

- [x] 4.1 Add pre-condition check to `_on_generate` — verify backend connected and anchor image exists
- [x] 4.2 Add pre-condition check to `_on_recover` — verify pose boards exist
- [x] 4.3 Add pre-condition check to `_on_snap_all` — verify recovered frames exist
- [x] 4.4 Add pre-condition check to `_on_align` — verify snapped frames exist
- [x] 4.5 Update `GenerateWorker.error` handler to call `show_error` and update status label
- [x] 4.6 Ensure all buttons disable during operations and re-enable on completion/error

## 5. Spritesheet Panel Error Handling

- [x] 5.1 Add pre-condition check to `_on_pack` — verify frames list is non-empty
- [x] 5.2 Wrap `pack_spritesheet` call in try/except with `show_error` on failure
- [x] 5.3 Update status bar on success with output path

## 6. Main Window & Connection Error Handling

- [x] 6.1 Add 5-second timeout to connection attempt in `_connect_backend`
- [x] 6.2 Show `show_error` popup on connection failure with error reason
- [x] 6.3 Update status bar throughout connection lifecycle (Connecting... → Connected / Failed)

## 7. Status Bar Consistency

- [x] 7.1 Audit all `_status_label.setText` calls across panels — ensure every operation start, success, and failure updates the label
- [x] 7.2 Ensure status messages are descriptive (e.g., "Generating anchor..." not just "Working...")
