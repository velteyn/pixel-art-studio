# Backend API

## Purpose

Defines the REST API client interfaces for communicating with AUTOMATIC1111 SD WebUI and ComfyUI backends, including model management, image generation, and error handling.

## Requirements

### Requirement: WebUI client connects to AUTOMATIC1111
The WebUIClient SHALL connect to an AUTOMATIC1111 SD WebUI instance via its REST API. The client SHALL use `httpx.AsyncClient` for all HTTP communication. Connection and request failures SHALL raise typed exceptions instead of returning empty results.

#### Scenario: Successful connection
- **WHEN** `WebUIClient.connect(url)` is called with a valid WebUI URL
- **THEN** `is_connected()` SHALL return `True`

#### Scenario: Connection failure
- **WHEN** `WebUIClient.connect(url)` is called with an unreachable URL
- **THEN** `is_connected()` SHALL return `False`

#### Scenario: Connection refused raises exception
- **WHEN** a request to the backend fails with a connection error
- **THEN** the client SHALL raise a `ConnectionError` with the URL and failure reason

### Requirement: ComfyUI client connects to ComfyUI
The ComfyUIClient SHALL connect to a ComfyUI instance via its REST API and WebSocket. The client SHALL poll `/history/{prompt_id}` to retrieve completed workflow outputs. Connection and request failures SHALL raise typed exceptions.

#### Scenario: Successful connection
- **WHEN** `ComfyUIClient.connect(url)` is called with a valid ComfyUI URL
- **THEN** `is_connected()` SHALL return `True`

#### Scenario: Workflow execution timeout raises exception
- **WHEN** a workflow does not complete within 150 seconds
- **THEN** the client SHALL raise a `TimeoutError` with the operation name

### Requirement: Model listing
Both clients SHALL return checkpoint, VAE, LoRA, and ControlNet model lists. Failures SHALL raise exceptions.

#### Scenario: Model listing failure
- **WHEN** `list_checkpoints()`, `list_loras()`, or `list_controlnet_models()` fails due to a connection error
- **THEN** the client SHALL raise a `ConnectionError`

### Requirement: Image generation
Both clients SHALL support `txt2img` and `img2img` generation. Failures SHALL raise exceptions.

#### Scenario: Generation failure raises exception
- **WHEN** `txt2img()` or `img2img()` fails due to a backend error
- **THEN** the client SHALL raise a `BackendError` with the status code and response details
