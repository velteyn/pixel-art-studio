## MODIFIED Requirements

### Requirement: BackEnd abstraction
The system SHALL provide an abstract `BackEnd` interface that all SD backend clients implement. The interface SHALL define: `connect(url)`, `is_connected()`, `list_checkpoints()`, `list_vaes()`, `list_loras()`, `list_controlnet_models()`, `list_controlnet_modules()`, `switch_checkpoint(name)`, `txt2img(...)`, and `img2img(...)`.

#### Scenario: Interface compliance
- **WHEN** a new backend client is created
- **THEN** it SHALL implement all abstract methods of `BackEnd` and be usable anywhere a `BackEnd` is accepted

#### Scenario: ControlNet support in generation methods
- **WHEN** `txt2img()` or `img2img()` is called with a `controlnet` parameter
- **THEN** the parameter SHALL be a `list[dict] | None` where each dict represents one ControlNet unit
- **AND** the backend SHALL pass the list to the underlying API

#### Scenario: Sampler and clip_skip forwarded
- **WHEN** `txt2img()` or `img2img()` is called with `sampler_name` and `clip_skip`
- **THEN** WebUI SHALL include `sampler_name` in the payload and `override_settings.CLIP_stop_at_last_layers` when `clip_skip > 1`
- **AND** ComfyUI SHALL use the sampler name in the KSampler node and insert a `CLIPSetLastLayer` node when `clip_skip > 1`

### Requirement: WebUI client connects to AUTOMATIC1111
The `WebUIClient` SHALL connect to an AUTOMATIC1111 SD WebUI instance via its REST API (`/sdapi/v1/*`). The client SHALL use `httpx.AsyncClient` for all HTTP communication. Connection and request failures SHALL raise typed exceptions.

#### Scenario: Successful connection
- **WHEN** `WebUIClient.connect(url)` is called with a valid WebUI URL
- **THEN** `is_connected()` SHALL return `True`

#### Scenario: Connection failure
- **WHEN** `WebUIClient.connect(url)` is called with an unreachable URL
- **THEN** `is_connected()` SHALL return `False`

### Requirement: ComfyUI client connects to ComfyUI
The `ComfyUIClient` SHALL connect to a ComfyUI instance via its REST API. The client SHALL poll `/history/{prompt_id}` to retrieve completed workflow outputs.

#### Scenario: Successful connection
- **WHEN** `ComfyUIClient.connect(url)` is called with a valid ComfyUI URL
- **THEN** `is_connected()` SHALL return `True`

#### Scenario: Workflow execution
- **WHEN** `txt2img()` or `img2img()` is called
- **THEN** the client SHALL submit a workflow to `/prompt`, poll `/history/{id}` until completion, and return the resulting images
- **AND** SHALL timeout after 150 seconds if no result is received

### Requirement: Model listing
Both clients SHALL return checkpoint, VAE, LoRA, and ControlNet model lists as `ModelInfo` or `ControlNetInfo` dataclasses.

#### Scenario: List checkpoints
- **WHEN** `list_checkpoints()` is called on a connected backend
- **THEN** the client SHALL return a list of `ModelInfo(title, name)` objects representing all available checkpoints

#### Scenario: List LoRAs
- **WHEN** `list_loras()` is called on a connected backend
- **THEN** the client SHALL return a list of `ModelInfo(name, path)` objects representing all available LoRAs

#### Scenario: ComfyUI workflow graph built in code (LoRA + ControlNet)
- **WHEN** `ComfyUIClient.txt2img()` or `img2img()` is called with `loras` and/or `controlnet`
- **THEN** the client SHALL build the workflow graph in code and inject it via `POST /prompt`
- **AND** LoRAs SHALL be inserted as a `LoraLoader` chain (`lora_name`, `strength_model`, `strength_clip`) feeding KSampler model and CLIP text encoders (clip_skip applied after LoRAs)
- **AND** each ControlNet unit image SHALL be uploaded via `/upload/image`, then applied with `LoadImage` → `ControlNetLoader` (`control_net_name` with `.pth` default) → `ControlNetApplyAdvanced` chained into KSampler positive/negative
- **AND** WebUI-only reference units (`module` starting `reference`, model `None`) SHALL be skipped on ComfyUI (logged)
- **AND** `txt2img`/`img2img` seeding of unit images SHALL NOT require any user-saved workflow JSON or custom nodes
- **AND** `seed = -1` (Random) SHALL be resolved to a fresh random 32-bit seed per request (not a fixed seed 0) so repeated Generate clicks produce different images
- **AND** KSampler `scheduler` SHALL be configurable (`normal` default, `karras` used by the Inzaniak-style anchor pipeline)

### Requirement: Image generation
Both clients SHALL support `txt2img` (text-to-image) and `img2img` (image-to-image) generation with configurable prompt, negative prompt, dimensions, steps, CFG scale, seed, checkpoint, loras, controlnet, sampler_name, clip_skip, and scheduler.

#### Scenario: txt2img generation
- **WHEN** `txt2img(prompt=..., width=1024, height=1024)` is called
- **THEN** the client SHALL return an `ImageResult` containing at least one `PIL.Image.Image`

#### Scenario: img2img generation
- **WHEN** `img2img(prompt=..., image=<PIL.Image>)` is called
- **THEN** the client SHALL encode the input image, submit it to the backend, and return an `ImageResult` with the generated image(s)
