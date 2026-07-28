## MODIFIED Requirements

### Requirement: Image generation
Both clients SHALL support `txt2img` and `img2img` generation with ControlNet support. The `controlnet` parameter SHALL accept a list of ControlNet unit dicts for multi-unit conditioning. Failures SHALL raise exceptions.

#### Scenario: txt2img with multiple ControlNet units
- **WHEN** `txt2img()` is called with `controlnet` as a list of 2-3 dicts
- **THEN** the payload SHALL include all ControlNet units in `alwayson_scripts.controlnet.args`
- **AND** each unit SHALL be sent with its own model, module, weight, and input_image

#### Scenario: img2img with ControlNet
- **WHEN** `img2img()` is called with `controlnet` as a list of ControlNet unit dicts
- **THEN** the payload SHALL include all ControlNet units in `alwayson_scripts.controlnet.args`
- **AND** the ControlNet units SHALL be applied to the init_image

#### Scenario: img2img without ControlNet
- **WHEN** `img2img()` is called with `controlnet=None`
- **THEN** the payload SHALL NOT include `alwayson_scripts`
- **AND** the generation SHALL proceed as pure img2img

#### Scenario: Generation failure raises exception
- **WHEN** `txt2img()` or `img2img()` fails due to a backend error
- **THEN** the client SHALL raise a `BackendError` with the status code and response details
