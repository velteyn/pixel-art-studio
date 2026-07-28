## ADDED Requirements

### Requirement: AppConfig dataclass
The system SHALL provide an `AppConfig` dataclass with the following fields and defaults:

| Field                | Type       | Default              |
|----------------------|------------|----------------------|
| backend_type         | str        | `"sd-webui"`         |
| backend_url          | str        | `"http://127.0.0.1:7860"` |
| output_dir           | str        | `"output"`           |
| default_checkpoint   | str        | `""`                 |
| default_loras        | list[str]  | `[]`                 |
| default_steps        | int        | `30`                 |
| default_cfg          | float      | `7.0`                |
| default_seed         | int        | `-1`                 |
| pixel_snap_k_colors  | int        | `256`                |
| cell_size            | int        | `256`                |
| sprite_columns       | int        | `5`                  |
| sprite_fps           | int        | `10`                 |

#### Scenario: Default config
- **WHEN** `AppConfig()` is constructed with no arguments
- **THEN** all fields SHALL have their default values

### Requirement: JSON persistence
`AppConfig` SHALL be serializable to and deserializable from JSON via `save(path)` and `load(path)` class methods.

#### Scenario: Save and load roundtrip
- **WHEN** `config.save(path)` is called
- **THEN** a JSON file SHALL be written to `path`
- **AND** `AppConfig.load(path)` SHALL return an `AppConfig` with identical field values

#### Scenario: Missing config file
- **WHEN** `AppConfig.load(path)` is called and `path` does not exist
- **THEN** a default `AppConfig()` SHALL be returned

#### Scenario: Corrupt config file
- **WHEN** `AppConfig.load(path)` is called and the file contains invalid JSON
- **THEN** a warning SHALL be logged and a default `AppConfig()` SHALL be returned

### Requirement: Config file location
The default config file path SHALL be `pixel_studio_config.json` in the current working directory.

#### Scenario: Default path
- **WHEN** `save()` or `load()` is called without a path argument
- **THEN** the file SHALL be read from or written to `pixel_studio_config.json`
