## ADDED Requirements

### Requirement: Pose registry directory structure
The `PoseRegistry` SHALL scan a given root directory for actions organized as `poses/<action>/openpose/frame_*.png` and `poses/<action>/depth/frame_*.png`.

#### Scenario: Scan available actions
- **WHEN** `PoseRegistry("poses").get_available_actions()` is called
- **THEN** it SHALL return a list of `ActionAvailability(action, openpose_count, depth_count)` for each subdirectory that has at least one frame file

#### Scenario: Get frame paths
- **WHEN** `get_frame_paths("walk", "openpose")` is called
- **THEN** it SHALL return a sorted list of `Path` objects matching `frame_*.png` in `poses/walk/openpose/`

#### Scenario: Action existence check
- **WHEN** `has_action("walk")` is called
- **THEN** it SHALL return `True` if `poses/walk/` exists, `False` otherwise

#### Scenario: Frame count query
- **WHEN** `get_frame_count("walk", "depth")` is called
- **THEN** it SHALL return the number of `frame_*.png` files in `poses/walk/depth/`

### Requirement: Placeholder generation
The system SHALL generate labeled placeholder images for actions/frames that lack pose assets, for visual debugging and layout testing.

#### Scenario: Single placeholder
- **WHEN** `generate_placeholder("walk", 0, 512, 512)` is called
- **THEN** it SHALL return a 512x512 RGBA image with dark gray background, bordered rectangle, and text showing action name, frame number, and "[PLACEHOLDER]"

#### Scenario: Batch placeholders
- **WHEN** `generate_placeholders_for_action("walk", 8, 512, 512)` is called
- **THEN** it SHALL return a list of 8 placeholder images, one per frame index
