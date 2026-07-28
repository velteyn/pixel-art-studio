## MODIFIED Requirements

### Requirement: Pose board generation
The system SHALL generate pose boards for selected actions using `img2img` (fallback) or per-frame `txt2img` with triple-ControlNet (primary) on a configurable canvas (default 2048x1536, 4-column × 3-row grid).

#### Scenario: Generate pose board for an action
- **WHEN** `generate_pose_boards(backend, anchor, output_dir, actions=["walk"])` is called
- **THEN** the system SHALL produce a pose board image at `{action}-poseboard-raw.png`
- **AND** the board SHALL contain the action's frame count in the first N cells of the grid

### Requirement: Triple-ControlNet pose generation
When ControlNet is available and pose frames are loaded from the registry, the system SHALL use per-frame txt2img with three ControlNet units per frame.

#### Scenario: Frame 1 uses OpenPose + Depth only
- **WHEN** generating the first frame of an action
- **THEN** the ControlNet units SHALL be OpenPose (weight 1.0) and Depth (weight 0.4) only
- **AND** no Reference unit SHALL be used for frame 1

#### Scenario: Frames 2+ add Reference
- **WHEN** generating frames 2 through N
- **THEN** a Reference ControlNet unit (reference_adain+attn, weight 0.8) SHALL be added using the first frame's output as reference

#### Scenario: Fallback when ControlNet unavailable
- **WHEN** `controlnet_available=False` or no pose frames are loaded
- **THEN** pose generation SHALL use `img2img` with the anchor as source (no ControlNet)

### Requirement: Action presets
The system SHALL support 9 action presets with fixed frame counts:

| Action  | Frames | Description                    |
|---------|--------|--------------------------------|
| idle    | 10     | Breathing, weight shift        |
| walk    | 8      | Walk cycle                     |
| run     | 8      | Running cycle                  |
| attack  | 8      | Attack sequence                |
| hurt    | 6      | Damage reaction                |
| jump    | 6      | Jump arc                       |
| death   | 10     | Death/fall sequence            |
| shoot   | 6      | Ranged attack                  |
| slash   | 8      | Melee slash                    |

#### Scenario: All presets defined
- **WHEN** `POSE_PRESETS` is accessed
- **THEN** it SHALL contain entries for all 9 actions, each with `frames` (int) and `prompt_block` (str) keys

### Requirement: Frame recovery via chroma masking
The system SHALL recover individual frames from a pose board by detecting foreground pixels (non-chroma-green), computing each frame's bounding box, and cropping.

#### Scenario: Recover frames from pose board
- **WHEN** `recover_frames(pose_board, output_dir, action_name="walk", expected_frames=8)` is called
- **THEN** the system SHALL produce up to 8 cropped frame images in the output directory
- **AND** each frame SHALL be cropped to the foreground bounding box with padding

#### Scenario: Empty cell handled
- **WHEN** a grid cell contains no foreground pixels (all chroma green)
- **THEN** the system SHALL log a warning and skip that frame

### Requirement: Frame alignment
The system SHALL align recovered frames by centering each sprite horizontally with feet at a fixed baseline within a 256×256 cell.

#### Scenario: Align frames to anchor point
- **WHEN** `align_frames(frames, output_dir, cell_size=256)` is called
- **THEN** each output frame SHALL be a 256×256 RGBA image with the sprite foot-baseline anchored
- **AND** sprites that exceed cell bounds SHALL be clamped (not wrapped)

### Requirement: Frame snap pass
After recovery, all frames SHALL be pixel-snapped using `pixel_snap_image` to ensure consistent palette and pixel grid alignment across the animation sequence.

#### Scenario: Snap all frames
- **WHEN** the user triggers "Snap All Frames"
- **THEN** every recovered frame SHALL be pixel-snapped to 256×256
- **AND** snapped frames SHALL replace the recovered frames in memory

### Requirement: Configurable generation parameters
`generate_pose_boards` SHALL accept `checkpoint`, `loras`, `seed`, `strength`, `steps`, `cfg_scale`, `sampler`, `clip_skip`, `canvas_w`, `canvas_h`, `controlnet_available`, `weight_openpose`, `weight_depth`, `weight_reference`, `openpose_frames`, and `depth_frames` kwargs with defaults.
