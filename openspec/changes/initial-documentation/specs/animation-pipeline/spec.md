## ADDED Requirements

### Requirement: Pose board generation
The system SHALL generate pose boards for each selected action using `img2img` with the south anchor as source, strength 0.70, on a 2048x1536 canvas arranged in a 4-column × 3-row grid.

#### Scenario: Generate pose board for an action
- **WHEN** `generate_pose_boards(backend, anchor, output_dir, actions=["walk"])` is called
- **THEN** the system SHALL produce a pose board image at `{action}-poseboard-raw.png`
- **AND** the board SHALL contain the action's frame count in the first N cells of the grid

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
The system SHALL recover individual frames from a pose board by dividing it into a 4-column grid, detecting foreground pixels (non-green), and cropping each cell to its bounding box with padding.

#### Scenario: Recover frames from pose board
- **WHEN** `recover_frames(pose_board, output_dir, action_name="walk", expected_frames=8)` is called
- **THEN** the system SHALL produce up to 8 cropped frame images in the output directory
- **AND** each frame SHALL be cropped to the foreground bounding box with 10px padding

#### Scenario: Empty cell handled
- **WHEN** a grid cell contains no foreground pixels (all chroma green)
- **THEN** the system SHALL log a warning and skip that frame

### Requirement: Frame alignment
The system SHALL align recovered frames by centering each sprite horizontally at `anchor_x=128` and placing the feet at `anchor_y=255` within a 256×256 cell.

#### Scenario: Align frames to anchor point
- **WHEN** `align_frames(frames, output_dir, cell_size=256)` is called
- **THEN** each output frame SHALL be a 256×256 RGBA image with the sprite centered at `(128, 255)`
- **AND** sprites that exceed cell bounds SHALL be clamped (not wrapped)

### Requirement: Frame snap pass
After recovery, all frames SHALL be pixel-snapped using `pixel_snap_image` to ensure consistent palette and pixel grid alignment across the animation sequence.

#### Scenario: Snap all frames
- **WHEN** the user triggers "Snap All Frames"
- **THEN** every recovered frame SHALL be pixel-snapped to 256×256
- **AND** snapped frames SHALL replace the recovered frames in memory
