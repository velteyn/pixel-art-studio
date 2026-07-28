## ADDED Requirements

### Requirement: Connected component sprite sheet splitting
The system SHALL split a sprite sheet image into individual frames using scipy connected component analysis.

#### Scenario: Split sprite sheet
- **WHEN** `split_sprite_sheet(image, min_size=10, merge_distance=20, vertical_gap=250)` is called
- **THEN** it SHALL compute a binary mask from the image (alpha > 10 OR any RGB channel > 10)
- **AND** label connected components via `scipy.ndimage.label`
- **AND** filter out components smaller than `min_size` pixels in both dimensions
- **AND** merge nearby boxes within `merge_distance` pixels
- **AND** merge column-aligned boxes with X-overlap >= 0.3 ratio and vertical gap <= `vertical_gap`
- **AND** sort boxes top-to-bottom, left-to-right
- **AND** return a list of cropped `PIL.Image.Image` frames

### Requirement: Path-based splitting
The system SHALL accept file paths for convenience.

#### Scenario: Split from file path
- **WHEN** `split_sprite_sheet_from_path("sheet.png")` is called
- **THEN** it SHALL open the image, call `split_sprite_sheet()`, and return the frame list

### Requirement: Paired OpenPose/Depth splitting
The system SHALL split a matched pair of OpenPose and Depth sprite sheets, saving frame pairs to a directory with numbered filenames.

#### Scenario: Split pose pair
- **WHEN** `split_pose_pair("openpose_sheet.png", "depth_sheet.png", output_dir, prefix="frame")` is called
- **THEN** it SHALL split both sheets, pair them by index (taking the smaller count), and save to `output_dir/openpose/frame_0001.png` and `output_dir/depth/frame_0001.png`
- **AND** return two lists: `(openpose_paths: list[Path], depth_paths: list[Path])`
