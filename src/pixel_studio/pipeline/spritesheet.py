from __future__ import annotations

import json
import logging
from pathlib import Path

from PIL import Image

logger = logging.getLogger(__name__)


def pack_spritesheet(
    frames: list[Image.Image],
    output_path: str | Path,
    columns: int = 5,
    cell_size: int = 256,
    padding: int = 0,
    fps: int = 10,
    action_name: str = "action",
    direction: str = "s",
    anchor: tuple[int, int] = (128, 255),
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(frames)
    rows = (n + columns - 1) // columns if n > 0 else 1

    sheet_w = columns * cell_size + (columns - 1) * padding
    sheet_h = rows * cell_size + (rows - 1) * padding

    sheet = Image.new("RGBA", (sheet_w, sheet_h), (0, 0, 0, 0))

    if n == 0:
        sheet.save(output_path)
    else:
        for idx, frame in enumerate(frames):
            r = idx // columns
            c = idx % columns
            x = c * (cell_size + padding)
            y = r * (cell_size + padding)

            if frame.size != (cell_size, cell_size):
                frame = frame.resize((cell_size, cell_size), Image.NEAREST)

            sheet.paste(frame, (x, y))

        sheet.save(output_path)
    logger.info("Saved spritesheet: %s (%dx%d, %d frames)", output_path, sheet_w, sheet_h, n)

    manifest = {
        "version": 1,
        "action": action_name,
        "direction": direction,
        "spritesheet": output_path.name,
        "frameWidth": cell_size,
        "frameHeight": cell_size,
        "columns": columns,
        "rows": rows,
        "frames": n,
        "fps": fps,
        "anchor": {"x": anchor[0], "y": anchor[1]},
    }

    manifest_path = output_path.parent / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    return output_path


def create_preview_gif(
    frames: list[Image.Image],
    output_path: str | Path,
    fps: int = 10,
) -> Path:
    output_path = Path(output_path)
    if not frames:
        return output_path

    duration = int(1000 / fps)
    frames_rgb = [f.convert("RGBA") for f in frames]
    frames_rgb[0].save(
        output_path,
        save_all=True,
        append_images=frames_rgb[1:],
        duration=duration,
        loop=0,
    )
    logger.info("Saved preview GIF: %s", output_path)
    return output_path
