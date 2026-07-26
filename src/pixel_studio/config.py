from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path

logger = logging.getLogger(__name__)

CONFIG_PATH = Path("pixel_studio_config.json")


@dataclass
class AppConfig:
    backend_type: str = "sd-webui"
    backend_url: str = "http://127.0.0.1:7860"
    output_dir: str = "output"
    default_checkpoint: str = ""
    default_loras: list[str] = field(default_factory=list)
    default_steps: int = 30
    default_cfg: float = 7.0
    default_seed: int = -1
    pixel_snap_k_colors: int = 256
    cell_size: int = 256
    sprite_columns: int = 5
    sprite_fps: int = 10

    def save(self, path: str | Path | None = None) -> None:
        p = Path(path) if path else CONFIG_PATH
        with open(p, "w") as f:
            json.dump(asdict(self), f, indent=2)
        logger.info("Config saved to %s", p)

    @classmethod
    def load(cls, path: str | Path | None = None) -> AppConfig:
        p = Path(path) if path else CONFIG_PATH
        if p.exists():
            try:
                with open(p) as f:
                    data = json.load(f)
                return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
            except Exception:
                logger.warning("Failed to load config from %s, using defaults", p)
        return cls()
