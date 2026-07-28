"""ControlNet unit builders for experiment scripts.

Mirrors the main codebase's controlnet_engine.py but isolated
so experiments don't depend on main pipeline internals.
"""

from __future__ import annotations

from typing import Any


def build_openpose_unit(image_b64: str, weight: float = 1.0) -> dict[str, Any]:
    return {
        "enabled": True,
        "input_image": image_b64,
        "module": "none",
        "model": "control_v11p_sd15_openpose",
        "weight": weight,
        "resize_mode": "Resize and Fill",
        "control_mode": "Balanced",
    }


def build_depth_unit(image_b64: str, weight: float = 0.4) -> dict[str, Any]:
    return {
        "enabled": True,
        "input_image": image_b64,
        "module": "none",
        "model": "control_v11f1p_sd15_depth",
        "weight": weight,
        "resize_mode": "Resize and Fill",
        "control_mode": "Balanced",
    }


def build_reference_unit(image_b64: str, weight: float = 0.8) -> dict[str, Any]:
    return {
        "enabled": True,
        "input_image": image_b64,
        "module": "reference_adain+attn",
        "model": "None",
        "weight": weight,
        "resize_mode": "Resize and Fill",
        "control_mode": "Balanced",
    }
