"""Small GUI image helpers."""
from __future__ import annotations

from PIL import Image
from PyQt6.QtGui import QImage


def pil_to_qimage(image: Image.Image) -> QImage:
    """Convert a PIL image to an owning QImage.

    QImage does not copy the buffer it is constructed from. Building it from a
    temporary bytes object can leave a dangling pointer, which renders as a
    blank/transparent preview on Windows. Keep ``data`` alive and deep-copy via
    ``.copy()`` before returning.
    """
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(
        data,
        image.width,
        image.height,
        image.width * 4,
        QImage.Format.Format_RGBA8888,
    )
    return qimg.copy()
