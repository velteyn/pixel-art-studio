"""Pixel Art Studio - AI-powered pixel art character generator and animator."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PyQt6.QtWidgets import QApplication


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("pixel_studio.log"),
        ],
    )


def main() -> int:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting Pixel Art Studio")

    app = QApplication(sys.argv)
    app.setApplicationName("Pixel Art Studio")
    app.setOrganizationName("PixelArtStudio")

    from pixel_studio.gui.palette import APP_STYLESHEET
    app.setStyleSheet(APP_STYLESHEET)

    from pixel_studio.gui.main_window import MainWindow
    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
