"""Pixel Art Studio - AI-powered pixel art character generator and animator."""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

TID = threading.current_thread().name


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s [%(levelname)s] %(name)s (%(threadName)s): %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("pixel_studio.log"),
        ],
    )


def main() -> int:
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("Starting Pixel Art Studio")
    logger.debug("MainThread tid=%s", threading.current_thread().name)

    logger.debug("Creating QApplication")
    app = QApplication(sys.argv)
    logger.debug("QApplication created, platform=%s", app.platformName())
    app.setApplicationName("Pixel Art Studio")
    app.setOrganizationName("PixelArtStudio")

    logger.debug("Setting application font: size=13")
    font = QFont()
    font.setPointSize(13)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)
    logger.debug("Application font set OK")

    from pixel_studio.gui.palette import APP_STYLESHEET
    logger.debug("Applying stylesheet (%d chars)", len(APP_STYLESHEET))
    app.setStyleSheet(APP_STYLESHEET)
    logger.debug("Stylesheet applied OK")

    logger.debug("Importing MainWindow")
    from pixel_studio.gui.main_window import MainWindow
    logger.debug("Creating MainWindow")
    window = MainWindow()
    logger.debug("Showing MainWindow")
    window.show()

    logger.debug("Entering app.exec()")
    exit_code = app.exec()
    logger.info("App exited with code %d", exit_code)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
