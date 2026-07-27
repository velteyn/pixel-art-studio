from __future__ import annotations

import logging

from PyQt6.QtWidgets import QMessageBox, QWidget

log = logging.getLogger(__name__)


def show_error(parent: QWidget | None, title: str, message: str) -> None:
    log.debug("[show_error] title=%s  message=%s", title, message[:200])
    QMessageBox.critical(parent, title, message)


def show_warning(parent: QWidget | None, title: str, message: str) -> None:
    log.debug("[show_warning] title=%s  message=%s", title, message[:200])
    QMessageBox.warning(parent, title, message)
