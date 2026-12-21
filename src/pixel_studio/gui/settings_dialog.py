from __future__ import annotations

import asyncio
import logging
import threading

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from pixel_studio.gui.error_handler import show_error, show_warning

log = logging.getLogger(__name__)


DEFAULT_URLS = {
    "sd-webui": "http://127.0.0.1:7860",
    "comfyui": "http://127.0.0.1:8188",
}


class TestConnectionWorker(QThread):
    finished = pyqtSignal(bool, str)

    def __init__(self, backend_type: str, url: str):
        super().__init__()
        self._backend_type = backend_type
        self._url = url
        log.debug("[TestConnectionWorker.__init__] created  QThread id=%s  type=%s  url=%s",
                  id(self), backend_type, url)

    def run(self):
        log.debug("[TestConnectionWorker.run] START  thread=%s  QThread id=%s",
                  threading.current_thread().name, id(self))
        from pixel_studio.api import WebUIClient, ComfyUIClient

        try:
            if self._backend_type == "sd-webui":
                client = WebUIClient()
            else:
                client = ComfyUIClient()
            log.debug("[TestConnectionWorker.run] client=%s created", type(client).__name__)

            loop = asyncio.new_event_loop()
            log.debug("[TestConnectionWorker.run] event loop id=%s", id(loop))
            try:
                log.debug("[TestConnectionWorker.run] calling client.connect(%s)", self._url)
                loop.run_until_complete(client.connect(self._url))
                log.debug("[TestConnectionWorker.run] client.connect DONE")
                log.debug("[TestConnectionWorker.run] calling client.is_connected()")
                ok = loop.run_until_complete(client.is_connected())
                log.debug("[TestConnectionWorker.run] is_connected=%s", ok)
            finally:
                log.debug("[TestConnectionWorker.run] closing event loop")
                loop.close()

            if ok:
                self.finished.emit(True, "Connected!")
            else:
                self.finished.emit(False, "Failed to connect — is the backend running?")
            log.debug("[TestConnectionWorker.run] finished signal emitted")
        except Exception as e:
            log.debug("[TestConnectionWorker.run] EXCEPTION: %s", e, exc_info=True)
            self.finished.emit(False, f"Error: {e}")
        finally:
            log.debug("[TestConnectionWorker.run] END  QThread id=%s", id(self))


class SettingsDialog(QDialog):
    connection_changed = pyqtSignal(str, str)

    def __init__(self, current_url: str = "", current_backend: str = "sd-webui", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(400)
        self._worker: TestConnectionWorker | None = None

        layout = QVBoxLayout(self)

        backend_group = QGroupBox("Backend")
        backend_layout = QFormLayout()
        self._backend_combo = QComboBox()
        self._backend_combo.addItems(["sd-webui", "comfyui"])
        self._backend_combo.setCurrentText(current_backend)
        self._backend_combo.currentTextChanged.connect(self._on_backend_changed)
        backend_layout.addRow("Type:", self._backend_combo)
        backend_group.setLayout(backend_layout)
        layout.addWidget(backend_group)

        connection_group = QGroupBox("Connection")
        connection_layout = QFormLayout()
        self._url_input = QLineEdit()
        if current_url:
            self._url_input.setText(current_url)
        else:
            self._url_input.setText(DEFAULT_URLS.get(current_backend, DEFAULT_URLS["sd-webui"]))
        self._url_input.setPlaceholderText("http://127.0.0.1:7860")
        connection_layout.addRow("URL:", self._url_input)
        connection_group.setLayout(connection_layout)
        layout.addWidget(connection_group)

        btn_layout = QHBoxLayout()
        self._test_btn = QPushButton("Test Connection")
        self._test_btn.clicked.connect(self._on_test_connection)
        btn_layout.addWidget(self._test_btn)

        self._status_label = QLabel("")
        btn_layout.addWidget(self._status_label)
        btn_layout.addStretch()

        self._ok_btn = QPushButton("OK")
        self._ok_btn.clicked.connect(self._on_ok)
        btn_layout.addWidget(self._ok_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(self._cancel_btn)

        layout.addLayout(btn_layout)

        self._connected = False

    def _on_test_connection(self) -> None:
        url = self._url_input.text().strip()
        backend_type = self._backend_combo.currentText()
        log.debug("[SettingsDialog._on_test_connection] type=%s url=%s", backend_type, url)

        if not url:
            show_warning(self, "Settings", "Enter a URL first")
            return

        self._test_btn.setEnabled(False)
        self._status_label.setText("Connecting...")

        self._worker = TestConnectionWorker(backend_type, url)
        self._worker.finished.connect(self._on_test_finished)
        log.debug("[SettingsDialog._on_test_connection] starting worker")
        self._worker.start()
        log.debug("[SettingsDialog._on_test_connection] worker started")

    def _wait_for_worker(self) -> None:
        worker = self._worker
        if worker is not None:
            try:
                if worker.isRunning():
                    worker.wait(5000)
            except RuntimeError:
                pass
        self._worker = None

    def _on_test_finished(self, ok: bool, message: str) -> None:
        log.debug("[SettingsDialog._on_test_finished] ok=%s message=%s  worker=%s",
                  ok, message, id(self._worker) if self._worker else "None")
        self._status_label.setText(message)
        self._connected = ok
        self._test_btn.setEnabled(True)
        # Custom finished signal fires inside run() before the thread returns;
        # wait for the QThread to stop before dropping the reference.
        self._wait_for_worker()
        log.debug("[SettingsDialog._on_test_finished] DONE")

    def done(self, result: int) -> None:
        # Closing the dialog while Test Connection is still running must not
        # destroy a live QThread.
        self._wait_for_worker()
        super().done(result)

    def _on_ok(self) -> None:
        url = self._url_input.text().strip()
        backend = self._backend_combo.currentText()
        if not url:
            show_warning(self, "Settings", "Please enter a URL")
            return
        self.connection_changed.emit(backend, url)
        self.accept()

    def get_settings(self) -> tuple[str, str]:
        return self._backend_combo.currentText(), self._url_input.text().strip()

    def _on_backend_changed(self, backend: str) -> None:
        current = self._url_input.text().strip()
        defaults = DEFAULT_URLS.values()
        if not current or current in defaults:
            self._url_input.setText(DEFAULT_URLS.get(backend, ""))
