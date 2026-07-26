from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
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


class SettingsDialog(QDialog):
    connection_changed = pyqtSignal(str, str)

    def __init__(self, current_url: str = "", current_backend: str = "sd-webui", parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(400)

        layout = QVBoxLayout(self)

        backend_group = QGroupBox("Backend")
        backend_layout = QFormLayout()
        self._backend_combo = QComboBox()
        self._backend_combo.addItems(["sd-webui", "comfyui"])
        self._backend_combo.setCurrentText(current_backend)
        backend_layout.addRow("Type:", self._backend_combo)
        backend_group.setLayout(backend_layout)
        layout.addWidget(backend_group)

        connection_group = QGroupBox("Connection")
        connection_layout = QFormLayout()
        self._url_input = QLineEdit(current_url)
        self._url_input.setPlaceholderText("http://127.0.0.1:7860")
        connection_layout.addRow("URL:", self._url_input)
        connection_group.setLayout(connection_layout)
        layout.addWidget(connection_group)

        btn_layout = QHBoxLayout()
        self._test_btn = QPushButton("Test Connection")
        self._test_btn.clicked.connect(self._test_connection)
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

    async def _test_connection(self) -> None:
        from pixel_studio.api import WebUIClient, ComfyUIClient

        url = self._url_input.text().strip()
        backend_type = self._backend_combo.currentText()

        if not url:
            self._status_label.setText("Enter a URL first")
            return

        self._status_label.setText("Connecting...")
        self._test_btn.setEnabled(False)

        try:
            if backend_type == "sd-webui":
                client = WebUIClient()
            else:
                client = ComfyUIClient()

            await client.connect(url)
            ok = await client.is_connected()
            if ok:
                self._status_label.setText("Connected!")
                self._connected = True
            else:
                self._status_label.setText("Failed to connect")
                self._connected = False
        except Exception as e:
            self._status_label.setText(f"Error: {e}")
            self._connected = False
        finally:
            self._test_btn.setEnabled(True)

    def _on_ok(self) -> None:
        url = self._url_input.text().strip()
        backend = self._backend_combo.currentText()
        if not url:
            QMessageBox.warning(self, "Settings", "Please enter a URL")
            return
        self.connection_changed.emit(backend, url)
        self.accept()

    def get_settings(self) -> tuple[str, str]:
        return self._backend_combo.currentText(), self._url_input.text().strip()
