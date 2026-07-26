from __future__ import annotations

import asyncio
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pixel_studio.api.base import BackEnd
from pixel_studio.api.webui_client import WebUIClient
from pixel_studio.api.comfyui_client import ComfyUIClient
from pixel_studio.gui.character_panel import CharacterPanel
from pixel_studio.gui.animation_panel import AnimationPanel
from pixel_studio.gui.spritesheet_panel import SpriteSheetPanel
from pixel_studio.gui.settings_dialog import SettingsDialog
from pixel_studio.gui.error_handler import show_error


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Pixel Art Studio")
        self.setMinimumSize(1200, 800)

        self._backend: BackEnd | None = None
        self._backend_url: str = ""
        self._backend_type: str = "sd-webui"

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        toolbar = QHBoxLayout()
        self._connect_btn = QPushButton("Connect")
        self._connect_btn.clicked.connect(self._on_connect)
        toolbar.addWidget(self._connect_btn)

        self._connection_label = QLabel("Not connected")
        toolbar.addWidget(self._connection_label)
        toolbar.addStretch()

        self._open_output_btn = QPushButton("Open Output Folder")
        self._open_output_btn.clicked.connect(self._on_open_output)
        toolbar.addWidget(self._open_output_btn)

        main_layout.addLayout(toolbar)

        self._tabs = QTabWidget()
        self._character_panel = CharacterPanel()
        self._animation_panel = AnimationPanel()
        self._spritesheet_panel = SpriteSheetPanel()

        self._tabs.addTab(self._character_panel, "Character Creator")
        self._tabs.addTab(self._animation_panel, "Animation Studio")
        self._tabs.addTab(self._spritesheet_panel, "Sprite Sheet Builder")

        self._character_panel.character_generated.connect(self._on_character_generated)
        self._animation_panel.frames_ready.connect(self._on_frames_ready)

        main_layout.addWidget(self._tabs)

        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready")

    def _on_connect(self) -> None:
        dialog = SettingsDialog(
            current_url=self._backend_url,
            current_backend=self._backend_type,
            parent=self,
        )
        dialog.connection_changed.connect(self._on_connection_changed)
        dialog.exec()

    def _on_connection_changed(self, backend_type: str, url: str) -> None:
        self._backend_type = backend_type
        self._backend_url = url

        if backend_type == "sd-webui":
            self._backend = WebUIClient()
        else:
            self._backend = ComfyUIClient()

        self._connect_btn.setEnabled(False)
        self._status_bar.showMessage(f"Connecting to {url}...")

        coro = self._connect_backend(url)
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(coro)
        finally:
            loop.close()

    async def _connect_backend(self, url: str) -> None:
        try:
            await self._backend.connect(url)
            ok = await self._backend.is_connected()
            if ok:
                self._connection_label.setText(f"Connected: {self._backend_type} @ {url}")
                self._status_bar.showMessage("Connected")
                self._character_panel.set_backend(self._backend)
                self._animation_panel.set_backend(self._backend)
            else:
                self._connection_label.setText("Connection failed")
                self._status_bar.showMessage("Connection failed")
                show_error(self, "Connection Failed", f"Could not connect to backend at {url}\n\nIs the backend running?")
                self._backend = None
        except Exception as e:
            self._connection_label.setText(f"Error: {e}")
            self._status_bar.showMessage(f"Connection error: {e}")
            show_error(self, "Connection Error", f"Failed to connect to {url}:\n\n{e}")
            self._backend = None
        finally:
            self._connect_btn.setEnabled(True)

    def _on_character_generated(self, anchor_image) -> None:
        self._animation_panel.set_anchor(anchor_image)
        self._tabs.setCurrentIndex(1)

    def _on_frames_ready(self, frames: list) -> None:
        self._spritesheet_panel.set_frames(frames)
        self._tabs.setCurrentIndex(2)

    def _on_open_output(self) -> None:
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        import os
        os.startfile(str(output_dir))
