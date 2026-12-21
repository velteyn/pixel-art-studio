from __future__ import annotations

import asyncio
import logging
import threading
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal, QEventLoop, QTimer
from PyQt6.QtGui import QCloseEvent, QAction, QActionGroup
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from pixel_studio.gui.character_panel import CharacterPanel
from pixel_studio.gui.animation_panel import AnimationPanel
from pixel_studio.gui.spritesheet_panel import SpriteSheetPanel
from pixel_studio.gui.settings_dialog import SettingsDialog
from pixel_studio.gui.error_handler import show_error

log = logging.getLogger(__name__)


class ConnectWorker(QThread):
    finished = pyqtSignal(bool, str)

    def __init__(self, backend_type: str, url: str):
        super().__init__()
        self._backend_type = backend_type
        self._url = url
        log.debug("[ConnectWorker.__init__] created for %s @ %s  QThread=%s",
                  backend_type, url, id(self))

    def run(self):
        log.debug("[ConnectWorker.run] START  thread=%s  QThread id=%s",
                  threading.current_thread().name, id(self))
        try:
            from pixel_studio.api.webui_client import WebUIClient
            from pixel_studio.api.comfyui_client import ComfyUIClient

            backend = WebUIClient() if self._backend_type == "sd-webui" else ComfyUIClient()
            log.debug("[ConnectWorker.run] backend=%s created  httpx client=%s",
                      type(backend).__name__, id(backend._client) if hasattr(backend, '_client') else "N/A")

            loop = asyncio.new_event_loop()
            log.debug("[ConnectWorker.run] event loop created  id=%s", id(loop))
            try:
                log.debug("[ConnectWorker.run] calling backend.connect(%s)", self._url)
                loop.run_until_complete(backend.connect(self._url))
                log.debug("[ConnectWorker.run] backend.connect DONE  httpx client=%s", id(backend._client))

                log.debug("[ConnectWorker.run] calling backend.is_connected()")
                ok = loop.run_until_complete(backend.is_connected())
                log.debug("[ConnectWorker.run] is_connected=%s", ok)
            except Exception as e:
                log.debug("[ConnectWorker.run] EXCEPTION in connect/is_connected: %s", e, exc_info=True)
                self.finished.emit(False, str(e))
                return
            finally:
                log.debug("[ConnectWorker.run] closing event loop  id=%s", id(loop))
                loop.close()
                log.debug("[ConnectWorker.run] event loop closed")

            log.debug("[ConnectWorker.run] emitting finished(%s, ...)", ok)
            if ok:
                self.finished.emit(True, "Connected")
            else:
                self.finished.emit(False, "Connection failed")
            log.debug("[ConnectWorker.run] finished signal emitted, about to return")
        except Exception as e:
            log.debug("[ConnectWorker.run] TOP-LEVEL EXCEPTION: %s", e, exc_info=True)
            self.finished.emit(False, str(e))
        finally:
            log.debug("[ConnectWorker.run] END  thread=%s  QThread id=%s",
                      threading.current_thread().name, id(self))


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        log.debug("[MainWindow.__init__] START  QThread=%s", id(self.thread()))
        self.setWindowTitle("Pixel Art Studio")
        self.setMinimumSize(1200, 800)

        self._backend_url: str = ""
        self._backend_type: str = "sd-webui"
        self._connect_worker: ConnectWorker | None = None
        self._controlnet_worker = None
        self._snap_method: str = "pixelize"

        self._setup_menu()

        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)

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

        self._tabs = QTabWidget()
        self._character_panel = CharacterPanel()
        self._character_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._animation_panel = AnimationPanel()
        self._animation_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._spritesheet_panel = SpriteSheetPanel()
        self._spritesheet_panel.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)

        self._tabs.addTab(self._character_panel, "Character Creator")
        self._tabs.addTab(self._animation_panel, "Animation Studio")
        self._tabs.addTab(self._spritesheet_panel, "Sprite Sheet Builder")

        self._character_panel.character_generated.connect(self._on_character_generated)
        self._character_panel.preview_ready.connect(self._on_preview_ready)
        self._animation_panel.frames_ready.connect(self._on_frames_ready)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll = scroll

        scroll_content = QWidget()
        scroll.setWidget(scroll_content)
        scroll_layout = QVBoxLayout(scroll_content)
        scroll_layout.setContentsMargins(4, 4, 4, 4)
        scroll_layout.addLayout(toolbar)
        scroll_layout.addWidget(self._tabs)
        scroll_layout.addStretch()

        main_layout.addWidget(scroll)

        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._status_bar.showMessage("Ready")
        self._character_panel.set_snap_method(self._snap_method)
        self._animation_panel.set_snap_method(self._snap_method)
        log.debug("[MainWindow.__init__] DONE")

    def _setup_menu(self) -> None:
        menu_bar = self.menuBar()
        tools_menu = menu_bar.addMenu("&Tools")

        import_poses_action = QAction("&Import Poses...", self)
        import_poses_action.setStatusTip("Import sprite sheets and split them into individual pose frames")
        import_poses_action.triggered.connect(self._on_import_poses)
        tools_menu.addAction(import_poses_action)

        pixelize_action = QAction("&Pixelize AI Image...", self)
        pixelize_action.setStatusTip("Convert a blurry AI-generated image into real pixel art")
        pixelize_action.triggered.connect(self._on_pixelize_image)
        tools_menu.addAction(pixelize_action)

        settings_menu = menu_bar.addMenu("&Settings")
        routine_menu = settings_menu.addMenu("Pixelize Routine")
        self._snap_group = QActionGroup(self)
        self._snap_group.setExclusive(True)

        self._snap_smart_action = QAction("Smart Pixelize (AI Image)", self, checkable=True)
        self._snap_smart_action.setStatusTip(
            "Alpha-aware pixelize: background cleanup, scale detection, palette from opaque cells"
        )
        self._snap_smart_action.setChecked(True)
        self._snap_smart_action.triggered.connect(lambda: self._set_snap_method("pixelize"))
        self._snap_group.addAction(self._snap_smart_action)
        routine_menu.addAction(self._snap_smart_action)

        self._snap_pitch_action = QAction("Classic Pitch Snap", self, checkable=True)
        self._snap_pitch_action.setStatusTip(
            "Classic pitch-based pixel snap: k-means quantize + edge-gradient pitch estimation"
        )
        self._snap_pitch_action.triggered.connect(lambda: self._set_snap_method("pitch"))
        self._snap_group.addAction(self._snap_pitch_action)
        routine_menu.addAction(self._snap_pitch_action)

    def _on_preview_ready(self, widget) -> None:
        """Scroll the GUI so a freshly generated preview is actually visible."""
        self._scroll.ensureWidgetVisible(widget, 20, 20)
        QTimer.singleShot(0, lambda w=widget: self._scroll.ensureWidgetVisible(w, 20, 20))

    def _set_snap_method(self, method: str) -> None:
        self._snap_method = "pitch" if method == "pitch" else "pixelize"
        if hasattr(self, "_character_panel"):
            self._character_panel.set_snap_method(self._snap_method)
        if hasattr(self, "_animation_panel"):
            self._animation_panel.set_snap_method(self._snap_method)
        if hasattr(self, "_status_bar"):
            label = "Classic Pitch Snap" if self._snap_method == "pitch" else "Smart Pixelize"
            self._status_bar.showMessage(f"Pixelize routine: {label}")

    def _on_import_poses(self) -> None:
        from pixel_studio.gui.import_poses_dialog import ImportPosesDialog
        dialog = ImportPosesDialog(parent=self)
        dialog.exec()

    def _on_pixelize_image(self) -> None:
        from pixel_studio.gui.pixelize_dialog import PixelizeDialog
        dialog = PixelizeDialog(parent=self)
        dialog.exec()

    def _on_connect(self) -> None:
        log.debug("[MainWindow._on_connect] opening SettingsDialog")
        dialog = SettingsDialog(
            current_url=self._backend_url,
            current_backend=self._backend_type,
            parent=self,
        )
        dialog.connection_changed.connect(self._on_connection_changed)
        dialog.exec()
        log.debug("[MainWindow._on_connect] dialog closed")

    def _on_connection_changed(self, backend_type: str, url: str) -> None:
        log.debug("[MainWindow._on_connection_changed] type=%s url=%s", backend_type, url)
        self._backend_type = backend_type
        self._backend_url = url

        self._connect_btn.setEnabled(False)
        self._status_bar.showMessage(f"Connecting to {url}...")

        log.debug("[MainWindow._on_connection_changed] creating ConnectWorker")
        self._connect_worker = ConnectWorker(backend_type, url)
        log.debug("[MainWindow._on_connection_changed] connecting finished signal")
        self._connect_worker.finished.connect(self._on_connect_finished)
        log.debug("[MainWindow._on_connection_changed] starting worker thread")
        self._connect_worker.start()
        log.debug("[MainWindow._on_connection_changed] worker started, returning")

    def _on_connect_finished(self, ok: bool, message: str) -> None:
        log.debug("[MainWindow._on_connect_finished] CALLED  ok=%s  message=%s  worker=%s",
                  ok, message, id(self._connect_worker) if self._connect_worker else "None")
        log.debug("[MainWindow._on_connect_finished] worker.isRunning()=%s",
                  self._connect_worker.isRunning() if self._connect_worker else "N/A")
        # The custom finished signal is emitted from inside run() before the
        # thread returns. Wait for the thread to actually finish before
        # dropping our reference (destroying a running QThread aborts the app).
        if self._connect_worker is not None:
            self._connect_worker.wait(2000)
        log.debug("[MainWindow._on_connect_finished] setting _connect_worker = None")
        self._connect_worker = None
        log.debug("[MainWindow._on_connect_finished] _connect_worker is now None")

        if ok:
            self._connection_label.setText(f"Connected: {self._backend_type} @ {self._backend_url}")
            self._status_bar.showMessage("Connected")
            log.debug("[MainWindow._on_connect_finished] setting backend on character_panel")
            self._character_panel.set_backend(self._backend_type, self._backend_url)
            log.debug("[MainWindow._on_connect_finished] setting backend on animation_panel")
            self._animation_panel.set_backend(self._backend_type, self._backend_url)
            log.debug("[MainWindow._on_connect_finished] backends set OK")
            self._check_controlnet()
        else:
            self._connection_label.setText("Connection failed")
            self._status_bar.showMessage("Connection failed")
            show_error(
                self,
                "Connection Failed",
                f"Could not connect to backend at {self._backend_url}\n\n{message}",
            )

        self._connect_btn.setEnabled(True)
        log.debug("[MainWindow._on_connect_finished] DONE")

    def _check_controlnet(self) -> None:
        class ControlNetCheckWorker(QThread):
            finished = pyqtSignal(bool)

            def __init__(self, backend_type: str, url: str):
                super().__init__()
                self._backend_type = backend_type
                self._url = url

            def run(self):
                import asyncio
                from pixel_studio.api.webui_client import WebUIClient
                from pixel_studio.api.comfyui_client import ComfyUIClient
                backend = WebUIClient() if self._backend_type == "sd-webui" else ComfyUIClient()
                loop = asyncio.new_event_loop()
                try:
                    loop.run_until_complete(backend.connect(self._url))
                    models = loop.run_until_complete(backend.list_controlnet_models())
                    available = len(models) > 0
                except Exception:
                    available = False
                finally:
                    loop.close()
                self.finished.emit(available)

        check_worker = ControlNetCheckWorker(self._backend_type, self._backend_url)
        self._controlnet_worker = check_worker
        check_worker.finished.connect(self._on_controlnet_checked)
        check_worker.start()

    def _on_controlnet_checked(self, available: bool) -> None:
        worker = self._controlnet_worker
        if worker is not None:
            worker.wait(2000)
        self._controlnet_worker = None
        self._character_panel.set_controlnet_available(available)
        self._animation_panel.set_controlnet_available(available)
        log.debug(
            "[MainWindow._check_controlnet] ControlNet %s",
            "available" if available else "not available",
        )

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

    def closeEvent(self, event: QCloseEvent) -> None:
        log.debug("[MainWindow.closeEvent] CALLED")
        workers = []
        if self._connect_worker is not None and self._connect_worker.isRunning():
            log.debug("[MainWindow.closeEvent] _connect_worker is RUNNING, adding to wait list")
            workers.append(self._connect_worker)
        if self._controlnet_worker is not None and self._controlnet_worker.isRunning():
            workers.append(self._controlnet_worker)
        if hasattr(self, "_character_panel"):
            for w in self._character_panel._workers:
                if w.isRunning():
                    workers.append(w)
        if hasattr(self, "_animation_panel"):
            for w in self._animation_panel._workers:
                if w.isRunning():
                    workers.append(w)

        log.debug("[MainWindow.closeEvent] %d workers still running", len(workers))

        if not workers:
            log.debug("[MainWindow.closeEvent] no workers, accepting close")
            event.accept()
            return

        log.debug("[MainWindow.closeEvent] waiting for workers (3s timeout)")
        loop = QEventLoop()
        for w in workers:
            w.finished.connect(loop.quit)
        QTimer.singleShot(3000, loop.quit)
        loop.exec()
        for w in workers:
            if w.isRunning():
                w.wait(1000)
        log.debug("[MainWindow.closeEvent] wait done, accepting close")
        event.accept()
