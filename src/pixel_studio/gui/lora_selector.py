"""LoRA selector widget: searchable multi-select list with a selection summary."""
from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLabel, QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from pixel_studio.gui.palette import TEXT, TEXT_DIM


class LoraSelector(QWidget):
    """Searchable multi-select LoRA chooser with a readable selection summary.

    - ``Filter`` line edit narrows the list (hidden items stay selected).
    - The list spans the full width and is tall enough to browse comfortably.
    - A summary line under the list always shows every selected LoRA name,
      so the selection is visible even when the list is scrolled/filtered.
    """

    selection_changed = pyqtSignal(list)

    def __init__(self, parent: QWidget | None = None, weight: float = 1.0) -> None:
        super().__init__(parent)
        self._weight = weight

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self._filter_edit = QLineEdit()
        self._filter_edit.setPlaceholderText("Filter LoRAs...")
        self._filter_edit.setClearButtonEnabled(True)
        self._filter_edit.textChanged.connect(self._apply_filter)
        layout.addWidget(self._filter_edit)

        self._list = QListWidget()
        self._list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self._list.setMinimumHeight(80)
        self._list.setMaximumHeight(120)
        self._list.setToolTip("Ctrl/Shift-click to select multiple LoRAs (applied at weight 1.0).")
        self._list.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self._list)

        self._summary = QLabel("Selected: none")
        self._summary.setWordWrap(True)
        self._summary.setStyleSheet(f"color: {TEXT_DIM};")
        layout.addWidget(self._summary)

    @property
    def list_widget(self) -> QListWidget:
        return self._list

    def set_loras(self, names: list[str]) -> None:
        """Replace the list contents, preserving the current selection."""
        selected = set(self.selected_names())
        self._list.blockSignals(True)
        self._list.clear()
        for name in names:
            self._list.addItem(QListWidgetItem(name))
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.text() in selected:
                item.setSelected(True)
        self._list.blockSignals(False)
        self._apply_filter(self._filter_edit.text())
        self._on_selection_changed()

    def select_names(self, names: list[str]) -> None:
        wanted = set(names)
        self._list.blockSignals(True)
        for i in range(self._list.count()):
            item = self._list.item(i)
            item.setSelected(item.text() in wanted)
        self._list.blockSignals(False)
        self._on_selection_changed()

    def clear_selection(self) -> None:
        self._list.clearSelection()
        self._on_selection_changed()

    def selected_names(self) -> list[str]:
        return [item.text() for item in self._list.selectedItems()]

    def selected_loras(self) -> list[tuple[str, float]]:
        return [(item.text(), self._weight) for item in self._list.selectedItems()]

    def _apply_filter(self, text: str) -> None:
        query = text.strip().lower()
        for i in range(self._list.count()):
            item = self._list.item(i)
            item.setHidden(bool(query) and query not in item.text().lower())

    def _on_selection_changed(self) -> None:
        names = self.selected_names()
        if names:
            self._summary.setText(f"Selected ({len(names)}): " + ", ".join(names))
            self._summary.setStyleSheet(f"color: {TEXT};")
        else:
            self._summary.setText("Selected: none")
            self._summary.setStyleSheet(f"color: {TEXT_DIM};")
        self.selection_changed.emit(names)
