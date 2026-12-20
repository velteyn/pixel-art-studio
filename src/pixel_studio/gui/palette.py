"""Centralized color palette and typography for Pixel Art Studio."""

from __future__ import annotations

from pathlib import Path

_CHECK_ICON_PATH = (Path(__file__).resolve().parent / "check.svg").as_posix()

# ── Colors ──────────────────────────────────────────────────────────────
BG_DARK = "#0e1629"
BG_MID = "#1a1a2e"
BG_WIDGET = "#16213e"
ACCENT = "#533483"
ACCENT_HOVER = "#7b2d8e"
ACCENT_DISABLED = "#333"
BORDER = "#444"
BORDER_LIGHT = "#333"
TEXT = "#e8e8e8"
TEXT_DIM = "#999"
TEXT_DISABLED = "#666"
WHITE = "#ffffff"
STATUS_BG = "#0f3460"
ERROR_BG = "#2d1215"
ERROR_BORDER = "#a33"
WARNING_BG = "#2d2a12"
WARNING_BORDER = "#a83"
INFO_BG = "#121a2d"
INFO_BORDER = "#38a"

# ── Typography ──────────────────────────────────────────────────────────
FONT_SIZE = "13px"
FONT_SIZE_SM = "12px"
FONT_SIZE_LG = "14px"
FONT_FAMILY = "Segoe UI, Arial, sans-serif"

# ── Stylesheet ──────────────────────────────────────────────────────────
APP_STYLESHEET = f"""
/* ── Main Window / Base ──────────────────────────────────────────── */
QMainWindow {{
    background: {BG_DARK};
}}
QWidget {{
    background: {BG_DARK};
    color: {TEXT};
    font-size: {FONT_SIZE};
}}

/* ── Menu Bar & Menus ────────────────────────────────────────────── */
QMenuBar {{
    background: {BG_DARK};
    color: {TEXT};
    font-size: {FONT_SIZE};
}}
QMenuBar::item {{
    background: transparent;
    color: {TEXT};
    padding: 4px 10px;
}}
QMenuBar::item:selected {{
    background: {ACCENT};
}}
QMenu {{
    background: {BG_MID};
    color: {TEXT};
    border: 1px solid {BORDER};
    font-size: {FONT_SIZE};
}}
QMenu::item {{
    padding: 6px 20px;
}}
QMenu::item:selected {{
    background: {ACCENT};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 8px;
}}

/* ── Tabs ────────────────────────────────────────────────────────── */
QTabWidget::pane {{
    border: 1px solid {BORDER_LIGHT};
    background: {BG_MID};
}}
QTabBar::tab {{
    background: {STATUS_BG};
    color: {TEXT};
    padding: 8px 16px;
    border: 1px solid {BORDER_LIGHT};
    font-size: {FONT_SIZE};
}}
QTabBar::tab:selected {{
    background: {ACCENT};
}}
QTabBar::tab:hover {{
    background: {ACCENT_HOVER};
}}

/* ── Group Boxes ─────────────────────────────────────────────────── */
QGroupBox {{
    border: 1px solid {BORDER};
    border-radius: 4px;
    margin-top: 8px;
    padding-top: 16px;
    color: {TEXT};
    font-size: {FONT_SIZE};
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}}

/* ── Labels ──────────────────────────────────────────────────────── */
QLabel {{
    color: {TEXT};
    font-size: {FONT_SIZE};
}}

/* ── Buttons ─────────────────────────────────────────────────────── */
QPushButton {{
    background: {ACCENT};
    color: {WHITE};
    border: none;
    padding: 8px 16px;
    border-radius: 4px;
    font-size: {FONT_SIZE};
    font-weight: bold;
}}
QPushButton:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton:disabled {{
    background: {ACCENT_DISABLED};
    color: {TEXT_DISABLED};
}}

/* ── Inputs ──────────────────────────────────────────────────────── */
QLineEdit, QTextEdit, QSpinBox, QDoubleSpinBox {{
    background: {BG_MID};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px;
    font-size: {FONT_SIZE};
}}
QLineEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {ACCENT};
}}

/* ── Check Boxes ─────────────────────────────────────────────────── */
QCheckBox {{
    color: {TEXT};
    font-size: {FONT_SIZE};
    spacing: 6px;
}}
QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {BORDER};
    border-radius: 3px;
    background: {BG_MID};
}}
QCheckBox::indicator:hover {{
    border: 1px solid {ACCENT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border: 1px solid {ACCENT};
    image: url("{_CHECK_ICON_PATH}");
}}
QCheckBox::indicator:disabled {{
    border: 1px solid {BORDER_LIGHT};
    background: {BG_DARK};
}}

/* ── ComboBox ────────────────────────────────────────────────────── */
QComboBox {{
    background: {BG_MID};
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 6px;
    font-size: {FONT_SIZE};
}}
QComboBox:hover {{
    border: 1px solid {ACCENT};
}}
QComboBox QAbstractItemView {{
    background: {BG_MID};
    color: {TEXT};
    selection-background-color: {ACCENT};
    font-size: {FONT_SIZE};
}}

/* ── List Widget ─────────────────────────────────────────────────── */
QListWidget {{
    background: {BG_MID};
    color: {TEXT};
    border: 1px solid {BORDER};
    font-size: {FONT_SIZE};
}}
QListWidget::item {{
    padding: 4px;
}}
QListWidget::item:selected {{
    background: {ACCENT};
}}

/* ── Slider ──────────────────────────────────────────────────────── */
QSlider::groove:horizontal {{
    border: 1px solid {BORDER};
    height: 6px;
    background: {BG_MID};
}}
QSlider::handle:horizontal {{
    background: {ACCENT};
    width: 14px;
    margin: -4px 0;
}}

/* ── Status Bar ──────────────────────────────────────────────────── */
QStatusBar {{
    background: {STATUS_BG};
    color: {TEXT};
    font-size: {FONT_SIZE_SM};
}}

/* ── Scroll Bars ─────────────────────────────────────────────────── */
QScrollBar:vertical {{
    background: {BG_MID};
    width: 10px;
    border: none;
}}
QScrollBar::handle:vertical {{
    background: {ACCENT};
    min-height: 20px;
    border-radius: 4px;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

/* ── Message Boxes ───────────────────────────────────────────────── */
QMessageBox {{
    background: {BG_DARK};
}}
QMessageBox QLabel {{
    color: {TEXT};
    font-size: {FONT_SIZE_LG};
}}
QMessageBox QPushButton {{
    min-width: 80px;
    padding: 6px 16px;
}}

/* ── Dialogs ─────────────────────────────────────────────────────── */
QDialog {{
    background: {BG_DARK};
}}
"""
