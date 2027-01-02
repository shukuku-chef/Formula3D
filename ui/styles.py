# темная тема интерфейса для pyqt6
STYLESHEET = """
* { background: #090a0c; color: #e6e9ef; font-family: 'Inter', 'Fira Sans', sans-serif; font-size: 12px; }
QLabel { background: transparent; }
QFrame#panel { background: #0d0e12; border-left: 1px solid #1b1e26; }
QFrame#hud { background: #0b0c10; border-bottom: 1px solid #191c24; }
QFrame#sep { background: #1a1d25; max-height: 1px; min-height: 1px; }
QLabel#section_title { color: #636b7a; font-family: monospace; font-size: 9.5px; font-weight: 700; letter-spacing: 0.6px; }
QLabel#title { font-size: 15.5px; font-weight: 600; color: #f8fafc; }
QLabel#muted { color: #6b7280; font-size: 11px; }
QLabel#legend { color: #94a3b8; background: #111319; border-radius: 4px; padding: 7px 9px; font-size: 11px; }
QLabel#error { background: #261316; color: #fca5a5; border-left: 2px solid #ef4444; padding: 6px 10px; font-size: 11px; }
QLabel#metric_name { color: #71798a; font-size: 11px; }
QLabel#metric_value { color: #eef2f6; font-family: monospace; font-size: 11px; }
QPushButton { background: #14161d; color: #dde2eb; border: 1px solid #222632; border-radius: 5px; padding: 6px 10px; }
QPushButton:hover { background: #1b1f29; border-color: #363c4d; color: #fff; }
QPushButton:checked { background: #1e222e; color: #fff; border-color: #64748b; }
QPushButton#primary { background: #f1f5f9; color: #090a0c; font-weight: 600; border: 1px solid #f1f5f9; padding: 8px 12px; }
QPushButton#primary:hover { background: #fff; border-color: #fff; }
QPushButton#ghost { background: transparent; color: #8c95a6; border: 1px solid transparent; border-radius: 5px; padding: 4px 8px; font-size: 11.5px; }
QPushButton#ghost:hover { background: #161922; color: #f8fafc; }
QPushButton#ghost:checked { background: #191d28; color: #f8fafc; border-color: #2c3344; }
QPushButton::menu-indicator { image: none; width: 0px; }
QMenu { background: #12141b; color: #e2e8f0; border: 1px solid #252a36; border-radius: 6px; padding: 4px; }
QMenu::item { padding: 6px 14px; border-radius: 4px; }
QMenu::item:selected { background: #1e2330; color: #fff; }
QMenu::item:disabled { color: #4a5160; }
QTabWidget::pane { border: none; background: #0d0e12; }
QTabBar::tab { background: #0d0e12; color: #677080; border: none; border-bottom: 1.5px solid transparent; padding: 10px 14px; font-weight: 600; font-size: 11.5px; }
QTabBar::tab:selected { color: #f8fafc; border-bottom: 1.5px solid #f1f5f9; }
QComboBox, QLineEdit, QPlainTextEdit { background: #111319; color: #eef2f6; border: 1px solid #1e222d; border-radius: 5px; padding: 5px 9px; }
QComboBox:hover, QLineEdit:focus, QPlainTextEdit:focus { border-color: #475569; }
QComboBox QAbstractItemView { background: #12141b; color: #e2e8f0; border: 1px solid #252a36; selection-background-color: #1f2432; }
QPlainTextEdit { font-family: monospace; font-size: 11.5px; }
QListWidget { background: transparent; border: none; outline: none; }
QListWidget::item { padding: 7px 9px; border-radius: 5px; margin: 1px 0; color: #aeb6c4; }
QListWidget::item:selected { background: #181c26; color: #fff; }
QListWidget::item:hover:!selected { background: #13161e; color: #e2e8f0; }
QSlider::groove:horizontal { height: 2px; background: #222633; border-radius: 1px; }
QSlider::sub-page:horizontal { background: #e2e8f0; height: 2px; border-radius: 1px; }
QSlider::handle:horizontal { width: 10px; height: 10px; margin: -4px 0; background: #f8fafc; border-radius: 5px; }
QCheckBox { spacing: 8px; background: transparent; color: #cbd5e1; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #333a4a; border-radius: 3px; background: #111319; }
QCheckBox::indicator:checked { background: #f1f5f9; border-color: #f1f5f9; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 5px; margin: 2px 0; }
QScrollBar::handle:vertical { background: #262b38; min-height: 24px; border-radius: 2px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""

# подсказки для научных режимов раскраски
COLOR_LEGENDS = {
    0: "",
    1: "Синий: K > 0 (эллипт. / источник)  ·  Белый: K ≈ 0  ·  Красный: K < 0 (седло / сток)",
    2: "Тёмные линии — уровни постоянной высоты. Плотнее линии — круче градиент |∇f|.",
}
