"""просматриваем 3d-формулы на pyqt6 и opengl."""
from __future__ import annotations

from functools import lru_cache
import sys
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QKeySequence, QPixmap, QShortcut, QSurfaceFormat
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLayout, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QSlider, QVBoxLayout, QWidget,
)

from formula_db import FORMULAS, FormulaGenerator, FormulaSpec, PALETTES, Palette, random_palette
from math_engine import build_attractor_ribbon, build_parametric_mesh, formula_to_latex
from renderer import FormulaGLWidget

STYLESHEET = """
* { background: #0a0a0a; color: #f5f5f5; font-family: 'Fira Sans', 'Inter', sans-serif; font-size: 12px; }
QLabel { background: transparent; }
QFrame#panel { background: #0e0e0e; border-left: 1px solid #262626; }
QFrame#hud { border-bottom: 1px solid #2c2c2c; }
QFrame#sep { background: #1f1f1f; max-height: 1px; }
QLabel#kicker { color: #7a7a7a; font-family: monospace; font-size: 9px; font-weight: 700; padding-top: 6px; }
QLabel#title { font-size: 18px; font-weight: 700; color: #fff; }
QLabel#status { color: #858585; font-family: monospace; font-size: 10px; }
QLabel#error { background: #1f1f1f; border-left: 2px solid #fff; padding: 5px 8px; font-size: 11px; }
QPushButton { background: #141414; color: #f0f0f0; border: 1px solid #2e2e2e; padding: 7px 11px; }
QPushButton:hover { background: #1e1e1e; border-color: #fff; }
QPushButton#primary { background: #fff; color: #0a0a0a; font-family: monospace; font-weight: 700; border-color: #fff; padding: 11px; }
QComboBox, QLineEdit, QPlainTextEdit { background: #090909; color: #f2f2f2; border: 1px solid #2a2a2a; padding: 5px 8px; }
QComboBox:hover, QLineEdit:focus, QPlainTextEdit:focus { border-color: #fff; }
QComboBox QAbstractItemView { background: #111; color: #f0f0f0; border: 1px solid #2e2e2e; }
QPlainTextEdit { font-family: monospace; font-size: 11.5px; }
QSlider::groove:horizontal { height: 2px; background: #2c2c2c; }
QSlider::sub-page:horizontal { background: #fff; height: 2px; }
QSlider::handle:horizontal { width: 11px; height: 11px; margin: -5px 0; background: #fff; border: none; }
"""

FORMULA_KINDS = [("parametric", "Параметрическая  x, y, z(u, v)"), ("attractor", "Аттрактор  dx, dy, dz")]
TEMPLATES = {
    "parametric": "r = 1 + 0.3*sin(a*v)*cos(b*u)\nx = r*sin(v)*cos(u)\ny = r*cos(v)\nz = r*sin(v)*sin(u)",
    "attractor": "dx = a*(y - x)\ndy = x*(b - z) - y\ndz = x*y - c*z",
}
TEX_PARSER = MathTextParser("agg")
TEX_FONT = FontProperties(size=19, math_fontfamily="cm")


@lru_cache(maxsize=128)
def render_latex_pixmap(lines: tuple[str, ...], max_width: int, max_height: int = 84) -> QPixmap | None:
    """рисуем строки latex в картинку с запасом под hidpi-экран."""
    try:
        masks = [TEX_PARSER.parse(f"${line}$", dpi=220, prop=TEX_FONT).image for line in lines]
    except Exception:
        return None
    if not masks:
        return None
    gap = 14
    width = max(mask.shape[1] for mask in masks) + 8
    height = sum(mask.shape[0] for mask in masks) + gap * (len(masks) - 1) + 8
    rgba, y = np.zeros((height, width, 4), dtype=np.uint8), 4
    for mask in masks:
        mask_h, mask_w = mask.shape
        x = (width - mask_w) // 2
        rgba[y:y + mask_h, x:x + mask_w, :3] = 255
        rgba[y:y + mask_h, x:x + mask_w, 3] = mask
        y += mask_h + gap
    image = QImage(rgba.data, width, height, width * 4, QImage.Format.Format_RGBA8888).copy()
    pixmap = QPixmap.fromImage(image)
    scale = min(1.0, max(120, max_width) / (width / 2.0), max(36, max_height) / (height / 2.0))
    if scale < 1.0:
        pixmap = pixmap.scaled(max(1, int(width * scale)), max(1, int(height * scale)),
                               Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    pixmap.setDevicePixelRatio(2.0)
    return pixmap


def make_button(text: str, slot, name: str = "") -> QPushButton:
    button = QPushButton(text)
    if name:
        button.setObjectName(name)
    button.clicked.connect(slot)
    return button


def make_combo(items) -> QComboBox:
    combo = QComboBox()
    for value, label in items:
        combo.addItem(label, value)
    return combo


def row(*widgets) -> QHBoxLayout:
    layout = QHBoxLayout()
    for widget in widgets:
        layout.addStretch(1) if widget is None else layout.addWidget(widget)
    return layout


def add_all(layout: QVBoxLayout, *items) -> None:
    for item in items:
        if isinstance(item, QLayout):
            layout.addLayout(item)
        elif item is None:
            layout.addStretch(1)
        else:
            layout.addWidget(item)


class CustomFormulaDialog(QDialog):
    """задаём свою 3d-формулу в диалоговом окне."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Своя 3D-формула")
        self.resize(520, 320)
        self.result_spec: FormulaSpec | None = None
        self.name_edit = QLineEdit("Моя формула")
        self.kind_cb = make_combo(FORMULA_KINDS)
        self.editor = QPlainTextEdit(TEMPLATES["parametric"])
        self.editor.setFixedHeight(140)
        self.kind_cb.currentIndexChanged.connect(
            lambda: self.editor.setPlainText(TEMPLATES[self.kind_cb.currentData()]))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        add_all(layout, row(self.name_edit, self.kind_cb),
                QLabel("Уравнения (параметры a, b, c, d):", objectName="kicker"), self.editor,
                row(None, make_button("Отмена", self.reject),
                    make_button("ПОКАЗАТЬ В 3D", self._on_accept, "primary")))

    def _on_accept(self) -> None:
        kind, code = self.kind_cb.currentData(), self.editor.toPlainText().strip()
        spec = FormulaSpec(self.name_edit.text().strip() or "Моя формула", kind, code,
                           (3.0, 0.2, 1.0, 1.0), ((-6.0, 6.0),) * 4)
        try:
            if kind == "parametric":
                build_parametric_mesh(code, spec.params, spec.domain, (24, 24))
            else:
                build_attractor_ribbon(code, spec.params, {**spec.meta, "steps": 200})
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка в формуле", str(exc))
            return
        self.result_spec = spec
        self.accept()


class FormulaStudio(QMainWindow):
    """собираем главное окно: шапка с latex, 3d-сцена и панель управления."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Formula3D — Генеративный 3D-движок формул")
        self.resize(1260, 780)
        self.generator = FormulaGenerator()
        self.current: FormulaSpec | None = None
        self._tex_lines: tuple[str, ...] = ()
        self._syncing = False  # не даём ползункам реагировать при программной установке
        self._build_ui()
        self.on_new()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main = QHBoxLayout(root)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        main.addLayout(self._build_viewport(), 1)
        main.addWidget(self._build_panel())
        for key in ("Space", "N"):
            QShortcut(QKeySequence(key), self, activated=self.on_new)

    def _build_viewport(self) -> QVBoxLayout:
        self.gl = FormulaGLWidget()
        self.gl.errorOccurred.connect(self._show_error)
        self.title_lbl = QLabel("—", objectName="title")
        self.status_lbl = QLabel("ЛКМ: Вращение Колесо: Зум Space: Новая формула", objectName="status")
        self.tex_lbl = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.tex_lbl.setFixedHeight(88)
        hud = QFrame(objectName="hud")
        hud_layout = QVBoxLayout(hud)
        hud_layout.setContentsMargins(22, 12, 22, 16)
        hud_layout.setSpacing(10)
        add_all(hud_layout, row(self.title_lbl, None, self.status_lbl),
                QFrame(objectName="sep"), self.tex_lbl)
        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        add_all(column, hud, self.gl)
        column.setStretch(1, 1)
        return column

    def _build_panel(self) -> QFrame:
        panel = QFrame(objectName="panel")
        panel.setFixedWidth(310)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)
        self.preset_cb = make_combo([(i, f.name) for i, f in enumerate(FORMULAS)])
        self.preset_cb.activated.connect(lambda i: self._apply_spec(FORMULAS[i], *random_palette()))
        self.err_lbl = QLabel("", objectName="error", wordWrap=True)
        self.err_lbl.hide()
        params_grid = QGridLayout()
        params_grid.setSpacing(8)
        self.sliders, self.val_lbls = [], []
        for grid_row, name in enumerate("abcd"):
            slider = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=400)
            slider.valueChanged.connect(self._on_slider)
            value_lbl = QLabel("1.00", alignment=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            value_lbl.setFixedWidth(44)
            for col, widget in enumerate((QLabel(f"{name}:"), slider, value_lbl)):
                params_grid.addWidget(widget, grid_row, col)
            self.sliders.append(slider)
            self.val_lbls.append(value_lbl)
        self.pal_cb = make_combo([(name, name) for name in PALETTES])
        self.pal_cb.activated.connect(lambda: self._set_palette(self.pal_cb.currentText()))
        style_row = row(self.pal_cb, make_button("Цвета", lambda: self._set_palette(random_palette()[0])))
        style_row.setStretch(0, 1)
        add_all(layout,
            QLabel("Обзор", objectName="kicker"),
            make_button("НОВАЯ ФОРМУЛА  [ SPACE ]", self.on_new, "primary"), self.preset_cb,
            make_button("+ Своя формула", self._open_custom_dialog),
            self.err_lbl, QFrame(objectName="sep"),
            QLabel("Параметры", objectName="kicker"), params_grid, QFrame(objectName="sep"),
            QLabel("Стиль и вид", objectName="kicker"), style_row,
            row(make_button("Сброс вида", self.gl.reset_camera),
                make_button("Сохранить PNG", self._on_save_png)), None)
        return panel

    def _show_error(self, message: str) -> None:
        self.err_lbl.setText(message)
        self.err_lbl.setVisible(bool(message))

    def _update_latex_hud(self) -> None:
        pixmap = render_latex_pixmap(self._tex_lines, max(460, self.gl.width() - 48), max_height=82)
        self.tex_lbl.setPixmap(pixmap) if pixmap is not None else self.tex_lbl.setText("  |  ".join(self._tex_lines))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._tex_lines:
            self._update_latex_hud()

    def _apply_spec(self, spec: FormulaSpec, palette_name: str, palette: Palette) -> None:
        self._syncing = True
        self.current = spec
        self.title_lbl.setText(spec.name)
        self._tex_lines = tuple(formula_to_latex(spec.code, spec.kind))
        self._update_latex_hud()
        preset_index = next((i for i, f in enumerate(FORMULAS) if f.name == spec.name), -1)
        if preset_index >= 0:
            self.preset_cb.setCurrentIndex(preset_index)
        for slider, label, value, (low, high) in zip(self.sliders, self.val_lbls, spec.params, spec.ranges):
            slider.setValue(round((value - low) / max(high - low, 1e-6) * 400))
            label.setText(f"{value:.2f}")
        if palette_name in PALETTES:
            self.pal_cb.setCurrentText(palette_name)
        self._syncing = False
        self.gl.load_formula(spec, palette)

    def on_new(self) -> None:
        self._apply_spec(*self.generator.next_formula())

    def _open_custom_dialog(self) -> None:
        dialog = CustomFormulaDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_spec:
            spec = dialog.result_spec
            FORMULAS.append(spec)
            self.preset_cb.addItem(spec.name, len(FORMULAS) - 1)
            self._apply_spec(spec, self.pal_cb.currentText(), self.gl.palette)

    def _on_slider(self) -> None:
        if self._syncing or self.current is None:
            return
        values = [low + (slider.value() / 400.0) * (high - low)
                  for slider, (low, high) in zip(self.sliders, self.current.ranges)]
        for label, value in zip(self.val_lbls, values):
            label.setText(f"{value:.2f}")
        self.gl.set_params(values)

    def _set_palette(self, palette_name: str) -> None:
        self.pal_cb.setCurrentText(palette_name)
        self.gl.set_palette(PALETTES[palette_name])

    def _on_save_png(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить 3D-рендер", "formula3d.png", "PNG (*.png)")
        if path:
            self.gl.grabFramebuffer().save(path)


def main() -> None:
    fmt = QSurfaceFormat()
    fmt.setVersion(4, 1)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLESHEET)
    window = FormulaStudio()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
