import math
from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from core.formulas import KIND_LABELS, create_formula
from core.meshes import build_mesh_for_formula
from core.parser import find_used_params, formula_to_latex, parse_formula

# шаблоны уравнений для каждого из 6 типов
FORMULA_TEMPLATES = {
    "explicit": (
        "r = sqrt(x^2 + y^2)\nz = a*sin(b*r)/(r + 0.4) + c*x*y*0.15",
        (-4.0, 4.0, -4.0, 4.0),
        (1.5, 2.5, 0.2, 1.0),
    ),
    "parametric": (
        "r = 1 + 0.32*sin(a*v)*cos(b*u)\nx = r*sin(v)*cos(u)\ny = r*cos(v)\nz = r*sin(v)*sin(u)",
        (0.0, 6.2832, 0.02, 3.12),
        (4.0, 5.0, 1.0, 1.0),
    ),
    "spherical": (
        "r = 1 + a*sin(round(b)*theta)*cos(round(c)*phi)",
        (0.02, 3.12, 0.0, 6.2832),
        (0.4, 3.0, 4.0, 1.0),
    ),
    "curve": (
        "x = (2 + a*cos(b*t))*cos(t)\ny = a*sin(b*t)\nz = (2 + a*cos(b*t))*sin(t)",
        (0.0, 6.2832, 0.0, 1.0),
        (0.7, 5.0, 1.0, 1.0),
    ),
    "attractor": (
        "dx = a*(y - x)\ndy = x*(b - z) - y\ndz = x*y - c*z",
        (-2.0, 2.0, -2.0, 2.0),
        (10.0, 28.0, 2.667, 1.0),
    ),
    "vector_field": (
        "Fx = -a*y + b*x\nFy = a*x + b*y\nFz = c*(1 - x^2 - y^2)",
        (-1.8, 1.8, -1.8, 1.8),
        (1.2, 0.15, 0.6, 1.0),
    ),
}

TEX_PARSER = MathTextParser("agg")
TEX_FONT = FontProperties(size=22, math_fontfamily="stix")


# рендер latex в пиксели экрана
@lru_cache(maxsize=256)
def render_latex_pixmap(lines, max_w, max_h=88, dpr=1.0):
    dpr = max(1.0, round(float(dpr) * 4.0) / 4.0)
    target_w = max(160, int(round(max_w * dpr)))
    target_h = max(44, int(round(max_h * dpr)))
    dpi = max(96, int(round(132.0 * dpr)))
    gap = max(8, int(round(10.0 * dpr)))
    pad = max(4, int(round(4.0 * dpr)))

    try:
        masks = [TEX_PARSER.parse(f"${line}$", dpi=dpi, prop=TEX_FONT).image for line in lines]
    except Exception:
        return None
    if not masks:
        return None

    w = max(mask.shape[1] for mask in masks) + 2 * pad
    h = sum(mask.shape[0] for mask in masks) + gap * (len(masks) - 1) + 2 * pad

    # если формула не влезает, перерисовываем сразу в нужном dpi без мыла
    scale = min(1.0, target_w / max(w, 1), target_h / max(h, 1))
    if scale < 0.99:
        dpi = max(int(round(68.0 * dpr)), int(math.floor(dpi * scale)))
        gap = max(5, int(round(gap * scale)))
        try:
            masks = [TEX_PARSER.parse(f"${line}$", dpi=dpi, prop=TEX_FONT).image for line in lines]
        except Exception:
            return None
        w = max(mask.shape[1] for mask in masks) + 2 * pad
        h = sum(mask.shape[0] for mask in masks) + gap * (len(masks) - 1) + 2 * pad

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    y = pad
    for mask in masks:
        mask_h, mask_w = mask.shape
        x = (w - mask_w) // 2
        alpha = np.clip(np.power(mask.astype(np.float32) / 255.0, 0.72) * 255.0, 0, 255).astype(np.uint8)
        rgba[y:y + mask_h, x:x + mask_w] = alpha[..., None]
        y += mask_h + gap

    img = QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888_Premultiplied).copy()
    pixmap = QPixmap.fromImage(img)
    pixmap.setDevicePixelRatio(dpr)
    return pixmap


class ClickableLabel(QLabel):
    clicked = pyqtSignal()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


def default_target_for_kind(kind):
    if kind == "explicit":
        return "z"
    if kind == "spherical":
        return "r"
    return None


class CustomFormulaDialog(QDialog):
    def __init__(self, parent=None, edit_spec=None):
        super().__init__(parent)
        self.edit_spec = edit_spec
        self.result_spec = None
        self.initUI()

    def initUI(self):
        if self.edit_spec:
            self.setWindowTitle("Редактор формулы")
        else:
            self.setWindowTitle("Новая 3D-формула")
        self.resize(560, 410)

        # название и тип формулы
        default_name = self.edit_spec.name if self.edit_spec else "Моя 3D-формула"
        self.name_input = QLineEdit(default_name, self)

        self.kind_combo = QComboBox(self)
        for key, label in KIND_LABELS.items():
            self.kind_combo.addItem(label, key)

        if self.edit_spec:
            idx = self.kind_combo.findData(self.edit_spec.kind)
            if idx >= 0:
                self.kind_combo.setCurrentIndex(idx)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        top_row.addWidget(self.name_input)
        top_row.addWidget(self.kind_combo)

        # поле ввода уравнений и предпросмотр
        self.code_editor = QPlainTextEdit(self)
        self.code_editor.setFixedHeight(130)

        default_desc = self.edit_spec.description if self.edit_spec else ""
        self.desc_input = QLineEdit(default_desc, self)
        self.desc_input.setPlaceholderText("Краткое описание (необязательно)")

        self.preview_label = QLabel("Предпросмотр LaTeX", self)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setFixedHeight(74)
        self.preview_label.setStyleSheet("background:#111319; border:1px solid #1e222d; border-radius:6px;")

        self.status_label = QLabel("", self)
        self.status_label.setObjectName("muted")

        hint_label = QLabel(
            "Функции: sin, cos, tan/tg, cot/ctg, asin, acos, atan, atan2, sh, ch, th, exp, ln/log, "
            "sqrt, cbrt, abs, sign, floor, round, min, max, clamp, hypot, π, θ, φ, ^, 2sin(πx).",
            self,
        )
        hint_label.setWordWrap(True)
        hint_label.setObjectName("muted")

        cancel_btn = QPushButton("Отмена", self)
        cancel_btn.setObjectName("ghost")
        cancel_btn.clicked.connect(self.reject)

        save_btn = QPushButton("Сохранить и показать", self)
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self.save_formula)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        btn_row.addStretch()
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(save_btn)

        eq_title = QLabel("УРАВНЕНИЯ (ПАРАМЕТРЫ a, b, c, d)", self)
        eq_title.setObjectName("section_title")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)
        layout.addLayout(top_row)
        layout.addWidget(eq_title)
        layout.addWidget(self.code_editor)
        layout.addWidget(hint_label)
        layout.addWidget(self.preview_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.desc_input)
        layout.addLayout(btn_row)

        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(180)
        self.preview_timer.timeout.connect(self.update_preview)

        self.code_editor.textChanged.connect(self.preview_timer.start)
        self.kind_combo.currentIndexChanged.connect(self.on_kind_changed)

        if self.edit_spec:
            self.code_editor.setPlainText(self.edit_spec.code)
        else:
            self.on_kind_changed()
        self.update_preview()

    def on_kind_changed(self):
        code, _, _ = FORMULA_TEMPLATES[self.kind_combo.currentData()]
        self.code_editor.setPlainText(code)
        self.update_preview()

    def update_preview(self):
        code = self.code_editor.toPlainText().strip()
        kind = self.kind_combo.currentData()
        if not code:
            self.preview_label.setText("Введите уравнения...")
            self.status_label.setText("")
            return

        try:
            parse_formula(code, use_numpy=True, default_target=default_target_for_kind(kind))
            self.status_label.setStyleSheet("color:#86efac; font-family:monospace; font-size:10.5px;")
            self.status_label.setText("Формула корректна")
        except Exception as exc:
            self.status_label.setStyleSheet("color:#fca5a5; font-family:monospace; font-size:10.5px;")
            self.status_label.setText(f"✕ {exc}")

        lines = tuple(formula_to_latex(code, kind))
        pixmap = render_latex_pixmap(lines, 510, 68, self.devicePixelRatioF())
        if pixmap is not None:
            self.preview_label.setPixmap(pixmap)
        else:
            self.preview_label.setText("  |  ".join(lines))

    def save_formula(self):
        kind = self.kind_combo.currentData()
        code = self.code_editor.toPlainText().strip()
        _, domain, default_params = FORMULA_TEMPLATES[kind]

        ranges = []
        for val in default_params:
            span = max(3.0, abs(val) * 0.8 + 2.0)
            ranges.append((round(val - span, 2), round(val + span, 2)))

        meta_by_kind = {
            "attractor": {"init": (0.1, 0.0, 0.0), "dt": 0.006, "steps": 9000},
            "vector_field": {"grid_n": 6},
            "curve": {"samples": 420, "radius": 0.065},
        }

        used_params = find_used_params(code, default_target_for_kind(kind))
        active_count = 1
        for i, ch in enumerate("abcd"):
            if ch in used_params:
                active_count = i + 1

        formula_id = self.edit_spec.id if self.edit_spec else ""
        name = self.name_input.text().strip() or "Моя 3D-формула"
        desc = self.desc_input.text().strip() or "Пользовательская 3D-формула."

        spec = create_formula(
            formula_id=formula_id,
            name=name,
            kind=kind,
            code=code,
            params=default_params[:active_count],
            ranges=ranges[:active_count],
            domain=domain,
            description=desc,
            is_custom=True,
            **meta_by_kind.get(kind, {}),
        )

        # проверяем, что формула реально собирается без ошибок
        try:
            build_mesh_for_formula(spec, spec.params, preview=True)
        except Exception as exc:
            QMessageBox.warning(self, "Ошибка в формуле", str(exc))
            return

        self.result_spec = spec
        self.accept()
