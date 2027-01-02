from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QKeySequence,
    QPainter,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from core.formulas import (
    BUILTIN_FORMULAS,
    FormulaGenerator,
    PALETTES,
    get_random_palette,
)
from ui.dialog import (
    ClickableLabel,
    CustomFormulaDialog,
    render_latex_pixmap,
)
from core.meshes import export_mesh_to_stl
from core.parser import formula_to_latex
from ui.gl_widget import COLOR_MODES, FormulaGLWidget, RENDER_MODES, SLICE_AXES
from core.db import FormulaStorage
from ui.styles import COLOR_LEGENDS


class FormulaStudio(QMainWindow):
    def __init__(self, storage=None):
        super().__init__()
        self.storage = storage or FormulaStorage()
        self.custom_formulas = self.storage.load_custom_formulas()
        self.generator = FormulaGenerator(self.all_formulas)

        self.current = None
        self.tex_lines = ()
        self.is_syncing = False
        self.last_dpr = None
        self.screen_connected = False

        self.initUI()
        self.refresh_formula_list()
        self.apply_formula(BUILTIN_FORMULAS[0], "Неоновая аврора", PALETTES["Неоновая аврора"])

    def all_formulas(self):
        return list(BUILTIN_FORMULAS) + list(self.custom_formulas)

    def initUI(self):
        self.setWindowTitle("Formula3D")
        self.resize(1340, 820)

        root = QWidget(self)
        self.setCentralWidget(root)

        main_layout = QHBoxLayout(root)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        main_layout.addLayout(self.build_viewport(), 1)
        main_layout.addWidget(self.build_sidebar())

        # горячие клавиши
        QShortcut(QKeySequence("Space"), self, activated=self.on_space_pressed)
        QShortcut(QKeySequence("Ctrl+N"), self, activated=self.open_random_formula)
        QShortcut(QKeySequence("Ctrl+S"), self, activated=self.export_png)

    def build_viewport(self):
        self.gl = FormulaGLWidget(self)
        self.gl.errorOccurred.connect(self.show_error)
        self.gl.metricsUpdated.connect(self.update_metrics)

        self.title_label = QLabel("—", self)
        self.title_label.setObjectName("title")
        self.title_label.setFixedHeight(26)
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

        # кнопки управления камерой в шапке
        view_btn = QPushButton("Вид ▾", self)
        view_btn.setObjectName("ghost")
        view_btn.setToolTip("Пресеты камеры")
        view_menu = QMenu(view_btn)
        presets = (("Изометрия", "iso"), ("Сверху (XY)", "top"), ("Спереди (XZ)", "front"), ("Сбоку (YZ)", "side"))
        for label, key in presets:
            view_menu.addAction(label, lambda k=key: self.gl.set_camera_preset(k))
        view_btn.setMenu(view_menu)

        self.axes_btn = QPushButton("Оси", self)
        self.axes_btn.setObjectName("ghost")
        self.axes_btn.setCheckable(True)
        self.axes_btn.setChecked(True)
        self.axes_btn.clicked.connect(self.gl.set_show_axes)

        self.rotate_btn = QPushButton("↻", self)
        self.rotate_btn.setObjectName("ghost")
        self.rotate_btn.setCheckable(True)
        self.rotate_btn.setChecked(True)
        self.rotate_btn.setToolTip("Авто-вращение")
        self.rotate_btn.setFixedWidth(30)
        self.rotate_btn.clicked.connect(self.gl.set_auto_rotate)

        self.tex_label = ClickableLabel(self)
        self.tex_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tex_label.setFixedHeight(92)
        self.tex_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.tex_label.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tex_label.setToolTip("Нажмите, чтобы скопировать LaTeX")
        self.tex_label.clicked.connect(self.copy_latex)

        header = QFrame(self)
        header.setObjectName("hud")
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(20, 10, 16, 10)
        header_layout.setSpacing(4)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        top_row.addWidget(self.title_label, 1)
        top_row.addWidget(view_btn)
        top_row.addWidget(self.axes_btn)
        top_row.addWidget(self.rotate_btn)

        header_layout.addLayout(top_row)
        header_layout.addWidget(self.tex_label)

        column = QVBoxLayout()
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        column.addWidget(header)
        column.addWidget(self.gl, 1)
        return column

    def build_sidebar(self):
        panel = QFrame(self)
        panel.setObjectName("panel")
        panel.setFixedWidth(320)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.error_label = QLabel("", self)
        self.error_label.setObjectName("error")
        self.error_label.setWordWrap(True)
        self.error_label.hide()

        self.tabs = QTabWidget(self)
        for page, title in ((self.build_catalog_tab(), "Каталог"), (self.build_view_tab(), "Вид")):
            scroll = QScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            self.tabs.addTab(scroll, title)

        layout.addWidget(self.error_label)
        layout.addWidget(self.tabs, 1)
        return panel

    def build_catalog_tab(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(9)

        random_btn = QPushButton("Случайная", page)
        random_btn.setObjectName("primary")
        random_btn.setToolTip("Случайная [Space]")
        random_btn.clicked.connect(self.open_random_formula)

        add_btn = QPushButton("+ Своя", page)
        add_btn.clicked.connect(self.add_custom_formula)

        more_btn = QPushButton("⋯", page)
        more_btn.setToolTip("Управление своей формулой")
        more_btn.setFixedWidth(34)
        menu = QMenu(more_btn)
        self.action_edit = menu.addAction("Редактировать формулу", self.edit_custom_formula)
        self.action_delete = menu.addAction("Удалить формулу", self.delete_custom_formula)
        more_btn.setMenu(menu)

        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        action_row.addWidget(random_btn)
        action_row.addWidget(add_btn)
        action_row.addWidget(more_btn)

        # список всех формул (встроенные + пользовательские)
        self.formula_list = QListWidget(page)
        self.formula_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.formula_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.formula_list.setFixedHeight(265)
        self.formula_list.itemClicked.connect(self.on_formula_clicked)

        # блок параметров с фиксированной высотой
        reset_btn = QPushButton("↺", page)
        reset_btn.setObjectName("ghost")
        reset_btn.setToolTip("Сбросить параметры")
        reset_btn.setFixedWidth(28)
        reset_btn.clicked.connect(self.reset_params)

        params_title = QLabel("ПАРАМЕТРЫ", page)
        params_title.setObjectName("section_title")

        params_header = QWidget(page)
        params_header.setFixedHeight(24)
        ph_layout = QHBoxLayout(params_header)
        ph_layout.setContentsMargins(0, 0, 0, 0)
        ph_layout.addWidget(params_title)
        ph_layout.addStretch()
        ph_layout.addWidget(reset_btn)

        params_box = QWidget(page)
        params_box.setFixedHeight(104)
        pb_layout = QVBoxLayout(params_box)
        pb_layout.setContentsMargins(0, 0, 0, 0)

        grid = QGridLayout()
        grid.setSpacing(6)
        grid.setContentsMargins(0, 0, 0, 0)

        self.param_labels = []
        self.sliders = []
        self.value_labels = []

        for row_idx, name in enumerate("abcd"):
            name_lbl = QLabel(name, page)
            name_lbl.setObjectName("muted")
            name_lbl.setFixedSize(88, 20)

            slider = QSlider(Qt.Orientation.Horizontal, page)
            slider.setRange(0, 400)
            slider.setFixedHeight(20)
            slider.valueChanged.connect(self.on_slider_changed)

            val_lbl = QLabel("1.00", page)
            val_lbl.setObjectName("metric_value")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setFixedSize(40, 20)

            grid.addWidget(name_lbl, row_idx, 0)
            grid.addWidget(slider, row_idx, 1)
            grid.addWidget(val_lbl, row_idx, 2)

            self.param_labels.append(name_lbl)
            self.sliders.append(slider)
            self.value_labels.append(val_lbl)

        pb_layout.addLayout(grid)
        pb_layout.addStretch()

        # описание и метрики формулы
        about_title = QLabel("О ФОРМУЛЕ", page)
        about_title.setObjectName("section_title")

        self.desc_label = QLabel("", page)
        self.desc_label.setWordWrap(True)
        self.desc_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.desc_label.setFixedHeight(44)
        self.desc_label.setStyleSheet("color:#9aa3b2; font-size:11px; line-height:1.32;")

        metrics_box = QWidget(page)
        metrics_box.setFixedHeight(40)
        mb_layout = QVBoxLayout(metrics_box)
        mb_layout.setContentsMargins(0, 0, 0, 0)

        m_grid = QGridLayout()
        m_grid.setSpacing(4)
        m_grid.setContentsMargins(0, 0, 0, 0)

        self.metric_rows = []
        for idx in range(2):
            key_lbl = QLabel("", page)
            key_lbl.setObjectName("metric_name")
            key_lbl.setFixedHeight(16)

            val_lbl = QLabel("", page)
            val_lbl.setObjectName("metric_value")
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
            val_lbl.setFixedHeight(16)

            m_grid.addWidget(key_lbl, idx, 0)
            m_grid.addWidget(val_lbl, idx, 1)
            self.metric_rows.append((key_lbl, val_lbl))

        mb_layout.addLayout(m_grid)
        mb_layout.addStretch()

        self.butterfly_check = QCheckBox("Эффект бабочки (Δ₀ = 10⁻⁴)", page)
        self.butterfly_check.toggled.connect(self.gl.set_dual_trajectory)

        sep1 = QFrame(page)
        sep1.setObjectName("sep")
        sep2 = QFrame(page)
        sep2.setObjectName("sep")

        layout.addLayout(action_row)
        layout.addWidget(self.formula_list)
        layout.addWidget(sep1)
        layout.addWidget(params_header)
        layout.addWidget(params_box)
        layout.addWidget(sep2)
        layout.addWidget(about_title)
        layout.addWidget(self.desc_label)
        layout.addWidget(metrics_box)
        layout.addWidget(self.butterfly_check)
        layout.addStretch()
        return page

    def build_view_tab(self):
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(11)

        # настройка раскраски и палитры
        color_title = QLabel("РАСКРАСКА", page)
        color_title.setObjectName("section_title")

        self.color_mode_combo = QComboBox(page)
        for val, label in COLOR_MODES:
            self.color_mode_combo.addItem(label, val)
        self.color_mode_combo.currentIndexChanged.connect(self.on_color_mode_changed)

        self.legend_label = QLabel("", page)
        self.legend_label.setObjectName("legend")
        self.legend_label.setWordWrap(True)
        self.legend_label.hide()

        self.palette_combo = QComboBox(page)
        for name in PALETTES:
            self.palette_combo.addItem(name, name)
        self.palette_combo.activated.connect(self.on_palette_picked)

        random_pal_btn = QPushButton("↻", page)
        random_pal_btn.setObjectName("ghost")
        random_pal_btn.setToolTip("Случайная палитра")
        random_pal_btn.setFixedWidth(30)
        random_pal_btn.clicked.connect(self.on_random_palette)

        self.palette_box = QWidget(page)
        pal_layout = QVBoxLayout(self.palette_box)
        pal_layout.setContentsMargins(0, 0, 0, 0)
        pal_layout.setSpacing(6)

        pal_title = QLabel("ПАЛИТРА", page)
        pal_title.setObjectName("section_title")
        pal_row = QHBoxLayout()
        pal_row.setSpacing(6)
        pal_row.addWidget(self.palette_combo)
        pal_row.addWidget(random_pal_btn)
        pal_layout.addWidget(pal_title)
        pal_layout.addLayout(pal_row)

        geom_title = QLabel("ГЕОМЕТРИЯ", page)
        geom_title.setObjectName("section_title")

        self.render_mode_combo = QComboBox(page)
        for val, label in RENDER_MODES:
            self.render_mode_combo.addItem(label, val)
        self.render_mode_combo.currentIndexChanged.connect(self.on_render_mode_changed)

        # срез 3d-фигуры плоскостью по выбранной оси
        slice_title = QLabel("3D-СЕЧЕНИЕ", page)
        slice_title.setObjectName("section_title")

        self.slice_axis_combo = QComboBox(page)
        for val, label in SLICE_AXES:
            self.slice_axis_combo.addItem(label, val)
        self.slice_axis_combo.currentIndexChanged.connect(self.on_slice_changed)

        self.slice_slider = QSlider(Qt.Orientation.Horizontal, page)
        self.slice_slider.setRange(-150, 150)
        self.slice_slider.setValue(0)
        self.slice_slider.valueChanged.connect(self.on_slice_changed)

        self.slice_value_label = QLabel("0.00", page)
        self.slice_value_label.setObjectName("metric_value")
        self.slice_value_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.slice_value_label.setFixedWidth(38)

        self.slice_row = QWidget(page)
        slice_layout = QHBoxLayout(self.slice_row)
        slice_layout.setContentsMargins(0, 0, 0, 0)
        slice_layout.setSpacing(8)
        slice_layout.addWidget(self.slice_slider, 1)
        slice_layout.addWidget(self.slice_value_label)
        self.slice_row.hide()

        export_title = QLabel("ЭКСПОРТ", page)
        export_title.setObjectName("section_title")

        png_btn = QPushButton("Снимок PNG", page)
        png_btn.clicked.connect(self.export_png)
        stl_btn = QPushButton("3D-печать STL", page)
        stl_btn.clicked.connect(self.export_stl)

        export_row = QHBoxLayout()
        export_row.setSpacing(6)
        export_row.addWidget(png_btn)
        export_row.addWidget(stl_btn)

        self.png_latex_check = QCheckBox("Добавлять формулу на PNG", page)
        self.png_latex_check.setChecked(True)

        sep1 = QFrame(page)
        sep1.setObjectName("sep")
        sep2 = QFrame(page)
        sep2.setObjectName("sep")

        layout.addWidget(color_title)
        layout.addWidget(self.color_mode_combo)
        layout.addWidget(self.legend_label)
        layout.addWidget(self.palette_box)
        layout.addWidget(geom_title)
        layout.addWidget(self.render_mode_combo)
        layout.addWidget(sep1)
        layout.addWidget(slice_title)
        layout.addWidget(self.slice_axis_combo)
        layout.addWidget(self.slice_row)
        layout.addWidget(sep2)
        layout.addWidget(export_title)
        layout.addLayout(export_row)
        layout.addWidget(self.png_latex_check)
        layout.addStretch()
        return page

    def show_error(self, message):
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def on_space_pressed(self):
        if not isinstance(QApplication.focusWidget(), (QLineEdit, QPlainTextEdit)):
            self.open_random_formula()

    def open_random_formula(self):
        spec, pal_name, palette = self.generator.next_formula()
        self.apply_formula(spec, pal_name, palette)

    def refresh_formula_list(self):
        self.formula_list.clear()
        for spec in self.all_formulas():
            item = QListWidgetItem(spec.name)
            item.setData(Qt.ItemDataRole.UserRole, spec.id)
            self.formula_list.addItem(item)
            if self.current and spec.id == self.current.id:
                self.formula_list.setCurrentItem(item)

    def on_formula_clicked(self, item):
        formula_id = item.data(Qt.ItemDataRole.UserRole)
        for spec in self.all_formulas():
            if spec.id == formula_id:
                self.apply_formula(spec, self.palette_combo.currentText(), self.gl.palette)
                return

    def apply_formula(self, spec, palette_name, palette):
        self.is_syncing = True
        self.current = spec

        self.title_label.setText(spec.name)
        self.action_edit.setEnabled(spec.is_custom)
        self.action_delete.setEnabled(spec.is_custom)

        self.tex_lines = tuple(formula_to_latex(spec.code, spec.kind))
        self.update_latex_header()

        for idx in range(4):
            active = idx < spec.active_params
            val = spec.params[idx]
            low, high = spec.ranges[idx]

            self.param_labels[idx].setText(spec.param_names[idx])
            self.param_labels[idx].setVisible(active)
            self.sliders[idx].setVisible(active)
            self.value_labels[idx].setVisible(active)

            slider_pos = round((val - low) / max(high - low, 1e-6) * 400)
            self.sliders[idx].setValue(slider_pos)
            self.value_labels[idx].setText(f"{val:.2f}")

        self.butterfly_check.setVisible(spec.kind == "attractor")
        if spec.kind != "attractor":
            self.butterfly_check.setChecked(False)

        self.desc_label.setText(spec.description or "Пользовательская 3D-формула.")

        if palette_name in PALETTES:
            self.palette_combo.setCurrentText(palette_name)

        for row_idx in range(self.formula_list.count()):
            if self.formula_list.item(row_idx).data(Qt.ItemDataRole.UserRole) == spec.id:
                self.formula_list.setCurrentRow(row_idx)
                break

        self.is_syncing = False
        self.gl.load_formula(spec, palette)

    def update_latex_header(self):
        dpr = self.devicePixelRatioF()
        self.last_dpr = dpr

        if self.tex_label.width() > 100:
            avail_w = max(320, self.tex_label.width() - 16)
        else:
            avail_w = 700

        pixmap = render_latex_pixmap(self.tex_lines, avail_w, 86, dpr)
        if pixmap is not None:
            self.tex_label.setPixmap(pixmap)
        else:
            self.tex_label.setText("  |  ".join(self.tex_lines))

    def showEvent(self, event):
        super().showEvent(event)
        # если пользователь перетащил окно на другой монитор, перерисовываем формулу
        if self.windowHandle() and not self.screen_connected:
            self.screen_connected = True
            self.windowHandle().screenChanged.connect(self.on_screen_changed)
        if self.tex_lines:
            QTimer.singleShot(0, self.update_latex_header)

    def on_screen_changed(self, screen):
        if self.tex_lines:
            self.update_latex_header()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.tex_lines:
            self.update_latex_header()

    def moveEvent(self, event):
        super().moveEvent(event)
        if self.tex_lines and self.last_dpr != self.devicePixelRatioF():
            self.update_latex_header()

    def copy_latex(self):
        if not self.tex_lines:
            return
        QApplication.clipboard().setText(" \\\\\n".join(self.tex_lines))
        QToolTip.showText(QCursor.pos(), "LaTeX скопирован ✓", self.tex_label, self.tex_label.rect(), 1400)

    def on_slider_changed(self):
        if self.is_syncing or self.current is None:
            return

        values = []
        for idx in range(4):
            low, high = self.current.ranges[idx]
            val = low + (self.sliders[idx].value() / 400.0) * (high - low)
            values.append(val)
            self.value_labels[idx].setText(f"{val:.2f}")

        self.gl.set_params(values)

    def reset_params(self):
        if self.current is None:
            return

        self.is_syncing = True
        for idx in range(4):
            val = self.current.params[idx]
            low, high = self.current.ranges[idx]
            self.sliders[idx].setValue(round((val - low) / max(high - low, 1e-6) * 400))
            self.value_labels[idx].setText(f"{val:.2f}")
        self.is_syncing = False

        self.gl.set_params(list(self.current.params), immediate=True)

    def on_color_mode_changed(self):
        mode = int(self.color_mode_combo.currentData())
        self.gl.set_color_mode(mode)
        legend = COLOR_LEGENDS.get(mode, "")
        self.legend_label.setText(legend)
        self.legend_label.setVisible(bool(legend))
        self.palette_box.setVisible(mode == 0)

    def on_palette_picked(self):
        name = self.palette_combo.currentText()
        self.select_palette(name)

    def on_random_palette(self):
        name, _ = get_random_palette()
        self.select_palette(name)

    def select_palette(self, name):
        self.palette_combo.setCurrentText(name)
        self.gl.set_palette(PALETTES[name])

    def on_render_mode_changed(self):
        self.gl.set_render_mode(self.render_mode_combo.currentData())

    def on_slice_changed(self):
        axis = int(self.slice_axis_combo.currentData())
        pos = self.slice_slider.value() / 100.0
        self.slice_row.setVisible(axis > 0)
        self.slice_value_label.setText(f"{pos:+.2f}")
        self.gl.set_slice(axis, pos)

    def update_metrics(self, metrics):
        rows = []
        kind = self.current.kind if self.current else ""

        if metrics.surface_area is not None:
            rows.append(("Площадь поверхности", f"{metrics.surface_area:.2f} ед²"))
            if metrics.gauss_k_range:
                lo, hi = metrics.gauss_k_range
                rows.append(("Гауссова кривизна K", f"[{lo:.2f}; {hi:.2f}]"))
        elif kind == "curve":
            if metrics.curve_length is not None:
                rows.append(("Длина кривой", f"{metrics.curve_length:.2f} ед."))
            if metrics.gauss_k_range:
                lo, hi = metrics.gauss_k_range
                rows.append(("Кривизна κ(t)", f"[{lo:.2f}; {hi:.2f}]"))
        elif kind == "attractor":
            if metrics.curve_length is not None:
                rows.append(("Длина траектории", f"{metrics.curve_length:.1f} ед."))
            if metrics.chaos_max_divergence is not None:
                rows.append(("Хаос Δ_max (из 10⁻⁴)", f"{metrics.chaos_max_divergence:.2f}"))
        elif kind == "vector_field":
            if metrics.field_mag_range:
                lo, hi = metrics.field_mag_range
                rows.append(("Модуль поля |F|", f"[{lo:.2f}; {hi:.2f}]"))
            if metrics.gauss_k_range:
                lo, hi = metrics.gauss_k_range
                rows.append(("Дивергенция div F", f"[{lo:.2f}; {hi:.2f}]"))

        for idx, (key_lbl, val_lbl) in enumerate(self.metric_rows):
            visible = idx < len(rows)
            key_lbl.setVisible(visible)
            val_lbl.setVisible(visible)
            if visible:
                key_lbl.setText(rows[idx][0])
                val_lbl.setText(rows[idx][1])

    def save_and_open_custom(self, spec):
        saved = self.storage.save_custom_formula(spec)
        self.custom_formulas = self.storage.load_custom_formulas()
        self.refresh_formula_list()
        self.apply_formula(saved, self.palette_combo.currentText(), self.gl.palette)

    def add_custom_formula(self):
        dialog = CustomFormulaDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_spec:
            self.save_and_open_custom(dialog.result_spec)

    def edit_custom_formula(self):
        if not (self.current and self.current.is_custom):
            return
        dialog = CustomFormulaDialog(self, edit_spec=self.current)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_spec:
            self.save_and_open_custom(dialog.result_spec)

    def delete_custom_formula(self):
        if not (self.current and self.current.is_custom):
            return
        ans = QMessageBox.question(self, "Удалить формулу", f"Удалить «{self.current.name}»?")
        if ans == QMessageBox.StandardButton.Yes:
            self.storage.delete_custom_formula(self.current.id)
            self.custom_formulas = self.storage.load_custom_formulas()
            self.refresh_formula_list()
            self.apply_formula(BUILTIN_FORMULAS[0], self.palette_combo.currentText(), self.gl.palette)

    def export_png(self):
        # сохраняем кадр opengl и при желании рисуем сверху формулу
        default_name = f"{self.current.id}.png" if self.current else "formula3d.png"
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить PNG", default_name, "PNG (*.png)")
        if not path:
            return

        frame = self.gl.grabFramebuffer()
        if self.png_latex_check.isChecked() and self.tex_lines:
            pixmap = render_latex_pixmap(self.tex_lines, frame.width() - 60, 86, 1.0)
            if pixmap is not None:
                painter = QPainter(frame)
                painter.fillRect(0, 0, frame.width(), 100, QColor(9, 10, 12, 185))
                x = max(16, (frame.width() - pixmap.width()) // 2)
                y = max(8, (100 - pixmap.height()) // 2)
                painter.drawPixmap(x, y, pixmap)
                painter.end()

        frame.save(path)

    def export_stl(self):
        mesh = self.gl.current_mesh()
        if mesh is None or self.current is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт STL", f"{self.current.id}.stl", "STL (*.stl)")
        if path:
            export_mesh_to_stl(path, mesh, self.current.name)
