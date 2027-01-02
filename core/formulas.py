import math
import random
from dataclasses import dataclass, field

PI = math.pi
TAU = 2.0 * math.pi
DEFAULT_RANGE = (0.5, 2.0)

KIND_LABELS = {
    "explicit": "Явная  z = f(x, y)",
    "parametric": "Параметрическая  (x, y, z)(u, v)",
    "spherical": "Сферическая  r(θ, φ)",
    "curve": "3D-кривая / Узел  r(t)",
    "attractor": "Аттрактор / ОДУ  (dx, dy, dz)",
    "vector_field": "Векторное поле  F(x, y, z)",
}

# косинусные палитры
PALETTES = {
    "Неоновая аврора": ((0.50, 0.50, 0.50), (0.50, 0.50, 0.50), (1.00, 1.00, 1.00), (0.00, 0.33, 0.67)),
    "Циан и маджента": ((0.55, 0.35, 0.55), (0.45, 0.45, 0.45), (1.00, 1.00, 0.80), (0.80, 0.20, 0.55)),
    "Солнечная плазма": ((0.55, 0.45, 0.35), (0.45, 0.45, 0.45), (1.00, 0.90, 0.70), (0.00, 0.15, 0.35)),
    "Биолюминесценция": ((0.32, 0.55, 0.52), (0.48, 0.45, 0.48), (1.00, 1.20, 1.10), (0.35, 0.10, 0.60)),
    "Радужный опал": ((0.58, 0.55, 0.62), (0.42, 0.42, 0.40), (1.20, 1.10, 1.00), (0.10, 0.35, 0.65)),
    "Изумруд и золото": ((0.45, 0.55, 0.38), (0.45, 0.42, 0.40), (1.00, 1.00, 0.90), (0.20, 0.45, 0.75)),
    "Ультрафиолет": ((0.48, 0.38, 0.65), (0.48, 0.42, 0.38), (1.00, 0.85, 1.00), (0.65, 0.25, 0.10)),
    "Расплавленная медь": ((0.55, 0.40, 0.32), (0.45, 0.38, 0.32), (1.00, 1.00, 0.80), (0.05, 0.20, 0.40)),
}


def get_random_palette():
    name = random.choice(list(PALETTES))
    return name, PALETTES[name]


@dataclass
class FormulaSpec:
    id: str
    name: str
    kind: str
    code: str
    params: tuple = (1.0, 1.0, 1.0, 1.0)
    param_names: tuple = ("a", "b", "c", "d")
    active_params: int = 4
    ranges: tuple = (DEFAULT_RANGE, DEFAULT_RANGE, DEFAULT_RANGE, DEFAULT_RANGE)
    domain: tuple = (0.0, TAU, 0.0, PI)
    meta: dict = field(default_factory=dict)
    description: str = ""
    is_custom: bool = False


def create_formula(
    formula_id,
    name,
    kind,
    code,
    params=(),
    ranges=(),
    domain=(0.0, TAU, 0.0, PI),
    param_names=(),
    description="",
    is_custom=False,
    **meta,
):
    # добиваем параметры и диапазоны до 4 штук, чтобы слайдеры всегда совпадали
    if params:
        active_count = max(1, min(4, len(params)))
    else:
        active_count = 4

    padded_params = [float(v) for v in params]
    while len(padded_params) < 4:
        padded_params.append(1.0)

    padded_ranges = [(float(lo), float(hi)) for lo, hi in ranges]
    while len(padded_ranges) < 4:
        padded_ranges.append(DEFAULT_RANGE)

    base_names = ["a", "b", "c", "d"]
    padded_names = list(param_names)
    while len(padded_names) < 4:
        padded_names.append(base_names[len(padded_names)])

    return FormulaSpec(
        id=formula_id,
        name=name,
        kind=kind,
        code=code,
        params=tuple(padded_params[:4]),
        param_names=tuple(padded_names[:4]),
        active_params=active_count,
        ranges=tuple(padded_ranges[:4]),
        domain=tuple(float(v) for v in domain),
        meta=meta,
        description=description,
        is_custom=is_custom,
    )


BUILTIN_FORMULAS = [
    # явные поверхности
    create_formula(
        "explicit_saddle",
        "Гиперболический параболоид (Седло)",
        "explicit",
        "z = a*x^2 - b*y^2 + c*x*y",
        params=(0.65, 0.65, 0.0),
        ranges=((-1.5, 1.5), (-1.5, 1.5), (-1.2, 1.2)),
        domain=(-2.4, 2.4, -2.4, 2.4),
        param_names=("a (ось X)", "b (ось Y)", "c (поворот)"),
        description="Поверхность 2-го порядка с седловой точкой в (0, 0) и кривизной K < 0.",
    ),
    create_formula(
        "explicit_ripple",
        "Затухающая волновая рябь",
        "explicit",
        "r = sqrt(x^2 + y^2)\nz = a*cos(b*r)*exp(-c*r) + d*sin(x)*cos(y)",
        params=(1.35, 3.6, 0.28, 0.0),
        ranges=((0.2, 2.5), (1.0, 8.0), (0.0, 0.8), (0.0, 0.6)),
        domain=(-4.5, 4.5, -4.5, 4.5),
        param_names=("A (амплит.)", "k (частота)", "γ (затух.)", "d (фон)"),
        description="Цилиндрическая волна с экспоненциальным затуханием от источника.",
        grid=(100, 100),
    ),
    create_formula(
        "explicit_higgs",
        "Потенциал «Мексиканская шляпа»",
        "explicit",
        "r2 = x^2 + y^2\nz = a*r2^2 - b*r2 + c*x",
        params=(0.35, 1.25, 0.0),
        ranges=((0.1, 0.9), (0.1, 2.5), (-0.8, 0.8)),
        domain=(-2.1, 2.1, -2.1, 2.1),
        param_names=("λ (кварт.)", "μ² (глубина)", "h (поле)"),
        description="Потенциал спонтанного нарушения симметрии (механизм Хиггса) с кольцом минимумов.",
    ),
    create_formula(
        "explicit_peaks",
        "Ландшафт оптимизации (Пики Гаусса)",
        "explicit",
        "z = a*exp(-((x - 1)^2 + (y - 0.5)^2)/b) - c*exp(-((x + 1)^2 + (y + 0.7)^2)/b) + 0.6*exp(-(x^2 + (y + 1.2)^2)/d)",
        params=(1.8, 0.95, 1.6, 0.7),
        ranges=((0.2, 3.0), (0.25, 2.5), (0.2, 3.0), (0.2, 2.0)),
        domain=(-3.2, 3.2, -3.2, 3.2),
        param_names=("h₁ (пик)", "σ² (ширина)", "h₂ (яма)", "w (доп. пик)"),
        description="Многоэкстремальная поверхность с локальными минимумами, максимумами и перевалами.",
    ),
    # параметрические поверхности
    create_formula(
        "param_klein",
        "Бутылка Клейна",
        "parametric",
        "r = a + cos(u/2)*sin(v) - sin(u/2)*sin(2*v)\n"
        "x = r*cos(u)\n"
        "y = b*(sin(u/2)*sin(v) + cos(u/2)*sin(2*v))\n"
        "z = r*sin(u)",
        params=(2.4, 1.0),
        ranges=((1.5, 3.8), (0.4, 2.0)),
        domain=(0.0, TAU, 0.0, TAU),
        param_names=("R (радиус)", "h (вытяжка)"),
        description="Неориентируемая замкнутая поверхность без внутренней и внешней сторон.",
    ),
    create_formula(
        "param_mobius",
        "Лента Мёбиуса",
        "parametric",
        "s = a + v*cos(b*u/2)\n"
        "x = s*cos(u)\n"
        "y = v*sin(b*u/2)\n"
        "z = s*sin(u)",
        params=(1.5, 1.0),
        ranges=((0.8, 2.5), (1.0, 5.0)),
        domain=(0.0, TAU, -0.55, 0.55),
        param_names=("R (радиус)", "n (полуоб.)"),
        description="Простейшая односторонняя поверхность с одним краем (при нечётном n).",
        grid=(120, 32),
    ),
    create_formula(
        "param_enneper",
        "Минимальная поверхность Эннепера",
        "parametric",
        "x = a*(u - u^3/3 + u*v^2)\n"
        "y = a*(u^2 - v^2)\n"
        "z = a*(v - v^3/3 + v*u^2)",
        params=(1.0,),
        ranges=((0.4, 2.0),),
        domain=(-1.85, 1.85, -1.85, 1.85),
        param_names=("k (масштаб)",),
        description="Классическая минимальная поверхность со средней кривизной H = 0 и K ≤ 0.",
        grid=(96, 96),
    ),
    create_formula(
        "param_helicoid_catenoid",
        "Морфинг: Катеноид ↔ Геликоид",
        "parametric",
        "x = cos(a)*sinh(v)*sin(u) + sin(a)*cosh(v)*cos(u)\n"
        "y = u*cos(a) + v*sin(a)\n"
        "z = -cos(a)*sinh(v)*cos(u) + sin(a)*cosh(v)*sin(u)",
        params=(0.0,),
        ranges=((0.0, PI / 2.0),),
        domain=(-PI, PI, -1.35, 1.35),
        param_names=("α (Бонне)",),
        description="Изометрический изгиб минимальных поверхностей с сохранением площади.",
        grid=(90, 60),
    ),
    create_formula(
        "param_dini",
        "Поверхность Дини (Псевдосфера)",
        "parametric",
        "x = a*cos(u)*sin(v)\n"
        "y = a*(cos(v) + log(max(tan(v/2), 0.01))) + b*u\n"
        "z = a*sin(u)*sin(v)",
        params=(1.0, 0.22),
        ranges=((0.5, 1.8), (0.05, 0.6)),
        domain=(0.0, 4.0 * PI, 0.06, 2.0),
        param_names=("a (радиус)", "b (шаг винта)"),
        description="Винтовая поверхность постоянной отрицательной кривизны (модель Лобачевского).",
        grid=(120, 48),
    ),
    create_formula(
        "param_breather",
        "Солитон Бризера (sine-Gordon)",
        "parametric",
        "w = sqrt(max(1 - a^2, 0.05))\n"
        "dn = a*((w*cosh(a*u))^2 + (a*sin(w*v))^2)\n"
        "x = -u + 2*(1 - a^2)*cosh(a*u)*sinh(a*u)/dn\n"
        "y = 2*w*cosh(a*u)*(-w*cos(v)*cos(w*v) - sin(v)*sin(w*v))/dn\n"
        "z = 2*w*cosh(a*u)*(-w*sin(v)*cos(w*v) + cos(v)*sin(w*v))/dn",
        params=(0.42,),
        ranges=((0.26, 0.66),),
        domain=(-9.5, 9.5, -18.0, 18.0),
        param_names=("a (частота)",),
        description="Точное решение уравнения sine-Gordon постоянной отрицательной кривизны.",
        grid=(104, 104),
    ),
    create_formula(
        "param_seashell",
        "Логарифмическая раковина (Наутилус)",
        "parametric",
        "eg = exp(a*u)\n"
        "r = eg*(1 + cos(v))\n"
        "x = r*cos(b*u)\n"
        "y = c*eg*sin(v) - d*eg\n"
        "z = r*sin(b*u)",
        params=(0.14, 1.0, 1.0, 0.45),
        ranges=((0.06, 0.24), (0.6, 1.8), (0.5, 1.8), (0.0, 1.4)),
        domain=(-2.0 * PI, 3.0 * PI, 0.0, TAU),
        param_names=("a (рост)", "b (обороты)", "c (виток)", "d (сдвиг)"),
        description="Самоподобная модель раковины моллюска на основе логарифмической спирали.",
        grid=(110, 48),
    ),
    # сферические поверхности
    create_formula(
        "sph_harmonics",
        "Сферические гармоники",
        "spherical",
        "r = 1 + 0.36*sin(a*theta)^2*cos(b*phi) + 0.28*cos(c*theta)*sin(d*phi)",
        params=(4.0, 5.0, 3.0, 2.0),
        ranges=((1.0, 9.0), (1.0, 9.0), (1.0, 8.0), (1.0, 8.0)),
        domain=(0.01, PI - 0.01, 0.0, TAU),
        param_names=("l₁ (полярн.)", "m₁ (азимут.)", "l₂", "m₂"),
        description="Собственные функции оператора Лапласа на сфере.",
    ),
    create_formula(
        "sph_orbital_d",
        "Квантовая орбиталь атома (d / f)",
        "spherical",
        "r = a*(3*cos(theta)^2 - 1) + b*sin(theta)^2*cos(round(c)*phi)",
        params=(0.65, 0.85, 2.0),
        ranges=((0.0, 1.5), (0.0, 1.5), (1.0, 4.0)),
        domain=(0.01, PI - 0.01, 0.0, TAU),
        param_names=("w₁ (d_z²)", "w₂ (d_x²-y²)", "m (лепестки)"),
        description="Угловое распределение вероятности электрона (суперпозиция d-орбиталей).",
    ),
    create_formula(
        "sph_acoustic",
        "Акустическая диаграмма (3D-роза)",
        "spherical",
        "r = 0.25 + abs(cos(a*theta)*sin(b*phi)) + c*cos(theta)^2",
        params=(3.0, 4.0, 0.3),
        ranges=((1.0, 7.0), (1.0, 8.0), (0.0, 1.2)),
        domain=(0.01, PI - 0.01, 0.0, TAU),
        param_names=("n (полярн.)", "k (азимут.)", "c (ось)"),
        description="Трёхмерная диаграмма направленности антенной решётки или излучателя.",
    ),
    create_formula(
        "sph_superellipsoid",
        "Звёздчатый суперэллипсоид",
        "spherical",
        "r = (abs(sin(theta)*cos(phi))^a + abs(sin(theta)*sin(phi))^a + abs(cos(theta))^a)^(-1/b)",
        params=(0.75, 0.75),
        ranges=((0.45, 4.0), (0.45, 4.0)),
        domain=(0.02, PI - 0.02, 0.0, TAU),
        param_names=("p (норма L_p)", "q (сжатие)"),
        description="Единичная сфера в норме L_p: от звезды (p < 1) и октаэдра (p = 1) до куба.",
    ),
    # 3d-кривые и узлы
    create_formula(
        "curve_torus_knot",
        "Торический узел (p, q)",
        "curve",
        "p = round(a)\nq = round(b)\nr = 2.0 + c*cos(q*t)\nx = r*cos(p*t)\ny = c*sin(q*t)\nz = r*sin(p*t)",
        params=(2.0, 3.0, 0.85),
        ranges=((1.0, 7.0), (2.0, 11.0), (0.3, 1.4)),
        domain=(0.0, TAU, 0.0, 1.0),
        param_names=("p (обороты)", "q (витки)", "r (размах)"),
        description="Замкнутая кривая на торе; при (2, 3) образует узел-трилистник.",
        samples=480,
        radius=0.07,
    ),
    create_formula(
        "curve_figure8",
        "Узел «Восьмёрка» (Узел Листинга)",
        "curve",
        "r = 2.0 + a*cos(2*t)\nx = r*cos(3*t)\ny = b*sin(4*t)\nz = r*sin(3*t)",
        params=(1.0, 1.25),
        ranges=((0.3, 1.6), (0.4, 2.4)),
        domain=(0.0, TAU, 0.0, 1.0),
        param_names=("a (размах)", "b (высота)"),
        description="Простой амфихиральный узел с числом пересечений 4.",
        samples=520,
        radius=0.07,
    ),
    create_formula(
        "curve_viviani",
        "Кривая Вивиани (Сфера ∩ Цилиндр)",
        "curve",
        "x = a*(1 + cos(t))\ny = a*sin(t)\nz = 2*a*sin(t/2)*b",
        params=(1.5, 1.0),
        ranges=((0.8, 2.5), (0.4, 1.8)),
        domain=(-TAU, TAU, 0.0, 1.0),
        param_names=("R (радиус)", "b (растяж. Z)"),
        description="Пространственная восьмёрка на сфере — пересечение сферы и цилиндра.",
        samples=420,
        radius=0.065,
    ),
    create_formula(
        "curve_lissajous3d",
        "3D-кривая Лиссажу",
        "curve",
        "x = sin(round(a)*t + d)\ny = sin(round(b)*t)\nz = sin(round(c)*t)",
        params=(3.0, 4.0, 5.0, 0.5),
        ranges=((1.0, 8.0), (1.0, 8.0), (1.0, 8.0), (0.0, PI)),
        domain=(0.0, TAU, 0.0, 1.0),
        param_names=("ω_x", "ω_y", "ω_z", "φ (фаза)"),
        description="Траектория точки в трёх перпендикулярных гармонических колебаниях.",
        samples=560,
        radius=0.055,
    ),
    # странные аттракторы
    create_formula(
        "attr_lorenz",
        "Бабочка Лоренца",
        "attractor",
        "dx = a*(y - x)\ndy = x*(b - z) - y\ndz = x*y - c*z",
        params=(10.0, 28.0, 2.667),
        ranges=((6.0, 16.0), (18.0, 38.0), (1.5, 4.0)),
        param_names=("σ (Прандтль)", "ρ (Рэлей)", "β (геометрия)"),
        description="Система ОДУ Э. Лоренца (1963) — классическая модель хаоса.",
        dt=0.005,
        steps=11000,
        init=(0.1, 0.0, 0.0),
    ),
    create_formula(
        "attr_aizawa",
        "Аттрактор Айзавы",
        "attractor",
        "dx = (z - b)*x - d*y\n"
        "dy = d*x + (z - b)*y\n"
        "dz = c + a*z - z^3/3 - (x^2 + y^2)*(1 + 0.25*z) + 0.1*z*x^3",
        params=(0.95, 0.70, 0.60, 3.5),
        ranges=((0.82, 1.08), (0.55, 0.82), (0.48, 0.72), (2.4, 4.5)),
        param_names=("a", "b", "c", "d (вращение)"),
        description="Тороидальный странный аттрактор с осевой воронкой.",
        dt=0.008,
        steps=12000,
        init=(0.1, 0.0, 0.0),
    ),
    create_formula(
        "attr_rossler",
        "Спираль Рёсслера",
        "attractor",
        "dx = -y - z\ndy = x + a*y\ndz = b + z*(x - c)",
        params=(0.2, 0.2, 5.7),
        ranges=((0.10, 0.28), (0.10, 0.35), (3.2, 7.5)),
        param_names=("a", "b", "c (бифурк.)"),
        description="Минимальная система ОДУ с единственной нелинейностью z·x, порождающая хаос.",
        dt=0.015,
        steps=12000,
        init=(0.1, 0.1, 0.1),
    ),
    create_formula(
        "attr_halvorsen",
        "Коса Хальворсена",
        "attractor",
        "dx = -a*x - 4*y - 4*z - y^2\n"
        "dy = -a*y - 4*z - 4*x - z^2\n"
        "dz = -a*z - 4*x - 4*y - x^2",
        params=(1.4,),
        ranges=((1.25, 1.88),),
        param_names=("a (диссип.)",),
        description="Циклически симметричный странный аттрактор с тремя крыльями вокруг x = y = z.",
        dt=0.004,
        steps=12000,
        init=(-1.48, -1.51, 2.04),
    ),
    # векторные поля
    create_formula(
        "vec_dipole",
        "Поле магнитного диполя",
        "vector_field",
        "r2 = x^2 + y^2 + z^2 + b\nr5 = r2^2.5\nFx = 3*a*x*z/r5\nFy = 3*a*y*z/r5\nFz = a*(3*z^2 - r2)/r5",
        params=(1.2, 0.35),
        ranges=((0.3, 3.0), (0.15, 1.0)),
        domain=(-1.8, 1.8, -1.8, 1.8),
        param_names=("p (момент)", "ε (сглаж.)"),
        description="Силовое поле точечного диполя вдоль оси Z (поле Земли и соленоидов).",
        grid_n=6,
    ),
    create_formula(
        "vec_vortex",
        "Вихревое соленоидальное поле",
        "vector_field",
        "r = sqrt(x^2 + y^2) + 0.25\nFx = -a*y/r + b*x*z\nFy = a*x/r + b*y*z\nFz = c*(1.2 - x^2 - y^2)",
        params=(1.4, 0.25, 0.6),
        ranges=((-2.5, 2.5), (-1.0, 1.0), (-1.5, 1.5)),
        domain=(-1.8, 1.8, -1.8, 1.8),
        param_names=("ω (вихрь)", "b (расход.)", "v_z (подъём)"),
        description="Трёхмерный закрученный поток жидкости или газа (вихревая трубка).",
        grid_n=6,
    ),
    create_formula(
        "vec_saddle_flow",
        "Гиперболический седловой поток",
        "vector_field",
        "Fx = a*x + c*y\nFy = -b*y - c*x\nFz = -0.5*(a - b)*z",
        params=(1.0, 1.0, 0.35),
        ranges=((0.2, 2.0), (0.2, 2.0), (-1.5, 1.5)),
        domain=(-1.8, 1.8, -1.8, 1.8),
        param_names=("λ₁ (ось X)", "λ₂ (ось Y)", "ω (закрутка)"),
        description="Линейная динамическая система вблизи гиперболической особой точки.",
        grid_n=6,
    ),
]


def vary_params(spec, strength=0.28):
    # чуть сдвигаем параметры, чтобы случайная формула каждый раз выглядела по-новому
    if spec.kind == "attractor":
        spread = 0.08 * strength
    else:
        spread = 0.20 * strength

    new_params = list(spec.params)
    for i in range(spec.active_params):
        low, high = spec.ranges[i]
        delta = (high - low) * spread
        val = new_params[i] + random.uniform(-delta, delta)
        if val < low:
            val = low
        if val > high:
            val = high
        new_params[i] = round(val, 3)

    return FormulaSpec(
        id=spec.id,
        name=spec.name,
        kind=spec.kind,
        code=spec.code,
        params=tuple(new_params),
        param_names=spec.param_names,
        active_params=spec.active_params,
        ranges=spec.ranges,
        domain=spec.domain,
        meta=dict(spec.meta),
        description=spec.description,
        is_custom=spec.is_custom,
    )


class FormulaGenerator:
    # выдает случайные формулы без повторов подряд
    def __init__(self, get_formulas=None):
        self.get_formulas = get_formulas
        self.queue = []

    def next_formula(self):
        if self.get_formulas is not None:
            pool = list(self.get_formulas())
        else:
            pool = list(BUILTIN_FORMULAS)

        if not pool:
            pool = list(BUILTIN_FORMULAS)

        if not self.queue:
            self.queue = random.sample(pool, len(pool))

        spec = vary_params(self.queue.pop())
        palette_name, palette = get_random_palette()
        return spec, palette_name, palette
