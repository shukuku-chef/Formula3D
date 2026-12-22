"""храним каталог 3d-формул и цветовых палитр."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
import random

PI = math.pi
TAU = 2.0 * math.pi
DEFAULT_RANGE = (0.5, 2.0)
Palette = tuple

# задаём цвет формулой color(t) = a + b * cos(2*pi*(c*t + d))
PALETTES = {
    "Неоновая аврора":    ((0.50, 0.50, 0.50), (0.50, 0.50, 0.50), (1.0, 1.0, 1.0), (0.00, 0.33, 0.67)),
    "Кибер-маджента":     ((0.55, 0.35, 0.55), (0.45, 0.45, 0.45), (1.0, 1.0, 0.8), (0.80, 0.20, 0.55)),
    "Солнечная плазма":   ((0.55, 0.45, 0.35), (0.45, 0.45, 0.45), (1.0, 0.9, 0.7), (0.00, 0.15, 0.35)),
    "Биолюминесценция":   ((0.32, 0.55, 0.52), (0.48, 0.45, 0.48), (1.0, 1.2, 1.1), (0.35, 0.10, 0.60)),
    "Радужный опал":      ((0.58, 0.55, 0.62), (0.42, 0.42, 0.40), (1.2, 1.1, 1.0), (0.10, 0.35, 0.65)),
    "Изумруд и золото":   ((0.45, 0.55, 0.38), (0.45, 0.42, 0.40), (1.0, 1.0, 0.9), (0.20, 0.45, 0.75)),
    "Ультрафиолет":       ((0.48, 0.38, 0.65), (0.48, 0.42, 0.38), (1.0, 0.85, 1.0), (0.65, 0.25, 0.10)),
    "Расплавленная медь": ((0.55, 0.40, 0.32), (0.45, 0.38, 0.32), (1.0, 1.0, 0.8), (0.05, 0.20, 0.40)),
}


def random_palette():
    name = random.choice(list(PALETTES))
    return name, PALETTES[name]


@dataclass(frozen=True)
class FormulaSpec:
    """описываем формулу: параметрическая поверхность или аттрактор."""

    name: str
    kind: str  # указываем вид формулы: "parametric" или "attractor"
    code: str
    params: tuple = (1.0, 1.0, 1.0, 1.0)
    ranges: tuple = (DEFAULT_RANGE,) * 4
    domain: tuple = (0.0, TAU, 0.0, PI)
    meta: dict = field(default_factory=dict)


def make_spec(name, kind, code, params=(), ranges=(), domain=(0.0, TAU, 0.0, PI), **meta):
    """дополняем параметры и диапазоны до четырёх значений."""
    params = tuple(params) + (1.0,) * (4 - len(params))
    ranges = tuple(ranges) + (DEFAULT_RANGE,) * (4 - len(ranges))
    return FormulaSpec(name, kind, code, params, ranges, domain, meta)


FORMULAS = [
    # описываем готовые параметрические поверхности: (u, v) -> (x, y, z)
    make_spec("Солитон Бризера", "parametric",
        "w = sqrt(max(1 - a^2, 0.05))\ndn = a*((w*cosh(a*u))^2 + (a*sin(w*v))^2)\n"
        "x = -u + 2*(1 - a^2)*cosh(a*u)*sinh(a*u)/dn\n"
        "y = 2*w*cosh(a*u)*(-w*cos(v)*cos(w*v) - sin(v)*sin(w*v))/dn\n"
        "z = 2*w*cosh(a*u)*(-w*sin(v)*cos(w*v) + cos(v)*sin(w*v))/dn",
        (0.42,), ((0.26, 0.66),), domain=(-9.5, 9.5, -18.0, 18.0), grid=(100, 100)),
    make_spec("Сферические гармоники", "parametric",
        "r = 1 + 0.35*sin(a*v)^2*cos(b*u) + 0.28*cos(c*v)*sin(d*u)\n"
        "x = r*sin(v)*cos(u)\ny = r*cos(v)\nz = r*sin(v)*sin(u)",
        (4.0, 5.0, 3.0, 2.0), ((1, 9), (1, 9), (1, 8), (1, 8)), domain=(0, TAU, 0.01, PI - 0.01)),
    make_spec("Бутылка Клейна", "parametric",
        "r = a + cos(u/2)*sin(v) - sin(u/2)*sin(2*v)\n"
        "x = r*cos(u)\ny = sin(u/2)*sin(v) + cos(u/2)*sin(2*v)\nz = r*sin(u)",
        (2.4,), ((1.6, 3.6),), domain=(0, TAU, 0, TAU)),
    make_spec("Торический узел (p, q)", "parametric",
        "p = round(a)\nq = round(b)\nr = 2 + 0.85*cos(q*u)\n"
        "x = (r + c*cos(v))*cos(p*u)\ny = 0.85*sin(q*u) + c*sin(v)\nz = (r + c*cos(v))*sin(p*u)",
        (2.0, 3.0, 0.28), ((2, 5), (3, 9), (0.14, 0.45)), domain=(0, TAU, 0, TAU), grid=(150, 32)),
    # описываем готовые странные аттракторы: dx/dt, dy/dt, dz/dt
    make_spec("Аттрактор Айзавы", "attractor",
        "dx = (z - b)*x - d*y\ndy = d*x + (z - b)*y\n"
        "dz = c + a*z - z^3/3 - (x^2 + y^2)*(1 + 0.25*z) + 0.1*z*x^3",
        (0.95, 0.70, 0.60, 3.5), ((0.85, 1.05), (0.55, 0.8), (0.48, 0.72), (2.5, 4.5)), dt=0.008, steps=15000),
    make_spec("Бабочка Лоренца", "attractor",
        "dx = a*(y - x)\ndy = x*(b - z) - y\ndz = x*y - c*z",
        (10.0, 28.0, 2.667), ((7, 14), (22, 35), (1.8, 3.6)), dt=0.005, steps=13000),
    make_spec("Коса Хальворсена", "attractor",
        "dx = -a*x - 4*y - 4*z - y^2\ndy = -a*y - 4*z - 4*x - z^2\ndz = -a*z - 4*x - 4*y - x^2",
        (1.4,), ((1.25, 1.85),), dt=0.004, steps=14000, init=(-1.48, -1.51, 2.04)),
    make_spec("Спираль Рёсслера", "attractor",
        "dx = -y - z\ndy = x + a*y\ndz = b + z*(x - c)",
        (0.2, 0.2, 5.7), ((0.12, 0.28), (0.1, 0.35), (4.5, 7.5)), dt=0.015, steps=14000, init=(0.1, 0.1, 0.1)),
]


def perturb_params(spec: FormulaSpec, strength: float = 0.35) -> FormulaSpec:
    """слегка меняем параметры, чтобы каждая генерация выглядела новой."""
    spread = (0.22 if spec.kind == "parametric" else 0.10) * strength
    values = [round(max(lo, min(hi, value + random.uniform(-(hi - lo) * spread, (hi - lo) * spread))), 3)
              for value, (lo, hi) in zip(spec.params, spec.ranges)]
    return replace(spec, params=tuple(values))


class FormulaGenerator:
    """выдаём формулы в случайном порядке без повторов."""

    def __init__(self):
        self.queue = []

    def next_formula(self):
        if not self.queue:
            self.queue = random.sample(FORMULAS, len(FORMULAS))
        spec = perturb_params(self.queue.pop())
        palette_name = random.choice(list(PALETTES))
        return spec, palette_name, PALETTES[palette_name]
