"""переводим формулы в latex и строим 3d-геометрию."""
from __future__ import annotations

import ast
import math
import numpy as np

TEX_FUNCS = {"sin", "cos", "tan", "sinh", "cosh", "tanh", "exp", "log", "min", "max"}


def make_env(use_numpy: bool) -> dict:
    """готовим математические функции на numpy (для сетки) или на math (для ode)."""
    m = np if use_numpy else math
    clip = np.clip if use_numpy else (lambda x, lo, hi: max(lo, min(hi, x)))
    high = np.maximum if use_numpy else max
    low = np.minimum if use_numpy else min
    absolute = np.abs if use_numpy else abs
    limited = lambda fn, limit: lambda x: fn(clip(x, -limit, limit))
    return {
        "sin": m.sin, "cos": m.cos, "tan": m.tan, "tanh": m.tanh,
        "sinh": limited(m.sinh, 20.0), "cosh": limited(m.cosh, 20.0),
        "exp": limited(m.exp, 30.0), "log": lambda x: m.log(high(absolute(x), 1e-7)),
        "sqrt": lambda x: m.sqrt(high(x, 0.0)), "abs": absolute, "min": low, "max": high,
        "round": np.round if use_numpy else round, "clamp": clip,
        "pi": math.pi, "tau": 2.0 * math.pi,
    }


NP_ENV = make_env(use_numpy=True)
SCALAR_ENV = make_env(use_numpy=False)


def parse_lines(code: str) -> list[tuple[str, object]]:
    """компилируем строки 'переменная = выражение' в безопасные выражения."""
    result = []
    for raw in code.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ValueError(f"Ожидается 'переменная = выражение': {line}")
        name, rhs = (part.strip() for part in line.split("=", 1))
        if not name.isidentifier() or name.startswith("_") or "__" in rhs:
            raise ValueError(f"Недопустимая строка: {line}")
        try:
            result.append((name, compile(rhs.replace("^", "**"), "<formula>", "eval")))
        except SyntaxError:
            raise ValueError(f"Ошибка в выражении: {rhs}")
    return result


def to_latex(node: ast.AST, parent: int = 0) -> str:
    """переводим ast выражения в строку latex."""
    if isinstance(node, ast.Constant):
        return f"{node.value:g}"
    if isinstance(node, ast.Name):
        return {"pi": r"\pi", "tau": r"2\pi", "r1": "r_1", "r2": "r_2"}.get(
            node.id, node.id if len(node.id) <= 2 else rf"\mathrm{{{node.id}}}")
    if isinstance(node, ast.UnaryOp):
        text = ("-" if isinstance(node.op, ast.USub) else "+") + to_latex(node.operand, 3)
        return f"({text})" if parent > 3 else text
    if isinstance(node, ast.BinOp):
        prec = {ast.Add: 1, ast.Sub: 1, ast.Mult: 2, ast.Div: 2, ast.Pow: 4}.get(type(node.op), 3)
        if isinstance(node.op, ast.Div):
            return rf"\frac{{{to_latex(node.left)}}}{{{to_latex(node.right)}}}"
        if isinstance(node.op, ast.Pow):
            base = to_latex(node.left, 4)
            if isinstance(node.left, (ast.BinOp, ast.UnaryOp)):
                base = f"({base})"
            return f"{{{base}}}^{{{to_latex(node.right)}}}"
        left = to_latex(node.left, prec)
        right = to_latex(node.right, prec + int(isinstance(node.op, ast.Sub)))
        if isinstance(node.op, ast.Mult):
            dot = isinstance(node.right, ast.Constant) or (
                isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name))
            text = f"{left}{r' \cdot ' if dot else r'\,'}{right}"
        else:
            text = f"{left} {'+' if isinstance(node.op, ast.Add) else '-'} {right}"
        return f"({text})" if prec < parent else text
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn, args = node.func.id, ", ".join(to_latex(arg) for arg in node.args)
        if fn == "sqrt":
            return rf"\sqrt{{{to_latex(node.args[0])}}}"
        if fn == "abs":
            return rf"|{to_latex(node.args[0])}|"
        return (rf"\{fn}" if fn in TEX_FUNCS else rf"\mathrm{{{fn}}}") + f"({args})"
    return ""


def formula_to_latex(code: str, kind: str) -> list[str]:
    """превращаем формулу в latex."""
    try:
        lhs_map = {"dx": r"\dot{x}", "dy": r"\dot{y}", "dz": r"\dot{z}", "r1": "r_1", "r2": "r_2"}
        equations = []
        for raw in code.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or "=" not in line:
                continue
            lhs, rhs = (part.strip() for part in line.split("=", 1))
            left_tex = lhs_map.get(lhs, lhs if len(lhs) <= 2 else rf"\mathrm{{{lhs}}}")
            tree = ast.parse(rhs.replace("^", "**"), mode="eval")
            equations.append(f"{left_tex} = {to_latex(tree.body)}")
        if not equations:
            return [code]
        if len(equations) <= 2 or (kind == "attractor" and sum(map(len, equations)) < 120):
            return [r", \quad ".join(equations)]
        middle = (len(equations) + 1) // 2
        return [r", \quad ".join(equations[:middle]), r", \quad ".join(equations[middle:])]
    except Exception:
        return [code]


def unit(vectors: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), eps)


def normalize_points(points: np.ndarray, radius: float) -> np.ndarray:
    """центрируем облако точек и вписываем его в сферу заданного радиуса."""
    centered = points - np.median(points.reshape(-1, 3), axis=0)
    scale = float(np.percentile(np.linalg.norm(centered, axis=-1), 98)) or 1.0
    return centered / scale * radius


def pack_mesh(points, normals, color_t, triangles):
    """преобразуем в формат вершины для opengl: позиция, нормаль, цвет."""
    vertices = np.concatenate([points, normals, color_t[..., None]], axis=-1).astype(np.float32)
    return np.ascontiguousarray(vertices.reshape(-1, 7)), np.ascontiguousarray(triangles, dtype=np.uint32)


def build_parametric_mesh(code: str, params: tuple, domain: tuple, grid=(88, 88)):
    """строим поверхность по формулам x, y, z от параметров u и v."""
    nu, nv = grid
    u, v = np.meshgrid(np.linspace(domain[0], domain[1], nu),
                       np.linspace(domain[2], domain[3], nv), indexing="ij")
    env = {**NP_ENV, "u": u, "v": v, **dict(zip("abcd", params))}
    with np.errstate(all="ignore"):
        for name, expression in parse_lines(code):
            try:
                env[name] = eval(expression, {"__builtins__": {}}, env)
            except NameError as exc:
                raise ValueError(f"Неизвестный символ: {exc}")
    for axis in "xyz":
        if axis not in env:
            raise ValueError(f"Параметрическая формула должна задавать '{axis} = ...'")
    points = np.stack([np.broadcast_to(np.asarray(env[axis], dtype=np.float64), u.shape)
                       for axis in "xyz"], axis=-1)
    points = normalize_points(np.nan_to_num(points), 1.42)
    normals = unit(np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1)))
    u_fraction = np.linspace(0.0, 1.0, nu, dtype=np.float32)[:, None]
    color_t = (0.50 * np.clip(np.linalg.norm(points, axis=-1) / 1.5, 0, 1)
               + 0.32 * np.clip((points[..., 1] + 1.4) / 2.8, 0, 1) + 0.18 * u_fraction)
    ii = np.arange(nu - 1, dtype=np.uint32)[:, None]
    jj = np.arange(nv - 1, dtype=np.uint32)[None, :]
    v00, v10 = ii * nv + jj, (ii + 1) * nv + jj
    triangles = np.stack([v00, v10, v10 + 1, v00, v10 + 1, v00 + 1], axis=-1).reshape(-1)
    return pack_mesh(points, normals, color_t, triangles)


def build_attractor_ribbon(code: str, params: tuple, meta: dict):
    """решаем систему оду методом рунге-кутты 4 порядка и строим ленту."""
    env = {**SCALAR_ENV, **dict(zip("abcd", params))}
    compiled = parse_lines(code)
    if not {"dx", "dy", "dz"}.issubset({name for name, _ in compiled}):
        raise ValueError("Аттрактор должен задавать dx, dy и dz")
    state = dict(env)

    def derivative(x, y, z):
        state["x"], state["y"], state["z"] = x, y, z
        for name, expression in compiled:
            state[name] = eval(expression, {"__builtins__": {}}, state)
        return float(state["dx"]), float(state["dy"]), float(state["dz"])

    dt = float(meta.get("dt", 0.008))
    steps = int(meta.get("steps", 14000))
    px, py, pz = (float(value) for value in meta.get("init", (0.1, 0.0, 0.0)))
    half, sixth, warmup, points = dt / 2.0, dt / 6.0, 350, []
    for step in range(steps + warmup):
        k1 = derivative(px, py, pz)
        k2 = derivative(px + half * k1[0], py + half * k1[1], pz + half * k1[2])
        k3 = derivative(px + half * k2[0], py + half * k2[1], pz + half * k2[2])
        k4 = derivative(px + dt * k3[0], py + dt * k3[1], pz + dt * k3[2])
        px += sixth * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        py += sixth * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        pz += sixth * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        if not all(math.isfinite(value) for value in (px, py, pz)) or px * px + py * py + pz * pz > 1e8:
            break
        if step >= warmup:
            points.append((px, py, pz))
    if len(points) < 20:
        raise ValueError("Аттрактор разошёлся — подберите другие параметры")

    points = normalize_points(np.array(points, dtype=np.float64), 1.45)
    tangent = np.gradient(points, axis=0)
    speed = np.linalg.norm(tangent, axis=1)
    tangent = unit(tangent)
    side = np.cross(tangent, unit(points, 1e-4))
    bad = np.linalg.norm(side, axis=1) < 1e-3
    if np.any(bad):
        side[bad] = unit(np.cross(tangent[bad], np.array([0.0, 1.0, 0.0])))
    side = unit(side)
    normal = unit(np.cross(side, tangent))
    color_t = 0.55 * np.linspace(0.0, 1.0, len(points))
    color_t += 0.45 * np.clip(speed / (float(np.percentile(speed, 95)) or 1.0), 0.0, 1.0)
    ribbon_points = np.stack([points - side * 0.016, points + side * 0.016], axis=1)
    ribbon_normals = np.stack([normal, normal], axis=1)
    ribbon_colors = np.stack([color_t, color_t], axis=1)
    k = np.arange(len(points) - 1, dtype=np.uint32)
    triangles = np.stack([2 * k, 2 * k + 1, 2 * k + 3, 2 * k, 2 * k + 3, 2 * k + 2], axis=-1).reshape(-1)
    return pack_mesh(ribbon_points, ribbon_normals, ribbon_colors, triangles)
