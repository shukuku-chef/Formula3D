import ast
import math
import operator
import re

import numpy as np

LATEX_DIRECT_FUNCS = {
    "sin", "cos", "tan", "cot", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "exp", "ln", "log", "min", "max",
}

LATEX_FUNC_ALIASES = {
    "tg": r"\tan",
    "ctg": r"\cot",
    "asin": r"\arcsin",
    "acos": r"\arccos",
    "atan": r"\arctan",
    "sh": r"\sinh",
    "ch": r"\cosh",
    "th": r"\tanh",
}

GREEK_SYMBOLS = {
    "pi": r"\pi",
    "tau": r"2\pi",
    "theta": r"\theta",
    "phi": r"\varphi",
    "rho": r"\rho",
    "sigma": r"\sigma",
    "alpha": r"\alpha",
    "beta": r"\beta",
    "omega": r"\omega",
    "r1": "r_1",
    "r2": "r_2",
    "r5": "r_5",
}

IMPLICIT_NUMBER_MULT = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)(?!(?:[eE][+-]?\d+))([A-Za-z(])")
IMPLICIT_PAREN_MULT = re.compile(r"\)([A-Za-z0-9_(])")


class FormulaError(ValueError):
    pass



# безопасное возведение в степень, чтобы не падать на отрицательных числах
def safe_power(base, exponent, use_numpy):
    if use_numpy:
        with np.errstate(all="ignore"):
            if np.isscalar(exponent) and float(exponent).is_integer():
                return np.power(base, int(exponent))
            positive = np.power(np.maximum(base, 0.0), exponent)
            negative = -np.power(np.abs(base), exponent)
            return np.where(base >= 0, positive, negative)

    try:
        if float(exponent).is_integer():
            return float(base) ** int(exponent)
        if base < 0:
            return -(abs(base) ** exponent)
        return float(base) ** float(exponent)
    except (OverflowError, ZeroDivisionError, ValueError):
        return 0.0


# защита от деления на ноль
def safe_divide(numerator, denominator, use_numpy):
    if use_numpy:
        with np.errstate(all="ignore"):
            tiny = np.where(denominator >= 0, 1e-9, -1e-9)
            safe_den = np.where(np.abs(denominator) < 1e-9, tiny, denominator)
            return numerator / safe_den

    if abs(denominator) < 1e-12:
        return 0.0
    return numerator / denominator


# собираем словарь разрешенных функций для numpy или обычного math
def create_math_env(use_numpy):
    if use_numpy:
        lib = np
        clip = np.clip
        maximum = np.maximum
        minimum = np.minimum
        absolute = np.abs
        round_fn = np.round
        atan_fn = np.arctan
        atan2_fn = np.arctan2
    else:
        lib = math
        maximum = max
        minimum = min
        absolute = abs
        round_fn = round
        atan_fn = math.atan
        atan2_fn = math.atan2

        def clip(x, lo, hi):
            if x < lo:
                return lo
            if x > hi:
                return hi
            return x

    def tan_safe(x):
        return clip(lib.tan(x), -40.0, 40.0)

    def cot_safe(x):
        return clip(safe_divide(lib.cos(x), lib.sin(x), use_numpy), -40.0, 40.0)

    def sinh_safe(x):
        return lib.sinh(clip(x, -20.0, 20.0))

    def cosh_safe(x):
        return lib.cosh(clip(x, -20.0, 20.0))

    def exp_safe(x):
        return lib.exp(clip(x, -30.0, 30.0))

    def ln_safe(x):
        return lib.log(maximum(absolute(x), 1e-7))

    def sqrt_safe(x):
        return lib.sqrt(maximum(x, 0.0))

    def asin_safe(x):
        val = clip(x, -1.0, 1.0)
        if use_numpy:
            return np.arcsin(val)
        return math.asin(val)

    def acos_safe(x):
        val = clip(x, -1.0, 1.0)
        if use_numpy:
            return np.arccos(val)
        return math.acos(val)

    def cbrt_fn(x):
        if use_numpy:
            return np.cbrt(x)
        return math.copysign(abs(x) ** (1.0 / 3.0), x)

    def sign_fn(x):
        if use_numpy:
            return np.sign(x)
        if x < 0:
            return -1.0
        if x > 0:
            return 1.0
        return 0.0

    return {
        "sin": lib.sin,
        "cos": lib.cos,
        "tan": tan_safe,
        "tg": tan_safe,
        "cot": cot_safe,
        "ctg": cot_safe,
        "asin": asin_safe,
        "acos": acos_safe,
        "atan": atan_fn,
        "atan2": atan2_fn,
        "sinh": sinh_safe,
        "sh": sinh_safe,
        "cosh": cosh_safe,
        "ch": cosh_safe,
        "tanh": lib.tanh,
        "th": lib.tanh,
        "exp": exp_safe,
        "log": ln_safe,
        "ln": ln_safe,
        "sqrt": sqrt_safe,
        "cbrt": cbrt_fn,
        "abs": absolute,
        "sign": sign_fn,
        "floor": lib.floor,
        "round": round_fn,
        "min": minimum,
        "max": maximum,
        "clamp": clip,
        "hypot": lib.hypot,
        "pi": math.pi,
        "tau": 2.0 * math.pi,
        "e": math.e,
    }


NP_ENV = create_math_env(use_numpy=True)
SCALAR_ENV = create_math_env(use_numpy=False)
ALLOWED_FUNCTIONS = set()
for fn_name, fn_obj in SCALAR_ENV.items():
    if callable(fn_obj):
        ALLOWED_FUNCTIONS.add(fn_name)


def make_binary_ops(use_numpy):
    def div_op(a, b):
        return safe_divide(a, b, use_numpy)

    def pow_op(a, b):
        return safe_power(a, b, use_numpy)

    return {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: div_op,
        ast.Pow: pow_op,
    }


BINARY_OPS_NP = make_binary_ops(use_numpy=True)
BINARY_OPS_SCALAR = make_binary_ops(use_numpy=False)
UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


# компиляция ast без eval
def compile_ast_node(node, use_numpy):
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise FormulaError(f"Недопустимая константа: {node.value!r}")
        value = float(node.value)

        def eval_const(env):
            return value

        return eval_const

    if isinstance(node, ast.Name):
        if node.id.startswith("_"):
            raise FormulaError(f"Недопустимое имя переменной: {node.id}")
        var_name = node.id

        def eval_name(env):
            if var_name in env:
                return env[var_name]

            # поддержка записи вроде xy или xyz без знака умножения
            valid_letters = set(var_name).issubset({"x", "y", "z", "u", "v"})
            if 2 <= len(var_name) <= 3 and len(set(var_name)) == len(var_name) and valid_letters:
                if all(ch in env for ch in var_name):
                    res = env[var_name[0]]
                    for ch in var_name[1:]:
                        res = res * env[ch]
                    return res

            raise FormulaError(f"Неизвестный символ: '{var_name}'")

        return eval_name

    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPS:
        op_func = UNARY_OPS[type(node.op)]
        operand = compile_ast_node(node.operand, use_numpy)

        def eval_unary(env):
            return op_func(operand(env))

        return eval_unary

    if isinstance(node, ast.BinOp):
        if use_numpy:
            ops = BINARY_OPS_NP
        else:
            ops = BINARY_OPS_SCALAR
        op_func = ops.get(type(node.op))
        if op_func is None:
            raise FormulaError("Неподдерживаемая операция")

        left_fn = compile_ast_node(node.left, use_numpy)
        right_fn = compile_ast_node(node.right, use_numpy)

        def eval_bin(env):
            return op_func(left_fn(env), right_fn(env))

        return eval_bin

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS or node.keywords:
            raise FormulaError("Недопустимый вызов функции")

        func_name = node.func.id
        arg_fns = []
        for arg in node.args:
            arg_fns.append(compile_ast_node(arg, use_numpy))

        def eval_call(env):
            vals = [fn(env) for fn in arg_fns]
            return env[func_name](*vals)

        return eval_call

    raise FormulaError(f"Запрещённая конструкция: {type(node).__name__}")


# приводим математическую запись (символы, степени, 2sin(x)) к виду python
def normalize_expression(text):
    res = text.replace("−", "-").replace("–", "-")
    res = res.replace("·", "*").replace("×", "*")
    res = res.replace("²", "^2").replace("³", "^3")

    for symbol, name in (("π", "pi"), ("θ", "theta"), ("φ", "phi")):
        res = re.sub(rf"(?<=[A-Za-z0-9_)]){symbol}", f"*{name}", res)
        res = re.sub(rf"{symbol}(?=[A-Za-z0-9_(])", f"{name}*", res)
        res = res.replace(symbol, name)

    res = res.replace("^", "**")
    res = IMPLICIT_NUMBER_MULT.sub(r"\1*\2", res)
    res = IMPLICIT_PAREN_MULT.sub(r")*\1", res)
    return res


# разбиваем текст на пары переменная = выражение
def split_assignments(code, default_target=None):
    lines = []
    for raw in code.splitlines():
        clean = raw.split("#", 1)[0].strip()
        if clean:
            lines.append(clean)

    if not lines:
        raise FormulaError("Формула не содержит уравнений")

    ans = []
    for line in lines:
        if "=" not in line:
            if default_target and len(lines) == 1:
                ans.append((default_target, line))
                continue
            raise FormulaError(f"Ожидается 'переменная = выражение': {line}")

        left, right = line.split("=", 1)
        ans.append((left.strip(), right.strip()))

    return ans


def parse_formula(code, use_numpy=True, default_target=None):
    ans = []
    for name, expr_text in split_assignments(code, default_target):
        if not name.isidentifier() or name.startswith("_") or name in ALLOWED_FUNCTIONS:
            raise FormulaError(f"Недопустимое имя переменной: {name}")
        if not expr_text:
            raise FormulaError(f"Пустое выражение для '{name}'")

        try:
            tree = ast.parse(normalize_expression(expr_text), mode="eval")
        except SyntaxError as exc:
            raise FormulaError(f"Синтаксическая ошибка в '{expr_text}': {exc.msg}") from exc

        ans.append((name, compile_ast_node(tree.body, use_numpy)))

    return ans


def find_used_params(code, default_target=None):
    used = set()
    assigned = set()

    try:
        pairs = split_assignments(code, default_target)
    except FormulaError:
        return used

    for target, expr_text in pairs:
        try:
            tree = ast.parse(normalize_expression(expr_text), mode="eval")
        except SyntaxError:
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id in "abcd" and node.id not in assigned:
                used.add(node.id)
        assigned.add(target)

    return used


# переводим ast-дерево в строку latex
def ast_to_latex(node, parent_priority=0):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return f"{node.value:g}"

    if isinstance(node, ast.Name):
        if node.id in GREEK_SYMBOLS:
            return GREEK_SYMBOLS[node.id]
        if len(node.id) <= 2:
            return node.id
        return rf"\mathrm{{{node.id}}}"

    if isinstance(node, ast.UnaryOp):
        if isinstance(node.op, ast.USub):
            sign = "-"
        else:
            sign = "+"
        text = sign + ast_to_latex(node.operand, 3)
        if parent_priority > 3:
            return f"({text})"
        return text

    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Div):
            return rf"\frac{{{ast_to_latex(node.left)}}}{{{ast_to_latex(node.right)}}}"

        if isinstance(node.op, ast.Pow):
            base = ast_to_latex(node.left, 4)
            if isinstance(node.left, (ast.BinOp, ast.UnaryOp)):
                base = f"({base})"
            return f"{{{base}}}^{{{ast_to_latex(node.right)}}}"

        priorities = {ast.Add: 1, ast.Sub: 1, ast.Mult: 2}
        priority = priorities.get(type(node.op), 3)
        left_tex = ast_to_latex(node.left, priority)

        right_prio = priority
        if isinstance(node.op, ast.Sub):
            right_prio += 1
        right_tex = ast_to_latex(node.right, right_prio)

        if isinstance(node.op, ast.Mult):
            both_names = isinstance(node.left, ast.Name) and isinstance(node.right, ast.Name)
            if isinstance(node.right, ast.Constant) or both_names:
                text = f"{left_tex} \\cdot {right_tex}"
            else:
                text = f"{left_tex}\\,{right_tex}"
        else:
            if isinstance(node.op, ast.Add):
                sign = "+"
            else:
                sign = "-"
            text = f"{left_tex} {sign} {right_tex}"

        if priority < parent_priority:
            return f"({text})"
        return text

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func_name = node.func.id
        args_tex = ", ".join(ast_to_latex(arg) for arg in node.args)

        if func_name == "sqrt" and node.args:
            return rf"\sqrt{{{ast_to_latex(node.args[0])}}}"
        if func_name == "cbrt" and node.args:
            return rf"\sqrt[3]{{{ast_to_latex(node.args[0])}}}"
        if func_name == "abs" and node.args:
            return rf"|{ast_to_latex(node.args[0])}|"
        if func_name in LATEX_FUNC_ALIASES:
            return f"{LATEX_FUNC_ALIASES[func_name]}({args_tex})"
        if func_name in LATEX_DIRECT_FUNCS:
            return rf"\{func_name}({args_tex})"
        return rf"\mathrm{{{func_name}}}({args_tex})"

    return ""


def formula_to_latex(code, kind):
    lhs_special = {
        "dx": r"\dot{x}",
        "dy": r"\dot{y}",
        "dz": r"\dot{z}",
        "Fx": "F_x",
        "Fy": "F_y",
        "Fz": "F_z",
    }

    default_target = None
    if kind == "explicit":
        default_target = "z"
    elif kind == "spherical":
        default_target = "r"

    try:
        equations = []
        for target, expr_text in split_assignments(code, default_target):
            if kind == "explicit" and target == "z":
                left_tex = "z(x, y)"
            elif kind == "spherical" and target == "r":
                left_tex = r"r(\theta, \varphi)"
            elif target in lhs_special:
                left_tex = lhs_special[target]
            elif target in GREEK_SYMBOLS:
                left_tex = GREEK_SYMBOLS[target]
            elif len(target) <= 2:
                left_tex = target
            else:
                left_tex = rf"\mathrm{{{target}}}"

            tree = ast.parse(normalize_expression(expr_text), mode="eval")
            equations.append(f"{left_tex} = {ast_to_latex(tree.body)}")

        total_len = sum(len(eq) for eq in equations)
        if len(equations) <= 2 or (kind in ("attractor", "vector_field") and total_len < 130):
            return [r", \quad ".join(equations)]

        mid = (len(equations) + 1) // 2
        return [r", \quad ".join(equations[:mid]), r", \quad ".join(equations[mid:])]
    except Exception:
        return [code]
