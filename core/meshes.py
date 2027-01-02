import math
import struct
from dataclasses import dataclass, field

import numpy as np

from core.parser import FormulaError, NP_ENV, SCALAR_ENV, parse_formula

@dataclass
class MeshMetrics:
    surface_area: float = None
    curve_length: float = None
    gauss_k_range: tuple = None
    chaos_max_divergence: float = None
    field_mag_range: tuple = None


@dataclass
class MeshData:
    vertices: object
    indices: object
    metrics: MeshMetrics = field(default_factory=MeshMetrics)
    secondary_vertices: object = None
    secondary_indices: object = None



def normalize_vectors(vectors, eps=1e-6):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(lengths, eps)


# подбираем центр и масштаб, чтобы фигура ровно помещалась в кадр
def find_normalization_transform(points, radius=1.42):
    flat = points.reshape(-1, 3)
    center = np.median(flat, axis=0)
    dists = np.linalg.norm(flat - center, axis=-1)
    scale = float(np.percentile(dists, 98))

    if not math.isfinite(scale) or scale < 1e-6:
        scale = float(np.max(dists))
        if scale < 1e-6:
            scale = 1.0

    return center, scale / radius


def pack_vertices(points, normals, color_t, height_norm, gauss_k_norm, uv):
    stacked = np.concatenate(
        [points, normals, color_t[..., None], height_norm[..., None], gauss_k_norm[..., None], uv],
        axis=-1,
    )
    return np.ascontiguousarray(stacked.reshape(-1, 11), dtype=np.float32)


def evaluate_assignments(code, env, default_target=None):
    with np.errstate(all="ignore"):
        for name, func in parse_formula(code, use_numpy=True, default_target=default_target):
            env[name] = func(env)
    return env


def broadcast_axis(value, target_shape, clip_limit=1e4):
    arr = np.broadcast_to(np.asarray(value, dtype=np.float64), target_shape)
    return np.clip(np.nan_to_num(arr), -clip_limit, clip_limit)


# гауссова кривизна по 1-й и 2-й квадратичным формам
def compute_gaussian_curvature(points, du, dv):
    with np.errstate(all="ignore"):
        if min(points.shape[0], points.shape[1]) >= 3:
            edge_order = 2
        else:
            edge_order = 1

        ru = np.gradient(points, du, axis=0, edge_order=edge_order)
        rv = np.gradient(points, dv, axis=1, edge_order=edge_order)
        ruu = np.gradient(ru, du, axis=0, edge_order=edge_order)
        rvv = np.gradient(rv, dv, axis=1, edge_order=edge_order)
        ruv = np.gradient(ru, dv, axis=1, edge_order=edge_order)

        E = np.sum(ru * ru, axis=-1)
        F = np.sum(ru * rv, axis=-1)
        G = np.sum(rv * rv, axis=-1)
        normal = normalize_vectors(np.cross(ru, rv), 1e-8)

        L = np.sum(ruu * normal, axis=-1)
        M = np.sum(ruv * normal, axis=-1)
        N = np.sum(rvv * normal, axis=-1)

        det_first = E * G - F * F
        valid = det_first > 1e-10
        safe_det = np.where(valid, det_first, 1.0)
        K = np.nan_to_num(np.where(valid, (L * N - M * M) / safe_det, 0.0))

        if np.any(valid):
            scale = max(float(np.percentile(np.abs(K[valid]), 85)), 0.25)
        else:
            scale = 1.0

        return K, np.tanh(K / scale)


# собираем сетку треугольников и считаем метрики поверхности
def finalize_surface(gl_points, math_points, du, dv, color_t=None):
    nu, nv, _ = gl_points.shape
    gl_points = np.nan_to_num(gl_points)
    math_points = np.nan_to_num(math_points)

    K, K_norm = compute_gaussian_curvature(math_points, du, dv)
    center, divisor = find_normalization_transform(gl_points, radius=1.42)
    points = np.clip((gl_points - center) / max(divisor, 1e-6), -3.2, 3.2)
    normals = normalize_vectors(np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1)))

    y_vals = points[..., 1]
    y_min = float(np.min(y_vals))
    y_span = max(float(np.max(y_vals)) - y_min, 1e-6)
    height_norm = (y_vals - y_min) / y_span

    u_grid, v_grid = np.meshgrid(
        np.linspace(0.0, 1.0, nu, dtype=np.float32),
        np.linspace(0.0, 1.0, nv, dtype=np.float32),
        indexing="ij",
    )

    if color_t is None:
        dist_norm = np.clip(np.linalg.norm(points, axis=-1) / 1.5, 0.0, 1.0)
        color_t = 0.46 * dist_norm + 0.36 * height_norm + 0.18 * u_grid

    row_idx = np.arange(nu - 1, dtype=np.uint32)[:, None]
    col_idx = np.arange(nv - 1, dtype=np.uint32)[None, :]
    v00 = row_idx * nv + col_idx
    v10 = (row_idx + 1) * nv + col_idx
    triangles = np.stack([v00, v10, v10 + 1, v00, v10 + 1, v00 + 1], axis=-1).reshape(-1)
    triangles = np.ascontiguousarray(triangles, dtype=np.uint32)

    uv = np.stack([u_grid, v_grid], axis=-1)
    vertices = pack_vertices(points, normals, color_t, height_norm, K_norm, uv)

    # площадь поверхности в исходных координатах
    flat_math = math_points.reshape(-1, 3)
    tris_3 = triangles.reshape(-1, 3)
    edge1 = flat_math[tris_3[:, 1]] - flat_math[tris_3[:, 0]]
    edge2 = flat_math[tris_3[:, 2]] - flat_math[tris_3[:, 0]]
    area = float(np.sum(np.nan_to_num(0.5 * np.linalg.norm(np.cross(edge1, edge2), axis=-1))))

    metrics = MeshMetrics(
        surface_area=area,
        gauss_k_range=(float(np.percentile(K, 5)), float(np.percentile(K, 95))),
    )
    return MeshData(vertices=vertices, indices=triangles, metrics=metrics)


def build_explicit_surface(code, params, domain, grid=(90, 90)):
    nx, ny = grid
    x_min, x_max, y_min, y_max = domain[:4]
    x, y = np.meshgrid(np.linspace(x_min, x_max, nx), np.linspace(y_min, y_max, ny), indexing="ij")

    env = dict(NP_ENV)
    env["x"] = x
    env["y"] = y
    env["u"] = x
    env["v"] = y
    for key, val in zip("abcd", params):
        env[key] = val

    evaluate_assignments(code, env, default_target="z")
    if "z" not in env:
        raise FormulaError("Явная функция должна задавать 'z = ...'")

    z = broadcast_axis(env["z"], x.shape)
    gl_pts = np.stack([x, z, -y], axis=-1)
    math_pts = np.stack([x, y, z], axis=-1)
    du = (x_max - x_min) / max(nx - 1, 1)
    dv = (y_max - y_min) / max(ny - 1, 1)
    return finalize_surface(gl_pts, math_pts, du, dv)


def build_parametric_surface(code, params, domain, grid=(88, 88)):
    nu, nv = grid
    u_min, u_max, v_min, v_max = domain[:4]
    u, v = np.meshgrid(np.linspace(u_min, u_max, nu), np.linspace(v_min, v_max, nv), indexing="ij")

    env = dict(NP_ENV)
    env["u"] = u
    env["v"] = v
    for key, val in zip("abcd", params):
        env[key] = val

    evaluate_assignments(code, env)
    for axis in "xyz":
        if axis not in env:
            raise FormulaError(f"Параметрическая формула должна задавать '{axis} = ...'")

    raw = np.stack([broadcast_axis(env[axis], u.shape) for axis in "xyz"], axis=-1)
    du = (u_max - u_min) / max(nu - 1, 1)
    dv = (v_max - v_min) / max(nv - 1, 1)
    return finalize_surface(raw, raw, du, dv)


def build_spherical_surface(code, params, domain, grid=(88, 88)):
    n_theta, n_phi = grid
    t_min, t_max, p_min, p_max = domain[:4]
    theta, phi = np.meshgrid(
        np.linspace(t_min, t_max, n_theta),
        np.linspace(p_min, p_max, n_phi),
        indexing="ij",
    )

    env = dict(NP_ENV)
    env["theta"] = theta
    env["phi"] = phi
    env["u"] = theta
    env["v"] = phi
    for key, val in zip("abcd", params):
        env[key] = val

    evaluate_assignments(code, env, default_target="r")
    if "r" not in env:
        raise FormulaError("Сферическая формула должна задавать 'r = ...'")

    r = broadcast_axis(env["r"], theta.shape, clip_limit=1e3)
    r_abs = np.abs(r)
    raw = np.stack(
        [
            r_abs * np.sin(theta) * np.cos(phi),
            r_abs * np.cos(theta),
            r_abs * np.sin(theta) * np.sin(phi),
        ],
        axis=-1,
    )

    r_scale = float(np.percentile(r_abs, 98))
    if r_scale == 0:
        r_scale = 1.0
    color_t = np.clip(0.5 + 0.45 * (r / r_scale), 0.0, 1.0)

    du = (t_max - t_min) / max(n_theta - 1, 1)
    dv = (p_max - p_min) / max(n_phi - 1, 1)
    return finalize_surface(raw, raw, du, dv, color_t)


# строим 3d-трубку вдоль кривой без перекручивания
def build_tube_mesh(points, radius, sides, color_t, curvature_norm, progress):
    count = len(points)
    tangents = normalize_vectors(np.gradient(points, axis=0))
    normals = np.zeros_like(points)
    binormals = np.zeros_like(points)

    if abs(tangents[0, 1]) < 0.9:
        first_ref = np.array([0.0, 1.0, 0.0])
    else:
        first_ref = np.array([1.0, 0.0, 0.0])

    curr_normal = normalize_vectors(np.cross(tangents[0], first_ref))
    normals[0] = curr_normal
    binormals[0] = np.cross(tangents[0], curr_normal)

    for i in range(1, count):
        t_vec = tangents[i]
        projected = curr_normal - np.dot(curr_normal, t_vec) * t_vec
        proj_len = float(np.linalg.norm(projected))

        if proj_len >= 1e-6:
            curr_normal = projected / proj_len
        else:
            if abs(t_vec[1]) < 0.9:
                alt_ref = np.array([0.0, 1.0, 0.0])
            else:
                alt_ref = np.array([1.0, 0.0, 0.0])
            curr_normal = normalize_vectors(np.cross(t_vec, alt_ref))

        normals[i] = curr_normal
        binormals[i] = np.cross(t_vec, curr_normal)

    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring_dirs = np.cos(angles)[None, :, None] * normals[:, None, :] + np.sin(angles)[None, :, None] * binormals[:, None, :]
    tube_points = points[:, None, :] + radius * ring_dirs

    y_vals = tube_points[..., 1]
    y_min = float(np.min(y_vals))
    y_span = max(float(np.max(y_vals)) - y_min, 1e-6)
    height_norm = (y_vals - y_min) / y_span

    col_2d = np.repeat(color_t[:, None], sides, axis=1)
    curv_2d = np.repeat(curvature_norm[:, None], sides, axis=1)
    prog_2d = np.repeat(progress[:, None], sides, axis=1)
    v_coords = np.repeat((angles / (2.0 * math.pi))[None, :], count, axis=0)

    vertices = pack_vertices(
        tube_points,
        normalize_vectors(ring_dirs),
        col_2d,
        height_norm,
        curv_2d,
        np.stack([prog_2d, v_coords], axis=-1),
    )

    row_idx = np.arange(count - 1, dtype=np.uint32)[:, None]
    side_idx = np.arange(sides, dtype=np.uint32)[None, :]
    next_side = (side_idx + 1) % sides
    v00 = row_idx * sides + side_idx
    v01 = row_idx * sides + next_side
    v10 = (row_idx + 1) * sides + side_idx
    v11 = (row_idx + 1) * sides + next_side

    triangles = np.stack([v00, v10, v11, v00, v11, v01], axis=-1).reshape(-1)
    return vertices, np.ascontiguousarray(triangles, dtype=np.uint32)


def build_space_curve(code, params, domain, meta):
    samples = int(meta.get("samples", 440))
    radius = float(meta.get("radius", 0.065))
    t_min, t_max = float(domain[0]), float(domain[1])
    t = np.linspace(t_min, t_max, samples)
    dt = (t_max - t_min) / max(samples - 1, 1)

    env = dict(NP_ENV)
    env["t"] = t
    env["u"] = t
    for key, val in zip("abcd", params):
        env[key] = val

    evaluate_assignments(code, env)
    for axis in "xyz":
        if axis not in env:
            raise FormulaError(f"Кривая должна задавать '{axis} = ...'")

    raw = np.stack([broadcast_axis(env[axis], t.shape) for axis in "xyz"], axis=-1)
    d1 = np.gradient(raw, dt, axis=0)
    d2 = np.gradient(d1, dt, axis=0)
    speed = np.maximum(np.linalg.norm(d1, axis=-1), 1e-6)
    curvature = np.linalg.norm(np.cross(d1, d2), axis=-1) / (speed ** 3)
    curvature_norm = np.tanh(curvature / max(float(np.percentile(curvature, 85)), 0.25))

    center, divisor = find_normalization_transform(raw, radius=1.38)
    progress = np.linspace(0.0, 1.0, samples)
    color_t = 0.65 * progress + 0.35 * np.clip(curvature_norm, 0.0, 1.0)

    scaled_pts = (raw - center) / max(divisor, 1e-6)
    vertices, triangles = build_tube_mesh(scaled_pts, radius, 14, color_t, curvature_norm, progress)

    curve_len = float(np.sum(np.linalg.norm(np.diff(raw, axis=0), axis=-1)))
    metrics = MeshMetrics(
        curve_length=curve_len,
        gauss_k_range=(float(np.percentile(curvature, 5)), float(np.percentile(curvature, 95))),
    )
    return MeshData(vertices=vertices, indices=triangles, metrics=metrics)


# метод рунге-кутты 4-го порядка
def integrate_rk4(compiled_eqs, params, start_pos, dt, steps, warmup=300):
    state = dict(SCALAR_ENV)
    for key, val in zip("abcd", params):
        state[key] = val

    def derivative(x, y, z, t_val):
        state["x"] = x
        state["y"] = y
        state["z"] = z
        state["t"] = t_val
        for name, func in compiled_eqs:
            state[name] = func(state)
        return float(state["dx"]), float(state["dy"]), float(state["dz"])

    px, py, pz = float(start_pos[0]), float(start_pos[1]), float(start_pos[2])
    half_dt = dt * 0.5
    sixth_dt = dt / 6.0
    ans = []

    for step in range(steps + warmup):
        t_now = step * dt
        k1 = derivative(px, py, pz, t_now)
        k2 = derivative(px + half_dt * k1[0], py + half_dt * k1[1], pz + half_dt * k1[2], t_now + half_dt)
        k3 = derivative(px + half_dt * k2[0], py + half_dt * k2[1], pz + half_dt * k2[2], t_now + half_dt)
        k4 = derivative(px + dt * k3[0], py + dt * k3[1], pz + dt * k3[2], t_now + dt)

        px += sixth_dt * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        py += sixth_dt * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        pz += sixth_dt * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

        if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(pz)):
            break
        if px * px + py * py + pz * pz > 1e8:
            break
        if step >= warmup:
            ans.append((px, py, pz))

    return np.array(ans, dtype=np.float64)


def build_attractor_tube(points, width):
    speeds = np.linalg.norm(np.gradient(points, axis=0), axis=1)
    speed_scale = float(np.percentile(speeds, 95))
    if speed_scale == 0:
        speed_scale = 1.0
    speed_norm = np.clip(speeds / speed_scale, 0.0, 1.0)
    progress = np.linspace(0.0, 1.0, len(points))
    color_t = np.clip(0.55 * progress + 0.45 * speed_norm, 0.0, 1.0)
    return build_tube_mesh(points, width, 4, color_t, speed_norm * 2.0 - 1.0, progress)


def build_attractor(code, params, meta, dual_trajectory=False, epsilon=1e-4):
    compiled = parse_formula(code, use_numpy=False)
    names = {name for name, _ in compiled}
    if not {"dx", "dy", "dz"}.issubset(names):
        raise FormulaError("Аттрактор должен задавать dx, dy и dz")

    dt = float(meta.get("dt", 0.008))
    steps = int(meta.get("steps", 11000))
    init_raw = meta.get("init", (0.1, 0.0, 0.0))
    init_pos = (float(init_raw[0]), float(init_raw[1]), float(init_raw[2]))

    raw = integrate_rk4(compiled, params, init_pos, dt, steps)
    if len(raw) < 25:
        raise FormulaError("Аттрактор разошёлся — подберите другие параметры")

    center, divisor = find_normalization_transform(raw, radius=1.45)
    stride = max(1, len(raw) // 6500)
    norm_pts = ((raw - center) / max(divisor, 1e-6))[::stride]
    vertices, triangles = build_attractor_tube(norm_pts, width=0.015)

    second_vertices = None
    second_triangles = None
    max_div = None

    # для эффекта бабочки пускаем вторую траекторию со сдвигом epsilon
    if dual_trajectory:
        shifted_start = (init_pos[0] + epsilon, init_pos[1], init_pos[2])
        raw_second = integrate_rk4(compiled, params, shifted_start, dt, steps)
        if len(raw_second) >= 25:
            common_len = min(len(raw), len(raw_second))
            max_div = float(np.max(np.linalg.norm(raw[:common_len] - raw_second[:common_len], axis=-1)))
            norm_pts2 = ((raw_second - center) / max(divisor, 1e-6))[::stride]
            second_vertices, second_triangles = build_attractor_tube(norm_pts2, width=0.013)

    traj_len = float(np.sum(np.linalg.norm(np.diff(raw, axis=0), axis=-1)))
    metrics = MeshMetrics(curve_length=traj_len, chaos_max_divergence=max_div)
    return MeshData(vertices, triangles, metrics, second_vertices, second_triangles)


# заготовка одной 3d-стрелки для векторного поля
def create_arrow_template(sides=6):
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    shaft_r = 0.055
    head_r = 0.145
    z_split = 0.68

    pts = []
    norms = []
    tris = []

    for z_val in (0.0, z_split):
        for c, s in zip(cos_a, sin_a):
            pts.append([shaft_r * c, shaft_r * s, z_val])
            norms.append([c, s, 0.0])

    for i in range(sides):
        next_i = (i + 1) % sides
        tris.extend([i, sides + i, sides + next_i, i, sides + next_i, next_i])

    base_idx = 2 * sides
    tip_idx = 3 * sides
    cap_idx = 3 * sides + 1
    cone_slope = head_r / (1.0 - z_split)

    for c, s in zip(cos_a, sin_a):
        pts.append([head_r * c, head_r * s, z_split])
        n_vec = np.array([c, s, cone_slope])
        norms.append((n_vec / np.linalg.norm(n_vec)).tolist())

    pts.append([0.0, 0.0, 1.0])
    pts.append([0.0, 0.0, z_split])
    norms.append([0.0, 0.0, 1.0])
    norms.append([0.0, 0.0, -1.0])

    for i in range(sides):
        next_i = (i + 1) % sides
        tris.extend([base_idx + i, tip_idx, base_idx + next_i, cap_idx, base_idx + next_i, base_idx + i])

    return np.array(pts, dtype=np.float64), np.array(norms, dtype=np.float64), np.array(tris, dtype=np.uint32)


ARROW_POINTS, ARROW_NORMALS, ARROW_TRIS = create_arrow_template(sides=6)


def build_vector_field(code, params, domain, meta):
    grid_n = int(meta.get("grid_n", 6))
    low, high = float(domain[0]), float(domain[1])
    axis_vals = np.linspace(low, high, grid_n)
    step = (high - low) / max(grid_n - 1, 1)
    gx, gy, gz = np.meshgrid(axis_vals, axis_vals, axis_vals, indexing="ij")

    env = dict(NP_ENV)
    env["x"] = gx
    env["y"] = gy
    env["z"] = gz
    for key, val in zip("abcd", params):
        env[key] = val

    evaluate_assignments(code, env)
    if {"Fx", "Fy", "Fz"}.issubset(env):
        comp_keys = ("Fx", "Fy", "Fz")
    elif {"P", "Q", "R"}.issubset(env):
        comp_keys = ("P", "Q", "R")
    else:
        raise FormulaError("Векторное поле должно задавать 'Fx, Fy, Fz' (или 'P, Q, R')")

    fx = broadcast_axis(env[comp_keys[0]], gx.shape)
    fy = broadcast_axis(env[comp_keys[1]], gx.shape)
    fz = broadcast_axis(env[comp_keys[2]], gx.shape)

    divergence = np.gradient(fx, step, axis=0) + np.gradient(fy, step, axis=1) + np.gradient(fz, step, axis=2)
    magnitude = np.sqrt(fx ** 2 + fy ** 2 + fz ** 2)

    nonzero = magnitude > 1e-6
    if np.any(nonzero):
        median_mag = float(np.percentile(magnitude[nonzero], 65))
    else:
        median_mag = 1.0

    div_scale = max(float(np.percentile(np.abs(divergence), 85)), 0.25)
    div_norm = np.tanh(divergence / div_scale)

    mid = 0.5 * (low + high)
    pos_scale = 1.12 / max(abs(high - low) * 0.5, 1e-6)
    max_arrow_len = (2.24 / max(grid_n - 1, 1)) * 0.80

    origins = np.stack([(gx - mid) * pos_scale, (gz - mid) * pos_scale, -(gy - mid) * pos_scale], axis=-1).reshape(-1, 3)
    vectors = np.stack([fx, fz, -fy], axis=-1).reshape(-1, 3)
    flat_mag = magnitude.reshape(-1)
    flat_div = div_norm.reshape(-1)

    arrow_vcount = len(ARROW_POINTS)
    arrow_uv = np.stack([ARROW_POINTS[:, 2], np.zeros(arrow_vcount)], axis=-1)
    all_vertices = []
    all_triangles = []
    vertex_offset = 0

    for idx in range(len(origins)):
        mag_val = float(flat_mag[idx])
        if mag_val < 1e-5:
            continue

        direction = vectors[idx] / mag_val
        if abs(direction[1]) < 0.9:
            ref = np.array([0.0, 1.0, 0.0])
        else:
            ref = np.array([1.0, 0.0, 0.0])

        basis_x = normalize_vectors(np.cross(ref, direction))
        rotation = np.stack([basis_x, np.cross(direction, basis_x), direction], axis=1)

        length = max_arrow_len * (0.28 + 0.72 * math.tanh(mag_val / max(median_mag, 1e-5)))
        pts = origins[idx] - direction * (length * 0.45) + (ARROW_POINTS @ rotation.T) * length
        norms = normalize_vectors(ARROW_NORMALS @ rotation.T)
        col_val = math.tanh(mag_val / max(median_mag * 1.4, 1e-5))
        height_n = np.clip((pts[:, 1] + 1.4) / 2.8, 0.0, 1.0)

        verts = pack_vertices(
            pts,
            norms,
            np.full(arrow_vcount, col_val),
            height_n,
            np.full(arrow_vcount, float(flat_div[idx])),
            arrow_uv,
        )
        all_vertices.append(verts)
        all_triangles.append(ARROW_TRIS + vertex_offset)
        vertex_offset += arrow_vcount

    if not all_vertices:
        raise FormulaError("Векторное поле равно нулю во всей области")

    metrics = MeshMetrics(
        gauss_k_range=(float(np.percentile(divergence, 5)), float(np.percentile(divergence, 95))),
        field_mag_range=(float(np.min(magnitude)), float(np.max(magnitude))),
    )
    return MeshData(
        np.ascontiguousarray(np.concatenate(all_vertices), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(all_triangles), dtype=np.uint32),
        metrics,
    )


def build_mesh_for_formula(spec, params, preview=False, dual_trajectory=False):
    param_tuple = tuple(float(v) for v in params)
    meta = dict(spec.meta)

    if spec.kind == "explicit":
        grid = (32, 32) if preview else meta.get("grid", (90, 90))
        return build_explicit_surface(spec.code, param_tuple, spec.domain, grid)

    if spec.kind == "parametric":
        grid = (32, 32) if preview else meta.get("grid", (88, 88))
        return build_parametric_surface(spec.code, param_tuple, spec.domain, grid)

    if spec.kind == "spherical":
        grid = (32, 32) if preview else meta.get("grid", (88, 88))
        return build_spherical_surface(spec.code, param_tuple, spec.domain, grid)

    if spec.kind == "curve":
        if preview:
            meta["samples"] = 140
        return build_space_curve(spec.code, param_tuple, spec.domain, meta)

    if spec.kind == "attractor":
        if preview:
            meta["steps"] = 1500
        return build_attractor(spec.code, param_tuple, meta, dual_trajectory=dual_trajectory)

    if spec.kind == "vector_field":
        if preview:
            meta["grid_n"] = 4
        return build_vector_field(spec.code, param_tuple, spec.domain, meta)

    raise FormulaError(f"Неизвестный тип формулы: {spec.kind}")


# записываем треугольники в бинарный stl-файл
def export_mesh_to_stl(path, mesh, name="Formula3D"):
    verts = mesh.vertices[:, :3]
    tris = mesh.indices.reshape(-1, 3)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]

    face_normals = normalize_vectors(np.cross(v1 - v0, v2 - v0))
    header = f"Formula3D STL: {name}".encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")

    with open(path, "wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for normal, p0, p1, p2 in zip(face_normals, v0, v1, v2):
            vals = (
                float(normal[0]), float(normal[1]), float(normal[2]),
                float(p0[0]), float(p0[1]), float(p0[2]),
                float(p1[0]), float(p1[1]), float(p1[2]),
                float(p2[0]), float(p2[1]), float(p2[2]),
            )
            f.write(struct.pack("<12fH", *vals, 0))
