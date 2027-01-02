import math
import numpy as np
from PyQt6.QtCore import QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QMatrix4x4, QSurfaceFormat, QVector3D
from PyQt6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLVersionFunctionsFactory,
    QOpenGLVersionProfile,
    QOpenGLVertexArrayObject,
)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from core.formulas import PALETTES
from core.meshes import build_mesh_for_formula

COLOR_MODES = [
    (0, "Палитра"),
    (1, "Гауссова кривизна K / Дивергенция"),
    (2, "Топография (изолинии)"),
]

RENDER_MODES = [
    (0, "Сплошная поверхность"),
    (1, "Поверхность + Сетка"),
    (2, "Каркас (Wireframe)"),
]

SLICE_AXES = [
    (0, "Выкл"),
    (1, "Ось X"),
    (2, "Ось Y (высота)"),
    (3, "Ось Z"),
]

CAMERA_PRESETS = {
    "iso": (0.65, 0.36),
    "top": (0.0, 1.48),
    "front": (0.0, 0.02),
    "side": (math.pi * 0.5, 0.02),
}

MESH_VERTEX_SHADER = """#version 410 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in vec3 aMeta;
layout(location = 3) in vec2 aUV;

uniform mat4 uView, uProj;

out vec3 vPos;
out vec3 vNorm;
out vec3 vMeta;
out vec2 vUV;

void main() {
    vPos = aPos;
    vNorm = aNorm;
    vMeta = aMeta;
    vUV = aUV;
    gl_Position = uProj * uView * vec4(aPos, 1.0);
}
"""

MESH_FRAGMENT_SHADER = """#version 410 core
in vec3 vPos;
in vec3 vNorm;
in vec3 vMeta;
in vec2 vUV;

out vec4 fragColor;

uniform vec3 uCamPos, uPalA, uPalB, uPalC, uPalD;
uniform float uGlowMix, uSlicePos, uSecondary;
uniform int uColorMode, uRenderMode, uSliceAxis;

vec3 palette(float t) {
    return clamp(uPalA + uPalB * cos(6.2831853 * (uPalC * t + uPalD)), 0.0, 1.0);
}

vec3 topoColor(float h) {
    vec3 c0 = vec3(0.08, 0.18, 0.42);
    vec3 c1 = vec3(0.12, 0.58, 0.56);
    vec3 c2 = vec3(0.86, 0.78, 0.30);
    vec3 c3 = vec3(0.92, 0.34, 0.20);
    if (h < 0.33) return mix(c0, c1, h / 0.33);
    if (h < 0.66) return mix(c1, c2, (h - 0.33) / 0.33);
    return mix(c2, c3, (h - 0.66) / 0.34);
}

void main() {
    float sliceEdge = 0.0;
    if (uSliceAxis > 0) {
        float coord = (uSliceAxis == 1) ? vPos.x : ((uSliceAxis == 2) ? vPos.y : vPos.z);
        if (coord > uSlicePos) {
            discard;
        }
        sliceEdge = 1.0 - smoothstep(0.0, 0.036, abs(coord - uSlicePos));
    }

    vec3 normal = normalize(gl_FrontFacing ? vNorm : -vNorm);
    vec3 viewDir = normalize(uCamPos - vPos);
    vec3 light1 = normalize(vec3(2.6, 3.4, 2.8));
    vec3 light2 = normalize(vec3(-2.8, -1.6, -2.0));

    float diff1 = max(dot(normal, light1), 0.0);
    float diff2 = max(dot(normal, light2), 0.0);
    float spec = pow(max(dot(normal, normalize(light1 + viewDir)), 0.0), 42.0);
    float fresnel = pow(1.0 - max(dot(normal, viewDir), 0.0), 2.8);

    vec3 baseColor;
    if (uSecondary > 0.5) {
        baseColor = mix(vec3(1.0, 0.58, 0.12), vec3(1.0, 0.18, 0.32), vUV.x);
    } else if (uColorMode == 1) {
        float amount = clamp(abs(vMeta.z), 0.0, 1.0);
        vec3 neutral = vec3(0.90, 0.92, 0.94);
        baseColor = vMeta.z < 0.0
            ? mix(neutral, vec3(0.95, 0.24, 0.18), amount)
            : mix(neutral, vec3(0.14, 0.50, 0.96), amount);
    } else if (uColorMode == 2) {
        float h = clamp(vMeta.y, 0.0, 1.0);
        float bands = h * 14.0;
        float distLine = abs(fract(bands - 0.5) - 0.5) / max(fwidth(bands), 0.0005);
        float contour = 1.0 - smoothstep(0.75, 1.65, distLine);
        baseColor = mix(topoColor(h), vec3(0.05, 0.06, 0.08), contour * 0.78);
    } else {
        baseColor = palette(vMeta.x + 0.18 * fresnel);
    }

    if (uRenderMode == 1) {
        vec2 g = vUV * 22.0;
        vec2 grid = abs(fract(g - 0.5) - 0.5) / max(fwidth(g), vec2(0.0005));
        float gridLine = 1.0 - min(min(grid.x, grid.y), 1.0);
        baseColor = mix(baseColor, vec3(0.06, 0.07, 0.09), gridLine * 0.55);
    }

    vec3 col = baseColor * (0.24 + 0.78 * diff1 + 0.28 * diff2) + vec3(0.95, 0.97, 1.0) * spec * 0.55;
    if (uColorMode == 0 && uSecondary < 0.5) {
        col += palette(vMeta.x + 0.38) * fresnel * (0.55 + 0.65 * uGlowMix);
    } else {
        float fresWeight = (uSecondary > 0.5) ? (0.50 + 0.55 * uGlowMix) : 0.24;
        col += baseColor * fresnel * fresWeight;
    }
    col = mix(col, baseColor * (1.12 + 0.35 * diff1) + vec3(0.35) * spec, uGlowMix * 0.55);

    if (sliceEdge > 0.01) {
        col = mix(col, vec3(0.35, 1.35, 1.45), sliceEdge * 0.9);
    }

    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""

LINE_VERTEX_SHADER = """#version 410 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
uniform mat4 uView, uProj;
out vec4 vCol;
void main() {
    vCol = aCol;
    gl_Position = uProj * uView * vec4(aPos, 1.0);
}
"""

LINE_FRAGMENT_SHADER = """#version 410 core
in vec4 vCol;
out vec4 fragColor;
void main() {
    fragColor = vCol;
}
"""


# сетка пола и три оси координат x, y, z
def build_axes_vertices():
    lines = []
    floor_y = -1.45
    extent = 1.8
    grid_color = (0.28, 0.31, 0.36, 0.45)

    for step in range(-6, 7):
        pos = step * extent / 6.0
        lines.append((-extent, floor_y, pos, *grid_color))
        lines.append((extent, floor_y, pos, *grid_color))
        lines.append((pos, floor_y, -extent, *grid_color))
        lines.append((pos, floor_y, extent, *grid_color))

    axis_len = 1.85
    lines.append((-axis_len, 0, 0, 0.92, 0.30, 0.30, 0.85))
    lines.append((axis_len, 0, 0, 0.92, 0.30, 0.30, 0.85))
    lines.append((0, -axis_len, 0, 0.28, 0.85, 0.45, 0.85))
    lines.append((0, axis_len, 0, 0.28, 0.85, 0.45, 0.85))
    lines.append((0, 0, -axis_len, 0.30, 0.58, 0.96, 0.85))
    lines.append((0, 0, axis_len, 0.30, 0.58, 0.96, 0.85))

    return np.array(lines, dtype=np.float32)


# рамка плоскости среза для 3d-сечения
def build_slice_frame_vertices(axis, pos):
    if axis <= 0:
        return np.zeros((0, 7), dtype=np.float32)

    size = 1.62
    color = (0.25, 0.92, 0.98, 0.85)

    if axis == 1:
        corners = [(pos, -size, -size), (pos, size, -size), (pos, size, size), (pos, -size, size)]
    elif axis == 2:
        corners = [(-size, pos, -size), (size, pos, -size), (size, pos, size), (-size, pos, size)]
    else:
        corners = [(-size, -size, pos), (size, -size, pos), (size, size, pos), (-size, size, pos)]

    ans = []
    for i in range(4):
        p0 = corners[i]
        p1 = corners[(i + 1) % 4]
        ans.append([*p0, *color])
        ans.append([*p1, *color])

    return np.array(ans, dtype=np.float32)


class FormulaGLWidget(QOpenGLWidget):
    errorOccurred = pyqtSignal(str)
    metricsUpdated = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.gl = None
        self.spec = None
        self.palette = next(iter(PALETTES.values()))
        self.params = [1.0, 1.0, 1.0, 1.0]
        self.dual_trajectory = False

        self.color_mode = 0
        self.render_mode = 0
        self.slice_axis = 0
        self.slice_pos = 0.0
        self.show_axes = True
        self.auto_rotate = True

        self.yaw = 0.65
        self.pitch = 0.36
        self.distance = 4.40
        self.target = np.zeros(3, dtype=np.float32)
        self.drag_pos = None
        self.drag_button = None

        self.mesh_program = None
        self.line_program = None
        self.vaos = {}
        self.buffers = {}
        self.counts = {"mesh": 0, "secondary": 0, "axes": 0, "slice": 0}
        self.pending_mesh = None
        self.last_mesh = None

        # таймер плавного вращения сцены
        self.rotate_timer = QTimer(self)
        self.rotate_timer.setInterval(16)
        self.rotate_timer.timeout.connect(self.on_rotate_tick)
        self.rotate_timer.start()

        # небольшая задержка перед пересборкой меша при движении слайдера
        self.rebuild_timer = QTimer(self)
        self.rebuild_timer.setSingleShot(True)
        self.rebuild_timer.setInterval(90)
        self.rebuild_timer.timeout.connect(self.rebuild_mesh)

        self.setMinimumSize(480, 420)

    def current_mesh(self):
        return self.last_mesh

    def initializeGL(self):
        # настраиваем opengl 4.1 и создаем буферы под меш и линии
        profile = QOpenGLVersionProfile()
        profile.setVersion(4, 1)
        profile.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        self.gl = QOpenGLVersionFunctionsFactory.get(profile, self.context())

        self.mesh_program = self.compile_program(MESH_VERTEX_SHADER, MESH_FRAGMENT_SHADER)
        self.line_program = self.compile_program(LINE_VERTEX_SHADER, LINE_FRAGMENT_SHADER)

        for name in ("mesh", "secondary", "axes", "slice"):
            vao = QOpenGLVertexArrayObject(self)
            vao.create()
            self.vaos[name] = vao

            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.create()
            self.buffers[f"{name}_vbo"] = vbo

        for name in ("mesh", "secondary"):
            ebo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            ebo.create()
            self.buffers[f"{name}_ebo"] = ebo

        self.upload_lines("axes", build_axes_vertices())
        self.upload_lines("slice", build_slice_frame_vertices(self.slice_axis, self.slice_pos))
        self.upload_pending_mesh()

    def compile_program(self, vertex_src, fragment_src):
        program = QOpenGLShaderProgram(self)
        ok_v = program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vertex_src)
        ok_f = program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, fragment_src)
        if not (ok_v and ok_f and program.link()):
            raise RuntimeError(program.log())
        return program

    def upload_lines(self, key, vertices):
        if self.line_program is None or key not in self.vaos:
            return
        self.counts[key] = int(vertices.shape[0])
        if self.counts[key] == 0:
            return

        self.vaos[key].bind()
        self.line_program.bind()
        vbo = self.buffers[f"{key}_vbo"]
        vbo.bind()
        vbo.allocate(vertices.tobytes(), vertices.nbytes)

        self.line_program.enableAttributeArray(0)
        self.line_program.setAttributeBuffer(0, self.gl.GL_FLOAT, 0, 3, 28)
        self.line_program.enableAttributeArray(1)
        self.line_program.setAttributeBuffer(1, self.gl.GL_FLOAT, 12, 4, 28)

        self.vaos[key].release()
        self.line_program.release()

    def upload_mesh_buffer(self, key, vertices, indices):
        self.vaos[key].bind()
        self.mesh_program.bind()

        vbo = self.buffers[f"{key}_vbo"]
        vbo.bind()
        vbo.allocate(vertices.tobytes(), vertices.nbytes)

        ebo = self.buffers[f"{key}_ebo"]
        ebo.bind()
        ebo.allocate(indices.tobytes(), indices.nbytes)

        attrs = ((0, 0, 3), (1, 12, 3), (2, 24, 3), (3, 36, 2))
        for location, offset, size in attrs:
            self.mesh_program.enableAttributeArray(location)
            self.mesh_program.setAttributeBuffer(location, self.gl.GL_FLOAT, offset, size, 44)

        self.vaos[key].release()
        self.mesh_program.release()
        return int(indices.size)

    def upload_pending_mesh(self):
        if self.pending_mesh is None or self.mesh_program is None or "mesh" not in self.vaos:
            return

        mesh = self.pending_mesh
        self.pending_mesh = None
        self.last_mesh = mesh
        self.counts["mesh"] = self.upload_mesh_buffer("mesh", mesh.vertices, mesh.indices)

        if mesh.secondary_vertices is not None and mesh.secondary_indices is not None:
            self.counts["secondary"] = self.upload_mesh_buffer(
                "secondary", mesh.secondary_vertices, mesh.secondary_indices
            )
        else:
            self.counts["secondary"] = 0

    def load_formula(self, spec, palette=None):
        self.rebuild_timer.stop()
        self.spec = spec
        self.params = list(spec.params)
        if palette is not None:
            self.palette = palette
        self.rebuild_mesh()

    def set_params(self, params, immediate=False):
        self.params = list(params)
        if immediate:
            self.rebuild_timer.stop()
            self.rebuild_mesh()
        else:
            self.rebuild_timer.start()

    def set_palette(self, palette):
        self.palette = palette
        self.update()

    def set_color_mode(self, mode):
        self.color_mode = int(mode)
        self.update()

    def set_render_mode(self, mode):
        self.render_mode = int(mode)
        self.update()

    def set_show_axes(self, enabled):
        self.show_axes = bool(enabled)
        self.update()

    def set_auto_rotate(self, enabled):
        self.auto_rotate = bool(enabled)

    def set_slice(self, axis, pos):
        self.slice_axis = int(axis)
        self.slice_pos = float(pos)
        if self.gl is not None:
            self.makeCurrent()
            self.upload_lines("slice", build_slice_frame_vertices(self.slice_axis, self.slice_pos))
            self.doneCurrent()
        self.update()

    def set_dual_trajectory(self, enabled):
        if bool(enabled) == self.dual_trajectory:
            return
        self.dual_trajectory = bool(enabled)
        if self.spec and self.spec.kind == "attractor":
            self.rebuild_mesh()

    def set_camera_preset(self, preset):
        self.target = np.zeros(3, dtype=np.float32)
        self.distance = 4.40
        self.yaw, self.pitch = CAMERA_PRESETS.get(preset, CAMERA_PRESETS["iso"])
        self.update()

    def rebuild_mesh(self):
        if self.spec is None:
            return
        try:
            mesh = build_mesh_for_formula(self.spec, self.params, dual_trajectory=self.dual_trajectory)
            self.pending_mesh = mesh
            self.last_mesh = mesh
            self.errorOccurred.emit("")
            self.metricsUpdated.emit(mesh.metrics)
            self.update()
        except Exception as exc:
            self.errorOccurred.emit(str(exc))

    def camera_position(self):
        cos_p = math.cos(self.pitch)
        sin_p = math.sin(self.pitch)
        cos_y = math.cos(self.yaw)
        sin_y = math.sin(self.yaw)
        offset = np.array([cos_p * sin_y, sin_p, cos_p * cos_y], dtype=np.float32) * self.distance
        return self.target + offset

    def draw_lines(self, key, view, projection):
        if self.counts[key] <= 0:
            return
        self.line_program.bind()
        self.line_program.setUniformValue("uView", view)
        self.line_program.setUniformValue("uProj", projection)
        self.vaos[key].bind()
        self.gl.glDrawArrays(self.gl.GL_LINES, 0, self.counts[key])
        self.vaos[key].release()
        self.line_program.release()

    def paintGL(self):
        if self.gl is None:
            return
        self.upload_pending_mesh()

        # учитываем масштаб экрана (hidpi) для четкого рендера
        dpr = self.devicePixelRatioF()
        w = max(1, int(round(self.width() * dpr)))
        h = max(1, int(round(self.height() * dpr)))
        self.gl.glViewport(0, 0, w, h)
        self.gl.glClearColor(0.042, 0.045, 0.055, 1.0)
        self.gl.glClear(self.gl.GL_COLOR_BUFFER_BIT | self.gl.GL_DEPTH_BUFFER_BIT)

        cam_pos = self.camera_position()
        view = QMatrix4x4()
        view.lookAt(QVector3D(*cam_pos), QVector3D(*self.target), QVector3D(0.0, 1.0, 0.0))

        aspect = w / float(h)
        if aspect >= 1.0:
            fov = 42.0
        else:
            fov = math.degrees(2.0 * math.atan(math.tan(math.radians(21.0)) / max(aspect, 0.35)))

        projection = QMatrix4x4()
        projection.perspective(fov, aspect, 0.05, 60.0)

        self.gl.glEnable(self.gl.GL_DEPTH_TEST)
        self.gl.glEnable(self.gl.GL_BLEND)
        if hasattr(self.gl, "GL_MULTISAMPLE"):
            self.gl.glEnable(self.gl.GL_MULTISAMPLE)
        self.gl.glBlendFunc(self.gl.GL_SRC_ALPHA, self.gl.GL_ONE_MINUS_SRC_ALPHA)

        if self.show_axes:
            self.draw_lines("axes", view, projection)

        if self.counts["mesh"] > 0:
            self.draw_scene_meshes(view, projection, cam_pos)

        if self.slice_axis > 0:
            self.draw_lines("slice", view, projection)

    def draw_scene_meshes(self, view, projection, cam_pos):
        # переключаем сплошную заливку или каркас
        is_wireframe = (self.render_mode == 2)
        if is_wireframe:
            self.gl.glPolygonMode(self.gl.GL_FRONT_AND_BACK, self.gl.GL_LINE)
        else:
            self.gl.glPolygonMode(self.gl.GL_FRONT_AND_BACK, self.gl.GL_FILL)

        self.mesh_program.bind()
        if self.spec and self.spec.kind == "attractor":
            glow = 0.85
        else:
            glow = 0.16

        self.mesh_program.setUniformValue("uView", view)
        self.mesh_program.setUniformValue("uProj", projection)
        self.mesh_program.setUniformValue("uCamPos", QVector3D(*cam_pos))
        self.mesh_program.setUniformValue("uGlowMix", glow)
        self.mesh_program.setUniformValue("uColorMode", self.color_mode)
        self.mesh_program.setUniformValue("uRenderMode", self.render_mode)
        self.mesh_program.setUniformValue("uSliceAxis", self.slice_axis)
        self.mesh_program.setUniformValue("uSlicePos", self.slice_pos)
        self.mesh_program.setUniformValue("uSecondary", 0.0)

        for name, rgb in zip(("uPalA", "uPalB", "uPalC", "uPalD"), self.palette):
            self.mesh_program.setUniformValue(name, QVector3D(*rgb))

        self.vaos["mesh"].bind()
        self.gl.glDrawElements(self.gl.GL_TRIANGLES, self.counts["mesh"], self.gl.GL_UNSIGNED_INT, None)
        self.vaos["mesh"].release()

        if self.counts["secondary"] > 0:
            self.mesh_program.setUniformValue("uSecondary", 1.0)
            self.vaos["secondary"].bind()
            self.gl.glDrawElements(self.gl.GL_TRIANGLES, self.counts["secondary"], self.gl.GL_UNSIGNED_INT, None)
            self.vaos["secondary"].release()

        self.mesh_program.release()
        if is_wireframe:
            self.gl.glPolygonMode(self.gl.GL_FRONT_AND_BACK, self.gl.GL_FILL)

    def on_rotate_tick(self):
        if self.auto_rotate and self.drag_pos is None:
            self.yaw += 0.0065
            self.update()

    def mousePressEvent(self, event):
        self.drag_pos = event.position()
        self.drag_button = event.button()

    def mouseReleaseEvent(self, event):
        self.drag_pos = None
        self.drag_button = None

    def mouseDoubleClickEvent(self, event):
        self.set_camera_preset("iso")

    def wheelEvent(self, event):
        zoom = 0.90 ** (event.angleDelta().y() / 120.0)
        self.distance = max(1.3, min(11.0, self.distance * zoom))
        self.update()

    def mouseMoveEvent(self, event):
        if self.drag_pos is None:
            return

        delta = event.position() - self.drag_pos
        self.drag_pos = event.position()

        # пкм или shift+лкм двигают камеру, обычная лкм вращает сцену
        shift_held = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        is_pan = (self.drag_button == Qt.MouseButton.RightButton) or (
            self.drag_button == Qt.MouseButton.LeftButton and shift_held
        )

        if is_pan:
            forward = self.target - self.camera_position()
            forward = forward / max(float(np.linalg.norm(forward)), 1e-6)
            right = np.cross(forward, np.array([0.0, 1.0, 0.0], dtype=np.float32))
            right = right / max(float(np.linalg.norm(right)), 1e-6)
            up = np.cross(right, forward)
            pan_speed = self.distance * 0.0018
            self.target = self.target + (-right * float(delta.x()) + up * float(delta.y())) * pan_speed
        elif self.drag_button == Qt.MouseButton.LeftButton:
            self.yaw -= float(delta.x()) * 0.0075
            self.pitch = max(-1.50, min(1.50, self.pitch + float(delta.y()) * 0.0075))

        self.update()
