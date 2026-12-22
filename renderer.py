"""рисуем 3d-поверхность или ленту аттрактора через opengl."""
from __future__ import annotations

import math
import numpy as np
from PyQt6.QtCore import QTimer, pyqtSignal, Qt
from PyQt6.QtGui import QMatrix4x4, QSurfaceFormat, QVector3D
from PyQt6.QtOpenGL import (
    QOpenGLBuffer, QOpenGLShader, QOpenGLShaderProgram,
    QOpenGLVersionFunctionsFactory, QOpenGLVersionProfile, QOpenGLVertexArrayObject,
)
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from formula_db import FormulaSpec, PALETTES, Palette
from math_engine import build_attractor_ribbon, build_parametric_mesh

MESH_VS = """#version 410 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
layout(location = 2) in float aColT;
uniform mat4 uView, uProj;
out vec3 vPos, vNorm;
out float vColT;
void main() {
    vPos = aPos; vNorm = aNorm; vColT = aColT;
    gl_Position = uProj * uView * vec4(aPos, 1.0);
}
"""

MESH_FS = """#version 410 core
in vec3 vPos, vNorm; in float vColT; out vec4 fragColor;
uniform vec3 uCamPos, uPalA, uPalB, uPalC, uPalD; uniform float uGlowMix;
vec3 palette(float t) {
    return clamp(uPalA + uPalB * cos(6.2831853 * (uPalC * t + uPalD)), 0.0, 1.0);
}
void main() {
    vec3 n = normalize(gl_FrontFacing ? vNorm : -vNorm);
    vec3 v = normalize(uCamPos - vPos);
    vec3 l1 = normalize(vec3(2.5, 3.2, 2.8)), l2 = normalize(vec3(-2.8, -1.5, -2.0));
    float d1 = max(dot(n, l1), 0.0), d2 = max(dot(n, l2), 0.0);
    float spec = pow(max(dot(n, normalize(l1 + v)), 0.0), 42.0);
    float fres = pow(1.0 - max(dot(n, v), 0.0), 2.8);
    vec3 base = palette(vColT + 0.18 * fres);
    vec3 col = base * (0.24 + 0.78 * d1 + 0.28 * d2) + vec3(0.95, 0.97, 1.0) * spec * 0.55;
    col += palette(vColT + 0.38) * fres * (0.55 + 0.65 * uGlowMix);
    col = mix(col, base * (1.12 + 0.35 * d1) + vec3(0.35) * spec, uGlowMix * 0.55);
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    fragColor = vec4(pow(clamp(col, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
"""


class FormulaGLWidget(QOpenGLWidget):
    """показываем 3d-сцену с орбитальной камерой и пересборкой меша при смене параметров."""

    errorOccurred = pyqtSignal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.gl = None
        self.spec: FormulaSpec | None = None
        self.palette: Palette = next(iter(PALETTES.values()))
        self.params = [1.0, 1.0, 1.0, 1.0]
        self.yaw, self.pitch, self.distance = 0.65, 0.36, 4.35
        self._drag_pos = self._drag_button = None
        self._mesh_program = self._mesh_vao = self._vbo = self._ebo = None
        self._pending_mesh = None
        self._index_count = 0
        self._rotate_timer = QTimer(self, interval=16, timeout=self._on_tick)
        self._rotate_timer.start()
        # пересобираем меш через 120 мс после последнего движения ползунка.
        self._rebuild_timer = QTimer(self, singleShot=True, interval=120, timeout=self._rebuild)
        self.setMinimumSize(480, 420)

    def initializeGL(self) -> None:
        profile = QOpenGLVersionProfile()
        profile.setVersion(4, 1)
        profile.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        self.gl = QOpenGLVersionFunctionsFactory.get(profile, self.context())
        self._mesh_vao = QOpenGLVertexArrayObject(self)
        self._vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
        self._ebo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
        for obj in (self._mesh_vao, self._vbo, self._ebo):
            obj.create()
        self._mesh_program = self._compile(MESH_VS, MESH_FS)
        if self.spec is not None:
            self._upload_mesh()

    def _compile(self, vertex_src: str, fragment_src: str) -> QOpenGLShaderProgram:
        program = QOpenGLShaderProgram(self)
        ok = (program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vertex_src)
              and program.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, fragment_src)
              and program.link())
        if not ok:
            raise RuntimeError(program.log())
        return program

    def load_formula(self, spec: FormulaSpec, palette: Palette | None = None) -> None:
        self._rebuild_timer.stop()
        self.spec, self.params = spec, list(spec.params)
        if palette is not None:
            self.palette = palette
        self._rebuild()

    def set_params(self, params: list[float]) -> None:
        self.params = list(params)
        self._rebuild_timer.start()

    def set_palette(self, palette: Palette) -> None:
        self.palette = palette
        self.update()

    def reset_camera(self) -> None:
        self.yaw, self.pitch, self.distance = 0.65, 0.36, 4.35
        self.update()

    def _rebuild(self) -> None:
        if self.spec is None:
            return
        try:
            if self.spec.kind == "parametric":
                grid = self.spec.meta.get("grid", (88, 88))
                mesh = build_parametric_mesh(self.spec.code, tuple(self.params), self.spec.domain, grid)
            else:
                mesh = build_attractor_ribbon(self.spec.code, tuple(self.params), self.spec.meta)
            self._pending_mesh = mesh
            self.errorOccurred.emit("")
            self.update()
        except Exception as exc:
            self.errorOccurred.emit(str(exc))

    def _upload_mesh(self) -> None:
        if not (self._pending_mesh and self._mesh_vao and self._mesh_program):
            return
        vertices, indices = self._pending_mesh
        self._pending_mesh = None
        self._index_count = int(indices.size)
        self._mesh_vao.bind()
        self._mesh_program.bind()
        for buffer, array in ((self._vbo, vertices), (self._ebo, indices)):
            buffer.bind()
            buffer.allocate(array.tobytes(), array.nbytes)
        for location, offset, size in ((0, 0, 3), (1, 12, 3), (2, 24, 1)):
            self._mesh_program.enableAttributeArray(location)
            self._mesh_program.setAttributeBuffer(location, self.gl.GL_FLOAT, offset, size, 28)
        self._mesh_vao.release()
        self._mesh_program.release()

    def _camera_position(self):
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([cp * sy, sp, cp * cy], np.float32) * self.distance

    def paintGL(self) -> None:
        if self.gl is None:
            return
        self._upload_mesh()
        dpr = self.devicePixelRatioF()
        w, h = max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr))
        self.gl.glViewport(0, 0, w, h)
        self.gl.glClearColor(0.05, 0.05, 0.055, 1.0)
        self.gl.glClear(self.gl.GL_COLOR_BUFFER_BIT | self.gl.GL_DEPTH_BUFFER_BIT)
        if self._index_count == 0:
            return

        self.gl.glEnable(self.gl.GL_DEPTH_TEST)
        camera_pos = self._camera_position()
        view, projection = QMatrix4x4(), QMatrix4x4()
        view.lookAt(QVector3D(*camera_pos), QVector3D(0.0, 0.0, 0.0), QVector3D(0.0, 1.0, 0.0))
        projection.perspective(42.0, w / float(h), 0.05, 50.0)
        self._mesh_program.bind()
        glow = 0.85 if (self.spec and self.spec.kind == "attractor") else 0.12
        for name, value in (("uView", view), ("uProj", projection),
                            ("uCamPos", QVector3D(*camera_pos)), ("uGlowMix", glow)):
            self._mesh_program.setUniformValue(name, value)
        for name, rgb in zip(("uPalA", "uPalB", "uPalC", "uPalD"), self.palette):
            self._mesh_program.setUniformValue(name, QVector3D(*rgb))
        self._mesh_vao.bind()
        self.gl.glDrawElements(self.gl.GL_TRIANGLES, self._index_count, self.gl.GL_UNSIGNED_INT, None)
        self._mesh_vao.release()
        self._mesh_program.release()

    def _on_tick(self) -> None:
        if self._drag_pos is None:
            self.yaw += 0.009
            self.update()

    def mousePressEvent(self, event) -> None:
        self._drag_pos, self._drag_button = event.position(), event.button()

    def mouseReleaseEvent(self, _event) -> None:
        self._drag_pos = None

    def mouseDoubleClickEvent(self, _event) -> None:
        self.reset_camera()

    def wheelEvent(self, event) -> None:
        self.distance *= 0.90 ** (event.angleDelta().y() / 120.0)
        self.distance = max(1.5, min(9.5, self.distance))
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_pos is None or self._drag_button != Qt.MouseButton.LeftButton:
            return
        delta = event.position() - self._drag_pos
        self._drag_pos = event.position()
        self.yaw -= delta.x() * 0.0075
        self.pitch = max(-1.48, min(1.48, self.pitch + delta.y() * 0.0075))
        self.update()
