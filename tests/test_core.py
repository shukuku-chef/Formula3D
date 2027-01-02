import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.db import FormulaStorage
from core.formulas import BUILTIN_FORMULAS, create_formula
from core.meshes import build_mesh_for_formula, export_mesh_to_stl
from core.parser import FormulaError, NP_ENV, SCALAR_ENV, formula_to_latex, parse_formula


class TestSafeASTEngine(unittest.TestCase):
    def test_blocks_code_injection(self):
        dangerous = [
            "z = __import__('os').system('echo hacked')",
            "z = (1).__class__.__base__.__subclasses__()",
            "z = open('/etc/passwd')",
            "z = eval('1+1')",
            "z = [x for x in range(10)]",
            "_secret = 1",
            "z = 'hello'",
        ]
        for expr in dangerous:
            with self.subTest(expr=expr):
                with self.assertRaises(FormulaError):
                    parse_formula(expr)

    def test_sphere_area_and_gaussian_curvature(self):
        sphere = create_formula(
            "sphere",
            "Сфера",
            "parametric",
            "x = sin(v)*cos(u)\ny = cos(v)\nz = sin(v)*sin(u)",
            params=(1.0,),
            domain=(0.0, 2.0 * math.pi, 0.02, math.pi - 0.02),
            grid=(80, 80),
        )
        mesh = build_mesh_for_formula(sphere, sphere.params)
        self.assertAlmostEqual(mesh.metrics.surface_area, 4.0 * math.pi, delta=0.15)
        self.assertGreater(mesh.metrics.gauss_k_range[0], 0.85)
        self.assertLess(mesh.metrics.gauss_k_range[1], 1.15)


class TestFormulas(unittest.TestCase):
    def test_all_builtin_formulas(self):
        covered_kinds = set()
        for spec in BUILTIN_FORMULAS:
            covered_kinds.add(spec.kind)
            with self.subTest(formula=spec.id):
                mesh = build_mesh_for_formula(
                    spec,
                    spec.params,
                    preview=True,
                    dual_trajectory=(spec.kind == "attractor"),
                )
                self.assertEqual(mesh.vertices.shape[1], 11)
                self.assertTrue(np.all(np.isfinite(mesh.vertices)))
                self.assertTrue(len(formula_to_latex(spec.code, spec.kind)) >= 1)
                if spec.kind == "attractor":
                    self.assertIsNotNone(mesh.secondary_vertices)
                    self.assertIsNotNone(mesh.metrics.chaos_max_divergence)

        expected = {"explicit", "parametric", "spherical", "curve", "attractor", "vector_field"}
        self.assertEqual(covered_kinds, expected)

    def test_arbitrary_user_formulas(self):
        self.assertEqual(set(NP_ENV.keys()), set(SCALAR_ENV.keys()))
        cases = [
            ("explicit", "sin(x^2 + y^2)/(1 + 0.3*(x^2 + y^2))", (-3.5, 3.5, -3.5, 3.5), {}),
            ("explicit", "z = x³ − 3x·y²", (-1.8, 1.8, -1.8, 1.8), {}),
            ("explicit", "z = 2sin(πx)cos(πy) + cbrt(x) + ln(x^2 + 1) + tg(0.3*x)", (-1.5, 1.5, -1.5, 1.5), {}),
            ("explicit", "z = 1/(x^2 + y^2)", (-2.0, 2.0, -2.0, 2.0), {}),
            ("parametric", "x = ch(v)*cos(u)\ny = sh(v)\nz = ch(v)*sin(u)", (0.0, 6.2832, -1.4, 1.4), {}),
            ("spherical", "1 + 0.35*cos(3θ)*sin(4φ)", (0.02, 3.12, 0.0, 6.2832), {}),
            ("curve", "x = cos(4*t)\ny = 0.25*t\nz = sin(4*t)", (-6.0, 6.0, 0.0, 1.0), {}),
            ("attractor", "dx = sin(y) - 0.19*x\ndy = sin(z) - 0.19*y\ndz = sin(x) - 0.19*z", (-2, 2, -2, 2), {"dt": 0.06, "init": (0.1, 0, 0)}),
            ("attractor", "dx = y\ndy = x - x^3 - 0.25*y + 0.3*cos(1.2*t)\ndz = 0.4*sin(1.2*t) - 0.2*z", (-2, 2, -2, 2), {"dt": 0.02, "init": (0.2, 0.1, 0)}),
            ("vector_field", "r3 = (x^2 + y^2 + z^2 + 0.2)^1.5\nP = x/r3\nQ = y/r3\nR = z/r3", (-1.8, 1.8, -1.8, 1.8), {}),
        ]
        for idx, (kind, code, domain, meta) in enumerate(cases):
            with self.subTest(case=idx, kind=kind):
                spec = create_formula(f"arb_{idx}", f"Arb {idx}", kind, code, domain=domain, **meta)
                mesh = build_mesh_for_formula(spec, spec.params, preview=True)
                self.assertTrue(np.all(np.isfinite(mesh.vertices)))
                self.assertLessEqual(float(np.max(np.abs(mesh.vertices[:, :3]))), 4.0)


class TestExportAndStorage(unittest.TestCase):
    def test_stl_and_sqlite(self):
        spec = BUILTIN_FORMULAS[0]
        mesh = build_mesh_for_formula(spec, spec.params, preview=True)

        with tempfile.TemporaryDirectory() as tmp:
            stl_path = Path(tmp) / "model.stl"
            export_mesh_to_stl(str(stl_path), mesh, spec.name)
            expected_bytes = 84 + 50 * (mesh.indices.size // 3)
            self.assertEqual(stl_path.stat().st_size, expected_bytes)

            storage = FormulaStorage(Path(tmp) / "library.db")
            custom = create_formula(
                "",
                "Моя волна",
                "explicit",
                "z = a*sin(x)",
                params=(1.5,),
                ranges=((0.2, 3.0),),
                domain=(-3.0, 3.0, -3.0, 3.0),
                is_custom=True,
            )
            saved = storage.save_custom_formula(custom)
            self.assertEqual(len(storage.load_custom_formulas()), 1)

            storage.delete_custom_formula(saved.id)
            self.assertEqual(len(storage.load_custom_formulas()), 0)


if __name__ == "__main__":
    unittest.main()
