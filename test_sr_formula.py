import math
import unittest

import numpy as np

from sr_formula import compile_formula


class SrFormulaTests(unittest.TestCase):
    def test_scalar_basic_and_variables(self):
        f = compile_formula("x0 + 2 * x1 - x2 / 4", 3)
        self.assertAlmostEqual(f([1.0, 2.0, 4.0]), 1.0 + 4.0 - 1.0)

    def test_allowed_functions_scalar(self):
        f = compile_formula("square(x0) + abs(x1) + sqrtabs(x2) + logabs1(x3) + min(x0, x1) + max(x2, x3)", 4)
        row = [-2.0, -3.0, -4.0, -5.0]
        expected = 4.0 + 3.0 + 2.0 + math.log1p(5.0) + min(-2.0, -3.0) + max(-4.0, -5.0)
        self.assertAlmostEqual(f(row), expected)

    def test_caret_square(self):
        f = compile_formula("x0^2 + x1**2", 2)
        self.assertAlmostEqual(f([3.0, 4.0]), 25.0)

    def test_vector_mode(self):
        f = compile_formula("x0 + square(x1) / max(x2, sqrtabs(x3))", 4, vector=True)
        columns = [
            np.array([1.0, 2.0, 3.0]),
            np.array([0.0, 1.0, 2.0]),
            np.array([2.0, 2.0, 2.0]),
            np.array([-1.0, -1.0, -1.0]),
        ]
        result = f(columns)
        expected = np.array([1.0, 3.0, 7.0])  # 3/(max(2,1))=1.5? check below
        # Recompute expected explicitly to avoid arithmetic mistakes.
        expected = columns[0] + (columns[1] ** 2) / np.maximum(columns[2], np.sqrt(np.abs(columns[3])))
        np.testing.assert_allclose(result, expected)

    def test_raw_division(self):
        f = compile_formula("1 / x0", 1)
        with self.assertRaises(ZeroDivisionError):
            f([0.0])

    def test_unsafe_inputs(self):
        unsafe = [
            "__import__('os')",
            "x0.__class__",
            "x0[0]",
            "foo(x0)",
            "x99",
            "x0**3",
            "x0^3",
            "min(x0)",
            "max(x0, x1, x2)",
            "square(x0, x1)",
            "abs(x0, key=1)",
            "True",
            "None",
            "x0 if x1 else x2",
            "lambda x: x",
            "math.sqrt(x0)",
            "open('a')",
            "",
            "1e999",
            "float('nan')",
        ]
        for text in unsafe:
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    compile_formula(text, 2)

    def test_invalid_width_and_vector(self):
        with self.assertRaises(ValueError):
            compile_formula("x0", True)
        with self.assertRaises(ValueError):
            compile_formula("x0", 1, vector="yes")
        with self.assertRaises(ValueError):
            compile_formula("x0", -1)


if __name__ == "__main__":
    unittest.main()