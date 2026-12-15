
import math
import unittest

from sde.expression import (
    ScientificExpressionEngine
)


class ExpressionTests(unittest.TestCase):

    def setUp(self):

        self.engine = ScientificExpressionEngine()

        self.bindings = {
            "r": 10000000,
            "T": 9791.101590790693,
            "radius_m": 10000000,
            "period_s": 9791.101590790693
        }

    def test_arithmetic(self):

        self.assertEqual(
            self.engine.evaluate("2 + 3 * 4"),
            14
        )

    def test_assignment(self):

        self.assertEqual(
            self.engine.evaluate("mu = 10 + 20"),
            30
        )

    def test_math_constant(self):

        self.assertAlmostEqual(
            self.engine.evaluate("math.pi"),
            math.pi
        )

    def test_math_function(self):

        self.assertEqual(
            self.engine.evaluate("math.sqrt(81)"),
            9
        )

    def test_variable_binding(self):

        self.assertEqual(
            self.engine.evaluate(
                "x * 2",
                {"x": 5}
            ),
            10
        )

    def test_orbital_expression(self):

        result = self.engine.evaluate(
            "mu_m3_s2 = "
            "(4 * math.pi**2 * radius_m**3)"
            " / T**2",
            self.bindings
        )

        expected = 411809748532695.0

        self.assertAlmostEqual(
            result / expected,
            1.0,
            places=12
        )

    def test_equivalent_syntax(self):

        a = self.engine.fingerprint(
            "mu = 4 * math.pi**2 * r**3 / T**2",
            self.bindings.keys()
        )

        b = self.engine.fingerprint(
            "4*pi**2*r**3/T**2",
            self.bindings.keys()
        )

        self.assertEqual(a, b)

    def test_different_hypothesis(self):

        a = self.engine.fingerprint(
            "4 * pi**2"
        )

        b = self.engine.fingerprint(
            "pi**2"
        )

        self.assertNotEqual(a, b)

    def test_import_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "import os"
            )

    def test_unsafe_function_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "__import__('os')"
            )

    def test_attribute_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "math.__dict__"
            )

    def test_multiple_statements_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "mu = 5; mu = 10"
            )

    def test_unknown_variable(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate("unknown + 1")

    def test_invalid_assignment(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate("x = 10")

    def test_lambda_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "(lambda: 10)()"
            )

    def test_comprehension_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "[x for x in range(10)]"
            )

    def test_nonfinite_binding(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "x",
                {"x": float("inf")}
            )

    def test_constant_override_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "pi",
                {"pi": 100}
            )

    def test_boolean_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate("True")

    def test_long_expression_blocked(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate("1+" * 200 + "1")


if __name__ == "__main__":
    unittest.main()
