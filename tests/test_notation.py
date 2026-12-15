
import unittest
import math

from sde.expression import (
    ScientificExpressionEngine
)


class NotationTests(unittest.TestCase):

    def setUp(self):

        self.engine = (
            ScientificExpressionEngine()
        )

    def test_caret_power(self):

        self.assertEqual(
            self.engine.evaluate("2^3"),
            8
        )

    def test_python_power(self):

        self.assertEqual(
            self.engine.evaluate("2**3"),
            8
        )

    def test_mixed_power(self):

        self.assertEqual(
            self.engine.evaluate(
                "2^3 + 3**2"
            ),
            17
        )

    def test_operator_precedence(self):

        self.assertEqual(
            self.engine.evaluate(
                "2 + 3^2 * 4"
            ),
            38
        )

    def test_orbital_notation(self):

        radius = 1e7
        parameter = 4e14

        period = 2 * math.pi * math.sqrt(
            radius**3 / parameter
        )

        result = self.engine.evaluate(
            "mu_m3_s2 = "
            "(4 * pi^2 * radius_m^3)"
            " / (period_s^2)",
            {
                "radius_m": radius,
                "period_s": period
            }
        )

        self.assertAlmostEqual(
            result / parameter,
            1.0,
            places=12
        )

    def test_equivalent_fingerprint(self):

        self.assertEqual(
            self.engine.fingerprint("r^3", ["r"]),
            self.engine.fingerprint("r**3", ["r"])
        )

    def test_invalid_double_caret(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate("2^^3")

    def test_unsafe_expression(self):

        with self.assertRaises(ValueError):

            self.engine.evaluate(
                "__import__('os')^2"
            )

    def test_normalized_length_limit(self):

        expression = "1" + "^1" * 100

        with self.assertRaises(ValueError):

            self.engine.evaluate(expression)

    def test_large_exponent_blocked(self):

        with self.assertRaises(
            (ValueError, ArithmeticError)
        ):

            self.engine.evaluate("2^1000")


if __name__ == "__main__":

    unittest.main()
