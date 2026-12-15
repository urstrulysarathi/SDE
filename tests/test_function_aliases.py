import math
import unittest

from sde.expression import ScientificExpressionEngine


class TestFunctionAliases(unittest.TestCase):

    def setUp(self):
        self.engine = ScientificExpressionEngine()

    def test_natural_logarithm(self):
        self.assertAlmostEqual(
            self.engine.evaluate("ln(e)"), 1.0
        )

    def test_log_equivalence(self):
        self.assertAlmostEqual(
            self.engine.evaluate("ln(10)"),
            self.engine.evaluate("log(10)")
        )

    def test_math_ln_alias(self):
        self.assertAlmostEqual(
            self.engine.evaluate("math.ln(e)"), 1.0
        )

    def test_nested_expression(self):
        self.assertAlmostEqual(
            self.engine.evaluate("ln(exp(2))"), 2.0
        )

    def test_kinetics_expression(self):
        result = self.engine.evaluate(
            "-ln(A / A0) / t",
            {"A": math.exp(-1), "A0": 1.0, "t": 20}
        )
        self.assertAlmostEqual(result, 0.05)

    def test_fingerprint_equivalence(self):
        self.assertEqual(
            self.engine.fingerprint("ln(x)", ["x"]),
            self.engine.fingerprint("log(x)", ["x"])
        )

    def test_invalid_log_domain(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate("ln(-1)")

    def test_reserved_function_name(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate("ln", {"ln": 2})

    def test_multiple_arguments_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate("ln(10, 2)")

    def test_unsafe_function_rejected(self):
        with self.assertRaises(ValueError):
            self.engine.evaluate(
                'ln(__import__("os"))'
            )


if __name__ == "__main__":
    unittest.main()