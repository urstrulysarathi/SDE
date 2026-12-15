
import unittest
import math

from sde.calculator import ScientificCalculator


class CalculatorTests(unittest.TestCase):

    def setUp(self):
        self.calc = ScientificCalculator()

    def test_arithmetic(self):
        self.assertEqual(self.calc.calculate("2+3*4"), 14)

    def test_power(self):
        self.assertEqual(self.calc.calculate("2**10"), 1024)

    def test_constants(self):
        self.assertAlmostEqual(
            self.calc.calculate("pi"), math.pi
        )

    def test_functions(self):
        self.assertEqual(self.calc.calculate("sqrt(81)"), 9)

    def test_orbital(self):
        result = self.calc.calculate(
            "4*pi**2*20000000**3/25343.867401407013**2"
        )

        self.assertTrue(4.9e14 < result < 5e14)

    def test_division_zero(self):
        with self.assertRaises(ZeroDivisionError):
            self.calc.calculate("1/0")

    def test_import_blocked(self):
        with self.assertRaises(ValueError):
            self.calc.calculate("__import__('os')")

    def test_attribute_blocked(self):
        with self.assertRaises(ValueError):
            self.calc.calculate("(1).__class__")

    def test_large_exponent(self):
        with self.assertRaises(ValueError):
            self.calc.calculate("2**1000000")

    def test_long_expression(self):
        with self.assertRaises(ValueError):
            self.calc.calculate("1+" * 200 + "1")


if __name__ == "__main__":
    unittest.main()
