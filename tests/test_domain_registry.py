
import unittest

from sde.domain_registry import (
    ScientificDomainRegistry
)


class DomainRegistryTests(unittest.TestCase):

    def setUp(self):

        self.registry = ScientificDomainRegistry()

    def test_all_domains(self):

        self.assertEqual(
            set(self.registry.domains()),
            {
                "orbital",
                "mechanics",
                "thermodynamics",
                "kinetics"
            }
        )

    def test_unknown_domain(self):

        with self.assertRaises(ValueError):

            self.registry.get("unknown")

    def test_orbital_bindings(self):

        bindings = self.registry.bindings(
            "orbital",
            {
                "inputs": [1e7],
                "output": 10000
            }
        )

        self.assertEqual(bindings["r"], 1e7)
        self.assertEqual(bindings["T"], 10000)

    def test_mechanics_bindings(self):

        bindings = self.registry.bindings(
            "mechanics",
            {
                "inputs": [10],
                "output": 2.5
            }
        )

        self.assertEqual(bindings["F"], 10)
        self.assertEqual(bindings["a"], 2.5)

    def test_thermal_bindings(self):

        bindings = self.registry.bindings(
            "thermodynamics",
            {
                "inputs": [500, 1],
                "output": 0.5
            }
        )

        self.assertEqual(bindings["Q"], 500)
        self.assertEqual(bindings["m"], 1)
        self.assertEqual(bindings["dT"], 0.5)

    def test_kinetics_bindings(self):

        bindings = self.registry.bindings(
            "kinetics",
            {
                "inputs": [10, 1],
                "output": 0.5
            }
        )

        self.assertEqual(bindings["t"], 10)
        self.assertEqual(bindings["A0"], 1)
        self.assertEqual(bindings["A"], 0.5)

    def test_invalid_dimensions(self):

        with self.assertRaises(ValueError):

            self.registry.bindings(
                "kinetics",
                {
                    "inputs": [10],
                    "output": 0.5
                }
            )

    def test_invalid_input_range(self):

        with self.assertRaises(ValueError):

            self.registry.bindings(
                "mechanics",
                {
                    "inputs": [100],
                    "output": 2
                }
            )

    def test_invalid_output(self):

        with self.assertRaises(ValueError):

            self.registry.bindings(
                "mechanics",
                {
                    "inputs": [10],
                    "output": float("nan")
                }
            )

    def test_prepare_observations(self):

        observations = [
            {
                "inputs": [force],
                "output": force / 3
            }
            for force in [5, 10, 15]
        ]

        prepared = self.registry.prepare(
            "mechanics",
            observations
        )

        self.assertEqual(
            len(prepared["samples"]),
            3
        )

        self.assertEqual(
            prepared["samples"][1]["F"],
            10
        )


if __name__ == "__main__":

    unittest.main()
