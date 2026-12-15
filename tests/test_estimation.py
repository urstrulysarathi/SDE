
import math
import unittest

from sde.estimation import (
    ScientificParameterEstimator
)

from sde.physical import DOMAINS


class EstimationTests(unittest.TestCase):

    def setUp(self):

        self.estimator = (
            ScientificParameterEstimator()
        )

    def observations(self, domain, parameter):

        spec = DOMAINS[domain]

        observations = []

        for fraction in [0.2, 0.5, 0.8]:

            inputs = [
                lo + fraction * (hi - lo)
                for _, lo, hi in spec.inputs
            ]

            observations.append({
                "inputs": inputs,
                "output": spec.formula(
                    tuple(inputs),
                    parameter
                )
            })

        return observations

    def estimate(
        self,
        domain,
        parameter,
        noise=0,
        values=None
    ):

        observations = self.observations(
            domain,
            parameter
        )

        if values is None:

            values = [parameter] * 3

        return self.estimator.estimate(
            domain,
            values,
            observations,
            noise
        )

    def test_orbital_clean(self):

        result = self.estimate(
            "orbital",
            4e14
        )

        self.assertAlmostEqual(
            result["parameter"] / 4e14,
            1,
            places=12
        )

    def test_mechanics_clean(self):

        result = self.estimate(
            "mechanics",
            3
        )

        self.assertAlmostEqual(
            result["parameter"],
            3
        )

    def test_thermal_clean(self):

        result = self.estimate(
            "thermodynamics",
            700
        )

        self.assertAlmostEqual(
            result["parameter"],
            700
        )

    def test_kinetics_clean(self):

        result = self.estimate(
            "kinetics",
            0.05
        )

        self.assertAlmostEqual(
            result["parameter"],
            0.05
        )

    def test_orbital_bias(self):

        result = self.estimate(
            "orbital",
            4e14,
            0.05
        )

        expected = 4e14 * math.exp(
            -0.05**2
        )

        self.assertAlmostEqual(
            result["parameter"] / expected,
            1,
            places=12
        )

    def test_mechanics_bias(self):

        result = self.estimate(
            "mechanics",
            3,
            0.05
        )

        expected = 3 * math.exp(
            -0.05**2 / 2
        )

        self.assertAlmostEqual(
            result["parameter"],
            expected
        )

    def test_thermal_bias(self):

        result = self.estimate(
            "thermodynamics",
            700,
            0.05
        )

        expected = 700 * math.exp(
            -0.05**2 / 2
        )

        self.assertAlmostEqual(
            result["parameter"],
            expected
        )

    def test_kinetics_bias(self):

        noise = 0.05
        parameter = 0.05

        observations = self.observations(
            "kinetics",
            parameter
        )

        values = [
            parameter
            + noise**2 / (2 * obs["inputs"][0])
            for obs in observations
        ]

        result = self.estimator.estimate(
            "kinetics",
            values,
            observations,
            noise
        )

        self.assertAlmostEqual(
            result["parameter"],
            parameter
        )

    def test_kinetics_weighting(self):

        observations = [
            {
                "inputs": [1, 1],
                "output": math.exp(-0.05)
            },
            {
                "inputs": [10, 1],
                "output": math.exp(-0.5)
            },
            {
                "inputs": [20, 1],
                "output": math.exp(-1)
            }
        ]

        result = self.estimator.estimate(
            "kinetics",
            [0.09, 0.05, 0.05],
            observations,
            0
        )

        expected = (
            0.09 + 100 * 0.05 + 400 * 0.05
        ) / 501

        self.assertAlmostEqual(
            result["parameter"],
            expected
        )

    def test_clean_uncertainty(self):

        result = self.estimate(
            "mechanics",
            3
        )

        self.assertEqual(
            result["relative_uncertainty"],
            0
        )

    def test_noisy_uncertainty(self):

        result = self.estimate(
            "mechanics",
            3,
            0.05
        )

        self.assertGreater(
            result["relative_uncertainty"],
            0
        )

    def test_orbital_standard_error(self):

        result = self.estimate(
            "orbital",
            4e14,
            0.05
        )

        self.assertAlmostEqual(
            result["log_standard_error"],
            0.1 / math.sqrt(3)
        )

    def test_interval_contains_estimate(self):

        result = self.estimate(
            "thermodynamics",
            700,
            0.05
        )

        lower, upper = result[
            "nominal_confidence_interval_95"
        ]

        self.assertLessEqual(
            lower,
            result["parameter"]
        )

        self.assertGreaterEqual(
            upper,
            result["parameter"]
        )

    def test_kinetics_negative_individual(self):

        result = self.estimate(
            "kinetics",
            0.05,
            0.05,
            values=[-0.01, 0.05, 0.06]
        )

        self.assertTrue(
            math.isfinite(result["parameter"])
        )

    def test_negative_mass(self):

        with self.assertRaises(ValueError):

            self.estimate(
                "mechanics",
                3,
                values=[-1, 3, 3]
            )

    def test_zero_estimate(self):

        with self.assertRaises(ValueError):

            self.estimate(
                "orbital",
                4e14,
                values=[0, 4e14, 4e14]
            )

    def test_nonfinite_estimate(self):

        with self.assertRaises(ValueError):

            self.estimate(
                "mechanics",
                3,
                values=[float("inf"), 3, 3]
            )

    def test_invalid_noise(self):

        with self.assertRaises(ValueError):

            self.estimate(
                "mechanics",
                3,
                0.5
            )

    def test_estimate_count_mismatch(self):

        with self.assertRaises(ValueError):

            self.estimate(
                "mechanics",
                3,
                values=[3, 3]
            )

    def test_observation_count(self):

        result = self.estimate(
            "kinetics",
            0.05
        )

        self.assertEqual(
            result["observations_used"],
            3
        )


if __name__ == "__main__":

    unittest.main()
