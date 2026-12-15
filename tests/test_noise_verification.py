
import math
import random
import unittest

from sde.physical import DOMAINS

from sde.noise_verification import (
    NoiseAwareVerificationEngine
)


class NoiseVerificationTests(unittest.TestCase):

    def setUp(self):

        self.engine = NoiseAwareVerificationEngine()

        self.mu = 4e14

        self.radii = [
            7e6,
            10e6,
            15e6
        ]

    def observations(self, noise=0):

        rng = random.Random(42)

        result = []

        for radius in self.radii:

            period = 2 * math.pi * math.sqrt(
                radius**3 / self.mu
            )

            measured = period * math.exp(
                rng.gauss(
                    -noise**2 / 2,
                    noise
                )
            )

            result.append({
                "inputs": [radius],
                "output": measured
            })

        return result

    def verify(self, parameter=None, noise=0):

        if parameter is None:
            parameter = self.mu

        return self.engine.verify(
            "orbital",
            parameter,
            self.observations(noise),
            noise
        )

    def test_clean_correct(self):

        self.assertEqual(
            self.verify()["status"],
            "consistent"
        )

    def test_clean_incorrect(self):

        self.assertEqual(
            self.verify(3e14)["status"],
            "inconsistent"
        )

    def test_one_percent_noise(self):

        self.assertEqual(
            self.verify(noise=0.01)["status"],
            "consistent"
        )

    def test_five_percent_noise(self):

        self.assertEqual(
            self.verify(noise=0.05)["status"],
            "consistent"
        )

    def test_ten_percent_noise(self):

        self.assertEqual(
            self.verify(noise=0.10)["status"],
            "consistent"
        )

    def test_wrong_parameter_low_noise(self):

        self.assertEqual(
            self.verify(3e14, 0.01)["status"],
            "inconsistent"
        )

    def test_parameter_outside_bounds(self):

        self.assertEqual(
            self.verify(1e12)["status"],
            "rejected"
        )

    def test_invalid_noise(self):

        result = self.engine.verify(
            "orbital",
            self.mu,
            self.observations(),
            -0.05
        )

        self.assertEqual(
            result["status"],
            "rejected"
        )

    def test_nan_parameter(self):

        self.assertEqual(
            self.verify(float("nan"))["status"],
            "rejected"
        )

    def test_infinite_parameter(self):

        self.assertEqual(
            self.verify(float("inf"))["status"],
            "rejected"
        )

    def test_empty_observations(self):

        result = self.engine.verify(
            "orbital",
            self.mu,
            [],
            0.05
        )

        self.assertEqual(
            result["status"],
            "insufficient_evidence"
        )

    def test_insufficient_observations(self):

        result = self.engine.verify(
            "orbital",
            self.mu,
            self.observations()[:1],
            0.05
        )

        self.assertEqual(
            result["additional_observations_required"],
            2
        )

    def test_negative_measurement(self):

        observations = self.observations()

        observations[0]["output"] = -10

        result = self.engine.verify(
            "orbital",
            self.mu,
            observations,
            0
        )

        self.assertEqual(
            result["status"],
            "rejected"
        )

    def test_invalid_radius(self):

        observations = self.observations()

        observations[0]["inputs"] = [0]

        result = self.engine.verify(
            "orbital",
            self.mu,
            observations,
            0
        )

        self.assertEqual(
            result["status"],
            "rejected"
        )

    def test_unknown_domain(self):

        result = self.engine.verify(
            "unknown",
            self.mu,
            self.observations(),
            0
        )

        self.assertEqual(
            result["status"],
            "rejected"
        )

    def test_measurement_interval(self):

        lower, upper = (
            self.engine.measurement_interval(
                10000,
                0.05
            )
        )

        self.assertLess(lower, 10000)
        self.assertGreater(upper, 10000)

    def test_clean_interval(self):

        self.assertEqual(
            self.engine.measurement_interval(
                10000,
                0
            ),
            [10000, 10000]
        )

    def test_invalid_alpha(self):

        with self.assertRaises(ValueError):

            NoiseAwareVerificationEngine(
                alpha=0
            )

    def test_prediction_count(self):

        result = self.verify(noise=0.05)

        self.assertEqual(
            len(result["predictions"]),
            3
        )

    def test_all_physical_domains(self):

        for domain, spec in DOMAINS.items():

            with self.subTest(domain=domain):

                parameter = sum(spec.bounds) / 2

                observations = []

                for fraction in (0.2, 0.5, 0.8):

                    inputs = [
                        lo + fraction * (hi - lo)
                        for _, lo, hi in spec.inputs
                    ]

                    output = spec.formula(
                        inputs,
                        parameter
                    )

                    observations.append({
                        "inputs": inputs,
                        "output": output
                    })

                result = self.engine.verify(
                    domain,
                    parameter,
                    observations,
                    0
                )

                self.assertEqual(
                    result["status"],
                    "consistent"
                )


if __name__ == "__main__":
    unittest.main()
