
import math
import unittest

from sde.verification import ScientificVerifier


class VerificationTests(unittest.TestCase):

    def setUp(self):

        self.verifier = ScientificVerifier()

        self.mu = 4.5e14

        self.bounds = [3e14, 5e14]

        self.observations = [
            {
                "radius": radius,
                "period": (
                    2 * math.pi
                    * math.sqrt(radius ** 3 / self.mu)
                )
            }
            for radius in [
                7000000,
                10000000,
                15000000
            ]
        ]

    def test_correct_hypothesis(self):

        result = self.verifier.verify(
            self.mu,
            self.observations,
            self.bounds
        )

        self.assertEqual(
            result["status"], "consistent"
        )

    def test_wrong_hypothesis(self):

        result = self.verifier.verify(
            3.1e14,
            self.observations,
            self.bounds
        )

        self.assertEqual(
            result["status"], "inconsistent"
        )

    def test_out_of_bounds(self):

        result = self.verifier.verify(
            1e-12,
            self.observations,
            self.bounds
        )

        self.assertEqual(
            result["status"], "rejected"
        )

    def test_negative_parameter(self):

        result = self.verifier.verify(
            -4e14,
            self.observations,
            self.bounds
        )

        self.assertEqual(
            result["status"], "rejected"
        )

    def test_nan(self):

        result = self.verifier.verify(
            float("nan"),
            self.observations,
            self.bounds
        )

        self.assertEqual(
            result["status"], "rejected"
        )

    def test_infinity(self):

        result = self.verifier.verify(
            float("inf"),
            self.observations,
            self.bounds
        )

        self.assertEqual(
            result["status"], "rejected"
        )

    def test_empty_observations(self):

        result = self.verifier.verify(
            self.mu,
            [],
            self.bounds
        )

        self.assertEqual(
            result["status"], "rejected"
        )

    def test_invalid_observation(self):

        result = self.verifier.verify(
            self.mu,
            [{"radius": 0, "period": 100}],
            self.bounds
        )

        self.assertEqual(
            result["status"], "rejected"
        )

    def test_prediction_count(self):

        result = self.verifier.verify(
            self.mu,
            self.observations,
            self.bounds
        )

        self.assertEqual(
            result["observations_checked"], 3
        )

    def test_exact_residual(self):

        result = self.verifier.verify(
            self.mu,
            self.observations,
            self.bounds
        )

        self.assertAlmostEqual(
            result["relative_rmse"], 0
        )


if __name__ == "__main__":
    unittest.main()
