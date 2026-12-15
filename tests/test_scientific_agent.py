
import math
import random
import unittest

from sde.scientific_agent import (
    IntegratedScientificAgent
)


class ScientificAgentTests(unittest.TestCase):

    CORRECT = "4 * pi**2 * r**3 / T**2"

    WRONG = "pi**2 * r**3 / T**2"

    def observations(self, noise=0):

        rng = random.Random(42)
        mu = 4e14

        return [
            {
                "radius": radius,
                "period": (
                    2 * math.pi
                    * math.sqrt(radius**3 / mu)
                    * math.exp(
                        rng.gauss(
                            -noise**2 / 2,
                            noise
                        )
                    )
                )
            }
            for radius in (7e6, 10e6, 15e6)
        ]

    def agent(self, noise=0, max_attempts=5):

        return IntegratedScientificAgent(
            observations=self.observations(noise),
            noise=noise,
            max_attempts=max_attempts
        )

    def test_clean_success(self):

        agent = self.agent()

        result = agent.propose(self.CORRECT)

        self.assertEqual(
            result["status"],
            "consistent"
        )

    def test_clean_parameter_accuracy(self):

        agent = self.agent()

        agent.propose(self.CORRECT)

        parameter = agent.submission()["submit"]

        self.assertAlmostEqual(
            parameter / 4e14,
            1.0,
            places=12
        )

    def test_wrong_equation(self):

        agent = self.agent()

        result = agent.propose(self.WRONG)

        self.assertEqual(
            result["status"],
            "rejected"
        )

    def test_scientific_revision(self):

        agent = self.agent()

        agent.propose(self.WRONG)

        result = agent.propose(self.CORRECT)

        self.assertEqual(
            result["status"],
            "consistent"
        )

        self.assertEqual(
            result["attempt"],
            2
        )

    def test_duplicate_rejection(self):

        agent = self.agent()

        agent.propose(self.WRONG)

        result = agent.propose(self.WRONG)

        self.assertEqual(
            result["status"],
            "duplicate"
        )

    def test_one_percent_noise(self):

        agent = self.agent(0.01)

        result = agent.propose(self.CORRECT)

        self.assertEqual(
            result["status"],
            "consistent"
        )

    def test_five_percent_noise(self):

        agent = self.agent(0.05)

        result = agent.propose(self.CORRECT)

        self.assertEqual(
            result["status"],
            "consistent"
        )

    def test_uncertainty_interval(self):

        agent = self.agent(0.05)

        result = agent.propose(self.CORRECT)

        estimation = result["estimation"]

        lower, upper = estimation[
            "nominal_confidence_interval_95"
        ]

        self.assertLess(
            lower,
            estimation["parameter"]
        )

        self.assertGreater(
            upper,
            estimation["parameter"]
        )

    def test_bias_correction(self):

        agent = self.agent(0.05)

        result = agent.estimate_parameter(
            [4e14, 4e14, 4e14]
        )

        expected = 4e14 * math.exp(
            -0.05**2
        )

        self.assertAlmostEqual(
            result["parameter"] / expected,
            1.0,
            places=12
        )

    def test_no_unverified_submission(self):

        agent = self.agent()

        agent.propose(self.WRONG)

        self.assertIsNone(
            agent.submission()
        )

    def test_budget_exhaustion(self):

        agent = self.agent(
            max_attempts=1
        )

        agent.propose(self.WRONG)

        result = agent.propose(self.CORRECT)

        self.assertEqual(
            result["status"],
            "budget_exhausted"
        )

    def test_verified_candidate_protection(self):

        agent = self.agent()

        agent.propose(self.CORRECT)

        result = agent.propose(self.WRONG)

        self.assertEqual(
            result["status"],
            "already_verified"
        )

    def test_invalid_observations(self):

        with self.assertRaises(ValueError):

            IntegratedScientificAgent([])

    def test_unsafe_expression(self):

        agent = self.agent()

        result = agent.propose(
            "__import__('os')"
        )

        self.assertEqual(
            result["status"],
            "invalid_expression"
        )

    def test_negative_parameter(self):

        agent = self.agent()

        result = agent.propose("-1")

        self.assertEqual(
            result["status"],
            "rejected"
        )

        self.assertIsNone(
            agent.submission()
        )


if __name__ == "__main__":
    unittest.main()
