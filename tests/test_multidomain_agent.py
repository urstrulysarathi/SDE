
import math
import random
import unittest

from sde.physical import DOMAINS

from sde.multidomain_agent import (
    MultiDomainScientificAgent
)


class MultiDomainAgentTests(unittest.TestCase):

    PARAMETERS = {
        "orbital": 4e14,
        "mechanics": 3.0,
        "thermodynamics": 700.0,
        "kinetics": 0.05
    }

    EXPRESSIONS = {
        "orbital": "mu = 4*pi**2*r**3/T**2",
        "mechanics": "m = F/a",
        "thermodynamics": "c = Q/(m*dT)",
        "kinetics": "k = log(A0/A)/t"
    }

    def observations(self, domain, noise=0):

        spec = DOMAINS[domain]
        parameter = self.PARAMETERS[domain]

        rng = random.Random(42)

        observations = []

        for fraction in [0.5, 0.7, 0.9]:

            inputs = [
                lo + fraction * (hi - lo)
                for _, lo, hi in spec.inputs
            ]

            measured = spec.formula(
                tuple(inputs),
                parameter
            )

            measured *= math.exp(
                rng.gauss(
                    -noise**2 / 2,
                    noise
                )
            )

            observations.append({
                "inputs": inputs,
                "output": measured
            })

        return observations

    def agent(
        self,
        domain,
        noise=0,
        max_attempts=5
    ):

        return MultiDomainScientificAgent(
            domain=domain,
            observations=self.observations(
                domain,
                noise
            ),
            noise=noise,
            max_attempts=max_attempts
        )

    def assert_clean(self, domain):

        agent = self.agent(domain)

        result = agent.propose(
            self.EXPRESSIONS[domain]
        )

        self.assertEqual(
            result["status"],
            "consistent"
        )

        self.assertAlmostEqual(
            result["estimation"]["parameter"]
            / self.PARAMETERS[domain],
            1,
            places=10
        )

    def assert_noisy(self, domain, noise):

        agent = self.agent(domain, noise)

        result = agent.propose(
            self.EXPRESSIONS[domain]
        )

        self.assertEqual(
            result["status"],
            "consistent"
        )

        self.assertIsNotNone(
            agent.submission()
        )

    def test_orbital_clean(self):

        self.assert_clean("orbital")

    def test_mechanics_clean(self):

        self.assert_clean("mechanics")

    def test_thermal_clean(self):

        self.assert_clean("thermodynamics")

    def test_kinetics_clean(self):

        self.assert_clean("kinetics")

    def test_orbital_noise(self):

        self.assert_noisy("orbital", 0.05)

    def test_mechanics_noise(self):

        self.assert_noisy("mechanics", 0.05)

    def test_thermal_noise(self):

        self.assert_noisy("thermodynamics", 0.05)

    def test_kinetics_noise(self):

        self.assert_noisy("kinetics", 0.05)

    def test_mechanics_full_names(self):

        agent = self.agent("mechanics")

        result = agent.propose(
            "mass_kg = force_N / acceleration_m_s2"
        )

        self.assertEqual(
            result["status"],
            "consistent"
        )

    def test_thermal_full_names(self):

        agent = self.agent("thermodynamics")

        result = agent.propose(
            "specific_heat_J_kg_K = "
            "heat_J / (mass_kg * temperature_change_K)"
        )

        self.assertEqual(
            result["status"],
            "consistent"
        )

    def test_kinetics_full_names(self):

        agent = self.agent("kinetics")

        result = agent.propose(
            "rate_s_inverse = "
            "log(initial_mol_L / concentration_mol_L)"
            " / time_s"
        )

        self.assertEqual(
            result["status"],
            "consistent"
        )

    def test_wrong_hypothesis(self):

        agent = self.agent("mechanics")

        result = agent.propose("F*a")

        self.assertIn(
            result["status"],
            {"rejected", "inconsistent"}
        )

        self.assertIsNone(
            agent.submission()
        )

    def test_scientific_revision(self):

        agent = self.agent("mechanics")

        agent.propose("F*a")

        result = agent.propose("F/a")

        self.assertEqual(
            result["status"],
            "consistent"
        )

        self.assertEqual(
            result["attempt"],
            2
        )

    def test_duplicate_hypothesis(self):

        agent = self.agent("mechanics")

        agent.propose("F*a")

        result = agent.propose("m = F*a")

        self.assertEqual(
            result["status"],
            "duplicate"
        )

    def test_unsafe_expression(self):

        agent = self.agent("mechanics")

        result = agent.propose(
            "__import__('os')"
        )

        self.assertEqual(
            result["status"],
            "invalid_expression"
        )

    def test_unknown_variable(self):

        agent = self.agent("kinetics")

        result = agent.propose(
            "unknown_variable"
        )

        self.assertEqual(
            result["status"],
            "invalid_expression"
        )

    def test_budget_exhaustion(self):

        agent = self.agent(
            "mechanics",
            max_attempts=1
        )

        agent.propose("F*a")

        result = agent.propose("F/a")

        self.assertEqual(
            result["status"],
            "budget_exhausted"
        )

    def test_verified_protection(self):

        agent = self.agent("mechanics")

        agent.propose("F/a")

        original = agent.submission()

        result = agent.propose("F*a")

        self.assertEqual(
            result["status"],
            "already_verified"
        )

        self.assertEqual(
            agent.submission(),
            original
        )

    def test_feedback_domain(self):

        agent = self.agent("kinetics")

        feedback = agent.feedback()

        self.assertEqual(
            feedback["domain"],
            "kinetics"
        )

        self.assertIn(
            "A0",
            feedback["allowed_variables"]
        )

        self.assertEqual(
            feedback["target_parameter"],
            "rate_s_inverse"
        )

    def test_invalid_domain(self):

        with self.assertRaises(ValueError):

            MultiDomainScientificAgent(
                domain="unknown",
                observations=[]
            )


if __name__ == "__main__":

    unittest.main()
