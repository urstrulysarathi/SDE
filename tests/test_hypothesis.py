
import unittest

from sde.hypothesis import AdaptiveHypothesisEngine


class HypothesisTests(unittest.TestCase):

    def setUp(self):

        self.engine = AdaptiveHypothesisEngine(
            max_attempts=5
        )

        self.samples = [
            {"x": 2},
            {"x": 4},
            {"x": 8}
        ]

    def reject(self):

        self.engine.record_verification({
            "status": "rejected",
            "reason": "Outside permitted bounds"
        })

    def test_initial_budget(self):

        self.assertEqual(
            self.engine.remaining, 5
        )

    def test_candidate(self):

        result = self.engine.propose(
            "x * 2", self.samples
        )

        self.assertEqual(
            result["status"], "candidate"
        )

    def test_values(self):

        result = self.engine.propose(
            "x * 2", self.samples
        )

        self.assertEqual(
            result["values"], [4, 8, 16]
        )

    def test_parameter_mean(self):

        result = self.engine.propose(
            "x * 2", self.samples
        )

        self.assertAlmostEqual(
            result["parameter"], 28 / 3
        )

    def test_budget_consumption(self):

        self.engine.propose(
            "x", self.samples
        )

        self.assertEqual(
            self.engine.remaining, 4
        )

    def test_duplicate(self):

        self.engine.propose(
            "x * 2", self.samples
        )

        self.reject()

        result = self.engine.propose(
            "x * 2", self.samples
        )

        self.assertEqual(
            result["status"], "duplicate"
        )

    def test_assignment_duplicate(self):

        self.engine.propose(
            "mu = x * 2", self.samples
        )

        self.reject()

        result = self.engine.propose(
            "x*2", self.samples
        )

        self.assertEqual(
            result["status"], "duplicate"
        )

    def test_numerical_duplicate(self):

        self.engine.propose(
            "x * 2", self.samples
        )

        self.reject()

        result = self.engine.propose(
            "x + x", self.samples
        )

        self.assertEqual(
            result["status"],
            "numerical_duplicate"
        )

    def test_new_hypothesis(self):

        self.engine.propose(
            "x * 2", self.samples
        )

        self.reject()

        result = self.engine.propose(
            "x * 3", self.samples
        )

        self.assertEqual(
            result["status"], "candidate"
        )

    def test_invalid_expression(self):

        result = self.engine.propose(
            "x +", self.samples
        )

        self.assertEqual(
            result["status"],
            "invalid_expression"
        )

    def test_unsafe_expression(self):

        result = self.engine.propose(
            "__import__('os')",
            self.samples
        )

        self.assertEqual(
            result["status"],
            "invalid_expression"
        )

    def test_empty_samples(self):

        result = self.engine.propose(
            "x", []
        )

        self.assertEqual(
            result["status"],
            "invalid_expression"
        )

    def test_budget_exhaustion(self):

        engine = AdaptiveHypothesisEngine(
            max_attempts=1
        )

        engine.propose(
            "x", self.samples
        )

        engine.record_verification({
            "status": "rejected"
        })

        result = engine.propose(
            "x * 2", self.samples
        )

        self.assertEqual(
            result["status"],
            "budget_exhausted"
        )

    def test_verification_success(self):

        self.engine.propose(
            "x", self.samples
        )

        self.engine.record_verification({
            "status": "consistent"
        })

        self.assertTrue(
            self.engine.summary()["verified"]
        )

    def test_rejection_feedback(self):

        self.engine.propose(
            "x", self.samples
        )

        self.reject()

        feedback = self.engine.feedback()

        self.assertEqual(
            feedback["previous_hypotheses"][0]["reason"],
            "Outside permitted bounds"
        )

    def test_history_protection(self):

        self.engine.propose(
            "x", self.samples
        )

        history = self.engine.history

        history.clear()

        self.assertEqual(
            len(self.engine.history), 1
        )

    def test_reset(self):

        self.engine.propose(
            "x", self.samples
        )

        self.engine.reset()

        self.assertEqual(
            self.engine.remaining, 5
        )

        self.assertEqual(
            self.engine.history, []
        )

    def test_invalid_budget(self):

        with self.assertRaises(ValueError):

            AdaptiveHypothesisEngine(
                max_attempts=0
            )

    def test_pending_verification(self):

        self.engine.propose(
            "x", self.samples
        )

        result = self.engine.propose(
            "x * 2", self.samples
        )

        self.assertEqual(
            result["status"],
            "pending_verification"
        )

    def test_changed_samples(self):

        self.engine.propose(
            "x", self.samples
        )

        self.reject()

        result = self.engine.propose(
            "x * 2", [{"x": 10}]
        )

        self.assertEqual(
            result["status"],
            "samples_changed"
        )


if __name__ == "__main__":
    unittest.main()
