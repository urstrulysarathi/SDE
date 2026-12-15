
import unittest

from sde.adaptive_experiment import (
    AdaptiveExperimentController
)


class AdaptiveExperimentTests(unittest.TestCase):

    def setUp(self):

        self.controller = (
            AdaptiveExperimentController()
        )

        self.bounds = [3e14, 5e14]

    def candidate(
        self,
        parameter=4e14,
        lower=3.9e14,
        upper=4.1e14,
        status="consistent"
    ):

        return {
            "status": status,
            "estimation": {
                "parameter": parameter,
                "nominal_confidence_interval_95": [
                    lower,
                    upper
                ]
            }
        }

    def decide(
        self,
        result,
        experiments=3,
        revisions=5
    ):

        return self.controller.decide(
            result=result,
            experiments_used=experiments,
            revisions_remaining=revisions,
            bounds=self.bounds
        )

    def test_valid_submission(self):

        result = self.decide(
            self.candidate()
        )

        self.assertEqual(
            result["action"], "submit"
        )

    def test_submission_parameter(self):

        result = self.decide(
            self.candidate()
        )

        self.assertEqual(
            result["parameter"], 4e14
        )

    def test_minimum_experiments(self):

        result = self.decide(
            self.candidate(),
            experiments=2
        )

        self.assertEqual(
            result["action"], "experiment"
        )

    def test_insufficient_evidence(self):

        result = self.decide({
            "status": "insufficient_evidence"
        })

        self.assertEqual(
            result["action"], "experiment"
        )

    def test_invalid_expression(self):

        result = self.decide({
            "status": "invalid_expression"
        })

        self.assertEqual(
            result["action"], "revise"
        )

    def test_duplicate_hypothesis(self):

        result = self.decide({
            "status": "duplicate"
        })

        self.assertEqual(
            result["action"], "revise"
        )

    def test_numerical_duplicate(self):

        result = self.decide({
            "status": "numerical_duplicate"
        })

        self.assertEqual(
            result["action"], "revise"
        )

    def test_inconsistent_hypothesis(self):

        result = self.decide({
            "status": "inconsistent"
        })

        self.assertEqual(
            result["action"], "revise"
        )

    def test_revision_budget_exhausted(self):

        result = self.decide(
            {"status": "invalid_expression"},
            revisions=0
        )

        self.assertEqual(
            result["action"], "abstain"
        )

    def test_high_uncertainty(self):

        result = self.decide(
            self.candidate(
                lower=3.4e14,
                upper=4.6e14
            )
        )

        self.assertEqual(
            result["action"], "experiment"
        )

    def test_experiment_budget_exhausted(self):

        result = self.decide(
            self.candidate(
                lower=3.4e14,
                upper=4.6e14
            ),
            experiments=12
        )

        self.assertEqual(
            result["action"], "abstain"
        )

    def test_lower_boundary_overlap(self):

        result = self.decide(
            self.candidate(
                parameter=2.99e14,
                lower=2.7e14,
                upper=3.3e14,
                status="rejected"
            )
        )

        self.assertEqual(
            result["action"], "experiment"
        )

    def test_upper_boundary_overlap(self):

        result = self.decide(
            self.candidate(
                parameter=5.01e14,
                lower=4.7e14,
                upper=5.3e14,
                status="rejected"
            )
        )

        self.assertEqual(
            result["action"], "experiment"
        )

    def test_clearly_wrong_parameter(self):

        result = self.decide(
            self.candidate(
                parameter=1e14,
                lower=0.9e14,
                upper=1.1e14,
                status="rejected"
            )
        )

        self.assertEqual(
            result["action"], "revise"
        )

    def test_rejected_inside_bounds(self):

        result = self.decide(
            self.candidate(
                status="rejected"
            )
        )

        self.assertEqual(
            result["action"], "revise"
        )

    def test_invalid_interval(self):

        result = self.decide(
            self.candidate(
                lower=4.5e14,
                upper=3.5e14
            )
        )

        self.assertEqual(
            result["action"], "revise"
        )

    def test_nonfinite_parameter(self):

        result = self.decide(
            self.candidate(
                parameter=float("nan")
            )
        )

        self.assertEqual(
            result["action"], "revise"
        )

    def test_unknown_status(self):

        result = self.decide({
            "status": "unknown"
        })

        self.assertEqual(
            result["action"], "abstain"
        )

    def test_invalid_budget(self):

        with self.assertRaises(ValueError):

            AdaptiveExperimentController(
                min_experiments=5,
                max_experiments=3
            )

    def test_remaining_experiments(self):

        result = self.decide(
            self.candidate(),
            experiments=5
        )

        self.assertEqual(
            result["experiments_remaining"], 7
        )


if __name__ == "__main__":
    unittest.main()
