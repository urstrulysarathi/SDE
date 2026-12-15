
import unittest

from sde.multidomain_controller import (
    MultiDomainExperimentController
)


class MultiDomainControllerTests(
    unittest.TestCase
):

    def setUp(self):

        self.controller = (
            MultiDomainExperimentController()
        )

    def decide(
        self,
        parameter,
        interval,
        used=3,
        status="consistent"
    ):

        return self.controller.decide(
            result={
                "status": status,
                "estimation": {
                    "parameter": parameter,
                    "nominal_confidence_interval_95":
                        interval
                }
            },
            experiments_used=used,
            revisions_remaining=4,
            bounds=[0.01, 0.1]
        )

    def test_valid_submission(self):

        result = self.decide(
            0.05,
            [0.048, 0.052]
        )

        self.assertEqual(
            result["action"],
            "submit"
        )

    def test_cross_zero(self):

        result = self.decide(
            0.02,
            [-0.01, 0.05]
        )

        self.assertEqual(
            result["action"],
            "experiment"
        )

    def test_negative_estimate_overlap(self):

        result = self.decide(
            -0.005,
            [-0.03, 0.025],
            status="rejected"
        )

        self.assertEqual(
            result["action"],
            "experiment"
        )

    def test_no_physical_overlap(self):

        result = self.decide(
            -0.05,
            [-0.08, -0.02],
            status="rejected"
        )

        self.assertEqual(
            result["action"],
            "revise"
        )

    def test_budget_exhaustion(self):

        result = self.decide(
            0.02,
            [-0.01, 0.05],
            used=12
        )

        self.assertEqual(
            result["action"],
            "abstain"
        )

    def test_high_uncertainty(self):

        result = self.decide(
            0.05,
            [0.03, 0.07]
        )

        self.assertEqual(
            result["action"],
            "experiment"
        )


if __name__ == "__main__":

    unittest.main()
