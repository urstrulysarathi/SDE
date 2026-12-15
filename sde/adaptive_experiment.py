
import math


class AdaptiveExperimentController:

    REVISION_STATUSES = {
        "invalid_expression",
        "duplicate",
        "numerical_duplicate",
        "inconsistent"
    }

    def __init__(
        self,
        min_experiments=3,
        max_experiments=12,
        target_relative_uncertainty=0.10
    ):

        if (
            type(min_experiments) is not int
            or type(max_experiments) is not int
            or not 3 <= min_experiments
                <= max_experiments <= 64
        ):
            raise ValueError(
                "Invalid experiment budget"
            )

        if (
            type(target_relative_uncertainty)
                not in (int, float)
            or not math.isfinite(
                target_relative_uncertainty
            )
            or not 0 < target_relative_uncertainty <= 1
        ):
            raise ValueError(
                "Invalid uncertainty target"
            )

        self.min_experiments = min_experiments
        self.max_experiments = max_experiments

        self.target_relative_uncertainty = (
            target_relative_uncertainty
        )

    @staticmethod
    def valid_number(value):

        return (
            type(value) in (int, float)
            and abs(value) <= 1e100
            and math.isfinite(value)
        )

    def decide(
        self,
        result,
        experiments_used,
        revisions_remaining,
        bounds
    ):

        if (
            type(experiments_used) is not int
            or not 0 <= experiments_used
                <= self.max_experiments
        ):
            raise ValueError(
                "Invalid experiment count"
            )

        if (
            type(revisions_remaining) is not int
            or not 0 <= revisions_remaining <= 100
        ):
            raise ValueError(
                "Invalid revision count"
            )

        if (
            not isinstance(bounds, (list, tuple))
            or len(bounds) != 2
            or not all(
                self.valid_number(x)
                for x in bounds
            )
            or not 0 < bounds[0] < bounds[1]
        ):
            raise ValueError(
                "Invalid parameter bounds"
            )

        if not isinstance(result, dict):

            raise ValueError(
                "Invalid hypothesis result"
            )

        remaining = (
            self.max_experiments
            - experiments_used
        )

        lower_bound, upper_bound = bounds

        def action(name, reason, **details):

            return {
                "action": name,
                "reason": reason,
                "experiments_remaining": remaining,
                "revisions_remaining":
                    revisions_remaining,
                **details
            }

        def experiment_or_abstain(reason):

            if remaining > 0:

                return action(
                    "experiment",
                    reason
                )

            return action(
                "abstain",
                "Experiment budget exhausted: "
                + reason
            )

        def revise_or_abstain(reason):

            if revisions_remaining > 0:

                return action(
                    "revise",
                    reason
                )

            return action(
                "abstain",
                "Revision budget exhausted: "
                + reason
            )

        if experiments_used < self.min_experiments:

            return experiment_or_abstain(
                "Minimum observation count not reached"
            )

        status = result.get("status")

        if status == "insufficient_evidence":

            return experiment_or_abstain(
                "Additional observations required"
            )

        if status in self.REVISION_STATUSES:

            return revise_or_abstain(
                result.get(
                    "reason",
                    "Hypothesis requires revision"
                )
            )

        if status == "budget_exhausted":

            return action(
                "abstain",
                "Hypothesis budget exhausted"
            )

        if status not in {
            "consistent",
            "rejected"
        }:

            return action(
                "abstain",
                "Unsupported verification outcome"
            )

        estimation = result.get("estimation")

        if not isinstance(estimation, dict):

            return revise_or_abstain(
                "No valid parameter estimation"
            )

        parameter = estimation.get("parameter")

        interval = estimation.get(
            "nominal_confidence_interval_95"
        )

        if (
            not self.valid_number(parameter)
            or parameter <= 0
            or not isinstance(interval, (list, tuple))
            or len(interval) != 2
            or not all(
                self.valid_number(x)
                for x in interval
            )
        ):

            return revise_or_abstain(
                "Invalid parameter uncertainty"
            )

        lower, upper = interval

        if not 0 < lower <= parameter <= upper:

            return revise_or_abstain(
                "Malformed uncertainty interval"
            )

        uncertainty = max(
            (parameter - lower) / parameter,
            (upper - parameter) / parameter
        )

        overlaps_bounds = (
            lower <= upper_bound
            and upper >= lower_bound
        )

        inside_bounds = (
            lower_bound <= parameter <= upper_bound
        )

        # Boundary-aware investigation:
        # distinguish a potentially noisy estimate
        # from a clearly incompatible hypothesis.

        if not inside_bounds:

            if overlaps_bounds:

                return experiment_or_abstain(
                    "Uncertainty interval overlaps "
                    "permitted parameter bounds"
                )

            return revise_or_abstain(
                "Parameter and uncertainty interval "
                "are outside permitted bounds"
            )

        if status == "rejected":

            return revise_or_abstain(
                "Candidate rejected by verifier"
            )

        # A consistent hypothesis can still have
        # excessive parameter uncertainty.

        if uncertainty > (
            self.target_relative_uncertainty
        ):

            return experiment_or_abstain(
                "Parameter uncertainty exceeds target"
            )

        return action(
            "submit",
            "Candidate is consistent and meets "
            "the configured precision target",
            parameter=parameter,
            relative_uncertainty=uncertainty,
            confidence_interval=[lower, upper]
        )
