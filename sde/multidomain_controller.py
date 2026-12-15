from sde.adaptive_experiment import (
    AdaptiveExperimentController
)


class MultiDomainExperimentController(
    AdaptiveExperimentController
):

    def decide(
        self,
        result,
        experiments_used,
        revisions_remaining,
        bounds
    ):

        decision = super().decide(
            result,
            experiments_used,
            revisions_remaining,
            bounds
        )

        if result.get("status") not in {
            "consistent",
            "rejected"
        }:

            return decision

        estimation = result.get("estimation")

        if not isinstance(estimation, dict):

            return decision

        parameter = estimation.get("parameter")

        interval = estimation.get(
            "nominal_confidence_interval_95"
        )

        if (
            not self.valid_number(parameter)
            or not isinstance(interval, (list, tuple))
            or len(interval) != 2
            or not all(
                self.valid_number(value)
                for value in interval
            )
        ):

            return decision

        lower, upper = interval

        if not lower <= parameter <= upper:

            return decision

        if lower <= 0:

            overlaps = (
                lower <= bounds[1]
                and upper >= bounds[0]
            )

            if overlaps:

                remaining = (
                    self.max_experiments
                    - experiments_used
                )

                return {
                    "action": (
                        "experiment"
                        if remaining > 0
                        else "abstain"
                    ),
                    "reason": (
                        "Parameter uncertainty crosses "
                        "zero but overlaps physical bounds"
                    ),
                    "experiments_remaining": remaining,
                    "revisions_remaining":
                        revisions_remaining
                }

        if lower <= 0 and not overlaps:
            return {
                "action": "revise" if revisions_remaining > 0 else "abstain",
                "reason": "Parameter and uncertainty interval are outside permitted physical bounds",
                "experiments_remaining": self.max_experiments - experiments_used,
                "revisions_remaining": revisions_remaining,
            }

        return decision