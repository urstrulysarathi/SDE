
import math
from copy import deepcopy

from sde.hypothesis import AdaptiveHypothesisEngine
from sde.noise_verification import (
    NoiseAwareVerificationEngine
)


class IntegratedScientificAgent:

    def __init__(
        self,
        observations,
        noise=0.0,
        max_attempts=5
    ):

        if (
            type(noise) not in (int, float)
            or not math.isfinite(noise)
            or not 0 <= noise <= 0.2
        ):
            raise ValueError("Invalid noise level")

        if (
            not isinstance(observations, (list, tuple))
            or not 3 <= len(observations) <= 64
        ):
            raise ValueError(
                "Expected 3 to 64 observations"
            )

        self.noise = noise
        self._observations = []
        self._samples = []
        self._verified = None

        for observation in observations:

            if not isinstance(observation, dict):
                raise ValueError("Invalid observation")

            radius = observation.get("radius")
            period = observation.get("period")

            if (
                type(radius) not in (int, float)
                or not 7e6 <= radius <= 2e7
                or type(period) not in (int, float)
                or not 0 < period <= 1e100
            ):
                raise ValueError(
                    "Invalid orbital observation"
                )

            self._observations.append({
                "inputs": [radius],
                "output": period
            })

            self._samples.append({
                "r": radius,
                "T": period,
                "radius_m": radius,
                "period_s": period
            })

        self.hypotheses = AdaptiveHypothesisEngine(
            max_attempts=max_attempts
        )

        self.verifier = NoiseAwareVerificationEngine()

    @property
    def remaining(self):

        return self.hypotheses.remaining

    def estimate_parameter(self, values):

        if not values:
            raise ValueError("No parameter estimates")

        if any(
            type(value) not in (int, float)
            or not math.isfinite(value)
            or value <= 0
            for value in values
        ):
            raise ValueError(
                "Parameter estimates must be positive"
            )

        n = len(values)

        # Orbital inverse-law estimation:
        # mu is proportional to T**-2.
        #
        # Correct the log-normal measurement bias
        # before aggregating in logarithmic space.

        log_estimate = (
            math.fsum(
                math.log(value)
                for value in values
            ) / n
            - self.noise**2
        )

        parameter = math.exp(log_estimate)

        # Nominal 95% parameter confidence interval.
        # Valid under the assumed orbital inverse law
        # and independent log-normal measurements.

        log_standard_error = (
            2 * self.noise / math.sqrt(n)
        )

        margin = (
            1.959963984540054
            * log_standard_error
        )

        return {
            "parameter": parameter,
            "nominal_confidence_interval_95": [
                math.exp(log_estimate - margin),
                math.exp(log_estimate + margin)
            ],
            "log_standard_error": log_standard_error,
            "observations_used": n,
            "estimation_method":
                "orbital_bias_corrected_geometric_mean"
        }

    def propose(self, expression):

        if self._verified is not None:

            return {
                "status": "already_verified",
                "candidate": deepcopy(self._verified)
            }

        candidate = self.hypotheses.propose(
            expression,
            self._samples
        )

        if candidate["status"] != "candidate":

            return candidate

        try:

            estimation = self.estimate_parameter(
                candidate["values"]
            )

            parameter = estimation["parameter"]

            verification = self.verifier.verify(
                domain="orbital",
                parameter=parameter,
                observations=self._observations,
                noise=self.noise
            )

        except (ValueError, TypeError, ArithmeticError) as error:

            estimation = None

            verification = {
                "status": "rejected",
                "reason": str(error)
            }

        # AHE accepts three verification outcomes.
        # Preserve any unexpected outcome in the trace.

        recorded_verification = deepcopy(verification)

        if recorded_verification["status"] not in {
            "consistent",
            "inconsistent",
            "rejected"
        }:

            recorded_verification = {
                "status": "rejected",
                "reason": verification.get(
                    "reason",
                    "Verification incomplete"
                ),
                "original_outcome": verification
            }

        self.hypotheses.record_verification(
            recorded_verification
        )

        result = {
            "status": verification["status"],
            "expression": expression,
            "attempt": candidate["attempt"],
            "individual_estimates": candidate["values"],
            "estimation": estimation,
            "verification": verification,
            "remaining_attempts": self.remaining
        }

        if verification["status"] == "consistent":

            self._verified = deepcopy(result)

        return result

    def submission(self):

        if self._verified is None:

            return None

        return {
            "submit": self._verified[
                "estimation"
            ]["parameter"]
        }

    def feedback(self):

        return {
            "hypothesis_memory":
                self.hypotheses.feedback(),

            "noise": self.noise,

            "observations":
                deepcopy(self._observations),

            "verified_candidate":
                deepcopy(self._verified),

            "instruction": (
                "Infer the gravitational parameter "
                "from the observations. "
                "Use r for orbital radius and T "
                "for measured orbital period. "
                "Use Python mathematical syntax. "
                "Review previous rejection reasons. "
                "Do not repeat rejected equations. "
                "Do not assume Earth's parameter."
            )
        }

    def summary(self):

        return {
            "domain": "orbital",
            "noise": self.noise,
            "observations": len(self._observations),
            "hypotheses": self.hypotheses.summary(),
            "verified": self._verified is not None,
            "submission": self.submission()
        }
