
import math

from sde.physical import DOMAINS


class NoiseAwareVerificationEngine:

    def __init__(
        self,
        alpha=0.05,
        clean_tolerance=1e-8,
        min_observations=3
    ):

        if (
            type(alpha) not in (int, float)
            or not 0 < alpha < 1
        ):
            raise ValueError("Invalid significance level")

        if (
            type(clean_tolerance) not in (int, float)
            or not math.isfinite(clean_tolerance)
            or not 0 < clean_tolerance <= 1e-3
        ):
            raise ValueError("Invalid clean tolerance")

        if (
            type(min_observations) is not int
            or not 2 <= min_observations <= 64
        ):
            raise ValueError("Invalid observation minimum")

        self.alpha = alpha
        self.clean_tolerance = clean_tolerance
        self.min_observations = min_observations

    @staticmethod
    def valid_number(value):

        return (
            type(value) in (int, float)
            and abs(value) <= 1e100
            and math.isfinite(value)
        )

    @staticmethod
    def reject(reason):

        return {
            "status": "rejected",
            "reason": reason
        }

    def discrepancy_limit(self, n):

        # Laurent-Massart upper-tail bound
        # for a chi-square variable.

        if type(n) is not int or n < 1:
            raise ValueError("Invalid sample count")

        x = -math.log(self.alpha)

        return (
            n
            + 2 * math.sqrt(n * x)
            + 2 * x
        )

    def measurement_interval(
        self,
        predicted,
        noise
    ):

        if (
            not self.valid_number(predicted)
            or predicted <= 0
            or not self.valid_number(noise)
            or not 0 <= noise <= 0.2
        ):
            raise ValueError("Invalid measurement model")

        # Central 95% log-normal interval.

        bias = -noise**2 / 2
        z = 1.959963984540054

        return [
            predicted * math.exp(bias - z * noise),
            predicted * math.exp(bias + z * noise)
        ]

    def verify(
        self,
        domain,
        parameter,
        observations,
        noise
    ):

        if (
            not isinstance(domain, str)
            or domain not in DOMAINS
        ):
            return self.reject("Unknown physical domain")

        spec = DOMAINS[domain]

        if (
            not self.valid_number(noise)
            or not 0 <= noise <= 0.2
        ):
            return self.reject("Invalid noise level")

        if not self.valid_number(parameter):
            return self.reject("Invalid parameter")

        lower, upper = spec.bounds

        if not lower <= parameter <= upper:

            return {
                "status": "rejected",
                "reason": "Parameter outside permitted bounds",
                "bounds": [lower, upper]
            }

        if (
            not isinstance(observations, (list, tuple))
            or len(observations) > 64
        ):
            return self.reject("Invalid observation set")

        predictions = []
        relative_errors = []
        log_errors = []
        standardized_errors = []

        for observation in observations:

            if not isinstance(observation, dict):
                return self.reject("Invalid observation")

            inputs = observation.get("inputs")
            measured = observation.get("output")

            if (
                not isinstance(inputs, (list, tuple))
                or len(inputs) != len(spec.inputs)
            ):
                return self.reject("Invalid input dimensions")

            for value, (_, lo, hi) in zip(
                inputs, spec.inputs
            ):

                if (
                    not self.valid_number(value)
                    or not lo <= value <= hi
                ):
                    return self.reject(
                        "Input outside permitted bounds"
                    )

            if (
                not self.valid_number(measured)
                or measured <= 0
            ):
                return self.reject("Invalid measurement")

            try:

                predicted = spec.formula(
                    tuple(inputs),
                    parameter
                )

                if (
                    not self.valid_number(predicted)
                    or predicted <= 0
                ):
                    return self.reject(
                        "Invalid predicted measurement"
                    )

                relative_error = (
                    predicted - measured
                ) / measured

                if not math.isfinite(relative_error):
                    return self.reject("Nonfinite relative residual")

                log_error = (
                    math.log(measured)
                    - math.log(predicted)
                    + noise**2 / 2
                )

                relative_errors.append(relative_error)
                log_errors.append(log_error)

                z = None

                if noise > 0:

                    z = log_error / noise

                    if not math.isfinite(z):
                        return self.reject(
                            "Nonfinite standardized residual"
                        )

                    standardized_errors.append(z)

                predictions.append({
                    "inputs": list(inputs),
                    "measured": measured,
                    "predicted": predicted,
                    "relative_error": relative_error,
                    "log_residual": log_error,
                    "standardized_residual": z,
                    "measurement_interval_95":
                        self.measurement_interval(
                            predicted,
                            noise
                        )
                })

            except (ValueError, ArithmeticError):

                return self.reject(
                    "Numerical verification failure"
                )

        n = len(predictions)

        if n < self.min_observations:

            return {
                "status": "insufficient_evidence",
                "reason": "More observations required",
                "observations_checked": n,
                "additional_observations_required":
                    self.min_observations - n
            }

        try:
            relative_rmse = math.hypot(*relative_errors) / math.sqrt(n)
            log_rmse = math.hypot(*log_errors) / math.sqrt(n)
            if not all(map(math.isfinite, (relative_rmse, log_rmse))):
                return self.reject("Nonfinite residual statistic")
        except ArithmeticError:
            return self.reject("Residual statistic overflow")

        if noise == 0:

            statistic = log_rmse
            threshold = self.clean_tolerance
            method = "deterministic_log_residual"

        else:

            try:

                statistic = math.fsum(
                    z**2 for z in standardized_errors
                )

            except ArithmeticError:

                return self.reject(
                    "Residual statistic overflow"
                )

            if not math.isfinite(statistic):
                return self.reject("Nonfinite residual statistic")

            threshold = self.discrepancy_limit(n)
            method = "lognormal_chi_square_bound"

        consistent = statistic <= threshold

        return {
            "status": (
                "consistent"
                if consistent
                else "inconsistent"
            ),
            "domain": domain,
            "noise": noise,
            "method": method,
            "alpha": self.alpha,
            "observations_checked": n,
            "relative_rmse": relative_rmse,
            "log_rmse": log_rmse,
            "statistic": statistic,
            "threshold": threshold,
            "predictions": predictions,
            "recommendation": (
                "Hypothesis is compatible with "
                "the declared measurement model"
                if consistent
                else
                "Discrepancy exceeds the declared "
                "measurement uncertainty. Review the "
                "hypothesis or collect more evidence."
            )
        }
