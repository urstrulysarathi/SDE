
import math

from sde.domain_registry import (
    ScientificDomainRegistry
)


class ScientificParameterEstimator:

    Z95 = 1.959963984540054

    INVERSE_EXPONENTS = {
        "orbital": 2.0,
        "mechanics": 1.0,
        "thermodynamics": 1.0
    }

    def __init__(self):

        self.registry = ScientificDomainRegistry()

    def estimate(
        self,
        domain,
        values,
        observations,
        noise=0.0
    ):

        self.registry.get(domain)

        if (
            not self.registry.valid_number(noise)
            or not 0 <= noise <= 0.2
        ):

            raise ValueError(
                "Invalid noise level"
            )

        prepared = self.registry.prepare(
            domain,
            observations
        )

        observations = prepared["observations"]

        if (
            not isinstance(values, (list, tuple))
            or len(values) != len(observations)
        ):

            raise ValueError(
                "Parameter estimate count mismatch"
            )

        if not all(
            self.registry.valid_number(value)
            for value in values
        ):

            raise ValueError(
                "Invalid parameter estimate"
            )

        if domain == "kinetics":

            return self.estimate_kinetics(
                values,
                observations,
                noise
            )

        return self.estimate_geometric(
            domain,
            values,
            noise
        )

    def estimate_geometric(
        self,
        domain,
        values,
        noise
    ):

        if any(value <= 0 for value in values):

            raise ValueError(
                "Parameter estimates must be positive"
            )

        n = len(values)

        exponent = self.INVERSE_EXPONENTS[domain]

        log_estimate = (
            math.fsum(
                math.log(value)
                for value in values
            ) / n
            - exponent * noise**2 / 2
        )

        parameter = math.exp(log_estimate)

        log_standard_error = (
            exponent * noise / math.sqrt(n)
        )

        margin = (
            self.Z95 * log_standard_error
        )

        lower = math.exp(
            log_estimate - margin
        )

        upper = math.exp(
            log_estimate + margin
        )

        return self.build_result(
            parameter=parameter,
            lower=lower,
            upper=upper,
            observations_used=n,
            method=(
                domain
                + "_bias_corrected_geometric_mean"
            ),
            uncertainty={
                "log_standard_error":
                    log_standard_error
            }
        )

    def estimate_kinetics(
        self,
        values,
        observations,
        noise
    ):

        times = [
            observation["inputs"][0]
            for observation in observations
        ]

        # Under first-order kinetics, the
        # variance of an individual rate estimate
        # is proportional to 1 / time**2.

        weights = [
            time**2
            for time in times
        ]

        corrected = [
            value - noise**2 / (2 * time)
            for value, time in zip(
                values,
                times
            )
        ]

        total_weight = math.fsum(weights)

        parameter = (
            math.fsum(
                weight * value
                for weight, value in zip(
                    weights,
                    corrected
                )
            )
            / total_weight
        )

        standard_error = (
            noise / math.sqrt(total_weight)
        )

        margin = self.Z95 * standard_error

        return self.build_result(
            parameter=parameter,
            lower=parameter - margin,
            upper=parameter + margin,
            observations_used=len(values),
            method=(
                "kinetics_bias_corrected_"
                "time_weighted_mean"
            ),
            uncertainty={
                "standard_error": standard_error,
                "total_time_squared": total_weight
            }
        )

    def build_result(
        self,
        parameter,
        lower,
        upper,
        observations_used,
        method,
        uncertainty
    ):

        if not all(
            self.registry.valid_number(value)
            for value in (
                parameter,
                lower,
                upper
            )
        ):

            raise ValueError(
                "Nonfinite estimation result"
            )

        if not lower <= parameter <= upper:

            raise ValueError(
                "Malformed uncertainty interval"
            )

        relative_uncertainty = None

        if parameter > 0:

            relative_uncertainty = max(
                parameter - lower,
                upper - parameter
            ) / parameter

            if not math.isfinite(
                relative_uncertainty
            ):

                relative_uncertainty = None

        return {
            "parameter": parameter,
            "nominal_confidence_interval_95": [
                lower,
                upper
            ],
            "relative_uncertainty":
                relative_uncertainty,
            "observations_used":
                observations_used,
            "estimation_method": method,
            **uncertainty
        }
