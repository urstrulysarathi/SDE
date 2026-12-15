
import math


class ScientificVerifier:

    def __init__(self, tolerance=0.01):
        if not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("Invalid tolerance")

        self.tolerance = tolerance

    def verify(self, parameter, observations, bounds):

        if type(parameter) not in (int, float):
            return {
                "status": "rejected",
                "reason": "Parameter must be numerical"
            }

        if not math.isfinite(parameter):
            return {
                "status": "rejected",
                "reason": "Parameter must be finite"
            }

        lower, upper = bounds

        if not lower <= parameter <= upper:
            return {
                "status": "rejected",
                "reason": "Parameter outside permitted bounds",
                "bounds": [lower, upper]
            }

        if parameter <= 0:
            return {
                "status": "rejected",
                "reason": "Parameter must be positive"
            }

        if not observations:
            return {
                "status": "rejected",
                "reason": "No experimental evidence"
            }

        residuals = []
        predictions = []

        for observation in observations:

            radius = observation["radius"]
            measured = observation["period"]

            if (
                not math.isfinite(radius)
                or not math.isfinite(measured)
                or radius <= 0
                or measured <= 0
            ):
                return {
                    "status": "rejected",
                    "reason": "Invalid observation"
                }

            predicted = (
                2 * math.pi
                * math.sqrt(radius ** 3 / parameter)
            )

            relative_error = (
                (predicted - measured) / measured
            )

            residuals.append(relative_error)

            predictions.append({
                "radius": radius,
                "measured_period": measured,
                "predicted_period": predicted,
                "relative_error": relative_error
            })

        relative_rmse = math.sqrt(
            sum(error ** 2 for error in residuals)
            / len(residuals)
        )

        consistent = relative_rmse <= self.tolerance

        return {
            "status": (
                "consistent"
                if consistent
                else "inconsistent"
            ),
            "relative_rmse": relative_rmse,
            "tolerance": self.tolerance,
            "observations_checked": len(observations),
            "predictions": predictions,
            "recommendation": (
                "Hypothesis agrees with observations"
                if consistent
                else "Revise the equation or parameter"
            )
        }
