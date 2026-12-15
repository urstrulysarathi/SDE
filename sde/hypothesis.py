
import math
from copy import deepcopy

from sde.expression import ScientificExpressionEngine


class AdaptiveHypothesisEngine:

    def __init__(
        self,
        max_attempts=5,
        relative_tolerance=1e-9
    ):

        if (
            type(max_attempts) is not int
            or not 1 <= max_attempts <= 100
        ):
            raise ValueError("Invalid attempt budget")

        if (
            type(relative_tolerance) not in (int, float)
            or not math.isfinite(relative_tolerance)
            or not 0 <= relative_tolerance <= 1e-3
        ):
            raise ValueError("Invalid tolerance")

        self.max_attempts = max_attempts
        self.relative_tolerance = relative_tolerance

        self.expression_engine = (
            ScientificExpressionEngine()
        )

        self.reset()

    def reset(self):

        self.attempts = 0
        self._history = []
        self._fingerprints = set()
        self._samples = None
        self._pending = None

    @property
    def remaining(self):

        return max(
            0,
            self.max_attempts - self.attempts
        )

    @property
    def history(self):

        return deepcopy(self._history)

    def _record(
        self,
        expression,
        status,
        reason,
        **details
    ):

        entry = {
            "attempt": self.attempts,
            "expression": expression,
            "status": status,
            "reason": reason,
            **details
        }

        self._history.append(entry)

        return deepcopy(entry)

    def _equivalent(self, first, second):

        if len(first) != len(second):
            return False

        return all(
            math.isclose(
                a,
                b,
                rel_tol=self.relative_tolerance,
                abs_tol=0.0
            )
            for a, b in zip(first, second)
        )

    def propose(self, expression, samples):

        if self._pending is not None:

            return {
                "status": "pending_verification",
                "reason": "Record the previous outcome first"
            }

        if self.remaining == 0:

            return {
                "status": "budget_exhausted",
                "reason": "No revision attempts remaining"
            }

        self.attempts += 1

        if not isinstance(expression, str):

            return self._record(
                None,
                "invalid_expression",
                "Expected a mathematical expression"
            )

        if len(expression) > self.expression_engine.MAX_LENGTH:
            return self._record(
                expression[:257], "invalid_expression",
                "Expression too long"
            )

        try:

            if (
                not isinstance(samples, (list, tuple))
                or not 1 <= len(samples) <= 64
            ):
                raise ValueError("Invalid observation samples")

            for sample in samples:

                self.expression_engine.validate_bindings(
                    sample
                )

            if self._samples is None:

                self._samples = deepcopy(samples)

            elif samples != self._samples:

                return self._record(
                    expression,
                    "samples_changed",
                    "Reset hypothesis memory before "
                    "changing observation samples"
                )

            variables = samples[0].keys()

            fingerprint = (
                self.expression_engine.fingerprint(
                    expression,
                    variables
                )
            )

            if fingerprint in self._fingerprints:

                return self._record(
                    expression,
                    "duplicate",
                    "Previously evaluated expression. "
                    "Revise the mathematical structure."
                )

            values = [
                self.expression_engine.evaluate(
                    expression,
                    sample
                )
                for sample in samples
            ]

            if not all(
                math.isfinite(value)
                for value in values
            ):
                raise ValueError("Nonfinite result")

            self._fingerprints.add(fingerprint)

            for previous in self._history:

                if previous["status"] not in {
                    "rejected",
                    "inconsistent"
                }:
                    continue

                old_values = previous.get("values")

                if (
                    old_values is not None
                    and self._equivalent(
                        values,
                        old_values
                    )
                ):

                    return self._record(
                        expression,
                        "numerical_duplicate",
                        "Produces the same sampled results "
                        "as a rejected hypothesis",
                        duplicate_of=previous["attempt"],
                        values=values
                    )

            parameter = math.fsum(values) / len(values)

            result = self._record(
                expression,
                "candidate",
                "Ready for scientific verification",
                values=values,
                parameter=parameter
            )

            self._pending = len(self._history) - 1

            return result

        except (
            ValueError,
            TypeError,
            ArithmeticError,
            SyntaxError
        ) as error:

            return self._record(
                expression,
                "invalid_expression",
                str(error)
            )

    def record_verification(self, verification):

        if self._pending is None:
            raise ValueError("No pending hypothesis")

        if not isinstance(verification, dict):
            raise ValueError("Invalid verification")

        status = verification.get("status")

        if status not in {
            "consistent",
            "inconsistent",
            "rejected"
        }:
            raise ValueError("Unknown verification status")

        entry = self._history[self._pending]

        entry["status"] = status

        entry["verification"] = deepcopy(
            verification
        )

        entry["reason"] = str(
            verification.get(
                "reason",
                verification.get(
                    "recommendation",
                    status
                )
            )
        )[:512]

        self._pending = None

        return deepcopy(entry)

    def feedback(self):

        return {
            "attempts_used": self.attempts,
            "remaining_attempts": self.remaining,
            "previous_hypotheses": [
                {
                    "attempt": entry["attempt"],
                    "expression": entry["expression"],
                    "status": entry["status"],
                    "reason": entry["reason"]
                }
                for entry in self._history
            ],
            "instruction": (
                "Use the experimental evidence and "
                "previous rejection reasons. "
                "Do not repeat rejected hypotheses. "
                "Distinguish mathematical errors "
                "from measurement uncertainty."
            )
        }

    def summary(self):

        counts = {}

        for entry in self._history:

            status = entry["status"]

            counts[status] = (
                counts.get(status, 0) + 1
            )

        return {
            "attempts": self.attempts,
            "remaining": self.remaining,
            "outcomes": counts,
            "verified": counts.get(
                "consistent", 0
            ) > 0
        }
