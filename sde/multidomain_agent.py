
from copy import deepcopy

from sde.domain_registry import (
    ScientificDomainRegistry
)

from sde.estimation import (
    ScientificParameterEstimator
)

from sde.expression import (
    ScientificExpressionEngine
)

from sde.hypothesis import (
    AdaptiveHypothesisEngine
)

from sde.noise_verification import (
    NoiseAwareVerificationEngine
)


class MultiDomainScientificAgent:

    def __init__(
        self,
        domain,
        observations,
        noise=0.0,
        max_attempts=5
    ):

        self.registry = ScientificDomainRegistry()

        self.config = self.registry.get(domain)

        if (
            not self.registry.valid_number(noise)
            or not 0 <= noise <= 0.2
        ):

            raise ValueError("Invalid noise level")

        prepared = self.registry.prepare(
            domain,
            observations
        )

        self.domain = domain
        self.noise = noise

        self._observations = prepared["observations"]
        self._samples = prepared["samples"]
        self._verified = None

        self.expression_engine = (
            ScientificExpressionEngine(
                targets=self.config[
                    "assignment_targets"
                ]
            )
        )

        self.hypotheses = AdaptiveHypothesisEngine(
            max_attempts=max_attempts
        )

        self.estimator = ScientificParameterEstimator()

        self.verifier = NoiseAwareVerificationEngine()

    @property
    def remaining(self):

        return self.hypotheses.remaining

    def propose(self, expression):

        if self._verified is not None:

            return {
                "status": "already_verified",
                "candidate": deepcopy(self._verified)
            }

        # Normalise domain-specific assignments
        # before passing expressions to AHE.

        try:

            normalized = self.expression_engine.normalize(
                expression,
                self.registry.variables(self.domain)
            )

        except (
            ValueError,
            TypeError,
            SyntaxError,
            ArithmeticError
        ):

            normalized = None

        candidate = self.hypotheses.propose(
            normalized,
            self._samples
        )

        if candidate["status"] != "candidate":

            return {
                **candidate,
                "original_expression": expression
            }

        estimation = None

        try:

            estimation = self.estimator.estimate(
                domain=self.domain,
                values=candidate["values"],
                observations=self._observations,
                noise=self.noise
            )

            verification = self.verifier.verify(
                domain=self.domain,
                parameter=estimation["parameter"],
                observations=self._observations,
                noise=self.noise
            )

        except (
            ValueError,
            TypeError,
            ArithmeticError
        ) as error:

            verification = {
                "status": "rejected",
                "reason": str(error)
            }

        recorded = deepcopy(verification)

        if recorded["status"] not in {
            "consistent",
            "inconsistent",
            "rejected"
        }:

            recorded = {
                "status": "rejected",
                "reason": verification.get(
                    "reason",
                    "Verification incomplete"
                ),
                "original_outcome": verification
            }

        self.hypotheses.record_verification(
            recorded
        )

        result = {
            "status": verification["status"],
            "domain": self.domain,
            "expression": expression,
            "normalized_expression": normalized,
            "attempt": candidate["attempt"],
            "individual_estimates":
                candidate["values"],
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
            "domain": self.domain,
            "target_parameter":
                self.config["parameter"],
            "parameter_bounds":
                deepcopy(self.config["bounds"]),
            "allowed_variables":
                list(self.registry.variables(self.domain)),
            "variable_aliases":
                deepcopy(self.config["aliases"]),
            "noise": self.noise,
            "observations":
                deepcopy(self._observations),
            "hypothesis_memory":
                self.hypotheses.feedback(),
            "verified_candidate":
                deepcopy(self._verified),
            "instruction": (
                "Infer the hidden physical parameter "
                "from the experimental observations. "
                "Return a complete mathematical expression "
                "using the permitted variables. "
                "Use ** for exponentiation. "
                "Use log for natural logarithms. "
                "Review previous rejection feedback. "
                "Do not repeat rejected equations. "
                "Do not assume a numerical parameter."
            )
        }

    def summary(self):

        return {
            "domain": self.domain,
            "noise": self.noise,
            "observations": len(self._observations),
            "hypotheses": self.hypotheses.summary(),
            "verified": self._verified is not None,
            "submission": self.submission()
        }
