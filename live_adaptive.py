
import argparse
import json
import time

from pathlib import Path
from datetime import datetime

from live_integrated import (
    ask_model,
    schema_for,
    parse_action,
    MODEL,
    RADII
)

from sde.secure import Session

from sde.scientific_agent import (
    IntegratedScientificAgent
)

from sde.adaptive_experiment import (
    AdaptiveExperimentController
)

from sde.expression import (
    ScientificExpressionEngine
)


MAX_EXPERIMENTS = 12
MAX_HYPOTHESES = 5
INITIAL_EXPERIMENTS = 3


def run_episode(seed, noise):

    started = time.perf_counter()

    session = Session(
        domain="orbital",
        seed=seed,
        noise=noise
    )

    controller = AdaptiveExperimentController(
        min_experiments=INITIAL_EXPERIMENTS,
        max_experiments=MAX_EXPERIMENTS,
        target_relative_uncertainty=0.10
    )

    expression_engine = ScientificExpressionEngine()

    observations = []
    trace = []
    history = []
    fingerprints = set()

    hypotheses_used = 0
    expression = None
    outcome = None
    error = None
    termination = None

    bounds = session.state()["bounds"]

    def record(stage, action, result):

        trace.append({
            "stage": stage,
            "action": action,
            "result": result
        })

        print("\nSTAGE:", stage)
        print("ACTION:", action)
        print("RESULT:", result)

    def collect_experiment():

        if (
            len(observations) >= MAX_EXPERIMENTS
            or session.state()["remaining"] <= 0
        ):
            raise ValueError(
                "Experiment budget exhausted"
            )

        used = {
            item["radius"]
            for item in observations
        }

        available = [
            radius for radius in RADII
            if radius not in used
        ]

        # Repeated measurements are permitted
        # after all distinct radii have been used.

        if not available:
            available = list(RADII)

        raw = ask_model(
            {
                "state": session.state(),
                "observations": observations,
                "allowed_radii": available
            },
            (
                "Choose one orbital radius from "
                "allowed_radii to obtain additional "
                "scientific evidence. Return only "
                "the requested JSON action."
            ),
            schema_for(
                "experiment",
                {
                    "type": "array",
                    "items": {
                        "type": "number",
                        "enum": available
                    },
                    "minItems": 1,
                    "maxItems": 1
                }
            ),
            seed + len(observations)
        )

        record(
            "experiment_request",
            raw,
            {}
        )

        values = parse_action(
            raw,
            "experiment"
        )

        if (
            not isinstance(values, list)
            or len(values) != 1
            or type(values[0]) not in (int, float)
            or values[0] not in available
        ):
            raise ValueError(
                "Invalid experiment action"
            )

        radius = values[0]

        result = session.step(
            json.dumps({
                "experiment": [radius]
            })
        )

        record(
            "experiment",
            raw,
            result
        )

        if result.get("status") != "observed":

            raise ValueError(
                "Experiment was rejected"
            )

        observations.append({
            "radius": radius,
            "period": result["observation"]
        })

    def request_hypothesis():

        nonlocal hypotheses_used

        if hypotheses_used >= MAX_HYPOTHESES:

            raise ValueError(
                "Hypothesis budget exhausted"
            )

        hypotheses_used += 1

        raw = ask_model(
            {
                "state": session.state(),
                "observations": observations,
                "previous_hypotheses": history[-5:],
                "allowed_variables": [
                    "r",
                    "T",
                    "radius_m",
                    "period_s"
                ],
                "remaining_hypotheses": (
                    MAX_HYPOTHESES
                    - hypotheses_used
                )
            },
            (
                "Infer the gravitational parameter "
                "from the experimental observations. "
                "Use r or radius_m for orbital radius "
                "in metres. Use T or period_s for "
                "measured period in seconds. "
                "Use pi and Python arithmetic syntax. "
                "Use ** for exponentiation. "
                "Return a complete mathematical expression, "
                "not merely the target variable name. "
                "The target units are m^3/s^2. "
                "Do not use array indexing. "
                "Do not assume Earth's parameter. "
                "Review previous rejection reasons "
                "and revise rejected expressions."
            ),
            schema_for(
                "calculate",
                {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256
                }
            ),
            seed + hypotheses_used,
            temperature=(
                0 if hypotheses_used == 1 else 0.3
            )
        )

        record(
            "hypothesis_request",
            raw,
            {"attempt": hypotheses_used}
        )

        try:

            candidate = parse_action(
                raw,
                "calculate"
            )

            if not isinstance(candidate, str):

                raise ValueError(
                    "Expected expression string"
                )

            return candidate

        except (ValueError, TypeError) as exc:

            record(
                "invalid_hypothesis",
                raw,
                {"reason": str(exc)}
            )

            return None

    def evaluate_hypothesis(candidate):

        # Rebuild the fixed-sample controller
        # using the current observation set.
        # Global budgets and history remain
        # outside the rebuilt controller.

        agent = IntegratedScientificAgent(
            observations=observations,
            noise=noise,
            max_attempts=1
        )

        return agent.propose(candidate)

    def remember(candidate, result, decision):

        estimation = result.get("estimation") or {}
        verification = result.get("verification") or {}

        history.append({
            "hypothesis_attempt": hypotheses_used,
            "expression": candidate,
            "observations": len(observations),
            "status": result.get("status"),
            "reason": result.get(
                "reason",
                verification.get(
                    "reason",
                    verification.get("recommendation")
                )
            ),
            "parameter": estimation.get("parameter"),
            "confidence_interval": estimation.get(
                "nominal_confidence_interval_95"
            ),
            "controller_decision": decision
        })

    try:

        # Phase 1: Initial evidence collection.

        for _ in range(INITIAL_EXPERIMENTS):

            collect_experiment()

        needs_new_hypothesis = True

        # Each iteration consumes a hypothesis,
        # collects evidence, or terminates.

        for _ in range(
            MAX_EXPERIMENTS + MAX_HYPOTHESES + 1
        ):

            if needs_new_hypothesis:

                if hypotheses_used >= MAX_HYPOTHESES:

                    termination = (
                        "hypothesis_budget_exhausted"
                    )
                    break

                expression = request_hypothesis()

                try:

                    fingerprint = (
                        expression_engine.fingerprint(
                            expression,
                            [
                                "r",
                                "T",
                                "radius_m",
                                "period_s"
                            ]
                        )
                    )

                    if fingerprint in fingerprints:

                        result = {
                            "status": "duplicate",
                            "reason": (
                                "Previously proposed "
                                "expression. Revise "
                                "the mathematical structure."
                            )
                        }

                    else:

                        fingerprints.add(fingerprint)

                        result = evaluate_hypothesis(
                            expression
                        )

                except (
                    ValueError,
                    TypeError,
                    SyntaxError,
                    ArithmeticError
                ) as exc:

                    result = {
                        "status": "invalid_expression",
                        "reason": str(exc)
                    }

            else:

                # Additional evidence does not
                # consume another hypothesis attempt.

                result = evaluate_hypothesis(
                    expression
                )

            record(
                "scientific_evaluation",
                expression,
                result
            )

            decision = controller.decide(
                result=result,
                experiments_used=len(observations),
                revisions_remaining=(
                    MAX_HYPOTHESES - hypotheses_used
                ),
                bounds=bounds
            )

            record(
                "adaptive_decision",
                expression,
                decision
            )

            remember(
                expression,
                result,
                decision
            )

            action = decision["action"]

            if action == "experiment":

                if session.state()["remaining"] <= 0:

                    termination = (
                        "environment_budget_exhausted"
                    )
                    break

                collect_experiment()

                needs_new_hypothesis = False

                continue

            if action == "revise":

                needs_new_hypothesis = True

                continue

            if action == "abstain":

                termination = decision["reason"]

                break

            if action == "submit":

                parameter = decision["parameter"]

                raw = ask_model(
                    {
                        "candidate": parameter,
                        "verification": result.get(
                            "verification"
                        ),
                        "estimation": result.get(
                            "estimation"
                        ),
                        "controller_decision": decision
                    },
                    (
                        "Review the scientific evidence. "
                        "Choose submit_verified if "
                        "acceptable, otherwise abstain."
                    ),
                    schema_for(
                        "decision",
                        {
                            "type": "string",
                            "enum": [
                                "submit_verified",
                                "abstain"
                            ]
                        }
                    ),
                    seed
                )

                record(
                    "submission_request",
                    raw,
                    {}
                )

                final_decision = parse_action(
                    raw,
                    "decision"
                )

                if final_decision == "abstain":

                    termination = "model_abstained"

                    break

                if final_decision != "submit_verified":

                    raise ValueError(
                        "Invalid submission decision"
                    )

                submission = {
                    "submit": parameter
                }

                outcome = session.step(
                    json.dumps(submission)
                )

                record(
                    "independent_evaluation",
                    submission,
                    outcome
                )

                termination = outcome.get("status")

                break

        else:

            termination = "controller_step_limit"

    except Exception as exc:

        error = str(exc)

        termination = "execution_error"

        record(
            "execution_error",
            None,
            {"reason": error}
        )

    evaluation = (
        outcome.get("result", {})
        if isinstance(outcome, dict)
        else {}
    )

    summary = {
        "architecture": "adaptive_v1",
        "model": MODEL,
        "domain": "orbital",
        "seed": seed,
        "noise": noise,
        "success": evaluation.get(
            "success", False
        ),
        "submitted": (
            isinstance(outcome, dict)
            and outcome.get("status") == "submitted"
        ),
        "experiments": len(observations),
        "additional_experiments": max(
            0,
            len(observations) - INITIAL_EXPERIMENTS
        ),
        "hypotheses_used": hypotheses_used,
        "parameter_relative_error": evaluation.get(
            "parameter_relative_error"
        ),
        "relative_rmse": evaluation.get(
            "relative_rmse"
        ),
        "termination": termination,
        "elapsed_seconds": (
            time.perf_counter() - started
        ),
        "error": error
    }

    return {
        "summary": summary,
        "observations": observations,
        "hypothesis_history": history,
        "trace": trace
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=2002
    )

    parser.add_argument(
        "--noise",
        type=float,
        choices=[0.0, 0.01, 0.05],
        default=0.05
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1
    )

    args = parser.parse_args()

    if not 1 <= args.episodes <= 100:

        parser.error(
            "Episodes must be between 1 and 100"
        )

    folder = Path("adaptive_results")

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = []

    for index in range(args.episodes):

        seed = args.seed + index

        print(
            f"\nEPISODE {index + 1}/{args.episodes}"
            f" | SEED {seed}"
            f" | NOISE {args.noise}"
        )

        result = run_episode(
            seed=seed,
            noise=args.noise
        )

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        path = folder / (
            f"seed_{seed}_noise_"
            f"{args.noise}_{stamp}.json"
        )

        temporary = path.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(
                result,
                indent=2,
                allow_nan=False
            )
        )

        temporary.replace(path)

        summaries.append(result["summary"])

        print("\nEPISODE SUMMARY:")

        print(
            json.dumps(
                result["summary"],
                indent=2
            )
        )

        print("\nSaved:", path)

    successful = sum(
        item["success"]
        for item in summaries
    )

    print("\nFINAL ADAPTIVE SUMMARY")

    print(json.dumps({
        "episodes": len(summaries),
        "successful": successful,
        "success_rate_percent": (
            100 * successful / len(summaries)
        ),
        "mean_experiments": (
            sum(
                item["experiments"]
                for item in summaries
            ) / len(summaries)
        ),
        "additional_experiments": sum(
            item["additional_experiments"]
            for item in summaries
        ),
        "execution_errors": sum(
            item["error"] is not None
            for item in summaries
        )
    }, indent=2))


if __name__ == "__main__":
    main()
