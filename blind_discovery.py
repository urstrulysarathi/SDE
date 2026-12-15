
import hashlib
import json
import math
import random
import time
from pathlib import Path

from live_integrated import (
    ask_model,
    schema_for,
    parse_action,
    MODEL,
)

from sde.expression import ScientificExpressionEngine


FAMILIES = (
    "linear",
    "quadratic",
    "exponential",
    "logarithmic",
    "rational",
)

SEEDS = range(8000, 8003)

MAX_EXPERIMENTS = 8
MAX_HYPOTHESES = 5
SUCCESS_THRESHOLD = 0.01

OUTPUT_DIR = Path("benchmark010_blind")

ALLOWED_X = [
    i / 4 for i in range(1, 21)
]


class BlindScientificWorld:
    def __init__(self, family, seed):
        self.family = family
        self.seed = seed

        rng = random.Random(
            f"blind:{family}:{seed}"
        )

        a = rng.randint(2, 8) / 2
        b = rng.randint(1, 6) / 2
        c = rng.randint(1, 4) / 2

        self.coefficients = {
            "a": a,
            "b": b,
            "c": c,
        }

        self.observations = []

        holdout_rng = random.Random(
            f"holdout:{family}:{seed}"
        )

        self.holdout = [
            holdout_rng.uniform(0.25, 5.0)
            for _ in range(64)
        ]

    def truth(self, x):
        a = self.coefficients["a"]
        b = self.coefficients["b"]
        c = self.coefficients["c"]

        if self.family == "linear":
            return a * x + b

        if self.family == "quadratic":
            return a * x**2 + b * x + c

        if self.family == "exponential":
            return a * math.exp(b * x / 5) + c

        if self.family == "logarithmic":
            return a * math.log(x + b) + c

        if self.family == "rational":
            return a / (x + b) + c

        raise ValueError("Unknown family")

    def observe(self, x):
        if len(self.observations) >= MAX_EXPERIMENTS:
            raise ValueError(
                "Experiment budget exhausted"
            )

        if type(x) not in (int, float):
            raise ValueError("Invalid input")

        if x not in ALLOWED_X:
            raise ValueError("Input outside allowed grid")

        if any(
            item["x"] == x
            for item in self.observations
        ):
            raise ValueError("Duplicate experiment")

        observation = {
            "x": x,
            "y": self.truth(x),
        }

        self.observations.append(observation)

        return observation

    def public_state(self):
        return {
            "input_variable": "x",
            "output_variable": "y",
            "observations": self.observations,
            "measurement_noise": 0.0,
            "experiments_remaining":
                MAX_EXPERIMENTS -
                len(self.observations),
            "available_inputs": [
                x for x in ALLOWED_X
                if not any(
                    item["x"] == x
                    for item in self.observations
                )
            ],
        }

    def independent_evaluation(
        self, expression, engine
    ):
        expected = [
            self.truth(x)
            for x in self.holdout
        ]

        predicted = [
            engine.evaluate(
                expression, {"x": x}
            )
            for x in self.holdout
        ]

        rmse = math.sqrt(
            math.fsum(
                (p - y) ** 2
                for p, y in zip(
                    predicted, expected
                )
            ) / len(expected)
        )

        scale = math.sqrt(
            math.fsum(
                y**2 for y in expected
            ) / len(expected)
        )

        normalized_rmse = rmse / max(
            scale, 1e-12
        )

        return {
            "success":
                normalized_rmse <= SUCCESS_THRESHOLD,
            "normalized_rmse": normalized_rmse,
            "test_points": len(expected),
        }


def evaluate_observations(
    expression, observations, engine
):
    predictions = []

    for item in observations:
        predicted = engine.evaluate(
            expression,
            {"x": item["x"]},
        )

        measured = item["y"]

        predictions.append({
            "x": item["x"],
            "measured": measured,
            "predicted": predicted,
            "residual": predicted - measured,
        })

    rmse = math.sqrt(
        math.fsum(
            item["residual"]**2
            for item in predictions
        ) / len(predictions)
    )

    scale = math.sqrt(
        math.fsum(
            item["measured"]**2
            for item in predictions
        ) / len(predictions)
    )

    error = rmse / max(scale, 1e-12)

    return {
        "status": (
            "consistent"
            if error <= SUCCESS_THRESHOLD
            else "inconsistent"
        ),
        "normalized_rmse": error,
        "predictions": predictions,
    }


def run_episode(family, seed):
    start = time.monotonic()

    world = BlindScientificWorld(
        family, seed
    )

    engine = ScientificExpressionEngine(
        targets=("y", "result")
    )

    history = []
    trace = []
    fingerprints = set()

    outcome = None
    submitted_expression = None
    termination = None
    execution_error = None
    attempts = 0

    # Shared initial experimental design.
    for x in (0.5, 1.5, 3.0, 5.0):
        world.observe(x)

    # Opaque deterministic model seed.
    model_seed = int.from_bytes(
        hashlib.sha256(
            f"model:{family}:{seed}".encode()
        ).digest()[:4],
        "big",
    ) % (2**31 - 1)

    try:
        while attempts < MAX_HYPOTHESES:
            attempts += 1

            context = {
                "environment":
                    world.public_state(),
                "previous_hypotheses":
                    history[-5:],
                "remaining_hypotheses":
                    MAX_HYPOTHESES - attempts,
            }

            instruction = (
                "Infer the unknown mathematical "
                "relationship between x and y. "
                "Return a complete Python-style "
                "mathematical expression predicting "
                "y from x. Infer numerical coefficients "
                "from the measurements. Use x as the "
                "only variable. Allowed functions "
                "include exp, log, sqrt, sin, cos "
                "and abs. Use ** for exponentiation. "
                "Do not use assignments or code. "
                "Review previous prediction errors "
                "and revise unsuccessful hypotheses."
            )

            raw = ask_model(
                context,
                instruction,
                schema_for(
                    "calculate",
                    {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 256,
                    },
                ),
                model_seed + attempts,
                temperature=(
                    0.0 if attempts == 1 else 0.3
                ),
            )

            trace.append({
                "stage": "hypothesis_request",
                "attempt": attempts,
                "raw": raw,
            })

            expression = None

            try:
                expression = parse_action(
                    raw, "calculate"
                )

                if not isinstance(expression, str):
                    raise ValueError(
                        "Expected expression string"
                    )

                fingerprint = engine.fingerprint(
                    expression, ("x",)
                )

                if fingerprint in fingerprints:
                    raise ValueError(
                        "Repeated hypothesis"
                    )

                fingerprints.add(fingerprint)

                verification = evaluate_observations(
                    expression,
                    world.observations,
                    engine,
                )

            except (
                ValueError,
                TypeError,
                ArithmeticError,
                SyntaxError,
            ) as exc:
                verification = {
                    "status": "invalid_expression",
                    "reason": str(exc),
                }

            entry = {
                "attempt": attempts,
                "expression": expression,
                "observations_used":
                    len(world.observations),
                "verification": verification,
            }

            history.append(entry)

            print(
                f"Attempt {attempts}: "
                f"{expression} | "
                f"{verification['status']}",
                flush=True,
            )

            if verification["status"] == "consistent":
                # Request a fresh confirmation point
                # before accepting the candidate.
                available = world.public_state()[
                    "available_inputs"
                ]

                if (
                    available
                    and len(world.observations)
                    < MAX_EXPERIMENTS
                ):
                    confirmation_x = max(
                        available,
                        key=lambda x: min(
                            abs(x - item["x"])
                            for item in
                            world.observations
                        ),
                    )

                    observation = world.observe(
                        confirmation_x
                    )

                    trace.append({
                        "stage":
                            "confirmation_experiment",
                        "observation": observation,
                    })

                    try:
                        verification = (
                            evaluate_observations(
                                expression,
                                world.observations,
                                engine,
                            )
                        )
                    except (
                        ValueError,
                        TypeError,
                        ArithmeticError,
                        SyntaxError,
                    ) as exc:
                        verification = {
                            "status":
                                "invalid_expression",
                            "reason": str(exc),
                        }

                    entry[
                        "confirmation_verification"
                    ] = verification

                if verification["status"] == "consistent":
                    submitted_expression = expression

                    # Hidden test data is never sent
                    # back to the model.
                    try:
                        outcome = (
                            world.independent_evaluation(
                                expression, engine
                            )
                        )
                    except (
                        ValueError,
                        TypeError,
                        ArithmeticError,
                        SyntaxError,
                    ) as exc:
                        outcome = {
                            "success": False,
                            "normalized_rmse": None,
                            "reason": str(exc),
                        }

                    termination = "submitted"
                    break

            # Optional AI-selected experiment.
            state = world.public_state()

            if (
                state["experiments_remaining"] > 0
                and attempts < MAX_HYPOTHESES
            ):
                raw = ask_model(
                    {
                        "environment": state,
                        "latest_hypothesis": entry,
                    },
                    (
                        "Choose one available x value "
                        "that would help distinguish "
                        "possible mathematical laws, "
                        "or choose null to revise "
                        "without another experiment."
                    ),
                    schema_for(
                        "experiment",
                        {
                            "enum": (
                                state["available_inputs"]
                                + [None]
                            )
                        },
                    ),
                    model_seed + 100 + attempts,
                )

                trace.append({
                    "stage": "experiment_request",
                    "raw": raw,
                })

                try:
                    x = parse_action(
                        raw, "experiment"
                    )

                    if x is not None:
                        observation = world.observe(x)

                        trace.append({
                            "stage": "experiment",
                            "observation": observation,
                        })

                except (
                    ValueError,
                    TypeError,
                    ArithmeticError,
                ) as exc:
                    trace.append({
                        "stage": "invalid_experiment",
                        "reason": str(exc),
                    })

        if termination is None:
            termination = "hypothesis_budget_exhausted"

    except Exception as exc:
        execution_error = str(exc)
        termination = "execution_error"

    summary = {
        "family": family,
        "seed": seed,
        "model": MODEL,
        "success": bool(
            outcome and outcome.get("success")
        ),
        "submitted":
            submitted_expression is not None,
        "submitted_expression":
            submitted_expression,
        "normalized_rmse": (
            outcome.get("normalized_rmse")
            if outcome else None
        ),
        "experiments": len(world.observations),
        "hypotheses": attempts,
        "termination": termination,
        "execution_error": execution_error,
        "elapsed_seconds":
            time.monotonic() - start,
    }

    return {
        "summary": summary,
        "hidden_coefficients":
            world.coefficients,
        "observations": world.observations,
        "hypothesis_history": history,
        "independent_evaluation": outcome,
        "trace": trace,
    }


def summarize(records):
    results = [
        item["summary"]
        for item in records
    ]

    def group_metrics(items):
        count = len(items)

        successful = sum(
            item["success"] for item in items
        )

        submitted = sum(
            item["submitted"] for item in items
        )

        return {
            "episodes": count,
            "successful": successful,
            "success_rate_percent":
                100 * successful / max(1, count),
            "submitted": submitted,
            "incorrect_submissions":
                submitted - successful,
            "abstentions": count - submitted,
            "mean_experiments": sum(
                item["experiments"]
                for item in items
            ) / max(1, count),
            "mean_hypotheses": sum(
                item["hypotheses"]
                for item in items
            ) / max(1, count),
            "execution_errors": sum(
                item["execution_error"] is not None
                for item in items
            ),
        }

    return {
        "benchmark": "010_blind_discovery",
        "overall": group_metrics(results),
        "per_family": {
            family: group_metrics([
                item for item in results
                if item["family"] == family
            ])
            for family in FAMILIES
            if any(
                item["family"] == family
                for item in results
            )
        },
    }


def save_json(path, data):
    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    if list(OUTPUT_DIR.glob("*.json")):
        raise RuntimeError(
            "Existing benchmark records found. "
            "Archive them before another run."
        )

    records = []

    print("\nSDE — BLIND DISCOVERY BENCHMARK")
    print("Investigations:", len(FAMILIES) * len(SEEDS))

    for family in FAMILIES:
        for seed in SEEDS:
            print(
                f"\nInvestigation {len(records) + 1}/15",
                flush=True,
            )

            record = run_episode(
                family, seed
            )

            records.append(record)

            save_json(
                OUTPUT_DIR /
                f"{family}_{seed}.json",
                record,
            )

            save_json(
                OUTPUT_DIR / "report.json",
                summarize(records),
            )

            print(
                json.dumps(
                    record["summary"],
                    indent=2,
                ),
                flush=True,
            )

    print("\nFINAL BLIND DISCOVERY REPORT")
    print(json.dumps(
        summarize(records),
        indent=2,
    ))


if __name__ == "__main__":
    main()
