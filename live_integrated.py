
from sde.transport_security import (
    request_json,
    validate_action,
    MAX_ACTION_LENGTH
)

import argparse
import json
import time
import urllib.request

from pathlib import Path
from datetime import datetime

from sde.secure import Session
from sde.scientific_agent import IntegratedScientificAgent


MODEL = "qwen2.5:7b"

RADII = [
    7000000,
    7500000,
    10000000,
    12500000,
    15000000,
    17500000,
    20000000
]


def ask_model(
    context,
    instruction,
    schema,
    seed,
    temperature=0
):
    payload = {
        "model": MODEL,
        "stream": False,
        "format": schema,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_ctx": 8192
        },
        "messages": [
            {
                "role": "system",
                "content": instruction
            },
            {
                "role": "user",
                "content": json.dumps(
                    context,
                    allow_nan=False
                )
            }
        ]
    }

    result = request_json(
        url="http://localhost:11434/api/chat",
        payload=payload,
        timeout=180
    )

    content = result["message"]["content"]

    if not isinstance(content, str):
        raise ValueError("Invalid model response")

    if len(content) > MAX_ACTION_LENGTH:
        raise ValueError("Model response too large")

    return content


def schema_for(key, value_schema):

    return {
        "type": "object",
        "properties": {
            key: value_schema
        },
        "required": [key],
        "additionalProperties": False
    }


def parse_action(raw, key):
    action = validate_action(raw)

    if (
        not isinstance(action, dict)
        or set(action) != {key}
    ):
        raise ValueError("Invalid action structure")

    return action[key]


def run_episode(
    seed,
    noise,
    experiments=3,
    max_attempts=5
):

    started = time.perf_counter()

    session = Session(
        domain="orbital",
        seed=seed,
        noise=noise
    )

    observations = []
    trace = []
    outcome = None
    agent = None
    error = None
    decision = None

    def record(stage, action, result):

        entry = {
            "stage": stage,
            "action": action,
            "result": result
        }

        trace.append(entry)

        print("\nSTAGE:", stage)
        print("AI ACTION:", action)
        print("RESULT:", result)

    try:

        # Phase 1: Experimental observations

        for index in range(experiments):

            used = {
                item["radius"]
                for item in observations
            }

            available = [
                radius
                for radius in RADII
                if radius not in used
            ]

            schema = schema_for(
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
            )

            raw = ask_model(
                {
                    "state": session.state(),
                    "allowed_unused_radii":
                        available
                },
                (
                    "Choose exactly one unused "
                    "orbital radius. Return only "
                    "the requested JSON action."
                ),
                schema,
                seed
            )

            record(
                "experiment_request",
                raw,
                {"index": index + 1}
            )

            values = parse_action(
                raw,
                "experiment"
            )

            if (
                not isinstance(values, list)
                or len(values) != 1
                or type(values[0])
                    not in (int, float)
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
                f"experiment_{index + 1}",
                raw,
                result
            )

            if result.get("status") != "observed":

                raise ValueError(
                    "Experiment was not accepted"
                )

            observations.append({
                "radius": radius,
                "period": result["observation"]
            })

        # Phase 2: Scientific investigation

        agent = IntegratedScientificAgent(
            observations=observations,
            noise=noise,
            max_attempts=max_attempts
        )

        schema = schema_for(
            "calculate",
            {
                "type": "string",
                "minLength": 1,
                "maxLength": 256
            }
        )

        for attempt in range(max_attempts):

            instruction = (
                "Infer the hidden gravitational "
                "parameter from the experimental "
                "observations. "
                "Use r for radius in metres and "
                "T for measured period in seconds. "
                "The target units are m^3/s^2. "
                "Use pi and Python arithmetic syntax. "
                "Use ** for powers. "
                "Return a mathematical expression, "
                "not prose or a numerical guess. "
                "Review the rejection feedback. "
                "Do not repeat rejected equations. "
                "Do not assume Earth's parameter."
            )

            raw = ask_model(
                {
                    "state": session.state(),
                    "scientific_feedback":
                        agent.feedback()
                },
                instruction,
                schema,
                seed + attempt,
                temperature=(
                    0 if attempt == 0 else 0.3
                )
            )

            record(
                "hypothesis_request",
                raw,
                {"attempt": attempt + 1}
            )

            try:

                expression = parse_action(
                    raw,
                    "calculate"
                )

            except (ValueError, TypeError) as exc:

                record(
                    "invalid_hypothesis_action",
                    raw,
                    {"reason": str(exc)}
                )

                expression = None

            result = agent.propose(expression)

            record(
                f"hypothesis_{attempt + 1}",
                expression,
                result
            )

            if result["status"] == "consistent":
                break

        # Phase 3: Submission decision

        submission = agent.submission()

        if submission is not None:

            raw = ask_model(
                {
                    "scientific_feedback":
                        agent.feedback(),
                    "candidate": submission
                },
                (
                    "Review the verified candidate "
                    "and its uncertainty. "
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

            decision = parse_action(
                raw,
                "decision"
            )

            record(
                "submission_decision",
                raw,
                {"decision": decision}
            )

            if decision == "submit_verified":

                outcome = session.step(
                    json.dumps(submission)
                )

                record(
                    "independent_evaluation",
                    submission,
                    outcome
                )

            elif decision != "abstain":

                raise ValueError(
                    "Invalid submission decision"
                )

        else:

            print(
                "\nNo verified candidate. "
                "Investigation ended without submission."
            )

    except Exception as exc:

        error = str(exc)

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
        "model": MODEL,
        "domain": "orbital",
        "seed": seed,
        "noise": noise,
        "success": evaluation.get(
            "success", False
        ),
        "submitted": (
            isinstance(outcome, dict)
            and outcome.get("status")
                == "submitted"
        ),
        "experiments": len(observations),
        "parameter_relative_error":
            evaluation.get(
                "parameter_relative_error"
            ),
        "relative_rmse":
            evaluation.get("relative_rmse"),
        "agent_summary": (
            agent.summary()
            if agent is not None
            else None
        ),
        "decision": decision,
        "elapsed_seconds":
            time.perf_counter() - started,
        "error": error
    }

    return {
        "summary": summary,
        "observations": observations,
        "trace": trace
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--noise",
        type=float,
        choices=[0.0, 0.01, 0.05],
        default=0.0
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1
    )

    parser.add_argument(
        "--experiments",
        type=int,
        choices=range(3, 8),
        default=3
    )

    args = parser.parse_args()

    if not 1 <= args.episodes <= 100:

        parser.error(
            "Episodes must be between 1 and 100"
        )

    folder = Path("integrated_results")

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for index in range(args.episodes):

        seed = args.seed + index

        print(
            f"\nEPISODE {index + 1}"
            f"/{args.episodes}"
            f" | SEED {seed}"
            f" | NOISE {args.noise}"
        )

        result = run_episode(
            seed=seed,
            noise=args.noise,
            experiments=args.experiments
        )

        results.append(result)

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        path = folder / (
            f"seed_{seed}_"
            f"noise_{args.noise}_"
            f"{stamp}.json"
        )

        path.write_text(
            json.dumps(
                result,
                indent=2,
                allow_nan=False
            )
        )

        print("\nEPISODE SUMMARY:")

        print(
            json.dumps(
                result["summary"],
                indent=2
            )
        )

        print("\nSaved:", path)

    successes = sum(
        item["summary"]["success"]
        for item in results
    )

    print("\nFINAL PILOT SUMMARY")

    print(
        json.dumps({
            "episodes": len(results),
            "successful": successes,
            "success_rate_percent":
                100 * successes / len(results),
            "noise": args.noise
        }, indent=2)
    )


if __name__ == "__main__":
    main()
