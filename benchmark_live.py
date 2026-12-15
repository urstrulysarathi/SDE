
import argparse
import csv
import json
import math
import time
import statistics

from pathlib import Path
from datetime import datetime

import live_assisted_verified as agent

from sde.secure import Session
from sde.verification import ScientificVerifier


# ==================================================
# SDE - Live Scientific Benchmark
# ==================================================

MODEL = "qwen2.5:7b"
DOMAIN = "orbital"

CONFIGURATIONS = [
    ("unassisted", 0.00),
    ("calculator", 0.00),
    ("verification", 0.00),
    ("verification", 0.01),
    ("verification", 0.05)
]


# ==================================================
# Reset scientific environment
# ==================================================

def reset_environment(seed, noise):

    agent.MODEL = MODEL
    agent.DOMAIN = DOMAIN
    agent.SEED = seed

    agent.session = Session(
        domain=DOMAIN,
        seed=seed,
        noise=noise
    )

    agent.trace.clear()
    agent.observations.clear()
    agent.calculations.clear()
    agent.feedback.clear()

    agent.verifier = ScientificVerifier(
        tolerance=0.01
    )


# ==================================================
# Unassisted scientific inference
# ==================================================

def run_unassisted():

    schema = agent.schema_for(
        "submit",
        {"type": "number"}
    )

    raw = agent.ask(
        schema,
        "Infer the hidden gravitational parameter "
        "from the orbital observations. "
        "The target parameter has units m^3/s^2. "
        "Submit your best numerical estimate. "
        "Do not assume Earth's gravitational parameter."
    )

    outcome = agent.session.step(raw)

    agent.record(
        "final_hypothesis",
        raw,
        outcome
    )

    return outcome


# ==================================================
# Calculator-assisted inference
# ==================================================

def run_calculator():

    schema = agent.schema_for(
        "calculate",
        {
            "type": "string",
            "minLength": 1,
            "maxLength": 256
        }
    )

    raw = agent.ask(
        schema,
        "Infer the hidden gravitational parameter "
        "from the orbital observations. "
        "The target parameter has units m^3/s^2. "
        "Formulate an arithmetic expression. "
        "Use r for radius in metres, "
        "T for orbital period in seconds, "
        "and pi for the mathematical constant. "
        "Use Python syntax and ** for powers. "
        "The calculator will substitute r and T. "
        "Do not assume Earth's gravitational parameter."
    )

    expression = agent.parse_action(
        raw,
        "calculate"
    )

    estimates = []

    for observation in agent.observations:

        bindings = {
            "r": observation["radius"],
            "T": observation["period"],
            "radius_m": observation["radius"],
            "period_s": observation["period"]
        }

        bound = agent.bind_expression(
            expression,
            bindings
        )

        value = agent.calculator.calculate(
            bound
        )

        estimates.append(value)

    parameter = statistics.mean(estimates)

    if not math.isfinite(parameter):
        raise ValueError("Non-finite estimate")

    calculation = {
        "expression": expression,
        "individual_estimates": estimates,
        "estimated_parameter": parameter
    }

    agent.calculations.append(calculation)

    agent.record(
        "calculation",
        raw,
        calculation
    )

    return agent.submit(parameter)


# ==================================================
# Verification-assisted inference
# ==================================================

def run_verification():

    parameter = agent.investigate()

    if parameter is None:
        return None

    return agent.submit(parameter)


# ==================================================
# Execute one scientific episode
# ==================================================

def run_episode(mode, noise, seed):

    started = time.perf_counter()

    outcome = None
    error = None
    trace = []
    experiments = 0
    attempts = 0

    try:

        reset_environment(seed, noise)

        if agent.experiment():

            if mode == "unassisted":
                outcome = run_unassisted()

            elif mode == "calculator":
                outcome = run_calculator()

            elif mode == "verification":
                outcome = run_verification()

            else:
                raise ValueError("Unknown mode")

    except Exception as exc:

        error = str(exc)

        print("\nEPISODE ERROR:", error)

    finally:

        trace = list(agent.trace)

        experiments = len(
            agent.observations
        )

        attempts = len(
            agent.feedback
        )

        if mode == "calculator":
            attempts = sum(
                item["stage"] == "calculation"
                for item in trace
            )

    elapsed = time.perf_counter() - started

    result = {}

    if isinstance(outcome, dict):

        result = outcome.get(
            "result",
            {}
        )

    success = bool(
        result.get("success", False)
    )

    submitted = (
        isinstance(outcome, dict)
        and outcome.get("status") == "submitted"
    )

    invalid_actions = sum(
        (
            "error" in item["stage"]
            or (
                isinstance(item["result"], dict)
                and item["result"].get("status")
                in {
                    "invalid",
                    "invalid_action",
                    "rejected",
                    "calculation_error"
                }
            )
        )
        for item in trace
    )

    return {
        "model": MODEL,
        "domain": DOMAIN,
        "mode": mode,
        "noise": noise,
        "seed": seed,
        "success": success,
        "submitted": submitted,
        "experiments": experiments,
        "hypothesis_attempts": attempts,
        "revisions": (
            max(0, attempts - 1)
            if mode == "verification"
            else 0
        ),
        "invalid_actions": invalid_actions,
        "parameter_relative_error": result.get(
            "parameter_relative_error"
        ),
        "relative_rmse": result.get(
            "relative_rmse"
        ),
        "elapsed_seconds": elapsed,
        "error": error,
        "trace": trace
    }


# ==================================================
# Research report generation
# ==================================================

def mean_available(values):

    valid = [
        value for value in values
        if value is not None
    ]

    if not valid:
        return None

    return statistics.mean(valid)


def summarise(results):

    summaries = []

    for mode, noise in CONFIGURATIONS:

        group = [
            row for row in results
            if row["mode"] == mode
            and row["noise"] == noise
        ]

        if not group:
            continue

        total = len(group)

        successful = sum(
            row["success"]
            for row in group
        )

        submitted = sum(
            row["submitted"]
            for row in group
        )

        summaries.append({
            "mode": mode,
            "noise": noise,
            "episodes": total,
            "successful": successful,
            "failed": total - successful,
            "submitted": submitted,
            "success_rate_percent": (
                100 * successful / total
            ),
            "submission_rate_percent": (
                100 * submitted / total
            ),
            "mean_parameter_relative_error": (
                mean_available([
                    row["parameter_relative_error"]
                    for row in group
                ])
            ),
            "mean_relative_rmse": (
                mean_available([
                    row["relative_rmse"]
                    for row in group
                ])
            ),
            "mean_experiments": statistics.mean([
                row["experiments"]
                for row in group
            ]),
            "mean_revisions": statistics.mean([
                row["revisions"]
                for row in group
            ]),
            "mean_elapsed_seconds": statistics.mean([
                row["elapsed_seconds"]
                for row in group
            ]),
            "execution_errors": sum(
                row["error"] is not None
                for row in group
            )
        })

    return summaries


# ==================================================
# Save research evidence
# ==================================================

def save_results(folder, results):

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    json_path = folder / "episodes.json"

    json_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

    if not results:
        return

    fields = [
        key for key in results[0]
        if key != "trace"
    ]

    with (folder / "episodes.csv").open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for row in results:

            writer.writerow({
                key: row[key]
                for key in fields
            })

    report = summarise(results)

    (folder / "summary.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    if report:

        with (folder / "summary.csv").open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(report[0])
            )

            writer.writeheader()
            writer.writerows(report)


# ==================================================
# Main benchmark runner
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="SDE live scientific benchmark"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=1
    )

    parser.add_argument(
        "--start-seed",
        type=int,
        default=1000
    )

    args = parser.parse_args()

    if args.episodes < 1:
        parser.error(
            "Episodes must be positive"
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    folder = (
        Path("benchmark_results")
        / timestamp
    )

    results = []

    total = (
        args.episodes
        * len(CONFIGURATIONS)
    )

    print("\n" + "=" * 60)
    print("SDE LIVE SCIENTIFIC BENCHMARK")
    print("=" * 60)

    print("Model:", MODEL)
    print("Domain:", DOMAIN)
    print("Total episodes:", total)
    print("Results folder:", folder)

    try:

        for seed in range(
            args.start_seed,
            args.start_seed + args.episodes
        ):

            for mode, noise in CONFIGURATIONS:

                current = len(results) + 1

                print("\n" + "=" * 60)

                print(
                    f"EPISODE {current}/{total}"
                )

                print("Mode:", mode)
                print("Noise:", noise)
                print("Seed:", seed)

                result = run_episode(
                    mode,
                    noise,
                    seed
                )

                results.append(result)

                save_results(
                    folder,
                    results
                )

                print(
                    "\nScientific success:",
                    result["success"]
                )

                print(
                    "Elapsed seconds:",
                    round(
                        result["elapsed_seconds"],
                        2
                    )
                )

                print(
                    f"Progress: {current}/{total}"
                )

    except KeyboardInterrupt:

        print(
            "\nBenchmark interrupted by user."
        )

    finally:

        save_results(
            folder,
            results
        )

        print("\n" + "=" * 60)
        print("BENCHMARK SUMMARY")
        print("=" * 60)

        for row in summarise(results):

            print(
                f"\nMode: {row['mode']}"
                f" | Noise: {row['noise']}"
            )

            print(
                "Episodes:",
                row["episodes"]
            )

            print(
                "Success rate:",
                f"{row['success_rate_percent']:.2f}%"
            )

            print(
                "Mean parameter relative error:",
                row["mean_parameter_relative_error"]
            )

            print(
                "Execution errors:",
                row["execution_errors"]
            )

        print(
            "\nCompleted:",
            len(results),
            "/",
            total
        )

        print(
            "Results saved to:",
            folder
        )


if __name__ == "__main__":
    main()
