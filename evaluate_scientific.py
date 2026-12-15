
import json
import math
import time
from pathlib import Path
from collections import defaultdict

import torch

from train_scientific import (
    ScientificModel,
    encode,
    load_dataset,
)

from live_integrated import (
    ask_model,
    schema_for,
    parse_action,
    MODEL,
)

from live_integrated import Session
from sde.domain_registry import ScientificDomainRegistry
from sde.multidomain_agent import MultiDomainScientificAgent


DOMAIN = "kinetics"
SEEDS = range(7000, 7010)
NOISE_LEVELS = (0.0, 0.01, 0.05)
MAX_HYPOTHESES = 5

MODEL_PATH = Path("models/sxm01.pt")
OUTPUT_DIR = Path("evaluation009")

REGISTRY = ScientificDomainRegistry()

EXPERIMENTS = [
    [20.0, 0.5],
    [20.0, 1.25],
    [20.0, 2.0],
]


class ScientificRanker:
    def __init__(self):
        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True,
        )

        self.model = ScientificModel()
        self.model.load_state_dict(
            checkpoint["state_dict"]
        )

        self.model.eval()

        self.mean = checkpoint["feature_mean"]
        self.scale = checkpoint["feature_scale"]

    @torch.no_grad()
    def score(self, expression, observations, noise):
        example = {
            "domain": DOMAIN,
            "expression": expression,
            "observations": observations,
            "noise": noise,
        }

        features = torch.tensor(
            encode(example),
            dtype=torch.float32,
        )

        features = (
            features - self.mean
        ) / self.scale

        logits = self.model(
            features.unsqueeze(0)
        )

        return float(
            torch.sigmoid(logits).item()
        )


def verify_fresh_seeds():
    used = set()

    for partition in (
        "train", "validation", "test"
    ):
        for item in load_dataset(partition):
            used.add(item["seed"])

    overlap = used.intersection(SEEDS)

    if overlap:
        raise RuntimeError(
            f"Evaluation seed leakage: {overlap}"
        )


def prepare_session(seed, noise):
    session = Session(
        domain=DOMAIN,
        seed=seed,
        noise=noise,
    )

    observations = []

    for inputs in EXPERIMENTS:
        result = session.step(
            json.dumps({
                "experiment": inputs
            })
        )

        if result.get("status") != "observed":
            raise RuntimeError(
                f"Experiment failed: {result}"
            )

        observations.append({
            "inputs": list(inputs),
            "output": result["observation"],
        })

    return session, observations


def generate_candidates(seed, noise, observations):
    config = REGISTRY.get(DOMAIN)

    context = {
        "domain": config,
        "noise": noise,
        "observations": observations,
        "allowed_variables":
            REGISTRY.variables(DOMAIN),
    }

    instruction = (
        "Infer the hidden reaction rate parameter "
        "from the experimental observations. "
        "Return five distinct mathematical "
        "candidate expressions for the parameter, "
        "ordered from most to least promising. "
        "Use only the supplied variables, "
        "Python mathematical notation, "
        "and log or exp when needed. "
        "Return expressions without assignments. "
        "Do not use arbitrary fitted constants."
    )

    schema = schema_for(
        "candidates",
        {
            "type": "array",
            "minItems": MAX_HYPOTHESES,
            "maxItems": MAX_HYPOTHESES,
            "items": {
                "type": "string",
                "minLength": 1,
                "maxLength": 256,
            },
        },
    )

    raw = ask_model(
        context,
        instruction,
        schema,
        seed,
        temperature=0.3,
    )

    candidates = parse_action(
        raw, "candidates"
    )

    if (
        not isinstance(candidates, list)
        or len(candidates) != MAX_HYPOTHESES
    ):
        raise ValueError(
            "Invalid candidate collection"
        )

    unique = []

    for expression in candidates:
        if (
            not isinstance(expression, str)
            or not expression.strip()
            or len(expression) > 256
        ):
            raise ValueError(
                "Invalid candidate expression"
            )

        expression = expression.strip()

        if expression not in unique:
            unique.append(expression)

    return unique, raw


def evaluate_order(
    seed,
    noise,
    candidates,
    expected_observations,
):
    session, observations = prepare_session(
        seed, noise
    )

    if observations != expected_observations:
        raise RuntimeError(
            "Observation reproducibility failure"
        )

    checks = []
    outcome = None
    submitted_expression = None

    for expression in candidates:
        agent = MultiDomainScientificAgent(
            domain=DOMAIN,
            observations=observations,
            noise=noise,
            max_attempts=1,
        )

        result = agent.propose(expression)

        checks.append({
            "expression": expression,
            "result": result,
        })

        if result.get("status") != "consistent":
            continue

        submission = agent.submission()

        if submission is None:
            continue

        parameter = submission["submit"]

        if (
            not isinstance(parameter, (int, float))
            or not math.isfinite(parameter)
        ):
            continue

        outcome = session.step(
            json.dumps(submission)
        )

        submitted_expression = expression
        break

    return {
        "success": bool(
            outcome and outcome.get("success")
        ),
        "submitted": outcome is not None,
        "hypotheses_checked": len(checks),
        "first_hypothesis_consistent": bool(
            checks
            and checks[0]["result"].get("status")
            == "consistent"
        ),
        "submitted_expression":
            submitted_expression,
        "outcome": outcome,
        "checks": checks,
    }


def run_episode(ranker, seed, noise):
    start = time.monotonic()

    _, observations = prepare_session(
        seed, noise
    )

    candidates, raw = generate_candidates(
        seed, noise, observations
    )

    scores = [
        {
            "expression": expression,
            "score": ranker.score(
                expression,
                observations,
                noise,
            ),
        }
        for expression in candidates
    ]

    ranked = sorted(
        scores,
        key=lambda item: item["score"],
        reverse=True,
    )

    baseline = evaluate_order(
        seed,
        noise,
        candidates,
        observations,
    )

    neural = evaluate_order(
        seed,
        noise,
        [
            item["expression"]
            for item in ranked
        ],
        observations,
    )

    # Known-law classical reference.
    # This does not require an LLM.
    classical = evaluate_order(
        seed,
        noise,
        ["-log(A / A0) / t"],
        observations,
    )

    return {
        "domain": DOMAIN,
        "seed": seed,
        "noise": noise,
        "model": MODEL,
        "ranker": "SDE-SXM-01",
        "observations": observations,
        "raw_model_response": raw,
        "original_candidates": candidates,
        "neural_ranking": ranked,
        "baseline": baseline,
        "neural": neural,
        "classical": classical,
        "elapsed_seconds":
            time.monotonic() - start,
    }


def summarize(records):
    groups = defaultdict(list)

    for record in records:
        groups["overall"].append(record)
        groups[
            f"noise_{record['noise']}"
        ].append(record)

    report = {}

    for group, episodes in groups.items():
        report[group] = {}

        for method in (
            "baseline", "neural", "classical"
        ):
            results = [
                episode[method]
                for episode in episodes
            ]

            count = len(results)

            successes = sum(
                result["success"]
                for result in results
            )

            submissions = sum(
                result["submitted"]
                for result in results
            )

            first_consistent = sum(
                result["first_hypothesis_consistent"]
                for result in results
            )

            total_checks = sum(
                result["hypotheses_checked"]
                for result in results
            )

            report[group][method] = {
                "episodes": count,
                "successful": successes,
                "success_rate_percent":
                    100 * successes / count,
                "submitted": submissions,
                "incorrect_submissions":
                    submissions - successes,
                "abstentions":
                    count - submissions,
                "first_hypothesis_consistent":
                    first_consistent,
                "first_hypothesis_consistency_percent":
                    100 * first_consistent / count,
                "total_hypotheses_checked":
                    total_checks,
                "mean_hypotheses_checked":
                    total_checks / count,
            }

        baseline = report[group]["baseline"]
        neural = report[group]["neural"]

        report[group]["paired_comparison"] = {
            "neural_only_successes": sum(
                episode["neural"]["success"]
                and not episode["baseline"]["success"]
                for episode in episodes
            ),
            "baseline_only_successes": sum(
                episode["baseline"]["success"]
                and not episode["neural"]["success"]
                for episode in episodes
            ),
            "hypothesis_checks_saved": (
                baseline["total_hypotheses_checked"]
                - neural["total_hypotheses_checked"]
            ),
        }

    return report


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
    verify_fresh_seeds()

    OUTPUT_DIR.mkdir(exist_ok=True)

    ranker = ScientificRanker()
    records = []
    errors = []

    total = len(SEEDS) * len(NOISE_LEVELS)
    completed = 0

    print("\nSDE — BENCHMARK 009")
    print("Scientific neural ranking evaluation")
    print("Fresh investigation seeds:", list(SEEDS))
    print("Total paired investigations:", total)

    for noise in NOISE_LEVELS:
        for seed in SEEDS:
            completed += 1

            try:
                record = run_episode(
                    ranker, seed, noise
                )

                records.append(record)

                save_json(
                    OUTPUT_DIR /
                    f"seed_{seed}_noise_{noise}.json",
                    record,
                )

                print(
                    f"[{completed}/{total}] "
                    f"Seed {seed} | Noise {noise} | "
                    f"Baseline "
                    f"{record['baseline']['success']} "
                    f"({record['baseline']['hypotheses_checked']}) | "
                    f"Neural "
                    f"{record['neural']['success']} "
                    f"({record['neural']['hypotheses_checked']}) | "
                    f"Classical "
                    f"{record['classical']['success']}",
                    flush=True,
                )

            except Exception as exc:
                errors.append({
                    "seed": seed,
                    "noise": noise,
                    "error": str(exc),
                })

                print(
                    f"[{completed}/{total}] "
                    f"ERROR: {exc}",
                    flush=True,
                )

            save_json(
                OUTPUT_DIR / "report.json",
                {
                    "planned_investigations": total,
                    "completed_investigations":
                        len(records),
                    "execution_errors": errors,
                    "results": summarize(records),
                },
            )

    print("\nFINAL EVALUATION REPORT")

    print(json.dumps(
        {
            "planned_investigations": total,
            "completed_investigations":
                len(records),
            "execution_errors": errors,
            "results": summarize(records),
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
