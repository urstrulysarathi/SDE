
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path


SOURCE_DIRECTORIES = (
    "multidomain_results",
    "adaptive_results",
    "integrated_results",
)

OUTPUT_DIRECTORY = Path("datasets")
SPLIT_SEED = 2026

VALID_STATUSES = {
    "consistent",
    "inconsistent",
    "rejected",
    "invalid_expression",
    "duplicate",
    "numerical_duplicate",
}


def valid_number(value):
    return (
        type(value) in (int, float)
        and math.isfinite(value)
    )


def normalize_observations(observations):
    normalized = []

    for observation in observations:
        if not isinstance(observation, dict):
            raise ValueError("Invalid observation")

        if "inputs" in observation:
            inputs = observation["inputs"]
            output = observation["output"]
        else:
            inputs = [observation["radius"]]
            output = observation["period"]

        if (
            not isinstance(inputs, (list, tuple))
            or not inputs
            or not all(valid_number(x) for x in inputs)
            or not valid_number(output)
            or output <= 0
        ):
            raise ValueError("Invalid measurement")

        normalized.append({
            "inputs": [float(x) for x in inputs],
            "output": float(output),
        })

    return normalized


def extract_hypotheses(data):
    history = data.get("hypothesis_history")

    if isinstance(history, list) and history:
        return history

    # Support older integrated investigation records.
    extracted = []

    for event in data.get("trace", []):
        if not isinstance(event, dict):
            continue

        result = event.get("result")

        if not isinstance(result, dict):
            continue

        status = result.get("status")

        if status not in VALID_STATUSES:
            continue

        expression = result.get("expression")

        if not isinstance(expression, str):
            action = event.get("action")

            if isinstance(action, str):
                try:
                    parsed = json.loads(action)
                except json.JSONDecodeError:
                    parsed = action

                if isinstance(parsed, dict):
                    expression = parsed.get("calculate")
                elif isinstance(parsed, str):
                    expression = parsed

            elif isinstance(action, dict):
                expression = action.get("calculate")

        if not isinstance(expression, str):
            continue

        extracted.append({
            "attempt": result.get(
                "attempt", len(extracted) + 1
            ),
            "expression": expression,
            "status": status,
            "reason": result.get("reason"),
            "observations": len(
                data.get("observations", [])
            ),
        })

    return extracted


def extract_record(data, source):
    summary = data["summary"]

    domain = summary["domain"]
    seed = summary["seed"]
    noise = summary["noise"]

    if type(seed) is not int:
        raise ValueError("Invalid seed")

    if not valid_number(noise) or noise < 0:
        raise ValueError("Invalid noise")

    observations = normalize_observations(
        data["observations"]
    )

    history = extract_hypotheses(data)
    examples = []

    for index, hypothesis in enumerate(history):
        if not isinstance(hypothesis, dict):
            continue

        expression = hypothesis.get("expression")
        status = hypothesis.get("status")

        if (
            not isinstance(expression, str)
            or not expression.strip()
            or len(expression) > 256
            or status not in VALID_STATUSES
        ):
            continue

        count = hypothesis.get(
            "observations", len(observations)
        )

        if (
            type(count) is not int
            or not 1 <= count <= len(observations)
        ):
            continue

        # Duplicate status is history-dependent.
        # Do not use it as an intrinsic equation label.
        if status in {
            "duplicate", "numerical_duplicate"
        }:
            continue

        example = {
            "domain": domain,
            "seed": seed,
            "noise": float(noise),
            "observations": observations[:count],
            "expression": expression.strip(),
            "label": int(status == "consistent"),
            "status": status,
            "reason": hypothesis.get("reason"),
            "attempt": hypothesis.get(
                "attempt",
                hypothesis.get(
                    "hypothesis_attempt", index + 1
                )
            ),
            "episode_success": bool(
                summary.get("success", False)
            ),
            "episode_submitted": bool(
                summary.get("submitted", False)
            ),
            "architecture": summary.get(
                "architecture", "integrated_v1"
            ),
            "model": summary.get("model"),
            "source": source,
        }

        examples.append(example)

    return examples


def example_key(example):
    # Exclude labels and provenance from the identity.
    identity = {
        key: example[key]
        for key in (
            "domain",
            "seed",
            "noise",
            "observations",
            "expression",
        )
    }

    encoded = json.dumps(
        identity,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def deduplicate(examples):
    unique = {}
    conflicts = set()
    duplicates = 0

    for example in examples:
        key = example_key(example)

        if key in unique:
            duplicates += 1

            if unique[key]["label"] != example["label"]:
                conflicts.add(key)
        else:
            unique[key] = example

    for key in conflicts:
        unique.pop(key, None)

    return list(unique.values()), duplicates, len(conflicts)


def split_examples(examples):
    seeds = sorted({
        example["seed"] for example in examples
    })

    if len(seeds) < 3:
        raise ValueError("Insufficient unique seeds")

    random.Random(SPLIT_SEED).shuffle(seeds)

    train_end = max(1, int(len(seeds) * 0.70))
    validation_end = max(
        train_end + 1,
        int(len(seeds) * 0.85)
    )
    validation_end = min(
        validation_end, len(seeds) - 1
    )

    groups = {
        "train": set(seeds[:train_end]),
        "validation": set(
            seeds[train_end:validation_end]
        ),
        "test": set(seeds[validation_end:]),
    }

    assert groups["train"].isdisjoint(
        groups["validation"]
    )
    assert groups["train"].isdisjoint(
        groups["test"]
    )
    assert groups["validation"].isdisjoint(
        groups["test"]
    )

    return {
        name: [
            example for example in examples
            if example["seed"] in group
        ]
        for name, group in groups.items()
    }


def write_jsonl(path, records):
    temporary = path.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    allow_nan=False
                ) + "\n"
            )

    temporary.replace(path)


def main():
    OUTPUT_DIRECTORY.mkdir(exist_ok=True)

    examples = []
    errors = []
    empty_records = []
    source_counts = Counter()
    source_examples = Counter()

    for directory in SOURCE_DIRECTORIES:
        for path in sorted(Path(directory).glob("*.json")):
            source_counts[directory] += 1

            try:
                data = json.loads(
                    path.read_text(encoding="utf-8")
                )

                extracted = extract_record(
                    data, str(path)
                )

                if not extracted:
                    empty_records.append(str(path))

                examples.extend(extracted)
                source_examples[directory] += len(
                    extracted
                )

            except (
                ValueError,
                KeyError,
                TypeError,
                OSError
            ) as exc:
                errors.append({
                    "source": str(path),
                    "error": str(exc),
                })

    raw_count = len(examples)

    examples, duplicates, conflicts = deduplicate(
        examples
    )

    if not examples:
        raise RuntimeError(
            "No usable scientific examples"
        )

    partitions = split_examples(examples)

    manifest = {
        "engine": "SXE",
        "version": "1.0.0",
        "split_seed": SPLIT_SEED,
        "source_records": dict(source_counts),
        "source_examples": dict(source_examples),
        "total_source_records": sum(
            source_counts.values()
        ),
        "raw_examples": raw_count,
        "unique_examples": len(examples),
        "duplicate_examples": duplicates,
        "conflicting_identities_removed": conflicts,
        "records_without_examples": empty_records,
        "extraction_errors": errors,
        "partitions": {},
    }

    for name, records in partitions.items():
        write_jsonl(
            OUTPUT_DIRECTORY / f"{name}.jsonl",
            records
        )

        manifest["partitions"][name] = {
            "examples": len(records),
            "unique_seeds": len({
                item["seed"] for item in records
            }),
            "positive": sum(
                item["label"] for item in records
            ),
            "negative": sum(
                1 - item["label"] for item in records
            ),
            "domains": dict(Counter(
                item["domain"] for item in records
            )),
            "statuses": dict(Counter(
                item["status"] for item in records
            )),
        }

    (OUTPUT_DIRECTORY / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8",
    )

    print("\nSCIENTIFIC EXPERIENCE ENGINE")
    print(json.dumps(manifest, indent=2))
    print("\nDataset preparation complete.")


if __name__ == "__main__":
    main()
