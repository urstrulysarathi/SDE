
import json
from pathlib import Path

from evaluate_scientific import summarize, save_json


SOURCE = Path("evaluation009")
DESTINATION = Path("evaluation009_corrected")


def main():
    DESTINATION.mkdir(exist_ok=True)

    records = []
    corrections = 0

    original_report = json.loads(
        (SOURCE / "report.json").read_text()
    )

    for path in sorted(SOURCE.glob("seed_*.json")):
        record = json.loads(
            path.read_text(encoding="utf-8")
        )

        for method in (
            "baseline",
            "neural",
            "classical",
        ):
            evaluation = record[method]
            outcome = evaluation.get("outcome")

            submitted = False
            success = False

            if outcome is not None:
                if not isinstance(outcome, dict):
                    raise ValueError(
                        f"Invalid outcome: {path}"
                    )

                submitted = (
                    outcome.get("status")
                    == "submitted"
                )

                if submitted:
                    result = outcome.get("result")

                    if (
                        not isinstance(result, dict)
                        or type(result.get("success"))
                        is not bool
                    ):
                        raise ValueError(
                            f"Invalid result: {path}"
                        )

                    success = result["success"]

            if evaluation["success"] != success:
                corrections += 1

            evaluation["success"] = success
            evaluation["submitted"] = submitted

        records.append(record)

        save_json(
            DESTINATION / path.name,
            record,
        )

    if len(records) != original_report[
        "completed_investigations"
    ]:
        raise RuntimeError(
            "Investigation count mismatch"
        )

    report = {
        "benchmark": "009_corrected",
        "correction": (
            "Read independent success from "
            "outcome.result.success"
        ),
        "new_inference_calls": 0,
        "original_records_preserved": True,
        "corrected_success_indicators": corrections,
        "planned_investigations": original_report[
            "planned_investigations"
        ],
        "completed_investigations": len(records),
        "execution_errors": original_report[
            "execution_errors"
        ],
        "results": summarize(records),
    }

    save_json(
        DESTINATION / "report.json",
        report,
    )

    print("\nCORRECTED BENCHMARK 009")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
