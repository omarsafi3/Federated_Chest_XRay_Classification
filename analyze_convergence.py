from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare convergence using a pre-declared validation threshold rule"
    )
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument(
        "--fraction-of-best",
        type=float,
        default=0.95,
        help="First round reaching this fraction of the best validation balanced accuracy",
    )
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def first_threshold_round(
    rows: list[dict[str, str]], metric: str, fraction: float, round_key: str
) -> tuple[int | None, float | None, float | None]:
    usable = [row for row in rows if row.get(metric) not in (None, "")]
    if not usable:
        return None, None, None
    best = max(float(row[metric]) for row in usable)
    threshold = fraction * best
    for row in sorted(usable, key=lambda item: int(item[round_key])):
        if float(row[metric]) >= threshold:
            return int(row[round_key]), best, threshold
    return None, best, threshold


def main() -> None:
    args = parse_args()
    if not 0 < args.fraction_of_best <= 1:
        raise ValueError("--fraction-of-best must be in (0, 1]")

    records: list[dict[str, object]] = []
    for path in sorted(args.results_root.glob("*/centralized/seed_*/equivalent_round_metrics.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        round_number, best, threshold = first_threshold_round(
            [{key: str(value) for key, value in row.items()} for row in rows],
            "validation_balanced_accuracy",
            args.fraction_of_best,
            "equivalent_round",
        )
        records.append(
            {
                "partition": path.parents[2].name,
                "method": "centralized",
                "seed": int(path.parent.name.removeprefix("seed_")),
                "first_convergence_round": round_number,
                "best_validation_balanced_accuracy": best,
                "threshold": threshold,
            }
        )

    for path in sorted(args.results_root.glob("*/federated/*/seed_*/round_metrics.csv")):
        rows = [row for row in read_rows(path) if int(row["server_round"]) > 0]
        round_number, best, threshold = first_threshold_round(
            rows,
            "validation_balanced_accuracy",
            args.fraction_of_best,
            "server_round",
        )
        records.append(
            {
                "partition": path.parents[3].name,
                "method": path.parents[1].name,
                "seed": int(path.parent.name.removeprefix("seed_")),
                "first_convergence_round": round_number,
                "best_validation_balanced_accuracy": best,
                "threshold": threshold,
            }
        )

    if not records:
        raise FileNotFoundError("No completed convergence histories found")
    output = args.results_root / "convergence_analysis.csv"
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(output)


if __name__ == "__main__":
    main()
