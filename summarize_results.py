from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from common import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate the multi-seed CV verification")
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--recursive", action="store_true")
    return parser.parse_args()


def read_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def mean_std(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def main() -> None:
    args = parse_args()
    rows: list[dict[str, object]] = []

    centralized_pattern = (
        args.results_root.glob("*/centralized/seed_*/summary.json")
        if args.recursive
        else (args.results_root / "centralized").glob("seed_*/summary.json")
    )
    for summary_path in sorted(centralized_pattern):
        summary = read_json(summary_path)
        metrics = summary["best_validation_checkpoint_test"]
        rows.append(
            {
                "experiment": (
                    f"{summary_path.parent.parent.parent.name}/centralized"
                    if args.recursive
                    else "centralized"
                ),
                "seed": summary["seed"],
                "test_accuracy": metrics["accuracy"],
                "test_macro_f1": metrics["macro_f1"],
                "test_balanced_accuracy": metrics["balanced_accuracy"],
                "selected_round": "",
            }
        )

    for strategy in ("fedavg", "inverse_val_loss"):
        federated_pattern = (
            args.results_root.glob(f"*/federated/{strategy}/seed_*/summary.json")
            if args.recursive
            else (args.results_root / "federated" / strategy).glob("seed_*/summary.json")
        )
        for summary_path in sorted(federated_pattern):
            summary = read_json(summary_path)
            metrics = summary.get("best_validation_checkpoint_test")
            if metrics is None:
                continue
            rows.append(
                {
                    "experiment": (
                        f"{summary_path.parent.parent.parent.parent.name}/{strategy}"
                        if args.recursive
                        else strategy
                    ),
                    "seed": summary["seed"],
                    "test_accuracy": metrics["accuracy"],
                    "test_macro_f1": metrics["macro_f1"],
                    "test_balanced_accuracy": metrics["balanced_accuracy"],
                    "selected_round": summary["best_validation_round"],
                }
            )

    if not rows:
        raise FileNotFoundError("No completed experiment summaries were found")

    csv_path = args.results_root / "cv_verification_runs.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        experiment = str(row["experiment"])
        for metric in ("test_accuracy", "test_macro_f1", "test_balanced_accuracy"):
            grouped[experiment][metric].append(float(row[metric]))

    summary = {
        experiment: {
            metric: mean_std(values)
            for metric, values in metrics.items()
        }
        for experiment, metrics in grouped.items()
    }
    write_json(args.results_root / "cv_verification_summary.json", summary)

    lines = [
        "# CV Verification Summary",
        "",
        "Checkpoint selection uses validation loss. Values below are test-set mean ± sample standard deviation across completed seeds.",
        "",
        "| Experiment | Seeds | Test accuracy | Macro-F1 | Balanced accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for experiment, values in summary.items():
        lines.append(
            "| {name} | {n} | {acc:.4f} ± {acc_std:.4f} | {f1:.4f} ± {f1_std:.4f} | {bal:.4f} ± {bal_std:.4f} |".format(
                name=experiment,
                n=values["test_accuracy"]["n"],
                acc=values["test_accuracy"]["mean"],
                acc_std=values["test_accuracy"]["std"],
                f1=values["test_macro_f1"]["mean"],
                f1_std=values["test_macro_f1"]["std"],
                bal=values["test_balanced_accuracy"]["mean"],
                bal_std=values["test_balanced_accuracy"]["std"],
            )
        )
    (args.results_root / "cv_verification_summary.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
