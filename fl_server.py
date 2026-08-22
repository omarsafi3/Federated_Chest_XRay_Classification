from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path
from typing import Optional

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import flwr as fl
import numpy as np
import tensorflow as tf
from flwr.common import FitRes, Parameters, Scalar, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_proxy import ClientProxy

from common import (
    DEFAULT_CLASS_NAMES,
    MODEL_ARCHITECTURE_VERSION,
    append_csv,
    build_improved_se_resnet,
    compile_model,
    configure_runtime,
    ensure_initial_weights,
    evaluate_model,
    make_directory_dataset,
    parse_class_names,
    write_json,
)


def weighted_fit_metrics(metrics: list[tuple[int, dict[str, Scalar]]]) -> dict[str, Scalar]:
    total_examples = sum(num_examples for num_examples, _ in metrics)
    if total_examples == 0:
        return {}
    keys = sorted({key for _, values in metrics for key in values})
    aggregated: dict[str, Scalar] = {}
    for key in keys:
        numeric_values = [
            (num_examples, float(values[key]))
            for num_examples, values in metrics
            if key in values and isinstance(values[key], (int, float))
        ]
        denominator = sum(num_examples for num_examples, _ in numeric_values)
        if denominator:
            aggregated[key] = sum(
                num_examples * value for num_examples, value in numeric_values
            ) / denominator
    return aggregated


class InverseValidationLossStrategy(fl.server.strategy.FedAvg):
    """Original intended aggregation: client weight is proportional to 1/val_loss."""

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list[tuple[ClientProxy, FitRes] | BaseException],
    ) -> tuple[Optional[Parameters], dict[str, Scalar]]:
        if not results:
            return None, {}
        if failures and not self.accept_failures:
            return None, {}

        client_arrays: list[list[np.ndarray]] = []
        inverse_weights: list[float] = []
        for _, fit_res in results:
            if "val_loss" not in fit_res.metrics:
                raise KeyError(
                    "Inverse-validation-loss aggregation requires every client to return val_loss"
                )
            validation_loss = float(fit_res.metrics["val_loss"])
            inverse_weights.append(1.0 / max(validation_loss, 1e-9))
            client_arrays.append(parameters_to_ndarrays(fit_res.parameters))

        denominator = float(sum(inverse_weights))
        aggregated_arrays = [
            sum(
                client_arrays[client_index][layer_index] * inverse_weights[client_index]
                for client_index in range(len(client_arrays))
            )
            / denominator
            for layer_index in range(len(client_arrays[0]))
        ]
        aggregated_metrics = weighted_fit_metrics(
            [(fit_res.num_examples, fit_res.metrics) for _, fit_res in results]
        )
        return ndarrays_to_parameters(aggregated_arrays), aggregated_metrics


class CentralEvaluator:
    def __init__(
        self,
        model: tf.keras.Model,
        validation_dataset: tf.data.Dataset,
        test_dataset: tf.data.Dataset,
        results_dir: Path,
        strategy_name: str,
        seed: int,
    ) -> None:
        self.model = model
        self.validation_dataset = validation_dataset
        self.test_dataset = test_dataset
        self.results_dir = results_dir
        self.strategy_name = strategy_name
        self.seed = seed
        self.best_validation_loss = float("inf")
        self.best_round: int | None = None
        self.rows: list[dict[str, object]] = []

    def __call__(
        self,
        server_round: int,
        parameters: list[np.ndarray],
        config: dict[str, Scalar],
    ) -> tuple[float, dict[str, Scalar]]:
        self.model.set_weights(parameters)
        validation = evaluate_model(self.model, self.validation_dataset)

        row = {
            "strategy": self.strategy_name,
            "seed": self.seed,
            "server_round": server_round,
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_macro_f1": validation["macro_f1"],
            "validation_balanced_accuracy": validation["balanced_accuracy"],
        }
        self.rows.append(row)
        append_csv(self.results_dir / "round_metrics.csv", row)
        write_json(
            self.results_dir / f"round_{server_round:02d}_details.json",
            {"validation": validation},
        )
        self.model.save_weights(self.results_dir / "latest.weights.h5")

        if float(validation["loss"]) < self.best_validation_loss:
            self.best_validation_loss = float(validation["loss"])
            self.best_round = server_round
            self.model.save_weights(self.results_dir / "best_validation.weights.h5")

        return float(validation["loss"]), {
            "validation_loss": float(validation["loss"]),
            "validation_accuracy": float(validation["accuracy"]),
            "validation_macro_f1": float(validation["macro_f1"]),
            "validation_balanced_accuracy": float(validation["balanced_accuracy"]),
        }

    def finalize(self) -> None:
        best_row = next(
            (row for row in self.rows if row["server_round"] == self.best_round),
            None,
        )
        final_validation = None
        final_test = None
        best_validation = None
        best_test = None
        latest_path = self.results_dir / "latest.weights.h5"
        best_path = self.results_dir / "best_validation.weights.h5"
        if latest_path.exists():
            self.model.load_weights(latest_path)
            final_validation = evaluate_model(self.model, self.validation_dataset)
            final_test = evaluate_model(self.model, self.test_dataset)
        if best_path.exists():
            self.model.load_weights(best_path)
            best_validation = evaluate_model(self.model, self.validation_dataset)
            best_test = evaluate_model(self.model, self.test_dataset)

        write_json(
            self.results_dir / "summary.json",
            {
                "experiment": "federated",
                "strategy": self.strategy_name,
                "seed": self.seed,
                "best_validation_round": self.best_round,
                "best_validation_selected_metrics": best_row,
                "best_validation_checkpoint": best_validation,
                "best_validation_checkpoint_test": best_test,
                "final_round_metrics": self.rows[-1] if self.rows else None,
                "final_validation": final_validation,
                "final_test": final_test,
                "rounds_recorded_including_round_zero": len(self.rows),
            },
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flower server for the CV verification run")
    parser.add_argument("--strategy", choices=("fedavg", "inverse_val_loss"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--shared-artifacts-dir", type=Path, required=True)
    parser.add_argument("--server-address", default="0.0.0.0:8080")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--min-clients", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASS_NAMES))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = parse_class_names(args.classes)
    configure_runtime(args.seed)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    validation_dataset = make_directory_dataset(
        args.data_root / "central_curated_sourour" / "valid",
        class_names,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )
    test_dataset = make_directory_dataset(
        args.data_root / "central_curated_sourour" / "test",
        class_names,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    initial_weights_path = ensure_initial_weights(
        args.shared_artifacts_dir
        / f"seed_{args.seed}.{MODEL_ARCHITECTURE_VERSION}.initial.weights.h5",
        args.seed,
        len(class_names),
    )
    model = build_improved_se_resnet(num_classes=len(class_names))
    model.load_weights(initial_weights_path)
    compile_model(model, args.learning_rate)
    initial_parameters = ndarrays_to_parameters(model.get_weights())

    evaluator = CentralEvaluator(
        model=model,
        validation_dataset=validation_dataset,
        test_dataset=test_dataset,
        results_dir=args.results_dir,
        strategy_name=args.strategy,
        seed=args.seed,
    )
    strategy_class = (
        fl.server.strategy.FedAvg
        if args.strategy == "fedavg"
        else InverseValidationLossStrategy
    )
    strategy = strategy_class(
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=args.min_clients,
        min_evaluate_clients=0,
        min_available_clients=args.min_clients,
        accept_failures=False,
        initial_parameters=initial_parameters,
        evaluate_fn=evaluator,
        on_fit_config_fn=lambda server_round: {"server_round": server_round},
        fit_metrics_aggregation_fn=weighted_fit_metrics,
    )

    write_json(
        args.results_dir / "run_config.json",
        {
            "strategy": args.strategy,
            "seed": args.seed,
            "rounds": args.rounds,
            "min_clients": args.min_clients,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "classes": list(class_names),
            "initial_weights": str(initial_weights_path),
            "python": sys.version,
            "platform": platform.platform(),
            "tensorflow": tf.__version__,
            "flower": fl.__version__,
            "gpu_devices": [device.name for device in tf.config.list_physical_devices("GPU")],
            "tensorflow_build": tf.sysconfig.get_build_info(),
        },
    )

    fl.server.start_server(
        server_address=args.server_address,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
    )
    evaluator.finalize()


if __name__ == "__main__":
    main()
