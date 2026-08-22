from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import tensorflow as tf

from common import (
    DEFAULT_CLASS_NAMES,
    MODEL_ARCHITECTURE_VERSION,
    build_improved_se_resnet,
    compile_model,
    configure_runtime,
    ensure_initial_weights,
    evaluate_model,
    make_directory_dataset,
    make_multi_root_dataset,
    parse_class_names,
    write_json,
)


class EquivalentRoundEvaluator(tf.keras.callbacks.Callback):
    def __init__(
        self,
        validation_dataset: tf.data.Dataset,
        local_epochs: int,
        output_dir: Path,
    ) -> None:
        super().__init__()
        self.validation_dataset = validation_dataset
        self.local_epochs = local_epochs
        self.output_dir = output_dir
        self.rows: list[dict[str, object]] = []

    def on_epoch_end(self, epoch: int, logs: dict[str, float] | None = None) -> None:
        completed_epoch = epoch + 1
        if completed_epoch % self.local_epochs != 0:
            return
        equivalent_round = completed_epoch // self.local_epochs
        validation = evaluate_model(self.model, self.validation_dataset)
        row = {
            "equivalent_round": equivalent_round,
            "epoch": completed_epoch,
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"],
            "validation_macro_f1": validation["macro_f1"],
            "validation_balanced_accuracy": validation["balanced_accuracy"],
        }
        self.rows.append(row)
        write_json(
            self.output_dir / f"round_{equivalent_round:02d}_validation_metrics.json",
            validation,
        )

    def on_train_end(self, logs: dict[str, float] | None = None) -> None:
        write_json(self.output_dir / "equivalent_round_metrics.json", self.rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute-matched centralized baseline for the X-ray experiment"
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--shared-artifacts-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASS_NAMES))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = parse_class_names(args.classes)
    configure_runtime(args.seed)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    client_roots = [
        args.data_root / "clients" / f"client_{client_id}"
        for client_id in range(args.num_clients)
    ]
    validation_root = args.data_root / "central_curated_sourour" / "valid"
    test_root = args.data_root / "central_curated_sourour" / "test"

    train_dataset, train_examples = make_multi_root_dataset(
        client_roots,
        class_names,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
    )
    validation_dataset = make_directory_dataset(
        validation_root,
        class_names,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )
    test_dataset = make_directory_dataset(
        test_root,
        class_names,
        batch_size=args.batch_size,
        shuffle=False,
        seed=args.seed,
    )

    initial_weights = ensure_initial_weights(
        args.shared_artifacts_dir
        / f"seed_{args.seed}.{MODEL_ARCHITECTURE_VERSION}.initial.weights.h5",
        args.seed,
        len(class_names),
    )
    model = build_improved_se_resnet(num_classes=len(class_names))
    model.load_weights(initial_weights)
    compile_model(model, args.learning_rate)

    best_weights = args.results_dir / "best_validation.weights.h5"
    callbacks = [
        tf.keras.callbacks.CSVLogger(args.results_dir / "epoch_history.csv"),
        tf.keras.callbacks.ModelCheckpoint(
            best_weights,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            mode="min",
            verbose=1,
        ),
        EquivalentRoundEvaluator(
            validation_dataset,
            local_epochs=args.local_epochs,
            output_dir=args.results_dir,
        ),
    ]

    total_epochs = args.rounds * args.local_epochs
    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=total_epochs,
        callbacks=callbacks,
        verbose=2,
    )
    model.save_weights(args.results_dir / "final.weights.h5")

    final_validation = evaluate_model(model, validation_dataset)
    final_test = evaluate_model(model, test_dataset)
    model.load_weights(best_weights)
    best_validation = evaluate_model(model, validation_dataset)
    best_test = evaluate_model(model, test_dataset)

    write_json(
        args.results_dir / "summary.json",
        {
            "experiment": "centralized",
            "seed": args.seed,
            "classes": list(class_names),
            "num_clients": args.num_clients,
            "train_examples": train_examples,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "local_epochs_per_equivalent_round": args.local_epochs,
            "equivalent_rounds": args.rounds,
            "total_epochs": total_epochs,
            "initial_weights": str(initial_weights),
            "final_validation": final_validation,
            "final_test": final_test,
            "best_validation_checkpoint": best_validation,
            "best_validation_checkpoint_test": best_test,
        },
    )


if __name__ == "__main__":
    main()
