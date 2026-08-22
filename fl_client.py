from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

import flwr as fl

from common import (
    DEFAULT_CLASS_NAMES,
    append_csv,
    build_improved_se_resnet,
    compile_model,
    configure_runtime,
    count_images,
    make_directory_dataset,
    parse_class_names,
)


class XrayFlowerClient(fl.client.NumPyClient):
    def __init__(
        self,
        client_id: int,
        data_root: Path,
        results_dir: Path,
        class_names: tuple[str, ...],
        batch_size: int,
        local_epochs: int,
        learning_rate: float,
        seed: int,
    ) -> None:
        self.client_id = client_id
        self.local_epochs = local_epochs
        self.results_dir = results_dir
        self.model = build_improved_se_resnet(num_classes=len(class_names))
        compile_model(self.model, learning_rate)

        train_root = data_root / "clients" / f"client_{client_id}"
        validation_root = data_root / "central_curated_sourour" / "valid"
        self.train_dataset = make_directory_dataset(
            train_root,
            class_names,
            batch_size=batch_size,
            shuffle=True,
            seed=seed + client_id,
        )
        self.validation_dataset = make_directory_dataset(
            validation_root,
            class_names,
            batch_size=batch_size,
            shuffle=False,
            seed=seed,
        )
        self.train_examples = count_images(train_root)
        self.validation_examples = count_images(validation_root)

    def get_parameters(self, config: dict[str, object]):
        return self.model.get_weights()

    def fit(self, parameters, config: dict[str, object]):
        self.model.set_weights(parameters)
        history = self.model.fit(
            self.train_dataset,
            epochs=self.local_epochs,
            verbose=2,
        )
        validation_loss, validation_accuracy = self.model.evaluate(
            self.validation_dataset,
            verbose=0,
        )
        server_round = int(config.get("server_round", 0))
        row = {
            "server_round": server_round,
            "client_id": self.client_id,
            "train_examples": self.train_examples,
            "train_loss": float(history.history["loss"][-1]),
            "train_accuracy": float(history.history["accuracy"][-1]),
            "val_loss": float(validation_loss),
            "val_accuracy": float(validation_accuracy),
        }
        append_csv(self.results_dir / f"client_{self.client_id}_fit_metrics.csv", row)
        return self.model.get_weights(), self.train_examples, {
            "val_loss": float(validation_loss),
            "val_accuracy": float(validation_accuracy),
            "train_loss": float(history.history["loss"][-1]),
            "train_accuracy": float(history.history["accuracy"][-1]),
        }

    def evaluate(self, parameters, config: dict[str, object]):
        self.model.set_weights(parameters)
        loss, accuracy = self.model.evaluate(self.validation_dataset, verbose=0)
        return float(loss), self.validation_examples, {"accuracy": float(accuracy)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Four-client Flower X-ray trainer")
    parser.add_argument("--client-id", type=int, choices=range(4), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--server-address", default="127.0.0.1:8080")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--local-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASS_NAMES))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_runtime(args.seed + args.client_id)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    class_names = parse_class_names(args.classes)
    client = XrayFlowerClient(
        client_id=args.client_id,
        data_root=args.data_root,
        results_dir=args.results_dir,
        class_names=class_names,
        batch_size=args.batch_size,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    fl.client.start_numpy_client(server_address=args.server_address, client=client)


if __name__ == "__main__":
    main()

