from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score


DEFAULT_CLASS_NAMES = (
    "COVID-19",
    "Normal",
    "Pneumonia-Bacterial",
    "Pneumonia-Viral",
)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png"}
MODEL_ARCHITECTURE_VERSION = "se_resnet50v2_multiscale_align_v3"


def parse_class_names(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        names = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        names = tuple(value)
    if not names:
        raise ValueError("At least one class name is required")
    return names


def configure_runtime(seed: int) -> None:
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def se_block(
    input_tensor: tf.Tensor,
    se_ratio: int = 16,
    activation: str = "relu",
    kernel_initializer: str = "he_normal",
) -> tf.Tensor:
    input_channels = int(input_tensor.shape[-1])
    reduced_channels = max(1, input_channels // se_ratio)
    x = tf.keras.layers.GlobalAveragePooling2D()(input_tensor)
    x = tf.keras.layers.Reshape((1, 1, input_channels))(x)
    x = tf.keras.layers.Conv2D(
        reduced_channels,
        1,
        activation=activation,
        kernel_initializer=kernel_initializer,
    )(x)
    x = tf.keras.layers.Conv2D(
        input_channels,
        1,
        activation="sigmoid",
        kernel_initializer=kernel_initializer,
    )(x)
    return tf.keras.layers.Multiply()([input_tensor, x])


def build_improved_se_resnet(num_classes: int = 4) -> tf.keras.Model:
    base = tf.keras.applications.ResNet50V2(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3),
    )
    for layer in base.layers[:100]:
        layer.trainable = False

    x3 = se_block(base.get_layer("conv4_block6_out").output)
    x4 = se_block(base.get_layer("conv5_block3_out").output)
    x4 = tf.keras.layers.Conv2D(1024, 1, padding="same")(x4)
    # Align spatial resolution for the multi-scale residual addition. In the
    # TensorFlow/Keras 2.15 ResNet50V2 build both maps are already 7x7, so no
    # resize operation should be inserted. If another compatible Keras build
    # exposes unequal static sizes, deterministically pool the larger map to the
    # smaller resolution. This avoids ResizeNearestNeighborGrad, which has no
    # deterministic GPU implementation in TensorFlow 2.15.
    x3_height, x3_width = int(x3.shape[1]), int(x3.shape[2])
    x4_height, x4_width = int(x4.shape[1]), int(x4.shape[2])
    if (x3_height, x3_width) != (x4_height, x4_width):
        target_height = min(x3_height, x4_height)
        target_width = min(x3_width, x4_width)

        def pool_to_target(
            tensor: tf.Tensor,
            height: int,
            width: int,
            name: str,
        ) -> tf.Tensor:
            if (height, width) == (target_height, target_width):
                return tensor
            if height % target_height or width % target_width:
                raise ValueError(
                    "Cannot deterministically align ResNet feature maps: "
                    f"{(x3_height, x3_width)} versus {(x4_height, x4_width)}"
                )
            factor = (height // target_height, width // target_width)
            return tf.keras.layers.AveragePooling2D(
                pool_size=factor,
                strides=factor,
                padding="valid",
                name=name,
            )(tensor)

        x3 = pool_to_target(x3, x3_height, x3_width, "align_conv4_pool")
        x4 = pool_to_target(x4, x4_height, x4_width, "align_conv5_pool")
    x = tf.keras.layers.Add()([x3, x4])
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dense(
        512,
        activation="relu",
        kernel_regularizer=tf.keras.regularizers.l2(0.01),
    )(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs=base.input, outputs=outputs)


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            beta_1=0.9,
            beta_2=0.999,
        ),
        loss=tf.keras.losses.CategoricalCrossentropy(),
        metrics=["accuracy"],
    )


def make_directory_dataset(
    directory: Path,
    class_names: Sequence[str],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tf.data.Dataset:
    if not directory.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {directory}")
    dataset = tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="categorical",
        class_names=list(class_names),
        image_size=(224, 224),
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed if shuffle else None,
    )
    dataset = dataset.map(
        lambda images, labels: (tf.cast(images, tf.float32) / 255.0, labels),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options).prefetch(tf.data.AUTOTUNE)


def image_paths_for_roots(
    roots: Iterable[Path],
    class_names: Sequence[str],
) -> tuple[list[str], list[int]]:
    paths: list[str] = []
    labels: list[int] = []
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(f"Training root not found: {root}")
        for label, class_name in enumerate(class_names):
            class_dir = root / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Class directory not found: {class_dir}")
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    paths.append(str(path))
                    labels.append(label)
    if not paths:
        raise ValueError("No images were found in the centralized training roots")
    return paths, labels


def make_multi_root_dataset(
    roots: Iterable[Path],
    class_names: Sequence[str],
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> tuple[tf.data.Dataset, int]:
    paths, labels = image_paths_for_roots(roots, class_names)
    num_classes = len(class_names)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def decode(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        contents = tf.io.read_file(path)
        image = tf.io.decode_image(contents, channels=3, expand_animations=False)
        image.set_shape((None, None, 3))
        image = tf.image.resize(image, (224, 224))
        image = tf.cast(image, tf.float32) / 255.0
        return image, tf.one_hot(label, num_classes)

    dataset = dataset.map(
        decode,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.experimental_deterministic = True
    return dataset.with_options(options), len(paths)


def count_images(directory: Path) -> int:
    return sum(
        1
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def evaluate_model(model: tf.keras.Model, dataset: tf.data.Dataset) -> dict[str, object]:
    loss, keras_accuracy = model.evaluate(dataset, verbose=0)
    true_labels: list[int] = []
    predicted_labels: list[int] = []
    for images, labels in dataset:
        probabilities = model.predict_on_batch(images)
        true_labels.extend(np.argmax(labels.numpy(), axis=1).tolist())
        predicted_labels.extend(np.argmax(probabilities, axis=1).tolist())

    return {
        "loss": float(loss),
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "keras_accuracy": float(keras_accuracy),
        "macro_f1": float(f1_score(true_labels, predicted_labels, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(true_labels, predicted_labels)),
        "confusion_matrix": confusion_matrix(true_labels, predicted_labels).tolist(),
        "num_examples": len(true_labels),
    }


def append_csv(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)


def ensure_initial_weights(path: Path, seed: int, num_classes: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    configure_runtime(seed)
    model = build_improved_se_resnet(num_classes=num_classes)
    if path.exists():
        try:
            model.load_weights(path)
            return path
        except (ValueError, tf.errors.InvalidArgumentError) as exc:
            # A previous run may have produced a checkpoint with an older model
            # graph. Regenerate it rather than allowing a confusing shape error
            # later in centralized.py or fl_server.py.
            print(f"Ignoring incompatible initial checkpoint {path}: {exc}")
            path.unlink()
    model.save_weights(path)
    return path
