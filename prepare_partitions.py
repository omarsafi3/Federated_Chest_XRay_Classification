from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_CLASS_NAMES = (
    "COVID-19",
    "Normal",
    "Pneumonia-Bacterial",
    "Pneumonia-Viral",
)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png"}


def parse_class_names(value: str) -> tuple[str, ...]:
    names = tuple(item.strip() for item in value.split(",") if item.strip())
    if not names:
        raise ValueError("At least one class name is required")
    return names


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit the central X-ray dataset and create reproducible FL partitions"
    )
    parser.add_argument("--source-central", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--min-per-class", type=int, default=5)
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASS_NAMES))
    parser.add_argument(
        "--link-mode",
        choices=("symlink", "hardlink", "copy"),
        default="symlink",
        help="How client files reference the source training images",
    )
    parser.add_argument(
        "--keep-exact-duplicates",
        action="store_true",
        help="Preserve exact duplicates. The default excludes redundant and train-test duplicates.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_paths(root: Path, class_name: str) -> list[Path]:
    class_root = root / class_name
    if not class_root.is_dir():
        raise FileNotFoundError(f"Missing class directory: {class_root}")
    return [
        path
        for path in sorted(class_root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]


def verify_images(paths: list[Path]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception as exc:  # Pillow reports the useful decoder-specific exception.
            errors.append({"path": str(path), "error": repr(exc)})
    return errors


def inspect_duplicates(
    split_paths: dict[str, dict[str, list[Path]]]
) -> tuple[dict[Path, str], list[list[dict[str, str]]]]:
    hashes: dict[Path, str] = {}
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for split, classes in split_paths.items():
        for class_name, paths in classes.items():
            for path in paths:
                file_hash = sha256(path)
                hashes[path] = file_hash
                grouped[file_hash].append(
                    {"split": split, "class": class_name, "path": str(path)}
                )
    duplicate_groups = [group for group in grouped.values() if len(group) > 1]
    return hashes, duplicate_groups


def select_clean_training_paths(
    train_paths: dict[str, list[Path]],
    hashes: dict[Path, str],
    duplicate_groups: list[list[dict[str, str]]],
    keep_duplicates: bool,
) -> tuple[dict[str, list[Path]], list[dict[str, str]]]:
    if keep_duplicates:
        return train_paths, []

    test_hashes = {
        hashes[Path(item["path"])]
        for group in duplicate_groups
        for item in group
        if item["split"] == "test"
    }
    kept: dict[str, list[Path]] = {}
    excluded: list[dict[str, str]] = []
    seen_train_hashes: set[str] = set()
    for class_name, paths in train_paths.items():
        kept[class_name] = []
        for path in paths:
            file_hash = hashes[path]
            reason = None
            if file_hash in test_hashes:
                reason = "exact_duplicate_of_test_image"
            elif file_hash in seen_train_hashes:
                reason = "redundant_exact_training_duplicate"
            if reason:
                excluded.append(
                    {
                        "class": class_name,
                        "path": str(path),
                        "sha256": file_hash,
                        "reason": reason,
                    }
                )
            else:
                seen_train_hashes.add(file_hash)
                kept[class_name].append(path)
    return kept, excluded


def iid_partition(
    paths_by_class: dict[str, list[Path]], num_clients: int, seed: int
) -> dict[int, dict[str, list[Path]]]:
    rng = random.Random(seed)
    result = {client_id: defaultdict(list) for client_id in range(num_clients)}
    for class_name, paths in paths_by_class.items():
        shuffled = list(paths)
        rng.shuffle(shuffled)
        for index, path in enumerate(shuffled):
            result[index % num_clients][class_name].append(path)
    return {client_id: dict(classes) for client_id, classes in result.items()}


def dirichlet_partition(
    paths_by_class: dict[str, list[Path]],
    num_clients: int,
    alpha: float,
    seed: int,
    min_per_class: int,
) -> dict[int, dict[str, list[Path]]]:
    if alpha <= 0:
        raise ValueError("Dirichlet alpha must be positive")
    rng = np.random.default_rng(seed)
    result = {client_id: defaultdict(list) for client_id in range(num_clients)}
    for class_name, original_paths in paths_by_class.items():
        paths = list(original_paths)
        rng.shuffle(paths)
        for _ in range(10_000):
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            remaining = len(paths) - num_clients * min_per_class
            if remaining < 0:
                raise ValueError(
                    f"Class {class_name} has fewer than {num_clients * min_per_class} images"
                )
            counts = rng.multinomial(remaining, proportions) + min_per_class
            if int(counts.sum()) == len(paths):
                break
        else:
            raise RuntimeError(f"Could not construct Dirichlet allocation for {class_name}")

        offset = 0
        for client_id, count in enumerate(counts.tolist()):
            result[client_id][class_name].extend(paths[offset : offset + count])
            offset += count
    return {client_id: dict(classes) for client_id, classes in result.items()}


def create_link(source: Path, destination: Path, mode: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if mode == "symlink":
        destination.symlink_to(os.path.relpath(source.resolve(), destination.parent.resolve()))
    elif mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def write_partition(
    name: str,
    allocation: dict[int, dict[str, list[Path]]],
    source_central: Path,
    output_root: Path,
    class_names: tuple[str, ...],
    link_mode: str,
    metadata: dict[str, object],
) -> Path:
    partition_root = output_root / name
    if partition_root.exists():
        raise FileExistsError(f"Partition already exists: {partition_root}")
    (partition_root / "clients").mkdir(parents=True)

    central_link = partition_root / "central_curated_sourour"
    if link_mode == "copy":
        shutil.copytree(source_central, central_link)
    else:
        central_link.symlink_to(
            os.path.relpath(source_central.resolve(), central_link.parent.resolve()),
            target_is_directory=True,
        )

    manifest_rows: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = {}
    for client_id in sorted(allocation):
        counts[f"client_{client_id}"] = {}
        for class_name in class_names:
            paths = allocation[client_id].get(class_name, [])
            counts[f"client_{client_id}"][class_name] = len(paths)
            for index, source in enumerate(paths):
                destination = (
                    partition_root
                    / "clients"
                    / f"client_{client_id}"
                    / class_name
                    / f"{index:05d}_{source.name}"
                )
                create_link(source, destination, link_mode)
                manifest_rows.append(
                    {
                        "partition": name,
                        "client_id": client_id,
                        "class": class_name,
                        "source": str(source),
                        "destination": str(destination.relative_to(partition_root)),
                    }
                )

    with (partition_root / "partition_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    total_by_client = {
        client: sum(class_counts.values()) for client, class_counts in counts.items()
    }
    distributions = {
        client: {
            class_name: count / total_by_client[client]
            for class_name, count in class_counts.items()
        }
        for client, class_counts in counts.items()
    }
    write_json(
        partition_root / "partition_summary.json",
        {
            **metadata,
            "name": name,
            "counts": counts,
            "total_by_client": total_by_client,
            "class_proportions_by_client": distributions,
            "total_training_images": sum(total_by_client.values()),
            "link_mode": link_mode,
        },
    )
    return partition_root


def main() -> None:
    args = parse_args()
    class_names = parse_class_names(args.classes)
    source = args.source_central.resolve()
    for split in ("train", "valid", "test"):
        if not (source / split).is_dir():
            raise FileNotFoundError(f"Missing source split: {source / split}")

    if args.output_root.exists() and args.force:
        shutil.rmtree(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)
    if any(args.output_root.iterdir()):
        raise FileExistsError(
            f"Output root is not empty: {args.output_root}. Use --force to replace it."
        )

    split_paths = {
        split: {class_name: image_paths(source / split, class_name) for class_name in class_names}
        for split in ("train", "valid", "test")
    }
    all_paths = [
        path
        for classes in split_paths.values()
        for paths in classes.values()
        for path in paths
    ]
    image_errors = verify_images(all_paths)
    if image_errors:
        write_json(args.output_root / "unreadable_images.json", image_errors)
        raise ValueError(f"Found {len(image_errors)} unreadable images")

    hashes, duplicate_groups = inspect_duplicates(split_paths)
    cleaned_train, excluded = select_clean_training_paths(
        split_paths["train"], hashes, duplicate_groups, args.keep_exact_duplicates
    )
    write_json(args.output_root / "exact_duplicate_groups.json", duplicate_groups)
    write_json(args.output_root / "excluded_training_images.json", excluded)

    source_counts = {
        split: {class_name: len(paths) for class_name, paths in classes.items()}
        for split, classes in split_paths.items()
    }
    cleaned_counts = {class_name: len(paths) for class_name, paths in cleaned_train.items()}
    audit = {
        "source_central": str(source),
        "classes": list(class_names),
        "source_counts": source_counts,
        "source_total": sum(sum(values.values()) for values in source_counts.values()),
        "cleaned_training_counts": cleaned_counts,
        "cleaned_training_total": sum(cleaned_counts.values()),
        "duplicate_hash_groups": len(duplicate_groups),
        "excluded_training_images": len(excluded),
        "all_images_readable": True,
        "keep_exact_duplicates": args.keep_exact_duplicates,
    }
    write_json(args.output_root / "source_dataset_audit.json", audit)

    common_metadata = {
        "seed": args.seed,
        "num_clients": args.num_clients,
        "classes": list(class_names),
        "cleaned": not args.keep_exact_duplicates,
        "excluded_training_images": len(excluded),
    }
    iid = iid_partition(cleaned_train, args.num_clients, args.seed)
    write_partition(
        f"iid_seed_{args.seed}",
        iid,
        source,
        args.output_root,
        class_names,
        args.link_mode,
        {**common_metadata, "partition_method": "class-stratified random"},
    )
    noniid = dirichlet_partition(
        cleaned_train,
        args.num_clients,
        args.dirichlet_alpha,
        args.seed,
        args.min_per_class,
    )
    alpha_label = str(args.dirichlet_alpha).replace(".", "p")
    write_partition(
        f"dirichlet_a{alpha_label}_seed_{args.seed}",
        noniid,
        source,
        args.output_root,
        class_names,
        args.link_mode,
        {
            **common_metadata,
            "partition_method": "Dirichlet label-distribution skew",
            "dirichlet_alpha": args.dirichlet_alpha,
            "min_per_class_per_client": args.min_per_class,
        },
    )
    print(json.dumps(audit, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
