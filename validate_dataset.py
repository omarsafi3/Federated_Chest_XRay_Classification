from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and fingerprint the original dataset")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-clients", type=int, default=4)
    parser.add_argument("--expected-train", type=int)
    parser.add_argument("--expected-test", type=int, default=1705)
    parser.add_argument("--classes", default=",".join(DEFAULT_CLASS_NAMES))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = parse_class_names(args.classes)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    locations: list[tuple[str, Path]] = [
        (f"client_{client_id}", args.data_root / "clients" / f"client_{client_id}")
        for client_id in range(args.num_clients)
    ]
    locations.extend(
        [
            ("valid", args.data_root / "central_curated_sourour" / "valid"),
            ("test", args.data_root / "central_curated_sourour" / "test"),
        ]
    )

    rows: list[dict[str, object]] = []
    counts: dict[str, dict[str, int]] = {}
    hashes: dict[str, list[dict[str, object]]] = defaultdict(list)
    for split_name, split_root in locations:
        counts[split_name] = {}
        if not split_root.is_dir():
            raise FileNotFoundError(f"Missing dataset location: {split_root}")
        for class_name in class_names:
            class_root = split_root / class_name
            if not class_root.is_dir():
                raise FileNotFoundError(f"Missing class directory: {class_root}")
            image_paths = [
                path
                for path in sorted(class_root.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]
            counts[split_name][class_name] = len(image_paths)
            for path in image_paths:
                file_hash = sha256(path)
                row = {
                    "split": split_name,
                    "class": class_name,
                    "path": str(path.relative_to(args.data_root)),
                    "bytes": path.stat().st_size,
                    "sha256": file_hash,
                }
                rows.append(row)
                hashes[file_hash].append(row)

    if not rows:
        raise ValueError("No supported image files were found")

    with (args.output_dir / "dataset_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    duplicate_groups = [group for group in hashes.values() if len(group) > 1]
    leakage_groups = [
        group
        for group in duplicate_groups
        if len({str(item["split"]) for item in group}) > 1
    ]
    total_train = sum(
        sum(counts[f"client_{client_id}"].values())
        for client_id in range(args.num_clients)
    )
    total_valid = sum(counts["valid"].values())
    total_test = sum(counts["test"].values())
    summary = {
        "classes": list(class_names),
        "counts": counts,
        "total_train": total_train,
        "total_valid": total_valid,
        "total_test": total_test,
        "expected_train": args.expected_train,
        "expected_test": args.expected_test,
        "train_count_matches_expected": (
            None if args.expected_train is None else total_train == args.expected_train
        ),
        "test_count_matches_expected": (
            None if args.expected_test is None else total_test == args.expected_test
        ),
        "duplicate_hash_groups": len(duplicate_groups),
        "cross_split_leakage_groups": len(leakage_groups),
    }
    write_json(args.output_dir / "dataset_summary.json", summary)
    write_json(args.output_dir / "cross_split_duplicates.json", leakage_groups)
    print(summary)


if __name__ == "__main__":
    main()
