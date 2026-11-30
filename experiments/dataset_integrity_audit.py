
from __future__ import annotations

import hashlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image
from scipy.spatial.distance import cdist

from datasets.pneumonia import build_pneumonia_dataset

from experiments.ablation_audit import (
    load_json,
    save_json,
    require,
)


AUDIT_PATH = Path(
    "outputs/analysis/ablation_audit/"
    "ablation_audit.json"
)

VERIFICATION_PATH = Path(
    "outputs/analysis/checkpoint_verification/"
    "checkpoint_verification.json"
)

REPORT_ROOT = Path(
    "outputs/analysis/dataset_integrity_audit"
)

EXPECTED_COUNTS = {
    "train": 4708,
    "val": 524,
    "test": 624,
}

SPLITS = ("train", "val", "test")

IMAGE_SIZE = 64

HASH_THRESHOLD = 6
PIXEL_MAE_THRESHOLD = 0.03

HASH_BATCH_SIZE = 128
PIXEL_BATCH_SIZE = 256


def validate_raw_images(
    images,
    expected_count=None,
    expected_size=IMAGE_SIZE,
):
    images = np.asarray(images)

    if (
        images.ndim == 4
        and images.shape[-1] == 1
    ):
        images = images[..., 0]

    require(
        images.ndim == 3,
        "Expected raw grayscale images [N, H, W]",
    )

    require(
        images.shape[0] > 0,
        "Empty image array",
    )

    require(
        images.dtype == np.uint8,
        f"Unexpected image dtype: {images.dtype}",
    )

    require(
        images.shape[1:]
        == (expected_size, expected_size),
        f"Unexpected image shape: {images.shape}",
    )

    if expected_count is not None:
        require(
            images.shape[0] == expected_count,
            "Unexpected split size",
        )

    return np.ascontiguousarray(images)


def validate_labels(labels, expected_count):
    labels = np.asarray(labels).reshape(-1)

    require(
        labels.size == expected_count,
        "Label count mismatch",
    )

    require(
        np.isin(labels, [0, 1]).all(),
        "Invalid binary labels",
    )

    return labels.astype(np.int64)


def image_sha256(image):
    image = np.ascontiguousarray(image)

    digest = hashlib.sha256()

    header = (
        f"{image.dtype.str}|{image.shape}|"
    ).encode("utf-8")

    digest.update(header)
    digest.update(image.tobytes())

    return digest.hexdigest()


def ordered_fingerprint(hashes):
    digest = hashlib.sha256()

    for value in hashes:
        digest.update(
            bytes.fromhex(value)
        )

    return digest.hexdigest()


def difference_hash(image):
    resized = Image.fromarray(
        image
    ).resize(
        (9, 8),
        resample=Image.Resampling.LANCZOS,
    )

    pixels = np.asarray(
        resized,
        dtype=np.int16,
    )

    bits = (
        pixels[:, 1:]
        > pixels[:, :-1]
    )

    return bits.reshape(64)


def compute_dhashes(images):
    return np.stack(
        [
            difference_hash(image)
            for image in images
        ],
        axis=0,
    )


def image_pixel_mae(first, second):
    first = np.asarray(first)
    second = np.asarray(second)

    require(
        first.shape == second.shape,
        "Image shape mismatch",
    )

    differences = np.abs(
        first.astype(np.float64)
        - second.astype(np.float64)
    )

    return float(
        differences.mean() / 255.0
    )


def describe_split(images, hashes, labels=None):
    flat = images.reshape(
        len(images), -1
    )

    minimums = flat.min(axis=1)
    maximums = flat.max(axis=1)

    constant_indices = np.flatnonzero(
        minimums == maximums
    ).tolist()

    result = {
        "samples": int(len(images)),
        "image_shape": list(
            images.shape[1:]
        ),
        "dtype": str(images.dtype),
        "minimum_pixel": int(images.min()),
        "maximum_pixel": int(images.max()),
        "mean_pixel": float(images.mean()),
        "std_pixel": float(images.std()),
        "constant_images": len(
            constant_indices
        ),
        "constant_image_indices": (
            constant_indices
        ),
        "unique_image_hashes": len(
            set(hashes)
        ),
        "ordered_image_sha256": (
            ordered_fingerprint(hashes)
        ),
    }

    if labels is not None:
        result["class_counts"] = {
            "normal": int(
                (labels == 0).sum()
            ),
            "pneumonia": int(
                (labels == 1).sum()
            ),
        }

    else:
        result["class_counts"] = None

    return result


def find_exact_duplicates(
    split_hashes,
    split_labels=None,
):
    if split_labels is None:
        split_labels = {}

    owners = defaultdict(list)

    for split, hashes in split_hashes.items():
        for index, digest in enumerate(hashes):
            owner = {
                "split": split,
                "sample_index": index,
            }

            if split in split_labels:
                owner["label"] = int(
                    split_labels[split][index]
                )
            else:
                owner["label"] = None

            owners[digest].append(owner)

    duplicate_groups = []
    within_pairs = defaultdict(int)
    cross_pairs = defaultdict(int)

    split_order = {
        split: index
        for index, split
        in enumerate(split_hashes)
    }

    for digest, members in owners.items():
        if len(members) < 2:
            continue

        grouped = defaultdict(list)

        for member in members:
            grouped[
                member["split"]
            ].append(member)

        distinct_splits = sorted(
            grouped,
            key=split_order.get,
        )

        known_labels = {
            item["label"]
            for item in members
            if item["label"] is not None
        }

        duplicate_groups.append({
            "sha256": digest,
            "members": members,
            "member_count": len(members),
            "splits": distinct_splits,
            "cross_split": (
                len(distinct_splits) > 1
            ),
            "known_label_conflict": (
                len(known_labels) > 1
            ),
        })

        for split, group in grouped.items():
            count = len(group)

            within_pairs[split] += (
                count * (count - 1) // 2
            )

        for first, second in combinations(
            distinct_splits, 2
        ):
            cross_pairs[
                f"{first}__{second}"
            ] += (
                len(grouped[first])
                * len(grouped[second])
            )

    return {
        "groups": duplicate_groups,
        "within_split_pair_counts": {
            split: int(
                within_pairs.get(split, 0)
            )
            for split in split_hashes
        },
        "cross_split_pair_counts": {
            f"{first}__{second}": int(
                cross_pairs.get(
                    f"{first}__{second}",
                    0,
                )
            )
            for first, second in combinations(
                split_hashes, 2
            )
        },
        "known_label_conflict_groups": sum(
            row["known_label_conflict"]
            for row in duplicate_groups
        ),
    }


def scan_near_duplicates(
    first_split,
    second_split,
    first_images,
    second_images,
    first_hashes,
    second_hashes,
    first_dhashes,
    second_dhashes,
    hash_threshold=HASH_THRESHOLD,
    pixel_threshold=PIXEL_MAE_THRESHOLD,
):
    require(
        0 <= hash_threshold <= 64,
        "Invalid Hamming threshold",
    )

    require(
        0 <= pixel_threshold <= 1,
        "Invalid pixel threshold",
    )

    require(
        first_images.shape[1:]
        == second_images.shape[1:],
        "Split image shape mismatch",
    )

    first_hashes = np.asarray(
        first_hashes
    )

    second_hashes = np.asarray(
        second_hashes
    )

    first_dhashes = np.asarray(
        first_dhashes,
        dtype=bool,
    )

    second_dhashes = np.asarray(
        second_dhashes,
        dtype=bool,
    )

    require(
        first_dhashes.shape
        == (len(first_images), 64),
        "Invalid first dHash array",
    )

    require(
        second_dhashes.shape
        == (len(second_images), 64),
        "Invalid second dHash array",
    )

    records = []
    hash_candidates = 0

    for start in range(
        0,
        len(first_images),
        HASH_BATCH_SIZE,
    ):
        end = min(
            start + HASH_BATCH_SIZE,
            len(first_images),
        )

        distances = cdist(
            first_dhashes[start:end],
            second_dhashes,
            metric="hamming",
        )

        distances = np.rint(
            distances * 64
        ).astype(np.uint8)

        first_idx, second_idx = np.where(
            distances <= hash_threshold
        )

        first_idx = first_idx + start

        # Exact duplicates are reported separately.
        different_hashes = (
            first_hashes[first_idx]
            != second_hashes[second_idx]
        )

        first_idx = first_idx[
            different_hashes
        ]

        second_idx = second_idx[
            different_hashes
        ]

        hash_candidates += len(
            first_idx
        )

        for offset in range(
            0,
            len(first_idx),
            PIXEL_BATCH_SIZE,
        ):
            a = first_idx[
                offset:offset
                + PIXEL_BATCH_SIZE
            ]

            b = second_idx[
                offset:offset
                + PIXEL_BATCH_SIZE
            ]

            left = first_images[a].astype(
                np.float32
            )

            right = second_images[b].astype(
                np.float32
            )

            maes = np.abs(
                left - right
            ).mean(
                axis=(1, 2),
                dtype=np.float64,
            ) / 255.0

            accepted = np.flatnonzero(
                maes <= pixel_threshold
            )

            for index in accepted:
                i = int(a[index])
                j = int(b[index])

                records.append({
                    "first_split": first_split,
                    "first_index": i,
                    "second_split": second_split,
                    "second_index": j,
                    "hamming_distance": int(
                        distances[i - start, j]
                    ),
                    "pixel_mae": float(
                        maes[index]
                    ),
                })

    return {
        "first_split": first_split,
        "second_split": second_split,
        "total_pairs": int(
            len(first_images)
            * len(second_images)
        ),
        "hash_candidates_excluding_exact": (
            int(hash_candidates)
        ),
        "near_duplicate_candidates": len(
            records
        ),
        "records": records,
    }


def check_experiment_data_sources(
    audit_path=AUDIT_PATH,
    verification_path=VERIFICATION_PATH,
):
    audit = load_json(audit_path)
    verification = load_json(
        verification_path
    )

    require(
        audit["status"] == "PASSED",
        "Ablation audit has not passed",
    )

    require(
        verification["status"] == "PASSED",
        "Checkpoint verification has not passed",
    )

    roots = set()

    records = audit["experiments"]

    require(
        len(records) == 14,
        "Expected 14 verified experiments",
    )

    for record in records:
        require(
            record["status"] == "PASSED",
            "Experiment audit not passed",
        )

        directory = Path(
            record["directory"]
        )

        config = load_json(
            directory / "config.json"
        )

        require(
            config["dataset_name"]
            == "pneumoniamnist",
            "Unexpected dataset name",
        )

        require(
            config["image_size"]
            == IMAGE_SIZE,
            "Unexpected experiment image size",
        )

        roots.add(
            str(
                Path(
                    config["data_root"]
                ).resolve()
            )
        )

    require(
        len(roots) == 1,
        f"Inconsistent data roots: {roots}",
    )

    data_root = next(iter(roots))

    require(
        Path(data_root).is_dir(),
        f"Data root not found: {data_root}",
    )

    return data_root, records


def verify_validation_labels(
    labels,
    experiment_records,
):
    checked = 0

    for record in experiment_records:
        path = (
            Path(record["directory"])
            / "validation_predictions.csv"
        )

        predictions = pd.read_csv(path)

        require(
            np.array_equal(
                predictions[
                    "sample_index"
                ].to_numpy(),
                np.arange(len(labels)),
            ),
            f"Sample index mismatch: {path}",
        )

        require(
            np.array_equal(
                predictions[
                    "true_label"
                ].to_numpy(),
                labels,
            ),
            f"Validation label mismatch: {path}",
        )

        checked += 1

    return checked


def load_raw_splits(data_root):
    images_by_split = {}
    labels_by_split = {}

    for split in SPLITS:
        dataset = build_pneumonia_dataset(
            split=split,
            image_size=IMAGE_SIZE,
            root=data_root,
            download=False,
        )

        require(
            hasattr(dataset, "imgs"),
            f"Raw image array unavailable: {split}",
        )

        images = validate_raw_images(
            dataset.imgs,
            expected_count=(
                EXPECTED_COUNTS[split]
            ),
            expected_size=IMAGE_SIZE,
        )

        images_by_split[split] = images

        # Do not inspect test labels.
        if split != "test":
            require(
                hasattr(dataset, "labels"),
                f"Labels unavailable: {split}",
            )

            labels_by_split[split] = (
                validate_labels(
                    dataset.labels,
                    len(images),
                )
            )

    return (
        images_by_split,
        labels_by_split,
    )


def determine_status(
    descriptions,
    exact,
    near_count,
):
    has_constants = any(
        row["constant_images"] > 0
        for row in descriptions.values()
    )

    has_duplicates = bool(
        exact["groups"]
    )

    if (
        has_constants
        or has_duplicates
        or near_count > 0
    ):
        return "REVIEW_REQUIRED"

    return "PASSED"


def run_audit(
    audit_path=AUDIT_PATH,
    verification_path=VERIFICATION_PATH,
    report_root=REPORT_ROOT,
):
    report_root = Path(report_root)

    report_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_root, experiments = (
        check_experiment_data_sources(
            audit_path,
            verification_path,
        )
    )

    images, labels = load_raw_splits(
        data_root
    )

    checked_experiments = (
        verify_validation_labels(
            labels["val"],
            experiments,
        )
    )

    hashes = {}

    for split in SPLITS:
        hashes[split] = [
            image_sha256(image)
            for image in images[split]
        ]

    descriptions = {}

    for split in SPLITS:
        descriptions[split] = (
            describe_split(
                images[split],
                hashes[split],
                labels.get(split),
            )
        )

        print(
            f"{split.upper()} | "
            f"Samples={len(images[split])} | "
            f"Unique={len(set(hashes[split]))} | "
            f"Constant="
            f"{descriptions[split]['constant_images']}"
        )

    exact = find_exact_duplicates(
        hashes,
        labels,
    )

    dhashes = {
        split: compute_dhashes(
            images[split]
        )
        for split in SPLITS
    }

    comparisons = []
    near_records = []

    for first, second in combinations(
        SPLITS, 2
    ):
        result = scan_near_duplicates(
            first_split=first,
            second_split=second,
            first_images=images[first],
            second_images=images[second],
            first_hashes=hashes[first],
            second_hashes=hashes[second],
            first_dhashes=dhashes[first],
            second_dhashes=dhashes[second],
        )

        near_records.extend(
            result.pop("records")
        )

        comparisons.append(result)

        print(
            f"{first} vs {second} | "
            f"Pairs={result['total_pairs']} | "
            f"Hash candidates="
            f"{result['hash_candidates_excluding_exact']} | "
            f"Near candidates="
            f"{result['near_duplicate_candidates']}"
        )

    near_records.sort(
        key=lambda row: (
            row["pixel_mae"],
            row["hamming_distance"],
        )
    )

    status = determine_status(
        descriptions,
        exact,
        len(near_records),
    )

    exact_cross_groups = sum(
        row["cross_split"]
        for row in exact["groups"]
    )

    total_cross_pairs = sum(
        row["total_pairs"]
        for row in comparisons
    )

    report = {
        "status": status,
        "dataset": "pneumoniamnist",
        "data_root": data_root,
        "image_size": IMAGE_SIZE,
        "total_images": sum(
            len(value)
            for value in images.values()
        ),
        "validation_label_order_checks": (
            checked_experiments
        ),
        "splits": descriptions,
        "exact_duplicate_groups": len(
            exact["groups"]
        ),
        "exact_cross_split_groups": (
            exact_cross_groups
        ),
        "within_split_exact_pairs": (
            exact[
                "within_split_pair_counts"
            ]
        ),
        "cross_split_exact_pairs": (
            exact[
                "cross_split_pair_counts"
            ]
        ),
        "known_label_conflict_groups": (
            exact[
                "known_label_conflict_groups"
            ]
        ),
        "near_duplicate_candidates": len(
            near_records
        ),
        "near_duplicate_protocol": {
            "hash_type": "dhash_64",
            "maximum_hamming_distance": (
                HASH_THRESHOLD
            ),
            "maximum_normalized_pixel_mae": (
                PIXEL_MAE_THRESHOLD
            ),
            "exact_duplicates_excluded": True,
            "cross_split_only": True,
        },
        "total_cross_split_pairs": (
            total_cross_pairs
        ),
        "split_comparisons": comparisons,
        "patient_level_audit": "UNVERIFIED",
        "test_images_inspected": True,
        "test_labels_inspected": False,
        "test_model_inference": False,
        "training_performed": False,
        "dataset_modified": False,
        "limitations": [
            "Pixel-level audit at 64x64 resolution",
            "Patient identities and source study IDs "
            "not independently available",
            "Near-duplicate thresholds are heuristic",
            "Near-duplicate candidates need review",
            "Transformations may evade dHash or pixel MAE",
            "Within-split near duplicates not scanned",
            "Exact pixel matches do not prove "
            "same patient identity",
            "Historical training dataset fingerprints "
            "were not recorded",
            "A passed audit does not prove "
            "absence of all data leakage",
        ],
    }

    save_json(
        report_root
        / "dataset_integrity_audit.json",
        report,
    )

    save_json(
        report_root
        / "exact_duplicate_groups.json",
        exact["groups"],
    )

    pd.DataFrame(
        [
            {
                "split": split,
                **description,
            }
            for split, description
            in descriptions.items()
        ]
    ).to_csv(
        report_root
        / "dataset_split_statistics.csv",
        index=False,
    )

    pd.DataFrame(
        comparisons
    ).to_csv(
        report_root
        / "split_comparisons.csv",
        index=False,
    )

    pd.DataFrame(
        near_records,
        columns=[
            "first_split",
            "first_index",
            "second_split",
            "second_index",
            "hamming_distance",
            "pixel_mae",
        ],
    ).to_csv(
        report_root
        / "near_duplicate_candidates.csv",
        index=False,
    )

    fingerprint_rows = []

    for split in SPLITS:
        for index, digest in enumerate(
            hashes[split]
        ):
            fingerprint_rows.append({
                "split": split,
                "sample_index": index,
                "sha256": digest,
            })

    pd.DataFrame(
        fingerprint_rows
    ).to_csv(
        report_root
        / "image_fingerprints.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("DATASET INTEGRITY AUDIT COMPLETED")
    print("=" * 72)
    print(f"Status: {status}")

    print(
        f"Total images: "
        f"{report['total_images']}"
    )

    print(
        f"Validation label checks: "
        f"{checked_experiments}"
    )

    print(
        f"Exact duplicate groups: "
        f"{len(exact['groups'])}"
    )

    print(
        f"Exact cross-split groups: "
        f"{exact_cross_groups}"
    )

    print(
        f"Cross-split pairs checked: "
        f"{total_cross_pairs}"
    )

    print(
        f"Near-duplicate candidates: "
        f"{len(near_records)}"
    )

    print("Patient-level audit: UNVERIFIED")
    print("Test labels inspected: False")
    print("Test model inference: False")
    print("Dataset modified: False")
    print(f"Reports saved in: {report_root}")
    print("=" * 72)

    return report


if __name__ == "__main__":
    result = run_audit()

    raise SystemExit(
        0 if result["status"] == "PASSED"
        else 2
    )
