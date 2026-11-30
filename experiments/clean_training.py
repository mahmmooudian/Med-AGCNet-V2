
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from torch.utils.data import (
    DataLoader,
    RandomSampler,
    Subset,
)

import main as project_main
import training.pipeline as pipeline

from datasets.dataloader import build_dataloaders

from experiments.ablation_audit import require

from experiments.dataset_integrity_audit import (
    SPLITS,
    EXPECTED_COUNTS,
    validate_raw_images,
    validate_labels,
    image_sha256,
    ordered_fingerprint,
    find_exact_duplicates,
)

from experiments.deduplication_plan import (
    build_plan,
    class_counts,
    fingerprint_subset,
)


MANIFEST_PATH = Path(
    "outputs/analysis/deduplication_plan/"
    "deduplication_manifest.json"
)


class CleanTrainingSubset(Subset):

    def __init__(self, dataset, indices):
        indices = list(indices)

        require(
            len(indices) > 0,
            "Empty clean training subset",
        )

        require(
            all(type(i) is int for i in indices),
            "Invalid index type",
        )

        require(
            len(set(indices)) == len(indices),
            "Duplicate subset indices",
        )

        require(
            all(
                0 <= i < len(dataset)
                for i in indices
            ),
            "Subset index out of range",
        )

        super().__init__(
            dataset,
            indices,
        )

        labels = validate_labels(
            dataset.labels,
            len(dataset),
        )

        self.labels = labels[
            np.asarray(
                indices,
                dtype=np.int64,
            )
        ].copy()

        self.targets = self.labels


class HeldOutLoader:

    def __init__(self, loader):
        self._length = len(loader)

    def __len__(self):
        return self._length

    def __iter__(self):
        raise RuntimeError(
            "Test inference is forbidden "
            "during formal training"
        )


def read_manifest(path=MANIFEST_PATH):
    path = Path(path)

    raw = path.read_bytes()

    manifest = json.loads(
        raw.decode("utf-8-sig")
    )

    digest = hashlib.sha256(
        raw
    ).hexdigest()

    return manifest, digest


def label_fingerprint(labels):
    labels = np.asarray(
        labels,
        dtype="<i8",
    ).reshape(-1)

    return hashlib.sha256(
        labels.tobytes()
    ).hexdigest()


def validate_manifest(
    loaders,
    manifest,
    data_root,
    expected_counts=EXPECTED_COUNTS,
):
    require(
        manifest["status"] == "PLAN_VALIDATED",
        "Manifest has not been validated",
    )

    require(
        manifest["schema_version"] == 1,
        "Unsupported manifest version",
    )

    require(
        manifest["dataset"] == "pneumoniamnist",
        "Unexpected dataset",
    )

    require(
        manifest["image_size"] == 64,
        "Manifest resolution mismatch",
    )

    require(
        Path(data_root).resolve()
        == Path(
            manifest["source_data_root"]
        ).resolve(),
        "Manifest data root mismatch",
    )

    require(
        set(loaders) == set(SPLITS),
        "Missing dataset loaders",
    )

    hashes = {}
    labels = {}
    source_fingerprints = {}

    for split in SPLITS:
        dataset = loaders[split].dataset

        images = validate_raw_images(
            dataset.imgs,
            expected_count=expected_counts[split],
            expected_size=64,
        )

        hashes[split] = [
            image_sha256(image)
            for image in images
        ]

        fingerprint = ordered_fingerprint(
            hashes[split]
        )

        require(
            fingerprint
            == manifest[
                "source_fingerprints"
            ][split],
            f"Dataset fingerprint mismatch: {split}",
        )

        source_fingerprints[split] = fingerprint

        # Test labels are not inspected.
        if split != "test":
            labels[split] = validate_labels(
                dataset.labels,
                len(images),
            )

    exact = find_exact_duplicates(
        hashes,
        labels,
    )

    require(
        exact["known_label_conflict_groups"] == 0,
        "Duplicate label conflict",
    )

    # Recompute the plan instead of blindly trusting
    # indices from the JSON file.
    expected_plan = build_plan(hashes)

    require(
        manifest["indices"] == expected_plan,
        "Manifest indices differ from verified plan",
    )

    plan = expected_plan

    train_keep = plan[
        "train_keep_indices"
    ]

    val_keep = plan[
        "validation_keep_indices"
    ]

    retrospective_val = plan[
        "retrospective_validation_keep_indices"
    ]

    official_test = plan[
        "official_test_keep_indices"
    ]

    unique_test = plan[
        "deduplicated_test_keep_indices"
    ]

    counts = {
        "train_original": len(hashes["train"]),
        "train_retained": len(train_keep),
        "train_removed": len(
            plan["train_removed_indices"]
        ),
        "validation": len(val_keep),
        "retrospective_validation": len(
            retrospective_val
        ),
        "official_test": len(official_test),
        "deduplicated_test": len(unique_test),
    }

    require(
        counts == manifest["counts"],
        "Manifest sample counts mismatch",
    )

    retained_fingerprints = {
        "train": fingerprint_subset(
            hashes["train"],
            train_keep,
        ),
        "validation": fingerprint_subset(
            hashes["val"],
            val_keep,
        ),
        "retrospective_validation": (
            fingerprint_subset(
                hashes["val"],
                retrospective_val,
            )
        ),
        "official_test": fingerprint_subset(
            hashes["test"],
            official_test,
        ),
        "deduplicated_test": fingerprint_subset(
            hashes["test"],
            unique_test,
        ),
    }

    require(
        retained_fingerprints
        == manifest["retained_fingerprints"],
        "Retained fingerprint mismatch",
    )

    train_counts = class_counts(
        labels["train"],
        train_keep,
    )

    val_counts = class_counts(
        labels["val"],
        val_keep,
    )

    retrospective_counts = class_counts(
        labels["val"],
        retrospective_val,
    )

    require(
        train_counts
        == manifest[
            "clean_training_class_counts"
        ],
        "Training class counts mismatch",
    )

    require(
        val_counts
        == manifest[
            "validation_class_counts"
        ],
        "Validation class counts mismatch",
    )

    require(
        retrospective_counts
        == manifest[
            "retrospective_validation_class_counts"
        ],
        "Retrospective class counts mismatch",
    )

    retained_train_hashes = [
        hashes["train"][index]
        for index in train_keep
    ]

    train_set = set(
        retained_train_hashes
    )

    val_set = set(hashes["val"])
    test_set = set(hashes["test"])

    require(
        len(train_set)
        == len(retained_train_hashes),
        "Internal training duplicates remain",
    )

    require(
        not (train_set & val_set),
        "Train/Validation overlap remains",
    )

    require(
        not (train_set & test_set),
        "Train/Test overlap remains",
    )

    require(
        not (val_set & test_set),
        "Validation/Test overlap remains",
    )

    return {
        "status": "PASSED",
        "counts": counts,
        "train_indices": train_keep,
        "source_fingerprints": (
            source_fingerprints
        ),
        "retained_fingerprints": (
            retained_fingerprints
        ),
        "train_class_counts": train_counts,
        "validation_class_counts": val_counts,
        "train_label_sha256": label_fingerprint(
            labels["train"][train_keep]
        ),
        "validation_label_sha256": (
            label_fingerprint(
                labels["val"]
            )
        ),
        "train_validation_exact_overlap": 0,
        "train_test_exact_overlap": 0,
        "validation_test_exact_overlap": 0,
        "internal_training_duplicates": 0,
        "test_labels_inspected": False,
        "patient_level_audit": "UNVERIFIED",
    }


def replace_training_loader(
    original_loader,
    keep_indices,
):
    require(
        original_loader.num_workers == 0,
        "Clean training requires num_workers=0",
    )

    require(
        isinstance(
            original_loader.sampler,
            RandomSampler,
        ),
        "Expected shuffled training loader",
    )

    require(
        not original_loader.sampler.replacement,
        "Sampling with replacement is unsupported",
    )

    require(
        original_loader.generator is not None,
        "Training loader has no seeded generator",
    )

    require(
        original_loader.batch_size is not None,
        "Training batch size is unavailable",
    )

    require(
        not original_loader.drop_last,
        "Training must retain the last batch",
    )

    dataset = CleanTrainingSubset(
        original_loader.dataset,
        keep_indices,
    )

    return DataLoader(
        dataset,
        batch_size=original_loader.batch_size,
        shuffle=True,
        generator=original_loader.generator,
        num_workers=0,
        pin_memory=original_loader.pin_memory,
        drop_last=False,
        collate_fn=original_loader.collate_fn,
        worker_init_fn=(
            original_loader.worker_init_fn
        ),
    )


def prepare_clean_loaders(
    loaders,
    manifest,
    data_root,
    expected_counts=EXPECTED_COUNTS,
):
    verification = validate_manifest(
        loaders,
        manifest,
        data_root,
        expected_counts=expected_counts,
    )

    clean_loaders = dict(loaders)

    clean_loaders["train"] = (
        replace_training_loader(
            loaders["train"],
            verification["train_indices"],
        )
    )

    clean_loaders["test"] = HeldOutLoader(
        loaders["test"]
    )

    require(
        len(clean_loaders["train"].dataset)
        == verification["counts"][
            "train_retained"
        ],
        "Clean training length mismatch",
    )

    require(
        clean_loaders["val"]
        is loaders["val"],
        "Validation loader changed",
    )

    return clean_loaders, verification


def validate_formal_config(config):
    require(
        config.run_type == "formal",
        "Clean training requires "
        "--run-type formal",
    )

    require(
        config.dataset_name == "pneumoniamnist",
        "Unsupported formal dataset",
    )

    require(
        config.image_size == 64,
        "Current manifest supports "
        "64x64 images only",
    )

    require(
        config.num_workers == 0,
        "Expected num_workers=0",
    )


def run_directory(config):
    return (
        Path(config.output_dir)
        / config.run_type
        / config.experiment_name
        / f"seed_{config.seed}"
    )


def write_provenance(
    directory,
    verification,
    manifest_digest,
    config,
):
    directory = Path(directory)

    require(
        directory.is_dir(),
        "Training output directory "
        "has not been created",
    )

    provenance = {
        **verification,
        "manifest_path": str(
            MANIFEST_PATH.resolve()
        ),
        "manifest_sha256": manifest_digest,
        "dataset_protocol": (
            "exact_deduplicated_pneumonia64"
        ),
        "model": config.model_name,
        "seed": config.seed,
        "image_size": config.image_size,
        "run_type": config.run_type,
        "test_loader_locked": True,
    }

    path = directory / "dataset_provenance.json"

    # Do not overwrite a previous run's provenance.
    with path.open(
        "x",
        encoding="utf-8",
    ) as file:
        json.dump(
            provenance,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    return path


def print_verification(verification):
    counts = verification["counts"]

    print("\n" + "=" * 72)
    print("CLEAN DATASET VERIFICATION")
    print("=" * 72)

    print("Status: PASSED")

    print(
        f"Original Train: "
        f"{counts['train_original']}"
    )

    print(
        f"Clean Train: "
        f"{counts['train_retained']}"
    )

    print(
        f"Removed Train: "
        f"{counts['train_removed']}"
    )

    print(
        f"Validation: "
        f"{counts['validation']}"
    )

    print(
        f"Official Test: "
        f"{counts['official_test']}"
    )

    print(
        "Training class counts: "
        f"{verification['train_class_counts']}"
    )

    print("Train/Validation exact overlap: 0")
    print("Internal training duplicates: 0")
    print("Dataset fingerprints: VERIFIED")
    print("Test loader: LOCKED")
    print("Patient-level audit: UNVERIFIED")
    print("=" * 72)


def check_only(config, manifest):
    loaders = build_dataloaders(
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        seed=config.seed,
        root=config.data_root,
        download=False,
    )

    _, verification = prepare_clean_loaders(
        loaders,
        manifest,
        config.data_root,
    )

    print_verification(
        verification
    )

    return verification


def run_clean_training(
    config,
    manifest,
    manifest_digest,
    show_progress=True,
):
    validate_formal_config(
        config
    )

    original_factory = (
        pipeline.build_dataloaders
    )

    factory_calls = 0

    def clean_factory(*args, **kwargs):
        nonlocal factory_calls

        factory_calls += 1

        require(
            factory_calls == 1,
            "Unexpected repeated loader creation",
        )

        original_loaders = original_factory(
            *args,
            **kwargs,
        )

        clean_loaders, verification = (
            prepare_clean_loaders(
                original_loaders,
                manifest,
                config.data_root,
            )
        )

        print_verification(
            verification
        )

        provenance_path = write_provenance(
            run_directory(config),
            verification,
            manifest_digest,
            config,
        )

        print(
            f"Dataset provenance: "
            f"{provenance_path}"
        )

        return clean_loaders

    # Scoped injection into the existing pipeline.
    # Original behavior is restored on exit.
    with patch.object(
        pipeline,
        "build_dataloaders",
        new=clean_factory,
    ):
        result = pipeline.run_training(
            config,
            show_progress=show_progress,
            download=False,
        )

    require(
        factory_calls == 1,
        "Clean loader was not used",
    )

    require(
        (
            run_directory(config)
            / "dataset_provenance.json"
        ).is_file(),
        "Dataset provenance is missing",
    )

    return result


def main(argv=None):
    parser = project_main.build_parser()

    args = parser.parse_args(argv)

    require(
        args.mode in {"train", "validate"},
        "Clean entrypoint supports "
        "train and validate modes only",
    )

    require(
        not args.download,
        "Automatic download is disabled "
        "for verified formal data",
    )

    config = project_main.build_config(
        args
    )

    validate_formal_config(
        config
    )

    manifest, digest = read_manifest()

    if args.mode == "validate":
        check_only(
            config,
            manifest,
        )

        return

    run_clean_training(
        config,
        manifest,
        digest,
        show_progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
