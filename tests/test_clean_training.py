
import copy

import numpy as np
import pytest
import torch

from torch.utils.data import (
    Dataset,
    DataLoader,
    RandomSampler,
)

from experiments.clean_training import (
    CleanTrainingSubset,
    HeldOutLoader,
    validate_manifest,
    prepare_clean_loaders,
    replace_training_loader,
    label_fingerprint,
)

from experiments.dataset_integrity_audit import (
    image_sha256,
    ordered_fingerprint,
)

from experiments.deduplication_plan import (
    build_plan,
    fingerprint_subset,
    class_counts,
)


class TinyDataset(Dataset):

    def __init__(self, values, labels=None):
        self.imgs = np.stack([
            np.full(
                (64, 64),
                value,
                dtype=np.uint8,
            )
            for value in values
        ])

        if labels is not None:
            self.labels = np.asarray(
                labels,
                dtype=np.int64,
            ).reshape(-1, 1)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, index):
        image = torch.tensor(
            self.imgs[index],
            dtype=torch.float32,
        ).unsqueeze(0) / 255.0

        return (
            image,
            torch.tensor(
                self.labels[index],
                dtype=torch.long,
            ),
        )


@pytest.fixture
def synthetic_data(tmp_path):
    datasets = {
        "train": TinyDataset(
            [10, 10, 20, 30, 40, 50],
            [0, 0, 1, 1, 0, 1],
        ),
        "val": TinyDataset(
            [20, 60],
            [1, 0],
        ),
        "test": TinyDataset(
            [70, 70, 80],
        ),
    }

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=2,
            shuffle=(split == "train"),
            generator=(
                torch.Generator()
                .manual_seed(42 + index)
            ),
        )
        for index, (split, dataset)
        in enumerate(datasets.items())
    }

    hashes = {
        split: [
            image_sha256(image)
            for image in dataset.imgs
        ]
        for split, dataset
        in datasets.items()
    }

    plan = build_plan(hashes)

    train_labels = datasets[
        "train"
    ].labels.reshape(-1)

    val_labels = datasets[
        "val"
    ].labels.reshape(-1)

    manifest = {
        "status": "PLAN_VALIDATED",
        "schema_version": 1,
        "dataset": "pneumoniamnist",
        "image_size": 64,
        "source_data_root": str(tmp_path),
        "source_fingerprints": {
            split: ordered_fingerprint(values)
            for split, values in hashes.items()
        },
        "indices": plan,
        "counts": {
            "train_original": 6,
            "train_retained": 4,
            "train_removed": 2,
            "validation": 2,
            "retrospective_validation": 1,
            "official_test": 3,
            "deduplicated_test": 2,
        },
        "retained_fingerprints": {
            "train": fingerprint_subset(
                hashes["train"],
                plan["train_keep_indices"],
            ),
            "validation": fingerprint_subset(
                hashes["val"],
                plan["validation_keep_indices"],
            ),
            "retrospective_validation": (
                fingerprint_subset(
                    hashes["val"],
                    plan[
                        "retrospective_validation_keep_indices"
                    ],
                )
            ),
            "official_test": fingerprint_subset(
                hashes["test"],
                plan["official_test_keep_indices"],
            ),
            "deduplicated_test": fingerprint_subset(
                hashes["test"],
                plan["deduplicated_test_keep_indices"],
            ),
        },
        "clean_training_class_counts": class_counts(
            train_labels,
            plan["train_keep_indices"],
        ),
        "validation_class_counts": class_counts(
            val_labels,
            plan["validation_keep_indices"],
        ),
        "retrospective_validation_class_counts": (
            class_counts(
                val_labels,
                plan[
                    "retrospective_validation_keep_indices"
                ],
            )
        ),
    }

    counts = {
        split: len(dataset)
        for split, dataset
        in datasets.items()
    }

    return (
        loaders,
        manifest,
        tmp_path,
        counts,
    )


def test_clean_training_subset():
    dataset = TinyDataset(
        [10, 20, 30, 40],
        [0, 1, 0, 1],
    )

    subset = CleanTrainingSubset(
        dataset,
        [0, 2, 3],
    )

    assert len(subset) == 3

    assert np.array_equal(
        subset.labels,
        np.array([0, 0, 1]),
    )

    image, label = subset[2]

    assert image.shape == (
        1, 64, 64
    )

    assert label.item() == 1

    assert image.mean().item() == (
        pytest.approx(40 / 255)
    )


def test_reject_duplicate_subset_indices():
    dataset = TinyDataset(
        [10, 20],
        [0, 1],
    )

    with pytest.raises(
        ValueError,
        match="Duplicate subset indices",
    ):
        CleanTrainingSubset(
            dataset,
            [0, 0, 1],
        )


def test_manifest_validation(synthetic_data):
    loaders, manifest, root, counts = (
        synthetic_data
    )

    result = validate_manifest(
        loaders,
        manifest,
        root,
        expected_counts=counts,
    )

    assert result["status"] == "PASSED"

    assert result["train_indices"] == [
        0, 3, 4, 5
    ]

    assert result[
        "train_validation_exact_overlap"
    ] == 0

    assert result[
        "internal_training_duplicates"
    ] == 0


def test_reject_changed_image(synthetic_data):
    loaders, manifest, root, counts = (
        synthetic_data
    )

    loaders["train"].dataset.imgs[
        0, 0, 0
    ] = 255

    with pytest.raises(
        ValueError,
        match="Dataset fingerprint mismatch",
    ):
        validate_manifest(
            loaders,
            manifest,
            root,
            expected_counts=counts,
        )


def test_reject_modified_indices(synthetic_data):
    loaders, manifest, root, counts = (
        synthetic_data
    )

    modified = copy.deepcopy(
        manifest
    )

    modified["indices"][
        "train_keep_indices"
    ] = [0, 1, 4, 5]

    with pytest.raises(
        ValueError,
        match="Manifest indices differ",
    ):
        validate_manifest(
            loaders,
            modified,
            root,
            expected_counts=counts,
        )


def test_reject_changed_class_counts(
    synthetic_data,
):
    loaders, manifest, root, counts = (
        synthetic_data
    )

    loaders["train"].dataset.labels[
        4, 0
    ] = 1

    with pytest.raises(
        ValueError,
        match="Training class counts mismatch",
    ):
        validate_manifest(
            loaders,
            manifest,
            root,
            expected_counts=counts,
        )


def test_replace_training_loader(
    synthetic_data,
):
    loaders, manifest, _, _ = (
        synthetic_data
    )

    original = loaders["train"]

    clean = replace_training_loader(
        original,
        manifest["indices"][
            "train_keep_indices"
        ],
    )

    assert len(clean.dataset) == 4

    assert clean.batch_size == (
        original.batch_size
    )

    assert clean.generator is (
        original.generator
    )

    assert isinstance(
        clean.sampler,
        RandomSampler,
    )

    assert not clean.drop_last


def test_prepared_loaders_lock_test(
    synthetic_data,
):
    loaders, manifest, root, counts = (
        synthetic_data
    )

    clean, verification = (
        prepare_clean_loaders(
            loaders,
            manifest,
            root,
            expected_counts=counts,
        )
    )

    assert verification[
        "status"
    ] == "PASSED"

    assert len(clean["train"].dataset) == 4

    assert clean["val"] is loaders["val"]

    assert isinstance(
        clean["test"],
        HeldOutLoader,
    )

    with pytest.raises(
        RuntimeError,
        match="Test inference is forbidden",
    ):
        iter(clean["test"])


def test_label_fingerprint():
    first = np.array([0, 1, 0])

    second = np.array([0, 1, 1])

    assert (
        label_fingerprint(first)
        == label_fingerprint(first.copy())
    )

    assert (
        label_fingerprint(first)
        != label_fingerprint(second)
    )
