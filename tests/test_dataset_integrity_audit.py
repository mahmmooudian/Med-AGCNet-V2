
import numpy as np
import pytest

from experiments.dataset_integrity_audit import (
    validate_raw_images,
    validate_labels,
    image_sha256,
    ordered_fingerprint,
    difference_hash,
    compute_dhashes,
    image_pixel_mae,
    describe_split,
    find_exact_duplicates,
    scan_near_duplicates,
    determine_status,
)


def make_gradient_image():
    return np.tile(
        np.arange(
            64,
            dtype=np.uint8,
        ),
        (64, 1),
    )


def test_validate_raw_images():
    images = np.zeros(
        (3, 64, 64),
        dtype=np.uint8,
    )

    result = validate_raw_images(
        images,
        expected_count=3,
    )

    assert result.shape == (
        3, 64, 64
    )

    assert result.dtype == np.uint8


def test_invalid_image_shape():
    images = np.zeros(
        (3, 28, 28),
        dtype=np.uint8,
    )

    with pytest.raises(
        ValueError,
        match="Unexpected image shape",
    ):
        validate_raw_images(images)


def test_validate_binary_labels():
    result = validate_labels(
        np.array([[0], [1], [1]]),
        expected_count=3,
    )

    assert np.array_equal(
        result,
        np.array([0, 1, 1]),
    )

    with pytest.raises(
        ValueError,
        match="Invalid binary labels",
    ):
        validate_labels(
            np.array([0, 2, 1]),
            expected_count=3,
        )


def test_exact_image_hash():
    first = make_gradient_image()

    second = first.copy()

    assert (
        image_sha256(first)
        == image_sha256(second)
    )

    second[0, 0] = 1

    assert (
        image_sha256(first)
        != image_sha256(second)
    )


def test_ordered_fingerprint():
    first = make_gradient_image()

    second = np.flip(
        first,
        axis=1,
    ).copy()

    a = image_sha256(first)
    b = image_sha256(second)

    assert (
        ordered_fingerprint([a, b])
        == ordered_fingerprint([a, b])
    )

    assert (
        ordered_fingerprint([a, b])
        != ordered_fingerprint([b, a])
    )


def test_difference_hash():
    image = make_gradient_image()

    reversed_image = np.flip(
        image,
        axis=1,
    ).copy()

    first = difference_hash(image)

    second = difference_hash(
        reversed_image
    )

    assert first.shape == (64,)
    assert first.dtype == np.bool_

    assert int(
        (first != second).sum()
    ) == 64


def test_pixel_mae():
    first = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    second = np.full(
        (64, 64),
        255,
        dtype=np.uint8,
    )

    assert image_pixel_mae(
        first,
        first,
    ) == 0.0

    assert image_pixel_mae(
        first,
        second,
    ) == pytest.approx(1.0)


def test_exact_duplicate_groups():
    image = make_gradient_image()

    a = image_sha256(image)

    b = image_sha256(
        image + 1
    )

    result = find_exact_duplicates(
        {
            "train": [a, a],
            "val": [a, b],
            "test": [a],
        },
        {
            "train": np.array([0, 0]),
            "val": np.array([1, 0]),
        },
    )

    assert len(
        result["groups"]
    ) == 1

    group = result["groups"][0]

    assert group["member_count"] == 4
    assert group["cross_split"]
    assert group["known_label_conflict"]

    assert (
        result[
            "within_split_pair_counts"
        ]["train"]
        == 1
    )

    assert (
        result[
            "cross_split_pair_counts"
        ]["train__val"]
        == 2
    )

    assert (
        result[
            "cross_split_pair_counts"
        ]["train__test"]
        == 2
    )

    test_member = next(
        member
        for member in group["members"]
        if member["split"] == "test"
    )

    assert test_member["label"] is None


def test_near_duplicate_detection():
    first = make_gradient_image()

    modified = first + 1

    reversed_image = np.flip(
        first,
        axis=1,
    ).copy()

    left = np.stack([first])

    right = np.stack([
        first.copy(),
        modified,
        reversed_image,
    ])

    result = scan_near_duplicates(
        first_split="train",
        second_split="val",
        first_images=left,
        second_images=right,
        first_hashes=[
            image_sha256(image)
            for image in left
        ],
        second_hashes=[
            image_sha256(image)
            for image in right
        ],
        first_dhashes=compute_dhashes(left),
        second_dhashes=compute_dhashes(right),
    )

    assert result["total_pairs"] == 3

    assert (
        result["near_duplicate_candidates"]
        == 1
    )

    match = result["records"][0]

    assert match["first_index"] == 0
    assert match["second_index"] == 1

    assert match["hamming_distance"] == 0

    assert match["pixel_mae"] == (
        pytest.approx(1.0 / 255.0)
    )


def test_constant_image_and_status():
    constant = np.zeros(
        (64, 64),
        dtype=np.uint8,
    )

    gradient = make_gradient_image()

    images = np.stack([
        constant,
        gradient,
    ])

    hashes = [
        image_sha256(image)
        for image in images
    ]

    description = describe_split(
        images,
        hashes,
        labels=np.array([0, 1]),
    )

    assert (
        description["constant_images"]
        == 1
    )

    assert (
        description["constant_image_indices"]
        == [0]
    )

    assert determine_status(
        {"train": description},
        {"groups": []},
        near_count=0,
    ) == "REVIEW_REQUIRED"

    clean = {
        "train": {
            "constant_images": 0
        }
    }

    assert determine_status(
        clean,
        {"groups": []},
        near_count=0,
    ) == "PASSED"

    assert determine_status(
        clean,
        {"groups": []},
        near_count=1,
    ) == "REVIEW_REQUIRED"
