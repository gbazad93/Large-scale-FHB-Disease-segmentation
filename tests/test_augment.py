"""Training-time augmentation on the five shipped pairs.

These tests check that flips and 90-degree rotations use one nearest-neighbor
map on the image and the mask, that color jitter changes the image only, and
that ``train.py --augment`` finishes one CPU epoch. They do not score
accuracy, Dice, or IoU, and they do not compare loss with and without
augmentation.
"""

import importlib
from pathlib import Path

import pytest
import torch
import torchvision.transforms.functional as F

import train
from utils.augment import (
    apply_augment,
    apply_color_jitter,
    apply_geometry,
    augment_batch,
    augment_pair,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
MASKS = REPO_ROOT / "dataset" / "annotations"
SAMPLE_IDS = (
    "CP1_4626",
    "CP1_4627",
    "CP1_4628",
    "CP1_4629",
    "CP1_4630",
)
SPATIAL = 64

GEOMETRY_CASES = (
    (False, False, 0),
    (True, False, 0),
    (False, True, 0),
    (True, True, 0),
    (False, False, 1),
    (False, False, 2),
    (False, False, 3),
    (True, False, 1),
    (False, True, 3),
    (True, True, 2),
)


@pytest.fixture(scope="module")
def sample_dataset():
    dataset_module = importlib.import_module("utils.dataset")
    dataset = dataset_module.BasicDataset(
        imgs_dir=str(IMAGES),
        masks_dir=str(MASKS),
        mask_suffix="_mask",
        size=SPATIAL,
    )
    assert len(dataset) == 5
    assert tuple(dataset.ids) == SAMPLE_IDS
    return dataset


def reference_permute(tensor, horizontal_flip, vertical_flip, turns):
    """Permute with ``flip`` and ``rot90``. This is the nearest-neighbor result."""
    if horizontal_flip:
        tensor = torch.flip(tensor, dims=(-1,))
    if vertical_flip:
        tensor = torch.flip(tensor, dims=(-2,))
    turns = turns % 4
    if turns:
        tensor = torch.rot90(tensor, turns, dims=(-2, -1))
    return tensor.contiguous()


def test_augment_flag_defaults_off():
    assert train.parse_args([]).augment is False
    documented = train.parse_args(["--epochs", "1", "--size", "128", "--no-pretrained"])
    assert documented.augment is False
    assert train.parse_args(["--augment"]).augment is True


def test_disabled_augment_returns_the_same_tensors():
    images = torch.zeros(1, 3, SPATIAL, SPATIAL)
    masks = torch.ones(1, 3, SPATIAL, SPATIAL)
    out_images, out_masks = train.maybe_augment(
        images, masks, enabled=False, generator=None
    )
    assert out_images is images
    assert out_masks is masks


def test_geometry_matches_flip_and_rot90_on_five_pairs(sample_dataset):
    for index in range(len(sample_dataset)):
        image = sample_dataset[index]["image"]
        mask = sample_dataset[index]["mask"]
        assert image.shape == (3, SPATIAL, SPATIAL)
        assert mask.shape == (3, SPATIAL, SPATIAL)
        assert image.device.type == "cpu"
        for horizontal_flip, vertical_flip, turns in GEOMETRY_CASES:
            aug_image, aug_mask = apply_geometry(
                image, mask, horizontal_flip, vertical_flip, turns
            )
            assert torch.equal(
                aug_image,
                reference_permute(image, horizontal_flip, vertical_flip, turns),
            )
            assert torch.equal(
                aug_mask,
                reference_permute(mask, horizontal_flip, vertical_flip, turns),
            )
            assert set(torch.unique(aug_mask).tolist()).issubset({0.0, 1.0})
            assert torch.equal(aug_mask.sum(dim=(-2, -1)), mask.sum(dim=(-2, -1)))


def test_marker_pixel_stays_on_the_same_output_location():
    image = torch.zeros(3, 16, 16)
    mask = torch.zeros(3, 16, 16)
    image[0, 4, 7] = 42.0
    image[1, 4, 7] = 7.0
    image[2, 4, 7] = 9.0
    mask[2, 4, 7] = 1.0
    for horizontal_flip, vertical_flip, turns in GEOMETRY_CASES:
        aug_image, aug_mask = apply_geometry(
            image, mask, horizontal_flip, vertical_flip, turns
        )
        positions = (aug_mask[2] == 1).nonzero()
        assert positions.shape == (1, 2)
        row, col = positions[0].tolist()
        assert aug_image[0, row, col].item() == 42.0
        assert aug_image[1, row, col].item() == 7.0
        assert aug_image[2, row, col].item() == 9.0


def test_quarter_turn_rejects_a_non_square_pair():
    image = torch.zeros(3, 8, 16)
    mask = torch.zeros(3, 8, 16)
    with pytest.raises(ValueError, match="square"):
        apply_geometry(image, mask, False, False, 1)
    aug_image, aug_mask = apply_geometry(image, mask, True, False, 2)
    assert aug_image.shape == image.shape
    assert torch.equal(aug_mask, reference_permute(mask, True, False, 2))
    assert torch.equal(aug_image, reference_permute(image, True, False, 2))


def test_identity_color_leaves_geometric_samples_unchanged(sample_dataset):
    params = {
        "horizontal_flip": True,
        "vertical_flip": False,
        "turns": 1,
        "order": (0, 1, 2, 3),
        "brightness": 1.0,
        "contrast": 1.0,
        "saturation": 1.0,
        "hue": 0.0,
    }
    for index in range(len(sample_dataset)):
        image = sample_dataset[index]["image"]
        mask = sample_dataset[index]["mask"]
        aug_image, aug_mask = apply_augment(image, mask, params)
        geom_image, geom_mask = apply_geometry(image, mask, True, False, 1)
        assert torch.equal(aug_mask, geom_mask)
        assert torch.equal(aug_image, geom_image)


def test_color_jitter_matches_torchvision_brightness_on_a_sample(sample_dataset):
    image = sample_dataset[0]["image"]
    factor = 1.25
    jittered = apply_color_jitter(
        image,
        order=(0, 1, 2, 3),
        brightness=factor,
        contrast=1.0,
        saturation=1.0,
        hue=0.0,
    )
    expected = F.adjust_brightness(image / 255.0, factor).clamp(0, 1) * 255.0
    assert torch.allclose(jittered, expected)
    assert jittered.shape == image.shape
    assert float(jittered.min()) >= 0.0
    assert float(jittered.max()) <= 255.0


def test_color_jitter_changes_a_sample_image_and_not_a_held_mask(sample_dataset):
    image = sample_dataset[1]["image"]
    mask = sample_dataset[1]["mask"].clone()
    before = mask.clone()
    jittered = apply_color_jitter(
        image,
        order=(2, 0, 3, 1),
        brightness=1.4,
        contrast=0.7,
        saturation=1.5,
        hue=0.08,
    )
    assert torch.equal(mask, before)
    assert not torch.equal(jittered, image)
    assert float(jittered.min()) >= 0.0
    assert float(jittered.max()) <= 255.0
    assert torch.isfinite(jittered).all()


def test_random_augment_on_five_pairs_keeps_binary_masks(sample_dataset):
    images = torch.stack([sample_dataset[index]["image"] for index in range(5)])
    masks = torch.stack([sample_dataset[index]["mask"] for index in range(5)])
    first = torch.Generator().manual_seed(123)
    out_images, out_masks = augment_batch(images, masks, first)
    second = torch.Generator().manual_seed(123)
    again_images, again_masks = augment_batch(images, masks, second)
    assert torch.equal(out_images, again_images)
    assert torch.equal(out_masks, again_masks)

    replay_images = []
    replay_masks = []
    replay = torch.Generator().manual_seed(123)
    for index in range(5):
        image, mask = augment_pair(images[index], masks[index], replay)
        replay_images.append(image)
        replay_masks.append(mask)
    assert torch.equal(out_images, torch.stack(replay_images))
    assert torch.equal(out_masks, torch.stack(replay_masks))

    assert out_images.shape == images.shape
    assert out_masks.shape == masks.shape
    assert out_images.dtype == torch.float32
    assert out_masks.dtype == torch.float32
    assert out_images.device.type == "cpu"
    assert out_masks.device.type == "cpu"
    assert set(torch.unique(out_masks).tolist()).issubset({0.0, 1.0})
    assert torch.equal(out_masks.sum(dim=(-2, -1)), masks.sum(dim=(-2, -1)))
    assert float(out_images.min()) >= 0.0
    assert float(out_images.max()) <= 255.0
    assert torch.isfinite(out_images).all()
    assert not torch.equal(out_masks, masks)


def test_augment_does_not_consume_the_global_rng(sample_dataset):
    torch.manual_seed(0)
    expected = torch.rand(4)
    torch.manual_seed(0)
    augment_pair(
        sample_dataset[0]["image"],
        sample_dataset[0]["mask"],
        torch.Generator().manual_seed(1),
    )
    assert torch.equal(torch.rand(4), expected)


def test_train_with_augment_finishes_on_the_five_pairs(tmp_path, capsys, monkeypatch):
    calls = {"n": 0}
    real = train.augment_batch

    def wrapped(images, masks, generator):
        calls["n"] += 1
        assert images.device.type == "cpu"
        assert masks.device.type == "cpu"
        assert images.shape[0] == 1
        assert images.shape[-2:] == (SPATIAL, SPATIAL)
        return real(images, masks, generator)

    monkeypatch.setattr(train, "augment_batch", wrapped)
    destination = tmp_path / "augmented.pt"
    code = train.main(
        [
            "--epochs",
            "1",
            "--size",
            str(SPATIAL),
            "--batch-size",
            "1",
            "--no-pretrained",
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--seed",
            "0",
            "--augment",
            "--output",
            str(destination),
        ]
    )
    assert code == 0
    assert calls["n"] == 5
    captured = capsys.readouterr()
    assert "augment:" in captured.out
    assert "augmented views" in captured.out
    assert destination.is_file()
    runtime = importlib.import_module("utils.runtime")
    checkpoint = runtime.load_checkpoint(destination, torch.device("cpu"))
    assert checkpoint["arch"] == "ResNetUNet"
    assert int(checkpoint["n_class"]) == 3
    assert int(checkpoint["image_size"]) == SPATIAL
    assert checkpoint["epochs_trained"] == 1
