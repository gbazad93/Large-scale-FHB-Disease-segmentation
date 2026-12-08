"""Smoke checks for the sample model and the five shipped pairs.

These tests import the network, build the dataset on those pairs, and run
one CPU forward plus one optimizer step. They check shapes and that the step
finishes. They do not score accuracy, Dice, or IoU.
"""

import importlib
from pathlib import Path

import pytest
import torch
from torch import nn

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


@pytest.fixture(scope="module")
def sample_dataset():
    dataset_module = importlib.import_module("utils.dataset")
    return dataset_module.BasicDataset(
        imgs_dir=str(IMAGES),
        masks_dir=str(MASKS),
        mask_suffix="_mask",
        size=SPATIAL,
    )


def test_import_model_module():
    module = importlib.import_module("Model.model")
    model = module.ResNetUNet(n_class=3, pretrained=False)
    assert isinstance(model, torch.nn.Module)


def test_dataset_on_five_sample_pairs(sample_dataset):
    assert len(sample_dataset) == 5
    assert tuple(sample_dataset.ids) == SAMPLE_IDS
    for index in range(len(sample_dataset)):
        sample = sample_dataset[index]
        assert sample["image"].shape == (3, SPATIAL, SPATIAL)
        assert sample["mask"].shape == (3, SPATIAL, SPATIAL)
        assert sample["image"].dtype == torch.float32
        assert sample["mask"].dtype == torch.float32


def test_cpu_forward_and_one_optimizer_step(sample_dataset):
    device = torch.device("cpu")
    sample = sample_dataset[0]
    images = sample["image"].unsqueeze(0).to(device)
    masks = sample["mask"].unsqueeze(0).to(device)
    runtime = importlib.import_module("utils.runtime")
    images = runtime.imagenet_normalize(images)

    module = importlib.import_module("Model.model")
    model = module.ResNetUNet(n_class=masks.shape[1], pretrained=False).to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    optimizer.zero_grad(set_to_none=True)
    logits = model(images)
    assert logits.shape == (1, masks.shape[1], SPATIAL, SPATIAL)
    assert logits.device.type == "cpu"

    loss = criterion(logits, masks)
    assert torch.isfinite(loss).item()
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())
    optimizer.step()
