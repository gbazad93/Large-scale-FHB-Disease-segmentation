"""Smoke checks for the backbone registry.

Each registered name is built with random weights and run on one tiny CPU
tensor. The tests check the output shape and that an older checkpoint still
loads. They do not score accuracy, Dice, or IoU, and they do not download
ImageNet weights.
"""

from pathlib import Path

import pytest
import torch

import evaluate
import predict
import train
from Model.model import (
    DEFAULT_BACKBONE,
    ResNetUNet,
    backbone_names,
    encoder_weights_name,
    load_resnet_unet,
)
from utils.runtime import ENCODER_WEIGHTS_NAME, load_checkpoint, save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
MASKS = REPO_ROOT / "dataset" / "annotations"
SPATIAL = 32
N_CLASS = 3


def stage_blocks(model):
    """Return BasicBlock counts for ResNet stages layer1 through layer4.

    ``ResNetUNet.layer1`` is max-pool followed by the torchvision stage.
    The later stages are those torchvision modules directly.
    """
    return (
        len(model.layer1[1]),
        len(model.layer2),
        len(model.layer3),
        len(model.layer4),
    )


def write_checkpoint(path, backbone=None):
    """Write a randomly initialized checkpoint.

    ``backbone=None`` omits the name, which is how checkpoints written
    before the registry look.
    """
    torch.manual_seed(0)
    kwargs = {"pretrained": False}
    if backbone is not None:
        kwargs["backbone"] = backbone
    model = ResNetUNet(N_CLASS, **kwargs)
    meta = {
        "n_class": N_CLASS,
        "image_size": SPATIAL,
        "epochs_trained": 0,
        "encoder_weights": None,
    }
    if backbone is not None:
        meta["backbone"] = backbone
    save_checkpoint(path, model, **meta)
    return model


@pytest.mark.parametrize("name", backbone_names())
def test_registered_model_forward_shape(name):
    model = ResNetUNet(n_class=N_CLASS, pretrained=False, backbone=name)
    model.eval()
    images = torch.zeros(1, 3, SPATIAL, SPATIAL)
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (1, N_CLASS, SPATIAL, SPATIAL)
    assert logits.device.type == "cpu"
    assert model.backbone_name == name


def test_default_backbone_is_resnet18_and_scripts_keep_that_default():
    assert DEFAULT_BACKBONE == "resnet18"
    assert backbone_names() == ("resnet18", "resnet34")
    assert encoder_weights_name("resnet18") == ENCODER_WEIGHTS_NAME
    model = ResNetUNet(n_class=N_CLASS, pretrained=False)
    assert model.backbone_name == "resnet18"
    assert stage_blocks(model) == (2, 2, 2, 2)
    assert train.parse_args([]).model == "resnet18"
    assert evaluate.parse_args(["--checkpoint", "c.pt"]).model is None
    assert predict.parse_args(["--checkpoint", "c.pt"]).model is None


def test_resnet34_encoder_has_the_deeper_basicblock_counts():
    model = ResNetUNet(n_class=N_CLASS, pretrained=False, backbone="resnet34")
    assert stage_blocks(model) == (3, 4, 6, 3)
    assert encoder_weights_name("resnet34") == "ResNet34_Weights.IMAGENET1K_V1"


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError, match="resnet50"):
        ResNetUNet(n_class=N_CLASS, pretrained=False, backbone="resnet50")
    with pytest.raises(SystemExit):
        train.parse_args(["--model", "resnet50"])
    with pytest.raises(SystemExit):
        predict.parse_args(["--checkpoint", "c.pt", "--model", "resnet50"])


def test_checkpoint_without_a_backbone_name_still_loads(tmp_path):
    path = tmp_path / "old.pt"
    original = write_checkpoint(path, backbone=None)
    checkpoint = load_checkpoint(path, torch.device("cpu"))
    assert "backbone" not in checkpoint

    restored = load_resnet_unet(checkpoint)
    assert restored.backbone_name == "resnet18"
    left = original.state_dict()
    right = restored.state_dict()
    assert left.keys() == right.keys()
    for key in left:
        assert torch.equal(left[key], right[key])

    loaded = predict.model_from_checkpoint(checkpoint, torch.device("cpu"))
    assert loaded.backbone_name == "resnet18"
    with torch.no_grad():
        logits = loaded(torch.zeros(1, 3, SPATIAL, SPATIAL))
    assert logits.shape == (1, N_CLASS, SPATIAL, SPATIAL)

    explicit = load_resnet_unet(checkpoint, backbone="resnet18")
    assert explicit.backbone_name == "resnet18"


def test_named_checkpoint_rejects_a_different_model():
    model = ResNetUNet(n_class=N_CLASS, pretrained=False, backbone="resnet34")
    checkpoint = {
        "n_class": N_CLASS,
        "backbone": "resnet34",
        "model_state_dict": model.state_dict(),
    }
    restored = load_resnet_unet(checkpoint)
    assert restored.backbone_name == "resnet34"
    with pytest.raises(ValueError, match="resnet34"):
        load_resnet_unet(checkpoint, backbone="resnet18")


def test_predict_stops_when_the_flag_disagrees_with_an_old_checkpoint(tmp_path):
    path = tmp_path / "old.pt"
    write_checkpoint(path, backbone=None)
    with pytest.raises(SystemExit, match="resnet18"):
        predict.main(
            [
                "--checkpoint",
                str(path),
                "--model",
                "resnet34",
                "--images",
                str(IMAGES),
                "--output-dir",
                str(tmp_path / "out"),
                "--size",
                "32",
                "--device",
                "cpu",
            ]
        )


def test_evaluate_loads_an_old_checkpoint_as_resnet18(tmp_path, capsys):
    path = tmp_path / "old.pt"
    write_checkpoint(path, backbone=None)
    code = evaluate.main(
        [
            "--checkpoint",
            str(path),
            "--images",
            str(IMAGES),
            "--masks",
            str(MASKS),
            "--size",
            "32",
            "--device",
            "cpu",
            "--batch-size",
            "1",
            "--num-workers",
            "0",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "model: resnet18" in printed
    with pytest.raises(SystemExit, match="resnet18"):
        evaluate.main(
            [
                "--checkpoint",
                str(path),
                "--model",
                "resnet34",
                "--images",
                str(IMAGES),
                "--masks",
                str(MASKS),
                "--size",
                "32",
                "--device",
                "cpu",
            ]
        )


def test_train_records_resnet34_and_predict_loads_it(tmp_path):
    destination = tmp_path / "resnet34.pt"
    code = train.main(
        [
            "--model",
            "resnet34",
            "--epochs",
            "1",
            "--size",
            "64",
            "--batch-size",
            "1",
            "--lr",
            "1e-4",
            "--no-pretrained",
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--seed",
            "0",
            "--output",
            str(destination),
            "--images",
            str(IMAGES),
            "--masks",
            str(MASKS),
        ]
    )
    assert code == 0
    checkpoint = load_checkpoint(destination, torch.device("cpu"))
    assert checkpoint["backbone"] == "resnet34"
    assert checkpoint["encoder_weights"] is None
    model = predict.model_from_checkpoint(checkpoint, torch.device("cpu"))
    assert model.backbone_name == "resnet34"
    with torch.no_grad():
        logits = model(torch.zeros(1, 3, 32, 32))
    assert logits.shape == (1, N_CLASS, 32, 32)


def test_readme_documents_the_model_flag():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Backbones" in readme
    assert "--model" in readme
    assert "resnet18" in readme
    assert "resnet34" in readme
    assert "does not include a measured comparison of these encoders" in readme
