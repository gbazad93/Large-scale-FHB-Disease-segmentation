"""Shared helpers for the sample train, evaluate, and predict commands."""

import argparse
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]

# Mean and standard deviation shipped with torchvision's ImageNet-1K recipes.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ENCODER_WEIGHTS_NAME = "ResNet18_Weights.IMAGENET1K_V1"


class HelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def imagenet_normalize(images):
    """Map a 0..255 RGB batch from ``BasicDataset`` onto ImageNet-1K inputs."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"expected NCHW with 3 channels, got {tuple(images.shape)}")
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (images / 255.0 - mean) / std


def resolve_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def check_size(size):
    if size <= 0 or size % 32 != 0:
        raise SystemExit(
            "--size must be a positive multiple of 32 "
            "(the ResNet-18 encoder downsamples by 32)."
        )
    return size


def require_dir(path, label):
    directory = Path(path)
    if not directory.is_dir():
        raise SystemExit(f"{label} directory not found: {directory}")
    return directory


def save_checkpoint(path, model, **meta):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "arch": "ResNetUNet",
        "model_state_dict": model.state_dict(),
    }
    payload.update(meta)
    torch.save(payload, destination)
    return destination


def load_checkpoint(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise SystemExit(f"{path} is not a checkpoint written by train.py")
    return checkpoint
