"""Write a mask PNG for each field image using a train.py checkpoint.

The output is a 3-channel image. A channel is 255 where the sigmoid is at
least ``--threshold`` and 0 otherwise. Channel order matches the 0/1 mask
from ``utils/dataset.py``. ``severity.py`` reads these PNGs and reports the
share of pixels on a channel you select. ``predict_rgb_mask`` returns that
RGB array for one image; the field demo uses it instead of a second model path.

Run from the repository root:

    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt
    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --model resnet18
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from Model.model import backbone_names, load_resnet_unet
from utils.dataset import read_image_chw
from utils.runtime import (
    REPO_ROOT,
    HelpFormatter,
    check_size,
    imagenet_normalize,
    load_checkpoint,
    require_dir,
    resolve_device,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run a train.py checkpoint on field images and write mask PNGs. "
            "The default image folder is the five sample JPGs."
        ),
        formatter_class=HelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="Path from train.py --output.")
    parser.add_argument(
        "--model",
        default=None,
        choices=backbone_names(),
        help=(
            "Encoder name. Omit to use the backbone stored in the checkpoint, "
            "or resnet18 when the checkpoint does not record one."
        ),
    )
    parser.add_argument(
        "--images",
        default=str(REPO_ROOT / "dataset" / "images"),
        help="Directory of field images.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(REPO_ROOT / "predictions"),
        help="Directory where predicted mask PNGs are written.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Square side. Omit to use the size stored in the checkpoint.",
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or auto.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Sigmoid cutoff that turns a channel into a positive pixel.",
    )
    return parser.parse_args(argv)


def list_images(directory):
    paths = []
    for name in sorted(Path(directory).iterdir()):
        if name.name.startswith(".") or not name.is_file():
            continue
        if name.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(name)
    return paths


def model_from_checkpoint(checkpoint, device, backbone=None):
    """Build ``ResNetUNet`` from a checkpoint dict already loaded by ``train.py``.

    The module is randomly initialized, then the stored tensors are loaded.
    No ImageNet weights are downloaded. ``backbone`` is the ``--model`` value.
    Omit it to use the name stored in the checkpoint, or resnet18 when the
    checkpoint does not record one. The module is set to eval.
    """
    try:
        model = load_resnet_unet(checkpoint, backbone=backbone)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    model.to(device)
    model.eval()
    return model


def load_trained_model(checkpoint_path, device):
    """Load a ``train.py`` checkpoint and return ``(model, checkpoint)``."""
    checkpoint = load_checkpoint(checkpoint_path, device)
    return model_from_checkpoint(checkpoint, device), checkpoint


def predict_rgb_mask(model, path, size, device, threshold, n_class):
    """Return the RGB uint8 mask ``main`` writes for one field image.

    ``path`` is read with ``read_image_chw``, normalized with
    ``imagenet_normalize``, and thresholded on the sigmoid. Channel 0 is red,
    channel 1 is green, and channel 2 is blue. A channel is 255 where the
    sigmoid is at least ``threshold`` and 0 otherwise. ``main`` converts this
    array to BGR only inside ``cv2.imwrite``. ``severity.score_mask`` expects
    this RGB layout.
    """
    image_path = Path(path)
    chw = read_image_chw(image_path, size)
    batch = torch.from_numpy(chw).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(imagenet_normalize(batch))
    if logits.shape[1] != n_class or logits.shape[-2:] != (size, size):
        raise SystemExit(
            f"unexpected output shape {tuple(logits.shape)} for {image_path.name}"
        )
    prediction = (torch.sigmoid(logits)[0] >= threshold).to(dtype=torch.float32)
    rgb = (prediction.cpu().numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
    if rgb.shape[2] != 3:
        raise SystemExit(
            f"expected a 3-channel mask to write, got shape {rgb.shape}"
        )
    return rgb


def main(argv=None):
    args = parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        raise SystemExit("--threshold must be between 0 and 1")
    image_dir = require_dir(args.images, "Image")
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    trained_size = int(checkpoint.get("image_size", 256))
    size = check_size(args.size if args.size is not None else trained_size)
    paths = list_images(image_dir)
    if not paths:
        raise SystemExit(f"No images found in {image_dir}")

    n_class = int(checkpoint["n_class"])
    model = model_from_checkpoint(checkpoint, device, backbone=args.model)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"images: {len(paths)}  size: {size}  device: {device}  "
        f"model: {model.backbone_name}"
    )

    for path in paths:
        rgb = predict_rgb_mask(model, path, size, device, args.threshold, n_class)
        destination = output_dir / f"{path.stem}_pred.png"
        # cv2.imwrite expects BGR. The array above is RGB, matching the dataset.
        written = cv2.imwrite(str(destination), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not written:
            raise SystemExit(f"failed to write {destination}")
        print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
