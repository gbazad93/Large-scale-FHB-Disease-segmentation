"""Write a mask PNG for each field image using a train.py checkpoint.

The output is a 3-channel image. A channel is 255 where the sigmoid is at
least ``--threshold`` and 0 otherwise. Channel order matches the 0/1 mask
from ``utils/dataset.py``. ``severity.py`` reads these PNGs and reports the
share of pixels on a channel you select.

Run from the repository root:

    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from Model.model import ResNetUNet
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
    model = ResNetUNet(n_class, pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"images: {len(paths)}  size: {size}  device: {device}")

    with torch.no_grad():
        for path in paths:
            chw = read_image_chw(path, size)
            batch = torch.from_numpy(chw).unsqueeze(0).to(device)
            logits = model(imagenet_normalize(batch))
            if logits.shape[1] != n_class or logits.shape[-2:] != (size, size):
                raise SystemExit(
                    f"unexpected output shape {tuple(logits.shape)} for {path.name}"
                )
            prediction = (torch.sigmoid(logits)[0] >= args.threshold).to(dtype=torch.float32)
            rgb = (prediction.cpu().numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
            if rgb.shape[2] != 3:
                raise SystemExit(
                    f"expected a 3-channel mask to write, got shape {rgb.shape}"
                )
            destination = output_dir / f"{path.stem}_pred.png"
            # cv2.imwrite expects BGR. The array above is RGB, matching the dataset.
            written = cv2.imwrite(str(destination), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not written:
                raise SystemExit(f"failed to write {destination}")
            print(f"wrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
