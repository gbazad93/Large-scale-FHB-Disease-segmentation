"""Write a mask PNG for each field image using a train.py checkpoint.

``--images`` accepts a directory of field images, or one image file whose
suffix is a supported image extension. A directory keeps the current
listing: supported files, sorted by name. One file writes the same
``<stem>_pred.png`` name the directory path uses.

The output is a 3-channel image. A channel is 255 where the sigmoid is at
least ``--threshold`` and 0 otherwise. Channel order matches the 0/1 mask
from ``utils/dataset.py``. ``severity.py`` reads these PNGs and reports the
share of pixels on a channel you select. ``predict_rgb_mask`` returns that
RGB array for one image; the field demo uses it instead of a second model path.

``--overlay-dir`` also writes ``<stem>_overlay.png``. That PNG draws this
same mask on the field image at the square size the command ran. The blend
opacity is fixed at ``OVERLAY_OPACITY``. A pixel is tinted only where a
predicted mask channel is positive. The overlay does not label a channel
as diseased. Omit the flag and the command writes mask PNGs only.

``--csv PATH`` also writes one row per input image to a CSV file. Omit the
flag and the command only prints the lines and writes the mask PNGs. The
file records the output paths this run wrote. It does not add a pixel
count, a severity, an accuracy, Dice, or IoU.

Run from the repository root:

    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt
    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --model resnet18
    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --overlay-dir predictions/overlays
    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --csv predictions/predict.csv
    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --images dataset/images/CP1_4626.JPG
"""

import argparse
import csv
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

# Fixed overlay opacity. This share of the mask color is mixed into a
# positive pixel, and the field photo keeps the rest, so the picture stays
# visible. predict.py does not take an opacity flag.
OVERLAY_OPACITY = 0.45


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Run a train.py checkpoint on field images and write mask PNGs. "
            "The default --images path is the five sample JPGs. "
            "--images accepts that directory, or one image file. "
            "--overlay-dir also writes one overlay PNG per image."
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
        help=(
            "Directory of field images, or one image file. "
            "Supported suffixes are .jpg, .jpeg, .png, .bmp, .tif, and .tiff, "
            "case-insensitive. A directory lists those files, sorted by name."
        ),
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
    parser.add_argument(
        "--overlay-dir",
        default=None,
        help=(
            "Also write one overlay PNG per image, named <stem>_overlay.png, "
            "in this directory. The predicted mask is drawn on the field image "
            "at the square size this command uses. Channel 0 is red, channel 1 "
            "is green, and channel 2 is blue. Opacity is fixed at "
            f"{OVERLAY_OPACITY}. A pixel is tinted only where a predicted mask "
            "channel is positive. Omit this flag to write mask PNGs only."
        ),
    )
    parser.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help=(
            "Also write one row per input image to this CSV file. "
            "Columns are image, mask, overlay, size, threshold, and model. "
            "image is the input image file name. mask is the mask path "
            "printed on the wrote line. overlay is the overlay path printed "
            "when --overlay-dir is set, and empty otherwise. size and model "
            "repeat the printed images line. threshold is the --threshold "
            "this run used. The parent directory is created if it is missing. "
            "Omit this flag to print the lines and write the mask PNGs only. "
            "The file records the output paths this run wrote. It does not "
            "add a pixel count, a severity, an accuracy, Dice, or IoU."
        ),
    )
    return parser.parse_args(argv)


CSV_FIELDNAMES = (
    "image",
    "mask",
    "overlay",
    "size",
    "threshold",
    "model",
)


def write_predict_csv(path, rows):
    """Write one output-path row per input image to ``path``.

    Columns are ``image``, ``mask``, ``overlay``, ``size``, ``threshold``,
    and ``model``, in that order. One row per input image, in the order the
    command processed them. ``image`` is the input image file name. ``mask``
    is the mask path printed on the ``wrote`` line. ``overlay`` is the
    overlay path printed when ``--overlay-dir`` is set, and empty otherwise.
    ``size`` and ``model`` repeat the values from the printed images line.
    ``threshold`` is the cutoff this run used. The parent directory is
    created when it is missing. This does not predict again and does not
    add a pixel count, a severity, an accuracy, Dice, or IoU. The overlay
    column does not label a channel as diseased.
    """
    destination = Path(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise SystemExit(f"failed to write {destination}: {exc}") from exc
    return destination


def list_images(directory):
    paths = []
    for name in sorted(Path(directory).iterdir()):
        if name.name.startswith(".") or not name.is_file():
            continue
        if name.suffix.lower() in IMAGE_EXTENSIONS:
            paths.append(name)
    return paths


def resolve_image_paths(images):
    """Return the image paths ``--images`` names.

    A directory keeps the current listing from ``list_images``: supported
    files, sorted by name, and an error when that listing is empty. One
    existing file whose suffix is in ``IMAGE_EXTENSIONS`` (case-insensitive)
    is returned as a one-item list. An existing file with any other suffix
    stops with an error that names the path. A missing path stops with an
    error that names the path.
    """
    path = Path(images)
    if path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise SystemExit(f"Unsupported image suffix: {path}")
        return [path]
    directory = require_dir(images, "Image")
    paths = list_images(directory)
    if not paths:
        raise SystemExit(f"No images found in {directory}")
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


def resized_field_rgb(path, size):
    """RGB uint8 photo at the square size ``predict_rgb_mask`` uses.

    This is ``read_image_chw`` rounded back to uint8, so an overlay lines
    up with the mask from that same call. Channel 0 is red, channel 1 is
    green, and channel 2 is blue. It is not the original photo's pixel grid.
    """
    chw = read_image_chw(path, size)
    if chw.ndim != 3 or chw.shape[0] != 3:
        raise SystemExit(f"expected a 3-channel CHW image, got shape {chw.shape}")
    rgb = np.transpose(chw, (1, 2, 0))
    return np.ascontiguousarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))


def overlay_rgb(field_rgb, mask_rgb):
    """Draw a ``predict_rgb_mask`` result on the resized field image.

    ``field_rgb`` and ``mask_rgb`` are uint8 RGB arrays of the same shape.
    Channel 0 is red, channel 1 is green, and channel 2 is blue. Opacity is
    the fixed ``OVERLAY_OPACITY``: that share of the mask color, and the
    rest of the photo, so the picture stays visible. Only pixels where a
    mask channel is greater than 0 are tinted. This does not label any
    channel as diseased.
    """
    if getattr(field_rgb, "shape", None) != getattr(mask_rgb, "shape", None):
        raise ValueError(
            f"field image shape {getattr(field_rgb, 'shape', None)} does not match "
            f"mask shape {getattr(mask_rgb, 'shape', None)}"
        )
    if field_rgb.ndim != 3 or field_rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB arrays, got shape {field_rgb.shape}")
    if field_rgb.dtype != np.uint8 or mask_rgb.dtype != np.uint8:
        raise ValueError("overlay inputs must be uint8 RGB")
    field = field_rgb.astype(np.float32)
    blended = field * (1.0 - OVERLAY_OPACITY) + mask_rgb.astype(np.float32) * OVERLAY_OPACITY
    active = np.any(mask_rgb > 0, axis=2)
    out = field.copy()
    out[active] = blended[active]
    return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def main(argv=None):
    args = parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        raise SystemExit("--threshold must be between 0 and 1")
    paths = resolve_image_paths(args.images)
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    trained_size = int(checkpoint.get("image_size", 256))
    size = check_size(args.size if args.size is not None else trained_size)

    n_class = int(checkpoint["n_class"])
    model = model_from_checkpoint(checkpoint, device, backbone=args.model)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir = None
    if args.overlay_dir is not None:
        overlay_dir = Path(args.overlay_dir)
        overlay_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"images: {len(paths)}  size: {size}  device: {device}  "
        f"model: {model.backbone_name}"
    )

    csv_rows = []
    for path in paths:
        rgb = predict_rgb_mask(model, path, size, device, args.threshold, n_class)
        destination = output_dir / f"{path.stem}_pred.png"
        # cv2.imwrite expects BGR. The array above is RGB, matching the dataset.
        written = cv2.imwrite(str(destination), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not written:
            raise SystemExit(f"failed to write {destination}")
        print(f"wrote {destination}")
        overlay_text = ""
        if overlay_dir is not None:
            field = resized_field_rgb(path, size)
            blended = overlay_rgb(field, rgb)
            overlay_path = overlay_dir / f"{path.stem}_overlay.png"
            # Same RGB-to-BGR write as the mask PNG. The array above is RGB.
            written = cv2.imwrite(
                str(overlay_path), cv2.cvtColor(blended, cv2.COLOR_RGB2BGR)
            )
            if not written:
                raise SystemExit(f"failed to write {overlay_path}")
            print(f"wrote {overlay_path}")
            overlay_text = str(overlay_path)
        csv_rows.append(
            {
                "image": path.name,
                "mask": str(destination),
                "overlay": overlay_text,
                "size": size,
                "threshold": args.threshold,
                "model": model.backbone_name,
            }
        )
    if args.csv is not None:
        write_predict_csv(args.csv, csv_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
