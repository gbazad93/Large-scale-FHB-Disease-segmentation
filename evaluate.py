"""Compare a train.py checkpoint with paired masks.

Prints per-channel overlap for the files in ``--images`` and ``--masks``.
The printout describes that comparison on this run.

``--images`` and ``--masks`` accept directories, as they did before.
``--images`` also accepts one image file. ``--masks`` accepts one mask
file, or a directory when ``--images`` is one file. A directory of images
with one mask file is rejected. One named pair uses the mask file the
caller named and does not search elsewhere.

``--csv PATH`` also writes one row per mask channel to a CSV file. Omit
the flag and the command only prints the report. The file records this
run's overlap on the given files. It is not a benchmark result.

Run from the repository root:

    python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt
    python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --model resnet18
    python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --csv predictions/evaluate.csv
    python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --images dataset/images/CP1_4626.JPG --masks dataset/annotations/CP1_4626_mask.png
"""

import argparse
import csv
from glob import glob
from os.path import join
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from Model.model import backbone_names, load_resnet_unet
from utils.dataset import BasicDataset, read_image_chw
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
# Sample annotation masks are PNG. ``BasicDataset._load_mask`` reads that
# suffix through ``cv2.imread``.
MASK_EXTENSIONS = {".png"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare a checkpoint from train.py with paired masks. "
            "Defaults are the five sample pairs in dataset/. "
            "--images accepts a directory or one image file. "
            "--masks accepts a directory, or one mask file when --images "
            "is one file."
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
            "case-insensitive. A directory keeps pairing by image id."
        ),
    )
    parser.add_argument(
        "--masks",
        default=str(REPO_ROOT / "dataset" / "annotations"),
        help=(
            "Directory of mask images paired by filename id, or one mask file "
            "when --images is one image file. A mask file uses a suffix the "
            "sample loader reads for the shipped masks (.png, case-insensitive). "
            "When --images is one file and --masks is a directory, the mask is "
            "<image-stem><mask-suffix>.* in that directory."
        ),
    )
    parser.add_argument("--mask-suffix", default="_mask")
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Square side. Omit to use the size stored in the checkpoint.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or auto.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Sigmoid cutoff that turns a channel into a positive pixel.",
    )
    parser.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help=(
            "Also write one row per mask channel to this CSV file. "
            "Columns are channel, files, size, threshold, model, "
            "mask_pixels, predicted_pixels, dice, and iou. "
            "dice and iou use the same four-decimal text the command prints, "
            "or n/a when the denominator is 0. files, size, threshold, and "
            "model repeat the printed files line. The parent directory is "
            "created if it is missing. Omit this flag to print the report only. "
            "The file records this run's overlap on the given files. "
            "It is not a benchmark result."
        ),
    )
    return parser.parse_args(argv)


def ratio_text(numerator, denominator):
    if denominator <= 0:
        return "n/a"
    return f"{numerator / denominator:.4f}"


CSV_FIELDNAMES = (
    "channel",
    "files",
    "size",
    "threshold",
    "model",
    "mask_pixels",
    "predicted_pixels",
    "dice",
    "iou",
)


def write_evaluate_csv(path, rows):
    """Write one overlap row per mask channel to ``path``.

    Columns are ``channel``, ``files``, ``size``, ``threshold``, ``model``,
    ``mask_pixels``, ``predicted_pixels``, ``dice``, and ``iou``, in that
    order. One row per channel, in channel order. ``dice`` and ``iou`` are
    the same text the command prints, including ``n/a`` when the denominator
    is 0. ``files``, ``size``, ``threshold``, and ``model`` repeat the values
    from the printed files line. The parent directory is created when it is
    missing. This does not score the masks again and does not add a metric
    the command does not already print.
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


def require_existing(path, label):
    """Return ``path`` when it exists.

    A missing path stops with an error that names the path. ``label`` is
    ``Image`` or ``Mask``.
    """
    candidate = Path(path)
    if not candidate.exists():
        raise SystemExit(f"{label} path not found: {candidate}")
    return candidate


def require_supported_image(path):
    """Stop when an existing image file has an unsupported suffix."""
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise SystemExit(f"Unsupported image suffix: {path}")
    return path


def require_supported_mask(path):
    """Stop when an existing mask file has an unsupported suffix."""
    if path.suffix.lower() not in MASK_EXTENSIONS:
        raise SystemExit(f"Unsupported mask suffix: {path}")
    return path


def find_mask_in_directory(image_path, masks_dir, mask_suffix):
    """Return the one mask in ``masks_dir`` for ``image_path``.

    The directory rule is the same as ``BasicDataset``:
    ``<image-stem><mask-suffix>.*``. None or more than one match stops with
    an error that names the image id and the matches.
    """
    image_id = image_path.stem
    matches = sorted(glob(join(str(masks_dir), image_id + mask_suffix + ".*")))
    if len(matches) != 1:
        raise SystemExit(
            f"Either no mask or multiple masks found for the ID {image_id}: {matches}"
        )
    return require_supported_mask(Path(matches[0]))


class _MaskReader:
    """Holds ``size`` so ``BasicDataset._load_mask`` can remap one file."""

    def __init__(self, size):
        self.size = int(size)


class NamedPairDataset(Dataset):
    """One named image file and one named mask file.

    Loading matches ``BasicDataset``: ``read_image_chw`` for the image and
    the same annotation remap and nearest resize for the mask. The mask
    filename does not have to follow the directory naming rule.
    """

    def __init__(self, image_path, mask_path, size):
        self.image_path = Path(image_path)
        self.mask_path = Path(mask_path)
        self.size = int(size)
        self._mask_reader = _MaskReader(self.size)

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        image = read_image_chw(self.image_path, self.size)
        mask = BasicDataset._load_mask(self._mask_reader, str(self.mask_path))
        return {
            "image": torch.from_numpy(image).type(torch.FloatTensor),
            "mask": torch.from_numpy(mask).type(torch.FloatTensor),
        }


def resolve_eval_dataset(images, masks, mask_suffix, size):
    """Return the dataset ``--images`` and ``--masks`` name.

    Two directories keep the current ``BasicDataset`` pairing. One image
    file and one mask file compare that named pair. One image file and a
    mask directory find ``<image-stem><mask-suffix>.*``. A directory of
    images with one mask file stops with an error that names both paths.
    """
    images_path = require_existing(images, "Image")
    masks_path = require_existing(masks, "Mask")

    if images_path.is_dir() and masks_path.is_dir():
        require_dir(images_path, "Image")
        require_dir(masks_path, "Mask")
        return BasicDataset(
            imgs_dir=str(images_path),
            masks_dir=str(masks_path),
            mask_suffix=mask_suffix,
            size=size,
        )

    if images_path.is_dir() and masks_path.is_file():
        raise SystemExit(
            f"--images is a directory ({images_path}) and --masks is one file "
            f"({masks_path}). One mask file is not a pairing for a directory "
            "of images."
        )

    if images_path.is_file() and masks_path.is_file():
        require_supported_image(images_path)
        require_supported_mask(masks_path)
        return NamedPairDataset(images_path, masks_path, size)

    if images_path.is_file() and masks_path.is_dir():
        require_supported_image(images_path)
        mask_path = find_mask_in_directory(images_path, masks_path, mask_suffix)
        return NamedPairDataset(images_path, mask_path, size)

    raise SystemExit(
        f"Image path {images_path} and mask path {masks_path} must each be "
        "a file or a directory."
    )


def main(argv=None):
    args = parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        raise SystemExit("--threshold must be between 0 and 1")
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    trained_size = int(checkpoint.get("image_size", 256))
    size = check_size(args.size if args.size is not None else trained_size)
    if size != trained_size:
        print(
            f"checkpoint image_size is {trained_size}; scoring at size {size}."
        )

    dataset = resolve_eval_dataset(
        args.images, args.masks, args.mask_suffix, size
    )
    if len(dataset) == 0:
        raise SystemExit(f"No images found in {args.images}")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    n_class = int(checkpoint["n_class"])
    try:
        model = load_resnet_unet(checkpoint, backbone=args.model).to(device)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    model.eval()

    true_positive = torch.zeros(n_class, dtype=torch.float64)
    false_positive = torch.zeros(n_class, dtype=torch.float64)
    false_negative = torch.zeros(n_class, dtype=torch.float64)
    mask_pixels = torch.zeros(n_class, dtype=torch.float64)
    predicted_pixels = torch.zeros(n_class, dtype=torch.float64)
    agreed = 0.0
    total_pixels = 0.0
    files = 0

    with torch.no_grad():
        for batch in loader:
            images = imagenet_normalize(batch["image"].to(device))
            masks = batch["mask"].to(device)
            if masks.shape[1] != n_class:
                raise SystemExit(
                    f"mask channels {masks.shape[1]} do not match checkpoint n_class={n_class}"
                )
            logits = model(images)
            prediction = (torch.sigmoid(logits) >= args.threshold).to(dtype=torch.float32)
            target = (masks >= 0.5).to(dtype=torch.float32)
            if prediction.shape != target.shape:
                raise SystemExit(
                    f"prediction shape {tuple(prediction.shape)} does not match "
                    f"mask shape {tuple(target.shape)}"
                )
            # Sum over batch and spatial axes, keep the channel axis.
            reduce_dims = (0, 2, 3)
            true_positive += (prediction * target).sum(dim=reduce_dims).cpu().to(torch.float64)
            false_positive += (prediction * (1.0 - target)).sum(dim=reduce_dims).cpu().to(torch.float64)
            false_negative += ((1.0 - prediction) * target).sum(dim=reduce_dims).cpu().to(torch.float64)
            mask_pixels += target.sum(dim=reduce_dims).cpu().to(torch.float64)
            predicted_pixels += prediction.sum(dim=reduce_dims).cpu().to(torch.float64)
            agreed += float((prediction == target).sum().item())
            total_pixels += float(target.numel())
            files += int(images.shape[0])

    print(
        "Scope: overlap between this checkpoint and the masks in the given folders, on this run."
    )
    print(
        f"files: {files}  size: {size}  threshold: {args.threshold}  "
        f"model: {model.backbone_name}"
    )
    print(f"pixel_agreement: {ratio_text(agreed, total_pixels)}")
    csv_rows = []
    for channel in range(n_class):
        tp = float(true_positive[channel])
        fp = float(false_positive[channel])
        fn = float(false_negative[channel])
        dice = ratio_text(2.0 * tp, 2.0 * tp + fp + fn)
        iou = ratio_text(tp, tp + fp + fn)
        print(
            f"channel {channel}  "
            f"mask_pixels={int(mask_pixels[channel])}  "
            f"predicted_pixels={int(predicted_pixels[channel])}  "
            f"dice={dice}  iou={iou}"
        )
        csv_rows.append(
            {
                "channel": channel,
                "files": files,
                "size": size,
                "threshold": args.threshold,
                "model": model.backbone_name,
                "mask_pixels": int(mask_pixels[channel]),
                "predicted_pixels": int(predicted_pixels[channel]),
                "dice": dice,
                "iou": iou,
            }
        )
    if args.csv is not None:
        write_evaluate_csv(args.csv, csv_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
