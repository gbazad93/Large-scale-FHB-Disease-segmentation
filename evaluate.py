"""Compare a train.py checkpoint with paired masks.

Prints per-channel overlap for the files in ``--images`` and ``--masks``.
The printout describes that comparison on this run.

``--csv PATH`` also writes one row per mask channel to a CSV file. Omit
the flag and the command only prints the report. The file records this
run's overlap on the given folders. It is not a benchmark result.

Run from the repository root:

    python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt
    python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --model resnet18
    python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --csv predictions/evaluate.csv
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from Model.model import backbone_names, load_resnet_unet
from utils.dataset import BasicDataset
from utils.runtime import (
    REPO_ROOT,
    HelpFormatter,
    check_size,
    imagenet_normalize,
    load_checkpoint,
    require_dir,
    resolve_device,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare a checkpoint from train.py with paired masks. "
            "Defaults are the five sample pairs in dataset/."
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
        "--masks",
        default=str(REPO_ROOT / "dataset" / "annotations"),
        help="Directory of mask images paired by filename id.",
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
            "The file records this run's overlap on the given folders. "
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


def main(argv=None):
    args = parse_args(argv)
    if not 0.0 < args.threshold < 1.0:
        raise SystemExit("--threshold must be between 0 and 1")
    require_dir(args.images, "Image")
    require_dir(args.masks, "Mask")
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    trained_size = int(checkpoint.get("image_size", 256))
    size = check_size(args.size if args.size is not None else trained_size)
    if size != trained_size:
        print(
            f"checkpoint image_size is {trained_size}; scoring at size {size}."
        )

    dataset = BasicDataset(
        imgs_dir=args.images,
        masks_dir=args.masks,
        mask_suffix=args.mask_suffix,
        size=size,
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
