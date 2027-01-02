"""Train ResNetUNet on paired field images and masks.

The default folders are the five sample pairs in this repository. A few
epochs on those files exercises the training loop. The loss printed here is
the training objective on the files in ``--images`` and ``--masks``.

``--augment`` is off unless you pass it. It applies flips, 90-degree
rotations, and color jitter while training. The geometric map is shared by
the image and the mask. Color jitter changes the image only.

``--val-images`` and ``--val-masks`` are optional and default to unset. When
both are set, each epoch also prints ``val_loss``, the mean
``BCEWithLogitsLoss`` on those validation pairs. Validation runs in
evaluation mode, with no gradient update and without ``--augment``. That
value is not an accuracy, Dice, IoU, or a benchmark result. This command
does not split the training pairs.

``--save-best PATH`` is optional and defaults to unset. It requires both
validation directories. After each epoch, when that epoch's ``val_loss`` is
strictly lower than the lowest seen so far, the command saves that epoch's
weights to ``PATH`` in the same checkpoint format as ``--output``. A later
tie keeps the earlier epoch. ``--output`` still receives the last epoch
that ran.

``--early-stopping-patience N`` is optional and defaults to unset. It
requires both validation directories. ``N`` is an integer greater than or
equal to 1. After each epoch, the command compares that epoch's
``val_loss`` with the lowest ``val_loss`` seen so far, using the same
strict comparison as ``--save-best``: a later tie is not an improvement.
Consecutive epochs whose ``val_loss`` is not strictly lower increment a
count. A strictly lower epoch resets that count. Training stops when the
count reaches ``N``, or when ``--epochs`` is reached, whichever comes
first. ``--output`` receives the weights from the last epoch that ran.

``--csv PATH`` also writes one row per epoch to a CSV file. Omit the flag
and the command only prints the lines. Without the validation directories,
the file records this run's mean training objective on the files it was
given. It is not a validation score, an accuracy, or a benchmark result.
When both validation directories are set, the file also includes
``val_loss``.

``--resume PATH`` is optional and defaults to unset. It loads
``model_state_dict`` from a checkpoint written by ``train.py`` before the
first epoch. Without ``--resume-optimizer``, Adam starts with a fresh
optimizer state. When ``--resume`` is set, ImageNet-1K encoder weights
are not downloaded or applied. ``--pretrained`` cannot be combined with
``--resume``. ``--no-pretrained`` may be passed with ``--resume`` and
does not change the loaded weights. ``--epochs`` is the number of epochs
this run trains.

``--save-optimizer`` is optional and defaults to unset. When it is set,
``--output`` and, if ``--save-best`` is set, the best-validation
checkpoint also store ``optimizer_state_dict`` from Adam at the moment
that file is written. Periodic checkpoints from ``--save-every`` use the
same rule. When it is unset, those files keep the current checkpoint
format and do not store optimizer state.

``--save-every N`` is optional and defaults to unset. ``N`` is an integer
greater than or equal to 1. After each epoch of this run whose 1-based
epoch number is divisible by ``N``, the command writes that epoch's
weights next to ``--output``. ``E`` is the epoch number within this run,
starting at 1. It is not a cumulative count across ``--resume``.
``--output`` is still written after the last epoch that ran.

``--save-seed`` is optional and defaults to unset. When it is set,
``--output`` and any ``--save-best`` or ``--save-every`` checkpoint
written by this run also store ``seed`` equal to the integer ``--seed``
this run used. When it is unset, those files do not contain a ``seed``
key. ``--save-seed`` does not change how ``--seed`` seeds the run.
``--resume`` does not restore a seed from a checkpoint.

``--resume-optimizer`` is optional and defaults to unset. It is valid
only together with ``--resume``. When both are set, the command loads
``model_state_dict`` as ``--resume`` already does, then loads
``optimizer_state_dict`` into Adam before the first epoch.

Run from the repository root:

    python train.py
    python train.py --epochs 1 --size 128 --no-pretrained
    python train.py --model resnet34 --epochs 1 --size 128 --no-pretrained
    python train.py --epochs 1 --size 128 --no-pretrained --augment
    python train.py --epochs 1 --size 128 --no-pretrained --csv checkpoints/train.csv
    python train.py --epochs 1 --size 128 --no-pretrained --val-images dataset/images --val-masks dataset/annotations --save-best checkpoints/best.pt
    python train.py --epochs 1 --size 128 --no-pretrained --val-images dataset/images --val-masks dataset/annotations --early-stopping-patience 1
    python train.py --epochs 1 --size 128 --no-pretrained --resume checkpoints/sample_resnet18_unet.pt --output checkpoints/sample_resnet18_unet_resumed.pt
    python train.py --epochs 1 --size 128 --no-pretrained --save-optimizer
    python train.py --epochs 2 --size 128 --no-pretrained --save-every 1 --output checkpoints/sample_resnet18_unet.pt
    python train.py --epochs 1 --size 128 --no-pretrained --save-seed
"""

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from Model.model import (
    DEFAULT_BACKBONE,
    ResNetUNet,
    backbone_names,
    encoder_weights_name,
)
from utils.augment import augment_batch
from utils.dataset import BasicDataset
from utils.runtime import (
    ENCODER_WEIGHTS_NAME,
    REPO_ROOT,
    HelpFormatter,
    check_size,
    imagenet_normalize,
    load_checkpoint,
    require_dir,
    resolve_device,
    save_checkpoint,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Train ResNetUNet on paired images and masks. "
            "Defaults point at the five sample pairs shipped in dataset/."
        ),
        formatter_class=HelpFormatter,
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
    parser.add_argument(
        "--mask-suffix",
        default="_mask",
        help="Text between the image id and the mask extension.",
    )
    parser.add_argument(
        "--val-images",
        default=None,
        metavar="DIR",
        help=(
            "Optional directory of validation field images. Default is unset. "
            "Requires --val-masks. Pairing uses the same --mask-suffix rule "
            "as training. This command does not split the training pairs."
        ),
    )
    parser.add_argument(
        "--val-masks",
        default=None,
        metavar="DIR",
        help=(
            "Optional directory of validation masks paired by filename id. "
            "Default is unset. Requires --val-images."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Training epochs for this run.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate.")
    parser.add_argument(
        "--size",
        type=int,
        default=256,
        help=(
            "Square side passed to BasicDataset. "
            "256 keeps the sample run practical on CPU. "
            "The dataset class itself still defaults to 1024."
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu, cuda, or auto.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--save-seed",
        action="store_true",
        help=(
            "Also store the integer --seed this run used in --output and "
            "in any --save-best or --save-every checkpoint written by this "
            "run. Default is unset. When unset, those files keep the "
            "current checkpoint format and do not contain a seed key. "
            "When set, each file stores seed equal to --seed, and the "
            "command prints one line seed: <N>. --save-seed does not "
            "change how --seed seeds the run. --resume does not restore "
            "a seed from a checkpoint."
        ),
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help=(
            "Apply training-time flips, 90-degree rotations, and color jitter. "
            "Off by default. Flips and rotations use one nearest-neighbor map "
            "on the image and the mask. Color jitter changes the image only. "
            "Validation, when requested, does not use --augment."
        ),
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "checkpoints" / "sample_resnet18_unet.pt"),
        help="Checkpoint path written at the end of training.",
    )
    parser.add_argument(
        "--save-best",
        default=None,
        metavar="PATH",
        help=(
            "Optional path for the checkpoint from the epoch with the lowest "
            "validation loss. Default is unset. Requires both --val-images "
            "and --val-masks. After each epoch, when that epoch's val_loss is "
            "strictly lower than the lowest seen so far, the weights from that "
            "epoch are saved to PATH in the same checkpoint format as --output. "
            "A later tie keeps the earlier epoch. --output still receives the "
            "last epoch that ran. PATH must not resolve to the same file as "
            "--output. val_loss is the mean BCEWithLogitsLoss on the "
            "validation files. It is not an accuracy, Dice, IoU, or a "
            "benchmark result."
        ),
    )
    parser.add_argument(
        "--save-every",
        default=None,
        type=parse_save_every,
        metavar="N",
        help=(
            "Optional interval for periodic checkpoints. Default is unset. "
            "N must be an integer greater than or equal to 1. After each "
            "epoch of this run whose 1-based epoch number is divisible by N, "
            "the command writes that epoch's weights next to --output. If "
            "--output is DIR/STEM.SUFFIX, epoch E is DIR/STEM_epochE.SUFFIX. "
            "If --output has no suffix, the file is DIR/STEM_epochE. E is "
            "the epoch number within this run, starting at 1, not a "
            "cumulative count across --resume. The periodic file uses the "
            "same checkpoint format as --output at that moment, including "
            "epochs_trained for that epoch. If --save-optimizer is set, the "
            "periodic file also stores optimizer_state_dict. --output is "
            "still written after the last epoch that ran. --save-best keeps "
            "its current rules. If a periodic path would resolve to the same "
            "path as --output or --save-best, the command stops before "
            "training."
        ),
    )
    parser.add_argument(
        "--early-stopping-patience",
        default=None,
        type=parse_early_stopping_patience,
        metavar="N",
        help=(
            "Optional patience for early stopping on validation loss. "
            "Default is unset. Requires both --val-images and --val-masks. "
            "N must be an integer greater than or equal to 1. After each "
            "epoch, val_loss is compared with the lowest val_loss seen so "
            "far, using the same strict comparison as --save-best: a later "
            "tie is not an improvement. Consecutive epochs whose val_loss is "
            "not strictly lower increment a count. A strictly lower epoch "
            "resets that count. Training stops when the count reaches N, or "
            "when --epochs is reached, whichever comes first. --output "
            "receives the weights from the last epoch that ran. val_loss is "
            "the mean BCEWithLogitsLoss on the validation files. It is not "
            "an accuracy, Dice, IoU, or a benchmark result."
        ),
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_BACKBONE,
        choices=backbone_names(),
        help=(
            "Encoder from the registry in Model/model.py. "
            "resnet18 keeps the current network."
        ),
    )
    parser.add_argument(
        "--pretrained",
        action=PretrainedAction,
        default=True,
        help=(
            "Initialize the selected encoder from its ImageNet-1K weights. "
            f"The default {DEFAULT_BACKBONE} encoder uses {ENCODER_WEIGHTS_NAME}. "
            "--no-pretrained leaves every weight random. "
            "--pretrained cannot be combined with --resume, because --resume "
            "already supplies the weights. --no-pretrained may be combined "
            "with --resume and does not change the loaded weights."
        ),
    )
    parser.add_argument(
        "--resume",
        default=None,
        metavar="PATH",
        help=(
            "Optional path to a checkpoint written by train.py. Default is "
            "unset. Loads model_state_dict from PATH before the first epoch. "
            "Without --resume-optimizer, Adam starts with a fresh optimizer "
            "state. When this flag is set, ImageNet-1K encoder weights are "
            "not downloaded or applied. --pretrained cannot be combined with "
            "--resume. --no-pretrained may be passed with --resume and does "
            "not change the loaded weights. --epochs is the number of epochs "
            "this run trains."
        ),
    )
    parser.add_argument(
        "--save-optimizer",
        action="store_true",
        help=(
            "Also store Adam optimizer_state_dict in --output and, when "
            "--save-best is set, in that best-validation checkpoint. When "
            "--save-every is set, periodic checkpoints follow the same "
            "rule. Default is unset. When unset, those files keep the "
            "current checkpoint format and do not store optimizer state. "
            "When set, each file stores optimizer_state_dict from Adam at "
            "the moment that file is written."
        ),
    )
    parser.add_argument(
        "--resume-optimizer",
        action="store_true",
        help=(
            "Restore Adam optimizer_state_dict from the --resume checkpoint "
            "before the first epoch. Default is unset. Valid only together "
            "with --resume. Without this flag, --resume keeps a fresh Adam "
            "optimizer state. If the checkpoint has no optimizer_state_dict, "
            "the command stops."
        ),
    )
    parser.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help=(
            "Also write one row per epoch to this CSV file. "
            "Without --val-images and --val-masks, columns are epoch, epochs, "
            "mean_loss, files, size, model, pretrained_encoder, and augment. "
            "When both validation directories are set, val_loss is added after "
            "mean_loss. mean_loss and val_loss use the same six-decimal text "
            "the command prints. files, size, and model repeat the printed "
            "training-files and device lines. pretrained_encoder is the boolean "
            "printed as pretrained_encoder. augment is true only when --augment "
            "was passed. The parent directory is created if it is missing. Omit "
            "this flag to print the lines only. Without the validation "
            "directories, the file records this run's mean training objective "
            "on the files it was given. It is not a validation score, an "
            "accuracy, or a benchmark result. With the validation directories, "
            "val_loss is the mean BCEWithLogitsLoss on those files. It is not "
            "an accuracy, Dice, IoU, or a benchmark result."
        ),
    )
    parser.set_defaults(pretrained_passed=False)
    args = parser.parse_args(argv)
    args.size_passed = option_was_passed(argv, "--size")
    return args


class PretrainedAction(argparse.BooleanOptionalAction):
    """BooleanOptionalAction that records whether the flag was passed.

    The parser default stays true, matching the previous ``--pretrained``
    default. ``pretrained_passed`` is true only when ``--pretrained`` or
    ``--no-pretrained`` appears, so ``--resume`` can reject an explicit
    ``--pretrained`` without treating the default as an explicit flag.
    """

    def __call__(self, parser, namespace, values, option_string=None):
        super().__call__(parser, namespace, values, option_string)
        namespace.pretrained_passed = True


def option_was_passed(argv, option):
    """True when ``option`` or ``option=value`` appears in the argument list.

    ``argv`` is the list passed to ``parse_args``. ``None`` uses
    ``sys.argv[1:]``. This detects whether a flag such as ``--size`` was
    passed, rather than comparing the parsed value with the default.
    """
    tokens = sys.argv[1:] if argv is None else list(argv)
    prefix = option + "="
    return any(token == option or token.startswith(prefix) for token in tokens)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


CSV_FIELDNAMES = (
    "epoch",
    "epochs",
    "mean_loss",
    "files",
    "size",
    "model",
    "pretrained_encoder",
    "augment",
)

CSV_FIELDNAMES_WITH_VAL = (
    "epoch",
    "epochs",
    "mean_loss",
    "val_loss",
    "files",
    "size",
    "model",
    "pretrained_encoder",
    "augment",
)


def write_train_csv(path, rows, fieldnames=CSV_FIELDNAMES):
    """Write one training-loss row per epoch to ``path``.

    Without validation directories, columns are ``epoch``, ``epochs``,
    ``mean_loss``, ``files``, ``size``, ``model``, ``pretrained_encoder``,
    and ``augment``, in that order. When validation directories are set,
    ``val_loss`` is added after ``mean_loss``. One row per epoch, in epoch
    order. ``mean_loss`` and ``val_loss`` are the same six-decimal text the
    command prints. ``files``, ``size``, and ``model`` repeat the values
    from the printed training-files and device lines.
    ``pretrained_encoder`` is the boolean printed as ``pretrained_encoder:``.
    ``augment`` is true only when ``--augment`` was passed. The parent
    directory is created when it is missing. This does not train again and
    does not add a metric the command does not already print. Without the
    validation directories, the file records this run's mean training
    objective on the files it was given. It is not a validation score, an
    accuracy, or a benchmark result. With the validation directories,
    ``val_loss`` is the mean ``BCEWithLogitsLoss`` on those files. It is
    not an accuracy, Dice, IoU, or a benchmark result.
    """
    destination = Path(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        raise SystemExit(f"failed to write {destination}: {exc}") from exc
    return destination


def maybe_augment(images, masks, enabled, generator):
    """Return the batch unchanged when ``enabled`` is false.

    When ``enabled`` is true, each item is flipped, rotated, and color-jittered
    with ``generator``. The image and the mask share the geometric map.
    """
    if not enabled:
        return images, masks
    return augment_batch(images, masks, generator)


def require_validation_dirs(val_images, val_masks):
    """Return the two validation directories, or ``(None, None)`` when unset.

    Both flags default to unset. If only one is set, stop and name the
    missing flag. If both are set, each path must be an existing directory.
    A missing path stops with an error that names the path.
    """
    images_set = val_images is not None
    masks_set = val_masks is not None
    if not images_set and not masks_set:
        return None, None
    if images_set and not masks_set:
        raise SystemExit("--val-masks is required when --val-images is set")
    if masks_set and not images_set:
        raise SystemExit("--val-images is required when --val-masks is set")
    require_dir(val_images, "Validation image")
    require_dir(val_masks, "Validation mask")
    return val_images, val_masks


def require_save_best(save_best, output, val_images, val_masks):
    """Return ``save_best`` unchanged, or ``None`` when the flag is unset.

    ``--save-best`` requires both validation directories. ``PATH`` must not
    resolve to the same file as ``--output``.
    """
    if save_best is None:
        return None
    if val_images is None or val_masks is None:
        raise SystemExit(
            "--save-best requires both validation directories"
        )
    if Path(save_best).resolve() == Path(output).resolve():
        raise SystemExit(
            "--save-best and --output resolve to the same path"
        )
    return save_best


def is_strictly_lower_val_loss(val_loss, best_val_loss):
    """True when ``val_loss`` is strictly lower than the lowest seen so far.

    The first epoch has no previous lowest value, so it is saved. A later
    tie keeps the earlier epoch.
    """
    return best_val_loss is None or val_loss < best_val_loss


def parse_save_every(value):
    """Parse ``--save-every``. The value must be an integer."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "--save-every must be an integer greater than or equal to 1"
        ) from exc


def periodic_checkpoint_path(output, epoch):
    """Return the periodic checkpoint path for ``epoch`` next to ``output``.

    If ``output`` is ``DIR/STEM.SUFFIX``, the path is
    ``DIR/STEM_epochE.SUFFIX``. If ``output`` has no suffix, the path is
    ``DIR/STEM_epochE``. ``epoch`` is the 1-based epoch number within this
    run.
    """
    destination = Path(output)
    suffix = destination.suffix
    if suffix:
        name = f"{destination.stem}_epoch{epoch}{suffix}"
    else:
        name = f"{destination.name}_epoch{epoch}"
    return destination.with_name(name)


def require_save_every(save_every, output, save_best, epochs):
    """Return ``save_every`` unchanged, or ``None`` when the flag is unset.

    ``N`` must be an integer greater than or equal to 1. A periodic path
    that would resolve to ``--output`` or ``--save-best`` stops before
    training. The ``_epochE`` name cannot equal ``--output`` itself; the
    ``--save-best`` path can still collide when it uses that name.
    """
    if save_every is None:
        return None
    if save_every < 1:
        raise SystemExit(
            "--save-every must be an integer greater than or equal to 1"
        )
    output_path = Path(output).resolve()
    best_path = Path(save_best).resolve() if save_best is not None else None
    for epoch in range(1, epochs + 1):
        if epoch % save_every != 0:
            continue
        periodic = periodic_checkpoint_path(output, epoch).resolve()
        if periodic == output_path:
            raise SystemExit(
                f"--save-every path {periodic} collides with --output "
                f"{output_path}"
            )
        if best_path is not None and periodic == best_path:
            raise SystemExit(
                f"--save-every path {periodic} collides with --save-best "
                f"{best_path}"
            )
    return save_every


def parse_early_stopping_patience(value):
    """Parse ``--early-stopping-patience``. The value must be an integer."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "--early-stopping-patience must be an integer greater than or "
            "equal to 1"
        ) from exc


def require_early_stopping_patience(patience, val_images, val_masks):
    """Return ``patience`` unchanged, or ``None`` when the flag is unset.

    ``N`` must be an integer greater than or equal to 1.
    ``--early-stopping-patience`` requires both validation directories.
    """
    if patience is None:
        return None
    if patience < 1:
        raise SystemExit(
            "--early-stopping-patience must be an integer greater than or "
            "equal to 1"
        )
    if val_images is None or val_masks is None:
        raise SystemExit(
            "--early-stopping-patience requires both validation directories"
        )
    return patience


def update_early_stopping(val_loss, best_val_loss, epochs_without_improvement, patience):
    """Update the best validation loss and the patience counter.

    Uses the same strict comparison as ``--save-best``: a later tie is not
    an improvement, and the earlier epoch stays the best. Consecutive
    epochs whose ``val_loss`` is not strictly lower than the best so far
    increment ``epochs_without_improvement``. A strictly lower epoch
    resets that count to 0. Training should stop when the count reaches
    ``patience``.
    """
    if is_strictly_lower_val_loss(val_loss, best_val_loss):
        return val_loss, 0, False
    epochs_without_improvement += 1
    should_stop = (
        patience is not None and epochs_without_improvement >= patience
    )
    return best_val_loss, epochs_without_improvement, should_stop


def resolve_pretrained(pretrained, pretrained_passed, resume):
    """Return the encoder-initialization flag for this run.

    When ``--resume`` is unset, the default stays true. When ``--resume``
    is set, ImageNet-1K weights are not applied. An explicit
    ``--pretrained`` stops with an error. ``--no-pretrained`` may be
    combined with ``--resume`` and does not change the loaded weights.
    """
    if resume is not None:
        if pretrained_passed and pretrained:
            raise SystemExit(
                "--resume already supplies the weights and --pretrained "
                "cannot be combined with it"
            )
        return False
    return pretrained


def load_resume_checkpoint(path, device):
    """Load a ``train.py`` checkpoint named by ``--resume``.

    A missing path, or a file that is not a dict with ``model_state_dict``,
    stops with an error that names ``--resume`` and the path.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise SystemExit(f"--resume checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = load_checkpoint(checkpoint_path, device)
    except SystemExit as exc:
        raise SystemExit(
            f"--resume {checkpoint_path} is not a checkpoint written by train.py"
        ) from exc
    except Exception as exc:
        raise SystemExit(
            f"--resume {checkpoint_path} is not a checkpoint written by train.py"
        ) from exc
    return checkpoint


def checkpoint_backbone(checkpoint):
    """Return the backbone recorded in ``checkpoint``.

    A checkpoint that does not record a backbone is treated as
    ``resnet18``, the same fallback ``evaluate.py`` and ``predict.py`` use.
    """
    if "backbone" not in checkpoint:
        return DEFAULT_BACKBONE
    return checkpoint["backbone"]


def require_resume_backbone(checkpoint, model_name):
    """Stop when the resume checkpoint backbone differs from ``--model``."""
    recorded = checkpoint_backbone(checkpoint)
    if recorded != model_name:
        raise SystemExit(
            f"--resume checkpoint backbone is {recorded}, not --model {model_name}"
        )
    return recorded


def require_resume_n_class(checkpoint, n_class):
    """Stop when the resume checkpoint ``n_class`` differs from the masks."""
    if "n_class" not in checkpoint:
        return n_class
    recorded = int(checkpoint["n_class"])
    if recorded != n_class:
        raise SystemExit(
            f"--resume checkpoint n_class is {recorded}, not training mask "
            f"channel count {n_class}"
        )
    return recorded


def resolve_resume_size(checkpoint, size, size_passed):
    """Return the square size for a resumed run.

    If the checkpoint records ``image_size`` and ``--size`` was passed and
    differs, stop and name both sizes. If ``--size`` was not passed, use
    the stored ``image_size`` when present. If it records none, keep
    ``size``.
    """
    if "image_size" not in checkpoint:
        return size
    stored = int(checkpoint["image_size"])
    if size_passed and size != stored:
        raise SystemExit(
            f"--resume checkpoint image_size is {stored}, not --size {size}"
        )
    if not size_passed:
        return stored
    return size


def load_resume_weights(model, checkpoint, path):
    """Load ``model_state_dict`` from a resume checkpoint into ``model``."""
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as exc:
        raise SystemExit(
            f"--resume {path} could not load model_state_dict: {exc}"
        ) from exc
    return model


def require_resume_optimizer(resume_optimizer, resume):
    """Stop when ``--resume-optimizer`` is passed without ``--resume``."""
    if resume_optimizer and resume is None:
        raise SystemExit("--resume-optimizer requires --resume")
    return resume_optimizer


def load_resume_optimizer(optimizer, checkpoint, path):
    """Load ``optimizer_state_dict`` from a resume checkpoint into Adam.

    A checkpoint with no ``optimizer_state_dict`` stops with an error that
    names ``--resume-optimizer`` and the path.
    """
    if "optimizer_state_dict" not in checkpoint:
        raise SystemExit(
            f"--resume-optimizer {path} has no optimizer_state_dict"
        )
    try:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    except Exception as exc:
        raise SystemExit(
            f"--resume-optimizer {path} could not load optimizer_state_dict: {exc}"
        ) from exc
    return optimizer


def checkpoint_kwargs(args, n_class, size, epochs_trained, optimizer=None):
    """Keyword arguments shared by checkpoint files written by this command.

    When ``--save-optimizer`` is unset, the returned keys match the current
    checkpoint format. When it is set, ``optimizer_state_dict`` is taken
    from Adam at the moment this function is called. When ``--save-seed``
    is set, ``seed`` is the integer ``--seed`` this run used. When
    ``--save-seed`` is unset, the payload does not contain a ``seed`` key.
    """
    payload = {
        "n_class": n_class,
        "image_size": size,
        "epochs_trained": epochs_trained,
        "encoder_weights": (
            encoder_weights_name(args.model) if args.pretrained else None
        ),
        "backbone": args.model,
        "mask_suffix": args.mask_suffix,
    }
    if args.save_optimizer:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if args.save_seed:
        payload["seed"] = int(args.seed)
    return payload


def mean_objective(model, loader, criterion, device, n_class):
    """Mean ``BCEWithLogitsLoss`` over the files in ``loader``.

    The model is left in its current mode. Callers that need evaluation
    mode set it before this function. No optimizer step is taken here.
    """
    total = 0.0
    count = 0
    for batch in loader:
        images = imagenet_normalize(batch["image"].to(device))
        masks = batch["mask"].to(device)
        if masks.ndim != 4 or masks.shape[1] != n_class:
            raise SystemExit(
                f"mask shape {tuple(masks.shape)} does not match n_class={n_class}"
            )
        logits = model(images)
        if logits.shape[-2:] != images.shape[-2:]:
            raise SystemExit(
                f"model spatial size {tuple(logits.shape)} does not match "
                f"input {tuple(images.shape)}"
            )
        loss = criterion(logits, masks)
        total += float(loss.item()) * images.shape[0]
        count += images.shape[0]
    if count == 0:
        raise SystemExit("No validation files found")
    return total / count


def main(argv=None):
    args = parse_args(argv)
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    args.pretrained = resolve_pretrained(
        args.pretrained, args.pretrained_passed, args.resume
    )
    require_resume_optimizer(args.resume_optimizer, args.resume)
    if args.resume is None:
        size = check_size(args.size)
    else:
        size = args.size
    require_dir(args.images, "Image")
    require_dir(args.masks, "Mask")
    save_best = require_save_best(
        args.save_best, args.output, args.val_images, args.val_masks
    )
    save_every = require_save_every(
        args.save_every, args.output, save_best, args.epochs
    )
    early_stopping_patience = require_early_stopping_patience(
        args.early_stopping_patience, args.val_images, args.val_masks
    )
    val_images, val_masks = require_validation_dirs(args.val_images, args.val_masks)
    device = resolve_device(args.device)
    resume_checkpoint = None
    if args.resume is not None:
        resume_checkpoint = load_resume_checkpoint(args.resume, device)
        require_resume_backbone(resume_checkpoint, args.model)
        size = resolve_resume_size(
            resume_checkpoint, args.size, args.size_passed
        )
        size = check_size(size)
    set_seed(args.seed)
    aug_generator = None
    if args.augment:
        aug_generator = torch.Generator()
        aug_generator.manual_seed(args.seed)

    dataset = BasicDataset(
        imgs_dir=args.images,
        masks_dir=args.masks,
        mask_suffix=args.mask_suffix,
        size=size,
    )
    if len(dataset) == 0:
        raise SystemExit(f"No images found in {args.images}")

    val_dataset = None
    val_loader = None
    if val_images is not None:
        val_dataset = BasicDataset(
            imgs_dir=val_images,
            masks_dir=val_masks,
            mask_suffix=args.mask_suffix,
            size=size,
        )
        if len(val_dataset) == 0:
            raise SystemExit(f"No images found in {val_images}")

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
    )
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

    n_class = int(dataset[0]["mask"].shape[0])
    if resume_checkpoint is not None:
        require_resume_n_class(resume_checkpoint, n_class)
        model = ResNetUNet(
            n_class, pretrained=False, backbone=args.model
        ).to(device)
        load_resume_weights(model, resume_checkpoint, args.resume)
    else:
        model = ResNetUNet(
            n_class, pretrained=args.pretrained, backbone=args.model
        ).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    if args.resume_optimizer:
        load_resume_optimizer(optimizer, resume_checkpoint, args.resume)

    print(f"training files: {len(dataset)}")
    if val_dataset is not None:
        print(f"validation files: {len(val_dataset)}")
    print(
        f"device: {device}  size: {size}  epochs: {args.epochs}  "
        f"batch_size: {args.batch_size}  model: {args.model}  "
        f"pretrained_encoder: {args.pretrained}"
    )
    if args.save_seed:
        print(f"seed: {args.seed}")
    if args.resume is not None:
        print(f"resume: {args.resume}")
    if args.resume_optimizer:
        print("restored optimizer state")
    if args.augment:
        print(
            "augment: flips, 90-degree rotations, and color jitter "
            "(one nearest-neighbor map for the image and the mask; "
            "color jitter is image-only)."
        )
        print(
            "loss below is the mean training objective on augmented views "
            "of these files for each epoch."
        )
    else:
        print(
            "loss below is the mean training objective on these files for each epoch."
        )
    if val_dataset is not None:
        print(
            "val_loss below is the mean BCEWithLogitsLoss on the validation "
            "files for each epoch. It is not an accuracy, Dice, IoU, or a "
            "benchmark result."
        )

    model.train()
    epoch_rows = []
    best_val_loss = None
    best_epoch = None
    best_destination = None
    epochs_without_improvement = 0
    last_epoch = 0
    stopped_early = False
    csv_fieldnames = (
        CSV_FIELDNAMES_WITH_VAL if val_loader is not None else CSV_FIELDNAMES
    )
    for epoch in range(1, args.epochs + 1):
        total = 0.0
        count = 0
        for batch in loader:
            images, masks = maybe_augment(
                batch["image"], batch["mask"], args.augment, aug_generator
            )
            images = imagenet_normalize(images.to(device))
            masks = masks.to(device)
            if masks.ndim != 4 or masks.shape[1] != n_class:
                raise SystemExit(
                    f"mask shape {tuple(masks.shape)} does not match n_class={n_class}"
                )
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            if logits.shape[-2:] != images.shape[-2:]:
                raise SystemExit(
                    f"model spatial size {tuple(logits.shape)} does not match "
                    f"input {tuple(images.shape)}"
                )
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * images.shape[0]
            count += images.shape[0]
        mean_loss = total / count
        if not math.isfinite(mean_loss):
            raise SystemExit(f"epoch {epoch} mean loss is not finite ({mean_loss}).")
        last_epoch = epoch
        loss_text = f"{mean_loss:.6f}"
        row = {
            "epoch": epoch,
            "epochs": args.epochs,
            "mean_loss": loss_text,
            "files": len(dataset),
            "size": size,
            "model": args.model,
            "pretrained_encoder": args.pretrained,
            "augment": args.augment,
        }
        if val_loader is None:
            print(f"epoch {epoch}/{args.epochs}  mean_loss {loss_text}")
        else:
            model.eval()
            with torch.no_grad():
                val_loss = mean_objective(
                    model, val_loader, criterion, device, n_class
                )
            model.train()
            if not math.isfinite(val_loss):
                raise SystemExit(
                    f"epoch {epoch} validation loss is not finite ({val_loss})."
                )
            val_text = f"{val_loss:.6f}"
            print(
                f"epoch {epoch}/{args.epochs}  mean_loss {loss_text}  "
                f"val_loss {val_text}"
            )
            row["val_loss"] = val_text
            previous_best = best_val_loss
            if is_strictly_lower_val_loss(val_loss, previous_best):
                best_val_loss = val_loss
                best_epoch = epoch
                if save_best is not None:
                    best_destination = save_checkpoint(
                        save_best,
                        model,
                        **checkpoint_kwargs(
                            args, n_class, size, epoch, optimizer
                        ),
                    )
            if early_stopping_patience is not None:
                (
                    best_val_loss,
                    epochs_without_improvement,
                    stopped_early,
                ) = update_early_stopping(
                    val_loss,
                    previous_best,
                    epochs_without_improvement,
                    early_stopping_patience,
                )
        epoch_rows.append(row)
        if save_every is not None and epoch % save_every == 0:
            periodic_destination = save_checkpoint(
                periodic_checkpoint_path(args.output, epoch),
                model,
                **checkpoint_kwargs(
                    args, n_class, size, epoch, optimizer
                ),
            )
            print(
                f"saved epoch {epoch} checkpoint to {periodic_destination}"
            )
        if stopped_early:
            break

    if stopped_early:
        print(
            f"early stopping after epoch {last_epoch} with patience "
            f"{early_stopping_patience}"
        )
    destination = save_checkpoint(
        args.output,
        model,
        **checkpoint_kwargs(args, n_class, size, last_epoch, optimizer),
    )
    print(f"wrote {destination}")
    if save_best is not None:
        print(
            f"saved best validation checkpoint from epoch {best_epoch} "
            f"to {best_destination}"
        )
    if args.save_optimizer:
        print("saved optimizer state")
    if args.csv is not None:
        write_train_csv(args.csv, epoch_rows, csv_fieldnames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
