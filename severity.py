"""Share of pixels on one channel of a mask written by predict.py.

``--masks`` accepts a directory of mask PNGs, or one mask PNG. A directory
keeps the current listing: mask PNGs, sorted by name. One file is scored
on its own, and the printed report still includes the batch row.

Severity is the number of pixels whose selected channel is greater than 0,
divided by the number of pixels in that mask. ``predict.py`` writes each
channel as 255 where the sigmoid is at least its threshold, and 0 otherwise.
Read as RGB, channel 0 is red, channel 1 is green, and channel 2 is blue.
That is the same order as the 0/1 mask from ``utils/dataset.py``.

The loader remaps annotation gray 21 to green and gray 25 to red. It does
not name either color as diseased, so this command takes
``--diseased-channel`` instead of choosing one. The batch figure is the
same share pooled over every mask file: diseased pixels divided by pixels,
not the mean of the per-image shares. For one file the batch share is that
file's own share.

The share uses the mask as written, at the size ``predict.py`` saved. It is
not a published disease-stage scale.

``--csv PATH`` also writes the per-mask rows and the batch row to a CSV
file. Omit the flag and the command only prints the report. The file does
not label a channel as diseased.

Run from the repository root:

    python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt
    python severity.py --masks predictions --diseased-channel 0
    python severity.py --masks predictions --diseased-channel 0 --csv predictions/severity.csv
    python severity.py --masks predictions/CP1_4626_pred.png --diseased-channel 0
"""

import argparse
import csv
import io
from pathlib import Path

import cv2
import numpy as np

from utils.runtime import REPO_ROOT, HelpFormatter, require_dir


def score_mask(rgb, diseased_channel):
    """Return the diseased-pixel share for one ``predict.py`` mask.

    ``rgb`` is a uint8 array of shape ``(height, width, channels)`` in RGB
    order (channel 0 red, 1 green, 2 blue). That is the array ``predict.py``
    builds before converting it to BGR for ``cv2.imwrite``. A pixel counts
    as diseased when ``rgb[:, :, diseased_channel]`` is greater than 0.
    ``predict.py`` stores that positive value as 255. Other channels do
    not count.

    ``utils/dataset.py`` remaps annotation color ``(25, 25, 25)`` to red
    and ``(21, 21, 21)`` to green, and it does not name either color as
    diseased. ``diseased_channel`` is an argument for that reason. Values
    other than 0 and 255 are rejected so those annotation grays are not
    treated as a prediction.

    The returned ``severity`` is ``diseased_pixels / total_pixels`` on this
    array. It is not a published disease-stage scale.
    """
    if isinstance(diseased_channel, bool) or not isinstance(diseased_channel, (int, np.integer)):
        raise ValueError("diseased_channel must be an integer")
    diseased_channel = int(diseased_channel)
    if rgb.ndim != 3 or rgb.shape[2] < 1:
        raise ValueError(
            f"expected a HxWxC mask, got shape {getattr(rgb, 'shape', None)}"
        )
    channels = int(rgb.shape[2])
    if diseased_channel < 0 or diseased_channel >= channels:
        raise ValueError(
            f"diseased channel {diseased_channel} is outside 0..{channels - 1}"
        )
    if rgb.dtype != np.uint8 or not np.isin(rgb, (0, 255)).all():
        raise ValueError(
            "mask values must be 0 or 255, as written by predict.py. "
            "Raw annotation grays such as 21 and 25 are not scored."
        )
    selected = rgb[:, :, diseased_channel]
    diseased_pixels = int(np.count_nonzero(selected > 0))
    total_pixels = int(rgb.shape[0] * rgb.shape[1])
    if total_pixels <= 0:
        raise ValueError("mask has no pixels")
    return {
        "diseased_channel": diseased_channel,
        "diseased_pixels": diseased_pixels,
        "total_pixels": total_pixels,
        "severity": diseased_pixels / total_pixels,
    }


def batch_severity(rows):
    """Pool per-image counts into one share.

    The share is the sum of diseased pixels divided by the sum of pixels.
    It is not the unweighted mean of the per-image shares, and it is not a
    published disease-stage scale.
    """
    if not rows:
        raise ValueError("no masks to summarize")
    diseased = sum(int(row["diseased_pixels"]) for row in rows)
    total = sum(int(row["total_pixels"]) for row in rows)
    if total <= 0:
        raise ValueError("masks have no pixels")
    return {
        "files": len(rows),
        "diseased_pixels": diseased,
        "total_pixels": total,
        "severity": diseased / total,
    }


def read_predicted_mask(path):
    """Read a ``predict.py`` PNG as RGB uint8.

    ``predict.py`` builds an RGB array and passes it through
    ``cv2.COLOR_RGB2BGR`` before ``cv2.imwrite``. ``cv2.imread`` returns
    BGR, so this converts back. Channel 0 is then the channel that
    ``predict.py`` wrote as red.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"failed to read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def list_mask_pngs(directory):
    paths = []
    for name in sorted(Path(directory).iterdir()):
        if name.name.startswith(".") or not name.is_file():
            continue
        if name.suffix.lower() == ".png":
            paths.append(name)
    return paths


def resolve_mask_paths(masks):
    """Return the mask paths ``--masks`` names.

    A directory keeps the current listing from ``list_mask_pngs``: mask
    PNGs, sorted by name, and an error when that listing is empty. One
    existing file whose suffix is ``.png`` (case-insensitive) is returned
    as a one-item list. An existing file with any other suffix stops with
    an error that names the path. A missing path stops with an error that
    names the path.
    """
    path = Path(masks)
    if path.is_file():
        if path.suffix.lower() != ".png":
            raise SystemExit(f"Unsupported mask suffix: {path}")
        return [path]
    directory = require_dir(masks, "Mask")
    paths = list_mask_pngs(directory)
    if not paths:
        raise SystemExit(f"No mask PNGs found in {directory}")
    return paths


def score_paths(paths, diseased_channel):
    """Score every mask PNG in ``paths``.

    Each file is read with :func:`read_predicted_mask` and scored with
    :func:`score_mask`. The batch row comes from :func:`batch_severity`.
    For one file the batch share is that file's own share.
    """
    if not paths:
        raise SystemExit("No mask PNGs to score")
    rows = []
    for path in paths:
        rgb = read_predicted_mask(path)
        try:
            scored = score_mask(rgb, diseased_channel)
        except ValueError as exc:
            raise SystemExit(f"{path}: {exc}") from exc
        rows.append({"name": path.name, **scored})
    return rows, batch_severity(rows)


def score_directory(directory, diseased_channel):
    """Score every mask PNG in ``directory``.

    Each file is read with :func:`read_predicted_mask` and scored with
    :func:`score_mask`. The batch row comes from :func:`batch_severity`.
    """
    paths = list_mask_pngs(directory)
    if not paths:
        raise SystemExit(f"No mask PNGs found in {directory}")
    return score_paths(paths, diseased_channel)


def format_severity(value):
    return f"{value:.4f}"


CSV_FIELDNAMES = (
    "name",
    "diseased_channel",
    "diseased_pixels",
    "total_pixels",
    "severity",
)


def _csv_record(name, diseased_channel, diseased_pixels, total_pixels, severity):
    return {
        "name": name,
        "diseased_channel": diseased_channel,
        "diseased_pixels": diseased_pixels,
        "total_pixels": total_pixels,
        "severity": format_severity(severity),
    }


def _write_csv_records(handle, records):
    """Write ``records`` with :data:`CSV_FIELDNAMES` and :func:`_csv_record` values."""
    writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
    writer.writeheader()
    writer.writerows(records)


def severity_csv_bytes(name, scored):
    """CSV bytes for one scored mask, using the ``--csv`` columns.

    ``name`` is the image file name, stored in the ``name`` column.
    ``scored`` is the dict from :func:`score_mask`. ``severity`` uses
    :func:`format_severity`. The file has one data row and no batch row.
    This does not label a channel as diseased and does not score the mask
    again. The share is not a published disease-stage scale.
    """
    record = _csv_record(
        name,
        scored["diseased_channel"],
        scored["diseased_pixels"],
        scored["total_pixels"],
        scored["severity"],
    )
    buffer = io.StringIO(newline="")
    _write_csv_records(buffer, [record])
    return buffer.getvalue().encode("utf-8")


def write_severity_csv(path, rows, batch):
    """Write scored mask rows and the ``batch_severity`` row to ``path``.

    Columns are ``name``, ``diseased_channel``, ``diseased_pixels``,
    ``total_pixels``, and ``severity``, in that order. One row per mask, in
    the same order as the printed report, then a row named ``batch``.
    ``severity`` uses :func:`format_severity`. The batch share is the pooled
    share already stored on ``batch``. The parent directory is created when
    it is missing. This does not label a channel as diseased and does not
    score the masks again.
    """
    destination = Path(path)
    records = [
        _csv_record(
            row["name"],
            row["diseased_channel"],
            row["diseased_pixels"],
            row["total_pixels"],
            row["severity"],
        )
        for row in rows
    ]
    records.append(
        _csv_record(
            "batch",
            rows[0]["diseased_channel"],
            batch["diseased_pixels"],
            batch["total_pixels"],
            batch["severity"],
        )
    )
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", newline="", encoding="utf-8") as handle:
            _write_csv_records(handle, records)
    except OSError as exc:
        raise SystemExit(f"failed to write {destination}: {exc}") from exc
    return destination


def render_report(rows, batch, diseased_channel):
    """Plain-text summary for one run.

    The scope line states which channel counted as diseased and that the
    figure is a pixel share, not a published disease-stage scale.
    """
    lines = [
        (
            f"Scope: severity is the share of pixels with channel {diseased_channel} "
            "greater than 0 (predict.py writes 255 or 0; "
            "channel 0 red, 1 green, 2 blue). "
            "Not a published disease-stage scale."
        ),
        (
            "Batch severity is diseased pixels divided by pixels across the files, "
            "not the mean of the per-image shares."
        ),
        f"diseased_channel: {diseased_channel}",
        f"files: {batch['files']}",
    ]
    for row in rows:
        lines.append(
            f"{row['name']}  "
            f"diseased_pixels={row['diseased_pixels']}  "
            f"total_pixels={row['total_pixels']}  "
            f"severity={format_severity(row['severity'])}"
        )
    lines.append(
        f"batch  "
        f"diseased_pixels={batch['diseased_pixels']}  "
        f"total_pixels={batch['total_pixels']}  "
        f"severity={format_severity(batch['severity'])}"
    )
    return "\n".join(lines)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=HelpFormatter,
    )
    parser.add_argument(
        "--masks",
        default=str(REPO_ROOT / "predictions"),
        help=(
            "Directory of mask PNGs written by predict.py, or one mask PNG. "
            "A directory lists those files, sorted by name. One file is "
            "scored on its own. The suffix .png is case-insensitive."
        ),
    )
    parser.add_argument(
        "--diseased-channel",
        type=int,
        required=True,
        default=argparse.SUPPRESS,
        help=(
            "RGB channel that counts as diseased: 0 red, 1 green, 2 blue. "
            "A pixel counts when that channel is greater than 0. "
            "Required because the shipped annotations do not name a diseased color."
        ),
    )
    parser.add_argument(
        "--csv",
        default=None,
        metavar="PATH",
        help=(
            "Also write the per-mask rows and the batch row to this CSV file. "
            "Columns are name, diseased_channel, diseased_pixels, total_pixels, "
            "and severity. One row per mask PNG, in printed order, then a row "
            "named batch. severity uses four decimal places. The batch share is "
            "diseased pixels divided by pixels across the files. The parent "
            "directory is created if it is missing. Omit this flag to print "
            "the report only. This does not label a channel as diseased."
        ),
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.diseased_channel < 0:
        raise SystemExit("--diseased-channel must be >= 0")
    paths = resolve_mask_paths(args.masks)
    rows, batch = score_paths(paths, args.diseased_channel)
    print(render_report(rows, batch, args.diseased_channel))
    if args.csv is not None:
        write_severity_csv(args.csv, rows, batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
