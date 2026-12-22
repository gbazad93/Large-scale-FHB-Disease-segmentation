"""Optional CSV output from evaluate.py.

These tests run ``evaluate.main`` on the five sample pairs with an untrained
CPU checkpoint. They check that ``--csv`` writes the printed channel rows,
that omitting the flag writes no file and leaves stdout unchanged, and that
a write error is reported. They do not claim a benchmark Dice or IoU.
"""

import csv
from pathlib import Path

import pytest
import torch

import evaluate
from Model.model import ResNetUNet
from utils.runtime import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
MASKS = REPO_ROOT / "dataset" / "annotations"
SIZE = 32
N_CLASS = 3


def write_untrained_checkpoint(path, size=SIZE, n_class=N_CLASS):
    """Save a randomly initialized CPU checkpoint.

    Encoder weights stay random and are not an ImageNet download.
    """
    torch.manual_seed(0)
    model = ResNetUNet(n_class, pretrained=False)
    save_checkpoint(
        path,
        model,
        n_class=n_class,
        image_size=size,
        epochs_trained=0,
        encoder_weights=None,
    )


def evaluate_args(checkpoint, csv_path=None):
    argv = [
        "--checkpoint",
        str(checkpoint),
        "--images",
        str(IMAGES),
        "--masks",
        str(MASKS),
        "--size",
        str(SIZE),
        "--device",
        "cpu",
        "--batch-size",
        "1",
        "--num-workers",
        "0",
    ]
    if csv_path is not None:
        argv.extend(["--csv", str(csv_path)])
    return argv


def printed_channel_rows(printed):
    rows = []
    for line in printed.splitlines():
        if not line.startswith("channel "):
            continue
        parts = line.split()
        rows.append(
            {
                "channel": parts[1],
                "mask_pixels": parts[2].split("=", 1)[1],
                "predicted_pixels": parts[3].split("=", 1)[1],
                "dice": parts[4].split("=", 1)[1],
                "iou": parts[5].split("=", 1)[1],
            }
        )
    return rows


def printed_scope(printed):
    for line in printed.splitlines():
        if line.startswith("files:"):
            parts = line.split()
            return {
                "files": parts[1],
                "size": parts[3],
                "threshold": parts[5],
                "model": parts[7],
            }
    raise AssertionError("printed report has no files line")


def test_csv_flag_is_off_by_default():
    assert evaluate.parse_args(["--checkpoint", "unused.pt"]).csv is None


def test_cli_without_csv_writes_no_file_and_keeps_the_report(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    code = evaluate.main(evaluate_args(checkpoint))
    assert code == 0
    printed = capsys.readouterr().out
    assert "files:" in printed
    assert "pixel_agreement:" in printed
    assert printed.count("channel ") == N_CLASS
    assert list(tmp_path.glob("*.csv")) == []
    assert list(tmp_path.rglob("*.csv")) == []


def test_cli_csv_writes_header_and_one_row_per_channel(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    csv_path = tmp_path / "reports" / "evaluate.csv"

    plain = evaluate.main(evaluate_args(checkpoint))
    assert plain == 0
    printed = capsys.readouterr().out

    code = evaluate.main(evaluate_args(checkpoint, csv_path))
    assert code == 0
    again = capsys.readouterr().out
    assert again == printed

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(evaluate.CSV_FIELDNAMES)
    assert table[0] == [
        "channel",
        "files",
        "size",
        "threshold",
        "model",
        "mask_pixels",
        "predicted_pixels",
        "dice",
        "iou",
    ]
    assert len(table) == N_CLASS + 1
    assert [row[0] for row in table[1:]] == [str(channel) for channel in range(N_CLASS)]

    scope = printed_scope(printed)
    channel_rows = printed_channel_rows(printed)
    assert len(channel_rows) == N_CLASS
    for csv_row, printed_row in zip(table[1:], channel_rows):
        assert csv_row[0] == printed_row["channel"]
        assert csv_row[1] == scope["files"]
        assert csv_row[2] == scope["size"]
        assert csv_row[3] == scope["threshold"]
        assert csv_row[4] == scope["model"]
        assert csv_row[5] == printed_row["mask_pixels"]
        assert csv_row[6] == printed_row["predicted_pixels"]
        assert csv_row[7] == printed_row["dice"]
        assert csv_row[8] == printed_row["iou"]
        assert (
            f"channel {csv_row[0]}  "
            f"mask_pixels={csv_row[5]}  "
            f"predicted_pixels={csv_row[6]}  "
            f"dice={csv_row[7]}  iou={csv_row[8]}"
        ) in printed


def test_cli_csv_write_error_keeps_the_printed_numbers(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("blocked")
    csv_path = blocked / "evaluate.csv"

    with pytest.raises(SystemExit, match="failed to write") as exc:
        evaluate.main(evaluate_args(checkpoint, csv_path))
    assert exc.value.code != 0
    printed = capsys.readouterr().out
    assert "files:" in printed
    assert printed.count("channel ") == N_CLASS
    assert not csv_path.exists()


def test_ratio_text_uses_four_decimals_or_na():
    assert evaluate.ratio_text(1, 3) == "0.3333"
    assert evaluate.ratio_text(0, 0) == "n/a"
    assert evaluate.ratio_text(1, 0) == "n/a"


def test_quickstart_and_roadmap_document_the_csv_flag():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    evaluate_section = quickstart.split("## 3. Evaluate", 1)[1].split("## 4. Predict", 1)[0]
    assert "--csv" in evaluate_section
    assert "predictions/evaluate.csv" in evaluate_section
    for column in evaluate.CSV_FIELDNAMES:
        assert column in evaluate_section
    assert "four decimal" in evaluate_section
    assert "n/a" in evaluate_section
    assert "does not add a metric the command does not already print" in evaluate_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M16. Optional CSV output from evaluate.py" in roadmap
    assert (
        "[#31](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/31)"
        in roadmap
    )
    assert "M16" in roadmap.split("\n", 3)[2]
