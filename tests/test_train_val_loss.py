"""Optional validation loss during training.

These tests run ``train.main`` for a short CPU run with ``--no-pretrained``.
They check that the default path still trains and keeps the current CSV
columns, that both validation directories print ``val_loss`` and, with
``--csv``, write that column, that only one validation flag fails, and that
a missing validation path fails.

The shipped sample folders are reused as validation directories only to
show that the code path runs. Reusing the training files is not a held-out
result. These tests do not quote a numeric loss, and they do not claim an
accuracy, Dice, IoU, or a benchmark result.
"""

import csv
from pathlib import Path

import pytest

import train

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
MASKS = REPO_ROOT / "dataset" / "annotations"
SIZE = 64
EPOCHS = 2


def train_args(
    output,
    csv_path=None,
    epochs=EPOCHS,
    val_images=None,
    val_masks=None,
):
    argv = [
        "--images",
        str(IMAGES),
        "--masks",
        str(MASKS),
        "--epochs",
        str(epochs),
        "--size",
        str(SIZE),
        "--batch-size",
        "1",
        "--no-pretrained",
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--seed",
        "0",
        "--output",
        str(output),
    ]
    if val_images is not None:
        argv.extend(["--val-images", str(val_images)])
    if val_masks is not None:
        argv.extend(["--val-masks", str(val_masks)])
    if csv_path is not None:
        argv.extend(["--csv", str(csv_path)])
    return argv


def printed_epoch_rows(printed):
    rows = []
    for line in printed.splitlines():
        if not line.startswith("epoch "):
            continue
        parts = line.split()
        epoch, epochs = parts[1].split("/")
        row = {
            "epoch": epoch,
            "epochs": epochs,
            "mean_loss": parts[3],
        }
        if "val_loss" in parts:
            row["val_loss"] = parts[parts.index("val_loss") + 1]
        rows.append(row)
    return rows


def six_decimal_text(value):
    assert value.count(".") == 1
    assert len(value.split(".", 1)[1]) == 6


def test_validation_flags_default_to_unset():
    args = train.parse_args([])
    assert args.val_images is None
    assert args.val_masks is None


def test_default_path_trains_and_keeps_current_csv_columns(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    code = train.main(train_args(checkpoint, csv_path))
    assert code == 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert "validation files:" not in printed
    assert "val_loss" not in printed
    assert printed.count("mean_loss ") == EPOCHS
    assert checkpoint.is_file()

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == [
        "epoch",
        "epochs",
        "mean_loss",
        "files",
        "size",
        "model",
        "pretrained_encoder",
        "augment",
    ]
    assert table[0] == list(train.CSV_FIELDNAMES)
    assert "val_loss" not in table[0]
    assert len(table) == EPOCHS + 1
    epoch_rows = printed_epoch_rows(printed)
    assert len(epoch_rows) == EPOCHS
    for csv_row, printed_row in zip(table[1:], epoch_rows):
        assert csv_row[2] == printed_row["mean_loss"]
        six_decimal_text(csv_row[2])
        assert (
            f"epoch {csv_row[0]}/{csv_row[1]}  mean_loss {csv_row[2]}"
        ) in printed


def test_both_validation_directories_print_val_loss_and_write_csv_column(
    tmp_path, capsys
):
    checkpoint = tmp_path / "run.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            csv_path,
            val_images=IMAGES,
            val_masks=MASKS,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert "validation files:" in printed
    assert printed.count("mean_loss ") == EPOCHS
    assert sum(1 for line in printed.splitlines() if line.startswith("epoch ") and "val_loss " in line) == EPOCHS
    assert checkpoint.is_file()

    epoch_rows = printed_epoch_rows(printed)
    assert len(epoch_rows) == EPOCHS
    for printed_row in epoch_rows:
        six_decimal_text(printed_row["mean_loss"])
        six_decimal_text(printed_row["val_loss"])
        assert (
            f"epoch {printed_row['epoch']}/{printed_row['epochs']}  "
            f"mean_loss {printed_row['mean_loss']}  "
            f"val_loss {printed_row['val_loss']}"
        ) in printed

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == [
        "epoch",
        "epochs",
        "mean_loss",
        "val_loss",
        "files",
        "size",
        "model",
        "pretrained_encoder",
        "augment",
    ]
    assert table[0] == list(train.CSV_FIELDNAMES_WITH_VAL)
    assert len(table) == EPOCHS + 1
    for csv_row, printed_row in zip(table[1:], epoch_rows):
        assert csv_row[2] == printed_row["mean_loss"]
        assert csv_row[3] == printed_row["val_loss"]
        six_decimal_text(csv_row[2])
        six_decimal_text(csv_row[3])


def test_only_val_images_fails_and_names_the_missing_flag(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--val-masks") as exc:
        train.main(train_args(checkpoint, val_images=IMAGES))
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_only_val_masks_fails_and_names_the_missing_flag(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--val-images") as exc:
        train.main(train_args(checkpoint, val_masks=MASKS))
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_missing_validation_images_path_fails_and_names_the_path(tmp_path):
    checkpoint = tmp_path / "run.pt"
    missing = tmp_path / "missing-val-images"
    with pytest.raises(SystemExit, match=str(missing)) as exc:
        train.main(
            train_args(checkpoint, val_images=missing, val_masks=MASKS)
        )
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_missing_validation_masks_path_fails_and_names_the_path(tmp_path):
    checkpoint = tmp_path / "run.pt"
    missing = tmp_path / "missing-val-masks"
    with pytest.raises(SystemExit, match=str(missing)) as exc:
        train.main(
            train_args(checkpoint, val_images=IMAGES, val_masks=missing)
        )
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_quickstart_and_roadmap_document_the_validation_flags():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--val-images" in train_section
    assert "--val-masks" in train_section
    assert "val_loss" in train_section
    assert "six decimal" in train_section
    assert "BCEWithLogitsLoss" in train_section
    assert "not a held-out result" in train_section
    assert "does not split" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M22. Optional validation loss during training" in roadmap
    assert (
        "[#43](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/43)"
        in roadmap
    )
    assert "M22" in roadmap.split("\n", 3)[2]
