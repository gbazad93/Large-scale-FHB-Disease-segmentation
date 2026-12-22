"""Optional CSV output from train.py.

These tests run ``train.main`` for a few epochs on the five sample pairs
with a randomly initialized CPU encoder. They check that ``--csv`` writes
the printed per-epoch loss, that omitting the flag writes no CSV and leaves
stdout unchanged, and that a write error is reported. They do not claim a
validation score, an accuracy, or a benchmark result.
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


def train_args(output, csv_path=None, epochs=EPOCHS, augment=False):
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
    if augment:
        argv.append("--augment")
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
        rows.append(
            {
                "epoch": epoch,
                "epochs": epochs,
                "mean_loss": parts[3],
            }
        )
    return rows


def printed_scope(printed):
    files = None
    scope = None
    for line in printed.splitlines():
        if line.startswith("training files:"):
            files = line.split()[2]
        elif line.startswith("device:"):
            parts = line.split()
            scope = {
                "size": parts[3],
                "model": parts[9],
                "pretrained_encoder": parts[11],
            }
    if files is None or scope is None:
        raise AssertionError("printed training lines are missing")
    scope["files"] = files
    return scope


def test_csv_flag_is_off_by_default():
    assert train.parse_args([]).csv is None


def test_cli_without_csv_writes_no_file_and_keeps_the_report(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint))
    assert code == 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert "pretrained_encoder:" in printed
    assert printed.count("mean_loss ") == EPOCHS
    assert checkpoint.is_file()
    assert list(tmp_path.glob("*.csv")) == []
    assert list(tmp_path.rglob("*.csv")) == []


def test_cli_csv_writes_header_and_one_row_per_epoch(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    csv_path = tmp_path / "reports" / "train.csv"

    plain = train.main(train_args(checkpoint))
    assert plain == 0
    printed = capsys.readouterr().out

    code = train.main(train_args(checkpoint, csv_path))
    assert code == 0
    again = capsys.readouterr().out
    assert again == printed

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(train.CSV_FIELDNAMES)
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
    assert len(table) == EPOCHS + 1

    scope = printed_scope(printed)
    epoch_rows = printed_epoch_rows(printed)
    assert len(epoch_rows) == EPOCHS
    assert [row["epoch"] for row in epoch_rows] == [str(epoch) for epoch in range(1, EPOCHS + 1)]
    for csv_row, printed_row in zip(table[1:], epoch_rows):
        assert csv_row[0] == printed_row["epoch"]
        assert csv_row[1] == printed_row["epochs"]
        assert csv_row[2] == printed_row["mean_loss"]
        assert csv_row[2].count(".") == 1
        assert len(csv_row[2].split(".", 1)[1]) == 6
        assert csv_row[3] == scope["files"]
        assert csv_row[4] == scope["size"]
        assert csv_row[5] == scope["model"]
        assert csv_row[6] == scope["pretrained_encoder"]
        assert csv_row[7] == "False"
        assert (
            f"epoch {csv_row[0]}/{csv_row[1]}  mean_loss {csv_row[2]}"
        ) in printed
        assert f"training files: {csv_row[3]}" in printed
        assert f"size: {csv_row[4]}" in printed
        assert f"model: {csv_row[5]}" in printed
        assert f"pretrained_encoder: {csv_row[6]}" in printed
    assert "augment: flips" not in printed


def test_cli_csv_augment_column_is_true_only_when_the_flag_is_passed(tmp_path, capsys):
    checkpoint = tmp_path / "augmented.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    code = train.main(train_args(checkpoint, csv_path, epochs=1, augment=True))
    assert code == 0
    printed = capsys.readouterr().out
    assert "augment: flips" in printed

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert len(table) == 2
    assert table[1][0] == "1"
    assert table[1][7] == "True"
    assert table[1][2] == printed_epoch_rows(printed)[0]["mean_loss"]
    assert f"epoch 1/1  mean_loss {table[1][2]}" in printed


def test_cli_csv_write_error_keeps_the_printed_numbers(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("blocked")
    csv_path = blocked / "train.csv"

    with pytest.raises(SystemExit, match="failed to write") as exc:
        train.main(train_args(checkpoint, csv_path, epochs=1))
    assert exc.value.code != 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert printed.count("mean_loss ") == 1
    assert "wrote " in printed
    assert checkpoint.is_file()
    assert not csv_path.exists()


def test_quickstart_and_roadmap_document_the_csv_flag():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--csv" in train_section
    assert "checkpoints/train.csv" in train_section
    for column in train.CSV_FIELDNAMES:
        assert column in train_section
    assert "six decimal" in train_section
    assert "not a validation score" in train_section
    assert "does not add a metric the command does not already print" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M17. Optional CSV output from train.py" in roadmap
    assert (
        "[#33](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/33)"
        in roadmap
    )
    assert "M17" in roadmap.split("\n", 3)[2]
