"""Optional early stopping on validation loss.

These tests run ``train.main`` for a short CPU run with ``--no-pretrained``.
They check that the default path still trains for the requested epochs,
that ``--early-stopping-patience`` without both validation directories
fails, that a patience below 1 fails, and that with both validation
directories training writes ``--output`` and either finishes the requested
epochs or stops early. An early stop prints the stop line.

The patience counter is also checked directly, including a tie not counting
as an improvement, so the stop condition does not depend on a particular
loss curve.

The shipped sample folders are reused as validation directories only to
show that the code path runs. Reusing the training files is not a held-out
result. These tests do not quote a numeric loss, and they do not claim an
accuracy, Dice, IoU, or a benchmark result.
"""

import csv
from pathlib import Path

import pytest
import torch

import train
from utils.runtime import load_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
MASKS = REPO_ROOT / "dataset" / "annotations"
SIZE = 64
EPOCHS = 2
STOP_LINE_PREFIX = "early stopping after epoch "


def train_args(
    output,
    csv_path=None,
    epochs=EPOCHS,
    val_images=None,
    val_masks=None,
    save_best=None,
    patience=None,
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
    if save_best is not None:
        argv.extend(["--save-best", str(save_best)])
    if patience is not None:
        argv.extend(["--early-stopping-patience", str(patience)])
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
            "epoch": int(epoch),
            "epochs": int(epochs),
            "mean_loss": parts[3],
        }
        if "val_loss" in parts:
            row["val_loss"] = parts[parts.index("val_loss") + 1]
        rows.append(row)
    return rows


def early_stop_line(printed):
    for line in printed.splitlines():
        if line.startswith(STOP_LINE_PREFIX):
            return line
    return None


def test_early_stopping_patience_defaults_to_unset():
    assert train.parse_args([]).early_stopping_patience is None


def test_patience_counter_uses_strict_comparison_and_tie_is_not_improvement():
    best, wait, stop = train.update_early_stopping(1.0, None, 0, 2)
    assert best == 1.0
    assert wait == 0
    assert not stop

    best, wait, stop = train.update_early_stopping(0.5, 1.0, 0, 2)
    assert best == 0.5
    assert wait == 0
    assert not stop

    best, wait, stop = train.update_early_stopping(0.5, 0.5, 0, 2)
    assert best == 0.5
    assert wait == 1
    assert not stop

    best, wait, stop = train.update_early_stopping(0.5, 0.5, 1, 2)
    assert best == 0.5
    assert wait == 2
    assert stop

    best, wait, stop = train.update_early_stopping(0.75, 0.5, 0, 1)
    assert best == 0.5
    assert wait == 1
    assert stop

    best, wait, stop = train.update_early_stopping(0.25, 0.5, 1, 2)
    assert best == 0.25
    assert wait == 0
    assert not stop


def test_default_path_trains_for_the_requested_epochs(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    code = train.main(train_args(checkpoint, csv_path))
    assert code == 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert "validation files:" not in printed
    assert "val_loss" not in printed
    assert early_stop_line(printed) is None
    assert printed.count("mean_loss ") == EPOCHS
    epoch_rows = printed_epoch_rows(printed)
    assert len(epoch_rows) == EPOCHS
    assert [row["epoch"] for row in epoch_rows] == list(range(1, EPOCHS + 1))
    assert checkpoint.is_file()
    assert f"wrote {checkpoint}" in printed

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(train.CSV_FIELDNAMES)
    assert len(table) == EPOCHS + 1


def test_patience_without_validation_directories_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(
        SystemExit,
        match="--early-stopping-patience requires both validation directories",
    ) as exc:
        train.main(train_args(checkpoint, patience=1))
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_patience_with_only_val_images_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(
        SystemExit,
        match="--early-stopping-patience requires both validation directories",
    ) as exc:
        train.main(train_args(checkpoint, val_images=IMAGES, patience=1))
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_patience_with_only_val_masks_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(
        SystemExit,
        match="--early-stopping-patience requires both validation directories",
    ) as exc:
        train.main(train_args(checkpoint, val_masks=MASKS, patience=1))
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_patience_below_1_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--early-stopping-patience") as exc:
        train.main(
            train_args(
                checkpoint,
                val_images=IMAGES,
                val_masks=MASKS,
                patience=0,
            )
        )
    assert "--early-stopping-patience" in str(exc.value)
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_non_integer_patience_fails(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    argv = train_args(
        checkpoint,
        val_images=IMAGES,
        val_masks=MASKS,
    )
    argv.extend(["--early-stopping-patience", "1.5"])
    with pytest.raises(SystemExit) as exc:
        train.main(argv)
    captured = capsys.readouterr()
    assert "--early-stopping-patience" in captured.err
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_patience_that_cannot_be_reached_finishes_the_requested_epochs(
    tmp_path, capsys
):
    checkpoint = tmp_path / "run.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    # After the first epoch the wait count is 0. Two epochs can raise that
    # count to at most 1, so patience 2 cannot stop this run.
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            csv_path,
            epochs=EPOCHS,
            val_images=IMAGES,
            val_masks=MASKS,
            patience=EPOCHS,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    assert f"wrote {checkpoint}" in printed
    assert early_stop_line(printed) is None
    epoch_rows = printed_epoch_rows(printed)
    assert len(epoch_rows) == EPOCHS
    assert sum(
        1
        for line in printed.splitlines()
        if line.startswith("epoch ") and "val_loss " in line
    ) == EPOCHS

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(train.CSV_FIELDNAMES_WITH_VAL)
    assert len(table) == EPOCHS + 1

    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert int(payload["epochs_trained"]) == EPOCHS


def test_validation_run_writes_output_and_may_stop_early(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    requested = 3
    patience = 1
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            csv_path,
            epochs=requested,
            val_images=IMAGES,
            val_masks=MASKS,
            patience=patience,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    assert f"wrote {checkpoint}" in printed

    epoch_rows = printed_epoch_rows(printed)
    ran = len(epoch_rows)
    assert 1 <= ran <= requested
    assert [row["epoch"] for row in epoch_rows] == list(range(1, ran + 1))
    stop_line = early_stop_line(printed)
    if ran < requested:
        assert stop_line is not None
        assert f"early stopping after epoch {ran} with patience {patience}" in printed
        assert str(ran) in stop_line
        assert str(patience) in stop_line
    else:
        assert stop_line is None

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(train.CSV_FIELDNAMES_WITH_VAL)
    assert len(table) == ran + 1

    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert int(payload["epochs_trained"]) == ran


def test_save_best_still_names_the_lowest_validation_epoch(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "best.pt"
    requested = 3
    patience = 1
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            epochs=requested,
            val_images=IMAGES,
            val_masks=MASKS,
            save_best=best_path,
            patience=patience,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    assert best_path.is_file()
    epoch_rows = printed_epoch_rows(printed)
    ran = len(epoch_rows)
    assert 1 <= ran <= requested
    best_line = None
    for line in printed.splitlines():
        if line.startswith("saved best validation checkpoint from epoch "):
            best_line = line
    assert best_line is not None
    best_epoch = int(best_line.split()[6])
    assert best_epoch in {row["epoch"] for row in epoch_rows}
    named_loss = next(
        row["val_loss"] for row in epoch_rows if row["epoch"] == best_epoch
    )
    for row in epoch_rows:
        assert float(named_loss) <= float(row["val_loss"])
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert int(payload["epochs_trained"]) == ran
    best_payload = load_checkpoint(best_path, torch.device("cpu"))
    assert int(best_payload["epochs_trained"]) == best_epoch


def test_quickstart_and_roadmap_document_early_stopping():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--early-stopping-patience" in train_section
    assert "--val-images" in train_section
    assert "--val-masks" in train_section
    assert "requires both validation directories" in train_section
    assert "strictly lower" in train_section
    assert "not a held-out result" in train_section
    assert "BCEWithLogitsLoss" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M24. Optional early stopping on validation loss" in roadmap
    assert (
        "[#47](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/47)"
        in roadmap
    )
    assert "M24" in roadmap.split("\n", 3)[2]
