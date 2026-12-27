"""Optional checkpoint from the lowest validation loss.

These tests run ``train.main`` for a short CPU run with ``--no-pretrained``.
They check that the default path still trains and writes only ``--output``,
that both validation directories plus ``--save-best`` write the
best-validation file and still write ``--output``, that ``--save-best``
without both validation directories fails, and that the same path for
``--save-best`` and ``--output`` fails.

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
CHECKPOINT_KEYS = {
    "version",
    "arch",
    "model_state_dict",
    "n_class",
    "image_size",
    "epochs_trained",
    "encoder_weights",
    "backbone",
    "mask_suffix",
}


def train_args(
    output,
    csv_path=None,
    epochs=EPOCHS,
    val_images=None,
    val_masks=None,
    save_best=None,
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


def saved_best_epoch(printed):
    for line in printed.splitlines():
        if line.startswith("saved best validation checkpoint from epoch "):
            return int(line.split()[6])
    raise AssertionError("best-validation line is missing")


def test_save_best_flag_defaults_to_unset():
    assert train.parse_args([]).save_best is None


def test_later_tie_keeps_the_earlier_epoch():
    assert train.is_strictly_lower_val_loss(1.0, None)
    assert train.is_strictly_lower_val_loss(0.5, 1.0)
    assert not train.is_strictly_lower_val_loss(1.0, 1.0)
    assert not train.is_strictly_lower_val_loss(1.5, 1.0)


def test_default_path_trains_and_writes_only_output(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint))
    assert code == 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert "validation files:" not in printed
    assert "val_loss" not in printed
    assert "saved best validation checkpoint" not in printed
    assert printed.count("mean_loss ") == EPOCHS
    assert f"wrote {checkpoint}" in printed
    assert checkpoint.is_file()
    written = sorted(path.name for path in tmp_path.rglob("*") if path.is_file())
    assert written == ["run.pt"]


def test_default_path_keeps_current_csv_columns(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    code = train.main(train_args(checkpoint, csv_path))
    assert code == 0
    printed = capsys.readouterr().out
    assert "saved best validation checkpoint" not in printed
    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(train.CSV_FIELDNAMES)
    assert "val_loss" not in table[0]


def test_save_best_writes_best_validation_file_and_output(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "best" / "run-best.pt"
    csv_path = tmp_path / "reports" / "train.csv"
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            csv_path,
            val_images=IMAGES,
            val_masks=MASKS,
            save_best=best_path,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    assert best_path.is_file()
    assert f"wrote {checkpoint}" in printed

    epoch_rows = printed_epoch_rows(printed)
    assert len(epoch_rows) == EPOCHS
    best_epoch = saved_best_epoch(printed)
    assert best_epoch in {row["epoch"] for row in epoch_rows}
    named_loss = next(
        row["val_loss"] for row in epoch_rows if row["epoch"] == best_epoch
    )
    for row in epoch_rows:
        assert float(named_loss) <= float(row["val_loss"])
    assert (
        f"saved best validation checkpoint from epoch {best_epoch} to {best_path}"
        in printed
    )
    assert printed.strip().splitlines()[-1].startswith(
        "saved best validation checkpoint from epoch "
    )

    output_ckpt = load_checkpoint(checkpoint, torch.device("cpu"))
    best_ckpt = load_checkpoint(best_path, torch.device("cpu"))
    assert set(output_ckpt) == CHECKPOINT_KEYS
    assert set(best_ckpt) == CHECKPOINT_KEYS
    assert output_ckpt["arch"] == best_ckpt["arch"] == "ResNetUNet"
    assert int(output_ckpt["n_class"]) == int(best_ckpt["n_class"]) == 3
    assert int(output_ckpt["image_size"]) == int(best_ckpt["image_size"]) == SIZE
    assert output_ckpt["backbone"] == best_ckpt["backbone"]
    assert output_ckpt["mask_suffix"] == best_ckpt["mask_suffix"]
    assert int(output_ckpt["epochs_trained"]) == EPOCHS
    assert int(best_ckpt["epochs_trained"]) == best_epoch
    if best_epoch == EPOCHS:
        for key, tensor in output_ckpt["model_state_dict"].items():
            assert torch.equal(tensor, best_ckpt["model_state_dict"][key])
    else:
        assert any(
            not torch.equal(tensor, best_ckpt["model_state_dict"][key])
            for key, tensor in output_ckpt["model_state_dict"].items()
        )

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(train.CSV_FIELDNAMES_WITH_VAL)


def test_save_best_without_validation_directories_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "best.pt"
    with pytest.raises(
        SystemExit, match="--save-best requires both validation directories"
    ) as exc:
        train.main(train_args(checkpoint, save_best=best_path))
    assert exc.value.code != 0
    assert not checkpoint.exists()
    assert not best_path.exists()


def test_save_best_with_only_val_images_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "best.pt"
    with pytest.raises(
        SystemExit, match="--save-best requires both validation directories"
    ) as exc:
        train.main(
            train_args(checkpoint, val_images=IMAGES, save_best=best_path)
        )
    assert exc.value.code != 0
    assert not checkpoint.exists()
    assert not best_path.exists()


def test_save_best_with_only_val_masks_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "best.pt"
    with pytest.raises(
        SystemExit, match="--save-best requires both validation directories"
    ) as exc:
        train.main(
            train_args(checkpoint, val_masks=MASKS, save_best=best_path)
        )
    assert exc.value.code != 0
    assert not checkpoint.exists()
    assert not best_path.exists()


def test_same_path_for_save_best_and_output_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--save-best") as exc:
        train.main(
            train_args(
                checkpoint,
                val_images=IMAGES,
                val_masks=MASKS,
                save_best=checkpoint,
            )
        )
    message = str(exc.value)
    assert "--save-best" in message
    assert "--output" in message
    assert exc.value.code != 0
    assert not checkpoint.exists()


def test_resolved_same_path_for_save_best_and_output_fails(tmp_path):
    checkpoint = tmp_path / "nested" / "run.pt"
    equivalent = tmp_path / "nested" / "." / "run.pt"
    with pytest.raises(SystemExit, match="--output") as exc:
        train.main(
            train_args(
                checkpoint,
                val_images=IMAGES,
                val_masks=MASKS,
                save_best=equivalent,
            )
        )
    message = str(exc.value)
    assert "--save-best" in message
    assert "--output" in message
    assert not checkpoint.exists()


def test_quickstart_and_roadmap_document_save_best():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--save-best" in train_section
    assert "--val-images" in train_section
    assert "--val-masks" in train_section
    assert "strictly lower" in train_section
    assert "requires both validation directories" in train_section
    assert "not a held-out result" in train_section
    assert "BCEWithLogitsLoss" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M23. Optional checkpoint from the lowest validation loss" in roadmap
    assert (
        "[#45](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/45)"
        in roadmap
    )
    assert "M23" in roadmap.split("\n", 3)[2]
