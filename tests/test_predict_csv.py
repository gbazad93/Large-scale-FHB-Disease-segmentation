"""Optional CSV output from predict.py.

These tests run ``predict.main`` on the five sample images with an untrained
CPU checkpoint. They check that ``--csv`` writes the printed mask paths,
that ``overlay`` is filled only when ``--overlay-dir`` is passed, that
omitting the flag writes no CSV and leaves stdout and the mask outputs
unchanged, and that a write error is reported. They do not score accuracy,
Dice, or IoU, and they do not label a channel as diseased.
"""

import csv
from pathlib import Path

import pytest
import torch

import predict
from Model.model import ResNetUNet
from utils.runtime import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
SIZE = 64
THRESHOLD = 0.5


def write_untrained_checkpoint(path, size=SIZE, n_class=3):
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


def predict_args(checkpoint, output_dir, csv_path=None, overlay_dir=None):
    argv = [
        "--checkpoint",
        str(checkpoint),
        "--images",
        str(IMAGES),
        "--output-dir",
        str(output_dir),
        "--size",
        str(SIZE),
        "--device",
        "cpu",
        "--threshold",
        str(THRESHOLD),
    ]
    if overlay_dir is not None:
        argv.extend(["--overlay-dir", str(overlay_dir)])
    if csv_path is not None:
        argv.extend(["--csv", str(csv_path)])
    return argv


def printed_wrote_paths(printed):
    return [
        line[len("wrote ") :]
        for line in printed.splitlines()
        if line.startswith("wrote ")
    ]


def printed_scope(printed):
    for line in printed.splitlines():
        if line.startswith("images:"):
            parts = line.split()
            return {
                "images": parts[1],
                "size": parts[3],
                "model": parts[7],
            }
    raise AssertionError("printed report has no images line")


def mask_bytes(output_dir):
    return {
        path.name: path.read_bytes()
        for path in sorted(output_dir.glob("*_pred.png"))
    }


def test_csv_flag_is_off_by_default():
    assert predict.parse_args(["--checkpoint", "unused.pt"]).csv is None


def test_cli_without_csv_writes_no_file_and_keeps_stdout_and_masks(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    code = predict.main(predict_args(checkpoint, output_dir))
    assert code == 0
    printed = capsys.readouterr().out
    paths = predict.list_images(IMAGES)
    assert paths
    assert printed.startswith("images:")
    assert printed_wrote_paths(printed) == [
        str(output_dir / f"{path.stem}_pred.png") for path in paths
    ]
    assert sorted(path.name for path in output_dir.iterdir()) == [
        f"{path.stem}_pred.png" for path in paths
    ]
    assert list(tmp_path.glob("*.csv")) == []
    assert list(tmp_path.rglob("*.csv")) == []


def test_cli_csv_writes_header_and_one_row_per_sample_image(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    csv_path = tmp_path / "reports" / "predict.csv"

    plain = predict.main(predict_args(checkpoint, output_dir))
    assert plain == 0
    printed = capsys.readouterr().out
    plain_masks = mask_bytes(output_dir)

    code = predict.main(predict_args(checkpoint, output_dir, csv_path))
    assert code == 0
    again = capsys.readouterr().out
    wrote = printed_wrote_paths(again)
    expected_wrote = [
        str(output_dir / f"{path.stem}_pred.png")
        for path in predict.list_images(IMAGES)
    ]
    assert wrote == expected_wrote
    assert again == printed
    assert mask_bytes(output_dir) == plain_masks

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(predict.CSV_FIELDNAMES)
    assert table[0] == [
        "image",
        "mask",
        "overlay",
        "size",
        "threshold",
        "model",
    ]
    paths = predict.list_images(IMAGES)
    assert len(paths) == 5
    assert len(table) == len(paths) + 1
    assert [row[0] for row in table[1:]] == [path.name for path in paths]

    scope = printed_scope(again)
    for csv_row, path, mask_path in zip(table[1:], paths, wrote):
        assert csv_row[0] == path.name
        assert csv_row[1] == mask_path
        assert csv_row[1] in again
        assert f"wrote {csv_row[1]}" in again
        assert csv_row[2] == ""
        assert csv_row[3] == scope["size"]
        assert csv_row[4] == str(THRESHOLD)
        assert csv_row[5] == scope["model"]
        assert f"size: {csv_row[3]}" in again
        assert f"model: {csv_row[5]}" in again
        assert "threshold:" not in again


def test_cli_csv_overlay_is_filled_only_when_overlay_dir_is_passed(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    overlay_dir = tmp_path / "overlays"
    csv_path = tmp_path / "reports" / "predict.csv"

    code = predict.main(
        predict_args(checkpoint, output_dir, csv_path, overlay_dir)
    )
    assert code == 0
    printed = capsys.readouterr().out
    wrote = printed_wrote_paths(printed)
    paths = predict.list_images(IMAGES)
    assert len(wrote) == len(paths) * 2

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(predict.CSV_FIELDNAMES)
    assert len(table) == len(paths) + 1
    for index, path in enumerate(paths):
        csv_row = table[index + 1]
        mask_path = wrote[index * 2]
        overlay_path = wrote[index * 2 + 1]
        assert csv_row[0] == path.name
        assert csv_row[1] == mask_path
        assert csv_row[2] == overlay_path
        assert csv_row[2] == str(overlay_dir / f"{path.stem}_overlay.png")
        assert f"wrote {csv_row[1]}" in printed
        assert f"wrote {csv_row[2]}" in printed
        assert csv_row[2] != ""


def test_cli_csv_write_error_keeps_stdout_and_masks(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("blocked")
    csv_path = blocked / "predict.csv"

    with pytest.raises(SystemExit, match="failed to write") as exc:
        predict.main(predict_args(checkpoint, output_dir, csv_path))
    assert exc.value.code != 0
    printed = capsys.readouterr().out
    paths = predict.list_images(IMAGES)
    assert printed.startswith("images:")
    assert printed_wrote_paths(printed) == [
        str(output_dir / f"{path.stem}_pred.png") for path in paths
    ]
    assert sorted(path.name for path in output_dir.iterdir()) == [
        f"{path.stem}_pred.png" for path in paths
    ]
    assert not csv_path.exists()


def test_quickstart_and_roadmap_document_the_csv_flag():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    predict_section = quickstart.split("## 4. Predict", 1)[1].split(
        "## 5. Score severity", 1
    )[0]
    assert "--csv" in predict_section
    assert "predictions/predict.csv" in predict_section
    for column in predict.CSV_FIELDNAMES:
        assert column in predict_section
    assert "does not add a pixel count" in predict_section
    assert "does not label a channel as diseased" in predict_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M18. Optional CSV output from predict.py" in roadmap
    assert (
        "[#35](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/35)"
        in roadmap
    )
    assert "M18" in roadmap.split("\n", 3)[2]
