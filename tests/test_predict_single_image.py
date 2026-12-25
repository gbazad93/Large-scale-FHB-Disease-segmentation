"""Single-file ``--images`` input for predict.py.

These tests run ``predict.main`` on one sample image, and on the sample
directory, with an untrained CPU checkpoint. They check that one file writes
that image's mask, that directory input still predicts the sample directory,
that ``--overlay-dir`` and ``--csv`` work for the single file, that an
unsupported suffix is rejected, and that a missing path is rejected. They
do not score accuracy, Dice, or IoU, and they do not label a channel as
diseased.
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
SAMPLE = IMAGES / "CP1_4626.JPG"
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


def predict_args(checkpoint, images, output_dir, csv_path=None, overlay_dir=None):
    argv = [
        "--checkpoint",
        str(checkpoint),
        "--images",
        str(images),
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


def test_single_sample_image_writes_its_mask(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    code = predict.main(predict_args(checkpoint, SAMPLE, output_dir))
    assert code == 0
    mask_path = output_dir / f"{SAMPLE.stem}_pred.png"
    assert mask_path.is_file()
    assert sorted(path.name for path in output_dir.iterdir()) == [mask_path.name]
    assert list(tmp_path.rglob("*_overlay.png")) == []
    assert list(tmp_path.rglob("*.csv")) == []


def test_directory_input_still_predicts_the_sample_directory(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    code = predict.main(predict_args(checkpoint, IMAGES, output_dir))
    assert code == 0
    paths = predict.list_images(IMAGES)
    assert len(paths) == 5
    assert sorted(path.name for path in output_dir.iterdir()) == [
        f"{path.stem}_pred.png" for path in paths
    ]


def test_overlay_and_csv_work_for_the_single_file(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    overlay_dir = tmp_path / "overlays"
    csv_path = tmp_path / "reports" / "predict.csv"
    code = predict.main(
        predict_args(
            checkpoint,
            SAMPLE,
            output_dir,
            csv_path=csv_path,
            overlay_dir=overlay_dir,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    mask_path = output_dir / f"{SAMPLE.stem}_pred.png"
    overlay_path = overlay_dir / f"{SAMPLE.stem}_overlay.png"
    assert mask_path.is_file()
    assert overlay_path.is_file()
    assert sorted(path.name for path in output_dir.iterdir()) == [mask_path.name]
    assert sorted(path.name for path in overlay_dir.iterdir()) == [overlay_path.name]
    assert f"wrote {mask_path}" in printed
    assert f"wrote {overlay_path}" in printed
    assert "images: 1" in printed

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
    assert len(table) == 2
    row = table[1]
    assert row[0] == SAMPLE.name
    assert row[1] == str(mask_path)
    assert row[2] == str(overlay_path)
    assert row[3] == str(SIZE)
    assert row[4] == str(THRESHOLD)
    assert f"model: {row[5]}" in printed


def test_unsupported_suffix_is_rejected(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    unsupported = tmp_path / "field_note.txt"
    unsupported.write_text("not an image")
    output_dir = tmp_path / "predictions"
    with pytest.raises(SystemExit, match=str(unsupported)) as exc:
        predict.main(predict_args(checkpoint, unsupported, output_dir))
    assert exc.value.code != 0
    assert not output_dir.exists() or list(output_dir.iterdir()) == []


def test_missing_path_is_rejected(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    missing = tmp_path / "missing_field.JPG"
    output_dir = tmp_path / "predictions"
    with pytest.raises(SystemExit, match=str(missing)) as exc:
        predict.main(predict_args(checkpoint, missing, output_dir))
    assert exc.value.code != 0
    assert not output_dir.exists() or list(output_dir.iterdir()) == []


def test_quickstart_and_roadmap_document_the_single_file_form():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    predict_section = quickstart.split("## 4. Predict", 1)[1].split(
        "## 5. Score severity", 1
    )[0]
    assert "--images dataset/images/CP1_4626.JPG" in predict_section
    assert "one image file" in predict_section
    assert "CP1_4626_pred.png" in predict_section
    assert ".jpg" in predict_section
    assert ".tiff" in predict_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M19. Let predict.py --images accept one image file" in roadmap
    assert (
        "[#37](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/37)"
        in roadmap
    )
    assert "M19" in roadmap.split("\n", 3)[2]
