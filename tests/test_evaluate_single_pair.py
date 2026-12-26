"""Single-pair ``--images`` and ``--masks`` input for evaluate.py.

These tests run ``evaluate.main`` on one sample image and its paired mask,
and on the sample directories, with an untrained CPU checkpoint. They check
that one pair is compared, that directory input still evaluates the sample
directories, that ``--csv`` works for the single pair, that a single image
with a mask directory finds the paired mask, that a directory of images
with one mask file is rejected, that an unsupported suffix is rejected, and
that a missing path is rejected. They do not claim a benchmark Dice or IoU,
and they do not label a channel as diseased.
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
SAMPLE_IMAGE = IMAGES / "CP1_4626.JPG"
SAMPLE_MASK = MASKS / "CP1_4626_mask.png"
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


def evaluate_args(checkpoint, images, masks, csv_path=None):
    argv = [
        "--checkpoint",
        str(checkpoint),
        "--images",
        str(images),
        "--masks",
        str(masks),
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


def test_single_sample_pair_is_compared(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    code = evaluate.main(evaluate_args(checkpoint, SAMPLE_IMAGE, SAMPLE_MASK))
    assert code == 0
    printed = capsys.readouterr().out
    assert "files: 1" in printed
    assert "pixel_agreement:" in printed
    assert printed.count("channel ") == N_CLASS
    assert "diseased" not in printed.lower()
    assert list(tmp_path.rglob("*.csv")) == []


def test_directory_input_still_evaluates_the_sample_directories(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    code = evaluate.main(evaluate_args(checkpoint, IMAGES, MASKS))
    assert code == 0
    printed = capsys.readouterr().out
    assert "files: 5" in printed
    assert "pixel_agreement:" in printed
    assert printed.count("channel ") == N_CLASS


def test_csv_works_for_the_single_pair(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    csv_path = tmp_path / "reports" / "evaluate.csv"
    code = evaluate.main(
        evaluate_args(checkpoint, SAMPLE_IMAGE, SAMPLE_MASK, csv_path=csv_path)
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "files: 1" in printed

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
    for row in table[1:]:
        assert row[1] == "1"
        assert row[2] == str(SIZE)
        assert (
            f"channel {row[0]}  "
            f"mask_pixels={row[5]}  "
            f"predicted_pixels={row[6]}  "
            f"dice={row[7]}  iou={row[8]}"
        ) in printed


def test_single_image_with_mask_directory_finds_the_paired_mask(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    code = evaluate.main(evaluate_args(checkpoint, SAMPLE_IMAGE, MASKS))
    assert code == 0
    printed = capsys.readouterr().out
    assert "files: 1" in printed
    assert printed.count("channel ") == N_CLASS

    named = evaluate.main(evaluate_args(checkpoint, SAMPLE_IMAGE, SAMPLE_MASK))
    assert named == 0
    named_printed = capsys.readouterr().out
    assert named_printed == printed


def test_directory_of_images_with_one_mask_file_is_rejected(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    with pytest.raises(SystemExit, match=str(IMAGES)) as exc:
        evaluate.main(evaluate_args(checkpoint, IMAGES, SAMPLE_MASK))
    assert exc.value.code != 0
    assert str(SAMPLE_MASK) in str(exc.value)


def test_unsupported_suffix_is_rejected(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    unsupported_image = tmp_path / "field_note.txt"
    unsupported_image.write_text("not an image")
    with pytest.raises(SystemExit, match=str(unsupported_image)) as image_exc:
        evaluate.main(evaluate_args(checkpoint, unsupported_image, SAMPLE_MASK))
    assert image_exc.value.code != 0

    unsupported_mask = tmp_path / "field_note_mask.txt"
    unsupported_mask.write_text("not a mask")
    with pytest.raises(SystemExit, match=str(unsupported_mask)) as mask_exc:
        evaluate.main(evaluate_args(checkpoint, SAMPLE_IMAGE, unsupported_mask))
    assert mask_exc.value.code != 0


def test_missing_path_is_rejected(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    missing_image = tmp_path / "missing_field.JPG"
    with pytest.raises(SystemExit, match=str(missing_image)) as image_exc:
        evaluate.main(evaluate_args(checkpoint, missing_image, SAMPLE_MASK))
    assert image_exc.value.code != 0

    missing_mask = tmp_path / "missing_mask.png"
    with pytest.raises(SystemExit, match=str(missing_mask)) as mask_exc:
        evaluate.main(evaluate_args(checkpoint, SAMPLE_IMAGE, missing_mask))
    assert mask_exc.value.code != 0


def test_quickstart_and_roadmap_document_the_single_pair_form():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    evaluate_section = quickstart.split("## 3. Evaluate", 1)[1].split(
        "## 4. Predict", 1
    )[0]
    assert (
        "--images dataset/images/CP1_4626.JPG --masks dataset/annotations/CP1_4626_mask.png"
        in evaluate_section
    )
    assert "one image file" in evaluate_section
    assert "one mask file" in evaluate_section
    assert ".jpg" in evaluate_section
    assert ".tiff" in evaluate_section
    assert "files is 1" in evaluate_section or "`files` is 1" in evaluate_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M21. Let evaluate.py compare one image with its paired mask" in roadmap
    assert (
        "[#41](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/41)"
        in roadmap
    )
    assert "M21" in roadmap.split("\n", 3)[2]
