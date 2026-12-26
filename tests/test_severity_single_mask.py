"""Single-file ``--masks`` input for severity.py.

These tests run ``predict.main`` on one sample image, and on the sample
directory, with an untrained CPU checkpoint, then score the predicted mask
PNGs. They check that one predicted mask PNG is scored, that directory
input still scores the directory, that ``--csv`` works for the single file,
that an unsupported suffix is rejected, and that a missing path is
rejected. They do not claim a disease-stage scale, and they do not label a
channel as diseased.
"""

import csv
from pathlib import Path

import pytest
import torch

import predict
import severity
from Model.model import ResNetUNet
from utils.runtime import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
SAMPLE = IMAGES / "CP1_4626.JPG"
SIZE = 64
THRESHOLD = 0.5
DISEASED_CHANNEL = 0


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


def predict_one_mask(tmp_path):
    """Write one predicted mask PNG and return its path."""
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    code = predict.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--images",
            str(SAMPLE),
            "--output-dir",
            str(output_dir),
            "--size",
            str(SIZE),
            "--device",
            "cpu",
            "--threshold",
            str(THRESHOLD),
        ]
    )
    assert code == 0
    mask_path = output_dir / f"{SAMPLE.stem}_pred.png"
    assert mask_path.is_file()
    return mask_path


def expected_score(mask_path, diseased_channel=DISEASED_CHANNEL):
    rgb = severity.read_predicted_mask(mask_path)
    return severity.score_mask(rgb, diseased_channel)


def test_single_predicted_mask_png_is_scored(tmp_path, capsys):
    mask_path = predict_one_mask(tmp_path)
    scored = expected_score(mask_path)
    code = severity.main(
        ["--masks", str(mask_path), "--diseased-channel", str(DISEASED_CHANNEL)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "channel 0 greater than 0" in out
    assert "Not a published disease-stage scale." in out
    assert "not the mean of the per-image shares." in out
    assert "files: 1" in out
    share = severity.format_severity(scored["severity"])
    assert (
        f"{mask_path.name}  diseased_pixels={scored['diseased_pixels']}  "
        f"total_pixels={scored['total_pixels']}  severity={share}"
    ) in out
    assert (
        f"batch  diseased_pixels={scored['diseased_pixels']}  "
        f"total_pixels={scored['total_pixels']}  severity={share}"
    ) in out
    assert list(tmp_path.rglob("*.csv")) == []


def test_directory_input_still_scores_the_directory(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    code = predict.main(
        [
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
    )
    assert code == 0
    paths = severity.list_mask_pngs(output_dir)
    assert len(paths) == 5
    code = severity.main(
        ["--masks", str(output_dir), "--diseased-channel", str(DISEASED_CHANNEL)]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "files: 5" in out
    names = [path.name for path in paths]
    for earlier, later in zip(names, names[1:]):
        assert out.index(earlier) < out.index(later)
    rows = []
    for path in paths:
        scored = expected_score(path)
        rows.append(scored)
        share = severity.format_severity(scored["severity"])
        assert (
            f"{path.name}  diseased_pixels={scored['diseased_pixels']}  "
            f"total_pixels={scored['total_pixels']}  severity={share}"
        ) in out
    batch = severity.batch_severity(rows)
    assert (
        f"batch  diseased_pixels={batch['diseased_pixels']}  "
        f"total_pixels={batch['total_pixels']}  "
        f"severity={severity.format_severity(batch['severity'])}"
    ) in out


def test_csv_works_for_the_single_file(tmp_path, capsys):
    mask_path = predict_one_mask(tmp_path)
    scored = expected_score(mask_path)
    csv_path = tmp_path / "reports" / "severity.csv"
    code = severity.main(
        [
            "--masks",
            str(mask_path),
            "--diseased-channel",
            str(DISEASED_CHANNEL),
            "--csv",
            str(csv_path),
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    share = severity.format_severity(scored["severity"])
    assert (
        f"{mask_path.name}  diseased_pixels={scored['diseased_pixels']}  "
        f"total_pixels={scored['total_pixels']}  severity={share}"
    ) in printed
    assert (
        f"batch  diseased_pixels={scored['diseased_pixels']}  "
        f"total_pixels={scored['total_pixels']}  severity={share}"
    ) in printed

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table[0] == list(severity.CSV_FIELDNAMES)
    assert table[0] == [
        "name",
        "diseased_channel",
        "diseased_pixels",
        "total_pixels",
        "severity",
    ]
    assert table == [
        ["name", "diseased_channel", "diseased_pixels", "total_pixels", "severity"],
        [
            mask_path.name,
            str(DISEASED_CHANNEL),
            str(scored["diseased_pixels"]),
            str(scored["total_pixels"]),
            share,
        ],
        [
            "batch",
            str(DISEASED_CHANNEL),
            str(scored["diseased_pixels"]),
            str(scored["total_pixels"]),
            share,
        ],
    ]


def test_unsupported_suffix_is_rejected(tmp_path):
    unsupported = tmp_path / "field_note.txt"
    unsupported.write_text("not a mask")
    with pytest.raises(SystemExit, match=str(unsupported)) as exc:
        severity.main(
            ["--masks", str(unsupported), "--diseased-channel", str(DISEASED_CHANNEL)]
        )
    assert exc.value.code != 0


def test_missing_path_is_rejected(tmp_path):
    missing = tmp_path / "missing_mask.png"
    with pytest.raises(SystemExit, match=str(missing)) as exc:
        severity.main(
            ["--masks", str(missing), "--diseased-channel", str(DISEASED_CHANNEL)]
        )
    assert exc.value.code != 0


def test_quickstart_and_roadmap_document_the_single_file_form():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    severity_section = quickstart.split("## 5. Score severity", 1)[1].split(
        "## 6. Streamlit demo", 1
    )[0]
    assert "--masks predictions/CP1_4626_pred.png" in severity_section
    assert "one mask PNG" in severity_section
    assert ".png" in severity_section
    assert "batch row" in severity_section
    assert "does not label a channel as diseased" in severity_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M20. Let severity.py --masks accept one mask PNG" in roadmap
    assert (
        "[#39](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/39)"
        in roadmap
    )
    assert "M20" in roadmap.split("\n", 3)[2]
