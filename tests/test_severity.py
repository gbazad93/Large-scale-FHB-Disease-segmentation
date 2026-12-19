"""Severity scoring on predict.py mask PNGs.

These tests build small 0/255 masks, including a PNG written the same way
``predict.py`` writes one. They check pixel counts and the pooled batch
share. They do not claim a disease-stage scale.
"""

import csv
import io
from pathlib import Path

import cv2
import numpy as np
import pytest

import severity

REPO_ROOT = Path(__file__).resolve().parents[1]


def solid_mask(height, width, diseased_channel, diseased_rows):
    """RGB uint8 mask. The first ``diseased_rows`` rows are 255 on one channel."""
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:diseased_rows, :, diseased_channel] = 255
    return rgb


def write_predict_png(path, rgb):
    """Match ``predict.py``: RGB array, converted to BGR, then ``cv2.imwrite``."""
    written = cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert written


def test_score_counts_only_the_selected_channel():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0, 0] = 255
    rgb[:, :, 1] = 255
    channel_0 = severity.score_mask(rgb, 0)
    channel_1 = severity.score_mask(rgb, 1)
    assert channel_0["diseased_pixels"] == 1
    assert channel_0["total_pixels"] == 4
    assert channel_0["severity"] == 0.25
    assert channel_1["diseased_pixels"] == 4
    assert channel_1["severity"] == 1.0


def test_all_zero_channel_has_severity_zero():
    rgb = solid_mask(2, 2, diseased_channel=0, diseased_rows=0)
    scored = severity.score_mask(rgb, 2)
    assert scored["diseased_pixels"] == 0
    assert scored["severity"] == 0.0


def test_batch_share_is_pooled_pixels_not_the_mean_of_images():
    rows = [
        severity.score_mask(solid_mask(1, 2, 0, 1), 0),  # 2/2
        severity.score_mask(solid_mask(2, 2, 0, 1), 0),  # 2/4
    ]
    batch = severity.batch_severity(rows)
    assert batch["files"] == 2
    assert batch["diseased_pixels"] == 4
    assert batch["total_pixels"] == 6
    assert rows[0]["severity"] == 1.0
    assert rows[1]["severity"] == 0.5
    assert batch["severity"] == pytest.approx(4 / 6)


def test_annotation_gray_is_rejected():
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, 0] = (25, 25, 25)
    rgb[0, 1] = (21, 21, 21)
    with pytest.raises(ValueError, match="0 or 255"):
        severity.score_mask(rgb, 0)


def test_shipped_annotation_file_is_not_scored_as_a_prediction():
    path = REPO_ROOT / "dataset" / "annotations" / "CP1_4626_mask.png"
    rgb = severity.read_predicted_mask(path)
    with pytest.raises(ValueError, match="0 or 255"):
        severity.score_mask(rgb, 0)


def test_channel_outside_the_mask_is_rejected():
    rgb = solid_mask(2, 2, 0, 1)
    with pytest.raises(ValueError, match="outside"):
        severity.score_mask(rgb, 3)
    with pytest.raises(ValueError, match="outside"):
        severity.score_mask(rgb, -1)


def test_predict_png_roundtrip_keeps_red_on_channel_0(tmp_path):
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[0, :, 0] = 255
    path = tmp_path / "sample_pred.png"
    write_predict_png(path, rgb)
    loaded = severity.read_predicted_mask(path)
    assert loaded.dtype == np.uint8
    np.testing.assert_array_equal(loaded, rgb)
    assert severity.score_mask(loaded, 0)["severity"] == 0.5
    assert severity.score_mask(loaded, 2)["severity"] == 0.0


def test_cli_reports_each_file_and_the_pooled_batch(tmp_path, capsys):
    write_predict_png(tmp_path / "b_pred.png", solid_mask(2, 2, 0, 2))
    # 1 of 4 pixels on channel 0. Channel 1 is full so a guessed channel would differ.
    mixed = np.zeros((2, 2, 3), dtype=np.uint8)
    mixed[0, 0, 0] = 255
    mixed[:, :, 1] = 255
    write_predict_png(tmp_path / "a_pred.png", mixed)

    code = severity.main(["--masks", str(tmp_path), "--diseased-channel", "0"])
    assert code == 0
    out = capsys.readouterr().out
    assert "channel 0 greater than 0" in out
    assert "Not a published disease-stage scale." in out
    assert "not the mean of the per-image shares." in out
    assert out.index("a_pred.png") < out.index("b_pred.png")
    assert "a_pred.png  diseased_pixels=1  total_pixels=4  severity=0.2500" in out
    assert "b_pred.png  diseased_pixels=4  total_pixels=4  severity=1.0000" in out
    assert "batch  diseased_pixels=5  total_pixels=8  severity=0.6250" in out


def test_cli_channel_choice_changes_the_count(tmp_path, capsys):
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    rgb[:, :, 1] = 255
    write_predict_png(tmp_path / "only_green.png", rgb)
    code = severity.main(["--masks", str(tmp_path), "--diseased-channel", "0"])
    assert code == 0
    out = capsys.readouterr().out
    assert "diseased_pixels=0" in out
    assert "severity=0.0000" in out


def test_cli_requires_diseased_channel(tmp_path):
    with pytest.raises(SystemExit) as exc:
        severity.main(["--masks", str(tmp_path)])
    assert exc.value.code != 0


def test_cli_rejects_a_missing_directory():
    with pytest.raises(SystemExit, match="not found"):
        severity.main(["--masks", "no/such/masks", "--diseased-channel", "0"])


def test_cli_rejects_a_negative_channel(tmp_path):
    write_predict_png(tmp_path / "a.png", solid_mask(2, 2, 0, 1))
    with pytest.raises(SystemExit, match="must be >= 0"):
        severity.main(["--masks", str(tmp_path), "--diseased-channel", "-1"])


def test_cli_rejects_a_channel_the_mask_does_not_have(tmp_path):
    write_predict_png(tmp_path / "a.png", solid_mask(2, 2, 0, 1))
    with pytest.raises(SystemExit, match="outside"):
        severity.main(["--masks", str(tmp_path), "--diseased-channel", "3"])


def test_cli_rejects_an_empty_directory(tmp_path):
    with pytest.raises(SystemExit, match="No mask PNGs"):
        severity.main(["--masks", str(tmp_path), "--diseased-channel", "0"])


def test_cli_rejects_raw_annotation_values(tmp_path):
    source = REPO_ROOT / "dataset" / "annotations" / "CP1_4626_mask.png"
    destination = tmp_path / "CP1_4626_mask.png"
    destination.write_bytes(source.read_bytes())
    with pytest.raises(SystemExit, match="0 or 255"):
        severity.main(["--masks", str(tmp_path), "--diseased-channel", "0"])


def test_help_documents_the_definition(capsys):
    with pytest.raises(SystemExit) as exc:
        severity.main(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    assert "greater than 0" in help_text
    assert "diseased-channel" in help_text
    assert "255" in help_text
    assert "channel 0 is red" in help_text
    assert "gray 21" in help_text
    assert "gray 25" in help_text
    assert "not a published disease-stage scale" in help_text
    assert "not the mean of the per-image shares" in help_text
    assert "--csv" in help_text


def test_cli_without_csv_writes_no_file_and_keeps_the_report(tmp_path, capsys):
    write_predict_png(tmp_path / "b_pred.png", solid_mask(2, 2, 0, 2))
    mixed = np.zeros((2, 2, 3), dtype=np.uint8)
    mixed[0, 0, 0] = 255
    mixed[:, :, 1] = 255
    write_predict_png(tmp_path / "a_pred.png", mixed)

    code = severity.main(["--masks", str(tmp_path), "--diseased-channel", "0"])
    assert code == 0
    out = capsys.readouterr().out
    assert "channel 0 greater than 0" in out
    assert "Not a published disease-stage scale." in out
    assert "not the mean of the per-image shares." in out
    assert out.index("a_pred.png") < out.index("b_pred.png")
    assert "a_pred.png  diseased_pixels=1  total_pixels=4  severity=0.2500" in out
    assert "b_pred.png  diseased_pixels=4  total_pixels=4  severity=1.0000" in out
    assert "batch  diseased_pixels=5  total_pixels=8  severity=0.6250" in out
    assert sorted(path.name for path in tmp_path.iterdir()) == ["a_pred.png", "b_pred.png"]


def test_cli_csv_writes_header_rows_and_the_pooled_batch(tmp_path, capsys):
    # 2/2 and 2/4. The pooled share is 4/6. The mean of the shares is 0.75.
    write_predict_png(tmp_path / "b.png", solid_mask(2, 2, diseased_channel=1, diseased_rows=1))
    write_predict_png(tmp_path / "a.png", solid_mask(1, 2, diseased_channel=1, diseased_rows=1))
    csv_path = tmp_path / "reports" / "severity.csv"

    plain = severity.main(["--masks", str(tmp_path), "--diseased-channel", "1"])
    assert plain == 0
    printed = capsys.readouterr().out

    code = severity.main(
        ["--masks", str(tmp_path), "--diseased-channel", "1", "--csv", str(csv_path)]
    )
    assert code == 0
    again = capsys.readouterr().out
    assert again == printed
    assert "a.png  diseased_pixels=2  total_pixels=2  severity=1.0000" in printed
    assert "b.png  diseased_pixels=2  total_pixels=4  severity=0.5000" in printed
    assert "batch  diseased_pixels=4  total_pixels=6  severity=0.6667" in printed
    assert severity.format_severity(4 / 6) == "0.6667"

    with csv_path.open(newline="", encoding="utf-8") as handle:
        table = list(csv.reader(handle))
    assert table == [
        ["name", "diseased_channel", "diseased_pixels", "total_pixels", "severity"],
        ["a.png", "1", "2", "2", "1.0000"],
        ["b.png", "1", "2", "4", "0.5000"],
        ["batch", "1", "4", "6", "0.6667"],
    ]
    printed_severity = {
        "a.png": "1.0000",
        "b.png": "0.5000",
        "batch": "0.6667",
    }
    for row in table[1:]:
        assert row[4] == printed_severity[row[0]]
        assert f"{row[0]}  diseased_pixels={row[2]}  total_pixels={row[3]}  severity={row[4]}" in printed


def test_cli_csv_write_error_keeps_the_printed_numbers(tmp_path, capsys):
    write_predict_png(tmp_path / "b_pred.png", solid_mask(2, 2, 0, 2))
    mixed = np.zeros((2, 2, 3), dtype=np.uint8)
    mixed[0, 0, 0] = 255
    mixed[:, :, 1] = 255
    write_predict_png(tmp_path / "a_pred.png", mixed)
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("blocked")
    csv_path = blocked / "severity.csv"

    with pytest.raises(SystemExit, match="failed to write") as exc:
        severity.main(
            [
                "--masks",
                str(tmp_path),
                "--diseased-channel",
                "0",
                "--csv",
                str(csv_path),
            ]
        )
    assert exc.value.code != 0
    out = capsys.readouterr().out
    assert "a_pred.png  diseased_pixels=1  total_pixels=4  severity=0.2500" in out
    assert "b_pred.png  diseased_pixels=4  total_pixels=4  severity=1.0000" in out
    assert "batch  diseased_pixels=5  total_pixels=8  severity=0.6250" in out
    assert out.count("batch  diseased_pixels=5  total_pixels=8  severity=0.6250") == 1
    assert not csv_path.exists()


def test_severity_csv_bytes_match_score_mask_for_the_selected_channel():
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0, 0] = 255
    rgb[:, :, 1] = 255
    scored = severity.score_mask(rgb, 0)
    other = severity.score_mask(rgb, 1)
    assert scored["diseased_pixels"] != other["diseased_pixels"]
    raw = severity.severity_csv_bytes("plot.JPG", scored)
    table = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
    assert table == [
        ["name", "diseased_channel", "diseased_pixels", "total_pixels", "severity"],
        [
            "plot.JPG",
            str(scored["diseased_channel"]),
            str(scored["diseased_pixels"]),
            str(scored["total_pixels"]),
            severity.format_severity(scored["severity"]),
        ],
    ]
    assert table[0] == list(severity.CSV_FIELDNAMES)
    assert table[1][4] == "0.1667"
    assert scored["severity"] == pytest.approx(1 / 6)
    green = list(
        csv.reader(
            io.StringIO(
                severity.severity_csv_bytes("plot.JPG", other).decode("utf-8"),
                newline="",
            )
        )
    )
    assert green[1] == [
        "plot.JPG",
        str(other["diseased_channel"]),
        str(other["diseased_pixels"]),
        str(other["total_pixels"]),
        severity.format_severity(other["severity"]),
    ]
    assert green[1][4] == "1.0000"


def test_quickstart_and_roadmap_document_the_csv_flag():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    severity_section = quickstart.split("## 5. Score severity", 1)[1].split(
        "## 6. Streamlit demo", 1
    )[0]
    assert "--csv" in severity_section
    assert "predictions/severity.csv" in severity_section
    for column in (
        "name",
        "diseased_channel",
        "diseased_pixels",
        "total_pixels",
        "severity",
    ):
        assert column in severity_section
    assert "four decimal" in severity_section
    assert "does not label a channel as diseased" in severity_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M13. Optional CSV output from severity.py" in roadmap
    assert (
        "[#25](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/25)"
        in roadmap
    )
    assert "--csv" in roadmap


def test_score_mask_docstring_documents_the_definition():
    text = severity.score_mask.__doc__
    assert "greater than 0" in text
    assert "diseased_channel" in text
    assert "255" in text
    assert "(25, 25, 25)" in text
    assert "(21, 21, 21)" in text
    assert "red" in text and "green" in text
    assert "not a published disease-stage scale" in text
