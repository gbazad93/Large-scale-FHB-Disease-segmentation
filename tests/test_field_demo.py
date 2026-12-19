"""Smoke checks for the field-demo helpers.

These tests run the same mask path as predict.py and the pixel share from
severity.py. They check shapes, channel choice, and agreement with the
predict.py PNG. They do not score accuracy, Dice, or IoU, and they do not
import Streamlit.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import field_demo
import predict
import severity
import train
from Model.model import ResNetUNet
from utils.runtime import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
MASKS = REPO_ROOT / "dataset" / "annotations"


def write_untrained_checkpoint(path, size=64, n_class=3):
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


def test_disclaimer_states_the_limits():
    text = field_demo.DISCLAIMER
    assert "not a diagnostic tool" in text
    assert "does not report accuracy" in text
    assert "not a published disease-stage scale" in text
    assert "five sample pairs" in text


def test_field_demo_does_not_import_streamlit():
    source = (REPO_ROOT / "field_demo.py").read_text(encoding="utf-8")
    assert "import streamlit" not in source


def test_streamlit_app_calls_the_shared_helpers():
    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert "import streamlit" in source
    assert "field_demo.DISCLAIMER" in source
    assert "field_demo.analyze(" in source
    assert "not a diagnostic tool" in source


def test_readme_documents_the_demo_command_and_the_limit():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "streamlit run streamlit_app.py" in readme
    assert "requirements-demo.txt" in readme
    assert "not a diagnostic tool" in readme
    assert "does not report accuracy" in readme


def test_relative_checkpoint_path_is_under_the_repo():
    path = field_demo.resolve_checkpoint("checkpoints/sample_resnet18_unet.pt")
    assert path == field_demo.DEFAULT_CHECKPOINT
    assert path == REPO_ROOT / "checkpoints" / "sample_resnet18_unet.pt"


def test_missing_checkpoint_names_train_script(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        field_demo.load_model(tmp_path / "missing.pt")


def test_cuda_request_without_cuda_is_rejected():
    if torch.cuda.is_available():
        pytest.skip("this machine has a CUDA device")
    with pytest.raises(RuntimeError, match="Use cpu"):
        field_demo.load_model("checkpoints/unused.pt", device_name="cuda")


def test_save_image_bytes_keeps_the_file_name_only(tmp_path):
    destination = field_demo.save_image_bytes(tmp_path, "../outside.JPG", b"abc")
    assert destination == tmp_path / "outside.JPG"
    assert destination.read_bytes() == b"abc"
    assert not (tmp_path.parent / "outside.JPG").exists()


def test_save_image_bytes_rejects_an_empty_or_unsupported_file(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        field_demo.save_image_bytes(tmp_path, "empty.jpg", b"")
    with pytest.raises(ValueError, match="unsupported"):
        field_demo.save_image_bytes(tmp_path, "notes.txt", b"abc")


def test_overlay_blends_only_pixels_the_mask_marks():
    field = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, 0, 0] = 255
    out = field_demo.overlay_mask(field, mask, alpha=0.4)
    assert out[0, 0].tolist() == [162, 60, 60]
    assert out[1, 1].tolist() == [100, 100, 100]


def test_overlay_alpha_extremes_and_rejections():
    field = np.full((2, 2, 3), 40, dtype=np.uint8)
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, 0, 0] = 255
    np.testing.assert_array_equal(field_demo.overlay_mask(field, mask, alpha=0.0), field)
    replaced = field_demo.overlay_mask(field, mask, alpha=1.0)
    assert replaced[0, 0].tolist() == [255, 0, 0]
    assert replaced[1, 1].tolist() == [40, 40, 40]
    with pytest.raises(ValueError, match="between 0 and 1"):
        field_demo.overlay_mask(field, mask, alpha=1.1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        field_demo.overlay_mask(field, mask, alpha=True)
    with pytest.raises(ValueError, match="does not match"):
        field_demo.overlay_mask(field, np.zeros((3, 3, 3), dtype=np.uint8), alpha=0.5)


def test_threshold_must_be_between_zero_and_one():
    loaded = {"model": None, "device": "cpu", "size": 64, "n_class": 3}
    for bad in (0, 1, True, -0.1):
        with pytest.raises(ValueError, match="between 0 and 1"):
            field_demo.analyze(loaded, "unused.jpg", diseased_channel=0, threshold=bad)


def test_analyze_rejects_a_missing_image(tmp_path):
    loaded = {"model": None, "device": "cpu", "size": 64, "n_class": 3}
    with pytest.raises(FileNotFoundError):
        field_demo.analyze(loaded, tmp_path / "missing.jpg", diseased_channel=0)


def test_analyze_scores_the_selected_channel(monkeypatch):
    mask = np.zeros((4, 4, 3), dtype=np.uint8)
    mask[0, :, 0] = 255
    mask[:, :, 1] = 255
    field = np.zeros((4, 4, 3), dtype=np.uint8)

    monkeypatch.setattr(field_demo.predict, "predict_rgb_mask", lambda *args, **kwargs: mask)
    monkeypatch.setattr(field_demo, "resized_field_rgb", lambda *args, **kwargs: field)

    image = IMAGES / "CP1_4626.JPG"
    loaded = {"model": object(), "device": "cpu", "size": 64, "n_class": 3}
    red = field_demo.analyze(loaded, image, diseased_channel=0, alpha=0.0)
    green = field_demo.analyze(loaded, image, diseased_channel=1, alpha=0.0)
    assert red["score"]["severity"] == 0.25
    assert red["score"]["diseased_pixels"] == 4
    assert red["score"]["total_pixels"] == 16
    assert green["score"]["severity"] == 1.0
    assert "Not a published disease-stage scale." in red["report"]
    assert "severity=0.2500" in red["report"]
    assert "severity=1.0000" in green["report"]
    np.testing.assert_array_equal(red["overlay_rgb"], field)
    np.testing.assert_array_equal(red["mask_rgb"], mask)


def test_upload_bytes_match_predicting_the_original_file(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint, size=64)
    loaded = field_demo.load_model(checkpoint, device_name="cpu")
    source = IMAGES / "CP1_4627.JPG"
    direct = field_demo.analyze(loaded, source, diseased_channel=1)
    saved = field_demo.save_image_bytes(tmp_path, "nested/../" + source.name, source.read_bytes())
    uploaded = field_demo.analyze(loaded, saved, diseased_channel=1)
    np.testing.assert_array_equal(direct["mask_rgb"], uploaded["mask_rgb"])
    np.testing.assert_array_equal(direct["overlay_rgb"], uploaded["overlay_rgb"])
    assert direct["score"] == uploaded["score"]


def test_mask_png_roundtrip_matches_predict_read(tmp_path):
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, :, 0] = 255
    path = tmp_path / "sample_pred.png"
    path.write_bytes(field_demo.mask_png_bytes(mask))
    loaded = severity.read_predicted_mask(path)
    np.testing.assert_array_equal(loaded, mask)
    assert severity.score_mask(loaded, 0)["severity"] == 0.5


def test_overlay_png_decodes_to_overlay_rgb_and_differs_from_the_mask():
    field = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, 0, 0] = 255
    overlay_rgb = field_demo.overlay_mask(field, mask, alpha=0.45)
    assert not np.array_equal(overlay_rgb, mask)
    encoded_overlay = field_demo.mask_png_bytes(overlay_rgb)
    encoded_mask = field_demo.mask_png_bytes(mask)
    assert encoded_overlay != encoded_mask
    decoded_bgr = cv2.imdecode(
        np.frombuffer(encoded_overlay, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(decoded_rgb, overlay_rgb)


def test_streamlit_app_downloads_the_shown_overlay():
    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert '"Download overlay PNG"' in source
    assert 'field_demo.mask_png_bytes(result["overlay_rgb"])' in source
    assert "_overlay.png" in source
    assert '"Download mask PNG"' in source
    assert 'field_demo.mask_png_bytes(result["mask_rgb"])' in source
    assert "_pred.png" in source


def test_quickstart_and_roadmap_document_the_overlay_download():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    demo_section = quickstart.split("## 6. Streamlit demo", 1)[1].split("## `--model`", 1)[0]
    assert "Download overlay PNG" in demo_section
    assert "_overlay.png" in demo_section
    assert "Overlay strength" in demo_section
    assert "does not label a channel as diseased" in demo_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M14. Download the overlay PNG from the Streamlit demo" in roadmap
    assert (
        "[#27](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/27)"
        in roadmap
    )


def test_streamlit_app_downloads_the_severity_csv():
    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    assert '"Download severity CSV"' in source
    assert 'severity.severity_csv_bytes(result["image_name"], result["score"])' in source
    assert "_severity.csv" in source
    assert '"Download mask PNG"' in source
    assert '"Download overlay PNG"' in source


def test_quickstart_and_roadmap_document_the_severity_csv_download():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    demo_section = quickstart.split("## 6. Streamlit demo", 1)[1].split("## `--model`", 1)[0]
    assert "Download severity CSV" in demo_section
    assert "_severity.csv" in demo_section
    for column in (
        "name",
        "diseased_channel",
        "diseased_pixels",
        "total_pixels",
        "severity",
    ):
        assert column in demo_section
    assert "four decimal" in demo_section
    assert "does not label a channel as diseased" in demo_section
    assert "not a published disease-stage scale" in demo_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M15. Download the severity CSV from the Streamlit demo" in roadmap
    assert (
        "[#29](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/29)"
        in roadmap
    )


def test_predict_and_demo_masks_match_on_the_five_samples(tmp_path, capsys):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint, size=64)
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
            "64",
            "--device",
            "cpu",
            "--threshold",
            "0.5",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "size: 64" in printed
    assert "device: cpu" in printed

    loaded = field_demo.load_model(checkpoint, device_name="cpu")
    assert loaded["size"] == 64
    assert str(loaded["device"]) == "cpu"
    paths = predict.list_images(IMAGES)
    assert len(paths) == 5
    for path in paths:
        result = field_demo.analyze(loaded, path, diseased_channel=0, threshold=0.5)
        saved = severity.read_predicted_mask(output_dir / f"{path.stem}_pred.png")
        np.testing.assert_array_equal(result["mask_rgb"], saved)
        assert set(np.unique(result["mask_rgb"])).issubset({0, 255})
        assert result["field_rgb"].shape == saved.shape
        assert result["overlay_rgb"].shape == saved.shape
        assert result["score"]["total_pixels"] == 64 * 64
        assert 0.0 <= result["score"]["severity"] <= 1.0
        assert result["score"]["severity"] == severity.score_mask(saved, 0)["severity"]
        assert f"{path.name}  " in result["report"]
        assert "Not a published disease-stage scale." in result["report"]


def test_checkpoint_from_train_script_runs_on_one_sample(tmp_path):
    checkpoint = tmp_path / "sample_resnet18_unet.pt"
    code = train.main(
        [
            "--epochs",
            "1",
            "--size",
            "64",
            "--batch-size",
            "1",
            "--lr",
            "1e-4",
            "--no-pretrained",
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--seed",
            "0",
            "--output",
            str(checkpoint),
            "--images",
            str(IMAGES),
            "--masks",
            str(MASKS),
        ]
    )
    assert code == 0
    assert checkpoint.is_file()
    loaded = field_demo.load_model(checkpoint, device_name="cpu")
    assert loaded["checkpoint"].get("backbone") == "resnet18"
    assert loaded["model"].backbone_name == "resnet18"
    result = field_demo.analyze(
        loaded,
        IMAGES / "CP1_4626.JPG",
        diseased_channel=0,
        threshold=0.5,
    )
    assert result["mask_rgb"].shape == (64, 64, 3)
    assert result["mask_rgb"].dtype == np.uint8
    assert result["score"]["total_pixels"] == 64 * 64
    assert 0.0 <= result["score"]["severity"] <= 1.0
    assert "Not a published disease-stage scale." in result["report"]
