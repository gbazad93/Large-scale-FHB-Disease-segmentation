"""Optional overlay PNGs from predict.py.

These tests run ``predict.main`` on the five sample images with an untrained
CPU checkpoint. They check that ``--overlay-dir`` is off by default, and that
the flag writes one readable overlay per image at the prediction size. They
do not score accuracy, Dice, or IoU, and they do not label a channel as
diseased.
"""

from pathlib import Path

import numpy as np
import torch

import predict
import severity
from Model.model import ResNetUNet
from utils.runtime import save_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
SIZE = 64


def write_untrained_checkpoint(path, size=SIZE, n_class=3):
    """Save a randomly initialized CPU checkpoint with a fixed mask head.

    Encoder weights stay random and are not an ImageNet download.
    ``conv_last`` weights are zero and its bias is fixed, so the real
    ``predict_rgb_mask`` path marks channels 0 and 1 on every pixel and
    leaves channel 2 at 0. No channel is named diseased.
    """
    torch.manual_seed(0)
    model = ResNetUNet(n_class, pretrained=False)
    with torch.no_grad():
        model.conv_last.weight.zero_()
        model.conv_last.bias.copy_(torch.tensor([20.0, 20.0, -20.0]))
    save_checkpoint(
        path,
        model,
        n_class=n_class,
        image_size=size,
        epochs_trained=0,
        encoder_weights=None,
    )


def predict_args(checkpoint, output_dir, overlay_dir=None):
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
        "0.5",
    ]
    if overlay_dir is not None:
        argv.extend(["--overlay-dir", str(overlay_dir)])
    return argv


def test_overlay_dir_is_off_by_default_and_writes_no_overlay(tmp_path):
    assert predict.parse_args(["--checkpoint", "unused.pt"]).overlay_dir is None
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    output_dir = tmp_path / "predictions"
    code = predict.main(predict_args(checkpoint, output_dir))
    assert code == 0
    stems = [path.stem for path in predict.list_images(IMAGES)]
    assert stems
    assert sorted(path.name for path in output_dir.iterdir()) == [
        f"{stem}_pred.png" for stem in stems
    ]
    assert list(tmp_path.rglob("*_overlay.png")) == []


def test_overlay_dir_writes_one_readable_overlay_per_sample(tmp_path):
    checkpoint = tmp_path / "untrained.pt"
    write_untrained_checkpoint(checkpoint)
    plain_dir = tmp_path / "plain"
    output_dir = tmp_path / "predictions"
    overlay_dir = tmp_path / "overlays"
    assert predict.main(predict_args(checkpoint, plain_dir)) == 0
    assert predict.main(predict_args(checkpoint, output_dir, overlay_dir)) == 0

    paths = predict.list_images(IMAGES)
    assert len(paths) == 5
    overlay_names = sorted(path.name for path in overlay_dir.iterdir())
    assert overlay_names == [f"{path.stem}_overlay.png" for path in paths]
    assert sorted(path.name for path in output_dir.iterdir()) == [
        f"{path.stem}_pred.png" for path in paths
    ]

    for path in paths:
        mask_path = output_dir / f"{path.stem}_pred.png"
        overlay_path = overlay_dir / f"{path.stem}_overlay.png"
        assert mask_path.read_bytes() == (plain_dir / mask_path.name).read_bytes()
        mask = severity.read_predicted_mask(mask_path)
        overlay = severity.read_predicted_mask(overlay_path)
        field = predict.resized_field_rgb(path, SIZE)
        assert overlay.shape == (SIZE, SIZE, 3)
        assert overlay.dtype == np.uint8
        assert mask.shape == overlay.shape
        assert field.shape == overlay.shape
        assert np.all(mask[:, :, 0] == 255)
        assert np.all(mask[:, :, 1] == 255)
        assert np.all(mask[:, :, 2] == 0)
        positive = np.any(mask > 0, axis=2)
        assert positive.all()
        np.testing.assert_array_equal(overlay, predict.overlay_rgb(field, mask))
        changed = np.any(overlay != field, axis=2)
        assert np.all(changed[positive])


def test_overlay_tints_only_positive_pixels_at_the_fixed_opacity():
    assert predict.OVERLAY_OPACITY == 0.45
    field = np.full((2, 2, 3), 100, dtype=np.uint8)
    mask = np.zeros((2, 2, 3), dtype=np.uint8)
    mask[0, 0, 0] = 255
    mask[0, 1, 1] = 255
    mask[1, 0, 2] = 255
    out = predict.overlay_rgb(field, mask)
    opacity = predict.OVERLAY_OPACITY
    toward = int(np.rint(100 * (1.0 - opacity) + 255 * opacity))
    kept = int(np.rint(100 * (1.0 - opacity)))
    assert out[0, 0].tolist() == [toward, kept, kept]
    assert out[0, 1].tolist() == [kept, toward, kept]
    assert out[1, 0].tolist() == [kept, kept, toward]
    np.testing.assert_array_equal(out[1, 1], field[1, 1])
    assert not np.array_equal(out[0, 0], field[0, 0])


def test_quickstart_and_roadmap_document_the_overlay_flag():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    assert "--overlay-dir" in quickstart
    assert "_overlay.png" in quickstart
    assert "fixed opacity of 0.45" in quickstart
    assert "does not label a channel as diseased" in quickstart
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M12. Optional mask overlay images from predict.py" in roadmap
    assert (
        "[#23](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/23)"
        in roadmap
    )
    assert "--overlay-dir" in roadmap
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "Shipped milestones, and the open TODO for dataset access, contact, and license, are in [`ROADMAP.md`](ROADMAP.md)."
        in readme
    )
