"""Optional optimizer state for resuming train.py.

These tests run ``train.main`` for a short CPU run with ``--no-pretrained``.
They check that the default path still writes a checkpoint with no
``optimizer_state_dict``, that ``--save-optimizer`` writes that key into
``--output``, that ``--resume-optimizer`` without ``--resume`` fails, that
``--resume-optimizer`` with a checkpoint that has no optimizer state fails,
that a checkpoint written with ``--save-optimizer`` can be resumed with
both ``--resume`` and ``--resume-optimizer``, that ``--resume`` alone on a
checkpoint that contains optimizer state still finishes, and that
``evaluate.py`` can still load a checkpoint written with
``--save-optimizer``.

These tests do not quote a numeric loss, and they do not claim an
accuracy, Dice, IoU, or a benchmark result.
"""

from pathlib import Path

import pytest
import torch

import evaluate
import train
from utils.runtime import load_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES = REPO_ROOT / "dataset" / "images"
MASKS = REPO_ROOT / "dataset" / "annotations"
SIZE = 64
EPOCHS = 1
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
CHECKPOINT_KEYS_WITH_OPTIMIZER = CHECKPOINT_KEYS | {"optimizer_state_dict"}


def train_args(
    output,
    epochs=EPOCHS,
    size=SIZE,
    resume=None,
    save_optimizer=False,
    resume_optimizer=False,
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
        str(size),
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
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    if save_optimizer:
        argv.append("--save-optimizer")
    if resume_optimizer:
        argv.append("--resume-optimizer")
    if val_images is not None:
        argv.extend(["--val-images", str(val_images)])
    if val_masks is not None:
        argv.extend(["--val-masks", str(val_masks)])
    if save_best is not None:
        argv.extend(["--save-best", str(save_best)])
    return argv


def test_optimizer_flags_default_to_unset():
    args = train.parse_args([])
    assert args.save_optimizer is False
    assert args.resume_optimizer is False
    assert args.resume is None


def test_default_path_writes_checkpoint_without_optimizer_state(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint))
    assert code == 0
    printed = capsys.readouterr().out
    assert "saved optimizer state" not in printed
    assert "restored optimizer state" not in printed
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert set(payload) == CHECKPOINT_KEYS
    assert "optimizer_state_dict" not in payload


def test_save_optimizer_writes_optimizer_state_into_output(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint, save_optimizer=True))
    assert code == 0
    printed = capsys.readouterr().out
    assert "saved optimizer state" in printed.splitlines()
    assert printed.count("saved optimizer state") == 1
    assert "restored optimizer state" not in printed
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert set(payload) == CHECKPOINT_KEYS_WITH_OPTIMIZER
    assert isinstance(payload["optimizer_state_dict"], dict)
    assert "state" in payload["optimizer_state_dict"]
    assert "param_groups" in payload["optimizer_state_dict"]


def test_save_optimizer_also_writes_optimizer_state_into_save_best(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "best.pt"
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            save_optimizer=True,
            val_images=IMAGES,
            val_masks=MASKS,
            save_best=best_path,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "saved optimizer state" in printed.splitlines()
    output_payload = load_checkpoint(checkpoint, torch.device("cpu"))
    best_payload = load_checkpoint(best_path, torch.device("cpu"))
    assert set(output_payload) == CHECKPOINT_KEYS_WITH_OPTIMIZER
    assert set(best_payload) == CHECKPOINT_KEYS_WITH_OPTIMIZER


def test_resume_optimizer_without_resume_fails(tmp_path):
    output = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--resume-optimizer") as exc:
        train.main(train_args(output, resume_optimizer=True))
    message = str(exc.value)
    assert "--resume-optimizer" in message
    assert "--resume" in message
    assert exc.value.code != 0
    assert not output.exists()


def test_resume_optimizer_without_optimizer_state_fails(tmp_path):
    first = tmp_path / "first.pt"
    output = tmp_path / "second.pt"
    code = train.main(train_args(first))
    assert code == 0
    payload = load_checkpoint(first, torch.device("cpu"))
    assert "optimizer_state_dict" not in payload
    with pytest.raises(SystemExit, match="--resume-optimizer") as exc:
        train.main(
            train_args(output, resume=first, resume_optimizer=True)
        )
    message = str(exc.value)
    assert "--resume-optimizer" in message
    assert str(first) in message
    assert exc.value.code != 0
    assert not output.exists()


def test_resume_with_resume_optimizer_finishes_and_writes_output(tmp_path, capsys):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    code = train.main(train_args(first, save_optimizer=True))
    assert code == 0
    first_printed = capsys.readouterr().out
    assert "saved optimizer state" in first_printed.splitlines()
    first_payload = load_checkpoint(first, torch.device("cpu"))
    assert "optimizer_state_dict" in first_payload

    code = train.main(
        train_args(
            second,
            resume=first,
            resume_optimizer=True,
            save_optimizer=True,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert f"resume: {first}" in printed.splitlines()
    assert "restored optimizer state" in printed.splitlines()
    assert printed.count("restored optimizer state") == 1
    assert printed.count("mean_loss ") == EPOCHS
    assert f"wrote {second}" in printed
    assert "saved optimizer state" in printed.splitlines()
    assert second.is_file()
    second_payload = load_checkpoint(second, torch.device("cpu"))
    assert set(second_payload) == CHECKPOINT_KEYS_WITH_OPTIMIZER
    assert int(second_payload["epochs_trained"]) == EPOCHS


def test_resume_alone_on_checkpoint_with_optimizer_state_finishes(tmp_path, capsys):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    code = train.main(train_args(first, save_optimizer=True))
    assert code == 0
    capsys.readouterr()
    first_payload = load_checkpoint(first, torch.device("cpu"))
    assert "optimizer_state_dict" in first_payload

    code = train.main(train_args(second, resume=first))
    assert code == 0
    printed = capsys.readouterr().out
    assert f"resume: {first}" in printed.splitlines()
    assert "restored optimizer state" not in printed
    assert "saved optimizer state" not in printed
    assert printed.count("mean_loss ") == EPOCHS
    assert f"wrote {second}" in printed
    assert second.is_file()
    second_payload = load_checkpoint(second, torch.device("cpu"))
    assert set(second_payload) == CHECKPOINT_KEYS
    assert "optimizer_state_dict" not in second_payload


def test_evaluate_loads_checkpoint_written_with_save_optimizer(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint, save_optimizer=True))
    assert code == 0
    capsys.readouterr()
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert "optimizer_state_dict" in payload
    code = evaluate.main(
        [
            "--checkpoint",
            str(checkpoint),
            "--images",
            str(IMAGES),
            "--masks",
            str(MASKS),
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "pixel_agreement" in printed


def test_help_text_says_adam_starts_fresh_without_resume_optimizer(capsys):
    with pytest.raises(SystemExit) as exc:
        train.parse_args(["--help"])
    assert exc.value.code == 0
    printed = capsys.readouterr().out
    assert "--resume" in printed
    assert "--save-optimizer" in printed
    assert "--resume-optimizer" in printed
    assert "Adam" in printed
    assert "fresh optimizer" in printed


def test_quickstart_and_roadmap_document_optimizer_state():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--save-optimizer" in train_section
    assert "--resume-optimizer" in train_section
    assert "--resume" in train_section
    assert "optimizer_state_dict" in train_section
    assert "Adam" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M26. Optional optimizer state for resuming train.py" in roadmap
    assert (
        "[#51](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/51)"
        in roadmap
    )
    assert "M26" in roadmap.split("\n", 3)[2]
