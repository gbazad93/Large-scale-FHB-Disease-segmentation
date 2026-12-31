"""Optional resume of training from a train.py checkpoint.

These tests run ``train.main`` for a short CPU run with ``--no-pretrained``.
They check that the default path still starts from a new model, that
``--resume`` of a missing path fails, that ``--resume`` of a file that is
not a ``train.py`` checkpoint fails, that ``--resume`` together with an
explicit ``--pretrained`` fails, that a backbone mismatch fails, and that
after a short first run writes a checkpoint, a second short run with
``--resume`` pointing at that checkpoint finishes, writes ``--output``,
and prints the resume line.

These tests do not quote a numeric loss, and they do not claim an
accuracy, Dice, IoU, or a benchmark result.
"""

from pathlib import Path

import pytest
import torch

import train
from Model.model import ResNetUNet
from utils.runtime import load_checkpoint, save_checkpoint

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


def train_args(
    output,
    epochs=EPOCHS,
    size=SIZE,
    resume=None,
    model=None,
    pretrained=None,
    pass_size=True,
):
    argv = [
        "--images",
        str(IMAGES),
        "--masks",
        str(MASKS),
        "--epochs",
        str(epochs),
        "--batch-size",
        "1",
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--seed",
        "0",
        "--output",
        str(output),
    ]
    if pass_size:
        argv.extend(["--size", str(size)])
    if pretrained is True:
        argv.append("--pretrained")
    elif pretrained is False:
        argv.append("--no-pretrained")
    else:
        argv.append("--no-pretrained")
    if model is not None:
        argv.extend(["--model", model])
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    return argv


def resume_line(printed, path):
    return f"resume: {path}" in printed.splitlines()


def test_resume_flag_defaults_to_unset():
    args = train.parse_args([])
    assert args.resume is None
    assert args.pretrained is True
    assert args.pretrained_passed is False
    assert args.size == 256
    assert args.size_passed is False


def test_explicit_pretrained_and_no_pretrained_are_recorded():
    assert train.parse_args(["--pretrained"]).pretrained is True
    assert train.parse_args(["--pretrained"]).pretrained_passed is True
    assert train.parse_args(["--no-pretrained"]).pretrained is False
    assert train.parse_args(["--no-pretrained"]).pretrained_passed is True
    assert train.parse_args(["--size", "256"]).size_passed is True
    assert train.parse_args(["--size", "256"]).size == 256


def test_default_path_starts_from_a_new_model(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint))
    assert code == 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert "pretrained_encoder:" in printed
    assert printed.count("mean_loss ") == EPOCHS
    assert "resume:" not in printed
    assert f"wrote {checkpoint}" in printed
    assert checkpoint.is_file()
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert set(payload) == CHECKPOINT_KEYS
    assert payload["arch"] == "ResNetUNet"
    assert int(payload["epochs_trained"]) == EPOCHS
    assert payload["backbone"] == "resnet18"


def test_missing_resume_path_fails(tmp_path):
    missing = tmp_path / "missing.pt"
    output = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--resume") as exc:
        train.main(train_args(output, resume=missing))
    message = str(exc.value)
    assert "--resume" in message
    assert str(missing) in message
    assert exc.value.code != 0
    assert not output.exists()


def test_non_checkpoint_resume_file_fails(tmp_path):
    junk = tmp_path / "not-a-checkpoint.pt"
    junk.write_text("not a train.py checkpoint", encoding="utf-8")
    output = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--resume") as exc:
        train.main(train_args(output, resume=junk))
    message = str(exc.value)
    assert "--resume" in message
    assert str(junk) in message
    assert exc.value.code != 0
    assert not output.exists()


def test_resume_file_without_model_state_dict_fails(tmp_path):
    incomplete = tmp_path / "incomplete.pt"
    torch.save({"version": 1, "arch": "ResNetUNet"}, incomplete)
    output = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--resume") as exc:
        train.main(train_args(output, resume=incomplete))
    message = str(exc.value)
    assert "--resume" in message
    assert str(incomplete) in message
    assert not output.exists()


def test_explicit_pretrained_with_resume_fails(tmp_path):
    first = tmp_path / "first.pt"
    output = tmp_path / "second.pt"
    code = train.main(train_args(first))
    assert code == 0
    argv = train_args(output, resume=first, pretrained=True)
    with pytest.raises(SystemExit, match="--pretrained") as exc:
        train.main(argv)
    message = str(exc.value)
    assert "--resume" in message
    assert "--pretrained" in message
    assert "cannot be combined" in message
    assert exc.value.code != 0
    assert not output.exists()


def test_backbone_mismatch_fails(tmp_path):
    first = tmp_path / "first.pt"
    output = tmp_path / "second.pt"
    code = train.main(train_args(first))
    assert code == 0
    with pytest.raises(SystemExit, match="backbone") as exc:
        train.main(train_args(output, resume=first, model="resnet34"))
    message = str(exc.value)
    assert "resnet18" in message
    assert "resnet34" in message
    assert exc.value.code != 0
    assert not output.exists()


def test_n_class_mismatch_fails(tmp_path):
    first = tmp_path / "first.pt"
    output = tmp_path / "second.pt"
    code = train.main(train_args(first))
    assert code == 0
    payload = load_checkpoint(first, torch.device("cpu"))
    payload["n_class"] = 2
    torch.save(payload, first)
    with pytest.raises(SystemExit, match="n_class") as exc:
        train.main(train_args(output, resume=first))
    message = str(exc.value)
    assert "2" in message
    assert "3" in message
    assert not output.exists()


def test_size_mismatch_fails_when_size_was_passed(tmp_path):
    first = tmp_path / "first.pt"
    output = tmp_path / "second.pt"
    code = train.main(train_args(first, size=SIZE))
    assert code == 0
    with pytest.raises(SystemExit, match="image_size") as exc:
        train.main(train_args(output, resume=first, size=128))
    message = str(exc.value)
    assert str(SIZE) in message
    assert "128" in message
    assert not output.exists()


def test_omitted_size_uses_stored_image_size(tmp_path, capsys):
    first = tmp_path / "first.pt"
    output = tmp_path / "second.pt"
    code = train.main(train_args(first, size=SIZE))
    assert code == 0
    capsys.readouterr()
    code = train.main(train_args(output, resume=first, pass_size=False))
    assert code == 0
    printed = capsys.readouterr().out
    assert f"size: {SIZE}" in printed
    payload = load_checkpoint(output, torch.device("cpu"))
    assert int(payload["image_size"]) == SIZE


def test_checkpoint_without_backbone_resumes_as_resnet18(tmp_path, capsys):
    first = tmp_path / "first.pt"
    output = tmp_path / "second.pt"
    model = ResNetUNet(n_class=3, pretrained=False)
    save_checkpoint(
        first,
        model,
        n_class=3,
        image_size=SIZE,
        epochs_trained=1,
        encoder_weights=None,
        mask_suffix="_mask",
    )
    payload = load_checkpoint(first, torch.device("cpu"))
    assert "backbone" not in payload
    code = train.main(train_args(output, resume=first))
    assert code == 0
    printed = capsys.readouterr().out
    assert resume_line(printed, first)
    resumed = load_checkpoint(output, torch.device("cpu"))
    assert resumed["backbone"] == "resnet18"


def test_second_run_resumes_from_checkpoint_and_writes_output(tmp_path, capsys):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    fresh = tmp_path / "fresh.pt"

    code = train.main(train_args(first))
    assert code == 0
    first_printed = capsys.readouterr().out
    assert "resume:" not in first_printed
    first_payload = load_checkpoint(first, torch.device("cpu"))
    assert int(first_payload["epochs_trained"]) == EPOCHS

    code = train.main(train_args(second, resume=first, pretrained=False))
    assert code == 0
    printed = capsys.readouterr().out
    assert resume_line(printed, first)
    assert printed.count("mean_loss ") == EPOCHS
    assert f"wrote {second}" in printed
    assert second.is_file()
    second_payload = load_checkpoint(second, torch.device("cpu"))
    assert set(second_payload) == CHECKPOINT_KEYS
    assert second_payload["arch"] == "ResNetUNet"
    assert int(second_payload["n_class"]) == 3
    assert int(second_payload["image_size"]) == SIZE
    assert second_payload["backbone"] == "resnet18"
    assert int(second_payload["epochs_trained"]) == EPOCHS

    code = train.main(train_args(fresh))
    assert code == 0
    capsys.readouterr()
    fresh_payload = load_checkpoint(fresh, torch.device("cpu"))
    assert any(
        not torch.equal(
            first_payload["model_state_dict"][key],
            second_payload["model_state_dict"][key],
        )
        for key in first_payload["model_state_dict"]
    )
    assert any(
        not torch.equal(
            fresh_payload["model_state_dict"][key],
            second_payload["model_state_dict"][key],
        )
        for key in fresh_payload["model_state_dict"]
    )


def test_help_text_says_adam_starts_fresh(capsys):
    with pytest.raises(SystemExit) as exc:
        train.parse_args(["--help"])
    assert exc.value.code == 0
    printed = capsys.readouterr().out
    assert "--resume" in printed
    assert "Adam" in printed
    assert "fresh optimizer" in printed
    assert "--pretrained" in printed


def test_quickstart_and_roadmap_document_resume():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--resume" in train_section
    assert "optimizer" in train_section
    assert "Adam" in train_section
    assert "--pretrained" in train_section
    assert "--no-pretrained" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M25. Optional resume of training from a train.py checkpoint" in roadmap
    assert (
        "[#49](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/49)"
        in roadmap
    )
    assert "M25" in roadmap.split("\n", 3)[2]
