"""Optional periodic checkpoints from train.py.

These tests run ``train.main`` for a short CPU run with ``--no-pretrained``.
They check that the default path writes ``--output`` and no ``_epoch``
checkpoint beside it, that ``--save-every 0`` and a non-integer fail and
name the flag, that ``--save-every 1`` on a 2-epoch run writes the epoch-1
and epoch-2 files and still writes ``--output``, that ``--save-every 2``
on a 2-epoch run writes the epoch-2 file and does not write an epoch-1
file, that a periodic file can be loaded by ``evaluate.py``, and that a
periodic file stores ``optimizer_state_dict`` only when
``--save-optimizer`` is set.

The ``_epochE`` name cannot resolve to ``--output``, so these tests do
not invent a collision with ``--output``. A ``--save-best`` path that
uses the periodic name is rejected.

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
CHECKPOINT_KEYS_WITH_OPTIMIZER = CHECKPOINT_KEYS | {"optimizer_state_dict"}


def train_args(
    output,
    epochs=EPOCHS,
    save_every=None,
    save_optimizer=False,
    val_images=None,
    val_masks=None,
    save_best=None,
    patience=None,
    resume=None,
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
    if save_every is not None:
        argv.extend(["--save-every", str(save_every)])
    if save_optimizer:
        argv.append("--save-optimizer")
    if val_images is not None:
        argv.extend(["--val-images", str(val_images)])
    if val_masks is not None:
        argv.extend(["--val-masks", str(val_masks)])
    if save_best is not None:
        argv.extend(["--save-best", str(save_best)])
    if patience is not None:
        argv.extend(["--early-stopping-patience", str(patience)])
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    return argv


def written_names(directory):
    return sorted(path.name for path in directory.rglob("*") if path.is_file())


def periodic_lines(printed):
    return [
        line
        for line in printed.splitlines()
        if line.startswith("saved epoch ") and " checkpoint to " in line
    ]


def test_save_every_flag_defaults_to_unset():
    assert train.parse_args([]).save_every is None


def test_periodic_path_uses_stem_epoch_and_suffix():
    assert train.periodic_checkpoint_path("checkpoints/run.pt", 2) == Path(
        "checkpoints/run_epoch2.pt"
    )
    assert train.periodic_checkpoint_path("checkpoints/run", 2) == Path(
        "checkpoints/run_epoch2"
    )


def test_periodic_name_cannot_equal_output():
    output = Path("checkpoints/run.pt")
    for epoch in (1, 2, 10):
        periodic = train.periodic_checkpoint_path(output, epoch)
        assert periodic != output
        assert periodic.name != output.name


def test_default_path_writes_output_and_no_epoch_checkpoint(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint))
    assert code == 0
    printed = capsys.readouterr().out
    assert "training files:" in printed
    assert printed.count("mean_loss ") == EPOCHS
    assert f"wrote {checkpoint}" in printed
    assert periodic_lines(printed) == []
    assert checkpoint.is_file()
    assert written_names(tmp_path) == ["run.pt"]
    assert not (tmp_path / "run_epoch1.pt").exists()
    assert not (tmp_path / "run_epoch2.pt").exists()


def test_save_every_zero_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    with pytest.raises(SystemExit, match="--save-every") as exc:
        train.main(train_args(checkpoint, save_every=0))
    assert "--save-every" in str(exc.value)
    assert exc.value.code != 0
    assert not checkpoint.exists()
    assert written_names(tmp_path) == []


def test_non_integer_save_every_fails(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    argv = train_args(checkpoint)
    argv.extend(["--save-every", "1.5"])
    with pytest.raises(SystemExit) as exc:
        train.main(argv)
    captured = capsys.readouterr()
    assert "--save-every" in captured.err
    assert exc.value.code != 0
    assert not checkpoint.exists()
    assert written_names(tmp_path) == []


def test_save_every_one_writes_each_epoch_and_output(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    epoch1 = tmp_path / "run_epoch1.pt"
    epoch2 = tmp_path / "run_epoch2.pt"
    code = train.main(train_args(checkpoint, save_every=1))
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    assert epoch1.is_file()
    assert epoch2.is_file()
    assert written_names(tmp_path) == [
        "run.pt",
        "run_epoch1.pt",
        "run_epoch2.pt",
    ]
    assert f"saved epoch 1 checkpoint to {epoch1}" in printed
    assert f"saved epoch 2 checkpoint to {epoch2}" in printed
    assert f"wrote {checkpoint}" in printed
    assert printed.count("saved epoch ") == EPOCHS

    output_payload = load_checkpoint(checkpoint, torch.device("cpu"))
    epoch1_payload = load_checkpoint(epoch1, torch.device("cpu"))
    epoch2_payload = load_checkpoint(epoch2, torch.device("cpu"))
    assert set(output_payload) == CHECKPOINT_KEYS
    assert set(epoch1_payload) == CHECKPOINT_KEYS
    assert set(epoch2_payload) == CHECKPOINT_KEYS
    assert int(output_payload["epochs_trained"]) == EPOCHS
    assert int(epoch1_payload["epochs_trained"]) == 1
    assert int(epoch2_payload["epochs_trained"]) == 2
    for key, tensor in output_payload["model_state_dict"].items():
        assert torch.equal(tensor, epoch2_payload["model_state_dict"][key])
    assert any(
        not torch.equal(
            epoch1_payload["model_state_dict"][key],
            epoch2_payload["model_state_dict"][key],
        )
        for key in epoch1_payload["model_state_dict"]
    )


def test_save_every_two_writes_epoch_two_only(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    epoch1 = tmp_path / "run_epoch1.pt"
    epoch2 = tmp_path / "run_epoch2.pt"
    code = train.main(train_args(checkpoint, save_every=2))
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    assert epoch2.is_file()
    assert not epoch1.exists()
    assert written_names(tmp_path) == ["run.pt", "run_epoch2.pt"]
    assert f"saved epoch 2 checkpoint to {epoch2}" in printed
    assert "saved epoch 1 checkpoint" not in printed
    assert f"wrote {checkpoint}" in printed
    payload = load_checkpoint(epoch2, torch.device("cpu"))
    assert int(payload["epochs_trained"]) == 2


def test_periodic_file_without_suffix_uses_stem_epoch(tmp_path, capsys):
    checkpoint = tmp_path / "run"
    epoch2 = tmp_path / "run_epoch2"
    code = train.main(train_args(checkpoint, save_every=2))
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    assert epoch2.is_file()
    assert not (tmp_path / "run_epoch1").exists()
    assert f"saved epoch 2 checkpoint to {epoch2}" in printed
    assert f"wrote {checkpoint}" in printed


def test_evaluate_loads_periodic_checkpoint(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    epoch1 = tmp_path / "run_epoch1.pt"
    code = train.main(train_args(checkpoint, save_every=1))
    assert code == 0
    capsys.readouterr()
    assert epoch1.is_file()
    code = evaluate.main(
        [
            "--checkpoint",
            str(epoch1),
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


def test_periodic_file_stores_optimizer_state_only_when_requested(
    tmp_path, capsys
):
    without_optimizer = tmp_path / "plain" / "run.pt"
    with_optimizer = tmp_path / "opt" / "run.pt"
    code = train.main(train_args(without_optimizer, save_every=2))
    assert code == 0
    capsys.readouterr()
    plain_periodic = without_optimizer.with_name("run_epoch2.pt")
    plain_payload = load_checkpoint(plain_periodic, torch.device("cpu"))
    assert set(plain_payload) == CHECKPOINT_KEYS
    assert "optimizer_state_dict" not in plain_payload

    code = train.main(
        train_args(with_optimizer, save_every=2, save_optimizer=True)
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "saved optimizer state" in printed.splitlines()
    opt_periodic = with_optimizer.with_name("run_epoch2.pt")
    opt_payload = load_checkpoint(opt_periodic, torch.device("cpu"))
    output_payload = load_checkpoint(with_optimizer, torch.device("cpu"))
    assert set(opt_payload) == CHECKPOINT_KEYS_WITH_OPTIMIZER
    assert set(output_payload) == CHECKPOINT_KEYS_WITH_OPTIMIZER
    assert isinstance(opt_payload["optimizer_state_dict"], dict)
    assert "state" in opt_payload["optimizer_state_dict"]
    assert "param_groups" in opt_payload["optimizer_state_dict"]


def test_save_best_path_that_matches_periodic_name_fails(tmp_path):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "run_epoch2.pt"
    with pytest.raises(SystemExit, match="--save-every") as exc:
        train.main(
            train_args(
                checkpoint,
                save_every=2,
                val_images=IMAGES,
                val_masks=MASKS,
                save_best=best_path,
            )
        )
    message = str(exc.value)
    assert "--save-every" in message
    assert "--save-best" in message
    assert str(best_path.resolve()) in message
    assert exc.value.code != 0
    assert not checkpoint.exists()
    assert not best_path.exists()
    assert written_names(tmp_path) == []


def test_resume_uses_epoch_numbers_from_this_run(tmp_path, capsys):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    code = train.main(train_args(first, epochs=1))
    assert code == 0
    capsys.readouterr()
    code = train.main(
        train_args(second, epochs=2, save_every=1, resume=first)
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert (tmp_path / "second_epoch1.pt").is_file()
    assert (tmp_path / "second_epoch2.pt").is_file()
    assert not (tmp_path / "second_epoch3.pt").exists()
    epoch1_payload = load_checkpoint(
        tmp_path / "second_epoch1.pt", torch.device("cpu")
    )
    assert int(epoch1_payload["epochs_trained"]) == 1
    assert f"wrote {second}" in printed


def test_early_stop_does_not_write_extra_periodic_file(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            epochs=3,
            save_every=2,
            val_images=IMAGES,
            val_masks=MASKS,
            patience=1,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert checkpoint.is_file()
    last_epoch = int(
        load_checkpoint(checkpoint, torch.device("cpu"))["epochs_trained"]
    )
    assert last_epoch in {1, 2, 3}
    if last_epoch % 2 != 0:
        assert not (tmp_path / f"run_epoch{last_epoch}.pt").exists()
        assert f"saved epoch {last_epoch} checkpoint" not in printed
    if last_epoch >= 2:
        assert (tmp_path / "run_epoch2.pt").is_file()
    assert f"wrote {checkpoint}" in printed


def test_help_text_names_save_every(capsys):
    with pytest.raises(SystemExit) as exc:
        train.parse_args(["--help"])
    assert exc.value.code == 0
    printed = capsys.readouterr().out
    assert "--save-every" in printed
    assert "STEM_epochE" in printed


def test_quickstart_and_roadmap_document_save_every():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--save-every" in train_section
    assert "STEM_epochE" in train_section
    assert "--output" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M27. Optional periodic checkpoints from train.py" in roadmap
    assert (
        "[#53](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/53)"
        in roadmap
    )
    assert "M27" in roadmap.split("\n", 3)[2]
