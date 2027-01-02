"""Optional seed recorded in train.py checkpoints.

These tests run ``train.main`` for a short CPU run with ``--no-pretrained``.
They check that the default path writes a checkpoint with no ``seed`` key
and does not print a ``seed:`` line, that ``--save-seed`` stores the default
``--seed`` (0) in ``--output``, that ``--save-seed --seed 7`` stores 7 and
prints ``seed: 7``, that ``--save-seed`` with ``--save-every 1`` also stores
the seed in a periodic checkpoint, that ``--save-seed`` with
``--save-optimizer`` stores both ``seed`` and ``optimizer_state_dict``, and
that ``evaluate.py`` can load a checkpoint written with ``--save-seed``.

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
CHECKPOINT_KEYS_WITH_SEED = CHECKPOINT_KEYS | {"seed"}
CHECKPOINT_KEYS_WITH_SEED_AND_OPTIMIZER = CHECKPOINT_KEYS_WITH_SEED | {
    "optimizer_state_dict"
}


def train_args(
    output,
    epochs=EPOCHS,
    seed=None,
    save_seed=False,
    save_every=None,
    save_optimizer=False,
    resume=None,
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
        str(SIZE),
        "--batch-size",
        "1",
        "--no-pretrained",
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--output",
        str(output),
    ]
    if seed is not None:
        argv.extend(["--seed", str(seed)])
    if save_seed:
        argv.append("--save-seed")
    if save_every is not None:
        argv.extend(["--save-every", str(save_every)])
    if save_optimizer:
        argv.append("--save-optimizer")
    if resume is not None:
        argv.extend(["--resume", str(resume)])
    if val_images is not None:
        argv.extend(["--val-images", str(val_images)])
    if val_masks is not None:
        argv.extend(["--val-masks", str(val_masks)])
    if save_best is not None:
        argv.extend(["--save-best", str(save_best)])
    return argv


def seed_lines(printed):
    return [line for line in printed.splitlines() if line.startswith("seed:")]


def test_save_seed_flag_defaults_to_unset():
    args = train.parse_args([])
    assert args.save_seed is False
    assert args.seed == 0


def test_default_path_writes_checkpoint_without_seed(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint))
    assert code == 0
    printed = capsys.readouterr().out
    assert seed_lines(printed) == []
    assert "seed:" not in printed
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert set(payload) == CHECKPOINT_KEYS
    assert "seed" not in payload


def test_save_seed_stores_default_seed_zero_in_output(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint, save_seed=True))
    assert code == 0
    printed = capsys.readouterr().out
    assert "seed: 0" in printed.splitlines()
    assert printed.count("seed: 0") == 1
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert set(payload) == CHECKPOINT_KEYS_WITH_SEED
    assert payload["seed"] == 0
    assert isinstance(payload["seed"], int)


def test_save_seed_with_seed_seven_stores_seven_and_prints_line(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint, seed=7, save_seed=True))
    assert code == 0
    printed = capsys.readouterr().out
    assert "seed: 7" in printed.splitlines()
    assert printed.count("seed: 7") == 1
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert set(payload) == CHECKPOINT_KEYS_WITH_SEED
    assert payload["seed"] == 7
    assert isinstance(payload["seed"], int)


def test_save_seed_with_save_every_stores_seed_in_periodic_checkpoint(
    tmp_path, capsys
):
    checkpoint = tmp_path / "run.pt"
    epoch1 = tmp_path / "run_epoch1.pt"
    code = train.main(
        train_args(checkpoint, seed=7, save_seed=True, save_every=1)
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "seed: 7" in printed.splitlines()
    assert epoch1.is_file()
    output_payload = load_checkpoint(checkpoint, torch.device("cpu"))
    periodic_payload = load_checkpoint(epoch1, torch.device("cpu"))
    assert set(output_payload) == CHECKPOINT_KEYS_WITH_SEED
    assert set(periodic_payload) == CHECKPOINT_KEYS_WITH_SEED
    assert output_payload["seed"] == 7
    assert periodic_payload["seed"] == 7


def test_save_seed_with_save_optimizer_stores_seed_and_optimizer_state(
    tmp_path, capsys
):
    checkpoint = tmp_path / "run.pt"
    code = train.main(
        train_args(checkpoint, seed=7, save_seed=True, save_optimizer=True)
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "seed: 7" in printed.splitlines()
    assert "saved optimizer state" in printed.splitlines()
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert set(payload) == CHECKPOINT_KEYS_WITH_SEED_AND_OPTIMIZER
    assert payload["seed"] == 7
    assert "optimizer_state_dict" in payload
    assert isinstance(payload["optimizer_state_dict"], dict)
    assert "state" in payload["optimizer_state_dict"]
    assert "param_groups" in payload["optimizer_state_dict"]


def test_evaluate_loads_checkpoint_written_with_save_seed(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    code = train.main(train_args(checkpoint, save_seed=True))
    assert code == 0
    capsys.readouterr()
    payload = load_checkpoint(checkpoint, torch.device("cpu"))
    assert payload["seed"] == 0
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


def test_save_seed_also_stores_seed_in_save_best(tmp_path, capsys):
    checkpoint = tmp_path / "run.pt"
    best_path = tmp_path / "best.pt"
    # Reusing the shipped sample folders shows that the path runs.
    # It is not a held-out result.
    code = train.main(
        train_args(
            checkpoint,
            seed=7,
            save_seed=True,
            val_images=IMAGES,
            val_masks=MASKS,
            save_best=best_path,
        )
    )
    assert code == 0
    printed = capsys.readouterr().out
    assert "seed: 7" in printed.splitlines()
    output_payload = load_checkpoint(checkpoint, torch.device("cpu"))
    best_payload = load_checkpoint(best_path, torch.device("cpu"))
    assert set(output_payload) == CHECKPOINT_KEYS_WITH_SEED
    assert set(best_payload) == CHECKPOINT_KEYS_WITH_SEED
    assert output_payload["seed"] == 7
    assert best_payload["seed"] == 7


def test_resume_does_not_restore_seed_from_checkpoint(tmp_path, capsys):
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    code = train.main(train_args(first, seed=7, save_seed=True))
    assert code == 0
    capsys.readouterr()
    first_payload = load_checkpoint(first, torch.device("cpu"))
    assert first_payload["seed"] == 7

    code = train.main(train_args(second, resume=first, save_seed=True))
    assert code == 0
    printed = capsys.readouterr().out
    assert f"resume: {first}" in printed.splitlines()
    assert "seed: 0" in printed.splitlines()
    assert "seed: 7" not in printed.splitlines()
    second_payload = load_checkpoint(second, torch.device("cpu"))
    assert set(second_payload) == CHECKPOINT_KEYS_WITH_SEED
    assert second_payload["seed"] == 0


def test_help_text_names_save_seed(capsys):
    with pytest.raises(SystemExit) as exc:
        train.parse_args(["--help"])
    assert exc.value.code == 0
    printed = capsys.readouterr().out
    assert "--save-seed" in printed
    assert "--seed" in printed


def test_quickstart_and_roadmap_document_save_seed():
    quickstart = (REPO_ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
    train_section = quickstart.split("## 2. Train", 1)[1].split("## 3. Evaluate", 1)[0]
    assert "--save-seed" in train_section
    assert "--seed" in train_section
    assert "seed:" in train_section
    roadmap = (REPO_ROOT / "ROADMAP.md").read_text(encoding="utf-8")
    assert "### M28. Optional seed recorded in train.py checkpoints" in roadmap
    assert (
        "[#55](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/55)"
        in roadmap
    )
    assert "M28" in roadmap.split("\n", 3)[2]
