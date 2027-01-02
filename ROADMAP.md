# Roadmap

Milestones M1–M10, M12, M13, M14, M15, M16, M17, M18, M19, M20, M21, M22, M23, M24, M25, M26, M27, and M28 are in this repository. Each entry links the milestone to the GitHub issue that named it. The text restates files and limits this tree already documents. It does not add a loss, an overlap score, a pixel share, an image count, a contact, or a license.

## Shipped

### M1. Runnable train, eval, and inference on the sample pairs

[#1](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/1) — [M1] Runnable train, eval, and inference on the sample pairs

`requirements.txt`, `train.py`, `evaluate.py`, and `predict.py` are the CPU path for the five sample pairs under `dataset/images` and `dataset/annotations`. [`docs/quickstart.md`](docs/quickstart.md) lists the install and those commands. A checkpoint trained on these five pairs shows that the path runs. The loss `train.py` prints is the training objective on the files it was given.

### M2. Honest README: model gap and the "a a" typo

[#2](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/2) — [M2] Honest README: model gap and the "a a" typo

[`README.md`](README.md) states that the project write-up describes a dual-attention bi-directional Conv-LSTM U-Net, and that the abstract describes a multi-scale attention U-Net with dual (channel and spatial) attention. It states that `Model/model.py` is a ResNet18-UNet with 1x1 projections, bilinear upsampling, and skip concatenations, and that this file has no dual-attention block, no Conv-LSTM, and no bidirectional module. The README lists the five sample pairs shipped here. It records that the write-up names a 12,000-image collection, and that this repository stores no training log, disease-stage score, robot record, checkpoint, or experimental metric for that description.

### M3. Pytest smoke tests and GitHub Actions CI

[#3](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/3) — [M3] Pytest smoke tests and GitHub Actions CI

[`CONTRIBUTING.md`](CONTRIBUTING.md) records that [`.github/workflows/smoke.yml`](.github/workflows/smoke.yml) uses Python 3.12, installs the CPU stack plus `requirements-dev.txt`, and runs `python -m pytest`. A passing run means the tests in `tests/` finished. It is not a measured accuracy, Dice, or IoU.

### M4. Disease-severity scoring from predicted masks

[#4](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/4) — [M4] Disease-severity scoring from predicted masks

`severity.py` reads the mask PNGs written by `predict.py`. For each file, and for the batch, it prints the share of pixels whose selected channel is greater than 0. `--diseased-channel` is required because the shipped annotations do not name a diseased color. [`README.md`](README.md) states that this number is not a published disease-stage scale. The same definition is in [`docs/quickstart.md`](docs/quickstart.md).

### M5. Dataset card for the shipped samples and the 12k SDSU set

[#5](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/5) — [M5] Dataset card for the shipped samples and the 12k SDSU set

[`dataset/DATASET_CARD.md`](dataset/DATASET_CARD.md) records the five pairs, their file layout, the measured JPEG and PNG format, and the mask pixel values. It states that the 12,000-image collection described in [`dataset/README.md`](dataset/README.md) is not in this repository. Contact, request, license, and data-use lines on that card are blank. See [Open next steps](#open-next-steps).

### M6. Small Streamlit or FastAPI demo for field techs

[#6](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/6) — [M6] Small Streamlit or FastAPI demo for field techs

`streamlit_app.py` is a local page for one field image. The command that starts it is `streamlit run streamlit_app.py`. The page loads a checkpoint written by `train.py`, runs that file through the `predict.py` path, and scores the mask with `severity.py`. [`README.md`](README.md) calls it a research demo, not a diagnostic tool, and states that it does not report accuracy, Dice, or IoU, and that it does not turn the pixel share into a disease stage. Public hosting is out of scope. `requirements-demo.txt` is optional, and the smoke-test workflow does not install it.

### M7. Optional training-time augmentation (flips, rotations, color jitter)

[#13](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/13) — [M7] Optional training-time augmentation (flips, rotations, color jitter)

`--augment` on `train.py` is off unless you pass it. With the flag, each training sample can be flipped horizontally, flipped vertically, and rotated by 0, 90, 180, or 270 degrees. The image and the mask use the same nearest-neighbor index map. Color jitter then changes brightness, contrast, saturation, and hue on the image only. `predict.py` and `evaluate.py` do not take the flag. [`README.md`](README.md) states that this repository does not include a measured comparison of the training loss, or of overlap from `evaluate.py`, with and without `--augment`.

### M8. Selectable backbone via a small model registry

[#15](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/15) — [M8] Selectable backbone via a small model registry

`train.py`, `evaluate.py`, and `predict.py` accept `--model`. The names registered in `Model/model.py` are `resnet18` and `resnet34`. The default is `resnet18`. [`README.md`](README.md) states that this repository does not include a measured comparison of these encoders.

### M9. Quickstart docs for the full train-to-demo workflow

[#17](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/17) — [M9] Quickstart docs for the full train-to-demo workflow

[`docs/quickstart.md`](docs/quickstart.md) is the command sequence from a fresh clone through train, evaluate, predict, severity, and the local demo on the five sample pairs. It documents `--model`, `--augment`, severity scoring, and troubleshooting for a CPU-only install and `--no-pretrained`. It names the fields those commands print and leaves the numeric loss, overlap, and pixel share from a run unquoted. [`README.md`](README.md) links that guide.

### M10. CONTRIBUTING.md: dev setup, running tests, and honest-reporting rules

[#19](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/19) — [M10] CONTRIBUTING.md: dev setup, running tests, and honest-reporting rules

[`CONTRIBUTING.md`](CONTRIBUTING.md) covers the CPU development install, `python -m pytest`, one change per pull request, and the rule against invented results, metrics, or dataset claims. It points at the dataset-card blanks and says to leave them blank. [`README.md`](README.md) links that guide.

### M12. Optional mask overlay images from predict.py

[#23](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/23) — [M12] Optional mask overlay images from predict.py

`predict.py` accepts `--overlay-dir`. When it is set, the command also writes one PNG per field image, named `<stem>_overlay.png`, that draws the predicted mask on the input image at the square size the command ran. The blend uses a fixed opacity of 0.45 and tints a pixel only where a predicted mask channel is positive. It does not label a channel as diseased. Without the flag, the command writes the same mask PNGs as before. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M13. Optional CSV output from severity.py

[#25](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/25) — [M13] Optional CSV output from severity.py

`severity.py` accepts `--csv`. When the flag is set, the command also writes the per-mask rows and the batch row to that path. The columns are `name`, `diseased_channel`, `diseased_pixels`, `total_pixels`, and `severity`. The batch row is named `batch` and uses the pooled share. Without the flag, the command prints the same report and writes no file. `--diseased-channel` stays required. The file does not label a channel as diseased. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M14. Download the overlay PNG from the Streamlit demo

[#27](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/27) — [M14] Download the overlay PNG from the Streamlit demo

`streamlit_app.py` offers a "Download overlay PNG" button next to "Download mask PNG". The file name is the image stem plus `_overlay.png`. The PNG is the overlay shown on the page, blended with the page's Overlay strength. It uses the same RGB PNG encoding as the mask download. The overlay tints every positive mask channel and does not label a channel as diseased. The mask download, the pixel share, the overlay blend, and the report are unchanged. [`docs/quickstart.md`](docs/quickstart.md) documents the button.

### M15. Download the severity CSV from the Streamlit demo

[#29](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/29) — [M15] Download the severity CSV from the Streamlit demo

`streamlit_app.py` offers a "Download severity CSV" button next to "Download mask PNG" and "Download overlay PNG". The file name is the image stem plus `_severity.csv`. The file has one row for the image shown on the page, and `name` is that image's file name. The columns are `name`, `diseased_channel`, `diseased_pixels`, `total_pixels`, and `severity`, with `severity` written to four decimal places, the same columns and formatting as `severity.py --csv`. The file does not label a channel as diseased, and the pixel share is not a published disease-stage scale. The mask download, the overlay download, the pixel share, the overlay blend, and the report are unchanged. [`docs/quickstart.md`](docs/quickstart.md) documents the button.

### M16. Optional CSV output from evaluate.py

[#31](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/31) — [M16] Optional CSV output from evaluate.py

`evaluate.py` accepts `--csv`. When the flag is set, the command also writes one row per mask channel to that path, in channel order. The columns are `channel`, `files`, `size`, `threshold`, `model`, `mask_pixels`, `predicted_pixels`, `dice`, and `iou`. `dice` and `iou` use the same four-decimal text the command prints, or `n/a` when the denominator is 0. `files`, `size`, `threshold`, and `model` repeat the values from the printed files line. Without the flag, the command prints the same report and writes no file. The file does not add a metric the command does not already print. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M17. Optional CSV output from train.py

[#33](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/33) — [M17] Optional CSV output from train.py

`train.py` accepts `--csv`. When the flag is set, the command also writes one row per epoch to that path, in epoch order, after training finishes. The columns are `epoch`, `epochs`, `mean_loss`, `files`, `size`, `model`, `pretrained_encoder`, and `augment`. `mean_loss` uses the same six-decimal text the command prints. `files`, `size`, and `model` repeat the values from the printed `training files:` and `device: ... size: ... model: ...` lines. `pretrained_encoder` is the boolean printed as `pretrained_encoder:`. `augment` is true only when `--augment` was passed. Without the flag, the command prints the same lines and writes no CSV file. The file records this run's mean training objective on the files it was given. It is not a validation score, an accuracy, or a benchmark result. The file does not add a metric the command does not already print. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M18. Optional CSV output from predict.py

[#35](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/35) — [M18] Optional CSV output from predict.py

`predict.py` accepts `--csv`. When the flag is set, the command also writes one row per input image to that path, in processing order, after the run finishes. The columns are `image`, `mask`, `overlay`, `size`, `threshold`, and `model`. `image` is the input image file name. `mask` is the mask path printed on the `wrote` line. `overlay` is the overlay path printed when `--overlay-dir` is set, and empty otherwise. `size` and `model` repeat the values from the printed `images: ... size: ... device: ... model: ...` line. `threshold` is the `--threshold` the run used. Without the flag, the command prints the same lines, writes the same mask PNGs, and writes no CSV file. The file does not add a pixel count, a severity, an accuracy, Dice, IoU, or any other metric the command does not already print. It does not label a channel as diseased. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M19. Let predict.py --images accept one image file

[#37](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/37) — [M19] Let predict.py --images accept one image file

`predict.py --images` accepts a directory, as it did before, or one image file. Supported suffixes, case-insensitive, are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, and `.tiff`. A directory still lists those files, sorted by name, and predicts each one. One file writes `<stem>_pred.png`, and `<stem>_overlay.png` when `--overlay-dir` is set, with the same names the directory path uses. An existing file with any other suffix stops with an error that names the path. A missing path stops with an error that names the path. `--overlay-dir` and `--csv` keep working for a single file. The CSV, when requested, has one row for that image, with the same columns as before: `image`, `mask`, `overlay`, `size`, `threshold`, and `model`. The command does not add a pixel count, a severity, an accuracy, Dice, IoU, or any other metric it does not already print. It does not label a channel as diseased. [`docs/quickstart.md`](docs/quickstart.md) documents the single-file form.

### M20. Let severity.py --masks accept one mask PNG

[#39](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/39) — [M20] Let severity.py --masks accept one mask PNG

`severity.py --masks` accepts a directory, as it did before, or one mask PNG. The suffix `.png` is case-insensitive. A directory still lists mask PNGs, sorted by name, scores each one, and prints the batch row. One file is scored on its own and prints the same report shape, including the batch row, which for one file is that file's own share. An existing file with any other suffix stops with an error that names the path. A missing path stops with an error that names the path. `--csv` keeps working for a single file. The CSV, when requested, has the per-mask row and the batch row, with the same columns as before: `name`, `diseased_channel`, `diseased_pixels`, `total_pixels`, and `severity`. `--diseased-channel` stays required. The command does not label a channel as diseased, and it does not turn the pixel share into a published disease-stage scale. It does not add an accuracy, Dice, IoU, or any other metric it does not already print. [`docs/quickstart.md`](docs/quickstart.md) documents the single-file form.

### M21. Let evaluate.py compare one image with its paired mask

[#41](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/41) — [M21] Let evaluate.py compare one image with its paired mask

`evaluate.py` accepts directories for `--images` and `--masks`, as it did before, and still pairs those files by image id and `--mask-suffix` (default `_mask`). `--images` also accepts one image file. `--masks` accepts one mask file, or a directory when `--images` is one file. Supported image suffixes, case-insensitive, are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, and `.tiff`. A mask file must use a suffix the current loader can read for the sample masks. One named pair uses the mask file the caller named and does not search elsewhere. One image file and a mask directory find `<image-stem><mask-suffix>.*`. If none or more than one mask matches, the command stops with an error that names the image id and the matches. A directory of images with one mask file stops with an error that names both paths. An existing file with an unsupported suffix stops with an error that names the path. A missing path stops with an error that names the path. `--csv` keeps working for a single pair. The CSV, when requested, has one row per mask channel, `files` is 1, and the columns stay `channel`, `files`, `size`, `threshold`, `model`, `mask_pixels`, `predicted_pixels`, `dice`, and `iou`. The command does not add a metric it does not already print. It does not label a channel as diseased. [`docs/quickstart.md`](docs/quickstart.md) documents the single-pair form.

### M22. Optional validation loss during training

[#43](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/43) — [M22] Optional validation loss during training

`train.py` accepts optional `--val-images` and `--val-masks`. Both default to unset. If neither is set, the command keeps the current printed lines, checkpoint, and `--csv` columns (`epoch`, `epochs`, `mean_loss`, `files`, `size`, `model`, `pretrained_encoder`, `augment`). If only one of the two flags is set, the command stops with an error that names the missing flag. If both are set, each must be an existing directory. A missing path stops with an error that names the path. Validation files are paired with the same `--mask-suffix` rule as training (default `_mask`). After each training epoch, the command evaluates the model on the validation pairs with no gradient update and without `--augment`, and prints `val_loss` for that epoch in the same six-decimal style as `mean_loss`. `val_loss` is the mean `BCEWithLogitsLoss` on the validation files. It is not an accuracy, Dice, IoU, or a benchmark result. When the validation directories are set and `--csv` is set, the file adds a `val_loss` column after `mean_loss`. When the validation directories are not set, the CSV columns stay unchanged. The command does not split the five sample pairs. Reusing the shipped sample folders as validation directories only shows that the path runs. That reuse is not a held-out result. [`docs/quickstart.md`](docs/quickstart.md) documents the flags.

### M23. Optional checkpoint from the lowest validation loss

[#45](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/45) — [M23] Optional checkpoint from the lowest validation loss

`train.py` accepts optional `--save-best PATH`. Default is unset. If the flag is unset, the command keeps the current printed lines, the final checkpoint at `--output`, and the `--csv` columns. If `--save-best` is set and either `--val-images` or `--val-masks` is unset, the command stops with an error that says `--save-best` requires both validation directories. If `--save-best` is set and both validation directories are set, after each epoch the command compares that epoch's `val_loss` with the lowest `val_loss` seen so far. When the current `val_loss` is strictly lower, it saves that epoch's model weights to `PATH`, using the same checkpoint format as `--output`. If a later epoch ties the lowest `val_loss`, the earlier epoch's checkpoint is kept. `--output` still receives the weights from the final epoch. If `--save-best` resolves to the same path as `--output`, the command stops with an error that names both flags. After training, when `--save-best` was used, the command prints one line naming the epoch whose weights were saved to `PATH`. `val_loss` remains the mean `BCEWithLogitsLoss` on the validation files. It is not an accuracy, Dice, IoU, or a benchmark result. The command does not split the five sample pairs. Reusing the shipped sample folders as validation directories only shows that the path runs. That reuse is not a held-out result. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M24. Optional early stopping on validation loss

[#47](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/47) — [M24] Optional early stopping on validation loss

`train.py` accepts optional `--early-stopping-patience N`. Default is unset. If the flag is unset, the command keeps the current printed lines, checkpoints, `--csv` columns, and the requested number of epochs. `N` must be an integer greater than or equal to 1. A smaller or non-integer value stops with an error that names the flag. If `--early-stopping-patience` is set and either `--val-images` or `--val-masks` is unset, the command stops with an error that says `--early-stopping-patience` requires both validation directories. If the flag is set and both validation directories are set, after each epoch the command compares that epoch's `val_loss` with the lowest `val_loss` seen so far, using the same strict comparison `--save-best` uses: a later tie is not an improvement, and the earlier epoch stays the best. Consecutive epochs whose `val_loss` is not strictly lower than the best so far increment a count. A strictly lower epoch resets that count. Training stops when that count reaches `N`, or when `--epochs` is reached, whichever comes first. The command does not start another epoch after the stop. `--output` receives the weights from the last epoch that actually ran. If `--save-best` is also set, it still keeps the checkpoint from the epoch with the lowest validation loss, and the existing line naming that epoch is still printed. When training stops because the patience count reached `N`, the command prints one line naming the last epoch that ran and the patience value. When training reaches `--epochs` without that stop, it does not print that line. `val_loss` remains the mean `BCEWithLogitsLoss` on the validation files. It is not an accuracy, Dice, IoU, or a benchmark result. The command does not split the five sample pairs. Reusing the shipped sample folders as validation directories only shows that the path runs. That reuse is not a held-out result. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M25. Optional resume of training from a train.py checkpoint

[#49](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/49) — [M25] Optional resume of training from a train.py checkpoint

`train.py` accepts optional `--resume PATH`. Default is unset. If the flag is unset, the command keeps the current model initialization, printed lines, checkpoints, `--csv` columns, and epoch count. If `PATH` is missing, or the file is not a checkpoint written by `train.py` (a dict with `model_state_dict`), the command stops with an error that names `--resume` and the path. When `--resume` is set, the command loads `model_state_dict` from that checkpoint into the model before the first epoch. The checkpoint stores model weights. It does not store optimizer state, so Adam starts with a fresh optimizer state. The loaded weights already include whatever encoder initialization the earlier run used. The command does not download or apply ImageNet-1K encoder weights. If `--pretrained` is also passed, the command stops with an error that says `--resume` already supplies the weights and `--pretrained` cannot be combined with it. `--no-pretrained` may be passed with `--resume`; it does not change the loaded weights. If the checkpoint records a `backbone`, and that backbone differs from `--model`, the command stops with an error that names both backbones. If the checkpoint does not record a backbone, it is treated as `resnet18`. If the checkpoint records `n_class`, and it differs from the channel count of the training masks, the command stops with an error that names both counts. If the checkpoint records `image_size`, and `--size` was passed and differs from that stored size, the command stops with an error that names both sizes. If `--size` was not passed, the command uses the stored `image_size` when the checkpoint records one. If it records none, the current `--size` default is kept. `--epochs` is the number of epochs this run trains. After training, `--output` receives the weights from the last epoch that ran in this run, in the same checkpoint format as before. `--save-best`, `--early-stopping-patience`, `--augment`, and `--csv` keep their current rules. When `--resume` is set, the command prints one line naming the resume path. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M26. Optional optimizer state for resuming train.py

[#51](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/51) — [M26] Optional optimizer state for resuming train.py

`train.py` accepts optional `--save-optimizer`. Default is unset. When the flag is unset, `--output` and `--save-best` are written exactly as today, with no optimizer state. When `--save-optimizer` is set, `--output` and, if `--save-best` is set, the best-validation checkpoint also store `optimizer_state_dict` from Adam at the moment that file is written. `--save-best` still requires both validation directories and still keeps its current rules. `train.py` also accepts optional `--resume-optimizer`. Default is unset. It is valid only together with `--resume`. If `--resume-optimizer` is passed without `--resume`, the command stops with an error that names both flags. When `--resume` is set and `--resume-optimizer` is unset, the command keeps the current resume behavior: it loads model weights, and Adam starts with a fresh optimizer state. When both `--resume` and `--resume-optimizer` are set, the command loads `model_state_dict` as `--resume` already does, then loads `optimizer_state_dict` into Adam before the first epoch. If that checkpoint has no `optimizer_state_dict`, the command stops with an error that names `--resume-optimizer` and the path. The existing `--resume` checks stay. `--epochs` is still the number of epochs this run trains. When `--save-optimizer` is set, the command prints one line naming that optimizer state was saved. When `--resume-optimizer` succeeds, the command prints one line naming that optimizer state was restored. Those lines are not printed when the flags are unset. `evaluate.py`, `predict.py`, `severity.py`, and the Streamlit demo still load checkpoints written with or without the new key. [`docs/quickstart.md`](docs/quickstart.md) documents the flags.

### M27. Optional periodic checkpoints from train.py

[#53](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/53) — [M27] Optional periodic checkpoints from train.py

`train.py` accepts optional `--save-every N`. Default is unset. If the flag is unset, the command keeps the current printed lines, checkpoints, `--csv` columns, and files. `N` must be an integer greater than or equal to 1. A smaller or non-integer value stops with an error that names the flag. When `--save-every N` is set, after each epoch of this run whose 1-based epoch number is divisible by `N`, the command writes that epoch's weights next to `--output`. If `--output` is `DIR/STEM.SUFFIX`, the file for epoch `E` is `DIR/STEM_epochE.SUFFIX`. If `--output` has no suffix, the file is `DIR/STEM_epochE`. `E` is the epoch number within this run, starting at 1. It is not a cumulative count across `--resume`. The periodic file uses the same checkpoint format as `--output` at that moment, including `epochs_trained` set to that epoch. If `--save-optimizer` is also set, the periodic file also stores `optimizer_state_dict` from Adam at the moment that file is written. If `--save-optimizer` is unset, the periodic file does not store optimizer state. `--output` is still written after the last epoch that ran. `--save-best` keeps its current rules. The `_epochE` name cannot resolve to `--output`. If a periodic path would resolve to the same path as `--save-best`, the command stops before training with an error that names the colliding paths. Older periodic files are not deleted. The command prints one line for each periodic checkpoint, naming the epoch and the path. That line is not printed when the flag is unset. `--resume`, `--resume-optimizer`, `--early-stopping-patience`, `--augment`, and `--csv` keep their current rules. If early stopping ends the run on an epoch that is not divisible by `N`, the command does not write an extra periodic file for that last epoch; `--output` still receives the last epoch that ran. `evaluate.py`, `predict.py`, `severity.py`, and the Streamlit demo still load a periodic file in the same checkpoint format as `--output`. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

### M28. Optional seed recorded in train.py checkpoints

[#55](https://github.com/gbazad93/Large-scale-FHB-Disease-segmentation/issues/55) — [M28] Optional seed recorded in train.py checkpoints

`train.py` accepts optional `--save-seed`. Default is unset. When the flag is unset, the command keeps the current printed lines, checkpoints, `--csv` columns, and files. `--seed` still seeds Python `random`, NumPy, and PyTorch, including the data-loader generators. The default `--seed` stays 0. `--save-seed` does not change how `--seed` seeds the run, and it does not add a new seed default. When `--save-seed` is set, `--output` and any `--save-best` or `--save-every` checkpoint written by this run also store `seed` equal to the integer `--seed` this run used. When the flag is unset, those checkpoints do not contain a `seed` key. When `--save-seed` is set, the command prints one line `seed: <N>` naming that integer. That line is not printed when the flag is unset. `--resume` does not restore a seed from the checkpoint, and storing the seed does not change the seed of a resumed run. `--resume`, `--resume-optimizer`, `--save-optimizer`, `--save-every`, `--save-best`, `--early-stopping-patience`, `--augment`, and `--csv` keep their current rules. `evaluate.py`, `predict.py`, `severity.py`, and the Streamlit demo still load a checkpoint written with `--save-seed`. [`docs/quickstart.md`](docs/quickstart.md) documents the flag.

## Open next steps

### Dataset access, contact, and license

Bobby fills the blanks in [`dataset/DATASET_CARD.md`](dataset/DATASET_CARD.md), under "Requesting the full set" and "TODO for the repository owner":

- [ ] Who to contact, and the contact method to publish
- [ ] Request form or request URL, if there is one
- [ ] License for the photographs and the annotation masks
- [ ] Data-use agreement, if one is required

The card states that no file in this repository gives a contact address, request form, download URL, or data-use agreement for the 12,000-image collection. [`CONTRIBUTING.md`](CONTRIBUTING.md) tells contributors to leave those blanks empty. The root [`LICENSE`](LICENSE) is the MIT License, copyright (c) 2026 Bobby Azad, for the software and associated documentation files. The dataset card records that this text does not say the grant covers the photographs or the annotation masks.
