# Quickstart

Run these commands from the repository root. They use the five image and mask pairs in `dataset/`. File layout for those pairs is in [`dataset/DATASET_CARD.md`](../dataset/DATASET_CARD.md). That card also records that the larger collection named in the write-up is not in this repository.

A checkpoint trained on these five pairs only shows that the scripts run. The loss `train.py` prints is the training objective on the files it was given. This guide names the files those commands write and the fields they print, and it leaves the numeric loss, overlap, and pixel share from a run unquoted.

`checkpoints/` and `predictions/` are created by the commands below. Both directories are listed in `.gitignore`.

## 1. Install

The smoke-test workflow uses Python 3.12. CPU wheels are enough for these five pairs:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-demo.txt
```

`requirements.txt` is the runtime stack for `train.py`, `evaluate.py`, `predict.py`, and `severity.py`. `requirements-demo.txt` is the Streamlit page. The smoke-test workflow does not install it.

## 2. Train

```
python train.py --epochs 1 --size 128 --no-pretrained
```

`train.py` reads `dataset/images` and `dataset/annotations`. The sample masks use the default `--mask-suffix` `_mask`. `--size` is the square side passed to the dataset loader. It must be a positive multiple of 32. The script default is 256. `--epochs` defaults to 3. This command asks for one epoch at side 128.

`--model` defaults to `resnet18`. `--no-pretrained` leaves every weight random and does not download an encoder checkpoint. `--device` defaults to `cpu`.

The command prints the training file count, then device, size, epochs, batch size, model name, and whether the encoder was pretrained. It prints one `mean_loss` line per epoch. That value is the mean `BCEWithLogitsLoss` on these files for that epoch. It then prints the checkpoint path it wrote. Without `--csv`, it does not write a CSV file.

The checkpoint written is `checkpoints/sample_resnet18_unet.pt` (the default `--output`). `evaluate.py`, `predict.py`, and the demo load that file.

`--csv` is optional.

```
python train.py --epochs 1 --size 128 --no-pretrained --csv checkpoints/train.csv
```

With `--csv`, the command also writes one row per epoch to that path, in epoch order, after training finishes. The columns, in order, are `epoch`, `epochs`, `mean_loss`, `files`, `size`, `model`, `pretrained_encoder`, and `augment`. `mean_loss` uses six decimal places, the same text the command prints on the `epoch N/M  mean_loss ...` line. `files`, `size`, and `model` repeat the values from the printed `training files:` and `device: ... size: ... model: ...` lines. `pretrained_encoder` is the boolean printed as `pretrained_encoder:` (`True` or `False`). `augment` is `True` only when `--augment` was passed, and `False` otherwise. The parent directory of the path is created when it is missing. If the path cannot be written, the command stops with an error after those lines are printed, and the printed numbers stay as they are. The file records this run's mean training objective on the files it was given. It is not a validation score, an accuracy, or a benchmark result. The CSV does not add a metric the command does not already print.

`--val-images` and `--val-masks` are optional. Both default to unset. Omit both flags and the command keeps the printed lines, the checkpoint, and the `--csv` columns above. If only one of the two flags is set, the command stops with an error that names the missing flag. If both are set, each path must be an existing directory. A missing path stops with an error that names the path. Validation files are paired with the same `--mask-suffix` rule as training (default `_mask`). This command does not split the five sample pairs.

```
python train.py --epochs 1 --size 128 --no-pretrained --val-images dataset/images --val-masks dataset/annotations
```

After each training epoch, the command evaluates the model on the validation pairs with no gradient update and without `--augment`. It prints one `val_loss` value for that epoch, using six decimal places, the same text style as `mean_loss`. `val_loss` is the mean `BCEWithLogitsLoss` on the validation files for that epoch. It is not an accuracy, Dice, IoU, or a benchmark result. Pointing those flags at the shipped sample folders only shows that the path runs. Reusing the training files is not a held-out result.

When both validation directories are set and `--csv` is set, the file adds a `val_loss` column after `mean_loss`. The columns, in order, are then `epoch`, `epochs`, `mean_loss`, `val_loss`, `files`, `size`, `model`, `pretrained_encoder`, and `augment`. When the validation directories are not set, the CSV columns stay as listed above.

`--save-best` is optional. Default is unset. Omit the flag and the command keeps the printed lines, the final checkpoint at `--output`, and the `--csv` columns above. If `--save-best` is set and either `--val-images` or `--val-masks` is unset, the command stops with an error that says `--save-best` requires both validation directories. If `--save-best` resolves to the same path as `--output`, the command stops with an error that names both flags.

When `--save-best` is set and both validation directories are set, after each epoch the command compares that epoch's `val_loss` with the lowest `val_loss` seen so far. When the current `val_loss` is strictly lower, it saves that epoch's model weights to the `--save-best` path, using the same checkpoint format as `--output`. If a later epoch ties the lowest `val_loss`, the earlier epoch's checkpoint is kept. `--output` still receives the weights from the final epoch.

```
python train.py --epochs 1 --size 128 --no-pretrained --val-images dataset/images --val-masks dataset/annotations --output checkpoints/sample_resnet18_unet.pt --save-best checkpoints/sample_resnet18_unet_best.pt
```

After training, the command prints one line naming the epoch whose weights were saved to the `--save-best` path. `val_loss` remains the mean `BCEWithLogitsLoss` on the validation files. It is not an accuracy, Dice, IoU, or a benchmark result. Pointing the validation directories at the shipped sample folders only shows that the path runs. Reusing the training files is not a held-out result. This command does not split the five sample pairs.

`--early-stopping-patience` is optional. Default is unset. Omit the flag and the command keeps the printed lines, the checkpoints, the `--csv` columns, and the requested number of epochs. `N` must be an integer greater than or equal to 1. A smaller or non-integer value stops with an error that names the flag. If `--early-stopping-patience` is set and either `--val-images` or `--val-masks` is unset, the command stops with an error that says `--early-stopping-patience` requires both validation directories.

When `--early-stopping-patience` is set and both validation directories are set, after each epoch the command compares that epoch's `val_loss` with the lowest `val_loss` seen so far, using the same strict comparison `--save-best` uses: a later tie is not an improvement, and the earlier epoch stays the best. Consecutive epochs whose `val_loss` is not strictly lower than the best so far increment a count. A strictly lower epoch resets that count. Training stops when that count reaches `N`, or when `--epochs` is reached, whichever comes first. The command does not start another epoch after the stop. `--output` receives the weights from the last epoch that actually ran. If `--save-best` is also set, it still keeps the checkpoint from the epoch with the lowest validation loss, and the existing line naming that epoch is still printed. When training stops because the patience count reached `N`, the command prints one line naming the last epoch that ran and the patience value. When training reaches `--epochs` without that stop, it does not print that line.

```
python train.py --epochs 1 --size 128 --no-pretrained --val-images dataset/images --val-masks dataset/annotations --early-stopping-patience 1
```

`val_loss` remains the mean `BCEWithLogitsLoss` on the validation files. It is not an accuracy, Dice, IoU, or a benchmark result. Pointing the validation directories at the shipped sample folders only shows that the path runs. Reusing the training files is not a held-out result. This command does not split the five sample pairs.

`--resume` is optional. Default is unset. Omit the flag and the command keeps the current model initialization, printed lines, checkpoints, `--csv` columns, and epoch count. If `PATH` is missing, or the file is not a checkpoint written by `train.py` (a dict with `model_state_dict`), the command stops with an error that names `--resume` and the path.

When `--resume` is set, the command loads `model_state_dict` from that checkpoint into the model before the first epoch. Without `--resume-optimizer`, Adam starts with a fresh optimizer state. A resumed run without `--resume-optimizer` does not continue the previous optimizer trajectory. The loaded weights already include whatever encoder initialization the earlier run used. The command does not download or apply ImageNet-1K encoder weights. If `--pretrained` is also passed, the command stops with an error that says `--resume` already supplies the weights and `--pretrained` cannot be combined with it. `--no-pretrained` may be passed with `--resume`; it does not change the loaded weights.

If the checkpoint records a `backbone`, and that backbone differs from `--model`, the command stops with an error that names both backbones. If the checkpoint does not record a backbone, it is treated as `resnet18`, the same fallback `evaluate.py` and `predict.py` use. If the checkpoint records `n_class`, and it differs from the channel count of the training masks, the command stops with an error that names both counts. If the checkpoint records `image_size`, and `--size` was passed and differs from that stored size, the command stops with an error that names both sizes. If `--size` was not passed, the command uses the stored `image_size` when the checkpoint records one. If it records none, the current `--size` default is kept. `--epochs` is the number of epochs this run trains. The command does not add the checkpoint's `epochs_trained` to it, and it does not skip epochs already stored there.

After training, `--output` receives the weights from the last epoch that ran in this run, in the same checkpoint format as today. `--save-best`, `--early-stopping-patience`, `--augment`, and `--csv` keep their current rules. When `--resume` is set, the command prints one line naming the resume path. When it is unset, that line is not printed.

```
python train.py --epochs 1 --size 128 --no-pretrained --resume checkpoints/sample_resnet18_unet.pt --output checkpoints/sample_resnet18_unet_resumed.pt
```

`--save-optimizer` is optional. Default is unset. Omit the flag and `--output` and `--save-best` are written exactly as today, with no optimizer state. When `--save-optimizer` is set, `--output` and, if `--save-best` is set, the best-validation checkpoint also store `optimizer_state_dict` from Adam at the moment that file is written. `--save-best` still requires both validation directories and still keeps its current rules. When `--save-optimizer` is set, the command prints one line naming that optimizer state was saved. When the flag is unset, that line is not printed.

```
python train.py --epochs 1 --size 128 --no-pretrained --save-optimizer
```

`--resume-optimizer` is optional. Default is unset. It is valid only together with `--resume`. If `--resume-optimizer` is passed without `--resume`, the command stops with an error that names both flags. When `--resume` is set and `--resume-optimizer` is unset, the command keeps the current resume behavior: it loads model weights, and Adam starts with a fresh optimizer state. A checkpoint that contains `optimizer_state_dict` can still be resumed with `--resume` alone.

When both `--resume` and `--resume-optimizer` are set, the command loads `model_state_dict` as `--resume` already does, then loads `optimizer_state_dict` into Adam before the first epoch. If that checkpoint has no `optimizer_state_dict`, the command stops with an error that names `--resume-optimizer` and the path. The existing `--resume` checks stay: missing path, not a `train.py` checkpoint, explicit `--pretrained`, backbone mismatch, `n_class` mismatch, and `--size` mismatch. `--epochs` is still the number of epochs this run trains. When `--resume-optimizer` succeeds, the command prints one line naming that optimizer state was restored. When the flag is unset, that line is not printed. `evaluate.py`, `predict.py`, and the demo still load a checkpoint written with `--save-optimizer`.

```
python train.py --epochs 1 --size 128 --no-pretrained --save-optimizer --output checkpoints/sample_resnet18_unet_with_optimizer.pt
```

```
python train.py --epochs 1 --size 128 --no-pretrained --resume checkpoints/sample_resnet18_unet_with_optimizer.pt --resume-optimizer --output checkpoints/sample_resnet18_unet_resumed.pt
```

`--save-every` is optional. Default is unset. Omit the flag and the command keeps the current printed lines, checkpoints, `--csv` columns, and files. `N` must be an integer greater than or equal to 1. A smaller or non-integer value stops with an error that names the flag.

When `--save-every N` is set, after each epoch of this run whose 1-based epoch number is divisible by `N`, the command writes that epoch's weights next to `--output`. If `--output` is `DIR/STEM.SUFFIX`, the file for epoch `E` is `DIR/STEM_epochE.SUFFIX`. If `--output` has no suffix, the file is `DIR/STEM_epochE`. `E` is the epoch number within this run, starting at 1. It is not a cumulative count across `--resume`. The periodic file uses the same checkpoint format as `--output` at that moment, including `epochs_trained` set to that epoch. If `--save-optimizer` is also set, the periodic file also stores `optimizer_state_dict` from Adam at the moment that file is written. If `--save-optimizer` is unset, the periodic file does not store optimizer state. `--output` is still written after the last epoch that ran, in the same format as today. `--save-best` keeps its current rules. The `_epochE` name cannot resolve to `--output`. If a periodic path would resolve to the same path as `--save-best`, the command stops before training with an error that names the colliding paths. Older periodic files are not deleted. The command prints one line for each periodic checkpoint, naming the epoch and the path. That line is not printed when the flag is unset. `--resume`, `--resume-optimizer`, `--early-stopping-patience`, `--augment`, and `--csv` keep their current rules. If early stopping ends the run on an epoch that is not divisible by `N`, the command does not write an extra periodic file for that last epoch; `--output` still receives the last epoch that ran. `evaluate.py`, `predict.py`, and the demo load a periodic file the same way they load `--output`.

```
python train.py --epochs 2 --size 128 --no-pretrained --save-every 1 --output checkpoints/sample_resnet18_unet.pt
```

`--save-seed` is optional. Default is unset. Omit the flag and the command keeps the current printed lines, checkpoints, `--csv` columns, and files. `--seed` still seeds Python `random`, NumPy, and PyTorch, including the data-loader generators. The default `--seed` stays 0. `--save-seed` does not change how `--seed` seeds the run, and it does not add a new seed default.

When `--save-seed` is set, `--output` and any `--save-best` or `--save-every` checkpoint written by this run also store `"seed"` equal to the integer `--seed` this run used. When the flag is unset, those checkpoints do not contain a `seed` key. When `--save-seed` is set, the command prints one line `seed: <N>` naming that integer. That line is not printed when the flag is unset. `--resume` does not restore a seed from the checkpoint, and storing the seed does not change the seed of a resumed run. `--resume`, `--resume-optimizer`, `--save-optimizer`, `--save-every`, `--save-best`, `--early-stopping-patience`, `--augment`, and `--csv` keep their current rules. `evaluate.py`, `predict.py`, and the demo still load a checkpoint written with `--save-seed`.

```
python train.py --epochs 1 --size 128 --no-pretrained --save-seed
```

## 3. Evaluate

```
python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt
```

This compares the checkpoint with the paired masks in the default image and mask folders. It prints to the terminal. Without `--csv`, it does not write a file. The printout is a scope line, the file count, the square size, the threshold, the backbone name, `pixel_agreement`, and one line per channel with `mask_pixels`, `predicted_pixels`, `dice`, and `iou`. Those figures describe this run. Omit `--model` to use the backbone name stored in the checkpoint.

`--images` and `--masks` accept directories, as they did before. `--images` also accepts one image file. `--masks` accepts one mask file when `--images` is one file, or a directory of masks for that one image. Supported image suffixes, case-insensitive, are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, and `.tiff`. A mask file must use a suffix the current loader can read for the sample masks (`.png`, case-insensitive). Two directories still pair files by image id and `--mask-suffix` (default `_mask`). One image file and one mask file compare that named pair and do not search elsewhere. One image file and a mask directory find `<image-stem><mask-suffix>.*` in that directory. If none or more than one mask matches, the command stops with an error that names the image id and the matches. A directory of images with one mask file stops with an error that names both paths. An existing file with an unsupported suffix stops with an error that names the path. A missing path stops with an error that names the path.

One sample pair can be compared without copying either file into a folder:

```
python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --images dataset/images/CP1_4626.JPG --masks dataset/annotations/CP1_4626_mask.png
```

That run compares `dataset/images/CP1_4626.JPG` with `dataset/annotations/CP1_4626_mask.png` and prints the same overlap report shape as a directory run. The same image can also use the annotations directory:

```
python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --images dataset/images/CP1_4626.JPG --masks dataset/annotations
```

`--csv` keeps working for a single pair. With `--csv`, the file has one row per mask channel, `files` is 1, and the columns stay `channel`, `files`, `size`, `threshold`, `model`, `mask_pixels`, `predicted_pixels`, `dice`, and `iou`. The file records this run's overlap. It is not a benchmark result.

`--csv` is optional.

```
python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --csv predictions/evaluate.csv
```

With `--csv`, the command also writes one row per mask channel to that path, in channel order. The columns, in order, are `channel`, `files`, `size`, `threshold`, `model`, `mask_pixels`, `predicted_pixels`, `dice`, and `iou`. `dice` and `iou` use four decimal places, the same text the command prints, or `n/a` when the denominator is 0. `files`, `size`, `threshold`, and `model` repeat the values from the printed `files: ... size: ... threshold: ... model: ...` line. The parent directory of the path is created when it is missing. If the path cannot be written, the command stops with an error after the report is printed, and the printed numbers stay as they are. The file records this run's overlap on the given folders. It is not a benchmark result. The CSV does not add a metric the command does not already print.

## 4. Predict

```
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt
```

`--images` accepts a directory or one image file. The default is `dataset/images`. A directory lists supported images in that folder, sorted by name, and predicts each one. Supported suffixes, case-insensitive, are `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, and `.tiff`. One file writes the same `<stem>_pred.png` name the directory path uses. An existing file with any other suffix stops with an error that names the path. A missing path stops with an error that names the path.

This writes one PNG per field image into `predictions/` (the default `--output-dir`). On the five sample photographs the files are:

- `predictions/CP1_4626_pred.png`
- `predictions/CP1_4627_pred.png`
- `predictions/CP1_4628_pred.png`
- `predictions/CP1_4629_pred.png`
- `predictions/CP1_4630_pred.png`

Each PNG has three channels at the square size stored in the checkpoint. Channel 0 is red, channel 1 is green, and channel 2 is blue. A channel is 255 where the sigmoid is at least `--threshold` (default 0.5) and 0 otherwise. The command prints each path it writes. It loads the checkpoint tensors and does not download encoder weights. Without `--csv`, it does not write a CSV file.

One sample photograph can be predicted without copying it into a folder:

```
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --images dataset/images/CP1_4626.JPG
```

That run writes `predictions/CP1_4626_pred.png`. `--overlay-dir` and `--csv` keep working for a single file. With `--overlay-dir`, the overlay name is the image stem plus `_overlay.png`. With `--csv`, the file has one row for that image, and the columns stay `image`, `mask`, `overlay`, `size`, `threshold`, and `model`.

`--overlay-dir` is optional. Omit it and this command writes only the mask PNGs above.

```
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --overlay-dir predictions/overlays
```

With `--overlay-dir`, the command also writes one PNG per field image into that directory. The file name is the image stem plus `_overlay.png`. On the five sample photographs the files are:

- `predictions/overlays/CP1_4626_overlay.png`
- `predictions/overlays/CP1_4627_overlay.png`
- `predictions/overlays/CP1_4628_overlay.png`
- `predictions/overlays/CP1_4629_overlay.png`
- `predictions/overlays/CP1_4630_overlay.png`

Each overlay is the predicted mask drawn on the field image at the square size this command ran. The mask comes from the same `predict_rgb_mask` path as the mask PNG. Channel 0 is red, channel 1 is green, and channel 2 is blue. The blend uses a fixed opacity of 0.45, so the photo stays visible. A pixel is tinted only where a predicted mask channel is positive. The overlay does not label a channel as diseased. The mask PNGs in `predictions/` are still written, and they are the same files as a run without the flag.

`--csv` is optional.

```
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --csv predictions/predict.csv
```

With `--csv`, the command also writes one row per input image to that path, in the order it processes them, after the run finishes. The columns, in order, are `image`, `mask`, `overlay`, `size`, `threshold`, and `model`. `image` is the input image file name. `mask` is the mask path printed on the `wrote` line. `overlay` is the overlay path printed when `--overlay-dir` is set, and empty when that flag is omitted. `size` and `model` repeat the values from the printed `images: ... size: ... device: ... model: ...` line. `threshold` is the `--threshold` the run used (default 0.5). The parent directory of the path is created when it is missing. If the path cannot be written, the command stops with an error after the mask PNGs are written and those lines are printed, and the printed lines stay as they are. The CSV records the output files this run wrote. It does not add a pixel count, a severity, an accuracy, Dice, or IoU. It does not label a channel as diseased.

## 5. Score severity

```
python severity.py --masks predictions --diseased-channel 0
```

`--masks` accepts a directory or one mask PNG. The default is `predictions`. A directory lists mask PNGs in that folder, sorted by name, and scores each one. The suffix `.png` is case-insensitive. One file prints the same report shape the directory path uses, including the batch row. For one file the batch share is that file's own share. An existing file with any other suffix stops with an error that names the path. A missing path stops with an error that names the path.

`severity.py` reads the mask PNGs from `--masks`. `--diseased-channel` is required. `0` is red, `1` is green, and `2` is blue. The `0` above is that channel index. The shipped annotations do not name a diseased color: `utils/dataset.py` remaps gray 21 to green and gray 25 to red and does not assign disease names.

For each PNG, and for the batch, the command prints the share of pixels whose selected channel is greater than 0. The batch share is diseased pixels divided by pixels across the files, not the mean of the per-image shares. The share is computed on the mask as written. It is not a published disease-stage scale. The command prints that report. Without `--csv`, it does not write a file.

One predicted mask can be scored without copying it into a folder:

```
python severity.py --masks predictions/CP1_4626_pred.png --diseased-channel 0
```

That run scores `predictions/CP1_4626_pred.png` and prints the same report shape as a directory run, including the batch row. `--csv` keeps working for a single file. With `--csv`, the file has the per-mask row and the batch row, and the columns stay `name`, `diseased_channel`, `diseased_pixels`, `total_pixels`, and `severity`.

`--csv` is optional.

```
python severity.py --masks predictions --diseased-channel 0 --csv predictions/severity.csv
```

With `--csv`, the command also writes the same per-mask rows and the batch row to that path. The columns, in order, are `name`, `diseased_channel`, `diseased_pixels`, `total_pixels`, and `severity`. One row is written per mask PNG, in the same order as the printed report, then one row whose `name` is `batch`. `severity` uses four decimal places, the same formatting as the printed report. The batch row uses that pooled share. The parent directory of the path is created when it is missing. If the path cannot be written, the command stops with an error after the report is printed, and the printed numbers stay as they are. The CSV records the channel index from `--diseased-channel`. It does not label a channel as diseased.

Mask values must be 0 or 255, which is what `predict.py` writes. The raw annotation PNGs are not a valid `--masks` input for this script.

## 6. Streamlit demo

```
streamlit run streamlit_app.py
```

The page is a local research demo for one field image. It is not a diagnostic tool. It does not report accuracy, Dice, or IoU, and it does not turn the pixel share into a disease stage.

Choose one of the five sample JPGs or upload another image. The sidebar checkpoint defaults to `checkpoints/sample_resnet18_unet.pt`. The page runs that file through the `predict.py` path and scores the mask with `severity.py`. The number on the page is the pixel share for the channel you select. The page does not choose a diseased color for you. The overlay blends every positive mask channel onto the field image after the same square resize `predict.py` uses. The share counts only the selected channel.

CPU is the default device in the sidebar. `.streamlit/config.toml` hides the deploy control and turns usage stats off. Public hosting is out of scope. The page can download the mask PNG for the image you ran. The Download overlay PNG button saves the overlay shown on the page. That file is the overlay blended with the sidebar Overlay strength, and its name is the image stem plus `_overlay.png`, matching the names `predict.py --overlay-dir` writes. The overlay tints every positive mask channel. It does not label a channel as diseased. The Download severity CSV button saves one row for the image shown on the page. The file name is the image stem plus `_severity.csv`. The columns, in order, are `name`, `diseased_channel`, `diseased_pixels`, `total_pixels`, and `severity`, the same columns `severity.py --csv` writes. `name` is that image's file name. `severity` uses four decimal places. The row records the channel you select. The CSV does not label a channel as diseased, and the pixel share is not a published disease-stage scale. There is no batch row. These downloads are the browser saving the file. The command itself does not write a directory of predictions.

## `--model`

`train.py`, `evaluate.py`, and `predict.py` accept `--model`. The names registered in `Model/model.py` are `resnet18` and `resnet34`. `resnet18` is the default encoder. `resnet34` uses `torchvision.models.resnet34` and the same U-Net decoder. Both are BasicBlock ResNets with stage widths 64, 64, 128, 256, and 512.

`train.py` still defaults to `--pretrained`. That flag fills the selected encoder from its ImageNet-1K checkpoint (`ResNet18_Weights.IMAGENET1K_V1` for `resnet18`, `ResNet34_Weights.IMAGENET1K_V1` for `resnet34`). The checkpoint records the backbone name. `evaluate.py` and `predict.py` build a randomly initialized module and load the tensors from the checkpoint. If `--model` names a different backbone than the one stored in the checkpoint, the script stops. A checkpoint written before this field has no name and loads as `resnet18`.

The default `--output` path is `checkpoints/sample_resnet18_unet.pt` for every `--model` value. Pass `--output` when you want a second file.

```
python train.py --model resnet34 --epochs 1 --size 128 --no-pretrained --output checkpoints/sample_resnet34_unet.pt
```

```
python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt --model resnet18
```

```
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --model resnet18
```

This repository does not include a measured comparison of these encoders.

## `--augment`

`--augment` is a `train.py` flag. It is off unless you pass it. `evaluate.py` and `predict.py` do not take it.

With `--augment`, each training sample can be flipped horizontally, flipped vertically, and rotated by 0, 90, 180, or 270 degrees. The image and the mask use the same nearest-neighbor index map, so each output pixel is copied from one input pixel and the 0/1 masks stay 0/1. Color jitter then changes brightness, contrast, saturation, and hue on the image only.

```
python train.py --epochs 1 --size 128 --no-pretrained --augment
```

The checkpoint path is still the default `--output`. The `mean_loss` lines are the training objective on augmented views of these files. This repository does not include a measured comparison of that loss, or of overlap from `evaluate.py`, with and without `--augment`.

## Troubleshooting

### CPU only

`--device` on `train.py`, `evaluate.py`, and `predict.py` accepts `cpu`, `cuda`, or `auto`. The default is `cpu`. `auto` uses CUDA when `torch.cuda.is_available()` is true, and CPU otherwise. The install step above uses the CPU wheels from `https://download.pytorch.org/whl/cpu`.

The Streamlit sidebar lists the same three device names and starts on `cpu`. Choosing `cuda` when this machine has no CUDA device raises `CUDA was requested but this machine has no CUDA device. Use cpu.`

### Offline weights and `--no-pretrained`

`--pretrained` is the `train.py` default. It asks torchvision to load the ImageNet-1K checkpoint named in the registry for the selected `--model`. That load downloads the file when torchvision does not already have it, so it needs network access.

`--no-pretrained` sets those weights to none. Training starts from random weights and does not download an encoder checkpoint. The sample command in step 2 uses this flag.

`evaluate.py` and `predict.py` do not download encoder weights. They load `checkpoints/sample_resnet18_unet.pt` (or the `--checkpoint` path you pass). An offline machine can run those two commands, `severity.py`, and the demo from a checkpoint that is already on disk. Training on a machine that cannot download weights needs `--no-pretrained`.
