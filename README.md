# Large-scale-FHB-Disease-segmentation

Code and a short sample for Fusarium head blight (FHB) image segmentation.

The command sequence from a fresh clone through train, evaluate, predict, severity, and the local demo is in [`docs/quickstart.md`](docs/quickstart.md).

How to set up for a change, run the tests, and what a change may claim is in [`CONTRIBUTING.md`](CONTRIBUTING.md).

Shipped milestones M1–M10 and M12, and the open TODO for dataset access, contact, and license, are in [`ROADMAP.md`](ROADMAP.md).

## What is in this repository

`Model/model.py` implements `ResNetUNet`: a U-Net whose default encoder is ResNet18 (`torchvision.models.resnet18`), with 1x1 projections, bilinear upsampling, and skip concatenations. `--model resnet34` selects a ResNet34 encoder and the same decoder. The default remains `resnet18`. The project write-up describes a dual-attention bi-directional Conv-LSTM U-Net. The abstract describes a multi-scale attention U-Net with dual (channel and spatial) attention. `Model/model.py` has no dual-attention block, no Conv-LSTM, and no bidirectional module.

`utils/dataset.py` loads image and mask pairs. The `dataset/` folder ships five sample pairs:

- `dataset/images/CP1_4626.JPG` and `dataset/annotations/CP1_4626_mask.png`
- `dataset/images/CP1_4627.JPG` and `dataset/annotations/CP1_4627_mask.png`
- `dataset/images/CP1_4628.JPG` and `dataset/annotations/CP1_4628_mask.png`
- `dataset/images/CP1_4629.JPG` and `dataset/annotations/CP1_4629_mask.png`
- `dataset/images/CP1_4630.JPG` and `dataset/annotations/CP1_4630_mask.png`

File layout, measured format, and mask pixel values for those pairs are in [`dataset/DATASET_CARD.md`](dataset/DATASET_CARD.md). That card also records that the 12,000-image collection is not in this repository.

The files in this repository are that model, that loader, these five pairs, `dataset/README.md`, this README, and `LICENSE`.

## Abstract

Fusarium head blight (FHB) is a serious disease that affects wheat and barley. South Dakota alone suffers $20 million in losses annually from FHB. Early detection of FHB will improve the efficiency, accuracy, and capability of FHB resistance screening in wheat, durum, and barley breeding. Such diseases can be diagnosed automatically or semi-automatically with supervised machine learning and image processing. Several methods have been proposed for plant disease detection. Among these methods, convolutional neural networks (CNNs) are an effective way to identify these diseases from images. Recent work has tried to improve CNN performance. Most of these methods still lack a mechanism that integrates global and local context when extracting patterns from the input images.

The proposed segmentation method in this abstract is a multi-scale attention U-Net. Its goal is to add attention at the U-Net bottleneck so the network can emphasize both channel and spatial dimensions. Channel attention learns a scaling coefficient from the global information of each channel. Spatial attention learns a self-attention map and applies it to the feature space. Dual attention is applied at multiple scales. The project description also names a dual-attention bi-directional Conv-LSTM U-Net as the segmentation baseline. The default network in `Model/model.py` is the ResNet18-UNet listed above.

The write-up names 12,000 images from an SDSU wheat field in Volga, SD, covering healthy and diseased plants at different stages of the disease, annotated with advice from plant disease experts. `dataset/README.md` names that same collection. This repository ships the five sample pairs listed above. The write-up also says diseased and healthy areas were separated from the images, that disease stage was read from the segmentation, and that an automatic plant-scanning robot was used when the proposed model was tested. This repository stores no training log, disease-stage score, robot record, checkpoint, or experimental metric for that description.

## Optional training augmentation

`train.py` does not change images or masks unless you pass `--augment`. The flag is off by default. `predict.py` and `evaluate.py` do not take it.

With `--augment`, each training sample can be flipped horizontally, flipped vertically, and rotated by 0, 90, 180, or 270 degrees. The image and the mask use the same index map. Sampling is nearest-neighbor, so each output pixel is copied from one input pixel. The 0/1 masks from `utils/dataset.py` stay 0/1. Color jitter then changes brightness, contrast, saturation, and hue on the image only.

This repository does not include a measured comparison of the training loss, or of overlap from `evaluate.py`, with and without `--augment`.

```
python train.py --epochs 1 --size 128 --no-pretrained --augment
```

## Backbones

`train.py`, `evaluate.py`, and `predict.py` accept `--model`. The names registered in `Model/model.py` are `resnet18` and `resnet34`. The default is `resnet18`, the encoder this repository already used. `resnet34` uses `torchvision.models.resnet34` and the same U-Net decoder: the same 1x1 projections, bilinear upsampling, and skip concatenations. Both encoders are BasicBlock ResNets with stage widths 64, 64, 128, 256, and 512.

`train.py` still defaults to `--pretrained`. That flag fills the selected encoder from its ImageNet-1K checkpoint (`ResNet18_Weights.IMAGENET1K_V1` for `resnet18`, `ResNet34_Weights.IMAGENET1K_V1` for `resnet34`). `--no-pretrained` leaves every weight random and does not download a checkpoint. `evaluate.py` and `predict.py` do not download weights. They build a randomly initialized module and load the checkpoint written by `train.py`.

That checkpoint records the backbone name. A checkpoint written before this field has no name and loads as `resnet18`. If `--model` names a different backbone than the one stored in the checkpoint, the script stops.

This repository does not include a measured comparison of these encoders.

```
python train.py --model resnet34 --epochs 1 --size 128 --no-pretrained
python evaluate.py --checkpoint checkpoints/sample_resnet18_unet.pt
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt --model resnet18
```

## Pixel share on a predicted mask

`severity.py` reads the mask PNGs written by `predict.py`. For each file, and for the batch, it prints the share of pixels whose selected channel is greater than 0. `predict.py` writes channel 0 as red, channel 1 as green, and channel 2 as blue. The shipped annotations do not name a diseased color (`utils/dataset.py` remaps gray 21 to green and gray 25 to red and does not assign disease names), so pass `--diseased-channel`. The `0` in the example is only that argument, not a diseased-class label. The batch share pools pixels across files. This number is not a published disease-stage scale.

```
python train.py --epochs 1 --size 128 --no-pretrained
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt
python severity.py --masks predictions --diseased-channel 0
```

## Field demo

`streamlit_app.py` is a local page for one field image. It is a research demo, not a diagnostic tool. It does not report accuracy, Dice, or IoU, and it does not turn the pixel share into a disease stage.

Choose one of the five sample JPGs or upload another image. The page loads a checkpoint written by `train.py`, runs that file through `predict.py` (`read_image_chw`, ImageNet normalization, sigmoid, then 255 where the sigmoid is at least the threshold), and scores the mask with `severity.py`. The number on the page is that pixel share for the channel you select. The shipped annotations do not name a diseased color, so the page does not choose one for you. The overlay blends every positive mask channel onto the field image after the same square resize `predict.py` uses. The share counts only the selected channel, on that mask.

CPU is the default. Public hosting is out of scope. `.streamlit/config.toml` hides the deploy control and turns usage stats off. `requirements-demo.txt` is optional, and the smoke-test workflow does not install it.

Install the runtime stack and the demo extra, train a checkpoint with the existing script, then start the page from the repository root. The command that starts the demo is:

```
streamlit run streamlit_app.py
```

Setup, from the repository root:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -r requirements-demo.txt
python train.py --epochs 1 --size 128 --no-pretrained
streamlit run streamlit_app.py
```

A checkpoint produced from the five sample pairs only shows that this path runs. It is not a field-validated model. The loss `train.py` prints is the training objective on those files.
