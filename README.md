# Large-scale-FHB-Disease-segmentation

Code and a short sample for Fusarium head blight (FHB) image segmentation.

## What is in this repository

`Model/model.py` implements `ResNetUNet`: a U-Net with a ResNet18 encoder (`torchvision.models.resnet18`), 1x1 projections, bilinear upsampling, and skip concatenations. The project write-up describes a dual-attention bi-directional Conv-LSTM U-Net. The abstract describes a multi-scale attention U-Net with dual (channel and spatial) attention. `Model/model.py` has no dual-attention block, no Conv-LSTM, and no bidirectional module.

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

The proposed segmentation method in this abstract is a multi-scale attention U-Net. Its goal is to add attention at the U-Net bottleneck so the network can emphasize both channel and spatial dimensions. Channel attention learns a scaling coefficient from the global information of each channel. Spatial attention learns a self-attention map and applies it to the feature space. Dual attention is applied at multiple scales. The project description also names a dual-attention bi-directional Conv-LSTM U-Net as the segmentation baseline. The network in `Model/model.py` is the ResNet18-UNet listed above.

The write-up names 12,000 images from an SDSU wheat field in Volga, SD, covering healthy and diseased plants at different stages of the disease, annotated with advice from plant disease experts. `dataset/README.md` names that same collection. This repository ships the five sample pairs listed above. The write-up also says diseased and healthy areas were separated from the images, that disease stage was read from the segmentation, and that an automatic plant-scanning robot was used when the proposed model was tested. This repository stores no training log, disease-stage score, robot record, checkpoint, or experimental metric for that description.

## Pixel share on a predicted mask

`severity.py` reads the mask PNGs written by `predict.py`. For each file, and for the batch, it prints the share of pixels whose selected channel is greater than 0. `predict.py` writes channel 0 as red, channel 1 as green, and channel 2 as blue. The shipped annotations do not name a diseased color (`utils/dataset.py` remaps gray 21 to green and gray 25 to red and does not assign disease names), so pass `--diseased-channel`. The `0` in the example is only that argument, not a diseased-class label. The batch share pools pixels across files. This number is not a published disease-stage scale.

```
python train.py --epochs 1 --size 128 --no-pretrained
python predict.py --checkpoint checkpoints/sample_resnet18_unet.pt
python severity.py --masks predictions --diseased-channel 0
```
