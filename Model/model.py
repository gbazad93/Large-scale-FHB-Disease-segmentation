"""U-Net with a registered ResNet encoder.

The default backbone is ``resnet18``. ``resnet34`` uses the same decoder.
``pretrained=False`` leaves the weights random and does not download an
ImageNet checkpoint.
"""

import torch.nn as nn
import torchvision.models
import torch

DEFAULT_BACKBONE = "resnet18"

# BasicBlock ResNets. Stage widths are 64, 64, 128, 256, 512, so one
# decoder serves every name in this registry. Referencing a weights enum
# does not download the checkpoint.
BACKBONES = {
  "resnet18": {
    "builder": torchvision.models.resnet18,
    "weights": torchvision.models.ResNet18_Weights.IMAGENET1K_V1,
    "weights_name": "ResNet18_Weights.IMAGENET1K_V1",
  },
  "resnet34": {
    "builder": torchvision.models.resnet34,
    "weights": torchvision.models.ResNet34_Weights.IMAGENET1K_V1,
    "weights_name": "ResNet34_Weights.IMAGENET1K_V1",
  },
}


def backbone_names():
  return tuple(BACKBONES)


def encoder_weights_name(backbone):
  spec = BACKBONES.get(backbone)
  if spec is None:
    raise ValueError(_unknown_backbone(backbone))
  return spec["weights_name"]


def _unknown_backbone(name):
  known = ", ".join(BACKBONES)
  return f"unknown model {name!r}. Choose one of: {known}."


def resolve_backbone(checkpoint, backbone=None):
  """Return the registered name for a ``train.py`` checkpoint.

  ``backbone`` is the ``--model`` value. ``None`` uses the name stored in
  the checkpoint, or ``resnet18`` when the checkpoint does not record one.
  """
  if "backbone" in checkpoint:
    recorded = checkpoint["backbone"]
    if not isinstance(recorded, str) or recorded not in BACKBONES:
      raise ValueError(_unknown_backbone(recorded))
  else:
    recorded = DEFAULT_BACKBONE
  chosen = recorded if backbone is None else backbone
  if not isinstance(chosen, str) or chosen not in BACKBONES:
    raise ValueError(_unknown_backbone(chosen))
  if chosen != recorded:
    if "backbone" not in checkpoint:
      raise ValueError(
        "This checkpoint does not record a backbone. "
        f"Only {DEFAULT_BACKBONE!r} can be loaded, not {chosen!r}."
      )
    raise ValueError(f"checkpoint backbone is {recorded!r}, not {chosen!r}.")
  return chosen


def load_resnet_unet(checkpoint, backbone=None):
  """Randomly initialize ``ResNetUNet`` and load ``checkpoint`` tensors.

  No ImageNet weights are downloaded. ``backbone`` follows
  ``resolve_backbone``.
  """
  name = resolve_backbone(checkpoint, backbone)
  model = ResNetUNet(int(checkpoint["n_class"]), pretrained=False, backbone=name)
  model.load_state_dict(checkpoint["model_state_dict"])
  return model


def convrelu(in_channels, out_channels, kernel, padding):
  return nn.Sequential(
    nn.Conv2d(in_channels, out_channels, kernel, padding=padding),
    nn.ReLU(inplace=True),
  )


class ResNetUNet(nn.Module):
  def __init__(self, n_class, pretrained=True, backbone=DEFAULT_BACKBONE):
    super().__init__()

    spec = BACKBONES.get(backbone)
    if spec is None:
      raise ValueError(_unknown_backbone(backbone))
    self.backbone_name = backbone

    # weights= replaces torchvision's removed pretrained=True argument.
    # None leaves the encoder randomly initialized and does not download.
    # IMAGENET1K_V1 is the checkpoint pretrained=True selects for that encoder.
    if pretrained:
      weights = spec["weights"]
    else:
      weights = None
    self.base_model = spec["builder"](weights=weights)
    self.base_layers = list(self.base_model.children())

    self.layer0 = nn.Sequential(*self.base_layers[:3]) # size=(N, 64, x.H/2, x.W/2)
    self.layer0_1x1 = convrelu(64, 64, 1, 0)
    self.layer1 = nn.Sequential(*self.base_layers[3:5]) # size=(N, 64, x.H/4, x.W/4)
    self.layer1_1x1 = convrelu(64, 64, 1, 0)
    self.layer2 = self.base_layers[5]  # size=(N, 128, x.H/8, x.W/8)
    self.layer2_1x1 = convrelu(128, 128, 1, 0)
    self.layer3 = self.base_layers[6]  # size=(N, 256, x.H/16, x.W/16)
    self.layer3_1x1 = convrelu(256, 256, 1, 0)
    self.layer4 = self.base_layers[7]  # size=(N, 512, x.H/32, x.W/32)
    self.layer4_1x1 = convrelu(512, 512, 1, 0)

    self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    self.conv_up3 = convrelu(256 + 512, 512, 3, 1)
    self.conv_up2 = convrelu(128 + 512, 256, 3, 1)
    self.conv_up1 = convrelu(64 + 256, 256, 3, 1)
    self.conv_up0 = convrelu(64 + 256, 128, 3, 1)

    self.conv_original_size0 = convrelu(3, 64, 3, 1)
    self.conv_original_size1 = convrelu(64, 64, 3, 1)
    self.conv_original_size2 = convrelu(64 + 128, 64, 3, 1)

    self.conv_last = nn.Conv2d(64, n_class, 1)

  def forward(self, input):
    x_original = self.conv_original_size0(input)
    x_original = self.conv_original_size1(x_original)

    layer0 = self.layer0(input)
    layer1 = self.layer1(layer0)
    layer2 = self.layer2(layer1)
    layer3 = self.layer3(layer2)
    layer4 = self.layer4(layer3)

    layer4 = self.layer4_1x1(layer4)
    x = self.upsample(layer4)
    layer3 = self.layer3_1x1(layer3)
    x = torch.cat([x, layer3], dim=1)
    x = self.conv_up3(x)

    x = self.upsample(x)
    layer2 = self.layer2_1x1(layer2)
    x = torch.cat([x, layer2], dim=1)
    x = self.conv_up2(x)

    x = self.upsample(x)
    layer1 = self.layer1_1x1(layer1)
    x = torch.cat([x, layer1], dim=1)
    x = self.conv_up1(x)

    x = self.upsample(x)
    layer0 = self.layer0_1x1(layer0)
    x = torch.cat([x, layer0], dim=1)
    x = self.conv_up0(x)

    x = self.upsample(x)
    x = torch.cat([x, x_original], dim=1)
    x = self.conv_original_size2(x)

    out = self.conv_last(x)

    return out
