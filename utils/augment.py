"""Training-time flips, quarter-turns, and color jitter.

Geometric transforms use one integer index map on the image and the mask.
Each output pixel is copied from one input pixel (nearest-neighbor). Color
jitter then changes brightness, contrast, saturation, and hue on the image
only. Draws come from the ``torch.Generator`` passed in, not from the
global PyTorch RNG. ``predict.py`` and ``evaluate.py`` do not call this
module.
"""

import math

import torch
import torchvision.transforms.functional as F


# Magnitudes match ``torchvision.transforms.ColorJitter`` when those
# arguments are single non-negative numbers. Brightness, contrast, and
# saturation factors are drawn from ``[max(0, 1 - amount), 1 + amount]``.
# Hue is drawn from ``[-amount, amount]``.
DEFAULT_BRIGHTNESS = 0.2
DEFAULT_CONTRAST = 0.2
DEFAULT_SATURATION = 0.2
DEFAULT_HUE = 0.02

_COLOR_OPS = (
    F.adjust_brightness,
    F.adjust_contrast,
    F.adjust_saturation,
    F.adjust_hue,
)
_COLOR_IDENTITY = (1.0, 1.0, 1.0, 0.0)


def draw_augment_params(
    generator,
    brightness=DEFAULT_BRIGHTNESS,
    contrast=DEFAULT_CONTRAST,
    saturation=DEFAULT_SATURATION,
    hue=DEFAULT_HUE,
):
    """Draw one shared geometry and one image-only color-jitter sample.

    Horizontal and vertical flips are each included with probability 1/2.
    ``turns`` is uniform in ``{0, 1, 2, 3}`` (counter-clockwise quarter-turns,
    including the identity). Color operations are applied in a random order.
    """
    _check_generator(generator)
    brightness_range = _jitter_range(
        brightness,
        "brightness",
        center=1.0,
        low_bound=0.0,
        high_bound=math.inf,
        clip_low=True,
    )
    contrast_range = _jitter_range(
        contrast,
        "contrast",
        center=1.0,
        low_bound=0.0,
        high_bound=math.inf,
        clip_low=True,
    )
    saturation_range = _jitter_range(
        saturation,
        "saturation",
        center=1.0,
        low_bound=0.0,
        high_bound=math.inf,
        clip_low=True,
    )
    hue_range = _jitter_range(
        hue,
        "hue",
        center=0.0,
        low_bound=-0.5,
        high_bound=0.5,
        clip_low=False,
    )
    return {
        "horizontal_flip": torch.rand(1, generator=generator).item() < 0.5,
        "vertical_flip": torch.rand(1, generator=generator).item() < 0.5,
        "turns": int(torch.randint(0, 4, (1,), generator=generator).item()),
        "order": torch.randperm(4, generator=generator).tolist(),
        "brightness": _uniform(generator, *brightness_range),
        "contrast": _uniform(generator, *contrast_range),
        "saturation": _uniform(generator, *saturation_range),
        "hue": _uniform(generator, *hue_range),
    }


def apply_geometry(image, mask, horizontal_flip, vertical_flip, turns):
    """Copy ``image`` and ``mask`` with one nearest-neighbor index map.

    Flips and 90-degree rotations land on pixel centers, so nearest-neighbor
    sampling is a permutation: no new pixel value is interpolated. The same
    permutation is applied to both tensors. ``turns`` is the number of
    counter-clockwise 90-degree rotations and is taken modulo 4. A turn of
    1 or 3 requires a square spatial size so the tensor shape stays fixed.
    """
    if image.ndim < 2 or mask.ndim < 2:
        raise ValueError(
            f"image and mask need height and width dimensions, "
            f"got {tuple(image.shape)} and {tuple(mask.shape)}"
        )
    if image.device != mask.device:
        raise ValueError("image and mask must be on the same device")
    if image.shape[-2:] != mask.shape[-2:]:
        raise ValueError(
            f"image spatial size {tuple(image.shape[-2:])} does not match "
            f"mask {tuple(mask.shape[-2:])}"
        )
    if isinstance(turns, bool) or not isinstance(turns, int):
        raise TypeError("turns must be an int")
    turns = turns % 4
    height, width = image.shape[-2:]
    if turns % 2 == 1 and height != width:
        raise ValueError(
            "90-degree and 270-degree rotations require a square image and mask"
        )
    src_row, src_col = _source_indices(
        height,
        width,
        horizontal_flip=bool(horizontal_flip),
        vertical_flip=bool(vertical_flip),
        turns=turns,
        device=image.device,
    )
    image_out = image[..., src_row, src_col].contiguous()
    mask_out = mask[..., src_row, src_col].contiguous()
    return image_out, mask_out


def apply_color_jitter(image, order, brightness, contrast, saturation, hue):
    """Jitter one CHW float image stored in 0..255. Does not read a mask.

    ``order`` is a permutation of 0, 1, 2, 3: brightness, contrast,
    saturation, then hue. Factors equal to the identity (1, 1, 1, and 0)
    are skipped so a zero magnitude does not round-trip the pixels through
    HSV. The result is clamped back to 0..255.
    """
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError(
            f"expected a CHW image with 3 channels, got {tuple(image.shape)}"
        )
    if not image.is_floating_point():
        raise TypeError("image must be a floating-point tensor in 0..255")
    order = _color_order(order)
    factors = (
        _check_color_factor("brightness", brightness, low=0.0, high=math.inf),
        _check_color_factor("contrast", contrast, low=0.0, high=math.inf),
        _check_color_factor("saturation", saturation, low=0.0, high=math.inf),
        _check_color_factor("hue", hue, low=-0.5, high=0.5),
    )
    if factors == _COLOR_IDENTITY:
        return image.clone()
    scaled = (image.to(dtype=torch.float32) / 255.0).clamp(0.0, 1.0)
    for index in order:
        factor = factors[index]
        if factor == _COLOR_IDENTITY[index]:
            continue
        scaled = _COLOR_OPS[index](scaled, factor)
    if not torch.isfinite(scaled).all():
        raise ValueError("color jitter produced a non-finite image")
    return (scaled.clamp(0.0, 1.0) * 255.0).to(dtype=image.dtype)


def apply_augment(image, mask, params):
    """Apply one already drawn sample from ``draw_augment_params``."""
    image, mask = apply_geometry(
        image,
        mask,
        horizontal_flip=params["horizontal_flip"],
        vertical_flip=params["vertical_flip"],
        turns=params["turns"],
    )
    image = apply_color_jitter(
        image,
        order=params["order"],
        brightness=params["brightness"],
        contrast=params["contrast"],
        saturation=params["saturation"],
        hue=params["hue"],
    )
    return image, mask


def augment_pair(image, mask, generator):
    """Augment one CHW image (float, 0..255) and its CHW mask."""
    params = draw_augment_params(generator)
    return apply_augment(image, mask, params)


def augment_batch(images, masks, generator):
    """Augment an NCHW batch. Each item uses its own draw."""
    _check_generator(generator)
    if images.ndim != 4 or masks.ndim != 4:
        raise ValueError(
            "expected NCHW images and masks, "
            f"got {tuple(images.shape)} and {tuple(masks.shape)}"
        )
    if images.shape[0] != masks.shape[0] or images.shape[-2:] != masks.shape[-2:]:
        raise ValueError(
            f"image shape {tuple(images.shape)} does not match "
            f"mask shape {tuple(masks.shape)}"
        )
    if images.shape[0] == 0:
        raise ValueError("batch is empty")
    out_images = []
    out_masks = []
    for index in range(images.shape[0]):
        image, mask = augment_pair(images[index], masks[index], generator)
        out_images.append(image)
        out_masks.append(mask)
    return torch.stack(out_images, dim=0), torch.stack(out_masks, dim=0)


def _check_generator(generator):
    if not isinstance(generator, torch.Generator):
        raise TypeError("generator must be a torch.Generator")


def _uniform(generator, low, high):
    sample = torch.rand(1, generator=generator).item()
    if high == low:
        return float(low)
    return float(low) + (float(high) - float(low)) * sample


def _jitter_range(amount, name, center, low_bound, high_bound, clip_low):
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise TypeError(f"{name} must be a non-negative number")
    amount = float(amount)
    if not math.isfinite(amount) or amount < 0:
        raise ValueError(f"{name} must be a non-negative finite number")
    low = center - amount
    high = center + amount
    if clip_low:
        low = max(low, 0.0)
    if not (low_bound <= low <= high <= high_bound):
        raise ValueError(
            f"{name} values should be between {(low_bound, high_bound)}, "
            f"but got {(low, high)}"
        )
    return low, high


def _color_order(order):
    try:
        indices = [int(index) for index in order]
    except TypeError as exc:
        raise TypeError("order must be a permutation of 0, 1, 2, 3") from exc
    if sorted(indices) != [0, 1, 2, 3]:
        raise ValueError("order must be a permutation of 0, 1, 2, 3")
    return indices


def _check_color_factor(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float")
    value = float(value)
    if not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _source_indices(height, width, horizontal_flip, vertical_flip, turns, device):
    """Source row and column for each output pixel.

    The identity coordinate grid is flipped and rotated with the same
    operations as the image. The coordinate that lands on an output pixel
    is the input pixel copied there.
    """
    rows = torch.arange(height, device=device)
    cols = torch.arange(width, device=device)
    src_row = rows.view(height, 1).expand(height, width).clone()
    src_col = cols.view(1, width).expand(height, width).clone()
    coords = torch.stack((src_row, src_col), dim=0)
    if horizontal_flip:
        coords = torch.flip(coords, dims=(-1,))
    if vertical_flip:
        coords = torch.flip(coords, dims=(-2,))
    if turns:
        coords = torch.rot90(coords, turns, dims=(-2, -1))
    return coords[0], coords[1]
