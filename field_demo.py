"""One field image through ``predict.py``, then the ``severity.py`` pixel share.

``streamlit_app.py`` is the local page. This module has no UI. It loads a
checkpoint written by ``train.py``, runs one image with ``predict_rgb_mask``,
and scores that RGB mask with ``severity.score_mask``.

The share is the fraction of pixels whose selected channel is greater than 0.
``predict.py`` writes that channel as 255 or 0. The shipped annotations do
not name a diseased color, so the caller passes the channel. The share is
not a published disease-stage scale. Nothing here measures accuracy, Dice,
or IoU. This is a research demo, not a diagnostic tool.
"""

from pathlib import Path

import cv2
import numpy as np
import torch

import predict
import severity
from utils.dataset import read_image_chw
from utils.runtime import REPO_ROOT, check_size, resolve_device

# Channel order of a predict.py mask: 0 red, 1 green, 2 blue.
CHANNEL_NAMES = ("red", "green", "blue")

DEFAULT_CHECKPOINT = REPO_ROOT / "checkpoints" / "sample_resnet18_unet.pt"

DISCLAIMER = (
    "Research demo, not a diagnostic tool. "
    "It runs one image through the predict.py checkpoint path and shows "
    "the pixel share from severity.py. "
    "That share is not a published disease-stage scale. "
    "This demo does not report accuracy, Dice, or IoU, and a checkpoint "
    "fit on the five sample pairs is not a field-validated model."
)


def resolve_checkpoint(path):
    """Resolve a checkpoint path. Relative paths are under the repository root."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def load_model(checkpoint_path, device_name="cpu", size=None):
    """Load a ``train.py`` checkpoint on ``device_name`` (default CPU).

    ``size`` overrides the square side stored in the checkpoint. Omit it to
    use that stored side, which is what ``predict.py`` does by default.
    """
    device = resolve_device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but this machine has no CUDA device. Use cpu."
        )
    path = resolve_checkpoint(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "train.py writes one at checkpoints/sample_resnet18_unet.pt."
        )
    model, checkpoint = predict.load_trained_model(path, device)
    trained_size = int(checkpoint.get("image_size", 256))
    image_size = check_size(trained_size if size is None else size)
    return {
        "model": model,
        "checkpoint": checkpoint,
        "device": device,
        "size": image_size,
        "n_class": int(checkpoint["n_class"]),
        "checkpoint_path": path,
    }


def resized_field_rgb(path, size):
    """RGB uint8 photo at the square size ``predict.py`` feeds the model.

    This is ``read_image_chw`` rounded back to uint8, so the overlay lines
    up with the mask. It is not the original photo's pixel grid.
    """
    chw = read_image_chw(path, size)
    if chw.ndim != 3 or chw.shape[0] != 3:
        raise ValueError(f"expected a 3-channel CHW image, got shape {chw.shape}")
    rgb = np.transpose(chw, (1, 2, 0))
    return np.ascontiguousarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))


def overlay_mask(field_rgb, mask_rgb, alpha=0.45):
    """Blend a ``predict.py`` mask onto the resized field image.

    Pixels where every mask channel is 0 stay the field image. Any other
    pixel mixes toward the mask color by ``alpha``. The blend is only a
    display. The pixel share is computed from the mask, not from this image.
    """
    if field_rgb.shape != mask_rgb.shape:
        raise ValueError(
            f"field image shape {getattr(field_rgb, 'shape', None)} does not match "
            f"mask shape {getattr(mask_rgb, 'shape', None)}"
        )
    if field_rgb.ndim != 3 or field_rgb.shape[2] != 3:
        raise ValueError(f"expected HxWx3 RGB arrays, got shape {field_rgb.shape}")
    if field_rgb.dtype != np.uint8 or mask_rgb.dtype != np.uint8:
        raise ValueError("overlay inputs must be uint8 RGB")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
        raise ValueError("alpha must be a number between 0 and 1")
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    field = field_rgb.astype(np.float32)
    blended = field * (1.0 - alpha) + mask_rgb.astype(np.float32) * alpha
    active = np.any(mask_rgb > 0, axis=2)
    out = field.copy()
    out[active] = blended[active]
    return np.ascontiguousarray(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def mask_png_bytes(mask_rgb):
    """Encode a mask the same way ``predict.py`` writes a PNG.

    The in-memory mask is RGB. ``cv2.imwrite`` stores BGR, so this converts
    before encoding. ``severity.read_predicted_mask`` reads that file back
    as RGB.
    """
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] != 3 or mask_rgb.dtype != np.uint8:
        raise ValueError(
            f"expected a uint8 HxWx3 mask, got shape {getattr(mask_rgb, 'shape', None)} "
            f"dtype {getattr(mask_rgb, 'dtype', None)}"
        )
    bgr = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("failed to encode mask PNG")
    return encoded.tobytes()


def save_image_bytes(directory, filename, data):
    """Write uploaded image bytes under ``directory`` using only the file name.

    The suffix has to be one ``predict.py`` already reads. The name is
    ``Path(filename).name``, so a path in the upload name cannot leave
    ``directory``.
    """
    if isinstance(data, bytearray):
        data = bytes(data)
    if not isinstance(data, bytes):
        raise TypeError("image bytes are required")
    if not data:
        raise ValueError("image file is empty")
    name = Path(filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in predict.IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(predict.IMAGE_EXTENSIONS))
        raise ValueError(f"unsupported image type {suffix!r}. Use one of: {allowed}.")
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / name
    destination.write_bytes(data)
    return destination


def _check_threshold(threshold):
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float, np.floating)):
        raise ValueError("threshold must be a number between 0 and 1")
    threshold = float(threshold)
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return threshold


def analyze(loaded, image_path, diseased_channel, threshold=0.5, alpha=0.45):
    """Predict one image and score one channel.

    ``loaded`` is the dict from :func:`load_model`. The returned ``score``
    is the dict from ``severity.score_mask``. ``report`` is
    ``severity.render_report`` for this single file. ``severity`` in that
    dict is a pixel share on the mask ``predict.py`` would write.
    """
    threshold = _check_threshold(threshold)
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    mask = predict.predict_rgb_mask(
        loaded["model"],
        path,
        loaded["size"],
        loaded["device"],
        threshold,
        loaded["n_class"],
    )
    field = resized_field_rgb(path, loaded["size"])
    if field.shape != mask.shape:
        raise RuntimeError(
            f"field image shape {field.shape} does not match mask shape {mask.shape}"
        )
    scored = severity.score_mask(mask, diseased_channel)
    overlay = overlay_mask(field, mask, alpha)
    report = severity.render_report(
        [{"name": path.name, **scored}],
        severity.batch_severity([scored]),
        scored["diseased_channel"],
    )
    return {
        "field_rgb": field,
        "mask_rgb": mask,
        "overlay_rgb": overlay,
        "score": scored,
        "report": report,
        "size": loaded["size"],
        "threshold": threshold,
        "device": str(loaded["device"]),
        "image_name": path.name,
    }
