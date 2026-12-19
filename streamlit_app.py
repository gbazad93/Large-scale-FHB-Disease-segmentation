"""Local research demo: one field image, a predict.py mask, a pixel share.

Start it from the repository root, after installing requirements.txt and
requirements-demo.txt and training a checkpoint with train.py:

    streamlit run streamlit_app.py

This page is not a diagnostic tool. It does not report accuracy.
"""

import tempfile
from pathlib import Path

import streamlit as st

import field_demo
import predict
import severity
from utils.runtime import REPO_ROOT

st.set_page_config(page_title="FHB field demo", layout="wide")

SAMPLE_DIR = REPO_ROOT / "dataset" / "images"


def _sample_images():
    if not SAMPLE_DIR.is_dir():
        return []
    return predict.list_images(SAMPLE_DIR)


def _run(image_path, checkpoint, device_name, diseased_channel, threshold, alpha):
    loaded = _cached_model(str(field_demo.resolve_checkpoint(checkpoint)), device_name)
    return field_demo.analyze(
        loaded,
        image_path,
        diseased_channel=diseased_channel,
        threshold=threshold,
        alpha=alpha,
    )


@st.cache_resource
def _cached_model(checkpoint_path, device_name):
    return field_demo.load_model(checkpoint_path, device_name=device_name)


def main():
    st.title("FHB field image demo")
    st.warning(field_demo.DISCLAIMER)

    samples = _sample_images()
    with st.sidebar:
        st.header("Checkpoint")
        checkpoint = st.text_input(
            "train.py checkpoint",
            value="checkpoints/sample_resnet18_unet.pt",
        )
        st.caption(
            "That path is the file train.py writes by default. "
            "A short CPU run on the five sample pairs is "
            "python train.py --epochs 1 --size 128 --no-pretrained. "
            "The loss that command prints is the training objective on those files."
        )
        device_name = st.selectbox(
            "Device",
            options=["cpu", "cuda", "auto"],
            index=0,
            help="cpu is the default. This demo is meant to run on CPU.",
        )
        threshold = st.slider("Sigmoid threshold", min_value=0.05, max_value=0.95, value=0.50, step=0.05)
        diseased_channel = st.selectbox(
            "Channel that counts as diseased",
            options=[0, 1, 2],
            format_func=lambda index: f"{index} ({field_demo.CHANNEL_NAMES[index]})",
            help=(
                "predict.py writes channel 0 as red, 1 as green, and 2 as blue. "
                "The shipped annotations do not name a diseased color, so you pick the channel. "
                "A pixel counts when that channel is greater than 0."
            ),
        )
        alpha = st.slider(
            "Overlay strength",
            min_value=0.0,
            max_value=1.0,
            value=0.45,
            step=0.05,
            help="Display only. The pixel share is computed from the mask, not from the blend.",
        )

    source = st.radio(
        "Image",
        options=["Sample image", "Upload"],
        horizontal=True,
    )
    sample_path = None
    upload = None
    if source == "Sample image":
        if not samples:
            st.error(f"No sample images found in {SAMPLE_DIR}.")
        else:
            sample_path = st.selectbox(
                "Five shipped field images",
                options=samples,
                format_func=lambda path: path.name,
            )
    else:
        upload = st.file_uploader(
            "Field image",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        )

    run_clicked = st.button("Run on this image", type="primary")
    if run_clicked:
        st.session_state["run_requested"] = True
    if not st.session_state.get("run_requested"):
        st.info(
            "Choose one of the five sample images or upload a field image, then run. "
            "The page will show the predicted mask, an overlay, and the pixel share."
        )
        return

    try:
        if source == "Sample image":
            if sample_path is None:
                st.error("No sample image is available to run.")
                return
            result = _run(
                sample_path, checkpoint, device_name, diseased_channel, threshold, alpha
            )
        else:
            if upload is None:
                st.error("Upload a field image first.")
                return
            with tempfile.TemporaryDirectory() as tmp:
                saved = field_demo.save_image_bytes(tmp, upload.name, upload.getvalue())
                result = _run(
                    saved, checkpoint, device_name, diseased_channel, threshold, alpha
                )
    except (FileNotFoundError, ValueError, RuntimeError, SystemExit) as exc:
        message = exc.code if isinstance(exc, SystemExit) and exc.code else exc
        st.error(str(message))
        return

    score = result["score"]
    share = f"{score['severity']:.4f}"
    st.subheader(f"Pixel share {share}")
    st.caption(
        f"Mask size {result['size']} x {result['size']}. "
        f"Device {result['device']}. Threshold {result['threshold']}. "
        "The photo is resized the same way predict.py resizes it. "
        "The share uses this mask, not the original photo's pixel grid."
    )
    st.text(result["report"])

    field_col, mask_col, overlay_col = st.columns(3)
    field_col.image(result["field_rgb"], caption="Field image at the checkpoint size")
    mask_col.image(result["mask_rgb"], caption="Predicted mask (red, green, blue channels)")
    overlay_col.image(
        result["overlay_rgb"],
        caption="Overlay of every positive channel. The share counts only the selected channel.",
    )
    st.download_button(
        "Download mask PNG",
        data=field_demo.mask_png_bytes(result["mask_rgb"]),
        file_name=f"{Path(result['image_name']).stem}_pred.png",
        mime="image/png",
    )
    st.download_button(
        "Download overlay PNG",
        data=field_demo.mask_png_bytes(result["overlay_rgb"]),
        file_name=f"{Path(result['image_name']).stem}_overlay.png",
        mime="image/png",
    )
    st.download_button(
        "Download severity CSV",
        data=severity.severity_csv_bytes(result["image_name"], result["score"]),
        file_name=f"{Path(result['image_name']).stem}_severity.csv",
        mime="text/csv",
    )


main()
