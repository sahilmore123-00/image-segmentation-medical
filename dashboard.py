
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import UNet


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "dataset" / "images"
MASK_DIR = BASE_DIR / "dataset" / "masks"

MODEL_PATH = BASE_DIR / "models" / "unet_model.pth"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_PASSES = 10


# --------------------------------------------------
# STREAMLIT PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Medical Image Segmentation Dashboard",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f4f7fb;
}

.title {
    font-size: 32px;
    font-weight: bold;
    color: #12345b;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
}

.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    model = UNet().to(DEVICE)

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


# --------------------------------------------------
# MC DROPOUT
# --------------------------------------------------

def enable_dropout(model):

    for module in model.modules():

        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.train()


# --------------------------------------------------
# PREDICTION AND UNCERTAINTY
# --------------------------------------------------

def generate_results(model, image, passes):

    image_tensor = torch.from_numpy(
        image.astype(np.float32)
    )

    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    predictions = []

    model.eval()
    enable_dropout(model)

    with torch.no_grad():

        for _ in range(passes):

            output = model(image_tensor)

            probability = torch.sigmoid(output)

            predictions.append(
                probability.squeeze().cpu().numpy()
            )

    predictions = np.stack(predictions)

    mean_prediction = predictions.mean(axis=0)

    uncertainty = predictions.var(axis=0)

    maximum = uncertainty.max()

    if maximum > 0:
        uncertainty = uncertainty / maximum

    predicted_mask = (
        mean_prediction > 0.5
    ).astype(np.float32)

    return predicted_mask, mean_prediction, uncertainty


# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

def calculate_metrics(prediction, ground_truth):

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    tp = np.logical_and(
        prediction, ground_truth
    ).sum()

    fp = np.logical_and(
        prediction, ~ground_truth
    ).sum()

    fn = np.logical_and(
        ~prediction, ground_truth
    ).sum()

    dice = (
        2 * tp / (2 * tp + fp + fn + 1e-8)
    )

    iou = (
        tp / (tp + fp + fn + 1e-8)
    )

    precision = (
        tp / (tp + fp + 1e-8)
    )

    recall = (
        tp / (tp + fn + 1e-8)
    )

    return dice, iou, precision, recall


# --------------------------------------------------
# IMAGE DISPLAY
# --------------------------------------------------

def show_image(image, title, cmap="gray"):

    fig, ax = plt.subplots(figsize=(5, 4))

    ax.imshow(image, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    '<p class="title">🧠 Medical Image Segmentation Dashboard</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p class="subtitle">U-Net Based Medical MRI Segmentation with Monte Carlo Dropout Uncertainty Visualization</p>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

model = load_model()

if model is None:

    st.error(
        "Trained model not found. Please run python train.py first."
    )

    st.stop()

st.success("U-Net Model Loaded Successfully")

st.caption(f"Running on: {DEVICE}")


# --------------------------------------------------
# IMAGE SELECTION
# --------------------------------------------------

image_files = sorted(IMAGE_DIR.glob("*.npy"))

if not image_files:

    st.error("No MRI images found in dataset/images.")
    st.stop()

selected_image = st.selectbox(
    "Select MRI Image",
    image_files,
    format_func=lambda x: x.name
)

image = np.load(selected_image).astype(np.float32)

mask_path = MASK_DIR / selected_image.name

ground_truth = None

if mask_path.exists():

    ground_truth = np.load(mask_path).astype(np.float32)


# --------------------------------------------------
# SIDEBAR SETTINGS
# --------------------------------------------------

st.sidebar.title("Dashboard Controls")

st.sidebar.subheader("Uncertainty Settings")

threshold = st.sidebar.slider(
    "Uncertainty Threshold",
    min_value=0.0,
    max_value=1.0,
    value=0.25,
    step=0.05
)

passes = st.sidebar.select_slider(
    "Monte Carlo Passes",
    options=[10, 15, 20, 25, 30],
    value=10
)

show_ground_truth = st.sidebar.checkbox(
    "Show Ground Truth",
    value=True
)

show_overlay = st.sidebar.checkbox(
    "Show Segmentation Overlay",
    value=True
)


# --------------------------------------------------
# GENERATE RESULTS
# --------------------------------------------------

if st.button("Generate Segmentation & Uncertainty", type="primary"):

    with st.spinner("Processing MRI image..."):

        prediction, probability, uncertainty = generate_results(
            model,
            image,
            passes
        )

    st.session_state["prediction"] = prediction
    st.session_state["probability"] = probability
    st.session_state["uncertainty"] = uncertainty

    np.save(OUTPUT_DIR / "dashboard_prediction.npy", prediction)
    np.save(OUTPUT_DIR / "dashboard_uncertainty.npy", uncertainty)

    st.success("Segmentation and uncertainty generated!")


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]
    uncertainty = st.session_state["uncertainty"]

    st.subheader("MRI Segmentation Results")

    columns = st.columns(3)

    with columns[0]:

        show_image(image, "Original MRI")

    with columns[1]:

        show_image(prediction, "Predicted Segmentation")

    with columns[2]:

        show_image(uncertainty, "Uncertainty Heatmap", "jet")

    # Ground truth
    if show_ground_truth and ground_truth is not None:

        st.subheader("Ground Truth Comparison")

        comparison = st.columns(2)

        with comparison[0]:

            show_image(ground_truth, "Ground Truth Mask")

        with comparison[1]:

            show_image(prediction, "Predicted Mask")

    # Overlay
    if show_overlay:

        st.subheader("Segmentation Overlay")

        fig, ax = plt.subplots(figsize=(7, 5))

        ax.imshow(image, cmap="gray")

        ax.imshow(
            prediction,
            cmap="Reds",
            alpha=0.4
        )

        ax.set_title("MRI Segmentation Overlay")
        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

    # Low confidence regions
    st.subheader("Low Confidence Region Detection")

    low_confidence = uncertainty > threshold

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.imshow(image, cmap="gray")

    ax.imshow(
        low_confidence,
        cmap="autumn",
        alpha=0.6
    )

    ax.set_title("Highlighted High-Uncertainty Regions")
    ax.axis("off")

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        "Highlighted pixels have normalized uncertainty "
        "greater than the selected threshold."
    )

    # Metrics
    if ground_truth is not None:

        st.subheader("Segmentation Evaluation Metrics")

        dice, iou, precision, recall = calculate_metrics(
            prediction,
            ground_truth
        )

        metrics = st.columns(4)

        metrics[0].metric("Dice Score", f"{dice:.4f}")
        metrics[1].metric("IoU Score", f"{iou:.4f}")
        metrics[2].metric("Precision", f"{precision:.4f}")
        metrics[3].metric("Recall", f"{recall:.4f}")

    # Download results
    st.subheader("Download Results")

    mask_bytes = prediction.astype(np.uint8).tobytes()

    st.download_button(
        "Download Predicted Mask",
        data=mask_bytes,
        file_name="predicted_mask.bin",
        mime="application/octet-stream"
    )

    uncertainty_bytes = uncertainty.astype(np.float32).tobytes()

    st.download_button(
        "Download Uncertainty Map",
        data=uncertainty_bytes,
        file_name="uncertainty_map.bin",
        mime="application/octet-stream"
    )

else:

    st.info(
        "Select an MRI image and click Generate Segmentation & Uncertainty."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Academic Research Project | U-Net | PyTorch | Streamlit | "
    "Monte Carlo Dropout"
)

st.warning(
    "Research demonstration only. This dashboard is not a "
    "clinical diagnostic tool."
)
