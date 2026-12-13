
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import UNet


BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "dataset" / "images"
MODEL_PATH = BASE_DIR / "models" / "unet_model.pth"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

NUM_PASSES = 10


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run python train.py first."
        )

    model = UNet().to(DEVICE)

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)

    return model


def enable_dropout(model):

    # Keep batch normalization in evaluation mode.
    # Enable only dropout layers.
    for module in model.modules():

        if isinstance(module, (nn.Dropout, nn.Dropout2d)):
            module.train()


def calculate_uncertainty(image_path):

    model = load_model()

    # Load MRI image
    image = np.load(image_path).astype(np.float32)

    image_tensor = torch.from_numpy(image)
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    # Enable Monte Carlo Dropout
    model.eval()
    enable_dropout(model)

    predictions = []

    print("Generating Monte Carlo predictions...")

    with torch.no_grad():

        for i in range(NUM_PASSES):

            output = model(image_tensor)

            probability = torch.sigmoid(output)

            predictions.append(
                probability.squeeze().cpu().numpy()
            )

            print(f"Prediction {i + 1}/{NUM_PASSES}")

    predictions = np.stack(predictions, axis=0)

    # Calculate mean prediction
    mean_prediction = np.mean(predictions, axis=0)

    # Calculate pixel-wise uncertainty
    uncertainty = np.var(predictions, axis=0)

    # Normalize uncertainty for visualization
    max_value = uncertainty.max()

    if max_value > 0:
        uncertainty_normalized = uncertainty / max_value
    else:
        uncertainty_normalized = uncertainty

    # Save results
    np.save(
        OUTPUT_DIR / "uncertainty_map.npy",
        uncertainty_normalized
    )

    np.save(
        OUTPUT_DIR / "mean_prediction.npy",
        mean_prediction
    )

    return image, mean_prediction, uncertainty_normalized


def main():

    image_files = sorted(IMAGE_DIR.glob("*.npy"))

    if not image_files:
        raise RuntimeError("No MRI images found!")

    image_path = image_files[0]

    image, prediction, uncertainty = calculate_uncertainty(
        image_path
    )

    # Binary segmentation
    predicted_mask = (prediction > 0.5).astype(np.float32)

    # Highlight high uncertainty
    threshold = 0.25

    low_confidence = uncertainty > threshold

    print("\nUncertainty calculation completed!")

    print(
        "Mean uncertainty:",
        round(float(uncertainty.mean()), 6)
    )

    print(
        "High uncertainty pixels:",
        int(low_confidence.sum())
    )

    # Display results
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original MRI")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(predicted_mask, cmap="gray")
    plt.title("Predicted Segmentation")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image, cmap="gray")
    plt.imshow(
        uncertainty,
        cmap="jet",
        alpha=0.6,
        vmin=0,
        vmax=1
    )
    plt.contour(
        low_confidence,
        levels=[0.5],
        colors="white"
    )
    plt.title("Uncertainty Heatmap")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
