
from pathlib import Path
import numpy as np
import torch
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


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python train.py first."
        )

    model = UNet().to(DEVICE)

    state = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


def predict_image(image_path):

    model = load_model()

    image = np.load(image_path).astype(np.float32)

    image_tensor = torch.from_numpy(image)
    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        output = model(image_tensor)

        probability = torch.sigmoid(output)

        prediction = (probability > 0.5).float()

    prediction = prediction.squeeze().cpu().numpy()

    return image, prediction


def main():

    image_files = sorted(IMAGE_DIR.glob("*.npy"))

    if not image_files:
        raise RuntimeError("No MRI images found!")

    image_path = image_files[0]

    print("Selected MRI:", image_path.name)

    image, prediction = predict_image(image_path)

    # Save predicted mask
    output_path = OUTPUT_DIR / "predicted_mask.npy"

    np.save(output_path, prediction)

    print("Prediction completed!")
    print("Mask shape:", prediction.shape)
    print("Mask classes:", np.unique(prediction))
    print("Saved mask:", output_path)

    # Display results
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original MRI")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(prediction, cmap="gray")
    plt.title("Predicted Mask")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(image, cmap="gray")
    plt.imshow(prediction, cmap="jet", alpha=0.4)
    plt.title("Segmentation Overlay")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
