
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from model import UNet


BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "dataset" / "images"
MASK_DIR = BASE_DIR / "dataset" / "masks"

MODEL_PATH = BASE_DIR / "models" / "unet_model.pth"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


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
    model.eval()

    return model


def calculate_metrics(prediction, ground_truth):

    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    tp = np.logical_and(
        prediction,
        ground_truth
    ).sum()

    fp = np.logical_and(
        prediction,
        ~ground_truth
    ).sum()

    fn = np.logical_and(
        ~prediction,
        ground_truth
    ).sum()

    # Dice coefficient
    dice = (
        2 * tp / (2 * tp + fp + fn + 1e-8)
    )

    # Intersection over Union
    iou = (
        tp / (tp + fp + fn + 1e-8)
    )

    # Precision
    precision = (
        tp / (tp + fp + 1e-8)
    )

    # Recall
    recall = (
        tp / (tp + fn + 1e-8)
    )

    return dice, iou, precision, recall


def predict(model, image):

    image_tensor = torch.from_numpy(
        image.astype(np.float32)
    )

    image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        output = model(image_tensor)

        probability = torch.sigmoid(output)

        prediction = (probability > 0.5).float()

    return prediction.squeeze().cpu().numpy()


def main():

    model = load_model()

    image_files = sorted(IMAGE_DIR.glob("*.npy"))

    if not image_files:
        raise RuntimeError("No MRI images found!")

    dice_scores = []
    iou_scores = []
    precision_scores = []
    recall_scores = []

    print("\nStarting Model Evaluation...\n")

    for image_file in image_files:

        mask_file = MASK_DIR / image_file.name

        if not mask_file.exists():
            continue

        image = np.load(image_file).astype(np.float32)

        ground_truth = np.load(mask_file).astype(np.float32)

        prediction = predict(model, image)

        dice, iou, precision, recall = calculate_metrics(
            prediction,
            ground_truth
        )

        dice_scores.append(dice)
        iou_scores.append(iou)
        precision_scores.append(precision)
        recall_scores.append(recall)

    if not dice_scores:
        raise RuntimeError("No matching image-mask pairs found!")

    # Average metrics
    results = {
        "Dice": np.mean(dice_scores),
        "IoU": np.mean(iou_scores),
        "Precision": np.mean(precision_scores),
        "Recall": np.mean(recall_scores)
    }

    print("Evaluation Results")
    print("------------------------------")

    for metric, value in results.items():

        print(f"{metric}: {value:.4f}")

    print("------------------------------")

    print("Images evaluated:", len(dice_scores))

    # Save evaluation results
    with open(OUTPUT_DIR / "evaluation_results.txt", "w") as file:

        for metric, value in results.items():

            file.write(f"{metric}: {value:.4f}\n")

        file.write(
            f"Images evaluated: {len(dice_scores)}\n"
        )

    # Plot metrics
    plt.figure(figsize=(9, 5))

    plt.bar(
        list(results.keys()),
        list(results.values())
    )

    plt.ylim(0, 1)
    plt.title("U-Net Model Evaluation")
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metrics")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "evaluation_metrics.png"
    )

    plt.show()

    print("\nEvaluation completed!")
    print("Results saved in outputs folder.")


if __name__ == "__main__":
    main()
