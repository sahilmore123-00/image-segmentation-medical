
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

from model import UNet


# Project directories
BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "dataset" / "images"
MASK_DIR = BASE_DIR / "dataset" / "masks"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Training settings
IMAGE_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 15
LEARNING_RATE = 0.001


# Select device
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# Dataset class
class MedicalDataset(Dataset):

    def __init__(self, image_dir, mask_dir):

        self.image_files = sorted(image_dir.glob("*.npy"))
        self.mask_dir = mask_dir

        self.valid_files = []

        for image_file in self.image_files:

            mask_file = mask_dir / image_file.name

            if mask_file.exists():
                self.valid_files.append(image_file)

        if not self.valid_files:
            raise RuntimeError(
                "No matching image-mask pairs found. "
                "Check dataset/images and dataset/masks."
            )

        print("Total image-mask pairs:", len(self.valid_files))

    def __len__(self):
        return len(self.valid_files)

    def __getitem__(self, index):

        image_file = self.valid_files[index]
        mask_file = self.mask_dir / image_file.name

        image = np.load(image_file).astype(np.float32)
        mask = np.load(mask_file).astype(np.float32)

        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# Dice loss
class DiceLoss(nn.Module):

    def forward(self, predictions, targets):

        predictions = torch.sigmoid(predictions)

        predictions = predictions.reshape(-1)
        targets = targets.reshape(-1)

        intersection = (predictions * targets).sum()

        dice = (
            (2.0 * intersection + 1e-6) /
            (predictions.sum() + targets.sum() + 1e-6)
        )

        return 1 - dice


# Dice score
def dice_score(predictions, targets):

    predictions = torch.sigmoid(predictions)
    predictions = (predictions > 0.5).float()

    intersection = (predictions * targets).sum()

    dice = (
        (2.0 * intersection + 1e-6) /
        (predictions.sum() + targets.sum() + 1e-6)
    )

    return dice.item()


# Main training function
def main():

    dataset = MedicalDataset(IMAGE_DIR, MASK_DIR)

    if len(dataset) < 2:
        raise RuntimeError(
            "At least two image-mask pairs are needed "
            "for training and validation."
        )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = UNet().to(DEVICE)

    criterion = DiceLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_dice = -1.0

    print("\nStarting U-Net Training...\n")

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0

        for images, masks in train_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, masks)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        # Validation
        model.eval()

        total_dice = 0

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                outputs = model(images)

                total_dice += dice_score(outputs, masks)

        average_dice = total_dice / len(val_loader)

        print(
            f"Epoch [{epoch+1}/{EPOCHS}] "
            f"Loss: {average_loss:.4f} "
            f"Validation Dice: {average_dice:.4f}"
        )

        if average_dice > best_dice:

            best_dice = average_dice

            torch.save(
                model.state_dict(),
                MODEL_DIR / "unet_model.pth"
            )

    print("\nTraining Completed!")
    print("Best Validation Dice:", round(best_dice, 4))
    print("Model saved in:", MODEL_DIR / "unet_model.pth")


if __name__ == "__main__":
    main()
