
from pathlib import Path
import json
import numpy as np
import nibabel as nib
import cv2

from monai.apps import DecathlonDataset


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"

DATASET_NAME = "Task04_Hippocampus"

IMAGE_SIZE = 128

# Use only 8 patients for the initial experiment
MAX_PATIENTS = 8


# ==========================================
# STEP 1: AUTOMATIC DATASET DOWNLOAD
# ==========================================

def download_dataset():

    print("\nStarting MRI dataset download...")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    try:
        dataset = DecathlonDataset(
            root_dir=str(DATA_DIR),
            task=DATASET_NAME,
            section="training",
            download=True,
            cache_rate=0.0,
            num_workers=0
        )

        print("Dataset downloaded successfully!")

        return DATA_DIR / DATASET_NAME

    except Exception as error:
        print("Dataset download failed:", error)
        raise


# ==========================================
# STEP 2: IMAGE NORMALIZATION
# ==========================================

def normalize_image(image):

    image = image.astype(np.float32)

    nonzero = image != 0

    if not np.any(nonzero):
        return np.zeros_like(image)

    pixels = image[nonzero]

    mean = np.mean(pixels)
    std = np.std(pixels)

    if std < 1e-8:
        return np.zeros_like(image)

    image[nonzero] = (image[nonzero] - mean) / std

    image = np.clip(image, -5, 5) / 5.0

    return image


# ==========================================
# STEP 3: LOAD MRI AND MASK
# ==========================================

def load_volume(file_path):

    volume = nib.load(str(file_path)).get_fdata(
        dtype=np.float32
    )

    volume = np.squeeze(volume)

    if volume.ndim != 3:
        raise ValueError(
            f"Expected 3D volume, got shape {volume.shape}"
        )

    return volume


# ==========================================
# STEP 4: PREPROCESS EACH PATIENT
# ==========================================

def preprocess_patient(
    image_path,
    mask_path,
    patient_number
):

    image_volume = load_volume(image_path)
    mask_volume = load_volume(mask_path)

    if image_volume.shape != mask_volume.shape:
        print("Shape mismatch. Skipping patient.")
        return 0

    image_volume = normalize_image(image_volume)

    saved_count = 0

    depth = image_volume.shape[2]

    for z in range(depth):

        image_slice = image_volume[:, :, z]
        mask_slice = mask_volume[:, :, z]

        # Skip empty MRI slices
        if np.max(np.abs(image_slice)) == 0:
            continue

        # Retain positive slices and some negative slices
        if not np.any(mask_slice > 0) and z % 3 != 0:
            continue

        # Resize MRI image
        resized_image = cv2.resize(
            image_slice,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        # Convert segmentation into binary mask
        binary_mask = (mask_slice > 0).astype(np.uint8)

        resized_mask = cv2.resize(
            binary_mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        resized_mask = resized_mask.astype(np.uint8)

        filename = (
            f"patient_{patient_number:03d}_slice_{z:03d}"
        )

        # Save MRI image
        np.save(
            IMAGE_DIR / f"{filename}.npy",
            resized_image.astype(np.float32)
        )

        # Save segmentation mask
        np.save(
            MASK_DIR / f"{filename}.npy",
            resized_mask
        )

        saved_count += 1

    print(
        f"Patient {patient_number}: "
        f"{saved_count} slices saved"
    )

    return saved_count


# ==========================================
# STEP 5: MAIN PREPROCESSING FUNCTION
# ==========================================

def main():

    print("=" * 50)
    print("MEDICAL MRI DATASET PREPROCESSING")
    print("=" * 50)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    # Download dataset automatically
    dataset_dir = download_dataset()

    # Read dataset information
    json_path = dataset_dir / "dataset.json"

    if not json_path.exists():
        raise FileNotFoundError(
            f"dataset.json not found: {json_path}"
        )

    with open(json_path, "r") as file:
        dataset_info = json.load(file)

    training_data = dataset_info["training"]

    print("\nTotal available training patients:",
          len(training_data))

    selected_patients = training_data[:MAX_PATIENTS]

    total_slices = 0

    for index, patient in enumerate(selected_patients, start=1):

        image_path = dataset_dir / patient["image"].replace(
            "./", ""
        )

        mask_path = dataset_dir / patient["label"].replace(
            "./", ""
        )

        if not image_path.exists() or not mask_path.exists():
            print("Missing files. Skipping:", image_path)
            continue

        try:
            count = preprocess_patient(
                image_path,
                mask_path,
                index
            )

            total_slices += count

        except Exception as error:
            print(f"Patient {index} failed:", error)

    print("\n" + "=" * 50)
    print("PREPROCESSING COMPLETED")
    print("=" * 50)

    print("Patients selected:", len(selected_patients))
    print("Total 2D slices:", total_slices)
    print("Images directory:", IMAGE_DIR)
    print("Masks directory:", MASK_DIR)

    print("\nNext step: Build U-Net segmentation model.")


if __name__ == "__main__":
    main()
