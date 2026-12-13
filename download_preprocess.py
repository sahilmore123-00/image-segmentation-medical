
from pathlib import Path
import json
import numpy as np
import nibabel as nib
import cv2

from monai.apps import DecathlonDataset


# =====================================
# PROJECT SETTINGS
# =====================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "dataset"
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"

DATASET_NAME = "Task04_Hippocampus"

IMAGE_SIZE = 128
MAX_PATIENTS = 8


# =====================================
# STEP 1: DOWNLOAD DATASET
# =====================================

def download_dataset():

    print("\nDownloading MRI dataset...")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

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


# =====================================
# STEP 2: NORMALIZE MRI IMAGE
# =====================================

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


# =====================================
# STEP 3: LOAD MRI VOLUME
# =====================================

def load_volume(file_path):

    volume = nib.load(str(file_path)).get_fdata(
        dtype=np.float32
    )

    volume = np.squeeze(volume)

    if volume.ndim != 3:
        raise ValueError(
            f"Expected 3D image, got {volume.shape}"
        )

    return volume


# =====================================
# STEP 4: PREPROCESS PATIENT
# =====================================

def preprocess_patient(image_path, mask_path, patient_id):

    image_volume = load_volume(image_path)
    mask_volume = load_volume(mask_path)

    if image_volume.shape != mask_volume.shape:
        print("Shape mismatch. Skipping patient.")
        return 0

    image_volume = normalize_image(image_volume)

    saved_slices = 0

    for z in range(image_volume.shape[2]):

        image_slice = image_volume[:, :, z]
        mask_slice = mask_volume[:, :, z]

        # Skip empty slices
        if np.max(np.abs(image_slice)) == 0:
            continue

        # Keep tumor-positive slices and
        # some background slices
        if not np.any(mask_slice > 0) and z % 3 != 0:
            continue

        # Resize MRI
        resized_image = cv2.resize(
            image_slice,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        # Binary segmentation mask
        binary_mask = (mask_slice > 0).astype(np.uint8)

        resized_mask = cv2.resize(
            binary_mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        filename = f"patient_{patient_id:03d}_slice_{z:03d}"

        np.save(
            IMAGE_DIR / f"{filename}.npy",
            resized_image.astype(np.float32)
        )

        np.save(
            MASK_DIR / f"{filename}.npy",
            resized_mask.astype(np.uint8)
        )

        saved_slices += 1

    print(
        f"Patient {patient_id}: "
        f"{saved_slices} slices saved"
    )

    return saved_slices


# =====================================
# STEP 5: MAIN FUNCTION
# =====================================

def main():

    print("=" * 45)
    print("MEDICAL MRI PREPROCESSING")
    print("=" * 45)

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    # Download dataset
    dataset_dir = download_dataset()

    # Read dataset information
    json_path = dataset_dir / "dataset.json"

    with open(json_path, "r") as file:
        dataset_info = json.load(file)

    training_data = dataset_info["training"]

    print("Total patients:", len(training_data))

    selected_patients = training_data[:MAX_PATIENTS]

    total_slices = 0

    for patient_id, patient in enumerate(
        selected_patients, start=1
    ):

        image_path = dataset_dir / patient["image"].replace(
            "./", ""
        )

        mask_path = dataset_dir / patient["label"].replace(
            "./", ""
        )

        if not image_path.exists() or not mask_path.exists():
            print("Files not found:", image_path)
            continue

        try:

            count = preprocess_patient(
                image_path,
                mask_path,
                patient_id
            )

            total_slices += count

        except Exception as error:

            print("Processing error:", error)

    print("\n" + "=" * 45)
    print("PREPROCESSING COMPLETED")
    print("=" * 45)

    print("Patients processed:", len(selected_patients))
    print("Total slices saved:", total_slices)
    print("Images:", IMAGE_DIR)
    print("Masks:", MASK_DIR)


if __name__ == "__main__":
    main()
