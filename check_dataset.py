
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

image_dir = Path("dataset/images")
mask_dir = Path("dataset/masks")

images = sorted(image_dir.glob("*.npy"))
masks = sorted(mask_dir.glob("*.npy"))

print("Total images:", len(images))
print("Total masks:", len(masks))

if len(images) > 0:

    image = np.load(images[0])
    mask = np.load(mask_dir / images[0].name)

    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Mask classes:", np.unique(mask))

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(image, cmap="gray")
    plt.title("Original MRI")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(mask, cmap="gray")
    plt.title("Ground Truth Mask")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

else:
    print("No processed images found!")
