import torch
import cv2
import streamlit
import nibabel
import numpy
import sklearn

print("=" * 45)
print("MEDICAL IMAGE SEGMENTATION PROJECT")
print("=" * 45)

print("PyTorch Version:", torch.__version__)
print("OpenCV Version:", cv2.__version__)
print("NumPy Version:", numpy.__version__)
print("Streamlit Version:", streamlit.__version__)

print("CUDA Available:", torch.cuda.is_available())

print("\nAll Libraries Imported Successfully!")
print("Project Setup Completed!")