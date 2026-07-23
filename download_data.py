"""
Download the 38-Cloud dataset using kagglehub
"""
import kagglehub

# Download latest version
path = kagglehub.dataset_download("sorour/38cloud-cloud-segmentation-in-satellite-images")
print("Path to dataset files:", path)
