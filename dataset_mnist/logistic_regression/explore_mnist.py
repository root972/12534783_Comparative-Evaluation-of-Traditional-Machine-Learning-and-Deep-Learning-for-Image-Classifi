
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from urllib.request import urlretrieve

# Load dataset
dataset_path = Path.home() / ".keras" / "datasets" / "mnist.npz"
dataset_path.parent.mkdir(parents=True, exist_ok=True)
if not dataset_path.exists():
    urlretrieve(
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
        dataset_path,
    )

with np.load(dataset_path) as dataset:
    x_train, y_train = dataset["x_train"], dataset["y_train"]
    x_test, y_test = dataset["x_test"], dataset["y_test"]

# Basic information
print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Image dimensions:", x_train[0].shape)
print("Pixel data type:", x_train.dtype)
print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

# Display first 10 images
plt.figure(figsize=(12, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()
