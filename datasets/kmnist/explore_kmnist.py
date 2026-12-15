
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Dataset folder
data_path = Path(__file__).parent

# Load KMNIST files
x_train = np.load(data_path / "kmnist-train-imgs.npz")["arr_0"]
y_train = np.load(data_path / "kmnist-train-labels.npz")["arr_0"]

x_test = np.load(data_path / "kmnist-test-imgs.npz")["arr_0"]
y_test = np.load(data_path / "kmnist-test-labels.npz")["arr_0"]

# Display dataset information
print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)
print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)

print("\nImage dimensions:", x_train.shape[1:])
print("Data type:", x_train.dtype)
print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

print("\nUnique labels:", np.unique(y_train))
print("Training examples per class:", np.bincount(y_train))

# Display 10 sample images
plt.figure(figsize=(12, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap="gray")
    plt.title(f"Label: {y_train[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()
