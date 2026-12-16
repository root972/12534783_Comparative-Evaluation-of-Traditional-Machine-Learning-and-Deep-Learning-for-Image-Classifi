
import gzip
import struct
import numpy as np
from pathlib import Path

# Dataset folder
DATA_DIR = Path("data")


def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        return images.reshape(num_images, rows, cols)


def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels


# Load dataset
x_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")

x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")


# Explore dataset
print("Fashion-MNIST Dataset Exploration")
print("---------------------------------")

print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)

print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)

print("Image dimensions:", x_train.shape[1:])
print("Data type:", x_train.dtype)

print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

print("Unique labels:", np.unique(y_train))

print("\nClass distribution:")
for label, count in zip(*np.unique(y_train, return_counts=True)):
    print(f"Class {label}: {count} images")


# Fashion-MNIST class names
class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]

print("\nClass mapping:")
for i, name in enumerate(class_names):
    print(f"{i}: {name}")
