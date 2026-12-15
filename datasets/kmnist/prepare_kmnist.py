
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

data_path = Path(__file__).parent

# Load KMNIST training data
x_train = np.load(data_path / "kmnist-train-imgs.npz")["arr_0"]
y_train = np.load(data_path / "kmnist-train-labels.npz")["arr_0"]

# Load official test data
x_test = np.load(data_path / "kmnist-test-imgs.npz")["arr_0"]
y_test = np.load(data_path / "kmnist-test-labels.npz")["arr_0"]

# Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("Training images:", x_train.shape)
print("Training labels:", y_train.shape)

print("Validation images:", x_val.shape)
print("Validation labels:", y_val.shape)

print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)

print("\nTraining examples per class:")
print(np.bincount(y_train))

print("\nValidation examples per class:")
print(np.bincount(y_val))
