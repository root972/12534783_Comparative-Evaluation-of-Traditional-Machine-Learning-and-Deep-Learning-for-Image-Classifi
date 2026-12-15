
import gzip
import struct
import time
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = Path(__file__).resolve().parent


# Load Fashion-MNIST images
def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        return images.reshape(num_images, rows, cols)


# Load Fashion-MNIST labels
def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


# Load training data
x_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")


# Split training data into training and validation
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# Flatten images: 28x28 -> 784 features
x_train = x_train.reshape(len(x_train), 784)
x_val = x_val.reshape(len(x_val), 784)


# Normalize pixel values: 0-255 -> 0-1
x_train = x_train.astype(np.float32) / 255.0
x_val = x_val.astype(np.float32) / 255.0


print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)


# Train Logistic Regression
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)

print("\nTraining Logistic Regression...")

start_time = time.time()
model.fit(x_train, y_train)
training_time = time.time() - start_time


# Evaluate validation data
y_pred = model.predict(x_val)
val_accuracy = accuracy_score(y_val, y_pred)


# Save model
model_path = MODEL_DIR / "logistic_fashion_model.pkl"
joblib.dump(model, model_path)


print("\nTraining completed!")
print("Training time:", round(training_time, 2), "seconds")
print("Validation accuracy:", round(val_accuracy * 100, 2), "%")
print("Model saved to:", model_path)
