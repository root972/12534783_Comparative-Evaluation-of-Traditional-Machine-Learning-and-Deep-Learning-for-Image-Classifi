
import gzip
import struct
import time
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = Path(__file__).resolve().parent


# Load images
def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        return images.reshape(num_images, rows, cols)


# Load labels
def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


# Load official test data
x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")


# Flatten and normalize
x_test = x_test.reshape(len(x_test), 784).astype(np.float32) / 255.0


# Load tuned model
model_path = MODEL_DIR / "logistic_fashion_tuned_model.pkl"
model = joblib.load(model_path)


print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)


# Predict
print("\nEvaluating Logistic Regression...")

start_time = time.time()
y_pred = model.predict(x_test)
prediction_time = time.time() - start_time


# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
correct = np.sum(y_pred == y_test)
incorrect = np.sum(y_pred != y_test)


# Class names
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


print("\nEvaluation Results")
print("------------------")
print("Test accuracy:", round(accuracy * 100, 2), "%")
print("Correct predictions:", correct)
print("Incorrect predictions:", incorrect)
print("Prediction time:", round(prediction_time, 2), "seconds")


# Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=class_names,
        digits=4
    )
)


# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
