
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


# Load training data
x_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")


# Same training/validation split as baseline
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# Flatten and normalize
x_train = x_train.reshape(len(x_train), 784).astype(np.float32) / 255.0
x_val = x_val.reshape(len(x_val), 784).astype(np.float32) / 255.0


# Values to test
c_values = [0.1, 1, 10]

best_accuracy = 0
best_model = None
best_c = None

print("Starting Logistic Regression tuning...\n")


for c in c_values:

    model = LogisticRegression(
        C=c,
        max_iter=1000,
        solver="lbfgs"
    )

    print("Training with C =", c)

    start_time = time.time()
    model.fit(x_train, y_train)
    training_time = time.time() - start_time

    y_pred = model.predict(x_val)
    accuracy = accuracy_score(y_val, y_pred)

    print("Validation accuracy:", round(accuracy * 100, 2), "%")
    print("Training time:", round(training_time, 2), "seconds\n")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_c = c


# Save best model
model_path = MODEL_DIR / "logistic_fashion_tuned_model.pkl"
joblib.dump(best_model, model_path)


print("--------------------------------")
print("Tuning completed!")
print("Best C:", best_c)
print("Best validation accuracy:", round(best_accuracy * 100, 2), "%")
print("Best model saved to:", model_path)
