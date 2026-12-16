import argparse
import gzip
import struct
import time
import numpy as np
from pathlib import Path
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="baseline", help="Name of the saved model to evaluate")
args = parser.parse_args()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = Path(__file__).resolve().parent

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        return images.reshape(num_images, rows, cols)


def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


# Load official test set, same preprocessing as training: 0-1 scaling + channel dim
x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")
x_test = (x_test / 255.0).astype("float32")[..., np.newaxis]

print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)

# Load model
model_path = MODEL_DIR / f"cnn_fashion_{args.name}.keras"
model = keras.models.load_model(model_path)
print("Loaded model:", model_path.name)

# Predict
print("\nEvaluating CNN...")
start = time.time()
probs = model.predict(x_test, batch_size=128, verbose=0)
pred_time = time.time() - start
y_pred = np.argmax(probs, axis=1)

acc = accuracy_score(y_test, y_pred)
correct = int((y_pred == y_test).sum())

print("\nEvaluation Results")
print("------------------")
print(f"Test accuracy: {acc * 100:.2f} %")
print(f"Correct predictions: {correct}")
print(f"Incorrect predictions: {len(y_test) - correct}")
print(f"Prediction time: {pred_time:.2f} seconds")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))