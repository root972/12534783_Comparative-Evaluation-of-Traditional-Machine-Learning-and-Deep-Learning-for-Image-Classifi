import gzip
import json
import struct
import time
import numpy as np
import joblib
from pathlib import Path
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tensorflow import keras

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "shared"))
from distortions import add_gaussian_noise, rotate_images, NOISE_SIGMA, ROTATION_DEGREES, SEED

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent
LR_MODEL = BASE_DIR / "logistic_regression" / "logistic_fashion_tuned_model.pkl"
SVM_MODEL = BASE_DIR / "hog_svm" / "svm_fashion_tuned_model.pkl"
CNN_MODEL = BASE_DIR / "cnn" / "cnn_fashion_baseline.keras"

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


# Same HOG configuration as in extract_hog_features.py
def extract_hog(image):
    return hog(
        image.astype(np.float64),
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def compute_hog(images):
    features = Parallel(n_jobs=-1)(delayed(extract_hog)(img) for img in images)
    return np.array(features, dtype=np.float32)


# Test data and the three test conditions (all values on the 0-1 scale)
x_test_u8 = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")

conditions = {
    "clean": x_test_u8.astype(np.float64) / 255.0,
    "noisy": add_gaussian_noise(x_test_u8),
    "rotated": rotate_images(x_test_u8),
}

# Load models
lr_model = joblib.load(LR_MODEL)
svm_model = joblib.load(SVM_MODEL)
cnn_model = keras.models.load_model(CNN_MODEL)


def predict_lr(x):
    return lr_model.predict(x.reshape(len(x), -1))


def predict_svm(x):
    return svm_model.predict(compute_hog(x))


def predict_cnn(x):
    probs = cnn_model.predict(x.astype("float32")[..., np.newaxis], batch_size=128, verbose=0)
    return np.argmax(probs, axis=1)


models = {
    "Logistic Regression": predict_lr,
    "HOG + SVM": predict_svm,
    "CNN": predict_cnn,
}

print(f"Distortions: noise sigma={NOISE_SIGMA}, rotation={ROTATION_DEGREES} deg, seed={SEED}")

results = {}
report_lines = []

for cond_name, x in conditions.items():
    for model_name, predict in models.items():
        print(f"Evaluating {model_name} on {cond_name} images...")
        start = time.time()
        y_pred = predict(x)
        elapsed = time.time() - start

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        cm = confusion_matrix(y_test, y_pred)

        results[f"{model_name}|{cond_name}"] = {
            "accuracy": float(acc),
            "macro_f1": float(macro_f1),
            "prediction_time_seconds": elapsed,
            "confusion_matrix": cm.tolist(),
        }

        report_lines.append(f"=== {model_name} | {cond_name} ===")
        report_lines.append(f"Accuracy: {acc * 100:.2f} %   Prediction time: {elapsed:.2f} s")
        report_lines.append(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))
        report_lines.append("Confusion matrix:")
        report_lines.append(str(cm))
        report_lines.append("")

# Summary table
print("\n" + "=" * 62)
print("SUMMARY: test accuracy (%) and drop versus clean")
print("=" * 62)
print(f"{'Model':<22}{'Clean':>8}{'Noisy':>16}{'Rotated':>16}")
for model_name in models:
    clean = results[f"{model_name}|clean"]["accuracy"] * 100
    row = f"{model_name:<22}{clean:>8.2f}"
    for cond in ["noisy", "rotated"]:
        a = results[f"{model_name}|{cond}"]["accuracy"] * 100
        row += f"{a:>9.2f} ({a - clean:+.2f})"
    print(row)

# Save results
with open(OUT_DIR / "distortion_results_fashion.json", "w") as f:
    json.dump(
        {"noise_sigma": NOISE_SIGMA, "rotation_degrees": ROTATION_DEGREES, "seed": SEED, "results": results},
        f, indent=2,
    )
with open(OUT_DIR / "distortion_report_fashion.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

# Example images, for visually checking that the distortions look right
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for col in range(8):
        for row, cond in enumerate(["clean", "noisy", "rotated"]):
            axes[row, col].imshow(conditions[cond][col], cmap="gray", vmin=0, vmax=1)
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_title(cond, loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "distortion_examples_fashion.png", dpi=120)
    print("\nExample image saved: distortion_examples_fashion.png")
except ImportError:
    print("\n(matplotlib not installed, skipped the example image)")

print("Saved: distortion_results_fashion.json, distortion_report_fashion.txt")