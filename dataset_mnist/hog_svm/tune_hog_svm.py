import time
import numpy as np
import joblib
from pathlib import Path
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import mnist

OUT_DIR = Path(__file__).resolve().parent

(x_full, y_full), _ = mnist.load_data()

x_train, x_val, y_train, y_val = train_test_split(
    x_full, y_full, test_size=0.2, random_state=42, stratify=y_full
)


# Same HOG as the original MNIST training script: raw 0-255 pixels, no division by 255
def extract_hog(image):
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def compute_hog(images):
    features = Parallel(n_jobs=-1)(delayed(extract_hog)(img) for img in images)
    return np.array(features, dtype=np.float32)


print("Extracting HOG features...")
f_train = compute_hog(x_train)
f_val = compute_hog(x_val)
print("HOG train:", f_train.shape, "| HOG validation:", f_val.shape)

results = []
models = {}

# C = 10: reuse the existing trained model (training time was not recorded by this script)
print("\nC = 10 (reusing existing hog_svm_model.pkl)")
baseline = joblib.load(OUT_DIR / "hog_svm_model.pkl")
acc = accuracy_score(y_val, baseline.predict(f_val))
print(f"Validation accuracy: {acc * 100:.2f} %")
results.append((10, acc, None))
models[10] = baseline

for C in [1, 100]:
    print(f"\nTraining with C = {C}")
    model = SVC(kernel="rbf", C=C, gamma="scale")

    start = time.time()
    model.fit(f_train, y_train)
    train_time = time.time() - start

    acc = accuracy_score(y_val, model.predict(f_val))
    print(f"Validation accuracy: {acc * 100:.2f} %")
    print(f"Training time: {train_time:.2f} seconds")

    results.append((C, acc, train_time))
    models[C] = model

best_C, best_acc, _ = max(results, key=lambda r: r[1])

print("\n--------------------------------")
print("Tuning completed!")
for C, acc, t in sorted(results):
    t_text = f"{t:.1f} s" if t is not None else "from earlier run"
    print(f"  C = {C:<4} val acc = {acc * 100:.2f} %   time = {t_text}")
print(f"Best C: {best_C}")
print(f"Best validation accuracy: {best_acc * 100:.2f} %")

model_path = OUT_DIR / "hog_svm_tuned_model.pkl"
joblib.dump(models[best_C], model_path)
print("Best model saved to:", model_path)