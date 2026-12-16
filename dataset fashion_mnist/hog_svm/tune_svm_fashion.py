import time
import numpy as np
import joblib
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

HOG_DIR = Path(__file__).resolve().parent

# Load cached HOG features
data = np.load(HOG_DIR / "hog_features.npz")
f_train, y_train = data["f_train"], data["y_train"]
f_val, y_val = data["f_val"], data["y_val"]

# C=10 was already trained in train_svm_fashion.py (same settings),
# so we reuse that model and its recorded training time.
BASELINE_TRAIN_TIME = 504.6  # seconds, from the baseline run

results = []
models = {}

print("Starting SVM tuning (RBF, gamma=scale)...")

# C = 10: reuse baseline
print("\nC = 10 (reusing baseline model)")
baseline = joblib.load(HOG_DIR / "svm_fashion_model.pkl")
acc = accuracy_score(y_val, baseline.predict(f_val))
print(f"Validation accuracy: {acc * 100:.2f} %")
print(f"Training time: {BASELINE_TRAIN_TIME:.2f} seconds (from baseline run)")
results.append((10, acc, BASELINE_TRAIN_TIME))
models[10] = baseline

# C = 1 and C = 100: train new models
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

# Select best C by validation accuracy
best_C, best_acc, _ = max(results, key=lambda r: r[1])

print("\n--------------------------------")
print("Tuning completed!")
print("Summary:")
for C, acc, t in sorted(results):
    print(f"  C = {C:<4} val acc = {acc * 100:.2f} %   time = {t:.1f} s")
print(f"Best C: {best_C}")
print(f"Best validation accuracy: {best_acc * 100:.2f} %")

model_path = HOG_DIR / "svm_fashion_tuned_model.pkl"
joblib.dump(models[best_C], model_path)
print("Best model saved to:", model_path)