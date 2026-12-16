import time
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

HOG_DIR = Path(__file__).resolve().parent

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

# Load cached HOG features (test set only is used here)
data = np.load(HOG_DIR / "hog_features.npz")
f_test, y_test = data["f_test"], data["y_test"]

print("Test features:", f_test.shape)
print("Test labels:", y_test.shape)

# Load the tuned model (C = 100)
model = joblib.load(HOG_DIR / "svm_fashion_tuned_model.pkl")
print("\nLoaded model:", model)

# Predict
print("\nEvaluating HOG + SVM...")
start = time.time()
y_pred = model.predict(f_test)
pred_time = time.time() - start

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