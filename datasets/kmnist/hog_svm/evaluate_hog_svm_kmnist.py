
import numpy as np
import time
import joblib

from pathlib import Path
from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Dataset folder
data_path = Path(__file__).resolve().parent.parent

# Load official KMNIST test data
x_test = np.load(data_path / "kmnist-test-imgs.npz")["arr_0"]
y_test = np.load(data_path / "kmnist-test-labels.npz")["arr_0"]

print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)


# HOG feature extraction
def extract_hog_features(images):

    features = []

    for image in images:

        feature = hog(
            image,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        features.append(feature)

    return np.array(features)


# Extract HOG features
print("\nExtracting HOG features...")

x_test_hog = extract_hog_features(x_test)

print("Test HOG features:", x_test_hog.shape)


# Load tuned SVM model
model_path = Path(__file__).parent / "hog_svm_kmnist_tuned_model.pkl"

model = joblib.load(model_path)

print("\nTuned HOG + SVM model loaded successfully!")


# Evaluate model
print("\nEvaluating official test data...")

start_time = time.time()

y_pred = model.predict(x_test_hog)

prediction_time = time.time() - start_time


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n========== TEST RESULTS ==========")

print("Test accuracy:", round(accuracy * 100, 2), "%")
print("Correct predictions:", np.sum(y_pred == y_test))
print("Incorrect predictions:", np.sum(y_pred != y_test))
print("Prediction time:", round(prediction_time, 2), "seconds")


# Classification report
print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        digits=4
    )
)


# Confusion matrix
print("\n========== CONFUSION MATRIX ==========")

print(confusion_matrix(y_test, y_pred))
