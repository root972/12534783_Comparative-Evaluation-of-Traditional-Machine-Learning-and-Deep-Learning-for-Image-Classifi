
import numpy as np
import joblib
import time

from pathlib import Path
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

# Flatten images and normalize pixel values
x_test = x_test.reshape(x_test.shape[0], -1)
x_test = x_test.astype("float32") / 255.0

print("\nAfter preprocessing:")
print("Test images:", x_test.shape)

# Load tuned Logistic Regression model
model_path = Path(__file__).parent / "logistic_kmnist_tuned_model.pkl"
model = joblib.load(model_path)

print("\nTuned Logistic Regression model loaded!")

# Generate predictions
print("\nMaking predictions...")

start_time = time.time()

y_pred = model.predict(x_test)

prediction_time = time.time() - start_time

print("Predictions completed!")
print("Prediction time:", round(prediction_time, 2), "seconds")

# Calculate test accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
