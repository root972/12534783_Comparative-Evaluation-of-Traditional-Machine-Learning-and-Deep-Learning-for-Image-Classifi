
from pathlib import Path

import joblib
import numpy as np
from tensorflow.keras.datasets import mnist
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load MNIST test data
(_, _), (x_test, y_test) = mnist.load_data()

# Flatten and normalize test images
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

# Load trained Logistic Regression model
model = joblib.load(Path(__file__).parent / "logistic_model.pkl")

# Make predictions
y_pred = model.predict(x_test)

# Calculate evaluation metrics
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average="weighted"))
print("Recall:", recall_score(y_test, y_pred, average="weighted"))
print("F1-score:", f1_score(y_test, y_pred, average="weighted"))

# Detailed report for each digit
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
