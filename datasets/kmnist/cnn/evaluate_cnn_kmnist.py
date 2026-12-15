
import numpy as np
import time
import tensorflow as tf

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Dataset folder
data_path = Path(__file__).resolve().parent.parent


# Load official KMNIST test data
print("Loading KMNIST test dataset...")

x_test = np.load(data_path / "kmnist-test-imgs.npz")["arr_0"]
y_test = np.load(data_path / "kmnist-test-labels.npz")["arr_0"]

print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)


# Normalize pixel values
x_test = x_test.astype("float32") / 255.0


# Add channel dimension
x_test = np.expand_dims(x_test, axis=-1)

print("Test input shape:", x_test.shape)


# Load trained CNN model
model_path = Path(__file__).parent / "cnn_kmnist_model.keras"

model = tf.keras.models.load_model(model_path)

print("\nCNN model loaded successfully!")


# Evaluate model
print("\nEvaluating official test data...")

start_time = time.time()

y_prob = model.predict(x_test)

prediction_time = time.time() - start_time

# Convert probabilities to predicted class labels
y_pred = np.argmax(y_prob, axis=1)


# Calculate accuracy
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
