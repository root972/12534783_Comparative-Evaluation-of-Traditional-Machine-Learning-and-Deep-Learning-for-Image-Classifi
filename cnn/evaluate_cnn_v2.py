
import numpy as np
import tensorflow as tf
import time

from pathlib import Path
from tensorflow.keras.datasets import mnist
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# Load MNIST test data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)


# Preprocess test images
x_test = x_test.astype("float32") / 255.0
x_test = np.expand_dims(x_test, axis=-1)

print("\nAfter preprocessing:")
print("Test images:", x_test.shape)


# Load CNN Version 2
model_path = Path(__file__).parent / "cnn_model_v2.keras"
model = tf.keras.models.load_model(model_path)

print("\nCNN Version 2 loaded successfully!")


# Generate predictions
print("\nMaking predictions...")

start_time = time.time()

predictions = model.predict(x_test)

prediction_time = time.time() - start_time


# Convert probabilities into predicted digit labels
y_pred = np.argmax(predictions, axis=1)

print("\nPredictions completed!")
print("Number of predictions:", len(y_pred))
print("Prediction time:", round(prediction_time, 2), "seconds")


# Calculate test accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nCNN Version 2 Test Accuracy:", round(accuracy * 100, 2), "%")


# Calculate precision, recall and F1-score
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
