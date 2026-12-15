
import numpy as np
import time

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


# Load KMNIST dataset
data_path = Path(__file__).parent

x_train = np.load(data_path / "kmnist-train-imgs.npz")["arr_0"]
y_train = np.load(data_path / "kmnist-train-labels.npz")["arr_0"]

x_test = np.load(data_path / "kmnist-test-imgs.npz")["arr_0"]
y_test = np.load(data_path / "kmnist-test-labels.npz")["arr_0"]


# Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# Flatten images from 28x28 to 784 features
x_train = x_train.reshape(x_train.shape[0], -1)
x_val = x_val.reshape(x_val.shape[0], -1)
x_test = x_test.reshape(x_test.shape[0], -1)


# Normalize pixel values (0-255 to 0-1)
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


print("Training data:", x_train.shape)
print("Validation data:", x_val.shape)
print("Test data:", x_test.shape)


# Build Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)


# Train model
print("\nTraining Logistic Regression...")

start_time = time.time()

model.fit(x_train, y_train)

training_time = time.time() - start_time

print("\nTraining completed!")
print("Training time:", round(training_time, 2), "seconds")


# Evaluate on validation data
print("\nEvaluating validation data...")

y_val_pred = model.predict(x_val)

val_accuracy = accuracy_score(y_val, y_val_pred)

print("Validation accuracy:", round(val_accuracy * 100, 2), "%")


# Save trained model
import joblib

model_path = data_path / "logistic_kmnist_model.pkl"
joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Saved to:", model_path)
