
import numpy as np
import time
import joblib

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


# Dataset folder (parent of logistic_regression)
data_path = Path(__file__).resolve().parent.parent

# Load KMNIST training data
x_train = np.load(data_path / "kmnist-train-imgs.npz")["arr_0"]
y_train = np.load(data_path / "kmnist-train-labels.npz")["arr_0"]


# Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# Flatten images into 784 features
x_train = x_train.reshape(x_train.shape[0], -1)
x_val = x_val.reshape(x_val.shape[0], -1)


# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0


# Hyperparameter values to test
c_values = [0.1, 1, 10]

best_accuracy = 0
best_model = None
best_c = None


# Train and evaluate each configuration
for c in c_values:

    print(f"\nTraining Logistic Regression with C={c}...")

    model = LogisticRegression(
        C=c,
        max_iter=1000,
        solver="lbfgs"
    )

    start_time = time.time()

    model.fit(x_train, y_train)

    training_time = time.time() - start_time

    # Evaluate on validation data
    y_val_pred = model.predict(x_val)

    val_accuracy = accuracy_score(y_val, y_val_pred)

    print("Validation accuracy:", round(val_accuracy * 100, 2), "%")
    print("Training time:", round(training_time, 2), "seconds")

    # Keep the best configuration
    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_model = model
        best_c = c


# Save the best tuned model separately
model_path = Path(__file__).parent / "logistic_kmnist_tuned_model.pkl"

joblib.dump(best_model, model_path)

print("\nHyperparameter tuning completed!")
print("Best C value:", best_c)
print("Best validation accuracy:", round(best_accuracy * 100, 2), "%")
print("Best model saved to:", model_path)
