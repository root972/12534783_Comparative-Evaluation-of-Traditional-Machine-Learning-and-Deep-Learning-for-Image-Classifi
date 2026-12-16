
from pathlib import Path

import numpy as np
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Split training and validation data
x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Flatten and normalize
x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_val = x_val.reshape(-1, 784).astype("float32") / 255.0

# Create model
model = LogisticRegression(
    max_iter=1000,
    solver="lbfgs"
)

# Train model
print("Training Logistic Regression...")
model.fit(x_train, y_train)

# Validate model
y_pred = model.predict(x_val)
accuracy = accuracy_score(y_val, y_pred)

print("Validation accuracy:", accuracy)




import joblib

joblib.dump(model, Path(__file__).parent / "logistic_model.pkl")
print("Model saved!")