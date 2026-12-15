
import numpy as np
import time
import tensorflow as tf

from pathlib import Path
from sklearn.model_selection import train_test_split


# Dataset folder
data_path = Path(__file__).resolve().parent.parent


# Load KMNIST training data
print("Loading KMNIST dataset...")

x_train = np.load(data_path / "kmnist-train-imgs.npz")["arr_0"]
y_train = np.load(data_path / "kmnist-train-labels.npz")["arr_0"]


# Split training and validation data
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)


# Normalize pixel values (0-255 to 0-1)
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0


# Add channel dimension
x_train = np.expand_dims(x_train, axis=-1)
x_val = np.expand_dims(x_val, axis=-1)

print("Training input shape:", x_train.shape)
print("Validation input shape:", x_val.shape)


# Build CNN model
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(10, activation="softmax")
])


# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


# Display model architecture
model.summary()


# Train CNN
print("\nTraining KMNIST CNN...")

start_time = time.time()

history = model.fit(
    x_train,
    y_train,
    epochs=20,
    batch_size=128,
    validation_data=(x_val, y_val)
)

training_time = time.time() - start_time


# Display training results
print("\nTraining completed!")

print("Training time:", round(training_time, 2), "seconds")

print(
    "Final training accuracy:",
    round(history.history["accuracy"][-1] * 100, 2),
    "%"
)

print(
    "Final validation accuracy:",
    round(history.history["val_accuracy"][-1] * 100, 2),
    "%"
)

print(
    "Best validation accuracy:",
    round(max(history.history["val_accuracy"]) * 100, 2),
    "%"
)


# Save trained model
model_path = Path(__file__).parent / "cnn_kmnist_model.keras"

model.save(model_path)

print("\nCNN model saved successfully!")
print("Saved to:", model_path)
