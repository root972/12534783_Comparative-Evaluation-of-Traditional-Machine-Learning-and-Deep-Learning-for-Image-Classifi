
import numpy as np
import tensorflow as tf
import time

from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from pathlib import Path


# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()


# Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# Normalize pixel values (0-255 to 0-1)
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0


# Add grayscale channel dimension
x_train = np.expand_dims(x_train, axis=-1)
x_val = np.expand_dims(x_val, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)


print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)
print("Test images:", x_test.shape)


# Build CNN Version 2 with Batch Normalization
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.BatchNormalization(),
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


# Train model
print("\nTraining CNN Version 2...")

start_time = time.time()

history = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=20,
    batch_size=128
)

training_time = time.time() - start_time


# Print training results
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


# Save Version 2 separately
model_path = Path(__file__).parent / "cnn_model_v2.keras"
model.save(model_path)

print("\nCNN Version 2 saved successfully!")
