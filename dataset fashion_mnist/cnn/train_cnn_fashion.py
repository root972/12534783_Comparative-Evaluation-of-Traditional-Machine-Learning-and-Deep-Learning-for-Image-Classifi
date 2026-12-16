import argparse
import gzip
import json
import struct
import time
import numpy as np
import tensorflow as tf
from pathlib import Path
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

# Arguments: lets us run the baseline and the architectural variant with the same script
parser = argparse.ArgumentParser()
parser.add_argument("--name", default="baseline", help="Run name, used in saved file names")
parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate (0 = no dropout layer)")
args = parser.parse_args()

# Reproducibility
SEED = 42
keras.utils.set_random_seed(SEED)

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent


def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        return images.reshape(num_images, rows, cols)


def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


# Load training data and create the same split as the other experiments
x_full = load_images("train-images-idx3-ubyte.gz")
y_full = load_labels("train-labels-idx1-ubyte.gz")

x_train, x_val, y_train, y_val = train_test_split(
    x_full, y_full, test_size=12000, random_state=SEED, stratify=y_full
)

# Normalize to 0-1 and keep image shape, add channel dimension: (N, 28, 28, 1)
x_train = (x_train / 255.0).astype("float32")[..., np.newaxis]
x_val = (x_val / 255.0).astype("float32")[..., np.newaxis]

print("Run name:", args.name, "| Dropout:", args.dropout)
print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)

# Build the CNN
model_layers = [
    keras.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
]
if args.dropout > 0:
    model_layers.append(layers.Dropout(args.dropout))
model_layers.append(layers.Dense(10, activation="softmax"))

model = keras.Sequential(model_layers)
model.summary()

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Early stopping on validation loss
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)

# Train
print("\nTraining CNN...")
start = time.time()
history = model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=20,
    batch_size=128,
    callbacks=[early_stop],
    verbose=2,
)
train_time = time.time() - start

epochs_run = len(history.history["loss"])
best_epoch = int(np.argmin(history.history["val_loss"])) + 1
val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)

print("\nTraining completed!")
print(f"Training time: {train_time:.1f} seconds")
print(f"Epochs run: {epochs_run} (best epoch: {best_epoch})")
print(f"Validation loss: {val_loss:.4f}")
print(f"Validation accuracy: {val_acc * 100:.2f} %")

# Save model and training history
model_path = OUT_DIR / f"cnn_fashion_{args.name}.keras"
model.save(model_path)

history_path = OUT_DIR / f"cnn_fashion_{args.name}_history.json"
with open(history_path, "w") as f:
    json.dump(
        {
            "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
            "train_time_seconds": train_time,
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "val_accuracy": float(val_acc),
            "val_loss": float(val_loss),
            "dropout": args.dropout,
        },
        f,
        indent=2,
    )

print("Model saved to:", model_path)
print("History saved to:", history_path)