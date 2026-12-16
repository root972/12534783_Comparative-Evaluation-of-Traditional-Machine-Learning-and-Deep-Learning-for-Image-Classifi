
import numpy as np
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split

# Load MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Split training data into training and validation sets
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Flatten images: 28x28 -> 784
x_train = x_train.reshape(x_train.shape[0], 784)
x_val = x_val.reshape(x_val.shape[0], 784)
x_test = x_test.reshape(x_test.shape[0], 784)

# Normalize pixel values: 0-255 -> 0-1
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Display results
print("Training data:", x_train.shape)
print("Validation data:", x_val.shape)
print("Testing data:", x_test.shape)
print("Pixel range:", x_train.min(), "-", x_train.max())
print("Labels:", y_train.shape, y_val.shape, y_test.shape)
