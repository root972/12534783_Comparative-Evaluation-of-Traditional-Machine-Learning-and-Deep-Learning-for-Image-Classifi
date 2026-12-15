
import numpy as np
import tensorflow as tf

from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from pathlib import Path
import time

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

# Display dataset shapes
print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)
print("Test images:", x_test.shape)

print("\nTraining labels:", y_train.shape)
print("Validation labels:", y_val.shape)
print("Test labels:", y_test.shape)





# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Add channel dimension (grayscale = 1 channel)
x_train = np.expand_dims(x_train, axis=-1)
x_val = np.expand_dims(x_val, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

# Display new shapes and value range
print("\nAfter preprocessing:")
print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)
print("Test images:", x_test.shape)

print("\nPixel value range:", x_train.min(), "to", x_train.max())




                                   # Build CNN model
model = tf.keras.Sequential([


  # Input layer
    tf.keras.layers.Input(shape=(28, 28, 1)),

    # First convolutional layer
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu",
    
    ),

    # First pooling layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second convolutional layer
    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),

    # Second pooling layer
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Convert feature maps into a vector
    tf.keras.layers.Flatten(),

    # Fully connected layer
    tf.keras.layers.Dense(128, activation="relu"),

    # Dropout to reduce overfitting
    tf.keras.layers.Dropout(0.3),

    # Output layer: 10 digit classes
    tf.keras.layers.Dense(10, activation="softmax")
])

# Display model architecture
model.summary()




# Compile CNN model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN model compiled successfully!")




# Train CNN model
print("\nStarting CNN training...")

start_time = time.time()

history = model.fit(
    x_train,
    y_train,
    validation_data=(x_val, y_val),
    epochs=20,
    batch_size=128
)

training_time = time.time() - start_time

print("\nTraining completed!")
print("Training time:", round(training_time, 2), "seconds")



# Save trained CNN model
model_path = Path(__file__).parent / "cnn_model.keras"
model.save(model_path)

print("CNN model saved successfully!")