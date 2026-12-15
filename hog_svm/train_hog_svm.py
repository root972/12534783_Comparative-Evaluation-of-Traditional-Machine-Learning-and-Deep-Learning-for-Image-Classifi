
import numpy as np
import joblib
import time

from pathlib import Path
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from skimage.feature import hog

# Load MNIST
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Split training data into training and validation
x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Extract HOG features
print("Extracting HOG features...")

def extract_hog(images):
    return np.array([
        hog(
            image,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )
        for image in images
    ])

x_train_hog = extract_hog(x_train)
x_val_hog = extract_hog(x_val)

print("Training features:", x_train_hog.shape)
print("Validation features:", x_val_hog.shape)

# Create SVM model
model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale"
)

# Train SVM
print("\nTraining HOG + SVM...")
start_time = time.time()

model.fit(x_train_hog, y_train)

training_time = time.time() - start_time

print("Training completed!")
print("Training time:", round(training_time, 2), "seconds")

# Validate model
print("\nEvaluating validation data...")

y_pred = model.predict(x_val_hog)
accuracy = accuracy_score(y_val, y_pred)

print("Validation accuracy:", accuracy)

# Save model
results_dir = Path(__file__).parent
joblib.dump(model, results_dir / "hog_svm_model.pkl")

print("Model saved!")
