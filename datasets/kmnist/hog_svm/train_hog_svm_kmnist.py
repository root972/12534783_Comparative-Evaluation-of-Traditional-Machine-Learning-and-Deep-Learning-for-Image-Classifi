
import numpy as np
import time
import joblib

from pathlib import Path
from skimage.feature import hog
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# Dataset folder
data_path = Path(__file__).resolve().parent.parent

# Load KMNIST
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


# HOG feature extraction function
def extract_hog_features(images):

    features = []

    for image in images:

        feature = hog(
            image,
            orientations=9,
            pixels_per_cell=(4, 4),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        features.append(feature)

    return np.array(features)


# Extract HOG features
print("Extracting HOG features...")

x_train_hog = extract_hog_features(x_train)
x_val_hog = extract_hog_features(x_val)

print("Training features:", x_train_hog.shape)
print("Validation features:", x_val_hog.shape)


# Build SVM model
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

print("\nTraining completed!")
print("Training time:", round(training_time, 2), "seconds")


# Evaluate validation data
print("\nEvaluating validation data...")

y_val_pred = model.predict(x_val_hog)

val_accuracy = accuracy_score(y_val, y_val_pred)

print("Validation accuracy:", round(val_accuracy * 100, 2), "%")


# Save model
model_path = Path(__file__).parent / "hog_svm_kmnist_model.pkl"

joblib.dump(model, model_path)

print("\nHOG + SVM model saved successfully!")
print("Saved to:", model_path)
