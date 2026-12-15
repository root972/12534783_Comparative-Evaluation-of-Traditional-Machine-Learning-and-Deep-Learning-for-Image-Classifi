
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

# Load KMNIST training data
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


# HOG feature extraction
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


# Hyperparameter tuning
c_values = [1, 10, 100]

best_accuracy = 0
best_model = None
best_c = None

results = []

for c in c_values:

    print(f"\nTraining SVM with C={c}...")

    model = SVC(
        kernel="rbf",
        C=c,
        gamma="scale"
    )

    start_time = time.time()

    model.fit(x_train_hog, y_train)

    training_time = time.time() - start_time

    # Validation prediction
    y_val_pred = model.predict(x_val_hog)

    accuracy = accuracy_score(y_val, y_val_pred)

    results.append((c, accuracy, training_time))

    print("Validation accuracy:", round(accuracy * 100, 2), "%")
    print("Training time:", round(training_time, 2), "seconds")

    # Keep the best model
    if accuracy > best_accuracy:

        best_accuracy = accuracy
        best_model = model
        best_c = c


# Display comparison
print("\n========== TUNING RESULTS ==========")

for c, accuracy, training_time in results:

    print(
        f"C={c} | "
        f"Accuracy={accuracy * 100:.2f}% | "
        f"Training time={training_time:.2f}s"
    )


# Save best model
model_path = Path(__file__).parent / "hog_svm_kmnist_tuned_model.pkl"

joblib.dump(best_model, model_path)

print("\nBest C value:", best_c)
print("Best validation accuracy:", round(best_accuracy * 100, 2), "%")
print("Best model saved to:", model_path)
