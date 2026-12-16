
import numpy as np
import joblib

from pathlib import Path
from tensorflow.keras.datasets import mnist
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog


# Load MNIST test data
(x_train, y_train), (x_test, y_test) = mnist.load_data()

print("Test images:", x_test.shape)
print("Test labels:", y_test.shape)








# Extract HOG features from test images
print("\nExtracting HOG features...")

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

x_test_hog = extract_hog(x_test)

print("Test HOG features:", x_test_hog.shape)








# Load the trained HOG + SVM model
model_path = Path(__file__).parent / "hog_svm_model.pkl"

model = joblib.load(model_path)

print("\nHOG + SVM model loaded successfully!")






# Make predictions on test data
print("\nMaking predictions...")

y_pred = model.predict(x_test_hog)

print("Predictions completed!")
print("Number of predictions:", len(y_pred))





# Calculate test accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")







# Calculate precision, recall and F1-score
print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)




# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)
