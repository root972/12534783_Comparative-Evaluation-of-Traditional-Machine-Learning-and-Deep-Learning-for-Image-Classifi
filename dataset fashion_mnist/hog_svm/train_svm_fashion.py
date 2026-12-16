import time
import numpy as np
import joblib
from pathlib import Path
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Paths
HOG_DIR = Path(__file__).resolve().parent

# Load cached HOG features
data = np.load(HOG_DIR / "hog_features.npz")
f_train, y_train = data["f_train"], data["y_train"]
f_val, y_val = data["f_val"], data["y_val"]

print("Training features:", f_train.shape)
print("Validation features:", f_val.shape)

# Baseline SVM: RBF kernel, C=10, gamma=scale
print("\nTraining SVM (RBF, C=10, gamma=scale)...")
model = SVC(kernel="rbf", C=10, gamma="scale")

start = time.time()
model.fit(f_train, y_train)
train_time = time.time() - start

# Validation accuracy
val_pred = model.predict(f_val)
val_acc = accuracy_score(y_val, val_pred)

print("\nTraining completed!")
print(f"Training time: {train_time:.1f} seconds")
print(f"Validation accuracy: {val_acc * 100:.2f} %")

# Save model
model_path = HOG_DIR / "svm_fashion_model.pkl"
joblib.dump(model, model_path)
print("Model saved to:", model_path)