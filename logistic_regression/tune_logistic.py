import time
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from tensorflow.keras.datasets import mnist

OUT_DIR = Path(__file__).resolve().parent

# Only the training part is loaded; the test set is not used here
(x_full, y_full), _ = mnist.load_data()

x_train, x_val, y_train, y_val = train_test_split(
    x_full, y_full, test_size=0.2, random_state=42, stratify=y_full
)

x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_val = x_val.reshape(-1, 784).astype("float32") / 255.0

print("Training images:", x_train.shape)
print("Validation images:", x_val.shape)
print("\nStarting Logistic Regression tuning (lbfgs, max_iter=1000)...")

results = []
models = {}

for C in [0.1, 1, 10]:
    print(f"\nTraining with C = {C}")
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=1000)

    start = time.time()
    model.fit(x_train, y_train)
    train_time = time.time() - start

    acc = accuracy_score(y_val, model.predict(x_val))
    print(f"Validation accuracy: {acc * 100:.2f} %")
    print(f"Training time: {train_time:.2f} seconds")

    results.append((C, acc, train_time))
    models[C] = model

best_C, best_acc, _ = max(results, key=lambda r: r[1])

print("\n--------------------------------")
print("Tuning completed!")
for C, acc, t in results:
    print(f"  C = {C:<4} val acc = {acc * 100:.2f} %   time = {t:.1f} s")
print(f"Best C: {best_C}")
print(f"Best validation accuracy: {best_acc * 100:.2f} %")

model_path = OUT_DIR / "logistic_tuned_model.pkl"
joblib.dump(models[best_C], model_path)
print("Best model saved to:", model_path)