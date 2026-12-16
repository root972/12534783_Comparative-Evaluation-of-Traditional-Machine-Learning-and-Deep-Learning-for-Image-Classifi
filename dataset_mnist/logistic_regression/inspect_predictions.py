
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import mnist

(_, _), (x_test, y_test) = mnist.load_data()

model = joblib.load(Path(__file__).parent / "logistic_model.pkl")

x = x_test[:10].reshape(-1, 784).astype("float32") / 255.0
predictions = model.predict(x)

plt.figure(figsize=(12, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap="gray")
    plt.title(f"Actual: {y_test[i]} | Predicted: {predictions[i]}")
    plt.axis("off")

plt.tight_layout()
plt.show()
