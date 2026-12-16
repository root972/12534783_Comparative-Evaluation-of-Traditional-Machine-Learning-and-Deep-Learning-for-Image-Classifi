from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras.datasets import mnist

CNN_DIR = Path(__file__).resolve().parent

# Same split as in training: 48k train / 12k validation, seed 42, stratified
(x_full, y_full), _ = mnist.load_data()
_, x_val, _, y_val = train_test_split(
    x_full, y_full, test_size=0.2, random_state=42, stratify=y_full
)
x_val = (x_val.astype("float32") / 255.0)[..., np.newaxis]

print("Validation images:", x_val.shape)

for name in ["cnn_model.keras", "cnn_model_v2.keras"]:
    model = keras.models.load_model(CNN_DIR / name)
    loss, acc = model.evaluate(x_val, y_val, verbose=0)
    print(f"\n{name}")
    print(f"  Parameters: {model.count_params():,}")
    print(f"  Validation loss: {loss:.4f}")
    print(f"  Validation accuracy: {acc * 100:.2f} %")