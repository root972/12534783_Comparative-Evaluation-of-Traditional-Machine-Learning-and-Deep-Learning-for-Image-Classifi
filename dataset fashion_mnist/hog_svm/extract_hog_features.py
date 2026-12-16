import gzip
import struct
import time
import numpy as np
from pathlib import Path
from joblib import Parallel, delayed
from skimage.feature import hog
from sklearn.model_selection import train_test_split

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent


def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8)
        return images.reshape(num_images, rows, cols)


def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


def extract_hog(image):
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(4, 4),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def compute_hog(images):
    # images scaled to 0-1, processed in parallel on all CPU cores
    features = Parallel(n_jobs=-1)(
        delayed(extract_hog)(img / 255.0) for img in images
    )
    return np.array(features, dtype=np.float32)


# Load data
x_train_full = load_images("train-images-idx3-ubyte.gz")
y_train_full = load_labels("train-labels-idx1-ubyte.gz")
x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")

# Same split as the other experiments: 48k train / 12k validation
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full,
    y_train_full,
    test_size=12000,
    random_state=42,
    stratify=y_train_full,
)

print("Train:", x_train.shape, "| Validation:", x_val.shape, "| Test:", x_test.shape)

# Extract HOG features
start = time.time()
print("\nExtracting HOG features...")
f_train = compute_hog(x_train)
f_val = compute_hog(x_val)
f_test = compute_hog(x_test)
elapsed = time.time() - start

print(f"Done in {elapsed:.1f} seconds")
print("HOG train shape:", f_train.shape)
print("HOG validation shape:", f_val.shape)
print("HOG test shape:", f_test.shape)

# Save everything for the next scripts
np.savez_compressed(
    OUT_DIR / "hog_features.npz",
    f_train=f_train, y_train=y_train,
    f_val=f_val, y_val=y_val,
    f_test=f_test, y_test=y_test,
)
print("\nSaved to:", OUT_DIR / "hog_features.npz")