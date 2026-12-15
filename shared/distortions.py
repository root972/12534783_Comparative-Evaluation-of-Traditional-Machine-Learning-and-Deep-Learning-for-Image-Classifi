import numpy as np
from scipy.ndimage import rotate

# Fixed, documented settings: identical for every dataset and model
NOISE_SIGMA = 0.3
ROTATION_DEGREES = 15
SEED = 42


def add_gaussian_noise(images_u8, sigma=NOISE_SIGMA, seed=SEED):
    """Add Gaussian noise on the 0-1 pixel scale and clip back to [0, 1]."""
    rng = np.random.default_rng(seed)
    x = images_u8.astype(np.float32) / 255.0
    noisy = x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def rotate_images(images_u8, angle=ROTATION_DEGREES):
    """Rotate every image by a fixed angle (bilinear, black fill, same 28x28 size)."""
    x = images_u8.astype(np.float32) / 255.0
    out = np.empty_like(x)
    for i, img in enumerate(x):
        out[i] = rotate(img, angle, reshape=False, order=1, mode="constant", cval=0.0)
    return np.clip(out, 0.0, 1.0)