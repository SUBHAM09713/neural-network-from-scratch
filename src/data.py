"""MNIST: 70,000 handwritten digits (28x28, grayscale). Downloaded from the Hugging Face Hub."""

import numpy as np


def to_arrays(rows) -> tuple[np.ndarray, np.ndarray]:
    """PIL images -> float32 array (n, 784) scaled to [0, 1], and int labels."""
    x = np.stack([np.asarray(r["image"], dtype=np.uint8).reshape(-1) for r in rows]).astype(np.float32) / 255.0
    y = np.array([r["label"] for r in rows], dtype=np.int64)
    return x, y


def load_mnist(val_size: int = 6000, seed: int = 0):
    """Returns train / validation / test arrays. Validation is cut from the official
    training set; the official 10,000-image test set is only used for the final numbers."""
    from datasets import load_dataset
    ds = load_dataset("ylecun/mnist")
    x, y = to_arrays(ds["train"])
    x_test, y_test = to_arrays(ds["test"])
    order = np.random.default_rng(seed).permutation(len(x))
    val, tr = order[:val_size], order[val_size:]
    return (x[tr], y[tr]), (x[val], y[val]), (x_test, y_test)
