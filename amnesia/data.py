"""Load a dataset as tensors on the training device."""
import os
from pathlib import Path

import numpy as np
import torch


def data_dir():
    return Path(os.environ.get("AMNESIA_DATA", Path(__file__).resolve().parents[2] / "data"))


def load(name, device="cpu"):
    """Returns x_train, y_train, x_test, y_test. Pixels are between 0 and 1."""
    with np.load(data_dir() / f"{name}.npz") as z:
        def images(key):
            return torch.from_numpy(z[key]).to(device).float().div_(255).unsqueeze(1)

        def labels(key):
            return torch.from_numpy(z[key].astype(np.int64)).to(device)

        return images("x_train"), labels("y_train"), images("x_test"), labels("y_test")
