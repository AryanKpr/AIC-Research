"""Which test images each fault changed: storage format and loader (NumPy only, no GPU needed).

A campaign writes logs/campaign_<name>_<tag>.csv (one row per fault) and next to it
logs/flips_<name>_<tag>.npz. Row k of the CSV owns the slice offsets[k]:offsets[k+1] of
`image` and `new_pred`:
    image      index of a test image (0-9999) whose prediction changed
    new_pred   the class it changed to; -1 means the image's output contains inf or NaN,
               so it has no meaningful prediction
The file also holds, for all 10,000 test images of the fault-free FP16 network:
    label, golden (prediction), gap (highest minus second-highest class score)

    from flips import load_flips
    df, z = load_flips("vgg_cifar10", "run3")
    df.images[0]          # array of image indices changed by the first fault in the CSV
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NONFINITE = -1


def csv_path(name, tag):
    return os.path.join(ROOT, "logs", f"campaign_{name}_{tag}.csv")


def npz_path(name, tag):
    return os.path.join(ROOT, "logs", f"flips_{name}_{tag}.npz")


def pack(images, new_preds):
    """Lists with one array per fault -> flat arrays plus offsets."""
    offsets = np.concatenate([[0], np.cumsum([len(i) for i in images])]).astype(np.int64)
    return {"offsets": offsets, "image": np.concatenate(images).astype(np.uint16),
            "new_pred": np.concatenate(new_preds).astype(np.int8)}


def load_flips(name, tag):
    """The campaign CSV with two extra columns, images and new_preds, and the raw npz arrays.
    Checks that the stored indices agree with the CSV before returning anything."""
    df = pd.read_csv(csv_path(name, tag))
    z = dict(np.load(npz_path(name, tag)))
    off = z["offsets"]
    assert len(off) == len(df) + 1, "npz and CSV have a different number of faults"
    df["images"] = [z["image"][a:b] for a, b in zip(off[:-1], off[1:])]
    df["new_preds"] = [z["new_pred"][a:b] for a, b in zip(off[:-1], off[1:])]
    finite = df["class"] != "non-finite"
    assert (df.images[finite].map(len) == df.changed[finite]).all(), "index count differs from the CSV"
    assert all((p >= 0).all() for p in df.new_preds[finite]), "non-finite output in a finite fault"
    assert all((p == NONFINITE).any() for p in df.new_preds[~finite]), "non-finite fault without inf/NaN image"
    return df, z


def most_borderline(gap, k=5):
    """The k images with the smallest fault-free top-2 gap (ties: lowest image index first)."""
    return np.lexsort((np.arange(len(gap)), gap))[:k]
