"""Load the external eigenanchor basis; never invent training resources."""

from pathlib import Path
import numpy as np


def load_basis(path, coefficients=14):
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"LRA basis not found: {path}. Supply the original eigenanchor .npz."
        )
    with np.load(path, allow_pickle=False) as archive:
        basis = np.asarray(archive["components_c"], dtype=np.float32)
    if basis.shape != (coefficients,
                       coefficients * 2) or not np.isfinite(basis).all():
        raise ValueError(
            f"Expected finite basis ({coefficients}, {coefficients * 2}), got {basis.shape}"
        )
    return basis
