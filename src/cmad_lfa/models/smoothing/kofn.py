from __future__ import annotations

import numpy as np


def apply_k_of_n(flags: np.ndarray, k: int, n: int) -> np.ndarray:
    if n <= 0 or k <= 0:
        raise ValueError("k and n must be positive.")
    binary = np.asarray(flags).astype(np.int64)
    if len(binary) == 0:
        return binary
    padded = np.pad(binary, (n - 1, 0))
    window_sums = np.convolve(padded, np.ones(n, dtype=np.int64), mode="valid")
    return (window_sums >= k).astype(np.int64)
