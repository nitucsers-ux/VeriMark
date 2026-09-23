"""Batched block SVD helpers.

The reference implementation loops over blocks in Python and calls
`scipy.linalg.svd` once per block. That is clear but slow: a 1080p frame has
several thousand blocks per sub-band, and the experiment suite performs tens of
thousands of frame analyses.

NumPy's `linalg.svd` is a gufunc and accepts a stack of matrices, so the whole
sub-band can be decomposed in one LAPACK-backed call. These helpers expose that
path while producing results numerically identical (to floating-point
tolerance) to the loop version, which `tests/test_fast_svd.py` asserts.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def blockify(subband: np.ndarray, b: int) -> Tuple[np.ndarray, int, int]:
    """Split a sub-band into non-overlapping b x b blocks.

    Returns (blocks, n_rows, n_cols) where blocks has shape (n_rows*n_cols, b, b)
    in row-major block order -- the same order the loop implementation uses.
    """
    nr, nc = subband.shape[0] // b, subband.shape[1] // b
    if nr == 0 or nc == 0:
        return np.empty((0, b, b)), nr, nc
    trimmed = subband[:nr * b, :nc * b]
    blocks = (trimmed.reshape(nr, b, nc, b)
                     .transpose(0, 2, 1, 3)
                     .reshape(nr * nc, b, b))
    return np.ascontiguousarray(blocks), nr, nc


def unblockify(blocks: np.ndarray, subband_shape: Tuple[int, int],
               b: int) -> np.ndarray:
    """Inverse of `blockify`, writing blocks back into a copy of the sub-band."""
    h, w = subband_shape
    nr, nc = h // b, w // b
    out = np.zeros((nr * b, nc * b), dtype=blocks.dtype)
    out[...] = (blocks.reshape(nr, nc, b, b)
                      .transpose(0, 2, 1, 3)
                      .reshape(nr * b, nc * b))
    return out


def leading_singular_values(subband: np.ndarray, b: int) -> np.ndarray:
    """sigma_1 for every block, in row-major block order."""
    blocks, nr, nc = blockify(subband, b)
    if blocks.size == 0:
        return np.empty(0)
    return np.linalg.svd(blocks, compute_uv=False)[:, 0]


def modulate_leading(subband: np.ndarray, symbols: np.ndarray, alpha: float,
                     b: int) -> Tuple[np.ndarray, np.ndarray]:
    """Add alpha*symbol to each block's leading singular value.

    Returns (modified_subband, reference_sigma1). Blocks are reconstructed as
    U diag(sigma') V^T, so only the leading singular value changes and the
    singular vectors -- which carry the block's spatial structure -- are intact.
    """
    blocks, nr, nc = blockify(subband, b)
    if blocks.size == 0:
        return subband.copy(), np.empty(0)
    U, s, Vt = np.linalg.svd(blocks, full_matrices=False)
    refs = s[:, 0].copy()
    n = min(len(symbols), len(s))
    s2 = s.copy()
    s2[:n, 0] = s[:n, 0] + alpha * np.asarray(symbols[:n], dtype=float)
    recon = np.matmul(U * s2[:, None, :], Vt)
    out = subband.copy()
    out[:nr * b, :nc * b] = unblockify(recon, subband.shape, b)
    return out, refs
