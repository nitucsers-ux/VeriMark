"""Neighbourhood tamper statistic for block-level localisation.

The reference extractor derives one watermark bit per block per sub-band, and a
single bit is a weak detector: a tampered block flips its recovered bit only
about half the time, so per-block sensitivity saturates near 0.5 regardless of
how severe the manipulation is.

Algorithm 2 of the paper defines the per-block score as a Hamming *fraction*
tau_k = HammingDist(w_hat_k, w_k) / L, which presupposes L > 1 bits of evidence
per decision. This module supplies that evidence by pooling mismatches over a
(2r+1) x (2r+1) neighbourhood of blocks across both embedding sub-bands, giving
L = 2(2r+1)^2 bits per decision (L = 18 at the default r = 1).

Pooling trades spatial resolution for reliability. With r = 1 at 1080p one
decision covers a 96 x 96 pixel area rather than 32 x 32, which remains far
finer than the facial region a swap modifies.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pywt
from scipy.linalg import svd


def _extract_bits(subband: np.ndarray, refs: np.ndarray,
                  block_size: int) -> np.ndarray:
    """Recover one bipolar bit per block by comparing leading singular values."""
    from src.utils.fast_svd import leading_singular_values, blockify
    b = block_size
    _, nr, nc = blockify(subband, b)
    s1 = leading_singular_values(subband, b)
    r = np.zeros_like(s1)
    n = min(len(refs), len(s1))
    r[:n] = np.asarray(refs)[:n]
    bits = np.where((s1 - r) >= 0, 1.0, -1.0)
    return bits.reshape(nr, nc)


def _tile_watermark(wm: np.ndarray, nr: int, nc: int) -> np.ndarray:
    n = nr * nc
    if len(wm) < n:
        wm = np.tile(wm, n // len(wm) + 1)
    return wm[:n].reshape(nr, nc)


def _box_mean(x: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1)^2 neighbourhood with edge replication."""
    import cv2
    k = 2 * r + 1
    return cv2.blur(x.astype(np.float32), (k, k), borderType=cv2.BORDER_REPLICATE)


class NeighbourhoodTamperDetector:
    """Block tamper decisions from a pooled Hamming fraction."""

    def __init__(self, block_size: int = 8, wavelet: str = "db2",
                 dwt_level: int = 3, tamper_threshold: float = 0.25,
                 radius: int = 1):
        self.b = block_size
        self.wavelet = wavelet
        self.level = dwt_level
        self.threshold = tamper_threshold
        self.radius = radius

    @property
    def evidence_bits(self) -> int:
        """L, the number of watermark bits behind each block decision."""
        return 2 * (2 * self.radius + 1) ** 2

    @staticmethod
    def rgb_to_y(frame: np.ndarray) -> np.ndarray:
        f = frame.astype(np.float64)
        return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]

    def analyse(self, frame: np.ndarray, meta: Dict,
                watermark: np.ndarray) -> Dict:
        """Return BER, the pooled tamper score field, and the block decisions."""
        Y = self.rgb_to_y(frame)
        coeffs = pywt.wavedec2(Y, self.wavelet, level=self.level)
        LH2, HL2, _ = coeffs[-2]

        bits_lh = _extract_bits(LH2, meta["ref_sigmas_lh2"], self.b)
        bits_hl = _extract_bits(HL2, meta["ref_sigmas_hl2"], self.b)
        nr, nc = bits_lh.shape
        wm = _tile_watermark(watermark, nr, nc)

        mis_lh = (bits_lh != wm).astype(np.float32)
        mis_hl = (bits_hl != wm[:bits_hl.shape[0], :bits_hl.shape[1]]).astype(np.float32) \
            if bits_hl.shape == bits_lh.shape else mis_lh
        ber = float((mis_lh.mean() + mis_hl.mean()) / 2.0)

        # Pooled Hamming fraction: tau_k over L = 2(2r+1)^2 bits
        tau = 0.5 * (_box_mean(mis_lh, self.radius) + _box_mean(mis_hl, self.radius))
        decisions = tau > self.threshold

        return {
            "ber_combined": ber,
            "ber_lh2": float(mis_lh.mean()),
            "ber_hl2": float(mis_hl.mean()),
            "tau": tau,
            "tamper_map": decisions,
            "tamper_rate": float(decisions.mean()),
            "evidence_bits": self.evidence_bits,
        }

    # Backwards-compatible entry point matching WatermarkExtractor
    def extract_frame(self, frame: np.ndarray, meta: Dict,
                      watermark: np.ndarray) -> Dict:
        r = self.analyse(frame, meta, watermark)
        r["is_tampered"] = bool(r["tamper_rate"] > 0.02 or r["ber_combined"] > 0.15)
        return r


def false_alarm_rate_bound(evidence_bits: int, channel_ber: float,
                           threshold: float) -> float:
    """P(a clean block exceeds `threshold`) under a binomial mismatch model.

    Gives the analytic false-positive floor for the pooled statistic, used in
    the manuscript to justify the default threshold without tuning on test data.
    """
    from math import comb
    L = evidence_bits
    need = int(np.floor(threshold * L)) + 1
    return float(sum(comb(L, i) * channel_ber ** i * (1 - channel_ber) ** (L - i)
                     for i in range(need, L + 1)))
