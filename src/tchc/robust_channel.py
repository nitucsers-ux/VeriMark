"""Transcoding-stable temporal tag channel for the TCHC.

Problem identified in review
----------------------------
In the original design the 64-bit chain tag was carried by sign modulation of
HH1 coefficients. HH1 is destroyed by any lossy re-encode, so the chain broke
under exactly the benign transcoding the rest of the system is built to
survive, and the verifier had to tolerate extraction errors to compensate --
which, as `src.security.tchc_security` quantifies, costs up to 19 bits of
security at d = 4.

Design in this module
---------------------
The tag is carried by the same semi-fragile mechanism as the spatial watermark
(leading-singular-value modulation of 8x8 blocks) in a *reserved* sub-band
(HL2 by default), and each tag bit is repeated across R blocks with a
key-dependent interleave. Majority voting at extraction converts a noisy
channel into an exact 64-bit match, so the verifier never tolerates residual
errors and the security bound stays at the full 2^-64 per frame.

The fragile HH1 tripwire is retained as an optional strict mode: it still
reports any re-encoding at all, which is useful when the policy is
"bit-exact archive" rather than "semantically unaltered".
"""
from __future__ import annotations

import hashlib
import hmac
import struct
from typing import Dict, List, Tuple

import numpy as np
import pywt
from scipy.linalg import svd

DEFAULT_TAG_BITS = 64
DEFAULT_REPETITION = 15


# --------------------------------------------------------------------------
# Repetition coding with key-dependent interleaving
# --------------------------------------------------------------------------

def interleave_order(key: bytes, n_slots: int) -> np.ndarray:
    """Deterministic key-dependent permutation of embedding slots.

    Interleaving spreads the R copies of a tag bit across the frame, so a
    spatially localised manipulation cannot wipe out every copy of one bit
    while leaving the others intact.
    """
    seed = int.from_bytes(hashlib.sha256(key + b"tchc-interleave").digest()[:8], "big")
    rng = np.random.default_rng(seed)
    return rng.permutation(n_slots)


def encode_tag(tag_bits: np.ndarray, n_slots: int, key: bytes,
               repetition: int = DEFAULT_REPETITION) -> np.ndarray:
    """Expand an n-bit tag to `n_slots` bipolar symbols via repetition + interleave.

    Returns values in {-1, +1}. Slots beyond n_tag*R are filled with key-derived
    chaff so that an observer cannot infer the tag length from the pattern.
    """
    n_tag = len(tag_bits)
    repetition = effective_repetition(n_slots, n_tag, repetition)
    order = interleave_order(key, n_slots)
    out = np.zeros(n_slots, dtype=np.float64)

    # Key-derived chaff for unused slots
    chaff_seed = int.from_bytes(hashlib.sha256(key + b"chaff").digest()[:8], "big")
    chaff = np.random.default_rng(chaff_seed).integers(0, 2, n_slots) * 2 - 1
    out[:] = chaff

    k = 0
    for bit_idx in range(n_tag):
        sym = 1.0 if tag_bits[bit_idx] else -1.0
        for _ in range(repetition):
            if k >= n_slots:
                break
            out[order[k]] = sym
            k += 1
    return out


def decode_tag(symbols: np.ndarray, n_tag: int, key: bytes,
               repetition: int = DEFAULT_REPETITION) -> Tuple[np.ndarray, np.ndarray]:
    """Majority-vote decode. Returns (tag_bits, per_bit_margin).

    `per_bit_margin` in [0, 1] is |votes_for - votes_against| / R, a confidence
    signal used by the verifier to distinguish "chain broken" from
    "chain marginal" without ever relaxing the exact-match requirement.
    """
    n_slots = len(symbols)
    repetition = effective_repetition(n_slots, n_tag, repetition)
    order = interleave_order(key, n_slots)
    bits = np.zeros(n_tag, dtype=np.uint8)
    margin = np.zeros(n_tag, dtype=np.float64)

    k = 0
    for bit_idx in range(n_tag):
        votes = []
        for _ in range(repetition):
            if k >= n_slots:
                break
            votes.append(symbols[order[k]])
            k += 1
        if not votes:
            continue
        v = np.array(votes, dtype=np.float64)
        s = float(np.sum(np.sign(v)))
        bits[bit_idx] = 1 if s >= 0 else 0
        margin[bit_idx] = abs(s) / len(v)
    return bits, margin


def capacity(n_slots: int, repetition: int = DEFAULT_REPETITION) -> int:
    """How many tag bits fit in `n_slots` embedding slots."""
    return n_slots // repetition


def effective_repetition(n_slots: int, n_tag: int = DEFAULT_TAG_BITS,
                         requested: int = DEFAULT_REPETITION) -> int:
    """Largest odd repetition factor <= `requested` that fits the sub-band.

    The number of available slots is resolution dependent (HL2 holds
    (H/8/b) x (W/8/b) blocks), so the repetition factor -- and with it the
    false chain-break rate -- is a function of frame size. The verifier
    recomputes this quantity from the sub-band geometry, so encoder and
    decoder always agree without transmitting it.
    """
    if n_tag <= 0:
        raise ValueError("n_tag must be positive")
    fit = n_slots // n_tag
    if fit < 1:
        raise ValueError(
            f"sub-band holds {n_slots} slots, too few for a {n_tag}-bit tag; "
            "use a larger frame, a smaller block size, or a shorter tag")
    r = min(requested, fit)
    if r % 2 == 0:
        r -= 1
    return max(1, r)


# --------------------------------------------------------------------------
# Chain construction (unchanged cryptography, explicit truncation)
# --------------------------------------------------------------------------

def perceptual_hash(luminance: np.ndarray, n_bits: int = 128) -> bytes:
    """Block-mean perceptual hash covering the whole frame.

    The frame is reduced to a grid holding exactly `n_bits` cells (16 x 8 for
    the default 128 bits) by area averaging, which is itself a strong low-pass
    filter, and each cell is thresholded against the grid median. Area
    averaging makes the digest stable under codec noise and rescaling while
    remaining sensitive to the spatial redistribution of energy that frame
    substitution causes.
    """
    import cv2
    # Grid dimensions whose product is n_bits, as close to the 2:1 aspect of
    # common video as possible.
    gw = int(round(np.sqrt(n_bits * 2)))
    gh = max(1, n_bits // gw)
    while gw * gh != n_bits and gw > 1:
        gw -= 1
        gh = n_bits // gw if gw else 1
    grid = cv2.resize(luminance.astype(np.float32), (gw, gh),
                      interpolation=cv2.INTER_AREA)
    bits = (grid.flatten() > np.median(grid)).astype(np.uint8)
    return np.packbits(bits).tobytes()


class RobustTemporalChain:
    """SHA-256 chain whose truncated tag is carried on a semi-fragile channel."""

    def __init__(self, master_key: bytes, tag_bits: int = DEFAULT_TAG_BITS,
                 repetition: int = DEFAULT_REPETITION):
        if len(master_key) != 32:
            master_key = hashlib.sha256(master_key).digest()
        self.key = master_key
        self.tag_bits = tag_bits
        self.repetition = repetition
        self.reset()

    def reset(self) -> None:
        self.h_prev = hashlib.sha256(self.key + b"tchc-genesis").digest()
        self.frame_index = 0
        self.log: List[Dict] = []

    def link(self, luminance: np.ndarray, frame_index: int | None = None,
             nonce: bytes | None = None) -> Tuple[bytes, np.ndarray, bytes]:
        """Compute the next chain link.

        Returns (full_h_t, truncated_tag_bits, nonce). The full 256-bit link is
        chained forward; only `tag_bits` of it are ever embedded, and the
        security analysis is stated against that truncation.
        """
        if frame_index is None:
            frame_index = self.frame_index
        if nonce is None:
            nonce = hashlib.sha256(
                self.key + struct.pack(">Q", frame_index) + b"nonce").digest()[:16]
        p = perceptual_hash(luminance)
        msg = self.h_prev + p + struct.pack(">Q", frame_index) + nonce
        h_t = hmac.new(self.key, msg, hashlib.sha256).digest()
        tag = np.unpackbits(np.frombuffer(h_t, dtype=np.uint8))[:self.tag_bits]
        self.log.append({"frame": frame_index, "h_t": h_t.hex(),
                         "tag": "".join(map(str, tag.tolist()))})
        self.h_prev = h_t
        self.frame_index = frame_index + 1
        return h_t, tag, nonce


# --------------------------------------------------------------------------
# Sub-band embedding of the tag channel
# --------------------------------------------------------------------------

def _blocks(sub: np.ndarray, b: int) -> Tuple[int, int]:
    return sub.shape[0] // b, sub.shape[1] // b


def embed_tag_subband(subband: np.ndarray, symbols: np.ndarray,
                      alpha: float, block_size: int = 8
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Modulate leading singular values of `subband` blocks with `symbols`."""
    b = block_size
    nr, nc = _blocks(subband, b)
    out = subband.copy()
    refs = np.zeros(nr * nc)
    k = 0
    for i in range(nr):
        for j in range(nc):
            blk = subband[i * b:(i + 1) * b, j * b:(j + 1) * b]
            U, s, Vt = svd(blk, full_matrices=False)
            refs[k] = s[0]
            s2 = s.copy()
            s2[0] = s[0] + alpha * (symbols[k] if k < len(symbols) else 0.0)
            out[i * b:(i + 1) * b, j * b:(j + 1) * b] = U @ np.diag(s2) @ Vt
            k += 1
    return out, refs


def extract_tag_subband(subband: np.ndarray, refs: np.ndarray,
                        block_size: int = 8) -> np.ndarray:
    """Recover bipolar symbols by comparing singular values against references."""
    b = block_size
    nr, nc = _blocks(subband, b)
    syms = np.zeros(nr * nc)
    k = 0
    for i in range(nr):
        for j in range(nc):
            blk = subband[i * b:(i + 1) * b, j * b:(j + 1) * b]
            _, s, _ = svd(blk, full_matrices=False)
            syms[k] = 1.0 if (s[0] - refs[k]) >= 0 else -1.0
            k += 1
    return syms


def embed_frame_tag(frame_y: np.ndarray, tag: np.ndarray, key: bytes,
                    alpha: float = 0.15, block_size: int = 8,
                    wavelet: str = "db2", level: int = 3,
                    repetition: int = DEFAULT_REPETITION
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Embed a chain tag into the HL2 sub-band of one luminance frame."""
    coeffs = pywt.wavedec2(frame_y, wavelet, level=level)
    LH2, HL2, HH2 = coeffs[-2]
    nr, nc = _blocks(HL2, block_size)
    syms = encode_tag(tag, nr * nc, key, repetition)
    HL2_mod, refs = embed_tag_subband(HL2, syms, alpha, block_size)
    coeffs[-2] = (LH2, HL2_mod, HH2)
    y = pywt.waverec2(coeffs, wavelet)[:frame_y.shape[0], :frame_y.shape[1]]
    return y, refs


def extract_frame_tag(frame_y: np.ndarray, refs: np.ndarray, key: bytes,
                      n_tag: int = DEFAULT_TAG_BITS, block_size: int = 8,
                      wavelet: str = "db2", level: int = 3,
                      repetition: int = DEFAULT_REPETITION
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Recover the chain tag from HL2. Returns (tag_bits, per_bit_margin)."""
    coeffs = pywt.wavedec2(frame_y, wavelet, level=level)
    _, HL2, _ = coeffs[-2]
    syms = extract_tag_subband(HL2, refs, block_size)
    return decode_tag(syms, n_tag, key, repetition)


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

class RobustChainVerifier:
    """Exact-match verifier: no residual bit errors are ever tolerated."""

    def __init__(self, master_key: bytes, tag_bits: int = DEFAULT_TAG_BITS,
                 repetition: int = DEFAULT_REPETITION):
        self.key = master_key if len(master_key) == 32 else hashlib.sha256(master_key).digest()
        self.tag_bits = tag_bits
        self.repetition = repetition

    def verify(self, luminances: List[np.ndarray], refs_list: List[np.ndarray],
               nonces: List[bytes]) -> Dict:
        """Recompute the chain and compare against the embedded tags.

        A frame is a break if its recovered tag differs from the recomputed tag
        in *any* bit. `margins` records decoding confidence for diagnostics.
        """
        chain = RobustTemporalChain(self.key, self.tag_bits, self.repetition)
        breaks, margins = [], []
        for t, Y in enumerate(luminances):
            _, expected, _ = chain.link(Y, frame_index=t,
                                        nonce=nonces[t] if t < len(nonces) else None)
            got, margin = extract_frame_tag(Y, refs_list[t], self.key,
                                            self.tag_bits, repetition=self.repetition)
            margins.append(float(np.mean(margin)))
            if not np.array_equal(expected.astype(np.uint8), got.astype(np.uint8)):
                breaks.append(t)
        n = max(len(luminances), 1)
        return {
            "chain_intact": len(breaks) == 0,
            "breaks": breaks,
            "n_breaks": len(breaks),
            "break_rate": len(breaks) / n,
            "confidence": 1.0 - len(breaks) / n,
            "mean_margin": float(np.mean(margins)) if margins else 0.0,
        }
