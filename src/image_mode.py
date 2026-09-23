"""Single-image watermarking and verification.

The framework is described for video, but the spatial layer -- wavelet
decomposition, block singular-value modulation, pooled Hamming detection -- is
defined per frame and applies unchanged to a still image. The project objective
covers deepfake images as well as videos, so this module exposes that path
explicitly rather than leaving it implicit.

What differs from the video path
--------------------------------
The Temporal Consistency Hash Chain has no meaning for a single image: there is
no predecessor to bind to. In image mode the chain is replaced by a single
keyed attestation tag over the image's own perceptual hash together with a
device identifier and a timestamp, giving provenance ("this device produced
this image at this time") without inter-frame integrity. The security of that
tag is governed by the same truncation analysis as the video chain, so
`src.security.tchc_security` applies unchanged.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import struct
import time
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import numpy as np

from src.embedding.dwt_svd_embedder import DWTSVDEmbedder
from src.extraction.spatial_detector import NeighbourhoodTamperDetector
from src.tchc.robust_channel import perceptual_hash
from src.utils.key_manager import KeyManager, compute_psnr


@dataclass
class ImageAttestation:
    """Side-channel metadata accompanying a watermarked image."""
    device_id: str
    timestamp: int
    tag_hex: str
    watermark_length: int
    alpha: float
    block_size: int
    wavelet: str
    dwt_level: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(s: str) -> "ImageAttestation":
        return ImageAttestation(**json.loads(s))


def _luma(img: np.ndarray) -> np.ndarray:
    f = img.astype(np.float64)
    if f.ndim == 2:
        return f
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def compute_attestation_tag(key: bytes, image: np.ndarray, device_id: str,
                            timestamp: int, tag_bits: int = 64) -> np.ndarray:
    """Keyed attestation tag over the image's perceptual hash and identity."""
    p = perceptual_hash(_luma(image))
    msg = (p + device_id.encode() + struct.pack(">Q", timestamp))
    h = hmac.new(key, msg, hashlib.sha256).digest()
    return np.unpackbits(np.frombuffer(h, dtype=np.uint8))[:tag_bits]


class ImageWatermarker:
    """Embed and verify a semi-fragile watermark in a single image."""

    def __init__(self, passphrase: str, alpha: float = 8.0,
                 block_size: int = 8, wavelet: str = "db2", dwt_level: int = 3,
                 tamper_threshold: float = 0.25, detector_radius: int = 1):
        self.km = KeyManager.from_passphrase(passphrase)
        self.key = self.km.key
        self.alpha = alpha
        self.block_size = block_size
        self.wavelet = wavelet
        self.dwt_level = dwt_level
        self.embedder = DWTSVDEmbedder(alpha=alpha, block_size=block_size,
                                       wavelet=wavelet, dwt_level=dwt_level)
        self.detector = NeighbourhoodTamperDetector(
            block_size=block_size, wavelet=wavelet, dwt_level=dwt_level,
            tamper_threshold=tamper_threshold, radius=detector_radius)

    def watermark_length(self, h: int, w: int) -> int:
        d = 2 ** (self.dwt_level - 1)
        return max(1, (h // d // self.block_size) * (w // d // self.block_size))

    def embed(self, image: np.ndarray, device_id: str = "unknown",
              timestamp: Optional[int] = None
              ) -> Tuple[np.ndarray, Dict, ImageAttestation]:
        """Watermark an image. Returns (image, extraction_meta, attestation)."""
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("expected an HxWx3 RGB image")
        h, w = image.shape[:2]
        n = self.watermark_length(h, w)
        wm = self.km.generate_watermark(n)
        out, meta = self.embedder.embed_frame(image, wm)
        ts = int(timestamp if timestamp is not None else time.time())
        tag = compute_attestation_tag(self.key, out, device_id, ts)
        att = ImageAttestation(
            device_id=device_id, timestamp=ts,
            tag_hex="".join(map(str, tag.tolist())),
            watermark_length=n, alpha=self.alpha, block_size=self.block_size,
            wavelet=self.wavelet, dwt_level=self.dwt_level)
        meta = dict(meta)
        meta["watermark"] = wm
        return out, meta, att

    def verify(self, image: np.ndarray, meta: Dict,
               attestation: Optional[ImageAttestation] = None) -> Dict:
        """Verify an image against its extraction metadata and attestation."""
        wm = meta["watermark"]
        r = self.detector.analyse(image, meta, wm)
        result = {
            "ber": r["ber_combined"],
            "tamper_rate": r["tamper_rate"],
            "tamper_map": r["tamper_map"],
            "evidence_bits": r["evidence_bits"],
        }
        if attestation is not None:
            expect = compute_attestation_tag(
                self.key, image, attestation.device_id, attestation.timestamp)
            got = np.array([int(c) for c in attestation.tag_hex], dtype=np.uint8)
            n = min(len(expect), len(got))
            result["attestation_valid"] = bool(
                np.array_equal(expect[:n].astype(np.uint8), got[:n]))
            result["attestation_hamming"] = int(
                np.sum(expect[:n].astype(np.uint8) != got[:n]))
            result["device_id"] = attestation.device_id
            result["timestamp"] = attestation.timestamp
        return result

    def psnr(self, original: np.ndarray, watermarked: np.ndarray) -> float:
        return compute_psnr(original, watermarked)


def demo() -> None:  # pragma: no cover
    """Round-trip demonstration on a public-domain image."""
    from skimage import data
    import cv2

    img = data.astronaut()
    wmk = ImageWatermarker("verimark-image-demo", alpha=8.0)
    out, meta, att = wmk.embed(img, device_id="camera-001", timestamp=1758000000)
    print(f"PSNR                : {wmk.psnr(img, out):.2f} dB")

    clean = wmk.verify(out, meta, att)
    print(f"clean  BER          : {clean['ber']:.4f}")
    print(f"clean  tamper rate  : {clean['tamper_rate']:.4f}")
    print(f"clean  attestation  : {clean['attestation_valid']}")

    edited = out.copy()
    h, w = edited.shape[:2]
    patch = cv2.GaussianBlur(
        np.random.default_rng(0).integers(60, 200, (h // 4, w // 4, 3),
                                          dtype=np.uint8), (5, 5), 1.0)
    edited[h // 3:h // 3 + h // 4, w // 3:w // 3 + w // 4] = patch
    tampered = wmk.verify(edited, meta, att)
    print(f"edited BER          : {tampered['ber']:.4f}")
    print(f"edited tamper rate  : {tampered['tamper_rate']:.4f}")
    print(f"edited attestation  : {tampered['attestation_valid']}")


if __name__ == "__main__":
    demo()
