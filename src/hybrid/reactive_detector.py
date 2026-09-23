"""Reactive (passive) deepfake detector for the hybrid verification layer.

Role in the framework
---------------------
Watermark verification answers "has this content been altered since capture?"
but can answer it only for content that was watermarked at capture. The
overwhelming majority of video in circulation is not, and a system that is
silent on unwatermarked content cannot support the prevention objective.

This module supplies the complementary branch: a learned detector that scores a
frame from its own statistics, with no reference and no watermark. It is
deliberately a small convolutional classifier over local residual patches --
the standard formulation for reactive detection -- and it is trained with the
same video-level split discipline as the FCM so that no source video
contributes to more than one split.

The detector is not claimed to be state of the art in isolation. Its purpose is
to extend coverage to unwatermarked content and to supply a second, independent
opinion on watermarked content, which `src.hybrid.fusion` combines.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.fcm.model_numpy import FragilityControlModuleNP, roc_auc

PATCH = 32      # spatial coverage of one patch, in pixels
NET_IN = 16     # network input size; patches are area-averaged down to this


def _to_luma(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float64)
    if f.ndim == 2:
        return f
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


def residual(luma: np.ndarray) -> np.ndarray:
    """High-pass residual that suppresses content and exposes synthesis traces.

    A 3x3 median filter estimates the local structure; the residual retains
    blending seams, resampling ringing and texture re-synthesis artefacts,
    which is the signal reactive detectors exploit.
    """
    import cv2
    med = cv2.medianBlur(luma.astype(np.float32), 3)
    return luma.astype(np.float32) - med


def extract_patches(frame: np.ndarray, stride: int = PATCH,
                    max_patches: int | None = None,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """Tile a frame into normalised residual patches of shape (N, 1, 16, 16)."""
    import cv2
    luma = _to_luma(frame)
    r = residual(luma)
    h, w = r.shape
    coords = [(y, x)
              for y in range(0, h - PATCH + 1, stride)
              for x in range(0, w - PATCH + 1, stride)]
    if not coords:
        return np.zeros((0, 1, NET_IN, NET_IN), dtype=np.float32)
    if max_patches and len(coords) > max_patches:
        rng = rng or np.random.default_rng(0)
        idx = rng.choice(len(coords), max_patches, replace=False)
        coords = [coords[i] for i in idx]
    out = np.zeros((len(coords), 1, NET_IN, NET_IN), dtype=np.float64)
    for k, (y, x) in enumerate(coords):
        p = r[y:y + PATCH, x:x + PATCH]
        p = p / (p.std() + 1e-6)
        out[k, 0] = cv2.resize(p.astype(np.float32), (NET_IN, NET_IN),
                               interpolation=cv2.INTER_AREA)
    return out


def patch_coords(frame_shape: Tuple[int, int], stride: int = PATCH
                 ) -> List[Tuple[int, int]]:
    h, w = frame_shape[:2]
    return [(y, x)
            for y in range(0, h - PATCH + 1, stride)
            for x in range(0, w - PATCH + 1, stride)]


class ReactiveDetector:
    """Patch-level classifier aggregated to a frame-level score."""

    def __init__(self, config: str = "compact", seed: int = 0):
        self.net = FragilityControlModuleNP(config=config, seed=seed)
        self.config = config

    # -- training ----------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
            **kw):
        return self.net.fit(X, y, X_val, y_val, **kw)

    # -- inference ---------------------------------------------------------
    def score_patches(self, patches: np.ndarray) -> np.ndarray:
        if len(patches) == 0:
            return np.zeros(0)
        return self.net.predict_proba(patches)

    def score_frame(self, frame: np.ndarray, stride: int = PATCH,
                    top_q: float = 0.95) -> float:
        """Frame score = a high quantile of patch scores.

        Manipulations are local, so the mean over patches dilutes the signal.
        Taking an upper quantile keeps the detector sensitive to a small
        manipulated region while remaining robust to a single noisy patch.
        """
        p = self.score_patches(extract_patches(frame, stride))
        if p.size == 0:
            return 0.0
        return float(np.quantile(p, top_q))

    def score_video(self, frames: Sequence[np.ndarray], stride: int = PATCH,
                    top_q: float = 0.95) -> Dict[str, float]:
        s = [self.score_frame(f, stride, top_q) for f in frames]
        return {"mean": float(np.mean(s)), "max": float(np.max(s)),
                "frames_over_half": float(np.mean(np.array(s) > 0.5)),
                "per_frame": s}

    def parameter_count(self) -> int:
        return self.net.parameter_count()

    def save(self, path: str) -> None:
        self.net.save(path)

    @staticmethod
    def load(path: str) -> "ReactiveDetector":
        d = ReactiveDetector()
        d.net = FragilityControlModuleNP.load(path)
        return d


def evaluate(detector: ReactiveDetector, X: np.ndarray, y: np.ndarray
             ) -> Dict[str, float]:
    p = detector.score_patches(X)
    return {
        "auc": roc_auc(y, p),
        "accuracy": float(np.mean((p > 0.5) == (y > 0.5))),
        "n": int(len(y)),
    }
