"""Shared evaluation harness for the VeriMark reviewer-response experiments.

Evaluation units (this addresses the reviewers' request that every reported
number state the unit over which it is computed):

  block  : one 8x8 block of the LH2/HL2 sub-band. Ground truth comes from the
           manipulation mask down-sampled to block resolution. A block is
           positive if >= `block_positive_frac` of its pixels lie inside the
           manipulated region.
  frame  : one video frame. Predicted positive if the fraction of blocks
           flagged as tampered exceeds `frame_threshold`. Ground truth positive
           if the frame contains any manipulated pixels.
  video  : one video. Predicted positive if the fraction of frames flagged
           exceeds `video_threshold`. Ground truth positive if the video is a
           manipulated derivative.

Metric definitions used throughout (stated explicitly because the original
submission left TDA ambiguous):

  TDA  = TP / (TP + FN)          sensitivity / recall on *manipulated* units
  FNR  = FN / (TP + FN) = 1 - TDA
  FPR  = FP / (FP + TN)          false-alarm rate on *authentic* units
  BER  = fraction of watermark bits recovered incorrectly

TDA and FNR are exact complements by construction; FPR is measured on a
disjoint population (authentic units) and is therefore not constrained to
complement either.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.embedding.dwt_svd_embedder import DWTSVDEmbedder          # noqa: E402
from src.extraction.watermark_extractor import WatermarkExtractor  # noqa: E402
from src.extraction.spatial_detector import NeighbourhoodTamperDetector  # noqa: E402
from src.utils.key_manager import KeyManager, compute_psnr         # noqa: E402
from src.data import public_corpus as pc                           # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DEFAULT_CORPUS = os.path.join(os.path.dirname(__file__), "..",
                              "datasets", "vm_publicbench")
GLOBAL_SEED = 20260915


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

@dataclass
class Config:
    alpha: float = 0.15
    block_size: int = 8
    wavelet: str = "db2"
    dwt_level: int = 3
    tamper_threshold: float = 0.25      # per-block Hamming fraction, T_tau
    frame_threshold: float = 0.02       # fraction of blocks flagged -> frame flagged
    video_threshold: float = 0.10       # fraction of frames flagged -> video flagged
    block_positive_frac: float = 0.25   # mask coverage for a block to count positive
    detector_radius: int = 1            # neighbourhood radius for tau_k
    passphrase: str = "verimark-publicbench-2026"
    seed: int = GLOBAL_SEED


def rgb_to_y(frame: np.ndarray) -> np.ndarray:
    f = frame.astype(np.float64)
    return 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]


# --------------------------------------------------------------------------
# Core system wrapper
# --------------------------------------------------------------------------

class VeriMarkSystem:
    """Embed / verify wrapper that records per-block evidence for analysis."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.embedder = DWTSVDEmbedder(alpha=self.cfg.alpha,
                                       block_size=self.cfg.block_size,
                                       wavelet=self.cfg.wavelet,
                                       dwt_level=self.cfg.dwt_level)
        self.extractor = NeighbourhoodTamperDetector(
            block_size=self.cfg.block_size, wavelet=self.cfg.wavelet,
            dwt_level=self.cfg.dwt_level,
            tamper_threshold=self.cfg.tamper_threshold,
            radius=self.cfg.detector_radius)
        self.km = KeyManager.from_passphrase(self.cfg.passphrase)

    def watermark_length(self, h: int, w: int) -> int:
        d = 2 ** (self.cfg.dwt_level - 1)
        return max(1, (h // d // self.cfg.block_size) * (w // d // self.cfg.block_size))

    def embed_sequence(self, frames: Sequence[np.ndarray]
                       ) -> Tuple[List[np.ndarray], List[Dict], np.ndarray]:
        h, w = frames[0].shape[:2]
        wm = self.km.generate_watermark(self.watermark_length(h, w))
        out, metas = [], []
        for f in frames:
            wf, meta = self.embedder.embed_frame(f, wm)
            out.append(wf)
            metas.append(meta)
        return out, metas, wm

    def verify_frame(self, frame: np.ndarray, meta: Dict,
                     wm: np.ndarray) -> Dict:
        return self.extractor.extract_frame(frame, meta, wm)


# --------------------------------------------------------------------------
# Ground truth at block resolution
# --------------------------------------------------------------------------

def mask_to_block_labels(mask: np.ndarray, block_grid: Tuple[int, int],
                         cfg: Config) -> np.ndarray:
    """Down-sample a pixel mask to the LH2 block grid."""
    import cv2
    nr, nc = block_grid
    if nr <= 0 or nc <= 0:
        return np.zeros((max(nr, 0), max(nc, 0)), dtype=bool)
    small = cv2.resize(mask.astype(np.float32) / 255.0, (nc, nr),
                       interpolation=cv2.INTER_AREA)
    return small >= cfg.block_positive_frac


# --------------------------------------------------------------------------
# Confusion-matrix bookkeeping
# --------------------------------------------------------------------------

@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def add(self, pred: bool, truth: bool) -> None:
        if truth and pred:
            self.tp += 1
        elif truth and not pred:
            self.fn += 1
        elif (not truth) and pred:
            self.fp += 1
        else:
            self.tn += 1

    def merge(self, other: "Counts") -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.tn += other.tn
        self.fn += other.fn

    @property
    def tda(self) -> float:
        """Sensitivity on manipulated units. Undefined with no positives."""
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")

    @property
    def fnr(self) -> float:
        d = self.tp + self.fn
        return self.fn / d if d else float("nan")

    @property
    def fpr(self) -> float:
        d = self.fp + self.tn
        return self.fp / d if d else float("nan")

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else float("nan")

    def as_dict(self) -> Dict[str, float]:
        return {"tp": self.tp, "fp": self.fp, "tn": self.tn, "fn": self.fn,
                "TDA": self.tda, "FNR": self.fnr, "FPR": self.fpr,
                "precision": self.precision}


# --------------------------------------------------------------------------
# Per-video evaluation (the unit used for all confidence intervals)
# --------------------------------------------------------------------------

@dataclass
class VideoResult:
    video_id: str
    source_id: str
    manipulation: str
    is_manipulated: bool
    n_frames: int
    psnr: float = float("nan")
    ber: float = float("nan")
    frames_flagged: int = 0
    frame_flag_fraction: float = 0.0
    video_flagged: bool = False
    block_counts: Dict[str, float] = field(default_factory=dict)
    frame_counts: Dict[str, float] = field(default_factory=dict)
    extra: Dict[str, object] = field(default_factory=dict)


def spec_from_record(rec: Dict) -> "pc.VideoSpec":
    """Rebuild the VideoSpec for a manifest record (needed by manipulators)."""
    fields = {k: rec[k] for k in
              ("video_id", "source_id", "subject", "background", "width",
               "height", "n_frames", "fps", "crf", "codec", "manipulation", "seed")}
    return pc.VideoSpec(**fields)


def evaluate_video(system: VeriMarkSystem, authentic_frames: List[np.ndarray],
                   rec: Dict, cfg: Config,
                   manipulation: Optional[str] = None,
                   benign_distortion=None,
                   fcm=None,
                   max_frames: Optional[int] = None) -> VideoResult:
    """Run the correct protocol: embed at capture, then attack, then verify.

    The watermark is embedded into the *authentic* frames. Any manipulation is
    applied afterwards, to the watermarked frames, exactly as an adversary
    operating on published content would. Benign distortion (codec transcoding,
    scaling) is applied last, after the manipulation, mirroring a real
    distribution chain.
    """
    if max_frames:
        authentic_frames = authentic_frames[:max_frames]

    sources = pc._source_images()
    spec = spec_from_record(rec)

    # 1. Embed at capture
    wm_frames, metas, wm = system.embed_sequence(authentic_frames)
    psnrs = [compute_psnr(a, b) for a, b in zip(authentic_frames, wm_frames)]

    # 2. Adversarial manipulation of the watermarked content
    if manipulation and manipulation != "none":
        attacked, masks = pc.MANIP_FUNCS[manipulation](wm_frames, spec, sources)
        masks = np.array(masks, dtype=np.uint8)
    else:
        attacked = wm_frames
        masks = np.zeros((len(wm_frames),) + wm_frames[0].shape[:2], dtype=np.uint8)

    # 3. Benign distribution processing
    test_frames = benign_distortion(attacked) if benign_distortion else attacked

    is_manip = bool(manipulation) and manipulation != "none"
    res = VideoResult(video_id=rec["video_id"], source_id=rec["source_id"],
                      manipulation=manipulation or "none",
                      is_manipulated=is_manip,
                      n_frames=len(authentic_frames),
                      psnr=float(np.mean(psnrs)))

    block_counts, frame_counts = Counts(), Counts()
    bers, flagged = [], 0

    for t, fr in enumerate(test_frames):
        r = system.verify_frame(fr, metas[t], wm)
        bers.append(r["ber_combined"])
        tmap = r["tamper_map"].astype(bool)
        if fcm is not None:
            tmap = apply_fcm_veto(fr, tmap, cfg, fcm)

        gt = mask_to_block_labels(masks[t], tmap.shape, cfg)
        n = min(gt.size, tmap.size)
        g, p = gt.flatten()[:n], tmap.flatten()[:n]
        for pi, gi in zip(p, g):
            block_counts.add(bool(pi), bool(gi))
        frame_truth = bool(g.any())

        frame_pred = float(tmap.mean()) > cfg.frame_threshold
        frame_counts.add(frame_pred, frame_truth)
        flagged += int(frame_pred)

    res.ber = float(np.mean(bers)) if bers else float("nan")
    res.frames_flagged = flagged
    res.frame_flag_fraction = flagged / max(len(test_frames), 1)
    res.video_flagged = res.frame_flag_fraction > cfg.video_threshold
    res.block_counts = block_counts.as_dict()
    res.frame_counts = frame_counts.as_dict()
    return res


def apply_fcm_veto(frame: np.ndarray, tamper_map: np.ndarray, cfg: Config,
                   fcm) -> np.ndarray:
    """Suppress flagged blocks the FCM attributes to benign compression."""
    feats = block_features(frame, cfg, indices=np.argwhere(tamper_map))
    if feats is None or len(feats) == 0:
        return tamper_map
    prob = fcm.predict_proba(feats)
    out = tamper_map.copy()
    for (i, j), p in zip(np.argwhere(tamper_map), prob):
        if p < 0.5:
            out[i, j] = False
    return out


def block_features(frame: np.ndarray, cfg: Config,
                   indices: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Extract normalised 8x8 LH2 coefficient blocks as FCM inputs."""
    import pywt
    Y = rgb_to_y(frame)
    coeffs = pywt.wavedec2(Y, cfg.wavelet, level=cfg.dwt_level)
    LH2 = coeffs[-2][0]
    b = cfg.block_size
    nr, nc = LH2.shape[0] // b, LH2.shape[1] // b
    if indices is None:
        indices = np.array([(i, j) for i in range(nr) for j in range(nc)])
    if len(indices) == 0:
        return None
    out = np.zeros((len(indices), 1, b, b))
    for k, (i, j) in enumerate(indices):
        if i >= nr or j >= nc:
            continue
        blk = LH2[i * b:(i + 1) * b, j * b:(j + 1) * b]
        s = blk.std()
        out[k, 0] = (blk - blk.mean()) / (s + 1e-8)
    return out


# --------------------------------------------------------------------------
# Distortions (real codecs via ffmpeg)
# --------------------------------------------------------------------------

def codec_distortion(codec: str = "libx264", qp: int = 28,
                     scale: Optional[float] = None, fps: int = 30,
                     workdir: str = "/tmp/vm_codec", preset: str = "ultrafast"):
    """Return a callable that round-trips frames through a real encoder."""
    os.makedirs(workdir, exist_ok=True)

    def _apply(frames: List[np.ndarray]) -> List[np.ndarray]:
        import uuid
        tag = uuid.uuid4().hex[:10]
        raw = os.path.join(workdir, f"{tag}_in.mp4")
        out = os.path.join(workdir, f"{tag}_out.mp4")
        pc.encode_video(frames, raw, fps=fps, codec="libx264", crf=14,
                        preset=preset)
        pc.transcode(raw, out, codec=codec, qp=qp, scale=scale, preset=preset)
        dec = pc.decode_video(out)
        h, w = frames[0].shape[:2]
        fixed = []
        import cv2
        for f in dec[:len(frames)]:
            if f.shape[:2] != (h, w):
                f = cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)
            fixed.append(f)
        while len(fixed) < len(frames):
            fixed.append(fixed[-1] if fixed else frames[0])
        for p in (raw, out):
            try:
                os.remove(p)
            except OSError:
                pass
        return fixed

    return _apply


def simple_distortion(kind: str, **kw):
    """Non-codec benign distortions."""
    import cv2

    def _apply(frames):
        out = []
        rng = np.random.default_rng(kw.get("seed", 0))
        for f in frames:
            if kind == "blur":
                out.append(cv2.GaussianBlur(f, (0, 0), kw.get("sigma", 1.5)))
            elif kind == "awgn":
                snr = kw.get("snr_db", 35)
                sd = 255.0 / (10 ** (snr / 20.0))
                out.append(np.clip(f.astype(float) + rng.normal(0, sd, f.shape),
                                   0, 255).astype(np.uint8))
            elif kind == "jpeg":
                q = kw.get("quality", 70)
                enc = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, q])[1]
                out.append(cv2.imdecode(enc, cv2.IMREAD_COLOR))
            elif kind == "scale":
                s = kw.get("factor", 0.75)
                h, w = f.shape[:2]
                small = cv2.resize(f, (max(1, int(w * s)), max(1, int(h * s))))
                out.append(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC))
            elif kind == "none":
                out.append(f)
            else:
                raise ValueError(f"unknown distortion {kind}")
        return out

    return _apply


# --------------------------------------------------------------------------
# Corpus access
# --------------------------------------------------------------------------

_ACTIVE_ROOT = {"path": DEFAULT_CORPUS}


def set_corpus_root(root: Optional[str]) -> str:
    """Point every subsequent corpus call at `root`.

    Lets one experiment script run against the bundled public benchmark or
    against an external corpus indexed by `scripts/prepare_external_corpus.py`,
    without changing any call site.
    """
    if root:
        _ACTIVE_ROOT["path"] = root
    return _ACTIVE_ROOT["path"]


def corpus_root() -> str:
    return _ACTIVE_ROOT["path"]


def is_external(manifest: Dict) -> bool:
    """True for a corpus whose manipulated videos are supplied, not synthesised.

    The public benchmark renders manipulations on demand from authentic frames,
    which is what allows the watermark to be embedded *before* the attack. An
    external corpus ships pre-manipulated files and no authentic counterpart of
    the attacked frames, so experiments that need embed-then-attack ordering
    must say so rather than silently producing a different protocol.
    """
    return bool(manifest.get("external"))


def derivatives_by_source(manifest: Dict) -> Dict[str, List[Dict]]:
    """Map source_id -> its manipulated derivative records."""
    out: Dict[str, List[Dict]] = {}
    for v in manifest["videos"]:
        if v["manipulation"] != "none":
            out.setdefault(v["source_id"], []).append(v)
    return out


def load_corpus(root: Optional[str] = None) -> Dict:
    return pc.load_manifest(root or corpus_root())


def iter_authentic(manifest: Dict, root: Optional[str] = None,
                   source_ids: Optional[Sequence[str]] = None,
                   max_frames: Optional[int] = None):
    """Yield (record, authentic_frames) -- the input to the embedding stage."""
    root = root or corpus_root()
    for rec in manifest["videos"]:
        if rec["manipulation"] != "none":
            continue
        if source_ids is not None and rec["source_id"] not in source_ids:
            continue
        frames = pc.decode_video(os.path.join(root, rec["path"]), max_frames)
        yield rec, frames


def iter_videos(manifest: Dict, root: Optional[str] = None,
                source_ids: Optional[Sequence[str]] = None,
                manipulations: Optional[Sequence[str]] = None,
                max_frames: Optional[int] = None):
    """Yield (record, frames, masks) for pre-rendered corpus videos.

    Used for training the reactive detector, which sees manipulated content
    that was never watermarked. Watermark experiments use `iter_authentic`.
    """
    root = root or corpus_root()
    for rec in manifest["videos"]:
        if source_ids is not None and rec["source_id"] not in source_ids:
            continue
        if manipulations is not None and rec["manipulation"] not in manipulations:
            continue
        frames = pc.decode_video(os.path.join(root, rec["path"]), max_frames)
        mpath = os.path.join(root, rec["mask_path"])
        masks = None
        if os.path.exists(mpath):
            masks = np.load(mpath)["masks"]
            if max_frames:
                masks = masks[:max_frames]
        yield rec, frames, masks


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------

def save_results(name: str, payload: Dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    print(f"[saved] {os.path.relpath(path)}")
    return path


def save_table_csv(name: str, rows: List[Dict]) -> str:
    import csv
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{name}.csv")
    if not rows:
        return path
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[saved] {os.path.relpath(path)}")
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    return str(o)
